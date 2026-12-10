// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! An open-addressing table from the hashes of build-side join keys to the
//! chains of their rows.

use std::fmt::Debug;
use std::mem::MaybeUninit;
use std::ops::Sub;

use arrow::array::{BooleanArray, BooleanBufferBuilder};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::ArrowNativeType;

use crate::common::prefetch;
use crate::joins::chain::traverse_chain;
use crate::joins::join_hash_map::ProbeOffset;
use crate::joins::join_hash_map::ProbeOffset::{AtRow, MidChain};

/// Slots in a group, whose tags fill one word.
const GROUP_SLOTS: usize = 8;
/// Arrays larger than this are read with the memory of rows ahead prefetched.
const PREFETCH_ABOVE_BYTES: usize = 1 << 20;
/// How many rows ahead a read prefetches the tags of a row: enough to cover a
/// memory access.
const PREFETCH_ROWS: usize = 32;
/// The probe rows looked up together: their tags first, then the slots of the
/// rows whose tags matched, which load meanwhile.
const PROBE_ROWS: usize = 64;

/// The lowest bit of every byte.
const LOW_BITS: u64 = 0x0101_0101_0101_0101;
/// The highest bit of every byte.
const HIGH_BITS: u64 = 0x8080_8080_8080_8080;

/// The highest bit of each byte of `word` that is zero.
#[inline]
fn zero_bytes(word: u64) -> u64 {
    !(((word & !HIGH_BITS) + !HIGH_BITS) | word) & HIGH_BITS
}

/// The slot in its group of the lowest bit of `bytes`, a result of
/// [`zero_bytes`].
#[inline]
fn first_slot(bytes: u64) -> usize {
    (bytes.trailing_zeros() / 8) as usize % GROUP_SLOTS
}

/// The byte of `hash` kept in its slot's tag: never zero, which marks an
/// empty slot.
#[inline]
fn tag(hash: u64) -> u8 {
    (hash as u8).max(1)
}

/// The highest bit of each byte of `tags` that equals `tag`.
#[inline]
fn matching_tags(tags: u64, tag: u8) -> u64 {
    zero_bytes(tags ^ (LOW_BITS * u64::from(tag)))
}

/// The rows of one hash.
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct Slot<T> {
    hash: u64,
    /// The index of the first row plus one: zero in an empty slot.
    first: T,
    /// Whether the hash has more rows, chained from the first.
    chained: bool,
}

/// An open-addressing table from hashes to their rows.
///
/// A hash picks a group of slots and takes the first free slot from there. A
/// byte of each hash is kept apart, in the tags, where a lookup finds the
/// slots that can hold its hash: a hash the table lacks is ruled out by its
/// group's tags alone. In a table that does not stay in cache, a batch of
/// lookups reads the tags of all its rows before their slots, which load
/// meanwhile. At most two of every three slots are full. A slot holds the
/// last row added with its hash, and `next` chains each row to the one added
/// before it, as its index plus one: zero ends a chain.
pub(crate) struct JoinHashTable<T> {
    /// The tags of each group's slots, lowest byte first.
    tags: Vec<u64>,
    groups: Vec<[Slot<T>; GROUP_SLOTS]>,
    next: Vec<T>,
    /// The number of distinct hashes.
    len: usize,
}

/// `len` groups of empty slots. An empty slot is all zero bytes, so the
/// groups come zeroed from the allocator, which takes the pages of a large
/// table zeroed from the system as they are first written, rather than written
/// once here and then again as rows fill them.
fn empty_groups<T: ArrowNativeType>(len: usize) -> Vec<[Slot<T>; GROUP_SLOTS]> {
    let layout = std::alloc::Layout::array::<[Slot<T>; GROUP_SLOTS]>(len)
        .expect("a hash table's slots fit in memory");
    if layout.size() == 0 {
        return Vec::new();
    }
    // SAFETY: the layout is not empty. All-zero bytes are a valid empty slot:
    // a zero hash, `first` zero (a `T` is an integer index) and `chained` false.
    // The vector takes the allocation with the layout it was made with.
    unsafe {
        let groups = std::alloc::alloc_zeroed(layout).cast::<[Slot<T>; GROUP_SLOTS]>();
        if groups.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(groups, len)).into_vec()
    }
}

/// Where [`place`] put a row.
#[derive(Debug, PartialEq, Eq)]
enum Placed {
    /// In a free slot, as the first row of its hash.
    New,
    /// In the slot of its hash, before the rows that hash had.
    Chained,
}

/// Puts a row, `first` (its index plus one) of `hash`, in the slot of its hash
/// or else the first free slot from `group`, and calls `link` with the row it
/// is chained to if its hash had rows. Past the last of `groups`, a lookup
/// goes on from the first if `wrap`; otherwise the row is not placed and this
/// returns `None`.
#[inline(always)]
fn place<T: ArrowNativeType>(
    tags: &mut [u64],
    groups: &mut [[Slot<T>; GROUP_SLOTS]],
    mut group: usize,
    wrap: bool,
    hash: u64,
    first: T,
    link: impl FnOnce(T),
) -> Option<Placed> {
    let tag = tag(hash);
    loop {
        let group_tags = tags[group];
        let mut matching = matching_tags(group_tags, tag);
        while matching != 0 {
            let slot = &mut groups[group][first_slot(matching)];
            if slot.hash == hash {
                link(slot.first);
                slot.first = first;
                slot.chained = true;
                return Some(Placed::Chained);
            }
            matching &= matching - 1;
        }
        let empty = zero_bytes(group_tags);
        if empty != 0 {
            let slot = first_slot(empty);
            tags[group] = group_tags | (u64::from(tag) << (8 * slot));
            groups[group][slot] = Slot {
                hash,
                first,
                chained: false,
            };
            return Some(Placed::New);
        }
        group += 1;
        if group == tags.len() {
            if !wrap {
                return None;
            }
            group = 0;
        }
    }
}

/// The `next` links of a table that the threads of a parallel build write
/// apart: each row's link is written by the one thread that places the row.
pub(crate) struct Links<T> {
    next: *mut T,
    len: usize,
}

// SAFETY: threads write the links of different rows, see [`Links::set`].
unsafe impl<T: Send> Sync for Links<T> {}

impl<T> Links<T> {
    /// The links of `next`, which the caller does not touch while it shares them.
    pub(crate) fn new(next: &mut [T]) -> Self {
        Self {
            next: next.as_mut_ptr(),
            len: next.len(),
        }
    }

    /// Sets the link of `row`.
    ///
    /// # Safety
    /// No other thread reads or writes the link of `row` meanwhile.
    #[inline(always)]
    pub(crate) unsafe fn set(&self, row: usize, first: T) {
        assert!(row < self.len);
        // SAFETY: in bounds, and the caller has the row to itself.
        unsafe { self.next.add(row).write(first) }
    }
}

/// The rows of a part of a parallel build whose lookups start in one region
/// of the table, each with its hash, in the order the region adds them.
#[derive(Debug, Default)]
pub(crate) struct RegionRows {
    rows: Vec<u32>,
    hashes: Vec<u64>,
}

impl RegionRows {
    /// Room for `rows` rows.
    pub(crate) fn with_capacity(rows: usize) -> Self {
        Self {
            rows: Vec::with_capacity(rows),
            hashes: Vec::with_capacity(rows),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, row: u32, hash: u64) {
        self.rows.push(row);
        self.hashes.push(hash);
    }

    fn iter(&self) -> impl Iterator<Item = (u32, u64)> + '_ {
        self.rows.iter().copied().zip(self.hashes.iter().copied())
    }
}

/// Which of the regions of a table for a number of rows, filled on several
/// threads, the lookup of a hash starts in: one of `regions` equal ranges of
/// the table's groups, such that the group `group` lies in region
/// `group * regions / groups`.
#[derive(Debug, Clone)]
pub(crate) struct Regions {
    groups: usize,
    /// The first group of each region, and the number of groups last.
    starts: Vec<usize>,
}

impl Regions {
    /// The regions of a table for `capacity` rows, filled on `threads`
    /// threads: one for each, but at most one for each group.
    pub(crate) fn new(capacity: usize, threads: usize) -> Self {
        let groups = JoinHashTable::<u32>::groups_for(capacity);
        let regions = threads.clamp(1, groups);
        Self {
            groups,
            starts: (0..=regions)
                .map(|region| (region * groups).div_ceil(regions))
                .collect(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// The region that a lookup of `hash` starts in. Its top bits scaled to
    /// the regions give that region or the next: the group the lookup starts
    /// at, its top bits scaled to the groups, settles which.
    #[inline]
    pub(crate) fn of(&self, hash: u64) -> usize {
        let region = ((u128::from(hash) * self.len() as u128) >> 64) as usize;
        region - usize::from(first_group(hash, self.groups) < self.starts[region])
    }

    /// The first group of `region`.
    fn start(&self, region: usize) -> usize {
        self.starts[region]
    }
}

/// The group a lookup of `hash` starts at in a table of `groups` groups: its
/// top bits scaled to the groups.
#[inline]
fn first_group(hash: u64, groups: usize) -> usize {
    ((u128::from(hash) * groups as u128) >> 64) as usize
}

/// `len` values, not yet written.
fn uninit_vec<T>(len: usize) -> Vec<MaybeUninit<T>> {
    let mut values = Vec::with_capacity(len);
    // SAFETY: the capacity is `len`, and uninitialized values need no
    // initialization.
    unsafe { values.set_len(len) };
    values
}

/// `values`, each written as all zero bytes.
///
/// # Safety
/// All zero bytes are a valid `T`.
unsafe fn zeroed<T>(values: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: the values are written as all zero bytes, a valid `T`, before
    // they are read as one, and `MaybeUninit<T>` has the layout of `T`.
    unsafe {
        std::ptr::write_bytes(values.as_mut_ptr(), 0, values.len());
        &mut *(std::ptr::from_mut(values) as *mut [T])
    }
}

/// `values`, every one of which was written.
///
/// # Safety
/// Every value is initialized.
unsafe fn assume_init<T>(values: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut values = std::mem::ManuallyDrop::new(values);
    // SAFETY: `MaybeUninit<T>` has the layout of `T`, the caller vouches for
    // the values, and the vector gives up its allocation.
    unsafe {
        Vec::from_raw_parts(
            values.as_mut_ptr().cast::<T>(),
            values.len(),
            values.capacity(),
        )
    }
}

/// One region of a table that a thread of a parallel build fills.
struct Region<'a> {
    tags: &'a mut [u64],
    groups: &'a mut [[Slot<u32>; GROUP_SLOTS]],
    /// The table's index of the region's first group.
    start: usize,
}

impl Region<'_> {
    /// Places `rows`, whose lookups start in this region, in order, and calls
    /// `link` with each row chained to another and the row it is chained to.
    /// Returns how many hashes were new, and the rows that would have been
    /// placed past the region's last group, in their order.
    fn extend(
        &mut self,
        table_groups: usize,
        rows: impl Iterator<Item = (u32, u64)>,
        mut link: impl FnMut(u32, u32),
    ) -> (usize, Vec<(u32, u64)>) {
        let mut new = 0;
        let mut overflow = vec![];
        let mut add = |region: &mut Self, (row, hash): (u32, u64)| {
            let placed = place(
                region.tags,
                region.groups,
                first_group(hash, table_groups) - region.start,
                false,
                hash,
                row + 1,
                |first| link(row, first),
            );
            match placed {
                Some(Placed::New) => new += 1,
                Some(Placed::Chained) => {}
                None => overflow.push((row, hash)),
            }
        };
        // Rows wait here, in the order they came, while their groups load.
        let mut ahead = [(0, 0); PREFETCH_ROWS];
        let mut seen = 0;
        for (row, hash) in rows {
            let group = first_group(hash, table_groups) - self.start;
            prefetch(&self.tags[group]);
            prefetch(&self.groups[group][0]);
            prefetch(&self.groups[group][GROUP_SLOTS - 1]);
            let waiting = &mut ahead[seen % PREFETCH_ROWS];
            if seen >= PREFETCH_ROWS {
                let row = *waiting;
                add(self, row);
            }
            *waiting = (row, hash);
            seen += 1;
        }
        for waiting in seen.saturating_sub(PREFETCH_ROWS)..seen {
            add(self, ahead[waiting % PREFETCH_ROWS]);
        }
        (new, overflow)
    }
}

impl JoinHashTable<u32> {
    /// The table of the rows `0..capacity`, filled on `regions.len()` threads
    /// at once, each the rows whose lookups start in a region of its own:
    /// `parts[p][r]` are the rows of part `p` whose lookups start in region
    /// `r`, and each region adds its rows part by part, in order. A hash's rows
    /// all start in one region, so they are chained in that order, as
    /// [`Self::extend`] chains the rows it is given one by one. A row that a
    /// region cannot place without passing its last group is placed
    /// afterwards, as `extend` would, as are the rows chained to it, which
    /// cannot be placed in the region either. This is how Velox's
    /// `HashTable::parallelJoinBuild` fills its table. Rows must not have been
    /// pruned.
    ///
    /// Each thread writes only memory of its own, which it zeroes first: a
    /// region its groups, and then a range of rows their links, which the
    /// regions set aside by range as they chain rows. Rows of one range start
    /// in every region, so regions that set their links in place would share
    /// every line of them.
    pub(crate) fn build_in_regions(
        capacity: usize,
        parts: &[Vec<RegionRows>],
        regions: &Regions,
    ) -> Self {
        let table_groups = regions.groups;
        debug_assert_eq!(table_groups, Self::groups_for(capacity));
        let mut tags = uninit_vec::<u64>(table_groups);
        let mut groups = uninit_vec::<[Slot<u32>; GROUP_SLOTS]>(table_groups);
        let mut next = uninit_vec::<u32>(capacity);
        // Ranges of a power of two rows, one for each region or a few fewer.
        let range_shift = capacity
            .div_ceil(regions.len())
            .max(1)
            .next_power_of_two()
            .trailing_zeros();
        let range_rows = 1 << range_shift;
        let ranges = capacity.div_ceil(range_rows);
        let placed = std::thread::scope(|scope| {
            let mut tags = tags.as_mut_slice();
            let mut groups = groups.as_mut_slice();
            let threads: Vec<_> = (0..regions.len())
                .map(|index| {
                    let start = regions.start(index);
                    let len = regions.start(index + 1) - start;
                    let (region_tags, rest) = std::mem::take(&mut tags).split_at_mut(len);
                    tags = rest;
                    let (region_groups, rest) =
                        std::mem::take(&mut groups).split_at_mut(len);
                    groups = rest;
                    scope.spawn(move || {
                        // SAFETY: an empty slot is all zero bytes: a zero hash,
                        // `first` zero and `chained` false; so is an empty tag.
                        let mut region = unsafe {
                            Region {
                                tags: zeroed(region_tags),
                                groups: zeroed(region_groups),
                                start,
                            }
                        };
                        let rows = parts.iter().flat_map(|part| {
                            part.get(index).into_iter().flat_map(RegionRows::iter)
                        });
                        let mut links: Vec<Vec<(u32, u32)>> = vec![vec![]; ranges];
                        let (new, overflow) =
                            region.extend(table_groups, rows, |row, first| {
                                links[(row >> range_shift) as usize].push((row, first));
                            });
                        (new, overflow, links)
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("a hash table region panicked"))
                .collect::<Vec<_>>()
        });
        std::thread::scope(|scope| {
            for (range, next) in next.chunks_mut(range_rows).enumerate() {
                let placed = &placed;
                scope.spawn(move || {
                    // SAFETY: a zero link ends a chain.
                    let next = unsafe { zeroed(next) };
                    let first_row = range * range_rows;
                    for (_, _, links) in placed {
                        for &(row, first) in &links[range] {
                            next[row as usize - first_row] = first;
                        }
                    }
                });
            }
        });
        // SAFETY: every region zeroed its groups and tags, and every range its
        // links: the regions and the ranges cover them all.
        let mut table = unsafe {
            Self {
                tags: assume_init(tags),
                groups: assume_init(groups),
                next: assume_init(next),
                len: 0,
            }
        };
        let mut overflow = vec![];
        for (new, rows, _) in placed {
            table.len += new;
            overflow.extend(rows);
        }
        for (row, hash) in overflow {
            table.insert(row as usize, hash, 0);
        }
        table
    }
}

impl JoinHashTable<u32> {
    pub(super) fn each_slot(&self, mut f: impl FnMut(u64, u32)) {
        for slot in self.groups.iter().flatten() {
            if slot.first != 0 {
                f(slot.hash, slot.first - 1);
            }
        }
    }
}

impl<T> JoinHashTable<T>
where
    T: ArrowNativeType + TryFrom<usize> + Into<u64> + Sub<Output = T>,
    <T as TryFrom<usize>>::Error: Debug,
{
    /// A table for the rows `0..capacity`.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        let groups = Self::groups_for(capacity);
        Self {
            tags: vec![0; groups],
            groups: empty_groups(groups),
            next: vec![T::default(); capacity],
            len: 0,
        }
    }

    /// The bytes a table for `capacity` rows takes.
    pub(crate) fn size_for(capacity: usize) -> usize {
        Self::groups_for(capacity)
            * (size_of::<u64>() + GROUP_SLOTS * size_of::<Slot<T>>())
            + capacity * size_of::<T>()
    }

    /// Groups with three slots for every two rows, and one more so that a slot
    /// is always free.
    fn groups_for(capacity: usize) -> usize {
        (capacity + capacity / 2) / GROUP_SLOTS + 1
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The bytes that the table takes.
    pub(crate) fn size(&self) -> usize {
        size_of_val(self.tags.as_slice())
            + size_of_val(self.groups.as_slice())
            + size_of_val(self.next.as_slice())
    }

    /// Shrinks the table to the groups that its hashes need, as many as a
    /// table for one row of each would have: a table is made for all its
    /// rows, and rows that share a hash share a slot. The rows stay where
    /// they are, and so do their chains.
    pub(crate) fn shrink_to_fit(&mut self) {
        let groups = Self::groups_for(self.len);
        if groups >= self.tags.len() {
            return;
        }
        let mut shrunk = Self {
            tags: vec![0; groups],
            groups: empty_groups(groups),
            next: std::mem::take(&mut self.next),
            len: self.len,
        };
        for slot in self.groups.iter().flatten() {
            if slot.first != T::default() {
                shrunk.place(*slot);
            }
        }
        *self = shrunk;
    }

    /// Puts `slot`, of a hash that the table does not hold, in the first
    /// free slot from the group of its hash.
    fn place(&mut self, slot: Slot<T>) {
        let tag = tag(slot.hash);
        let mut group = self.first_group(slot.hash);
        loop {
            let empty = zero_bytes(self.tags[group]);
            if empty != 0 {
                let free = first_slot(empty);
                self.tags[group] |= u64::from(tag) << (8 * free);
                self.groups[group][free] = slot;
                return;
            }
            group = self.next_group(group);
        }
    }

    /// The group a lookup of `hash` starts at: its top bits scaled to the
    /// groups.
    #[inline]
    fn first_group(&self, hash: u64) -> usize {
        first_group(hash, self.tags.len())
    }

    #[inline]
    fn next_group(&self, group: usize) -> usize {
        if group + 1 == self.tags.len() {
            0
        } else {
            group + 1
        }
    }

    /// Whether lookups read the tags of rows ahead of their slots, which do
    /// not stay in cache.
    fn reads_ahead(&self) -> bool {
        size_of_val(self.groups.as_slice()) > PREFETCH_ABOVE_BYTES
    }

    fn prefetches_tags(&self) -> bool {
        size_of_val(self.tags.as_slice()) > PREFETCH_ABOVE_BYTES
    }

    #[inline]
    fn find(&self, hash: u64) -> Option<&Slot<T>> {
        // Slices of one length, so that one bounds check covers both.
        let tags = self.tags.as_slice();
        let groups = &self.groups[..tags.len()];
        let tag = tag(hash);
        let mut group = self.first_group(hash);
        loop {
            let mut matching = matching_tags(tags[group], tag);
            while matching != 0 {
                let slot = &groups[group][first_slot(matching)];
                if slot.hash == hash {
                    return Some(slot);
                }
                matching &= matching - 1;
            }
            if zero_bytes(tags[group]) != 0 {
                return None;
            }
            group = self.next_group(group);
        }
    }

    /// Whether a lookup of `hash` has to read slots, the first of which this
    /// prefetches: `false` when the tags of its first group rule the hash out.
    #[inline]
    fn reads_slots(&self, hash: u64) -> bool {
        let group = self.first_group(hash);
        let tags = self.tags[group];
        let matching = matching_tags(tags, tag(hash));
        if matching != 0 {
            prefetch(&self.groups[group][first_slot(matching)]);
            true
        } else {
            zero_bytes(tags) == 0
        }
    }

    /// Fills `rows` with the rows of `from..to` whose lookups have to read
    /// slots, and returns how many there are.
    #[inline]
    fn rows_reading_slots(
        &self,
        hash_values: &[u64],
        valid_keys: Option<&NullBuffer>,
        from: usize,
        rows: &mut [u32; PROBE_ROWS],
    ) -> usize {
        let to = (from + PROBE_ROWS).min(hash_values.len());
        let prefetch_tags = self.prefetches_tags();
        let mut len = 0;
        for row in from..to {
            if prefetch_tags && let Some(&ahead) = hash_values.get(row + PREFETCH_ROWS) {
                prefetch(&self.tags[self.first_group(ahead)]);
            }
            if valid_keys.is_some_and(|valid| valid.is_null(row)) {
                continue;
            }
            if self.reads_slots(hash_values[row]) {
                rows[len] = row as u32;
                len += 1;
            }
        }
        len
    }

    /// Adds `row` as the first row of `hash`. `next` starts at row
    /// `deleted_offset`.
    fn insert(&mut self, row: usize, hash: u64, deleted_offset: usize) {
        let group = self.first_group(hash);
        let next = &mut self.next;
        let placed = place(
            &mut self.tags,
            &mut self.groups,
            group,
            true,
            hash,
            T::usize_as(row + 1),
            |first| next[row - deleted_offset] = first,
        );
        if placed == Some(Placed::New) {
            self.len += 1;
        }
    }

    /// Adds each row of `rows` as the first row of its hash.
    pub(crate) fn extend<'a>(
        &mut self,
        rows: impl Iterator<Item = (usize, &'a u64)>,
        deleted_offset: usize,
    ) {
        if !self.reads_ahead() {
            for (row, &hash) in rows {
                self.insert(row, hash, deleted_offset);
            }
            return;
        }
        // Rows wait here, in the order they came, while their groups load.
        let mut ahead = [(0, 0); PREFETCH_ROWS];
        let mut seen = 0;
        for (row, &hash) in rows {
            let group = self.first_group(hash);
            prefetch(&self.tags[group]);
            prefetch(&self.groups[group][0]);
            prefetch(&self.groups[group][GROUP_SLOTS - 1]);
            let waiting = &mut ahead[seen % PREFETCH_ROWS];
            if seen >= PREFETCH_ROWS {
                let (row, hash) = *waiting;
                self.insert(row, hash, deleted_offset);
            }
            *waiting = (row, hash);
            seen += 1;
        }
        for waiting in seen.saturating_sub(PREFETCH_ROWS)..seen {
            let (row, hash) = ahead[waiting % PREFETCH_ROWS];
            self.insert(row, hash, deleted_offset);
        }
    }

    /// The probe rows of `rows` and the build rows with their hashes, pair by
    /// pair. Build rows below `deleted_offset` have been pruned.
    pub(crate) fn matched_indices<'a>(
        &self,
        rows: impl Iterator<Item = (usize, &'a u64)>,
        deleted_offset: Option<usize>,
    ) -> (Vec<u32>, Vec<u64>) {
        let mut input_indices = vec![];
        let mut match_indices = vec![];
        let one = T::usize_as(1);
        let offset = T::usize_as(deleted_offset.unwrap_or(0));
        for (row, &hash) in rows {
            let Some(slot) = self.find(hash) else {
                continue;
            };
            let mut first = slot.first;
            // A chain ends at zero, or at the first pruned row.
            while first != T::default() && first - one >= offset {
                let matched = first - one - offset;
                match_indices.push(matched.into());
                input_indices.push(row as u32);
                first = self.next[matched.as_usize()];
            }
        }
        (input_indices, match_indices)
    }

    /// Fills `input_indices` and `match_indices` with at most `limit` pairs of
    /// a probe row of `hash_values` and a build row with its hash, starting at
    /// `offset`, and returns where to continue if pairs remain. Probe rows
    /// that `valid_keys` marks NULL match nothing.
    pub(crate) fn matched_indices_with_limit_offset(
        &self,
        hash_values: &[u64],
        valid_keys: Option<&NullBuffer>,
        limit: usize,
        offset: ProbeOffset,
        input_indices: &mut Vec<u32>,
        match_indices: &mut Vec<u64>,
    ) -> Option<ProbeOffset> {
        input_indices.clear();
        match_indices.clear();
        let mut remaining = limit;
        let rows = hash_values.len();

        let mut from = match offset {
            AtRow { row } => row,
            MidChain { row, next } => {
                if let Some(offset) = traverse_chain(
                    &self.next,
                    row,
                    T::usize_as(next as usize),
                    &mut remaining,
                    input_indices,
                    match_indices,
                    row + 1 == rows,
                ) {
                    return Some(offset);
                }
                row + 1
            }
        };

        let one = T::usize_as(1);
        if !self.reads_ahead() {
            for (row, &hash) in (from..rows).zip(&hash_values[from..]) {
                if valid_keys.is_some_and(|valid| valid.is_null(row)) {
                    continue;
                }
                let Some(slot) = self.find(hash) else {
                    continue;
                };
                let is_last = row + 1 == rows;
                if slot.chained {
                    if let Some(offset) = traverse_chain(
                        &self.next,
                        row,
                        slot.first,
                        &mut remaining,
                        input_indices,
                        match_indices,
                        is_last,
                    ) {
                        return Some(offset);
                    }
                } else {
                    input_indices.push(row as u32);
                    match_indices.push((slot.first - one).into());
                    remaining -= 1;
                    if remaining == 0 {
                        return (!is_last).then_some(AtRow { row: row + 1 });
                    }
                }
            }
            return None;
        }

        let mut reading = [0; PROBE_ROWS];
        let mut found = [(0, T::default(), false); PROBE_ROWS];
        while from < rows {
            let reading_len =
                self.rows_reading_slots(hash_values, valid_keys, from, &mut reading);
            let mut found_len = 0;
            for &row in &reading[..reading_len] {
                if let Some(slot) = self.find(hash_values[row as usize]) {
                    if slot.chained {
                        prefetch(&self.next[(slot.first - one).as_usize()]);
                    }
                    found[found_len] = (row, slot.first, slot.chained);
                    found_len += 1;
                }
            }
            for &(row, first, chained) in &found[..found_len] {
                let row = row as usize;
                let is_last = row + 1 == rows;
                if chained {
                    if let Some(offset) = traverse_chain(
                        &self.next,
                        row,
                        first,
                        &mut remaining,
                        input_indices,
                        match_indices,
                        is_last,
                    ) {
                        return Some(offset);
                    }
                } else {
                    input_indices.push(row as u32);
                    match_indices.push((first - one).into());
                    remaining -= 1;
                    if remaining == 0 {
                        return (!is_last).then_some(AtRow { row: row + 1 });
                    }
                }
            }
            from += PROBE_ROWS;
        }
        None
    }

    /// Whether the table holds each of `hash_values`.
    pub(crate) fn contain_hashes(&self, hash_values: &[u64]) -> BooleanArray {
        if !self.reads_ahead() {
            let contained = BooleanBuffer::collect_bool(hash_values.len(), |row| {
                self.find(hash_values[row]).is_some()
            });
            return BooleanArray::new(contained, None);
        }
        let mut contained = BooleanBufferBuilder::new(hash_values.len());
        contained.append_n(hash_values.len(), false);
        let mut reading = [0; PROBE_ROWS];
        for from in (0..hash_values.len()).step_by(PROBE_ROWS) {
            let reading_len =
                self.rows_reading_slots(hash_values, None, from, &mut reading);
            for &row in &reading[..reading_len] {
                let row = row as usize;
                if self.find(hash_values[row]).is_some() {
                    contained.set_bit(row, true);
                }
            }
        }
        BooleanArray::new(contained.finish(), None)
    }

    /// Calls `f` with each distinct hash.
    pub(crate) fn for_each_hash(&self, f: &mut dyn FnMut(u64)) {
        self.groups
            .iter()
            .flatten()
            .filter(|slot| slot.first != T::default())
            .for_each(|slot| f(slot.hash));
    }

    /// The rows grouped by hash: one row of each distinct hash, and each other
    /// row with the position of its hash's row among those.
    pub(crate) fn rows_by_hash(&self) -> RowsByHash {
        let mut rows = RowsByHash::default();
        let chain = |index: T| -> Option<usize> {
            let index: u64 = index.into();
            (index != 0).then(|| index as usize - 1)
        };
        for slot in self.groups.iter().flatten() {
            let Some(first) = chain(slot.first) else {
                continue;
            };
            let owner = rows.first.len() as u32;
            rows.first.push(first as u64);
            if !slot.chained {
                continue;
            }
            let mut row = chain(self.next[first]);
            while let Some(other) = row {
                rows.others.push(other as u64);
                rows.owners.push(owner);
                row = chain(self.next[other]);
            }
        }
        rows
    }
}

/// The rows of a join hash table grouped by hash: one row of each distinct hash, and the others
/// with the position of their hash's row.
#[derive(Debug, Default)]
pub struct RowsByHash {
    /// One row of each distinct hash.
    pub first: Vec<u64>,
    /// The other rows.
    pub others: Vec<u64>,
    /// For each of the other rows, the position in `first` of its hash's row.
    pub owners: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// A table of `hashes`, added as the hash join adds them: last row first.
    fn table(hashes: &[u64]) -> JoinHashTable<u32> {
        let mut table = JoinHashTable::with_capacity(hashes.len());
        table.extend(hashes.iter().enumerate().rev(), 0);
        table
    }

    /// A table of `hashes`, added last row first by `regions` threads, as a
    /// parallel build adds them from `parts` runs of rows.
    fn table_in_regions(
        hashes: &[u64],
        regions: usize,
        parts: usize,
    ) -> JoinHashTable<u32> {
        let regions = Regions::new(hashes.len(), regions);
        let per_part = hashes.len().div_ceil(parts);
        let order: Vec<u32> = (0..hashes.len() as u32).rev().collect();
        let parts: Vec<Vec<RegionRows>> = order
            .chunks(per_part)
            .map(|rows| {
                let mut part: Vec<RegionRows> =
                    (0..regions.len()).map(|_| RegionRows::default()).collect();
                for &row in rows {
                    let hash = hashes[row as usize];
                    part[regions.of(hash)].push(row, hash);
                }
                part
            })
            .collect();
        JoinHashTable::build_in_regions(hashes.len(), &parts, &regions)
    }

    /// The region of a hash, found without dividing, is the region of the
    /// group its lookup starts at, for hashes on either side of every
    /// region's first group as for any other.
    #[test]
    fn regions_of_hashes_are_the_regions_of_their_first_groups() {
        for (rows, threads) in
            [(1, 1), (100, 3), (4_000, 16), (1 << 20, 7), (7_200_000, 16)]
        {
            let regions = Regions::new(rows, threads);
            let groups = JoinHashTable::<u32>::groups_for(rows);
            let boundaries = (1..regions.len()).flat_map(|region| {
                let start = regions.start(region) as u128;
                // The least hash whose lookup starts at the region's first group.
                let first = (start << 64).div_ceil(groups as u128) as u64;
                [first - 1, first, first + 1]
            });
            let mut x = 0x0123_4567_89ab_cdef_u64;
            let random = (0..10_000).map(move |_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            });
            for hash in boundaries.chain(random).chain([0, u64::MAX]) {
                assert_eq!(
                    regions.of(hash),
                    first_group(hash, groups) * regions.len() / groups,
                    "{rows} rows on {threads} threads, hash {hash}"
                );
            }
        }
    }

    /// Rows whose lookups start just before a region's end fill the rest of
    /// it and go on in the next region: they are placed once the regions are
    /// full, and every row is found and chained as a table built row by row
    /// finds and chains them.
    #[test]
    fn rows_past_the_end_of_a_region_are_placed_after_the_regions() {
        let rows = 4_000;
        let groups = JoinHashTable::<u32>::groups_for(rows) as u64;
        // Hashes whose lookups start in the group before the second of four
        // regions: they fill it and the groups after it.
        let boundary = groups.div_ceil(4);
        let start = (u128::from(boundary - 1) << 64) / u128::from(groups);
        let crowded = (0..rows as u64 / 4).map(|i| start as u64 + 1 + i * 3);
        // Spread hashes elsewhere, each twice so that its rows chain.
        let spread =
            (0..rows as u64 * 3 / 8).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut hashes: Vec<u64> = crowded.collect();
        for hash in spread {
            hashes.push(hash);
            hashes.push(hash);
        }
        hashes.truncate(rows);
        let serial = table(&hashes);
        for (regions, parts) in [(4, 1), (4, 3), (16, 5)] {
            let parallel = table_in_regions(&hashes, regions, parts);
            assert_eq!(parallel.len(), serial.len());
            let mut probe = hashes.clone();
            probe.extend([1, 2, u64::MAX]);
            for limit in [1, 7, 10_000] {
                assert_eq!(
                    matches(&parallel, &probe, None, limit),
                    matches(&serial, &probe, None, limit),
                    "{regions} regions, {parts} parts, limit {limit}"
                );
            }
        }
    }

    /// Every pair of a probe row of `probe` and a build row, read `limit` at a
    /// time.
    fn matches(
        table: &JoinHashTable<u32>,
        probe: &[u64],
        valid_keys: Option<&NullBuffer>,
        limit: usize,
    ) -> Vec<(u32, u64)> {
        let (mut input, mut matched) = (vec![], vec![]);
        let mut pairs = vec![];
        let mut offset = Some(AtRow { row: 0 });
        while let Some(from) = offset {
            offset = table.matched_indices_with_limit_offset(
                probe,
                valid_keys,
                limit,
                from,
                &mut input,
                &mut matched,
            );
            assert!(input.len() <= limit);
            pairs.extend(input.iter().copied().zip(matched.iter().copied()));
        }
        pairs
    }

    #[test]
    fn rows_by_hash_groups_every_row_under_one_of_its_hash() {
        let hashes = [5, 7, 5, 5, 9, 7];
        let rows = table(&hashes).rows_by_hash();
        let mut firsts: Vec<u64> =
            rows.first.iter().map(|&r| hashes[r as usize]).collect();
        firsts.sort_unstable();
        assert_eq!(firsts, vec![5, 7, 9]);
        assert_eq!(rows.others.len(), hashes.len() - 3);
        for (&other, &owner) in rows.others.iter().zip(&rows.owners) {
            assert_eq!(
                hashes[other as usize],
                hashes[rows.first[owner as usize] as usize]
            );
        }
        let mut all: Vec<u64> = rows.first.iter().chain(&rows.others).copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..hashes.len() as u64).collect::<Vec<_>>());
    }

    #[test]
    fn test_zero_bytes() {
        assert_eq!(zero_bytes(u64::MAX), 0);
        assert_eq!(zero_bytes(0), HIGH_BITS);
        assert_eq!(zero_bytes(0x0100_8000_ff00_7f01), 0x0080_0080_0080_0000);
        assert_eq!(first_slot(zero_bytes(0x0100_8000_ff00_7f01)), 2);
        assert_eq!(
            matching_tags(0x0180_0080_0101_8000, 0x80),
            0x0080_0080_0000_8000
        );
    }

    #[test]
    fn test_matches_follow_build_order() {
        let table = table(&[7, 9, 7, 7, 11]);
        assert_eq!(table.len(), 3);

        let expected = vec![
            (0, 1),
            (1, 0),
            (1, 2),
            (1, 3),
            (3, 4),
            (4, 0),
            (4, 2),
            (4, 3),
        ];
        let probe = [9, 7, 8, 11, 7];
        for limit in 1..=9 {
            assert_eq!(
                matches(&table, &probe, None, limit),
                expected,
                "limit {limit}"
            );
        }
        let (input, matched) = table.matched_indices(probe.iter().enumerate(), None);
        let pairs: Vec<_> = input.into_iter().zip(matched).collect();
        assert_eq!(pairs, expected);
    }

    #[test]
    fn test_null_probe_keys_match_nothing() {
        let table = table(&[7, 9, 7]);
        let valid_keys = NullBuffer::from(vec![false, true, true]);
        assert_eq!(
            matches(&table, &[7, 9, 7], Some(&valid_keys), 8192),
            vec![(1, 1), (2, 0), (2, 2)]
        );
    }

    #[test]
    fn test_chains_start_at_the_deleted_offset() {
        // Rows 2..6 of a stream whose rows before 2 were pruned.
        let hashes = [7, 9, 7, 7];
        let mut table = JoinHashTable::<u32>::with_capacity(hashes.len());
        let rows = hashes.iter().enumerate().map(|(row, hash)| (row + 2, hash));
        table.extend(rows, 2);

        let (input, matched) =
            table.matched_indices(std::iter::once(&7).enumerate(), Some(2));
        assert_eq!((input, matched), (vec![0, 0, 0], vec![3, 2, 0]));
    }

    #[test]
    fn test_hashes_of_one_group_spill_into_the_next() {
        // The top bits of these hashes pick the first group of a table of
        // several, and they share a tag.
        let hashes: Vec<u64> =
            (0..3 * GROUP_SLOTS as u64).map(|i| (i << 8) | 7).collect();
        let mut table = JoinHashTable::<u32>::with_capacity(4 * hashes.len());
        assert!(table.tags.len() > 3);
        table.extend(hashes.iter().enumerate(), 0);
        assert!(hashes.iter().all(|&hash| table.first_group(hash) == 0));
        assert_eq!(table.len(), hashes.len());

        let probe: Vec<u64> = (0..4 * GROUP_SLOTS as u64).map(|i| (i << 8) | 7).collect();
        let found = table.contain_hashes(&probe);
        for (row, hash) in probe.iter().enumerate() {
            assert_eq!(found.value(row), hashes.contains(hash), "hash {hash}");
        }
        let expected: Vec<_> = (0..hashes.len() as u32)
            .map(|row| (row, u64::from(row)))
            .collect();
        assert_eq!(matches(&table, &probe, None, 8192), expected);
    }

    #[test]
    fn test_hashes_wrap_past_the_last_group() {
        // The top bits of these hashes pick the last group.
        let hashes: Vec<u64> =
            (0..2 * GROUP_SLOTS as u64).map(|i| u64::MAX - i).collect();
        let table = table(&hashes);
        let last = table.tags.len() - 1;
        assert!(hashes.iter().all(|&hash| table.first_group(hash) == last));

        let found = table.contain_hashes(&hashes);
        assert_eq!(found.true_count(), hashes.len());
        assert!(!table.contain_hashes(&[u64::MAX - 100]).value(0));
    }

    #[test]
    fn test_a_shrunk_table_finds_what_it_found_in_the_groups_of_its_hashes() {
        // 400,000 rows of 1,000 hashes, which spill from group to group in
        // a table of their size, and 100 rows of 100 hashes.
        for (rows, distinct) in [(400_000u64, 1_000u64), (100, 100)] {
            let hashes: Vec<u64> = (0..rows)
                .map(|row| (row % distinct).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 7)
                .collect();
            let built = table(&hashes);
            let mut shrunk = table(&hashes);
            shrunk.shrink_to_fit();
            let groups = JoinHashTable::<u32>::groups_for(distinct as usize);
            assert_eq!(shrunk.tags.len(), groups);
            assert_eq!(shrunk.len(), built.len());
            let size = groups * (size_of::<u64>() + size_of::<[Slot<u32>; 8]>())
                + rows as usize * size_of::<u32>();
            assert_eq!(shrunk.size(), size);
            assert_eq!(built.size(), JoinHashTable::<u32>::size_for(rows as usize));
            assert_eq!(rows > distinct, shrunk.size() < built.size());

            let probe: Vec<u64> = (0..2 * distinct)
                .map(|row| row.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 7)
                .collect();
            for limit in [1, 777, 8192] {
                assert_eq!(
                    matches(&shrunk, &probe, None, limit),
                    matches(&built, &probe, None, limit)
                );
            }
            assert_eq!(shrunk.contain_hashes(&probe), built.contain_hashes(&probe));
            let (mut held, mut found) = (vec![], vec![]);
            built.for_each_hash(&mut |hash| held.push(hash));
            shrunk.for_each_hash(&mut |hash| found.push(hash));
            held.sort_unstable();
            found.sort_unstable();
            assert_eq!(found, held);
        }
    }

    #[test]
    fn test_a_large_table_prefetches() {
        let hashes: Vec<u64> = (0..800_000u64)
            .map(|row| (row % 500_000).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        let table = table(&hashes);
        assert!(table.prefetches_tags() && table.reads_ahead());
        assert_eq!(table.len(), 500_000);

        let mut distinct = vec![];
        table.for_each_hash(&mut |hash| distinct.push(hash));
        distinct.sort_unstable();
        let mut expected = hashes[..500_000].to_vec();
        expected.sort_unstable();
        assert_eq!(distinct, expected);

        // 300,000 hashes have two rows each, and 200,000 have one.
        let pairs = matches(&table, &hashes, None, 1000);
        assert_eq!(pairs.len(), 200_000 + 4 * 300_000);
        assert!(pairs.is_sorted());
        for &(probe, build) in &pairs {
            assert_eq!(hashes[probe as usize], hashes[build as usize]);
        }

        // Every other probe row has a NULL key.
        let valid_keys = NullBuffer::from_iter((0..hashes.len()).map(|row| row % 2 == 0));
        let valid_pairs = matches(&table, &hashes, Some(&valid_keys), 1000);
        let expected: Vec<_> = pairs
            .into_iter()
            .filter(|(probe, _)| probe % 2 == 0)
            .collect();
        assert_eq!(valid_pairs, expected);

        let held: HashSet<u64> = hashes.iter().copied().collect();
        let probe: Vec<u64> = (0..100_000u64).map(|row| row.wrapping_mul(31)).collect();
        let found = table.contain_hashes(&probe);
        for (row, hash) in probe.iter().enumerate() {
            assert_eq!(found.value(row), held.contains(hash));
        }
    }
}
