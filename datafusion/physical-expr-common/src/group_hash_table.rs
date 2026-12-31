// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A hash table for the maps from group keys to group indices of hash
//! aggregation, whose lookups prefetch their memory once it no longer stays in
//! cache.

use std::mem::{MaybeUninit, size_of};

use hashbrown::hash_table::HashTable;

/// Tags read at once, as one word.
const GROUP_WIDTH: usize = 8;
/// The widest control group used by hashbrown, including its SIMD backends.
const MAX_CACHED_GROUP_WIDTH: usize = 16;
/// The fewest slots of a table that holds anything.
const MIN_CAPACITY: usize = 16;
/// Tables larger than this do not stay in a core's second-level cache, which
/// its hardware threads share, so that their lookups pay for prefetching the
/// memory of lookups ahead; so do the group values that lookups compare.
pub const PREFETCH_ABOVE_BYTES: usize = 1 << 20;
/// How many lookups ahead [`GroupHashTable::prefetch_ahead`] prefetches: enough
/// to cover a memory access.
pub const PREFETCH_DISTANCE: usize = 16;

/// The lowest bit of every byte.
const LOW_BITS: u64 = 0x0101_0101_0101_0101;
/// The highest bit of every byte.
const HIGH_BITS: u64 = 0x8080_8080_8080_8080;

/// The highest bit of each byte of `word` that is zero.
#[inline]
fn zero_bytes(word: u64) -> u64 {
    !(((word & !HIGH_BITS) + !HIGH_BITS) | word) & HIGH_BITS
}

/// The tag of an empty slot: the only one with its highest bit set.
const EMPTY: u8 = 0x80;

/// The tag of `hash`: its top seven bits.
#[inline]
fn tag(hash: u64) -> u8 {
    (hash >> 57) as u8
}

/// The highest bit of each byte of `tags` that marks an empty slot.
#[inline]
fn empty_slots(tags: u64) -> u64 {
    tags & HIGH_BITS
}

/// Hints the CPU to load the cache line at `address`.
#[inline(always)]
fn prefetch<T>(address: *const T) {
    // SAFETY: a prefetch is a hint: it loads no register and cannot fault.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) address,
            options(nostack, preserves_flags, readonly)
        );
    }
    // SAFETY: as above.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!(
            "prefetcht0 [{0}]",
            in(reg) address,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

/// `len` slots, left uninitialized: the table writes a slot before it reads it.
fn uninit_slots<T>(len: usize) -> Vec<MaybeUninit<T>> {
    let mut slots = Vec::with_capacity(len);
    // SAFETY: `MaybeUninit` needs no initialization.
    unsafe { slots.set_len(len) };
    slots
}

/// An open-addressing hash table of `T`s, each found by its hash and a
/// comparison of its own.
///
/// A hash's low bits pick the slot a lookup starts at, which then reads the
/// tags of the slots from there, a word at a time, until it finds an empty
/// one. A tag is a byte of the hash kept apart from the slots, so that a
/// lookup compares only the entries whose tag matches. A lookup of a table
/// that does not stay in cache can prefetch the tag and the first slot of a
/// lookup ahead: [`Self::prefetch_ahead`]. At most seven of every eight slots
/// are full. Entries are never removed one by one, so that a lookup that
/// reaches an empty slot has found everything the table holds for its hash.
struct PrefetchingTable<T> {
    /// The tag of each slot, followed by a copy of the first
    /// [`GROUP_WIDTH`] tags, so that the tags from any slot read as one word.
    tags: Vec<u8>,
    /// The entries, initialized exactly where the tag is not [`EMPTY`].
    slots: Vec<MaybeUninit<T>>,
    /// The number of slots, a power of two, minus one.
    mask: usize,
    len: usize,
    /// The entries the table takes before it grows.
    growth_left: usize,
    /// Whether lookups pay for prefetching: see [`PREFETCH_ABOVE_BYTES`].
    prefetches: bool,
}

impl<T: Copy> PrefetchingTable<T> {
    /// A table that holds `capacity` entries without growing; one of no
    /// capacity allocates only a word of tags.
    fn with_capacity(capacity: usize) -> Self {
        let slots = Self::slots_for(capacity);
        Self {
            // A table without slots still reads one word of empty tags.
            tags: vec![EMPTY; slots + GROUP_WIDTH],
            slots: uninit_slots(slots),
            mask: slots.saturating_sub(1),
            len: 0,
            growth_left: slots / 8 * 7,
            // Include the tags, just as GroupHashTable does when it selects
            // this table. The slots alone can fill the entire cache budget.
            prefetches: Self::size_for(capacity) > PREFETCH_ABOVE_BYTES,
        }
    }

    /// The slots of a table that holds `capacity` entries.
    fn slots_for(capacity: usize) -> usize {
        if capacity == 0 {
            return 0;
        }
        capacity
            .saturating_mul(8)
            .div_ceil(7)
            .next_power_of_two()
            .max(MIN_CAPACITY)
    }

    /// The bytes a table that holds `capacity` entries takes.
    fn size_for(capacity: usize) -> usize {
        Self::slots_for(capacity) * (1 + size_of::<T>()) + GROUP_WIDTH
    }

    /// The most bytes this table takes while it grows to hold `len` entries:
    /// its last two allocations, which it holds at once while growing.
    fn size_to_hold(&self, len: usize) -> usize {
        let mut capacity = self.capacity();
        if len <= capacity {
            return self.allocated_size();
        }
        let mut previous = capacity;
        while capacity < len {
            previous = capacity;
            capacity = Self::grown(capacity);
        }
        Self::size_for(capacity) + Self::size_for(previous)
    }

    /// The capacity a table of `capacity` grows to.
    fn grown(capacity: usize) -> usize {
        (capacity * 2).max(1)
    }

    /// The bytes this table takes.
    fn allocated_size(&self) -> usize {
        self.tags.capacity() + self.slots.capacity() * size_of::<T>()
    }

    /// The most entries this table holds without growing.
    fn capacity(&self) -> usize {
        self.slots.len() / 8 * 7
    }

    fn len(&self) -> usize {
        self.len
    }

    /// The tags of the slots from `slot` on, lowest byte first.
    #[inline]
    fn tag_word(&self, slot: usize) -> u64 {
        debug_assert!(slot <= self.mask);
        // SAFETY: `slot` is at most `mask`, and the tags extend a word past it.
        u64::from_le(unsafe {
            std::ptr::read_unaligned(self.tags.as_ptr().add(slot).cast::<u64>())
        })
    }

    /// Prefetches the memory a lookup of `hash` reads first.
    #[inline]
    fn prefetch(&self, hash: u64) {
        if self.slots.is_empty() {
            return;
        }
        let slot = hash as usize & self.mask;
        prefetch(self.tags.as_ptr().wrapping_add(slot));
        prefetch(self.slots.as_ptr().wrapping_add(slot));
    }

    /// Prefetches, for the lookup of `hashes[index]`, the memory of the lookup
    /// [`PREFETCH_DISTANCE`] ahead, if the table pays for it.
    #[inline]
    fn prefetch_ahead(&self, hashes: &[u64], index: usize) {
        if self.prefetches
            && let Some(&hash) = hashes.get(index + PREFETCH_DISTANCE)
        {
            self.prefetch(hash);
        }
    }

    /// The entry of `hash` for which `eq` is true, if any.
    #[inline]
    fn find(&self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<&T> {
        // SAFETY: `find_index` returns full slots, which are initialized.
        self.find_index(hash, eq)
            .map(|index| unsafe { self.slots[index].assume_init_ref() })
    }

    /// The entry of `hash` for which `eq` is true, if any, to change.
    #[inline]
    fn find_mut(&mut self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<&mut T> {
        // SAFETY: `find_index` returns full slots, which are initialized.
        self.find_index(hash, eq)
            .map(|index| unsafe { self.slots[index].assume_init_mut() })
    }

    /// The slot of the entry of `hash` for which `eq` is true, if any.
    #[inline]
    fn find_index(&self, hash: u64, mut eq: impl FnMut(&T) -> bool) -> Option<usize> {
        let tag = tag(hash);
        let mut slot = hash as usize & self.mask;
        loop {
            let tags = self.tag_word(slot);
            let mut matches = zero_bytes(tags ^ (LOW_BITS * u64::from(tag)));
            while matches != 0 {
                let index = (slot + (matches.trailing_zeros() / 8) as usize) & self.mask;
                // SAFETY: a slot whose tag matches exists and is full.
                if eq(unsafe { self.slots.get_unchecked(index).assume_init_ref() }) {
                    return Some(index);
                }
                matches &= matches - 1;
            }
            if empty_slots(tags) != 0 {
                return None;
            }
            slot = (slot + GROUP_WIDTH) & self.mask;
        }
    }

    /// Adds `entry`, of `hash`, which the table must not hold yet; `hasher`
    /// gives the hashes of the entries the table holds when it grows.
    #[inline]
    fn insert(&mut self, hash: u64, entry: T, hasher: impl Fn(&T) -> u64) {
        if self.growth_left == 0 {
            self.grow(hasher);
        }
        self.place(hash, entry);
    }

    /// Puts `entry` into the first empty slot of a lookup of `hash`.
    #[inline]
    fn place(&mut self, hash: u64, entry: T) {
        let mut slot = hash as usize & self.mask;
        let index = loop {
            let empty = empty_slots(self.tag_word(slot));
            if empty != 0 {
                break (slot + (empty.trailing_zeros() / 8) as usize) & self.mask;
            }
            slot = (slot + GROUP_WIDTH) & self.mask;
        };
        let tag = tag(hash);
        self.tags[index] = tag;
        if index < GROUP_WIDTH {
            self.tags[self.mask + 1 + index] = tag;
        }
        self.slots[index] = MaybeUninit::new(entry);
        self.len += 1;
        self.growth_left -= 1;
    }

    /// Doubles the slots, placing the entries anew by `hasher`.
    #[cold]
    fn grow(&mut self, hasher: impl Fn(&T) -> u64) {
        let old =
            std::mem::replace(self, Self::with_capacity(Self::grown(self.capacity())));
        old.for_each(|entry| self.place(hasher(entry), *entry));
    }

    /// Calls `f` on every entry, which keeps the entries for which it returns
    /// true and may change them; `hasher` gives the hashes of those it keeps.
    fn retain(&mut self, hasher: impl Fn(&T) -> u64, mut f: impl FnMut(&mut T) -> bool) {
        let mut old =
            std::mem::replace(self, Self::with_capacity(self.capacity().min(self.len)));
        for index in 0..old.slots.len() {
            if old.tags[index] == EMPTY {
                continue;
            }
            // SAFETY: the slot is full, so it is initialized.
            let entry = unsafe { old.slots[index].assume_init_mut() };
            if f(entry) {
                let entry = *entry;
                self.place(hasher(&entry), entry);
            }
        }
    }

    /// Calls `f` on every entry, in no particular order.
    fn for_each(&self, mut f: impl FnMut(&T)) {
        for (index, entry) in self.slots.iter().enumerate() {
            if self.tags[index] != EMPTY {
                // SAFETY: the slot is full, so it is initialized.
                f(unsafe { entry.assume_init_ref() });
            }
        }
    }
}

/// A hash table of `T`s, each found by its hash and a comparison of its own,
/// for the maps from group keys to group indices.
///
/// A table that stays in cache is a hashbrown table, whose lookups are the
/// fastest there; once it grows past `PREFETCH_ABOVE_BYTES`, it moves to a
/// table whose lookups prefetch the memory of lookups ahead, so that the
/// cache misses of successive lookups overlap.
pub struct GroupHashTable<T> {
    inner: Inner<T>,
}

enum Inner<T> {
    Cached(HashTable<T>),
    Prefetching(PrefetchingTable<T>),
}

impl<T: Copy> Default for GroupHashTable<T> {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

impl<T: Copy> GroupHashTable<T> {
    /// A table that holds `capacity` entries without growing.
    pub fn with_capacity(capacity: usize) -> Self {
        let inner = if PrefetchingTable::<T>::size_for(capacity) > PREFETCH_ABOVE_BYTES {
            Inner::Prefetching(PrefetchingTable::with_capacity(capacity))
        } else {
            Inner::Cached(HashTable::with_capacity(capacity))
        };
        Self { inner }
    }

    /// The bytes this table takes.
    pub fn allocated_size(&self) -> usize {
        match &self.inner {
            Inner::Cached(table) => table.allocation_size(),
            Inner::Prefetching(table) => table.allocated_size(),
        }
    }

    /// The most bytes this table takes while it grows to hold `len` entries:
    /// its last two allocations, which it holds at once while growing.
    pub fn size_to_hold(&self, len: usize) -> usize {
        match &self.inner {
            Inner::Cached(table) if len <= table.capacity() => table.allocation_size(),
            Inner::Cached(table) => {
                Self::size_for_capacity(len)
                    + Self::size_for_capacity(len.div_ceil(2))
                        .max(table.allocation_size())
            }
            Inner::Prefetching(table) => table.size_to_hold(len),
        }
    }

    /// The bytes a table that holds `capacity` entries takes, as
    /// [`Self::with_capacity`] allocates it.
    pub fn size_for_capacity(capacity: usize) -> usize {
        let size = PrefetchingTable::<T>::size_for(capacity);
        if size <= PREFETCH_ABOVE_BYTES {
            size + MAX_CACHED_GROUP_WIDTH - GROUP_WIDTH
        } else {
            size
        }
    }

    pub fn len(&self) -> usize {
        match &self.inner {
            Inner::Cached(table) => table.len(),
            Inner::Prefetching(table) => table.len(),
        }
    }

    /// The entries the table holds without growing.
    pub fn capacity(&self) -> usize {
        match &self.inner {
            Inner::Cached(table) => table.capacity(),
            Inner::Prefetching(table) => table.capacity(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Prefetches, for the lookup of `hashes[index]`, the memory of the lookup
    /// [`PREFETCH_DISTANCE`] ahead, if the table no longer stays in cache.
    #[inline]
    pub fn prefetch_ahead(&self, hashes: &[u64], index: usize) {
        if let Inner::Prefetching(table) = &self.inner {
            table.prefetch_ahead(hashes, index);
        }
    }

    /// The entry of `hash` for which `eq` is true, if any.
    #[inline]
    pub fn find(&self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<&T> {
        match &self.inner {
            Inner::Cached(table) => table.find(hash, eq),
            Inner::Prefetching(table) => table.find(hash, eq),
        }
    }

    /// The entry of `hash` for which `eq` is true, if any, to change.
    #[inline]
    pub fn find_mut(&mut self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<&mut T> {
        match &mut self.inner {
            Inner::Cached(table) => table.find_mut(hash, eq),
            Inner::Prefetching(table) => table.find_mut(hash, eq),
        }
    }

    /// Adds `entry`, of `hash`, which the table must not hold yet; `hasher`
    /// gives the hashes of the entries the table holds when it grows.
    #[inline]
    pub fn insert(&mut self, hash: u64, entry: T, hasher: impl Fn(&T) -> u64) {
        match &mut self.inner {
            Inner::Cached(table) => {
                if table.len() == table.capacity()
                    && table.allocation_size() * 2 > PREFETCH_ABOVE_BYTES
                {
                    self.leave_cache(&hasher);
                    return self.insert(hash, entry, hasher);
                }
                table.insert_unique(hash, entry, hasher);
            }
            Inner::Prefetching(table) => table.insert(hash, entry, hasher),
        }
    }

    /// Moves the entries of a hashbrown table that would grow past
    /// [`PREFETCH_ABOVE_BYTES`] to a prefetching table of twice its capacity.
    #[cold]
    fn leave_cache(&mut self, hasher: &impl Fn(&T) -> u64) {
        let Inner::Cached(cached) = &self.inner else {
            return;
        };
        let mut table = PrefetchingTable::with_capacity(cached.capacity() * 2);
        for entry in cached.iter() {
            table.insert(hasher(entry), *entry, hasher);
        }
        self.inner = Inner::Prefetching(table);
    }

    /// Calls `f` on every entry, which keeps the entries for which it returns
    /// true and may change them; `hasher` gives the hashes of those it keeps.
    pub fn retain(&mut self, hasher: impl Fn(&T) -> u64, f: impl FnMut(&mut T) -> bool) {
        match &mut self.inner {
            Inner::Cached(table) => table.retain(f),
            Inner::Prefetching(table) => table.retain(hasher, f),
        }
    }

    /// Calls `f` on every entry, in no particular order.
    pub fn for_each(&self, mut f: impl FnMut(&T)) {
        match &self.inner {
            Inner::Cached(table) => table.iter().for_each(f),
            Inner::Prefetching(table) => table.for_each(&mut f),
        }
    }

    /// Removes every entry, keeping room for `capacity` of them.
    pub fn clear_shrink(&mut self, capacity: usize) {
        *self = Self::with_capacity(capacity);
    }

    /// Releases the room the table holds beyond its entries; `hasher` gives
    /// their hashes.
    pub fn shrink_to_fit(&mut self, hasher: impl Fn(&T) -> u64) {
        let shrunk = match &mut self.inner {
            Inner::Cached(table) => return table.shrink_to_fit(hasher),
            Inner::Prefetching(table) => {
                let mut shrunk = Self::with_capacity(table.len());
                table.for_each(|entry| shrunk.insert(hasher(entry), *entry, &hasher));
                shrunk
            }
        };
        *self = shrunk;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prefetching table of `(hash, value)` entries.
    type Table = PrefetchingTable<(u64, u64)>;

    fn hash_of(entry: &(u64, u64)) -> u64 {
        entry.0
    }

    fn insert(table: &mut Table, hash: u64, value: u64) {
        table.insert(hash, (hash, value), hash_of);
    }

    fn get(table: &Table, hash: u64, value: u64) -> Option<(u64, u64)> {
        table.find(hash, |entry| *entry == (hash, value)).copied()
    }

    #[test]
    fn test_zero_bytes() {
        assert_eq!(zero_bytes(u64::MAX), 0);
        assert_eq!(zero_bytes(0), HIGH_BITS);
        assert_eq!(zero_bytes(0xff00_ff00_ff00_ff00), 0x0080_0080_0080_0080);
    }

    #[test]
    fn test_entries_are_found_after_growing() {
        let mut table = Table::with_capacity(0);
        let hashes: Vec<u64> = (0..10_000u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        for (value, &hash) in hashes.iter().enumerate() {
            insert(&mut table, hash, value as u64);
        }
        assert_eq!(table.len(), hashes.len());
        assert!(table.capacity() >= hashes.len());
        for (value, &hash) in hashes.iter().enumerate() {
            assert_eq!(get(&table, hash, value as u64), Some((hash, value as u64)));
            assert_eq!(get(&table, hash, value as u64 + 1), None);
        }
    }

    #[test]
    fn test_a_large_table_prefetches_and_finds_its_entries() {
        let hashes: Vec<u64> = (0..400_000u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let mut table = Table::with_capacity(0);
        for (index, &hash) in hashes.iter().enumerate() {
            table.prefetch_ahead(&hashes, index);
            if get(&table, hash, index as u64).is_none() {
                insert(&mut table, hash, index as u64);
            }
        }
        assert!(table.prefetches);
        for (index, &hash) in hashes.iter().enumerate() {
            table.prefetch_ahead(&hashes, index);
            assert_eq!(get(&table, hash, index as u64), Some((hash, index as u64)));
        }
    }

    #[test]
    fn test_equal_hashes_are_told_apart_by_their_entries() {
        let mut table = Table::with_capacity(0);
        for value in 0..100 {
            insert(&mut table, 42, value);
        }
        for value in 0..100 {
            assert_eq!(get(&table, 42, value), Some((42, value)));
        }
        assert_eq!(get(&table, 42, 100), None);
        assert_eq!(get(&table, 43, 0), None);
    }

    #[test]
    fn test_lookups_wrap_past_the_last_slot() {
        let mut table = Table::with_capacity(8);
        let last = table.mask as u64;
        for value in 0..10 {
            insert(&mut table, last, value);
        }
        for value in 0..10 {
            assert_eq!(get(&table, last, value), Some((last, value)));
        }
        assert_eq!(get(&table, 0, 0), None);
    }

    #[test]
    fn test_retain_keeps_and_changes_entries() {
        let mut table = Table::with_capacity(0);
        for value in 0..1000u64 {
            insert(&mut table, value.wrapping_mul(0x9e37_79b9_7f4a_7c15), value);
        }
        table.retain(hash_of, |entry| {
            entry.1 += 1;
            entry.1 % 2 == 0
        });
        assert_eq!(table.len(), 500);
        for value in 0..1000u64 {
            let hash = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let expected = ((value + 1) % 2 == 0).then_some((hash, value + 1));
            assert_eq!(get(&table, hash, value + 1), expected);
        }
    }

    #[test]
    fn test_size_for_matches_allocated_size() {
        for capacity in [0, 1, 14, 15, 1000] {
            let table = Table::with_capacity(capacity);
            assert_eq!(table.allocated_size(), Table::size_for(capacity));
            assert!(table.capacity() >= capacity);
        }
        assert_eq!(Table::with_capacity(0).allocated_size(), GROUP_WIDTH);
    }

    #[test]
    fn prefetch_when_tags_push_the_table_past_the_cache_budget() {
        type Entry = (u32, u32);
        let slots = PREFETCH_ABOVE_BYTES / size_of::<Entry>();
        let capacity = slots / 8 * 7;
        let table = PrefetchingTable::<Entry>::with_capacity(capacity);
        assert_eq!(table.slots.len() * size_of::<Entry>(), PREFETCH_ABOVE_BYTES);
        assert!(table.allocated_size() > PREFETCH_ABOVE_BYTES);
        assert!(table.prefetches);
        let smaller = PrefetchingTable::<Entry>::with_capacity(capacity / 2);
        assert!(!smaller.prefetches);
    }

    #[test]
    fn test_size_to_hold_covers_the_growth() {
        let mut table = Table::with_capacity(0);
        for target in [1, 100, 1000, 10_000] {
            let expected = table.size_to_hold(target);
            let mut peak = table.allocated_size();
            while table.len() < target {
                let before = table.allocated_size();
                let hash = (table.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                insert(&mut table, hash, 0);
                if table.allocated_size() != before {
                    peak = peak.max(before + table.allocated_size());
                }
            }
            assert!(peak <= expected, "{peak} > {expected} for {target}");
            assert_eq!(table.size_to_hold(table.len()), table.allocated_size());
        }
    }

    #[test]
    fn test_an_empty_table_finds_nothing() {
        let table = Table::with_capacity(0);
        table.prefetch(7);
        assert_eq!(get(&table, 7, 0), None);
        assert!(!table.prefetches);
    }

    /// A table of `(hash, value)` entries.
    type Group = GroupHashTable<(u64, u64)>;

    fn hashes(count: u64) -> Vec<u64> {
        (0..count)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect()
    }

    #[test]
    fn test_a_table_leaves_the_cache_once_and_keeps_its_entries() {
        let hashes = hashes(400_000);
        let mut table = Group::with_capacity(0);
        assert_eq!(table.allocated_size(), 0);
        let mut peak = 0;
        let expected = table.size_to_hold(hashes.len());
        for (index, &hash) in hashes.iter().enumerate() {
            table.prefetch_ahead(&hashes, index);
            let before = table.allocated_size();
            table.insert(hash, (hash, index as u64), |entry| entry.0);
            if table.allocated_size() != before {
                peak = peak.max(before + table.allocated_size());
            }
        }
        assert!(matches!(table.inner, Inner::Prefetching(_)));
        assert!(peak <= expected, "{peak} > {expected}");
        assert_eq!(table.len(), hashes.len());
        for (index, &hash) in hashes.iter().enumerate() {
            let entry = (hash, index as u64);
            assert_eq!(table.find(hash, |e| *e == entry), Some(&entry));
        }
    }

    #[test]
    fn test_a_small_table_stays_in_cache() {
        let mut table = Group::with_capacity(0);
        for (index, hash) in hashes(1000).into_iter().enumerate() {
            table.insert(hash, (hash, index as u64), |entry| entry.0);
        }
        assert!(matches!(table.inner, Inner::Cached(_)));
        assert!(Group::with_capacity(1 << 20).allocated_size() > PREFETCH_ABOVE_BYTES);
        assert!(matches!(
            Group::with_capacity(1 << 20).inner,
            Inner::Prefetching(_)
        ));
    }

    #[test]
    fn test_group_size_to_hold_covers_growth_in_both_backends() {
        let mut cached_growth = false;
        let mut transition = false;
        let mut prefetching_growth = false;
        for capacity in [0, 14, 1000, 114_688, 229_376] {
            for target in [
                0, 1, 3, 4, 7, 8, 14, 15, 28, 29, 56, 57, 112, 113, 1000, 58_000,
                114_688, 114_689, 229_376, 229_377, 400_000,
            ] {
                let mut table = Group::with_capacity(capacity);
                let expected = table.size_to_hold(target);
                let mut peak = table.allocated_size();
                while table.len() < target {
                    let before = table.allocated_size();
                    let was_cached = matches!(table.inner, Inner::Cached(_));
                    let hash = (table.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    table.insert(hash, (hash, 0), hash_of);
                    if table.allocated_size() > before {
                        peak = peak.max(before + table.allocated_size());
                        let is_cached = matches!(table.inner, Inner::Cached(_));
                        cached_growth |= was_cached && is_cached;
                        transition |= was_cached && !is_cached;
                        prefetching_growth |= !was_cached;
                    }
                }
                assert!(
                    peak <= expected,
                    "{peak} > {expected} for target {target}, initial capacity {capacity}"
                );
                assert_eq!(table.size_to_hold(table.len()), table.allocated_size());
            }
        }
        assert!(cached_growth);
        assert!(transition);
        assert!(prefetching_growth);
    }

    #[test]
    fn test_retain_and_clear_shrink_in_either_table() {
        for count in [1000, 400_000] {
            let mut table = Group::with_capacity(0);
            for (index, hash) in hashes(count).into_iter().enumerate() {
                table.insert(hash, (hash, index as u64), |entry| entry.0);
            }
            table.retain(
                |entry| entry.0,
                |entry| {
                    entry.1 += 1;
                    entry.1 % 2 == 0
                },
            );
            assert_eq!(table.len(), count as usize / 2);
            for (index, hash) in hashes(count).into_iter().enumerate() {
                let value = index as u64 + 1;
                let expected = value.is_multiple_of(2).then_some((hash, value));
                assert_eq!(table.find(hash, |e| *e == (hash, value)).copied(), expected);
            }
            table.clear_shrink(4);
            assert!(table.is_empty());
            assert!(matches!(table.inner, Inner::Cached(_)));
        }
    }
}
