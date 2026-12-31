// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Grouped `COUNT(DISTINCT)`: [`GroupsAccumulator`]s that keep the distinct
//! values of all groups in one hash table.
//!
//! # Design
//!
//! An aggregate with group keys runs one [`GroupsAccumulator`] for all of its
//! groups. A distinct count needs the set of values of each group. A set for
//! each group costs an allocation, a growth sequence and a table header for
//! each group, and a batch must first be split by group; with many groups
//! that is most of the work. The accumulators here keep one table of
//! `(group, value)` pairs instead ([`GroupPairs`]), and the count of a
//! group is the number of pairs added for it, kept as they are added.
//!
//! * Fixed-width values ([`PrimitiveDistinctCountGroupsAccumulator`]) are
//!   stored in the pair itself, as their bits. Floating-point values are
//!   distinct when their bits are, as in the accumulators without groups.
//! * Integers ([`IntegerDistinctCountGroupsAccumulator`]) keep the hash set
//!   of pairs or per-group sets. For integers up to 32 bits, a sparse first
//!   batch can select one inline value per group with additional pairs in a hash set.
//! * Byte values ([`BytesDistinctCountGroupsAccumulator`]: strings, binary,
//!   their view and fixed-size forms, and dictionaries of them) are interned
//!   first ([`Interner`]): each distinct value is stored once, whatever the
//!   number of groups it occurs in, and is given a 32-bit id. A value holds
//!   the first group it was seen in; only its other groups are pairs, of
//!   eight bytes. Values are compared as bytes, so the count is exact; a
//!   hash only chooses where to look.
//! * Nested values ([`RowDistinctCountGroupsAccumulator`]) are interned as
//!   rows of the row format.
//! * Booleans ([`BooleanDistinctCountGroupsAccumulator`]) take two bits for
//!   each group.
//!
//! # Memory
//!
//! The tables of a large aggregate are far larger than the caches, and a
//! probe of one waits for memory. Three things keep the waits few and let
//! them overlap:
//!
//! * The tables are open-addressing tables with linear probing, at most five
//!   eighths full, so a probe ends within a cache line or two.
//! * Four byte-value records fit in 64 bytes. Each holds its first group
//!   and either the value itself (up to eight bytes) or its location in an
//!   arena. The table slot holds the hash bits used to filter candidates.
//! * A batch is taken [`BLOCK`] rows at a time: the lines the rows will read
//!   are asked for (prefetched) before the rows are looked up.
//!
//! # State
//!
//! The intermediate state is the one of the accumulators without groups: a
//! list of the distinct values of each group. A plan may therefore mix the
//! two kinds between its partial and final stages.
//!
//! # Limits
//!
//! An accumulator holds at most 2^32 - 1 groups and 2^32 - 2 distinct byte
//! values at a time, and a state of at most 2^31 - 1 values, the most a list
//! array holds; past them it returns an error.

use std::fmt::Debug;
use std::hash::{BuildHasher, Hash};
use std::mem::{size_of, take};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, BooleanBufferBuilder,
    FixedSizeBinaryArray, GenericByteArray, GenericByteViewArray, Int64Array,
    LargeBinaryArray, ListArray, PrimitiveArray,
};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::compute::{cast, filter};
use arrow::datatypes::{
    ArrowNativeType, BinaryType, BinaryViewType, ByteArrayType, ByteViewType, DataType,
    Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Field, Float16Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, IntervalDayTime, IntervalDayTimeType,
    IntervalMonthDayNano, IntervalMonthDayNanoType, IntervalUnit, IntervalYearMonthType,
    LargeBinaryType, LargeUtf8Type, StringViewType, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimeUnit,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type, Utf8Type, i256,
};
use arrow::row::{RowConverter, SortField};
use datafusion_common::hash_utils::RandomState;
use datafusion_common::{
    Result, exec_datafusion_err, internal_datafusion_err, internal_err,
};
use datafusion_expr_common::groups_accumulator::{
    EmitTo, GroupSelection, GroupsAccumulator,
};

mod sparse_integers;
use sparse_integers::AdaptiveIntegerGroups;

/// Multipliers of the hash functions: odd 64-bit constants.
const K0: u64 = 0x9E37_79B9_7F4A_7C15;
const K1: u64 = 0xD6E8_FEB8_6659_FD93;
const K2: u64 = 0xA076_1D64_78BD_642F;

/// The 128-bit product of two words, folded to 64 bits: every bit of the
/// result depends on every bit of both words.
#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let product = (a as u128).wrapping_mul(b as u128);
    (product as u64) ^ ((product >> 64) as u64)
}

/// A value as a pair table stores it beside its group: an integer or an
/// array of integers, of which memory of zeros is a value.
///
/// # Safety
///
/// Memory of zeros must be a value of the type.
pub unsafe trait PairKey:
    Copy + Eq + Default + Send + Sync + Debug + 'static
{
    /// The hash of the pair of `group` and this value.
    fn pair_hash(self, group: u32) -> u64;
}

macro_rules! pair_key_32 {
    ($($t:ty => $unsigned:ty),*) => {$(
        unsafe impl PairKey for $t {
            #[inline(always)]
            fn pair_hash(self, group: u32) -> u64 {
                fold((((group as u64) << 32) | (self as $unsigned as u64)) ^ K0, K1)
            }
        }
    )*};
}
pair_key_32!(i8 => u8, i16 => u16, i32 => u32, u8 => u8, u16 => u16, u32 => u32);

macro_rules! pair_key_64 {
    ($($t:ty),*) => {$(
        unsafe impl PairKey for $t {
            #[inline(always)]
            fn pair_hash(self, group: u32) -> u64 {
                fold(fold((self as u64) ^ K0, K1) ^ (group as u64), K2)
            }
        }
    )*};
}
pair_key_64!(i64, u64);

unsafe impl<const N: usize> PairKey for [u64; N]
where
    [u64; N]: Default,
{
    #[inline(always)]
    fn pair_hash(self, group: u32) -> u64 {
        let mut hash = K0;
        for word in self {
            hash = fold(hash ^ word, K1);
        }
        fold(hash ^ (group as u64), K2)
    }
}

/// Reads the cache line of `pointer` ahead of its use. The tables of an
/// accumulator outgrow the caches, and a probe of one waits for memory; a
/// batch asks for the lines of its rows before it probes for them, so the
/// waits of many rows overlap.
#[inline(always)]
fn prefetch<T>(pointer: *const T) {
    // SAFETY: a prefetch reads nothing and faults on no address.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch(pointer.cast::<i8>(), _MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{pointer}]",
            pointer = in(reg) pointer,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = pointer;
}

/// The rows a batch is taken in at a time: their lines are asked for, then
/// they are probed.
const BLOCK: usize = 256;
/// The slots from which a table is past the caches of a core, and probes of
/// it are prefetched.
const PREFETCHED_SLOTS: usize = 1 << 15;
/// The group of a value without one. No group has this index.
const NO_GROUP: u32 = u32::MAX;
/// The slots of a table that is not empty; a power of two, as all sizes are.
const FIRST_SLOTS: usize = 64;

/// Whether a table of `slots` slots is too full for one more of `len`
/// entries: a table is at most five eighths full, where a linear probe
/// still ends within a cache line or two.
#[inline(always)]
fn is_full(len: usize, slots: usize) -> bool {
    (len + 1) * 8 > slots * 5
}

/// A table of `slots` empty slots: memory of zeros from the allocator, which
/// has such memory without writing it.
fn empty_slots<K: PairKey>(slots: usize) -> Vec<(u32, K)> {
    let layout = std::alloc::Layout::array::<(u32, K)>(slots)
        .expect("a table within the address space");
    if layout.size() == 0 {
        return Vec::new();
    }
    // SAFETY: the memory is allocated for `slots` slots with the layout a
    // vector frees them with, and zeros are a slot: a group of zero and a
    // key of zeros, which every `PairKey` is a value of.
    unsafe {
        let pointer = std::alloc::alloc_zeroed(layout);
        if pointer.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(pointer.cast(), slots))
            .into_vec()
    }
}

/// The distinct `(group, value)` pairs of an accumulator and the number of
/// pairs of each group.
///
/// The pairs are in an open-addressing table with linear probing: a pair is
/// at the slot of its hash or in the first empty slot after it. Pairs are
/// only removed when groups are emitted, which rebuilds the table.
#[derive(Debug)]
struct GroupPairs<K: PairKey> {
    /// A power of two of slots, or none. A slot holds the group of its pair
    /// plus one, or zero if it is empty: a table of empty slots is memory
    /// of zeros, which is not written until pairs are.
    slots: Vec<(u32, K)>,
    /// The number of pairs.
    len: usize,
    /// For each group, the number of its pairs.
    counts: Vec<i64>,
}

impl<K: PairKey> Default for GroupPairs<K> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            counts: Vec::new(),
        }
    }
}

impl<K: PairKey> GroupPairs<K> {
    /// Makes room for the counts of `total_num_groups` groups.
    fn resize(&mut self, total_num_groups: usize) -> Result<()> {
        if total_num_groups > NO_GROUP as usize {
            return Err(exec_datafusion_err!(
                "COUNT(DISTINCT) holds at most {NO_GROUP} groups at a time"
            ));
        }
        if self.counts.len() < total_num_groups {
            self.counts.resize(total_num_groups, 0);
        }
        Ok(())
    }

    /// Whether probes are prefetched: the table is past the caches.
    #[inline(always)]
    fn is_large(&self) -> bool {
        self.slots.len() >= PREFETCHED_SLOTS
    }

    /// Asks for the slot of a pair of `hash`.
    #[inline(always)]
    fn prefetch(&self, hash: u64) {
        let index = hash as usize & self.slots.len().wrapping_sub(1);
        prefetch(self.slots.as_ptr().wrapping_add(index));
    }

    /// Adds the pair of `group` and `key`, of hash `hash`, if it is new.
    #[inline(always)]
    fn insert(&mut self, group: u32, key: K, hash: u64) {
        if is_full(self.len, self.slots.len()) {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut index = hash as usize & mask;
        let pair = (group + 1, key);
        loop {
            // SAFETY: the index is masked to the slots.
            let slot = unsafe { self.slots.get_unchecked_mut(index) };
            if slot.0 == 0 {
                *slot = pair;
                self.len += 1;
                self.counts[group as usize] += 1;
                return;
            }
            if *slot == pair {
                return;
            }
            index = (index + 1) & mask;
        }
    }

    /// The pairs, in no order.
    fn pairs(&self) -> impl Iterator<Item = (u32, K)> + '_ {
        self.slots
            .iter()
            .filter(|slot| slot.0 != 0)
            .map(|&(group, key)| (group - 1, key))
    }

    /// Adds the pairs of `groups` and `keys`.
    #[inline(always)]
    fn insert_block(&mut self, groups: &[u32], keys: &[K]) {
        debug_assert!(groups.len() <= BLOCK && groups.len() == keys.len());
        let mut hashes = [0u64; BLOCK];
        let large = self.is_large();
        for (hash, (&group, &key)) in hashes.iter_mut().zip(groups.iter().zip(keys)) {
            *hash = key.pair_hash(group);
            if large {
                self.prefetch(*hash);
            }
        }
        for (&hash, (&group, &key)) in hashes.iter().zip(groups.iter().zip(keys)) {
            self.insert(group, key, hash);
        }
    }

    /// Makes the slots four times as many while they are few, and twice as
    /// many after: a table is filled again each time it grows.
    #[cold]
    fn grow(&mut self) {
        let factor = if self.slots.len() < PREFETCHED_SLOTS {
            4
        } else {
            2
        };
        let slots = (self.slots.len() * factor).max(FIRST_SLOTS);
        let old = take(&mut self.slots);
        self.rebuild(
            slots,
            old.into_iter()
                .filter(|slot| slot.0 != 0)
                .map(|(group, key)| (group - 1, key)),
        );
    }

    /// Makes the table one of `slots` slots that holds `pairs`, which are
    /// distinct and fill it no more than a table may be.
    fn rebuild(&mut self, slots: usize, pairs: impl Iterator<Item = (u32, K)>) {
        debug_assert!(slots.is_power_of_two());
        self.slots = empty_slots(slots);
        self.len = 0;
        let mask = slots - 1;
        // The slots of a run of pairs are asked for, then filled.
        let mut run = [(0, K::default(), 0usize); 64];
        let mut filled = 0;
        let place = |slots: &mut [(u32, K)], run: &[(u32, K, usize)]| {
            for &(group, key, index) in run {
                let mut index = index;
                // SAFETY: the index is masked to the slots.
                unsafe {
                    while slots.get_unchecked(index).0 != 0 {
                        index = (index + 1) & mask;
                    }
                    *slots.get_unchecked_mut(index) = (group + 1, key);
                }
            }
        };
        for (group, key) in pairs {
            let index = key.pair_hash(group) as usize & mask;
            prefetch(self.slots.as_ptr().wrapping_add(index));
            run[filled] = (group, key, index);
            filled += 1;
            self.len += 1;
            if filled == run.len() {
                place(&mut self.slots, &run);
                filled = 0;
            }
        }
        place(&mut self.slots, &run[..filled]);
        debug_assert!(!is_full(self.len.saturating_sub(1), slots));
    }

    /// The slots of a table that holds `len` pairs.
    fn slots_for(len: usize) -> usize {
        let mut slots = FIRST_SLOTS;
        while is_full(len, slots) {
            slots *= 2;
        }
        slots
    }

    /// The number of groups `emit_to` emits.
    fn emitted(&self, emit_to: EmitTo) -> usize {
        match emit_to {
            EmitTo::All => self.counts.len(),
            EmitTo::First(n) => n.min(self.counts.len()),
        }
    }

    /// Removes the pairs of the emitted groups and renumbers the groups that
    /// remain. Returns the counts of the emitted groups.
    fn take_counts(&mut self, emit_to: EmitTo) -> Vec<i64> {
        let emitted = self.emitted(emit_to);
        if emitted == self.counts.len() {
            self.slots = Vec::new();
            self.len = 0;
            return take(&mut self.counts);
        }
        let counts: Vec<i64> = self.counts.drain(..emitted).collect();
        let removed: i64 = counts.iter().sum();
        let emitted = emitted as u32;
        self.retain_map(self.len - removed as usize, |group, key| {
            (group >= emitted).then(|| (group - emitted, key))
        });
        counts
    }

    /// Removes the pairs of the emitted groups and renumbers the groups that
    /// remain. Returns the list offsets of the emitted groups and, at them,
    /// the values of each group.
    fn take_values(&mut self, emit_to: EmitTo) -> Result<(OffsetBuffer<i32>, Vec<K>)> {
        let emitted = self.emitted(emit_to);
        let offsets = list_offsets(&self.counts[..emitted])?;
        let total = offsets[emitted] as usize;
        let mut values = vec![K::default(); total];
        let mut cursors = offsets[..emitted].to_vec();
        let emitted_groups = emitted as u32;
        self.retain_map(self.len - total, |group, key| {
            if group >= emitted_groups {
                return Some((group - emitted_groups, key));
            }
            let cursor = &mut cursors[group as usize];
            values[*cursor as usize] = key;
            *cursor += 1;
            None
        });
        self.counts.drain(..emitted);
        if self.counts.is_empty() {
            self.counts = Vec::new();
        }
        // SAFETY: the offsets are running sums of non-negative counts.
        let offsets = unsafe { OffsetBuffer::new_unchecked(ScalarBuffer::from(offsets)) };
        Ok((offsets, values))
    }

    /// Replaces each pair with `pair(group, value)`, or removes it for
    /// `None`. The pairs kept are distinct, and about `len`.
    fn retain_map(
        &mut self,
        len: usize,
        mut pair: impl FnMut(u32, K) -> Option<(u32, K)>,
    ) {
        let old = take(&mut self.slots);
        let kept = old
            .into_iter()
            .filter(|slot| slot.0 != 0)
            .filter_map(|(group, key)| pair(group - 1, key));
        self.rebuild(Self::slots_for(len), kept);
        if self.len == 0 {
            self.slots = Vec::new();
        }
    }

    fn size(&self) -> usize {
        self.slots.capacity() * size_of::<(u32, K)>()
            + self.counts.capacity() * size_of::<i64>()
    }
}

/// The offsets of the lists of groups of `counts` values each.
fn list_offsets(counts: &[i64]) -> Result<Vec<i32>> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut total = 0i64;
    offsets.push(0i32);
    for count in counts {
        total += count;
        offsets.push(total as i32);
    }
    if total > i32::MAX as i64 {
        return Err(exec_datafusion_err!(
            "COUNT(DISTINCT) state of {total} values exceeds the {} of a list array",
            i32::MAX
        ));
    }
    Ok(offsets)
}

/// The rows of a batch an aggregate counts: those that are not null and that
/// its filter passes. `None` for every row.
fn counted_rows(
    nulls: Option<&NullBuffer>,
    opt_filter: Option<&BooleanArray>,
) -> Option<BooleanBuffer> {
    let nulls = nulls
        .filter(|nulls| nulls.null_count() > 0)
        .map(NullBuffer::inner);
    let passed = opt_filter.map(|filter| match filter.nulls() {
        Some(valid) => filter.values() & valid.inner(),
        None => filter.values().clone(),
    });
    match (nulls, passed) {
        (None, None) => None,
        (Some(nulls), None) => Some(nulls.clone()),
        (None, Some(passed)) => Some(passed),
        (Some(nulls), Some(passed)) => Some(nulls & &passed),
    }
}

/// Calls `row` for each of the `len` rows of a batch that `counted` keeps.
#[inline(always)]
fn for_each_counted(
    len: usize,
    counted: Option<&BooleanBuffer>,
    mut row: impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    match counted {
        None => (0..len).try_for_each(&mut row),
        Some(counted) => counted.set_indices().try_for_each(&mut row),
    }
}

/// The state of a batch whose every row is a group of its own: for each row
/// a list of its value, or an empty list for a row that is not counted.
fn single_value_lists(
    values: &ArrayRef,
    opt_filter: Option<&BooleanArray>,
) -> Result<ArrayRef> {
    let values = match values.data_type() {
        DataType::Dictionary(_, value_type) => cast(values, value_type)?,
        _ => Arc::clone(values),
    };
    let counted = counted_rows(values.logical_nulls().as_ref(), opt_filter);
    let (offsets, values) = match counted {
        None => (
            OffsetBuffer::from_lengths(std::iter::repeat_n(1, values.len())),
            values,
        ),
        Some(counted) => {
            let offsets = OffsetBuffer::from_lengths(
                counted.iter().map(|counted| counted as usize),
            );
            let counted = BooleanArray::new(counted, None);
            (offsets, filter(&values, &counted)?)
        }
    };
    let field = Field::new_list_field(values.data_type().clone(), true);
    Ok(Arc::new(ListArray::try_new(
        Arc::new(field),
        offsets,
        values,
        None,
    )?))
}

/// The lists of a state array and the rows of their values.
fn state_lists(values: &[ArrayRef]) -> Result<&ListArray> {
    match values {
        [states] => states.as_list_opt::<i32>().ok_or_else(|| {
            internal_datafusion_err!(
                "COUNT(DISTINCT) state is a list, not {}",
                states.data_type()
            )
        }),
        _ => internal_err!("COUNT(DISTINCT) has one state array"),
    }
}

/// Calls `block(rows, groups)` for the rows of a batch that `counted` keeps
/// and their groups, [`BLOCK`] at a time.
#[inline(always)]
fn for_each_block(
    group_indices: &[usize],
    counted: Option<&BooleanBuffer>,
    mut block: impl FnMut(&[usize], &[u32]) -> Result<()>,
) -> Result<()> {
    let mut rows = [0usize; BLOCK];
    let mut groups = [0u32; BLOCK];
    match counted {
        None => {
            let mut start = 0;
            for chunk in group_indices.chunks(BLOCK) {
                for (at, &group) in chunk.iter().enumerate() {
                    rows[at] = start + at;
                    groups[at] = group as u32;
                }
                block(&rows[..chunk.len()], &groups[..chunk.len()])?;
                start += chunk.len();
            }
        }
        Some(counted) => {
            let mut filled = 0;
            for row in counted.set_indices() {
                rows[filled] = row;
                groups[filled] = group_indices[row] as u32;
                filled += 1;
                if filled == BLOCK {
                    block(&rows, &groups)?;
                    filled = 0;
                }
            }
            if filled > 0 {
                block(&rows[..filled], &groups[..filled])?;
            }
        }
    }
    Ok(())
}

/// Calls `block(rows of the list values, groups)` for the values of the
/// lists of a state array that are not null, [`BLOCK`] at a time.
#[inline(always)]
fn for_each_state_block(
    lists: &ListArray,
    group_indices: &[usize],
    mut block: impl FnMut(&[usize], &[u32]) -> Result<()>,
) -> Result<()> {
    let offsets = lists.value_offsets();
    let value_nulls = lists.values().logical_nulls();
    let value_nulls = value_nulls.as_ref().filter(|nulls| nulls.null_count() > 0);
    let list_nulls = lists.nulls().filter(|nulls| nulls.null_count() > 0);
    let mut rows = [0usize; BLOCK];
    let mut groups = [0u32; BLOCK];
    let mut filled = 0;
    for (row, &group) in group_indices.iter().enumerate() {
        if list_nulls.is_some_and(|nulls| nulls.is_null(row)) {
            continue;
        }
        for index in offsets[row] as usize..offsets[row + 1] as usize {
            if value_nulls.is_some_and(|nulls| nulls.is_null(index)) {
                continue;
            }
            rows[filled] = index;
            groups[filled] = group as u32;
            filled += 1;
            if filled == BLOCK {
                block(&rows, &groups)?;
                filled = 0;
            }
        }
    }
    if filled > 0 {
        block(&rows[..filled], &groups[..filled])?;
    }
    Ok(())
}

/// Calls `value(group, row of the list values)` for every value of the lists
/// of a state array that is not null.
#[inline(always)]
fn for_each_state_value(
    lists: &ListArray,
    group_indices: &[usize],
    mut value: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    for_each_state_block(lists, group_indices, |rows, groups| {
        for (&row, &group) in rows.iter().zip(groups) {
            value(group as usize, row)?;
        }
        Ok(())
    })
}

fn list_of(offsets: OffsetBuffer<i32>, values: ArrayRef) -> Result<ArrayRef> {
    let field = Field::new_list_field(values.data_type().clone(), true);
    Ok(Arc::new(ListArray::try_new(
        Arc::new(field),
        offsets,
        values,
        None,
    )?))
}

/// A fixed-width value and the bits a pair table keeps of it. Values are
/// distinct when their bits are.
pub trait DistinctNative: ArrowNativeType {
    type Key: PairKey;

    fn to_key(self) -> Self::Key;

    fn from_key(key: Self::Key) -> Self;
}

macro_rules! distinct_native_integer {
    ($($t:ty),*) => {$(
        impl DistinctNative for $t {
            type Key = $t;

            #[inline(always)]
            fn to_key(self) -> $t {
                self
            }

            #[inline(always)]
            fn from_key(key: $t) -> $t {
                key
            }
        }
    )*};
}
distinct_native_integer!(i8, i16, i32, i64, u8, u16, u32, u64);

macro_rules! distinct_native_float {
    ($($t:ty => $bits:ty),*) => {$(
        impl DistinctNative for $t {
            type Key = $bits;

            /// Equal under SQL equality, as grouping compares floats: -0.0 as
            /// +0.0 and every NaN as the canonical NaN.
            #[inline(always)]
            fn to_key(self) -> $bits {
                datafusion_common::float_semantics::canonical_float(self).to_bits()
            }

            #[inline(always)]
            fn from_key(key: $bits) -> Self {
                <$t>::from_bits(key)
            }
        }
    )*};
}
distinct_native_float!(
    half::f16 => u16,
    f32 => u32,
    f64 => u64
);

impl DistinctNative for i128 {
    type Key = [u64; 2];

    #[inline(always)]
    fn to_key(self) -> [u64; 2] {
        [self as u64, (self >> 64) as u64]
    }

    #[inline(always)]
    fn from_key(key: [u64; 2]) -> Self {
        (((key[1] as u128) << 64) | key[0] as u128) as i128
    }
}

impl DistinctNative for i256 {
    type Key = [u64; 4];

    #[inline(always)]
    fn to_key(self) -> [u64; 4] {
        let (low, high) = self.to_parts();
        [
            low as u64,
            (low >> 64) as u64,
            high as u64,
            (high >> 64) as u64,
        ]
    }

    #[inline(always)]
    fn from_key(key: [u64; 4]) -> Self {
        i256::from_parts(
            ((key[1] as u128) << 64) | key[0] as u128,
            (((key[3] as u128) << 64) | key[2] as u128) as i128,
        )
    }
}

impl DistinctNative for IntervalDayTime {
    type Key = u64;

    #[inline(always)]
    fn to_key(self) -> u64 {
        ((self.days as u32 as u64) << 32) | self.milliseconds as u32 as u64
    }

    #[inline(always)]
    fn from_key(key: u64) -> Self {
        IntervalDayTime::new((key >> 32) as u32 as i32, key as u32 as i32)
    }
}

impl DistinctNative for IntervalMonthDayNano {
    type Key = [u64; 2];

    #[inline(always)]
    fn to_key(self) -> [u64; 2] {
        [
            ((self.months as u32 as u64) << 32) | self.days as u32 as u64,
            self.nanoseconds as u64,
        ]
    }

    #[inline(always)]
    fn from_key(key: [u64; 2]) -> Self {
        IntervalMonthDayNano::new(
            (key[0] >> 32) as u32 as i32,
            key[0] as u32 as i32,
            key[1] as i64,
        )
    }
}

/// Grouped `COUNT(DISTINCT)` of fixed-width values: integers, floating-point
/// numbers, decimals, dates, times, timestamps, durations and intervals.
#[derive(Debug)]
pub struct PrimitiveDistinctCountGroupsAccumulator<T: ArrowPrimitiveType>
where
    T::Native: DistinctNative,
{
    pairs: GroupPairs<<T::Native as DistinctNative>::Key>,
    data_type: DataType,
}

impl<T: ArrowPrimitiveType> PrimitiveDistinctCountGroupsAccumulator<T>
where
    T::Native: DistinctNative,
{
    /// The accumulator of values of `data_type`, a type of `T`.
    pub fn new(data_type: &DataType) -> Self {
        Self {
            pairs: GroupPairs::default(),
            data_type: data_type.clone(),
        }
    }

    #[inline(always)]
    fn insert_block(&mut self, values: &[T::Native], rows: &[usize], groups: &[u32]) {
        let mut keys = [<T::Native as DistinctNative>::Key::default(); BLOCK];
        for (key, &row) in keys.iter_mut().zip(rows) {
            *key = values[row].to_key();
        }
        self.pairs.insert_block(groups, &keys[..rows.len()]);
    }
}

impl<T: ArrowPrimitiveType + Send + Debug> GroupsAccumulator
    for PrimitiveDistinctCountGroupsAccumulator<T>
where
    T::Native: DistinctNative,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        self.pairs.resize(total_num_groups)?;
        let values = values[0].as_primitive::<T>();
        let counted = counted_rows(values.nulls(), opt_filter);
        let values = values.values();
        for_each_block(group_indices, counted.as_ref(), |rows, groups| {
            self.insert_block(values, rows, groups);
            Ok(())
        })
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        Ok(Arc::new(Int64Array::from(self.pairs.take_counts(emit_to))))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let (offsets, keys) = self.pairs.take_values(emit_to)?;
        let values: Vec<T::Native> = keys.into_iter().map(T::Native::from_key).collect();
        let values = PrimitiveArray::<T>::new(ScalarBuffer::from(values), None)
            .with_data_type(self.data_type.clone());
        Ok(vec![list_of(offsets, Arc::new(values))?])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.pairs.resize(total_num_groups)?;
        let lists = state_lists(values)?;
        let values = lists.values().as_primitive::<T>().values();
        for_each_state_block(lists, group_indices, |rows, groups| {
            self.insert_block(values, rows, groups);
            Ok(())
        })
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        debug_assert_eq!(values.len(), 1);
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }

    fn size(&self) -> usize {
        size_of::<Self>() + self.pairs.size()
    }
}

/// A short date range fits one word per group. When a wider range appears,
/// move the observed dates to the ordinary pair table and keep using it.
#[derive(Default)]
struct DateGroups {
    base: Option<i32>,
    masks: Vec<u64>,
    wide: Option<PrimitiveDistinctCountGroupsAccumulator<Date32Type>>,
}

impl DateGroups {
    fn block(&mut self, input: &[i32], rows: &[usize], groups: &[u32]) -> Result<()> {
        if let Some(wide) = &mut self.wide {
            wide.insert_block(input, rows, groups);
            return Ok(());
        }
        let base = *self
            .base
            .get_or_insert_with(|| input[rows[0]].saturating_sub(31));
        for (i, (&row, &group)) in rows.iter().zip(groups).enumerate() {
            let bit = input[row].wrapping_sub(base) as u32;
            if bit < 64 {
                self.masks[group as usize] |= 1u64 << bit;
            } else {
                let mut wide = PrimitiveDistinctCountGroupsAccumulator::<Date32Type>::new(
                    &DataType::Date32,
                );
                wide.pairs.resize(self.masks.len())?;
                for (g, mask) in take(&mut self.masks).into_iter().enumerate() {
                    for day in Self::dates(base, mask) {
                        let key = day.to_key();
                        wide.pairs.insert(g as u32, key, key.pair_hash(g as u32));
                    }
                }
                wide.insert_block(input, &rows[i..], &groups[i..]);
                self.wide = Some(wide);
                break;
            }
        }
        Ok(())
    }

    fn dates(base: i32, mut mask: u64) -> impl Iterator<Item = i32> {
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let day = base.wrapping_add(mask.trailing_zeros() as i32);
            mask &= mask - 1;
            Some(day)
        })
    }

    fn resize(&mut self, groups: usize) -> Result<()> {
        if let Some(wide) = &mut self.wide {
            wide.pairs.resize(groups)
        } else if groups > NO_GROUP as usize {
            Err(exec_datafusion_err!("too many groups for COUNT(DISTINCT)"))
        } else {
            self.masks.resize(groups, 0);
            Ok(())
        }
    }
}

impl GroupsAccumulator for DateGroups {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        self.resize(total_num_groups)?;
        let dates = values[0].as_primitive::<Date32Type>();
        let counted = counted_rows(dates.nulls(), opt_filter);
        for_each_block(group_indices, counted.as_ref(), |rows, groups| {
            self.block(dates.values(), rows, groups)
        })
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.resize(total_num_groups)?;
        let lists = state_lists(values)?;
        let dates = lists.values().as_primitive::<Date32Type>();
        for_each_state_block(lists, group_indices, |rows, groups| {
            self.block(dates.values(), rows, groups)
        })
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        if let Some(wide) = &mut self.wide {
            return wide.evaluate(emit);
        }
        let masks = emit.take_needed(&mut self.masks);
        Ok(Arc::new(Int64Array::from_iter_values(
            masks.into_iter().map(|m| i64::from(m.count_ones())),
        )))
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        if let Some(wide) = &mut self.wide {
            return wide.state(emit);
        }
        let masks = emit.take_needed(&mut self.masks);
        let counts: Vec<_> = masks.iter().map(|m| i64::from(m.count_ones())).collect();
        let offsets = list_offsets(&counts)?;
        let mut days = Vec::with_capacity(*offsets.last().unwrap_or(&0) as usize);
        let base = self.base.unwrap_or_default();
        for mask in masks {
            days.extend(Self::dates(base, mask));
        }
        Ok(vec![list_of(
            OffsetBuffer::new(offsets.into()),
            Arc::new(PrimitiveArray::<Date32Type>::from(days)),
        )?])
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.masks.capacity() * size_of::<u64>()
            + self.wide.as_ref().map_or(0, |w| w.pairs.size())
    }
}

/// Grouped `COUNT(DISTINCT)` of integers: a hash set of `(group, value)`
/// pairs.
///
/// Integers are counted as before the accumulators above. On 2.6M distinct
/// 64-bit values in 200 groups, beside an aggregate that keeps the plan from
/// being rewritten, this set took a quarter less CPU than `GroupPairs`:
/// its table is fuller, so the pairs take less memory.
pub struct IntegerDistinctCountGroupsAccumulator<T: ArrowPrimitiveType>
where
    T::Native: Eq + Hash,
{
    // Groups before the first sparse batch encode the group index in the set itself.
    group_set_bytes: usize,
    group_sets: Vec<datafusion_common::HashSet<T::Native, RandomState>>,
    seen: datafusion_common::HashSet<(usize, T::Native), RandomState>,
    counts: Vec<i64>,
}

impl<T: ArrowPrimitiveType> IntegerDistinctCountGroupsAccumulator<T>
where
    T::Native: Eq + Hash,
{
    pub fn new() -> Self {
        Self {
            group_set_bytes: 0,
            group_sets: Vec::new(),
            seen: datafusion_common::HashSet::default(),
            counts: Vec::new(),
        }
    }

    fn prepare_groups(&mut self, groups: usize, values: usize) {
        let previous = self.counts.len();
        if groups > previous && self.group_sets.len() == previous {
            // Extend only the dense prefix: groups already in the pair table
            // must stay there so later inserts can see their earlier values.
            let set_bytes =
                size_of::<datafusion_common::HashSet<T::Native, RandomState>>();
            if values.saturating_mul(size_of::<usize>())
                >= (groups - previous).saturating_mul(set_bytes)
            {
                self.group_sets.resize_with(groups, Default::default);
            }
        }
        self.counts.resize(groups, 0);
    }

    // Inlined into the loops of `accumulate`, which exist for each kind of nulls and filters,
    // it leaves them too few registers: a grouped count over 10 million rows took 14% longer.
    #[inline(never)]
    fn insert(&mut self, group: usize, key: T::Native) {
        let added = match self.group_sets.get_mut(group) {
            Some(set) if set.len() < set.capacity() => set.insert(key),
            Some(set) => {
                let before = set.allocation_size();
                let added = set.insert(key);
                self.group_set_bytes += set.allocation_size() - before;
                added
            }
            None => self.seen.insert((group, key)),
        };
        self.counts[group] += i64::from(added);
    }

    // Partial sets emit keys in bucket order. Replaying that order into a growing
    // table with the same hash seed can build long runs of occupied buckets.
    fn interleave_state(&self, group: usize, values: &[T::Native]) -> bool {
        let n = values.len();
        if n < 65_536 {
            return false;
        }
        let Some(set) = self.group_sets.get(group) else {
            return false;
        };
        // Smaller states spread among the high buckets of an established table.
        if set.capacity() / 2 >= n {
            return false;
        }
        // Large hashbrown tables hold at most seven keys per eight buckets.
        let Some(buckets) = n.saturating_add(n.div_ceil(7)).checked_next_power_of_two()
        else {
            return false;
        };
        if n <= buckets / 2 {
            return false;
        }
        let mut previous = 0;
        let mut present = 0;
        for i in 0..8 {
            let key = &values[i * (n / 8) + n / 16];
            let bucket = set.hasher().hash_one(key) as usize & (buckets - 1);
            if bucket < previous {
                return false;
            }
            previous = bucket;
            present += usize::from(!set.is_empty() && set.contains(key));
        }
        present < 7
    }

    fn take_group_sets(
        &mut self,
        emit_to: EmitTo,
    ) -> Vec<datafusion_common::HashSet<T::Native, RandomState>> {
        match emit_to {
            EmitTo::All => {
                self.group_set_bytes = 0;
                take(&mut self.group_sets)
            }
            EmitTo::First(n) => self
                .group_sets
                .drain(..n.min(self.group_sets.len()))
                .inspect(|set| self.group_set_bytes -= set.allocation_size())
                .collect(),
        }
    }
}

impl<T: ArrowPrimitiveType> Default for IntegerDistinctCountGroupsAccumulator<T>
where
    T::Native: Eq + Hash,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ArrowPrimitiveType + Send + Debug> GroupsAccumulator
    for IntegerDistinctCountGroupsAccumulator<T>
where
    T::Native: Eq + Hash,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        self.prepare_groups(total_num_groups, group_indices.len());
        let arr = values[0].as_primitive::<T>();
        let input = arr.values();
        let has_runs = input.len() >= 32
            && (1..=8).any(|i| {
                let pos = i * (input.len() / 9);
                group_indices[pos] == group_indices[pos - 1]
                    && input[pos] == input[pos - 1]
            });
        if has_runs {
            let mut previous = None;
            crate::aggregate::groups_accumulator::accumulate::accumulate(
                group_indices,
                arr,
                opt_filter,
                |group, value| {
                    let row = (group, value);
                    if previous != Some(row) {
                        self.insert(group, value);
                        previous = Some(row);
                    }
                },
            );
        } else {
            crate::aggregate::groups_accumulator::accumulate::accumulate(
                group_indices,
                arr,
                opt_filter,
                |group, value| self.insert(group, value),
            );
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        drop(self.take_group_sets(emit_to));
        let counts = emit_to.take_needed(&mut self.counts);

        match emit_to {
            EmitTo::All => {
                // An emptied accumulator holds no table.
                self.seen = datafusion_common::HashSet::default();
            }
            EmitTo::First(n) => {
                let mut remaining = datafusion_common::HashSet::default();
                for (group_idx, value) in self.seen.drain() {
                    if group_idx >= n {
                        remaining.insert((group_idx - n, value));
                    }
                }
                self.seen = remaining;
            }
        }

        Ok(Arc::new(Int64Array::from(counts)))
    }

    fn evaluate_preserving(&mut self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        selection.validate_num_groups(self.counts.len())?;
        let counts = selection
            .iter()
            .map(|index| self.counts[index])
            .collect::<Vec<_>>();
        Ok(Arc::new(Int64Array::from(counts)))
    }

    fn supports_evaluate_preserving(&self) -> bool {
        true
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let num_emitted = match emit_to {
            EmitTo::All => self.counts.len(),
            EmitTo::First(n) => n,
        };

        let offsets = list_offsets(&self.counts[..num_emitted])?;
        let mut all_values = vec![T::Native::default(); offsets[num_emitted] as usize];
        let mut cursors: Vec<i32> = offsets[..num_emitted].to_vec();

        for (group, keys) in self.take_group_sets(emit_to).into_iter().enumerate() {
            let start = offsets[group] as usize;
            for (out, key) in all_values[start..offsets[group + 1] as usize]
                .iter_mut()
                .zip(keys)
            {
                *out = key;
            }
        }

        if matches!(emit_to, EmitTo::All) {
            for (group_idx, value) in take(&mut self.seen) {
                let pos = cursors[group_idx] as usize;
                all_values[pos] = value;
                cursors[group_idx] += 1;
            }
            self.counts = Vec::new();
        } else {
            let mut remaining = datafusion_common::HashSet::with_capacity_and_hasher(
                self.seen
                    .len()
                    .saturating_sub(offsets[num_emitted] as usize),
                RandomState::default(),
            );
            for (group_idx, value) in self.seen.drain() {
                if group_idx < num_emitted {
                    let pos = cursors[group_idx] as usize;
                    all_values[pos] = value;
                    cursors[group_idx] += 1;
                } else {
                    remaining.insert((group_idx - num_emitted, value));
                }
            }
            self.seen = remaining;
            let _ = emit_to.take_needed(&mut self.counts);
        }

        let values_array = Arc::new(PrimitiveArray::<T>::new(
            ScalarBuffer::from(all_values),
            None,
        ));
        let list_array = ListArray::new(
            Arc::new(Field::new_list_field(T::DATA_TYPE, true)),
            OffsetBuffer::new(offsets.into()),
            values_array,
            None,
        );

        Ok(vec![Arc::new(list_array)])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        let list_array = values[0].as_list::<i32>();
        let inner = list_array.values().as_primitive::<T>();
        let inner_values = inner.values();
        let offsets = list_array.offsets();
        self.prepare_groups(
            total_num_groups,
            (offsets[group_indices.len()] - offsets[0]) as usize,
        );

        for (row_idx, &group_idx) in group_indices.iter().enumerate() {
            let start = offsets[row_idx] as usize;
            let end = offsets[row_idx + 1] as usize;
            let values = &inner_values[start..end];
            if self.interleave_state(group_idx, values) {
                for lane in 0..32 {
                    for chunk in values.chunks(256).skip(lane).step_by(32) {
                        for &value in chunk {
                            self.insert(group_idx, value);
                        }
                    }
                }
            } else {
                for &value in values {
                    self.insert(group_idx, value);
                }
            }
        }

        Ok(())
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        debug_assert_eq!(values.len(), 1);
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }
    fn size(&self) -> usize {
        size_of::<Self>()
            + self.group_sets.capacity()
                * size_of::<datafusion_common::HashSet<T::Native, RandomState>>()
            + self.group_set_bytes
            + self.seen.allocation_size()
            + self.counts.capacity() * size_of::<i64>()
    }
}

/// Grouped `COUNT(DISTINCT)` of booleans: for each group, whether it has seen
/// `false` (bit 0) and `true` (bit 1).
#[derive(Debug, Default)]
pub struct BooleanDistinctCountGroupsAccumulator {
    seen: Vec<u8>,
}

impl BooleanDistinctCountGroupsAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    fn resize(&mut self, total_num_groups: usize) {
        if self.seen.len() < total_num_groups {
            self.seen.resize(total_num_groups, 0);
        }
    }

    fn take_seen(&mut self, emit_to: EmitTo) -> Vec<u8> {
        match emit_to {
            EmitTo::All => take(&mut self.seen),
            EmitTo::First(n) => {
                let n = n.min(self.seen.len());
                self.seen.drain(..n).collect()
            }
        }
    }
}

impl GroupsAccumulator for BooleanDistinctCountGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        self.resize(total_num_groups);
        let values = values[0].as_boolean();
        let counted = counted_rows(values.nulls(), opt_filter);
        let bits = values.values();
        for_each_counted(values.len(), counted.as_ref(), |row| {
            self.seen[group_indices[row]] |= 1 << bits.value(row) as u8;
            Ok(())
        })
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let counts = self
            .take_seen(emit_to)
            .into_iter()
            .map(|seen| seen.count_ones() as i64)
            .collect::<Vec<_>>();
        Ok(Arc::new(Int64Array::from(counts)))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let seen = self.take_seen(emit_to);
        let mut values = BooleanBufferBuilder::new(seen.len());
        for seen in &seen {
            if seen & 1 != 0 {
                values.append(false);
            }
            if seen & 2 != 0 {
                values.append(true);
            }
        }
        let offsets = OffsetBuffer::from_lengths(
            seen.iter().map(|seen| seen.count_ones() as usize),
        );
        let values = BooleanArray::new(values.finish(), None);
        Ok(vec![list_of(offsets, Arc::new(values))?])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.resize(total_num_groups);
        let lists = state_lists(values)?;
        let bits = lists.values().as_boolean().values();
        for_each_state_value(lists, group_indices, |group, index| {
            self.seen[group] |= 1 << bits.value(index) as u8;
            Ok(())
        })
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        debug_assert_eq!(values.len(), 1);
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }

    fn size(&self) -> usize {
        size_of::<Self>() + self.seen.capacity()
    }
}

/// The id of no value.
const NO_ID: u32 = u32::MAX;
/// In a batch of a dictionary, the id of a value no row has referred to yet.
const UNKNOWN_ID: u32 = NO_ID - 1;
/// The slot of the value `id`, of hash `hash`: the low half of the hash in
/// the high half, and the id plus one, so that no slot of a value is zero.
#[inline(always)]
fn slot_of(hash: u64, id: usize) -> u64 {
    (hash << 32) | (id as u64 + 1)
}

/// Whether the value of `slot`, which is not empty, may be of hash `hash`.
#[inline(always)]
fn is_slot_of(slot: u64, hash: u64) -> bool {
    (slot >> 32) as u32 == hash as u32
}

/// The longest value a [`Record`] holds whole.
const RECORD_BYTES: usize = 8;
/// The records of a chunk, and the bits of an id that index it.
const CHUNK_BITS: usize = 10;
const CHUNK: usize = 1 << CHUNK_BITS;
/// The longest value a view holds inline.
const INLINE: usize = 12;
/// The sizes of the first and of the largest blocks of long values.
const FIRST_BLOCK: usize = 8 * 1024;
const LARGEST_BLOCK: usize = 2 * 1024 * 1024;

/// A distinct value and its first group. Short values fit in the space
/// otherwise occupied by a block index and offset.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct Record {
    /// The length of the value.
    len: u32,
    /// The first group the value was seen in, or [`NO_GROUP`]: see
    /// [`BytesDistinctCountGroupsAccumulator`].
    group: u32,
    /// A value of at most [`RECORD_BYTES`] bytes. Of a longer value, its
    /// place in the blocks, as [`Interner::append`] returns it.
    bytes: [u8; RECORD_BYTES],
}

impl Record {
    #[inline(always)]
    fn is_whole(&self) -> bool {
        self.len as usize <= RECORD_BYTES
    }

    /// The place of a value that is not held whole.
    #[inline(always)]
    fn place(&self) -> (usize, usize) {
        let block = u32::from_le_bytes([
            self.bytes[0],
            self.bytes[1],
            self.bytes[2],
            self.bytes[3],
        ]);
        let offset = u32::from_le_bytes([
            self.bytes[4],
            self.bytes[5],
            self.bytes[6],
            self.bytes[7],
        ]);
        (block as usize, offset as usize)
    }
}

/// The distinct byte values of an accumulator. Each has an id: its position
/// in the order they were first seen.
///
/// The values are found through an open-addressing table with linear
/// probing, of slots of eight bytes. A [`Record`] holds a value of at most
/// [`RECORD_BYTES`] bytes whole. Longer values live in byte blocks.
#[derive(Debug)]
struct Interner {
    /// A power of two of slots, or none. A slot is zero, empty, or holds the
    /// id of a value plus one in its low half and the low half of the
    /// value's hash in its high half, which rules out most other values
    /// without reading them.
    slots: Vec<u64>,
    /// The values, by id, in chunks of [`CHUNK`]: values are added without
    /// moving those there are.
    chunks: Vec<Vec<Record>>,
    /// The number of values.
    len: usize,
    /// The filled blocks of long values.
    blocks: Vec<Vec<u8>>,
    /// The bytes the filled blocks hold.
    block_bytes: usize,
    /// The block being filled. It is never reallocated.
    block: Vec<u8>,
    /// The size of the next block.
    next_block: usize,
    hasher: RandomState,
    /// The bits of a hash that are used. Tests clear most to make values
    /// collide.
    hash_mask: u64,
}

impl Default for Interner {
    fn default() -> Self {
        Self::with_hash_mask(u64::MAX)
    }
}

impl Interner {
    fn with_hash_mask(hash_mask: u64) -> Self {
        Self {
            slots: Vec::new(),
            chunks: Vec::new(),
            len: 0,
            blocks: Vec::new(),
            block_bytes: 0,
            block: Vec::new(),
            next_block: FIRST_BLOCK,
            hasher: RandomState::default(),
            hash_mask,
        }
    }

    /// Whether lookups are prefetched: the table is past the caches.
    #[inline(always)]
    fn is_large(&self) -> bool {
        self.slots.len() >= PREFETCHED_SLOTS
    }

    #[inline(always)]
    fn hash(&self, bytes: &[u8]) -> u64 {
        self.hasher.hash_one(bytes) & self.hash_mask
    }

    #[inline(always)]
    fn record(&self, id: u32) -> &Record {
        let id = id as usize;
        debug_assert!(id < self.len);
        // SAFETY: an id is less than the number of values, which the chunks
        // hold.
        unsafe {
            self.chunks
                .get_unchecked(id >> CHUNK_BITS)
                .get_unchecked(id & (CHUNK - 1))
        }
    }

    #[inline(always)]
    fn record_mut(&mut self, id: u32) -> &mut Record {
        let id = id as usize;
        debug_assert!(id < self.len);
        // SAFETY: as in `record`.
        unsafe {
            self.chunks
                .get_unchecked_mut(id >> CHUNK_BITS)
                .get_unchecked_mut(id & (CHUNK - 1))
        }
    }

    fn records(&self) -> impl Iterator<Item = &Record> {
        self.chunks.iter().flatten()
    }

    fn records_mut(&mut self) -> impl Iterator<Item = &mut Record> {
        self.chunks.iter_mut().flatten()
    }

    /// Asks for the slot of a value of `hash`.
    #[inline(always)]
    fn prefetch_slot(&self, hash: u64) {
        let index = hash as usize & self.slots.len().wrapping_sub(1);
        prefetch(self.slots.as_ptr().wrapping_add(index));
    }

    /// Asks for the value whose hash is likely `hash`, if the first slots of
    /// the hash hold one: a hint of the value [`Self::intern`] will find.
    #[inline(always)]
    fn prefetch_record(&self, hash: u64) {
        let mask = self.slots.len().wrapping_sub(1);
        let index = hash as usize & mask;
        for step in 0..4 {
            match self.slots.get((index + step) & mask) {
                Some(&slot) if slot != 0 && is_slot_of(slot, hash) => {
                    let id = (slot as u32 - 1) as usize;
                    if let Some(chunk) = self.chunks.get(id >> CHUNK_BITS) {
                        prefetch(chunk.as_ptr().wrapping_add(id & (CHUNK - 1)));
                    }
                    return;
                }
                Some(&slot) if slot != 0 => {}
                _ => return,
            }
        }
    }

    /// Whether the value of `record` is `bytes`, which are as long.
    #[inline(always)]
    fn is_value(&self, record: &Record, bytes: &[u8]) -> bool {
        if record.is_whole() {
            // SAFETY: the value is as long as `bytes` and held whole.
            unsafe { record.bytes.get_unchecked(..bytes.len()) == bytes }
        } else {
            self.long_bytes(record) == bytes
        }
    }

    /// The bytes of a value that is not held whole.
    #[inline(always)]
    fn long_bytes(&self, record: &Record) -> &[u8] {
        let (index, offset) = record.place();
        let block = match self.blocks.get(index) {
            Some(block) => block.as_slice(),
            None => self.block.as_slice(),
        };
        // SAFETY: the place was made by `Self::append`, for bytes of this
        // length at this offset of this block.
        unsafe { block.get_unchecked(offset..offset + record.len as usize) }
    }

    /// The id of the value `bytes`, of hash `hash`, which becomes a value of
    /// no group if it is not one.
    #[inline(always)]
    fn intern(&mut self, hash: u64, bytes: &[u8]) -> Result<u32> {
        if is_full(self.len, self.slots.len()) {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut index = hash as usize & mask;
        loop {
            // SAFETY: the index is masked to the slots.
            let slot = unsafe { *self.slots.get_unchecked(index) };
            if slot == 0 {
                break;
            }
            if is_slot_of(slot, hash) {
                let id = slot as u32 - 1;
                let record = self.record(id);
                if record.len as usize == bytes.len() && self.is_value(record, bytes) {
                    return Ok(id);
                }
            }
            index = (index + 1) & mask;
        }
        self.push(hash, bytes, index)
    }

    /// Adds the value `bytes`, which is not one, at the empty slot `index`.
    #[inline(always)]
    fn push(&mut self, hash: u64, bytes: &[u8], index: usize) -> Result<u32> {
        let id = self.len;
        if id >= UNKNOWN_ID as usize {
            return Err(exec_datafusion_err!(
                "COUNT(DISTINCT) holds at most {UNKNOWN_ID} distinct values at a time"
            ));
        }
        if bytes.len() > i32::MAX as usize {
            return Err(exec_datafusion_err!(
                "COUNT(DISTINCT) of a value of {} bytes",
                bytes.len()
            ));
        }
        let mut record = Record {
            len: bytes.len() as u32,
            group: NO_GROUP,
            bytes: [0; RECORD_BYTES],
        };
        if bytes.len() <= RECORD_BYTES {
            record.bytes[..bytes.len()].copy_from_slice(bytes);
        } else {
            let (block, offset) = self.append(bytes);
            record.bytes[..4].copy_from_slice(&block.to_le_bytes());
            record.bytes[4..8].copy_from_slice(&offset.to_le_bytes());
        }
        if id & (CHUNK - 1) == 0 {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        // SAFETY: there is a chunk for the id, which has room: a chunk is
        // added as the one before fills.
        unsafe {
            let chunk = self.chunks.get_unchecked_mut(id >> CHUNK_BITS);
            chunk.as_mut_ptr().add(chunk.len()).write(record);
            chunk.set_len(chunk.len() + 1);
        }
        self.len += 1;
        self.slots[index] = slot_of(hash, id);
        Ok(id as u32)
    }

    /// Doubles the slots.
    ///
    /// A slot holds the bits of the hash that place its value in a table of
    /// up to 2^32 slots, so such a table is filled from the slots there
    /// were, without reading the values.
    #[cold]
    fn grow(&mut self) {
        let slots = (self.slots.len() * 2).max(FIRST_SLOTS);
        let mask = slots - 1;
        let old = take(&mut self.slots);
        let mut table = vec![0u64; slots];
        let place = |table: &mut Vec<u64>, hash: u64, slot: u64| {
            let mut index = hash as usize & mask;
            while table[index] != 0 {
                index = (index + 1) & mask;
            }
            table[index] = slot;
        };
        if slots as u64 <= 1 << 32 {
            // The slots of a run of values are asked for, then filled.
            for run in old.chunks(64) {
                for &slot in run {
                    prefetch(table.as_ptr().wrapping_add((slot >> 32) as usize & mask));
                }
                for &slot in run {
                    if slot != 0 {
                        place(&mut table, slot >> 32, slot);
                    }
                }
            }
        } else {
            drop(old);
            for id in 0..self.len {
                let hash = self.hash(self.bytes(id as u32));
                place(&mut table, hash, slot_of(hash, id));
            }
        }
        self.slots = table;
    }

    /// Copies a long value into the blocks. Returns its place: the index of
    /// its block and its offset there.
    fn append(&mut self, bytes: &[u8]) -> (u32, u32) {
        if self.block.capacity() - self.block.len() < bytes.len() {
            if !self.block.is_empty() {
                let block = take(&mut self.block);
                self.block_bytes += block.capacity();
                self.blocks.push(block);
            }
            self.block = Vec::with_capacity(self.next_block.max(bytes.len()));
            self.next_block = (self.next_block * 2).min(LARGEST_BLOCK);
        }
        let offset = self.block.len() as u32;
        self.block.extend_from_slice(bytes);
        (self.blocks.len() as u32, offset)
    }

    /// The bytes of the value `id`.
    #[inline(always)]
    fn bytes(&self, id: u32) -> &[u8] {
        let record = self.record(id);
        if record.is_whole() {
            &record.bytes[..record.len as usize]
        } else {
            self.long_bytes(record)
        }
    }

    /// The values `ids` as an array of `data_type`.
    fn values(
        &self,
        ids: &[u32],
        offsets: &[i32],
        data_type: &DataType,
    ) -> Result<ArrayRef> {
        Ok(match data_type {
            DataType::Utf8View => self.view_values::<StringViewType>(ids, offsets),
            DataType::BinaryView => self.view_values::<BinaryViewType>(ids, offsets),
            DataType::Utf8 => self.byte_values::<Utf8Type>(ids)?,
            DataType::LargeUtf8 => self.byte_values::<LargeUtf8Type>(ids)?,
            DataType::Binary => self.byte_values::<BinaryType>(ids)?,
            DataType::LargeBinary => self.byte_values::<LargeBinaryType>(ids)?,
            DataType::FixedSizeBinary(size) => {
                let mut bytes = Vec::with_capacity(ids.len() * *size as usize);
                self.for_each_value(ids, |value| bytes.extend_from_slice(value));
                Arc::new(FixedSizeBinaryArray::try_new(
                    *size,
                    Buffer::from_vec(bytes),
                    None,
                )?)
            }
            other => {
                return internal_err!("COUNT(DISTINCT) keeps no bytes of {other}");
            }
        })
    }

    /// Calls `value` with the bytes of each of the values `ids`, whose
    /// records are asked for ahead: ids in the order of groups are in no
    /// order of the records.
    #[inline(always)]
    fn for_each_value(&self, ids: &[u32], mut value: impl FnMut(&[u8])) {
        /// The values ahead whose records are asked for.
        const AHEAD: usize = 16;
        for (at, &id) in ids.iter().enumerate() {
            if let Some(&ahead) = ids.get(at + AHEAD) {
                prefetch(std::ptr::from_ref::<Record>(self.record(ahead)));
            }
            value(self.bytes(id));
        }
    }

    /// The values `ids` as a view array.
    ///
    /// The bytes of the values a view does not hold are copied, in the order
    /// of `ids`: the array holds the bytes of its values and no others, a
    /// slice of it refers to the blocks of its rows, and a reader of it
    /// reads bytes in order.
    fn view_values<T: ByteViewType>(&self, ids: &[u32], offsets: &[i32]) -> ArrayRef {
        let mut views = Vec::with_capacity(ids.len());
        let mut blocks = vec![];
        let mut block: Vec<u8> = Vec::new();
        // The values of a group are in blocks of their own, as the states of
        // an accumulator for each group are: the rows of a state that go to
        // one partition, or to one worker, then refer to the bytes of their
        // groups and to no others, and a writer of those rows writes no more.
        let mut group_ends = offsets.iter().skip(1).map(|&end| end as usize).peekable();
        let mut value = 0usize;
        self.for_each_value(ids, |bytes| {
            while group_ends.next_if(|&end| end <= value).is_some() {
                if !block.is_empty() {
                    block.shrink_to_fit();
                    blocks.push(Buffer::from_vec(take(&mut block)));
                }
            }
            value += 1;
            if bytes.len() <= INLINE {
                let mut view = [0u8; 16];
                view[..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
                view[4..4 + bytes.len()].copy_from_slice(bytes);
                views.push(u128::from_le_bytes(view));
                return;
            }
            if block.len() + bytes.len() > i32::MAX as usize {
                blocks.push(Buffer::from_vec(take(&mut block)));
            }
            let mut view = [0u8; 16];
            view[..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            view[4..8].copy_from_slice(&bytes[..4]);
            view[8..12].copy_from_slice(&(blocks.len() as u32).to_le_bytes());
            view[12..].copy_from_slice(&(block.len() as u32).to_le_bytes());
            block.extend_from_slice(bytes);
            views.push(u128::from_le_bytes(view));
        });
        block.shrink_to_fit();
        if !block.is_empty() {
            blocks.push(Buffer::from_vec(block));
        }
        // SAFETY: the views are of values copied from arrays of this type,
        // into these blocks.
        Arc::new(unsafe {
            GenericByteViewArray::<T>::new_unchecked(
                ScalarBuffer::from(views),
                blocks.into(),
                None,
            )
        })
    }

    fn byte_values<T: ByteArrayType>(&self, ids: &[u32]) -> Result<ArrayRef> {
        let mut offsets = Vec::with_capacity(ids.len() + 1);
        let mut bytes = Vec::new();
        offsets.push(T::Offset::usize_as(0));
        self.for_each_value(ids, |value| {
            bytes.extend_from_slice(value);
            // An offset past the largest wraps; the total is checked below.
            offsets.push(T::Offset::usize_as(bytes.len()));
        });
        if T::Offset::from_usize(bytes.len()).is_none() {
            return Err(exec_datafusion_err!(
                "COUNT(DISTINCT) state of {} bytes exceeds the offsets of {}",
                bytes.len(),
                T::DATA_TYPE
            ));
        }
        bytes.shrink_to_fit();
        // SAFETY: the offsets are the ends of the values appended, and the
        // values are copies of values of arrays of this type.
        Ok(Arc::new(unsafe {
            GenericByteArray::<T>::new_unchecked(
                OffsetBuffer::new_unchecked(ScalarBuffer::from(offsets)),
                Buffer::from_vec(bytes),
                None,
            )
        }))
    }

    /// The interner of the values that have a group, in their order, and
    /// for each value of this one its id there, or [`NO_ID`].
    fn compacted(&self) -> Result<(Interner, Vec<u32>)> {
        let mut kept = Interner::with_hash_mask(self.hash_mask);
        let mut ids = Vec::with_capacity(self.len);
        for (id, record) in self.records().enumerate() {
            if record.group == NO_GROUP {
                ids.push(NO_ID);
                continue;
            }
            // The values are distinct, so each is new to `kept`.
            let bytes = self.bytes(id as u32);
            let new = kept.intern(kept.hash(bytes), bytes)?;
            kept.record_mut(new).group = record.group;
            ids.push(new);
        }
        Ok((kept, ids))
    }

    fn size(&self) -> usize {
        self.slots.capacity() * size_of::<u64>()
            + self.chunks.capacity() * size_of::<Vec<Record>>()
            + self.chunks.len() * CHUNK * size_of::<Record>()
            + self.blocks.capacity() * size_of::<Vec<u8>>()
            + self.block_bytes
            + self.block.capacity()
    }
}

/// An array whose values an [`Interner`] takes.
trait ByteValues {
    fn value_nulls(&self) -> Option<&NullBuffer>;

    /// The value of `row`, which is not null.
    fn bytes(&self, row: usize) -> &[u8];

    /// Asks for the bytes of the value of `row`, if they may be far from
    /// those of the rows before it.
    #[inline(always)]
    fn prefetch_row(&self, _row: usize) {}
}

impl<T: ByteArrayType> ByteValues for GenericByteArray<T> {
    fn value_nulls(&self) -> Option<&NullBuffer> {
        self.nulls()
    }

    #[inline(always)]
    fn bytes(&self, row: usize) -> &[u8] {
        let offsets = self.value_offsets();
        let (start, end) = (offsets[row].as_usize(), offsets[row + 1].as_usize());
        // SAFETY: the offsets of an array are within its values.
        unsafe { self.value_data().get_unchecked(start..end) }
    }
}

impl<T: ByteViewType> ByteValues for GenericByteViewArray<T> {
    fn value_nulls(&self) -> Option<&NullBuffer> {
        self.nulls()
    }

    #[inline(always)]
    fn bytes(&self, row: usize) -> &[u8] {
        let view = &self.views()[row];
        let len = *view as u32 as usize;
        if len <= INLINE {
            // SAFETY: a view holds a value of at most `INLINE` bytes in the
            // bytes after its length. Views are little-endian, as Arrow's.
            return unsafe {
                std::slice::from_raw_parts(
                    std::ptr::from_ref::<u128>(view).cast::<u8>().add(4),
                    len,
                )
            };
        }
        let index = (*view >> 64) as u32 as usize;
        let offset = (*view >> 96) as u32 as usize;
        // SAFETY: the views of an array are within its buffers.
        unsafe {
            self.data_buffers()
                .get_unchecked(index)
                .as_slice()
                .get_unchecked(offset..offset + len)
        }
    }

    #[inline(always)]
    fn prefetch_row(&self, row: usize) {
        let bytes = self.bytes(row);
        if bytes.len() > INLINE {
            prefetch(bytes.as_ptr());
            prefetch(bytes.as_ptr().wrapping_add(bytes.len() - 1));
        }
    }
}

impl ByteValues for FixedSizeBinaryArray {
    fn value_nulls(&self) -> Option<&NullBuffer> {
        self.nulls()
    }

    #[inline(always)]
    fn bytes(&self, row: usize) -> &[u8] {
        self.value(row)
    }
}

/// Calls `$accumulator.$method(array, ..)` with `$values` as the array of
/// its type.
macro_rules! with_byte_values {
    ($values:expr, $accumulator:ident.$method:ident($($argument:expr),*)) => {
        match $values.data_type() {
            DataType::Utf8 => {
                $accumulator.$method($values.as_string::<i32>(), $($argument),*)
            }
            DataType::LargeUtf8 => {
                $accumulator.$method($values.as_string::<i64>(), $($argument),*)
            }
            DataType::Utf8View => {
                $accumulator.$method($values.as_string_view(), $($argument),*)
            }
            DataType::Binary => {
                $accumulator.$method($values.as_binary::<i32>(), $($argument),*)
            }
            DataType::LargeBinary => {
                $accumulator.$method($values.as_binary::<i64>(), $($argument),*)
            }
            DataType::BinaryView => {
                $accumulator.$method($values.as_binary_view(), $($argument),*)
            }
            DataType::FixedSizeBinary(_) => {
                $accumulator.$method($values.as_fixed_size_binary(), $($argument),*)
            }
            other => internal_err!("COUNT(DISTINCT) keeps no bytes of {other}"),
        }
    };
}

/// Whether [`BytesDistinctCountGroupsAccumulator`] counts values of
/// `data_type`.
fn is_bytes(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    ) || matches!(data_type, DataType::FixedSizeBinary(size) if *size > 0)
}

/// Grouped `COUNT(DISTINCT)` of strings and binary values, of their view and
/// fixed-size forms, and of dictionaries of them.
///
/// Each distinct value is kept once and given an id. The value holds the
/// first group it was seen in; its other groups are pairs of a group and its
/// id. A row of a value that occurs in one group is therefore counted from
/// what the lookup of its value read, without a probe of the pairs, and a
/// value that occurs in many groups is stored once.
///
/// The values of a dictionary are looked up once for each batch, not once
/// for each row.
#[derive(Debug)]
pub struct BytesDistinctCountGroupsAccumulator {
    values: Interner,
    /// The pairs of the groups of a value after its first, and the counts
    /// of the groups: of these pairs and of first groups.
    pairs: GroupPairs<u32>,
    /// The type of the values of the state: the type counted, or the value
    /// type of the dictionary counted.
    value_type: DataType,
    /// For a batch of a dictionary, the id of each of its values that a row
    /// has referred to.
    dictionary_ids: Vec<u32>,
}

/// The pairs of a block of rows that are not first groups, to add.
struct OtherGroups {
    groups: [u32; BLOCK],
    ids: [u32; BLOCK],
    len: usize,
}

impl OtherGroups {
    fn new() -> Self {
        Self {
            groups: [0; BLOCK],
            ids: [NO_ID; BLOCK],
            len: 0,
        }
    }
}

impl BytesDistinctCountGroupsAccumulator {
    /// The accumulator of values of `data_type`, if it is a type of bytes or
    /// a dictionary of one.
    pub fn try_new(data_type: &DataType) -> Option<Self> {
        Self::try_new_with_hash_mask(data_type, u64::MAX)
    }

    fn try_new_with_hash_mask(data_type: &DataType, hash_mask: u64) -> Option<Self> {
        let value_type = match data_type {
            DataType::Dictionary(_, value_type) => value_type.as_ref(),
            other => other,
        };
        is_bytes(value_type).then(|| Self {
            values: Interner::with_hash_mask(hash_mask),
            pairs: GroupPairs::default(),
            value_type: value_type.clone(),
            dictionary_ids: Vec::new(),
        })
    }

    /// Counts the value `id` in `group`: as the first group of the value, or
    /// as a pair to add to `others`.
    #[inline(always)]
    fn count(&mut self, group: u32, id: u32, others: &mut OtherGroups) {
        let first = &mut self.values.record_mut(id).group;
        if *first == group {
            return;
        }
        if *first == NO_GROUP {
            *first = group;
            self.pairs.counts[group as usize] += 1;
            return;
        }
        others.groups[others.len] = group;
        others.ids[others.len] = id;
        others.len += 1;
    }

    /// Counts the values of `rows` in `groups`.
    ///
    /// A lookup reads a slot, then the value the slot refers to; each is
    /// asked for, for all the rows, before the rows are looked up, and so
    /// are the slots of the pairs to add. The bytes of the rows are asked
    /// for too if they are `scattered`: not in the order of the rows, as
    /// those of a state that was shuffled.
    #[inline(always)]
    fn insert_block<V: ByteValues>(
        &mut self,
        values: &V,
        rows: &[usize],
        groups: &[u32],
        scattered: bool,
    ) -> Result<()> {
        debug_assert!(rows.len() <= BLOCK && rows.len() == groups.len());
        let mut hashes = [0u64; BLOCK];
        if scattered {
            for &row in rows {
                values.prefetch_row(row);
            }
        }
        for (hash, &row) in hashes.iter_mut().zip(rows) {
            *hash = self.values.hash(values.bytes(row));
        }
        let hashes = &hashes[..rows.len()];
        if self.values.is_large() {
            for &hash in hashes {
                self.values.prefetch_slot(hash);
            }
            for &hash in hashes {
                self.values.prefetch_record(hash);
            }
        }
        let mut others = OtherGroups::new();
        for ((&hash, &row), &group) in hashes.iter().zip(rows).zip(groups) {
            let id = self.values.intern(hash, values.bytes(row))?;
            self.count(group, id, &mut others);
        }
        self.pairs
            .insert_block(&others.groups[..others.len], &others.ids[..others.len]);
        Ok(())
    }

    fn update<V: ByteValues>(
        &mut self,
        values: &V,
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<()> {
        let counted = counted_rows(values.value_nulls(), opt_filter);
        for_each_block(group_indices, counted.as_ref(), |rows, groups| {
            self.insert_block(values, rows, groups, false)
        })
    }

    /// Updates from the rows of a dictionary, given as the index of the
    /// value of each row, the rows that are not null and the values.
    fn update_dictionary<V: ByteValues>(
        &mut self,
        values: &V,
        keys: &[usize],
        key_nulls: Option<&NullBuffer>,
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<()> {
        let counted = counted_rows(key_nulls, opt_filter);
        let value_nulls = values.value_nulls().filter(|nulls| nulls.null_count() > 0);
        let mut ids = take(&mut self.dictionary_ids);
        ids.clear();
        let dictionary_len = keys.iter().max().map_or(0, |max| max + 1);
        ids.resize(dictionary_len, UNKNOWN_ID);
        let result = for_each_block(group_indices, counted.as_ref(), |rows, groups| {
            let mut others = OtherGroups::new();
            for (&row, &group) in rows.iter().zip(groups) {
                let key = keys[row];
                let mut id = ids[key];
                if id == UNKNOWN_ID {
                    id = match value_nulls {
                        Some(nulls) if nulls.is_null(key) => NO_ID,
                        _ => {
                            let bytes = values.bytes(key);
                            self.values.intern(self.values.hash(bytes), bytes)?
                        }
                    };
                    ids[key] = id;
                }
                if id != NO_ID {
                    self.count(group, id, &mut others);
                }
            }
            self.pairs
                .insert_block(&others.groups[..others.len], &others.ids[..others.len]);
            Ok(())
        });
        self.dictionary_ids = ids;
        result
    }

    fn merge<V: ByteValues>(
        &mut self,
        values: &V,
        lists: &ListArray,
        group_indices: &[usize],
    ) -> Result<()> {
        for_each_state_block(lists, group_indices, |rows, groups| {
            self.insert_block(values, rows, groups, true)
        })
    }

    /// Removes the emitted groups and renumbers the groups that remain.
    /// Returns the counts of the emitted groups.
    ///
    /// A value whose first group is emitted takes one of its other groups as
    /// its first, if it has one. A value left without a group is no value of
    /// the accumulator; such values are dropped once they are most of the
    /// values, so an aggregate that emits groups as it passes them holds
    /// about what its open groups take.
    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<i64>> {
        let emitted = self.pairs.emitted(emit_to);
        if emitted == self.pairs.counts.len() {
            self.values = Interner::with_hash_mask(self.values.hash_mask);
            self.pairs.slots = Vec::new();
            self.pairs.len = 0;
            return Ok(take(&mut self.pairs.counts));
        }
        let emitted_groups = emitted as u32;
        let mut without_group = 0;
        for record in self.values.records_mut() {
            if record.group >= emitted_groups && record.group != NO_GROUP {
                record.group -= emitted_groups;
            } else {
                record.group = NO_GROUP;
                without_group += 1;
            }
        }
        let values = &mut self.values;
        let len = self.pairs.len;
        self.pairs.retain_map(len, |group, id| {
            if group < emitted_groups {
                return None;
            }
            let group = group - emitted_groups;
            let first = &mut values.record_mut(id).group;
            if *first == NO_GROUP {
                *first = group;
                without_group -= 1;
                return None;
            }
            Some((group, id))
        });
        let counts = self.pairs.counts.drain(..emitted).collect();
        if without_group == self.values.len {
            self.values = Interner::with_hash_mask(self.values.hash_mask);
        } else if without_group > self.values.len / 2 + CHUNK {
            let (kept, ids) = self.values.compacted()?;
            self.values = kept;
            let len = self.pairs.len;
            self.pairs
                .retain_map(len, |group, id| Some((group, ids[id as usize])));
        }
        Ok(counts)
    }
}

impl GroupsAccumulator for BytesDistinctCountGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        self.pairs.resize(total_num_groups)?;
        let values = &values[0];
        if let Some(dictionary) = values.as_any_dictionary_opt() {
            if dictionary.values().is_empty() {
                // Every row is null.
                return Ok(());
            }
            let keys = dictionary.normalized_keys();
            let key_nulls = dictionary.keys().nulls();
            let values = dictionary.values();
            return with_byte_values!(
                values,
                self.update_dictionary(&keys, key_nulls, group_indices, opt_filter)
            );
        }
        with_byte_values!(values, self.update(group_indices, opt_filter))
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let counts = self.emit(emit_to)?;
        Ok(Arc::new(Int64Array::from(counts)))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let emitted = self.pairs.emitted(emit_to);
        let offsets = list_offsets(&self.pairs.counts[..emitted])?;
        // The ids of the values of the emitted groups, at the offsets of
        // their groups.
        let mut ids = vec![NO_ID; offsets[emitted] as usize];
        let mut cursors = offsets[..emitted].to_vec();
        let mut place = |group: u32, id: u32| {
            if let Some(cursor) = cursors.get_mut(group as usize) {
                ids[*cursor as usize] = id;
                *cursor += 1;
            }
        };
        for (id, record) in self.values.records().enumerate() {
            place(record.group, id as u32);
        }
        for (group, id) in self.pairs.pairs() {
            place(group, id);
        }
        let values = self.values.values(&ids, &offsets, &self.value_type)?;
        self.emit(emit_to)?;
        // SAFETY: the offsets are running sums of non-negative counts.
        let offsets = unsafe { OffsetBuffer::new_unchecked(ScalarBuffer::from(offsets)) };
        Ok(vec![list_of(offsets, values)?])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.pairs.resize(total_num_groups)?;
        let lists = state_lists(values)?;
        let values = lists.values();
        with_byte_values!(values, self.merge(lists, group_indices))
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        debug_assert_eq!(values.len(), 1);
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.values.size()
            + self.pairs.size()
            + self.dictionary_ids.capacity() * size_of::<u32>()
    }
}

/// Grouped `COUNT(DISTINCT)` of dictionaries of fixed-width values, which
/// are counted as their values.
struct DictionaryDistinctCountGroupsAccumulator {
    values: Box<dyn GroupsAccumulator>,
    value_type: DataType,
}

impl GroupsAccumulator for DictionaryDistinctCountGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        let values = cast(&values[0], &self.value_type)?;
        self.values
            .update_batch(&[values], group_indices, opt_filter, total_num_groups)
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        self.values.evaluate(emit_to)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.values.state(emit_to)
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.values
            .merge_batch(values, group_indices, total_num_groups)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        debug_assert_eq!(values.len(), 1);
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }

    fn size(&self) -> usize {
        size_of::<DataType>() + self.values.size()
    }
}

/// Grouped `COUNT(DISTINCT)` of values the row format encodes, such as
/// structs and lists: equal values have equal rows, so the rows are counted
/// as binary values, and become values again in the state.
#[derive(Debug)]
pub struct RowDistinctCountGroupsAccumulator {
    converter: RowConverter,
    rows: BytesDistinctCountGroupsAccumulator,
}

impl RowDistinctCountGroupsAccumulator {
    /// The accumulator for values of `data_type`, if the row format encodes
    /// them.
    pub fn try_new(data_type: &DataType) -> Option<Self> {
        let fields = vec![SortField::new(data_type.clone())];
        if !RowConverter::supports_fields(&fields) {
            return None;
        }
        Some(Self {
            converter: RowConverter::new(fields).ok()?,
            rows: BytesDistinctCountGroupsAccumulator::try_new(&DataType::LargeBinary)?,
        })
    }

    /// The rows of `values`, null where the value is.
    fn rows(&self, values: &ArrayRef) -> Result<ArrayRef> {
        let rows = self.converter.convert_columns(&[Arc::clone(values)])?;
        let (offsets, bytes, _) = LargeBinaryArray::from_iter_values(&rows).into_parts();
        Ok(Arc::new(LargeBinaryArray::try_new(
            offsets,
            bytes,
            values.logical_nulls(),
        )?))
    }
}

impl GroupsAccumulator for RowDistinctCountGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert_eq!(values.len(), 1);
        let rows = self.rows(&values[0])?;
        self.rows
            .update_batch(&[rows], group_indices, opt_filter, total_num_groups)
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        self.rows.evaluate(emit_to)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let state = self.rows.state(emit_to)?;
        let lists = state_lists(&state)?;
        let rows = lists.values().as_binary::<i64>();
        let parser = self.converter.parser();
        let values = self
            .converter
            .convert_rows(rows.iter().flatten().map(|row| parser.parse(row)))?
            .into_iter()
            .next()
            .ok_or_else(|| internal_datafusion_err!("A row converter of one column"))?;
        Ok(vec![list_of(lists.offsets().clone(), values)?])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        let lists = state_lists(values)?;
        let rows = self.rows(lists.values())?;
        let field = Field::new_list_field(DataType::LargeBinary, true);
        let lists = ListArray::try_new(
            Arc::new(field),
            lists.offsets().clone(),
            rows,
            lists.nulls().cloned(),
        )?;
        self.rows
            .merge_batch(&[Arc::new(lists)], group_indices, total_num_groups)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        debug_assert_eq!(values.len(), 1);
        Ok(vec![single_value_lists(&values[0], opt_filter)?])
    }

    fn size(&self) -> usize {
        self.converter.size() + self.rows.size()
    }
}

/// The accumulator of fixed-width values of `data_type`, if it is such a
/// type.
fn primitive_accumulator(data_type: &DataType) -> Option<Box<dyn GroupsAccumulator>> {
    macro_rules! primitive {
        ($t:ty) => {
            Some(Box::new(
                PrimitiveDistinctCountGroupsAccumulator::<$t>::new(data_type),
            ))
        };
    }
    match data_type {
        DataType::Int8 => Some(Box::new(AdaptiveIntegerGroups::<Int8Type>::new())),
        DataType::Int16 => Some(Box::new(AdaptiveIntegerGroups::<Int16Type>::new())),
        DataType::Int32 => Some(Box::new(AdaptiveIntegerGroups::<Int32Type>::new())),
        DataType::Int64 => Some(Box::new(IntegerDistinctCountGroupsAccumulator::<
            Int64Type,
        >::new())),
        DataType::UInt8 => Some(Box::new(AdaptiveIntegerGroups::<UInt8Type>::new())),
        DataType::UInt16 => Some(Box::new(AdaptiveIntegerGroups::<UInt16Type>::new())),
        DataType::UInt32 => Some(Box::new(AdaptiveIntegerGroups::<UInt32Type>::new())),
        DataType::UInt64 => Some(Box::new(IntegerDistinctCountGroupsAccumulator::<
            UInt64Type,
        >::new())),
        DataType::Float16 => primitive!(Float16Type),
        DataType::Float32 => primitive!(Float32Type),
        DataType::Float64 => primitive!(Float64Type),
        DataType::Decimal32(_, _) => primitive!(Decimal32Type),
        DataType::Decimal64(_, _) => primitive!(Decimal64Type),
        DataType::Decimal128(_, _) => primitive!(Decimal128Type),
        DataType::Decimal256(_, _) => primitive!(Decimal256Type),
        DataType::Date32 => Some(Box::new(DateGroups::default())),
        DataType::Date64 => primitive!(Date64Type),
        DataType::Time32(TimeUnit::Second) => primitive!(Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => primitive!(Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => primitive!(Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => primitive!(Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => primitive!(TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            primitive!(TimestampMillisecondType)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            primitive!(TimestampMicrosecondType)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            primitive!(TimestampNanosecondType)
        }
        DataType::Duration(TimeUnit::Second) => primitive!(DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => primitive!(DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => primitive!(DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => primitive!(DurationNanosecondType),
        DataType::Interval(IntervalUnit::YearMonth) => primitive!(IntervalYearMonthType),
        DataType::Interval(IntervalUnit::DayTime) => primitive!(IntervalDayTimeType),
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            primitive!(IntervalMonthDayNanoType)
        }
        _ => None,
    }
}

/// The grouped `COUNT(DISTINCT)` accumulator of values of `data_type`, or
/// `None` for a type that has none, which is counted with an accumulator for
/// each group.
pub fn distinct_count_groups_accumulator(
    data_type: &DataType,
) -> Option<Box<dyn GroupsAccumulator>> {
    if let Some(accumulator) = primitive_accumulator(data_type) {
        return Some(accumulator);
    }
    match data_type {
        DataType::Boolean => Some(Box::new(BooleanDistinctCountGroupsAccumulator::new())),
        DataType::Dictionary(_, value_type) if !is_bytes(value_type) => {
            let values = match value_type.as_ref() {
                DataType::Dictionary(_, _) => None,
                value_type => distinct_count_groups_accumulator(value_type),
            }?;
            Some(Box::new(DictionaryDistinctCountGroupsAccumulator {
                values,
                value_type: value_type.as_ref().clone(),
            }))
        }
        data_type if data_type.is_nested() => {
            let accumulator = RowDistinctCountGroupsAccumulator::try_new(data_type)?;
            Some(Box::new(accumulator))
        }
        data_type => {
            let accumulator = BytesDistinctCountGroupsAccumulator::try_new(data_type)?;
            Some(Box::new(accumulator))
        }
    }
}

/// Whether [`distinct_count_groups_accumulator`] has an accumulator for
/// values of `data_type`.
pub fn distinct_count_groups_supported(data_type: &DataType) -> bool {
    match data_type {
        DataType::Boolean => true,
        DataType::Dictionary(_, value_type) => {
            !matches!(value_type.as_ref(), DataType::Dictionary(_, _))
                && distinct_count_groups_supported(value_type)
        }
        data_type if data_type.is_nested() => {
            RowConverter::supports_fields(&[SortField::new(data_type.clone())])
        }
        data_type => is_bytes(data_type) || primitive_accumulator(data_type).is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{StringArray, StringViewArray};

    fn counts(array: &ArrayRef) -> Vec<i64> {
        array.as_primitive::<Int64Type>().values().to_vec()
    }

    #[test]
    fn date_groups_merge_sliced_states_before_and_after_a_wide_date() -> Result<()> {
        let mut dates = DateGroups::default();
        let first = PrimitiveArray::<Date32Type>::from(vec![
            Some(1),
            Some(1),
            Some(2),
            None,
            Some(7),
        ]);
        let keep = BooleanArray::from(vec![true, true, true, true, false]);
        dates.update_batch(&[Arc::new(first)], &[0, 0, 1, 1, 2], Some(&keep), 3)?;
        assert!(dates.wide.is_none());
        let state = dates.state(EmitTo::First(1))?;
        let mut merged = DateGroups::default();
        merged.merge_batch(&state, &[0], 1)?;
        let more = PrimitiveArray::<Date32Type>::from(vec![2, i32::MIN, i32::MAX, 3]);
        dates.update_batch(&[Arc::new(more)], &[0, 0, 0, 1], None, 2)?;
        assert!(dates.wide.is_some());
        let state = dates.state(EmitTo::All)?;
        merged.merge_batch(&state, &[1, 2], 3)?;
        merged.merge_batch(&state, &[1, 2], 3)?;
        assert_eq!(counts(&merged.evaluate(EmitTo::All)?), vec![1, 3, 1]);
        Ok(())
    }

    #[test]
    fn date_group_state_is_interchangeable_with_the_pair_table() -> Result<()> {
        for days in [vec![-1, 0, 1, 0], vec![i32::MIN, -1, 0, i32::MAX]] {
            let input: ArrayRef = Arc::new(PrimitiveArray::<Date32Type>::from(days));
            let groups = [0, 0, 1, 0];
            let mut old = PrimitiveDistinctCountGroupsAccumulator::<Date32Type>::new(
                &DataType::Date32,
            );
            let mut new = DateGroups::default();
            old.update_batch(std::slice::from_ref(&input), &groups, None, 3)?;
            new.update_batch(std::slice::from_ref(&input), &groups, None, 3)?;
            let old_state = old.state(EmitTo::All)?;
            let new_state = new.state(EmitTo::All)?;
            for state in [&old_state, &new_state] {
                old.merge_batch(state, &[0, 1, 2], 3)?;
                new.merge_batch(state, &[0, 1, 2], 3)?;
            }
            assert_eq!(
                counts(&old.evaluate(EmitTo::All)?),
                counts(&new.evaluate(EmitTo::All)?)
            );
        }
        Ok(())
    }

    /// Short and long strings, `distinct` of them, each `repeats` times.
    fn strings(distinct: usize, repeats: usize) -> Vec<String> {
        (0..distinct * repeats)
            .map(|row| match row % distinct {
                value if value % 2 == 0 => format!("{value}"),
                value => format!("a-value-longer-than-a-view-holds-{value}"),
            })
            .collect()
    }

    #[test]
    fn preserving_reads_keep_distinct_state() -> Result<()> {
        use arrow::array::Int32Array;
        use arrow::datatypes::Int32Type;
        let mut accumulator = IntegerDistinctCountGroupsAccumulator::<Int32Type>::new();
        let values = Arc::new(Int32Array::from(vec![
            Some(1),
            Some(2),
            Some(1),
            None,
            Some(3),
        ]));
        accumulator.update_batch(&[values], &[0, 0, 1, 2, 2], None, 4)?;

        let selection = GroupSelection::try_from_indices(&[2, 0, 3, 2], 4)?;
        let expected = Int64Array::from(vec![1, 2, 0, 1]);
        for _ in 0..2 {
            assert_eq!(
                accumulator
                    .evaluate_preserving(selection)?
                    .as_primitive::<Int64Type>(),
                &expected
            );
        }
        assert!(
            accumulator
                .evaluate_preserving(GroupSelection::try_from_indices(&[], 4)?)?
                .is_empty()
        );

        let values = Arc::new(Int32Array::from(vec![2, 4, 1]));
        accumulator.update_batch(&[values], &[0, 0, 1], None, 4)?;
        assert_eq!(
            accumulator
                .evaluate_preserving(GroupSelection::all(4))?
                .as_primitive::<Int64Type>(),
            &Int64Array::from(vec![3, 1, 1, 0])
        );
        assert!(accumulator.supports_evaluate_preserving());
        assert!(!accumulator.supports_state_preserving());
        Ok(())
    }

    /// Values whose hashes are equal are told apart by their bytes: with two
    /// bits of hash, nearly every probe meets other values.
    #[test]
    fn values_of_equal_hashes_are_distinct() -> Result<()> {
        for data_type in [DataType::Utf8, DataType::Utf8View] {
            for hash_mask in [0, 0b11, 0xFFFF_FFFF_0000_0000, 0xFFFF_FFFF] {
                let mut accumulator =
                    BytesDistinctCountGroupsAccumulator::try_new_with_hash_mask(
                        &data_type, hash_mask,
                    )
                    .unwrap();
                let strings = strings(700, 3);
                let values = cast(
                    &(Arc::new(StringArray::from_iter_values(&strings)) as ArrayRef),
                    &data_type,
                )?;
                let groups: Vec<usize> = (0..strings.len()).map(|row| row % 7).collect();
                accumulator.update_batch(&[values], &groups, None, 7)?;
                assert_eq!(accumulator.values.len, 700);
                let state = accumulator.state(EmitTo::First(3))?;
                let mut merged =
                    BytesDistinctCountGroupsAccumulator::try_new_with_hash_mask(
                        &data_type, hash_mask,
                    )
                    .unwrap();
                merged.merge_batch(&state, &[0, 1, 2], 3)?;
                merged.merge_batch(&accumulator.state(EmitTo::All)?, &[3, 4, 5, 6], 7)?;
                // 700 = 7 * 100: a value is in the one group of its number
                // modulo 7.
                assert_eq!(counts(&merged.evaluate(EmitTo::All)?), vec![100; 7]);
            }
        }
        Ok(())
    }

    /// An aggregate over ordered groups emits the groups it has passed. The
    /// values only they had are dropped, so the accumulator holds about what
    /// its open groups take however many groups pass.
    #[test]
    fn emitted_groups_release_their_values() -> Result<()> {
        for data_type in [DataType::Utf8View, DataType::Utf8, DataType::Int64] {
            let mut accumulator = distinct_count_groups_accumulator(&data_type).unwrap();
            let mut largest = 0;
            let mut total = 0;
            for step in 0..200usize {
                // Groups 0 and 1 are open; each step closes group 0.
                let strings = StringArray::from_iter_values((0..2000).map(|row| {
                    format!("a-value-longer-than-a-view-holds-{}", step * 1000 + row)
                }));
                let values = match &data_type {
                    DataType::Int64 => Arc::new(Int64Array::from_iter_values(
                        (0..2000).map(|row| (step * 1000 + row) as i64),
                    )) as ArrayRef,
                    other => cast(&(Arc::new(strings) as ArrayRef), other)?,
                };
                let groups: Vec<usize> = (0..2000).map(|row| row / 1000).collect();
                accumulator.update_batch(&[values], &groups, None, 2)?;
                let emitted = if step % 2 == 0 {
                    accumulator.evaluate(EmitTo::First(1))?
                } else {
                    let state = accumulator.state(EmitTo::First(1))?;
                    Arc::new(Int64Array::from(vec![
                        state[0].as_list::<i32>().value_length(0) as i64,
                    ]))
                };
                // A group has 1000 values: it sees them as group 1 of one
                // step and again as group 0 of the next.
                total += counts(&emitted)[0];
                largest = largest.max(accumulator.size());
            }
            assert_eq!(total, 200 * 1000, "{data_type}");
            // 200,000 values of 40 bytes passed; a few thousand are held.
            assert!(largest < 1_500_000, "{data_type}: {largest} bytes");
        }
        Ok(())
    }

    /// Long values fill blocks; a value larger than a block has one of its
    /// own, and values of the block being filled are found as others are.
    #[test]
    fn long_values_span_blocks() -> Result<()> {
        let mut accumulator =
            BytesDistinctCountGroupsAccumulator::try_new(&DataType::Utf8View).unwrap();
        let huge = "h".repeat(3 * LARGEST_BLOCK);
        let mut strings: Vec<String> =
            (0..5000).map(|row| format!("{row:0>100}")).collect();
        strings.insert(2500, huge.clone());
        strings.push(huge);
        let values: ArrayRef = Arc::new(StringViewArray::from_iter_values(&strings));
        let groups = vec![0; strings.len()];
        for _ in 0..2 {
            accumulator.update_batch(&[Arc::clone(&values)], &groups, None, 1)?;
        }
        assert!(accumulator.values.blocks.len() > 3);
        assert!(accumulator.size() > 5000 * 100 + 3 * LARGEST_BLOCK);
        let state = accumulator.state(EmitTo::All)?;
        let lists = state[0].as_list::<i32>();
        let mut seen: Vec<&str> =
            lists.values().as_string_view().iter().flatten().collect();
        assert_eq!(seen.len(), 5001);
        seen.sort_unstable();
        let mut expected: Vec<&str> =
            strings[..5001].iter().map(String::as_str).collect();
        expected.sort_unstable();
        assert_eq!(seen, expected);
        assert!(accumulator.size() < 1024);
        Ok(())
    }

    #[test]
    fn integer_sets_keep_later_groups_after_prefix_emission() -> Result<()> {
        let mut acc = IntegerDistinctCountGroupsAccumulator::<Int64Type>::new();
        let first: ArrayRef = Arc::new(Int64Array::from_iter_values(0..64));
        let groups: Vec<_> = (0..64).map(|i| i % 2).collect();
        acc.update_batch(&[first], &groups, None, 2)?;
        assert_eq!(acc.group_sets.len(), 2);
        let more: ArrayRef = Arc::new(Int64Array::from(vec![0, 1, 7, 7, 9]));
        acc.update_batch(&[more], &[0, 1, 2, 2, 3], None, 4)?;
        let state = acc.state(EmitTo::First(1))?;
        assert_eq!(counts(&acc.evaluate(EmitTo::First(1))?), vec![32]);
        acc.merge_batch(&state, &[0], 2)?;
        assert_eq!(counts(&acc.evaluate(EmitTo::All)?), vec![33, 1]);
        Ok(())
    }

    #[test]
    fn merge_dense_bucket_ordered_integer_states() -> Result<()> {
        let mut merged = IntegerDistinctCountGroupsAccumulator::<Int64Type>::new();
        for start in [0, 40_000] {
            let mut partial = IntegerDistinctCountGroupsAccumulator::<Int64Type>::new();
            let input = Int64Array::from_iter_values(start..start + 80_000);
            partial.update_batch(&[Arc::new(input)], &vec![1; 80_000], None, 3)?;
            let tail = Int64Array::from(vec![None, Some(-1), Some(start)]);
            let filter = BooleanArray::from(vec![Some(true), None, Some(true)]);
            partial.update_batch(&[Arc::new(tail)], &[0, 1, 1], Some(&filter), 3)?;
            let state = partial.state(EmitTo::All)?;
            let middle = state[0].slice(1, 1);
            let list = middle.as_list::<i32>();
            let keys = list.value(0);
            let keys = keys.as_primitive::<Int64Type>().values();
            merged.prepare_groups(3, keys.len());
            if start == 0 {
                assert!(merged.interleave_state(1, keys));
            }
            merged.merge_batch(&[middle], &[1], 3)?;
            assert!(!merged.interleave_state(1, keys));
            merged.merge_batch(&state, &[0, 1, 2], 3)?;
        }
        let prefix = merged.state(EmitTo::First(2))?;
        assert_eq!(counts(&merged.evaluate(EmitTo::All)?), vec![0]);
        let mut replay = IntegerDistinctCountGroupsAccumulator::<Int64Type>::new();
        replay.merge_batch(&prefix, &[0, 1], 2)?;
        replay.merge_batch(&prefix, &[0, 1], 2)?;
        assert_eq!(counts(&replay.evaluate(EmitTo::All)?), vec![0, 120_000]);
        Ok(())
    }

    #[test]
    fn integer_sets_extend_dense_prefix_and_account_for_allocations() -> Result<()> {
        let mut acc = IntegerDistinctCountGroupsAccumulator::<Int64Type>::new();
        let empty = acc.size();
        for group in 0..3 {
            let values = Int64Array::from_iter_values((0..64).map(|i| i / 2));
            acc.update_batch(&[Arc::new(values)], &[group; 64], None, group + 1)?;
        }
        assert_eq!(acc.group_sets.len(), 3);
        let bytes: usize = acc.group_sets.iter().map(|set| set.allocation_size()).sum();
        assert_eq!(acc.group_set_bytes, bytes);
        let values = Int64Array::from(vec![Some(1), None, Some(1), Some(1), Some(2)]);
        let filter = BooleanArray::from(vec![true, true, true, true, false]);
        acc.update_batch(&[Arc::new(values)], &[3, 4, 3, 4, 4], Some(&filter), 5)?;
        assert_eq!(acc.group_sets.len(), 3);
        let values = Int64Array::from_iter_values([1; 64]);
        acc.update_batch(&[Arc::new(values)], &[4; 64], None, 5)?;
        let prefix = acc.state(EmitTo::First(2))?;
        assert_eq!(acc.group_set_bytes, acc.group_sets[0].allocation_size());
        acc.merge_batch(&prefix, &[1, 2], 3)?;
        assert_eq!(counts(&acc.evaluate(EmitTo::All)?), vec![32, 32, 32]);
        assert_eq!(acc.size(), empty);
        Ok(())
    }

    #[test]
    fn emitting_all_integer_states_releases_the_hash_table() -> Result<()> {
        let mut acc = IntegerDistinctCountGroupsAccumulator::<Int64Type>::new();
        let empty_size = acc.size();
        let values = Int64Array::from_iter_values(0..4096);
        acc.update_batch(&[Arc::new(values)], &vec![0; 4096], None, 1)?;
        let states = acc.state(EmitTo::All)?;
        assert_eq!(acc.size(), empty_size);
        acc.merge_batch(&states, &[0], 1)?;
        assert_eq!(counts(&acc.evaluate(EmitTo::All)?), vec![4096]);
        Ok(())
    }

    /// The size reported grows with the pairs and values held, and covers
    /// the bytes of the values.
    #[test]
    fn size_covers_values_and_pairs() -> Result<()> {
        let mut strings =
            BytesDistinctCountGroupsAccumulator::try_new(&DataType::Utf8).unwrap();
        let mut numbers =
            PrimitiveDistinctCountGroupsAccumulator::<Int64Type>::new(&DataType::Int64);
        let empty = (strings.size(), numbers.size());
        let rows = 100_000usize;
        let values: Vec<String> = (0..rows).map(|row| format!("{row:0>64}")).collect();
        let groups: Vec<usize> = (0..rows).map(|row| row % 50).collect();
        let string_values: ArrayRef = Arc::new(StringArray::from_iter_values(&values));
        strings.update_batch(&[string_values], &groups, None, 50)?;
        let number_values: ArrayRef =
            Arc::new(Int64Array::from_iter_values(0..rows as i64));
        numbers.update_batch(&[number_values], &groups, None, 50)?;
        // Each value occupies 64 arena bytes, one record and at least one slot.
        assert_eq!(size_of::<Record>(), 16);
        assert!(strings.size() >= empty.0 + rows * (64 + 16 + 8));
        assert!(strings.size() < empty.0 + rows * 128);
        // A pair of a group and a 64-bit value.
        assert!(numbers.size() > empty.1 + rows * 16);
        assert!(numbers.size() < empty.1 + rows * 16 * 4);
        // The same values again take nothing more.
        let (strings_size, numbers_size) = (strings.size(), numbers.size());
        let string_values: ArrayRef = Arc::new(StringArray::from_iter_values(&values));
        strings.update_batch(&[string_values], &groups, None, 50)?;
        assert_eq!(strings.size(), strings_size);
        assert_eq!(numbers.size(), numbers_size);
        // The same values in other groups take pairs, not values.
        let other_groups: Vec<usize> = groups.iter().map(|group| group + 50).collect();
        let string_values: ArrayRef = Arc::new(StringArray::from_iter_values(&values));
        strings.update_batch(&[string_values], &other_groups, None, 100)?;
        assert_eq!(strings.values.len, rows);
        assert!(strings.size() < strings_size + rows * 8 * 4);
        assert_eq!(counts(&strings.evaluate(EmitTo::All)?), vec![2000; 100]);
        assert_eq!(strings.size(), empty.0);
        Ok(())
    }

    #[test]
    fn more_groups_than_a_pair_holds_are_an_error() {
        let mut accumulator =
            PrimitiveDistinctCountGroupsAccumulator::<Int64Type>::new(&DataType::Int64);
        let values: ArrayRef = Arc::new(Int64Array::from(vec![1]));
        let error = accumulator
            .update_batch(&[values], &[0], None, u32::MAX as usize + 1)
            .unwrap_err();
        assert!(error.to_string().contains("groups at a time"), "{error}");
    }

    /// Consecutive ids in few or many groups, as an aggregate adds them,
    /// spread over the table: a pair is found within a slot or so of where
    /// its hash points.
    #[test]
    fn pairs_spread_over_the_table() {
        for groups in [1u32, 8, 200, 100_000] {
            let mut pairs = GroupPairs::<u32>::default();
            pairs.resize(groups as usize).unwrap();
            for id in 0..300_000u32 {
                for group in [id.wrapping_mul(31) % groups, (id + 1) % groups] {
                    pairs.insert(group, id, id.pair_hash(group));
                }
            }
            let mask = pairs.slots.len() - 1;
            let mut total = 0;
            for (index, &(group, key)) in pairs.slots.iter().enumerate() {
                if group != 0 {
                    let home = key.pair_hash(group - 1) as usize & mask;
                    total += (index + pairs.slots.len() - home) & mask;
                }
            }
            let mean = total as f64 / pairs.len as f64;
            assert!(mean < 1.5, "{groups} groups: {mean} slots");
        }
    }
}
