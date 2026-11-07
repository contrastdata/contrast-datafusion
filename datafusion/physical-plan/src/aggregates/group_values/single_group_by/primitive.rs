// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::aggregates::group_values::GroupValues;
use arrow::array::types::{IntervalDayTime, IntervalMonthDayNano};
use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, NullBufferBuilder,
    PrimitiveArray, cast::AsArray,
};
use arrow::compute::{max, min};
use arrow::datatypes::{DataType, i256};
use datafusion_common::Result;
use datafusion_common::float_semantics::normalize_float;
use datafusion_common::hash_utils::RandomState;
use datafusion_common::utils::split_vec_min_alloc;
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};
use half::f16;
#[cfg(not(feature = "force_hash_collisions"))]
use std::hash::BuildHasher;
use std::sync::Arc;

/// A trait to allow hashing of floating point numbers
pub trait HashValue {
    fn hash(&self, state: &RandomState) -> u64;

    /// Return a canonical representative whose bit pattern is identical for
    /// all values that should be grouped together. Default is the identity;
    /// floats override this with [`normalize_float`] so the bit-equal
    /// `is_eq` check used during insertion follows SQL equality.
    #[inline]
    fn normalize_key(self) -> Self
    where
        Self: Sized,
    {
        self
    }

    /// How far this value is above `base`, for integers, which a dense index
    /// addresses by that distance: `None` if it is below `base`, or for types
    /// whose values are not integers.
    #[inline]
    fn above(self, _base: Self) -> Option<u64>
    where
        Self: Sized,
    {
        None
    }
}

macro_rules! hash_integer {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self)
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }
        })+
    };
    (dense: $($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self)
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }

            #[inline]
            fn above(self, base: Self) -> Option<u64> {
                (self as i128)
                    .checked_sub(base as i128)
                    .and_then(|distance| u64::try_from(distance).ok())
            }
        })+
    };
}
hash_integer!(dense: i8, i16, i32, i64, i128, u8, u16, u32, u64);
hash_integer!(i256, IntervalDayTime, IntervalMonthDayNano);

macro_rules! hash_float {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(datafusion_common::float_semantics::hash_input(*self).to_bits())
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }

            #[inline]
            fn normalize_key(self) -> Self {
                normalize_float(self)
            }
        })+
    };
}

hash_float!(f16, f32, f64);

/// A [`GroupValues`] storing a single column of primitive values
///
/// This specialization is significantly faster than using the more general
/// purpose `Row`s format
pub struct GroupValuesPrimitive<T: ArrowPrimitiveType> {
    /// The data type of the output array
    data_type: DataType,
    /// The group index of each value
    table: GroupTable<T::Native>,
    /// The group index of the null value if any
    null_group: Option<usize>,
    /// The values for each group index
    values: Vec<T::Native>,
    /// The random state used to generate hashes
    random_state: RandomState,
    /// The hashes of the values being interned
    hashes: Vec<u64>,
    /// While the values of an integer type span a small range, the group of
    /// each, found by its distance above the smallest instead of by hashing.
    /// Once they span more, `table` indexes them instead, for good.
    dense: Option<DenseIndex<T::Native>>,
}

impl<T: ArrowPrimitiveType> GroupValuesPrimitive<T>
where
    T::Native: HashValue,
{
    pub fn new(data_type: DataType) -> Self {
        assert!(PrimitiveArray::<T>::is_compatible(&data_type));
        let zero = T::Native::default();
        Self {
            data_type,
            table: GroupTable::with_capacity(64),
            values: Vec::with_capacity(128),
            null_group: None,
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
            hashes: vec![],
            dense: zero.above(zero).map(|_| DenseIndex::default()),
        }
    }

    /// Interns `array` by the dense index, widened to the batch's values if
    /// need be. Returns false, leaving `groups` empty, once the values span
    /// too much for it: the hash table indexes them from then on.
    fn intern_dense(
        &mut self,
        array: &PrimitiveArray<T>,
        groups: &mut Vec<usize>,
    ) -> bool {
        let Some(dense) = &mut self.dense else {
            return false;
        };
        if let (Some(lo), Some(hi)) = (min(array), max(array))
            && !dense.widen(lo, hi)
        {
            self.dense = None;
            self.rebuild_table();
            return false;
        }
        // Written in place rather than pushed: a push per row reads and
        // writes the vector's length through memory.
        let values = array.values();
        groups.resize(values.len(), 0);
        // The index's fields, in locals that the loop keeps in registers.
        let (base, slots) = (dense.base, dense.slots.as_mut_slice());
        match array.nulls().filter(|nulls| nulls.null_count() > 0) {
            None => {
                for (group, &value) in groups.iter_mut().zip(values.iter()) {
                    *group = dense_group(base, slots, value, &mut self.values);
                }
            }
            Some(nulls) => {
                for (row, (group, &value)) in
                    groups.iter_mut().zip(values.iter()).enumerate()
                {
                    *group = if nulls.is_valid(row) {
                        dense_group(base, slots, value, &mut self.values)
                    } else {
                        *self.null_group.get_or_insert_with(|| {
                            self.values.push(Default::default());
                            self.values.len() - 1
                        })
                    };
                }
            }
        }
        true
    }

    /// Indexes the groups `values` holds, but the null group, afresh.
    fn rebuild_table(&mut self) {
        self.table.clear();
        self.table.reserve(self.values.len(), &self.random_state);
        for (group, &value) in self.values.iter().enumerate() {
            if self.null_group != Some(group) {
                let hash = value.hash(&self.random_state);
                self.table.find_or_insert(value, hash, group);
            }
        }
    }
}

impl<T: ArrowPrimitiveType> GroupValues for GroupValuesPrimitive<T>
where
    T::Native: HashValue,
{
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);
        groups.clear();
        let array = cols[0].as_primitive::<T>();

        if self.intern_dense(array, groups) {
            return Ok(());
        }

        // Fold equivalence-class duplicates (e.g. `-0.0` → `+0.0`) so the
        // bit-equal `is_eq` matches and the stored value is the canonical
        // representative.

        let state = &self.random_state;
        self.hashes.clear();
        self.hashes.extend(
            array
                .values()
                .iter()
                .map(|value| value.normalize_key().hash(state)),
        );
        // Room for every row to start a group, so that no slot moves while
        // the rows ahead are prefetched.
        self.table.reserve(array.len(), &self.random_state);
        let prefetch = self.table.size() > PREFETCH_ABOVE_BYTES;

        groups.resize(array.len(), 0);
        for (row, value) in array.iter().enumerate() {
            if prefetch && let Some(&ahead) = self.hashes.get(row + PREFETCH_ROWS) {
                self.table.prefetch(ahead);
            }
            groups[row] = match value {
                None => *self.null_group.get_or_insert_with(|| {
                    let group_id = self.values.len();
                    self.values.push(Default::default());
                    group_id
                }),
                Some(value) => {
                    let value = value.normalize_key();
                    let next_group = self.values.len();
                    let group_id =
                        self.table
                            .find_or_insert(value, self.hashes[row], next_group);
                    if group_id == next_group {
                        self.values.push(value);
                    }
                    group_id
                }
            };
        }
        Ok(())
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.table.size()
            + self.values.allocated_size()
            + self.hashes.allocated_size()
            + self.dense.as_ref().map_or(0, DenseIndex::size)
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        fn build_primitive<T: ArrowPrimitiveType>(
            values: Vec<T::Native>,
            null_idx: Option<usize>,
        ) -> PrimitiveArray<T> {
            let nulls = null_idx.map(|null_idx| {
                let mut buffer = NullBufferBuilder::new(values.len());
                buffer.append_n_non_nulls(null_idx);
                buffer.append_null();
                buffer.append_n_non_nulls(values.len() - null_idx - 1);
                // NOTE: The inner builder must be constructed as there is at least one null
                buffer.finish().unwrap()
            });
            PrimitiveArray::<T>::new(values.into(), nulls)
        }

        let array: PrimitiveArray<T> = match emit_to {
            EmitTo::All => {
                self.table.clear();
                if let Some(dense) = &mut self.dense {
                    dense.forget(&self.values, self.null_group);
                }
                build_primitive(std::mem::take(&mut self.values), self.null_group.take())
            }
            EmitTo::First(n) => {
                let null_group = match &mut self.null_group {
                    Some(v) if *v >= n => {
                        *v -= n;
                        None
                    }
                    Some(_) => self.null_group.take(),
                    None => None,
                };
                let old_null_group = self.null_group.map(|g| g + n).or(null_group);
                if let Some(dense) = &mut self.dense {
                    dense.forget(&self.values, old_null_group);
                }
                let emitted = split_vec_min_alloc(&mut self.values, n);
                // The groups left are numbered from zero again.
                match &mut self.dense {
                    Some(dense) => dense.renumber(&self.values, self.null_group),
                    None => self.rebuild_table(),
                }
                build_primitive(emitted, null_group)
            }
        };

        Ok(vec![Arc::new(array.with_data_type(self.data_type.clone()))])
    }

    fn values_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        selection.validate_num_groups(self.values.len())?;
        let values: Vec<T::Native> =
            selection.iter().map(|index| self.values[index]).collect();
        let nulls = if let Some(null_group) = self.null_group {
            let mut nulls = NullBufferBuilder::new(values.len());
            for index in selection.iter() {
                if index == null_group {
                    nulls.append_null();
                } else {
                    nulls.append_non_null();
                }
            }
            nulls.finish()
        } else {
            None
        };
        let array = PrimitiveArray::<T>::new(values.into(), nulls)
            .with_data_type(self.data_type.clone());
        Ok(vec![Arc::new(array)])
    }

    fn supports_values_preserving(&self) -> bool {
        true
    }

    fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
        self.hashes = Vec::new();
        // The groups left are indexed afresh in a table sized for them,
        // unless the dense index holds them.
        if self.dense.is_none() {
            self.table = GroupTable::with_capacity(self.values.len());
            self.rebuild_table();
        }
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        if let Some(dense) = &mut self.dense {
            *dense = DenseIndex::default();
        }
        self.values.clear();
        self.values.shrink_to(num_rows);
        self.hashes.clear();
        self.hashes.shrink_to(num_rows);
        self.table = GroupTable::with_capacity(num_rows);

        // Reset the null group index
        self.null_group = None;
    }
}

/// The most values a dense index spans: its slots then take 16 KiB, which
/// stay in the core first-level cache beside the accumulators of the groups.
/// Small ids, years and dates over a decade fit; wider keys are hashed.
const MAX_DENSE_SPAN: u64 = 1 << 12;
/// The group of a value no row has had yet, in a dense index.
const NO_GROUP: u32 = u32::MAX;

/// The groups of integers within a small range, by their distance above its
/// smallest: one slot per value of the range. It assigns groups in the order
/// values first appear, as the hash table does.
#[derive(Debug)]
struct DenseIndex<N> {
    base: N,
    slots: Vec<u32>,
}

impl<N: Default> Default for DenseIndex<N> {
    fn default() -> Self {
        Self {
            base: N::default(),
            slots: vec![],
        }
    }
}

impl<N: ArrowNativeTypeOp + HashValue> DenseIndex<N> {
    /// Makes the index span `lo..=hi` as well, if that keeps it within
    /// [`MAX_DENSE_SPAN`]; whether it does. Widening doubles the span at least,
    /// so that values arriving in order widen it a few times only.
    fn widen(&mut self, lo: N, hi: N) -> bool {
        let span = self.slots.len() as u64;
        // The new base, and how far the old one is above it.
        let (base, shift) = if span == 0 {
            (lo, 0)
        } else if lo.above(self.base).is_some() {
            (self.base, 0)
        } else {
            match self.base.above(lo) {
                Some(shift) => (lo, shift),
                None => return false,
            }
        };
        let Some(top) = hi.above(base) else {
            return false;
        };
        if span > 0 && shift == 0 && top < span {
            return true;
        }
        let needed = top.saturating_add(1).max(shift.saturating_add(span));
        if needed > MAX_DENSE_SPAN {
            return false;
        }
        let len = needed.max((span * 2).clamp(64, MAX_DENSE_SPAN)) as usize;
        let mut slots = vec![NO_GROUP; len];
        let shift = shift as usize;
        slots[shift..shift + self.slots.len()].copy_from_slice(&self.slots);
        self.slots = slots;
        self.base = base;
        true
    }

    /// Empties the slots of `values`, the values of the groups it indexes.
    fn forget(&mut self, values: &[N], null_group: Option<usize>) {
        for (group, &value) in values.iter().enumerate() {
            if null_group != Some(group)
                && let Some(index) = value.above(self.base)
            {
                self.slots[index as usize] = NO_GROUP;
            }
        }
    }

    /// Indexes `values` as the groups numbered from zero.
    fn renumber(&mut self, values: &[N], null_group: Option<usize>) {
        for (group, &value) in values.iter().enumerate() {
            if null_group != Some(group)
                && let Some(index) = value.above(self.base)
            {
                self.slots[index as usize] = group as u32;
            }
        }
    }

    fn size(&self) -> usize {
        self.slots.capacity() * size_of::<u32>()
    }
}

/// The group of `value`, which is within the span of the dense index with
/// `base` and `slots`; `values` holds the value of each group, and gains this
/// one if it is new.
#[inline]
fn dense_group<N: HashValue + Copy>(
    base: N,
    slots: &mut [u32],
    value: N,
    values: &mut Vec<N>,
) -> usize {
    let index = value.above(base).unwrap_or(u64::MAX) as usize;
    let slot = &mut slots[index];
    if *slot == NO_GROUP {
        *slot = values.len() as u32;
        values.push(value);
    }
    *slot as usize
}

/// Tables larger than this are probed with the slots of rows ahead
/// prefetched.
const PREFETCH_ABOVE_BYTES: usize = 1 << 20;
/// How many rows ahead a lookup prefetches its slot: enough to cover a memory
/// access.
const PREFETCH_ROWS: usize = 16;
/// The group index of an empty slot.
const EMPTY: usize = usize::MAX;

/// An open-addressing table, probed linearly, from values to their group
/// indices. Each slot holds the value beside its group index, so that finding
/// a value takes one access to memory, which a batch prefetches for the rows
/// ahead; at most half the slots are full.
struct GroupTable<N> {
    slots: Vec<Slot<N>>,
    /// The top `64 - shift` bits of a value's hash pick its first slot.
    shift: u32,
    len: usize,
}

#[derive(Clone, Copy)]
struct Slot<N> {
    value: N,
    group: usize,
}

impl<N: ArrowNativeTypeOp> Slot<N> {
    fn empty() -> Self {
        Self {
            value: N::default(),
            group: EMPTY,
        }
    }
}

impl<N: ArrowNativeTypeOp + HashValue> GroupTable<N> {
    /// A table with room for `groups` values.
    fn with_capacity(groups: usize) -> Self {
        // Two slots at least, so that a hash keeps a bit to pick one.
        let capacity = groups.saturating_mul(2).next_power_of_two().max(2);
        Self {
            slots: vec![Slot::empty(); capacity],
            shift: 64 - capacity.trailing_zeros(),
            len: 0,
        }
    }

    fn first_slot(&self, hash: u64) -> usize {
        (hash >> self.shift) as usize
    }

    /// Makes room for `additional` more values, moving every slot if the
    /// table grows.
    fn reserve(&mut self, additional: usize, state: &RandomState) {
        let needed = (self.len + additional).saturating_mul(2);
        if needed <= self.slots.len() {
            return;
        }
        let capacity = needed.next_power_of_two();
        let old = std::mem::replace(&mut self.slots, vec![Slot::empty(); capacity]);
        self.shift = 64 - capacity.trailing_zeros();
        let mask = capacity - 1;
        for slot in old.into_iter().filter(|slot| slot.group != EMPTY) {
            let mut index = self.first_slot(slot.value.hash(state));
            while self.slots[index].group != EMPTY {
                index = (index + 1) & mask;
            }
            self.slots[index] = slot;
        }
    }

    /// The group of `value`, which becomes `group` if the table did not hold
    /// it. The table must have room for it.
    fn find_or_insert(&mut self, value: N, hash: u64, group: usize) -> usize {
        let mask = self.slots.len() - 1;
        let mut index = self.first_slot(hash);
        loop {
            let slot = &mut self.slots[index];
            if slot.group == EMPTY {
                *slot = Slot { value, group };
                self.len += 1;
                return group;
            }
            if slot.value.is_eq(value) {
                return slot.group;
            }
            index = (index + 1) & mask;
        }
    }

    fn prefetch(&self, hash: u64) {
        crate::common::prefetch(&self.slots[self.first_slot(hash)]);
    }

    fn clear(&mut self) {
        self.slots.fill(Slot::empty());
        self.len = 0;
    }

    fn size(&self) -> usize {
        self.slots.capacity() * size_of::<Slot<N>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::types::{Float64Type, Int8Type, Int32Type, Int64Type, UInt64Type};
    use arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array};
    use arrow::datatypes::DataType;
    use datafusion_expr::EmitTo;
    use std::mem::size_of;
    use std::sync::Arc;

    /// The groups a hash table assigns: in the order values first appear,
    /// NULL among them, numbered from zero again after the first are emitted.
    #[derive(Default)]
    struct Reference {
        values: Vec<Option<i128>>,
    }

    impl Reference {
        fn intern(&mut self, value: Option<i128>) -> usize {
            match self.values.iter().position(|v| *v == value) {
                Some(group) => group,
                None => {
                    self.values.push(value);
                    self.values.len() - 1
                }
            }
        }

        fn emit(&mut self, n: usize) -> Vec<Option<i128>> {
            self.values.drain(..n).collect()
        }
    }

    /// Interns `batches` (each sliced at an offset), emitting the first
    /// groups after every `emit_every` batches, and checks each step against
    /// the [`Reference`]. Returns the group values.
    fn check<T: ArrowPrimitiveType>(
        data_type: DataType,
        batches: &[Vec<Option<T::Native>>],
        emit_every: usize,
        widen: impl Fn(T::Native) -> i128,
    ) -> GroupValuesPrimitive<T>
    where
        T::Native: HashValue,
    {
        let mut gv = GroupValuesPrimitive::<T>::new(data_type);
        let mut reference = Reference::default();
        let mut groups = vec![];
        for (index, batch) in batches.iter().enumerate() {
            let mut padded = vec![None];
            padded.extend(batch.iter().copied());
            let array: ArrayRef =
                Arc::new(PrimitiveArray::<T>::from_iter(padded).slice(1, batch.len()));
            gv.intern(&[array], &mut groups).unwrap();
            let expected: Vec<usize> = batch
                .iter()
                .map(|value| reference.intern(value.map(&widen)))
                .collect();
            assert_eq!(groups, expected, "batch {index}");
            assert_eq!(gv.len(), reference.values.len());
            if emit_every > 0 && index % emit_every == emit_every - 1 {
                let n = gv.len() / 3;
                let emitted = gv.emit(EmitTo::First(n)).unwrap();
                let emitted = emitted[0].as_primitive::<T>();
                let emitted: Vec<Option<i128>> =
                    emitted.iter().map(|v| v.map(&widen)).collect();
                assert_eq!(emitted, reference.emit(n), "emitted after batch {index}");
            }
        }
        gv
    }

    /// Batches of `rows` values from `lo..lo + span`, a tenth of them NULL.
    fn batches(count: usize, rows: usize, lo: i64, span: i64) -> Vec<Vec<Option<i64>>> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        (0..count)
            .map(|_| {
                (0..rows)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let r = (state >> 33) as i64;
                        (r % 10 != 0).then(|| lo + r % span)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn dense_groups_follow_first_appearance_through_emits() {
        let gv =
            check::<Int64Type>(DataType::Int64, &batches(40, 997, -50, 101), 3, |v| {
                v as i128
            });
        assert!(gv.dense.is_some());
    }

    #[test]
    fn dense_index_widens_below_and_above() {
        let mut all = batches(3, 500, 1000, 50);
        all.extend(batches(3, 500, 100, 50));
        all.extend(batches(3, 500, 3_000, 50));
        all.extend(batches(3, 500, 900, 300));
        let gv = check::<Int64Type>(DataType::Int64, &all, 4, |v| v as i128);
        assert!(gv.dense.is_some());
    }

    #[test]
    fn values_spanning_more_move_to_the_hash_table_for_good() {
        let mut all = batches(4, 500, 0, 100);
        all.push(vec![Some(5), Some(10_000_000), None, Some(7)]);
        all.extend(batches(4, 500, 0, 100));
        let gv = check::<Int64Type>(DataType::Int64, &all, 2, |v| v as i128);
        assert!(gv.dense.is_none());
    }

    #[test]
    fn extreme_values_are_grouped_by_the_hash_table() {
        let all = vec![
            vec![Some(1i64), Some(2)],
            vec![Some(i64::MIN), Some(i64::MAX), None, Some(1)],
            vec![Some(i64::MAX), Some(2), Some(i64::MIN)],
        ];
        let gv = check::<Int64Type>(DataType::Int64, &all, 0, |v| v as i128);
        assert!(gv.dense.is_none());
        let all = vec![
            vec![Some(u64::MAX), Some(0)],
            vec![Some(3u64), Some(u64::MAX)],
        ];
        check::<UInt64Type>(DataType::UInt64, &all, 0, |v| v as i128);
        // All of i8 fits.
        let all: Vec<Vec<Option<i8>>> = vec![(i8::MIN..=i8::MAX).map(Some).collect()];
        let gv = check::<Int8Type>(DataType::Int8, &all, 0, |v| v as i128);
        assert!(gv.dense.is_some());
    }

    #[test]
    fn dense_groups_start_again_after_emitting_all() {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);
        let mut groups = vec![];
        let array: ArrayRef =
            Arc::new(Int32Array::from(vec![Some(7), None, Some(3), Some(7)]));
        gv.intern(&[Arc::clone(&array)], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 2, 0]);
        let emitted = gv.emit(EmitTo::All).unwrap();
        assert_eq!(emitted[0].len(), 3);
        assert!(gv.is_empty());
        let array: ArrayRef = Arc::new(Int32Array::from(vec![Some(3), Some(9), Some(3)]));
        gv.intern(&[array], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 0]);
        assert!(gv.dense.is_some());
    }

    /// Floats are hashed: their values are not integers.
    #[test]
    fn floats_have_no_dense_index() {
        let gv = GroupValuesPrimitive::<Float64Type>::new(DataType::Float64);
        assert!(gv.dense.is_none());
    }

    /// Mirror of the `EmitTo::take_needed` regression test, applied to the
    /// concrete `GroupValuesPrimitive` accumulator.
    ///
    /// When `n` is small, the old `split_off(n) + swap` pattern used inside
    /// `emit(EmitTo::First(n))` left `self.values` with a small fresh allocation
    /// and returned the emitted prefix carrying the original large backing.
    ///
    /// With `split_vec_min_alloc` and `n * 2 <= len`, the drain branch is taken:
    /// the emitted prefix gets a compact allocation and `self.values` retains the
    /// original large one.
    #[test]
    fn emit_first_small_n_allocates_minimally() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);

        // Intern 20 distinct values; `new()` pre-allocates capacity 128 for `values`.
        let arr: ArrayRef = Arc::new(Int32Array::from_iter_values(0..20i32));
        let mut groups = vec![];
        gv.intern(&[arr], &mut groups)?;
        let capacity_before = gv.values.capacity(); // 128

        // n=4, n*2=8 <= len=20 -> drain branch
        let emitted = gv.emit(EmitTo::First(4))?;

        assert_eq!(emitted[0].len(), 4);

        // `self.values` must retain its original large allocation.
        // Old split_off+swap left it with a fresh small allocation (~16).
        assert_eq!(
            gv.values.capacity(),
            capacity_before,
            "self.values capacity {} should equal original {} after small First(n) emit",
            gv.values.capacity(),
            capacity_before,
        );

        Ok(())
    }

    #[test]
    fn test_exact_hash_table_allocation_accounting() {
        let mut group_values = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);
        let self_size = size_of::<GroupValuesPrimitive<Int32Type>>();
        let accounted = |gv: &GroupValuesPrimitive<Int32Type>| {
            self_size
                + gv.values.allocated_size()
                + gv.hashes.allocated_size()
                + gv.table.size()
        };

        // 1. Initial state: the constructor makes room for 64 groups, so the
        //    table already has a nonzero retained allocation.
        let initial_table_bytes = group_values.table.size();
        assert!(group_values.table.slots.len() >= 128);
        assert!(initial_table_bytes > 0);
        assert_eq!(group_values.size(), accounted(&group_values));

        // 2. Insert keys and observe table allocation growth
        let num_distinct = 500_i32;
        let arr: ArrayRef = Arc::new(Int32Array::from_iter_values(0..num_distinct));
        let mut groups = vec![];
        group_values.intern(&[arr], &mut groups).unwrap();
        assert_eq!(groups.len(), num_distinct as usize);

        let table_bytes = group_values.table.size();
        assert!(group_values.table.slots.len() >= 2 * num_distinct as usize);
        assert!(table_bytes > initial_table_bytes);
        assert_eq!(group_values.size(), accounted(&group_values));

        // 3. Partial emit (EmitTo::First)
        let emit_count = 200;
        let emitted = group_values.emit(EmitTo::First(emit_count)).unwrap();
        assert_eq!(emitted[0].len(), emit_count);
        assert_eq!(group_values.len(), (num_distinct as usize) - emit_count);

        // Retained capacity is still charged until the table releases it
        assert_eq!(group_values.table.size(), table_bytes);
        assert_eq!(group_values.size(), accounted(&group_values));

        // 4. Emit all (EmitTo::All)
        let remaining_count = group_values.len();
        let emitted_all = group_values.emit(EmitTo::All).unwrap();
        assert_eq!(emitted_all[0].len(), remaining_count);
        assert_eq!(group_values.len(), 0);

        // Clear preserves table capacity
        assert_eq!(group_values.table.size(), table_bytes);

        // 5. clear_shrink: releases/shrinks table capacity
        group_values.clear_shrink(16);
        let shrunken_table_bytes = group_values.table.size();
        assert!(shrunken_table_bytes < table_bytes);
        assert_eq!(group_values.size(), accounted(&group_values));

        // 6. Reinsert new distinct values into the shrunken table
        let new_arr: ArrayRef = Arc::new(Int32Array::from_iter_values(
            num_distinct..(num_distinct * 2),
        ));
        group_values.intern(&[new_arr], &mut groups).unwrap();
        assert_eq!(groups.len(), num_distinct as usize);
        assert!(group_values.table.size() > shrunken_table_bytes);
        assert_eq!(group_values.size(), accounted(&group_values));
    }

    #[test]
    fn clear_shrink_reset_null_group() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);

        // Intern some values including a null
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(2)]));
        let mut groups = vec![];
        gv.intern(&[arr], &mut groups)?;

        assert_eq!(groups.len(), 3);

        let null_group = groups[1];
        assert_eq!(null_group, 1);

        // Clear and shrink
        gv.clear_shrink(0);

        let arr: ArrayRef = Arc::new(Int32Array::from(vec![None::<i32>]));
        let mut groups = vec![];
        gv.intern(&[arr], &mut groups)?;
        assert_eq!(groups.len(), 1);

        let new_null_group = groups[0];
        assert_eq!(new_null_group, 0);

        Ok(())
    }

    /// A value keeps the group it was first given while the table grows past
    /// the size where lookups prefetch, and emitting the first groups numbers
    /// the others from zero.
    #[test]
    fn values_keep_their_groups_as_the_table_grows_and_emits() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        // Distinct values, scattered: 1_000_003 is prime.
        let values: Vec<i64> = (0..300_000).map(|i| i * 7919 % 1_000_003).collect();
        let mut groups = vec![];
        for _ in 0..2 {
            for (chunk, start) in values.chunks(8192).zip((0..).step_by(8192)) {
                let array: ArrayRef = Arc::new(Int64Array::from(chunk.to_vec()));
                gv.intern(&[array], &mut groups)?;
                assert!(groups.iter().enumerate().all(|(i, &g)| g == start + i));
            }
        }
        assert!(gv.table.size() > PREFETCH_ABOVE_BYTES);
        assert_eq!(gv.len(), values.len());

        let n = 1000;
        assert_eq!(gv.emit(EmitTo::First(n))?[0].len(), n);
        let array: ArrayRef = Arc::new(Int64Array::from(values[..2 * n].to_vec()));
        gv.intern(&[array], &mut groups)?;
        let renumbered = values.len() - n;
        let expected: Vec<usize> = (renumbered..renumbered + n).chain(0..n).collect();
        assert_eq!(groups, expected);
        Ok(())
    }

    #[test]
    fn nulls_share_a_group_and_signed_zeros_too() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Float64Type>::new(DataType::Float64);
        let array: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(0.0),
            None,
            Some(-0.0),
            Some(1.5),
            None,
        ]));
        let mut groups = vec![];
        gv.intern(&[array], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 0, 2, 1]);
        let emitted = gv.emit(EmitTo::All)?;
        assert_eq!(emitted[0].null_count(), 1);
        Ok(())
    }
}
