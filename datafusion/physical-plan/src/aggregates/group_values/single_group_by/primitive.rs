// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::aggregates::group_values::GroupValues;
use arrow::array::types::{IntervalDayTime, IntervalMonthDayNano};
use arrow::array::{
    ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, NullBufferBuilder, PrimitiveArray,
    cast::AsArray,
};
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
}
hash_integer!(i8, i16, i32, i64, i128, i256);
hash_integer!(u8, u16, u32, u64);
hash_integer!(IntervalDayTime, IntervalMonthDayNano);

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
}

impl<T: ArrowPrimitiveType> GroupValuesPrimitive<T>
where
    T::Native: HashValue,
{
    pub fn new(data_type: DataType) -> Self {
        assert!(PrimitiveArray::<T>::is_compatible(&data_type));
        Self {
            data_type,
            table: GroupTable::with_capacity(64),
            values: Vec::with_capacity(128),
            null_group: None,
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
            hashes: vec![],
        }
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

        for (row, value) in array.iter().enumerate() {
            if prefetch && let Some(&ahead) = self.hashes.get(row + PREFETCH_ROWS) {
                self.table.prefetch(ahead);
            }
            let group_id = match value {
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
            groups.push(group_id)
        }
        Ok(())
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.table.size()
            + self.values.allocated_size()
            + self.hashes.allocated_size()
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
                let emitted = split_vec_min_alloc(&mut self.values, n);
                // The groups left are numbered from zero again.
                self.rebuild_table();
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
        // The groups left are indexed afresh in a table sized for them.
        self.table = GroupTable::with_capacity(self.values.len());
        self.rebuild_table();
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear();
        self.values.shrink_to(num_rows);
        self.hashes.clear();
        self.hashes.shrink_to(num_rows);
        self.table = GroupTable::with_capacity(num_rows);

        // Reset the null group index
        self.null_group = None;
    }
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
    use arrow::array::types::{Float64Type, Int32Type, Int64Type};
    use arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array};
    use arrow::datatypes::DataType;
    use datafusion_expr::EmitTo;
    use std::mem::size_of;
    use std::sync::Arc;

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
