// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! A [`GroupValues`] for a single column of integers, which groups values
//! within a small range by their distance above the smallest, and others in
//! an open-addressing hash table while it stays in cache, and a
//! [`GroupHashTable`] past that.

use crate::aggregates::group_values::GroupValues;
use crate::aggregates::group_values::HashValue;
use crate::aggregates::group_values::single_group_by::primitive::GroupValuesPrimitive;
use arrow::array::types::{IntervalDayTime, IntervalMonthDayNano};
use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, NullBufferBuilder,
    PrimitiveArray, cast::AsArray,
};
use arrow::compute::{max, min};
use arrow::datatypes::{DataType, i256};
use datafusion_common::hash_utils::RandomState;
use datafusion_common::utils::memory::estimate_peak_capacity;
use datafusion_common::utils::split_vec_min_alloc;
use datafusion_common::{Result, internal_err};
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};
use datafusion_physical_expr_common::group_hash_table::GroupHashTable;
use half::f16;
use std::mem::size_of;
use std::sync::Arc;

/// The most values a dense index spans, so that its 16 KiB of slots stay in the L1 cache.
const MAX_DENSE_SPAN: u64 = 1 << 12;
/// The group of an empty slot in a dense index.
const DENSE_EMPTY: u32 = u32::MAX;
/// The most bytes of the linear-probing table, which stays in a core's cache:
/// past them, the groups move to a [`GroupHashTable`], whose lookups prefetch,
/// whose entries hold a 4-byte group and which fills more of its slots, so that
/// it takes less memory and moves less of it as it grows.
const SMALL_TABLE_BYTES: usize = 1 << 20;
/// The group of an empty slot in the hash table.
const TABLE_EMPTY: usize = usize::MAX;

/// An integer a dense index addresses by its distance above a base.
pub(crate) trait DenseValue: HashValue + ArrowNativeTypeOp {
    /// The distance of this value above `base`, or `None` if it is below.
    fn offset_from(self, base: Self) -> Option<u64>;
}

macro_rules! dense_value {
    ($($t:ty),+) => {
        $(impl DenseValue for $t {
            #[inline]
            fn offset_from(self, base: Self) -> Option<u64> {
                (self as i128)
                    .checked_sub(base as i128)
                    .and_then(|distance| u64::try_from(distance).ok())
            }
        })+
    };
}
dense_value!(i8, i16, i32, i64, i128, u8, u16, u32, u64);

/// The native type of a primitive group key, which picks the [`GroupValues`]
/// for a column of it: [`GroupValuesDense`] for integers, and
/// [`GroupValuesPrimitive`] for other types.
pub(crate) trait PrimitiveGroupKey: Sized {
    /// The [`GroupValues`] for a column of `T`.
    fn group_values<T: ArrowPrimitiveType<Native = Self>>(
        data_type: DataType,
    ) -> Box<dyn GroupValues>;
}

macro_rules! group_key {
    ($group_values:ident: $($t:ty),+) => {
        $(impl PrimitiveGroupKey for $t {
            fn group_values<T: ArrowPrimitiveType<Native = Self>>(
                data_type: DataType,
            ) -> Box<dyn GroupValues> {
                Box::new($group_values::<T>::new(data_type))
            }
        })+
    };
}
group_key!(GroupValuesDense: i8, i16, i32, i64, i128, u8, u16, u32, u64);
group_key!(
    GroupValuesPrimitive: i256, IntervalDayTime, IntervalMonthDayNano, f16, f32, f64
);

/// A [`GroupValues`] storing a single column of integers.
///
/// While the values span a small range, it finds the group of each by its
/// distance above the smallest; once they span more, by hashing, which a
/// value equal to the one before it skips.
pub(crate) struct GroupValuesDense<T: ArrowPrimitiveType> {
    /// The data type of the output array
    data_type: DataType,
    /// The group index of each value
    table: Table<T::Native>,
    /// The group index of the null value if any
    null_group: Option<usize>,
    /// The values for each group index
    values: Vec<T::Native>,
    /// The random state used to generate hashes
    random_state: RandomState,
    /// The hashes of the values being interned
    hashes: Vec<u64>,
    /// While the values span a small range, the group of each, found by its
    /// distance above the smallest instead of by hashing. Once they span
    /// more, `table` indexes them instead, for good.
    dense: Option<DenseIndex<T::Native>>,
    /// The groups an earlier run reached, which the large table makes room for
    /// once the groups move to it.
    expected_groups: usize,
}

impl<T: ArrowPrimitiveType> GroupValuesDense<T>
where
    T::Native: DenseValue,
{
    pub(crate) fn new(data_type: DataType) -> Self {
        assert!(PrimitiveArray::<T>::is_compatible(&data_type));
        Self {
            data_type,
            table: Table::Small(GroupTable::with_capacity(64)),
            values: Vec::with_capacity(128),
            null_group: None,
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
            hashes: vec![],
            dense: Some(DenseIndex::default()),
            expected_groups: 0,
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

    /// Indexes the groups `values` holds, but the null group, afresh, in the
    /// small table while they fit it.
    fn rebuild_table(&mut self) {
        let state = &self.random_state;
        if GroupTable::<T::Native>::bytes_to_hold(self.values.len()) <= SMALL_TABLE_BYTES
        {
            let mut table = GroupTable::with_capacity(self.values.len());
            for (group, &value) in self.values.iter().enumerate() {
                if self.null_group != Some(group) {
                    table.find_or_insert(value, value.hash(state), group);
                }
            }
            self.table = Table::Small(table);
        } else {
            self.table = Table::Large(large_table(
                &self.values,
                self.null_group,
                state,
                self.expected_groups,
            ));
        }
    }

    /// Interns a batch without nulls whose values come in `runs` runs of equal
    /// values, as a column the data is sorted or clustered by does: one lookup
    /// per run, and no hash for the rows that repeat the one before them.
    fn intern_runs(
        &mut self,
        values: &[T::Native],
        runs: usize,
        groups: &mut Vec<usize>,
    ) {
        let state = &self.random_state;
        if matches!(self.table, Table::Small(_))
            && GroupTable::<T::Native>::bytes_to_hold(self.values.len() + runs)
                > SMALL_TABLE_BYTES
        {
            self.table = Table::Large(large_table(
                &self.values,
                self.null_group,
                state,
                self.expected_groups,
            ));
        }
        if let Table::Small(table) = &mut self.table {
            table.reserve(runs, state);
        }
        groups.resize(values.len(), 0);
        let mut start = 0;
        while start < values.len() {
            let value = values[start];
            let end = start
                + values[start..]
                    .iter()
                    .position(|other| !other.is_eq(value))
                    .unwrap_or(values.len() - start);
            let hash = value.hash(state);
            let next_group = self.values.len();
            let group = match &mut self.table {
                Table::Small(table) => table.find_or_insert(value, hash, next_group),
                Table::Large(table) => {
                    match table.find(hash, |(found, _)| found.is_eq(value)) {
                        Some(&(_, group)) => group as usize,
                        None => {
                            table.insert(
                                hash,
                                (value, next_group as u32),
                                |(value, _)| value.hash(state),
                            );
                            next_group
                        }
                    }
                }
            };
            if group == next_group {
                self.values.push(value);
            }
            groups[start..end].fill(group);
            start = end;
        }
    }
}

impl<T: ArrowPrimitiveType> GroupValues for GroupValuesDense<T>
where
    T::Native: DenseValue,
{
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);
        groups.clear();
        let array = cols[0].as_primitive::<T>();
        if self.intern_dense(array, groups) {
            return Ok(());
        }

        let groups_after = self.values.len().saturating_add(array.len());
        if groups_after > u32::MAX as usize {
            return internal_err!("more than {} groups of one integer column", u32::MAX);
        }
        if array.null_count() == 0
            && let Some(runs) = long_runs(array.values())
        {
            self.intern_runs(array.values(), runs, groups);
            return Ok(());
        }

        let state = &self.random_state;
        self.hashes.clear();
        self.hashes
            .extend(array.values().iter().map(|value| value.hash(state)));
        groups.resize(array.len(), 0);
        if matches!(self.table, Table::Small(_))
            && GroupTable::<T::Native>::bytes_to_hold(groups_after) > SMALL_TABLE_BYTES
        {
            // The groups outgrow the cache: they move to the large table.
            self.table = Table::Large(large_table(
                &self.values,
                self.null_group,
                state,
                self.expected_groups,
            ));
        }
        let (values, null, hashes) =
            (&mut self.values, &mut self.null_group, &self.hashes);
        match &mut self.table {
            Table::Small(table) => {
                // Room for every row to start a group.
                table.reserve(array.len(), state);
                let mut last: Option<(T::Native, usize)> = None;
                for (row, value) in array.iter().enumerate() {
                    groups[row] = match (value, last) {
                        (None, _) => null_group(null, values),
                        (Some(value), Some((previous, group)))
                            if previous.is_eq(value) =>
                        {
                            group
                        }
                        (Some(value), _) => {
                            let next_group = values.len();
                            let group =
                                table.find_or_insert(value, hashes[row], next_group);
                            if group == next_group {
                                values.push(value);
                            }
                            last = Some((value, group));
                            group
                        }
                    };
                }
            }
            Table::Large(table) => {
                let mut last: Option<(T::Native, usize)> = None;
                for (row, value) in array.iter().enumerate() {
                    table.prefetch_ahead(hashes, row);
                    groups[row] = match (value, last) {
                        (None, _) => null_group(null, values),
                        (Some(value), Some((previous, group)))
                            if previous.is_eq(value) =>
                        {
                            group
                        }
                        (Some(value), _) => {
                            let hash = hashes[row];
                            let group =
                                match table.find(hash, |(found, _)| found.is_eq(value)) {
                                    Some(&(_, group)) => group as usize,
                                    None => {
                                        let group = values.len();
                                        values.push(value);
                                        table.insert(
                                            hash,
                                            (value, group as u32),
                                            |(value, _)| value.hash(state),
                                        );
                                        group
                                    }
                                };
                            last = Some((value, group));
                            group
                        }
                    };
                }
            }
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

    fn size_to_intern(&self, num_rows: usize) -> usize {
        // The table may index every value: it rebuilds from them once the dense
        // index gives up.
        let groups = self.values.len().saturating_add(num_rows);
        size_of::<Self>()
            + self.table.size_to_hold(groups)
            + estimate_peak_capacity(self.values.capacity(), groups)
                * size_of::<T::Native>()
            + estimate_peak_capacity(self.hashes.capacity(), num_rows) * size_of::<u64>()
            + self.dense.as_ref().map_or(0, DenseIndex::size_to_widen)
    }

    fn size_to_reserve(&self, groups: usize) -> usize {
        GroupHashTable::<(T::Native, u32)>::size_for_capacity(groups)
    }

    fn reserve_groups(&mut self, groups: usize) {
        self.expected_groups = groups;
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
                self.table = Table::Small(GroupTable::with_capacity(64));
                if let Some(dense) = &mut self.dense {
                    dense.clear_slots(&self.values, self.null_group);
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
                    dense.clear_slots(&self.values, old_null_group);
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
        self.table =
            if GroupTable::<T::Native>::bytes_to_hold(num_rows) <= SMALL_TABLE_BYTES {
                Table::Small(GroupTable::with_capacity(num_rows))
            } else {
                Table::Large(GroupHashTable::with_capacity(num_rows))
            };
        self.null_group = None;
    }
}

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

impl<N: DenseValue> DenseIndex<N> {
    /// Widens the index to span `lo..=hi` too, at least doubling it; returns false
    /// if that exceeds [`MAX_DENSE_SPAN`].
    fn widen(&mut self, lo: N, hi: N) -> bool {
        let span = self.slots.len() as u64;
        // The new base, and how far the old one is above it.
        let (base, shift) = if span == 0 {
            (lo, 0)
        } else if lo.offset_from(self.base).is_some() {
            (self.base, 0)
        } else {
            match self.base.offset_from(lo) {
                Some(shift) => (lo, shift),
                None => return false,
            }
        };
        let Some(top) = hi.offset_from(base) else {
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
        let mut slots = vec![DENSE_EMPTY; len];
        let shift = shift as usize;
        slots[shift..shift + self.slots.len()].copy_from_slice(&self.slots);
        self.slots = slots;
        self.base = base;
        true
    }

    /// Empties the slots of `values`, the values of the groups it indexes.
    fn clear_slots(&mut self, values: &[N], null_group: Option<usize>) {
        for (group, &value) in values.iter().enumerate() {
            if null_group != Some(group)
                && let Some(index) = value.offset_from(self.base)
            {
                self.slots[index as usize] = DENSE_EMPTY;
            }
        }
    }

    /// Indexes `values` as the groups numbered from zero.
    fn renumber(&mut self, values: &[N], null_group: Option<usize>) {
        for (group, &value) in values.iter().enumerate() {
            if null_group != Some(group)
                && let Some(index) = value.offset_from(self.base)
            {
                self.slots[index as usize] = group as u32;
            }
        }
    }

    fn size(&self) -> usize {
        self.slots.capacity() * size_of::<u32>()
    }

    /// The most bytes the index holds while it widens: its slots and the new ones.
    fn size_to_widen(&self) -> usize {
        self.size() + MAX_DENSE_SPAN as usize * size_of::<u32>()
    }
}

/// The group of `value`, which is within the span of the dense index with
/// `base` and `slots`; `values` holds the value of each group, and gains this
/// one if it is new.
#[inline]
fn dense_group<N: DenseValue>(
    base: N,
    slots: &mut [u32],
    value: N,
    values: &mut Vec<N>,
) -> usize {
    let index = value.offset_from(base).unwrap_or(u64::MAX) as usize;
    let slot = &mut slots[index];
    if *slot == DENSE_EMPTY {
        *slot = values.len() as u32;
        values.push(value);
    }
    *slot as usize
}

/// The mean length of a run of equal values from which a batch is interned run
/// by run.
const MIN_MEAN_RUN: usize = 8;

/// The number of runs of equal values in `values`, if they are long enough on
/// average to intern run by run. Eight rows spread over the batch are probed
/// first, as the packed keys do, so that a batch without runs is not scanned.
fn long_runs<N: ArrowNativeTypeOp>(values: &[N]) -> Option<usize> {
    let stride = values.len() / 8;
    if stride < 8
        || (0..8)
            .filter(|i| values[i * stride].is_eq(values[i * stride + 1]))
            .count()
            < 6
    {
        return None;
    }
    let changes = values
        .iter()
        .zip(&values[1..])
        .filter(|(previous, value)| !previous.is_eq(**value))
        .count();
    let runs = changes + 1;
    (runs * MIN_MEAN_RUN <= values.len()).then_some(runs)
}

/// The group of the null value, which becomes the next group if there is none.
fn null_group<N: Default>(null: &mut Option<usize>, values: &mut Vec<N>) -> usize {
    *null.get_or_insert_with(|| {
        values.push(N::default());
        values.len() - 1
    })
}

/// The large table of the groups of `values`, but the null group.
fn large_table<N: ArrowNativeTypeOp + HashValue>(
    values: &[N],
    null_group: Option<usize>,
    state: &RandomState,
    expected_groups: usize,
) -> GroupHashTable<(N, u32)> {
    let mut table = GroupHashTable::with_capacity(values.len().max(expected_groups));
    for (group, &value) in values.iter().enumerate() {
        if null_group != Some(group) {
            table.insert(value.hash(state), (value, group as u32), |(value, _)| {
                value.hash(state)
            });
        }
    }
    table
}

/// The table of the groups of an integer column: an open-addressing one while it
/// stays in cache, and a [`GroupHashTable`] of values beside 4-byte groups past
/// [`SMALL_TABLE_BYTES`].
enum Table<N> {
    Small(GroupTable<N>),
    Large(GroupHashTable<(N, u32)>),
}

impl<N: ArrowNativeTypeOp + HashValue> Table<N> {
    fn size(&self) -> usize {
        match self {
            Table::Small(table) => table.size(),
            Table::Large(table) => table.allocated_size(),
        }
    }

    /// The most bytes the table holds while it grows to hold `groups` values,
    /// moving to the large table if they do not fit the small one.
    fn size_to_hold(&self, groups: usize) -> usize {
        match self {
            Table::Small(table)
                if GroupTable::<N>::bytes_to_hold(groups) <= SMALL_TABLE_BYTES =>
            {
                table.size_to_hold(groups)
            }
            Table::Small(table) => {
                table.size() + GroupHashTable::<(N, u32)>::default().size_to_hold(groups)
            }
            Table::Large(table) => table.size_to_hold(groups),
        }
    }
}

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
            group: TABLE_EMPTY,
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

    /// The bytes of the slots of a table that holds `groups` values.
    fn bytes_to_hold(groups: usize) -> usize {
        groups.saturating_mul(2).next_power_of_two().max(2) * size_of::<Slot<N>>()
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
        for slot in old.into_iter().filter(|slot| slot.group != TABLE_EMPTY) {
            let mut index = self.first_slot(slot.value.hash(state));
            while self.slots[index].group != TABLE_EMPTY {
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
            if slot.group == TABLE_EMPTY {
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

    fn size(&self) -> usize {
        self.slots.capacity() * size_of::<Slot<N>>()
    }

    /// The most bytes the table holds while it grows to hold `groups` values:
    /// its slots and, if it grows, the new ones it moves them to.
    fn size_to_hold(&self, groups: usize) -> usize {
        let needed = groups.saturating_mul(2);
        let slots = if needed <= self.slots.len() {
            self.slots.capacity()
        } else {
            self.slots.capacity() + needed.next_power_of_two()
        };
        slots * size_of::<Slot<N>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::types::{Int8Type, Int32Type, Int64Type, UInt64Type};
    use arrow::array::{ArrayRef, Int32Array, Int64Array};
    use arrow::datatypes::DataType;
    use datafusion_expr::EmitTo;
    use std::sync::Arc;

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
    ) -> GroupValuesDense<T>
    where
        T::Native: DenseValue,
    {
        let mut gv = GroupValuesDense::<T>::new(data_type);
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
    fn dense_emit_first() {
        let gv =
            check::<Int64Type>(DataType::Int64, &batches(40, 997, -50, 101), 3, |v| {
                v as i128
            });
        assert!(gv.dense.is_some());
    }

    #[test]
    fn dense_index_widens() {
        let mut all = batches(3, 500, 1000, 50);
        all.extend(batches(3, 500, 100, 50));
        all.extend(batches(3, 500, 3_000, 50));
        all.extend(batches(3, 500, 900, 300));
        let gv = check::<Int64Type>(DataType::Int64, &all, 4, |v| v as i128);
        assert!(gv.dense.is_some());
    }

    #[test]
    fn wide_span_switches_to_hash_table() {
        let mut all = batches(4, 500, 0, 100);
        all.push(vec![Some(5), Some(10_000_000), None, Some(7)]);
        all.extend(batches(4, 500, 0, 100));
        let gv = check::<Int64Type>(DataType::Int64, &all, 2, |v| v as i128);
        assert!(gv.dense.is_none());
    }

    #[test]
    fn extreme_values() {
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
    fn dense_intern_after_emit_all() {
        let mut gv = GroupValuesDense::<Int32Type>::new(DataType::Int32);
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

    /// A value keeps the group it was first given while the table grows past
    /// the size where lookups prefetch, and emitting the first groups numbers
    /// the others from zero.
    #[test]
    fn hash_table_grow_and_emit_first() -> Result<()> {
        let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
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
        assert!(matches!(gv.table, Table::Large(_)));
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

    /// `size` counts the struct, the table, the values, the hashes and the
    /// dense index, whichever of them holds the groups.
    #[test]
    fn size_counts_every_buffer() -> Result<()> {
        let accounted = |gv: &GroupValuesDense<Int64Type>| {
            size_of::<GroupValuesDense<Int64Type>>()
                + gv.table.size()
                + gv.values.allocated_size()
                + gv.hashes.allocated_size()
                + gv.dense.as_ref().map_or(0, DenseIndex::size)
        };
        let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
        let mut groups = vec![];
        assert_eq!(gv.size(), accounted(&gv));
        let dense: ArrayRef = Arc::new(Int64Array::from_iter_values(0..500));
        gv.intern(&[dense], &mut groups)?;
        assert!(gv.dense.is_some());
        assert_eq!(gv.size(), accounted(&gv));
        let wide: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (0..500).map(|v| v * 1_000_003),
        ));
        gv.intern(&[wide], &mut groups)?;
        assert!(gv.dense.is_none());
        assert_eq!(gv.size(), accounted(&gv));
        gv.emit(EmitTo::First(200))?;
        gv.shrink_to_fit();
        assert_eq!(gv.size(), accounted(&gv));
        gv.clear_shrink(16);
        assert_eq!(gv.size(), accounted(&gv));
        Ok(())
    }

    #[test]
    fn clear_shrink_reset_null_group() -> Result<()> {
        let mut gv = GroupValuesDense::<Int32Type>::new(DataType::Int32);
        let mut groups = vec![];
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(2)]));
        gv.intern(&[arr], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2]);
        gv.clear_shrink(0);
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![None::<i32>]));
        gv.intern(&[arr], &mut groups)?;
        assert_eq!(groups, vec![0]);
        Ok(())
    }

    /// The values of selected groups are read without changing the groups.
    #[test]
    fn values_preserving_keeps_groups() -> Result<()> {
        let mut gv = GroupValuesDense::<Int32Type>::new(DataType::Int32);
        let mut groups = vec![];
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![Some(7), None, Some(3)]));
        gv.intern(&[arr], &mut groups)?;
        let selection = GroupSelection::try_from_indices(&[2, 1, 0], 3)?;
        let values = gv.values_preserving(selection)?;
        assert_eq!(
            values[0].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(3), None, Some(7)])
        );
        assert_eq!(gv.len(), 3);
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![Some(3), Some(7), None]));
        gv.intern(&[arr], &mut groups)?;
        assert_eq!(groups, vec![2, 0, 1]);
        Ok(())
    }

    /// Runs of equal values keep the group of their first value, across NULLs
    /// and batches, in the small and in the large table.
    #[test]
    fn runs_of_equal_values() -> Result<()> {
        for distinct in [1_000, 200_000] {
            let mut rows = vec![None];
            let mut expected = vec![0];
            for i in 0..distinct {
                let value = Some(i as i64 * 7919 % 1_000_003);
                for _ in 0..i % 4 + 1 {
                    rows.push(value);
                    expected.push(i + 1);
                }
                if i % 5 == 0 {
                    rows.extend([None, value]);
                    expected.extend([0, i + 1]);
                }
            }
            let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
            let mut groups = vec![];
            let mut actual = vec![];
            for chunk in rows.chunks(8192) {
                let array: ArrayRef = Arc::new(Int64Array::from(chunk.to_vec()));
                gv.intern(&[array], &mut groups)?;
                actual.extend_from_slice(&groups);
            }
            assert_eq!(actual, expected);
            assert_eq!(gv.len(), distinct + 1);
            assert!(gv.dense.is_none());
            assert_eq!(matches!(gv.table, Table::Large(_)), distinct > 100_000);
        }
        Ok(())
    }

    #[test]
    fn long_runs_are_interned_run_by_run() -> Result<()> {
        // Runs of 1 to 40 rows of values spread too wide for the dense index,
        // values recurring after other runs, enough of them for the large
        // table, and batches whose runs are too short to intern by run.
        let mut rows = vec![];
        let mut first_seen = std::collections::HashMap::new();
        let mut distinct = vec![];
        let mut expected = vec![];
        for i in 0..300_000_usize {
            let value = (i * 7919 % 150_001) as i64 * 1_000;
            let group = *first_seen.entry(value).or_insert_with(|| {
                distinct.push(Some(value as i128));
                distinct.len() - 1
            });
            let run = if (i / 4_000) % 3 == 2 { 1 } else { 1 + i % 40 };
            rows.extend(std::iter::repeat_n(value, run));
            expected.extend(std::iter::repeat_n(group, run));
        }
        let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
        let mut groups = vec![];
        let mut actual = vec![];
        for chunk in rows.chunks(8192) {
            let array: ArrayRef = Arc::new(Int64Array::from(chunk.to_vec()));
            gv.intern(&[array], &mut groups)?;
            actual.extend_from_slice(&groups);
        }
        assert_eq!(actual, expected);
        assert_eq!(gv.len(), distinct.len());
        assert!(matches!(gv.table, Table::Large(_)));
        let emitted = gv.emit(EmitTo::All)?;
        let emitted: Vec<Option<i128>> = emitted[0]
            .as_primitive::<Int64Type>()
            .iter()
            .map(|v| v.map(i128::from))
            .collect();
        assert_eq!(emitted, distinct);
        Ok(())
    }

    #[test]
    fn size_to_intern_covers_growth() -> Result<()> {
        let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
        let mut groups = vec![];
        let parts = |gv: &GroupValuesDense<Int64Type>| {
            [
                gv.table.size(),
                gv.values.allocated_size(),
                gv.hashes.allocated_size(),
                gv.dense.as_ref().map_or(0, DenseIndex::size),
            ]
        };
        for batch in 0..100 {
            // Values too far apart for the dense index, each a new group.
            let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
                (batch * 1000..(batch + 1) * 1000).map(|v| v * 7919),
            ));
            let estimate = gv.size_to_intern(values.len());
            let before = parts(&gv);
            gv.intern(&[values], &mut groups)?;
            // A part that grows holds its old and new allocations at once.
            let peak: usize = before
                .iter()
                .zip(parts(&gv))
                .map(|(&before, after)| {
                    if after > before {
                        before + after
                    } else {
                        before
                    }
                })
                .sum();
            assert!(peak <= estimate, "{peak} > {estimate} in batch {batch}");
        }
        // With room for the rows, the estimate is the size.
        assert_eq!(gv.size_to_intern(0), gv.size());
        Ok(())
    }
}
