// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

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
use datafusion_common::utils::memory::GrowingSize;
use datafusion_common::utils::split_vec_min_alloc;
use datafusion_common::{Result, internal_err};
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};
use datafusion_physical_expr_common::group_hash_table::GroupHashTable;
use half::f16;
use std::mem::size_of;
use std::sync::Arc;

/// Up to 16 KiB of slots, use direct addressing even for a short batch.
const L1_SPAN: u64 = 1 << 12;
/// Before we know the number of distinct keys, allow four slots per
/// possible group, up to one quarter of the small hash table's budget.
const MAX_INITIAL_SPAN: u64 = (SMALL_TABLE_BYTES / 4 / size_of::<u32>()) as u64;

fn span_limit(groups: usize) -> u64 {
    (groups.saturating_mul(4) as u64).clamp(L1_SPAN, MAX_INITIAL_SPAN)
}

/// Vec can allocate at least four elements on its first push (eight for
/// bytes), including after emission or shrink. Include both allocations.
fn growing_size<T>(capacity: usize, len: usize) -> GrowingSize {
    if capacity < len && len < 8 {
        let minimum = if size_of::<T>() == 1 { 8 } else { 4 };
        GrowingSize::new(
            minimum.max(2 * len) * size_of::<T>(),
            capacity * size_of::<T>(),
        )
    } else {
        GrowingSize::of_buffer(capacity, len, size_of::<T>())
    }
}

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
pub(crate) trait DenseValue: HashValue + ArrowNativeTypeOp + Ord {
    /// The distance of this value above `base`, or `None` if it is below.
    fn offset_from(self, base: Self) -> Option<u64>;

    /// Leave some room for keys below the smallest one seen so far.
    fn below(self, distance: usize) -> Self;
}

macro_rules! dense_value {
    ($($t:ty),+) => {
        $(impl DenseValue for $t {
            #[inline]
            fn below(self, distance: usize) -> Self {
                Self::try_from((self as i128).saturating_sub(distance as i128))
                    .unwrap_or(Self::MIN)
            }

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
/// Indexes compact ranges by distance from a base key. For wider ranges,
/// hashes keys and skips lookups for consecutive duplicates. Both indexes
/// point into the same `values` vector, in order of first occurrence.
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
    /// Per-row hashes or, for clustered input, exclusive run ends.
    hashes: Vec<u64>,
    /// A direct index for compact ranges. Otherwise `table` holds the
    /// groups. We reconsider the range before growing the small table.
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
    /// need be. On failure leaves `groups` empty for the hash path.
    fn intern_dense(
        &mut self,
        array: &PrimitiveArray<T>,
        groups: &mut Vec<usize>,
        runs: bool,
    ) -> bool {
        let dense = if let Some(dense) = &mut self.dense {
            let bounds = if runs {
                // A run has one key. Check its last row before writing any IDs,
                // so an outlier can still send the whole batch to the hash path.
                let mut lo = array.value(0);
                let mut hi = lo;
                for &end in &self.hashes {
                    let key = array.value(end as usize - 1);
                    lo = lo.min(key);
                    hi = hi.max(key);
                }
                Some((lo, hi))
            } else {
                min(array).zip(max(array))
            };
            if let Some((lo, hi)) = bounds
                && !dense.widen(
                    lo,
                    hi,
                    self.values.len() + array.len() - array.null_count(),
                    runs,
                )
            {
                return false;
            }
            dense
        } else if !runs
            && let Table::Small(table) = &self.table
            && table.len.saturating_add(array.len()) > table.slots.len() / 2
            && let Some(index) = self.try_promote(array)
        {
            // The new index spans both the previous groups and this batch.
            self.dense.insert(index)
        } else {
            return false;
        };
        // Written in place rather than pushed: a push per row reads and
        // writes the vector's length through memory.
        let values = array.values();
        groups.resize(values.len(), 0);
        // The index's fields, in locals that the loop keeps in registers.
        let (base, slots) = (dense.base, dense.slots.as_mut_slice());
        if runs {
            let mut start = 0;
            for &end in &self.hashes {
                let group = dense_group(base, slots, values[start], &mut self.values);
                groups[start..end as usize].fill(group);
                start = end as usize;
            }
            return true;
        }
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
    fn rebuild_table(&mut self, additional: usize) {
        let state = &self.random_state;
        let capacity = self.values.len() + additional;
        if GroupTable::<T::Native>::bytes_to_hold(capacity) <= SMALL_TABLE_BYTES {
            let mut table = GroupTable::with_capacity(capacity);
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

    /// A short first batch can rule out direct addressing too early. When
    /// the small hash table would be replaced anyway, reconsider using the
    /// distinct groups already observed. Never poll a large table per batch.
    #[inline(never)]
    fn try_promote(
        &mut self,
        array: &PrimitiveArray<T>,
    ) -> Option<DenseIndex<T::Native>> {
        let seen = self.values.len() - usize::from(self.null_group.is_some());
        // At a resize, the replacement small table would have at least
        // four slots per existing key (at most half full before doubling).
        // Spend at most 32 bytes per key, including on 32-bit targets, and
        // stay under the small table limit even with the idle table.
        let room = SMALL_TABLE_BYTES - GroupTable::<T::Native>::bytes_to_hold(0);
        let budget = seen.saturating_mul(8).min(room / size_of::<u32>());
        if seen < L1_SPAN as usize || array.null_count() == array.len() {
            return None;
        }
        let (mut lo, mut hi) = (min(array)?, max(array)?);
        // Reject a wide batch before walking the existing groups.
        if hi.offset_from(lo)? >= budget as u64 {
            return None;
        }
        let (batch_lo, batch_hi) = (lo, hi);
        let mut overlaps = false;
        for (group, &key) in self.values.iter().enumerate() {
            if self.null_group == Some(group) {
                continue;
            }
            // Disjoint runs, such as a monotonically growing key, will
            // immediately outgrow a new index.
            overlaps |= (batch_lo..=batch_hi).contains(&key);
            lo = lo.min(key);
            hi = hi.max(key);
        }
        let width = hi.offset_from(lo)?;
        if !overlaps || width >= budget as u64 {
            return None;
        }
        // Leave up to 1/16 of the span for new extrema. A promoted index
        // can exceed MAX_INITIAL_SPAN and cannot grow further in that case.
        let needed = width as usize + 1;
        let slack = (budget - needed).min(needed / 16);
        let base = lo.below(slack / 2);
        self.table = Table::Small(GroupTable::with_capacity(0));
        let mut dense = DenseIndex {
            base,
            slots: vec![DENSE_EMPTY; needed + slack],
        };
        dense.renumber(&self.values, self.null_group);
        Some(dense)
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
        for end in self.hashes.iter().map(|&n| n as usize) {
            let value = values[start];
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

        let runs = if array.null_count() == 0 {
            record_runs(array.values(), &mut self.hashes)
        } else {
            None
        };
        if self.intern_dense(array, groups, runs.is_some()) {
            return Ok(());
        }
        let groups_after = self.values.len().saturating_add(array.len());
        if groups_after > u32::MAX as usize {
            return internal_err!("more than {} groups of one integer column", u32::MAX);
        }
        if self.dense.take().is_some() {
            // Include this batch when picking the replacement. Otherwise
            // we may allocate two small tables in the same call.
            self.rebuild_table(runs.unwrap_or(array.len()));
        }
        if let Some(runs) = runs {
            self.intern_runs(array.values(), runs, groups);
            return Ok(());
        }

        if matches!(self.table, Table::Small(_))
            && GroupTable::<T::Native>::bytes_to_hold(groups_after) > SMALL_TABLE_BYTES
        {
            self.table = Table::Large(large_table(
                &self.values,
                self.null_group,
                &self.random_state,
                self.expected_groups,
            ));
        }
        let state = &self.random_state;
        groups.resize(array.len(), 0);
        let (values, null) = (&mut self.values, &mut self.null_group);
        match &mut self.table {
            Table::Small(table) => {
                // Room for every row to start a group.
                table.reserve(array.len(), state);
                // The small table stays in cache. Hash at lookup to skip
                // repeated values and avoid a buffer of hashes per batch.
                let mut last: Option<(T::Native, usize)> = None;
                let mut lookup = |value, values: &mut Vec<T::Native>| {
                    if let Some((previous, group)) = last
                        && previous.is_eq(value)
                    {
                        return group;
                    }
                    let next = values.len();
                    let group = table.find_or_insert(value, value.hash(state), next);
                    if group == next {
                        values.push(value);
                    }
                    last = Some((value, group));
                    group
                };
                if array.null_count() == 0 {
                    for (output, &value) in groups.iter_mut().zip(array.values().iter()) {
                        *output = lookup(value, values);
                    }
                } else {
                    for (output, value) in groups.iter_mut().zip(array.iter()) {
                        *output = match value {
                            None => null_group(null, values),
                            Some(value) => lookup(value, values),
                        };
                    }
                }
            }
            Table::Large(table) => {
                // Only the large table needs future hashes for prefetching.
                self.hashes.clear();
                self.hashes
                    .extend(array.values().iter().map(|value| value.hash(state)));
                let hashes = &self.hashes;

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

    fn size_to_intern(&self, num_rows: usize) -> GrowingSize {
        // The table may index every value: it rebuilds from them once the dense
        // index gives up.
        let groups = self.values.len().saturating_add(num_rows);
        // Only a large table stores a hash per row. Otherwise the same
        // buffer holds at most one end per MIN_MEAN_RUN rows.
        let scratch = |len| growing_size::<u64>(self.hashes.capacity(), len);
        let ends = scratch(num_rows / MIN_MEAN_RUN);
        let hashes = if matches!(self.table, Table::Large(_))
            || GroupTable::<T::Native>::bytes_to_hold(groups) > SMALL_TABLE_BYTES
        {
            scratch(num_rows)
        } else {
            ends
        };
        let index = match &self.dense {
            None => self.table.size_to_hold(groups, self.expected_groups) + hashes,
            Some(dense) => {
                // Either widen alongside the old slots, or drop them and
                // replace the idle table. Runs may need fewer slots, so
                // budget for either table near the small/large crossover.
                let widen = dense.size()
                    + span_limit(groups) as usize * size_of::<u32>()
                    + ends.peak();
                let rebuild =
                    Table::<T::Native>::replacement_size(groups, self.expected_groups);
                (self.table.size() + widen.max(rebuild + hashes.peak())).into()
            }
        };
        index
            + growing_size::<T::Native>(self.values.capacity(), groups)
            + size_of::<Self>()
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
                    None => self.rebuild_table(0),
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
            self.rebuild_table(0);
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
    /// Grow geometrically within the budget for this batch. Keep the old
    /// small-range budget until a value actually needs the larger index.
    fn widen(&mut self, lo: N, hi: N, groups: usize, runs: bool) -> bool {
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
        let limit = span_limit(groups);
        if needed > limit {
            return false;
        }
        // Clustered batches have a cheaper hash lookup per run. Don't
        // replace that path with a large direct index and a lookup per row.
        if needed > L1_SPAN && runs {
            return false;
        }
        let ceiling = if needed <= L1_SPAN { L1_SPAN } else { limit };
        let len = needed.max((span * 2).clamp(64, ceiling)) as usize;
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
    // widen checked the extrema at full precision. Each distance fits in
    // usize, so subtracting the low words modulo 2^usize::BITS gives the
    // exact index, even across zero. Keep the slice bounds check below.
    let index = value.as_usize().wrapping_sub(base.as_usize());
    debug_assert_eq!(value.offset_from(base), Some(index as u64));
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

/// Store the end of each run instead of a hash per row if runs average
/// at least `MIN_MEAN_RUN` rows. Probe eight pairs first so random keys
/// do not need another pass. Stop as soon as there are too many runs.
fn record_runs<N: ArrowNativeTypeOp>(values: &[N], ends: &mut Vec<u64>) -> Option<usize> {
    let stride = values.len() / 8;
    if stride < 8
        || (0..8)
            .filter(|i| values[i * stride].is_eq(values[i * stride + 1]))
            .count()
            < 6
    {
        return None;
    }
    // A regular stride can hit the same position in every short run.
    // Check a contiguous sample too before recording the whole batch.
    if values.len() >= 128
        && values[..128]
            .windows(2)
            .filter(|pair| !pair[0].is_eq(pair[1]))
            .count()
            > 128 / MIN_MEAN_RUN
    {
        return None;
    }
    ends.clear();
    let mut offset = 0;
    let cap = values.len() / MIN_MEAN_RUN;
    while offset < values.len() {
        if ends.len() == cap {
            return None;
        }
        let key = values[offset];
        let rest = &values[offset + 1..];
        offset += 1 + rest
            .iter()
            .position(|x| !x.is_eq(key))
            .unwrap_or(rest.len());
        ends.push(offset as u64);
    }
    Some(ends.len())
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

    /// Space for a replacement table. Even if one key per row would
    /// need the large table, one per run may still fit the small one.
    /// The large table also honors the previous run's group estimate.
    fn replacement_size(groups: usize, expected: usize) -> usize {
        let small = GroupTable::<N>::bytes_to_hold(groups);
        if small <= SMALL_TABLE_BYTES {
            return small;
        }
        let large = GroupHashTable::<(N, u32)>::default()
            .size_to_hold(groups)
            .peak();
        let prior = GroupHashTable::<(N, u32)>::size_for_capacity(expected);
        large.max(prior).max(SMALL_TABLE_BYTES)
    }

    /// The most bytes the table holds while it grows to hold `groups` values,
    /// moving to the large table if they do not fit the small one.
    fn size_to_hold(&self, groups: usize, expected: usize) -> GrowingSize {
        match self {
            Table::Small(table)
                if GroupTable::<N>::bytes_to_hold(groups) <= SMALL_TABLE_BYTES =>
            {
                table.size_to_hold(groups)
            }
            Table::Small(table) => {
                GrowingSize::new(Self::replacement_size(groups, expected), table.size())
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
    fn size_to_hold(&self, groups: usize) -> GrowingSize {
        let needed = groups.saturating_mul(2);
        if needed <= self.slots.len() {
            self.size().into()
        } else {
            let grown = needed.next_power_of_two() * size_of::<Slot<N>>();
            GrowingSize::new(grown, self.size())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::types::{Int8Type, Int32Type, Int64Type, UInt64Type};
    use arrow::array::{ArrayRef, Int32Array, Int64Array};
    use arrow::datatypes::DataType;
    use datafusion_expr::EmitTo;
    use indexmap::IndexSet;
    use std::sync::Arc;

    /// Interns `batches` (each sliced at an offset), emitting the first
    /// groups after every `emit_every` batches, and checks each step against
    /// an ordered set. Returns the group values.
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
        let mut reference = IndexSet::new();
        let mut groups = vec![];
        for (index, batch) in batches.iter().enumerate() {
            let mut padded = vec![None];
            padded.extend(batch.iter().copied());
            let array: ArrayRef =
                Arc::new(PrimitiveArray::<T>::from_iter(padded).slice(1, batch.len()));
            let limit = gv.size_to_intern(batch.len()).peak();
            gv.intern(&[array], &mut groups).unwrap();
            assert!(gv.size() <= limit, "batch {index}");
            let expected: Vec<usize> = batch
                .iter()
                .map(|value| reference.insert_full(value.map(&widen)).0)
                .collect();
            assert_eq!(groups, expected, "batch {index}");
            assert_eq!(gv.len(), reference.len());
            if emit_every > 0 && index % emit_every == emit_every - 1 {
                let n = gv.len() / 3;
                let emitted = gv.emit(EmitTo::First(n)).unwrap();
                let emitted = emitted[0].as_primitive::<T>();
                let emitted: Vec<Option<i128>> =
                    emitted.iter().map(|v| v.map(&widen)).collect();
                assert_eq!(
                    emitted,
                    reference.drain(..n).collect::<Vec<_>>(),
                    "emitted after batch {index}"
                );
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
    fn reconsiders_before_resizing_a_small_hash_table() {
        for batch in [256, 2048] {
            let mut all = batches(65536 / batch, batch, -5000, 10000);
            all[0][0] = None;
            all[0][1] = Some(4999);
            all[0][2] = Some(-5000);
            let gv = check::<Int64Type>(DataType::Int64, &all, 0, i128::from);
            assert!(gv.dense.is_some());
            all.push(vec![None, Some(i64::MIN), Some(i64::MAX)]);
            let gv = check::<Int64Type>(DataType::Int64, &all, 0, i128::from);
            assert!(gv.dense.is_none());
        }
    }

    #[test]
    fn reconsiders_after_hashing_then_falls_back_on_an_outlier() {
        for lo in [-50000, i64::MIN, i64::MAX - 100000] {
            let mut all = batches(10, 8192, lo, 100000);
            all[0][0] = None;
            all[0][1] = Some(lo);
            all[0][2] = Some(lo + 99999);
            let gv = check::<Int64Type>(DataType::Int64, &all, 0, i128::from);
            let index = gv.dense.expect("expected a second chance");
            assert!(index.size() <= SMALL_TABLE_BYTES);
            all.push(vec![Some(i64::MIN), Some(i64::MAX), None]);
            let gv = check::<Int64Type>(DataType::Int64, &all, 0, i128::from);
            assert!(gv.dense.is_none());
        }
    }

    #[test]
    fn promoted_index_renumbers_after_partial_emission() {
        let mut data = batches(9, 8192, -50000, 100000);
        data[0][..4].copy_from_slice(&[None, Some(0), Some(-50000), Some(49999)]);
        // Drop the null group and a real zero, then re-intern both.
        data.push(vec![
            Some(0),
            None,
            Some(1),
            Some(-50000),
            None,
            Some(49999),
        ]);
        let gv = check::<Int64Type>(DataType::Int64, &data, 9, i128::from);
        assert!(gv.dense.is_some());
        data.push(vec![Some(i64::MAX), Some(0), None]);
        let gv = check::<Int64Type>(DataType::Int64, &data, 9, i128::from);
        assert!(gv.dense.is_none());
    }

    #[test]
    fn only_large_tables_materialize_hashes_for_unclustered_keys() -> Result<()> {
        let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
        let mut ids = vec![];
        for batch in 0..5 {
            let rows = (batch * 8192..(batch + 1) * 8192).map(|k| k * 1_000_003);
            let input: ArrayRef = Arc::new(Int64Array::from_iter_values(rows));
            let limit = gv.size_to_intern(input.len()).peak();
            gv.intern(&[input], &mut ids)?;
            assert!(gv.size() <= limit);
            assert_eq!(gv.hashes.len(), if batch < 4 { 0 } else { 8192 });
        }
        Ok(())
    }

    #[test]
    fn short_runs_after_long_runs_reuse_the_hash_buffer() {
        let mut data = Vec::new();
        for width in [8, 4, 2, 9, 1, 64] {
            data.push((0..8192).map(|i| Some((i / width) * 1_000_000)).collect());
        }
        let gv = check::<Int64Type>(DataType::Int64, &data, 3, i128::from);
        assert!(gv.dense.is_none());
    }

    #[test]
    fn long_runs_after_mixed_batches_preserve_first_seen_ids() {
        for span in [16000, 100000] {
            let mut data = batches(9, 8192, 0, span);
            data[0][0] = Some(0);
            data[0][1] = Some(span - 1);
            let mut runs = vec![Some(0); 257];
            runs.extend(vec![Some(span - 1); 5000]);
            runs.extend(vec![Some(1); 511]);
            runs.push(Some(2));
            data.push(runs);
            let gv = check::<Int64Type>(DataType::Int64, &data, 0, i128::from);
            assert!(gv.dense.is_some());
        }
    }

    #[test]
    fn late_run_outlier_preserves_ids_for_the_whole_batch() {
        let mut first: Vec<_> = (0..8192).map(|i| Some(i % 2 * 15000)).collect();
        first[0] = None;
        for outlier in [i64::MIN, i64::MAX] {
            let mut runs = vec![Some(2); 511];
            runs.extend(vec![Some(0); 5000]);
            runs.extend(vec![Some(3); 513]);
            runs.push(Some(outlier));
            let data = [
                first.clone(),
                runs,
                vec![Some(2), None, Some(outlier), Some(3)],
            ];
            let gv = check::<Int64Type>(DataType::Int64, &data, 0, i128::from);
            assert!(gv.dense.is_none());
        }
    }

    #[test]
    fn sparse_and_sequential_keys_stay_hashed() {
        for span in [1000000, 10000000] {
            let data = batches(8, 8192, 0, span);
            let gv = check::<Int64Type>(DataType::Int64, &data, 0, i128::from);
            assert!(gv.dense.is_none());
        }
        let data = (0..10)
            .map(|i| (0..8192).map(|k| Some(i * 8192 + k)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let gv = check::<Int64Type>(DataType::Int64, &data, 0, i128::from);
        assert!(gv.dense.is_none());
    }

    #[test]
    fn dense_offsets_across_word_boundaries_and_extremes() {
        use arrow::array::types::Decimal128Type;

        let data_type = DataType::Decimal128(38, 0);
        for lo in [-(1_i128 << 90), -3000, (1_i128 << 90) - 3000] {
            let mut all = vec![(0..2048).map(|i| Some(lo + i * 3)).collect::<Vec<_>>()];
            all[0][13] = None;
            all.push(vec![Some(lo), None, Some(lo + 6141)]);
            let gv = check::<Decimal128Type>(data_type.clone(), &all, 0, |v| v);
            assert!(gv.dense.is_some());
            all.push(vec![Some(i128::MIN), None, Some(i128::MAX)]);
            let gv = check::<Decimal128Type>(data_type.clone(), &all, 2, |v| v);
            assert!(gv.dense.is_none());
        }
    }

    #[test]
    fn one_row_after_shrink_and_prior_group_estimate_are_reserved() -> Result<()> {
        use arrow::array::types::Decimal128Type;
        let mut gv = GroupValuesDense::<Decimal128Type>::new(DataType::Decimal128(38, 0));
        let mut groups = vec![];
        for rows in [vec![0, 1_000_000], vec![1], (0..16384).collect()] {
            let input: ArrayRef =
                Arc::new(PrimitiveArray::<Decimal128Type>::from_iter_values(rows));
            let limit = gv.size_to_intern(input.len()).peak();
            gv.intern(&[input], &mut groups)?;
            assert!(gv.size() <= limit);
            if gv.len() == 2 {
                gv.emit(EmitTo::All)?;
                gv.shrink_to_fit();
                gv.reserve_groups(70000);
            }
        }
        Ok(())
    }

    #[test]
    fn medium_span_preserves_group_order_across_nulls_emission_and_fallback() {
        let mut all = batches(3, 2048, -3400, 7000);
        // Hit both boundaries, including the null group's placeholder value.
        all[0][0..4].copy_from_slice(&[None, Some(0), Some(-3400), Some(3599)]);
        let gv = check::<Int64Type>(DataType::Int64, &all, 2, i128::from);
        assert!(gv.dense.is_some());
        all.push(vec![None, Some(i64::MAX), Some(i64::MIN), Some(0)]);
        all.push(all[1].clone());
        let gv = check::<Int64Type>(DataType::Int64, &all, 2, i128::from);
        assert!(gv.dense.is_none());
    }

    #[test]
    fn larger_index_is_bounded_by_rows_cache_and_run_length() -> Result<()> {
        for (rows, span, expected) in [
            (8, L1_SPAN, true),
            (8, L1_SPAN + 1, false),
            (2048, 8192, true),
            (2048, 8193, false),
            (16384, MAX_INITIAL_SPAN, true),
            (16384, MAX_INITIAL_SPAN + 1, false),
        ] {
            let mut gv = GroupValuesDense::<UInt64Type>::new(DataType::UInt64);
            let input: ArrayRef =
                Arc::new(PrimitiveArray::<UInt64Type>::from_iter_values(
                    (0..rows).map(|i| u64::MAX - (i % 2) * (span - 1)),
                ));
            let before = gv.size_to_intern(input.len()).peak();
            let mut groups = vec![];
            gv.intern(&[input], &mut groups)?;
            assert_eq!(gv.dense.is_some(), expected);
            assert!(gv.size() <= before);
            assert!(groups.iter().enumerate().all(|(i, &g)| g == i % 2));
        }
        for nulls in [false, true] {
            let input: ArrayRef = Arc::new(Int64Array::from_iter((0..8192).map(|i| {
                if nulls && i > 1 {
                    None
                } else if i == 0 {
                    Some(-5000)
                } else {
                    Some(5000)
                }
            })));
            let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
            gv.intern(&[input], &mut vec![])?;
            assert!(gv.dense.is_none());
        }
        Ok(())
    }

    #[test]
    fn medium_index_growth_is_reserved_before_interning() -> Result<()> {
        let mut gv = GroupValuesDense::<Int64Type>::new(DataType::Int64);
        for start in [0, -100, 12000, 0, 1000000] {
            let input: ArrayRef =
                Arc::new(Int64Array::from_iter_values(start..start + 8192));
            let estimate = gv.size_to_intern(input.len()).peak();
            let old_slots = gv.dense.as_ref().map_or(0, DenseIndex::size);
            gv.intern(&[input], &mut vec![])?;
            assert!(
                gv.size() + if gv.dense.is_some() { old_slots } else { 0 } <= estimate
            );
            assert_eq!(gv.dense.is_some(), start != 1000000);
        }
        Ok(())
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
                for _ in 0..=(i % 4) {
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
            let estimate = gv.size_to_intern(values.len()).peak();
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
        assert_eq!(gv.size_to_intern(0), gv.size().into());
        Ok(())
    }
}
