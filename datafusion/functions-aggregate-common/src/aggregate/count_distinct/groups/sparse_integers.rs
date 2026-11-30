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

use super::{IntegerDistinctCountGroupsAccumulator, list_offsets, single_value_lists};
use arrow::array::{Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray};
use arrow::array::{ListArray, PrimitiveArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::Field;
use datafusion_common::Result;
use datafusion_expr_common::groups_accumulator::{EmitTo, GroupsAccumulator};
use std::fmt::Debug;
use std::hash::Hash;
use std::mem::{size_of, take};
use std::sync::Arc;

/// Chooses once from the first batch. Densely populated groups retain the native integer
/// accumulator; a batch introducing many groups with few values starts with one slot per group.
pub(super) struct AdaptiveIntegerGroups<T: ArrowPrimitiveType> {
    selected: Option<Box<dyn GroupsAccumulator>>,
    data_type: std::marker::PhantomData<T>,
}

impl<T: ArrowPrimitiveType + Send + Debug> AdaptiveIntegerGroups<T>
where
    T::Native: Eq + Hash,
{
    pub(super) fn new() -> Self {
        Self {
            selected: None,
            data_type: std::marker::PhantomData,
        }
    }

    fn select(
        &mut self,
        groups: usize,
        values: usize,
        counted: usize,
    ) -> &mut dyn GroupsAccumulator {
        self.selected
            .get_or_insert_with(|| {
                if groups >= 64 && counted >= groups && groups >= values - values / 2 {
                    Box::new(SparseIntegerGroups::<T>::new())
                } else {
                    Box::new(IntegerDistinctCountGroupsAccumulator::<T>::new())
                }
            })
            .as_mut()
    }
}

impl<T: ArrowPrimitiveType + Send + Debug> GroupsAccumulator for AdaptiveIntegerGroups<T>
where
    T::Native: Eq + Hash,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
    ) -> Result<()> {
        if let Some(existing) = self.selected.as_mut() {
            return existing.update_batch(values, groups, filter, total);
        }
        if groups.is_empty() && total == 0 {
            return Ok(());
        }
        let counted = if filter.is_some() {
            0
        } else {
            values[0].len() - values[0].null_count()
        };
        self.select(total, groups.len(), counted)
            .update_batch(values, groups, filter, total)
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        total: usize,
    ) -> Result<()> {
        if let Some(existing) = self.selected.as_mut() {
            return existing.merge_batch(values, groups, total);
        }
        if groups.is_empty() && total == 0 {
            return Ok(());
        }
        let offsets = values[0].as_list::<i32>().offsets();
        let count = (offsets[groups.len()] - offsets[0]) as usize;
        self.select(total, count, count)
            .merge_batch(values, groups, total)
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        self.select(0, 0, 0).evaluate(emit)
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        self.select(0, 0, 0).state(emit)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        Ok(vec![single_value_lists(&values[0], filter)?])
    }

    fn size(&self) -> usize {
        size_of::<Self>() + self.selected.as_ref().map_or(0, |s| s.size())
    }
}

/// Keeps the first non-null value in group order. Only the remaining values need a pair-table probe.
struct SparseIntegerGroups<T: ArrowPrimitiveType>
where
    T::Native: Eq + Hash,
{
    inner: IntegerDistinctCountGroupsAccumulator<T>,
    first: Vec<T::Native>,
    use_pairs: bool,
}

impl<T: ArrowPrimitiveType> SparseIntegerGroups<T>
where
    T::Native: Eq + Hash,
{
    fn new() -> Self {
        Self {
            inner: IntegerDistinctCountGroupsAccumulator::new(),
            first: Vec::new(),
            use_pairs: false,
        }
    }

    fn prepare(&mut self, total: usize, counted: usize) -> bool {
        if self.use_pairs {
            return false;
        }
        if !self.first.is_empty() && self.inner.seen.len() / 8 > self.first.len() {
            for (g, value) in take(&mut self.first).into_iter().enumerate() {
                if self.inner.counts[g] > 0 {
                    self.inner.seen.insert((g, value));
                }
            }
            self.use_pairs = true;
            return false;
        }
        let prev = self.inner.counts.len();
        if total > prev && self.first.len() == prev && counted >= total - prev {
            self.first.resize(total, T::Native::default());
        }
        self.inner.counts.resize(total, 0);
        true
    }

    #[inline]
    fn insert(&mut self, group: usize, value: T::Native) {
        let n = &mut self.inner.counts[group];
        if let Some(first) = self.first.get_mut(group) {
            if *n == 0 {
                *first = value;
                *n = 1;
                return;
            }
            if *first == value {
                return;
            }
        }
        *n += i64::from(self.inner.seen.insert((group, value)));
    }
}

impl<T: ArrowPrimitiveType + Send + Debug> GroupsAccumulator for SparseIntegerGroups<T>
where
    T::Native: Eq + Hash,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
    ) -> Result<()> {
        let arr = values[0].as_primitive::<T>();
        let counted = if filter.is_none() {
            arr.len() - arr.null_count()
        } else {
            0
        };
        if !self.prepare(total, counted) {
            return self.inner.update_batch(values, groups, filter, total);
        }
        crate::aggregate::groups_accumulator::accumulate::accumulate(
            groups,
            arr,
            filter,
            |g, v| self.insert(g, v),
        );
        Ok(())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        total: usize,
    ) -> Result<()> {
        let list = values[0].as_list::<i32>();
        let offsets = list.offsets();
        let counted = (offsets[groups.len()] - offsets[0]) as usize;
        if !self.prepare(total, counted) {
            return self.inner.merge_batch(values, groups, total);
        }
        let data = list.values().as_primitive::<T>().values();
        for (&g, bounds) in groups.iter().zip(offsets.windows(2)) {
            for &v in &data[bounds[0] as usize..bounds[1] as usize] {
                self.insert(g, v);
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        match emit {
            EmitTo::All => self.first = Vec::new(),
            EmitTo::First(n) => {
                self.first.drain(..n.min(self.first.len()));
            }
        }
        self.inner.evaluate(emit)
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        if self.use_pairs {
            return self.inner.state(emit);
        }
        let n = match emit {
            EmitTo::All => self.inner.counts.len(),
            EmitTo::First(n) => n,
        };
        let offsets = list_offsets(&self.inner.counts[..n])?;
        let mut values = vec![T::Native::default(); offsets[n] as usize];
        let mut cursors = offsets[..n].to_vec();
        for (group, first) in self.first.iter().take(n).enumerate() {
            if self.inner.counts[group] > 0 {
                values[cursors[group] as usize] = *first;
                cursors[group] += 1;
            }
        }
        for &(group, value) in &self.inner.seen {
            if let Some(cursor) = cursors.get_mut(group) {
                values[*cursor as usize] = value;
                *cursor += 1;
            }
        }
        self.evaluate(emit)?;
        Ok(vec![Arc::new(ListArray::new(
            Arc::new(Field::new_list_field(T::DATA_TYPE, true)),
            OffsetBuffer::new(offsets.into()),
            Arc::new(PrimitiveArray::<T>::new(values.into(), None)),
            None,
        ))])
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        Ok(vec![single_value_lists(&values[0], filter)?])
    }

    fn size(&self) -> usize {
        size_of::<Self>() - size_of::<IntegerDistinctCountGroupsAccumulator<T>>()
            + self.inner.size()
            + self.first.capacity() * size_of::<T::Native>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Int32Type, Int64Type, UInt64Type};
    use std::any::TypeId;

    #[test]
    fn wide_integer_factory_keeps_native_accumulator() {
        let factory = super::super::primitive_accumulator;
        assert_eq!(
            factory(&DataType::Int64).unwrap().as_ref().type_id(),
            TypeId::of::<IntegerDistinctCountGroupsAccumulator<Int64Type>>()
        );
        assert_eq!(
            factory(&DataType::UInt64).unwrap().as_ref().type_id(),
            TypeId::of::<IntegerDistinctCountGroupsAccumulator<UInt64Type>>()
        );
        assert_eq!(
            factory(&DataType::Int32).unwrap().as_ref().type_id(),
            TypeId::of::<AdaptiveIntegerGroups<Int32Type>>()
        );
    }

    #[test]
    fn dense_batch_uses_existing_integer_accumulator() -> Result<()> {
        let mut acc = AdaptiveIntegerGroups::<Int32Type>::new();
        let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..1024));
        acc.update_batch(&[values], &[0; 1024], None, 1)?;
        assert_eq!(
            acc.selected.as_deref().unwrap().type_id(),
            TypeId::of::<IntegerDistinctCountGroupsAccumulator<Int32Type>>()
        );
        assert_eq!(
            acc.evaluate(EmitTo::All)?
                .as_primitive::<Int64Type>()
                .value(0),
            1024
        );
        Ok(())
    }

    #[test]
    fn sparse_state_survives_partial_emission_filter_and_duplicate_merge() -> Result<()> {
        for split in [0, 1, 64, 127, 130] {
            let mut acc = AdaptiveIntegerGroups::<Int32Type>::new();
            let groups: Vec<_> = (0..128).collect();
            let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..128));
            acc.update_batch(&[Arc::clone(&values)], &groups, None, 128)?;
            assert_eq!(
                acc.selected.as_deref().unwrap().type_id(),
                TypeId::of::<SparseIntegerGroups<Int32Type>>()
            );
            acc.update_batch(&[values], &groups, None, 128)?;
            let nulls: ArrayRef = Arc::new(Int32Array::from(vec![None, None]));
            acc.update_batch(&[nulls], &[128, 129], None, 130)?;
            let more: ArrayRef = Arc::new(Int32Array::from(vec![
                Some(i32::MIN),
                Some(0),
                Some(0),
                None,
            ]));
            let filter = BooleanArray::from(vec![true, false, true, true]);
            acc.update_batch(&[more], &[0, 1, 129, 128], Some(&filter), 130)?;
            let mut expected = vec![1i64; 130];
            expected[0] = 2;
            expected[128] = 0;
            let prefix = acc.state(EmitTo::First(split))?;
            let mut merged = AdaptiveIntegerGroups::<Int32Type>::new();
            let ids: Vec<_> = (0..split).collect();
            merged.merge_batch(&prefix, &ids, split)?;
            merged.merge_batch(&prefix, &ids, split)?;
            assert_eq!(
                merged
                    .evaluate(EmitTo::All)?
                    .as_primitive::<Int64Type>()
                    .values()
                    .as_ref(),
                &expected[..split]
            );
            assert_eq!(
                acc.evaluate(EmitTo::All)?
                    .as_primitive::<Int64Type>()
                    .values()
                    .as_ref(),
                &expected[split..]
            );
        }
        Ok(())
    }

    #[test]
    fn dense_overflow_returns_all_inline_values_to_pair_table() -> Result<()> {
        let mut sparse = SparseIntegerGroups::<Int32Type>::new();
        let groups: Vec<_> = (0..64).collect();
        for key in 0..16 {
            let data: ArrayRef = Arc::new(Int32Array::from(vec![key; 64]));
            sparse.update_batch(&[data], &groups, None, 64)?;
        }
        assert!(sparse.use_pairs && sparse.first.is_empty());
        let data: ArrayRef = Arc::new(Int32Array::from(vec![0; 64]));
        sparse.update_batch(&[data], &groups, None, 64)?;
        assert_eq!(
            sparse
                .evaluate(EmitTo::All)?
                .as_primitive::<Int64Type>()
                .values()
                .as_ref(),
            &[16; 64]
        );
        Ok(())
    }
}
