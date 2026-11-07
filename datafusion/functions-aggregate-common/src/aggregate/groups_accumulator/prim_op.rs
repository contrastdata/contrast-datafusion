// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, PrimitiveArray};
use arrow::buffer::NullBuffer;
use arrow::compute;
use arrow::datatypes::ArrowPrimitiveType;
use arrow::datatypes::DataType;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_expr_common::groups_accumulator::{
    EmitTo, GroupSelection, GroupsAccumulator,
};

use super::accumulate::NullState;

/// An accumulator that implements a single operation over
/// [`ArrowPrimitiveType`] where the accumulated state is the same as
/// the input type (such as `Sum`)
///
/// F: The function to apply to two elements. The first argument is
/// the existing value and should be updated with the second value
/// (e.g. [`BitAndAssign`] style).
///
/// [`BitAndAssign`]: std::ops::BitAndAssign
#[derive(Debug)]
pub struct PrimitiveGroupsAccumulator<T, F>
where
    T: ArrowPrimitiveType + Send,
    F: Fn(&mut T::Native, T::Native) + Send + Sync + 'static,
{
    /// values per group, stored as the native type
    values: Vec<T::Native>,

    /// The output type (needed for Decimal precision and scale)
    data_type: DataType,

    /// The starting value for new groups
    starting_value: T::Native,

    /// Track nulls in the input / filters
    null_state: NullState,

    /// Function that computes the primitive result
    prim_fn: F,

    /// For batches over few groups, [`LANES`] partial values of each group,
    /// side by side.
    lanes: Vec<T::Native>,
}

/// How many partial values of each group a batch over few groups accumulates
/// into, row after row in turn. Rows of the same group follow each other in
/// clustered data, and each row's update of a single value would wait for the
/// previous one to be stored; spread over lanes, the updates overlap.
const LANES: usize = 4;
/// Batches over at most this many groups accumulate into lanes: their lanes
/// stay in the first-level cache, and are cheap to fold per batch.
const MAX_LANED_GROUPS: usize = 256;

impl<T, F> PrimitiveGroupsAccumulator<T, F>
where
    T: ArrowPrimitiveType + Send,
    F: Fn(&mut T::Native, T::Native) + Send + Sync + 'static,
{
    pub fn new(data_type: &DataType, prim_fn: F) -> Self {
        Self {
            values: vec![],
            data_type: data_type.clone(),
            null_state: NullState::new(),
            starting_value: T::default_value(),
            prim_fn,
            lanes: vec![],
        }
    }

    /// Set the starting values for new groups
    pub fn with_starting_value(mut self, starting_value: T::Native) -> Self {
        self.starting_value = starting_value;
        self
    }
}

impl<T, F> PrimitiveGroupsAccumulator<T, F>
where
    T: ArrowPrimitiveType + Send,
    F: Fn(&mut T::Native, T::Native) + Send + Sync + 'static,
{
    /// Accumulates `data` into the values of `group_indices`, row `i` into
    /// lane `i % LANES` of its group, then folds the lanes into the values.
    /// Exact as `prim_fn` is associative and commutative, with the starting
    /// value as its identity: sum, min, max and the bitwise aggregates.
    fn accumulate_in_lanes(&mut self, group_indices: &[usize], data: &[T::Native]) {
        let groups = self.values.len();
        self.lanes.clear();
        self.lanes.resize(groups * LANES, self.starting_value);
        let lanes = self.lanes.as_mut_slice();
        let prim_fn = &self.prim_fn;
        let mut rows = group_indices
            .chunks_exact(LANES)
            .zip(data.chunks_exact(LANES));
        for (groups, values) in rows.by_ref() {
            for lane in 0..LANES {
                prim_fn(&mut lanes[groups[lane] * LANES + lane], values[lane]);
            }
        }
        let done = group_indices.len() / LANES * LANES;
        for (&group, &value) in group_indices[done..].iter().zip(&data[done..]) {
            prim_fn(&mut lanes[group * LANES], value);
        }
        for (value, lanes) in self.values.iter_mut().zip(lanes.chunks_exact(LANES)) {
            for &partial in lanes {
                prim_fn(value, partial);
            }
        }
    }
}

impl<T, F> GroupsAccumulator for PrimitiveGroupsAccumulator<T, F>
where
    T: ArrowPrimitiveType + Send,
    F: Fn(&mut T::Native, T::Native) + Send + Sync + 'static,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        assert_eq!(values.len(), 1, "single argument to update_batch");
        let values = values[0].as_primitive::<T>();

        // update values
        self.values.resize(total_num_groups, self.starting_value);

        // Lanes reorder the updates: exact for integers and decimals, not
        // for floating point sums.
        if values.null_count() == 0
            && opt_filter.is_none()
            && total_num_groups <= MAX_LANED_GROUPS
            && !T::DATA_TYPE.is_floating()
        {
            // The groups that saw values are those of the rows: without
            // nulls, `NullState` tracks them without calling back per row.
            self.null_state.accumulate(
                group_indices,
                values,
                None,
                total_num_groups,
                |_, _| {},
            );
            self.accumulate_in_lanes(group_indices, values.values());
            return Ok(());
        }

        // NullState dispatches / handles tracking nulls and groups that saw no values
        self.null_state.accumulate(
            group_indices,
            values,
            opt_filter,
            total_num_groups,
            |group_index, new_value| {
                // SAFETY: group_index is guaranteed to be in bounds
                let value = unsafe { self.values.get_unchecked_mut(group_index) };
                (self.prim_fn)(value, new_value);
            },
        );

        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let values = emit_to.take_needed(&mut self.values);
        let nulls = self.null_state.build(emit_to);
        let values = PrimitiveArray::<T>::new(values.into(), nulls) // no copy
            .with_data_type(self.data_type.clone());
        Ok(Arc::new(values))
    }

    fn evaluate_preserving(&mut self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        selection.validate_num_groups(self.values.len())?;
        let values: Vec<T::Native> =
            selection.iter().map(|index| self.values[index]).collect();
        let nulls = self.null_state.build_preserving(selection)?;
        let values = PrimitiveArray::<T>::new(values.into(), nulls)
            .with_data_type(self.data_type.clone());
        Ok(Arc::new(values))
    }

    fn supports_evaluate_preserving(&self) -> bool {
        true
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.evaluate(emit_to).map(|arr| vec![arr])
    }

    fn state_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        self.evaluate_preserving(selection).map(|arr| vec![arr])
    }

    fn supports_state_preserving(&self) -> bool {
        true
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        // update / merge are the same
        self.update_batch(values, group_indices, None, total_num_groups)
    }

    /// Converts an input batch directly to a state batch
    ///
    /// The state is:
    /// - self.prim_fn for all non null, non filtered values
    /// - null otherwise
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let values = values[0].as_primitive::<T>().clone();

        // Initializing state with starting values
        let initial_state =
            PrimitiveArray::<T>::from_value(self.starting_value, values.len());

        // Recalculating values in case there is filter
        let values = match opt_filter {
            None => values,
            Some(filter) => {
                let (filter_values, filter_nulls) = filter.clone().into_parts();
                // Calculating filter mask as a result of bitand of filter, and converting it to null buffer
                let filter_bool = match filter_nulls {
                    Some(filter_nulls) => filter_nulls.inner() & &filter_values,
                    None => filter_values,
                };
                let filter_nulls = NullBuffer::from(filter_bool);

                // Rebuilding input values with a new nulls mask, which is equal to
                // the union of original nulls and filter mask
                let (dt, values_buf, original_nulls) = values.into_parts();
                let nulls_buf =
                    NullBuffer::union(original_nulls.as_ref(), Some(&filter_nulls));
                PrimitiveArray::<T>::new(values_buf, nulls_buf).with_data_type(dt)
            }
        };

        let state_values = compute::binary_mut(initial_state, &values, |mut x, y| {
            (self.prim_fn)(&mut x, y);
            x
        });
        let state_values = state_values
            .map_err(|_| {
                internal_datafusion_err!(
                    "initial_values underlying buffer must not be shared"
                )
            })?
            .map_err(DataFusionError::from)?
            .with_data_type(self.data_type.clone());

        Ok(vec![Arc::new(state_values)])
    }
    fn size(&self) -> usize {
        (self.values.capacity() + self.lanes.capacity()) * size_of::<T::Native>()
            + self.null_state.size()
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::Int64Array;
    use arrow::datatypes::Int64Type;

    use super::*;

    /// Batches of rows whose groups come in runs, of lengths that are not
    /// multiples of the lanes. Every group has rows, as groups exist for rows.
    fn batches(groups: usize) -> Vec<(Vec<usize>, Vec<i64>)> {
        let mut state = 7_u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as usize
        };
        (0..5)
            .map(|_| {
                let rows = groups + 1000 + next() % 7;
                let mut indices: Vec<usize> = (0..groups).collect();
                while indices.len() < rows {
                    let group = next() % groups;
                    let run = 1 + next() % 6;
                    indices.extend(std::iter::repeat_n(
                        group,
                        run.min(rows - indices.len()),
                    ));
                }
                let values = (0..rows).map(|_| next() as i64 % 1000 - 500).collect();
                (indices, values)
            })
            .collect()
    }

    /// The values of `accumulator` after `batches`, and those of the rows one
    /// by one with `prim_fn` from `start`.
    fn run<F>(
        mut accumulator: PrimitiveGroupsAccumulator<Int64Type, F>,
        groups: usize,
        start: i64,
        prim_fn: impl Fn(&mut i64, i64),
    ) -> (Vec<Option<i64>>, Vec<Option<i64>>)
    where
        F: Fn(&mut i64, i64) + Send + Sync + 'static,
    {
        let mut expected = vec![None; groups];
        for (indices, values) in batches(groups) {
            let array: ArrayRef = Arc::new(Int64Array::from(values.clone()));
            accumulator
                .update_batch(&[array], &indices, None, groups)
                .unwrap();
            for (&group, &value) in indices.iter().zip(&values) {
                let slot = expected[group].get_or_insert(start);
                prim_fn(slot, value);
            }
        }
        let actual = accumulator.evaluate(EmitTo::All).unwrap();
        let actual = actual.as_primitive::<Int64Type>().iter().collect();
        (actual, expected)
    }

    #[test]
    fn lanes_give_what_rows_one_by_one_give() {
        // Few groups use lanes; many do not.
        for groups in [3, MAX_LANED_GROUPS, MAX_LANED_GROUPS + 40] {
            let sum = |a: &mut i64, b: i64| *a = a.wrapping_add(b);
            let (actual, expected) = run(
                PrimitiveGroupsAccumulator::new(&DataType::Int64, sum),
                groups,
                0,
                sum,
            );
            assert_eq!(actual, expected, "sum over {groups} groups");
            let min = |a: &mut i64, b: i64| *a = (*a).min(b);
            let accumulator =
                PrimitiveGroupsAccumulator::<Int64Type, _>::new(&DataType::Int64, min)
                    .with_starting_value(i64::MAX);
            let (actual, expected) = run(accumulator, groups, i64::MAX, min);
            assert_eq!(actual, expected, "min over {groups} groups");
        }
    }

    #[test]
    fn preserving_reads_do_not_change_accumulator_state() -> Result<()> {
        let mut accumulator = PrimitiveGroupsAccumulator::<Int64Type, _>::new(
            &DataType::Int64,
            |current, value| *current += value,
        );
        let values = Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]));
        accumulator.update_batch(&[values], &[0, 1, 2], None, 4)?;

        let selection = GroupSelection::try_from_indices(&[3, 0, 1, 1], 4)?;
        let expected = Int64Array::from(vec![None, Some(1), None, None]);
        for _ in 0..2 {
            let actual = accumulator.evaluate_preserving(selection)?;
            assert_eq!(actual.as_primitive::<Int64Type>(), &expected);
            let state = accumulator.state_preserving(selection)?;
            assert_eq!(state[0].as_primitive::<Int64Type>(), &expected);
        }

        // Group indices and unselected state remain valid after repeated reads.
        let values = Arc::new(Int64Array::from(vec![5, 7]));
        accumulator.update_batch(&[values], &[1, 3], None, 4)?;
        let expected = Int64Array::from(vec![Some(1), Some(5), Some(3), Some(7)]);
        let actual = accumulator.evaluate_preserving(GroupSelection::all(4))?;
        assert_eq!(actual.as_primitive::<Int64Type>(), &expected);

        // A destructive read still sees all state after preserving reads.
        let actual = accumulator.evaluate(EmitTo::All)?;
        assert_eq!(actual.as_primitive::<Int64Type>(), &expected);
        assert!(accumulator.supports_evaluate_preserving());
        assert!(accumulator.supports_state_preserving());
        Ok(())
    }
}
