// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Helpers for [`Accumulator::update_running`]: the value of an aggregate after each row of a
//! batch, without a [`ScalarValue`] for each of them.
//!
//! [`Accumulator::update_running`]: datafusion_expr_common::accumulator::Accumulator::update_running
//! [`ScalarValue`]: datafusion_common::ScalarValue

use std::ops::Range;

use arrow::array::{Array, ArrowPrimitiveType, NullBufferBuilder, PrimitiveArray};
use datafusion_common::Result;

/// Splits `len` rows at `starts`, the ascending rows at which the aggregate starts anew. Each run
/// comes with whether it starts anew: only the first one, which may be empty, goes on from the
/// state before the batch.
pub fn runs(
    len: usize,
    starts: &[usize],
) -> impl Iterator<Item = (bool, Range<usize>)> + '_ {
    let end_of = move |run: usize| starts.get(run).copied().unwrap_or(len);
    std::iter::once((false, 0..end_of(0))).chain(
        starts
            .iter()
            .enumerate()
            .map(move |(run, start)| (true, *start..end_of(run + 1))),
    )
}

/// Runs an aggregate over the valid rows of `input` and returns its value after each row.
///
/// `state` is `None` before the first valid value, where the aggregate is NULL. `first` makes the
/// state of one value, `next` adds a value to a state, and `value` is the aggregate of a state.
/// `starts` are the rows at which the state becomes `None` again, see [`runs`].
pub fn running_primitive<I, O, S>(
    input: &PrimitiveArray<I>,
    starts: &[usize],
    state: &mut Option<S>,
    first: impl Fn(I::Native) -> Result<S>,
    next: impl Fn(S, I::Native) -> Result<S>,
    value: impl Fn(S) -> Result<O::Native>,
) -> Result<PrimitiveArray<O>>
where
    I: ArrowPrimitiveType,
    O: ArrowPrimitiveType,
    S: Copy,
{
    let mut results: Vec<O::Native> = Vec::with_capacity(input.len());
    let nulls = input.nulls().filter(|nulls| nulls.null_count() > 0);
    let Some(nulls) = nulls else {
        for (anew, run) in runs(input.len(), starts) {
            if anew {
                *state = None;
            }
            let mut rows = input.values()[run].iter();
            let mut current = match *state {
                Some(current) => current,
                None => {
                    let Some(row) = rows.next() else { continue };
                    let current = first(*row)?;
                    results.push(value(current)?);
                    current
                }
            };
            for row in rows {
                current = next(current, *row)?;
                results.push(value(current)?);
            }
            *state = Some(current);
        }
        return Ok(PrimitiveArray::new(results.into(), None));
    };

    let mut validity = NullBufferBuilder::new(input.len());
    for (anew, run) in runs(input.len(), starts) {
        if anew {
            *state = None;
        }
        for row in run {
            if nulls.is_valid(row) {
                let row = input.values()[row];
                *state = Some(match *state {
                    Some(current) => next(current, row)?,
                    None => first(row)?,
                });
            }
            validity.append(state.is_some());
            results.push(match *state {
                Some(current) => value(current)?,
                None => O::Native::default(),
            });
        }
    }
    Ok(PrimitiveArray::new(results.into(), validity.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::Int64Type;

    fn running_sum(
        input: &Int64Array,
        starts: &[usize],
        state: &mut Option<i64>,
    ) -> Int64Array {
        running_primitive::<Int64Type, Int64Type, _>(
            input,
            starts,
            state,
            Ok,
            |sum, value| Ok(sum + value),
            Ok,
        )
        .unwrap()
    }

    #[test]
    fn a_run_goes_on_from_the_state_and_later_runs_start_anew() {
        let input = Int64Array::from(vec![1, 2, 3, 4, 5]);
        let mut state = Some(10);
        assert_eq!(
            running_sum(&input, &[2, 4], &mut state),
            Int64Array::from(vec![11, 13, 3, 7, 5])
        );
        assert_eq!(state, Some(5));
        assert_eq!(
            running_sum(&input, &[0], &mut state),
            Int64Array::from(vec![1, 3, 6, 10, 15])
        );
        assert_eq!(state, Some(15));
        assert_eq!(running_sum(&input.slice(0, 0), &[], &mut state).len(), 0);
        assert_eq!(state, Some(15));
    }

    #[test]
    fn a_run_is_null_until_its_first_value() {
        // Sliced, so that the validity has an offset.
        let input = Int64Array::from(vec![
            Some(9),
            None,
            Some(1),
            None,
            None,
            Some(2),
            Some(3),
            None,
        ])
        .slice(1, 7);
        let mut state = None;
        assert_eq!(
            running_sum(&input, &[3, 6], &mut state),
            Int64Array::from(vec![None, Some(1), Some(1), None, Some(2), Some(5), None])
        );
        assert_eq!(state, None);
        state = Some(4);
        assert_eq!(
            running_sum(&input, &[], &mut state),
            Int64Array::from(vec![4, 5, 5, 5, 7, 10, 10])
        );
    }

    #[test]
    fn runs_cover_every_row_once() {
        let all = |len, starts: &[usize]| runs(len, starts).collect::<Vec<_>>();
        assert_eq!(all(3, &[]), vec![(false, 0..3)]);
        assert_eq!(
            all(3, &[0, 2]),
            vec![(false, 0..0), (true, 0..2), (true, 2..3)]
        );
        assert_eq!(all(0, &[]), vec![(false, 0..0)]);
    }
}
