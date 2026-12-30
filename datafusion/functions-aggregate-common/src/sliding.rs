// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Aggregates over window frames whose start moves, for which subtracting the rows that leave the
//! frame does not give the aggregate of the rows that stay.
//!
//! Floating-point subtraction does not undo addition: a NaN or infinity never leaves a running
//! total, and `1e16 + 1 - 1e16` is 0. [`SlidingFloatSum`] keeps a sum that can be subtracted from.
//! [`MergingAccumulator`] and [`RecomputingAccumulator`] take rows out of a frame without any
//! subtraction, for accumulators of a few numbers and for all others.

use std::collections::VecDeque;
use std::fmt::{Debug, Formatter};
use std::mem::{size_of, size_of_val};
use std::ops::Range;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, NullBufferBuilder, PrimitiveArray,
};
use arrow::buffer::NullBuffer;
use arrow::compute::concat;
use datafusion_common::{DataFusionError, Result, ScalarValue, internal_err};
use datafusion_expr_common::accumulator::Accumulator;

/// A sum of floating-point values that forgets the values subtracted from it.
///
/// Values that are not finite are counted instead of added, and the rounding error of the finite
/// ones is kept beside their sum, which makes it as precise as with twice the digits.
#[derive(Debug, Default, Clone, Copy)]
pub struct SlidingFloatSum {
    sum: f64,
    error: f64,
    finite: u64,
    nans: u64,
    infinities: u64,
    negative_infinities: u64,
}

impl SlidingFloatSum {
    pub fn add(&mut self, value: f64) {
        match self.count_of(value) {
            Some(count) => *count += 1,
            None => {
                self.finite += 1;
                self.add_finite(value);
            }
        }
    }

    /// Takes out a `value` that was added before.
    pub fn subtract(&mut self, value: f64) {
        match self.count_of(value) {
            Some(count) => *count -= 1,
            None => {
                self.finite -= 1;
                if self.finite == 0 {
                    // Leave nothing behind, not even of a sum that overflowed.
                    (self.sum, self.error) = (0.0, 0.0);
                } else {
                    self.add_finite(-value);
                }
            }
        }
    }

    /// The number of values in the sum.
    pub fn count(&self) -> u64 {
        self.finite + self.nans + self.infinities + self.negative_infinities
    }

    /// The sum, or `None` of no values.
    pub fn value(&self) -> Option<f64> {
        if self.count() == 0 {
            None
        } else if self.nans > 0 || (self.infinities > 0 && self.negative_infinities > 0) {
            Some(f64::NAN)
        } else if self.infinities > 0 {
            Some(f64::INFINITY)
        } else if self.negative_infinities > 0 {
            Some(f64::NEG_INFINITY)
        } else if self.sum.is_finite() {
            Some(self.sum + self.error)
        } else {
            Some(self.sum)
        }
    }

    /// The count of the values like `value`, if it is not finite.
    fn count_of(&mut self, value: f64) -> Option<&mut u64> {
        if value.is_finite() {
            None
        } else if value.is_nan() {
            Some(&mut self.nans)
        } else if value > 0.0 {
            Some(&mut self.infinities)
        } else {
            Some(&mut self.negative_infinities)
        }
    }

    /// Knuth's two-sum, whose `error` is exactly what rounding `sum` lost.
    fn add_finite(&mut self, value: f64) {
        let sum = self.sum + value;
        let added = sum - self.sum;
        self.error += (self.sum - (sum - added)) + (value - added);
        self.sum = sum;
    }
}

/// Moves `state` over `frames` for [`Accumulator::update_sliding`] and returns `value` of each.
///
/// `add` and `remove` take the rows that enter and leave a frame, in this order, except for the
/// rows that are NULL in `nulls`. `clear` empties the state.
#[expect(clippy::too_many_arguments)]
pub fn slide<O: ArrowPrimitiveType, S>(
    nulls: Option<&NullBuffer>,
    held: &Range<usize>,
    frames: &[Range<usize>],
    state: &mut S,
    clear: impl Fn(&mut S),
    add: impl Fn(&mut S, usize),
    remove: impl Fn(&mut S, usize),
    value: impl Fn(&S, &Range<usize>) -> Result<Option<O::Native>>,
) -> Result<PrimitiveArray<O>> {
    let nulls = nulls.filter(|nulls| nulls.null_count() > 0);
    let is_valid = |row: &usize| nulls.is_none_or(|nulls| nulls.is_valid(*row));
    let mut results: Vec<O::Native> = Vec::with_capacity(frames.len());
    let mut validity = NullBufferBuilder::new(frames.len());
    let mut held = held.clone();
    for frame in frames {
        if frame.start >= held.end {
            clear(state);
            held = frame.start..frame.start;
        }
        for row in (held.end..frame.end).filter(is_valid) {
            add(state, row);
        }
        for row in (held.start..frame.start).filter(is_valid) {
            remove(state, row);
        }
        held = frame.clone();
        let value = value(state, frame)?;
        validity.append(value.is_some());
        results.push(value.unwrap_or_default());
    }
    Ok(PrimitiveArray::new(results.into(), validity.finish()))
}

/// The arguments of an aggregate in the rows of a frame, the oldest first.
///
/// A frame often takes one row at a time. Joining chunks of like sizes keeps their number
/// logarithmic, and copies each row as often, which also lets go of the batches they are from.
#[derive(Debug, Default)]
struct FrameRows {
    chunks: VecDeque<Vec<ArrayRef>>,
    len: usize,
}

impl FrameRows {
    fn push(&mut self, values: &[ArrayRef]) -> Result<()> {
        let rows = chunk_len(values);
        if rows == 0 {
            return Ok(());
        }
        self.len += rows;
        self.chunks.push_back(values.to_vec());
        while let [.., before, last] = self.chunks.make_contiguous()
            && chunk_len(before) <= chunk_len(last)
        {
            let joined = before
                .iter()
                .zip(last.iter())
                .map(|(before, last)| Ok(concat(&[before.as_ref(), last.as_ref()])?))
                .collect::<Result<Vec<_>>>()?;
            *before = joined;
            self.chunks.pop_back();
        }
        Ok(())
    }

    /// Drops the `rows` oldest rows.
    fn pop(&mut self, mut rows: usize) -> Result<()> {
        if rows > self.len {
            return internal_err!("{rows} rows left a frame of {}", self.len);
        }
        self.len -= rows;
        while rows > 0
            && let Some(chunk) = self.chunks.front_mut()
        {
            let len = chunk_len(chunk);
            if len <= rows {
                self.chunks.pop_front();
                rows -= len;
            } else {
                for values in chunk {
                    *values = values.slice(rows, len - rows);
                }
                rows = 0;
            }
        }
        Ok(())
    }

    fn size(&self) -> usize {
        self.chunks
            .iter()
            .flatten()
            .map(|values| values.get_array_memory_size())
            .sum()
    }
}

fn chunk_len(values: &[ArrayRef]) -> usize {
    values.first().map_or(0, |values| values.len())
}

type NewAccumulator = Box<dyn Fn() -> Result<Box<dyn Accumulator>> + Send + Sync>;

/// Aggregates the rows of each frame anew, for accumulators that cannot take rows back. A frame
/// costs as much as it has rows, as in an engine without incremental frames.
pub struct RecomputingAccumulator {
    new_accumulator: NewAccumulator,
    rows: FrameRows,
}

impl RecomputingAccumulator {
    pub fn new(
        new_accumulator: impl Fn() -> Result<Box<dyn Accumulator>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            new_accumulator: Box::new(new_accumulator),
            rows: FrameRows::default(),
        }
    }

    fn aggregate(&self) -> Result<Box<dyn Accumulator>> {
        let mut accumulator = (self.new_accumulator)()?;
        for values in &self.rows.chunks {
            accumulator.update_batch(values)?;
        }
        Ok(accumulator)
    }
}

impl Debug for RecomputingAccumulator {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecomputingAccumulator")
            .field("rows", &self.rows.len)
            .finish_non_exhaustive()
    }
}

impl Accumulator for RecomputingAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.rows.push(values)
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.rows.pop(chunk_len(values))
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        self.aggregate()?.evaluate()
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.rows.size()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.aggregate()?.state()
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        internal_err!("the aggregate of a window frame has no states to merge")
    }
}

/// An accumulator whose partial results are plain values, for [`MergingAccumulator`].
pub trait MergeableAccumulator: Accumulator + Clone {
    /// Adds the rows `other` has aggregated, which come after those of `self`.
    fn merge_from(&mut self, other: &Self);
}

/// Merges the partial results of the rows in each frame, for accumulators small enough to keep
/// one for each row.
///
/// The frame is a queue made of two stacks. New rows are aggregated together. When a row has to
/// leave, each of them is merged with all newer ones, so that the partial result of the rows left
/// of them is always at hand. Each row is merged twice at most, however long the frame.
#[derive(Debug)]
pub struct MergingAccumulator<A> {
    empty: A,
    /// The older rows, the newest first, each merged with the newer ones among them.
    older: Vec<A>,
    /// The newer rows, the oldest first.
    newer: Vec<A>,
    /// All of `newer` together.
    newer_total: A,
}

impl<A: MergeableAccumulator> MergingAccumulator<A> {
    /// `empty` has no rows yet.
    pub fn new(empty: A) -> Self {
        Self {
            newer_total: empty.clone(),
            empty,
            older: vec![],
            newer: vec![],
        }
    }

    fn total(&self) -> A {
        match self.older.last() {
            Some(older) => {
                let mut total = older.clone();
                total.merge_from(&self.newer_total);
                total
            }
            None => self.newer_total.clone(),
        }
    }
}

impl<A: MergeableAccumulator + 'static> Accumulator for MergingAccumulator<A> {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let mut push = |values: &[ArrayRef]| {
            let mut accumulator = self.empty.clone();
            accumulator.update_batch(values)?;
            self.newer.push(accumulator);
            Ok::<_, DataFusionError>(())
        };
        match chunk_len(values) {
            // As most frames take their rows.
            1 => push(values)?,
            rows => {
                for row in 0..rows {
                    push(&values.iter().map(|x| x.slice(row, 1)).collect::<Vec<_>>())?;
                }
            }
        }
        self.newer_total.update_batch(values)
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let rows = chunk_len(values);
        let older = rows.min(self.older.len());
        self.older.truncate(self.older.len() - older);
        let rows = rows - older;
        if rows > self.newer.len() {
            return internal_err!("{rows} rows left a frame of {}", self.newer.len());
        }
        if rows > 0 {
            for mut row in self.newer.drain(rows..).rev() {
                if let Some(newer) = self.older.last() {
                    row.merge_from(newer);
                }
                self.older.push(row);
            }
            self.newer.clear();
            self.newer_total = self.empty.clone();
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        self.total().evaluate()
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + (self.older.capacity() + self.newer.capacity()) * size_of::<A>()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.total().state()
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        internal_err!("the aggregate of a window frame has no states to merge")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{AsArray, Int64Array};
    use arrow::datatypes::Int64Type;

    use super::*;

    #[test]
    fn float_sum_forgets_what_left_it() {
        let sum_of = |values: &[f64], left: usize| {
            let mut sum = SlidingFloatSum::default();
            for value in values {
                sum.add(*value);
            }
            for value in &values[..left] {
                sum.subtract(*value);
            }
            sum.value()
        };
        assert_eq!(sum_of(&[1e16, 1.0, 1.0, 1.0], 1), Some(3.0));
        assert_eq!(sum_of(&[1e300, 0.1, 0.2], 1), Some(0.1 + 0.2));
        assert!(sum_of(&[f64::NAN, 1.0], 0).is_some_and(f64::is_nan));
        assert_eq!(sum_of(&[f64::NAN, 1.0], 1), Some(1.0));
        assert_eq!(sum_of(&[f64::INFINITY, 1.0], 0), Some(f64::INFINITY));
        assert!(sum_of(&[f64::INFINITY, f64::NEG_INFINITY], 0).is_some_and(f64::is_nan));
        assert_eq!(
            sum_of(&[f64::INFINITY, f64::NEG_INFINITY, 1.0], 1),
            Some(f64::NEG_INFINITY)
        );
        assert_eq!(
            sum_of(&[f64::INFINITY, f64::NEG_INFINITY, 1.0], 2),
            Some(1.0)
        );
        assert_eq!(sum_of(&[f64::MAX, f64::MAX], 0), Some(f64::INFINITY));
        assert_eq!(sum_of(&[f64::MAX, f64::MAX], 2), None);
        assert_eq!(sum_of(&[], 0), None);
    }

    /// The values in the order they came in, which shows any row lost or out of place.
    #[derive(Debug, Default, Clone)]
    struct Digits {
        digits: i64,
        count: i64,
    }

    impl Digits {
        fn append(&mut self, digits: i64, count: i64) {
            self.digits = self.digits * 10_i64.pow(count as u32) + digits;
            self.count += count;
        }
    }

    impl MergeableAccumulator for Digits {
        fn merge_from(&mut self, other: &Self) {
            self.append(other.digits, other.count);
        }
    }

    impl Accumulator for Digits {
        fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
            for value in values[0].as_primitive::<Int64Type>().values() {
                self.append(*value, 1);
            }
            Ok(())
        }

        fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
            internal_err!("a window merges no states")
        }

        fn evaluate(&mut self) -> Result<ScalarValue> {
            Ok(self.digits.into())
        }

        fn state(&mut self) -> Result<Vec<ScalarValue>> {
            Ok(vec![self.digits.into(), self.count.into()])
        }

        fn size(&self) -> usize {
            size_of_val(self)
        }
    }

    #[test]
    fn frames_hold_the_rows_between_their_ends_in_order() -> Result<()> {
        let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (0..200).map(|x| 1 + x * 7 % 9),
        ));
        // How many rows enter and leave with each frame, of at most 15 rows.
        for steps in [
            vec![(1, 1)],
            vec![(3, 0), (0, 2), (2, 3)],
            vec![(15, 0), (0, 15)],
            vec![(7, 0), (1, 1), (1, 1), (8, 0), (0, 5), (1, 10), (0, 1)],
            vec![(4, 1), (0, 0), (5, 8)],
        ] {
            let mut merging = MergingAccumulator::new(Digits::default());
            let mut recomputing =
                RecomputingAccumulator::new(|| Ok(Box::<Digits>::default()));
            let (mut start, mut end) = (0, 0);
            for (enter, leave) in steps.iter().cycle() {
                if end + enter > values.len() {
                    break;
                }
                let entering = [values.slice(end, *enter)];
                let leaving = [values.slice(start, *leave)];
                (start, end) = (start + leave, end + enter);
                let mut expected = Digits::default();
                expected.update_batch(&[values.slice(start, end - start)])?;
                for frame in [&mut merging as &mut dyn Accumulator, &mut recomputing as _]
                {
                    if !entering[0].is_empty() {
                        frame.update_batch(&entering)?;
                    }
                    if !leaving[0].is_empty() {
                        frame.retract_batch(&leaving)?;
                    }
                    assert_eq!(
                        frame.evaluate()?,
                        ScalarValue::from(expected.digits),
                        "rows {start}..{end} of {steps:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_long_frame_has_few_chunks() -> Result<()> {
        let mut rows = FrameRows::default();
        for row in 0..10_000_i64 {
            rows.push(&[Arc::new(Int64Array::from(vec![row]))])?;
            if row >= 1_000 {
                rows.pop(1)?;
            }
            assert!(rows.chunks.len() <= 12, "{}", rows.chunks.len());
        }
        assert_eq!(rows.len, 1_000);
        Ok(())
    }
}
