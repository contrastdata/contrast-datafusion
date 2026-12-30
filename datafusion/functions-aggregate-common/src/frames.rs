// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The results of an aggregate in many window frames, for [`Accumulator::evaluate_frames`]
//!
//! [`Accumulator::evaluate_frames`]: datafusion_expr_common::accumulator::Accumulator::evaluate_frames

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, AsArray, NullBufferBuilder,
    PrimitiveArray, UInt32Array, downcast_primitive, make_comparator,
};
use arrow::buffer::NullBuffer;
use arrow::compute::{SortOptions, concat, take};
use arrow::datatypes::{DataType, Float64Type};
use datafusion_common::cast::as_float64_array;
use datafusion_common::{Result, ScalarValue, internal_err};

/// An aggregate of the rows in a window frame, which enter and leave it one after the other.
pub trait FrameState {
    /// The arguments in one row
    type Value: Copy;
    type Output: ArrowPrimitiveType;

    /// Goes back to a frame without rows.
    fn clear(&mut self);

    /// Adds the next row to the frame. Rows with a null are not added.
    fn add(&mut self, value: Self::Value) -> Result<()>;

    /// Takes the oldest row out of the frame. Only accumulators for sliding frames need it.
    fn remove(&mut self, _value: Self::Value) -> Result<()> {
        internal_err!("a row left the frame of an aggregate that cannot take it back")
    }

    /// The result of the rows in the frame.
    fn result(&self) -> Result<Option<<Self::Output as ArrowPrimitiveType>::Native>>;
}

/// Moves the frame of `state` along `frames`, which keep to the terms of
/// [`Accumulator::evaluate_frames`], and returns its results. `value` is the value of each row
/// that is valid in `nulls`.
///
/// [`Accumulator::evaluate_frames`]: datafusion_expr_common::accumulator::Accumulator::evaluate_frames
pub fn state_frames<S: FrameState>(
    state: &mut S,
    value: impl Fn(usize) -> S::Value,
    nulls: Option<&NullBuffer>,
    last: &Range<usize>,
    frames: &[Range<usize>],
    data_type: &DataType,
) -> Result<ArrayRef> {
    let mut results = Vec::with_capacity(frames.len());
    let mut result_nulls = NullBufferBuilder::new(frames.len());
    let result = |state: &mut S| {
        let result = state.result()?;
        result_nulls.append(result.is_some());
        results.push(result.unwrap_or_default());
        Ok(())
    };
    match nulls.filter(|nulls| nulls.null_count() > 0) {
        None => walk_frames(
            state,
            last,
            frames,
            S::clear,
            |state, row| state.add(value(row)),
            |state, row| state.remove(value(row)),
            result,
        )?,
        Some(nulls) => walk_frames(
            state,
            last,
            frames,
            S::clear,
            |state, row| match nulls.is_valid(row) {
                true => state.add(value(row)),
                false => Ok(()),
            },
            |state, row| match nulls.is_valid(row) {
                true => state.remove(value(row)),
                false => Ok(()),
            },
            result,
        )?,
    }
    let results = PrimitiveArray::<S::Output>::new(results.into(), result_nulls.finish());
    Ok(Arc::new(results.with_data_type(data_type.clone())))
}

/// [`state_frames`] of an aggregate of one argument.
pub fn primitive_frames<T: ArrowPrimitiveType, S: FrameState<Value = T::Native>>(
    state: &mut S,
    values: &PrimitiveArray<T>,
    last: &Range<usize>,
    frames: &[Range<usize>],
    data_type: &DataType,
) -> Result<ArrayRef> {
    let input = values.values();
    state_frames(
        state,
        |row| input[row],
        values.nulls(),
        last,
        frames,
        data_type,
    )
}

/// [`state_frames`] of an aggregate of pairs of floats, such as a correlation.
pub fn float_pair_frames<S: FrameState<Value = (f64, f64), Output = Float64Type>>(
    state: &mut S,
    values: &[ArrayRef],
    last: &Range<usize>,
    frames: &[Range<usize>],
) -> Result<ArrayRef> {
    let (left, right) = (as_float64_array(&values[0])?, as_float64_array(&values[1])?);
    let nulls = NullBuffer::union(left.nulls(), right.nulls());
    let (left, right) = (left.values(), right.values());
    state_frames(
        state,
        |row| (left[row], right[row]),
        nulls.as_ref(),
        last,
        frames,
        &DataType::Float64,
    )
}

/// Calls `add` for each row that enters a frame, `remove` for each that leaves it, and `result`
/// once the state is that of the next frame. Between frames that share no rows, `clear` takes
/// the place of all calls of `remove`.
#[inline(always)]
pub fn walk_frames<S>(
    state: &mut S,
    last: &Range<usize>,
    frames: &[Range<usize>],
    clear: impl Fn(&mut S),
    add: impl Fn(&mut S, usize) -> Result<()>,
    remove: impl Fn(&mut S, usize) -> Result<()>,
    mut result: impl FnMut(&mut S) -> Result<()>,
) -> Result<()> {
    let Range { mut start, mut end } = last.clone();
    for frame in frames {
        if frame.start > start && frame.start >= end {
            clear(state);
            (start, end) = (frame.start, frame.start);
        }
        for row in end..frame.end {
            add(state, row)?;
        }
        for row in start..frame.start {
            remove(state, row)?;
        }
        (start, end) = (frame.start, end.max(frame.end));
        result(state)?;
    }
    Ok(())
}

/// The number of rows in each frame where all of `values` are valid, of which `count` were in
/// `last`.
pub fn count_frames(
    count: &mut i64,
    values: &[ArrayRef],
    last: &Range<usize>,
    frames: &[Range<usize>],
) -> Result<Vec<i64>> {
    let nulls = values
        .iter()
        .map(|values| values.logical_nulls())
        .fold(None, |all, nulls| {
            NullBuffer::union(all.as_ref(), nulls.as_ref())
        })
        .filter(|nulls| nulls.null_count() > 0);
    let mut counts = Vec::with_capacity(frames.len());
    let Some(nulls) = nulls else {
        let Range { mut start, mut end } = last.clone();
        for frame in frames {
            if frame.start > start && frame.start >= end {
                *count = 0;
                (start, end) = (frame.start, frame.start);
            }
            *count += frame.end.saturating_sub(end) as i64 - (frame.start - start) as i64;
            (start, end) = (frame.start, end.max(frame.end));
            counts.push(*count);
        }
        return Ok(counts);
    };
    walk_frames(
        count,
        last,
        frames,
        |count| *count = 0,
        |count, row| {
            *count += i64::from(nulls.is_valid(row));
            Ok(())
        },
        |count, row| {
            *count -= i64::from(nulls.is_valid(row));
            Ok(())
        },
        |count| {
            counts.push(*count);
            Ok(())
        },
    )?;
    Ok(counts)
}

/// Which of two values an aggregate returns
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extreme {
    Min,
    Max,
}

impl Extreme {
    /// How a value compares to the best one so far if it takes its place.
    fn better(self) -> Ordering {
        match self {
            Extreme::Min => Ordering::Less,
            Extreme::Max => Ordering::Greater,
        }
    }
}

/// Whether [`growing_extremes`] and [`sliding_extremes`] support a type: the types whose values
/// compare as arrays like they do as scalars.
pub fn supports_extremes(data_type: &DataType) -> bool {
    use DataType::*;
    match data_type {
        Interval(_) => false,
        Boolean | Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView
        | FixedSizeBinary(_) => true,
        data_type => data_type.is_primitive(),
    }
}

/// Calls `$body` with `$compare`, which compares two rows of `$values`.
macro_rules! with_comparison {
    ($values:expr, $compare:ident => $body:expr) => {{
        macro_rules! primitive {
            ($t:ty) => {{
                let values = $values.as_primitive::<$t>().values();
                let $compare =
                    |left: usize, right: usize| values[left].compare(values[right]);
                $body
            }};
        }
        downcast_primitive! {
            $values.data_type() => (primitive),
            _ => {
                let $compare = make_comparator($values, $values, SortOptions::default())?;
                $body
            }
        }
    }};
}

/// The least or greatest value in each of `frames`, which only grow or begin anew. `best` is
/// the one in `last`, and that in the last frame afterwards.
pub fn growing_extremes(
    extreme: Extreme,
    best: &mut ScalarValue,
    values: &ArrayRef,
    last: &Range<usize>,
    frames: &[Range<usize>],
) -> Result<ArrayRef> {
    // The rows that `best` is from may be gone, so it goes before the others as row 0.
    let offset = usize::from(!best.is_null());
    let values = match offset {
        0 => Arc::clone(values),
        _ => concat(&[&best.to_array()?, values])?,
    };
    let values = values.as_ref();
    let nulls = values.logical_nulls().filter(|n| n.null_count() > 0);
    let better = extreme.better();
    let mut rows = Vec::with_capacity(frames.len());
    let mut current = (offset > 0).then_some(0);
    with_comparison!(values, compare => walk_frames(
        &mut current,
        last,
        frames,
        |current| *current = None,
        |current, row| {
            let row = row + offset;
            if nulls.as_ref().is_none_or(|nulls| nulls.is_valid(row))
                && current.is_none_or(|current| compare(row, current) == better)
            {
                *current = Some(row);
            }
            Ok(())
        },
        |_, _| internal_err!("a row left the frame of an aggregate that cannot take it back"),
        |current| {
            rows.push(current.map(|row| row as u32));
            Ok(())
        },
    ))?;
    *best = match current {
        Some(row) => ScalarValue::try_from_array(values, row)?,
        None => ScalarValue::try_from(values.data_type())?,
    };
    Ok(take(values, &UInt32Array::from(rows), None)?)
}

/// The least or greatest value in each of `frames`.
///
/// The rows that can still become the result form a queue: a new row takes the place of those
/// before it that are no better, and a row at the front leaves it with the frame.
pub fn sliding_extremes(
    extreme: Extreme,
    values: &ArrayRef,
    last: &Range<usize>,
    frames: &[Range<usize>],
) -> Result<ArrayRef> {
    let values = values.as_ref();
    let nulls = values.logical_nulls().filter(|n| n.null_count() > 0);
    let better = extreme.better();
    // The queue is what `queue` holds from `front` on.
    let mut queue: Vec<u32> = Vec::new();
    let mut front = 0;
    let mut rows = Vec::with_capacity(frames.len());
    let Range { mut start, mut end } = last.clone();
    // Rows of the last frame that are not in the next one do not matter.
    if let Some(first) = frames.first() {
        start = start.max(first.start);
        end = start;
    }
    with_comparison!(values, compare => {
        for frame in frames {
            if frame.start > start {
                start = frame.start;
                while front < queue.len() && (queue[front] as usize) < start {
                    front += 1;
                }
                // Keep the memory to twice the length of the queue.
                if front > queue.len() / 2 {
                    queue.drain(..front);
                    front = 0;
                }
            }
            for row in end.max(start)..frame.end {
                if nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
                    continue;
                }
                while let Some(&back) = queue[front..].last()
                    && compare(back as usize, row) != better
                {
                    queue.pop();
                }
                queue.push(row as u32);
            }
            end = end.max(frame.end);
            rows.push(queue.get(front).copied());
        }
    });
    Ok(take(values, &UInt32Array::from(rows), None)?)
}
