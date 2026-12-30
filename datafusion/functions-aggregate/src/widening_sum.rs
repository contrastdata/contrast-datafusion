// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sums of integers in a wider type, without writing the widened values to memory first.

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::{cast, sum};
use arrow::datatypes::{DataType, Float64Type, Int16Type, Int32Type, Int64Type};
use datafusion_common::{Result, exec_err};

/// Running totals of a sum of doubles: enough that additions don't wait for one another.
const LANES: usize = 8;

/// Whether [`sum_as_i64`] takes values of this type.
pub(crate) fn sums_as_i64(from: &DataType) -> bool {
    matches!(from, DataType::Int16 | DataType::Int32)
}

/// Whether [`sum_as_f64`] takes values of this type.
pub(crate) fn sums_as_f64(from: &DataType) -> bool {
    matches!(from, DataType::Int16 | DataType::Int32 | DataType::Int64)
}

/// The sum of `values` as `BIGINT`, wrapping on overflow. `None` if no value is valid.
pub(crate) fn sum_as_i64(values: &ArrayRef) -> Result<Option<i64>> {
    if values.null_count() > 0 {
        return Ok(sum(
            cast(values, &DataType::Int64)?.as_primitive::<Int64Type>()
        ));
    }
    if values.is_empty() {
        return Ok(None);
    }
    match values.data_type() {
        DataType::Int16 => Ok(Some(sum_i16(values.as_primitive::<Int16Type>().values()))),
        DataType::Int32 => Ok(Some(sum_i32(values.as_primitive::<Int32Type>().values()))),
        other => exec_err!("cannot sum {other} as Int64"),
    }
}

/// The sum of `values` as `DOUBLE`. `None` if no value is valid.
///
/// 64-bit values are each rounded to a double, as a cast rounds them. The order in which
/// they are added is this function's own, as it is for `sum`.
pub(crate) fn sum_as_f64(values: &ArrayRef) -> Result<Option<f64>> {
    if values.null_count() > 0 {
        return Ok(sum(
            cast(values, &DataType::Float64)?.as_primitive::<Float64Type>()
        ));
    }
    if values.is_empty() {
        return Ok(None);
    }
    match values.data_type() {
        // Doubles hold the sums of these exactly, for any batch that fits in memory.
        DataType::Int16 | DataType::Int32 => {
            Ok(sum_as_i64(values)?.map(|sum| sum as f64))
        }
        DataType::Int64 => Ok(Some(sum_i64_as_f64(
            values.as_primitive::<Int64Type>().values(),
        ))),
        other => exec_err!("cannot sum {other} as Float64"),
    }
}

#[inline(never)]
fn sum_i16(values: &[i16]) -> i64 {
    // 32 bits hold the sum of 2^16 values, and twice as many of them fit in a register.
    values
        .chunks(1 << 16)
        .map(|chunk| i64::from(chunk.iter().map(|value| i32::from(*value)).sum::<i32>()))
        .sum()
}

#[inline(never)]
fn sum_i32(values: &[i32]) -> i64 {
    values
        .iter()
        .fold(0, |sum, value| sum.wrapping_add(i64::from(*value)))
}

#[inline(never)]
fn sum_i64_as_f64(values: &[i64]) -> f64 {
    let mut sums = [0f64; LANES];
    let (chunks, remainder) = values.as_chunks::<LANES>();
    for chunk in chunks {
        for lane in 0..LANES {
            sums[lane] += chunk[lane] as f64;
        }
    }
    for (sum, value) in sums.iter_mut().zip(remainder) {
        *sum += *value as f64;
    }
    let mut lanes = LANES;
    while lanes > 1 {
        lanes /= 2;
        for lane in 0..lanes {
            sums[lane] += sums[lane + lanes];
        }
    }
    sums[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int16Array, Int32Array, Int64Array};
    use std::sync::Arc;

    /// Values of all magnitudes, the extremes among them, the same on every run.
    fn values(length: usize) -> Vec<i64> {
        let mut state = 1u64;
        let mut values: Vec<i64> = (0..length)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state as i64) >> (state % 64)
            })
            .collect();
        for (value, extreme) in values.iter_mut().zip([i64::MIN, i64::MAX, i64::MIN]) {
            *value = extreme;
        }
        values
    }

    #[test]
    fn sums_equal_those_of_cast_values() -> Result<()> {
        for length in [0, 1, 7, 8, 9, 1000, 8192, 70_001] {
            let values = values(length);
            let some = |index: usize| (!index.is_multiple_of(3)).then_some(());
            let arrays: Vec<ArrayRef> = vec![
                Arc::new(Int16Array::from_iter_values(
                    values.iter().map(|value| *value as i16),
                )),
                Arc::new(Int32Array::from_iter_values(
                    values.iter().map(|value| *value as i32),
                )),
                Arc::new(Int64Array::from(values.clone())),
                Arc::new(Int16Array::from(vec![i16::MIN; length])),
                Arc::new(Int16Array::from(vec![i16::MAX; length])),
                Arc::new(Int32Array::from(vec![i32::MIN; length])),
                Arc::new(Int64Array::from(vec![i64::MAX; length])),
                Arc::new(
                    (0..length)
                        .map(|index| some(index).map(|()| values[index] as i16))
                        .collect::<Int16Array>(),
                ),
                Arc::new(
                    (0..length)
                        .map(|index| some(index).map(|()| values[index]))
                        .collect::<Int64Array>(),
                ),
                Arc::new(Int32Array::from(vec![None; length])),
            ];
            for array in arrays {
                // A slice starts anywhere.
                for array in [array.slice(length.min(3), length - length.min(3)), array] {
                    let from = array.data_type();
                    assert!(sums_as_f64(from));
                    let expected = cast(&array, &DataType::Float64)?;
                    let expected = sum(expected.as_primitive::<Float64Type>());
                    let actual = sum_as_f64(&array)?;
                    if sums_as_i64(from) {
                        assert_eq!(actual, expected, "{from}, {length} rows");
                    } else {
                        // Rounding depends on the order of the additions.
                        assert_eq!(actual.is_some(), expected.is_some());
                        let difference =
                            actual.unwrap_or_default() - expected.unwrap_or_default();
                        let magnitude: f64 = array
                            .as_primitive::<Int64Type>()
                            .iter()
                            .flatten()
                            .map(|value| (value as f64).abs())
                            .sum();
                        assert!(
                            difference.abs() <= magnitude * 1e-12,
                            "{length} rows: {actual:?} and {expected:?}"
                        );
                    }
                    if sums_as_i64(from) {
                        let expected = cast(&array, &DataType::Int64)?;
                        assert_eq!(
                            sum_as_i64(&array)?,
                            sum(expected.as_primitive::<Int64Type>()),
                            "{from}, {length} rows"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
