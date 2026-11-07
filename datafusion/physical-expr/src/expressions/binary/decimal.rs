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

//! Decimal addition, subtraction and multiplication without a check per value.
//!
//! Arrow's kernels check every decimal result for overflow, through a fallible
//! closure per value and, for a 128-bit product, a call to a runtime routine,
//! so nothing vectorizes. When the largest magnitudes of a batch's operands
//! show that no result can overflow, the plain operations give the same
//! results; this module computes them so, with the result type Arrow's kernels
//! give. Otherwise it declines, and the caller uses Arrow's kernels and their
//! errors.

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Decimal128Array};
use arrow::compute::{binary, unary};
use arrow::datatypes::{DECIMAL128_MAX_PRECISION, DECIMAL128_MAX_SCALE, DataType};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::{ColumnarValue, Operator};

/// A decimal operand: an array, or a non-null scalar.
enum Operand<'a> {
    Array(&'a Decimal128Array),
    Scalar(i128),
}

impl<'a> Operand<'a> {
    fn of(value: &'a ColumnarValue) -> Option<Self> {
        match value {
            ColumnarValue::Array(array) => Some(Self::Array(
                array.as_primitive_opt::<arrow::datatypes::Decimal128Type>()?,
            )),
            ColumnarValue::Scalar(ScalarValue::Decimal128(Some(value), _, _)) => {
                Some(Self::Scalar(*value))
            }
            ColumnarValue::Scalar(_) => None,
        }
    }

    /// The largest magnitude of the operand's values, null slots included.
    fn max_magnitude(&self) -> u128 {
        match self {
            Self::Array(array) => max_magnitude(array.values()),
            Self::Scalar(value) => value.unsigned_abs(),
        }
    }
}

/// The largest magnitude among `values`. Most decimals fit in 64 bits: their
/// high halves only extend the signs of their low halves, which one loop checks
/// while it measures the low halves, without 128-bit comparisons.
fn max_magnitude(values: &[i128]) -> u128 {
    let mut wide = 0u64;
    let mut max = 0u64;
    for &value in values {
        let low = value as i64;
        wide |= ((value >> 64) as i64 ^ (low >> 63)) as u64;
        max = max.max(low.unsigned_abs());
    }
    if wide == 0 {
        max.into()
    } else {
        values
            .iter()
            .fold(0, |max, value| max.max(value.unsigned_abs()))
    }
}

/// `lhs op rhs` for two `Decimal128` operands and `op` one of `+`, `-` and `*`,
/// if no value of the result can overflow; `None` otherwise, or for other
/// operands.
pub(super) fn evaluate(
    op: Operator,
    lhs: &ColumnarValue,
    rhs: &ColumnarValue,
) -> Result<Option<ColumnarValue>> {
    let (DataType::Decimal128(p1, s1), DataType::Decimal128(p2, s2)) =
        (lhs.data_type(), rhs.data_type())
    else {
        return Ok(None);
    };
    let (Some(l), Some(r)) = (Operand::of(lhs), Operand::of(rhs)) else {
        return Ok(None);
    };
    if matches!((&l, &r), (Operand::Scalar(_), Operand::Scalar(_))) {
        return Ok(None);
    }
    // The result's precision and scale, and the factors that bring both
    // operands to its scale, by the rules of Arrow's kernels.
    let (precision, scale, l_mul, r_mul) = match op {
        Operator::Plus | Operator::Minus => {
            let scale = s1.max(s2);
            let precision = (scale.saturating_add((p1 as i8 - s1).max(p2 as i8 - s2))
                as u8)
                .saturating_add(1)
                .min(DECIMAL128_MAX_PRECISION);
            let factor = |s: i8| 10i128.checked_pow(u32::try_from(scale - s).ok()?);
            let (Some(l_mul), Some(r_mul)) = (factor(s1), factor(s2)) else {
                return Ok(None);
            };
            (precision, scale, l_mul, r_mul)
        }
        Operator::Multiply => {
            let scale = s1.saturating_add(s2);
            if scale > DECIMAL128_MAX_SCALE {
                return Ok(None);
            }
            let precision = p1.saturating_add(p2 + 1).min(DECIMAL128_MAX_PRECISION);
            (precision, scale, 1, 1)
        }
        _ => return Ok(None),
    };
    // The largest magnitude any result, or any scaled operand, can take.
    let scaled = |operand: &Operand, factor: i128| {
        operand.max_magnitude().checked_mul(factor as u128)
    };
    let bound = match op {
        Operator::Multiply => l.max_magnitude().checked_mul(r.max_magnitude()),
        _ => scaled(&l, l_mul)
            .zip(scaled(&r, r_mul))
            .and_then(|(l, r)| l.checked_add(r)),
    };
    if bound.is_none_or(|bound| bound > i128::MAX as u128) {
        return Ok(None);
    }
    let result = match op {
        Operator::Multiply => compute(&l, &r, |a, b| a.wrapping_mul(b))?,
        Operator::Plus if l_mul == 1 && r_mul == 1 => {
            compute(&l, &r, |a, b| a.wrapping_add(b))?
        }
        Operator::Minus if l_mul == 1 && r_mul == 1 => {
            compute(&l, &r, |a, b| a.wrapping_sub(b))?
        }
        Operator::Plus => compute(&l, &r, |a, b| {
            a.wrapping_mul(l_mul).wrapping_add(b.wrapping_mul(r_mul))
        })?,
        _ => compute(&l, &r, |a, b| {
            a.wrapping_mul(l_mul).wrapping_sub(b.wrapping_mul(r_mul))
        })?,
    };
    let result: ArrayRef = Arc::new(result.with_precision_and_scale(precision, scale)?);
    Ok(Some(ColumnarValue::Array(result)))
}

fn compute(
    l: &Operand,
    r: &Operand,
    op: impl Fn(i128, i128) -> i128,
) -> Result<Decimal128Array> {
    Ok(match (l, r) {
        (Operand::Array(l), Operand::Array(r)) => binary(*l, *r, op)?,
        (Operand::Array(l), Operand::Scalar(r)) => unary(*l, |l| op(l, *r)),
        (Operand::Scalar(l), Operand::Array(r)) => unary(*r, |r| op(*l, r)),
        (Operand::Scalar(_), Operand::Scalar(_)) => {
            unreachable!("two scalars are left to Arrow's kernels")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;
    use arrow::compute::kernels::numeric;
    use datafusion_physical_expr_common::datum::apply;

    fn decimals(values: &[Option<i128>], precision: u8, scale: i8) -> ColumnarValue {
        let array = Decimal128Array::from(values.to_vec())
            .with_precision_and_scale(precision, scale)
            .unwrap();
        ColumnarValue::Array(Arc::new(array))
    }

    fn scalar(value: i128, precision: u8, scale: i8) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::Decimal128(Some(value), precision, scale))
    }

    fn arrow(op: Operator, lhs: &ColumnarValue, rhs: &ColumnarValue) -> ArrayRef {
        let kernel = match op {
            Operator::Plus => numeric::add,
            Operator::Minus => numeric::sub,
            _ => numeric::mul,
        };
        apply(lhs, rhs, kernel).unwrap().into_array(1).unwrap()
    }

    #[test]
    fn results_and_types_are_arrows() {
        let values: Vec<Option<i128>> = (0..1000)
            .map(|i| (i % 7 != 0).then_some((i * 7919 % 2003) - 1000))
            .collect();
        let operands = [
            decimals(&values, 15, 2),
            decimals(&values, 12, 4),
            scalar(100, 10, 2),
            scalar(-3, 3, 0),
        ];
        for op in [Operator::Plus, Operator::Minus, Operator::Multiply] {
            for lhs in &operands {
                for rhs in &operands {
                    let ours = evaluate(op, lhs, rhs).unwrap();
                    if matches!(
                        (lhs, rhs),
                        (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_))
                    ) {
                        assert!(ours.is_none());
                        continue;
                    }
                    let ours = ours.unwrap().into_array(1).unwrap();
                    let theirs = arrow(op, lhs, rhs);
                    assert_eq!(ours.data_type(), theirs.data_type(), "{op}");
                    assert_eq!(ours.as_ref(), theirs.as_ref(), "{op}");
                }
            }
        }
    }

    #[test]
    fn magnitudes_are_measured_beyond_64_bits_too() {
        assert_eq!(max_magnitude(&[3, -7, 5]), 7);
        assert_eq!(max_magnitude(&[i64::MIN as i128, 1]), 1 << 63);
        assert_eq!(max_magnitude(&[1, -(1 << 70)]), 1 << 70);
        assert_eq!(max_magnitude(&[i128::MIN]), 1 << 127);
        assert_eq!(max_magnitude(&[]), 0);
    }

    #[test]
    fn operands_that_could_overflow_are_left_to_arrow() {
        let big = 10i128.pow(30);
        let lhs = decimals(&[Some(big), Some(1)], 38, 0);
        let rhs = decimals(&[Some(big), Some(2)], 38, 0);
        assert!(evaluate(Operator::Multiply, &lhs, &rhs).unwrap().is_none());
        // Small enough values of a wide type may still be multiplied.
        let small = decimals(&[Some(12), Some(-7)], 38, 0);
        assert!(
            evaluate(Operator::Multiply, &small, &small)
                .unwrap()
                .is_some()
        );
        // Rescaling to the larger scale counts too.
        let wide = decimals(&[Some(i128::MAX / 10)], 38, 0);
        let scaled = decimals(&[Some(1)], 38, 2);
        assert!(evaluate(Operator::Plus, &wide, &scaled).unwrap().is_none());
    }
}
