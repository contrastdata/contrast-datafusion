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

//! Decimal128 `+`, `-` and `*` without a per-value overflow check, used when the
//! operands' largest magnitudes show no result can overflow; otherwise Arrow's
//! checked kernels run.

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Decimal128Array};
use arrow::compute::{binary, unary};
use arrow::datatypes::{
    DECIMAL128_MAX_PRECISION, DECIMAL128_MAX_SCALE, DataType, Decimal128Type,
};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::{ColumnarValue, Operator};

/// A decimal operand: an array, or a non-null scalar.
enum Operand<'a> {
    Array(&'a Decimal128Array),
    Scalar(i128),
}

impl<'a> Operand<'a> {
    fn try_new(value: &'a ColumnarValue) -> Option<Self> {
        match value {
            ColumnarValue::Array(array) => {
                Some(Self::Array(array.as_primitive_opt::<Decimal128Type>()?))
            }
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
pub(super) fn try_evaluate(
    op: Operator,
    lhs: &ColumnarValue,
    rhs: &ColumnarValue,
) -> Result<Option<ColumnarValue>> {
    let (DataType::Decimal128(p1, s1), DataType::Decimal128(p2, s2)) =
        (lhs.data_type(), rhs.data_type())
    else {
        return Ok(None);
    };
    let (Some(l), Some(r)) = (Operand::try_new(lhs), Operand::try_new(rhs)) else {
        return Ok(None);
    };
    if matches!((&l, &r), (Operand::Scalar(_), Operand::Scalar(_))) {
        return Ok(None);
    }
    let Some((precision, scale, l_mul, r_mul)) = result_type(op, (p1, s1), (p2, s2))
    else {
        return Ok(None);
    };
    if !cannot_overflow(op, &l, &r, l_mul, r_mul) {
        return Ok(None);
    }
    let result = match op {
        Operator::Multiply => apply_unchecked(&l, &r, |a, b| a.wrapping_mul(b))?,
        Operator::Plus if l_mul == 1 && r_mul == 1 => {
            apply_unchecked(&l, &r, |a, b| a.wrapping_add(b))?
        }
        Operator::Minus if l_mul == 1 && r_mul == 1 => {
            apply_unchecked(&l, &r, |a, b| a.wrapping_sub(b))?
        }
        Operator::Plus => apply_unchecked(&l, &r, |a, b| {
            a.wrapping_mul(l_mul).wrapping_add(b.wrapping_mul(r_mul))
        })?,
        _ => apply_unchecked(&l, &r, |a, b| {
            a.wrapping_mul(l_mul).wrapping_sub(b.wrapping_mul(r_mul))
        })?,
    };
    let result: ArrayRef = Arc::new(result.with_precision_and_scale(precision, scale)?);
    Ok(Some(ColumnarValue::Array(result)))
}

/// The precision and scale of the result of `op` by the rules of Arrow's kernels,
/// and the factors that bring each operand to that scale.
fn result_type(
    op: Operator,
    (p1, s1): (u8, i8),
    (p2, s2): (u8, i8),
) -> Option<(u8, i8, i128, i128)> {
    match op {
        Operator::Plus | Operator::Minus => {
            let scale = s1.max(s2);
            let precision = (scale.saturating_add((p1 as i8 - s1).max(p2 as i8 - s2))
                as u8)
                .saturating_add(1)
                .min(DECIMAL128_MAX_PRECISION);
            let factor = |s: i8| 10i128.checked_pow(u32::try_from(scale - s).ok()?);
            Some((precision, scale, factor(s1)?, factor(s2)?))
        }
        Operator::Multiply => {
            let scale = s1.saturating_add(s2);
            if scale > DECIMAL128_MAX_SCALE {
                return None;
            }
            let precision = p1.saturating_add(p2 + 1).min(DECIMAL128_MAX_PRECISION);
            Some((precision, scale, 1, 1))
        }
        _ => None,
    }
}

/// Returns true if neither the result of `op` nor an operand scaled by its factor
/// can exceed `i128`.
fn cannot_overflow(
    op: Operator,
    l: &Operand,
    r: &Operand,
    l_mul: i128,
    r_mul: i128,
) -> bool {
    let scaled = |operand: &Operand, factor: i128| {
        operand.max_magnitude().checked_mul(factor as u128)
    };
    let bound = match op {
        Operator::Multiply => l.max_magnitude().checked_mul(r.max_magnitude()),
        _ => scaled(l, l_mul)
            .zip(scaled(r, r_mul))
            .and_then(|(l, r)| l.checked_add(r)),
    };
    bound.is_some_and(|bound| bound <= i128::MAX as u128)
}

fn apply_unchecked(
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

    fn arrow_result(op: Operator, lhs: &ColumnarValue, rhs: &ColumnarValue) -> ArrayRef {
        let kernel = match op {
            Operator::Plus => numeric::add,
            Operator::Minus => numeric::sub,
            _ => numeric::mul,
        };
        apply(lhs, rhs, kernel).unwrap().into_array(1).unwrap()
    }

    #[test]
    fn test_decimal_matches_arrow_kernels() {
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
                    let ours = try_evaluate(op, lhs, rhs).unwrap();
                    if matches!(
                        (lhs, rhs),
                        (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_))
                    ) {
                        assert!(ours.is_none());
                        continue;
                    }
                    let ours = ours.unwrap().into_array(1).unwrap();
                    let theirs = arrow_result(op, lhs, rhs);
                    assert_eq!(ours.data_type(), theirs.data_type(), "{op}");
                    assert_eq!(ours.as_ref(), theirs.as_ref(), "{op}");
                }
            }
        }
    }

    #[test]
    fn test_max_magnitude() {
        assert_eq!(max_magnitude(&[3, -7, 5]), 7);
        assert_eq!(max_magnitude(&[i64::MIN as i128, 1]), 1 << 63);
        assert_eq!(max_magnitude(&[1, -(1 << 70)]), 1 << 70);
        assert_eq!(max_magnitude(&[i128::MIN]), 1 << 127);
        assert_eq!(max_magnitude(&[]), 0);
    }

    #[test]
    fn test_decimal_overflow_falls_back() {
        let big = 10i128.pow(30);
        let lhs = decimals(&[Some(big), Some(1)], 38, 0);
        let rhs = decimals(&[Some(big), Some(2)], 38, 0);
        assert!(
            try_evaluate(Operator::Multiply, &lhs, &rhs)
                .unwrap()
                .is_none()
        );
        // Small enough values of a wide type may still be multiplied.
        let small = decimals(&[Some(12), Some(-7)], 38, 0);
        assert!(
            try_evaluate(Operator::Multiply, &small, &small)
                .unwrap()
                .is_some()
        );
        // Rescaling to the larger scale counts too.
        let wide = decimals(&[Some(i128::MAX / 10)], 38, 0);
        let scaled = decimals(&[Some(1)], 38, 2);
        assert!(
            try_evaluate(Operator::Plus, &wide, &scaled)
                .unwrap()
                .is_none()
        );
    }
}
