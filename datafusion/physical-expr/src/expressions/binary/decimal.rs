// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Decimal128 `+`, `-` and `*` without a per-value overflow check: on the low
//! halves of operands whose values fit in 64 bits, or on whole values when the
//! operands' largest magnitudes show no result can overflow; otherwise Arrow's
//! checked kernels run.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Decimal128Array};
use arrow::buffer::NullBuffer;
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

    /// The nulls of the result of an operation of the operand and `other`.
    fn union_nulls(&self, other: &Self) -> Option<NullBuffer> {
        match (self, other) {
            (Self::Array(l), Self::Array(r)) => NullBuffer::union(l.nulls(), r.nulls()),
            (Self::Array(array), Self::Scalar(_))
            | (Self::Scalar(_), Self::Array(array)) => array.nulls().cloned(),
            (Self::Scalar(_), Self::Scalar(_)) => None,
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
    let result = if let Some(values) = narrow_values(op, &l, &r, l_mul, r_mul) {
        Decimal128Array::new(values.into(), l.union_nulls(&r))
    } else if cannot_overflow(op, &l, &r, l_mul, r_mul) {
        wide_values(op, &l, &r, l_mul, r_mul)?
    } else {
        return Ok(None);
    };
    let result: ArrayRef = Arc::new(result.with_precision_and_scale(precision, scale)?);
    Ok(Some(ColumnarValue::Array(result)))
}

/// `l op r` on whole values, none of which overflows.
fn wide_values(
    op: Operator,
    l: &Operand,
    r: &Operand,
    l_mul: i128,
    r_mul: i128,
) -> Result<Decimal128Array> {
    Ok(match op {
        Operator::Multiply => apply_unchecked(l, r, |a, b| a.wrapping_mul(b))?,
        Operator::Plus if l_mul == 1 && r_mul == 1 => {
            apply_unchecked(l, r, |a, b| a.wrapping_add(b))?
        }
        Operator::Minus if l_mul == 1 && r_mul == 1 => {
            apply_unchecked(l, r, |a, b| a.wrapping_sub(b))?
        }
        Operator::Plus => apply_unchecked(l, r, |a, b| {
            a.wrapping_mul(l_mul).wrapping_add(b.wrapping_mul(r_mul))
        })?,
        _ => apply_unchecked(l, r, |a, b| {
            a.wrapping_mul(l_mul).wrapping_sub(b.wrapping_mul(r_mul))
        })?,
    })
}

/// The largest magnitude of a scalar operand's term of a narrow sum: with an
/// array operand's term, below `2^126`, the sum fits `i128`.
const MAX_NARROW_TERM: u128 = 1 << 125;

/// The values of `l op r` computed from the low halves of the operands, if every
/// value of an array operand fits in 64 bits and each factor does: no result can
/// then overflow.
fn narrow_values(
    op: Operator,
    l: &Operand,
    r: &Operand,
    l_mul: i128,
    r_mul: i128,
) -> Option<Vec<i128>> {
    if op == Operator::Multiply {
        return match (l, r) {
            (Operand::Array(l), Operand::Array(r)) => {
                narrow_binary(l.values(), r.values(), |l, r| {
                    i128::from(l) * i128::from(r)
                })
            }
            (Operand::Array(array), Operand::Scalar(scalar))
            | (Operand::Scalar(scalar), Operand::Array(array)) => {
                let scalar = i64::try_from(*scalar).ok()?;
                narrow_unary(array.values(), |value| {
                    i128::from(value) * i128::from(scalar)
                })
            }
            (Operand::Scalar(_), Operand::Scalar(_)) => None,
        };
    }
    let l_mul = i64::try_from(l_mul).ok()?;
    let r_mul = i64::try_from(if op == Operator::Minus { -r_mul } else { r_mul }).ok()?;
    let scalar_term = |scalar: i128, factor: i64| {
        scalar
            .checked_mul(factor.into())
            .filter(|term| term.unsigned_abs() <= MAX_NARROW_TERM)
    };
    match (l, r) {
        (Operand::Array(l), Operand::Array(r)) => {
            let (l, r) = (l.values(), r.values());
            // One operand is already at the result scale. Choose the signed
            // factors once so the inner loop has no scale tests.
            match (l_mul, r_mul) {
                (1, 1) => narrow_binary(l, r, |x, y| i128::from(x) + i128::from(y)),
                (1, -1) => narrow_binary(l, r, |x, y| i128::from(x) - i128::from(y)),
                (1, k) => narrow_binary(l, r, |x, y| {
                    i128::from(x) + i128::from(y) * i128::from(k)
                }),
                (k, 1) => narrow_binary(l, r, |x, y| {
                    i128::from(x) * i128::from(k) + i128::from(y)
                }),
                (k, -1) => narrow_binary(l, r, |x, y| {
                    i128::from(x) * i128::from(k) - i128::from(y)
                }),
                _ => None,
            }
        }
        (Operand::Array(l), Operand::Scalar(r)) => {
            add_scalar(l.values(), l_mul, scalar_term(*r, r_mul)?)
        }
        (Operand::Scalar(l), Operand::Array(r)) => {
            add_scalar(r.values(), r_mul, scalar_term(*l, l_mul)?)
        }
        (Operand::Scalar(_), Operand::Scalar(_)) => None,
    }
}

/// Add the already scaled scalar to each signed array term.
fn add_scalar(values: &[i128], factor: i64, scalar: i128) -> Option<Vec<i128>> {
    match factor {
        1 => narrow_unary(values, |x| scalar + i128::from(x)),
        -1 => narrow_unary(values, |x| scalar - i128::from(x)),
        _ => narrow_unary(values, |x| scalar + i128::from(x) * i128::from(factor)),
    }
}

/// Values checked and computed at a time, few enough to stay in the first-level
/// cache between the two passes.
const NARROW_CHUNK: usize = 1024;

/// Zero if `value` fits in 64 bits: its high half then only extends the sign of
/// its low half.
fn high_bits(value: i128) -> i64 {
    (value >> 64) as i64 ^ ((value as i64) >> 63)
}

/// `op` of the low halves of each pair of `l` and `r`, if every value fits in 64
/// bits.
fn narrow_binary(
    l: &[i128],
    r: &[i128],
    op: impl Fn(i64, i64) -> i128,
) -> Option<Vec<i128>> {
    if l.len() != r.len() {
        return None;
    }
    let mut values = Vec::with_capacity(l.len());
    for (l, r) in l.chunks(NARROW_CHUNK).zip(r.chunks(NARROW_CHUNK)) {
        let wide = l
            .iter()
            .zip(r)
            .fold(0, |wide, (&l, &r)| wide | high_bits(l) | high_bits(r));
        if wide != 0 {
            return None;
        }
        values.extend(l.iter().zip(r).map(|(&l, &r)| op(l as i64, r as i64)));
    }
    Some(values)
}

/// `op` of the low half of each of `values`, if every value fits in 64 bits.
fn narrow_unary(values: &[i128], op: impl Fn(i64) -> i128) -> Option<Vec<i128>> {
    let mut results = Vec::with_capacity(values.len());
    for values in values.chunks(NARROW_CHUNK) {
        let wide = values
            .iter()
            .fold(0, |wide, &value| wide | high_bits(value));
        if wide != 0 {
            return None;
        }
        results.extend(values.iter().map(|&value| op(value as i64)));
    }
    Some(results)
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
    fn test_decimal_at_the_edges_of_64_bits_matches_arrow_kernels() {
        let narrow = [i64::MAX.into(), i64::MIN.into(), -1, 0, 1];
        let wide = [i128::from(i64::MAX) + 1, i128::from(i64::MIN) - 1, 7];
        let array = |values: &[i128], scale| {
            let values: Vec<_> = values.iter().copied().map(Some).collect();
            decimals(&values, 38, scale)
        };
        let operands = [
            array(&narrow, 0),
            array(&narrow[..3], 0),
            array(&wide, 0),
            array(&narrow, 18),
            array(&narrow, 19),
            scalar(i64::MIN.into(), 38, 0),
            scalar(i128::from(i64::MAX) + 1, 38, 0),
            scalar(10i128.pow(37), 38, 18),
        ];
        for op in [Operator::Plus, Operator::Minus, Operator::Multiply] {
            for lhs in &operands {
                for rhs in &operands {
                    let (ColumnarValue::Array(l), ColumnarValue::Array(r)) = (lhs, rhs)
                    else {
                        continue;
                    };
                    if l.len() != r.len() {
                        continue;
                    }
                    let Some(ours) = try_evaluate(op, lhs, rhs).unwrap() else {
                        continue;
                    };
                    let ours = ours.into_array(1).unwrap();
                    let theirs = arrow_result(op, lhs, rhs);
                    assert_eq!(ours.as_ref(), theirs.as_ref(), "{op}");
                }
            }
            for (array, scalar) in [(0, 5), (0, 6), (2, 5), (3, 7), (4, 7)] {
                for (lhs, rhs) in [
                    (&operands[array], &operands[scalar]),
                    (&operands[scalar], &operands[array]),
                ] {
                    let Some(ours) = try_evaluate(op, lhs, rhs).unwrap() else {
                        continue;
                    };
                    let ours = ours.into_array(1).unwrap();
                    let theirs = arrow_result(op, lhs, rhs);
                    assert_eq!(ours.as_ref(), theirs.as_ref(), "{op}");
                }
            }
        }
    }

    #[test]
    fn test_narrow_values_needs_64_bit_operands_and_factors() {
        let narrow = Decimal128Array::from(vec![i64::MAX as i128, i64::MIN as i128]);
        let wide = Decimal128Array::from(vec![1, i64::MAX as i128 + 1]);
        let (narrow, wide) = (Operand::Array(&narrow), Operand::Array(&wide));
        let fits = Operand::Scalar(i64::MIN.into());
        let too_wide = Operand::Scalar(i128::from(i64::MAX) + 1);

        assert_eq!(
            narrow_values(Operator::Multiply, &narrow, &narrow, 1, 1),
            Some(vec![(i64::MAX as i128).pow(2), (i64::MIN as i128).pow(2)])
        );
        assert_eq!(
            narrow_values(Operator::Multiply, &fits, &narrow, 1, 1),
            Some(vec![
                i64::MIN as i128 * i64::MAX as i128,
                (i64::MIN as i128).pow(2)
            ])
        );
        assert_eq!(
            narrow_values(Operator::Multiply, &narrow, &wide, 1, 1),
            None
        );
        assert_eq!(
            narrow_values(Operator::Multiply, &narrow, &too_wide, 1, 1),
            None
        );

        let factor = 10i128.pow(18);
        assert_eq!(
            narrow_values(Operator::Minus, &narrow, &narrow, factor, 1),
            Some(vec![
                i64::MAX as i128 * factor - i64::MAX as i128,
                i64::MIN as i128 * factor - i64::MIN as i128
            ])
        );
        assert_eq!(
            narrow_values(Operator::Plus, &too_wide, &narrow, 1, 1),
            Some(vec![i64::MAX as i128 * 2 + 1, 0])
        );
        assert_eq!(narrow_values(Operator::Plus, &wide, &narrow, 1, 1), None);
        assert_eq!(
            narrow_values(Operator::Plus, &narrow, &narrow, factor * 10, 1),
            None
        );
        assert_eq!(
            narrow_values(
                Operator::Plus,
                &narrow,
                &Operand::Scalar(i128::MAX / 2),
                1,
                1
            ),
            None
        );
    }

    #[test]
    fn decimal_width_change_after_first_chunk() {
        let mut inputs = vec![Some(-7); NARROW_CHUNK + 2];
        inputs[NARROW_CHUNK] = None;
        inputs[NARROW_CHUNK + 1] = Some(i128::from(i64::MIN) - 1);
        let wide = decimals(&inputs, 26, 2);
        let narrow = decimals(&vec![Some(13); inputs.len()], 10, 4);
        let literal = scalar(5, 1, 0);
        for other in [&narrow, &literal] {
            for (lhs, rhs) in [(&wide, other), (other, &wide)] {
                for op in [Operator::Plus, Operator::Minus, Operator::Multiply] {
                    let ours = try_evaluate(op, lhs, rhs)
                        .unwrap()
                        .unwrap()
                        .into_array(1)
                        .unwrap();
                    assert_eq!(ours.as_ref(), arrow_result(op, lhs, rhs).as_ref());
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
