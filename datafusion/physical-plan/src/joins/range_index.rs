// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Finds the rows of a probe batch that can satisfy the comparisons in the filter
//! of a nested loop join, by binary search instead of testing every pair of rows.

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, UInt32Array};
use arrow::compute::{cast, take_record_batch};
use arrow::datatypes::*;
use arrow::record_batch::RecordBatch;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{JoinSide, Result};
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::{BinaryExpr, Column};
use datafusion_physical_expr::utils::split_conjunction;
use datafusion_physical_expr_common::physical_expr::is_volatile;

use super::logical_batch::LogicalBatch;
use super::utils::{ColumnIndex, JoinFilter};

/// The bounds that a join filter sets on two expressions over the right row, each by an
/// expression over the left row:
///
/// ```sql
/// upper.right <= upper.left AND lower.right >= lower.left AND ...
/// ```
///
/// Rows with equal keys are always candidates, so `<` is treated as `<=`: the filter is
/// still evaluated for every candidate. At least one of the bounds is present.
#[derive(Debug, Clone)]
pub(super) struct RangeBounds {
    upper: Option<Bound>,
    lower: Option<Bound>,
}

/// Two expressions of one type, over the columns of the left and of the right input.
#[derive(Debug, Clone)]
struct Bound {
    left: Arc<dyn PhysicalExpr>,
    right: Arc<dyn PhysicalExpr>,
}

impl RangeBounds {
    /// The first upper and the first lower bound among the conjuncts of `filter`.
    /// `None` if there is neither.
    pub(super) fn from_filter(filter: &JoinFilter) -> Option<Self> {
        // A volatile filter must be evaluated for every pair
        if is_volatile(filter.expression()) {
            return None;
        }
        let mut bounds = Self {
            upper: None,
            lower: None,
        };
        for conjunct in split_conjunction(filter.expression()) {
            let Some(comparison) = conjunct.downcast_ref::<BinaryExpr>() else {
                continue;
            };
            let left_is_below = match comparison.op() {
                Operator::Lt | Operator::LtEq => true,
                Operator::Gt | Operator::GtEq => false,
                _ => continue,
            };
            let sides = (
                over_one_side(comparison.left(), filter.column_indices()),
                over_one_side(comparison.right(), filter.column_indices()),
            );
            let (bound, right_is_below) = match sides {
                (Some((JoinSide::Right, right)), Some((JoinSide::Left, left))) => {
                    (Bound { left, right }, left_is_below)
                }
                (Some((JoinSide::Left, left)), Some((JoinSide::Right, right))) => {
                    (Bound { left, right }, !left_is_below)
                }
                _ => continue,
            };
            let slot = if right_is_below {
                &mut bounds.upper
            } else {
                &mut bounds.lower
            };
            slot.get_or_insert(bound);
        }
        (bounds.upper.is_some() || bounds.lower.is_some()).then_some(bounds)
    }
}

/// The input whose columns `expr` uses, if it is only one, and `expr` over that input.
fn over_one_side(
    expr: &Arc<dyn PhysicalExpr>,
    columns: &[ColumnIndex],
) -> Option<(JoinSide, Arc<dyn PhysicalExpr>)> {
    let mut side = None;
    let mut mixed = false;
    let expr = Arc::clone(expr)
        .transform_up(|expr| {
            let Some(column) = expr.downcast_ref::<Column>() else {
                return Ok(Transformed::no(expr));
            };
            let Some(source) = columns.get(column.index()) else {
                mixed = true;
                return Ok(Transformed::new(expr, false, TreeNodeRecursion::Stop));
            };
            mixed |= side.is_some_and(|side| side != source.side);
            side = Some(source.side);
            let column = Column::new(column.name(), source.index);
            Ok(Transformed::yes(Arc::new(column) as Arc<dyn PhysicalExpr>))
        })
        .ok()?
        .data;
    match side {
        Some(side @ (JoinSide::Left | JoinSide::Right)) if !mixed => Some((side, expr)),
        _ => None,
    }
}

/// The keys of the bounds for each row of the left input.
pub(super) struct LeftKeys {
    upper: Option<BoundKeys>,
    lower: Option<BoundKeys>,
}

struct BoundKeys {
    data_type: DataType,
    keys: Vec<i128>,
}

impl LeftKeys {
    /// Memory for the keys of `bounds` over `left`.
    pub(super) fn size(bounds: &RangeBounds, left: &LogicalBatch) -> usize {
        let count = bounds.upper.iter().chain(&bounds.lower).count();
        count * left.num_rows() * size_of::<i128>()
    }

    /// `None` if no bound has a type with keys.
    pub(super) fn try_new(bounds: &RangeBounds, left: &LogicalBatch) -> Option<Self> {
        let keys = |bound: &Option<Bound>, null_key| {
            let bound = bound.as_ref()?;
            let mut data_type = None;
            let mut keys = Vec::with_capacity(left.num_rows());
            for segment in left.segments() {
                let values = evaluate(&bound.left, segment)?;
                extend_keys(&mut keys, &values, null_key)?;
                data_type = Some(values.data_type().clone());
            }
            Some(BoundKeys {
                data_type: data_type?,
                keys,
            })
        };
        // A NULL admits no right row: none is below the least key or above the greatest
        let upper = keys(&bounds.upper, i128::MIN);
        let lower = keys(&bounds.lower, i128::MAX);
        (upper.is_some() || lower.is_some()).then_some(Self { upper, lower })
    }
}

/// The rows of a right batch in the order of the keys of one bound.
pub(super) struct RangeIndex {
    /// The keys of the upper bound, ascending. Empty without that bound.
    upper: Vec<i128>,
    /// The greatest key of the lower bound up to each row, thus also ascending. Every row
    /// before the first that reaches a left key is below it. Empty without that bound.
    lower: Vec<i128>,
    num_rows: usize,
    /// Accounts for the keys and for the ordered copy of the batch
    _reservation: MemoryReservation,
}

impl RangeIndex {
    /// Returns `batch` in the order of the index, and the index. `None` if `batch` has no
    /// keys to compare with those of the left input, or if `reservation` does not grant the
    /// memory for them and for the ordered copy.
    pub(super) fn try_new(
        bounds: &RangeBounds,
        left: &LeftKeys,
        batch: &RecordBatch,
        reservation: MemoryReservation,
    ) -> Result<Option<(RecordBatch, Self)>> {
        let keys = |bound: &Option<Bound>, left: &Option<BoundKeys>, null_key| {
            let (bound, left) = (bound.as_ref()?, left.as_ref()?);
            let values = evaluate(&bound.right, batch)?;
            if values.data_type() != &left.data_type {
                return None;
            }
            let mut keys = Vec::with_capacity(values.len());
            extend_keys(&mut keys, &values, null_key)?;
            Some(keys)
        };
        // No left key reaches the key of a NULL
        let mut upper = keys(&bounds.upper, &left.upper, i128::MAX);
        let mut lower = keys(&bounds.lower, &left.lower, i128::MIN);
        let Some(sort_keys) = upper.as_ref().or(lower.as_ref()) else {
            return Ok(None);
        };
        let num_rows = batch.num_rows();
        let is_sorted = sort_keys.is_sorted();
        let mut size = upper
            .iter()
            .chain(&lower)
            .map(|keys| size_of_val(&keys[..]))
            .sum::<usize>();
        if !is_sorted {
            for column in batch.columns() {
                size += column.to_data().get_slice_memory_size()?;
            }
        }
        if reservation.try_grow(size).is_err() {
            return Ok(None);
        }
        let batch = if is_sorted {
            batch.clone()
        } else {
            let mut order = (0..num_rows as u32).collect::<Vec<_>>();
            order.sort_by_key(|row| sort_keys[*row as usize]);
            for keys in upper.iter_mut().chain(&mut lower) {
                *keys = order.iter().map(|row| keys[*row as usize]).collect();
            }
            take_record_batch(batch, &UInt32Array::from(order))?
        };
        if let Some(lower) = &mut lower {
            let mut greatest = i128::MIN;
            for key in lower {
                greatest = greatest.max(*key);
                *key = greatest;
            }
        }
        let index = Self {
            upper: upper.unwrap_or_default(),
            lower: lower.unwrap_or_default(),
            num_rows,
            _reservation: reservation,
        };
        Ok(Some((batch, index)))
    }

    /// The rows of the right batch that can match row `left_row` of the left input.
    pub(super) fn candidates(&self, left: &LeftKeys, left_row: usize) -> Range<usize> {
        let end = match &left.upper {
            Some(left) if !self.upper.is_empty() => {
                let left_key = left.keys[left_row];
                self.upper.partition_point(|key| *key <= left_key)
            }
            _ => self.num_rows,
        };
        let start = match &left.lower {
            Some(left) if !self.lower.is_empty() => {
                let left_key = left.keys[left_row];
                self.lower.partition_point(|key| *key < left_key)
            }
            _ => 0,
        };
        start.min(end)..end
    }
}

/// `None` if `expr` fails. The filter then reports the error, if it evaluates `expr` for
/// the row that causes it.
fn evaluate(expr: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> Option<ArrayRef> {
    expr.evaluate(batch)
        .and_then(|values| values.into_array(batch.num_rows()))
        .ok()
}

/// Appends an integer for each value of `array`, and `null_key` for NULL. A value has no
/// greater key than the values after it. Values that are equal in some order of floats have
/// one key, and so have strings that start with the same [`STRING_KEY_BYTES`].
///
/// `None` for types other than numbers, dates, times, strings and binaries, and for floats
/// with a NaN, whose place depends on the filter.
fn extend_keys(keys: &mut Vec<i128>, array: &ArrayRef, null_key: i128) -> Option<()> {
    macro_rules! extend {
        ($($data_type:pat => $primitive:ty,)*) => {
            match array.data_type() {
                $($data_type => {
                    let array = array.as_primitive::<$primitive>();
                    let key = |value| i128::from(value);
                    keys.extend(array.iter().map(|value| value.map_or(null_key, key)));
                    Some(())
                })*
                _ => None,
            }
        };
    }
    macro_rules! extend_strings {
        ($array:expr) => {{
            let key = |value| string_key(AsRef::<[u8]>::as_ref(value));
            keys.extend($array.iter().map(|value| value.map_or(null_key, key)));
            return Some(());
        }};
    }
    match array.data_type() {
        DataType::Utf8 => extend_strings!(array.as_string::<i32>()),
        DataType::LargeUtf8 => extend_strings!(array.as_string::<i64>()),
        DataType::Utf8View => extend_strings!(array.as_string_view()),
        DataType::Binary => extend_strings!(array.as_binary::<i32>()),
        DataType::LargeBinary => extend_strings!(array.as_binary::<i64>()),
        DataType::BinaryView => extend_strings!(array.as_binary_view()),
        _ => {}
    }
    if array.data_type().is_floating() {
        let array = cast(array, &DataType::Float64).ok()?;
        let array = array.as_primitive::<Float64Type>();
        if array.iter().flatten().any(f64::is_nan) {
            return None;
        }
        let key = |value: f64| {
            // Adding zero turns -0.0 into 0.0. The bits of a negative number other than
            // the sign grow with its distance from zero.
            let bits = (value + 0.0).to_bits() as i64;
            i128::from(if bits < 0 { i64::MIN - bits } else { bits })
        };
        keys.extend(array.iter().map(|value| value.map_or(null_key, key)));
        return Some(());
    }
    extend! {
        DataType::Int8 => Int8Type,
        DataType::Int16 => Int16Type,
        DataType::Int32 => Int32Type,
        DataType::Int64 => Int64Type,
        DataType::UInt8 => UInt8Type,
        DataType::UInt16 => UInt16Type,
        DataType::UInt32 => UInt32Type,
        DataType::UInt64 => UInt64Type,
        DataType::Decimal32(_, _) => Decimal32Type,
        DataType::Decimal64(_, _) => Decimal64Type,
        DataType::Decimal128(_, _) => Decimal128Type,
        DataType::Date32 => Date32Type,
        DataType::Date64 => Date64Type,
        DataType::Time32(TimeUnit::Second) => Time32SecondType,
        DataType::Time32(TimeUnit::Millisecond) => Time32MillisecondType,
        DataType::Time64(TimeUnit::Microsecond) => Time64MicrosecondType,
        DataType::Time64(TimeUnit::Nanosecond) => Time64NanosecondType,
        DataType::Timestamp(TimeUnit::Second, _) => TimestampSecondType,
        DataType::Timestamp(TimeUnit::Millisecond, _) => TimestampMillisecondType,
        DataType::Timestamp(TimeUnit::Microsecond, _) => TimestampMicrosecondType,
        DataType::Timestamp(TimeUnit::Nanosecond, _) => TimestampNanosecondType,
        DataType::Duration(TimeUnit::Second) => DurationSecondType,
        DataType::Duration(TimeUnit::Millisecond) => DurationMillisecondType,
        DataType::Duration(TimeUnit::Microsecond) => DurationMicrosecondType,
        DataType::Duration(TimeUnit::Nanosecond) => DurationNanosecondType,
    }
}

/// How many bytes of a string are part of its key, which leaves the sign bit unset and the
/// keys of NULLs apart.
const STRING_KEY_BYTES: usize = 15;

/// The first bytes of `value` as a number, with zeros after the end of a shorter value.
fn string_key(value: &[u8]) -> i128 {
    let mut bytes = [0; 16];
    let length = value.len().min(STRING_KEY_BYTES);
    bytes[1..=length].copy_from_slice(&value[..length]);
    i128::from_be_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, Int32Array, StringArray, StringViewArray};
    use arrow::datatypes::{Field, Schema};
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    fn keys(array: ArrayRef) -> Option<Vec<i128>> {
        let mut keys = vec![];
        extend_keys(&mut keys, &array, i128::MAX).map(|()| keys)
    }

    #[test]
    fn keys_have_the_order_of_the_values() {
        let floats = [
            f64::NEG_INFINITY,
            -2.5,
            -1e-300,
            0.0,
            1e-300,
            2.5,
            f64::INFINITY,
        ];
        let ordered = keys(Arc::new(Float64Array::from(floats.to_vec()))).unwrap();
        assert!(ordered.is_sorted_by(|a, b| a < b));
        let zeros = keys(Arc::new(Float64Array::from(vec![0.0, -0.0]))).unwrap();
        assert_eq!(zeros[0], zeros[1]);
        assert_eq!(
            keys(Arc::new(Float64Array::from(vec![1.0, f64::NAN]))),
            None
        );
        let long = "a string of more than 15 bytes";
        let strings = [
            "",
            "a",
            "a ",
            long,
            "b",
            "\u{10ffff}\u{10ffff}\u{10ffff}\u{10ffff}",
        ];
        let ordered = keys(Arc::new(StringArray::from(strings.to_vec()))).unwrap();
        assert!(ordered.is_sorted_by(|a, b| a < b));
        assert!(ordered.iter().all(|key| (0..i128::MAX).contains(key)));
        let alike = StringViewArray::from(vec![long, &long[..STRING_KEY_BYTES]]);
        let alike = keys(Arc::new(alike)).unwrap();
        assert_eq!(alike[0], alike[1]);
        let integers = Int32Array::from(vec![Some(i32::MIN), Some(3), None]);
        assert_eq!(
            keys(Arc::new(integers)).unwrap(),
            [i128::from(i32::MIN), 3, i128::MAX]
        );
    }

    #[test]
    fn candidates_of_a_point_are_the_intervals_around_it() -> Result<()> {
        // right.lo <= left.x AND right.hi > left.x
        let schema = |names: &[&str]| {
            let field = |name: &&str| Field::new(*name, DataType::Int32, true);
            Arc::new(Schema::new(names.iter().map(field).collect::<Vec<_>>()))
        };
        let column = |name: &str, index| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(name, index))
        };
        let compare = |left, op, right| {
            Arc::new(BinaryExpr::new(left, op, right)) as Arc<dyn PhysicalExpr>
        };
        let expression = compare(
            compare(column("lo", 1), Operator::LtEq, column("x", 0)),
            Operator::And,
            compare(column("x", 0), Operator::Lt, column("hi", 2)),
        );
        let source = |side, index| ColumnIndex { index, side };
        let filter = JoinFilter::new(
            expression,
            vec![
                source(JoinSide::Left, 0),
                source(JoinSide::Right, 0),
                source(JoinSide::Right, 1),
            ],
            schema(&["x", "lo", "hi"]),
        );
        let bounds = RangeBounds::from_filter(&filter).unwrap();
        let points = Int32Array::from(vec![Some(5), Some(12), None, Some(100)]);
        let left = RecordBatch::try_new(schema(&["x"]), vec![Arc::new(points)])?;
        let left_keys = LeftKeys::try_new(&bounds, &left.into()).unwrap();
        let lo = Int32Array::from(vec![Some(10), Some(0), None, Some(20), Some(4)]);
        let hi = Int32Array::from(vec![Some(15), Some(3), Some(9), None, Some(7)]);
        let right = RecordBatch::try_new(
            schema(&["lo", "hi"]),
            vec![Arc::new(lo), Arc::new(hi)],
        )?;
        // Two keys of 16 bytes for each of the five rows, and more for the ordered copy
        let small: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(5 * 32));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let index = |pool: &Arc<dyn MemoryPool>| {
            let reservation = MemoryConsumer::new("test").register(pool);
            RangeIndex::try_new(&bounds, &left_keys, &right, reservation)
        };
        assert!(index(&small)?.is_none());
        assert_eq!(small.reserved(), 0);
        let (right, index) = index(&pool)?.unwrap();
        assert!(pool.reserved() > 5 * 32);
        let expected = Int32Array::from(vec![Some(0), Some(4), Some(10), Some(20), None]);
        assert_eq!(right.column(0).as_primitive::<Int32Type>(), &expected);
        let candidates = |row| index.candidates(&left_keys, row);
        assert_eq!(candidates(0), 1..2);
        assert_eq!(candidates(1), 2..3);
        assert!(candidates(2).is_empty());
        assert!(candidates(3).is_empty());
        drop(index);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }
}
