// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Work done once for the rows of a batch that share a string

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, GenericByteViewArray, UInt16Array};
use arrow::buffer::{NullBuffer, ScalarBuffer};
use arrow::compute::take;
use arrow::datatypes::{BinaryViewType, ByteViewType, DataType, StringViewType};

use crate::Result;

/// Fewer rows are not worth looking at.
const MIN_ROWS: usize = 64;
/// The rows after which a batch is given up if hardly any of them repeat another. Fewer of
/// these repeat than of all rows: of 8192 rows that hold 6144 views at random, one in four
/// repeats one before it, but of the first 1024 only one in twelve.
const SAMPLE_ROWS: usize = 1024;
/// The least of the sample that must repeat, as one in this many.
const SAMPLE_REPEATS: usize = 16;
/// No code: codes are less than the rows, which are at most this.
const FREE: u16 = u16::MAX;

/// The distinct views of an array, and which of them each row holds.
///
/// Views are compared and not the strings they point to, so equal strings count as one only
/// where they share their bytes, as those of an entry of a Parquet dictionary do, or are
/// inlined. What a function of one value returns for a row depends on its view alone, so it
/// can be evaluated on [`Self::values`] and spread to the rows with [`Self::spread`].
#[derive(Debug)]
pub struct RepeatedViews<T: ByteViewType> {
    values: GenericByteViewArray<T>,
    codes: Vec<u16>,
}

impl<T: ByteViewType> RepeatedViews<T> {
    /// `None` if so many of the views are distinct that telling them apart does not pay, that
    /// is more than three in four.
    pub fn try_new(array: &GenericByteViewArray<T>) -> Option<Self> {
        let rows = array.len();
        if !(MIN_ROWS..=usize::from(FREE)).contains(&rows) {
            return None;
        }
        let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0);
        let slots = (rows * 2).next_power_of_two();
        let shift = u64::BITS - slots.trailing_zeros();
        let mut table = vec![FREE; slots];
        let mut views: Vec<u128> = Vec::with_capacity(rows);
        let mut codes = Vec::with_capacity(rows);
        // The nulls are one value, whatever their views are.
        let mut null = None;
        for (row, view) in array.views().iter().enumerate() {
            if row == SAMPLE_ROWS && (row - views.len()) * SAMPLE_REPEATS < row {
                return None;
            }
            if nulls.is_some_and(|nulls| nulls.is_null(row)) {
                codes.push(*null.get_or_insert_with(|| {
                    views.push(0);
                    (views.len() - 1) as u16
                }));
                continue;
            }
            let mut slot = (hash(*view) >> shift) as usize;
            let code = loop {
                let code = table[slot];
                if code == FREE {
                    let code = views.len() as u16;
                    table[slot] = code;
                    views.push(*view);
                    break code;
                }
                // The view of the nulls is not in the table.
                if views[usize::from(code)] == *view {
                    break code;
                }
                slot = (slot + 1) & (slots - 1);
            };
            codes.push(code);
        }
        if too_many(views.len(), rows) {
            return None;
        }
        let nulls = null.map(|null| {
            NullBuffer::from_iter((0..views.len()).map(|code| code != usize::from(null)))
        });
        // SAFETY: the views are views of `array`, whose buffers these are, or that of an
        // empty string.
        let values = unsafe {
            GenericByteViewArray::new_unchecked(
                ScalarBuffer::from(views),
                Arc::clone(array.data_buffers()),
                nulls,
            )
        };
        Some(Self { values, codes })
    }

    /// The distinct values in the order of their first rows, and at most one null.
    pub fn values(&self) -> &GenericByteViewArray<T> {
        &self.values
    }

    /// For each row, the index of its value in [`Self::values`].
    pub fn codes(&self) -> &[u16] {
        &self.codes
    }

    /// The result of each row, from `results` for each of [`Self::values`].
    pub fn spread(self, results: &dyn Array) -> Result<ArrayRef> {
        Ok(take(results, &UInt16Array::from(self.codes), None)?)
    }
}

/// Evaluates `f` once for each distinct view of `array` rather than for each row, if `array`
/// holds views and enough of them repeat; `None` if not. `f` must return a value for each one
/// it is given that depends on nothing else.
pub fn evaluate_repeated(
    array: &ArrayRef,
    f: impl FnOnce(ArrayRef) -> Result<ArrayRef>,
) -> Result<Option<ArrayRef>> {
    fn evaluate<T: ByteViewType>(
        array: &GenericByteViewArray<T>,
        f: impl FnOnce(ArrayRef) -> Result<ArrayRef>,
    ) -> Result<Option<ArrayRef>> {
        let Some(repeated) = RepeatedViews::try_new(array) else {
            return Ok(None);
        };
        let results = f(Arc::new(repeated.values().clone()))?;
        repeated.spread(&results).map(Some)
    }
    match array.data_type() {
        DataType::Utf8View => evaluate::<StringViewType>(array.as_string_view(), f),
        DataType::BinaryView => evaluate::<BinaryViewType>(array.as_binary_view(), f),
        _ => Ok(None),
    }
}

fn too_many(distinct: usize, rows: usize) -> bool {
    distinct * 4 > rows * 3
}

/// The high bits of the result depend on all of `view`.
#[inline(always)]
fn hash(view: u128) -> u64 {
    let product = u128::from(view as u64 ^ 0x9e37_79b9_7f4a_7c15)
        * u128::from((view >> 64) as u64 ^ 0xa076_1d64_78bd_642f);
    (product as u64 ^ (product >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use arrow::array::{Int32Array, StringArray, StringViewArray};

    use super::*;

    /// The strings of `values` that `rows` choose, each view of a string to the same bytes.
    fn shared(values: &[Option<&str>], rows: impl Iterator<Item = usize>) -> ArrayRef {
        let values = StringViewArray::from(values.to_vec());
        let rows = UInt16Array::from_iter_values(rows.map(|row| row as u16));
        take(&values, &rows, None).unwrap()
    }

    fn never(_: ArrayRef) -> Result<ArrayRef> {
        unreachable!("not evaluated on distinct views")
    }

    fn lengths(array: &ArrayRef) -> Int32Array {
        array
            .as_string_view()
            .iter()
            .map(|value| value.map(|value| value.len() as i32))
            .collect()
    }

    #[test]
    fn each_distinct_view_is_evaluated_once() -> Result<()> {
        let values = [
            Some("a string that is too long to be inlined"),
            Some(""),
            None,
            Some("short"),
            Some("another string that is too long to be inlined"),
        ];
        let array = shared(&values, (0..8192).map(|row| (row * 7 + row / 3) % 5));
        let mut seen = 0;
        let results = evaluate_repeated(&array, |distinct| {
            seen = distinct.len();
            Ok(Arc::new(lengths(&distinct)))
        })?
        .expect("repeats");
        // The null is a value of its own and not an empty string.
        assert_eq!(seen, 5);
        assert_eq!(results.as_ref(), &lengths(&array) as &dyn Array);
        Ok(())
    }

    #[test]
    fn a_slice_is_told_apart_by_its_own_rows() -> Result<()> {
        let values = [Some("one"), None, Some("two")];
        let array = shared(&values, (0..300).map(|row| if row < 100 { 1 } else { 2 }));
        let array = array.slice(50, 200);
        let repeated = RepeatedViews::try_new(array.as_string_view()).expect("repeats");
        assert_eq!(
            repeated.values().iter().collect::<Vec<_>>(),
            [None, Some("two")]
        );
        let values = Arc::new(repeated.values().clone()) as ArrayRef;
        assert_eq!(repeated.spread(&values)?.as_ref(), array.as_ref());
        Ok(())
    }

    #[test]
    fn views_that_repeat_too_little_are_left_alone() -> Result<()> {
        let strings = (0..8192)
            .map(|row| format!("the string of row {row}"))
            .collect::<Vec<_>>();
        let values = strings.iter().map(|s| Some(s.as_str())).collect::<Vec<_>>();
        let distinct = shared(&values, 0..8192);
        assert!(evaluate_repeated(&distinct, never)?.is_none());
        // Repeats that only start after the sample are not found.
        let late = shared(&values, (0..8192).map(|row| row.min(1024)));
        assert!(evaluate_repeated(&late, never)?.is_none());
        // Of a few rows, or of no views, neither.
        assert!(
            evaluate_repeated(&shared(&values, (0..63).map(|_| 0)), never)?.is_none()
        );
        let plain = Arc::new(StringArray::from(vec!["a"; 100])) as ArrayRef;
        assert!(evaluate_repeated(&plain, never)?.is_none());
        // Repeats spread over the whole batch are found, though few are in the sample.
        let spread = shared(&values, (0..8192).map(|row| hash(row) as usize % 3000));
        let distinct = |rows| {
            let sample = spread.slice(0, rows);
            let views = sample.as_string_view().views().iter().copied();
            views.collect::<HashSet<_>>().len()
        };
        assert!(distinct(1024) > 1024 * 3 / 4, "{}", distinct(1024));
        assert!(RepeatedViews::try_new(spread.as_string_view()).is_some());
        // Half of them is enough.
        let half = shared(&values, (0..8192).map(|row| row / 2));
        assert_eq!(
            RepeatedViews::try_new(half.as_string_view())
                .expect("repeats")
                .values()
                .len(),
            4096
        );
        Ok(())
    }
}
