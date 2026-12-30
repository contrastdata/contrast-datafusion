// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sorts batches by several keys in the row format.

use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::compute::{SortColumn, lexsort_to_indices};
use arrow::datatypes::{DataType, Schema};
use arrow::row::{RowConverter, Rows, SortField};
use datafusion_common::Result;
use datafusion_physical_expr_common::sort_expr::LexOrdering;

use crate::sorts::row_code::bytes_at;

/// Whether [`sort_to_indices`] compares rows of `expr` in the row format.
///
/// A single key is compared as fast without. Nested and dictionary keys can take
/// far more memory as rows than in their array.
pub(super) fn sorts_by_rows(expr: &LexOrdering, schema: &Schema) -> Result<bool> {
    let data_types = expr
        .iter()
        .map(|sort_expr| sort_expr.expr.data_type(schema))
        .collect::<Result<Vec<_>>>()?;
    Ok(has_row_format(data_types.iter()))
}

fn has_row_format<'a>(data_types: impl ExactSizeIterator<Item = &'a DataType>) -> bool {
    data_types.len() > 1 && {
        let mut fields = data_types.map(|data_type| {
            let plain = !data_type.is_nested()
                && !matches!(
                    data_type,
                    DataType::Dictionary(_, _) | DataType::RunEndEncoded(_, _)
                );
            plain.then(|| SortField::new(data_type.clone()))
        });
        fields.all(|field| {
            field.is_some_and(|field| RowConverter::supports_fields(&[field]))
        })
    }
}

/// The indices that sort the rows of `columns`. Equal rows are in any order.
pub(super) fn sort_to_indices(columns: &[SortColumn]) -> Result<UInt32Array> {
    if !has_row_format(columns.iter().map(|column| column.values.data_type())) {
        return Ok(lexsort_to_indices(columns, None)?);
    }
    let fields = columns
        .iter()
        .map(|column| {
            let data_type = column.values.data_type().clone();
            SortField::new_with_options(data_type, column.options.unwrap_or_default())
        })
        .collect();
    let values = columns
        .iter()
        .map(|column| Arc::clone(&column.values))
        .collect::<Vec<_>>();
    let rows = RowConverter::new(fields)?.convert_columns(&values)?;

    let mut keys = (0..rows.num_rows() as u32)
        .map(|index| (0, index))
        .collect::<Vec<_>>();
    sort_keys(&mut keys, &rows);
    let indices = keys.into_iter().map(|(_, index)| index);
    Ok(UInt32Array::from_iter_values(indices))
}

/// Rows with the same key that are at most this many are sorted by their next 8 bytes, and
/// then by comparing them.
const FEW_ROWS: usize = 16;

/// Sorts the indices in `keys` by the `rows` that they stand for.
///
/// Rows are sorted by the 8 bytes that follow those that all rows share. The bytes
/// are next to the index of the row, so that no comparison reads a row. Rows for
/// which they are the same are sorted by the next 8 bytes that not all of them share,
/// and so on.
///
/// Rows that differ only in how many zeros they end with may be in any order. There
/// are none, as no row that a [`RowConverter`] makes is the start of another one.
fn sort_keys(keys: &mut [(u64, u32)], rows: &Rows) {
    // Ranges of rows that are the same up to a byte. Not recursive, as there may be
    // about as many levels as rows.
    let mut unsorted = vec![(0..keys.len(), 0)];
    while let Some((range, same)) = unsorted.pop() {
        let mut end = range.start;
        let keys = &mut keys[range];
        let row = |index: u32| rows.row(index as usize).data();
        let Some(shared) = shared_prefix(keys.iter().map(|(_, index)| row(*index)), same)
        else {
            continue;
        };
        for (key, index) in keys.iter_mut() {
            *key = bytes_at(row(*index), shared);
        }
        keys.sort_unstable_by_key(|(key, _)| *key);

        let same = shared + size_of::<u64>();
        for same_key in keys.chunk_by_mut(|(left, _), (right, _)| left == right) {
            let start = end;
            end += same_key.len();
            if same_key.len() > FEW_ROWS {
                unsorted.push((start..end, same));
            } else if same_key.len() > 1 {
                // Read each row once, rather than for each comparison.
                for (key, index) in same_key.iter_mut() {
                    *key = bytes_at(row(*index), same);
                }
                let same = same + size_of::<u64>();
                same_key.sort_unstable_by(|(left_key, left), (right_key, right)| {
                    left_key
                        .cmp(right_key)
                        .then_with(|| rest(row(*left), same).cmp(rest(row(*right), same)))
                });
            }
        }
    }
}

/// How many bytes at the start of all `rows` are the same, if the first `same` ones
/// are. `None` if there is nothing after these in which the rows differ.
fn shared_prefix<'a>(
    mut rows: impl Iterator<Item = &'a [u8]>,
    same: usize,
) -> Option<usize> {
    let first = rest(rows.next()?, same);
    let mut shared = first;
    let mut all_equal = true;
    for row in rows {
        let row = rest(row, same);
        all_equal &= row.len() == first.len();
        if !row.starts_with(shared) {
            let equal = shared.iter().zip(row).take_while(|(a, b)| a == b);
            shared = &shared[..equal.count()];
            all_equal = false;
        }
    }
    (!all_equal).then_some(same + shared.len())
}

/// What `row` has after its first `same` bytes.
fn rest(row: &[u8], same: usize) -> &[u8] {
    row.get(same..).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::{ArrayRef, Float64Array, Int64Array, StringViewArray};
    use arrow::compute::{LexicographicalComparator, SortOptions};

    #[test]
    fn sorts_like_the_columns_compare() -> Result<()> {
        let number = |row: i64, range: i64| {
            let value = row
                .wrapping_mul(2_654_435_761)
                .rotate_right(17)
                .rem_euclid(range);
            (value != 1).then_some(value)
        };
        for rows in [0, 1, 2, 5000] {
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter((0..rows).map(|r| number(r, 7)))),
                Arc::new(StringViewArray::from_iter((0..rows).map(|r| {
                    number(r + 1, 50)
                        .map(|v| "shared prefix ".repeat(v as usize % 3) + &v.to_string())
                }))),
                Arc::new(Float64Array::from_iter((0..rows).map(|r| {
                    number(r + 2, 9).map(|v| [f64::NAN, -0.0, 0.0, -1.5][v as usize % 4])
                }))),
            ];
            for order in [vec![0, 1], vec![1, 0, 2], vec![2, 1], vec![2, 0], vec![1]] {
                for options in 0..4 {
                    let columns = order
                        .iter()
                        .map(|column| SortColumn {
                            values: Arc::clone(&columns[*column]),
                            options: Some(SortOptions::new(
                                (options + column) % 2 == 1,
                                options >= 2,
                            )),
                        })
                        .collect::<Vec<_>>();
                    let indices = sort_to_indices(&columns)?;
                    let comparator = LexicographicalComparator::try_new(&columns)?;
                    assert!(indices.values().windows(2).all(|pair| {
                        comparator
                            .compare(pair[0] as usize, pair[1] as usize)
                            .is_le()
                    }));
                    let mut all = indices.values().to_vec();
                    all.sort_unstable();
                    assert!(all.into_iter().eq(0..rows as u32));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sorts_rows_with_long_common_starts() -> Result<()> {
        // Groups of all sizes that are the same for longer and longer, and many
        // rows that are equal.
        let strings = StringViewArray::from_iter((0..3000_usize).map(|row| {
            let shared = row * 7919 % 100;
            Some("ab".repeat(shared * shared / 50) + ["", "a", "\0", "b"][row % 4])
        }));
        let groups = Int64Array::from_iter((0..3000).map(|row| Some(row % 3 / 2)));
        let columns =
            [Arc::new(groups) as ArrayRef, Arc::new(strings)].map(|values| SortColumn {
                values,
                options: None,
            });
        let indices = sort_to_indices(&columns)?;
        let comparator = LexicographicalComparator::try_new(&columns)?;
        assert!(indices.values().windows(2).all(|pair| {
            comparator
                .compare(pair[0] as usize, pair[1] as usize)
                .is_le()
        }));
        let mut all = indices.values().to_vec();
        all.sort_unstable();
        assert!(all.into_iter().eq(0..3000));
        Ok(())
    }

    #[test]
    fn sorts_rows_longer_than_codes_tell() -> Result<()> {
        // More rows than are sorted by comparing them, in groups of all sizes that
        // first differ after 950 KB, with ends in zero bytes and equal rows.
        let long = "x".repeat(950_000);
        let ends = ["", "\0", "\0\0", "a", "a\0", "ab"];
        let strings = StringViewArray::from_iter((0..45_usize).map(|row| {
            let long = if row % 9 == 0 { "x" } else { &long };
            (row % 11 > 0).then(|| format!("{long}{}", ends[row * 7 % ends.len()]))
        }));
        let numbers =
            Int64Array::from_iter((0..45).map(|row| (row % 7 > 0).then_some(1)));
        for descending in [false, true] {
            let columns = [
                Arc::new(numbers.clone()) as ArrayRef,
                Arc::new(strings.clone()),
            ]
            .map(|values| SortColumn {
                values,
                options: Some(SortOptions::new(descending, !descending)),
            });
            let indices = sort_to_indices(&columns)?;
            let comparator = LexicographicalComparator::try_new(&columns)?;
            assert!(indices.values().windows(2).all(|pair| {
                comparator
                    .compare(pair[0] as usize, pair[1] as usize)
                    .is_le()
            }));
            let mut all = indices.values().to_vec();
            all.sort_unstable();
            assert!(all.into_iter().eq(0..45));
        }
        Ok(())
    }
}
