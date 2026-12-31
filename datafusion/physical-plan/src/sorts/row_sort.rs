// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sorts batches by packed keys, or by several keys in the row format.

use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::compute::{SortColumn, lexsort_to_indices};
use arrow::datatypes::{DataType, Schema};
use arrow::row::{RowConverter, Rows, SortField};
use datafusion_common::Result;
use datafusion_physical_expr_common::sort_expr::LexOrdering;

use crate::sorts::packed_sort::{PackedKeys, can_pack};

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
    if columns
        .iter()
        .all(|column| can_pack(column.values.data_type()))
        && let Some(keys) = PackedKeys::try_new(&[columns.to_vec()])?
    {
        let order = keys.into_sorter().finish();
        let rows = order.rows(0..order.len());
        return Ok(rows.into_iter().map(|(_, row)| row as u32).collect());
    }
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

    // Most comparisons end within a few bytes after those that all rows share.
    // Those bytes are next to the index of the row, so that such a comparison
    // reads no row.
    let shared = shared_prefix(&rows);
    let mut keys = rows
        .iter()
        .enumerate()
        .map(|(index, row)| (key_after(row.as_ref(), shared), index as u32))
        .collect::<Vec<_>>();
    keys.sort_unstable_by(|(left_key, left), (right_key, right)| {
        left_key
            .cmp(right_key)
            .then_with(|| rows.row(*left as usize).cmp(&rows.row(*right as usize)))
    });
    let indices = keys.into_iter().map(|(_, index)| index);
    Ok(UInt32Array::from_iter_values(indices))
}

/// How many bytes at the start of all `rows` are the same.
fn shared_prefix(rows: &Rows) -> usize {
    let mut rows = rows.iter();
    let Some(first) = rows.next() else {
        return 0;
    };
    let mut shared = first.as_ref();
    for row in rows {
        let row = row.as_ref();
        if !row.starts_with(shared) {
            let same = shared.iter().zip(row).take_while(|(a, b)| a == b);
            shared = &shared[..same.count()];
        }
    }
    shared.len()
}

/// The first 8 bytes of `row` after `start`, which order like the bytes do. A
/// shorter row is filled with zeros, so it can only tie with a longer one.
fn key_after(row: &[u8], start: usize) -> u64 {
    let row = &row[start..];
    let mut key = [0; 8];
    let len = row.len().min(8);
    key[..len].copy_from_slice(&row[..len]);
    u64::from_be_bytes(key)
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
}
