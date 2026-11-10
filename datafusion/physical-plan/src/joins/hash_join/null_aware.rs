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

//! Output of null-aware anti and mark joins, which evaluate `x NOT IN (subquery)`
//! and `x IN (subquery)`: a NULL in `x` or in the subquery makes them unknown.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use arrow::array::{Array, ArrayRef, BooleanArray, UInt32Array, UInt64Array};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::filter_record_batch;
use arrow::record_batch::RecordBatch;
use datafusion_common::{JoinSide, JoinType, Result};

use crate::joins::hash_join::exec::JoinLeftData;
use crate::joins::utils::ColumnIndex;

/// Returns true if a null-aware anti join outputs no rows because its subquery
/// holds a NULL: the probe side of a LeftAnti join, as seen by any partition so
/// far, or the build side of a RightAnti join.
pub(super) fn anti_join_is_empty(join_type: JoinType, left_data: &JoinLeftData) -> bool {
    match join_type {
        JoinType::LeftAnti => left_data.probe_side_has_null.load(Ordering::Relaxed),
        JoinType::RightAnti => build_has_null(left_data),
        _ => false,
    }
}

/// Marks every row of a null-aware RightMark join's output for a build side
/// without keys to match unknown if the subquery, the build side, holds a NULL.
pub(super) fn adjust_empty_build_batch(
    batch: RecordBatch,
    join_type: JoinType,
    column_indices: &[ColumnIndex],
    left_data: &JoinLeftData,
) -> Result<RecordBatch> {
    if join_type == JoinType::RightMark && build_has_null(left_data) {
        mark_unknown(batch, column_indices, |_| true)
    } else {
        Ok(batch)
    }
}

/// Applies `NOT IN` and `IN` semantics to a null-aware RightAnti or RightMark
/// join's output for one probe batch, whose subquery is the build side and has
/// keys to match. Kept out of line, as the probe loop of every other join runs
/// beside its call.
#[inline(never)]
pub(super) fn adjust_probe_batch(
    batch: RecordBatch,
    join_type: JoinType,
    column_indices: &[ColumnIndex],
    left_data: &JoinLeftData,
    probe_keys: &ArrayRef,
    left_indices: &UInt64Array,
    right_indices: &UInt32Array,
) -> Result<RecordBatch> {
    match join_type {
        JoinType::RightAnti => filter_null_probe_keys(batch, probe_keys, right_indices),
        JoinType::RightMark => {
            let subquery_has_null = build_has_null(left_data);
            mark_unknown(batch, column_indices, |row| {
                subquery_has_null || probe_keys.is_null(left_indices.value(row) as usize)
            })
        }
        _ => Ok(batch),
    }
}

/// Applies `IN` semantics to the unmatched build rows of a null-aware LeftMark
/// join, whose subquery is the probe side; every partition has seen its share.
pub(super) fn adjust_unmatched_build_batch(
    batch: RecordBatch,
    join_type: JoinType,
    column_indices: &[ColumnIndex],
    left_data: &JoinLeftData,
    left_indices: &UInt64Array,
) -> Result<RecordBatch> {
    if join_type != JoinType::LeftMark {
        return Ok(batch);
    }
    let probe_has_null = left_data.probe_side_has_null.load(Ordering::Relaxed);
    let probe_non_empty = left_data.probe_side_non_empty.load(Ordering::Relaxed);
    let build_keys = &left_data.values()[0];
    mark_unknown(batch, column_indices, |row| {
        probe_has_null
            || (probe_non_empty && build_keys.is_null(left_indices.value(row) as usize))
    })
}

/// Returns true if the build side's join key holds a NULL.
fn build_has_null(left_data: &JoinLeftData) -> bool {
    left_data.values()[0].null_count() > 0
}

/// The rows of a null-aware RightAnti join's output whose probe key is not NULL:
/// `NULL NOT IN (subquery)` is unknown once the subquery has a key.
fn filter_null_probe_keys(
    batch: RecordBatch,
    probe_keys: &ArrayRef,
    right_indices: &UInt32Array,
) -> Result<RecordBatch> {
    if probe_keys.null_count() == 0 {
        return Ok(batch);
    }
    let known = (0..right_indices.len())
        .map(|row| !probe_keys.is_null(right_indices.value(row) as usize))
        .collect::<BooleanArray>();
    Ok(filter_record_batch(&batch, &known)?)
}

/// Marks unknown, rather than false, the rows of a null-aware mark join that
/// `unknown` selects: `x IN (subquery)` is NULL for a row without a match when
/// the subquery holds a NULL, or when `x` is NULL and the subquery holds any
/// row.
fn mark_unknown(
    batch: RecordBatch,
    column_indices: &[ColumnIndex],
    unknown: impl Fn(usize) -> bool,
) -> Result<RecordBatch> {
    let Some(position) = column_indices
        .iter()
        .position(|column| column.side == JoinSide::None)
    else {
        return Ok(batch);
    };
    let mark = datafusion_common::cast::as_boolean_array(batch.column(position))?;
    let known: BooleanBuffer = (0..mark.len())
        .map(|row| mark.value(row) || !unknown(row))
        .collect();
    if known.count_set_bits() == known.len() {
        return Ok(batch);
    }
    let mark = BooleanArray::new(mark.values().clone(), Some(NullBuffer::new(known)));
    let mut columns = batch.columns().to_vec();
    columns[position] = Arc::new(mark);
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}
