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

use arrow::array::{Array, ArrayRef};
use arrow::compute::concat;
use arrow::datatypes::{Schema, SchemaBuilder};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, internal_err};
use datafusion_physical_expr::window::WindowExpr;
use std::ops::Range;
use std::sync::Arc;

pub(crate) fn create_schema(
    input_schema: &Schema,
    window_expr: &[Arc<dyn WindowExpr>],
) -> Result<Schema> {
    let capacity = input_schema.fields().len() + window_expr.len();
    let mut builder = SchemaBuilder::with_capacity(capacity);
    builder.extend(input_schema.fields().iter().cloned());
    // append results to the schema
    for expr in window_expr {
        builder.push(expr.field()?);
    }
    Ok(builder
        .finish()
        .with_metadata(input_schema.metadata().clone()))
}

/// Evaluates `window_expr` on `partitions`, consecutive ranges of whole
/// partitions in `batch`, and returns one array per window expression that
/// covers `partitions` in order. An expression that evaluates several
/// partitions in one call ([`WindowExpr::evaluate_partitions`]) gets runs of at
/// most `max_run_rows` rows, or of one larger partition; any other is
/// evaluated one partition at a time with `evaluate_one`.
pub(crate) fn evaluate_complete_partitions(
    window_expr: &[Arc<dyn WindowExpr>],
    batch: &RecordBatch,
    partitions: &[Range<usize>],
    max_run_rows: usize,
    mut evaluate_one: impl FnMut(&Arc<dyn WindowExpr>, &RecordBatch) -> Result<ArrayRef>,
) -> Result<Vec<ArrayRef>> {
    let num_rows = partitions.last().map_or(0, |p| p.end)
        - partitions.first().map_or(0, |p| p.start);
    window_expr
        .iter()
        .map(|expr| {
            let mut arrays = Vec::new();
            for run in partition_runs(partitions, max_run_rows) {
                match expr.evaluate_partitions(batch, run)? {
                    Some(array) => arrays.push(array),
                    None => {
                        arrays.clear();
                        break;
                    }
                }
            }
            if arrays.is_empty() {
                arrays.try_reserve(partitions.len()).map_err(|e| {
                    datafusion_common::exec_datafusion_err!(
                        "failed to reserve {} window partitions: {e}",
                        partitions.len()
                    )
                })?;
                for range in partitions {
                    let partition = batch.slice(range.start, range.len());
                    arrays.push(evaluate_one(expr, &partition)?);
                }
            }
            let array = match arrays.as_slice() {
                [array] => Arc::clone(array),
                _ => concat(&arrays.iter().map(|a| a.as_ref()).collect::<Vec<_>>())?,
            };
            if array.len() != num_rows {
                return internal_err!(
                    "window expression {} returned {} rows for {num_rows} rows of \
                     complete partitions",
                    expr.name(),
                    array.len()
                );
            }
            Ok(array)
        })
        .collect()
}

/// Splits `partitions`, consecutive row ranges, into runs of at most
/// `max_rows` rows, or of one larger partition
fn partition_runs(
    partitions: &[Range<usize>],
    max_rows: usize,
) -> impl Iterator<Item = &[Range<usize>]> {
    let mut rest = partitions;
    std::iter::from_fn(move || {
        let first = rest.first()?;
        let len = 1 + rest[1..]
            .iter()
            .take_while(|p| p.end - first.start <= max_rows)
            .count();
        let (run, tail) = rest.split_at(len);
        rest = tail;
        Some(run)
    })
}

#[cfg(test)]
mod tests {
    use super::partition_runs;

    #[test]
    fn partition_runs_respect_the_row_limit() {
        let partitions = [0..2, 2..3, 3..10, 10..11, 11..12];
        let runs = partition_runs(&partitions, 3).collect::<Vec<_>>();
        assert_eq!(
            runs,
            vec![
                &[0..2, 2..3][..],
                std::slice::from_ref(&(3..10)),
                &[10..11, 11..12][..]
            ]
        );
        assert_eq!(partition_runs(&[], 3).count(), 0);
    }
}
