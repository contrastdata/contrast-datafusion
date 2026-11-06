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

//! Dynamic filters evaluated while decoding, where they pay.
//!
//! A dynamic filter that a join learns from its build side rejects most probe
//! rows when the build side holds few of the probe side's keys, and almost none
//! when it holds most of them, as a join on a foreign key does. Evaluating it
//! while decoding costs a second decoding of its columns and a check of every
//! row, which pays only in the first case. Each filter counts the rows it
//! checks and keeps across the files of a scan, and once a filter has kept most
//! of enough rows it stops checking, in the files being decoded and those opened
//! after: the operator that made it still applies it. The others are evaluated most selective first, so that
//! each checks only the rows the ones before it kept: a filter that probes a
//! large hash table for every row costs far less behind one that keeps a few
//! of them.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow::datatypes::{DataType, FieldRef, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::cast::as_boolean_array;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::expressions::{DynamicFilterPhysicalExpr, Literal};
use datafusion_physical_expr::utils::{conjunction, split_conjunction};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;

/// Rows a filter checks before its selectivity decides whether it is evaluated
/// while decoding.
const SAMPLE_ROWS: u64 = 1 << 16;
/// A filter that keeps more than this share of the rows it checks, or takes
/// longer than this to check one, costs more while decoding than it saves.
const MAX_KEPT: f64 = 0.2;
const MAX_NANOS_PER_ROW: f64 = 10.0;

/// The rows each dynamic filter of one scan checked and kept, shared by all of
/// the scan's files.
#[derive(Debug, Default)]
pub struct DynamicFilterSelectivity {
    counts: Mutex<HashMap<u64, Arc<Counts>>>,
}

#[derive(Debug, Default)]
struct Counts {
    checked: AtomicU64,
    kept: AtomicU64,
    nanos: AtomicU64,
}

impl Counts {
    /// The share of the rows checked so far that were kept, once there are some.
    fn kept_share(&self) -> Option<f64> {
        let checked = self.checked.load(Ordering::Relaxed);
        (checked > 0).then(|| self.kept.load(Ordering::Relaxed) as f64 / checked as f64)
    }

    /// Whether the filter has yet to prove too unselective or too costly.
    fn selective(&self) -> bool {
        let checked = self.checked.load(Ordering::Relaxed);
        checked < SAMPLE_ROWS
            || (self.kept_share().is_none_or(|share| share <= MAX_KEPT)
                && self.nanos.load(Ordering::Relaxed) as f64
                    <= MAX_NANOS_PER_ROW * checked as f64)
    }
}

impl DynamicFilterSelectivity {
    /// The conjuncts of `predicate` to evaluate while decoding the next file:
    /// its dynamic filters that have something to check and have not proved
    /// unselective, most selective first, each counting the rows it checks.
    /// A filter not yet measured goes last.
    pub fn row_filter(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
    ) -> Option<Arc<dyn PhysicalExpr>> {
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        let mut filters: Vec<(f64, Arc<dyn PhysicalExpr>)> = split_conjunction(predicate)
            .into_iter()
            .filter(|conjunct| pending_or_checking(conjunct))
            .filter_map(|conjunct| {
                let id = conjunct.expression_id()?;
                let counts = Arc::clone(counts.entry(id).or_default());
                let share = counts.kept_share().unwrap_or(1.0);
                counts.selective().then(|| {
                    let counted = Arc::new(Counted {
                        filter: Arc::clone(conjunct),
                        counts,
                    }) as Arc<dyn PhysicalExpr>;
                    (share, counted)
                })
            })
            .collect();
        filters.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        (!filters.is_empty())
            .then(|| conjunction(filters.into_iter().map(|(_, filter)| filter)))
    }
}

/// Whether `conjunct` is a dynamic filter that checks something now: one that
/// is still `true` would only cost the decoding of its columns.
fn pending_or_checking(conjunct: &Arc<dyn PhysicalExpr>) -> bool {
    conjunct
        .downcast_ref::<DynamicFilterPhysicalExpr>()
        .and_then(|filter| filter.current().ok())
        .is_some_and(|current| {
            !current.downcast_ref::<Literal>().is_some_and(|literal| {
                literal.value() == &ScalarValue::Boolean(Some(true))
            })
        })
}

/// A filter that counts the rows it checks and keeps.
#[derive(Debug)]
struct Counted {
    filter: Arc<dyn PhysicalExpr>,
    counts: Arc<Counts>,
}

impl PartialEq for Counted {
    fn eq(&self, other: &Self) -> bool {
        self.filter.eq(&other.filter)
    }
}

impl Eq for Counted {}

impl Hash for Counted {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.filter.hash(state);
    }
}

impl fmt::Display for Counted {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.filter)
    }
}

impl PhysicalExpr for Counted {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.filter.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.filter.nullable(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        // A filter that proved unselective keeps every row without checking it.
        if !self.counts.selective() {
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))));
        }
        let start = datafusion_common::instant::Instant::now();
        let result = self.filter.evaluate(batch)?;
        self.counts
            .nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let kept = match &result {
            ColumnarValue::Array(array) => {
                let array = as_boolean_array(array)?;
                array.true_count() as u64
            }
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))) => {
                batch.num_rows() as u64
            }
            ColumnarValue::Scalar(_) => 0,
        };
        self.counts
            .checked
            .fetch_add(batch.num_rows() as u64, Ordering::Relaxed);
        self.counts.kept.fetch_add(kept, Ordering::Relaxed);
        Ok(result)
    }

    fn return_field(&self, input_schema: &Schema) -> Result<FieldRef> {
        self.filter.return_field(input_schema)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.filter]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(Counted {
            filter: Arc::clone(&children[0]),
            counts: Arc::clone(&self.counts),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.filter.fmt_sql(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, BooleanArray, Int32Array};
    use arrow::datatypes::Field;
    use datafusion_physical_expr::expressions::{col, lit};

    #[test]
    fn a_filter_that_keeps_most_rows_is_left_out_once_sampled() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let a = col("a", &schema).unwrap();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&a)],
            lit(true),
        ));
        let selectivity = DynamicFilterSelectivity::default();
        // Still `true`: nothing to check.
        assert!(selectivity.row_filter(&filter).is_none());
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic
            .update(Arc::new(
                datafusion_physical_expr::expressions::BinaryExpr::new(
                    Arc::clone(&a),
                    datafusion_expr::Operator::GtEq,
                    lit(0),
                ),
            ))
            .unwrap();
        let rows = (SAMPLE_ROWS + 1) as i32;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from_iter_values(0..rows))],
        )
        .unwrap();
        let counted = selectivity.row_filter(&filter).unwrap();
        let kept = counted
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            kept.as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap()
                .true_count(),
            rows as usize
        );
        // It kept every row of a full sample: it stops checking, and is left out from now on.
        assert!(matches!(
            counted.evaluate(&batch).unwrap(),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        assert!(selectivity.row_filter(&filter).is_none());
    }
}
