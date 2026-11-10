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

//! Evaluating a scan's filters while decoding only where that pays.
//!
//! A filter evaluated while decoding (a `RowFilter`) saves decoding the other
//! columns of the rows it rejects. Each conjunct of the scan's predicate counts
//! the rows it checks and keeps, the runs its results form and the time it
//! takes, across the scan's files, and is evaluated while decoding while that
//! pays: a static filter while it rejects long runs of rows, a dynamic filter
//! while it costs less than the work it saves the operators after the scan.
//! Other conjuncts are evaluated on the decoded batches, except dynamic ones
//! that do not pay, which the operator that made them applies. A conjunct that
//! stopped paying is measured again some files later.

mod counted;

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::Poll;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, ScalarValue};
use datafusion_physical_expr::expressions::{DynamicFilterPhysicalExpr, Literal};
use datafusion_physical_expr::utils::{collect_columns, conjunction, split_conjunction};
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, is_volatile};
use datafusion_physical_plan::coalesce::{LimitedBatchCoalescer, PushBatchStatus};
use futures::stream::BoxStream;
use futures::{StreamExt, ready};
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::RowFilter;
use parquet::file::metadata::ParquetMetaData;

use self::counted::{Counted, Counts, Deferred};
use crate::ParquetFileMetrics;
use crate::row_filter::{RowFilterGenerator, decodes_with_filter, root_column_bytes};
use crate::row_group_filter::proven_by_statistics;

/// Rows a filter checks before what it kept decides whether it pays.
const SAMPLE_ROWS: u64 = 1 << 16;
/// The work after the scan that a row a dynamic filter rejects saves: at least
/// a repartition and the check of the operator that made the filter.
const SAVED_NANOS_PER_REJECTED_ROW: f64 = 40.0;
/// A dynamic filter that keeps at most this share of the rows pays at any cost.
const MAX_COSTLY_DYNAMIC_KEPT: f64 = 0.01;
/// The mean run of kept or rejected rows below which the Parquet reader decodes
/// and masks the rejected rows instead of skipping them (its default
/// `RowSelectionPolicy`).
const MIN_MEAN_RUN: f64 = 32.0;
/// A static filter that keeps more than this share of the rows saves less
/// decoding than reading in two passes costs.
const MAX_STATIC_KEPT: f64 = 0.5;
/// Files a scan opens after a filter proved not to pay before it is sampled
/// again.
const RESAMPLE_FILES: u64 = 16;
/// How many times larger than their own columns the columns that static filters
/// save decoding must be for a file to evaluate them while decoding before
/// they are measured.
const PROMISING_RATIO: usize = 4;

/// The filters a file evaluates: a [`RowFilter`] while decoding, and a
/// predicate on each decoded batch.
pub(crate) type FileFilters = (Option<RowFilter>, Option<Arc<dyn PhysicalExpr>>);

/// The conjuncts of a scan's predicate, as one file evaluates them.
#[derive(Debug, Default)]
pub(crate) struct FilePredicate {
    /// Static conjuncts to evaluate while decoding, in order.
    pub(crate) static_row_filters: Vec<StaticRowFilter>,
    /// Dynamic conjuncts to evaluate while decoding, after the static ones.
    pub(crate) dynamic_row_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// Static conjuncts to evaluate on each decoded batch.
    pub(crate) after_decoding: Vec<Arc<dyn PhysicalExpr>>,
}

/// A static conjunct one file evaluates while decoding.
#[derive(Debug)]
pub(crate) struct StaticRowFilter {
    /// Evaluated while decoding, until it proves not to pay.
    pub(crate) while_decoding: Arc<dyn PhysicalExpr>,
    /// Evaluated on each decoded batch, checking the rows once
    /// `while_decoding` has stopped checking them. Rows it checked are kept
    /// again, so evaluating both on a batch keeps the same rows. None when the
    /// scan does not output the filter's columns: `while_decoding` then checks
    /// every row of the file.
    pub(crate) after_decoding: Option<Arc<dyn PhysicalExpr>>,
    /// The conjunct, for a file whose decoder cannot evaluate it.
    pub(crate) conjunct: Arc<dyn PhysicalExpr>,
}

/// What the conjuncts of one scan's predicate checked and kept, shared by all
/// of the scan's files.
#[derive(Debug, Default)]
pub(crate) struct AdaptiveRowFilters {
    counts: Mutex<HashMap<Key, Arc<Counts>>>,
    files: AtomicU64,
}

/// A dynamic filter is known by its expression id, which its updates keep; a
/// static one by its hash, so a collision only shares a sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Static(u64),
    Dynamic(u64),
}

impl Counts {
    fn sampling(&self) -> bool {
        self.checked.load(Ordering::Relaxed) < SAMPLE_ROWS
    }

    /// Whether a full sample showed the rows the filter keeps and rejects in
    /// runs long enough for the decoder to skip the rejected ones.
    fn keeps_runs(&self) -> bool {
        let checked = self.checked.load(Ordering::Relaxed);
        checked >= SAMPLE_ROWS
            && checked as f64 / self.runs.load(Ordering::Relaxed).max(1) as f64
                >= MIN_MEAN_RUN
    }

    /// Whether the filter has yet to prove that it does not pay.
    fn pays(&self) -> bool {
        let checked = self.checked.load(Ordering::Relaxed);
        if checked < SAMPLE_ROWS {
            return true;
        }
        let checked = checked as f64;
        let kept = self.kept.load(Ordering::Relaxed) as f64 / checked;
        if self.dynamic {
            let nanos = self.nanos.load(Ordering::Relaxed) as f64 / checked;
            kept <= MAX_COSTLY_DYNAMIC_KEPT
                || nanos <= (1.0 - kept) * SAVED_NANOS_PER_REJECTED_ROW
        } else {
            let runs = self.runs.load(Ordering::Relaxed).max(1) as f64;
            kept <= MAX_STATIC_KEPT && checked / runs >= MIN_MEAN_RUN
        }
    }

    /// The time the filter took per row it rejected, over a full sample.
    fn nanos_per_rejected_row(&self) -> f64 {
        let checked = self.checked.load(Ordering::Relaxed);
        let rejected = checked - self.kept.load(Ordering::Relaxed).min(checked);
        self.nanos.load(Ordering::Relaxed) as f64 / rejected.max(1) as f64
    }
}

impl AdaptiveRowFilters {
    /// How the next file evaluates `predicate`, of which the scan outputs the
    /// `projected` file columns, whose sizes `column_bytes` gives. A static
    /// conjunct is evaluated while decoding if the scan outputs columns that no
    /// static conjunct reads, and it has proved that it pays or, before it is
    /// measured, promises to; otherwise on the decoded batches.
    pub(crate) fn file_predicate(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        projected: &[usize],
        column_bytes: impl Fn(&[usize]) -> usize,
    ) -> FilePredicate {
        let files = self.files.fetch_add(1, Ordering::Relaxed);
        let (mut dynamic, mut fixed) = (vec![], vec![]);
        // A `true` left by planning checks nothing.
        for conjunct in split_conjunction(predicate) {
            match conjunct.downcast_ref::<DynamicFilterPhysicalExpr>() {
                Some(filter) => dynamic.push((conjunct, filter)),
                None if !is_true(conjunct) => fixed.push(conjunct),
                None => {}
            }
        }
        let keys: Vec<Key> = fixed
            .iter()
            .map(|conjunct| Key::Static(hash(conjunct)))
            .collect();
        let mut counts = self.counts.lock();
        let mut file = FilePredicate::default();
        let read: HashSet<usize> = fixed
            .iter()
            .flat_map(|conjunct| collect_columns(conjunct))
            .map(|column| column.index())
            .collect();
        let saved: Vec<usize> = projected
            .iter()
            .copied()
            .filter(|index| !read.contains(index))
            .collect();
        // Whether decoding the static filters first promises to save, by the
        // file's column sizes; needed only for a filter not yet measured.
        let mut promising = None;
        let mut promising = || {
            *promising.get_or_insert_with(|| {
                let read: Vec<usize> = read.iter().copied().collect();
                column_bytes(&saved)
                    >= column_bytes(&read).max(1).saturating_mul(PROMISING_RATIO)
            })
        };
        for (conjunct, key) in fixed.into_iter().zip(keys) {
            // A filter whose columns the scan outputs can hand its rows to the
            // decoded batches when it stops paying; one whose columns it does
            // not would have them decoded twice for that, so it is measured on
            // decoded batches before files evaluate it while decoding, and
            // checks to the end of the files that do.
            let hands_off = collect_columns(conjunct)
                .iter()
                .all(|column| projected.contains(&column.index()));
            // A volatile filter is evaluated once, after decoding.
            let counts = (!saved.is_empty() && !is_volatile(conjunct))
                .then(|| sampled(&mut counts, key, false, files))
                .flatten();
            match counts {
                Some(counts) if counts.sampling() && !(hands_off && promising()) => {
                    file.after_decoding.push(counted(conjunct, counts));
                }
                Some(counts) => {
                    let stopped = hands_off.then(|| Arc::new(AtomicBool::new(false)));
                    file.static_row_filters.push(StaticRowFilter {
                        while_decoding: Arc::new(Counted::new(
                            Arc::clone(conjunct),
                            counts,
                            stopped.clone(),
                        )),
                        after_decoding: stopped.map(|stopped| {
                            Arc::new(Deferred::new(Arc::clone(conjunct), stopped))
                                as Arc<dyn PhysicalExpr>
                        }),
                        conjunct: Arc::clone(conjunct),
                    });
                }
                None => file.after_decoding.push(Arc::clone(conjunct)),
            }
        }
        let mut ranked: Vec<(f64, Arc<dyn PhysicalExpr>)> = vec![];
        for (conjunct, filter) in dynamic {
            let state = DynamicState::of(filter);
            if state == DynamicState::Settled {
                continue;
            }
            let Some(counts) = conjunct
                .expression_id()
                .and_then(|id| sampled(&mut counts, Key::Dynamic(id), true, files))
            else {
                continue;
            };
            if state == DynamicState::Checking && counts.keeps_runs() {
                ranked.push((counts.nanos_per_rejected_row(), counted(conjunct, counts)));
            } else {
                // The decoder masks rows kept here and there rather than
                // skipping the others, at a cost of its own: such a filter,
                // one not yet sampled, and one that its producer (a join still
                // building) has yet to publish, check the decoded batches,
                // which still spares the operators after the scan.
                file.after_decoding.push(counted(conjunct, counts));
            }
        }
        ranked.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        file.dynamic_row_filters = ranked.into_iter().map(|(_, filter)| filter).collect();
        file
    }
}

impl AdaptiveRowFilters {
    /// The filters a file evaluates of `predicate`. A static conjunct that the file's statistics prove true
    /// for every row is not evaluated in it, as sorted data's range filters
    /// often are.
    pub(crate) fn file_filters(
        &self,
        predicate: Option<&Arc<dyn PhysicalExpr>>,
        file_schema: &SchemaRef,
        metadata: &ParquetMetaData,
        projected: &[usize],
        metrics: &ParquetFileMetrics,
    ) -> Result<FileFilters> {
        let conjuncts: Vec<Arc<dyn PhysicalExpr>> = predicate
            .map(split_conjunction)
            .unwrap_or_default()
            .into_iter()
            .filter(|conjunct| {
                conjunct
                    .downcast_ref::<DynamicFilterPhysicalExpr>()
                    .is_some()
                    || !proven_by_statistics(
                        conjunct,
                        file_schema,
                        metadata.file_metadata().schema_descr(),
                        metadata.row_groups(),
                    )
            })
            .cloned()
            .collect();
        if conjuncts.is_empty() {
            return Ok((None, None));
        }
        let FilePredicate {
            static_row_filters,
            dynamic_row_filters,
            mut after_decoding,
        } = self.file_predicate(&conjunction(conjuncts), projected, |roots| {
            root_column_bytes(roots, metadata)
        });
        // A static filter the decoder cannot evaluate in this file is evaluated
        // after it.
        let mut decoded = Vec::with_capacity(static_row_filters.len());
        for filter in static_row_filters {
            if decodes_with_filter(&filter.while_decoding, file_schema, metadata)? {
                decoded.push(filter);
            } else {
                after_decoding.push(filter.conjunct);
            }
        }
        let row_predicate = (!decoded.is_empty() || !dynamic_row_filters.is_empty())
            .then(|| {
                conjunction(
                    decoded
                        .iter()
                        .map(|filter| Arc::clone(&filter.while_decoding))
                        .chain(dynamic_row_filters),
                )
            });
        // The filters come in the order they are to be evaluated.
        let row_filter = RowFilterGenerator::new(
            row_predicate.as_ref(),
            file_schema,
            metadata,
            false,
            metrics,
        )
        .next_filter();
        // A static filter evaluated while decoding is checked after decoding
        // once it stops checking there.
        after_decoding.extend(decoded.into_iter().filter_map(|filter| {
            if row_filter.is_some() {
                filter.after_decoding
            } else {
                Some(filter.conjunct)
            }
        }));
        let after_decoding =
            (!after_decoding.is_empty()).then(|| conjunction(after_decoding));
        Ok((row_filter, after_decoding))
    }
}

/// `stream` with its batches merged into batches of about `batch_size` rows,
/// ending after `limit` rows: filters evaluated after the decoder leave its
/// batches short, and the decoder then does not apply the limit.
pub(crate) fn coalesce_batches(
    mut stream: BoxStream<'static, Result<RecordBatch>>,
    batch_size: usize,
    limit: Option<usize>,
) -> BoxStream<'static, Result<RecordBatch>> {
    let mut coalescer: Option<LimitedBatchCoalescer> = None;
    let mut done = false;
    futures::stream::poll_fn(move |cx| {
        loop {
            if let Some(batch) = coalescer.as_mut().and_then(|c| c.next_completed_batch())
            {
                return Poll::Ready(Some(Ok(batch)));
            }
            if done {
                return Poll::Ready(None);
            }
            done = match ready!(stream.poll_next_unpin(cx)) {
                Some(Ok(batch)) if batch.num_rows() == 0 => continue,
                Some(Ok(batch)) => {
                    let coalescer = coalescer.get_or_insert_with(|| {
                        LimitedBatchCoalescer::new(batch.schema(), batch_size, limit)
                    });
                    match coalescer.push_batch(batch) {
                        Ok(status) => status == PushBatchStatus::LimitReached,
                        Err(e) => return Poll::Ready(Some(Err(e))),
                    }
                }
                Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                None => true,
            };
            if done && let Some(Err(e)) = coalescer.as_mut().map(|c| c.finish()) {
                return Poll::Ready(Some(Err(e)));
            }
        }
    })
    .boxed()
}

/// The counts of the filter `key` if it is to be evaluated in the next file:
/// it has not proved that it does not pay, or it did long enough ago to be
/// measured again.
fn sampled(
    counts: &mut HashMap<Key, Arc<Counts>>,
    key: Key,
    dynamic: bool,
    files: u64,
) -> Option<Arc<Counts>> {
    let entry = counts
        .entry(key)
        .or_insert_with(|| Arc::new(Counts::new(dynamic)));
    if !entry.pays() {
        if !entry.logged.swap(true, Ordering::Relaxed) {
            entry
                .resample_after
                .store(files + RESAMPLE_FILES, Ordering::Relaxed);
            let checked = entry.checked.load(Ordering::Relaxed) as f64;
            log::debug!(
                "row filter {key:?} does not pay: kept {:.4} of {checked} rows, {:.1} ns a row, runs of {:.0}",
                entry.kept.load(Ordering::Relaxed) as f64 / checked,
                entry.nanos.load(Ordering::Relaxed) as f64 / checked,
                checked / entry.runs.load(Ordering::Relaxed).max(1) as f64,
            );
        }
        if files < entry.resample_after.load(Ordering::Relaxed) {
            return None;
        }
        // Files still decoding keep the old counts, and with them the
        // decision not to check.
        *entry = Arc::new(Counts::new(dynamic));
    }
    Some(Arc::clone(entry))
}

fn counted(filter: &Arc<dyn PhysicalExpr>, counts: Arc<Counts>) -> Arc<dyn PhysicalExpr> {
    Arc::new(Counted::new(Arc::clone(filter), counts, None))
}

fn is_true(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>()
        .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)))
}

fn hash(expr: &Arc<dyn PhysicalExpr>) -> u64 {
    let mut hasher = DefaultHasher::new();
    expr.hash(&mut hasher);
    hasher.finish()
}

/// What a dynamic filter checks when a file opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DynamicState {
    /// It checks something.
    Checking,
    /// It is still `true` and may change: evaluating it while decoding would
    /// only cost the decoding of its columns.
    Pending,
    /// It is `true` for good.
    Settled,
}

impl DynamicState {
    fn of(filter: &DynamicFilterPhysicalExpr) -> Self {
        match filter.current() {
            Ok(current) if !is_true(&current) => Self::Checking,
            Ok(_) if !filter.is_complete() => Self::Pending,
            _ => Self::Settled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{BooleanArray, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_expr::ColumnarValue;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, col, lit};

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]))
    }

    fn batch(schema: &Arc<Schema>, rows: i32) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int32Array::from_iter_values(0..rows)),
                Arc::new(Int32Array::from_iter_values(0..rows)),
            ],
        )
        .unwrap()
    }

    fn compare(schema: &Arc<Schema>, op: Operator, value: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(col("a", schema).unwrap(), op, lit(value)))
    }

    fn kept(filter: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> ColumnarValue {
        filter.evaluate(batch).unwrap()
    }

    fn sizes(columns: &[usize]) -> usize {
        columns
            .iter()
            .map(|&column| if column == 0 { 1 } else { 8 })
            .sum()
    }

    /// Sets what checking every filter has cost so far to `nanos` per row
    /// checked, so that a test decides on a known cost: measured, the cost of
    /// a sample includes any time the test's thread was descheduled.
    fn set_cost_per_row(filters: &AdaptiveRowFilters, nanos: u64) {
        for counts in filters.counts.lock().values() {
            let checked = counts.checked.load(Ordering::Relaxed);
            counts.nanos.store(checked * nanos, Ordering::Relaxed);
        }
    }

    fn true_count(value: ColumnarValue, rows: usize) -> usize {
        let array = value.into_array(rows).unwrap();
        array
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .true_count()
    }

    #[test]
    fn unselective_dynamic_filter_left_out() {
        let schema = schema();
        let a = col("a", &schema).unwrap();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&a)],
            lit(true),
        ));
        let filters = AdaptiveRowFilters::default();
        // Still `true`: nothing to check while decoding.
        assert!(
            filters
                .file_predicate(&filter, &[0], sizes)
                .dynamic_row_filters
                .is_empty()
        );
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic.update(compare(&schema, Operator::GtEq, 0)).unwrap();
        let rows = SAMPLE_ROWS as i32 + 1;
        let batch = batch(&schema, rows);
        // Not yet sampled, it checks the decoded batches.
        let mut file = filters.file_predicate(&filter, &[0], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        let counted = file.after_decoding.remove(0);
        assert_eq!(
            true_count(kept(&counted, &batch), batch.num_rows()),
            rows as usize
        );
        // It kept every row of a full sample: it stops checking, and is left out from now on.
        assert!(matches!(
            kept(&counted, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        let file = filters.file_predicate(&filter, &[0], sizes);
        assert!(file.dynamic_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn scattered_dynamic_filter_after_decoding() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        filter
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .update(compare(&schema, Operator::Lt, SAMPLE_ROWS as i32 / 4))
            .unwrap();
        let filters = AdaptiveRowFilters::default();
        // A permutation of the values: the filter keeps a quarter of the rows,
        // scattered.
        let rows = SAMPLE_ROWS as i32;
        let scattered =
            Int32Array::from_iter_values((0..rows).map(|i| (i * 7919) % rows));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(scattered.clone()), Arc::new(scattered)],
        )
        .unwrap();
        let after = filters
            .file_predicate(&filter, &[0, 1], sizes)
            .after_decoding
            .remove(0);
        assert_eq!(
            true_count(kept(&after, &batch), batch.num_rows()),
            batch.num_rows() / 4
        );
        set_cost_per_row(&filters, 2);
        // It pays, in runs too short for the decoder to skip rows: it goes on
        // checking decoded batches.
        let file = filters.file_predicate(&filter, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        assert_eq!(file.after_decoding.len(), 1);
    }

    #[test]
    fn pending_dynamic_filter_after_decoding() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let filters = AdaptiveRowFilters::default();
        let mut file = filters.file_predicate(&filter, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        let after = file.after_decoding.remove(0);
        let rows = SAMPLE_ROWS as i32 + 1;
        let batch = batch(&schema, rows);
        // Unpublished, it keeps every row without counting them against it.
        for _ in 0..2 {
            assert!(matches!(
                kept(&after, &batch),
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
            ));
        }
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic.update(compare(&schema, Operator::Lt, 10)).unwrap();
        assert_eq!(true_count(kept(&after, &batch), batch.num_rows()), 10);
        // It paid: the next file checks it while decoding.
        assert_eq!(
            filters
                .file_predicate(&filter, &[0, 1], sizes)
                .dynamic_row_filters
                .len(),
            1
        );
        // One that settled as `true` is not evaluated.
        let settled: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        settled
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .mark_complete();
        let file = filters.file_predicate(&settled, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn static_filters_always_evaluated() {
        let schema = schema();
        let fixed = compare(&schema, Operator::Gt, 5);
        let pending: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let predicate = conjunction([Arc::clone(&fixed), pending]);
        let filters = AdaptiveRowFilters::default();
        // The scan outputs only the column the filter reads: nothing to skip.
        let file = filters.file_predicate(&predicate, &[0], sizes);
        assert!(
            file.static_row_filters.is_empty() && file.dynamic_row_filters.is_empty()
        );
        assert_eq!(file.after_decoding.len(), 2);
        assert_eq!(file.after_decoding[0].to_string(), fixed.to_string());
        let file = filters.file_predicate(&predicate, &[0, 1], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(file.after_decoding.len(), 1);
    }

    #[test]
    fn unpromising_static_filter_measured_after_decoding() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        // Keeps the first eighth of the rows: one long run.
        let fixed = compare(&schema, Operator::Lt, rows / 8);
        let filters = AdaptiveRowFilters::default();
        // The column it would save decoding is no larger than its own.
        let even = |columns: &[usize]| columns.len();
        let mut first = filters.file_predicate(&fixed, &[0, 1], even);
        assert!(first.static_row_filters.is_empty());
        // However many files open before it is measured.
        for _ in 0..16 {
            let file = filters.file_predicate(&fixed, &[0, 1], even);
            assert!(file.static_row_filters.is_empty());
            assert_eq!(file.after_decoding.len(), 1);
        }
        let measured = first.after_decoding.remove(0);
        let batch = batch(&schema, rows);
        assert_eq!(
            true_count(kept(&measured, &batch), batch.num_rows()),
            rows as usize / 8
        );
        // It pays: the next file evaluates it while decoding.
        assert_eq!(
            filters
                .file_predicate(&fixed, &[0, 1], even)
                .static_row_filters
                .len(),
            1
        );
    }

    #[test]
    fn filter_on_unprojected_columns_measured_first() {
        let schema = schema();
        // Reads `b`; the scan outputs only `a`.
        let other: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema).unwrap(),
            Operator::Lt,
            lit(10),
        ));
        let filters = AdaptiveRowFilters::default();
        let wide = |columns: &[usize]| columns.len() * 100;
        let mut first = filters.file_predicate(&other, &[0], wide);
        assert!(first.static_row_filters.is_empty());
        let measured = first.after_decoding.remove(0);
        let batch = batch(&schema, SAMPLE_ROWS as i32);
        assert_eq!(true_count(kept(&measured, &batch), batch.num_rows()), 10);
        // It pays, and checks to the end of the files that evaluate it while
        // decoding: it has no twin to hand its rows to.
        let next = filters.file_predicate(&other, &[0], wide);
        assert_eq!(next.static_row_filters.len(), 1);
        assert!(next.static_row_filters[0].after_decoding.is_none());
    }

    #[test]
    fn true_literal_is_not_a_filter() {
        let filters = AdaptiveRowFilters::default();
        let file = filters.file_predicate(&lit(true), &[0, 1], sizes);
        assert!(file.static_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn static_filter_resampled() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        let batch = batch(&schema, rows);
        let projected = [0, 1];

        // Keeps the first eighth of the rows: one long run.
        let long_runs = compare(&schema, Operator::Lt, rows / 8);
        let filters = AdaptiveRowFilters::default();
        let counted = filters
            .file_predicate(&long_runs, &projected, sizes)
            .static_row_filters
            .remove(0)
            .while_decoding;
        assert_eq!(
            true_count(kept(&counted, &batch), batch.num_rows()),
            rows as usize / 8
        );
        assert_eq!(
            filters
                .file_predicate(&long_runs, &projected, sizes)
                .static_row_filters
                .len(),
            1
        );

        // Keeps every fourth row: runs of one and three rows, decoded and masked.
        let modulo: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                col("a", &schema).unwrap(),
                Operator::Modulo,
                lit(4),
            )),
            Operator::Eq,
            lit(0),
        ));
        let filters = AdaptiveRowFilters::default();
        let StaticRowFilter {
            while_decoding,
            after_decoding,
            ..
        } = filters
            .file_predicate(&modulo, &projected, sizes)
            .static_row_filters
            .remove(0);
        let after_decoding = after_decoding.expect("the scan outputs its columns");
        // Until it stops checking while decoding, its twin keeps every row.
        assert!(matches!(
            kept(&after_decoding, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        kept(&while_decoding, &batch);
        // Then the file checks it after decoding.
        assert!(matches!(
            kept(&while_decoding, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        assert_eq!(
            true_count(kept(&after_decoding, &batch), batch.num_rows()),
            rows as usize / 4
        );
        // Later files evaluate it after decoding, until the scan has opened
        // enough files to sample it again, in one file while the sample lasts.
        let after = (0..RESAMPLE_FILES)
            .map(|_| filters.file_predicate(&modulo, &projected, sizes))
            .take_while(|file| {
                file.static_row_filters.is_empty() && file.after_decoding.len() == 1
            })
            .count() as u64;
        assert_eq!(after, RESAMPLE_FILES);
        // Then, measured again, it promises to save decoding: files evaluate
        // it while decoding until it has checked enough rows.
        for _ in 0..2 {
            assert_eq!(
                filters
                    .file_predicate(&modulo, &projected, sizes)
                    .static_row_filters
                    .len(),
                1
            );
        }
    }
}
