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

//! A scan's filters, evaluated while decoding where that pays.
//!
//! A filter evaluated while decoding (a `RowFilter`) has its columns decoded
//! first, and the scan's other columns only for the rows it keeps. That pays
//! in two cases, and this module measures which conjuncts of a scan's
//! predicate are in one:
//!
//! - A dynamic filter, which a join learns from its build side or a TopK from
//!   the rows it holds, removes rows before they are repartitioned, probed or
//!   sorted, however the rows it keeps lie. It rejects most probe rows when the
//!   build side holds few of the probe side's keys and almost none when it
//!   holds most of them, as a join on a foreign key does. It pays while it
//!   costs less per row than the rows it rejects save after the scan, or keeps
//!   almost none of them. One that does not pay is left out: the operator that
//!   made it applies it too. One that pays but keeps rows here and there, or
//!   that is not yet published when a file opens, checks the decoded batches.
//! - A static filter saves the decoding of the other columns' rejected rows.
//!   The Parquet reader skips rows only where a selection's runs are long;
//!   otherwise it decodes every row and masks them. A static filter pays while
//!   its results form long runs and it rejects a good share of the rows; one
//!   that does not is evaluated on each decoded batch instead, since the scan
//!   alone applies its static filters.
//!
//! Each conjunct counts the rows it checks and keeps, the runs its results
//! form and the time it takes, across the files of a scan, wherever it is
//! evaluated: measuring a filter does not take evaluating it while decoding.
//! A static filter is evaluated while decoding before it is measured only if
//! the file's column sizes promise it saves decoding. Once a filter has
//! checked enough rows without paying, files opened after do without it while
//! decoding, until it is measured again some files later: the data may change
//! along the scan, as sorted data does, and a dynamic filter tightens as it
//! learns. It also stops checking in the files being decoded: a static one is
//! then checked on their decoded batches instead. The static conjuncts
//! evaluated while decoding keep their order, and the dynamic ones follow, the
//! cheapest per row they reject first, so that a costly filter checks only the
//! rows cheaper ones kept; like a filter's conjunction, the order does not make
//! one conjunct a guard for another.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow::array::Array;
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::{DataType, FieldRef, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::cast::as_boolean_array;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::expressions::{DynamicFilterPhysicalExpr, Literal};
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, is_volatile};

/// Rows a filter checks before what it kept decides whether it pays.
const SAMPLE_ROWS: u64 = 1 << 16;
/// A row a dynamic filter rejects in the scan saves the work between the scan
/// and the operator that made the filter, and that operator's own check: at
/// least a repartition and a hash-table access, about this long. A dynamic
/// filter checks every row and saves this for the rows it rejects; the rows it
/// keeps are checked again by the operator.
const SAVED_NANOS_PER_REJECTED_ROW: f64 = 40.0;
/// A dynamic filter that keeps at most this share of the rows pays at any
/// cost: the scan's output, and the work of every operator between the scan
/// and the one that made the filter, shrinks a hundredfold.
const MAX_COSTLY_DYNAMIC_KEPT: f64 = 0.01;
/// The Parquet reader skips the rows a selection rejects only when its runs of
/// kept and rejected rows average at least this many rows, the threshold of
/// its default `RowSelectionPolicy`; below it, it decodes them and masks them.
const MIN_MEAN_RUN: f64 = 32.0;
/// A static filter that keeps more than this share of the rows saves less
/// decoding than reading in two passes costs.
const MAX_STATIC_KEPT: f64 = 0.5;
/// Files a scan opens after a filter proved not to pay before it is sampled
/// again.
const RESAMPLE_FILES: u64 = 16;
/// Before its static filters are measured, a file evaluates them while
/// decoding if the columns they would save decoding are this many times larger
/// than their own, by the file's column sizes; otherwise it measures them on
/// its decoded batches.
const PROMISING_RATIO: usize = 4;

/// The conjuncts of a scan's predicate, as one file evaluates them.
#[derive(Debug, Default)]
pub struct FilePredicate {
    /// Static conjuncts to evaluate while decoding, in order.
    pub static_row_filters: Vec<StaticRowFilter>,
    /// Dynamic conjuncts to evaluate while decoding, after the static ones.
    pub dynamic_row_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// Static conjuncts to evaluate on each decoded batch.
    pub after_decoding: Vec<Arc<dyn PhysicalExpr>>,
}

/// A static conjunct one file evaluates while decoding.
#[derive(Debug)]
pub struct StaticRowFilter {
    /// Evaluated while decoding, until it proves not to pay.
    pub while_decoding: Arc<dyn PhysicalExpr>,
    /// Evaluated on each decoded batch, checking the rows once
    /// `while_decoding` has stopped checking them. Rows it checked are kept
    /// again, so evaluating both on a batch keeps the same rows. None when the
    /// scan does not output the filter's columns: `while_decoding` then checks
    /// every row of the file.
    pub after_decoding: Option<Arc<dyn PhysicalExpr>>,
    /// The conjunct, for a file whose decoder cannot evaluate it.
    pub conjunct: Arc<dyn PhysicalExpr>,
}

/// What the conjuncts of one scan's predicate checked and kept, shared by all
/// of the scan's files.
#[derive(Debug, Default)]
pub struct AdaptiveRowFilters {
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

#[derive(Debug)]
struct Counts {
    dynamic: bool,
    checked: AtomicU64,
    kept: AtomicU64,
    runs: AtomicU64,
    nanos: AtomicU64,
    /// The number of files opened after which a filter that did not pay is
    /// sampled again, set when it is found not to pay.
    resample_after: AtomicU64,
    /// Whether the decision that it does not pay has been logged.
    logged: AtomicBool,
}

impl Counts {
    fn new(dynamic: bool) -> Self {
        Self {
            dynamic,
            checked: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            runs: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
            resample_after: AtomicU64::new(u64::MAX),
            logged: AtomicBool::new(false),
        }
    }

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

    /// The time the filter took per row it rejected; one not yet measured
    /// ranks last.
    fn nanos_per_rejected_row(&self) -> f64 {
        let checked = self.checked.load(Ordering::Relaxed);
        if checked == 0 {
            return f64::INFINITY;
        }
        let rejected = checked - self.kept.load(Ordering::Relaxed).min(checked);
        self.nanos.load(Ordering::Relaxed) as f64 / rejected.max(1) as f64
    }
}

impl AdaptiveRowFilters {
    /// How the next file evaluates `predicate`, whose `projected` file columns
    /// the scan outputs and whose columns hold `column_bytes`. Every static
    /// conjunct is evaluated: while decoding if the scan outputs a column that
    /// none of them reads, which is all they can save the decoding of, and the
    /// conjunct has proved that it pays or, not yet measured, promises to;
    /// otherwise on the decoded batches. A conjunct counts the rows it checks
    /// until it is measured.
    pub fn file_predicate(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        projected: &[usize],
        column_bytes: impl Fn(&[usize]) -> usize,
    ) -> FilePredicate {
        let files = self.files.fetch_add(1, Ordering::Relaxed);
        let (dynamic, fixed): (Vec<_>, Vec<_>) = split_conjunction(predicate)
            .into_iter()
            // A `true` left by planning checks nothing.
            .filter(|conjunct| !is_true(conjunct))
            .partition(|conjunct| {
                conjunct
                    .downcast_ref::<DynamicFilterPhysicalExpr>()
                    .is_some()
            });
        let keys: Vec<Key> = fixed
            .iter()
            .map(|conjunct| Key::Static(hash(conjunct)))
            .collect();
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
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
                        while_decoding: Arc::new(Counted {
                            filter: Arc::clone(conjunct),
                            counts,
                            stopped: stopped.clone(),
                        }),
                        after_decoding: stopped.map(|stopped| {
                            Arc::new(Deferred {
                                filter: Arc::clone(conjunct),
                                stopped,
                            }) as Arc<dyn PhysicalExpr>
                        }),
                        conjunct: Arc::clone(conjunct),
                    });
                }
                None => file.after_decoding.push(Arc::clone(conjunct)),
            }
        }
        let mut ranked: Vec<(f64, Arc<dyn PhysicalExpr>)> = vec![];
        for conjunct in dynamic {
            let state = DynamicState::of(conjunct);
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
    Arc::new(Counted {
        filter: Arc::clone(filter),
        counts,
        stopped: None,
    })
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
    fn of(conjunct: &Arc<dyn PhysicalExpr>) -> Self {
        let Some(filter) = conjunct.downcast_ref::<DynamicFilterPhysicalExpr>() else {
            return Self::Settled;
        };
        match filter.current() {
            Ok(current) if !is_true(&current) => Self::Checking,
            Ok(_) if !filter.is_complete() => Self::Pending,
            _ => Self::Settled,
        }
    }
}

/// A filter that counts the rows it checks and keeps.
#[derive(Debug)]
struct Counted {
    filter: Arc<dyn PhysicalExpr>,
    counts: Arc<Counts>,
    /// For a static filter, set before it first keeps rows unchecked, so that
    /// its [`Deferred`] twin checks them after decoding.
    stopped: Option<Arc<AtomicBool>>,
}

impl PartialEq for Counted {
    fn eq(&self, other: &Self) -> bool {
        self.filter.eq(&other.filter)
    }
}

impl Eq for Counted {}

impl Hash for Counted {
    fn hash<H: Hasher>(&self, state: &mut H) {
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
        // A filter that proved not to pay keeps every row without checking
        // it: the operator that made a dynamic one applies it, and a static
        // one is checked after decoding from now on.
        if !self.counts.pays() && (self.counts.dynamic || self.stopped.is_some()) {
            if let Some(stopped) = &self.stopped {
                stopped.store(true, Ordering::Release);
            }
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))));
        }
        let start = datafusion_common::instant::Instant::now();
        let result = self.filter.evaluate(batch)?;
        // A dynamic filter still `true` checks nothing, so it has not yet
        // shown whether it pays.
        if self.counts.dynamic
            && matches!(
                result,
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
            )
        {
            return Ok(result);
        }
        self.counts
            .nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let rows = batch.num_rows() as u64;
        let (kept, runs) = match &result {
            ColumnarValue::Array(array) => {
                let array = as_boolean_array(array)?;
                let selected = match array.nulls() {
                    Some(nulls) => array.values() & nulls.inner(),
                    None => array.values().clone(),
                };
                // Runs of kept rows alternate with runs of rejected ones.
                (
                    selected.count_set_bits() as u64,
                    2 * set_runs(&selected) + 1,
                )
            }
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))) => (rows, 1),
            ColumnarValue::Scalar(_) => (0, 1),
        };
        self.counts.checked.fetch_add(rows, Ordering::Relaxed);
        self.counts.kept.fetch_add(kept, Ordering::Relaxed);
        self.counts.runs.fetch_add(runs, Ordering::Relaxed);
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
            stopped: self.stopped.clone(),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.filter.fmt_sql(f)
    }
}

/// A static filter checked after decoding once its twin evaluated while
/// decoding has stopped checking.
#[derive(Debug)]
struct Deferred {
    filter: Arc<dyn PhysicalExpr>,
    stopped: Arc<AtomicBool>,
}

impl PartialEq for Deferred {
    fn eq(&self, other: &Self) -> bool {
        self.filter.eq(&other.filter) && Arc::ptr_eq(&self.stopped, &other.stopped)
    }
}

impl Eq for Deferred {}

impl Hash for Deferred {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.filter.hash(state);
    }
}

impl fmt::Display for Deferred {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.filter)
    }
}

impl PhysicalExpr for Deferred {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.filter.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.filter.nullable(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        if self.stopped.load(Ordering::Acquire) {
            self.filter.evaluate(batch)
        } else {
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
        }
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
        Ok(Arc::new(Deferred {
            filter: Arc::clone(&children[0]),
            stopped: Arc::clone(&self.stopped),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.filter.fmt_sql(f)
    }
}

/// The runs of set bits in `bits`: the set bits whose predecessor is unset,
/// counted a word at a time.
fn set_runs(bits: &BooleanBuffer) -> u64 {
    let chunks = bits.bit_chunks();
    let mut runs = 0;
    // The last bit of the previous word, as the predecessor of bit 0.
    let mut carry = 0u64;
    for word in chunks.iter() {
        runs += u64::from((word & !((word << 1) | carry)).count_ones());
        carry = word >> 63;
    }
    // Bits past the remainder are unset.
    let word = chunks.remainder_bits();
    runs + u64::from((word & !((word << 1) | carry)).count_ones())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{BooleanArray, Int32Array};
    use arrow::datatypes::Field;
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
        for counts in filters.counts.lock().unwrap().values() {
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
    fn a_dynamic_filter_that_keeps_most_rows_is_left_out_once_sampled() {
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
    fn a_dynamic_filter_that_keeps_scattered_rows_checks_decoded_batches() {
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
    fn a_dynamic_filter_published_after_a_file_opens_checks_its_decoded_batches() {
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
    fn every_static_filter_is_evaluated_and_pending_dynamic_ones_after_decoding() {
        let schema = schema();
        let fixed = compare(&schema, Operator::Gt, 5);
        let pending: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let predicate =
            datafusion_physical_expr::utils::conjunction([Arc::clone(&fixed), pending]);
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
    fn an_unpromising_static_filter_is_measured_on_decoded_batches_first() {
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
    fn a_filter_on_columns_the_scan_does_not_output_is_measured_before_decoding_with_it()
    {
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
    fn a_true_literal_is_not_a_filter() {
        let filters = AdaptiveRowFilters::default();
        let file = filters.file_predicate(&lit(true), &[0, 1], sizes);
        assert!(file.static_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn a_static_filter_pays_while_its_runs_are_long_and_is_resampled() {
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

    #[test]
    fn runs_of_set_bits_are_counted_across_words_and_offsets() {
        let patterns: Vec<Vec<bool>> = vec![
            vec![],
            vec![true; 200],
            vec![false; 130],
            (0..300).map(|i| i % 3 == 0).collect(),
            (0..300).map(|i| (i / 64) % 2 == 0).collect(),
            (0..257).map(|i| i == 63 || i == 64 || i == 256).collect(),
            (0..1000).map(|i| (i * 7919) % 13 < 5).collect(),
        ];
        for bits in patterns {
            let buffer = BooleanBuffer::from(bits.clone());
            for offset in [0, 1, 5, 63] {
                if offset > bits.len() {
                    continue;
                }
                let sliced = buffer.slice(offset, bits.len() - offset);
                assert_eq!(
                    set_runs(&sliced),
                    sliced.set_slices().count() as u64,
                    "{offset} {bits:?}"
                );
            }
        }
    }
}
