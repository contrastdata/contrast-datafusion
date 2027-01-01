// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The filter expressions that measure a conjunct wherever it is evaluated, and
//! whether the measurements show that it pays.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow::array::Array;
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::{DataType, FieldRef, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::cast::as_boolean_array;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, snapshot_generation};

/// Rows a filter checks before what it kept decides whether it pays.
pub(super) const SAMPLE_ROWS: u64 = 1 << 16;
/// The work after the scan that a row a dynamic filter rejects saves: at least
/// a repartition and the check of the operator that made the filter.
const SAVED_NANOS_PER_REJECTED_ROW: f64 = 40.0;
/// A dynamic filter that keeps at most this share of the rows pays at any cost.
const MAX_COSTLY_DYNAMIC_KEPT: f64 = 0.01;
/// The mean run of kept or rejected rows below which the Parquet reader decodes
/// and masks the rejected rows instead of skipping them (its default
/// `RowSelectionPolicy`).
pub(super) const MIN_MEAN_RUN: f64 = 32.0;
/// A static filter that keeps more than this share of the rows saves less
/// decoding than reading in two passes costs.
const MAX_STATIC_KEPT: f64 = 0.5;
/// About what decompressing and decoding a compressed byte of a column takes.
const DECODE_NANOS_PER_BYTE: f64 = 2.0;

/// What a filter checked and kept, and the time it took.
#[derive(Debug)]
pub(super) struct Counts {
    dynamic: bool,
    /// The generation of a dynamic filter when it last checked rows: what it
    /// has become since may pay where that did not.
    pub(super) generation: AtomicU64,
    pub(super) checked: AtomicU64,
    pub(super) kept: AtomicU64,
    /// Rows from batches entirely rejected by this predicate.
    pub(super) empty_batch_rows: AtomicU64,
    pub(super) runs: AtomicU64,
    pub(super) nanos: AtomicU64,
    /// The number of files opened after which a filter that did not pay is
    /// sampled again, set when it is found not to pay.
    pub(super) resample_after: AtomicU64,
    /// Whether the decision that it does not pay has been logged.
    pub(super) logged: AtomicBool,
    /// For an exact membership check evaluated after the Bloom test it
    /// strengthens: what the Bloom test alone checked, kept and took, so that
    /// the check is credited only with the rows the Bloom test let through.
    pub(super) baseline: Baseline,
}

/// What the Bloom test under an exact membership check did alone, and what the
/// check costs and spares beyond it, set where the check is placed.
#[derive(Debug, Default)]
pub(super) struct Baseline {
    pub(super) checked: AtomicU64,
    pub(super) kept: AtomicU64,
    pub(super) nanos: AtomicU64,
    /// The decoding, in nanoseconds a row, of the columns that a batch the
    /// check rejects whole spares (`f64` bits).
    pub(super) spared_nanos: AtomicU64,
    /// The decoding, in nanoseconds a row, of the key columns that the check
    /// decodes a second time while decoding (`f64` bits).
    pub(super) key_nanos: AtomicU64,
}

impl Baseline {
    /// Sets what decoding a row's columns that a rejected batch spares, and
    /// its key columns again, takes: `spared_bytes` and `key_bytes` compressed
    /// bytes a row.
    pub(super) fn set_decoding(&self, spared_bytes: f64, key_bytes: f64) {
        self.spared_nanos.store(
            (spared_bytes * DECODE_NANOS_PER_BYTE).to_bits(),
            Ordering::Relaxed,
        );
        self.key_nanos.store(
            (key_bytes * DECODE_NANOS_PER_BYTE).to_bits(),
            Ordering::Relaxed,
        );
    }
}

impl Counts {
    pub(super) fn new(dynamic: bool) -> Self {
        Self {
            dynamic,
            generation: AtomicU64::new(0),
            checked: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            empty_batch_rows: AtomicU64::new(0),
            runs: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
            resample_after: AtomicU64::new(u64::MAX),
            logged: AtomicBool::new(false),
            baseline: Baseline::default(),
        }
    }

    /// Whether the filter has yet to check a full sample.
    pub(super) fn sampling(&self) -> bool {
        self.checked.load(Ordering::Relaxed) < SAMPLE_ROWS
    }

    /// The share of the rows it checked that the filter kept; all of them before
    /// a full sample.
    pub(super) fn kept_share(&self) -> f64 {
        let checked = self.checked.load(Ordering::Relaxed);
        if checked < SAMPLE_ROWS {
            return 1.0;
        }
        self.kept.load(Ordering::Relaxed) as f64 / checked as f64
    }

    /// Whether a full sample showed the rows the filter keeps and rejects in
    /// runs long enough for the decoder to skip the rejected ones.
    pub(super) fn keeps_runs(&self) -> bool {
        self.checked.load(Ordering::Relaxed) >= SAMPLE_ROWS
            && self.mean_run() >= MIN_MEAN_RUN
    }

    /// Whether the filter is still sampled or proved not to pay.
    pub(super) fn checks_every_row(&self) -> bool {
        self.sampling() || !self.pays()
    }

    /// The mean length of the runs of rows the filter kept or rejected.
    pub(super) fn mean_run(&self) -> f64 {
        self.checked.load(Ordering::Relaxed) as f64
            / self.runs.load(Ordering::Relaxed).max(1) as f64
    }

    /// Whether the filter has yet to prove that it does not pay.
    pub(super) fn pays(&self) -> bool {
        let checked = self.checked.load(Ordering::Relaxed);
        if checked < SAMPLE_ROWS {
            return true;
        }
        let checked = checked as f64;
        let kept = self.kept.load(Ordering::Relaxed) as f64 / checked;
        let baseline = &self.baseline;
        let baseline_checked = baseline.checked.load(Ordering::Relaxed);
        if self.dynamic && baseline_checked > 0 {
            // An exact check after a Bloom test pays for what it adds: the
            // rows the Bloom test let through that it rejects, each sparing
            // the operators after the scan, and the batches it rejects whole,
            // each sparing the decoding of the other columns; against its own
            // time and decoding its key twice. What the Bloom test rejects it
            // rejects wherever it runs.
            let baseline_checked = baseline_checked as f64;
            let baseline_kept =
                baseline.kept.load(Ordering::Relaxed) as f64 / baseline_checked;
            let empty = self.empty_batch_rows.load(Ordering::Relaxed) as f64 / checked;
            let spared = f64::from_bits(baseline.spared_nanos.load(Ordering::Relaxed));
            let key = f64::from_bits(baseline.key_nanos.load(Ordering::Relaxed));
            let added = (self.nanos.load(Ordering::Relaxed) as f64 / checked
                - baseline.nanos.load(Ordering::Relaxed) as f64 / baseline_checked)
                .max(0.0);
            let saved = (baseline_kept - kept).max(0.0) * SAVED_NANOS_PER_REJECTED_ROW
                + empty * spared;
            return saved >= added + key;
        }
        if self.dynamic {
            let nanos = self.nanos.load(Ordering::Relaxed) as f64 / checked;
            kept <= MAX_COSTLY_DYNAMIC_KEPT
                || nanos <= (1.0 - kept) * SAVED_NANOS_PER_REJECTED_ROW
        } else {
            let runs = self.runs.load(Ordering::Relaxed).max(1) as f64;
            kept <= MAX_STATIC_KEPT && checked / runs >= MIN_MEAN_RUN
        }
    }

    /// The time per row the filter rejected of checking the rows and decoding
    /// its columns, of `column_bytes` compressed bytes a row; before a full
    /// sample, as if it rejected every row and only decoding cost.
    pub(super) fn nanos_per_rejected_row(&self, column_bytes: f64) -> f64 {
        let decoding = column_bytes * DECODE_NANOS_PER_BYTE;
        let checked = self.checked.load(Ordering::Relaxed);
        if checked < SAMPLE_ROWS {
            return decoding;
        }
        let rejected = checked - self.kept.load(Ordering::Relaxed).min(checked);
        let nanos = self.nanos.load(Ordering::Relaxed) as f64 + checked as f64 * decoding;
        nanos / rejected.max(1) as f64
    }
}

/// A filter that counts the rows it checks and keeps.
#[derive(Debug)]
pub(super) struct CountedExpr {
    filter: Arc<dyn PhysicalExpr>,
    counts: Arc<Counts>,
    /// For a static filter, set before it first keeps rows unchecked, so that
    /// its [`DeferredExpr`] twin checks them after decoding.
    stopped: Option<Arc<AtomicBool>>,
}

impl CountedExpr {
    pub(super) fn new(
        filter: Arc<dyn PhysicalExpr>,
        counts: Arc<Counts>,
        stopped: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            filter,
            counts,
            stopped,
        }
    }

    /// Whether the filter is still sampled or proved not to pay.
    pub(super) fn checks_every_row(&self) -> bool {
        self.counts.checks_every_row()
    }
}

impl PartialEq for CountedExpr {
    fn eq(&self, other: &Self) -> bool {
        self.filter.eq(&other.filter)
    }
}

impl Eq for CountedExpr {}

impl Hash for CountedExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.filter.hash(state);
    }
}

impl fmt::Display for CountedExpr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.filter)
    }
}

impl PhysicalExpr for CountedExpr {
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
            // An open file can outlive the predicate that supplied this sample.
            // Its old decision must not suppress a newly narrowed filter.
            if self.counts.dynamic
                && (!cfg!(feature = "experimental-verified-parquet-probe")
                    || self
                        .filter
                        .downcast_ref::<DynamicFilterPhysicalExpr>()
                        .is_some())
                && snapshot_generation(&self.filter)
                    != self.counts.generation.load(Ordering::Relaxed)
            {
                return self.filter.evaluate(batch);
            }
            if let Some(stopped) = &self.stopped {
                stopped.store(true, Ordering::Release);
            }
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))));
        }
        let start = datafusion_common::instant::Instant::now();
        let generation = (self.counts.dynamic
            && (!cfg!(feature = "experimental-verified-parquet-probe")
                || self
                    .filter
                    .downcast_ref::<DynamicFilterPhysicalExpr>()
                    .is_some()))
        .then(|| snapshot_generation(&self.filter));
        let result = match (self.filter.evaluate(batch), &self.stopped) {
            (Ok(result), _) => result,
            // It may have failed for a row that another conjunct rejects, as in
            // `b <> 0 AND a / b > 1`. Its twin checks the rows that are left.
            (Err(_), Some(stopped)) if !self.counts.dynamic => {
                stopped.store(true, Ordering::Release);
                return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))));
            }
            (Err(error), _) => return Err(error),
        };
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
        if let Some(generation) = generation {
            self.counts.generation.store(generation, Ordering::Relaxed);
        }
        self.counts.checked.fetch_add(rows, Ordering::Relaxed);
        self.counts.kept.fetch_add(kept, Ordering::Relaxed);
        if cfg!(feature = "experimental-verified-parquet-probe")
            && self.counts.dynamic
            && kept == 0
        {
            self.counts
                .empty_batch_rows
                .fetch_add(rows, Ordering::Relaxed);
        }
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
        Ok(Arc::new(CountedExpr {
            filter: Arc::clone(&children[0]),
            counts: Arc::clone(&self.counts),
            stopped: self.stopped.clone(),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.filter.fmt_sql(f)
    }
}

/// The Bloom test under an exact membership check, which counts what it
/// checks and keeps into the check's [`Baseline`].
#[derive(Debug)]
pub(super) struct BaselineExpr {
    filter: Arc<dyn PhysicalExpr>,
    counts: Arc<Counts>,
}

impl BaselineExpr {
    pub(super) fn new(filter: Arc<dyn PhysicalExpr>, counts: Arc<Counts>) -> Self {
        Self { filter, counts }
    }
}

impl PartialEq for BaselineExpr {
    fn eq(&self, other: &Self) -> bool {
        self.filter.eq(&other.filter)
    }
}

impl Eq for BaselineExpr {}

impl Hash for BaselineExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.filter.hash(state);
    }
}

impl fmt::Display for BaselineExpr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.filter)
    }
}

impl PhysicalExpr for BaselineExpr {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.filter.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.filter.nullable(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let start = datafusion_common::instant::Instant::now();
        let result = self.filter.evaluate(batch)?;
        let baseline = &self.counts.baseline;
        baseline
            .nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let rows = batch.num_rows() as u64;
        let kept = match &result {
            ColumnarValue::Array(array) => {
                let array = as_boolean_array(array)?;
                let kept = match array.nulls() {
                    Some(nulls) => (array.values() & nulls.inner()).count_set_bits(),
                    None => array.values().count_set_bits(),
                };
                kept as u64
            }
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))) => rows,
            ColumnarValue::Scalar(_) => 0,
        };
        baseline.checked.fetch_add(rows, Ordering::Relaxed);
        baseline.kept.fetch_add(kept, Ordering::Relaxed);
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
        Ok(Arc::new(BaselineExpr {
            filter: Arc::clone(&children[0]),
            counts: Arc::clone(&self.counts),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.filter.fmt_sql(f)
    }
}

/// A static filter checked after decoding once its twin evaluated while
/// decoding has stopped checking.
#[derive(Debug)]
pub(super) struct DeferredExpr {
    filter: Arc<dyn PhysicalExpr>,
    stopped: Arc<AtomicBool>,
}

impl DeferredExpr {
    pub(super) fn new(filter: Arc<dyn PhysicalExpr>, stopped: Arc<AtomicBool>) -> Self {
        Self { filter, stopped }
    }
}

impl PartialEq for DeferredExpr {
    fn eq(&self, other: &Self) -> bool {
        self.filter.eq(&other.filter) && Arc::ptr_eq(&self.stopped, &other.stopped)
    }
}

impl Eq for DeferredExpr {}

impl Hash for DeferredExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.filter.hash(state);
    }
}

impl fmt::Display for DeferredExpr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.filter)
    }
}

impl PhysicalExpr for DeferredExpr {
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
        Ok(Arc::new(DeferredExpr {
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

    #[test]
    fn test_set_runs() {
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
