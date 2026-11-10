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

//! The filter expressions that measure a conjunct wherever it is evaluated.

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
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;

/// What a filter checked and kept, and the time it took.
#[derive(Debug)]
pub(super) struct Counts {
    pub(super) dynamic: bool,
    pub(super) checked: AtomicU64,
    pub(super) kept: AtomicU64,
    pub(super) runs: AtomicU64,
    pub(super) nanos: AtomicU64,
    /// The number of files opened after which a filter that did not pay is
    /// sampled again, set when it is found not to pay.
    pub(super) resample_after: AtomicU64,
    /// Whether the decision that it does not pay has been logged.
    pub(super) logged: AtomicBool,
}

impl Counts {
    pub(super) fn new(dynamic: bool) -> Self {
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
}

/// A filter that counts the rows it checks and keeps.
#[derive(Debug)]
pub(super) struct Counted {
    filter: Arc<dyn PhysicalExpr>,
    counts: Arc<Counts>,
    /// For a static filter, set before it first keeps rows unchecked, so that
    /// its [`Deferred`] twin checks them after decoding.
    stopped: Option<Arc<AtomicBool>>,
}

impl Counted {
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
pub(super) struct Deferred {
    filter: Arc<dyn PhysicalExpr>,
    stopped: Arc<AtomicBool>,
}

impl Deferred {
    pub(super) fn new(filter: Arc<dyn PhysicalExpr>, stopped: Arc<AtomicBool>) -> Self {
        Self { filter, stopped }
    }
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
