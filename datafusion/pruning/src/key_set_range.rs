// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Whether a container's range meets the summary of a hash join's build keys.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::key_summary::KeySummary;
use datafusion_physical_plan::{ColumnarValue, PhysicalExpr};

/// Whether an interval of a [`KeySummary`] meets each container's range from its minimum to
/// its maximum. A container without both bounds, or with bounds that do not compare with the
/// keys, may hold a key.
#[derive(Debug)]
pub(crate) struct KeySetRangeExpr {
    min: Arc<dyn PhysicalExpr>,
    max: Arc<dyn PhysicalExpr>,
    summary: Arc<KeySummary>,
}

impl KeySetRangeExpr {
    pub(crate) fn new(
        min: Arc<dyn PhysicalExpr>,
        max: Arc<dyn PhysicalExpr>,
        summary: Arc<KeySummary>,
    ) -> Self {
        Self { min, max, summary }
    }
}

impl PartialEq for KeySetRangeExpr {
    fn eq(&self, other: &Self) -> bool {
        self.min.eq(&other.min)
            && self.max.eq(&other.max)
            && self.summary == other.summary
    }
}

impl Eq for KeySetRangeExpr {}

impl Hash for KeySetRangeExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.min.hash(state);
        self.max.hash(state);
        self.summary.num_intervals().hash(state);
    }
}

impl fmt::Display for KeySetRangeExpr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "[{}, {}] meets {}", self.min, self.max, self.summary)
    }
}

impl PhysicalExpr for KeySetRangeExpr {
    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let rows = batch.num_rows();
        let min = self.min.evaluate(batch)?.into_array(rows)?;
        let max = self.max.evaluate(batch)?.into_array(rows)?;
        Ok(ColumnarValue::Array(Arc::new(
            self.summary.may_contain(&min, &max),
        )))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.min, &self.max]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(Self {
            min: Arc::clone(&children[0]),
            max: Arc::clone(&children[1]),
            summary: Arc::clone(&self.summary),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}
