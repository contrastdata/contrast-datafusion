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

//! Whether a container's range holds a value of a long `IN` list.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, make_comparator};
use arrow::compute::{SortOptions, sort};
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_physical_plan::{ColumnarValue, PhysicalExpr};

/// Whether some value of a sorted list lies between each container's minimum
/// and maximum, which prunes a container by an `IN` list too long to check
/// value by value. A container without both bounds may hold any value.
#[derive(Debug)]
pub(crate) struct InListRangeExpr {
    min: Arc<dyn PhysicalExpr>,
    max: Arc<dyn PhysicalExpr>,
    /// The list's distinct non-null values, in ascending order.
    values: ArrayRef,
}

impl InListRangeExpr {
    /// The check of `values`, which may hold nulls and duplicates, against
    /// the bounds `min` and `max` evaluate to.
    pub(crate) fn try_new(
        min: Arc<dyn PhysicalExpr>,
        max: Arc<dyn PhysicalExpr>,
        values: &ArrayRef,
    ) -> Result<Self> {
        let sorted = sort(
            values,
            Some(SortOptions {
                descending: false,
                nulls_first: false,
            }),
        )?;
        let values = sorted.slice(0, sorted.len() - sorted.null_count());
        Ok(Self { min, max, values })
    }
}

impl PartialEq for InListRangeExpr {
    fn eq(&self, other: &Self) -> bool {
        self.min.eq(&other.min)
            && self.max.eq(&other.max)
            && self.values.to_data() == other.values.to_data()
    }
}

impl Eq for InListRangeExpr {}

impl Hash for InListRangeExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.min.hash(state);
        self.max.hash(state);
        self.values.len().hash(state);
    }
}

impl fmt::Display for InListRangeExpr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{} <= ANY {} values <= {}",
            self.min,
            self.values.len(),
            self.max
        )
    }
}

impl PhysicalExpr for InListRangeExpr {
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
        let options = SortOptions::default();
        let above_min = make_comparator(self.values.as_ref(), min.as_ref(), options)?;
        let below_max = make_comparator(self.values.as_ref(), max.as_ref(), options)?;
        let found = (0..rows).map(|row| {
            if min.is_null(row) || max.is_null(row) {
                return Some(true);
            }
            let (mut first, mut end) = (0, self.values.len());
            while first < end {
                let middle = first + (end - first) / 2;
                if above_min(middle, row).is_lt() {
                    first = middle + 1;
                } else {
                    end = middle;
                }
            }
            Some(first < self.values.len() && below_max(first, row).is_le())
        });
        Ok(ColumnarValue::Array(Arc::new(
            found.collect::<BooleanArray>(),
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
            values: Arc::clone(&self.values),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}
