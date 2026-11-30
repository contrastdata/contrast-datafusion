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

//! [`RowDistinctCountAccumulator`] for structs, lists and other nested values

use std::fmt::Debug;
use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, LargeBinaryArray};
use arrow::datatypes::DataType;
use arrow::row::{RowConverter, SortField};
use datafusion_common::cast::as_list_array;
use datafusion_common::utils::SingleRowListArrayBuilder;
use datafusion_common::utils::normalize_float_for_equality;
use datafusion_common::{Result, ScalarValue, internal_datafusion_err};
use datafusion_expr_common::accumulator::Accumulator;
use datafusion_physical_expr_common::binary_map::{ArrowBytesSet, OutputType};

/// `COUNT DISTINCT` for values the row format encodes, such as structs and
/// lists.
///
/// Each value is kept as its row: equal values have equal rows, so a batch of
/// values is encoded, hashed and compared at once, as bytes, without a
/// [`ScalarValue`] for each value.
#[derive(Debug)]
pub struct RowDistinctCountAccumulator {
    converter: RowConverter,
    rows: ArrowBytesSet<i64>,
}

impl RowDistinctCountAccumulator {
    /// The accumulator for values of `data_type`, if the row format encodes
    /// them.
    pub fn try_new(data_type: &DataType) -> Option<Self> {
        let fields = vec![SortField::new(data_type.clone())];
        if !RowConverter::supports_fields(&fields) {
            return None;
        }
        Some(Self {
            converter: RowConverter::new(fields).ok()?,
            rows: ArrowBytesSet::new(OutputType::Binary),
        })
    }

    fn insert(&mut self, values: &ArrayRef) -> Result<()> {
        // Nested floats are distinct under SQL equality, as grouping compares
        // them: -0.0 as +0.0 and every NaN as the canonical NaN.
        let values = &normalize_float_for_equality(values);
        let rows = self.converter.convert_columns(&[Arc::clone(values)])?;
        let (offsets, bytes, _) = LargeBinaryArray::from_iter_values(&rows).into_parts();
        let rows = LargeBinaryArray::new(offsets, bytes, values.logical_nulls());
        self.rows.insert(&(Arc::new(rows) as ArrayRef));
        Ok(())
    }
}

impl Accumulator for RowDistinctCountAccumulator {
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let rows = self.rows.take().into_state();
        let parser = self.converter.parser();
        let values = self.converter.convert_rows(
            rows.as_binary::<i64>()
                .iter()
                .flatten()
                .map(|row| parser.parse(row)),
        )?;
        let values = values
            .into_iter()
            .next()
            .ok_or_else(|| internal_datafusion_err!("A row converter of one column"))?;
        Ok(vec![
            SingleRowListArrayBuilder::new(values).build_list_scalar(),
        ])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        match values.first() {
            Some(values) => self.insert(values),
            None => Ok(()),
        }
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let Some(states) = states.first() else {
            return Ok(());
        };
        for values in as_list_array(states)?.iter().flatten() {
            self.insert(&values)?;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.rows.non_null_len() as i64)))
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.converter.size() + self.rows.size()
    }
}
