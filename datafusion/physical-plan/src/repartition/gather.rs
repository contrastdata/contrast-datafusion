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

//! Gathers the rows of an exchange's input before they are split by output.

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::Result;

/// The rows that an input gathers for each output, on average, before it splits them.
const ROWS_PER_OUTPUT: usize = 256;

/// The bytes that an input gathers at most, about what fits a core's own cache.
const MAX_BYTES: usize = 1 << 20;

/// Gathers the batches of one input until there is a run of rows for each output.
///
/// The inputs of an exchange share what collects the rows of an output, behind a lock. A batch
/// split among hundreds of outputs leaves a few dozen rows for each, so that every input takes
/// every lock for each of its batches: with as many inputs, they mostly wait for each other.
/// Rows gathered here first cost one more copy, which no other thread has to wait for.
///
/// Batches that are large enough already, as they are with few outputs, pass as they are.
pub(super) struct InputGatherer {
    schema: SchemaRef,
    /// The rows to gather, or 0 to pass every batch.
    target_rows: usize,
    batches: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
}

impl InputGatherer {
    pub(super) fn new(schema: SchemaRef, num_outputs: usize) -> Self {
        // Joining batches with dictionaries of their own would merge these each time.
        let has_dictionary = schema
            .fields()
            .iter()
            .any(|field| matches!(field.data_type(), DataType::Dictionary(_, _)));
        Self {
            schema,
            target_rows: if has_dictionary {
                0
            } else {
                num_outputs.saturating_mul(ROWS_PER_OUTPUT)
            },
            batches: Vec::new(),
            rows: 0,
            bytes: 0,
        }
    }

    /// Passes every batch as it is.
    pub(super) fn disabled(schema: SchemaRef) -> Self {
        Self::new(schema, 0)
    }

    /// Takes the next batch of the input and appends those to split now to `ready`, in order.
    pub(super) fn push(
        &mut self,
        batch: RecordBatch,
        ready: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        let rows = batch.num_rows();
        let bytes = if rows >= self.target_rows {
            MAX_BYTES
        } else {
            batch.columns().iter().map(selected_bytes).sum()
        };
        if bytes >= MAX_BYTES {
            // There is nothing to gain from copying this one.
            self.finish(ready)?;
            ready.push(batch);
            return Ok(());
        }
        self.batches.push(batch);
        self.rows += rows;
        self.bytes += bytes;
        if self.rows >= self.target_rows || self.bytes >= MAX_BYTES {
            self.finish(ready)?;
        }
        Ok(())
    }

    /// Appends the rows gathered so far to `ready`.
    pub(super) fn finish(&mut self, ready: &mut Vec<RecordBatch>) -> Result<()> {
        self.rows = 0;
        self.bytes = 0;
        if self.batches.len() > 1 {
            ready.push(concat_batches(&self.schema, &self.batches)?);
            self.batches.clear();
        } else {
            ready.extend(self.batches.pop());
        }
        Ok(())
    }
}

/// The bytes that the rows of `array` take, not those of what it is a slice of.
fn selected_bytes(array: &ArrayRef) -> usize {
    /// The low half of a view's first 8 bytes is the length of its value.
    fn view_bytes(views: &[u128]) -> usize {
        size_of_val(views)
            + views
                .iter()
                .map(|view| *view as u32 as usize)
                .sum::<usize>()
    }
    fn list_bytes(values: &ArrayRef, offsets: usize, start: usize, end: usize) -> usize {
        offsets + selected_bytes(&values.slice(start, end - start))
    }
    match array.data_type() {
        DataType::Utf8View => view_bytes(array.as_string_view().views()),
        DataType::BinaryView => view_bytes(array.as_binary_view().views()),
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            list_bytes(
                list.values(),
                size_of_val(offsets),
                offsets[0] as usize,
                offsets[offsets.len() - 1] as usize,
            )
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            list_bytes(
                list.values(),
                size_of_val(offsets),
                offsets[0] as usize,
                offsets[offsets.len() - 1] as usize,
            )
        }
        // Those without a known size are left alone.
        _ => array.to_data().get_slice_memory_size().unwrap_or(MAX_BYTES),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, ListArray, StringViewArray};
    use arrow::datatypes::Int64Type;
    use std::sync::Arc;

    fn numbers(from: i64, rows: i64) -> RecordBatch {
        let array: ArrayRef = Arc::new(Int64Array::from_iter_values(from..from + rows));
        RecordBatch::try_from_iter([("n", array)]).unwrap()
    }

    fn gather(
        gatherer: &mut InputGatherer,
        batches: Vec<RecordBatch>,
    ) -> Vec<RecordBatch> {
        let mut ready = Vec::new();
        for batch in batches {
            gatherer.push(batch, &mut ready).unwrap();
        }
        gatherer.finish(&mut ready).unwrap();
        ready
    }

    #[test]
    fn gathers_a_run_of_rows_for_each_output() {
        let batches: Vec<_> = (0..10).map(|i| numbers(i * 300, 300)).collect();
        let mut gatherer = InputGatherer::new(batches[0].schema(), 4);
        let ready = gather(&mut gatherer, batches.clone());
        let rows: Vec<_> = ready.iter().map(|batch| batch.num_rows()).collect();
        assert_eq!(rows, [1200, 1200, 600]);
        assert_eq!(
            concat_batches(&ready[0].schema(), &ready).unwrap(),
            numbers(0, 3000)
        );
    }

    #[test]
    fn passes_large_batches_uncopied_and_in_order() {
        let batches = vec![numbers(0, 10), numbers(10, 5000), numbers(5010, 10)];
        let mut gatherer = InputGatherer::new(batches[0].schema(), 4);
        let ready = gather(&mut gatherer, batches.clone());
        assert_eq!(ready, batches);
        assert!(Arc::ptr_eq(ready[1].column(0), batches[1].column(0)));

        let mut gatherer = InputGatherer::disabled(batches[0].schema());
        assert_eq!(gather(&mut gatherer, batches.clone()), batches);
    }

    #[test]
    fn gathers_few_rows_that_are_wide() {
        let text: ArrayRef = Arc::new(StringViewArray::from_iter_values([
            "x".repeat(MAX_BYTES / 2)
        ]));
        let batch = RecordBatch::try_from_iter([("s", text)]).unwrap();
        let mut gatherer = InputGatherer::new(batch.schema(), 1000);
        let ready = gather(&mut gatherer, vec![batch; 5]);
        let rows: Vec<_> = ready.iter().map(|batch| batch.num_rows()).collect();
        assert_eq!(rows, [2, 2, 1]);
    }

    #[test]
    fn counts_only_the_rows_of_a_slice() {
        let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(0..100_000));
        assert!(selected_bytes(&numbers.slice(5, 10)) < 200);

        let lists = (0..100_000).map(|i| Some([Some(i), Some(i + 1)]));
        let lists: ArrayRef =
            Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(lists));
        assert!(selected_bytes(&lists.slice(5, 10)) < 400);
        assert!(selected_bytes(&lists) > 1_600_000);

        let text = (0..1000).map(|i| format!("a value that is not inlined {i}"));
        let text: ArrayRef = Arc::new(StringViewArray::from_iter_values(text));
        assert!(selected_bytes(&text.slice(5, 10)) < 600);
    }
}
