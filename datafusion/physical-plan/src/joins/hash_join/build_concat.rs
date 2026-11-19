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

//! The one batch a hash join's build side is indexed in.
//!
//! A string or binary view column refers to data buffers instead of holding its
//! values, and `take` and `concat` keep every buffer of their input. A batch that
//! a join gathered from another join's build side so refers to all of that build
//! side's buffers, however few of its values it holds; a build side made of such
//! batches would refer to the same buffers once per batch, and each batch that a
//! probe gathers from it would copy and measure that whole list of buffers. So
//! a build side whose view columns hold far less than their buffers copies the
//! values they hold into buffers of their own, once, as the batch is made.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, GenericByteViewArray, GenericByteViewBuilder,
};
use arrow::compute::{concat, concat_batches};
use arrow::datatypes::{BinaryViewType, ByteViewType, SchemaRef, StringViewType};
use arrow::record_batch::RecordBatch;
use arrow_schema::DataType;
use datafusion_common::Result;

/// The batches concatenated into one, with the values of a view column that
/// holds much less than its buffers copied into buffers of its own.
pub(super) fn concat_build_batches<'a>(
    schema: &SchemaRef,
    batches: impl IntoIterator<Item = &'a RecordBatch> + Clone,
) -> Result<RecordBatch> {
    let compacted: Vec<usize> = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(index, field)| match field.data_type() {
            DataType::Utf8View => {
                is_sparse::<StringViewType>(batches.clone(), *index)
            }
            DataType::BinaryView => {
                is_sparse::<BinaryViewType>(batches.clone(), *index)
            }
            _ => false,
        })
        .map(|(index, _)| index)
        .collect();
    if compacted.is_empty() {
        return Ok(concat_batches(schema, batches)?);
    }
    let columns = (0..schema.fields().len())
        .map(|index| {
            let arrays: Vec<&dyn Array> = batches
                .clone()
                .into_iter()
                .map(|batch| batch.column(index).as_ref())
                .collect();
            if !compacted.contains(&index) {
                return Ok(concat(&arrays)?);
            }
            Ok(match schema.field(index).data_type() {
                DataType::Utf8View => copy_values::<StringViewType>(&arrays),
                _ => copy_values::<BinaryViewType>(&arrays),
            })
        })
        .collect::<Result<Vec<ArrayRef>>>()?;
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

/// Whether the column's buffers, counted once for each batch that refers to
/// them, are more than twice the bytes of the values it holds outside its
/// views: the measure by which Arrow's coalescer compacts a view array.
fn is_sparse<'a, T: ByteViewType>(
    batches: impl IntoIterator<Item = &'a RecordBatch>,
    index: usize,
) -> bool {
    let (mut buffers, mut held, mut used) = (0, 0, 0);
    for batch in batches {
        let array = batch.column(index).as_byte_view::<T>();
        buffers += array.data_buffers().len();
        held += array
            .data_buffers()
            .iter()
            .map(|buffer| buffer.capacity())
            .sum::<usize>();
        used += array.total_buffer_bytes_used();
    }
    buffers > 1 && held > used.saturating_mul(2)
}

/// The arrays' values in one array, in buffers of its own.
fn copy_values<T: ByteViewType>(arrays: &[&dyn Array]) -> ArrayRef {
    let rows = arrays.iter().map(|array| array.len()).sum();
    let mut builder = GenericByteViewBuilder::<T>::with_capacity(rows);
    for array in arrays {
        let array: &GenericByteViewArray<T> = array.as_byte_view();
        for value in array.iter() {
            builder.append_option(value);
        }
    }
    Arc::new(builder.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, StringViewArray, UInt32Array};
    use arrow::compute::take;
    use arrow_schema::{Field, Schema};

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8View, true),
        ]))
    }

    /// A batch of `rows` names longer than a view holds, in one buffer of its own
    /// that they fill.
    fn names(schema: &SchemaRef, first: i32, rows: i32) -> RecordBatch {
        let names = StringViewArray::from_iter(
            (first..first + rows).map(|i| Some(format!("a name too long to inline {i}"))),
        )
        .gc();
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int32Array::from_iter_values(first..first + rows)),
                Arc::new(names),
            ],
        )
        .unwrap()
    }

    #[test]
    fn batches_with_their_own_buffers_keep_them() {
        let schema = schema();
        let batches: Vec<_> = (0..4).map(|i| names(&schema, i * 100, 100)).collect();
        let batch = concat_build_batches(&schema, &batches).unwrap();
        let name = batch.column(1).as_string_view();
        let buffers: usize = batches
            .iter()
            .map(|b| b.column(1).as_string_view().data_buffers().len())
            .sum();
        assert_eq!(name.data_buffers().len(), buffers);
        assert_eq!(batch, concat_batches(&schema, &batches).unwrap());
    }

    #[test]
    fn batches_gathered_from_one_build_side_refer_to_its_buffers_once() {
        let schema = schema();
        // A build side of 64 batches, concatenated as a join indexes it.
        let parts: Vec<_> = (0..64).map(|i| names(&schema, i * 1000, 1000)).collect();
        let build = concat_batches(&schema, &parts).unwrap();
        let build_buffers = build.column(1).as_string_view().data_buffers().len();
        assert_eq!(build_buffers, 64);
        // 64 batches a probe gathered from it, of 10 rows each.
        let gathered: Vec<_> = (0..64u32)
            .map(|i| {
                let indices = UInt32Array::from_iter_values((0..10).map(|j| i * 1000 + j));
                let columns = build
                    .columns()
                    .iter()
                    .map(|column| take(column, &indices, None).unwrap())
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
            })
            .collect();
        // Plain concatenation refers to the build side's buffers once per batch.
        let plain = concat_batches(&schema, &gathered).unwrap();
        assert_eq!(
            plain.column(1).as_string_view().data_buffers().len(),
            64 * build_buffers
        );
        let batch = concat_build_batches(&schema, &gathered).unwrap();
        let name = batch.column(1).as_string_view();
        assert!(name.data_buffers().len() < build_buffers);
        assert_eq!(batch, plain);
    }

    #[test]
    fn inline_values_need_no_buffers() {
        let schema = schema();
        let short = |first: i32| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(first..first + 3)),
                    Arc::new(StringViewArray::from(vec![Some("a"), None, Some("bc")])),
                ],
            )
            .unwrap()
        };
        let batches = vec![short(0), short(3)];
        let batch = concat_build_batches(&schema, &batches).unwrap();
        assert_eq!(batch, concat_batches(&schema, &batches).unwrap());
        assert!(batch.column(1).as_string_view().data_buffers().is_empty());
    }
}
