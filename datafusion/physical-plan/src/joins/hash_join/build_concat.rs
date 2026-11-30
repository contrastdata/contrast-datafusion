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
//! A gathered string or binary view can retain a large build-side buffer for
//! only a few selected values. When a view column holds far less data than
//! its backing buffers, the join copies its selected values into compact
//! buffers once, before indexing the build side.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayDataBuilder, ArrayRef, AsArray, BooleanBufferBuilder, ByteView,
    GenericByteViewArray, GenericByteViewBuilder, MAX_INLINE_VIEW_LEN, make_array,
};
use arrow::buffer::{MutableBuffer, NullBuffer, ScalarBuffer};
use arrow::compute::{concat, concat_batches};
use arrow::datatypes::{BinaryViewType, ByteViewType, SchemaRef, StringViewType};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow_schema::DataType;
use datafusion_common::Result;

/// The batches concatenated into one, with the values of a view column that
/// holds much less than its buffers copied into buffers of its own.
pub(super) fn concat_build_batches<'a>(
    schema: &SchemaRef,
    batches: impl IntoIterator<Item = &'a RecordBatch> + Clone,
) -> Result<RecordBatch> {
    let batches: Vec<&RecordBatch> = batches.into_iter().collect();
    if !(0..schema.fields().len()).any(|index| compacts(schema, &batches, index)) {
        return Ok(concat_batches(schema, batches)?);
    }
    let columns = (0..schema.fields().len())
        .map(|index| concat_column(schema, &batches, index))
        .collect::<Result<Vec<ArrayRef>>>()?;
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

/// [`concat_build_batches`] on up to `threads` threads: each column on threads
/// of its own, and the rows of a fixed-width or view column split between them
/// (see [`concat_column_in_parts`]).
pub(super) fn concat_build_batches_in_parallel(
    schema: &SchemaRef,
    batches: &[&RecordBatch],
    threads: usize,
) -> Result<RecordBatch> {
    let rows = batches.iter().map(|batch| batch.num_rows()).sum();
    let fields = schema.fields().len();
    let per_column = (threads / fields.max(1)).max(1);
    let columns = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..fields)
            .map(|index| {
                scope.spawn(move || {
                    concat_column_in_parts(schema, batches, index, per_column)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| {
                thread
                    .join()
                    .expect("concatenating a build column panicked")
            })
            .collect::<Result<Vec<ArrayRef>>>()
    })?;
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns,
        &options,
    )?)
}

/// Column `index` of the batches, concatenated by `parts` threads, each of
/// which copies a run of the batches into its range of the column: the values
/// of a fixed-width column, or the views of a view column, whose buffers the
/// column shares, or copies of its values for a column that compacts them.
/// Other columns are concatenated on one thread.
fn concat_column_in_parts(
    schema: &SchemaRef,
    batches: &[&RecordBatch],
    index: usize,
    parts: usize,
) -> Result<ArrayRef> {
    let arrays: Vec<&dyn Array> = batches
        .iter()
        .map(|batch| batch.column(index).as_ref())
        .collect();
    let data_type = schema.field(index).data_type();
    if parts <= 1 || arrays.len() <= 1 {
        return concat_column(schema, batches, index);
    }
    let runs = runs(&arrays, parts);
    if let Some(width) = data_type.primitive_width() {
        return concat_fixed_width(&arrays, &runs, data_type, width);
    }
    let compact = compacts(schema, batches, index);
    Ok(match data_type {
        DataType::Utf8View => concat_views::<StringViewType>(&arrays, &runs, compact),
        DataType::BinaryView => concat_views::<BinaryViewType>(&arrays, &runs, compact),
        _ => return concat_column(schema, batches, index),
    })
}

/// `arrays` in at most `parts` runs of whole arrays of about as many rows each,
/// as the ranges of indices of their arrays.
fn runs(arrays: &[&dyn Array], parts: usize) -> Vec<std::ops::Range<usize>> {
    let rows: usize = arrays.iter().map(|array| array.len()).sum();
    let per_run = rows.div_ceil(parts).max(1);
    let mut runs = vec![];
    let (mut start, mut run_rows) = (0, 0);
    for (index, array) in arrays.iter().enumerate() {
        run_rows += array.len();
        if run_rows >= per_run {
            runs.push(start..index + 1);
            (start, run_rows) = (index + 1, 0);
        }
    }
    if start < arrays.len() {
        runs.push(start..arrays.len());
    }
    runs
}

/// The validity of `arrays` one after the other, if any has nulls.
fn concat_nulls(arrays: &[&dyn Array]) -> Option<NullBuffer> {
    if arrays.iter().all(|array| array.nulls().is_none()) {
        return None;
    }
    let rows = arrays.iter().map(|array| array.len()).sum();
    let mut valid = BooleanBufferBuilder::new(rows);
    for array in arrays {
        match array.nulls() {
            Some(nulls) => valid.append_buffer(nulls.inner()),
            None => valid.append_n(array.len(), true),
        }
    }
    Some(NullBuffer::new(valid.finish()))
}

/// Fixed-width `arrays` of values `width` bytes wide concatenated, each run
/// of `runs` copied by a thread of its own.
fn concat_fixed_width(
    arrays: &[&dyn Array],
    runs: &[std::ops::Range<usize>],
    data_type: &DataType,
    width: usize,
) -> Result<ArrayRef> {
    let rows: usize = arrays.iter().map(|array| array.len()).sum();
    let mut values = MutableBuffer::from_len_zeroed(rows * width);
    std::thread::scope(|scope| {
        let mut rest = values.as_slice_mut();
        for run in runs {
            let bytes =
                arrays[run.clone()].iter().map(|a| a.len()).sum::<usize>() * width;
            let (out, others) = std::mem::take(&mut rest).split_at_mut(bytes);
            rest = others;
            let run = &arrays[run.clone()];
            scope.spawn(move || {
                let mut at = 0;
                for array in run {
                    let data = array.to_data();
                    let from = data.offset() * width;
                    let len = array.len() * width;
                    out[at..at + len]
                        .copy_from_slice(&data.buffers()[0].as_slice()[from..from + len]);
                    at += len;
                }
            });
        }
    });
    let data = ArrayDataBuilder::new(data_type.clone())
        .len(rows)
        .add_buffer(values.into())
        .nulls(concat_nulls(arrays))
        .build()?;
    Ok(make_array(data))
}

/// View `arrays` concatenated, each run of `runs` by a thread of its own:
/// the views of a run of arrays point into their own buffers, which the
/// column shares, or, for a column that `compact`s, into copies of the run's
/// values that the thread makes.
fn concat_views<T: ByteViewType>(
    arrays: &[&dyn Array],
    runs: &[std::ops::Range<usize>],
    compact: bool,
) -> ArrayRef {
    // Each run's views, and the buffers they point into.
    let parts: Vec<Vec<GenericByteViewArray<T>>> = if compact {
        std::thread::scope(|scope| {
            let threads: Vec<_> = runs
                .iter()
                .map(|run| {
                    let run = &arrays[run.clone()];
                    scope.spawn(move || {
                        vec![copy_values::<T>(run).as_byte_view::<T>().clone()]
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("copying build values panicked"))
                .collect()
        })
    } else {
        runs.iter()
            .map(|run| {
                arrays[run.clone()]
                    .iter()
                    .map(|array| array.as_byte_view::<T>().clone())
                    .collect()
            })
            .collect()
    };
    let mut buffers = vec![];
    let mut first_buffers = vec![];
    for array in parts.iter().flatten() {
        first_buffers
            .push(u32::try_from(buffers.len()).expect("fewer than 2^32 buffers"));
        buffers.extend(array.data_buffers().iter().cloned());
    }
    let rows: usize = arrays.iter().map(|array| array.len()).sum();
    let mut views = vec![0u128; rows];
    std::thread::scope(|scope| {
        let mut rest = views.as_mut_slice();
        let mut first_buffers = first_buffers.as_slice();
        for part in &parts {
            let len = part.iter().map(|array| array.len()).sum();
            let (out, others) = std::mem::take(&mut rest).split_at_mut(len);
            rest = others;
            let (firsts, later) = first_buffers.split_at(part.len());
            first_buffers = later;
            scope.spawn(move || {
                let mut at = 0;
                for (array, &first) in part.iter().zip(firsts) {
                    for (out, &view) in out[at..].iter_mut().zip(array.views().iter()) {
                        *out = if (view as u32) > MAX_INLINE_VIEW_LEN {
                            let mut long = ByteView::from(view);
                            long.buffer_index += first;
                            long.as_u128()
                        } else {
                            view
                        };
                    }
                    at += array.len();
                }
            });
        }
    });
    let nulls = concat_nulls(arrays);
    // SAFETY: each view is one of the arrays' own, valid views, its buffer
    // index moved to where the concatenated buffers hold that buffer.
    Arc::new(unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            ScalarBuffer::from(views),
            buffers,
            nulls,
        )
    })
}

/// Whether column `index` is a view column that holds much less than its
/// buffers, whose values are copied rather than its views concatenated.
fn compacts(schema: &SchemaRef, batches: &[&RecordBatch], index: usize) -> bool {
    match schema.field(index).data_type() {
        DataType::Utf8View => is_sparse::<StringViewType>(batches.iter().copied(), index),
        DataType::BinaryView => {
            is_sparse::<BinaryViewType>(batches.iter().copied(), index)
        }
        _ => false,
    }
}

/// Column `index` of the batches, concatenated.
fn concat_column(
    schema: &SchemaRef,
    batches: &[&RecordBatch],
    index: usize,
) -> Result<ArrayRef> {
    let arrays: Vec<&dyn Array> = batches
        .iter()
        .map(|batch| batch.column(index).as_ref())
        .collect();
    if !compacts(schema, batches, index) {
        return Ok(concat(&arrays)?);
    }
    Ok(match schema.field(index).data_type() {
        DataType::Utf8View => copy_values::<StringViewType>(&arrays),
        _ => copy_values::<BinaryViewType>(&arrays),
    })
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
    fn columns_concatenated_in_parallel_are_those_concatenated_in_turn() {
        let schema = schema();
        let parts: Vec<_> = (0..16).map(|i| names(&schema, i * 50, 50)).collect();
        let gathered: Vec<_> = parts
            .iter()
            .map(|part| {
                let indices = UInt32Array::from(vec![0, 7, 49]);
                let columns = part
                    .columns()
                    .iter()
                    .map(|column| take(column.as_ref(), &indices, None).unwrap())
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
            })
            .collect();
        // Slices, and short names that views hold inline beside long ones.
        let sliced: Vec<_> = parts.iter().map(|part| part.slice(3, 40)).collect();
        let nullable = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let mixed: Vec<_> = (0..9)
            .map(|i| {
                let names =
                    StringViewArray::from_iter((0..30).map(|j| match (i + j) % 4 {
                        0 => None,
                        1 => Some("short".to_string()),
                        _ => Some(format!("a name too long to inline {i} {j}")),
                    }));
                let ids =
                    Int32Array::from_iter((0..30).map(|j| (j % 5 != 0).then_some(j)));
                RecordBatch::try_new(
                    Arc::clone(&nullable),
                    vec![Arc::new(ids), Arc::new(names)],
                )
                .unwrap()
            })
            .collect();
        for batches in [&parts, &gathered, &sliced, &mixed] {
            let schema = batches[0].schema();
            let refs: Vec<&RecordBatch> = batches.iter().collect();
            let serial = concat_build_batches(&schema, batches).unwrap();
            for threads in [1, 2, 3, 8, 64] {
                assert_eq!(
                    concat_build_batches_in_parallel(&schema, &refs, threads).unwrap(),
                    serial,
                    "{threads} threads"
                );
            }
        }
        let empty = Arc::new(Schema::empty());
        let rows = RecordBatch::try_new_with_options(
            Arc::clone(&empty),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(3)),
        )
        .unwrap();
        let joined =
            concat_build_batches_in_parallel(&empty, &[&rows, &rows], 4).unwrap();
        assert_eq!(joined.num_rows(), 6);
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
    fn sparse_gathers_retain_only_a_fraction_of_the_build_payload() {
        let schema = schema();
        // A build side of 64 batches, concatenated as a join indexes it.
        let parts: Vec<_> = (0..64).map(|i| names(&schema, i * 1000, 1000)).collect();
        let build = concat_batches(&schema, &parts).unwrap();
        let build_buffers = build.column(1).as_string_view().data_buffers();
        assert_eq!(build_buffers.len(), parts.len());
        // 64 batches a probe gathered from it, of 10 rows each.
        let gathered: Vec<_> = (0..64u32)
            .map(|i| {
                let indices =
                    UInt32Array::from_iter_values((0..10).map(|j| i * 1000 + j));
                let columns = build
                    .columns()
                    .iter()
                    .map(|column| take(column, &indices, None).unwrap())
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
            })
            .collect();
        let batch = concat_build_batches(&schema, &gathered).unwrap();
        let name = batch.column(1).as_string_view();
        let retained: usize = name.data_buffers().iter().map(|b| b.capacity()).sum();
        let original: usize = build_buffers.iter().map(|b| b.capacity()).sum();
        assert!(name.data_buffers().len() < build_buffers.len());
        // Each gather selected only ten of its source buffer's thousand values.
        assert!(retained < original / 10);
        assert_eq!(batch, concat_batches(&schema, &gathered).unwrap());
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
