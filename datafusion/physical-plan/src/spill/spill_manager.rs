// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Define the `SpillManager` struct, which is responsible for reading and writing `RecordBatch`es to raw files based on the provided configurations.

use super::{SpillReaderStream, in_progress_spill_file::InProgressSpillFile};
use crate::coop::cooperative;
use crate::{common::spawn_buffered, metrics::SpillMetrics};
use arrow::array::ArrayData;
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::{DataFusionError, Result, config::SpillCompression};
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::runtime_env::RuntimeEnv;
use datafusion_execution::spill_file::SpillFile;
use log::debug;
use std::borrow::Borrow;
use std::collections::HashSet;
use std::sync::Arc;

/// The `SpillManager` is responsible for the following tasks:
/// - Reading and writing `RecordBatch`es to raw files based on the provided configurations.
/// - Updating the associated metrics.
///
/// Note: The caller (external operators such as `SortExec`) is responsible for interpreting the spilled files.
/// For example, all records within the same spill file are ordered according to a specific order.
#[derive(Debug, Clone)]
pub struct SpillManager {
    env: Arc<RuntimeEnv>,
    pub(crate) metrics: SpillMetrics,
    schema: SchemaRef,
    /// Number of batches to buffer in memory during disk reads
    batch_read_buffer_capacity: usize,
    /// general-purpose compression options
    pub(crate) compression: SpillCompression,
}

impl SpillManager {
    pub fn new(env: Arc<RuntimeEnv>, metrics: SpillMetrics, schema: SchemaRef) -> Self {
        Self {
            env,
            metrics,
            schema,
            batch_read_buffer_capacity: 2,
            compression: SpillCompression::default(),
        }
    }

    pub fn with_batch_read_buffer_capacity(
        mut self,
        batch_read_buffer_capacity: usize,
    ) -> Self {
        self.batch_read_buffer_capacity = batch_read_buffer_capacity;
        self
    }

    pub fn with_compression_type(mut self, spill_compression: SpillCompression) -> Self {
        self.compression = spill_compression;
        self
    }

    /// Returns the schema for batches managed by this SpillManager
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub(crate) fn env(&self) -> &RuntimeEnv {
        &self.env
    }

    /// Creates a temporary file for in-progress operations, returning an error
    /// message if file creation fails. The file can be used to append batches
    /// incrementally and then finish the file when done.
    pub fn create_in_progress_file(
        &self,
        request_msg: &str,
    ) -> Result<InProgressSpillFile> {
        let temp_file = self.env.disk_manager.create_tmp_file(request_msg)?;
        Ok(InProgressSpillFile::new(Arc::new(self.clone()), temp_file))
    }

    /// Spill input `batches` into a single file in a atomic operation. If it is
    /// intended to incrementally write in-memory batches into the same spill file,
    /// use [`Self::create_in_progress_file`] instead.
    /// None is returned if no batches are spilled.
    ///
    /// # Errors
    /// - Returns an error if spilling would exceed the disk usage limit configured
    ///   by `max_temp_directory_size` in `DiskManager`
    pub fn spill_record_batch_and_finish(
        &self,
        batches: &[RecordBatch],
        request_msg: &str,
    ) -> Result<Option<Arc<dyn SpillFile>>> {
        let mut in_progress_file = self.create_in_progress_file(request_msg)?;

        for batch in batches {
            in_progress_file.append_batch(batch)?;
        }

        in_progress_file.finish()
    }

    /// Spill an iterator of `RecordBatch`es to disk and return the spill file and the size of the largest batch in memory
    /// Note that this expects the caller to provide *non-sliced* batches, so the memory calculation of each batch is accurate.
    pub(crate) fn spill_record_batch_iter_and_return_max_batch_memory(
        &self,
        mut iter: impl Iterator<Item = Result<impl Borrow<RecordBatch>>>,
        request_description: &str,
    ) -> Result<Option<(Arc<dyn SpillFile>, usize)>> {
        let mut in_progress_file = self.create_in_progress_file(request_description)?;

        let mut max_record_batch_size = 0;

        iter.try_for_each(|batch| {
            let batch = batch?;
            let borrowed = batch.borrow();
            if borrowed.num_rows() == 0 {
                return Ok(());
            }
            let gc_sliced_size = in_progress_file.append_batch(borrowed)?;
            max_record_batch_size = max_record_batch_size.max(gc_sliced_size);
            Result::<_, DataFusionError>::Ok(())
        })?;

        let file = in_progress_file.finish()?;

        Ok(file.map(|f| (f, max_record_batch_size)))
    }

    /// Spill a stream of `RecordBatch`es and return the file, maximum batch memory,
    /// and maximum batch row count.
    pub(crate) async fn spill_record_batch_stream_and_return_max_batch_stats(
        &self,
        stream: &mut SendableRecordBatchStream,
        request_description: &str,
    ) -> Result<Option<(Arc<dyn SpillFile>, usize, usize)>> {
        use futures::StreamExt;

        let mut in_progress_file = self.create_in_progress_file(request_description)?;

        let result = async {
            let mut max_record_batch_size = 0;
            let mut max_batch_rows = 0;

            while let Some(batch) = stream.next().await {
                let batch = batch?;
                let gc_sliced_size = in_progress_file.append_batch_async(&batch).await?;

                max_record_batch_size = max_record_batch_size.max(gc_sliced_size);
                max_batch_rows = max_batch_rows.max(batch.num_rows());
            }

            let file = in_progress_file.finish_async().await?;

            Ok(file.map(|f| (f, max_record_batch_size, max_batch_rows)))
        }
        .await;

        if result.is_err()
            && let Err(error) = in_progress_file.abort_async().await
        {
            debug!("Failed to abort in-progress stream spill: {error}");
        }

        result
    }

    /// Reads a spill file as a stream. The file must be created by the current
    /// `SpillManager`; otherwise an error will be returned.
    ///
    /// Output is produced in FIFO order: the batch appended first is read first.
    ///
    /// # Arg `max_record_batch_memory`
    ///
    /// Most callers should pass `None`. This is mainly useful for the
    /// memory-limited sort-preserving merge path.
    ///
    /// When provided, this value is used only as a validation hint. If a
    /// decoded batch exceeds this threshold, a debug-level log message is
    /// emitted.
    ///
    /// That path uses the maximum spilled batch size to conservatively estimate
    /// the merge degree when merging multiple sorted runs.
    pub fn read_spill_as_stream(
        &self,
        spill_file_path: Arc<dyn SpillFile>,
        max_record_batch_memory: Option<usize>,
    ) -> Result<SendableRecordBatchStream> {
        let stream = Box::pin(cooperative(SpillReaderStream::new(
            Arc::clone(&self.schema),
            spill_file_path,
            max_record_batch_memory,
        )?));

        Ok(spawn_buffered(stream, self.batch_read_buffer_capacity))
    }

    /// Same as `read_spill_as_stream`, but without buffering.
    pub fn read_spill_as_stream_unbuffered(
        &self,
        spill_file_path: Arc<dyn SpillFile>,
        max_record_batch_memory: Option<usize>,
    ) -> Result<SendableRecordBatchStream> {
        let bytes = match max_record_batch_memory {
            Some(maximum) => spill_file_path.read_stream_with_capacity(maximum)?,
            None => spill_file_path.read_stream()?,
        };
        Ok(Box::pin(cooperative(SpillReaderStream::with_stream(
            Arc::clone(&self.schema),
            spill_file_path,
            max_record_batch_memory,
            bytes,
        )?)))
    }
}

pub(crate) trait GetSlicedSize {
    /// Returns the size of the `RecordBatch` when sliced: about what it takes once written to
    /// a spill file and read back.
    ///
    /// Each data buffer of the view arrays counts once and in full, by its own length, however
    /// little of it the views use: call `gc_view_arrays()` first to count only what they use.
    fn get_sliced_size(&self) -> Result<usize>;
}

impl GetSlicedSize for RecordBatch {
    fn get_sliced_size(&self) -> Result<usize> {
        let mut counted = HashSet::new();
        let mut total = 0;
        for array in self.columns() {
            let data = array.to_data();
            let mut views = ViewBuffers::default();
            views.add(&data, &mut counted);
            total += data.get_slice_memory_size()? - views.allocated + views.held;
        }
        Ok(total)
    }
}

/// The data buffers of the view arrays in an array.
///
/// [`ArrayData::get_slice_memory_size`] counts each at the capacity of the allocation it lies
/// in. A batch read from a spill file is a single allocation, which it so counts for every
/// buffer of every view column: the batch seems many times as large as it is, and no smaller
/// once it is split.
#[derive(Default)]
struct ViewBuffers {
    /// What `get_slice_memory_size` counts for them.
    allocated: usize,
    /// The bytes of those not in `counted` before.
    held: usize,
}

impl ViewBuffers {
    fn add(&mut self, data: &ArrayData, counted: &mut HashSet<(*const u8, usize)>) {
        if matches!(data.data_type(), DataType::Utf8View | DataType::BinaryView) {
            // The first buffer holds the views.
            for buffer in &data.buffers()[1..] {
                self.allocated += buffer.capacity();
                if counted.insert((buffer.as_ptr(), buffer.len())) {
                    self.held += buffer.len();
                }
            }
        }
        for child in data.child_data() {
            self.add(child, counted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpillManager;
    use crate::common::collect;
    use crate::metrics::{ExecutionPlanMetricsSet, SpillMetrics};
    use crate::spill::{get_record_batch_memory_size, spill_manager::GetSlicedSize};
    use crate::stream::RecordBatchStreamAdapter;
    use arrow::compute::concat_batches;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::{
        array::{ArrayRef, Int32Array, StringArray, StringViewArray},
        record_batch::RecordBatch,
    };
    use async_trait::async_trait;
    use bytes::Bytes;
    use datafusion_common::{DataFusionError, Result, not_impl_err};
    use datafusion_execution::disk_manager::DiskManagerBuilder;
    use datafusion_execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
    use datafusion_execution::{
        AsyncSpillWriter, SendableRecordBatchStream, SpillFile, SpillWriter,
        TempFileFactory,
    };
    use futures::Stream;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct AbortTrackingTempFileFactory {
        abort_count: Arc<AtomicUsize>,
    }

    impl TempFileFactory for AbortTrackingTempFileFactory {
        fn create_temp_file(&self, _description: &str) -> Result<Arc<dyn SpillFile>> {
            Ok(Arc::new(AbortTrackingSpillFile {
                abort_count: Arc::clone(&self.abort_count),
            }))
        }
    }

    struct AbortTrackingSpillFile {
        abort_count: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl SpillFile for AbortTrackingSpillFile {
        fn path(&self) -> Option<&Path> {
            None
        }

        fn size(&self) -> Option<u64> {
            Some(0)
        }

        fn read_stream(
            &self,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>> {
            Ok(Box::pin(futures::stream::empty()))
        }

        fn open_writer(&self) -> Result<Box<dyn SpillWriter>> {
            not_impl_err!("test backend only supports asynchronous writes")
        }

        async fn open_async_writer(&self) -> Result<Box<dyn AsyncSpillWriter>> {
            Ok(Box::new(AbortTrackingWriter {
                abort_count: Arc::clone(&self.abort_count),
            }))
        }
    }

    struct AbortTrackingWriter {
        abort_count: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl AsyncSpillWriter for AbortTrackingWriter {
        async fn write_all(&mut self, _data: Bytes) -> Result<()> {
            Ok(())
        }

        async fn finish(&mut self) -> Result<()> {
            Ok(())
        }

        async fn abort(&mut self) -> Result<()> {
            self.abort_count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    fn build_test_spill_manager(
        env: Arc<RuntimeEnv>,
        schema: Arc<Schema>,
    ) -> SpillManager {
        let metrics = SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        SpillManager::new(env, metrics, schema)
    }

    fn build_writer_batch(schema: Arc<Schema>) -> Result<RecordBatch> {
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .map_err(Into::into)
    }

    #[tokio::test]
    async fn test_read_spill_as_stream_from_another_spill_manager_same_schema()
    -> Result<()> {
        let env = Arc::new(RuntimeEnv::default());
        let writer_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        let reader_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, false),
        ]));

        let writer =
            build_test_spill_manager(Arc::clone(&env), Arc::clone(&writer_schema));
        let reader = build_test_spill_manager(env, Arc::clone(&reader_schema));
        let written_batch = build_writer_batch(Arc::clone(&writer_schema))?;

        let spill_file = writer
            .spill_record_batch_and_finish(
                std::slice::from_ref(&written_batch),
                "writer",
            )?
            .unwrap();

        // Same-schema reads through a different SpillManager currently pass
        // because only schema compatibility is validated. This is not a
        // supported usage pattern.
        let stream = reader.read_spill_as_stream(spill_file, None)?;
        assert_eq!(stream.schema(), reader_schema);

        let batches = collect(stream).await?;
        assert_eq!(batches, vec![written_batch]);

        Ok(())
    }

    #[tokio::test]
    async fn test_read_spill_as_stream_from_another_spill_manager_different_schema()
    -> Result<()> {
        let env = Arc::new(RuntimeEnv::default());
        let writer_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        let reader_schema = Arc::new(Schema::new(vec![
            Field::new("other_id", DataType::Int32, true),
            Field::new("other_value", DataType::Utf8, true),
        ]));

        let writer =
            build_test_spill_manager(Arc::clone(&env), Arc::clone(&writer_schema));
        let reader = build_test_spill_manager(env, Arc::clone(&reader_schema));
        let written_batch = build_writer_batch(Arc::clone(&writer_schema))?;

        let spill_file = writer
            .spill_record_batch_and_finish(
                std::slice::from_ref(&written_batch),
                "writer",
            )?
            .unwrap();

        let stream = reader.read_spill_as_stream(spill_file, None)?;
        let err = collect(stream)
            .await
            .expect_err("schema mismatch should fail fast");
        let err = err.to_string();
        assert!(err.contains("Spill file schema mismatch"));
        assert!(err.contains("expected"));
        assert!(err.contains("got"));

        Ok(())
    }

    #[tokio::test]
    async fn test_stream_spill_aborts_after_input_error() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        let abort_count = Arc::new(AtomicUsize::new(0));
        let disk_manager_builder = DiskManagerBuilder::default().with_temp_file_factory(
            Arc::new(AbortTrackingTempFileFactory {
                abort_count: Arc::clone(&abort_count),
            }),
        );
        let env = RuntimeEnvBuilder::new()
            .with_disk_manager_builder(disk_manager_builder)
            .build_arc()?;
        let manager = build_test_spill_manager(env, Arc::clone(&schema));
        let batch = build_writer_batch(Arc::clone(&schema))?;
        let input = futures::stream::iter(vec![
            Ok(batch),
            Err(DataFusionError::Execution(
                "injected input stream failure".to_string(),
            )),
        ]);
        let mut stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, input));

        let error = manager
            .spill_record_batch_stream_and_return_max_batch_stats(
                &mut stream,
                "abort-test",
            )
            .await
            .err()
            .expect("the injected stream error should be returned");

        assert!(error.to_string().contains("injected input stream failure"));
        assert_eq!(abort_count.load(Ordering::Relaxed), 1);
        Ok(())
    }

    /// Six columns of strings too long to be inlined in their views.
    fn string_view_batch(rows: usize) -> RecordBatch {
        let columns = (0..6).map(|column| {
            let strings = (0..rows).map(|row| format!("column {column}, row {row:08}"));
            let array: ArrayRef = Arc::new(StringViewArray::from_iter_values(strings));
            (format!("c{column}"), array)
        });
        RecordBatch::try_from_iter(columns).unwrap()
    }

    /// A batch read from a spill file is one allocation, which counts once and not for each
    /// buffer in it, and each half of the batch written again counts as half.
    #[tokio::test]
    async fn sliced_size_of_a_batch_read_back_is_what_was_written() -> Result<()> {
        let batch = string_view_batch(8192);
        let manager = SpillManager::new(
            Arc::new(RuntimeEnv::default()),
            SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            batch.schema(),
        );
        let spill = |batches: Vec<RecordBatch>| {
            manager
                .spill_record_batch_iter_and_return_max_batch_memory(
                    batches.into_iter().map(Ok::<_, DataFusionError>),
                    "Test",
                )
                .map(|run| run.unwrap())
        };

        let (file, written) = spill(vec![batch])?;
        let read = collect(manager.read_spill_as_stream(file, Some(written))?).await?;
        let read = &read[0];
        let held = get_record_batch_memory_size(read);
        let sliced = read.get_sliced_size()?;
        assert!(
            sliced.abs_diff(held) < held / 10,
            "{sliced} bytes counted for {held} held"
        );

        let half = read.num_rows() / 2;
        let halves = vec![read.slice(0, half), read.slice(half, half)];
        let (_, written_halves) = spill(halves)?;
        assert!(
            written_halves < written * 6 / 10,
            "a half counts {written_halves} bytes, the whole {written}"
        );
        Ok(())
    }

    /// `concat` lists a buffer that its inputs share once for each of them.
    #[test]
    fn sliced_size_counts_a_repeated_view_buffer_once() -> Result<()> {
        let batch = string_view_batch(1024);
        let twice = concat_batches(&batch.schema(), [&batch, &batch])?;
        let views = 6 * 1024 * size_of::<u128>();
        assert_eq!(twice.get_sliced_size()?, batch.get_sliced_size()? + views);
        Ok(())
    }

    #[test]
    fn check_sliced_size_for_string_view_array() -> Result<()> {
        let array_length = 50;
        let short_len = 8;
        let long_len = 25;

        // Build StringViewArray that includes both inline strings and non inlined strings
        let strings: Vec<String> = (0..array_length)
            .map(|i| {
                if i % 2 == 0 {
                    "a".repeat(short_len)
                } else {
                    "b".repeat(long_len)
                }
            })
            .collect();

        let string_array = StringViewArray::from(strings);
        let array_ref: ArrayRef = Arc::new(string_array);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "strings",
                DataType::Utf8View,
                false,
            )])),
            vec![array_ref],
        )
        .unwrap();

        // The views, and the bytes of the long strings without the spare capacity
        // of the buffer that holds them
        let views = array_length * size_of::<u128>();
        let long_strings = array_length / 2 * long_len;
        assert_eq!(batch.get_sliced_size()?, views + long_strings);
        assert!(batch.get_sliced_size()? <= get_record_batch_memory_size(&batch));

        // Slice the batch into half
        let half_batch = batch.slice(0, array_length / 2);
        // Now sliced_size is smaller because the views buffer is sliced
        assert!(
            half_batch.get_sliced_size().unwrap()
                < get_record_batch_memory_size(&half_batch)
        );
        // Slicing keeps the data buffers, so only the views are fewer
        assert_eq!(half_batch.get_sliced_size()?, views / 2 + long_strings);

        Ok(())
    }
}
