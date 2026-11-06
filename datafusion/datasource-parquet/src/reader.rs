// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ParquetFileReaderFactory`] and [`DefaultParquetFileReaderFactory`] for
//! low level control of parquet file readers

use crate::ParquetFileMetrics;
use crate::metadata::DFParquetMetadata;
use arrow::datatypes::SchemaRef;
use bytes::Bytes;
use datafusion_common::HashMap;
use datafusion_datasource::PartitionedFile;
use datafusion_execution::cache::cache_manager::FileMetadata;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaData;
use parquet::schema::types::SchemaDescriptor;
use std::any::Any;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

/// Derives a file's Arrow schema from its physical Parquet schema during opening.
///
/// Install with [`ParquetSource::with_schema_provider`](crate::source::ParquetSource::with_schema_provider).
/// This runs after the footer is loaded, before Arrow schema inference or filter
/// preparation, so files may have different nested layouts without loading their
/// footers during planning. The original Parquet metadata is retained.
pub trait ParquetFileSchemaProvider: Debug + Send + Sync + 'static {
    /// Return the complete Arrow schema for the physical file, excluding partition
    /// and virtual columns. It must be compatible with the Parquet schema under
    /// [`ArrowReaderOptions::with_schema`], which also ignores advisory `ARROW:schema`
    /// metadata. Errors fail the file open.
    ///
    /// An explicit [`PartitionedFile::arrow_schema`] takes precedence and skips
    /// this call. Existing table-schema and INT96 coercions are applied afterwards.
    fn schema(
        &self,
        parquet_schema: &SchemaDescriptor,
    ) -> datafusion_common::Result<SchemaRef>;
}

/// Interface for reading Apache Parquet files.
///
/// The combined implementations of [`ParquetFileReaderFactory`] and
/// [`AsyncFileReader`] can be used to provide custom data access operations
/// such as pre-cached metadata, I/O coalescing, etc.
///
/// See [`DefaultParquetFileReaderFactory`] for a simple implementation.
pub trait ParquetFileReaderFactory: Debug + Send + Sync + 'static {
    /// Provides an `AsyncFileReader` for reading data from a parquet file specified
    ///
    /// # Notes
    ///
    /// If the resulting [`AsyncFileReader`]  returns `ParquetMetaData` without
    /// page index information, the reader will load it on demand. Thus it is important
    /// to ensure that the returned `ParquetMetaData` has the necessary information
    /// if you wish to avoid a subsequent I/O
    ///
    /// # Arguments
    /// * partition_index - Index of the partition (for reporting metrics)
    /// * file - The file to be read
    /// * metadata_size_hint - If specified, the first IO reads this many bytes from the footer
    /// * metrics - Execution metrics
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>>;
}

/// Default implementation of [`ParquetFileReaderFactory`]
///
/// This implementation:
/// 1. Reads parquet directly from an underlying [`ObjectStore`] instance.
/// 2. Reads the footer and page metadata on demand.
/// 3. Does not cache metadata or coalesce I/O operations.
#[derive(Debug)]
pub struct DefaultParquetFileReaderFactory {
    store: Arc<dyn ObjectStore>,
}

impl DefaultParquetFileReaderFactory {
    /// Create a new `DefaultParquetFileReaderFactory`.
    pub fn new(store: Arc<dyn ObjectStore>) -> Self {
        Self { store }
    }
}

impl ParquetFileReaderFactory for DefaultParquetFileReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        let file_metrics = ParquetFileMetrics::new(
            partition_index,
            partitioned_file.object_meta.location.as_ref(),
            metrics,
        );

        let reader = ParquetFileReader::new(
            file_metrics,
            Arc::clone(&self.store),
            partitioned_file,
        )
        .with_metadata_hint(metadata_size_hint);
        Ok(Box::new(reader))
    }
}

/// Implementation of [`ParquetFileReaderFactory`] supporting the caching of footer and page
/// metadata. Reads and updates the [`FileMetadataCache`] with the [`ParquetMetaData`] data.
///
/// [`ParquetFileReader::get_metadata`] forwards the [`parquet::file::metadata::PageIndexPolicy`] from
/// [`ArrowReaderOptions`] to [`DFParquetMetadata::fetch_metadata`], so callers such as the
/// parquet opener can skip page-index I/O during the initial metadata load.
#[derive(Debug)]
pub struct CachedParquetFileReaderFactory {
    store: Arc<dyn ObjectStore>,
    metadata_cache: Arc<FileMetadataCache>,
    readahead_row_groups: usize,
    readahead_alignment: u64,
}

impl CachedParquetFileReaderFactory {
    pub fn new(
        store: Arc<dyn ObjectStore>,
        metadata_cache: Arc<FileMetadataCache>,
    ) -> Self {
        Self {
            store,
            metadata_cache,
            readahead_row_groups: 0,
            readahead_alignment: 0,
        }
    }

    /// Requests the column chunks of up to `row_groups` later row groups of the file range
    /// while the decoder works on the current one: once a row group's column chunk is read
    /// whole, the same column of the following row groups is requested too, and the results
    /// are dropped.
    ///
    /// This overlaps object store latency with decoding, and only helps when `store` keeps
    /// what it reads (a cache layer that also coalesces concurrent requests for the same
    /// bytes), since the decoder requests the same ranges again.
    pub fn with_readahead(mut self, row_groups: usize) -> Self {
        self.readahead_row_groups = row_groups;
        self
    }

    /// Splits each request ahead at multiples of `bytes`, so that a store that caches aligned
    /// blocks of that size serves every piece from one block, without assembling a copy of the
    /// range that the reader would only drop. 0 (the default) does not split.
    pub fn with_readahead_alignment(mut self, bytes: u64) -> Self {
        self.readahead_alignment = bytes;
        self
    }
}

impl ParquetFileReaderFactory for CachedParquetFileReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        let file_metrics = ParquetFileMetrics::new(
            partition_index,
            partitioned_file.object_meta.location.as_ref(),
            metrics,
        );

        let mut reader = ParquetFileReader::new(
            file_metrics,
            Arc::clone(&self.store),
            partitioned_file,
        )
        .with_metadata_hint(metadata_size_hint)
        .with_metadata_cache(Some(Arc::clone(&self.metadata_cache)));
        if self.readahead_row_groups > 0 {
            reader.readahead = Some(Readahead::new(
                self.readahead_row_groups,
                self.readahead_alignment,
            ));
        }

        Ok(Box::new(reader))
    }
}

/// Implements [`AsyncFileReader`] for a parquet file in object storage.
///
/// This implementation reads data directly from the underlying [`ObjectStore`]
/// on demand, as required, tracking the number of bytes read.
///
/// When configured via [`Self::with_metadata_cache`], [`Self::get_metadata`]
/// reads footer and page metadata from the cache when available and populates
/// the cache otherwise. Without a cache, metadata is fetched fresh on every call.
///
/// # Notes
///
/// This implementation does not coalesce I/O operations or cache bytes. Such
/// optimizations can be done either at the object store level or by providing
/// a custom implementation of [`ParquetFileReaderFactory`].
pub struct ParquetFileReader {
    file_metrics: ParquetFileMetrics,
    store: Arc<dyn ObjectStore>,
    partitioned_file: PartitionedFile,
    metadata_cache: Option<Arc<FileMetadataCache>>,
    metadata_size_hint: Option<usize>,
    readahead: Option<Readahead>,
}

/// Read-ahead state of one [`ParquetFileReader`].
struct Readahead {
    row_groups: usize,
    /// Requests are split at multiples of this many bytes; 0 does not split.
    alignment: u64,
    /// Requests in flight; dropping the reader cancels them.
    requests: tokio::task::JoinSet<()>,
    /// Column chunks by start offset: (row group, column, end offset), once metadata is known.
    chunks: Option<HashMap<u64, (usize, usize, u64)>>,
    metadata: Option<Arc<ParquetMetaData>>,
    /// Row groups at or below this index have been requested (by the decoder or ahead).
    requested_through: Option<usize>,
}

/// `ranges` split at multiples of `alignment`, which 0 leaves whole.
fn split_at_multiples(ranges: Vec<Range<u64>>, alignment: u64) -> Vec<Range<u64>> {
    if alignment == 0 {
        return ranges;
    }
    let mut pieces = Vec::with_capacity(ranges.len());
    for range in ranges {
        let mut start = range.start;
        while start < range.end {
            let end = ((start / alignment + 1) * alignment).min(range.end);
            pieces.push(start..end);
            start = end;
        }
    }
    pieces
}

impl Readahead {
    fn new(row_groups: usize, alignment: u64) -> Self {
        Self {
            row_groups,
            alignment,
            requests: tokio::task::JoinSet::new(),
            chunks: None,
            metadata: None,
            requested_through: None,
        }
    }

    fn set_metadata(&mut self, metadata: &Arc<ParquetMetaData>) {
        let mut chunks = HashMap::new();
        for (rg, row_group) in metadata.row_groups().iter().enumerate() {
            for (col, column) in row_group.columns().iter().enumerate() {
                let (start, length) = column.byte_range();
                chunks.insert(start, (rg, col, start + length));
            }
        }
        self.chunks = Some(chunks);
        self.metadata = Some(Arc::clone(metadata));
    }

    /// The byte ranges to request ahead of a read of `ranges`, restricted to row groups that
    /// start within `file_range`.
    fn ahead(
        &mut self,
        ranges: &[Range<u64>],
        file_range: &Range<u64>,
    ) -> Vec<Range<u64>> {
        let (Some(chunks), Some(metadata)) = (&self.chunks, &self.metadata) else {
            return vec![];
        };
        // Columns this read takes whole, and the latest row group it touches.
        let mut columns = vec![];
        let mut current = None;
        for range in ranges {
            if let Some(&(rg, col, end)) = chunks.get(&range.start)
                && end == range.end
            {
                columns.push(col);
                current = current.max(Some(rg));
            }
        }
        let Some(current) = current else {
            return vec![];
        };
        let first = self.requested_through.map_or(current, |r| r.max(current)) + 1;
        let last =
            (current + self.row_groups).min(metadata.num_row_groups().saturating_sub(1));
        self.requested_through = self.requested_through.max(Some(current));
        let mut ahead = vec![];
        for rg in first..=last {
            let row_group = metadata.row_group(rg);
            let column = row_group.column(0);
            let start = column
                .dictionary_page_offset()
                .unwrap_or_else(|| column.data_page_offset())
                as u64;
            // The row group belongs to another file range: so do the ones after it.
            if !file_range.contains(&start) {
                break;
            }
            for &col in &columns {
                let (start, length) = row_group.column(col).byte_range();
                ahead.push(start..start + length);
            }
            self.requested_through = Some(rg);
        }
        ahead
    }
}

impl ParquetFileReader {
    /// Create a new `ParquetFileReader`.
    ///
    /// By default the reader has no [`FileMetadataCache`] and no metadata
    /// size hint, so metadata is fetched fresh on every call (as
    /// [`DefaultParquetFileReaderFactory`] does). Use
    /// [`Self::with_metadata_cache`] to read and populate a cache (as
    /// [`CachedParquetFileReaderFactory`] does), and
    /// [`Self::with_metadata_hint`] to set the size hint.
    pub(crate) fn new(
        file_metrics: ParquetFileMetrics,
        store: Arc<dyn ObjectStore>,
        partitioned_file: PartitionedFile,
    ) -> Self {
        Self {
            file_metrics,
            store,
            partitioned_file,
            metadata_cache: None,
            metadata_size_hint: None,
            readahead: None,
        }
    }

    /// Returns the metrics tracked while reading this file.
    pub fn file_metrics(&self) -> &ParquetFileMetrics {
        &self.file_metrics
    }

    /// Returns the file this reader is reading.
    pub fn partitioned_file(&self) -> &PartitionedFile {
        &self.partitioned_file
    }

    /// Set the [`FileMetadataCache`] for this reader
    pub fn with_metadata_cache(
        mut self,
        metadata_cache: Option<Arc<FileMetadataCache>>,
    ) -> Self {
        self.metadata_cache = metadata_cache;
        self
    }

    /// Set the metadata size hint for this reader.
    ///
    /// See [`DFParquetMetadata::with_metadata_size_hint`] for more details.
    pub fn with_metadata_hint(mut self, metadata_size_hint: Option<usize>) -> Self {
        self.metadata_size_hint = metadata_size_hint;
        self
    }
}

impl AsyncFileReader for ParquetFileReader {
    fn get_bytes(
        &mut self,
        range: Range<u64>,
    ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let bytes_scanned = range.end - range.start;
        self.file_metrics.bytes_scanned.add(bytes_scanned as usize);
        self.store
            .get_range(&self.partitioned_file.object_meta.location, range)
            .map_err(|e| ParquetError::External(Box::new(e)))
            .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>>
    where
        Self: Send,
    {
        let total: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.file_metrics.bytes_scanned.add(total as usize);
        if let Some(readahead) = &mut self.readahead {
            let file_range = self
                .partitioned_file
                .range
                .as_ref()
                .map(|r| r.start as u64..r.end as u64)
                .unwrap_or(0..self.partitioned_file.object_meta.size);
            let ahead = split_at_multiples(
                readahead.ahead(&ranges, &file_range),
                readahead.alignment,
            );
            if !ahead.is_empty() {
                let bytes: u64 = ahead.iter().map(|r| r.end - r.start).sum();
                self.file_metrics.bytes_prefetched.add(bytes as usize);
                let store = Arc::clone(&self.store);
                let location = self.partitioned_file.object_meta.location.clone();
                while readahead.requests.try_join_next().is_some() {}
                // The store keeps the bytes for the decoder's later read of them.
                readahead.requests.spawn(async move {
                    if let Err(e) = store.get_ranges(&location, &ahead).await {
                        log::debug!("read-ahead of {location} failed: {e}");
                    }
                });
            }
        }
        async move {
            self.store
                .get_ranges(&self.partitioned_file.object_meta.location, &ranges)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        let object_meta = self.partitioned_file.object_meta.clone();
        let metadata_cache = self.metadata_cache.clone();

        async move {
            let metadata = self
                .fetch_metadata(object_meta, metadata_cache, options)
                .await?;
            if let Some(readahead) = &mut self.readahead {
                readahead.set_metadata(&metadata);
            }
            Ok(metadata)
        }
        .boxed()
    }
}

impl ParquetFileReader {
    async fn fetch_metadata(
        &self,
        object_meta: object_store::ObjectMeta,
        metadata_cache: Option<Arc<FileMetadataCache>>,
        options: Option<&ArrowReaderOptions>,
    ) -> parquet::errors::Result<Arc<ParquetMetaData>> {
        #[cfg(feature = "parquet_encryption")]
        let file_decryption_properties = options
            .and_then(|o| o.file_decryption_properties())
            .map(Arc::clone);

        #[cfg(not(feature = "parquet_encryption"))]
        let file_decryption_properties = None;

        let page_index_policy = options.map(|o| o.column_index_policy());

        DFParquetMetadata::new(&self.store, &object_meta)
            .with_decryption_properties(file_decryption_properties)
            .with_file_metadata_cache(metadata_cache)
            .with_metadata_size_hint(self.metadata_size_hint)
            .with_page_index_policy(page_index_policy)
            .fetch_metadata()
            .await
            .map_err(|e| {
                ParquetError::General(format!(
                    "Failed to fetch metadata for file {}: {e}",
                    object_meta.location,
                ))
            })
    }
}

impl Drop for ParquetFileReader {
    fn drop(&mut self) {
        self.file_metrics
            .scan_efficiency_ratio
            .add_part(self.file_metrics.bytes_scanned.value());
        // Multiple ParquetFileReaders may run, so we set_total to avoid adding the total multiple times
        self.file_metrics
            .scan_efficiency_ratio
            .set_total(self.partitioned_file.object_meta.size as usize);
    }
}

/// Wrapper to implement [`FileMetadata`] for [`ParquetMetaData`].
pub struct CachedParquetMetaData(Arc<ParquetMetaData>);

impl CachedParquetMetaData {
    pub fn new(metadata: Arc<ParquetMetaData>) -> Self {
        Self(metadata)
    }

    pub fn parquet_metadata(&self) -> &Arc<ParquetMetaData> {
        &self.0
    }
}

impl FileMetadata for CachedParquetMetaData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn memory_size(&self) -> usize {
        self.0.memory_size()
    }

    fn extra_info(&self) -> HashMap<String, String> {
        let page_index = self
            .0
            .page_index()
            .is_some_and(|page_index| page_index.is_complete());
        HashMap::from([("page_index".to_owned(), page_index.to_string())])
    }
}

#[cfg(test)]
mod readahead_tests {
    use super::*;
    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::ParquetMetaDataReader;
    use parquet::file::properties::WriterProperties;

    /// A file of six row groups with two columns.
    fn metadata() -> Arc<ParquetMetaData> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
        ]));
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .build();
        let mut buffer = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(properties))
                .unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(0..600)),
                Arc::new(StringArray::from_iter_values(
                    (0..600).map(|i| i.to_string()),
                )),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let bytes = Bytes::from(buffer);
        Arc::new(
            ParquetMetaDataReader::new()
                .parse_and_finish(&bytes)
                .unwrap(),
        )
    }

    fn chunk(metadata: &ParquetMetaData, rg: usize, col: usize) -> Range<u64> {
        let (start, length) = metadata.row_group(rg).column(col).byte_range();
        start..start + length
    }

    #[test]
    fn whole_chunks_are_read_ahead_once_within_the_file_range() {
        let metadata = metadata();
        assert_eq!(metadata.num_row_groups(), 6);
        let mut readahead = Readahead::new(2, 0);
        readahead.set_metadata(&metadata);
        // The file range ends where row group 4 starts.
        let file_range = 0..chunk(&metadata, 4, 0).start;

        let ahead = readahead.ahead(&[chunk(&metadata, 0, 1)], &file_range);
        assert_eq!(ahead, [chunk(&metadata, 1, 1), chunk(&metadata, 2, 1)]);
        // Row group 1 was requested already; row group 3 is next.
        let ahead = readahead.ahead(&[chunk(&metadata, 1, 1)], &file_range);
        assert_eq!(ahead, [chunk(&metadata, 3, 1)]);
        // Row group 4 belongs to the next file range.
        assert!(
            readahead
                .ahead(&[chunk(&metadata, 2, 1)], &file_range)
                .is_empty()
        );

        // A partial read (pages selected by the page index) reads nothing ahead.
        let mut readahead = Readahead::new(2, 0);
        readahead.set_metadata(&metadata);
        let partial = chunk(&metadata, 0, 0);
        let partial = partial.start..partial.end - 1;
        assert!(readahead.ahead(&[partial], &(0..u64::MAX)).is_empty());
    }

    #[test]
    fn requests_ahead_are_split_at_multiples() {
        assert_eq!(
            split_at_multiples(vec![3..10, 12..14], 4),
            vec![3..4, 4..8, 8..10, 12..14]
        );
        assert_eq!(
            split_at_multiples(vec![3..10, 12..14], 0),
            vec![3..10, 12..14]
        );
    }
}
