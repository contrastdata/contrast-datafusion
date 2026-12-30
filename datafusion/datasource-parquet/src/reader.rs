// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ParquetFileReaderFactory`] and [`DefaultParquetFileReaderFactory`] for
//! low level control of parquet file readers

use crate::ParquetReadMetrics;
use crate::metadata::DFParquetMetadata;
use arrow::datatypes::SchemaRef;
use bytes::Bytes;
use datafusion_common::HashMap;
use datafusion_datasource::PartitionedFile;
use datafusion_execution::cache::cache_manager::FileMetadata;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_execution::cache::condition_cache::ConditionCache;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::page_cache::PageCache;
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
/// With plan reuse enabled, a reader must serve the bytes of the file version
/// identified by the scan. A runtime that redirects readers to another dataset
/// must give that dataset a distinct artifact namespace.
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

    /// The cache of the granules that scan filters match no row of, which the
    /// scans whose readers this creates read and fill.
    fn condition_cache(&self) -> Option<Arc<ConditionCache>> {
        None
    }

    /// The decompressed pages of `partitioned_file` that scans whose readers
    /// this creates take pages from and offer the pages they decompress to;
    /// `None` (the default) for none.
    fn page_cache(
        &self,
        _partitioned_file: &PartitionedFile,
    ) -> Option<Arc<dyn PageCache>> {
        None
    }

    /// Tells the scans whose readers this creates, for the caller's query, when
    /// nothing needs their rows any more; `None` (the default) if it cannot tell.
    /// Asked as each file opens.
    ///
    /// A stream that is dropped stops at its next yield, but the row filters of a
    /// row group whose data is at hand all run without one.
    fn scan_stop(&self) -> Option<Arc<dyn ScanStop>> {
        None
    }

    /// How many files with data a scan plans ahead of the one it reads, each
    /// prefetching its first data meanwhile: see
    /// [`Morselizer::files_ahead`](datafusion_datasource::morsel::Morselizer::files_ahead).
    /// By default one, so that no more files' data is held in memory before it
    /// is read.
    fn files_ahead(&self) -> usize {
        1
    }

    /// Returns a [`ParquetFilePrefetch`] that the scan of `partitioned_file`
    /// gives the byte ranges its decoder reads next, after pruning, before it
    /// reads them; `None` (the default) for none.
    fn create_prefetch(
        &self,
        _partition_index: usize,
        _partitioned_file: &PartitionedFile,
    ) -> Option<Box<dyn ParquetFilePrefetch>> {
        None
    }

    /// The bytes of each of `ranges` of `partitioned_file` that a cache its
    /// readers read through holds, so that they read them without a request to
    /// the object store; `None` (the default) if it cannot tell. A scan leaves
    /// unread the Bloom filters that its dynamic filters test in a row group
    /// whose column chunks it would read from such a cache anyway.
    fn cached_bytes(
        &self,
        _partitioned_file: &PartitionedFile,
        _ranges: &[Range<u64>],
    ) -> Option<Vec<u64>> {
        None
    }
}

/// Whether a scan may stop: see [`ParquetFileReaderFactory::scan_stop`].
pub trait ScanStop: Debug + Send + Sync {
    /// Whether nothing needs the scan's rows any more. The scan asks before it
    /// evaluates a row filter on a batch, and fails once this returns true.
    fn is_stopped(&self) -> bool;
}

/// Starts fetching byte ranges of a Parquet file before its reader reads them.
pub trait ParquetFilePrefetch: Send {
    /// Starts fetching `ranges`, which the reader reads next, without waiting;
    /// returns whether it started on all of them.
    fn prefetch(&mut self, ranges: &[Range<u64>]) -> bool;

    /// Starts fetching predicted ranges beyond the decoder's next request. A cache
    /// can defer local read-ahead for these until the decoder requests them.
    fn prefetch_ahead(&mut self, ranges: &[Range<u64>]) -> bool {
        self.prefetch(ranges)
    }

    /// How far beyond the ranges the decoder asks for the scan prefetches
    /// through this; by default no further.
    fn reach(&self) -> PrefetchReach {
        PrefetchReach::default()
    }
}

/// How far beyond the byte ranges its decoder asks for a file scan prefetches,
/// for a [`ParquetFilePrefetch`] whose fetches hold no memory of their own, as a
/// cache's do.
///
/// The decoder reads a row group in phases, the columns its row filter reads
/// before the pages of the other columns that hold the rows it keeps, and the
/// row groups one after another. On object storage each phase is a round trip
/// that costs as much time as fetching megabytes, so a scan of small row groups
/// waits on round trips rather than bytes. Only what the decoder would read
/// under the scan's row selection is prefetched: the selected pages by the
/// offset index, else whole chunks, as the decoder then reads them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchReach {
    /// With the columns the decoder asks for first of a row group, the row
    /// group's other columns that it reads, each of up to this many bytes, as
    /// Velox loads a row group's streams together, once the partition's
    /// decoders have read at least half of what that fetches; 0 for none.
    pub speculative_chunk_bytes: u64,
    /// The bytes of the row groups after the one the decoder reads next that a
    /// scan keeps prefetched ahead of it, as Arrow's datasets pre-buffer the
    /// row groups they read; 0 for none. Not under a limit, which the next row
    /// group may reach.
    pub read_ahead_bytes: u64,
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
        let file_metrics = ParquetReadMetrics::new(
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
    condition_cache: Option<Arc<ConditionCache>>,
}

impl CachedParquetFileReaderFactory {
    pub fn new(
        store: Arc<dyn ObjectStore>,
        metadata_cache: Arc<FileMetadataCache>,
    ) -> Self {
        Self {
            store,
            metadata_cache,
            condition_cache: None,
        }
    }

    /// The factory with the cache of the granules that scan filters match no
    /// row of, which the scans whose readers it creates read and fill.
    pub fn with_condition_cache(mut self, cache: Option<Arc<ConditionCache>>) -> Self {
        self.condition_cache = cache;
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
        let file_metrics = ParquetReadMetrics::new(
            partition_index,
            partitioned_file.object_meta.location.as_ref(),
            metrics,
        );

        let reader = ParquetFileReader::new(
            file_metrics,
            Arc::clone(&self.store),
            partitioned_file,
        )
        .with_metadata_hint(metadata_size_hint)
        .with_metadata_cache(Some(Arc::clone(&self.metadata_cache)));

        Ok(Box::new(reader))
    }

    fn condition_cache(&self) -> Option<Arc<ConditionCache>> {
        self.condition_cache.clone()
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
    file_metrics: ParquetReadMetrics,
    store: Arc<dyn ObjectStore>,
    partitioned_file: PartitionedFile,
    metadata_cache: Option<Arc<FileMetadataCache>>,
    metadata_size_hint: Option<usize>,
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
    pub fn new(
        file_metrics: impl Into<ParquetReadMetrics>,
        store: Arc<dyn ObjectStore>,
        partitioned_file: PartitionedFile,
    ) -> Self {
        Self {
            file_metrics: file_metrics.into(),
            store,
            partitioned_file,
            metadata_cache: None,
            metadata_size_hint: None,
        }
    }

    /// Returns the metrics tracked while reading this file.
    pub fn file_metrics(&self) -> &ParquetReadMetrics {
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
        .boxed()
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
