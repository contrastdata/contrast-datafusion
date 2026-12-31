// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! ParquetSource implementation for reading parquet files
use datafusion_physical_expr_common::fingerprint::{Fingerprinter, NoFingerprint};
use std::fmt::Debug;
use std::fmt::Formatter;
use std::sync::{Arc, OnceLock};

use crate::DefaultParquetFileReaderFactory;
use crate::ParquetFileReaderFactory;
use crate::ParquetFileSchemaProvider;
use crate::adaptive_row_filter::AdaptiveRowFilters;
use crate::opener::ParquetMorselizer;
use crate::opener::build_pruning_predicates;
use crate::opener::build_virtual_columns_state;
use crate::opener::condition::{ConditionRows, scan_hash};
use crate::opener::{
    FileSchemaPlans, ScanFileSchemaPlans, ScanInputs, VirtualColumnsState,
};
use crate::row_filter::can_expr_be_pushed_down_with_schemas;
use arrow_schema::Fields;
use arrow_schema::extension::ExtensionType;
use arrow_schema::{DataType, Field};
use datafusion_common::config::ConfigOptions;
#[cfg(feature = "parquet_encryption")]
use datafusion_common::config::EncryptionFactoryOptions;
use datafusion_datasource::as_file_source;
use datafusion_datasource::file_stream::{DerivedOnce, FileOpener};
use datafusion_datasource::morsel::Morselizer;

use arrow::datatypes::{SchemaRef, TimeUnit};
use datafusion_common::Statistics;
use datafusion_common::config::{ConfigField, TableParquetOptions, Visit};
use datafusion_common::pruning::PrunableStatistics;
use datafusion_common::tree_node::TreeNodeRecursion;
#[cfg(feature = "proto")]
use datafusion_common::utils::{usize_from_wire, usize_to_wire};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_functions::core::file_row_index::FileRowIndexFunc;
use datafusion_physical_expr::expressions::{
    Column, DynamicFilterPhysicalExpr, DynamicFilterTracking, FilterRenewal,
};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::split_conjunction;
use datafusion_physical_expr::{EquivalenceProperties, conjunction};
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use datafusion_physical_expr_adapter::rewrite::{
    expr_references_scalar_udf, rewrite_file_row_index_projection,
};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::physical_expr::fmt_sql;
#[cfg(feature = "proto")]
use datafusion_physical_expr_common::sort_expr::{
    optional_ordering_try_from_proto, sort_exprs_try_to_proto,
};
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::SortOrderPushdownResult;
use datafusion_physical_plan::filter_pushdown::PushedDown;
use datafusion_physical_plan::filter_pushdown::{
    FilterPushdownPropagation, PushedDownPredicate,
};
use datafusion_physical_plan::metrics::Count;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_physical_plan::metrics::{MetricBuilder, MetricCategory};
use datafusion_pruning::PruningPredicateBuilder;
use log::warn;

#[cfg(feature = "parquet_encryption")]
use datafusion_execution::parquet_encryption::EncryptionFactory;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use itertools::Itertools;
use object_store::ObjectStore;
use parquet::arrow::RowNumber;
#[cfg(feature = "parquet_encryption")]
use parquet::encryption::decrypt::FileDecryptionProperties;

/// Execution plan for reading one or more Parquet files.
///
/// ```text
///             ▲
///             │
///             │  Produce a stream of
///             │  RecordBatches
///             │
/// ┌───────────────────────┐
/// │                       │
/// │     DataSourceExec    │
/// │                       │
/// └───────────────────────┘
///             ▲
///             │  Asynchronously read from one
///             │  or more parquet files via
///             │  ObjectStore interface
///             │
///             │
///   .───────────────────.
///  │                     )
///  │`───────────────────'│
///  │    ObjectStore      │
///  │.───────────────────.│
///  │                     )
///   `───────────────────'
/// ```
///
/// # Example: Create a `DataSourceExec`
/// ```
/// # use std::sync::Arc;
/// # use arrow::datatypes::Schema;
/// # use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
/// # use datafusion_datasource_parquet::source::ParquetSource;
/// # use datafusion_datasource::PartitionedFile;
/// # use datafusion_execution::object_store::ObjectStoreUrl;
/// # use datafusion_physical_expr::expressions::lit;
/// # use datafusion_datasource::source::DataSourceExec;
/// # use datafusion_common::config::TableParquetOptions;
///
/// # let file_schema = Arc::new(Schema::empty());
/// # let object_store_url = ObjectStoreUrl::local_filesystem();
/// # let predicate = lit(true);
/// let source = Arc::new(
///     ParquetSource::new(Arc::clone(&file_schema))
///         .with_predicate(predicate)
/// );
/// // Create a DataSourceExec for reading `file1.parquet` with a file size of 100MB
/// let config = FileScanConfigBuilder::new(object_store_url, source)
///    .with_file(PartitionedFile::new("file1.parquet", 100*1024*1024)).build();
/// let exec = DataSourceExec::from_data_source(config);
/// ```
///
/// # Features
///
/// Supports the following optimizations:
///
/// * Concurrent reads: reads from one or more files in parallel as multiple
///   partitions, including concurrently reading multiple row groups from a single
///   file.
///
/// * Predicate push down: skips row groups, pages, rows based on metadata
///   and late materialization. See "Predicate Pushdown" below.
///
/// * Projection pushdown: reads and decodes only the columns required.
///
/// * Limit pushdown: stop execution early after some number of rows are read.
///
/// * Custom readers: customize reading  parquet files, e.g. to cache metadata,
///   coalesce I/O operations, etc. See [`ParquetFileReaderFactory`] for more
///   details.
///
/// * Schema evolution: read parquet files with different schemas into a unified
///   table schema. See [`DefaultPhysicalExprAdapterFactory`] for more details.
///
/// * metadata_size_hint: controls the number of bytes read from the end of the
///   file in the initial I/O when the default [`ParquetFileReaderFactory`]. If a
///   custom reader is used, it supplies the metadata directly and this parameter
///   is ignored. [`ParquetSource::with_metadata_size_hint`] for more details.
///
/// * User provided  `ParquetAccessPlan`s to skip row groups and/or pages
///   based on external information. See "Implementing External Indexes" below
///
/// # Predicate Pushdown
///
/// `DataSourceExec` uses the provided [`PhysicalExpr`] predicate as a filter to
/// skip reading unnecessary data and improve query performance using several techniques:
///
/// * Row group pruning: skips entire row groups based on min/max statistics
///   found in [`ParquetMetaData`] and any Bloom filters that are present.
///
/// * Page pruning: skips individual pages within a ColumnChunk using the
///   [Parquet PageIndex], if present.
///
/// * Row filtering: skips rows within a page using a form of late
///   materialization. When possible, predicates are applied by the parquet
///   decoder *during* decode (see [`ArrowPredicate`] and [`RowFilter`] for more
///   details). This is only enabled if `ParquetScanOptions::pushdown_filters` is set to true.
///
/// Note: If the predicate can not be used to accelerate the scan, it is ignored
/// (no error is raised on predicate evaluation errors).
///
/// [`ArrowPredicate`]: parquet::arrow::arrow_reader::ArrowPredicate
/// [`RowFilter`]: parquet::arrow::arrow_reader::RowFilter
/// [Parquet PageIndex]: https://github.com/apache/parquet-format/blob/master/PageIndex.md
///
/// # Example: rewriting `DataSourceExec`
///
/// You can modify a `DataSourceExec` using [`ParquetSource`], for example
/// to change files or add a predicate.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use arrow::datatypes::Schema;
/// # use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
/// # use datafusion_datasource::PartitionedFile;
/// # use datafusion_datasource::source::DataSourceExec;
///
/// # fn parquet_exec() -> DataSourceExec { unimplemented!() }
/// // Split a single DataSourceExec into multiple DataSourceExecs, one for each file
/// let exec = parquet_exec();
/// let data_source = exec.data_source();
/// let base_config = data_source.downcast_ref::<FileScanConfig>().unwrap();
/// let existing_file_groups = &base_config.file_groups;
/// let new_execs = existing_file_groups
///   .iter()
///   .map(|file_group| {
///     // create a new exec by copying the existing exec's source config
///     let new_config = FileScanConfigBuilder::from(base_config.clone())
///        .with_file_groups(vec![file_group.clone()])
///       .build();
///
///     (DataSourceExec::from_data_source(new_config))
///   })
///   .collect::<Vec<_>>();
/// ```
///
/// # Implementing External Indexes
///
/// It is possible to restrict the row groups and selections within those row
/// groups that the DataSourceExec will consider by providing an initial
/// `ParquetAccessPlan` as `extensions` on `PartitionedFile`. This can be
/// used to implement external indexes on top of parquet files and select only
/// portions of the files.
///
/// If the external index naturally produces a file-level
/// [`RowSelection`](parquet::arrow::arrow_reader::RowSelection), wrap it in
/// [`ParquetRowSelection`](crate::ParquetRowSelection) and provide it as an
/// extension. DataFusion will use the parquet metadata to split the selection
/// into row-group-level access.
///
/// If the external index is read where the file is read rather than during
/// planning, implement [`ParquetRowSelector`](crate::ParquetRowSelector) and
/// provide it as a
/// [`DeferredParquetRowSelection`](crate::DeferredParquetRowSelection)
/// extension. DataFusion asks it for the selection when it opens the file and
/// applies it in addition to any other access extension.
///
/// The `DataSourceExec` will try and reduce any provided `ParquetAccessPlan`
/// further based on the contents of `ParquetMetadata` and other settings.
///
/// ## Example of providing a ParquetAccessPlan
///
/// ```
/// # use std::sync::Arc;
/// # use arrow::datatypes::{Schema, SchemaRef};
/// # use datafusion_datasource::PartitionedFile;
/// # use datafusion_datasource_parquet::ParquetAccessPlan;
/// # use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
/// # use datafusion_datasource_parquet::source::ParquetSource;
/// # use datafusion_execution::object_store::ObjectStoreUrl;
/// # use datafusion_datasource::source::DataSourceExec;
///
/// # fn schema() -> SchemaRef {
/// #   Arc::new(Schema::empty())
/// # }
/// // create an access plan to scan row group 0, 1 and 3 and skip row groups 2 and 4
/// let mut access_plan = ParquetAccessPlan::new_all(5);
/// access_plan.skip(2);
/// access_plan.skip(4);
/// // provide the plan as extension to the FileScanConfig
/// let partitioned_file = PartitionedFile::new("my_file.parquet", 1234)
///   .with_extension(access_plan);
/// // create a FileScanConfig to scan this file
/// let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(ParquetSource::new(schema())))
///     .with_file(partitioned_file).build();
/// // this parquet DataSourceExec will not even try to read row groups 2 and 4. Additional
/// // pruning based on predicates may also happen
/// let exec = DataSourceExec::from_data_source(config);
/// ```
///
/// For a complete example, see the [`advanced_parquet_index` example]).
///
/// [`parquet_index_advanced` example]: https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/data_io/parquet_advanced_index.rs
///
/// # Execution Overview
///
/// * Step 1: `DataSourceExec::execute` is called, returning a `FileStream`
///   configured to morselize parquet files with a `ParquetMorselizer`.
///
/// * Step 2: When the stream is polled, the `ParquetMorselizer` is called to
///   plan the file.
///
/// * Step 3: The `ParquetMorselizer` gets the [`ParquetMetaData`] (file metadata)
///   via [`ParquetFileReaderFactory`], creating a `ParquetAccessPlan` by
///   applying predicates to metadata. The plan and projections are used to
///   determine what pages must be read.
///
/// * Step 4: The stream begins reading data, fetching the required parquet
///   pages incrementally decoding them, and applying any row filters (see
///   [`Self::with_pushdown_filters`]).
///
/// * Step 5: As each [`RecordBatch`] is read, it may be adapted by a
///   [`DefaultPhysicalExprAdapterFactory`] to match the table schema. By default missing columns are
///   filled with nulls, but this can be customized via [`PhysicalExprAdapterFactory`].
///
/// [`RecordBatch`]: arrow::record_batch::RecordBatch
/// [`ParquetMetadata`]: parquet::file::metadata::ParquetMetaData
/// [`PhysicalExprAdapterFactory`]: datafusion_physical_expr_adapter::PhysicalExprAdapterFactory
#[derive(Clone, Debug)]
pub struct ParquetSource {
    /// Options for reading Parquet files
    pub(crate) table_parquet_options: TableParquetOptions,
    /// Optional metrics
    pub(crate) metrics: ExecutionPlanMetricsSet,
    /// The schema of the file.
    /// In particular, this is the schema of the table without partition columns,
    /// *not* the physical schema of the file.
    pub(crate) table_schema: TableSchema,
    /// Optional predicate for row filtering during parquet scan
    pub(crate) predicate: Option<Arc<dyn PhysicalExpr>>,
    /// Optional user defined parquet file reader factory
    pub(crate) parquet_file_reader_factory: Option<Arc<dyn ParquetFileReaderFactory>>,
    /// Optional policy for deriving each file's Arrow schema after footer loading.
    pub(crate) schema_provider: Option<Arc<dyn ParquetFileSchemaProvider>>,
    /// Batch size configuration
    pub(crate) batch_size: Option<usize>,
    /// Optional hint for the size of the parquet metadata
    pub(crate) metadata_size_hint: Option<usize>,
    /// Projection to apply to the output.
    pub(crate) projection: ProjectionExprs,
    #[cfg(feature = "parquet_encryption")]
    pub(crate) encryption_factory: Option<Arc<dyn EncryptionFactory>>,
    /// If true, the opener flips row-group iteration order. Within-
    /// row-group order is on-disk order, so the scan is `Inexact` and
    /// a `SortExec` is kept in the plan.
    reverse_row_groups: bool,
    /// Sort order driving `PreparedAccessPlan::reorder_by_statistics`
    /// in the opener.
    sort_order_for_reorder: Option<LexOrdering>,
    /// Limit file prioritization to two probes for a scalar aggregate.
    prefer_extremum: bool,
    /// Filter measurements shared by the scan's files.
    adaptive_filter_counts: Arc<AdaptiveRowFilters>,
    /// The plans that the files of a schema open by in the scan the source
    /// runs, shared by the scan's partitions.
    file_plans: Arc<FileSchemaPlans>,
    /// Whether the files' inexact column minimums and maximums bound every
    /// value of the files, so that a file is skipped by them before it is
    /// opened. See [`Self::with_statistics_bounds`].
    statistics_bounds: bool,
    /// Whether the scan's reader ignores how often a row repeats. See
    /// [`Self::with_distinct_values`].
    distinct_values: bool,
}

impl ParquetSource {
    fn set_preferred_extremum(&mut self, order: PhysicalSortExpr) {
        self.reverse_row_groups = order.options.descending;
        self.sort_order_for_reorder = LexOrdering::new([order]);
        self.prefer_extremum = true;
    }

    /// Create a new ParquetSource to read the data specified in the file scan
    /// configuration with the provided schema.
    ///
    /// Uses default `TableParquetOptions`.
    /// To set custom options, use [ParquetSource::with_table_parquet_options`].
    pub fn new(table_schema: impl Into<TableSchema>) -> Self {
        let table_schema = table_schema.into();
        // Projection over the full table schema (file columns + partition columns)
        let full_schema = table_schema.table_schema();
        let indices: Vec<usize> = (0..full_schema.fields().len()).collect();
        Self {
            projection: ProjectionExprs::from_indices(&indices, full_schema),
            table_schema,
            table_parquet_options: TableParquetOptions::default(),
            metrics: ExecutionPlanMetricsSet::new(),
            predicate: None,
            parquet_file_reader_factory: None,
            schema_provider: None,
            batch_size: None,
            metadata_size_hint: None,
            #[cfg(feature = "parquet_encryption")]
            encryption_factory: None,
            reverse_row_groups: false,
            sort_order_for_reorder: None,
            prefer_extremum: false,
            adaptive_filter_counts: Arc::default(),
            file_plans: Arc::default(),
            statistics_bounds: false,
            distinct_values: false,
        }
    }

    /// Declares that the column minimums and maximums of the files' statistics
    /// bound every value of each file even where they are inexact, as the
    /// metrics a table format keeps for its data files do: the scan then
    /// prunes files by them when it opens them, as it does by exact ones.
    pub fn with_statistics_bounds(mut self, statistics_bounds: bool) -> Self {
        self.statistics_bounds = statistics_bounds;
        self
    }

    /// Whether the files' inexact minimums and maximums bound their values.
    /// See [`Self::with_statistics_bounds`].
    pub fn statistics_bounds(&self) -> bool {
        self.statistics_bounds
    }

    /// Declares that what reads the scan ignores how often a row repeats, as an
    /// aggregation without aggregate functions does, so that the scan may return
    /// any number of copies of each row, but at least one.
    ///
    /// A scan of one column then reads a row group whose data pages all refer to
    /// the column's dictionary as the values of that dictionary, and returns each
    /// of them once. A scan with a filter, a limit or an order reads every row.
    ///
    /// The row counts of the scan's statistics stay those of the files, which
    /// bound the rows the scan returns. The projection must not have an
    /// expression that returns another value on each call. Where a file comes
    /// with a [`ParquetAccessPlan`](crate::ParquetAccessPlan), the scan must
    /// read the rest of each row group it reads in part with other access plans.
    pub fn with_distinct_values(mut self, distinct_values: bool) -> Self {
        self.distinct_values = distinct_values;
        self
    }

    /// Whether what reads the scan ignores how often a row repeats. See
    /// [`Self::with_distinct_values`].
    pub fn distinct_values(&self) -> bool {
        self.distinct_values
    }

    /// Set the `TableParquetOptions` for this ParquetSource.
    pub fn with_table_parquet_options(
        mut self,
        table_parquet_options: TableParquetOptions,
    ) -> Self {
        self.table_parquet_options = table_parquet_options;
        self
    }

    /// Set the metadata size hint
    ///
    /// This value determines how many bytes at the end of the file the default
    /// [`ParquetFileReaderFactory`] will request in the initial IO. If this is
    /// too small, the ParquetSource will need to make additional IO requests to
    /// read the footer.
    pub fn with_metadata_size_hint(mut self, metadata_size_hint: usize) -> Self {
        self.metadata_size_hint = Some(metadata_size_hint);
        self
    }

    /// Set predicate information.
    ///
    /// Predicates referencing virtual columns must go through
    /// [`Self::try_pushdown_filters`]. Passing them here with pushdown
    /// enabled trips a debug assert in the opener.
    #[expect(clippy::needless_pass_by_value)]
    pub fn with_predicate(&self, predicate: Arc<dyn PhysicalExpr>) -> Self {
        let mut conf = self.clone();
        conf.predicate = Some(Arc::clone(&predicate));
        conf
    }

    /// Set the encryption factory to use to generate file decryption properties
    #[cfg(feature = "parquet_encryption")]
    pub fn with_encryption_factory(
        mut self,
        encryption_factory: Arc<dyn EncryptionFactory>,
    ) -> Self {
        self.encryption_factory = Some(encryption_factory);
        self
    }

    /// Options passed to the parquet reader for this scan
    pub fn table_parquet_options(&self) -> &TableParquetOptions {
        &self.table_parquet_options
    }

    /// Which of `files` the source's predicate, as it stands, rules out by their statistics,
    /// which hold their partition values as exact bounds: those whose rows none of it keeps, as
    /// the scan finds when it opens them. A scan fed its files as they become known can leave
    /// such files out before it plans them. One pruning predicate, of the current value of any
    /// dynamic filter in the predicate, tests them all at once; inexact bounds count where
    /// [`Self::with_statistics_bounds`] says they bound every value.
    pub fn rules_out(
        &self,
        files: &[PartitionedFile],
    ) -> datafusion_common::Result<Vec<bool>> {
        let kept = || Ok(vec![false; files.len()]);
        let Some(predicate) = &self.predicate else {
            return kept();
        };
        let schema = Arc::clone(self.table_schema.table_schema());
        let Some(pruning) = PruningPredicateBuilder::new()
            .with_file_schema(Arc::clone(&schema))
            .build(Arc::clone(predicate))
        else {
            return kept();
        };
        let statistics = files
            .iter()
            .map(|file| {
                file.statistics
                    .clone()
                    .unwrap_or_else(|| Arc::new(Statistics::new_unknown(&schema)))
            })
            .collect();
        let statistics = PrunableStatistics::new(statistics, schema)
            .with_inexact_bounds(self.statistics_bounds);
        Ok(pruning
            .prune(&statistics)?
            .into_iter()
            .map(|may_match| !may_match)
            .collect())
    }

    /// return the optional file reader factory
    pub fn parquet_file_reader_factory(
        &self,
    ) -> Option<&Arc<dyn ParquetFileReaderFactory>> {
        self.parquet_file_reader_factory.as_ref()
    }

    /// Optional user defined parquet file reader factory.
    pub fn with_parquet_file_reader_factory(
        mut self,
        parquet_file_reader_factory: Arc<dyn ParquetFileReaderFactory>,
    ) -> Self {
        self.parquet_file_reader_factory = Some(parquet_file_reader_factory);
        self
    }

    /// Derive each file's Arrow schema from its physical Parquet schema during
    /// lazy opening, before advisory Arrow metadata is parsed.
    ///
    /// Explicit [`PartitionedFile::arrow_schema`](datafusion_datasource::PartitionedFile::arrow_schema)
    /// takes precedence. The provider is independent of the file reader factory
    /// and metadata cache; see [`ParquetFileSchemaProvider`] for its contract.
    /// Plans using a provider require a custom codec for serialization.
    pub fn with_schema_provider(
        mut self,
        schema_provider: Arc<dyn ParquetFileSchemaProvider>,
    ) -> Self {
        self.schema_provider = Some(schema_provider);
        self
    }

    /// If true, the predicate will be used during the parquet scan.
    /// Defaults to false.
    pub fn with_pushdown_filters(mut self, pushdown_filters: bool) -> Self {
        self.table_parquet_options.global.pushdown_filters = pushdown_filters;
        self
    }

    /// Return true if the scan evaluates its filters while decoding only where
    /// measured to pay; set by the `adaptive_row_filters` Parquet option.
    pub fn adaptive_row_filters(&self) -> bool {
        self.table_parquet_options.global.adaptive_row_filters
    }

    /// Return the value described in [`Self::with_pushdown_filters`]
    pub(crate) fn pushdown_filters(&self) -> bool {
        self.table_parquet_options.global.pushdown_filters
    }

    /// If true, the `RowFilter` made by `pushdown_filters` may try to
    /// minimize the cost of filter evaluation by reordering the
    /// predicate [`Expr`]s. If false, the predicates are applied in
    /// the same order as specified in the query. Defaults to false.
    ///
    /// [`Expr`]: datafusion_expr::Expr
    pub fn with_reorder_filters(mut self, reorder_filters: bool) -> Self {
        self.table_parquet_options.global.reorder_filters = reorder_filters;
        self
    }

    /// Return the value described in [`Self::with_reorder_filters`]
    fn reorder_filters(&self) -> bool {
        self.table_parquet_options.global.reorder_filters
    }

    /// Return the value of [`datafusion_common::config::ParquetOptions::force_filter_selections`]
    fn force_filter_selections(&self) -> bool {
        self.table_parquet_options.global.force_filter_selections
    }

    /// If enabled, the reader will read the page index
    /// This is used to optimize filter pushdown
    /// via `RowSelector` and `RowFilter` by
    /// eliminating unnecessary IO and decoding
    pub fn with_enable_page_index(mut self, enable_page_index: bool) -> Self {
        self.table_parquet_options.global.enable_page_index = enable_page_index;
        self
    }

    /// Return the value described in [`Self::with_enable_page_index`]
    fn enable_page_index(&self) -> bool {
        self.table_parquet_options.global.enable_page_index
    }

    /// If enabled, the reader will read by the bloom filter
    pub fn with_bloom_filter_on_read(mut self, bloom_filter_on_read: bool) -> Self {
        self.table_parquet_options.global.bloom_filter_on_read = bloom_filter_on_read;
        self
    }

    /// If enabled, the writer will write by the bloom filter
    pub fn with_bloom_filter_on_write(
        mut self,
        enable_bloom_filter_on_write: bool,
    ) -> Self {
        self.table_parquet_options.global.bloom_filter_on_write =
            enable_bloom_filter_on_write;
        self
    }

    /// Return the value described in [`Self::with_bloom_filter_on_read`]
    fn bloom_filter_on_read(&self) -> bool {
        self.table_parquet_options.global.bloom_filter_on_read
    }

    /// Return the maximum predicate cache size, in bytes, used when
    /// `pushdown_filters`
    pub fn max_predicate_cache_size(&self) -> Option<usize> {
        self.table_parquet_options.global.max_predicate_cache_size
    }

    /// Return the maximum size of an `IN (...)` list eligible for statistics
    /// pruning. Longer lists skip container-level pruning. Reads from
    /// `datafusion.execution.parquet.max_in_list_size`.
    pub fn max_in_list_size(&self) -> usize {
        self.table_parquet_options.global.max_in_list_size
    }

    #[cfg(feature = "parquet_encryption")]
    fn get_encryption_factory_with_config(
        &self,
    ) -> Option<(Arc<dyn EncryptionFactory>, EncryptionFactoryOptions)> {
        match &self.encryption_factory {
            None => None,
            Some(factory) => Some((
                Arc::clone(factory),
                self.table_parquet_options.crypto.factory_options.clone(),
            )),
        }
    }

    /// Read the row groups of each file last to first.
    ///
    /// Without a sort order for reordering (which only sort pushdown sets),
    /// the opener reads the row groups a file's access plan selects in the
    /// exact reverse of their order in the file. Rows within a row group
    /// keep their order in the file, so a file sorted ascending is read as
    /// descending runs of ascending rows, which a caller can reverse run by
    /// run for an exact descending order. Files keep their order in the
    /// scan's file groups.
    pub fn with_reverse_row_groups(mut self, reverse_row_groups: bool) -> Self {
        self.reverse_row_groups = reverse_row_groups;
        self
    }

    /// Whether the row groups of each file are read last to first. See
    /// [`Self::with_reverse_row_groups`].
    pub fn reverse_row_groups(&self) -> bool {
        self.reverse_row_groups
    }

    /// The sort order that the opener reorders each file's row groups by,
    /// before [`Self::reverse_row_groups`] reverses them. Sort pushdown sets
    /// it; it is `None` otherwise.
    pub fn sort_order_for_reorder(&self) -> Option<&LexOrdering> {
        self.sort_order_for_reorder.as_ref()
    }
}

/// Allows easy conversion from ParquetSource to Arc&lt;dyn FileSource&gt;
impl From<ParquetSource> for Arc<dyn FileSource> {
    fn from(source: ParquetSource) -> Self {
        as_file_source(source)
    }
}

impl FileSource for ParquetSource {
    fn fingerprint(&self, state: &mut Fingerprinter) -> Result<(), NoFingerprint> {
        let Self {
            table_parquet_options,
            metrics: _,
            table_schema,
            predicate,
            // How the bytes of a file are fetched.
            parquet_file_reader_factory: _,
            // Sets what each file is read as, by rules of its own.
            schema_provider,
            batch_size: _,
            metadata_size_hint: _,
            projection,
            #[cfg(feature = "parquet_encryption")]
            encryption_factory,
            // The order of the rows.
            reverse_row_groups,
            sort_order_for_reorder,
            prefer_extremum,
            statistics_bounds,
            distinct_values,
            // What the scan learns as it runs.
            adaptive_filter_counts: _,
            file_plans: _,
        } = self;
        #[cfg(feature = "parquet_encryption")]
        if encryption_factory.is_some() {
            return Err(NoFingerprint::new(
                "no rule for a scan with an encryption factory",
            ));
        }
        if schema_provider.is_some() {
            return Err(NoFingerprint::new(
                "no rule for a scan with a file schema provider",
            ));
        }
        if *prefer_extremum {
            state.write_str("preferred_extremum");
        }
        state.write_bool(*statistics_bounds);
        state.write_bool(*distinct_values);
        state.write_bool(*reverse_row_groups);
        state.write_bool(sort_order_for_reorder.is_some());
        if let Some(ordering) = sort_order_for_reorder {
            state.write_sort_exprs(ordering.iter())?;
        }
        table_schema.fingerprint(state);
        state.write_bool(predicate.is_some());
        if let Some(predicate) = predicate {
            // A scan that only prunes with its filter returns rows that the
            // filter drops, and which of them depends on what it pruned by.
            if !self.applies_filter() {
                return Err(NoFingerprint::new(
                    "the scan prunes with its filter without applying it",
                ));
            }
            state.write_expr(predicate)?;
        }
        projection.fingerprint(state)?;

        // Every option, since some change what a file is read as and what a
        // filter keeps.
        struct Options<'a>(&'a mut Fingerprinter);

        impl Visit for Options<'_> {
            fn some<V: std::fmt::Display>(
                &mut self,
                key: &str,
                value: V,
                _: &'static str,
            ) {
                self.0.write_str(key);
                self.0.write_bool(true);
                self.0.write_str(&value.to_string());
            }

            fn none(&mut self, key: &str, _: &'static str) {
                self.0.write_str(key);
                self.0.write_bool(false);
            }
        }

        table_parquet_options.visit(&mut Options(state), "", "");
        Ok(())
    }

    fn create_file_opener(
        &self,
        _object_store: Arc<dyn ObjectStore>,
        _base_config: &FileScanConfig,
        _partition: usize,
    ) -> datafusion_common::Result<Arc<dyn FileOpener>> {
        datafusion_common::internal_err!(
            "ParquetSource::create_file_opener called but it supports the Morsel API, please use that instead"
        )
    }

    fn create_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> datafusion_common::Result<Box<dyn Morselizer>> {
        let reader_factory = self.reader_factory(object_store);
        let derived = self.derive_scan(base_config, &reader_factory)?;
        self.morselizer(reader_factory, base_config, partition, &derived)
    }

    fn create_sibling_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
        derived: &DerivedOnce,
    ) -> datafusion_common::Result<Box<dyn Morselizer>> {
        let reader_factory = self.reader_factory(object_store);
        let derived =
            derived.of_source(|| self.derive_scan(base_config, &reader_factory))?;
        // The partitions of another copy of the scan may take files of one queue
        // with this one's: its dynamic filters are its own.
        if !derived.is_of(self) {
            let derived = self.derive_scan(base_config, &reader_factory)?;
            return self.morselizer(reader_factory, base_config, partition, &derived);
        }
        self.morselizer(reader_factory, base_config, partition, &derived)
    }

    fn with_preferred_extremum(
        &self,
        order: PhysicalSortExpr,
    ) -> Option<Arc<dyn FileSource>> {
        let mut source = self.clone();
        source.set_preferred_extremum(order);
        Some(Arc::new(source))
    }

    fn reorder_files(&self, files: Vec<PartitionedFile>) -> Vec<PartitionedFile> {
        if self.prefer_extremum
            && let Some(order) = self.sort_order_for_reorder.as_ref()
        {
            return crate::sort::prioritize_extremum_files(files, order.first());
        }
        crate::sort::reorder_files_by_min_statistics(
            files,
            self.sort_order_for_reorder.as_ref(),
            self.reverse_row_groups,
            self.table_schema.table_schema(),
        )
    }

    fn table_schema(&self) -> &TableSchema {
        &self.table_schema
    }

    fn renewed(
        &self,
        renewal: &mut FilterRenewal,
    ) -> datafusion_common::Result<Option<Arc<dyn FileSource>>> {
        let predicate = self.predicate.as_ref();
        let projection = self.projection.clone();
        Ok(Some(Arc::new(Self {
            predicate: predicate.map(|expr| renewal.expr(expr)).transpose()?,
            projection: projection.try_map_exprs(|expr| renewal.expr(&expr))?,
            metrics: ExecutionPlanMetricsSet::new(),
            adaptive_filter_counts: Arc::default(),
            file_plans: Arc::default(),
            ..self.clone()
        })))
    }

    fn filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.predicate.clone()
    }

    /// The predicate is applied to every row only when filter pushdown is
    /// enabled, and then only the conjuncts that can become a `RowFilter`.
    /// Otherwise the predicate is used only for pruning.
    /// With adaptive row filters, a dynamic filter may be left to the operator
    /// that made it, so it is not part of the exact filter.
    fn exact_filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        if !self.pushdown_filters() && !self.adaptive_row_filters() {
            return None;
        }
        let predicate = self.predicate.as_ref()?;
        let pushable_schema = self.table_schema.schema_without_virtual_columns();
        let exact = split_conjunction(predicate)
            .into_iter()
            .filter(|expr| {
                !(self.adaptive_row_filters()
                    && expr.downcast_ref::<DynamicFilterPhysicalExpr>().is_some())
            })
            .filter(|expr| can_expr_be_pushed_down_with_schemas(expr, pushable_schema))
            .cloned()
            .collect::<Vec<_>>();
        (!exact.is_empty()).then(|| conjunction(exact))
    }

    fn applies_filter(&self) -> bool {
        self.pushdown_filters() || self.adaptive_row_filters()
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut conf = self.clone();
        conf.batch_size = Some(batch_size);
        Arc::new(conf)
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> datafusion_common::Result<Option<Arc<dyn FileSource>>> {
        let mut source = self.clone();

        // If there's no reference to `FileRowIndexFunc` in the projection, we can just merge
        // both projections as-is, there's no need to modify the projection first.
        if !projection.iter().any(|projection_expr| {
            expr_references_scalar_udf::<FileRowIndexFunc>(&projection_expr.expr)
        }) {
            source.projection = self.projection.try_merge(projection)?;
            return Ok(Some(Arc::new(source)));
        }

        // If we can find a reference to `FileRowIndexFunc`, we add it as a virtual column
        // or re-use an existing one in the table's schema.
        let (table_schema, row_index_col) =
            table_schema_with_row_index_col(self.table_schema());

        source.table_schema = table_schema;
        source.projection = rewrite_file_row_index_projection(
            &self.projection,
            projection,
            &row_index_col,
        )?;

        Ok(Some(Arc::new(source)))
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        Some(&self.projection)
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    fn file_type(&self) -> &str {
        "parquet"
    }

    fn fmt_extra(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                let predicate_string = self
                    .filter()
                    .map(|p| format!(", predicate={p}"))
                    .unwrap_or_default();

                write!(f, "{predicate_string}")?;

                // Inexact sort-pushdown markers: surface both flags so
                // readers can see the optimization fired.
                if let Some(sort_order) = &self.sort_order_for_reorder {
                    write!(f, ", sort_order_for_reorder=[{sort_order}]")?;
                }
                if self.reverse_row_groups {
                    write!(f, ", reverse_row_groups=true")?;
                }
                // A scan with a filter reads every row.
                if self.distinct_values && self.predicate.is_none() {
                    write!(f, ", distinct_values=true")?;
                }

                // Plan-time marker for dynamic RG-level pruning: if the
                // predicate is dynamic (e.g. a TopK threshold expression),
                // the parquet opener will pause the single decoder at row
                // group boundaries and consult `RowGroupPruner` to drop
                // RGs the current threshold proves unwinnable, rebuilding
                // the decoder via `into_builder().with_row_group_selections(...)` to
                // skip them. The actual pruning count appears as
                // `row_groups_pruned_dynamic_filter` in EXPLAIN ANALYZE.
                // We use `contains_dynamic_filter()` (matches both `Watching`
                // and `AllComplete`) rather than the stricter `Watching(_)`
                // check the opener uses to construct the pruner. Reason: the
                // opener gate is evaluated at file-open time, when a TopK
                // threshold has not yet been pushed — at that moment a still-
                // useful pruner needs `Watching`. `fmt_extra`, on the other
                // hand, is called *also* by `EXPLAIN ANALYZE` after execution
                // completes, at which point TopK has marked its dynamic
                // filter complete and `classify` returns `AllComplete`. The
                // marker is plan-time metadata ("this scan was eligible for
                // runtime RG pruning"), so it should still show in that
                // post-run rendering.
                if let Some(predicate) = self.filter()
                    && DynamicFilterTracking::classify(&predicate)
                        .contains_dynamic_filter()
                {
                    write!(f, ", dynamic_rg_pruning=eligible")?;
                }

                // Try to build the pruning predicates.
                // These are only generated here because it's useful to have *some*
                // idea of what pushdown is happening when viewing plans.
                // However, it is important to note that these predicates are *not*
                // necessarily the predicates that are actually evaluated:
                // the actual predicates are built in reference to the physical schema of
                // each file, which we do not have at this point and hence cannot use.
                // Instead, we use the logical schema of the file (the table schema without partition columns).
                if let Some(predicate) = &self.predicate {
                    let predicate_creation_errors = Count::new();
                    if let Some(pruning_predicate) = build_pruning_predicates(
                        Some(predicate),
                        self.table_schema.table_schema(),
                        &predicate_creation_errors,
                        self.max_in_list_size(),
                    ) {
                        let mut guarantees = pruning_predicate
                            .literal_guarantees()
                            .iter()
                            .map(|item| format!("{item}"))
                            .collect_vec();
                        guarantees.sort();
                        write!(
                            f,
                            ", pruning_predicate={}, required_guarantees=[{}]",
                            pruning_predicate.predicate_expr(),
                            guarantees.join(", ")
                        )?;
                    }
                }
            }
            DisplayFormatType::TreeRender => {
                if let Some(predicate) = self.filter() {
                    writeln!(f, "predicate={}", fmt_sql(predicate.as_ref()))?;
                }
            }
        }
        Ok(())
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> datafusion_common::Result<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        // Use the schema excluding virtual columns: virtual columns (e.g.
        // Parquet `row_number`) are produced by the reader itself and cannot
        // be referenced inside a RowFilter, so predicates that reference them
        // must not be marked as pushed down — otherwise the scan would
        // silently drop them and produce wrong results.
        let pushable_schema = self.table_schema.schema_without_virtual_columns();
        // Determine if based on configs we should push filters down.
        // If either the table / scan itself or the config has pushdown enabled,
        // we will push down the filters.
        // If both are disabled, we will not push down the filters.
        // By default they are both disabled.
        // Regardless of pushdown, we will update the predicate to include the filters
        // because even if scan pushdown is disabled we can still use the filters for stats pruning.
        let config_pushdown_enabled = config.execution.parquet.pushdown_filters;
        let table_pushdown_enabled = self.pushdown_filters();
        let adaptive_row_filters =
            self.adaptive_row_filters() || config.execution.parquet.adaptive_row_filters;
        // A scan with adaptive row filters applies its static filters itself.
        let pushdown_filters =
            table_pushdown_enabled || config_pushdown_enabled || adaptive_row_filters;

        let mut source = self.clone();
        let filters: Vec<PushedDownPredicate> = filters
            .into_iter()
            .map(|filter| {
                if can_expr_be_pushed_down_with_schemas(&filter, pushable_schema) {
                    PushedDownPredicate::supported(filter)
                } else {
                    PushedDownPredicate::unsupported(filter)
                }
            })
            .collect();
        if filters
            .iter()
            .all(|f| matches!(f.discriminant, PushedDown::No))
        {
            // No filters can be pushed down, so we can just return the remaining filters
            // and avoid replacing the source in the physical plan.
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        }
        let allowed_filters = filters
            .iter()
            .filter_map(|f| match f.discriminant {
                PushedDown::Yes => Some(Arc::clone(&f.predicate)),
                PushedDown::No => None,
            })
            .collect_vec();
        let predicate = match source.predicate {
            Some(predicate) => {
                conjunction(std::iter::once(predicate).chain(allowed_filters))
            }
            None => conjunction(allowed_filters),
        };
        source.predicate = Some(predicate);
        source.table_parquet_options.global.adaptive_row_filters = adaptive_row_filters;
        source.table_parquet_options.global.condition_cache &=
            config.execution.parquet.condition_cache;
        source.table_parquet_options.global.condition_cache_top_k &=
            config.execution.parquet.condition_cache_top_k;
        source.table_parquet_options.global.verified_join_probe &=
            config.execution.parquet.verified_join_probe;
        source = source.with_pushdown_filters(pushdown_filters);
        let source = Arc::new(source);
        // If pushdown_filters is false we tell our parents that they still have to handle the filters,
        // even if we updated the predicate to include the filters (they will only be used for stats pruning).
        if !pushdown_filters {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            )
            .with_updated_node(source));
        }
        Ok(FilterPushdownPropagation::with_parent_pushdown_result(
            filters.iter().map(|f| f.discriminant).collect(),
        )
        .with_updated_node(source))
    }

    /// Try to optimize the scan to produce data in the requested sort order.
    ///
    /// Inputs:
    /// 1. The query's required ordering (`order` parameter)
    /// 2. The source's equivalence properties (`eq_properties`)
    ///
    /// # Returns
    /// - `Exact`: the source's natural ordering already satisfies the
    ///   request. The surrounding `SortExec` can be eliminated provided
    ///   files within each group are non-overlapping (verified by
    ///   `FileScanConfig`).
    /// - `Inexact`: the source can approximate the request via two
    ///   composable runtime steps — stats-based row-group reorder
    ///   (skipped when the leading sort key isn't a plain `Column`
    ///   in the file schema) and row-group iteration reverse. A
    ///   `SortExec` is still required for full correctness, but limit
    ///   pushdown and `TopK` benefit immediately.
    /// - `Unsupported`: no approximation is available.
    ///
    /// # How the Inexact result is communicated
    ///
    /// The result is carried through two fields on `ParquetSource`:
    ///
    /// - `sort_order_for_reorder`: set to the request's `LexOrdering`
    ///   whenever the pushdown fires, regardless of whether the
    ///   leading expression is a plain `Column`. The opener invokes
    ///   `PreparedAccessPlan::reorder_by_statistics`, which skips
    ///   when the expression can't be looked up in parquet metadata.
    ///   Exposing the field unconditionally keeps `EXPLAIN` honest
    ///   about what the source was asked to approximate.
    /// - `reverse_row_groups`: drives the opener's iteration flip.
    ///   When stats reorder applies (column-in-schema), this is just
    ///   the request's direction — the reorder produces ASC-by-min,
    ///   so reverse iff the query asks for DESC. When stats reorder
    ///   doesn't apply but the reversed source ordering satisfies
    ///   the request (function-wrapped case), this is always `true`
    ///   because we're flipping the file's natural order.
    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
        eq_properties: &EquivalenceProperties,
    ) -> datafusion_common::Result<SortOrderPushdownResult<Arc<dyn FileSource>>> {
        if order.is_empty() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        // Check if the natural (non-reversed) ordering already satisfies the request.
        // Parquet metadata guarantees within-file ordering, so if the ordering matches
        // we can return Exact. FileScanConfig will verify that files within each group
        // are non-overlapping before declaring the entire scan as Exact.
        if eq_properties.ordering_satisfy(order.iter().cloned())? {
            return Ok(SortOrderPushdownResult::Exact {
                inner: Arc::new(self.clone()) as Arc<dyn FileSource>,
            });
        }

        // If the source's declared ordering is a non-empty *proper* prefix
        // of the request (e.g. source `[a DESC, b ASC]`, request
        // `[a DESC, b ASC, c DESC]`), decline pushdown so the outer
        // `SortExec`'s `sort_prefix` optimisation — prefix-aware early
        // termination in `TopK` — can still fire. Firing the Inexact
        // pipeline below would invalidate the source's `output_ordering`
        // (the runtime row-group reorder is approximate, so we can't
        // honour the declared ordering anymore), which is exactly what
        // `EnforceSorting` needs to derive `sort_prefix`. On data that
        // is already in prefix order the stats-based reorder is mostly
        // a no-op anyway, so the trade-off is plainly bad.
        for prefix_len in 1..order.len() {
            if eq_properties.ordering_satisfy(order[..prefix_len].iter().cloned())? {
                return Ok(SortOrderPushdownResult::Unsupported);
            }
        }

        // Inexact pushdown. Two independent signals; either is enough
        // to produce an approximate ordering, and they compose when
        // both apply:
        //
        // 1. `column_in_file_schema`: the request's leading sort key is
        //    a plain `Column` present in the file schema. The opener
        //    can sort row groups by that column's `min` via parquet
        //    statistics. Drives `sort_order_for_reorder`'s actual use.
        //
        // 2. `reversed_satisfies`: the source's declared ordering,
        //    when reversed, satisfies the request. This is strictly
        //    more powerful than the column-in-schema check because it
        //    runs the request through `EquivalenceProperties`'s full
        //    reasoning machinery:
        //
        //    - Function monotonicity: e.g. file declares
        //      `[extract_year_month(ws) DESC, ws DESC]`, request is
        //      `[ws ASC]`; the reversed ordering still satisfies the
        //      request via `extract_year_month`'s monotonicity even
        //      though parquet has no stats keyed by the function
        //      expression itself.
        //    - Constant columns from filters: equivalence classes can
        //      mark columns as constant under a predicate, allowing
        //      requested orderings on those columns to be trivially
        //      satisfied.
        //    - Other equivalence relationships (e.g. `a = b` transfers
        //      ordering between `a` and `b`).
        //
        //    `reorder_by_statistics` can't substitute for any of the
        //    above because it can only look up min/max for a plain
        //    physical column.
        //
        // `sort_order_for_reorder` is set in both cases so EXPLAIN
        // shows what the source was asked to approximate; the opener
        // skips stats-based reorder when the leading expression isn't
        // a plain `Column`.
        //
        // The reversal flips each `PhysicalSortExpr` (both descending
        // and nulls_first) and rebuilds an `EquivalenceProperties` so
        // the request can be tested against the reversed orderings
        // via the same `ordering_satisfy` API.
        let reversed_eq_properties = {
            let mut new = eq_properties.clone();
            new.clear_orderings();
            let reversed_orderings = eq_properties
                .oeq_class()
                .iter()
                .map(|ordering| {
                    ordering
                        .iter()
                        .map(|expr| expr.reverse())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            new.add_orderings(reversed_orderings);
            new
        };
        let reversed_satisfies =
            reversed_eq_properties.ordering_satisfy(order.iter().cloned())?;
        // The request sorts the scan's output, whose projection may rename a
        // table column, as Spark's does when a query selects only the column
        // it sorts by: the files' statistics are of the table's name.
        let output = eq_properties.schema();
        let sort_order = LexOrdering::new(order.iter().map(|sort_expr| {
            let renamed = |column: &Column| {
                let in_output = output
                    .fields()
                    .get(column.index())
                    .is_some_and(|field| field.name() == column.name());
                let unprojected = self.projection.unproject_expr(&sort_expr.expr).ok()?;
                let table_column = unprojected.downcast_ref::<Column>()?;
                (in_output && table_column.name() != column.name())
                    .then(|| Arc::clone(&unprojected))
            };
            let expr = sort_expr
                .expr
                .downcast_ref::<Column>()
                .and_then(renamed)
                .unwrap_or_else(|| Arc::clone(&sort_expr.expr));
            PhysicalSortExpr::new(expr, sort_expr.options)
        }));
        let column_in_file_schema = sort_order.as_ref().is_some_and(|s| {
            s.first().expr.downcast_ref::<Column>().is_some_and(|col| {
                self.table_schema
                    .file_schema()
                    .field_with_name(col.name())
                    .is_ok()
            })
        });

        if !column_in_file_schema && !reversed_satisfies {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        // `reverse_row_groups` has different starting points in the
        // two cases:
        // - With stats reorder (column-in-schema): the reorder produces
        //   ASC-by-min, so reverse iff the request is DESC.
        // - Without stats reorder (reversed-eq fallback): we flip the
        //   file's natural order, so always reverse.
        let is_descending = sort_order
            .as_ref()
            .is_some_and(|s| s.first().options.descending);
        let mut new_source = self.clone();
        new_source.sort_order_for_reorder = sort_order;
        new_source.prefer_extremum = false;
        new_source.reverse_row_groups = if column_in_file_schema {
            is_descending
        } else {
            true
        };
        Ok(SortOrderPushdownResult::Inexact {
            inner: Arc::new(new_source) as Arc<dyn FileSource>,
        })
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> datafusion_common::Result<TreeNodeRecursion>,
    ) -> datafusion_common::Result<TreeNodeRecursion> {
        datafusion_physical_plan::apply_expression_roots(
            self.predicate
                .iter()
                .chain(self.projection.iter().map(|proj_expr| &proj_expr.expr)),
            f,
        )
    }

    /// Emit a `ParquetScan` node wrapping the shared base config plus the
    /// Parquet-specific pushdown predicate and `TableParquetOptions`.
    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        base: &FileScanConfig,
        ctx: &datafusion_physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> datafusion_common::Result<
        Option<datafusion_proto_models::protobuf::PhysicalPlanNode>,
    > {
        use datafusion_proto_models::protobuf;
        use protobuf::physical_plan_node::PhysicalPlanType;

        let Self {
            table_parquet_options,
            // Runtime metrics are recreated when the source is decoded.
            metrics: _,
            // Carried by `base`.
            table_schema: _,
            predicate,
            // Rebuilt from the decode context.
            parquet_file_reader_factory: _,
            // Requires a custom codec for serialization.
            schema_provider,
            // Applied by `FileScanConfig` before execution.
            batch_size: _,
            metadata_size_hint,
            // Carried by `base` as projection expressions.
            projection: _,
            // Not serialized or restored by the default decoder.
            #[cfg(feature = "parquet_encryption")]
                encryption_factory: _,
            reverse_row_groups,
            sort_order_for_reorder,
            prefer_extremum,
            // Not carried by the Parquet table options, so not serialized.
            adaptive_filter_counts: _,
            // Runtime state of the scans the source runs.
            file_plans: _,
            // Declared by the table format that builds the scan; not serialized.
            statistics_bounds: _,
            // A hint that a decoded scan does without.
            distinct_values: _,
        } = self;

        if schema_provider.is_some() {
            return Ok(None);
        }

        let predicate = predicate
            .as_ref()
            .map(|pred| ctx.encode_expr(pred))
            .transpose()?;
        let sort_order_for_reorder = sort_order_for_reorder
            .as_ref()
            .map(|ordering| -> datafusion_common::Result<_> {
                Ok(protobuf::PhysicalSortExprNodeCollection {
                    physical_sort_expr_nodes: sort_exprs_try_to_proto(
                        ordering.iter(),
                        &ctx.expr_ctx(),
                    )?,
                })
            })
            .transpose()?;
        let metadata_size_hint = metadata_size_hint
            .map(|hint| usize_to_wire(hint, "ParquetSource", "metadata_size_hint"))
            .transpose()?;

        let preferred_extremum = self
            .sort_order_for_reorder
            .as_ref()
            .filter(|_| *prefer_extremum)
            .map(|order| order.first().try_to_proto(&ctx.expr_ctx()))
            .transpose()?;
        let node = protobuf::ParquetScanExecNode {
            base_conf: Some(base.try_to_proto(ctx)?),
            predicate,
            parquet_options: Some(table_parquet_options.try_into()?),
            sort_order_for_reorder,
            reverse_row_groups: *reverse_row_groups,
            metadata_size_hint,
            preferred_extremum,
        };
        Ok(Some(protobuf::PhysicalPlanNode {
            physical_plan_type: Some(PhysicalPlanType::ParquetScan(node)),
        }))
    }
}

/// What the partitions of a scan open its files with that depends on the scan
/// alone.
struct DerivedScan {
    /// The plans of the source it was derived by, which its copies share.
    source_plans: Arc<FileSchemaPlans>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    output_schema: SchemaRef,
    coerce_int96_tz: Option<Arc<str>>,
    virtual_state: Option<Arc<VirtualColumnsState>>,
    /// Whether the scan skips the granules its filter matches no row of.
    skips_granules: bool,
    condition_rows: Option<ConditionRows>,
    condition_scan: Option<u64>,
    file_plans: Arc<ScanFileSchemaPlans>,
}

impl DerivedScan {
    /// Whether it was derived by `source` or a copy of it with its filter.
    fn is_of(&self, source: &ParquetSource) -> bool {
        Arc::ptr_eq(&self.source_plans, &source.file_plans)
            && match (&self.predicate, &source.predicate) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl ParquetSource {
    fn reader_factory(
        &self,
        object_store: Arc<dyn ObjectStore>,
    ) -> Arc<dyn ParquetFileReaderFactory> {
        self.parquet_file_reader_factory.clone().unwrap_or_else(|| {
            Arc::new(DefaultParquetFileReaderFactory::new(object_store)) as _
        })
    }

    /// What the partitions of the scan of `base_config` derive of it alone.
    fn derive_scan(
        &self,
        base_config: &FileScanConfig,
        reader_factory: &Arc<dyn ParquetFileReaderFactory>,
    ) -> datafusion_common::Result<DerivedScan> {
        let coerce_int96 = self
            .table_parquet_options
            .global
            .coerce_int96
            .map(TimeUnit::from);
        let coerce_int96_tz = self
            .table_parquet_options
            .global
            .coerce_int96_tz
            .as_ref()
            .map(|tz| Arc::<str>::from(tz.as_str()));
        if coerce_int96_tz.is_some() && coerce_int96.is_none() {
            warn!(
                "coerce_int96_tz is set but coerce_int96 is not; the timezone will be ignored"
            );
        }

        // Validate virtual columns (extension-type allowlist) and, when
        // pushdown is enabled, reject predicates that reference them. Both
        // checks depend only on morselizer-level state, so we pay their cost
        // once per scan partition rather than per file.
        //
        // Gating predicate validation on `pushdown_filters` is deliberate:
        // when pushdown is off the predicate stays above the scan as a
        // `FilterExec` and resolves virtual columns there; the row-filter
        // ban only applies to the pushdown path.
        // A scan whose filter it evaluates itself skips the granules that its
        // static filter matches no row of, and one that reads every row it
        // plans, without a limit, records them, by the rows' numbers.
        let options = &self.table_parquet_options.global;
        let condition_cache = reader_factory.condition_cache().filter(|_| {
            options.condition_cache
                && self.adaptive_row_filters()
                && self.predicate.is_some()
        });
        let virtual_columns = self.table_schema.virtual_columns();
        let virtual_state = build_virtual_columns_state(
            virtual_columns,
            self.table_schema.file_schema(),
            self.predicate.as_ref(),
            self.pushdown_filters(),
        )?;
        let condition_rows = match &condition_cache {
            Some(_) if base_config.limit.is_none() => Some(ConditionRows::try_new(
                virtual_columns,
                self.table_schema.file_schema(),
                self.predicate.as_ref(),
                self.pushdown_filters(),
            )?),
            _ => None,
        };
        // Only a TopK filter's hash reads the scan's files. Hashing all of
        // them costs every partition of a scan of many files, so a predicate
        // without a dynamic conjunct, which no TopK salts, skips it.
        let dynamic = self.predicate.as_ref().is_some_and(|predicate| {
            split_conjunction(predicate).iter().any(|conjunct| {
                conjunct
                    .downcast_ref::<DynamicFilterPhysicalExpr>()
                    .is_some()
            })
        });
        let condition_scan = condition_rows
            .as_ref()
            .filter(|_| options.condition_cache_top_k && dynamic)
            .and_then(|_| {
                scan_hash(
                    base_config
                        .file_groups
                        .iter()
                        .flat_map(|group| group.iter()),
                    &self.projection,
                )
            });

        let file_plans = self.file_plans.for_scan(ScanInputs {
            table_schema: self.table_schema.clone(),
            predicate: self.predicate.clone(),
            projection: self.projection.clone(),
            expr_adapter_factory: base_config.expr_adapter_factory.clone(),
            coerce_int96,
            coerce_int96_tz: coerce_int96_tz.clone(),
            filters_in_scan: self.pushdown_filters() || self.adaptive_row_filters(),
            enable_page_index: self.enable_page_index(),
            max_in_list_size: self.max_in_list_size(),
            enable_rle_to_dictionary: self
                .table_parquet_options
                .global
                .enable_rle_to_dictionary,
            schema_provider: self.schema_provider.clone(),
        });

        Ok(DerivedScan {
            source_plans: Arc::clone(&self.file_plans),
            predicate: self.predicate.clone(),
            output_schema: Arc::new(
                self.projection
                    .project_schema(self.table_schema.table_schema())?,
            ),
            coerce_int96_tz,
            virtual_state,
            skips_granules: condition_cache.is_some(),
            condition_rows,
            condition_scan,
            file_plans,
        })
    }

    /// The opener of the files of a partition of the scan of `base_config`, of
    /// which `derived` was derived.
    fn morselizer(
        &self,
        parquet_file_reader_factory: Arc<dyn ParquetFileReaderFactory>,
        base_config: &FileScanConfig,
        partition: usize,
        derived: &DerivedScan,
    ) -> datafusion_common::Result<Box<dyn Morselizer>> {
        let expr_adapter_factory = base_config
            .expr_adapter_factory
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultPhysicalExprAdapterFactory) as _);

        #[cfg(feature = "parquet_encryption")]
        let file_decryption_properties = self
            .table_parquet_options()
            .crypto
            .file_decryption
            .clone()
            .map(FileDecryptionProperties::try_from)
            .transpose()?
            .map(Arc::new);

        let coerce_int96 = self
            .table_parquet_options
            .global
            .coerce_int96
            .map(TimeUnit::from);
        let predicate_creation_errors = MetricBuilder::new(self.metrics())
            .with_category(MetricCategory::Rows)
            .global_counter("num_predicate_creation_errors");
        let condition_cache = parquet_file_reader_factory
            .condition_cache()
            .filter(|_| derived.skips_granules);

        Ok(Box::new(ParquetMorselizer {
            late_reads: Arc::default(),
            partition_index: partition,
            output_schema: Arc::clone(&derived.output_schema),
            projection: self.projection.clone(),
            batch_size: self
                .batch_size
                .expect("Batch size must set before creating ParquetMorselizer"),
            limit: base_config.limit,
            preserve_order: base_config.preserves_file_order(),
            predicate: self.predicate.clone(),
            table_schema: self.table_schema.clone(),
            metadata_size_hint: self.metadata_size_hint,
            metrics: self.metrics().clone(),
            parquet_file_reader_factory,
            schema_provider: self.schema_provider.clone(),
            pushdown_filters: self.pushdown_filters(),
            adaptive_row_filters: self.adaptive_row_filters().then(|| {
                self.adaptive_filter_counts.set_verified_join_probe(
                    self.table_parquet_options.global.verified_join_probe,
                );
                Arc::clone(&self.adaptive_filter_counts)
            }),
            reorder_filters: self.reorder_filters(),
            force_filter_selections: self.force_filter_selections(),
            enable_page_index: self.enable_page_index(),
            enable_bloom_filter: self.bloom_filter_on_read(),
            enable_row_group_stats_pruning: self.table_parquet_options.global.pruning,
            coerce_int96,
            coerce_int96_tz: derived.coerce_int96_tz.clone(),
            #[cfg(feature = "parquet_encryption")]
            file_decryption_properties,
            expr_adapter_factory,
            #[cfg(feature = "parquet_encryption")]
            encryption_factory: self.get_encryption_factory_with_config(),
            max_predicate_cache_size: self.max_predicate_cache_size(),
            max_in_list_size: self.max_in_list_size(),
            enable_rle_to_dictionary: self
                .table_parquet_options
                .global
                .enable_rle_to_dictionary,
            row_group_range_assignment: self
                .table_parquet_options
                .global
                .row_group_range_assignment,
            statistics_bounds: self.statistics_bounds,
            distinct_values: self.distinct_values
                && base_config.output_ordering.is_empty(),
            reverse_row_groups: self.reverse_row_groups,
            sort_order_for_reorder: self.sort_order_for_reorder.clone(),
            virtual_state: derived.virtual_state.clone(),
            file_plans: Arc::clone(&derived.file_plans),
            predicate_creation_errors,
            pruned_file_metrics: OnceLock::new(),
            files_in_parts: Arc::default(),
            condition_cache,
            condition_rows: derived.condition_rows.clone(),
            condition_scan: derived.condition_scan,
        }))
    }
}

#[cfg(feature = "proto")]
impl ParquetSource {
    /// Reconstructs a `DataSourceExec` from a protobuf `ParquetScan`.
    ///
    /// Rebuilds the reader factory from the decode context because it is not serialized.
    /// Encryption factories and crypto options are not serialized or restored;
    /// plans that rely on them require custom handling.
    pub fn try_from_proto(
        node: &datafusion_proto_models::protobuf::PhysicalPlanNode,
        ctx: &datafusion_physical_plan::proto::ExecutionPlanDecodeCtx<'_>,
    ) -> datafusion_common::Result<Arc<dyn datafusion_physical_plan::ExecutionPlan>> {
        use crate::CachedParquetFileReaderFactory;
        use arrow::datatypes::Schema;
        use datafusion_common::config::TableParquetOptions;
        use datafusion_datasource::file_scan_config::FileScanConfig;
        use datafusion_datasource::source::DataSourceExec;
        use datafusion_execution::object_store::ObjectStoreUrl;
        use datafusion_proto_models::protobuf;

        let Some(protobuf::physical_plan_node::PhysicalPlanType::ParquetScan(scan)) =
            &node.physical_plan_type
        else {
            return datafusion_common::internal_err!(
                "PhysicalPlanNode is not a ParquetScan"
            );
        };

        let protobuf::ParquetScanExecNode {
            base_conf,
            predicate,
            parquet_options,
            sort_order_for_reorder,
            reverse_row_groups,
            metadata_size_hint,
            preferred_extremum,
        } = scan;

        let base_conf = base_conf.as_ref().ok_or_else(|| {
            datafusion_common::internal_datafusion_err!(
                "ParquetScanExecNode is missing required field 'base_conf'"
            )
        })?;

        let schema: Arc<Schema> = Arc::new(
            base_conf
                .schema
                .as_ref()
                .ok_or_else(|| {
                    datafusion_common::internal_datafusion_err!(
                        "FileScanExecConf is missing required field 'schema'"
                    )
                })?
                .try_into()?,
        );

        // The predicate was serialized against the scan's output schema, so it
        // must be decoded against the projected schema when a projection is
        // present.
        let predicate_schema = if !base_conf.projection.is_empty() {
            let projected_fields: Vec<_> = base_conf
                .projection
                .iter()
                .map(|&i| schema.field(i as usize).clone())
                .collect();
            Arc::new(Schema::new(projected_fields))
        } else {
            schema
        };

        let predicate = predicate
            .as_ref()
            .map(|expr| ctx.decode_expr(expr, predicate_schema.as_ref()))
            .transpose()?;
        let sort_order_for_reorder = sort_order_for_reorder
            .as_ref()
            .map(|ordering| {
                optional_ordering_try_from_proto(
                    &ordering.physical_sort_expr_nodes,
                    &ctx.expr_ctx(predicate_schema.as_ref()),
                )
            })
            .transpose()?
            .flatten();
        let metadata_size_hint = metadata_size_hint
            .map(|hint| usize_from_wire(hint, "ParquetSource", "metadata_size_hint"))
            .transpose()?;

        let preferred_extremum = preferred_extremum
            .as_ref()
            .map(|order| {
                PhysicalSortExpr::try_from_proto(
                    order,
                    &ctx.expr_ctx(predicate_schema.as_ref()),
                )
            })
            .transpose()?;
        let mut options = TableParquetOptions::default();
        if let Some(table_options) = parquet_options.as_ref() {
            options = table_options.try_into()?;
        }

        let table_schema = FileScanConfig::parse_table_schema_from_proto(base_conf)?;
        let object_store_url = match base_conf.object_store_url.is_empty() {
            false => ObjectStoreUrl::parse(&base_conf.object_store_url)?,
            true => ObjectStoreUrl::local_filesystem(),
        };
        let store = ctx
            .task_ctx()
            .runtime_env()
            .object_store(object_store_url)?;
        let task_ctx = ctx.task_ctx();
        let cache_manager = &task_ctx.runtime_env().cache_manager;
        let reader_factory = Arc::new(
            CachedParquetFileReaderFactory::new(
                store,
                cache_manager.get_file_metadata_cache(),
            )
            .with_condition_cache(cache_manager.get_condition_cache()),
        );

        let mut source = ParquetSource::new(table_schema)
            .with_parquet_file_reader_factory(reader_factory)
            .with_table_parquet_options(options);
        source.sort_order_for_reorder = sort_order_for_reorder;
        source.reverse_row_groups = *reverse_row_groups;
        source.metadata_size_hint = metadata_size_hint;

        if let Some(order) = preferred_extremum {
            source.set_preferred_extremum(order);
        }
        if let Some(predicate) = predicate {
            source = source.with_predicate(predicate);
        }
        let base_config =
            FileScanConfig::try_from_proto(base_conf, ctx, Arc::new(source))?;
        Ok(DataSourceExec::from_data_source(base_config))
    }
}

/// Returns the a [`TableSchema`] containing a [`RowNumber`] virtual column and a [`Column`] expression referencing its row index column.
/// The expression is then merged into a projection.
///
/// - If the schema already has a virtual column with the [`RowNumber`] type, it returns the schema unchanged.
/// - If the schema doesn't have the appropriate virtual column, it returns a modified schema with the virtual column appended to it.
fn table_schema_with_row_index_col(table_schema: &TableSchema) -> (TableSchema, Column) {
    // If we can find a virtual column with the `RowNumber` type, we just return the schema
    // and create the appropriate `column` we're going to use
    if let Some((idx, field)) =
        table_schema
            .virtual_columns()
            .iter()
            .enumerate()
            .find(|(_, field)| {
                field
                    .extension_type_name()
                    .is_some_and(|name| name == RowNumber::NAME)
            })
    {
        let virtual_offset = table_schema.file_schema().fields().len()
            + table_schema.table_partition_cols().len();

        return (
            table_schema.clone(),
            Column::new(field.name(), virtual_offset + idx),
        );
    }

    // The hidden field is shared across all files in this scan, but it must
    // have a unique table-schema name because later rewrites resolve it by
    // column name and index.
    let base_row_index_name = "__datafusion_file_row_index";
    let mut row_index_name = base_row_index_name.to_string();
    let mut suffix = 0;
    while table_schema
        .table_schema()
        .field_with_name(&row_index_name)
        .is_ok()
    {
        suffix += 1;
        row_index_name = format!("{base_row_index_name}_{suffix}");
    }

    let row_index_table_idx = table_schema.table_schema().fields().len();
    let row_index_field = Arc::new(
        Field::new(&row_index_name, DataType::Int64, true).with_extension_type(RowNumber),
    );
    (
        TableSchema::builder(Arc::clone(table_schema.file_schema()))
            .with_table_partition_cols(table_schema.table_partition_cols().clone())
            .with_virtual_columns(
                table_schema
                    .virtual_columns()
                    .iter()
                    .cloned()
                    .chain([row_index_field])
                    .collect::<Fields>(),
            )
            .build(),
        Column::new(&row_index_name, row_index_table_idx),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::any::Any;
    use std::collections::HashSet;

    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::ScalarValue;
    use datafusion_datasource::PartitionedFile;
    use datafusion_datasource::file_compression_type::FileCompressionType;
    use datafusion_datasource::file_scan_config::{FileRead, FileScanConfigBuilder};
    use datafusion_datasource::source::DataSourceExec;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column, lit};
    use datafusion_physical_expr_adapter::{
        DefaultPhysicalExprAdapterFactory, PhysicalExprAdapter,
        PhysicalExprAdapterFactory,
    };
    use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::fingerprint::{
        Fingerprint, PlanFingerprint, fingerprint_plan, no_rule,
    };

    fn columns() -> SchemaRef {
        let fields = ["a", "b"].map(|name| Field::new(name, DataType::Int64, true));
        Arc::new(Schema::new(fields.to_vec()))
    }

    /// A source that applies the filters it is given.
    fn source() -> ParquetSource {
        ParquetSource::new(columns()).with_pushdown_filters(true)
    }

    /// A file that its store tells from one written in its place.
    fn file(name: &str) -> PartitionedFile {
        let mut file = PartitionedFile::new(name, 100);
        file.object_meta.e_tag = Some("1".to_string());
        file
    }

    /// A scan of the file `a` by `source`, as `change` makes it.
    fn scan_by(
        source: ParquetSource,
        change: &dyn Fn(FileScanConfigBuilder) -> FileScanConfigBuilder,
    ) -> Arc<dyn ExecutionPlan> {
        let url = ObjectStoreUrl::parse("s3://bucket").unwrap();
        let builder = FileScanConfigBuilder::new(url, Arc::new(source));
        DataSourceExec::from_data_source(change(builder.with_file(file("a"))).build())
    }

    fn of(plan: &Arc<dyn ExecutionPlan>) -> PlanFingerprint {
        fingerprint_plan(plan.as_ref(), &Fingerprint::from_bytes([1; 16]), &no_rule)
    }

    fn scan(
        change: &dyn Fn(FileScanConfigBuilder) -> FileScanConfigBuilder,
    ) -> Result<Fingerprint, NoFingerprint> {
        of(&scan_by(source(), change)).fingerprint
    }

    fn all_distinct(fingerprints: &[Result<Fingerprint, NoFingerprint>]) {
        let distinct = fingerprints.iter().cloned().map(Result::unwrap);
        assert_eq!(distinct.collect::<HashSet<_>>().len(), fingerprints.len());
    }

    #[test]
    fn partitions_derive_a_scan_once_and_copies_with_another_filter_apart() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let filter = |value: i32| -> Arc<dyn PhysicalExpr> { lit(value) };
        let source = ParquetSource::new(schema).with_predicate(filter(1));
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(source.clone()),
        )
        .build();
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let factory = source.reader_factory(store);
        let shared = DerivedOnce::default();
        let derived = |source: &ParquetSource| {
            shared
                .of_source(|| source.derive_scan(&config, &factory))
                .unwrap()
        };
        let first = derived(&source);
        // The partitions run copies of the source, each with its batch size.
        let sibling = source.with_batch_size(10);
        let sibling = sibling.downcast_ref::<ParquetSource>().unwrap();
        assert!(Arc::ptr_eq(&first, &derived(sibling)));
        assert!(first.is_of(sibling));
        assert!(!first.is_of(&source.clone().with_predicate(filter(2))));
    }

    #[test]
    fn every_parameter_of_a_scan_changes_the_fingerprint() {
        let changed = |change: &dyn Fn(&mut PartitionedFile)| {
            let mut file = file("b");
            change(&mut file);
            scan(&|scan| scan.with_file(file.clone()))
        };
        let elsewhere = {
            let url = ObjectStoreUrl::parse("s3://other").unwrap();
            let scan = FileScanConfigBuilder::new(url, Arc::new(source()));
            let scan =
                DataSourceExec::from_data_source(scan.with_file(file("a")).build());
            of(&(scan as Arc<dyn ExecutionPlan>)).fingerprint
        };
        let fingerprints = [
            scan(&|scan| scan),
            elsewhere,
            // Another file beside the first: what its store says of it, what
            // the scan reads of it, and what the scan reads it as.
            changed(&|_| ()),
            changed(&|file| file.object_meta.size = 101),
            changed(&|file| file.object_meta.e_tag = Some("2".to_string())),
            changed(&|file| file.object_meta.version = Some("1".to_string())),
            changed(&|file| file.object_meta.last_modified = chrono::Utc::now()),
            changed(&|file| *file = file.clone().with_range(0, 50)),
            changed(&|file| {
                let values = vec![ScalarValue::Int64(Some(1))];
                *file = file.clone().with_partition_values(values);
            }),
            changed(&|file| {
                let values = vec![ScalarValue::Int32(Some(1))];
                *file = file.clone().with_partition_values(values);
            }),
            changed(&|file| *file = file.clone().with_arrow_schema(columns())),
            scan(&|scan| scan.with_limit(Some(10))),
            scan(&|scan| scan.with_limit(Some(11))),
            scan(&|scan| scan.with_file_compression_type(FileCompressionType::GZIP)),
        ];
        all_distinct(&fingerprints);
        assert_eq!(fingerprints[0], scan(&|scan| scan));
    }

    #[test]
    fn every_parameter_of_a_parquet_source_changes_the_fingerprint() {
        let by = |source: ParquetSource| of(&scan_by(source, &|scan| scan)).fingerprint;
        let above = |value: i64| -> Arc<dyn PhysicalExpr> {
            let a = Arc::new(Column::new("a", 0));
            Arc::new(BinaryExpr::new(
                a,
                datafusion_expr::Operator::Gt,
                lit(value),
            ))
        };
        let other = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        let partitioned = TableSchema::builder(columns())
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "p",
                DataType::Int64,
                true,
            ))])
            .build();
        let fingerprints = [
            by(source()),
            by(ParquetSource::new(Arc::new(other)).with_pushdown_filters(true)),
            by(ParquetSource::new(partitioned).with_pushdown_filters(true)),
            by(source().with_predicate(above(1))),
            by(source().with_predicate(above(2))),
            // The options of the source, of which some change what a filter
            // keeps and none is told from the others.
            by(source().with_pushdown_filters(false)),
            by(source().with_reorder_filters(true)),
            by(source().with_statistics_bounds(true)),
            by(source().with_distinct_values(true)),
            by(source().with_reverse_row_groups(true)),
            by(source().with_enable_page_index(false)),
            by(source().with_bloom_filter_on_read(false)),
            of(&scan_by(source(), &|scan| {
                scan.with_projection_indices(Some(vec![1])).unwrap()
            }))
            .fingerprint,
        ];
        all_distinct(&fingerprints);
        // A source that only prunes with its filter returns rows that the
        // filter drops.
        let pruning = source().with_pushdown_filters(false);
        let reason = by(pruning.with_predicate(above(1))).unwrap_err();
        assert!(reason.reason().contains("without applying it"), "{reason}");
    }

    /// A scan whose files are read as a provider of their schemas says has
    /// no fingerprint: what a file is read as follows from rules of the
    /// provider's own.
    #[test]
    fn a_scan_with_a_file_schema_provider_has_no_fingerprint() {
        #[derive(Debug)]
        struct Fixed(SchemaRef);

        impl ParquetFileSchemaProvider for Fixed {
            fn schema(
                &self,
                _: &parquet::schema::types::SchemaDescriptor,
            ) -> datafusion_common::Result<SchemaRef> {
                Ok(Arc::clone(&self.0))
            }
        }

        let provider = Arc::new(Fixed(columns()));
        let provided = source().with_schema_provider(provider);
        let reason = of(&scan_by(provided, &|scan| scan))
            .fingerprint
            .unwrap_err();
        assert!(reason.reason().contains("schema provider"), "{reason}");
        assert!(of(&scan_by(source(), &|scan| scan)).fingerprint.is_ok());
    }

    #[test]
    fn a_scan_fetch_distinguishes_file_order_and_partition_boundaries() {
        use datafusion_datasource::file_groups::FileGroup;
        let key = |groups: &[&[&str]], limit| {
            scan(&|builder| {
                let groups = groups
                    .iter()
                    .map(|names| {
                        FileGroup::new(names.iter().map(|name| file(name)).collect())
                    })
                    .collect();
                builder.with_file_groups(groups).with_limit(limit)
            })
            .unwrap()
        };
        let ordered: &[&[&str]] = &[&["a", "b"]];
        let reversed: &[&[&str]] = &[&["b", "a"]];
        let split: &[&[&str]] = &[&["a"], &["b"]];
        assert_eq!(key(ordered, None), key(split, None));
        assert_eq!(key(ordered, None), key(reversed, None));
        assert_ne!(key(ordered, Some(1)), key(split, Some(1)));
        assert_ne!(key(ordered, Some(1)), key(reversed, Some(1)));
    }

    #[test]
    fn a_scan_with_a_limit_is_told_by_the_order_it_keeps_to() {
        let ordered = |name: &str, index: usize| {
            let column = Arc::new(Column::new(name, index));
            vec![LexOrdering::new(vec![PhysicalSortExpr::new_default(column)]).unwrap()]
        };
        // The scan of files in `orderings`, which a scan always keeps to, and
        // in the order of the files if `kept` too.
        let first = |orderings: Vec<LexOrdering>, kept: bool, limit: Option<usize>| {
            let scan = scan_by(source(), &|scan| {
                scan.with_output_ordering(orderings.clone())
                    .with_preserve_order(kept)
            });
            let scan = match limit {
                Some(limit) => scan.with_fetch(Some(limit)).unwrap(),
                None => scan,
            };
            of(&scan)
        };
        let in_order = first(ordered("a", 0), false, Some(10));
        let in_any = first(vec![], false, Some(10));
        let in_another = first(ordered("b", 1), false, Some(10));
        let in_file_order = first(vec![], true, Some(10));
        for scan in [&in_order, &in_any, &in_another, &in_file_order] {
            assert!(scan.fingerprint.is_ok(), "{scan:?}");
            assert!(scan.any_valid);
        }
        // The first rows in the order of the files are not the first that
        // the scan comes to, nor the first in another order.
        assert_ne!(in_order.fingerprint, in_any.fingerprint);
        assert_ne!(in_order.fingerprint, in_another.fingerprint);
        assert_ne!(in_file_order.fingerprint, in_any.fingerprint);
        assert_eq!(in_order, first(ordered("a", 0), false, Some(10)));
        // A scan with an output ordering keeps to the order of its files
        // whether or not it is told to, as since DataFusion 56.
        assert_eq!(in_order, first(ordered("a", 0), true, Some(10)));
        // The rule of the scan says as much to whoever asks it alone.
        let written = |orderings: Vec<LexOrdering>, kept: bool| {
            let scan = scan_by(source(), &|scan| {
                scan.with_output_ordering(orderings.clone())
                    .with_preserve_order(kept)
                    .with_limit(Some(10))
            });
            let mut state = Fingerprinter::part();
            scan.fingerprint(&mut state).unwrap();
            state.finish()
        };
        assert_eq!(
            written(ordered("a", 0), true),
            written(ordered("a", 0), false)
        );
        assert_ne!(written(vec![], true), written(vec![], false));
        // Without a limit the scan returns the same rows either way.
        let all = first(ordered("a", 0), true, None);
        assert!(!all.any_valid);
        assert_eq!(
            all.fingerprint,
            first(ordered("a", 0), false, None).fingerprint
        );
        assert_eq!(all.fingerprint, first(vec![], false, None).fingerprint);
    }

    /// A factory of another kind than the default, which adapts as it does.
    #[derive(Debug)]
    struct Renaming {
        told: bool,
    }

    impl PhysicalExprAdapterFactory for Renaming {
        fn create(
            &self,
            logical_file_schema: SchemaRef,
            physical_file_schema: SchemaRef,
        ) -> datafusion_common::Result<Arc<dyn PhysicalExprAdapter>> {
            DefaultPhysicalExprAdapterFactory
                .create(logical_file_schema, physical_file_schema)
        }

        fn fingerprint(&self, _state: &mut Fingerprinter) -> Result<(), NoFingerprint> {
            match self.told {
                true => Ok(()),
                false => Err(NoFingerprint::no_rule::<Self>()),
            }
        }
    }

    #[test]
    fn the_factories_that_adapt_files_are_told_by_their_kind() {
        let adapted = |factory: Option<Arc<dyn PhysicalExprAdapterFactory>>| {
            scan(&|scan| scan.with_expr_adapter(factory.clone()))
        };
        // Two kinds of factory whose rules write nothing.
        let fingerprints = [
            adapted(None),
            adapted(Some(Arc::new(DefaultPhysicalExprAdapterFactory))),
            adapted(Some(Arc::new(Renaming { told: true }))),
        ];
        all_distinct(&fingerprints);
        assert!(adapted(Some(Arc::new(Renaming { told: false }))).is_err());
    }

    #[test]
    fn a_file_made_up_from_its_path_and_its_size_has_no_fingerprint_of_itself() {
        let of_file = |file: PartitionedFile| {
            let url = ObjectStoreUrl::parse("s3://bucket").unwrap();
            let scan = FileScanConfigBuilder::new(url, Arc::new(source()));
            DataSourceExec::from_data_source(scan.with_file(file).build())
                as Arc<dyn ExecutionPlan>
        };
        // Another file written at the path with the same size would be the
        // same file.
        let made_up = || PartitionedFile::new("a", 100);
        let reason = of(&of_file(made_up())).fingerprint.unwrap_err();
        assert!(reason.reason().contains("written in its place"), "{reason}");
        let mut timestamp_only = made_up();
        timestamp_only.object_meta.last_modified = chrono::Utc::now();
        assert!(of(&of_file(timestamp_only)).fingerprint.is_err());
        // What a store says of a file tells it from another.
        let told: [&dyn Fn(&mut PartitionedFile); 2] = [
            &|file| file.object_meta.e_tag = Some("1".to_string()),
            &|file| file.object_meta.version = Some("1".to_string()),
        ];
        for tell in told {
            let mut file = made_up();
            tell(&mut file);
            assert!(of(&of_file(file)).fingerprint.is_ok());
        }
        // Whoever knows that no file is written in the place of another
        // says so with a rule of its own, as for what a file carries.
        let vouched = |file: PartitionedFile, read: FileRead| {
            let salt = Fingerprint::from_bytes([1; 16]);
            let rule = |plan: &dyn ExecutionPlan, state: &mut Fingerprinter| {
                let scan = (plan as &dyn Any).downcast_ref::<DataSourceExec>()?;
                let config = scan.data_source().downcast_ref::<FileScanConfig>()?;
                Some(config.fingerprint_with(state, &|_, _| Ok(read.clone())))
            };
            fingerprint_plan(of_file(file).as_ref(), &salt, &rule).fingerprint
        };
        assert!(vouched(made_up(), FileRead::Range).is_ok());
        let carrying = || file("a").with_extension(7usize);
        let reason = of(&of_file(carrying())).fingerprint.unwrap_err();
        assert!(
            reason.reason().contains("carries with its files"),
            "{reason}"
        );
        assert!(vouched(carrying(), FileRead::Range).is_ok());
        // A file of which the scan reads what another entry is told to
        // read, and has no such entry.
        let reason = vouched(made_up(), FileRead::Shared).unwrap_err();
        assert!(reason.reason().contains("and not the rest"), "{reason}");
    }

    #[test]
    fn partition_metrics_exclude_derived_plan_metrics() {
        use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
        use datafusion_datasource::source::DataSourceExec;
        use datafusion_execution::object_store::ObjectStoreUrl;
        use datafusion_physical_plan::ExecutionPlan;
        use datafusion_physical_plan::metrics::MetricBuilder;

        let source = Arc::new(ParquetSource::new(Arc::new(Schema::empty())));
        let metrics = source.metrics().clone();
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
        assert_eq!(plan.metrics().unwrap().for_partition(0).iter().count(), 0);
        MetricBuilder::new(&metrics).output_rows(0).add(10);
        MetricBuilder::new(&metrics).output_rows(1).add(20);
        MetricBuilder::new(&metrics).global_counter("global").add(1);
        let selected = plan.metrics().unwrap().for_partition(0);
        assert_eq!(selected.output_rows(), Some(10));
        assert!(selected.iter().all(|m| m.partition() == Some(0)));
        let full = plan.metrics().unwrap();
        assert_eq!(full.output_rows(), Some(30));
        assert!(
            full.iter().any(
                |m| m.value().name() == "output_rows_skew" && m.partition().is_none()
            )
        );
        MetricBuilder::new(&metrics).output_rows(0).add(5);
        assert_eq!(selected.output_rows(), Some(10));
        assert_eq!(
            plan.metrics().unwrap().for_partition(0).output_rows(),
            Some(15)
        );
    }

    #[test]
    fn test_reverse_scan_default_value() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());
        let source = ParquetSource::new(schema);

        assert!(!source.reverse_row_groups());
    }

    #[test]
    fn test_reverse_scan_with_setter() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());

        let source = ParquetSource::new(schema.clone()).with_reverse_row_groups(true);
        assert!(source.reverse_row_groups());

        let source = source.with_reverse_row_groups(false);
        assert!(!source.reverse_row_groups());
    }

    #[test]
    fn test_reverse_scan_clone_preserves_value() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());

        let source = ParquetSource::new(schema).with_reverse_row_groups(true);
        let cloned = source.clone();

        assert!(cloned.reverse_row_groups());
        assert_eq!(source.reverse_row_groups(), cloned.reverse_row_groups());
    }

    #[test]
    fn test_reverse_scan_with_other_options() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());
        let options = TableParquetOptions::default();

        let source = ParquetSource::new(schema)
            .with_table_parquet_options(options)
            .with_metadata_size_hint(8192)
            .with_reverse_row_groups(true);

        assert!(source.reverse_row_groups());
        assert_eq!(source.metadata_size_hint, Some(8192));
    }

    #[test]
    fn test_reverse_scan_builder_pattern() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());

        let source = ParquetSource::new(schema)
            .with_reverse_row_groups(true)
            .with_reverse_row_groups(false)
            .with_reverse_row_groups(true);

        assert!(source.reverse_row_groups());
    }

    #[test]
    fn test_reverse_scan_independent_of_predicate() {
        use arrow::datatypes::Schema;
        use datafusion_physical_expr::expressions::lit;

        let schema = Arc::new(Schema::empty());
        let predicate = lit(true);

        let source = ParquetSource::new(schema)
            .with_predicate(predicate)
            .with_reverse_row_groups(true);

        assert!(source.reverse_row_groups());
        assert!(source.filter().is_some());
    }

    /// Render a `ParquetSource`'s `fmt_extra` output as a `String` for
    /// inspection in tests.
    fn render_fmt_extra(source: &ParquetSource, t: DisplayFormatType) -> String {
        use std::fmt::Display;

        struct Wrap<'a> {
            source: &'a ParquetSource,
            t: DisplayFormatType,
        }
        impl Display for Wrap<'_> {
            fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
                self.source.fmt_extra(self.t, f)
            }
        }
        Wrap { source, t }.to_string()
    }

    /// EXPLAIN must surface a `dynamic_rg_pruning=eligible` marker when the
    /// predicate carries a `DynamicFilterPhysicalExpr`. This is the
    /// plan-time signal that the runtime row-group pruner will fire at
    /// every RG boundary.
    #[test]
    fn fmt_extra_marks_dynamic_predicate_as_pruning_eligible() {
        use arrow::datatypes::{DataType, Field, Schema};
        use datafusion_physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};

        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("v", 0))],
            lit(true),
        )) as Arc<dyn PhysicalExpr>;

        let source =
            ParquetSource::new(Arc::clone(&schema)).with_predicate(Arc::clone(&dynamic));

        let rendered = render_fmt_extra(&source, DisplayFormatType::Default);
        assert!(
            rendered.contains("dynamic_rg_pruning=eligible"),
            "expected marker in Default fmt_extra, got: {rendered}"
        );

        let rendered_verbose = render_fmt_extra(&source, DisplayFormatType::Verbose);
        assert!(
            rendered_verbose.contains("dynamic_rg_pruning=eligible"),
            "expected marker in Verbose fmt_extra, got: {rendered_verbose}"
        );
    }

    /// EXPLAIN must NOT show the dynamic-RG-pruning marker when the
    /// predicate is purely static — the optimization will not fire, so
    /// surfacing it would mislead the reader.
    #[test]
    fn fmt_extra_omits_marker_for_static_predicate() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());
        let predicate = lit(true);
        let source = ParquetSource::new(schema).with_predicate(predicate);

        let rendered = render_fmt_extra(&source, DisplayFormatType::Default);
        assert!(
            !rendered.contains("dynamic_rg_pruning"),
            "did not expect marker for static predicate, got: {rendered}"
        );
    }

    /// EXPLAIN must NOT show the marker when there is no predicate at all
    /// (e.g. unfiltered table scan).
    #[test]
    fn fmt_extra_omits_marker_when_no_predicate() {
        use arrow::datatypes::Schema;

        let schema = Arc::new(Schema::empty());
        let source = ParquetSource::new(schema);

        let rendered = render_fmt_extra(&source, DisplayFormatType::Default);
        assert!(
            !rendered.contains("dynamic_rg_pruning"),
            "did not expect marker for predicate-less scan, got: {rendered}"
        );
    }

    /// Helpers for the `try_pushdown_sort` regression tests below.
    mod pushdown_sort_helpers {
        use super::*;
        use arrow::compute::SortOptions;
        use arrow::datatypes::{DataType, Field, Schema};
        use datafusion_physical_expr::expressions::Column;
        use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;

        pub(super) fn schema_with_a_int() -> Arc<Schema> {
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]))
        }

        pub(super) fn sort_expr_on(
            schema: &Arc<Schema>,
            name: &str,
            descending: bool,
        ) -> PhysicalSortExpr {
            let idx = schema.index_of(name).unwrap();
            PhysicalSortExpr {
                expr: Arc::new(Column::new(name, idx)),
                options: SortOptions {
                    descending,
                    nulls_first: true,
                },
            }
        }
    }

    /// When neither natural nor reversed ordering matches the request,
    /// but the sort column is a plain `Column` present in the file
    /// schema, `try_pushdown_sort` returns `Inexact` with
    /// `sort_order_for_reorder` set so the opener can reorder row
    /// groups by min/max statistics at runtime.
    #[test]
    fn try_pushdown_sort_returns_inexact_when_column_in_schema_asc() {
        use datafusion_physical_expr::EquivalenceProperties;
        use pushdown_sort_helpers::*;

        let schema = schema_with_a_int();
        let source = ParquetSource::new(Arc::clone(&schema));
        let order = vec![sort_expr_on(&schema, "a", false)];
        // No declared natural ordering on the source.
        let eq = EquivalenceProperties::new(Arc::clone(&schema));

        let result = source.try_pushdown_sort(&order, &eq).unwrap();

        let SortOrderPushdownResult::Inexact { inner } = result else {
            panic!("expected Inexact, got a different variant");
        };
        // Downcast back to `ParquetSource` to inspect the fields the
        // opener reads to drive `reorder_by_statistics` / `reverse`.
        let inner_parquet = inner
            .downcast_ref::<ParquetSource>()
            .expect("inner is ParquetSource");
        let sort_order = inner_parquet
            .sort_order_for_reorder
            .as_ref()
            .expect("sort_order_for_reorder must be set so the opener can reorder");
        assert_eq!(sort_order.first().expr.to_string(), "a@0");
        // ASC request must not flip RG iteration order.
        assert!(
            !inner_parquet.reverse_row_groups(),
            "ASC request must not set reverse_row_groups",
        );
    }

    /// A projection that renames the sort column, as Spark's does when the
    /// query selects only it, still reorders by the table's column.
    #[test]
    fn try_pushdown_sort_reorders_by_the_column_an_alias_renames() {
        use arrow::datatypes::{DataType, Field, Schema};
        use datafusion_physical_expr::EquivalenceProperties;
        use datafusion_physical_expr::expressions::Column;
        use datafusion_physical_expr::projection::ProjectionExpr;
        use pushdown_sort_helpers::*;

        let schema = schema_with_a_int();
        let mut source = ParquetSource::new(Arc::clone(&schema));
        source.projection = ProjectionExprs::new([ProjectionExpr::new(
            Arc::new(Column::new("a", 0)),
            "x",
        )]);
        let output = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let order = vec![sort_expr_on(&output, "x", false)];
        let eq = EquivalenceProperties::new(Arc::clone(&output));

        let result = source.try_pushdown_sort(&order, &eq).unwrap();

        let SortOrderPushdownResult::Inexact { inner } = result else {
            panic!("expected Inexact, got a different variant");
        };
        let inner_parquet = inner
            .downcast_ref::<ParquetSource>()
            .expect("inner is ParquetSource");
        let sort_order = inner_parquet
            .sort_order_for_reorder
            .as_ref()
            .expect("sort_order_for_reorder must be set so the opener can reorder");
        assert_eq!(sort_order.first().expr.to_string(), "a@0");
    }

    /// Same as above but for DESC. `reverse_row_groups` must also be
    /// `true` so the opener flips iteration order.
    #[test]
    fn try_pushdown_sort_returns_inexact_when_column_in_schema_desc() {
        use datafusion_physical_expr::EquivalenceProperties;
        use pushdown_sort_helpers::*;

        let schema = schema_with_a_int();
        let source = ParquetSource::new(Arc::clone(&schema));
        let order = vec![sort_expr_on(&schema, "a", true)];
        let eq = EquivalenceProperties::new(Arc::clone(&schema));

        let result = source.try_pushdown_sort(&order, &eq).unwrap();

        let SortOrderPushdownResult::Inexact { inner } = result else {
            panic!("expected Inexact, got a different variant");
        };
        let inner_parquet = inner
            .downcast_ref::<ParquetSource>()
            .expect("inner is ParquetSource");
        assert!(inner_parquet.sort_order_for_reorder.is_some());
        assert!(
            inner_parquet.reverse_row_groups(),
            "DESC request must set reverse_row_groups",
        );
    }

    /// A non-`Column` leading sort expression (e.g. `a + 1`,
    /// `date_trunc('hour', ts)`) with no declared source ordering
    /// yields `Unsupported` — parquet stats need a column name to
    /// look up min/max, and there's no source ordering to reverse.
    #[test]
    fn try_pushdown_sort_returns_unsupported_for_non_column_sort_expr() {
        use arrow::compute::SortOptions;
        use datafusion_physical_expr::EquivalenceProperties;
        use datafusion_physical_expr::expressions::{BinaryExpr, Column, lit};
        use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
        use pushdown_sort_helpers::*;

        let schema = schema_with_a_int();
        let source = ParquetSource::new(Arc::clone(&schema));

        // `a + 1` — not a plain Column.
        let order = vec![PhysicalSortExpr {
            expr: Arc::new(BinaryExpr::new(
                Arc::new(Column::new("a", 0)),
                datafusion_expr::Operator::Plus,
                lit(1i32),
            )),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }];
        let eq = EquivalenceProperties::new(Arc::clone(&schema));

        let result = source.try_pushdown_sort(&order, &eq).unwrap();
        assert!(
            matches!(result, SortOrderPushdownResult::Unsupported),
            "non-Column sort expression must yield Unsupported",
        );
    }

    /// A sort column missing from the file schema with no declared
    /// source ordering yields `Unsupported` — there are no parquet
    /// stats for that column and no source ordering to reverse.
    #[test]
    fn try_pushdown_sort_returns_unsupported_when_column_not_in_file_schema() {
        use arrow::compute::SortOptions;
        use datafusion_physical_expr::EquivalenceProperties;
        use datafusion_physical_expr::expressions::Column;
        use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
        use pushdown_sort_helpers::*;

        let schema = schema_with_a_int();
        let source = ParquetSource::new(Arc::clone(&schema));

        // Reference a column ("b") that does not exist in the file
        // schema (which only has "a"). The Column expression itself is
        // well-formed; only its name is unknown to the file.
        let order = vec![PhysicalSortExpr {
            expr: Arc::new(Column::new("b", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }];
        let eq = EquivalenceProperties::new(Arc::clone(&schema));

        let result = source.try_pushdown_sort(&order, &eq).unwrap();
        assert!(
            matches!(result, SortOrderPushdownResult::Unsupported),
            "column not in file schema must yield Unsupported",
        );
    }

    /// Regression: when the source declares `[a DESC]` and the request is
    /// `[a ASC]`, both `column_in_file_schema` and `reversed_satisfies`
    /// are true. `reverse_row_groups` must follow the *request's*
    /// direction (false for ASC) — not the source's, and not the OR of
    /// both signals. The opener's stats-based reorder produces
    /// ASC-by-min, so an ASC request needs no further flip; flipping
    /// would incorrectly emit DESC.
    #[test]
    fn try_pushdown_sort_source_desc_request_asc_does_not_reverse() {
        use datafusion_physical_expr::EquivalenceProperties;
        use pushdown_sort_helpers::*;

        let schema = schema_with_a_int();
        let source = ParquetSource::new(Arc::clone(&schema));
        // Source declares `[a DESC]`.
        let mut eq = EquivalenceProperties::new(Arc::clone(&schema));
        eq.add_ordering(vec![sort_expr_on(&schema, "a", true)]);
        // Request `[a ASC]`.
        let order = vec![sort_expr_on(&schema, "a", false)];

        let result = source.try_pushdown_sort(&order, &eq).unwrap();

        let SortOrderPushdownResult::Inexact { inner } = result else {
            panic!("expected Inexact, got a different variant");
        };
        let inner_parquet = inner
            .downcast_ref::<ParquetSource>()
            .expect("inner is ParquetSource");
        assert!(
            inner_parquet.sort_order_for_reorder.is_some(),
            "sort_order_for_reorder must be set",
        );
        assert!(
            !inner_parquet.reverse_row_groups(),
            "ASC request on source-DESC must not set reverse_row_groups; \
             a stale `reversed_satisfies || is_descending` formula would \
             incorrectly flip iteration to DESC after the stats reorder",
        );
    }

    /// A sort column that is *not* in the file schema (here: a partition
    /// column `b`) but the source's *reversed* declared ordering does
    /// satisfy the request. Pushdown fires via the reversed-equivalence
    /// path; `sort_order_for_reorder` is still set (so EXPLAIN reflects
    /// what the source was asked to approximate, even though the opener
    /// will skip its stats reorder because `b` has no per-RG min/max in
    /// the parquet file), and `reverse_row_groups` is `true` because we
    /// flip the file's natural order rather than re-sort by stats.
    #[test]
    fn try_pushdown_sort_returns_inexact_via_reversed_eq_when_column_not_in_file_schema()
    {
        use arrow::compute::SortOptions;
        use arrow::datatypes::{DataType, Field, Schema};
        use datafusion_datasource::TableSchema;
        use datafusion_physical_expr::EquivalenceProperties;
        use datafusion_physical_expr::expressions::Column;
        use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;

        // File schema is just `[a]`; `b` lives as a partition column on
        // top, so it appears in the table schema but not the file schema
        // — the same shape `column_in_file_schema` discards.
        let file_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let partition_b = Arc::new(Field::new("b", DataType::Int32, true));
        let table_schema = TableSchema::builder(file_schema)
            .with_table_partition_cols(vec![partition_b])
            .build();
        let source = ParquetSource::new(table_schema);

        // EquivalenceProperties is built on the *full* table schema so
        // it can carry an ordering on `b`.
        let full_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]));
        // Construct the request first, then derive the declared
        // ordering as its reverse, so `ordering_satisfy` on the
        // reversed-eq holds exactly. `PhysicalSortExpr::reverse` flips
        // both `descending` and `nulls_first`, so spelling the
        // declared ordering directly is error-prone.
        let request_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new("b", 1)),
            options: SortOptions {
                descending: true,
                nulls_first: true,
            },
        };
        let declared = request_expr.reverse();
        let mut eq = EquivalenceProperties::new(Arc::clone(&full_schema));
        eq.add_ordering(vec![declared]);
        let order = vec![request_expr];

        let result = source.try_pushdown_sort(&order, &eq).unwrap();

        let SortOrderPushdownResult::Inexact { inner } = result else {
            panic!("expected Inexact, got a different variant");
        };
        let inner_parquet = inner
            .downcast_ref::<ParquetSource>()
            .expect("inner is ParquetSource");
        assert!(
            inner_parquet.sort_order_for_reorder.is_some(),
            "sort_order_for_reorder must be set so EXPLAIN reflects the request",
        );
        assert!(
            inner_parquet.reverse_row_groups(),
            "request reached via reversed_satisfies (column-not-in-file-schema) \
             must set reverse_row_groups to flip the file's natural order",
        );
    }

    /// Regression: when the source's declared ordering is a non-empty
    /// *proper* prefix of the request, `try_pushdown_sort` must return
    /// `Unsupported` so that the outer `SortExec` can keep its
    /// `sort_prefix` annotation and `TopK` can early-terminate within
    /// each prefix block. Letting the Phase 3 Inexact pipeline fire
    /// would drop the source's `output_ordering`, destroying the
    /// information `EnforceSorting` needs to compute `sort_prefix`.
    #[test]
    fn try_pushdown_sort_preserves_sort_prefix_when_source_declares_prefix_ordering() {
        use arrow::compute::SortOptions;
        use arrow::datatypes::{DataType, Field, Schema};
        use datafusion_physical_expr::EquivalenceProperties;
        use datafusion_physical_expr::expressions::Column;
        use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
            Field::new("c", DataType::Int32, true),
        ]));
        let source = ParquetSource::new(Arc::clone(&schema));

        // Source declares `[a DESC, b ASC NULLS LAST]` — the same prefix
        // the SortExec input will see.
        let mut eq = EquivalenceProperties::new(Arc::clone(&schema));
        eq.add_ordering(vec![
            PhysicalSortExpr {
                expr: Arc::new(Column::new("a", 0)),
                options: SortOptions {
                    descending: true,
                    nulls_first: true,
                },
            },
            PhysicalSortExpr {
                expr: Arc::new(Column::new("b", 1)),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            },
        ]);

        // Request `[a DESC, b ASC NULLS LAST, c DESC]` — three columns;
        // source's two-column declaration is a strict prefix.
        let order = vec![
            PhysicalSortExpr {
                expr: Arc::new(Column::new("a", 0)),
                options: SortOptions {
                    descending: true,
                    nulls_first: true,
                },
            },
            PhysicalSortExpr {
                expr: Arc::new(Column::new("b", 1)),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            },
            PhysicalSortExpr {
                expr: Arc::new(Column::new("c", 2)),
                options: SortOptions {
                    descending: true,
                    nulls_first: true,
                },
            },
        ];

        let result = source.try_pushdown_sort(&order, &eq).unwrap();
        assert!(
            matches!(result, SortOrderPushdownResult::Unsupported),
            "source ordering [a DESC, b ASC NULLS LAST] is a proper prefix \
             of the request — `try_pushdown_sort` must return Unsupported so \
             the SortExec sort_prefix optimisation can fire",
        );
    }

    /// Helpers for the `reorder_files` regression tests below.
    mod reorder_files_helpers {
        use super::*;
        use datafusion_common::stats::Precision;
        use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
        use datafusion_datasource::PartitionedFile;

        pub(super) fn file_with_min(name: &str, min: Option<i32>) -> PartitionedFile {
            let mut pf = PartitionedFile::new(name.to_string(), 0);
            let min_value = min
                .map(|v| Precision::Exact(ScalarValue::Int32(Some(v))))
                .unwrap_or(Precision::Absent);
            pf.statistics = Some(Arc::new(Statistics {
                num_rows: Precision::Absent,
                total_byte_size: Precision::Absent,
                column_statistics: vec![ColumnStatistics {
                    null_count: Precision::Absent,
                    max_value: Precision::Absent,
                    min_value,
                    sum_value: Precision::Absent,
                    distinct_count: Precision::Absent,
                    byte_size: Precision::Absent,
                }],
            }));
            pf
        }

        pub(super) fn names(files: &[PartitionedFile]) -> Vec<&str> {
            files
                .iter()
                .map(|f| f.object_meta.location.as_ref())
                .collect()
        }
    }

    #[test]
    fn scalar_extremum_probes_two_files_and_preserves_the_remaining_order() {
        use datafusion_common::ScalarValue;
        use datafusion_common::stats::Precision;
        use reorder_files_helpers::{file_with_min, names};

        let files = [
            ("a", 2, 6),
            ("b", 9, 90),
            ("c", 8, 40),
            ("d", 1, 100),
            ("e", 5, 50),
        ]
        .map(|(name, min, max)| {
            let mut file = file_with_min(name, Some(min));
            Arc::make_mut(file.statistics.as_mut().unwrap()).column_statistics[0]
                .max_value = Precision::Exact(ScalarValue::Int32(Some(max)));
            file
        });
        let asc = PhysicalSortExpr::new_default(Arc::new(Column::new("val", 0)));
        for (order, expected) in [
            (asc.clone(), ["d", "a", "b", "c", "e"]),
            (asc.reverse(), ["d", "b", "a", "c", "e"]),
        ] {
            let reordered =
                crate::sort::prioritize_extremum_files(files.to_vec(), &order);
            assert_eq!(names(&reordered), expected);
        }
    }

    /// ASC TopK: `reorder_files` keys off file `min` and sorts ASC,
    /// so the file with the smallest `min` is read first. This
    /// matches `PreparedAccessPlan::reorder_by_statistics` at the
    /// row-group level (also `min ASC`).
    #[test]
    fn reorder_files_sorts_asc_by_min_for_asc_request() {
        use pushdown_sort_helpers::*;
        use reorder_files_helpers::*;

        let schema = schema_with_a_int();
        let mut source = ParquetSource::new(Arc::clone(&schema));
        source.sort_order_for_reorder =
            Some(LexOrdering::new(vec![sort_expr_on(&schema, "a", false)]).unwrap());
        // ASC request → `reverse_row_groups` left at its default `false`.

        let reordered = source.reorder_files(vec![
            file_with_min("middle", Some(50)),
            file_with_min("small", Some(10)),
            file_with_min("large", Some(100)),
        ]);

        assert_eq!(names(&reordered), vec!["small", "middle", "large"]);
    }

    /// DESC TopK: same `min` key, but sorted DESC — file with the
    /// largest `min` first. Mirrors the row-group strategy of
    /// "ASC-by-min then `reverse`".
    #[test]
    fn reorder_files_sorts_desc_by_min_for_desc_request() {
        use pushdown_sort_helpers::*;
        use reorder_files_helpers::*;

        let schema = schema_with_a_int();
        let mut source =
            ParquetSource::new(Arc::clone(&schema)).with_reverse_row_groups(true);
        source.sort_order_for_reorder =
            Some(LexOrdering::new(vec![sort_expr_on(&schema, "a", true)]).unwrap());

        let reordered = source.reorder_files(vec![
            file_with_min("middle", Some(50)),
            file_with_min("small", Some(10)),
            file_with_min("large", Some(100)),
        ]);

        assert_eq!(names(&reordered), vec!["large", "middle", "small"]);
    }

    /// Files without statistics sort to the *end* so present-stats
    /// files run first regardless of direction. Verified for both
    /// ASC and DESC.
    #[test]
    fn reorder_files_pushes_missing_stats_to_the_end() {
        use pushdown_sort_helpers::*;
        use reorder_files_helpers::*;

        let schema = schema_with_a_int();
        let mut source = ParquetSource::new(Arc::clone(&schema));
        source.sort_order_for_reorder =
            Some(LexOrdering::new(vec![sort_expr_on(&schema, "a", false)]).unwrap());

        let reordered = source.reorder_files(vec![
            file_with_min("no_stats", None),
            file_with_min("has_min", Some(10)),
        ]);
        assert_eq!(names(&reordered), vec!["has_min", "no_stats"]);

        // Same for DESC.
        let mut source =
            ParquetSource::new(Arc::clone(&schema)).with_reverse_row_groups(true);
        source.sort_order_for_reorder =
            Some(LexOrdering::new(vec![sort_expr_on(&schema, "a", true)]).unwrap());
        let reordered = source.reorder_files(vec![
            file_with_min("no_stats", None),
            file_with_min("has_min", Some(10)),
        ]);
        assert_eq!(names(&reordered), vec!["has_min", "no_stats"]);
    }

    /// Multi-column TopK: when the leading column's `min` ties across
    /// files, the secondary sort key breaks the tie (lexicographic,
    /// mirroring the row-group level reorder).
    #[test]
    fn reorder_files_breaks_leading_ties_with_secondary_column() {
        use datafusion_common::stats::Precision;
        use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
        use datafusion_datasource::PartitionedFile;
        use pushdown_sort_helpers::*;
        use reorder_files_helpers::*;

        fn file_with_two_mins(
            name: &str,
            min_a: i32,
            min_b: Option<i32>,
        ) -> PartitionedFile {
            let mut pf = PartitionedFile::new(name.to_string(), 0);
            let col = |min: Option<i32>| ColumnStatistics {
                null_count: Precision::Absent,
                max_value: Precision::Absent,
                min_value: min
                    .map(|v| Precision::Exact(ScalarValue::Int32(Some(v))))
                    .unwrap_or(Precision::Absent),
                sum_value: Precision::Absent,
                distinct_count: Precision::Absent,
                byte_size: Precision::Absent,
            };
            pf.statistics = Some(Arc::new(Statistics {
                num_rows: Precision::Absent,
                total_byte_size: Precision::Absent,
                column_statistics: vec![col(Some(min_a)), col(min_b)],
            }));
            pf
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let mut source = ParquetSource::new(Arc::clone(&schema));
        source.sort_order_for_reorder = Some(
            LexOrdering::new(vec![
                sort_expr_on(&schema, "a", false),
                sort_expr_on(&schema, "b", false),
            ])
            .unwrap(),
        );

        let reordered = source.reorder_files(vec![
            file_with_two_mins("tie_late", 1, Some(300)),
            file_with_two_mins("first", 0, Some(999)),
            file_with_two_mins("tie_early", 1, Some(100)),
            file_with_two_mins("tie_no_b_stats", 1, None),
        ]);

        // `first` wins on the leading key; the `a = 1` ties order by
        // `min(b)` ASC with missing-`b`-stats last.
        assert_eq!(
            names(&reordered),
            vec!["first", "tie_early", "tie_late", "tie_no_b_stats"]
        );
    }

    /// When no sort pushdown has fired (`sort_order_for_reorder` is
    /// `None`), `reorder_files` is a no-op and preserves input order.
    #[test]
    fn reorder_files_is_a_no_op_without_pushdown() {
        use pushdown_sort_helpers::*;
        use reorder_files_helpers::*;

        let schema = schema_with_a_int();
        let source = ParquetSource::new(schema);
        // No `sort_order_for_reorder` set on the source.

        let input = vec![
            file_with_min("c", Some(30)),
            file_with_min("a", Some(10)),
            file_with_min("b", Some(20)),
        ];
        let reordered = source.reorder_files(input.clone());
        assert_eq!(names(&reordered), names(&input));
    }

    /// `sort_order_for_reorder` is surfaced in both `EXPLAIN` (Default)
    /// and `EXPLAIN VERBOSE` / `EXPLAIN ANALYZE` (Verbose) so readers
    /// and snapshot tests can see the inexact sort-pushdown fired.
    #[test]
    fn sort_order_for_reorder_shown_in_explain() {
        use pushdown_sort_helpers::*;

        // `std::fmt::Formatter` can't be constructed outside core fmt
        // machinery, so we drive `fmt_extra` through a Display adapter
        // and read the rendered string back with `format!`.
        struct DisplayHelper<'a> {
            source: &'a ParquetSource,
            mode: DisplayFormatType,
        }
        impl std::fmt::Display for DisplayHelper<'_> {
            fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
                self.source.fmt_extra(self.mode, f)
            }
        }

        let schema = schema_with_a_int();
        let mut source = ParquetSource::new(Arc::clone(&schema));
        let order = LexOrdering::new(vec![sort_expr_on(&schema, "a", false)]).unwrap();
        source.sort_order_for_reorder = Some(order);

        for mode in [DisplayFormatType::Default, DisplayFormatType::Verbose] {
            let out = format!(
                "{}",
                DisplayHelper {
                    source: &source,
                    mode,
                },
            );
            assert!(
                out.contains("sort_order_for_reorder=[a@0 ASC]"),
                "{mode:?} display must surface sort_order_for_reorder, got: {out}",
            );
        }
    }

    #[test]
    fn test_try_pushdown_filters_rejects_virtual_column_refs() {
        // Virtual columns are produced by the reader and cannot be referenced
        // inside a RowFilter. `try_pushdown_filters` must report such filters
        // as `PushedDown::No` so the FilterExec above the scan stays in
        // place — otherwise the scan would silently drop the predicate and
        // produce wrong results.
        use arrow::datatypes::{DataType, Field, FieldRef, Schema};
        use datafusion_common::config::ConfigOptions;
        use datafusion_datasource::TableSchema;
        use datafusion_expr::{col, lit as logical_lit};
        use datafusion_functions::core::expr_fn::file_row_index;
        use datafusion_physical_expr::planner::logical2physical;
        use datafusion_physical_expr_adapter::rewrite::rewrite_file_row_index_expr;
        use datafusion_physical_plan::filter_pushdown::PushedDown;
        use parquet::arrow::RowNumber;

        let file_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let row_number_field: FieldRef = Arc::new(
            Field::new("row_number", DataType::Int64, false)
                .with_extension_type(RowNumber),
        );
        let table_schema = TableSchema::builder(file_schema)
            .with_virtual_columns(vec![row_number_field])
            .build();

        let source = ParquetSource::new(table_schema).with_pushdown_filters(true);

        let full_schema = source.table_schema.table_schema();

        let pushable = logical2physical(&col("value").eq(logical_lit(1i64)), full_schema);
        let virtual_only =
            logical2physical(&col("row_number").eq(logical_lit(2i64)), full_schema);
        let mixed = logical2physical(
            &col("row_number")
                .eq(logical_lit(2i64))
                .or(col("value").eq(logical_lit(4i64))),
            full_schema,
        );
        let (_, row_index_col) = table_schema_with_row_index_col(source.table_schema());
        let row_index = rewrite_file_row_index_expr(
            logical2physical(&file_row_index().gt(logical_lit(2i64)), full_schema),
            row_index_col.name(),
            row_index_col.index(),
        )
        .expect("file_row_index should rewrite to the row_number virtual column");

        let config = ConfigOptions::default();
        let prop = source
            .try_pushdown_filters(vec![pushable, virtual_only, mixed, row_index], &config)
            .expect("try_pushdown_filters must not error");

        assert_eq!(prop.filters.len(), 4);
        assert!(
            matches!(prop.filters[0], PushedDown::Yes),
            "file-column filter should be pushable"
        );
        assert!(
            matches!(prop.filters[1], PushedDown::No),
            "filter referencing only a virtual column must not be pushed down"
        );
        assert!(
            matches!(prop.filters[2], PushedDown::No),
            "filter mixing a virtual column with a file column must not be \
             pushed down (row filter would silently drop it)"
        );
        assert!(
            matches!(prop.filters[3], PushedDown::No),
            "file_row_index() rewrites to a virtual column and must not be \
             pushed down"
        );
    }

    #[test]
    fn test_try_pushdown_filters_with_adaptive_row_filters_config() {
        use arrow::datatypes::{DataType, Field};
        use datafusion_common::config::ConfigOptions;
        use datafusion_expr::{col, lit as logical_lit};
        use datafusion_physical_expr::planner::logical2physical;
        use datafusion_physical_plan::filter_pushdown::PushedDown;

        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let filter = logical2physical(&col("a").eq(logical_lit(1)), &schema);
        let mut config = ConfigOptions::default();
        config.execution.parquet.adaptive_row_filters = true;

        let prop = ParquetSource::new(schema)
            .try_pushdown_filters(vec![filter], &config)
            .unwrap();

        assert!(matches!(prop.filters[0], PushedDown::Yes));
        let source = prop.updated_node.unwrap();
        let source = source.downcast_ref::<ParquetSource>().unwrap();
        assert!(source.adaptive_row_filters());
    }

    /// A source fed its files rules out those its predicate keeps no row of, by their
    /// statistics and partition values, and by inexact bounds only where they bound every value.
    #[test]
    fn files_are_ruled_out_by_their_statistics_and_partition_values() {
        use datafusion_common::stats::Precision;
        use datafusion_common::{ColumnStatistics, Statistics};
        use datafusion_expr::Operator;

        let file_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
        let table_schema = TableSchema::builder(Arc::clone(&file_schema))
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "p",
                DataType::Int32,
                false,
            ))])
            .build();
        let equals =
            |column: &str, index: usize, value: ScalarValue| -> Arc<dyn PhysicalExpr> {
                Arc::new(BinaryExpr::new(
                    Arc::new(Column::new(column, index)),
                    Operator::Eq,
                    lit(value),
                ))
            };
        let file = |bound: fn(ScalarValue) -> Precision<ScalarValue>, p: i32| {
            let mut file = PartitionedFile::new("f.parquet", 100);
            file.partition_values = vec![ScalarValue::Int32(Some(p))];
            file.with_statistics(Arc::new(Statistics {
                num_rows: Precision::Exact(10),
                total_byte_size: Precision::Exact(100),
                column_statistics: vec![ColumnStatistics {
                    min_value: bound(ScalarValue::Int64(Some(10))),
                    max_value: bound(ScalarValue::Int64(Some(20))),
                    null_count: Precision::Exact(0),
                    ..ColumnStatistics::new_unknown()
                }],
            }))
        };
        let files = [
            file(Precision::Exact, 1),
            file(Precision::Inexact, 1),
            file(Precision::Exact, 2),
        ];
        let rules_out = |predicate: Arc<dyn PhysicalExpr>, bounds: bool| {
            ParquetSource::new(table_schema.clone())
                .with_predicate(predicate)
                .with_statistics_bounds(bounds)
                .rules_out(&files)
                .unwrap()
        };
        let a = |value| equals("a", 0, ScalarValue::Int64(Some(value)));
        assert_eq!(rules_out(a(5), false), [true, false, true]);
        assert_eq!(rules_out(a(5), true), [true, true, true]);
        assert_eq!(rules_out(a(15), true), [false, false, false]);
        // The partition column is the file's value.
        let p = |value| equals("p", 1, ScalarValue::Int32(Some(value)));
        assert_eq!(rules_out(p(2), false), [true, true, false]);
        // No predicate rules nothing out.
        assert_eq!(
            ParquetSource::new(table_schema.clone())
                .rules_out(&files)
                .unwrap(),
            [false, false, false]
        );
    }
}
