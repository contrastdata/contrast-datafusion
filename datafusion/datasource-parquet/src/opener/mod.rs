// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ParquetMorselizer`] state machines for opening Parquet files

pub(crate) mod condition;
mod distinct;
mod early_stop;
#[cfg(feature = "parquet_encryption")]
mod encryption;
mod file_plan;
mod proven;

use self::early_stop::EarlyStoppingStream;
#[cfg(feature = "parquet_encryption")]
use self::encryption::EncryptionContext;
use self::file_plan::{
    FileInParts, FilePruning, FileSchemaPlan, FilesInParts, PrunedFile, PruningOptions,
};
pub(crate) use self::file_plan::{FileSchemaPlans, ScanFileSchemaPlans, ScanInputs};
use self::proven::unproven_in_rows;
use crate::access_plan::PreparedAccessPlan;
use crate::adaptive_row_filter::{
    AdaptiveRowFilters, ConjunctProofs, FileFilters, Recording, awaits_dynamic_filter,
    coalesce_batches, dynamic_conjunct_pending, unproven_conjuncts,
};
use crate::bloom_filter_probe::{bloom_columns, load_probed, load_whole};
use crate::byte_strings::ByteStrings;
use crate::decoder_projection::{BatchFilters, DecoderProjection};
use crate::metadata::may_hold_nans;
use crate::metrics::{ByteProgress, RowFilterSkippedFullyMatchedMetric};
use crate::page_filter::PagePruningAccessPlanFilter;
use crate::prefetch_plan::{LateReads, PrefetchPlan};
use crate::push_decoder::{
    DecoderBuilderConfig, InitialDecoderState, PushDecoderStreamState, RgPlanEntry,
    RowFilterContext, RowGroupPruner,
};
use crate::row_group_filter::{
    RowGroupAccessPlanFilter, row_group_in_range, statistics_verdicts,
};
use crate::schema_coercion::narrow_filtered_decimals;
use crate::{
    BloomFilterStatistics, DeferredParquetRowSelection, Int96Coercer, ParquetAccessPlan,
    ParquetFileMetrics, ParquetFileReaderFactory, ParquetRowSelection,
    ParquetVirtualColumn, RowGroupAccess,
    schema_coercion::apply_file_schema_type_coercions_with_rle,
};
use arrow::array::RecordBatch;
use arrow::datatypes::DataType;
use datafusion_datasource::morsel::{Morsel, MorselPlan, MorselPlanner, Morselizer};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_adapter::rewrite::rewrite_input_file_name_in_projection;
use datafusion_physical_expr_adapter::{
    replace_columns_with_literals, replace_columns_with_literals_keeping_metadata,
};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::future::Future;
use std::mem;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use self::distinct::Dictionaries;
use arrow::datatypes::{FieldRef, Schema, SchemaRef, TimeUnit};
use condition::{ConditionRecorder, ConditionRows, RecordingPredicate};
#[cfg(feature = "parquet_encryption")]
use datafusion_common::encryption::FileDecryptionProperties;
use datafusion_common::parquet_config::RowGroupRangeAssignment;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{
    ColumnStatistics, HashSet, Result, ScalarValue, Statistics, exec_err, internal_err,
};
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_execution::cache::condition_cache::{
    ConditionCache, ConditionEntry, ConditionKey,
};
use datafusion_physical_expr::expressions::{
    Column, DynamicFilterPhysicalExpr, DynamicFilterTracking, Literal,
};
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::utils::{collect_columns, conjunction, split_conjunction};
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use datafusion_physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricType,
};
use datafusion_pruning::{FilePruner, PruningPredicate, PruningPredicateBuilder};

#[cfg(feature = "parquet_encryption")]
use datafusion_common::config::EncryptionFactoryOptions;
#[cfg(feature = "parquet_encryption")]
use datafusion_execution::parquet_encryption::EncryptionFactory;
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream::BoxStream};
use log::debug;
use parquet::DecodeResult;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::metrics::ArrowReaderMetrics;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, MaskRunIter, RowSelection,
};
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::arrow::parquet_column;
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::{
    ColumnChunkMask, PageIndexPolicy, ParquetMetaData, ParquetMetaDataPushDecoder,
    RowGroupMetaData,
};
use parquet::schema::types::ColumnDescPtr;

/// Morselizer-level state for virtual columns, precomputed once per scan
/// partition so each file skips the validator walks, `null_replacements`
/// rebuild, and one of the `append_fields` allocations.
///
/// Only constructed when the scan actually requests virtual columns;
/// [`ParquetMorselizer`] and [`PreparedParquetOpen`] hold
/// `Option<Arc<VirtualColumnsState>>` so the zero-virtual-column path (the
/// common case) pays nothing.
pub(crate) struct VirtualColumnsState {
    /// Shared list of virtual column fields. Cloned as a `Vec` only at the
    /// arrow-rs `with_virtual_columns` call site, which takes it by value.
    virtual_columns: Arc<Vec<FieldRef>>,
    /// Null-literal substitutions keyed by virtual column name, used to strip
    /// virtual-column references from the projection fed into
    /// `build_projection_read_plan` (which only understands file columns).
    null_replacements: HashMap<String, ScalarValue>,
    /// `logical_file_schema` with the virtual columns appended. Fed into the
    /// per-file expression rewriter so virtual-column references
    /// identity-rewrite instead of being replaced with null literals.
    logical_schema_with_virtual: SchemaRef,
}

impl VirtualColumnsState {
    /// Validate each field carries a supported arrow virtual extension type
    /// and precompute the per-scan derived state.
    fn try_new(
        virtual_columns: Vec<FieldRef>,
        logical_file_schema: &SchemaRef,
    ) -> Result<Self> {
        // Gate which extension types we forward to arrow-rs. Adding a new
        // supported virtual column means adding a `ParquetVirtualColumn`
        // variant — not editing a stringly-typed allowlist here.
        for field in &virtual_columns {
            ParquetVirtualColumn::try_from(field)?;
        }
        let null_replacements = virtual_columns
            .iter()
            .map(|f| ScalarValue::try_from(f.data_type()).map(|v| (f.name().clone(), v)))
            .collect::<Result<HashMap<String, ScalarValue>>>()?;
        let logical_schema_with_virtual =
            append_fields(logical_file_schema, &virtual_columns);
        Ok(Self {
            virtual_columns: Arc::new(virtual_columns),
            null_replacements,
            logical_schema_with_virtual,
        })
    }

    /// Validated virtual column fields, in declaration order.
    pub(crate) fn virtual_columns(&self) -> &[FieldRef] {
        &self.virtual_columns
    }

    /// Null-literal substitutions keyed by virtual column name. Used to strip
    /// virtual-column references from a projection before it is fed into the
    /// parquet `ProjectionMask` (which only understands file columns).
    pub(crate) fn null_replacements(&self) -> &HashMap<String, ScalarValue> {
        &self.null_replacements
    }
}

/// Build the per-scan virtual-column state.
///
/// Two checks run here:
/// - Extension-type allowlist via [`VirtualColumnsState::try_new`]: returns
///   `Err` for unsupported virtual extension types.
/// - Predicate-reference check (when pushdown is enabled): returns `Err` if
///   the predicate references a virtual column. The contract is that callers
///   route filters through
///   [`ParquetSource::try_pushdown_filters`](crate::source::ParquetSource),
///   which classifies virtual-col filters as `PushedDown::No`. Erroring here
///   prevents silent wrong results for callers that bypass that path and set
///   the predicate directly on `ParquetSource`.
///
/// Returns `None` when the scan has no virtual columns, so callers avoid
/// allocating the shared state on the common path.
pub(crate) fn build_virtual_columns_state(
    virtual_columns: &[FieldRef],
    logical_file_schema: &SchemaRef,
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    pushdown_filters: bool,
) -> Result<Option<Arc<VirtualColumnsState>>> {
    if virtual_columns.is_empty() {
        return Ok(None);
    }
    if pushdown_filters && let Some(predicate) = predicate {
        validate_predicate_does_not_reference_virtual_columns(
            predicate,
            virtual_columns,
        )?;
    }
    let state =
        VirtualColumnsState::try_new(virtual_columns.to_vec(), logical_file_schema)?;
    Ok(Some(Arc::new(state)))
}

/// Return `base` unchanged when `extra` is empty; otherwise build a new schema
/// with `extra` appended to `base`'s fields.
pub(crate) fn append_fields(base: &SchemaRef, extra: &[FieldRef]) -> SchemaRef {
    if extra.is_empty() {
        return Arc::clone(base);
    }
    let fields = base
        .fields()
        .iter()
        .cloned()
        .chain(extra.iter().cloned())
        .collect::<Vec<_>>();
    Arc::new(Schema::new(fields))
}

/// Reject predicates that reference a virtual column.
///
/// arrow-rs's `RowFilter` evaluates predicates against a `ProjectionMask` that
/// addresses parquet leaves only; virtual columns (e.g. `row_number`) are
/// synthesized by the reader *after* filter evaluation and cannot be referenced
/// inside a row filter. Silently dropping such a predicate would produce wrong
/// results.
fn validate_predicate_does_not_reference_virtual_columns(
    predicate: &Arc<dyn PhysicalExpr>,
    virtual_columns: &[FieldRef],
) -> Result<()> {
    if virtual_columns.is_empty() {
        return Ok(());
    }
    let virtual_names: HashSet<&str> =
        virtual_columns.iter().map(|f| f.name().as_str()).collect();
    let mut offender: Option<String> = None;
    predicate.apply(|node: &Arc<dyn PhysicalExpr>| {
        if let Some(column) = node.downcast_ref::<Column>()
            && virtual_names.contains(column.name())
        {
            offender = Some(column.name().to_string());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if let Some(name) = offender {
        return internal_err!(
            "Predicate references virtual column '{name}'; route via \
             ParquetSource::try_pushdown_filters."
        );
    }
    Ok(())
}

/// Stateless Parquet morselizer implementation.
///
/// Reading a Parquet file is a multi-stage process, with multiple CPU-intensive
/// steps interspersed with I/O steps. The code in this module implements the steps
/// as an explicit state machine -- see [`ParquetOpenState`] for details.
#[derive(Clone)]
pub(super) struct ParquetMorselizer {
    /// Execution partition index
    pub(crate) partition_index: usize,
    /// Projection to apply on top of the table schema (i.e. can reference partition columns).
    pub projection: ProjectionExprs,
    /// The schema that `projection` gives the table schema.
    pub(crate) output_schema: SchemaRef,
    /// Target number of rows in each output RecordBatch
    pub batch_size: usize,
    /// Optional limit on the number of rows to read
    pub(crate) limit: Option<usize>,
    /// If should keep the output rows in order
    pub preserve_order: bool,
    /// Optional predicate to apply during the scan
    pub predicate: Option<Arc<dyn PhysicalExpr>>,
    /// Table schema, including partition columns.
    pub table_schema: TableSchema,
    /// Optional hint for how large the initial request to read parquet metadata
    /// should be
    pub metadata_size_hint: Option<usize>,
    /// Metrics for reporting
    pub metrics: ExecutionPlanMetricsSet,
    /// Factory for instantiating parquet reader
    pub parquet_file_reader_factory: Arc<dyn ParquetFileReaderFactory>,
    pub schema_provider: Option<Arc<dyn crate::ParquetFileSchemaProvider>>,
    /// What the decoders of this partition's files read of the columns they
    /// ask for after their filters, from which their prefetches learn.
    pub(crate) late_reads: Arc<LateReads>,
    /// Should the filters be evaluated during the parquet scan using
    /// [`DatafusionArrowPredicate`](crate::row_filter::DatafusionArrowPredicate)?
    pub pushdown_filters: bool,
    /// Should the filters be evaluated during the parquet scan only where
    /// they pay, in place of `pushdown_filters`? See
    /// `ParquetSource::adaptive_row_filters`.
    pub adaptive_row_filters: Option<Arc<AdaptiveRowFilters>>,
    /// Should the filters be reordered to optimize the scan?
    pub reorder_filters: bool,
    /// Should we force the reader to use RowSelections for filtering
    pub force_filter_selections: bool,
    /// Should the page index be read from parquet files, if present, to skip
    /// data pages
    pub enable_page_index: bool,
    /// Should the bloom filter be read from parquet, if present, to skip row
    /// groups
    pub enable_bloom_filter: bool,
    /// Should row group pruning be applied
    pub enable_row_group_stats_pruning: bool,
    /// Coerce INT96 timestamps to specific TimeUnit
    pub coerce_int96: Option<TimeUnit>,
    /// Optional timezone applied to INT96-coerced timestamps. When `Some`, the
    /// coerced column type becomes `Timestamp(<coerce_int96>, Some(<tz>))`.
    /// No effect when `coerce_int96` is `None`.
    pub coerce_int96_tz: Option<Arc<str>>,
    /// Optional parquet FileDecryptionProperties
    #[cfg(feature = "parquet_encryption")]
    pub file_decryption_properties: Option<Arc<FileDecryptionProperties>>,
    /// Rewrite expressions in the context of the file schema
    pub(crate) expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    /// Optional factory to create file decryption properties dynamically
    #[cfg(feature = "parquet_encryption")]
    pub encryption_factory:
        Option<(Arc<dyn EncryptionFactory>, EncryptionFactoryOptions)>,
    /// Maximum size of the predicate cache, in bytes. If none, uses
    /// the arrow-rs default.
    pub max_predicate_cache_size: Option<usize>,
    /// Maximum `IN (...)` list size eligible for statistics pruning. Longer
    /// lists skip container-level pruning. Sourced from
    /// `datafusion.execution.parquet.max_in_list_size`.
    pub max_in_list_size: usize,
    /// Whether to ask arrow-rs to read promoted dictionary columns directly.
    pub enable_rle_to_dictionary: bool,
    /// How row groups are assigned to the byte ranges of a split file. Sourced
    /// from `datafusion.execution.parquet.row_group_range_assignment`.
    pub row_group_range_assignment: RowGroupRangeAssignment,
    /// Whether the files' inexact column minimums and maximums bound every
    /// value of the files: see `ParquetSource::with_statistics_bounds`.
    pub statistics_bounds: bool,
    /// Whether the scan's reader ignores how often a row repeats: see
    /// `ParquetSource::with_distinct_values`.
    pub distinct_values: bool,
    /// Whether to read row groups in reverse order
    pub reverse_row_groups: bool,
    /// Optional sort order used to reorder row groups by their min/max statistics.
    pub sort_order_for_reorder: Option<LexOrdering>,
    /// Per-scan virtual-column state (validation already performed). `None`
    /// when no virtual columns are requested — the common path.
    pub(crate) virtual_state: Option<Arc<VirtualColumnsState>>,
    /// The plans that the scan's files of one schema open by, shared by the
    /// scan's partitions.
    pub(crate) file_plans: Arc<ScanFileSchemaPlans>,
    /// Counts the predicates that could not be built for pruning.
    pub(crate) predicate_creation_errors: Count,
    /// The metrics of the files and parts that their statistics ruled out before
    /// they were prepared to open, and the counter of the bytes they finish:
    /// those of the first, which the others count in.
    pub(crate) pruned_file_metrics: OnceLock<(ParquetFileMetrics, Count)>,
    /// The files this partition opened parts of.
    pub(crate) files_in_parts: Arc<FilesInParts>,
    /// The granules that the scan's static filter matches no row of in its
    /// files, which the scan skips and fills in.
    pub(crate) condition_cache: Option<Arc<ConditionCache>>,
    /// The row numbers that the scan's files read to fill `condition_cache`,
    /// if they may.
    pub(crate) condition_rows: Option<ConditionRows>,
    /// The hash of the scan's files and projection, which the bounds of its
    /// TopK filters depend on, if their recorded granules may be skipped.
    pub(crate) condition_scan: Option<u64>,
}

impl fmt::Debug for ParquetMorselizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetMorselizer")
            .field("partition_index", &self.partition_index)
            .field("preserve_order", &self.preserve_order)
            .field("enable_page_index", &self.enable_page_index)
            .field("enable_bloom_filter", &self.enable_bloom_filter)
            .finish()
    }
}

impl Morselizer for ParquetMorselizer {
    fn plan_file(&self, file: PartitionedFile) -> Result<Box<dyn MorselPlanner>> {
        Ok(Box::new(ParquetMorselPlanner::try_new(self, file)?))
    }

    fn plans_ahead(&self) -> bool {
        // A file planned while a dynamic filter has yet to check anything is
        // neither pruned by it nor evaluates it while decoding.
        !self.predicate.as_ref().is_some_and(awaits_dynamic_filter)
    }

    fn files_ahead(&self) -> usize {
        self.parquet_file_reader_factory.files_ahead()
    }
}

/// States for [`ParquetMorselPlanner`]
///
/// These states correspond to the steps required to read and apply various
/// filter operations.
///
/// States whose names beginning with `Load` represent waiting on IO to resolve
///
/// ```text
///      Start
///        |
///        v
/// [LoadEncryption]?
///        |
///        v
///    PruneFile
///        |
///        v
///   LoadMetadata
///        |
///        v
///  PrepareFilters
///        |
///        v
/// PruneWithStatistics
///        |
///        v
///  LoadBloomFilters
///        |
///        v
/// PruneWithBloomFilters
///        |
///        v
///   LoadPageIndex?   (skipped when no row group remains, or all are fully matched)
///        |
///        v
///   BuildStream
///        |
///        v
///       Done
/// ```
///
/// Note: `LoadEncryption` is only present when the `parquet_encryption` feature is
/// enabled. All other states are always visited in the order shown above,
/// though any async state may return `Poll::Pending` and then resume later.
enum ParquetOpenState {
    Start {
        prepared: Box<PreparedParquetOpen>,
        #[cfg(feature = "parquet_encryption")]
        encryption_context: Arc<EncryptionContext>,
    },
    /// Loading encryption footers
    #[cfg(feature = "parquet_encryption")]
    LoadEncryption(BoxFuture<'static, Result<Box<PreparedParquetOpen>>>),
    /// Try to prune file using only file-level statistics and partition
    /// values before loading any parquet metadata
    PruneFile(Box<PreparedParquetOpen>),
    /// Loading Parquet metadata (in footer)
    LoadMetadata(BoxFuture<'static, Result<LoadedParquetMetadata>>),
    /// Specialize any filters for the actual file schema (only known after
    /// metadata is loaded)
    PrepareFilters(Box<LoadedParquetMetadata>),
    /// Pruning Row Groups
    PruneWithStatistics(Box<FiltersPreparedParquetOpen>),
    /// Loading [Parquet Page Index](https://parquet.apache.org/docs/file-format/pageindex/)
    LoadPageIndex(BoxFuture<'static, Result<RowGroupsPrunedParquetOpen>>),
    /// Loading bloom filters required for row-group pruning
    LoadBloomFilters(BoxFuture<'static, Result<BloomFiltersLoadedParquetOpen>>),
    /// Pruning with preloaded Bloom Filters
    PruneWithBloomFilters(Box<BloomFiltersLoadedParquetOpen>),
    /// Builds the final reader stream
    ///
    /// TODO: split state as this currently does both I/O and CPU work.
    BuildStream(Box<RowGroupsPrunedParquetOpen>),
    /// Terminal state: the final opened stream is ready to return.
    Ready(ParquetStreamMorsel),
    /// Terminal state: reading complete
    Done,
}

impl fmt::Debug for ParquetOpenState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = match self {
            ParquetOpenState::Start { .. } => "Start",
            #[cfg(feature = "parquet_encryption")]
            ParquetOpenState::LoadEncryption(_) => "LoadEncryption",
            ParquetOpenState::PruneFile(_) => "PruneFile",
            ParquetOpenState::LoadMetadata(_) => "LoadMetadata",
            ParquetOpenState::PrepareFilters(_) => "PrepareFilters",
            ParquetOpenState::LoadPageIndex(_) => "LoadPageIndex",
            ParquetOpenState::PruneWithStatistics(_) => "PruneWithStatistics",
            ParquetOpenState::LoadBloomFilters(_) => "LoadBloomFilters",
            ParquetOpenState::PruneWithBloomFilters(_) => "PruneWithBloomFilters",
            ParquetOpenState::BuildStream(_) => "BuildStream",
            ParquetOpenState::Ready(_) => "Ready",
            ParquetOpenState::Done => "Done",
        };
        f.write_str(state)
    }
}

struct PreparedParquetOpen {
    partition_index: usize,
    partitioned_file: PartitionedFile,
    /// Tracks how much of this file range the scan has finished with.
    ///
    /// Held here, rather than built when the stream is, so that it covers the
    /// fallible stages of opening a file too: loading metadata, preparing
    /// filters, loading bloom filters. Any of those failing drops this state,
    /// and the guard credits the range on the way out — matching
    /// `files_processed`, which counts a file that failed to open as processed
    /// (see `FileStreamScanState`). Otherwise a scan that skipped over a bad
    /// file could never reach 100%.
    byte_progress: ByteProgress,
    file_range: Option<datafusion_datasource::FileRange>,
    extensions: datafusion_datasource::FileExtensions,
    file_name: String,
    file_metrics: ParquetFileMetrics,
    baseline_metrics: BaselineMetrics,
    file_pruner: Option<FilePruner>,
    metadata_size_hint: Option<usize>,
    metrics: ExecutionPlanMetricsSet,
    parquet_file_reader_factory: Arc<dyn ParquetFileReaderFactory>,
    schema_provider: Option<Arc<dyn crate::ParquetFileSchemaProvider>>,
    async_file_reader: Box<dyn AsyncFileReader>,
    /// Whether row groups may be read as the values of their dictionaries: the
    /// scan ignores how often a row repeats and reads all rows of the file.
    distinct_values: bool,
    batch_size: usize,
    logical_file_schema: SchemaRef,
    physical_file_schema: SchemaRef,
    output_schema: SchemaRef,
    projection: ProjectionExprs,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    /// Per-scan virtual-column state, Arc-cloned from [`ParquetMorselizer`] so
    /// each file shares validated fields, precomputed null replacements, and
    /// the logical-with-virtual schema. `None` when no virtual columns were
    /// requested.
    virtual_state: Option<Arc<VirtualColumnsState>>,
    reorder_predicates: bool,
    pushdown_filters: bool,
    adaptive_row_filters: Option<Arc<AdaptiveRowFilters>>,
    force_filter_selections: bool,
    enable_page_index: bool,
    enable_bloom_filter: bool,
    enable_row_group_stats_pruning: bool,
    /// True when substituting the columns `constant_columns_from_stats`
    /// proved constant for this file is on its own enough to collapse the
    /// predicate to a constant no row can satisfy — see `prune_row_groups`.
    ///
    /// Provisional until `prepare_filters` has the physical file schema: see
    /// `stats_constant_columns_in_predicate`.
    stats_prove_unsatisfiable: bool,
    /// The stats-derived constant columns the predicate actually references,
    /// recorded only when `stats_prove_unsatisfiable` is set.
    ///
    /// Collected file statistics cannot distinguish a column that is
    /// physically absent from the Parquet file from one that is present and
    /// all NULL: `statistics_from_parquet_metadata` documents that a column
    /// in the Arrow schema but not the Parquet schema gets
    /// `Precision::Exact(null)` min/max and an `Exact(num_rows)` null count —
    /// exactly what a present all-NULL column produces. So an absent column
    /// can enter the constants as a NULL and collapse the predicate, which
    /// would prune the very missing-column case this flag exists to leave
    /// alone. `prepare_filters` clears the flag once the physical schema
    /// shows whether these columns are really in the file.
    stats_constant_columns_in_predicate: Vec<String>,
    late_reads: Arc<LateReads>,
    limit: Option<usize>,
    coerce_int96: Option<TimeUnit>,
    coerce_int96_tz: Option<Arc<str>>,
    expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    predicate_creation_errors: Count,
    max_predicate_cache_size: Option<usize>,
    max_in_list_size: usize,
    enable_rle_to_dictionary: bool,
    row_group_range_assignment: RowGroupRangeAssignment,
    reverse_row_groups: bool,
    sort_order_for_reorder: Option<LexOrdering>,
    preserve_order: bool,
    #[cfg(feature = "parquet_encryption")]
    file_decryption_properties: Option<Arc<FileDecryptionProperties>>,
    /// The scan's plans by file schema, if the file opens by one: its filter
    /// and projection are the scan's own.
    file_plans: Option<Arc<ScanFileSchemaPlans>>,
    /// The files the partition opened parts of, if this file is one: other
    /// partitions may open it too, each for some of it.
    files_in_parts: Option<Arc<FilesInParts>>,
    /// The values of the columns that `predicate` and `projection` read as
    /// constants in this file: its partition values and constant columns.
    literal_columns: ConstantColumns,
    /// The Arrow schema the scan's schema provider gave the file, once its
    /// metadata is loaded.
    provided_schema: Option<SchemaRef>,
    condition_cache: Option<Arc<ConditionCache>>,
    condition_rows: Option<ConditionRows>,
    condition_scan: Option<u64>,
}

/// State of [`ParquetOpenState`]
///
/// Result of loading parquet metadata after file-level pruning is complete.
struct LoadedParquetMetadata {
    prepared: PreparedParquetOpen,
    metadata: Arc<ParquetMetaData>,
    options: ArrowReaderOptions,
    /// The rows chosen by the file's [`DeferredParquetRowSelection`], if any.
    deferred_row_selection: Option<RowSelection>,
}

/// A file with its metadata, and how its columns decode to Arrow.
struct MetadataLoadedParquetOpen {
    prepared: PreparedParquetOpen,
    reader_metadata: ArrowReaderMetadata,
    options: ArrowReaderOptions,
    /// The rows chosen by the file's [`DeferredParquetRowSelection`], if any.
    deferred_row_selection: Option<RowSelection>,
    /// The plan of the file's schema, if an earlier file of the scan had it.
    plan: Option<Arc<FileSchemaPlan>>,
    /// What the file's parts share, if it opens in parts by a plan.
    file_in_parts: Option<Arc<FileInParts>>,
}

/// State of [`ParquetOpenState`]
///
/// Pruning Predicate and DataPage pruning information
/// specialized for the files specific schema.
struct FiltersPreparedParquetOpen {
    loaded: MetadataLoadedParquetOpen,
    pruning: Arc<FilePruning>,
    /// What `pruning` rules out of the file, if its parts share that.
    pruned_file: Option<Arc<PrunedFile>>,
}

/// State of [`ParquetOpenState`]
///
/// Result of CPU-only row-group pruning before optional bloom-filter I/O.
struct RowGroupsPrunedParquetOpen {
    prepared: FiltersPreparedParquetOpen,
    row_groups: RowGroupAccessPlanFilter,
    /// The row groups of the file that its range takes, before the predicate
    /// pruned any.
    part: ParquetAccessPlan,
    /// What the condition cache knows of the file, if the scan has one.
    condition: Option<ConditionState>,
}

/// The hashes of a file's filter, and the entry of the condition cache that
/// the file records in, if any, with the entry the cache has for it yet.
struct ConditionState {
    hashes: condition::ConditionHashes,
    recording: Option<(ConditionKey, Option<Arc<ConditionEntry>>)>,
}

/// The projection and filter plans that decode a file.
struct DecoderReadPlans {
    projection: Arc<DecoderProjection>,
    row_filter_context: Option<RowFilterContext>,
    /// With adaptive row filters, the static filters evaluated on the decoded
    /// batches rather than while decoding.
    after_decoding: Option<Arc<dyn PhysicalExpr>>,
    /// The dynamic filters evaluated on the decoded batches after
    /// `after_decoding`, each on all their rows.
    dynamic_after_decoding: Vec<Arc<dyn PhysicalExpr>>,
    /// The string columns that the filters the scan evaluates compare only as
    /// bytes, which the decoder reads without checking them.
    byte_strings: Option<ByteStrings>,
    /// Where a file that records its static filter notes the rows it keeps.
    records: Recording,
}

impl DecoderReadPlans {
    /// `plan` is the plan of the file's schema, `pruned_file` what the parts
    /// of the file share, if it opens by them, and `access_plan` the rows the
    /// opening reads (or rows that include them). A file that records the
    /// granules its static filter matches no row of has a `recording`: its
    /// recorder and the row numbers it records by.
    fn try_new(
        prepared: &PreparedParquetOpen,
        metadata: &ArrowReaderMetadata,
        plan: Option<&FileSchemaPlan>,
        pruned_file: Option<&PrunedFile>,
        access_plan: &ParquetAccessPlan,
        recording: Option<(&Arc<ConditionRecorder>, &ConditionRows)>,
    ) -> Result<Self> {
        let file_metadata = metadata.metadata();
        let byte_strings = prepared
            .predicate
            .as_ref()
            .filter(|_| {
                prepared.pushdown_filters || prepared.adaptive_row_filters.is_some()
            })
            .and_then(|predicate| {
                ByteStrings::try_new(
                    predicate,
                    &prepared.physical_file_schema,
                    metadata.parquet_schema(),
                    &prepared.projection.column_indices(),
                )
            });
        let filter_schema = byte_strings
            .as_ref()
            .map_or(&prepared.physical_file_schema, |columns| {
                columns.decode_schema()
            });
        let as_bytes = |filter: &Arc<dyn PhysicalExpr>| match &byte_strings {
            Some(columns) => columns.rewrite(Arc::clone(filter)),
            None => Ok(Arc::clone(filter)),
        };
        let row_filter_context = |predicate: &Arc<dyn PhysicalExpr>, reorder: bool| {
            // Precompute the candidate list once per file. Both the initial
            // `RowFilter` and any per-RG rebuilds (via
            // `RowFilterContext::build_row_filter`) reuse it, so tree walks
            // (`reassign_expr_columns`) and column resolution only run once —
            // not once per row group.
            RowFilterContext::try_new(
                predicate,
                filter_schema,
                file_metadata,
                reorder,
                prepared.file_metrics.clone(),
                prepared.max_predicate_cache_size,
            )
        };
        // A file that records its static filter alone evaluates it before the
        // dynamic ones; one that records its TopK filters too reads as any other.
        let records_static =
            recording.is_some_and(|(recorder, _)| !recorder.observes_output());
        // The filters evaluated while decoding, and with adaptive row filters
        // the one evaluated on the decoded batches.
        // A file that records its static filter alone notes, while decoding,
        // the rows its static row filters keep, if they are all it evaluates
        // of them: its dynamic row filters still spare decoding the rows they
        // reject.
        let recording_predicate =
            recording
                .filter(|_| records_static)
                .map(|(recorder, rows)| {
                    RecordingPredicate::new(
                        Arc::clone(recorder),
                        &rows.name,
                        metadata.parquet_schema(),
                    )
                });
        let FileFilters {
            row_filter: row_filter_context,
            after_decoding,
            dynamic_after_decoding,
            records,
        } = match &prepared.adaptive_row_filters {
            Some(filters) => {
                let own_proofs = ConjunctProofs::default();
                let proofs = plan.map_or(&own_proofs, |plan| &plan.proofs);
                let unproven = || {
                    unproven_conjuncts(
                        prepared.predicate.as_ref(),
                        proofs,
                        &prepared.physical_file_schema,
                        file_metadata,
                    )
                };
                let own_conjuncts;
                let conjuncts = match pruned_file {
                    Some(pruned_file) => pruned_file.unproven.get_or_init(unproven),
                    None => {
                        own_conjuncts = unproven();
                        &own_conjuncts
                    }
                };
                // The rows this opening reads may have bounds narrower than the file's,
                // which prove conjuncts for them alone.
                let narrowed;
                let conjuncts = match &prepared.predicate {
                    Some(predicate) => {
                        narrowed = unproven_in_rows(
                            conjuncts,
                            predicate,
                            proofs,
                            access_plan,
                            file_metadata,
                            &prepared.physical_file_schema,
                        );
                        &narrowed
                    }
                    None => conjuncts,
                };
                let conjuncts =
                    conjuncts.iter().map(as_bytes).collect::<Result<Vec<_>>>()?;
                // The filters come in the order they are to be evaluated.
                filters.file_filters(
                    &conjuncts,
                    filter_schema,
                    file_metadata,
                    &prepared.projection.column_indices(),
                    recording_predicate,
                    |predicate, around| match around {
                        None => row_filter_context(predicate, false),
                        Some((recording, after)) => RowFilterContext::try_new_around(
                            predicate,
                            recording,
                            after,
                            filter_schema,
                            file_metadata,
                            prepared.file_metrics.clone(),
                            prepared.max_predicate_cache_size,
                        ),
                    },
                )?
            }
            None => FileFilters {
                row_filter: prepared
                    .predicate
                    .as_ref()
                    .filter(|_| prepared.pushdown_filters)
                    .map(as_bytes)
                    .transpose()?
                    .and_then(|predicate| {
                        row_filter_context(&predicate, prepared.reorder_predicates)
                    }),
                after_decoding: None,
                dynamic_after_decoding: vec![],
                records: Recording::None,
            },
        };

        // A file that records its static filter alone records nothing where a
        // dynamic filter drops rows ahead of it; one that records what passes
        // its TopK filters records anyway.
        let recording = recording.filter(|(recorder, _)| {
            recorder.observes_output() || records != Recording::None
        });
        // A file that records what passes its TopK filters checks them
        // itself where the TopKs would.
        let observed = match (recording, &prepared.predicate) {
            (Some((recorder, _)), Some(predicate)) if recorder.observes_output() => {
                let dynamic = split_conjunction(predicate)
                    .into_iter()
                    .filter(|conjunct| {
                        conjunct
                            .downcast_ref::<DynamicFilterPhysicalExpr>()
                            .is_some()
                    })
                    .map(as_bytes)
                    .collect::<Result<Vec<_>>>()?;
                (!dynamic.is_empty()).then(|| conjunction(dynamic))
            }
            _ => None,
        };

        // Build the decoder projection (mask + per-batch transform) in a
        // single call. Encapsulating it behind `DecoderProjection` keeps the
        // opener's orchestration body focused on filter / decoder / stream
        // wiring. The file-column projection excludes virtual columns and
        // respects nested field projections.
        let projection = Arc::new(DecoderProjection::try_new(
            &prepared.projection,
            &prepared.physical_file_schema,
            metadata.parquet_schema(),
            &prepared.output_schema,
            // Only a file that records decodes the row numbers it records by.
            recording
                .and_then(|(_, rows)| rows.virtual_state.as_deref())
                .or(prepared.virtual_state.as_deref()),
            BatchFilters {
                filter: after_decoding.as_ref(),
                dynamic_filters: &dynamic_after_decoding,
                recorder: recording
                    .filter(|_| records != Recording::WhileDecoding)
                    .map(|(recorder, rows)| (recorder, rows.name.as_str())),
                observed: observed.as_ref(),
            },
            byte_strings.as_ref(),
        )?);
        let row_filter_context = row_filter_context.map(|context| RowFilterContext {
            stop: prepared.parquet_file_reader_factory.scan_stop(),
            ..context
        });
        Ok(Self {
            projection,
            row_filter_context,
            after_decoding,
            dynamic_after_decoding,
            byte_strings,
            records,
        })
    }

    /// Count predicate-only columns too, stopping at the second leaf.
    fn reads_one_leaf(&self, num_columns: usize) -> bool {
        (0..num_columns)
            .filter(|&leaf| self.reads_leaf(leaf))
            .take(2)
            .count()
            == 1
    }

    fn reads_leaf(&self, leaf_idx: usize) -> bool {
        self.projection.projection_mask().leaf_included(leaf_idx)
            || self
                .row_filter_context
                .as_ref()
                .is_some_and(|context| context.reads_leaf(leaf_idx))
    }
}

/// State of [`ParquetOpenState`]
///
/// Result of loading bloom filters needed for row-group pruning.
struct BloomFiltersLoadedParquetOpen {
    prepared: RowGroupsPrunedParquetOpen,
    /// Bloom filters loaded for each row group that remains under consideration.
    ///
    /// indexed by parquet row-group index
    row_group_bloom_filters: Vec<BloomFilterStatistics>,
}

impl ParquetOpenState {
    /// Applies one CPU-only state transition.
    ///
    /// `Load*` states do not transition here and are returned unchanged so the
    /// driver loop can poll their inner futures separately.
    ///
    /// Implements state machine described in [`ParquetOpenState`]
    fn transition(self) -> Result<ParquetOpenState> {
        match self {
            ParquetOpenState::Start {
                prepared,
                #[cfg(feature = "parquet_encryption")]
                encryption_context,
            } => {
                #[cfg(feature = "parquet_encryption")]
                {
                    let mut prepared = *prepared;
                    let future = async move {
                        let file_location =
                            &prepared.partitioned_file.object_meta.location;
                        prepared.file_decryption_properties = encryption_context
                            .get_file_decryption_properties(file_location)
                            .await?;
                        Ok(Box::new(prepared))
                    }
                    .boxed();
                    Ok(ParquetOpenState::LoadEncryption(future))
                }
                #[cfg(not(feature = "parquet_encryption"))]
                {
                    Ok(ParquetOpenState::PruneFile(prepared))
                }
            }
            #[cfg(feature = "parquet_encryption")]
            ParquetOpenState::LoadEncryption(future) => {
                Ok(ParquetOpenState::LoadEncryption(future))
            }
            ParquetOpenState::PruneFile(prepared) => {
                let Some(prepared) = (*prepared).prune_file()? else {
                    return Ok(ParquetOpenState::Done);
                };
                Ok(ParquetOpenState::LoadMetadata(prepared.load().boxed()))
            }
            ParquetOpenState::LoadMetadata(future) => {
                Ok(ParquetOpenState::LoadMetadata(future))
            }
            ParquetOpenState::PrepareFilters(loaded) => {
                let prepared_filters = loaded.prepare_filters()?;
                Ok(ParquetOpenState::PruneWithStatistics(Box::new(
                    prepared_filters,
                )))
            }
            ParquetOpenState::PruneWithStatistics(prepared) => {
                // Bloom filters before the page index: a file they rule out never reads it.
                let prepared_row_groups = (*prepared).prune_row_groups()?;
                if prepared_row_groups.row_groups.is_fully_pruned() {
                    return Ok(ParquetOpenState::Done);
                }
                Ok(ParquetOpenState::LoadBloomFilters(
                    prepared_row_groups.load_bloom_filters().boxed(),
                ))
            }
            ParquetOpenState::LoadPageIndex(future) => {
                Ok(ParquetOpenState::LoadPageIndex(future))
            }
            ParquetOpenState::LoadBloomFilters(future) => {
                Ok(ParquetOpenState::LoadBloomFilters(future))
            }
            ParquetOpenState::PruneWithBloomFilters(loaded) => {
                let prepared_row_groups = loaded.prune_bloom_filters();
                if prepared_row_groups.row_groups.is_fully_pruned() {
                    return Ok(ParquetOpenState::Done);
                }
                if prepared_row_groups.should_load_page_index()? {
                    Ok(ParquetOpenState::LoadPageIndex(
                        prepared_row_groups.load_page_index().boxed(),
                    ))
                } else {
                    if prepared_row_groups.prepared.pruning.pages.is_some()
                        && !prepared_row_groups.row_groups.is_empty()
                    {
                        let prepared = &prepared_row_groups.prepared.loaded.prepared;
                        ParquetFileMetrics::add_page_index_load_skipped(
                            &prepared.metrics,
                            prepared.partition_index,
                            &prepared.file_name,
                            1,
                        );
                    }
                    Ok(ParquetOpenState::BuildStream(Box::new(prepared_row_groups)))
                }
            }
            ParquetOpenState::BuildStream(prepared) => {
                Ok(ParquetOpenState::Ready(prepared.build_stream()?))
            }
            ParquetOpenState::Ready(stream) => Ok(ParquetOpenState::Ready(stream)),
            ParquetOpenState::Done => {
                panic!("ParquetOpenFuture polled after completion");
            }
        }
    }
}

/// Implements the Morsel API
struct ParquetStreamMorsel {
    stream: BoxStream<'static, Result<RecordBatch>>,
    rows_before_lookahead: usize,
}

impl fmt::Debug for ParquetStreamMorsel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetStreamMorsel")
            .finish_non_exhaustive()
    }
}

impl Morsel for ParquetStreamMorsel {
    fn rows_before_lookahead(&self) -> usize {
        self.rows_before_lookahead
    }

    fn into_stream(self: Box<Self>) -> BoxStream<'static, Result<RecordBatch>> {
        self.stream
    }
}

/// Per-file planner that owns the current [`ParquetOpenState`].
struct ParquetMorselPlanner {
    /// Ready to perform CPU-only planning work.
    state: ParquetOpenState,
}

impl fmt::Debug for ParquetMorselPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ParquetMorselPlanner::Ready")
            .field(&self.state)
            .finish()
    }
}

impl ParquetMorselPlanner {
    fn try_new(morselizer: &ParquetMorselizer, file: PartitionedFile) -> Result<Self> {
        let Some(prepared) = morselizer.prepare_open_file(file)? else {
            return Ok(Self {
                state: ParquetOpenState::Done,
            });
        };
        #[cfg(feature = "parquet_encryption")]
        let state = ParquetOpenState::Start {
            prepared: Box::new(prepared),
            encryption_context: Arc::new(morselizer.get_encryption_context()),
        };
        #[cfg(not(feature = "parquet_encryption"))]
        let state = ParquetOpenState::Start {
            prepared: Box::new(prepared),
        };
        Ok(Self { state })
    }

    /// Schedule an I/O future that resolves to the next planner to run.
    ///
    /// This helper
    ///
    /// 1. drives one I/O phase to completion
    /// 2. wraps the resulting state in a new [`ParquetMorselPlanner`]
    /// 3. returns a [`MorselPlan`] containing the boxed future for the caller
    ///    to poll
    ///
    fn schedule_io<F>(future: F) -> MorselPlan
    where
        F: Future<Output = Result<ParquetOpenState>> + Send + 'static,
    {
        let io_future = async move {
            let next_state = future.await?;
            Ok(Box::new(ParquetMorselPlanner { state: next_state }) as _)
        };
        MorselPlan::new().with_pending_planner(io_future)
    }
}

impl MorselPlanner for ParquetMorselPlanner {
    fn plan(self: Box<Self>) -> Result<Option<MorselPlan>> {
        if matches!(self.state, ParquetOpenState::Done) {
            return Ok(None);
        }

        let state = self.state.transition()?;

        match state {
            #[cfg(feature = "parquet_encryption")]
            ParquetOpenState::LoadEncryption(future) => {
                Ok(Some(Self::schedule_io(async move {
                    Ok(ParquetOpenState::PruneFile(future.await?))
                })))
            }
            ParquetOpenState::LoadMetadata(future) => {
                Ok(Some(Self::schedule_io(async move {
                    Ok(ParquetOpenState::PrepareFilters(Box::new(future.await?)))
                })))
            }
            ParquetOpenState::LoadPageIndex(future) => {
                Ok(Some(Self::schedule_io(async move {
                    Ok(ParquetOpenState::BuildStream(Box::new(future.await?)))
                })))
            }
            ParquetOpenState::LoadBloomFilters(future) => {
                Ok(Some(Self::schedule_io(async move {
                    Ok(ParquetOpenState::PruneWithBloomFilters(Box::new(
                        future.await?,
                    )))
                })))
            }
            ParquetOpenState::Ready(morsel) => {
                Ok(Some(MorselPlan::new().with_morsels(vec![Box::new(morsel)])))
            }
            ParquetOpenState::Done => Ok(None),
            cpu_state => Ok(Some(
                MorselPlan::new()
                    .with_planners(vec![Box::new(Self { state: cpu_state })]),
            )),
        }
    }
}

impl ParquetMorselizer {
    /// Perform the CPU-only setup for opening a parquet file.
    fn prepare_open_file(
        &self,
        partitioned_file: PartitionedFile,
    ) -> Result<Option<PreparedParquetOpen>> {
        let file_range = partitioned_file.range.clone();
        let extensions = partitioned_file.extensions.clone();
        // The output schema comes from the original projection (before literal replacement)
        // so we get correct field names from column references
        let logical_file_schema = Arc::clone(self.table_schema.file_schema());
        let output_schema = Arc::clone(&self.output_schema);

        // Build a combined map for replacing column references with literal values.
        // This includes:
        // 1. Partition column values from the file path (e.g., region=us-west-2)
        // 2. Constant columns detected from file statistics (where min == max)
        //
        // Although partition columns *are* constant columns, we don't want to rely on
        // statistics for them being populated if we can use the partition values
        // (which are guaranteed to be present).
        //
        // For example, given a partition column `region` and predicate
        // `region IN ('us-east-1', 'eu-central-1')` with file path
        // `/data/region=us-west-2/...`, the predicate is rewritten to
        // `'us-west-2' IN ('us-east-1', 'eu-central-1')` which simplifies to FALSE.
        //
        // While partition column optimization is done during logical planning,
        // there are cases where partition columns may appear in more complex
        // predicates that cannot be simplified until we open the file (such as
        // dynamic predicates).
        let mut literal_columns: HashMap<String, ScalarValue> = self
            .table_schema
            .table_partition_cols()
            .iter()
            .zip(partitioned_file.partition_values.iter())
            .map(|(field, value)| (field.name().clone(), value.clone()))
            .collect();
        // Add constant columns from file statistics.
        // Note that if there are statistics for partition columns there will be overlap,
        // but since we use a HashMap, we'll just overwrite the partition values with the
        // constant values from statistics (which should be the same).
        let stats_constants = constant_columns_from_stats(
            partitioned_file.statistics.as_deref(),
            &logical_file_schema,
        );
        // Whether the statistics substitution *itself* proves the predicate
        // unsatisfiable has to be decided here, before the partition-value
        // and missing-column rewriting below: a predicate can collapse to a
        // constant through either of those too, and only a collapse the
        // file's own statistics produced is proof for `prune_row_groups`.
        // The referenced columns are recorded alongside the flag because this
        // is also too early to know whether they exist in the file at all —
        // `prepare_filters` re-checks them against the physical file schema.
        let stats_referenced: Vec<String> =
            match (&self.predicate, stats_constants.is_empty()) {
                (Some(predicate), false) => collect_columns(predicate)
                    .iter()
                    .filter(|c| stats_constants.contains_key(c.name()))
                    .map(|c| c.name().to_string())
                    .collect(),
                _ => Vec::new(),
            };
        // `stats_referenced` is the cheap short-circuit so the simplifier only
        // runs when a stats-derived constant is actually referenced.
        let stats_prove_unsatisfiable = !stats_referenced.is_empty()
            && self.predicate.as_ref().is_some_and(|p| {
                stats_alone_unsatisfiable(
                    p,
                    &stats_constants,
                    self.table_schema.table_schema(),
                )
            });
        let stats_constant_columns_in_predicate = match stats_prove_unsatisfiable {
            true => stats_referenced,
            false => Vec::new(),
        };
        literal_columns.extend(stats_constants);
        // Only the columns that the scan reads tell its files' plans apart.
        if !literal_columns.is_empty() {
            let read = self
                .file_plans
                .read_columns(&self.projection, self.predicate.as_ref());
            literal_columns.retain(|name, _| read.contains(name));
        }

        let mut predicate = self.predicate.clone();
        if !literal_columns.is_empty() {
            // Keep the field metadata of the replaced columns, such as extension types
            let table_schema = self.table_schema.table_schema();
            predicate = predicate
                .map(|p| {
                    replace_columns_with_literals_keeping_metadata(
                        p,
                        &literal_columns,
                        table_schema,
                    )
                })
                .transpose()?;
        }
        let predicate_creation_errors = self.predicate_creation_errors.clone();

        // `FilePruner::try_new` decides whether a pruner is worthwhile (it needs
        // a statistics struct, and either real column statistics or a dynamic
        // filter that can prune via partition-value folding) and returns `None`
        // otherwise. For a static predicate the pruner's tracker reports no
        // changes, so it runs once and adds no ongoing cost.
        let mut file_pruner = predicate.as_ref().and_then(|p| {
            let pruner = FilePruner::try_new(
                Arc::clone(p),
                &logical_file_schema,
                &partitioned_file,
                predicate_creation_errors.clone(),
            )?
            .with_inexact_bounds(self.statistics_bounds);
            // The files whose predicate no literal changed prune alike.
            Some(match &self.predicate {
                Some(scan) if Arc::ptr_eq(scan, p) => pruner
                    .with_shared_predicate(Arc::clone(&self.file_plans.file_pruning)),
                _ => pruner,
            })
        });
        // A file or part that its statistics rule out needs nothing more: most
        // parts of a top-N scan are ruled out as its filter tightens.
        if let Some(file_pruner) = &mut file_pruner
            && file_pruner.should_prune()?
        {
            let (file_metrics, bytes_processed) =
                self.pruned_file_metrics.get_or_init(|| {
                    let file_name = partitioned_file.object_meta.location.as_ref();
                    (
                        ParquetFileMetrics::new(
                            self.partition_index,
                            file_name,
                            &self.metrics,
                        ),
                        ParquetFileMetrics::bytes_processed_counter(
                            &self.metrics,
                            self.partition_index,
                            file_name,
                        ),
                    )
                });
            file_metrics.files_ranges_pruned_statistics.add_pruned(1);
            // The scan is done with every byte of the range without having
            // read any.
            drop(ByteProgress::new(
                partitioned_file.effective_size(),
                bytes_processed.clone(),
            ));
            return Ok(None);
        }

        let file_name = partitioned_file.object_meta.location.to_string();
        let file_metrics =
            ParquetFileMetrics::new(self.partition_index, &file_name, &self.metrics);
        let baseline_metrics = BaselineMetrics::new(&self.metrics, self.partition_index);

        let metadata_size_hint = partitioned_file
            .metadata_size_hint
            .or(self.metadata_size_hint);

        let async_file_reader: Box<dyn AsyncFileReader> =
            self.parquet_file_reader_factory.create_reader(
                self.partition_index,
                partitioned_file.clone(),
                metadata_size_hint,
                &self.metrics,
            )?;

        let mut projection = self.projection.clone();
        if !literal_columns.is_empty() {
            let table_schema = self.table_schema.table_schema();
            projection = projection.try_map_exprs(|expr| {
                replace_columns_with_literals_keeping_metadata(
                    Arc::clone(&expr),
                    &literal_columns,
                    table_schema,
                )
            })?;
        }

        let shares_plan = partitioned_file.arrow_schema.is_none();
        // A range from the first page, which follows the 4-byte magic, to the
        // end of the file holds every row group: repartitioning gives such a
        // range to every file it does not split, and it is the file's only
        // part.
        let part_of_file = file_range.as_ref().is_some_and(|range| {
            range.start > 4
                || u64::try_from(range.end)
                    .is_ok_and(|end| end < partitioned_file.object_meta.size)
        });
        let opened_in_parts = part_of_file
            || extensions.get::<ParquetAccessPlan>().is_some()
            || extensions.get::<ParquetRowSelection>().is_some();
        let files_in_parts = opened_in_parts.then(|| Arc::clone(&self.files_in_parts));

        let byte_progress = ByteProgress::new(
            partitioned_file.effective_size(),
            ParquetFileMetrics::bytes_processed_counter(
                &self.metrics,
                self.partition_index,
                &file_name,
            ),
        );

        // Rows that a filter, a limit or the file's selection may leave out can
        // hold the only copies of a value. An access plan is that of a part of
        // the file, whose other rows the scan reads too.
        let distinct_values = self.distinct_values
            && predicate.is_none()
            && self.limit.is_none()
            && !self.preserve_order
            && !self.reverse_row_groups
            && self.sort_order_for_reorder.is_none()
            && self.virtual_state.is_none()
            && extensions.get::<ParquetRowSelection>().is_none();

        Ok(Some(PreparedParquetOpen {
            partition_index: self.partition_index,
            byte_progress,
            partitioned_file,
            file_range,
            extensions,
            file_name,
            file_metrics,
            baseline_metrics,
            file_pruner,
            metadata_size_hint,
            metrics: self.metrics.clone(),
            parquet_file_reader_factory: Arc::clone(&self.parquet_file_reader_factory),
            schema_provider: self.schema_provider.clone(),
            async_file_reader,
            distinct_values,
            batch_size: self.batch_size,
            logical_file_schema: Arc::clone(&logical_file_schema),
            physical_file_schema: logical_file_schema,
            output_schema,
            projection,
            predicate,
            virtual_state: self.virtual_state.as_ref().map(Arc::clone),
            reorder_predicates: self.reorder_filters,
            pushdown_filters: self.pushdown_filters
                && self.adaptive_row_filters.is_none(),
            adaptive_row_filters: self.adaptive_row_filters.clone(),
            force_filter_selections: self.force_filter_selections,
            enable_page_index: self.enable_page_index,
            enable_bloom_filter: self.enable_bloom_filter,
            enable_row_group_stats_pruning: self.enable_row_group_stats_pruning,
            stats_prove_unsatisfiable,
            stats_constant_columns_in_predicate,
            late_reads: Arc::clone(&self.late_reads),
            limit: self.limit,
            coerce_int96: self.coerce_int96,
            coerce_int96_tz: self.coerce_int96_tz.clone(),
            expr_adapter_factory: Arc::clone(&self.expr_adapter_factory),
            predicate_creation_errors,
            max_predicate_cache_size: self.max_predicate_cache_size,
            max_in_list_size: self.max_in_list_size,
            enable_rle_to_dictionary: self.enable_rle_to_dictionary,
            row_group_range_assignment: self.row_group_range_assignment,
            reverse_row_groups: self.reverse_row_groups,
            sort_order_for_reorder: self.sort_order_for_reorder.clone(),
            preserve_order: self.preserve_order,
            #[cfg(feature = "parquet_encryption")]
            file_decryption_properties: None,
            file_plans: shares_plan.then(|| Arc::clone(&self.file_plans)),
            files_in_parts,
            literal_columns,
            provided_schema: None,
            condition_cache: self.condition_cache.clone(),
            condition_rows: self.condition_rows.clone(),
            condition_scan: self.condition_scan,
        }))
    }
}

impl PreparedParquetOpen {
    /// Attempt file-level pruning before any metadata is loaded.
    ///
    /// Returns `None` if the file can be skipped completely.
    fn prune_file(mut self) -> Result<Option<Self>> {
        // Prune this file using the file level statistics and partition values.
        // Since dynamic filters may have been updated since planning it is
        // possible that we are able to prune files now that we couldn't prune at
        // planning time. The `FilePruner` (built when the predicate is dynamic or
        // the file carries statistics) also watches any still-active dynamic
        // filter, so the
        // `EarlyStoppingStream` wrapping the scan can re-check after each batch
        // and end the stream early once a tightened filter proves the file can
        // be skipped.
        //
        // File-level statistics may prune the file without loading any row
        // groups or metadata. Partition column predicates are already folded to
        // literals (see `replace_columns_with_literals` above), so a dynamic
        // filter that references only partition columns can prune here too even
        // when the file has no column statistics, e.g.
        // `select * from t order by partition_col limit 10`.
        if let Some(file_pruner) = &mut self.file_pruner
            && file_pruner.should_prune()?
        {
            self.file_metrics
                .files_ranges_pruned_statistics
                .add_pruned(1);
            // Dropping `self` here credits the whole range: the scan is done
            // with every byte of it without having read any.
            return Ok(None);
        }

        self.file_metrics
            .files_ranges_pruned_statistics
            .add_matched(1);
        Ok(Some(self))
    }

    /// Load parquet metadata after file-level pruning is complete.
    async fn load(mut self) -> Result<LoadedParquetMetadata> {
        // Don't load the page index yet. Since it is not stored inline in
        // the footer, loading the page index if it is not needed will do
        // unnecessary I/O. We decide later if it is needed to evaluate the
        // pruning predicates. Thus default to not requesting it from the
        // underlying reader.
        let mut options =
            ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Skip);
        if let Some(schema) = self.partitioned_file.arrow_schema.as_ref() {
            options = options.with_schema(Arc::clone(schema));
        }
        #[cfg(feature = "parquet_encryption")]
        let mut options = options;
        #[cfg(feature = "parquet_encryption")]
        if let Some(fd_val) = &self.file_decryption_properties {
            options = options.with_file_decryption_properties(Arc::clone(fd_val));
        }

        let mut metadata_timer = self.file_metrics.metadata_load_time.timer();
        // Begin by loading the metadata from the underlying reader (note
        // the returned metadata may actually include page indexes as some
        // readers may return page indexes even when not requested -- for
        // example when they are cached)
        let metadata = self.async_file_reader.get_metadata(Some(&options)).await?;
        // A decrypted file opens on its own.
        #[cfg(feature = "parquet_encryption")]
        if self.file_decryption_properties.is_some() {
            self.file_plans = None;
        }
        // The provider decides on every file, even one that opens by a plan.
        if self.partitioned_file.arrow_schema.is_none()
            && let Some(provider) = &self.schema_provider
        {
            let schema = provider.schema(metadata.file_metadata().schema_descr())?;
            options = options.with_schema(Arc::clone(&schema));
            self.provided_schema = Some(schema);
        }
        metadata_timer.stop();
        drop(metadata_timer);

        let deferred_row_selection =
            match self.extensions.get::<DeferredParquetRowSelection>() {
                Some(deferred) => deferred.selector().row_selection(&metadata).await?,
                None => None,
            };

        Ok(LoadedParquetMetadata {
            prepared: self,
            metadata,
            options,
            deferred_row_selection,
        })
    }

    /// The reader metadata of the file whose reader loaded `metadata`, as the
    /// `plan` of its schema decodes it, and what its parts share if it opens
    /// in parts.
    /// The physical schema is only known once the metadata is, so this is the
    /// first point that can tell a stats-derived NULL constant for a column
    /// genuinely present in the file from one synthesized for a column the
    /// file does not have (see `stats_constant_columns_in_predicate`). Withdraw
    /// the proof if any referenced column turns out to be absent: pruning on a
    /// synthesized NULL would skip the missing-column case this flag is meant
    /// to leave alone, and a custom `PhysicalExprAdapter` may fill a missing
    /// column with a non-NULL default, so the skip could drop rows that default
    /// would have matched.
    fn withdraw_stats_proof_of_absent_columns(&mut self) {
        if self.stats_prove_unsatisfiable
            && self
                .stats_constant_columns_in_predicate
                .iter()
                .any(|name| self.physical_file_schema.field_with_name(name).is_err())
        {
            self.stats_prove_unsatisfiable = false;
        }
    }

    fn pruning_options(&self) -> PruningOptions {
        PruningOptions {
            enable_page_index: self.enable_page_index,
            max_in_list_size: self.max_in_list_size,
        }
    }

    fn reader_metadata_by_plan(
        &self,
        plan: &FileSchemaPlan,
        metadata: Arc<ParquetMetaData>,
    ) -> Result<(ArrowReaderMetadata, Option<Arc<FileInParts>>)> {
        let Some(files) = &self.files_in_parts else {
            return Ok((plan.reader_metadata.with_metadata(metadata)?, None));
        };
        let file = plan.file_in_parts(&self.partitioned_file.object_meta, || {
            plan.reader_metadata.with_metadata(metadata)
        })?;
        files.keep(&file);
        Ok((file.reader_metadata(), Some(file)))
    }
}

impl LoadedParquetMetadata {
    /// Prepare file-schema coercions and pruning predicates once metadata is
    /// loaded.
    fn prepare_filters(self) -> Result<FiltersPreparedParquetOpen> {
        let Self {
            mut prepared,
            metadata,
            mut options,
            deferred_row_selection,
        } = self;

        let plans = prepared.file_plans.clone();
        let planned = |prepared: &PreparedParquetOpen| {
            plans.as_ref()?.get(
                &metadata,
                &prepared.literal_columns,
                prepared.provided_schema.as_ref(),
            )
        };
        if let Some(plan) = planned(&prepared) {
            return prepared.with_plan(plan, metadata, deferred_row_selection);
        }
        // The partitions that open files of a schema at once wait for the
        // first to plan it rather than each plan it.
        let _planning = plans.as_ref().map(|plans| plans.planning());
        if let Some(plan) = planned(&prepared) {
            return prepared.with_plan(plan, metadata, deferred_row_selection);
        }
        let mut reader_metadata =
            ArrowReaderMetadata::try_new(metadata, options.clone())?;

        // Note about schemas: we are actually dealing with **3 different schemas** here:
        // - The table schema as defined by the TableProvider.
        //   This is what the user sees, what they get when they `SELECT * FROM table`, etc.
        // - The logical file schema: this is the table schema minus any hive partition columns and projections.
        //   This is what the physical file schema is coerced to.
        // - The physical file schema: this is the schema that the arrow-rs
        //   parquet reader will actually produce for the file's columns. Any
        //   virtual columns (see [`crate::TableSchema::virtual_columns`]) are
        //   produced separately by the reader and are not part of this schema.
        let mut physical_file_schema = Arc::clone(reader_metadata.schema());

        // The schema loaded from the file may not be the same as the
        // desired schema (for example if we want to instruct the parquet
        // reader to read strings using Utf8View instead). Update if necessary
        let mut metadata_dirty = false;
        if let Some(merged) = apply_file_schema_type_coercions_with_rle(
            &prepared.logical_file_schema,
            &physical_file_schema,
            prepared.enable_rle_to_dictionary,
        ) {
            physical_file_schema = Arc::new(merged);
            options = options.with_schema(Arc::clone(&physical_file_schema));
            metadata_dirty = true;
        }

        // A filter evaluated in the scan reads the decimals it compares at their
        // stored width; the expression adapter casts what the scan returns.
        if (prepared.pushdown_filters || prepared.adaptive_row_filters.is_some())
            && let Some(predicate) = prepared.predicate.as_ref()
            && let Some(narrowed) = narrow_filtered_decimals(
                &physical_file_schema,
                reader_metadata.parquet_schema(),
                predicate,
            )
        {
            physical_file_schema = Arc::new(narrowed);
            options = options.with_schema(Arc::clone(&physical_file_schema));
            metadata_dirty = true;
        }

        if let Some(ref coerce) = prepared.coerce_int96
            && let Some(merged) = Int96Coercer::new(
                reader_metadata.parquet_schema(),
                &physical_file_schema,
                coerce,
            )
            .with_timezone(prepared.coerce_int96_tz.clone())
            .coerce()
        {
            physical_file_schema = Arc::new(merged);
            options = options.with_schema(Arc::clone(&physical_file_schema));
            metadata_dirty = true;
        }

        // Arrow-rs appends virtual columns to the supplied schema internally,
        // so any `with_schema` coercion above must stay limited to file columns.
        if let Some(state) = prepared.virtual_state.as_ref() {
            options = options.with_virtual_columns((*state.virtual_columns).clone())?;
            metadata_dirty = true;
        }

        if metadata_dirty {
            reader_metadata = ArrowReaderMetadata::try_new(
                Arc::clone(reader_metadata.metadata()),
                options.clone(),
            )?;
        }

        // Adapt the projection & filter predicate to the physical file schema.
        // This evaluates missing columns and inserts any necessary casts.
        // After rewriting to the file schema, further simplifications may be possible.
        // For example, if `'a' = col_that_is_missing` becomes `'a' = NULL` that can then be simplified to `FALSE`
        // and we can avoid doing any more work on the file (bloom filters, loading the page index, etc.).
        // Additionally, if any casts were inserted we can move casts from the column to the literal side:
        // `CAST(col AS INT) = 5` can become `col = CAST(5 AS <col type>)`, which can be evaluated statically.
        //
        // When the schemas are identical and there is no predicate, the
        // rewriter is a no-op: column indices already match (partition
        // columns are appended after file columns in the table schema),
        // types are the same, and there are no missing columns. Skip the
        // tree walk entirely in that case.
        let needs_rewrite = prepared.predicate.is_some()
            || prepared.logical_file_schema != physical_file_schema;
        if needs_rewrite {
            // When virtual columns are requested, augment the logical and
            // physical schemas passed to the rewriter/simplifier with those
            // fields. The rewriter identity-rewrites references found in both
            // schemas, keeping virtual-column references as `Column` rather
            // than replacing them with null literals; the simplifier needs
            // them present so it can resolve their data types while walking
            // expression trees. We keep `physical_file_schema` itself as the
            // pure file schema so downstream predicate pushdown, pruning, and
            // row filter construction stay unaffected.
            let (logical_for_rewrite, physical_for_rewrite) =
                if let Some(state) = prepared.virtual_state.as_ref() {
                    (
                        Arc::clone(&state.logical_schema_with_virtual),
                        append_fields(&physical_file_schema, &state.virtual_columns),
                    )
                } else {
                    (
                        Arc::clone(&prepared.logical_file_schema),
                        Arc::clone(&physical_file_schema),
                    )
                };
            let rewriter = prepared.expr_adapter_factory.create(
                Arc::clone(&logical_for_rewrite),
                Arc::clone(&physical_for_rewrite),
            )?;
            let simplifier = PhysicalExprSimplifier::new(&physical_for_rewrite);
            prepared.predicate = prepared
                .predicate
                .map(|p| simplifier.simplify(rewriter.rewrite(p)?))
                .transpose()?;
            prepared.projection = prepared
                .projection
                .try_map_exprs(|p| simplifier.simplify(rewriter.rewrite(p)?))?;
        }
        prepared.physical_file_schema = Arc::clone(&physical_file_schema);

        prepared.withdraw_stats_proof_of_absent_columns();

        let Some(plans) = plans.as_ref() else {
            prepared.name_file()?;
            let pruning = Arc::new(FilePruning::new(
                prepared.predicate.as_ref(),
                &physical_file_schema,
                prepared.pruning_options(),
                &prepared.predicate_creation_errors,
            ));
            return Ok(FiltersPreparedParquetOpen {
                loaded: MetadataLoadedParquetOpen {
                    prepared,
                    reader_metadata,
                    options,
                    deferred_row_selection,
                    plan: None,
                    file_in_parts: None,
                },
                pruning,
                pruned_file: None,
            });
        };
        let plan = plans.insert(FileSchemaPlan::new(
            &reader_metadata,
            mem::take(&mut prepared.literal_columns),
            prepared.provided_schema.clone(),
            options.clone(),
            physical_file_schema,
            prepared.predicate.take(),
            prepared.projection.clone(),
            prepared.pruning_options(),
        ));
        let metadata = Arc::clone(reader_metadata.metadata());
        prepared.with_plan(plan, metadata, deferred_row_selection)
    }
}

impl PreparedParquetOpen {
    /// The file with its filters prepared by the `plan` of its schema.
    fn with_plan(
        mut self,
        plan: Arc<FileSchemaPlan>,
        metadata: Arc<ParquetMetaData>,
        deferred_row_selection: Option<RowSelection>,
    ) -> Result<FiltersPreparedParquetOpen> {
        let (reader_metadata, file_in_parts) =
            self.reader_metadata_by_plan(&plan, metadata)?;
        let options = plan.options.clone();
        self.predicate.clone_from(&plan.predicate);
        self.projection = plan.projection.clone();
        self.name_file()?;
        self.physical_file_schema = Arc::clone(&plan.physical_file_schema);
        self.withdraw_stats_proof_of_absent_columns();
        let pruning = plan.pruning(&self.predicate_creation_errors);
        let pruned_file = file_in_parts.as_ref().map(|file| file.pruned(&pruning));
        Ok(FiltersPreparedParquetOpen {
            loaded: MetadataLoadedParquetOpen {
                prepared: self,
                reader_metadata,
                options,
                deferred_row_selection,
                plan: Some(plan),
                file_in_parts,
            },
            pruning,
            pruned_file,
        })
    }

    /// Replaces each `input_file_name()` of the projection by the file's name,
    /// the one thing in it that the files of one schema do not share.
    fn name_file(&mut self) -> Result<()> {
        let projection = mem::replace(&mut self.projection, ProjectionExprs::new([]));
        self.projection =
            rewrite_input_file_name_in_projection(projection, &self.file_name)?;
        Ok(())
    }
}

impl FiltersPreparedParquetOpen {
    /// Prune row groups using file ranges and parquet metadata.
    fn prune_row_groups(mut self) -> Result<RowGroupsPrunedParquetOpen> {
        let deferred_row_selection = self.loaded.deferred_row_selection.take();
        if deferred_row_selection.is_some() {
            self.loaded.prepared.distinct_values = false;
        }
        let loaded = &self.loaded;
        let prepared = &loaded.prepared;
        let file_metadata = Arc::clone(loaded.reader_metadata.metadata());
        let rg_metadata = file_metadata.row_groups();

        // Determine which row groups to actually read. The idea is to skip
        // as many row groups as possible based on the metadata and query
        let mut access_plan =
            create_initial_plan(&prepared.file_name, &prepared.extensions, rg_metadata)?;
        if let Some(selection) = deferred_row_selection {
            access_plan.restrict_to_overall_row_selection(selection, rg_metadata)?;
        }
        let mut row_groups = RowGroupAccessPlanFilter::new(access_plan);

        // If there is a range restricting what parts of the file to read
        if let Some(range) = prepared.file_range.as_ref() {
            row_groups.prune_by_range(
                rg_metadata,
                range,
                prepared.row_group_range_assignment,
            );
        }

        let part = row_groups.clone().build();

        // Substituting the columns file statistics proved constant
        // (`constant_columns_from_stats`) collapsed the predicate to a
        // constant that can never be true (`false`, or NULL — filters treat
        // NULL as false), so the file's own statistics have proven that no
        // row can match: skip every remaining row group, credited to
        // statistics pruning. Without this, the substitution is strictly
        // counterproductive for such files: it *removes* the column
        // references the pruning predicate would need
        // (`build_pruning_predicates` returns `None` for a bare literal), so
        // a file that was previously pruned via its `null_count` statistics
        // is instead scanned in full.
        //
        // The flag is deliberately computed from the statistics substitution
        // alone (see `ParquetMorselizer::prepare`). A predicate can also
        // collapse via the missing-column adapter or partition-value
        // folding, and those paths keep their existing behaviour (files
        // pruned by partition values are `FilePruner`'s job); a mixed
        // predicate that only collapses once one of them has run is not
        // treated as proof here.
        if prepared.enable_row_group_stats_pruning && prepared.stats_prove_unsatisfiable {
            prepared
                .file_metrics
                .row_groups_pruned_statistics
                .add_pruned(row_groups.remaining_row_group_count());
            row_groups.skip_all();
            return Ok(RowGroupsPrunedParquetOpen {
                prepared: self,
                row_groups,
                part,
                condition: None,
            });
        }

        // If there is a predicate that can be evaluated against the metadata
        if let Some(predicate) = self.pruning.row_groups.as_deref() {
            if prepared.enable_row_group_stats_pruning {
                match &self.pruned_file {
                    // The first part of the file to come here asks the
                    // statistics of every row group for all the parts.
                    Some(pruned_file) => row_groups.prune_by_file_verdicts(
                        pruned_file.row_groups.get_or_init(|| {
                            let footer = file_metadata.file_metadata();
                            statistics_verdicts(
                                &prepared.physical_file_schema,
                                footer.schema_descr(),
                                rg_metadata,
                                footer.column_orders().map(Vec::as_slice),
                                &(0..rg_metadata.len()).collect::<Vec<_>>(),
                                predicate,
                                &self.pruning.fully_matched,
                            )
                        }),
                        &prepared.file_metrics,
                    ),
                    None => row_groups.prune_by_statistics_with(
                        &prepared.physical_file_schema,
                        &file_metadata,
                        predicate,
                        &self.pruning.fully_matched,
                        &prepared.file_metrics,
                    ),
                }
            } else {
                // Update metrics: statistics unavailable, so all row groups are
                // matched (not pruned)
                prepared
                    .file_metrics
                    .row_groups_pruned_statistics
                    .add_matched(row_groups.remaining_row_group_count());
            }
        } else {
            // Update metrics: no predicate, so all row groups are matched (not pruned)
            // by statistics. Bloom pruning did not run, so its metrics are unchanged.
            let remaining = row_groups.remaining_row_group_count();
            prepared
                .file_metrics
                .row_groups_pruned_statistics
                .add_matched(remaining);
        }

        // The granules that earlier scans of the file recorded the scan's
        // filter matches no row of are left out, before the file reads what
        // decides about the rest: of its static conjuncts, and of those with
        // its TopK filters.
        let condition = match (&prepared.condition_cache, &prepared.predicate) {
            (Some(cache), Some(predicate)) => {
                let hashes = condition::condition_hashes(
                    predicate,
                    &prepared.physical_file_schema,
                    prepared.condition_scan,
                );
                let mut access_plan = row_groups.build();
                let mut recording = None;
                for (hash, records) in
                    [(hashes.fixed, hashes.top_k.is_none()), (hashes.top_k, true)]
                {
                    let Some(hash) = hash else {
                        continue;
                    };
                    let key =
                        ConditionKey::new(&prepared.partitioned_file.object_meta, hash);
                    let entry = cache.get(&key);
                    if let Some(entry) = &entry {
                        prepared.file_metrics.condition_cache_rows_skipped.add(
                            condition::skip_unmatched(
                                &mut access_plan,
                                entry,
                                rg_metadata,
                            ),
                        );
                    }
                    if records {
                        recording = Some((key, entry));
                    }
                }
                row_groups = RowGroupAccessPlanFilter::new(access_plan);
                Some(ConditionState { hashes, recording })
            }
            _ => None,
        };

        Ok(RowGroupsPrunedParquetOpen {
            prepared: self,
            row_groups,
            part,
            condition,
        })
    }
}

impl RowGroupsPrunedParquetOpen {
    /// Returns true if the reader would benefit from a page index load, given
    /// the current pruning predicate and row group access plan.
    ///
    /// Offset indexes also allow an existing row selection to skip data pages,
    /// even without a predicate, when row-group statistics fully match it or
    /// when `enable_page_index` is off (which turns off page pruning only).
    /// Otherwise, the page index is useful for predicate-based pruning when:
    ///
    /// 1. There is at least one row group that may have filtered rows
    ///    (if it is fully matched we know no rows will be filtered)
    ///
    /// 2. There is a page index for at least one predicate column (some
    ///    parquet writers do not write the page index).
    fn should_load_page_index(&self) -> Result<bool> {
        let row_groups = &self.row_groups;
        let parquet_metadata = self.prepared.loaded.reader_metadata.metadata();
        // External row selections need offset indexes to skip pages without
        // decoding them. They do not require column statistics or a predicate.
        let mut selected_row_groups = row_groups
            .row_group_indexes()
            .filter(|&idx| {
                let RowGroupAccess::Selection(selection) =
                    &row_groups.access_plan().inner()[idx]
                else {
                    return false;
                };
                // Runs alternate between selected and skipped rows, so two runs
                // suffice. Stream bitmap runs without materializing all selectors.
                match selection.as_mask() {
                    Some(mask) => MaskRunIter::new(mask).nth(1).is_some(),
                    None => selection.iter().nth(1).is_some(),
                }
            })
            .peekable();
        if selected_row_groups.peek().is_some() {
            // The columns of the projection and the predicate stand for what the
            // decoder reads: its plans wait for the page index, which decides
            // what they filter while decoding.
            let (_, read) = self.scan_leaves();
            // Partial indexes are supported: only a column read from a row group
            // with a partial selection needs an offset index to benefit.
            if selected_row_groups.any(|idx| {
                let row_group = parquet_metadata.row_group(idx);
                read.iter()
                    .any(|&leaf| row_group.column(leaf).offset_index_offset().is_some())
            }) {
                return Ok(true);
            }
        }
        if !self.prepared.loaded.prepared.enable_page_index {
            return Ok(false);
        }
        let Some(page_pruning_predicate) = self.prepared.pruning.pages.as_ref() else {
            return Ok(false);
        };
        let fully_matched = row_groups.is_fully_matched();
        // if all row groups are fully matched, nothing can be pruned
        if row_groups.row_group_indexes().all(|idx| fully_matched[idx]) {
            return Ok(false);
        }

        // Check the file's footer metadata to see if a page index was written
        // for at least one predicate column in a surviving row group.
        //
        // Note: offsets are recorded in the footer, so we can determine if a
        // page index exists before attempting to read it.
        let arrow_schema = &self.prepared.loaded.prepared.physical_file_schema;
        let parquet_schema = parquet_metadata.file_metadata().schema_descr();
        Ok(page_pruning_predicate.predicate_column_names().any(|name| {
            let Some((leaf_idx, _)) = parquet_column(parquet_schema, arrow_schema, name)
            else {
                return false;
            };
            row_groups.row_group_indexes().any(|rg_idx| {
                let column = parquet_metadata.row_group(rg_idx).column(leaf_idx);
                column.column_index_offset().is_some()
                    && column.offset_index_offset().is_some()
            })
        }))
    }

    /// Load the page index if pruning requires it and metadata did not include it.
    async fn load_page_index(mut self) -> Result<Self> {
        let masks = self.page_index_masks();
        let file_size = self
            .prepared
            .loaded
            .prepared
            .partitioned_file
            .object_meta
            .size;
        self.prepared.loaded.reader_metadata = load_page_index(
            self.prepared.loaded.reader_metadata.clone(),
            &mut self.prepared.loaded.prepared.async_file_reader,
            self.prepared
                .loaded
                .options
                .clone()
                .with_offset_index_policy(PageIndexPolicy::Optional)
                .with_column_index_policy(if self.prepared.pruning.pages.is_some() {
                    PageIndexPolicy::Optional
                } else {
                    PageIndexPolicy::Skip
                }),
            masks,
            file_size,
        )
        .await?;
        let loaded = &self.prepared.loaded;
        if let Some(file) = &loaded.file_in_parts {
            file.set_reader_metadata(&loaded.reader_metadata);
        }

        Ok(self)
    }

    /// The column chunks whose column and offset indexes the scan of the file uses: the
    /// column indexes of the columns its predicate reads, which pruning and proofs of the
    /// rows it reads take bounds from, and the offset indexes of those and of the columns it
    /// projects, which locate the pages it reads; of the row groups left after pruning,
    /// unless other openings of the file in parts share its page index. A file's other column
    /// chunks would make loading the page index of a wide file take far more than the
    /// columns a scan reads; their indexes are left out, and their pages, if read after all,
    /// are read whole.
    fn page_index_masks(&self) -> PageIndexMasks {
        let loaded = &self.prepared.loaded;
        let (filtered, read) = self.scan_leaves();
        let row_groups = loaded
            .file_in_parts
            .is_none()
            .then(|| self.row_groups.row_group_indexes().collect::<Vec<_>>());
        let mask = |columns: Vec<usize>| match &row_groups {
            Some(row_groups) => ColumnChunkMask::row_groups_and_columns(
                row_groups.iter().copied(),
                columns,
            ),
            None => ColumnChunkMask::columns(columns),
        };
        PageIndexMasks {
            column_index: mask(filtered),
            offset_index: mask(read),
        }
    }

    /// The leaf columns of the file that the scan's predicate reads, and those that the
    /// scan reads: of its predicate and its projection.
    fn scan_leaves(&self) -> (Vec<usize>, Vec<usize>) {
        let loaded = &self.prepared.loaded;
        let prepared = &loaded.prepared;
        let parquet_schema = loaded.reader_metadata.parquet_schema();
        let roots = parquet_schema.root_schema().get_fields().len();
        // The columns of the scan's predicate and projection are those of the physical file
        // schema, whose fields are the file's root columns, then any virtual columns.
        let leaves = |columns: &mut dyn Iterator<Item = usize>| {
            let mask = ProjectionMask::roots(
                parquet_schema,
                columns.filter(|&column| column < roots),
            );
            (0..parquet_schema.num_columns())
                .filter(|&leaf| mask.leaf_included(leaf))
                .collect::<Vec<_>>()
        };
        let filtered = leaves(
            &mut prepared
                .predicate
                .iter()
                .flat_map(collect_columns)
                .map(|column| column.index()),
        );
        let read = leaves(&mut prepared.projection.column_indices().into_iter().chain(
            filtered.iter().map(|&leaf| {
                // `leaves` takes roots: the root of each filtered leaf.
                parquet_schema.get_column_root_idx(leaf)
            }),
        ));
        (filtered, read)
    }

    /// Load bloom filters needed for pruning when enabled and a pruning predicate exists.
    async fn load_bloom_filters(mut self) -> Result<BloomFiltersLoadedParquetOpen> {
        let num_row_groups = self
            .prepared
            .loaded
            .reader_metadata
            .metadata()
            .num_row_groups();
        let mut row_group_bloom_filters =
            vec![BloomFilterStatistics::new(); num_row_groups];

        let pruning = Arc::clone(&self.prepared.pruning);
        if let Some(predicate) = pruning.row_groups.as_deref()
            && self.prepared.loaded.prepared.enable_bloom_filter
            && !self.row_groups.is_empty()
            && self
                .row_groups
                .row_group_indexes()
                .any(|idx| !self.row_groups.access_plan().is_fully_matched(idx))
        {
            let reader_metadata = self.prepared.loaded.reader_metadata.clone();
            let physical_file_schema =
                &self.prepared.loaded.prepared.physical_file_schema;
            let parquet_columns: Vec<(String, usize, ColumnDescPtr)> =
                bloom_columns(predicate)
                    .filter_map(|column_name| {
                        let parquet_schema = reader_metadata.parquet_schema();
                        let (column_idx, _) = parquet_column(
                            parquet_schema,
                            physical_file_schema,
                            column_name,
                        )?;
                        Some((
                            column_name.to_owned(),
                            column_idx,
                            parquet_schema.column(column_idx),
                        ))
                    })
                    .collect();
            // A dynamic filter's Bloom filters are left unread for the row groups
            // whose column chunks the scan reads from a cache: such a filter comes
            // mid-scan, so its reads wait on the object store while the data waits
            // in the cache. A static filter's are read: a point lookup's filters
            // spare the page index and the reads around the row groups they rule
            // out, and planning may have read them already.
            let read = match parquet_columns.is_empty() || pruning.generation == 0 {
                true => vec![],
                false => self.scan_leaves().1,
            };
            let prepared = &mut self.prepared.loaded.prepared;

            // Statistics have already proved that every row of a fully matched
            // group matches the predicate, so its Bloom filters cannot prune it.
            let row_groups = self
                .row_groups
                .row_group_indexes()
                .filter(|&idx| !self.row_groups.access_plan().is_fully_matched(idx))
                .filter(|&idx| {
                    pruning.bloom_sample.as_ref().is_none_or(|sample| {
                        sample.take(
                            idx,
                            reader_metadata.metadata().row_group(idx),
                            &parquet_columns,
                        )
                    })
                })
                .collect::<Vec<_>>();
            let unread = cached_without_filters(
                prepared.parquet_file_reader_factory.as_ref(),
                &prepared.partitioned_file,
                reader_metadata.metadata(),
                &read,
                &parquet_columns,
                &row_groups,
            );
            let wanted = |row_group, column| !unread.contains(&(row_group, column));
            // Probe large filters for the blocks the predicate's values map to;
            // read the others whole, together.
            let unprobed = load_probed(
                prepared.async_file_reader.as_mut(),
                reader_metadata.metadata(),
                predicate.literal_guarantees(),
                &parquet_columns,
                &row_groups,
                &wanted,
                &mut row_group_bloom_filters,
            )
            .await;
            let unprobed = load_whole(
                prepared.async_file_reader.as_mut(),
                reader_metadata.metadata(),
                unprobed,
                &mut row_group_bloom_filters,
                &prepared.file_metrics.predicate_evaluation_errors,
            )
            .await;
            if !unprobed.is_empty() {
                // Use the existing reader for bloom filter I/O;
                // replace with a fresh reader for decoding below.
                let replacement_reader =
                    prepared.parquet_file_reader_factory.create_reader(
                        prepared.partition_index,
                        prepared.partitioned_file.clone(),
                        prepared.metadata_size_hint,
                        &prepared.metrics,
                    )?;
                let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(
                    mem::replace(&mut prepared.async_file_reader, replacement_reader),
                    reader_metadata,
                );
                for (idx, (column_name, column_idx, descriptor)) in unprobed {
                    let bf: Sbbf = match builder
                        .get_row_group_column_bloom_filter(idx, *column_idx)
                        .await
                    {
                        Ok(Some(bf)) => bf,
                        Ok(None) => continue,
                        Err(e) => {
                            debug!("Ignoring error reading bloom filter: {e}");
                            prepared.file_metrics.predicate_evaluation_errors.add(1);
                            continue;
                        }
                    };
                    row_group_bloom_filters[idx].insert(
                        column_name,
                        bf,
                        Arc::clone(descriptor),
                    );
                }
            }
        }

        Ok(BloomFiltersLoadedParquetOpen {
            prepared: self,
            row_group_bloom_filters,
        })
    }
}

impl BloomFiltersLoadedParquetOpen {
    /// Apply bloom filter pruning using already loaded bloom filters.
    fn prune_bloom_filters(mut self) -> RowGroupsPrunedParquetOpen {
        let bloom_filter_eval_time = self
            .prepared
            .prepared
            .loaded
            .prepared
            .file_metrics
            .bloom_filter_eval_time
            .clone();
        let _timer_guard = bloom_filter_eval_time.timer();
        let pruning = Arc::clone(&self.prepared.prepared.pruning);
        if let Some(predicate) = pruning.row_groups.as_deref()
            && self.prepared.prepared.loaded.prepared.enable_bloom_filter
            && !self.prepared.row_groups.is_empty()
        {
            let ruled_out = self.prepared.row_groups.apply_bloom_filters(
                predicate,
                &self.prepared.prepared.loaded.prepared.file_metrics,
                &self.row_group_bloom_filters,
            );
            if ruled_out && let Some(sample) = &pruning.bloom_sample {
                sample.observe(true);
            }
        }

        self.prepared
    }
}

impl RowGroupsPrunedParquetOpen {
    /// Build the final parquet stream once all pruning work is complete.
    fn build_stream(self) -> Result<ParquetStreamMorsel> {
        let RowGroupsPrunedParquetOpen {
            prepared,
            mut row_groups,
            part,
            condition,
        } = self;
        let FiltersPreparedParquetOpen {
            loaded,
            pruning,
            pruned_file,
        } = prepared;
        let MetadataLoadedParquetOpen {
            prepared,
            reader_metadata,
            options,
            deferred_row_selection: _,
            plan,
            file_in_parts,
        } = loaded;

        let file_metadata = Arc::clone(reader_metadata.metadata());
        let rg_metadata = file_metadata.row_groups();

        // Prune by limit if limit is set and limit order is not sensitive
        if let (Some(limit), false) = (prepared.limit, prepared.preserve_order) {
            row_groups.prune_by_limit(limit, rg_metadata, &prepared.file_metrics);
        }

        // Build the access plan. Fully matched row groups have all rows
        // satisfying the predicate, so page pruning and row filter evaluation
        // can be skipped for them.
        let mut access_plan = row_groups.build();

        // Page index pruning: if all data on individual pages can
        // be ruled using page metadata, rows from other columns
        // with that range can be skipped as well.
        if prepared.enable_page_index
            && !access_plan.is_empty()
            && let Some(page_pruning_predicate) = pruning.pages.as_ref()
        {
            // A limit prunes the pages of each part by the part's own rows.
            let page_limit = if prepared.preserve_order {
                None
            } else {
                prepared.limit
            };
            let prune_pages = |access_plan| {
                let page_pruning_result = page_pruning_predicate
                    .prune_plan_with_page_index_and_metrics(
                        access_plan,
                        &prepared.physical_file_schema,
                        reader_metadata.parquet_schema(),
                        file_metadata.as_ref(),
                        &prepared.file_metrics,
                        page_limit,
                    );
                ParquetFileMetrics::add_page_index_pages_skipped_by_fully_matched(
                    &prepared.metrics,
                    prepared.partition_index,
                    &prepared.file_name,
                    page_pruning_result.pages_skipped_by_fully_matched,
                );
                ParquetFileMetrics::add_limit_pruned_rows(
                    &prepared.metrics,
                    prepared.partition_index,
                    &prepared.file_name,
                    page_pruning_result.limit_pruned_rows,
                );
                page_pruning_result.access_plan
            };
            match &pruned_file {
                // The first part of the file to read a row group prunes its
                // pages for all the parts that read it.
                Some(pruned_file) if page_limit.is_none() => {
                    let pages = pruned_file.pages(rg_metadata.len());
                    for idx in access_plan.row_group_indexes() {
                        if access_plan.is_fully_matched(idx) {
                            continue;
                        }
                        let pruned = pages[idx].get_or_init(|| {
                            let mut row_group =
                                ParquetAccessPlan::new_none(rg_metadata.len());
                            row_group.scan(idx);
                            prune_pages(row_group).inner()[idx].clone()
                        });
                        match pruned {
                            RowGroupAccess::Skip => access_plan.skip(idx),
                            RowGroupAccess::Scan => {}
                            RowGroupAccess::Selection(selection) => {
                                access_plan.scan_selection(idx, selection.clone())
                            }
                        }
                    }
                }
                _ => access_plan = prune_pages(access_plan),
            }
        }

        // A file that the scan reads in full records the granules its filter
        // matches no row of where no scan has yet: of its TopK filters with
        // its static conjuncts if it has any, else of the latter.
        let top_k_fetch = condition.as_ref().and_then(|c| c.hashes.top_k_fetch);
        let recorder = match (&prepared.condition_cache, condition) {
            (Some(cache), Some(ConditionState { hashes, recording })) => {
                recording.and_then(|(key, entry)| {
                    // What a TopK filter's bounds pruned of the part has no
                    // row that passes them either: the file reads the part.
                    let read = match hashes.top_k {
                        Some(_) => &part,
                        None => &access_plan,
                    };
                    let unrecorded = entry.as_ref().is_none_or(|entry| {
                        read.row_group_index_iter().any(|idx| !entry.recorded(idx))
                    });
                    // Filters pushed down whole would drop rows by the dynamic
                    // filters before a static recorder sees them.
                    (prepared.condition_rows.is_some()
                        && prepared.adaptive_row_filters.is_some()
                        && (hashes.top_k.is_some() || !prepared.pushdown_filters)
                        && unrecorded)
                        .then(|| {
                            let rows: Vec<usize> = rg_metadata
                                .iter()
                                .map(|row_group| row_group.num_rows() as usize)
                                .collect();
                            Arc::new(ConditionRecorder::new(
                                cache.get_or_insert(&key, &rows),
                                read,
                                rg_metadata,
                                hashes.top_k.is_some(),
                            ))
                        })
                })
            }
            _ => None,
        };
        // A file the scan reads no row of, and records nothing of, needs no
        // decoder.
        if access_plan.row_group_index_iter().next().is_none() && recorder.is_none() {
            return Ok(ParquetStreamMorsel {
                stream: futures::stream::empty().boxed(),
                rows_before_lookahead: 0,
            });
        }

        // Prepare access plans, then apply row-group ordering tweaks per
        // run. Two composable steps:
        //
        // 1. `reorder_by_statistics`: sort row groups by `min(col)` ASC.
        //    Fixes out-of-order row groups (e.g. append-heavy workloads).
        //    Skipped gracefully when statistics aren't available or the
        //    sort expression isn't a plain column.
        //
        // 2. `reverse`: flip the iteration order for DESC requests, applied
        //    AFTER any reorder so the reversed order is correct whether or
        //    not reorder changed anything. Local selections move with their
        //    row groups.
        //
        // For sorted data: reorder is a no-op, reverse gives perfect DESC.
        // For unsorted data: reorder fixes the order, reverse flips for DESC.
        //
        // Both inputs come from the sort-pushdown channel —
        // `ParquetSource::try_pushdown_sort` sets `sort_order_for_reorder`
        // and/or `reverse_row_groups`.
        let prepare_access_plan =
            |plan: ParquetAccessPlan| -> Result<PreparedAccessPlan> {
                let mut prepared_plan = plan.prepare(rg_metadata)?;
                if let Some(sort_order) = prepared.sort_order_for_reorder.as_ref() {
                    prepared_plan = prepared_plan.reorder_by_statistics(
                        sort_order,
                        file_metadata.as_ref(),
                        &prepared.physical_file_schema,
                    )?;
                }
                if prepared.reverse_row_groups {
                    prepared_plan = prepared_plan.reverse();
                }
                Ok(prepared_plan)
            };

        let arrow_reader_metrics = ArrowReaderMetrics::enabled();

        let plans = DecoderReadPlans::try_new(
            &prepared,
            &reader_metadata,
            plan.as_deref(),
            pruned_file.as_deref(),
            &access_plan,
            recorder.as_ref().zip(prepared.condition_rows.as_ref()),
        )?;

        // The values of the row groups whose dictionaries have them all come
        // before the rows of the others.
        let dictionaries = match prepared.distinct_values && recorder.is_none() {
            true => {
                let cache = prepared
                    .parquet_file_reader_factory
                    .page_cache(&prepared.partitioned_file);
                let arrays = cache.and_then(|cache| cache.arrays());
                let projection = &plans.projection;
                Dictionaries::take(
                    &reader_metadata,
                    projection,
                    &mut access_plan,
                    arrays,
                )?
            }
            false => None,
        };
        let mut byte_progress = prepared.byte_progress;
        let elapsed_compute = prepared.baseline_metrics.elapsed_compute().clone();
        let dictionaries = match dictionaries {
            None => None,
            Some(dictionaries) => {
                let read = dictionaries.len();
                (prepared.file_metrics.row_groups_read_by_dictionary).add(read);
                if access_plan.row_group_index_iter().next().is_none() {
                    return Ok(ParquetStreamMorsel {
                        stream: dictionaries.into_stream(
                            prepared.async_file_reader,
                            plans.projection,
                            prepared.batch_size,
                            elapsed_compute,
                            Some(byte_progress),
                        ),
                        rows_before_lookahead: 0,
                    });
                }
                (read > 0).then_some(dictionaries)
            }
        };

        // A normal output batch may take the whole file to fill. While
        // recording a TopK, give it enough rows to tighten its bound first.
        let coalesce =
            plans.after_decoding.is_some() || !plans.dynamic_after_decoding.is_empty();
        let batch_size = match (&recorder, top_k_fetch) {
            (Some(r), Some(fetch)) if coalesce && r.observes_output() => {
                prepared.batch_size.min(fetch)
            }
            _ => prepared.batch_size,
        };
        // Waiting for the cutoff can also delay reads of other columns.
        // Preserve that overlap for scans reading more than the sort key.
        let delay_lookahead = batch_size < prepared.batch_size
            && prepared.enable_page_index
            && prepared.parquet_file_reader_factory.files_ahead() == 1
            && plans.reads_one_leaf(reader_metadata.parquet_schema().num_columns());
        let DecoderReadPlans {
            projection: decoder_projection,
            row_filter_context: precomputed_context,
            after_decoding,
            dynamic_after_decoding: _,
            byte_strings,
            records,
        } = plans;
        // A file that records its static filter alone reads every row group
        // it plans; one that records its TopK filters too reads as any other.
        let recorder = recorder
            .filter(|recorder| recorder.observes_output() || records != Recording::None);
        let records_static = recorder
            .as_ref()
            .is_some_and(|recorder| !recorder.observes_output());
        // Only a file that records decodes the row numbers it records by.
        let condition_rows = prepared
            .condition_rows
            .as_ref()
            .filter(|_| recorder.is_some());
        let recording_state = condition_rows.and_then(|rows| rows.virtual_state.as_ref());

        // Lazily-registered suppression counter shared by the open-time first-RG
        // skip below and the stream's per-RG toggle (registered on first use so
        // scans that never suppress don't carry a zero-valued counter).
        let mut row_filter_skipped_fully_matched =
            RowFilterSkippedFullyMatchedMetric::new(
                &prepared.metrics,
                prepared.partition_index,
                &prepared.file_name,
            );
        let InitialDecoderState {
            decoder,
            rg_plan,
            filter_installed,
            row_filter_context,
        } = {
            // Build the prepared access plan first — `prepare_access_plan` may
            // call `reorder_by_statistics` (for `sort_order_for_reorder`) and
            // `reverse` (for `reverse_row_groups`), both of which arrange row
            // groups in the physical scan order the decoder will read.
            // We MUST build our `rg_plan` from this reordered
            // list, otherwise our per-RG pruner check would consult the
            // metadata of a different RG than the decoder is about to yield.
            let decoder_config = DecoderBuilderConfig {
                projection_mask: decoder_projection.projection_mask(),
                batch_size: prepared.batch_size,
                arrow_reader_metrics: &arrow_reader_metrics,
                force_filter_selections: prepared.force_filter_selections,
                // Rows that filters after decoding drop do not count toward the limit.
                decoder_limit: prepared.limit.filter(|_| !coalesce),
                page_cache: prepared
                    .parquet_file_reader_factory
                    .page_cache(&prepared.partitioned_file),
            };

            let prepared_access_plan = prepare_access_plan(access_plan)?;
            // Move selections into the decoder, retaining what is needed for
            // pruning, filter toggles, prefetching and byte accounting.
            let (selections, rg_plan): (Vec<_>, VecDeque<RgPlanEntry>) =
                prepared_access_plan
                    .row_groups
                    .into_iter()
                    .map(|rg| {
                        let rg_index = rg.selection.row_group_index();
                        let entry = RgPlanEntry {
                            rg_index,
                            selection: rg.selection.selection().cloned(),
                            bytes: row_group_bytes(&rg_metadata[rg_index]),
                            fully_matched: rg.fully_matched,
                        };
                        (rg.selection, entry)
                    })
                    .unzip();

            // Decide the initial row filter state based on the first RG to
            // read. If that RG is `fully_matched` the per-row predicate is
            // a no-op for every row, so we install an empty `RowFilter`
            // (arrow-rs's `has_predicates` check then short-circuits the
            // per-row eval) and the stream toggles back to the real filter
            // at the first non-fully-matched RG boundary.
            //
            // `RowFilterContext` carries everything `build_row_filter`
            // needs so the stream can regenerate the filter later — the
            // installed filter is owned by the decoder and is not
            // recoverable once replaced.
            let first_rg_fully_matched = rg_plan.front().is_some_and(|e| e.fully_matched);
            let row_filter_context = precomputed_context;

            // The parts of a file share the metadata that decodes it, but for
            // one that records, which decodes its row numbers too.
            let decoder_metadata = match (&byte_strings, &file_in_parts, recording_state)
            {
                (None, _, None) => reader_metadata.clone(),
                (None, _, Some(state)) => {
                    let numbered = |options: &ArrowReaderOptions| {
                        ArrowReaderMetadata::try_new(
                            Arc::clone(&file_metadata),
                            options
                                .clone()
                                .with_virtual_columns(state.virtual_columns().to_vec())?,
                        )
                    };
                    match &plan {
                        Some(plan) => plan.numbered(&file_metadata, numbered)?,
                        None => numbered(&options)?,
                    }
                }
                (Some(columns), _, Some(state)) => columns.reader_metadata(
                    &file_metadata,
                    &options
                        .clone()
                        .with_virtual_columns(state.virtual_columns().to_vec())?,
                )?,
                (Some(columns), None, None) => {
                    columns.reader_metadata(&file_metadata, &options)?
                }
                (Some(columns), Some(file), None) => file
                    .byte_strings(&file_metadata, || {
                        columns.reader_metadata(&file_metadata, &options)
                    })?,
            };
            let mut builder = decoder_config.build(selections, decoder_metadata);
            let mut filter_installed = false;
            if let Some(ctx) = row_filter_context.as_ref() {
                if first_rg_fully_matched {
                    // The first RG is fully matched: install an empty filter
                    // and count the suppression, exactly as the per-RG toggle
                    // does mid-scan, so the metric is consistent whether the
                    // skip happens at open time or at a later boundary. The
                    // real filter is only built (lazily, from the prebuilt
                    // candidates) at the first non-fully-matched boundary.
                    builder = builder.with_row_filter(ctx.build_skipped_row_filter());
                    row_filter_skipped_fully_matched.add_one();
                } else {
                    builder = builder.with_row_filter(ctx.build_row_filter());
                    filter_installed = true;
                    if let Some(max_predicate_cache_size) =
                        prepared.max_predicate_cache_size
                    {
                        builder = builder
                            .with_max_predicate_cache_size(max_predicate_cache_size);
                    }
                }
            }

            InitialDecoderState {
                decoder: builder.build()?,
                rg_plan,
                filter_installed,
                row_filter_context,
            }
        };

        let dictionary_projection = Arc::clone(&decoder_projection);
        // Track how much of this file range the scan has finished with. Credit
        // up front every row group it will not read: those pruning removed, and
        // — for a file split into ranges for parallelism — those belonging to
        // another range. Without this the metric would sit at zero until the
        // first row group finishes decoding, reporting no progress for a scan
        // that may have just proved most of its work unnecessary.
        // Every row group still in `rg_plan` is one this range owns, since the
        // plan it was built from was pruned by range with the same assignment.
        // The planned row groups are therefore a subset of the in-range ones,
        // and subtracting leaves exactly those the scan will skip.
        let in_range_bytes: u64 = rg_metadata
            .iter()
            .filter(|rg_meta| {
                prepared.file_range.as_ref().is_none_or(|range| {
                    row_group_in_range(
                        rg_meta,
                        range,
                        prepared.row_group_range_assignment,
                    )
                })
            })
            .map(row_group_bytes)
            .sum();
        let planned_bytes: u64 = rg_plan.iter().map(|entry| entry.bytes).sum();
        byte_progress.credit(in_range_bytes.saturating_sub(planned_bytes));

        let predicate_cache_inner_records =
            prepared.file_metrics.predicate_cache_inner_records.clone();
        let predicate_cache_records =
            prepared.file_metrics.predicate_cache_records.clone();

        let files_ranges_pruned_statistics =
            prepared.file_metrics.files_ranges_pruned_statistics.clone();

        // Build a dynamic row-group pruner only when all three conditions hold:
        //   1) the scan has a predicate (so there is something to evaluate),
        //   2) the predicate has at least one not-yet-complete dynamic filter
        //      (`DynamicFilterTracking::Watching`) — static or already-complete
        //      predicates were fully consumed by `prune_by_statistics` at file
        //      open, so re-evaluating them per RG boundary would be wasted work,
        //   3) there is at least one pending RG that could be skipped.
        // The pruner subscribes once to every still-incomplete dynamic filter
        // via the `DynamicFilterTracker` watch channel (#22460), so detecting
        // a threshold change is a single atomic load — not a tree walk per
        // RG check.
        // A file that records its filter reads every row group it plans.
        let row_group_pruner = match &prepared.predicate {
            Some(predicate)
                if rg_plan.len() > 1
                    && !records_static
                    && matches!(
                        DynamicFilterTracking::classify(predicate),
                        DynamicFilterTracking::Watching(_)
                    ) =>
            {
                Some(RowGroupPruner::new(
                    Arc::clone(predicate),
                    Arc::clone(&prepared.physical_file_schema),
                    Arc::clone(reader_metadata.metadata()),
                    prepared.predicate_creation_errors.clone(),
                    prepared.file_metrics.predicate_evaluation_errors.clone(),
                    prepared.max_in_list_size,
                ))
            }
            _ => None,
        };
        let row_groups_pruned_dynamic = prepared
            .file_metrics
            .row_groups_pruned_dynamic_filter
            .clone();

        // Prefetch only if the scan reads every row group it plans to, which a
        // dynamic filter or a limit the decoder does not count may prevent.
        let reads_its_plan = row_group_pruner.is_none()
            && !prepared
                .file_pruner
                .as_ref()
                .is_some_and(FilePruner::is_watching)
            && (prepared.limit.is_none() || after_decoding.is_none());
        let prefetch = if reads_its_plan {
            prepared
                .parquet_file_reader_factory
                .create_prefetch(prepared.partition_index, &prepared.partitioned_file)
        } else {
            None
        };

        let prefetch_plan = prefetch.as_ref().and_then(|prefetch| {
            let row_groups: Vec<_> = (rg_plan.iter())
                .map(|entry| (entry.rg_index, entry.selection.clone()))
                .collect();
            let mut reach = prefetch.reach();
            // A limit may end the scan within the next row group.
            if prepared.limit.is_some() {
                reach.read_ahead_bytes = 0;
            }
            PrefetchPlan::try_new(
                Arc::clone(reader_metadata.metadata()),
                row_groups,
                decoder_projection.projection_mask(),
                reach,
                Arc::clone(&prepared.late_reads),
            )
        });
        let mut stream = PushDecoderStreamState {
            decoder: Some(decoder),
            active_reader: None,
            rg_plan,
            reader: Some(prepared.async_file_reader),
            first_fetch: None,
            nans: may_hold_nans(
                reader_metadata.metadata(),
                decoder_projection.projection_mask(),
            ),
            decoder_projection,
            arrow_reader_metrics,
            predicate_cache_inner_records,
            predicate_cache_records,
            baseline_metrics: prepared.baseline_metrics,
            row_group_pruner,
            row_groups_pruned_dynamic,
            row_filter_context,
            filter_installed,
            row_filter_skipped_fully_matched,
            byte_progress,
            prefetch,
            ahead: None,
            prefetch_plan,
            stop: prepared.parquet_file_reader_factory.scan_stop(),
        };
        stream.start_first_fetch()?;
        let mut stream = stream.into_stream();
        if let Some(dictionaries) = dictionaries {
            let reader = prepared.parquet_file_reader_factory.create_reader(
                prepared.partition_index,
                prepared.partitioned_file.clone(),
                prepared.metadata_size_hint,
                &prepared.metrics,
            )?;
            let values = dictionaries.into_stream(
                reader,
                dictionary_projection,
                prepared.batch_size,
                elapsed_compute,
                None,
            );
            stream = values.chain(stream).boxed();
        }
        if coalesce {
            stream = coalesce_batches(stream, batch_size, prepared.limit);
        }
        // Wrap the stream so a dynamic filter can stop the file scan early, but
        // only when the pruner is still watching a filter that can change
        // mid-scan. For a static (or already-complete) predicate the up-front
        // `prune_file` check already captured everything that can be pruned, so
        // per-batch re-checking would only add overhead.
        let stream = match prepared.file_pruner {
            Some(file_pruner) if file_pruner.is_watching() && !records_static => {
                EarlyStoppingStream::new(
                    stream,
                    file_pruner,
                    files_ranges_pruned_statistics,
                )
                .boxed()
            }
            _ => stream,
        };
        // Count at the scan output, before any downstream exchange. A batch
        // counts once even when several pushed filters are pending.
        let mut dynamic: Vec<_> = prepared
            .predicate
            .iter()
            .flat_map(split_conjunction)
            .filter(|expr| expr.downcast_ref::<DynamicFilterPhysicalExpr>().is_some())
            .cloned()
            .collect();
        let mut rows_before_lookahead = 0;
        let stream = if dynamic.is_empty() {
            stream
        } else {
            let rows = MetricBuilder::new(&prepared.metrics)
                .with_type(MetricType::Summary)
                .counter(
                    "output_rows_with_pending_dynamic_filter",
                    prepared.partition_index,
                );
            dynamic.retain(dynamic_conjunct_pending);
            if dynamic.is_empty() {
                stream
            } else {
                // The first small batch can publish a loose cutoff. Planning
                // ahead then fixes the next file's page ranges too early.
                // Give the sort up to one normal batch to refine the bound.
                if delay_lookahead {
                    rows_before_lookahead = prepared.batch_size;
                }
                stream
                    .inspect_ok(move |batch| {
                        dynamic.retain(dynamic_conjunct_pending);
                        if !dynamic.is_empty() {
                            rows.add(batch.num_rows());
                        }
                    })
                    .boxed()
            }
        };
        // Outside the early stop: what a TopK filter ends early has no row
        // that passes it.
        let stream = match recorder {
            Some(recorder) => condition::recording(stream, recorder),
            None => stream,
        };
        Ok(ParquetStreamMorsel {
            stream,
            rows_before_lookahead,
        })
    }
}

/// The on-disk size of a row group, as credited to the `bytes_processed` metric documented on
/// [`ParquetFileMetrics`].
fn row_group_bytes(rg_meta: &RowGroupMetaData) -> u64 {
    u64::try_from(rg_meta.compressed_size()).unwrap_or(0)
}

type ConstantColumns = HashMap<String, ScalarValue>;

/// True when substituting `stats_constants` — the columns this file's
/// statistics prove constant — is on its own enough to collapse `predicate`
/// to a constant no row can satisfy (`false`, or NULL, which filters treat
/// as false).
///
/// Only the statistics substitution is applied, so a predicate that needs
/// the missing-column adapter or partition-value folding to collapse does
/// not qualify: those are separate proofs with their own pruning paths.
///
/// `schema` must resolve every column the predicate can reference — pass the
/// full table schema, since the simplifier types each node as it walks and
/// the substitution leaves non-constant columns in place. Substitution or
/// simplification failing is not proof, so both answer `false` and leave the
/// caller's normal pruning paths untouched.
fn stats_alone_unsatisfiable(
    predicate: &Arc<dyn PhysicalExpr>,
    stats_constants: &ConstantColumns,
    schema: &Schema,
) -> bool {
    let Ok(substituted) =
        replace_columns_with_literals(Arc::clone(predicate), stats_constants)
    else {
        return false;
    };
    let Ok(simplified) = PhysicalExprSimplifier::new(schema).simplify(substituted) else {
        return false;
    };
    simplified.downcast_ref::<Literal>().is_some_and(|l| {
        l.value().is_null() || l.value() == &ScalarValue::Boolean(Some(false))
    })
}

/// Extract constant column values from statistics, keyed by column name in the logical file schema.
fn constant_columns_from_stats(
    statistics: Option<&Statistics>,
    file_schema: &SchemaRef,
) -> ConstantColumns {
    let mut constants = HashMap::new();
    let Some(statistics) = statistics else {
        return constants;
    };

    let num_rows = match statistics.num_rows {
        Precision::Exact(num_rows) => Some(num_rows),
        _ => None,
    };

    for (idx, column_stats) in statistics
        .column_statistics
        .iter()
        .take(file_schema.fields().len())
        .enumerate()
    {
        let field = file_schema.field(idx);
        if let Some(value) =
            constant_value_from_stats(column_stats, num_rows, field.data_type())
        {
            constants.insert(field.name().clone(), value);
        }
    }

    constants
}

fn constant_value_from_stats(
    column_stats: &ColumnStatistics,
    num_rows: Option<usize>,
    data_type: &DataType,
) -> Option<ScalarValue> {
    if let (Precision::Exact(min), Precision::Exact(max)) =
        (&column_stats.min_value, &column_stats.max_value)
        // Float bounds exclude NaNs, so equal endpoints do not imply a constant.
        && !min.data_type().is_floating()
        && min == max
        && !min.is_null()
        && matches!(column_stats.null_count, Precision::Exact(0))
    {
        // Cast to the expected data type if needed (e.g., Utf8 -> Dictionary)
        if min.data_type() != *data_type {
            return min.cast_to(data_type).ok();
        }
        return Some(min.clone());
    }

    if let (Some(num_rows), Precision::Exact(nulls)) =
        (num_rows, &column_stats.null_count)
        && *nulls == num_rows
    {
        return ScalarValue::try_new_null(data_type).ok();
    }

    None
}

/// Return the initial [`ParquetAccessPlan`]
///
/// If the user has supplied a parquet access extension, use that; otherwise
/// return a plan that scans all row groups.
///
/// Returns an error if an invalid parquet access extension is provided.
///
/// Note: file_name is only used for error messages
fn create_initial_plan(
    file_name: &str,
    extensions: &datafusion_datasource::FileExtensions,
    rg_metadata: &[RowGroupMetaData],
) -> Result<ParquetAccessPlan> {
    let row_group_count = rg_metadata.len();
    match (
        extensions.get::<ParquetAccessPlan>(),
        extensions.get::<ParquetRowSelection>(),
    ) {
        (Some(_), Some(_)) => exec_err!(
            "Invalid parquet access extensions for {file_name}. \
            Specify either ParquetAccessPlan or ParquetRowSelection, not both"
        ),
        (Some(access_plan), None) => {
            let plan_len = access_plan.len();
            if plan_len != row_group_count {
                return exec_err!(
                    "Invalid ParquetAccessPlan for {file_name}. Specified {plan_len} row groups, but file has {row_group_count}"
                );
            }
            Ok(access_plan.clone())
        }
        (None, Some(row_selection)) => {
            ParquetAccessPlan::try_new_from_overall_row_selection(
                row_selection.selection().clone(),
                rg_metadata,
            )
        }
        // default to scanning all row groups
        (None, None) => Ok(ParquetAccessPlan::new_all(row_group_count)),
    }
}

/// Build a page pruning predicate from an optional predicate expression.
/// If the predicate is None or the predicate cannot be converted to a page pruning
/// predicate, return None.
pub(crate) fn build_page_pruning_predicate(
    predicate: &Arc<dyn PhysicalExpr>,
    file_schema: &SchemaRef,
    max_in_list_size: usize,
) -> Arc<PagePruningAccessPlanFilter> {
    Arc::new(PagePruningAccessPlanFilter::new_with_max_in_list_size(
        predicate,
        file_schema,
        max_in_list_size,
    ))
}

pub(crate) fn build_pruning_predicates(
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    file_schema: &SchemaRef,
    predicate_creation_errors: &Count,
    max_in_list_size: usize,
) -> Option<Arc<PruningPredicate>> {
    let predicate = predicate.as_ref()?;
    PruningPredicateBuilder::new()
        .with_file_schema(Arc::clone(file_schema))
        .with_error_counter(predicate_creation_errors)
        .with_max_in_list_size(max_in_list_size)
        .with_in_list_ranges(true)
        .build(Arc::clone(predicate))
}

/// The gap below which the page index ranges of a scan are read as one: `object_store`'s
/// coalescing gap, at which reading the bytes between costs about as much as another request.
/// Smaller gaps made more requests and, with tens of thousands of ranges, more work per
/// range than the bytes saved; reading the page index's whole region read more of it for
/// selective scans.
const PAGE_INDEX_COALESCE_GAP: u64 = object_store::OBJECT_STORE_COALESCE_DEFAULT;

/// `ranges`, sorted, with those less than `gap` bytes apart read as one.
fn coalesce_index_ranges(ranges: &[Range<u64>], gap: u64) -> Vec<Range<u64>> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable_by_key(|range| range.start);
    let mut coalesced: Vec<Range<u64>> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match coalesced.last_mut() {
            Some(last) if range.start <= last.end.saturating_add(gap) => {
                last.end = last.end.max(range.end)
            }
            _ => coalesced.push(range),
        }
    }
    coalesced
}

/// The column chunks whose column and offset indexes a scan of a file loads.
struct PageIndexMasks {
    column_index: ColumnChunkMask,
    offset_index: ColumnChunkMask,
}

/// The row groups and leaf columns, of `columns` in `row_groups`, whose Bloom filters
/// a scan that reads the leaf columns `read` leaves unread: those of the row groups
/// whose column chunks that the scan reads `factory`'s cache holds whole, and whose
/// filters it does not. Decoding such a row group's chunks from the cache costs less
/// than waiting for its filter from the object store would save.
fn cached_without_filters(
    factory: &dyn ParquetFileReaderFactory,
    file: &PartitionedFile,
    metadata: &ParquetMetaData,
    read: &[usize],
    columns: &[(String, usize, ColumnDescPtr)],
    row_groups: &[usize],
) -> HashSet<(usize, usize)> {
    let mut unread = HashSet::new();
    if read.is_empty() {
        return unread;
    }
    for &row_group in row_groups {
        let group = metadata.row_group(row_group);
        // The filters of the columns, with the range of each whose length is known.
        let filters: Vec<(usize, Option<Range<u64>>)> = columns
            .iter()
            .filter_map(|(_, column, _)| {
                let chunk = group.column(*column);
                let offset = u64::try_from(chunk.bloom_filter_offset()?).ok()?;
                let range = chunk
                    .bloom_filter_length()
                    .and_then(|length| u64::try_from(length).ok())
                    .map(|length| offset..offset.saturating_add(length));
                Some((*column, range))
            })
            .collect();
        if filters.is_empty() {
            continue;
        }
        let ranges: Vec<Range<u64>> = (filters.iter())
            .filter_map(|(_, range)| range.clone())
            .chain(read.iter().map(|&leaf| {
                let (start, length) = group.column(leaf).byte_range();
                start..start.saturating_add(length)
            }))
            .collect();
        let Some(cached) = factory.cached_bytes(file, &ranges) else {
            // No cache that tells what it holds: every filter is read.
            return unread;
        };
        let held =
            |at: usize| cached.get(at) == Some(&(ranges[at].end - ranges[at].start));
        let located = ranges.len() - read.len();
        if !(located..ranges.len()).all(held) {
            continue;
        }
        let mut filter_at = 0;
        for (column, range) in &filters {
            let filter_held = match range {
                Some(_) => {
                    filter_at += 1;
                    held(filter_at - 1)
                }
                None => false,
            };
            if !filter_held {
                unread.insert((row_group, *column));
            }
        }
    }
    unread
}

/// Returns a `ArrowReaderMetadata` with the page index of the column chunks
/// `masks` selects loaded, loading it from the underlying `AsyncFileReader`
/// of a file of `file_size` bytes if necessary: only their byte ranges, read
/// as the file's metadata, those within [`PAGE_INDEX_COALESCE_GAP`] of each
/// other as one.
async fn load_page_index<T: AsyncFileReader>(
    reader_metadata: ArrowReaderMetadata,
    input: &mut T,
    options: ArrowReaderOptions,
    masks: PageIndexMasks,
    file_size: u64,
) -> Result<ArrowReaderMetadata> {
    let parquet_metadata = reader_metadata.metadata();
    let missing_column_index = options.column_index_policy() != PageIndexPolicy::Skip
        && !parquet_metadata
            .page_index()
            .is_some_and(|page_index| page_index.has_column_indexes());
    let missing_offset_index = options.offset_index_policy() != PageIndexPolicy::Skip
        && !parquet_metadata
            .page_index()
            .is_some_and(|page_index| page_index.has_offset_indexes());
    // You may ask yourself: why are we even checking if the page index is already loaded here?
    // Didn't we explicitly *not* load it above?
    // Well it's possible that a custom implementation of `AsyncFileReader` gives you
    // the page index even if you didn't ask for it (e.g. because it's cached)
    // so it's important to check that here to avoid extra work.
    if missing_column_index || missing_offset_index {
        // Copies of the metadata share its column chunks.
        let m = Arc::unwrap_or_clone(Arc::clone(parquet_metadata));
        let mut decoder =
            ParquetMetaDataPushDecoder::try_new_with_metadata(file_size, m)?
                .with_column_index_policy(options.column_index_policy())
                .with_offset_index_policy(options.offset_index_policy())
                .with_column_index_mask(masks.column_index)
                .with_offset_index_mask(masks.offset_index);
        let new_parquet_metadata = loop {
            match decoder.try_decode()? {
                DecodeResult::NeedsData(ranges) => {
                    let ranges = coalesce_index_ranges(&ranges, PAGE_INDEX_COALESCE_GAP);
                    let data = input.get_metadata_ranges(ranges.clone()).await?;
                    decoder.push_ranges(ranges, data)?;
                }
                DecodeResult::Data(metadata) => break metadata,
                DecodeResult::Finished => {
                    return internal_err!(
                        "the page index decoder finished without metadata"
                    );
                }
            }
        };
        Ok(reader_metadata.with_metadata(Arc::new(new_parquet_metadata))?)
    } else {
        // No need to load the page index again, just return the existing metadata
        Ok(reader_metadata)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use super::{ConstantColumns, ParquetMorselizer, constant_columns_from_stats};
    use crate::metadata::{CachedParquetMetaData, DFParquetMetadata};
    use crate::source::ParquetSource;
    use crate::{
        CachedParquetFileReaderFactory, DefaultParquetFileReaderFactory,
        ParquetFileReaderFactory, ParquetFileSchemaProvider, ParquetRowSelection,
        RowGroupAccess,
    };
    use arrow::array::{
        Array, ArrayRef, AsArray, Float64Array, RecordBatch, StructArray, record_batch,
    };
    use arrow::buffer::BooleanBuffer;
    use arrow::datatypes::{DataType, Field, Float64Type, Int32Type, Schema, SchemaRef};
    use bytes::{BufMut, Bytes, BytesMut};
    use datafusion_common::{
        ColumnStatistics, ScalarValue, Statistics, assert_contains, internal_err,
        stats::Precision,
    };
    use datafusion_datasource::file::FileSource;
    use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
    use datafusion_datasource::morsel::{Morsel, Morselizer};
    use datafusion_datasource::{PartitionedFile, TableSchema, TableSchemaBuilder};
    use datafusion_execution::cache::cache_manager::{
        CachedFileMetadataEntry, FileMetadataCache,
    };
    use datafusion_execution::cache::condition_cache::{GRANULE_ROWS, PART_ROWS};
    use datafusion_execution::cache::default_cache::DefaultCache;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_expr::{Expr, col, lit};
    use datafusion_functions::core::expr_fn::get_field;
    use datafusion_physical_expr::utils::conjunction;
    use datafusion_physical_expr::{
        PhysicalExpr,
        expressions::{Column, DynamicFilterPhysicalExpr, Literal},
        planner::logical2physical,
        projection::ProjectionExprs,
    };
    use datafusion_physical_expr_adapter::{
        DefaultPhysicalExprAdapterFactory, replace_columns_with_literals,
    };
    use datafusion_physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue};
    use datafusion_pruning::MAX_IN_LIST_SIZE;
    use futures::stream::BoxStream;
    use futures::{StreamExt, TryStreamExt};
    use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory, path::Path};
    use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
    use parquet::arrow::{ArrowSchemaConverter, ArrowWriter, parquet_to_arrow_schema};
    use parquet::basic::ConvertedType;
    use parquet::data_type::{ByteArray, ByteArrayType, Int32Type as ParquetInt32Type};
    #[cfg(feature = "parquet_encryption")]
    use parquet::encryption::encrypt::FileEncryptionProperties;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, KeyValue, ParquetMetaData,
        ParquetMetaDataReader,
    };
    use parquet::file::page_cache::{ArrayCache, BatchKey, PageCache};
    use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use parquet::schema::types::{SchemaDescPtr, SchemaDescriptor};
    use std::collections::VecDeque;
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Builder for creating [`ParquetMorselizer`] instances with sensible defaults for tests.
    /// This helps reduce code duplication and makes it clear what differs between test cases.
    struct ParquetMorselizerBuilder {
        store: Option<Arc<dyn ObjectStore>>,
        table_schema: Option<TableSchema>,
        partition_index: usize,
        projection_indices: Option<Vec<usize>>,
        projection: Option<ProjectionExprs>,
        batch_size: usize,
        limit: Option<usize>,
        predicate: Option<Arc<dyn PhysicalExpr>>,
        metadata_size_hint: Option<usize>,
        metrics: ExecutionPlanMetricsSet,
        parquet_file_reader_factory: Option<Arc<dyn ParquetFileReaderFactory>>,
        pushdown_filters: bool,
        adaptive_row_filters: bool,
        reorder_filters: bool,
        force_filter_selections: bool,
        enable_page_index: bool,
        enable_bloom_filter: bool,
        enable_row_group_stats_pruning: bool,
        coerce_int96: Option<TimeUnit>,
        max_predicate_cache_size: Option<usize>,
        max_in_list_size: usize,
        enable_rle_to_dictionary: bool,
        row_group_range_assignment: RowGroupRangeAssignment,
        statistics_bounds: bool,
        distinct_values: bool,
        reverse_row_groups: bool,
        preserve_order: bool,
        condition_cache: Option<Arc<ConditionCache>>,
        condition_scan: Option<u64>,
    }

    #[test]
    fn create_initial_plan_from_parquet_row_selection_extension() {
        let mut extensions = datafusion_datasource::FileExtensions::new();
        extensions.insert(ParquetRowSelection::new(RowSelection::from(vec![
            RowSelector::select(10),
            RowSelector::skip(20),
            RowSelector::select(30),
        ])));
        let rg_metadata = row_group_metadata(&[10, 20, 30]);

        let access_plan =
            create_initial_plan("test.parquet", &extensions, &rg_metadata).unwrap();

        assert_eq!(
            access_plan,
            ParquetAccessPlan::new(vec![
                RowGroupAccess::Scan,
                RowGroupAccess::Skip,
                RowGroupAccess::Scan,
            ])
        );
    }

    #[test]
    fn create_initial_plan_rejects_multiple_access_extensions() {
        let mut extensions = datafusion_datasource::FileExtensions::new();
        extensions.insert(ParquetAccessPlan::new_all(3));
        extensions.insert(ParquetRowSelection::new(RowSelection::from(vec![
            RowSelector::select(60),
        ])));
        let rg_metadata = row_group_metadata(&[10, 20, 30]);

        let err = create_initial_plan("test.parquet", &extensions, &rg_metadata)
            .unwrap_err()
            .to_string();

        assert_contains!(
            err,
            "Specify either ParquetAccessPlan or ParquetRowSelection, not both"
        );
    }

    fn row_group_metadata(row_counts: &[i64]) -> Vec<RowGroupMetaData> {
        let schema_descr = test_schema_descr();

        row_counts
            .iter()
            .map(|num_rows| {
                let column = ColumnChunkMetaData::builder(schema_descr.column(0))
                    .set_num_values(*num_rows)
                    .build()
                    .unwrap();

                RowGroupMetaData::builder(Arc::clone(&schema_descr))
                    .set_num_rows(*num_rows)
                    .set_column_metadata(vec![column])
                    .build()
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn should_load_page_index_checks_predicate_columns() {
        // "a" has page index offsets recorded in the footer, "b" does not
        let metadata = page_index_metadata(&[("a", true), ("b", false)], 1);

        // predicate on "a": the file has a page index for it, so load it
        assert!(should_load_page_index(
            metadata.clone(),
            Some(col("a").gt(lit(50i32))),
            ParquetAccessPlan::new_all(1),
        ));

        // predicate on "b": no page index for that column, so skip the load
        assert!(!should_load_page_index(
            metadata,
            Some(col("b").gt(lit(50i32))),
            ParquetAccessPlan::new_all(1),
        ));
    }

    fn test_schema_descr() -> SchemaDescPtr {
        let schema = Schema::new(vec![Field::new("a", DataType::Utf8, false)]);
        Arc::new(ArrowSchemaConverter::new().convert(&schema).unwrap())
    }

    /// Metadata for a file of Int32 `columns`, where each `(name,
    /// has_page_index)` entry controls whether the footer records page index
    /// offsets for that column.
    fn page_index_metadata(
        columns: &[(&str, bool)],
        num_row_groups: usize,
    ) -> ParquetMetaData {
        let arrow_schema = Schema::new(
            columns
                .iter()
                .map(|(name, _)| Field::new(*name, DataType::Int32, false))
                .collect::<Vec<_>>(),
        );
        let schema_descr =
            Arc::new(ArrowSchemaConverter::new().convert(&arrow_schema).unwrap());

        let row_groups = (0..num_row_groups)
            .map(|_| {
                let columns = columns
                    .iter()
                    .enumerate()
                    .map(|(idx, (_, has_page_index))| {
                        let mut builder =
                            ColumnChunkMetaData::builder(schema_descr.column(idx))
                                .set_num_values(10);
                        if *has_page_index {
                            builder = builder
                                .set_column_index_offset(Some(100))
                                .set_column_index_length(Some(10))
                                .set_offset_index_offset(Some(110))
                                .set_offset_index_length(Some(10));
                        }
                        builder.build().unwrap()
                    })
                    .collect();
                RowGroupMetaData::builder(Arc::clone(&schema_descr))
                    .set_num_rows(10)
                    .set_column_metadata(columns)
                    .build()
                    .unwrap()
            })
            .collect();
        let file_metadata =
            FileMetaData::new(1, 10, None, None, Arc::clone(&schema_descr), None);
        ParquetMetaData::new(file_metadata, row_groups)
    }

    /// Reports [`RowGroupsPrunedParquetOpen::should_load_page_index`] for
    /// hand-built parquet `metadata` (no I/O), an optional predicate, and a
    /// row group access plan.
    fn should_load_page_index(
        metadata: ParquetMetaData,
        predicate: Option<Expr>,
        plan: ParquetAccessPlan,
    ) -> bool {
        should_load_page_index_with_projection(metadata, predicate, plan, None)
    }

    fn should_load_page_index_with_projection(
        metadata: ParquetMetaData,
        predicate: Option<Expr>,
        plan: ParquetAccessPlan,
        projection: Option<&[usize]>,
    ) -> bool {
        let arrow_schema: SchemaRef = Arc::new(
            parquet_to_arrow_schema(metadata.file_metadata().schema_descr(), None)
                .unwrap(),
        );
        let page_pruning_predicate = predicate.map(|expr| {
            let predicate = logical2physical(&expr, &arrow_schema);
            build_page_pruning_predicate(&predicate, &arrow_schema, MAX_IN_LIST_SIZE)
        });

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let mut builder = ParquetMorselizerBuilder::new()
            .with_store(store)
            .with_schema(Arc::clone(&arrow_schema))
            .with_enable_page_index(true);
        if let Some(projection) = projection {
            builder = builder.with_projection_indices(projection);
        }
        let morselizer = builder.build();
        let file = PartitionedFile::new("test.parquet".to_string(), 100);
        let prepared = morselizer.prepare_open_file(file).unwrap().unwrap();
        let options = ArrowReaderOptions::new();
        let reader_metadata =
            ArrowReaderMetadata::try_new(Arc::new(metadata), options.clone()).unwrap();
        let open = RowGroupsPrunedParquetOpen {
            prepared: FiltersPreparedParquetOpen {
                loaded: MetadataLoadedParquetOpen {
                    prepared,
                    reader_metadata,
                    options,
                    deferred_row_selection: None,
                    plan: None,
                    file_in_parts: None,
                },
                pruning: Arc::new(FilePruning {
                    bloom_sample: None,
                    generation: 0,
                    row_groups: None,
                    pages: page_pruning_predicate,
                    fully_matched: Default::default(),
                }),
                pruned_file: None,
            },
            row_groups: RowGroupAccessPlanFilter::new(plan.clone()),
            part: plan,
            condition: None,
        };
        open.should_load_page_index().unwrap()
    }

    impl ParquetMorselizerBuilder {
        /// Create a new builder with sensible defaults for tests.
        fn new() -> Self {
            Self {
                store: None,
                table_schema: None,
                partition_index: 0,
                projection_indices: None,
                projection: None,
                batch_size: 1024,
                limit: None,
                predicate: None,
                metadata_size_hint: None,
                metrics: ExecutionPlanMetricsSet::new(),
                parquet_file_reader_factory: None,
                pushdown_filters: false,
                adaptive_row_filters: false,
                reorder_filters: false,
                force_filter_selections: false,
                enable_page_index: false,
                enable_bloom_filter: false,
                enable_row_group_stats_pruning: false,
                coerce_int96: None,
                max_predicate_cache_size: None,
                max_in_list_size: MAX_IN_LIST_SIZE,
                enable_rle_to_dictionary: false,
                row_group_range_assignment: RowGroupRangeAssignment::default(),
                statistics_bounds: false,
                distinct_values: false,
                reverse_row_groups: false,
                preserve_order: false,
                condition_cache: None,
                condition_scan: None,
            }
        }

        /// Record the granules no row of which passes the scan's TopK filters
        /// under `scan`, the hash of the scan's files.
        fn with_condition_scan(mut self, scan: u64) -> Self {
            self.condition_scan = Some(scan);
            self
        }

        /// Skip and record the granules the filter matches no row of in `cache`.
        fn with_condition_cache(mut self, cache: Arc<ConditionCache>) -> Self {
            self.condition_cache = Some(cache);
            self
        }

        /// Set the most rows of a batch.
        fn with_batch_size(mut self, batch_size: usize) -> Self {
            self.batch_size = batch_size;
            self
        }

        /// Set the object store (required for building).
        fn with_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
            self.store = Some(store);
            self
        }

        /// Create a simple table schema from a file schema (for files without partition columns).
        fn with_schema(mut self, file_schema: SchemaRef) -> Self {
            self.table_schema = Some(TableSchema::from(file_schema));
            self
        }

        /// Set a custom table schema (for files with partition columns).
        fn with_table_schema(mut self, table_schema: TableSchema) -> Self {
            self.table_schema = Some(table_schema);
            self
        }

        /// Set projection by column indices.
        ///
        /// The indices are resolved against the **file schema**, not the full
        /// table schema. Callers that need to project partition columns or
        /// virtual columns must use [`Self::with_projection`] and construct a
        /// [`ProjectionExprs`] against [`TableSchema::table_schema`].
        fn with_projection_indices(mut self, indices: &[usize]) -> Self {
            self.projection_indices = Some(indices.to_vec());
            self
        }

        /// Set an explicit projection.
        ///
        /// Prefer this over [`Self::with_projection_indices`] whenever the
        /// projection must reference partition or virtual columns, since
        /// `with_projection_indices` resolves its indices against the file
        /// schema only.
        fn with_projection(mut self, projection: ProjectionExprs) -> Self {
            self.projection = Some(projection);
            self
        }

        /// Set the predicate.
        fn with_predicate(mut self, predicate: Arc<dyn PhysicalExpr>) -> Self {
            self.predicate = Some(predicate);
            self
        }

        /// Enable pushdown filters.
        fn with_pushdown_filters(mut self, enable: bool) -> Self {
            self.pushdown_filters = enable;
            self
        }

        /// Enable adaptive row filters.
        fn with_adaptive_row_filters(mut self, enable: bool) -> Self {
            self.adaptive_row_filters = enable;
            self
        }

        /// Enable filter reordering.
        fn with_reorder_filters(mut self, enable: bool) -> Self {
            self.reorder_filters = enable;
            self
        }

        /// Enable row group stats pruning.
        fn with_row_group_stats_pruning(mut self, enable: bool) -> Self {
            self.enable_row_group_stats_pruning = enable;
            self
        }

        /// Enable reading Bloom filters to prune row groups.
        fn with_bloom_filter(mut self, enable: bool) -> Self {
            self.enable_bloom_filter = enable;
            self
        }

        /// Enable page index.
        fn with_enable_page_index(mut self, enable: bool) -> Self {
            self.enable_page_index = enable;
            self
        }

        fn with_enable_rle_to_dictionary(mut self, enable: bool) -> Self {
            self.enable_rle_to_dictionary = enable;
            self
        }

        fn with_enable_bloom_filter(mut self, enable: bool) -> Self {
            self.enable_bloom_filter = enable;
            self
        }

        fn with_metrics(mut self, metrics: ExecutionPlanMetricsSet) -> Self {
            self.metrics = metrics;
            self
        }

        fn with_parquet_file_reader_factory(
            mut self,
            factory: Arc<dyn ParquetFileReaderFactory>,
        ) -> Self {
            self.parquet_file_reader_factory = Some(factory);
            self
        }

        /// Set a row limit.
        fn with_limit(mut self, limit: usize) -> Self {
            self.limit = Some(limit);
            self
        }

        /// Set whether the scan's reader ignores how often a row repeats.
        fn with_distinct_values(mut self, enable: bool) -> Self {
            self.distinct_values = enable;
            self
        }

        /// Set reverse row groups flag.
        fn with_reverse_row_groups(mut self, enable: bool) -> Self {
            self.reverse_row_groups = enable;
            self
        }

        /// Set whether the scan must preserve file order.
        fn with_preserve_order(mut self, enable: bool) -> Self {
            self.preserve_order = enable;
            self
        }

        /// Set how row groups are assigned to the byte ranges of a split file.
        fn with_row_group_range_assignment(
            mut self,
            assignment: RowGroupRangeAssignment,
        ) -> Self {
            self.row_group_range_assignment = assignment;
            self
        }

        /// Build the ParquetMorselizer instance, unwrapping validation errors.
        ///
        /// # Panics
        ///
        /// Panics if required fields (store, schema/table_schema) are not set,
        /// or if virtual-column validation fails. Use [`Self::try_build`]
        /// when the test wants to assert on the validation error.
        fn build(self) -> ParquetMorselizer {
            self.try_build().expect("ParquetMorselizerBuilder::build")
        }

        /// Build the ParquetMorselizer instance, returning any morselizer-level
        /// validation error (e.g. unsupported virtual extension type, or a
        /// predicate that references a virtual column with
        /// `pushdown_filters=true`).
        ///
        /// # Panics
        ///
        /// Panics if required fields (store, schema/table_schema) are not set.
        fn try_build(self) -> Result<ParquetMorselizer> {
            let store = self
                .store
                .expect("ParquetMorselizerBuilder: store must be set via with_store()");
            let table_schema = self.table_schema.expect(
                "ParquetMorselizerBuilder: table_schema must be set via with_schema() or with_table_schema()",
            );
            let file_schema = Arc::clone(table_schema.file_schema());

            let projection = if let Some(projection) = self.projection {
                projection
            } else if let Some(indices) = self.projection_indices {
                ProjectionExprs::from_indices(&indices, &file_schema)
            } else {
                // Default: project all columns
                let all_indices: Vec<usize> = (0..file_schema.fields().len()).collect();
                ProjectionExprs::from_indices(&all_indices, &file_schema)
            };

            let virtual_state = build_virtual_columns_state(
                table_schema.virtual_columns(),
                table_schema.file_schema(),
                self.predicate.as_ref(),
                self.pushdown_filters,
            )?;
            let condition_rows = self
                .condition_cache
                .as_ref()
                .filter(|_| self.limit.is_none())
                .map(|_| {
                    ConditionRows::try_new(
                        table_schema.virtual_columns(),
                        table_schema.file_schema(),
                        self.predicate.as_ref(),
                        self.pushdown_filters,
                    )
                })
                .transpose()?;

            Ok(ParquetMorselizer {
                partition_index: self.partition_index,
                output_schema: Arc::new(
                    projection.project_schema(table_schema.table_schema())?,
                ),
                projection,
                batch_size: self.batch_size,
                late_reads: Arc::default(),
                limit: self.limit,
                preserve_order: self.preserve_order,
                predicate: self.predicate,
                table_schema,
                metadata_size_hint: self.metadata_size_hint,
                metrics: self.metrics,
                parquet_file_reader_factory: self
                    .parquet_file_reader_factory
                    .unwrap_or_else(|| {
                        Arc::new(DefaultParquetFileReaderFactory::new(store)) as _
                    }),
                schema_provider: None,
                pushdown_filters: self.pushdown_filters,
                adaptive_row_filters: self
                    .adaptive_row_filters
                    .then(|| Arc::new(AdaptiveRowFilters::default())),
                reorder_filters: self.reorder_filters,
                force_filter_selections: self.force_filter_selections,
                enable_page_index: self.enable_page_index,
                enable_bloom_filter: self.enable_bloom_filter,
                enable_row_group_stats_pruning: self.enable_row_group_stats_pruning,
                coerce_int96: self.coerce_int96,
                // End-to-end coercion behavior (including timezone) is
                // covered by parquet.slt. No opener-level test currently
                // needs a non-default value here.
                coerce_int96_tz: None,
                #[cfg(feature = "parquet_encryption")]
                file_decryption_properties: None,
                expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
                #[cfg(feature = "parquet_encryption")]
                encryption_factory: None,
                max_predicate_cache_size: self.max_predicate_cache_size,
                max_in_list_size: self.max_in_list_size,
                enable_rle_to_dictionary: self.enable_rle_to_dictionary,
                row_group_range_assignment: self.row_group_range_assignment,
                statistics_bounds: self.statistics_bounds,
                distinct_values: self.distinct_values,
                reverse_row_groups: self.reverse_row_groups,
                sort_order_for_reorder: None,
                virtual_state,
                file_plans: Arc::default(),
                predicate_creation_errors: Count::new(),
                pruned_file_metrics: OnceLock::new(),
                files_in_parts: Arc::default(),
                condition_cache: self.condition_cache,
                condition_rows,
                condition_scan: self.condition_scan,
            })
        }
    }

    async fn open_file(
        morselizer: &dyn Morselizer,
        file: PartitionedFile,
    ) -> Result<BoxStream<'static, Result<RecordBatch>>> {
        Ok(match first_morsel(morselizer, file).await? {
            Some(morsel) => morsel.into_stream(),
            None => futures::stream::empty().boxed(),
        })
    }

    /// Test helper that drives a [`ParquetMorselizer`] to completion and returns
    /// the first stream morsel it produces.
    ///
    /// This mirrors how `FileStream` consumes the morsel APIs: it repeatedly
    /// plans CPU work, awaits any discovered I/O futures, and feeds the planner
    /// back into the ready queue until a stream morsel is ready.
    async fn first_morsel(
        morselizer: &dyn Morselizer,
        file: PartitionedFile,
    ) -> Result<Option<Box<dyn Morsel>>> {
        let mut planners = VecDeque::from([morselizer.plan_file(file)?]);
        let mut morsels: VecDeque<Box<dyn Morsel>> = VecDeque::new();

        loop {
            if let Some(morsel) = morsels.pop_front() {
                return Ok(Some(morsel));
            }

            let Some(planner) = planners.pop_front() else {
                return Ok(None);
            };

            if let Some(mut plan) = planner.plan()? {
                morsels.extend(plan.take_morsels());
                planners.extend(plan.take_ready_planners());

                if let Some(pending_planner) = plan.take_pending_planner() {
                    planners.push_front(pending_planner.await?);
                    continue;
                }

                if morsels.is_empty() && planners.is_empty() {
                    return internal_err!("planner returned an empty morsel plan");
                }
            }
        }
    }

    /// Drives a [`ParquetMorselizer`] to completion and returns how many
    /// morsels it produced.
    async fn count_morsels(
        morselizer: &dyn Morselizer,
        file: PartitionedFile,
    ) -> Result<usize> {
        let mut planners = VecDeque::from([morselizer.plan_file(file)?]);
        let mut morsels = 0;
        while let Some(planner) = planners.pop_front() {
            if let Some(mut plan) = planner.plan()? {
                morsels += plan.take_morsels().len();
                planners.extend(plan.take_ready_planners());
                if let Some(pending_planner) = plan.take_pending_planner() {
                    planners.push_front(pending_planner.await?);
                }
            }
        }
        Ok(morsels)
    }

    fn constant_int_stats() -> (Statistics, SchemaRef) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let statistics = Statistics {
            num_rows: Precision::Exact(3),
            total_byte_size: Precision::Absent,
            column_statistics: vec![
                ColumnStatistics {
                    null_count: Precision::Exact(0),
                    max_value: Precision::Exact(ScalarValue::from(5i32)),
                    min_value: Precision::Exact(ScalarValue::from(5i32)),
                    sum_value: Precision::Absent,
                    distinct_count: Precision::Absent,
                    byte_size: Precision::Absent,
                },
                ColumnStatistics::new_unknown(),
            ],
        };
        (statistics, schema)
    }

    #[test]
    fn extract_constant_columns_non_null() {
        let (statistics, schema) = constant_int_stats();
        let constants = constant_columns_from_stats(Some(&statistics), &schema);
        assert_eq!(constants.len(), 1);
        assert_eq!(constants.get("a"), Some(&ScalarValue::from(5i32)));
        assert!(!constants.contains_key("b"));
    }

    #[test]
    fn extract_constant_columns_all_null() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Utf8, true)]));
        let statistics = Statistics {
            num_rows: Precision::Exact(2),
            total_byte_size: Precision::Absent,
            column_statistics: vec![ColumnStatistics {
                null_count: Precision::Exact(2),
                max_value: Precision::Absent,
                min_value: Precision::Absent,
                sum_value: Precision::Absent,
                distinct_count: Precision::Absent,
                byte_size: Precision::Absent,
            }],
        };

        let constants = constant_columns_from_stats(Some(&statistics), &schema);
        assert_eq!(
            constants.get("a"),
            Some(&ScalarValue::Utf8(None)),
            "all-null column should be treated as constant null"
        );
    }

    #[test]
    fn rewrite_projection_to_literals() {
        let (statistics, schema) = constant_int_stats();
        let constants = constant_columns_from_stats(Some(&statistics), &schema);
        let projection = ProjectionExprs::from_indices(&[0, 1], &schema);

        let rewritten = projection
            .try_map_exprs(|expr| replace_columns_with_literals(expr, &constants))
            .unwrap();
        let exprs = rewritten.as_ref();
        assert!(exprs[0].expr.downcast_ref::<Literal>().is_some());
        assert!(exprs[1].expr.downcast_ref::<Column>().is_some());

        // Only column `b` should remain in the projection mask
        assert_eq!(rewritten.column_indices(), vec![1]);
    }

    #[test]
    fn rewrite_physical_expr_literal() {
        let mut constants = ConstantColumns::new();
        constants.insert("a".to_string(), ScalarValue::from(7i32));
        let expr: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));

        let rewritten = replace_columns_with_literals(expr, &constants).unwrap();
        assert!(rewritten.downcast_ref::<Literal>().is_some());
    }

    async fn count_batches_and_rows(
        mut stream: BoxStream<'static, Result<RecordBatch>>,
    ) -> (usize, usize) {
        let mut num_batches = 0;
        let mut num_rows = 0;
        while let Some(Ok(batch)) = stream.next().await {
            num_rows += batch.num_rows();
            num_batches += 1;
        }
        (num_batches, num_rows)
    }

    /// A file of `rows` rows in row groups of 1000, of columns of the types
    /// whose values repeat, and one whose values hardly do.
    fn repeating_rows(rows: i32) -> RecordBatch {
        use arrow::array::{
            Decimal128Array, FixedSizeBinaryArray, Float64Array, Int8Array, Int32Array,
            Int64Array, LargeStringArray, StringArray, StringViewArray,
            TimestampMicrosecondArray, UInt64Array,
        };
        let of = |values: i32| (0..rows).map(move |row| row * 7 % values);
        // The values of a row group are not those of the next.
        let near = move |row: i32| row / 1000 * 10 + row % 13;
        let some = |value: i32| (value % 5 != 0).then_some(value);
        let text = |value: i32| format!("{value} is a value longer than a view holds");
        let columns: Vec<(&str, ArrayRef, bool)> = vec![
            (
                "int",
                Arc::new(Int32Array::from_iter_values((0..rows).map(near))),
                false,
            ),
            (
                "nullable",
                Arc::new(Int64Array::from_iter(
                    of(50).map(|value| some(value).map(i64::from)),
                )),
                true,
            ),
            (
                "tiny",
                Arc::new(Int8Array::from_iter_values(
                    of(100).map(|value| value as i8 - 50),
                )),
                false,
            ),
            (
                "unsigned",
                Arc::new(UInt64Array::from_iter_values(
                    of(20).map(|value| u64::MAX - value as u64),
                )),
                false,
            ),
            (
                "float",
                Arc::new(Float64Array::from_iter_values(of(9).map(
                    |value| match value {
                        0 => f64::NAN,
                        1 => -0.0,
                        2 => 0.0,
                        value => f64::from(value),
                    },
                ))),
                false,
            ),
            (
                "text",
                Arc::new(StringArray::from_iter(
                    of(30).map(|value| some(value).map(text)),
                )),
                true,
            ),
            (
                "view",
                Arc::new(StringViewArray::from_iter(of(30).map(|value| {
                    some(value).map(|value| match value % 2 {
                        0 => value.to_string(),
                        _ => text(value),
                    })
                }))),
                true,
            ),
            (
                "large",
                Arc::new(LargeStringArray::from_iter_values(
                    of(3).map(|value| value.to_string()),
                )),
                false,
            ),
            (
                "decimal",
                Arc::new(
                    Decimal128Array::from_iter_values(of(40).map(i128::from))
                        .with_precision_and_scale(38, 4)
                        .unwrap(),
                ),
                false,
            ),
            (
                "time",
                Arc::new(TimestampMicrosecondArray::from_iter(
                    of(60).map(|value| some(value).map(i64::from)),
                )),
                true,
            ),
            (
                "fixed",
                Arc::new(
                    FixedSizeBinaryArray::try_from_iter(of(25).map(i32::to_le_bytes))
                        .unwrap(),
                ),
                false,
            ),
            (
                "nulls",
                Arc::new(Int32Array::from_iter((0..rows).map(|_| None::<i32>))),
                true,
            ),
        ];
        RecordBatch::try_from_iter_with_nullable(columns).unwrap()
    }

    /// The rows of `stream`, printed and sorted, and how many there are.
    async fn printed_values(
        stream: BoxStream<'static, Result<RecordBatch>>,
    ) -> (Vec<String>, usize) {
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        let mut values = vec![];
        for batch in &batches {
            let options = Default::default();
            let column =
                arrow::util::display::ArrayFormatter::try_new(batch.column(0), &options)
                    .unwrap();
            values.extend((0..batch.num_rows()).map(|row| {
                match batch.column(0).is_null(row) {
                    true => "null".to_string(),
                    false => column.value(row).to_string(),
                }
            }));
        }
        let rows = values.len();
        values.sort_unstable();
        values.dedup();
        (values, rows)
    }

    /// The row groups that the scans with `metrics` read by dictionaries.
    fn read_by_dictionary(metrics: &ExecutionPlanMetricsSet) -> usize {
        metrics
            .clone_inner()
            .sum_by_name("row_groups_read_by_dictionary")
            .map_or(0, |read| read.as_usize())
    }

    /// A file in `store` of `batch` in row groups of 1000 rows.
    async fn repeating_file(
        store: &Arc<dyn ObjectStore>,
        batch: &RecordBatch,
        properties: impl FnOnce(
            parquet::file::properties::WriterPropertiesBuilder,
        ) -> parquet::file::properties::WriterPropertiesBuilder,
    ) -> PartitionedFile {
        let builder = WriterProperties::builder().set_max_row_group_row_count(Some(1000));
        let size = write_parquet_batches(
            Arc::clone(store),
            "f.parquet",
            vec![batch.clone()],
            Some(properties(builder).build()),
        )
        .await;
        PartitionedFile::new("f.parquet", u64::try_from(size).unwrap())
    }

    /// Keeps every batch offered to it, and gives strings by their distinct ones.
    #[derive(Debug, Default)]
    struct KeptBatches {
        batches: std::sync::Mutex<HashMap<BatchKey, ArrayRef>>,
        given: AtomicUsize,
    }

    impl ArrayCache for KeptBatches {
        fn get(&self, key: &BatchKey) -> Option<ArrayRef> {
            let batch = self.batches.lock().unwrap().get(key).cloned()?;
            self.given.fetch_add(1, Ordering::Relaxed);
            let DataType::Utf8View = batch.data_type() else {
                return Some(batch);
            };
            let keyed = DataType::Dictionary(
                Box::new(DataType::UInt8),
                Box::new(DataType::Utf8View),
            );
            Some(arrow::compute::cast(&batch, &keyed).unwrap())
        }

        fn offer(&self, key: &BatchKey, batch: &ArrayRef) {
            let mut batches = self.batches.lock().unwrap();
            batches.insert(*key, Arc::clone(batch));
        }
    }

    #[derive(Debug)]
    struct KeepingReaderFactory {
        inner: DefaultParquetFileReaderFactory,
        kept: Arc<KeptBatches>,
    }

    impl ParquetFileReaderFactory for KeepingReaderFactory {
        fn create_reader(
            &self,
            partition_index: usize,
            partitioned_file: PartitionedFile,
            metadata_size_hint: Option<usize>,
            metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            self.inner.create_reader(
                partition_index,
                partitioned_file,
                metadata_size_hint,
                metrics,
            )
        }

        fn page_cache(&self, _: &PartitionedFile) -> Option<Arc<dyn PageCache>> {
            Some(Arc::new(KeptArrays(Arc::clone(&self.kept))))
        }
    }

    /// A cache of no pages, only batches.
    #[derive(Debug)]
    struct KeptArrays(Arc<KeptBatches>);

    impl PageCache for KeptArrays {
        fn get(&self, _: u64) -> Option<Bytes> {
            None
        }

        fn offer(&self, _: u64, _: &Bytes) {}

        fn arrays(&self) -> Option<Arc<dyn ArrayCache>> {
            Some(Arc::clone(&self.0) as _)
        }
    }

    #[tokio::test]
    async fn test_distinct_values_are_those_of_the_dictionaries() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = repeating_rows(3500);
        let file = repeating_file(&store, &batch, |properties| properties).await;
        for (index, field) in batch.schema().fields().iter().enumerate() {
            let scan = |distinct| {
                ParquetMorselizerBuilder::new()
                    .with_store(Arc::clone(&store))
                    .with_schema(batch.schema())
                    .with_projection_indices(&[index])
                    .with_distinct_values(distinct)
                    .build()
            };
            let every = open_file(&scan(false), file.clone()).await.unwrap();
            let (expected, rows) = printed_values(every).await;
            assert_eq!(rows, 3500);
            let morselizer = scan(true);
            let distinct = open_file(&morselizer, file.clone()).await.unwrap();
            let (values, rows) = printed_values(distinct).await;
            assert_eq!(values, expected, "{field}");
            assert!(rows <= 4 * 101, "{field}: {rows} rows");
            assert_eq!(read_by_dictionary(&morselizer.metrics), 4, "{field}");

            // A cache keeps them decoded for the next scan.
            let kept = Arc::new(KeptBatches::default());
            let factory = Arc::new(KeepingReaderFactory {
                inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
                kept: Arc::clone(&kept),
            });
            for given in [0, 4] {
                let morselizer = ParquetMorselizerBuilder::new()
                    .with_store(Arc::clone(&store))
                    .with_schema(batch.schema())
                    .with_projection_indices(&[index])
                    .with_batch_size(7)
                    .with_distinct_values(true)
                    .with_parquet_file_reader_factory(Arc::clone(&factory) as _)
                    .build();
                let distinct = open_file(&morselizer, file.clone()).await.unwrap();
                let (values, _) = printed_values(distinct).await;
                assert_eq!(values, expected, "{field}");
                assert_eq!(kept.given.load(Ordering::Relaxed), given, "{field}");
                assert_eq!(kept.batches.lock().unwrap().len(), 4, "{field}");
            }
        }
    }

    #[tokio::test]
    async fn test_distinct_values_of_row_groups_without_all_in_their_dictionary() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        // The first two row groups repeat a few values, and the dictionaries of
        // the others outgrow their limit.
        let column = arrow::array::Int32Array::from_iter_values(
            (0..4000).map(|row| if row < 2000 { row % 10 } else { row }),
        );
        let batch = RecordBatch::try_from_iter([("a", Arc::new(column) as _)]).unwrap();
        let limited = |properties: parquet::file::properties::WriterPropertiesBuilder| {
            properties
                .set_dictionary_page_size_limit(400)
                .set_data_page_row_count_limit(100)
                .set_write_batch_size(50)
        };
        let file = repeating_file(&store, &batch, limited).await;
        let scan = || {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(batch.schema())
                .with_distinct_values(true)
        };
        let expected: Vec<_> = {
            let mut values: Vec<_> = (0..10)
                .chain(2000..4000)
                .map(|value| value.to_string())
                .collect();
            values.sort_unstable();
            values
        };
        let morselizer = scan().build();
        let stream = open_file(&morselizer, file.clone()).await.unwrap();
        let (values, rows) = printed_values(stream).await;
        assert_eq!(values, expected);
        assert_eq!(rows, 2020);
        assert_eq!(read_by_dictionary(&morselizer.metrics), 2);

        // Parts of the file, which cut the first and the third row group. The
        // values of a dictionary come once.
        let selection =
            |selectors| RowGroupAccess::Selection(RowSelection::from(selectors));
        let head = |rows| {
            selection(vec![
                RowSelector::select(rows),
                RowSelector::skip(1000 - rows),
            ])
        };
        let tail = |rows| {
            selection(vec![
                RowSelector::skip(rows),
                RowSelector::select(1000 - rows),
            ])
        };
        use RowGroupAccess::{Scan, Skip};
        let parts = [
            vec![head(300), Skip, Skip, Skip],
            vec![tail(300), Skip, Skip, Skip],
            vec![Skip, Scan, head(500), Skip],
            vec![Skip, Skip, tail(500), Scan],
        ];
        let mut values = vec![];
        let mut rows = vec![];
        let morselizer = scan().build();
        for part in parts {
            let part = file.clone().with_extension(ParquetAccessPlan::new(part));
            let stream = open_file(&morselizer, part).await.unwrap();
            let (of_part, read) = printed_values(stream).await;
            values.extend(of_part);
            rows.push(read);
        }
        values.sort_unstable();
        values.dedup();
        assert_eq!(values, expected);
        assert_eq!(rows, [10, 0, 510, 1500]);
        assert_eq!(read_by_dictionary(&morselizer.metrics), 2);
    }

    #[tokio::test]
    async fn test_scans_that_need_every_row_read_no_dictionary() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = repeating_rows(2000);
        let scan = || {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(batch.schema())
                .with_projection_indices(&[0])
                .with_distinct_values(true)
        };
        let rows = async |morselizer: ParquetMorselizer, file: PartitionedFile| {
            let stream = open_file(&morselizer, file).await.unwrap();
            let (_, rows) = printed_values(stream).await;
            assert_eq!(read_by_dictionary(&morselizer.metrics), 0);
            rows
        };
        let file = repeating_file(&store, &batch, |properties| properties).await;
        let above = logical2physical(&col("int").gt_eq(lit(10i32)), &batch.schema());
        let filtered = scan().with_predicate(above).with_pushdown_filters(true);
        assert!(rows(filtered.build(), file.clone()).await > 1000);
        assert_eq!(
            rows(scan().with_limit(1500).build(), file.clone()).await,
            1500
        );
        let ordered = scan().with_preserve_order(true);
        assert_eq!(rows(ordered.build(), file.clone()).await, 2000);
        let two = scan().with_projection_indices(&[0, 2]);
        assert_eq!(rows(two.build(), file.clone()).await, 2000);
        assert_eq!(
            rows(scan().with_distinct_values(false).build(), file.clone()).await,
            2000
        );
        // Rows that the file's selection leaves out may hold the only copies of
        // a value.
        let selection =
            RowSelection::from(vec![RowSelector::skip(5), RowSelector::select(1995)]);
        let selected = file.with_extension(ParquetRowSelection::new(selection));
        assert_eq!(rows(scan().build(), selected).await, 1995);
        // Another writer may keep values in a dictionary that no row has.
        let file = repeating_file(&store, &batch, |properties| {
            properties.set_created_by("parquet-cpp-arrow version 24.0.0".to_string())
        })
        .await;
        assert_eq!(rows(scan().build(), file).await, 2000);
        // Nor does a file without statistics tell whether it has nulls.
        let file = repeating_file(&store, &batch, |properties| {
            properties.set_statistics_enabled(EnabledStatistics::None)
        })
        .await;
        let nullable = scan().with_projection_indices(&[1]);
        assert_eq!(rows(nullable.build(), file).await, 2000);
    }

    /// Helper to collect all int32 values from the first column of batches
    async fn collect_int32_values(
        mut stream: BoxStream<'static, Result<RecordBatch>>,
    ) -> Vec<i32> {
        let mut values = vec![];
        while let Some(Ok(batch)) = stream.next().await {
            let array = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow::array::Int32Array>()
                .unwrap();
            for i in 0..array.len() {
                if !array.is_null(i) {
                    values.push(array.value(i));
                }
            }
        }
        values
    }

    async fn write_parquet(
        store: Arc<dyn ObjectStore>,
        filename: &str,
        batch: RecordBatch,
    ) -> usize {
        write_parquet_batches(store, filename, vec![batch], None).await
    }

    /// Write `batch` and return the statistics a collecting `ListingTable`
    /// would attach for `logical_file_schema`, produced by the same
    /// `statistics_from_parquet_metadata` the read path uses.
    ///
    /// Tests about schema evolution have to go through this rather than
    /// hand-build `Statistics`: the shape that function synthesizes for a
    /// logical column the file does not physically contain is the whole
    /// subject, so a hand-built approximation can silently stop matching it.
    async fn write_parquet_with_collected_statistics(
        store: Arc<dyn ObjectStore>,
        filename: &str,
        batch: RecordBatch,
        logical_file_schema: &SchemaRef,
    ) -> (usize, Statistics) {
        let mut out = BytesMut::new().writer();
        {
            let mut writer =
                ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        let data = out.into_inner().freeze();
        let data_len = data.len();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&data)
            .unwrap();
        let statistics = DFParquetMetadata::statistics_from_parquet_metadata(
            &metadata,
            logical_file_schema,
        )
        .unwrap();
        store.put(&Path::from(filename), data.into()).await.unwrap();
        (data_len, statistics)
    }

    /// Write multiple batches to a parquet file with optional writer properties
    async fn write_parquet_batches(
        store: Arc<dyn ObjectStore>,
        filename: &str,
        batches: Vec<RecordBatch>,
        props: Option<WriterProperties>,
    ) -> usize {
        let mut out = BytesMut::new().writer();
        {
            let schema = batches[0].schema();
            let mut writer = ArrowWriter::try_new(&mut out, schema, props).unwrap();
            for batch in batches {
                writer.write(&batch).unwrap();
            }
            writer.finish().unwrap();
        }
        let data = out.into_inner().freeze();
        let data_len = data.len();
        store.put(&Path::from(filename), data.into()).await.unwrap();
        data_len
    }

    fn counter_metric_value(metrics: &ExecutionPlanMetricsSet, name: &str) -> usize {
        metrics
            .clone_inner()
            .sum_by_name(name)
            .map(|metric| match metric {
                MetricValue::Count { count, .. } => count.value(),
                _ => 0,
            })
            .unwrap_or(0)
    }

    fn make_dynamic_expr(expr: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        Arc::new(DynamicFilterPhysicalExpr::new(
            expr.children().into_iter().map(Arc::clone).collect(),
            expr,
        ))
    }

    /// `bytes_processed` reports how much of a file range a scan has finished
    /// with, so every one of these asserts the same invariant: by the time the
    /// stream is dropped it has advanced by exactly the size of the range,
    /// however the scan got there.
    mod bytes_processed {
        use super::*;

        /// Three batches of three rows, each forced into its own row group.
        async fn write_three_row_groups(store: Arc<dyn ObjectStore>) -> (SchemaRef, u64) {
            let batches = vec![
                record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap(),
                record_batch!(("a", Int32, vec![Some(4), Some(5), Some(6)])).unwrap(),
                record_batch!(("a", Int32, vec![Some(7), Some(8), Some(9)])).unwrap(),
            ];
            let schema = batches[0].schema();
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(3))
                .build();
            let data_len =
                write_parquet_batches(store, "test.parquet", batches, Some(props)).await;
            (schema, u64::try_from(data_len).unwrap())
        }

        fn bytes_processed(metrics: &ExecutionPlanMetricsSet) -> u64 {
            u64::try_from(counter_metric_value(metrics, "bytes_processed")).unwrap()
        }

        #[tokio::test]
        async fn scanning_a_whole_file_credits_all_of_it() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, data_len) = write_three_row_groups(Arc::clone(&store)).await;
            let file = PartitionedFile::new("test.parquet".to_string(), data_len);
            let metrics = ExecutionPlanMetricsSet::new();

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_metrics(metrics.clone())
                .build();

            let (_, rows) =
                count_batches_and_rows(open_file(&morselizer, file).await.unwrap()).await;

            assert_eq!(rows, 9);
            assert_eq!(bytes_processed(&metrics), data_len);
        }

        /// Credit lands a row group at a time while the scan runs, rather than
        /// all at once when the file closes — which is what makes this finer
        /// grained than `files_processed`.
        #[tokio::test]
        async fn credit_advances_while_the_scan_runs() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, data_len) = write_three_row_groups(Arc::clone(&store)).await;
            let file = PartitionedFile::new("test.parquet".to_string(), data_len);
            let metrics = ExecutionPlanMetricsSet::new();

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_metrics(metrics.clone())
                .build();

            let mut stream = open_file(&morselizer, file).await.unwrap();
            assert_eq!(
                bytes_processed(&metrics),
                0,
                "nothing is pruned here, so nothing is credited before decoding",
            );

            let mut seen = 0;
            let mut batches = 0;
            while let Some(batch) = stream.next().await {
                batch.unwrap();
                batches += 1;
                let processed = bytes_processed(&metrics);
                assert!(
                    processed > seen,
                    "batch {batches} must have advanced the credit past {seen}, \
                     got {processed}",
                );
                assert!(
                    processed < data_len,
                    "the whole file must not be credited while row groups remain",
                );
                seen = processed;
            }

            assert_eq!(batches, 3, "one batch per row group");
            drop(stream);
            assert_eq!(bytes_processed(&metrics), data_len);
        }

        /// The point of the metric: bytes pruning saved are credited when the
        /// file is opened, not withheld until something is decoded.
        #[tokio::test]
        async fn row_group_pruning_is_credited_before_any_batch_is_read() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, data_len) = write_three_row_groups(Arc::clone(&store)).await;
            let file = PartitionedFile::new("test.parquet".to_string(), data_len);
            let metrics = ExecutionPlanMetricsSet::new();

            // Only the first row group holds values below 4.
            let predicate = logical2physical(&col("a").lt(lit(4)), &schema);
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .with_metrics(metrics.clone())
                .build();

            let stream = open_file(&morselizer, file).await.unwrap();
            let pruned_at_open = bytes_processed(&metrics);
            assert!(
                pruned_at_open > 0,
                "the two pruned row groups must be credited at open, before any \
                 batch is decoded, since that is the progress `files_processed` misses",
            );

            let (_, rows) = count_batches_and_rows(stream).await;
            assert_eq!(rows, 3);
            assert_eq!(bytes_processed(&metrics), data_len);
        }

        /// A file pruned by a dynamic filter never loads its footer, so its
        /// whole size is credited from the plan-time file size.
        #[tokio::test]
        async fn a_file_pruned_before_open_credits_its_whole_size() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, data_len) = write_three_row_groups(Arc::clone(&store)).await;
            let file = PartitionedFile::new("test.parquet".to_string(), data_len)
                .with_statistics(Arc::new(
                    Statistics::new_unknown(&schema).add_column_statistics(
                        ColumnStatistics::new_unknown()
                            .with_min_value(Precision::Exact(ScalarValue::Int32(Some(1))))
                            .with_max_value(Precision::Exact(ScalarValue::Int32(Some(9))))
                            .with_null_count(Precision::Exact(0)),
                    ),
                ));
            let metrics = ExecutionPlanMetricsSet::new();

            // No row in the file can match, so file-level pruning skips it
            // without reading anything.
            let predicate =
                make_dynamic_expr(logical2physical(&col("a").gt(lit(100)), &schema));
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .with_metrics(metrics.clone())
                .build();

            let (_, rows) =
                count_batches_and_rows(open_file(&morselizer, file).await.unwrap()).await;

            assert_eq!(rows, 0);
            assert_eq!(
                counter_metric_value(&metrics, "bytes_scanned"),
                0,
                "the file must have been pruned without being read",
            );
            assert_eq!(bytes_processed(&metrics), data_len);
        }

        /// A file split into byte ranges for parallelism: each range credits its
        /// own size and no more, so the ranges add up to the file exactly rather
        /// than each claiming all of it. The split falls just after row group 1
        /// starts, where the assignments disagree on which range reads it.
        #[tokio::test]
        async fn each_range_of_a_split_file_credits_only_its_own_bytes() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, data_len) = write_three_row_groups(Arc::clone(&store)).await;
            let file = PartitionedFile::new("test.parquet".to_string(), data_len);
            let metadata = DFParquetMetadata::new(store.as_ref(), &file.object_meta)
                .fetch_metadata()
                .await
                .unwrap();
            let rg1_start = metadata.row_group(1).column(0).byte_range().0;
            let split = i64::try_from(rg1_start).unwrap() + 1;
            let ranges = [(0, split), (split, i64::try_from(data_len).unwrap())];

            for (assignment, expected) in [
                (RowGroupRangeAssignment::StartOffset, [1..=6, 7..=9]),
                (RowGroupRangeAssignment::Midpoint, [1..=3, 4..=9]),
            ] {
                for ((start, end), expected) in ranges.into_iter().zip(expected) {
                    let file = PartitionedFile::new_with_range(
                        "test.parquet".to_string(),
                        data_len,
                        start,
                        end,
                    );
                    let expected_bytes = file.effective_size();
                    let metrics = ExecutionPlanMetricsSet::new();
                    let morselizer = ParquetMorselizerBuilder::new()
                        .with_store(Arc::clone(&store))
                        .with_schema(Arc::clone(&schema))
                        .with_projection_indices(&[0])
                        .with_metrics(metrics.clone())
                        .with_row_group_range_assignment(assignment)
                        .build();

                    let stream = open_file(&morselizer, file).await.unwrap();
                    assert_eq!(
                        bytes_processed(&metrics),
                        0,
                        "{assignment} range [{start}, {end}) must credit nothing at \
                         open: it reads every row group it owns",
                    );
                    assert_eq!(
                        collect_int32_values(stream).await,
                        expected.collect::<Vec<_>>(),
                        "{assignment} range [{start}, {end})",
                    );
                    assert_eq!(
                        bytes_processed(&metrics),
                        expected_bytes,
                        "{assignment} range [{start}, {end}) must credit exactly its own length",
                    );
                }
            }
        }

        /// A file that cannot be opened at all is still a file the scan is done
        /// with. `files_processed` counts one under `OnError::Skip`, so its
        /// byte-granular counterpart has to agree — otherwise a scan that
        /// skipped a corrupt file could never reach 100%.
        #[tokio::test]
        async fn a_file_that_fails_to_open_still_credits_its_range() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, _) = write_three_row_groups(Arc::clone(&store)).await;

            // Not a parquet file at all, so reading the footer fails long
            // before a stream — and so before a `ByteProgress` would exist if
            // one were only built alongside the decoder.
            let garbage = vec![b'x'; 512];
            let data_len = u64::try_from(garbage.len()).unwrap();
            store
                .put(&Path::from("corrupt.parquet"), garbage.into())
                .await
                .unwrap();

            let file = PartitionedFile::new("corrupt.parquet".to_string(), data_len);
            let metrics = ExecutionPlanMetricsSet::new();

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(schema)
                .with_projection_indices(&[0])
                .with_metrics(metrics.clone())
                .build();

            let opened = open_file(&morselizer, file).await;
            assert!(opened.is_err(), "a non-parquet file must fail to open");
            assert_eq!(bytes_processed(&metrics), data_len);
        }

        /// A scan that stops early still ends up crediting the whole range, so a
        /// consumer dividing by the plan's byte total is not left permanently
        /// short of 100%.
        #[tokio::test]
        async fn a_limit_that_ends_the_scan_early_still_credits_the_range() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (schema, data_len) = write_three_row_groups(Arc::clone(&store)).await;
            let file = PartitionedFile::new("test.parquet".to_string(), data_len);
            let metrics = ExecutionPlanMetricsSet::new();

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_limit(2)
                .with_metrics(metrics.clone())
                .build();

            let (_, rows) =
                count_batches_and_rows(open_file(&morselizer, file).await.unwrap()).await;

            assert_eq!(rows, 2);
            assert_eq!(bytes_processed(&metrics), data_len);
        }
    }

    /// Number of rows a scan with adaptive row filters outputs of `batch`, written
    /// to a file.
    async fn count_adaptive_scan_rows(
        batch: &RecordBatch,
        predicate: &Arc<dyn PhysicalExpr>,
        projection: &[usize],
        limit: Option<usize>,
    ) -> usize {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let data_size =
            write_parquet(Arc::clone(&store), "test.parquet", batch.clone()).await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        let mut builder = ParquetMorselizerBuilder::new()
            .with_store(store)
            .with_schema(batch.schema())
            .with_projection_indices(projection)
            .with_predicate(Arc::clone(predicate))
            .with_adaptive_row_filters(true);
        if let Some(limit) = limit {
            builder = builder.with_limit(limit);
        }
        let stream = open_file(&builder.build(), file).await.unwrap();
        count_batches_and_rows(stream).await.1
    }

    #[tokio::test]
    async fn test_adaptive_row_filters_skip_conjuncts_proven_by_statistics() {
        let values: Vec<Option<i32>> = (0..1000).map(|i| (i != 5).then_some(i)).collect();
        let batch = record_batch!(
            ("a", Int32, values),
            ("b", Int32, (0..1000).map(Some).collect::<Vec<_>>())
        )
        .unwrap();
        let schema = batch.schema();
        // `a >= 0` holds for every non-NULL value, but the NULL row fails it.
        let predicate = logical2physical(&col("a").gt_eq(lit(0)), &schema);
        let num_rows = count_adaptive_scan_rows(&batch, &predicate, &[0, 1], None).await;
        assert_eq!(num_rows, 999);
        // `b >= 0` holds for every row: the statistics prove it.
        let predicate = logical2physical(&col("b").gt_eq(lit(0)), &schema);
        let num_rows = count_adaptive_scan_rows(&batch, &predicate, &[0, 1], None).await;
        assert_eq!(num_rows, 1000);
        let predicate = logical2physical(&col("b").lt(lit(10)), &schema);
        let num_rows = count_adaptive_scan_rows(&batch, &predicate, &[0, 1], None).await;
        assert_eq!(num_rows, 10);
    }

    #[tokio::test]
    async fn test_nans_in_a_file_lose_their_sign() {
        // Another engine may have written NaNs with the sign bit set, which the reader
        // returns as they are and which would order before every number.
        let nan = f64::from_bits(f64::NAN.to_bits() | (1 << 63));
        let values = Arc::new(Float64Array::from(
            (0..1000)
                .map(|i| if i % 100 == 7 { nan } else { f64::from(i % 5) })
                .collect::<Vec<_>>(),
        )) as ArrayRef;
        let field = Arc::new(Field::new("v", DataType::Float64, true));
        let nested =
            Arc::new(StructArray::from(vec![(field, Arc::clone(&values))])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("x", values), ("s", nested)]).unwrap();
        let schema = batch.schema();
        let predicate = logical2physical(&col("x").gt(lit(4.0)), &schema);
        for dictionary in [true, false] {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let props = WriterProperties::builder()
                .set_dictionary_enabled(dictionary)
                .build();
            let size = write_parquet_batches(
                Arc::clone(&store),
                "nan.parquet",
                vec![batch.clone()],
                Some(props),
            )
            .await;
            let file = PartitionedFile::new("nan.parquet", u64::try_from(size).unwrap());
            // Without a filter, with one in the decoder and with one that may move.
            for (pushdown, adaptive) in [(false, false), (true, false), (false, true)] {
                let mut builder = ParquetMorselizerBuilder::new()
                    .with_store(Arc::clone(&store))
                    .with_schema(Arc::clone(&schema))
                    .with_projection_indices(&[0, 1]);
                if pushdown || adaptive {
                    builder = builder
                        .with_predicate(Arc::clone(&predicate))
                        .with_pushdown_filters(pushdown)
                        .with_adaptive_row_filters(adaptive);
                }
                let mut nans = 0;
                for batch in collect_batches(&builder.build(), file.clone()).await {
                    let nested = batch.column(1).as_struct().column(0);
                    for column in [batch.column(0), nested] {
                        for v in column.as_primitive::<Float64Type>().values() {
                            if v.is_nan() {
                                assert_eq!(v.to_bits(), f64::NAN.to_bits());
                                nans += 1;
                            } else {
                                assert!(!pushdown && !adaptive);
                            }
                        }
                    }
                }
                assert_eq!(nans, 20, "{dictionary} {pushdown} {adaptive}");
            }
        }
    }

    #[tokio::test]
    async fn test_adaptive_row_filters_check_floating_point_conjuncts_on_nan() {
        // Rows 7, 107, ..., 907 are NaN, which Parquet's bounds leave out; the others
        // hold their row numbers, 0 to 999.
        let nan = |i: i32| i % 100 == 7;
        let batch = record_batch!(
            (
                "d",
                Float64,
                (0..1000)
                    .map(|i| Some(if nan(i) { f64::NAN } else { f64::from(i) }))
                    .collect::<Vec<_>>()
            ),
            (
                "f",
                Float32,
                (0..1000)
                    .map(|i| Some(if nan(i) { f32::NAN } else { i as f32 }))
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let schema = batch.schema();
        // Every bound is below 1000, but NaN, the greatest value, is not: the
        // statistics prove nothing, and the scan keeps the rows that are not NaN.
        let predicate = logical2physical(&col("d").lt(lit(1000.0)), &schema);
        let num_rows = count_adaptive_scan_rows(&batch, &predicate, &[0, 1], None).await;
        assert_eq!(num_rows, 990);
        let predicate = logical2physical(&col("f").lt(lit(1000.0f32)), &schema);
        let num_rows = count_adaptive_scan_rows(&batch, &predicate, &[0, 1], None).await;
        assert_eq!(num_rows, 990);
    }

    /// The rows a scan of `file` keeps of `predicate` with the condition cache
    /// `cache`, and those the cache left out.
    async fn scan_with_condition_cache(
        store: &Arc<dyn ObjectStore>,
        file: &PartitionedFile,
        schema: &SchemaRef,
        predicate: &Arc<dyn PhysicalExpr>,
        cache: &Arc<ConditionCache>,
        limit: Option<usize>,
        scan: Option<u64>,
    ) -> (usize, usize) {
        let metrics = ExecutionPlanMetricsSet::new();
        let mut builder = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(store))
            .with_schema(Arc::clone(schema))
            .with_projection_indices(&[0, 1])
            .with_predicate(Arc::clone(predicate))
            .with_adaptive_row_filters(true)
            .with_metrics(metrics.clone())
            .with_condition_cache(Arc::clone(cache));
        if let Some(limit) = limit {
            builder = builder.with_limit(limit);
        }
        if let Some(scan) = scan {
            builder = builder.with_condition_scan(scan);
        }
        let stream = open_file(&builder.build(), file.clone()).await.unwrap();
        let rows = count_batches_and_rows(stream).await.1;
        (
            rows,
            counter_metric_value(&metrics, "condition_cache_rows_skipped"),
        )
    }

    /// A file of ten granules of rows `0..` in `a` and `b`.
    async fn ten_granules() -> (Arc<dyn ObjectStore>, PartitionedFile, SchemaRef) {
        let rows = 10 * GRANULE_ROWS as i32;
        let batch = record_batch!(
            ("a", Int32, (0..rows).map(Some).collect::<Vec<_>>()),
            ("b", Int32, (0..rows).map(Some).collect::<Vec<_>>())
        )
        .unwrap();
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let size =
            write_parquet(Arc::clone(&store), "granules.parquet", batch.clone()).await;
        let file = PartitionedFile::new("granules.parquet", u64::try_from(size).unwrap());
        (store, file, batch.schema())
    }

    #[tokio::test]
    async fn test_condition_cache_skips_granules_without_matches() {
        let (store, file, schema) = ten_granules().await;
        let granule = GRANULE_ROWS as i32;
        // Five rows of the third granule.
        let few = logical2physical(
            &col("a")
                .gt_eq(lit(2 * granule))
                .and(col("a").lt(lit(2 * granule + 5))),
            &schema,
        );
        let cache = Arc::new(ConditionCache::new(1 << 20));
        // The first scan reads every row and records all parts but that of the five.
        assert_eq!(
            scan_with_condition_cache(&store, &file, &schema, &few, &cache, None, None)
                .await,
            (5, 0)
        );
        assert_eq!(
            scan_with_condition_cache(&store, &file, &schema, &few, &cache, None, None)
                .await,
            (5, 10 * GRANULE_ROWS - PART_ROWS)
        );
        // Another filter has an entry of its own.
        let other = logical2physical(&col("b").lt(lit(granule + 1)), &schema);
        assert_eq!(
            scan_with_condition_cache(&store, &file, &schema, &other, &cache, None, None)
                .await,
            (GRANULE_ROWS + 1, 0)
        );
    }

    #[tokio::test]
    async fn test_condition_cache_records_the_static_filter_alone() {
        let (store, file, schema) = ten_granules().await;
        // A dynamic filter that rejects every row, which statistics cannot
        // tell, beside a static one that keeps them all: only the static one
        // is recorded.
        let dynamic =
            make_dynamic_expr(logical2physical(&(col("a") % lit(2)).eq(lit(5)), &schema));
        let all = logical2physical(&col("b").gt_eq(lit(0)), &schema);
        let predicate = conjunction([Arc::clone(&all), dynamic]);
        let cache = Arc::new(ConditionCache::new(1 << 20));
        assert_eq!(
            scan_with_condition_cache(
                &store, &file, &schema, &predicate, &cache, None, None
            )
            .await,
            (0, 0)
        );
        assert_eq!(
            scan_with_condition_cache(&store, &file, &schema, &all, &cache, None, None)
                .await,
            (10 * GRANULE_ROWS, 0)
        );
    }

    /// A row group whose statistics prove the static filter runs without its
    /// row filter; a file recording that filter while decoding still notes
    /// the row group's rows.
    #[tokio::test]
    async fn test_condition_cache_records_fully_matched_row_groups() {
        let granule = GRANULE_ROWS as i32;
        // Wide values in `c`, which the scan outputs, make decoding `a` first
        // promise to pay: the static filter is evaluated while decoding.
        let batch = RecordBatch::try_from_iter([
            (
                "a",
                Arc::new(arrow::array::Int32Array::from_iter_values(0..6 * granule))
                    as ArrayRef,
            ),
            (
                "b",
                Arc::new(arrow::array::Int32Array::from_iter_values(0..6 * granule)) as _,
            ),
            (
                "c",
                Arc::new(arrow::array::StringArray::from_iter_values(
                    (0..6 * granule).map(|row| format!("{row:064}")),
                )) as _,
            ),
        ])
        .unwrap();
        let schema = batch.schema();
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2 * GRANULE_ROWS))
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "groups.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new("groups.parquet", u64::try_from(size).unwrap());
        // Proven of the first row group, of some rows of the second.
        let fixed = logical2physical(&col("a").lt(lit(3 * granule)), &schema);
        let dynamic =
            make_dynamic_expr(logical2physical(&col("b").gt_eq(lit(0)), &schema));
        let cache = Arc::new(ConditionCache::new(1 << 20));
        let scan = async |predicate: Arc<dyn PhysicalExpr>| {
            let metrics = ExecutionPlanMetricsSet::new();
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0, 1, 2])
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .with_adaptive_row_filters(true)
                .with_metrics(metrics.clone())
                .with_condition_cache(Arc::clone(&cache))
                .build();
            let stream = open_file(&morselizer, file.clone()).await.unwrap();
            let rows = count_batches_and_rows(stream).await.1;
            (
                rows,
                counter_metric_value(&metrics, "condition_cache_rows_skipped"),
            )
        };
        assert_eq!(
            scan(conjunction([Arc::clone(&fixed), dynamic])).await,
            (3 * GRANULE_ROWS, 0)
        );
        // Only the granule of the second row group past the filter's rows is
        // skipped.
        assert_eq!(scan(fixed).await, (3 * GRANULE_ROWS, GRANULE_ROWS));
    }

    /// A TopK filter of `salt` over `a`, which keeps the rows `current` keeps.
    fn top_k_filter(
        schema: &SchemaRef,
        current: Arc<dyn PhysicalExpr>,
        salt: u64,
    ) -> Arc<dyn PhysicalExpr> {
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![logical2physical(&col("a"), schema)],
            current,
        ));
        filter.set_condition_salt(salt);
        filter
    }

    /// Identify the test sort by its key and fetch, as SortExec does.
    fn top_k_id(fetch: Option<usize>) -> u64 {
        use std::hash::{DefaultHasher, Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        (col("a"), fetch).hash(&mut hasher);
        hasher.finish()
    }

    #[tokio::test]
    async fn top_k_can_tighten_before_a_filtered_file_fills_a_batch() {
        let (store, file, schema) = ten_granules().await;
        let cache = Arc::new(ConditionCache::new(1 << 20));
        // One row survives in every granule. Waiting for a full output batch
        // would read the whole file before the TopK could set its first bound.
        let fixed =
            logical2physical(&(col("b") % lit(GRANULE_ROWS as i32)).eq(lit(0)), &schema);
        let start = || logical2physical(&lit(true), &schema);
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![logical2physical(&col("a"), &schema)],
            start(),
        ));
        let id = top_k_id(Some(1));
        filter.set_condition_salt_with_fetch(id, Some(1));
        let builder = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_projection_indices(&[0, 1])
            .with_predicate(conjunction([Arc::clone(&fixed), filter.clone()]))
            .with_adaptive_row_filters(true)
            .with_condition_cache(Arc::clone(&cache))
            .with_condition_scan(1);
        let mut stream = open_file(&builder.build(), file.clone()).await.unwrap();
        let first = stream.try_next().await.unwrap().unwrap();
        assert_eq!(first.num_rows(), 1);
        assert_eq!(first.column(0).as_primitive::<Int32Type>().value(0), 0);
        // ORDER BY a LIMIT 1 has seen a=0. No later row improves on it.
        filter
            .update(logical2physical(&col("a").lt(lit(0)), &schema))
            .unwrap();
        stream.try_collect::<Vec<_>>().await.unwrap();

        // A fresh execution must still see the winner. The cache should
        // now skip every other part even before it learns a new bound.
        let predicate = conjunction([fixed, top_k_filter(&schema, start(), id)]);
        assert_eq!(
            scan_with_condition_cache(
                &store,
                &file,
                &schema,
                &predicate,
                &cache,
                None,
                Some(1),
            )
            .await,
            (1, 10 * GRANULE_ROWS - PART_ROWS)
        );
    }

    #[tokio::test]
    async fn recording_top_k_batches_up_to_fetch_without_limiting_the_scan() {
        let (store, file, schema) = ten_granules().await;
        // One row out of each decoder batch. With no bound installed, all
        // must reach the sort, even once the first fetch rows have arrived.
        let batch_size = 1024;
        let rows = 10 * GRANULE_ROWS / batch_size;
        let one = &[0][..];
        let both = &[0, 1][..];
        for (projection, column, fetch, page_index, pending, first, delay) in [
            (one, "a", Some(4), true, true, 4, batch_size),
            // Preserve lookahead when a second column is projected or
            // read only for the predicate. Still emit small batches.
            (both, "a", Some(4), true, true, 4, 0),
            (one, "b", Some(4), true, true, 4, 0),
            (one, "a", Some(4), false, true, 4, 0),
            (one, "a", Some(4), true, false, 4, 0),
            (one, "a", Some(batch_size), true, true, rows, 0),
            (one, "a", Some(batch_size * 2), true, true, rows, 0),
            (one, "a", Some(0), true, true, rows, 0),
            (one, "a", None, true, true, rows, 0),
        ] {
            let fixed = logical2physical(
                &(col(column) % lit(batch_size as i32)).eq(lit(0)),
                &schema,
            );
            let filter = Arc::new(DynamicFilterPhysicalExpr::new(
                vec![logical2physical(&col("a"), &schema)],
                logical2physical(&lit(true), &schema),
            ));
            if !pending {
                filter
                    .update(logical2physical(&col("a").gt(lit(-1)), &schema))
                    .unwrap();
            }
            filter.set_condition_salt_with_fetch(top_k_id(fetch), fetch);
            let mut builder = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(projection)
                .with_predicate(conjunction([fixed, filter]))
                .with_adaptive_row_filters(true)
                .with_condition_cache(Arc::new(ConditionCache::new(1 << 20)))
                .with_enable_page_index(page_index)
                .with_condition_scan(1);
            builder.batch_size = batch_size;
            let opener = builder.build();
            // Once recorded, the same scan coalesces as usual.
            for (expected, delay) in [(first, delay), (rows, 0)] {
                let morsel = first_morsel(&opener, file.clone()).await.unwrap().unwrap();
                assert_eq!(morsel.rows_before_lookahead(), delay);
                let batches: Vec<_> = morsel.into_stream().try_collect().await.unwrap();
                assert_eq!(batches[0].num_rows(), expected);
                assert_eq!(
                    batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                    rows
                );
            }
        }
    }

    #[tokio::test]
    async fn test_condition_cache_skips_granules_no_top_k_kept() {
        let (store, file, schema) = ten_granules().await;
        let fixed = logical2physical(&col("b").gt_eq(lit(0)), &schema);
        // The bounds a TopK ended with: rows of the first and ninth granules,
        // in a way statistics cannot tell.
        let bounds = logical2physical(
            &(col("a") % lit(8 * GRANULE_ROWS as i32)).lt(lit(5)),
            &schema,
        );
        let predicate = |current, salt| {
            conjunction([Arc::clone(&fixed), top_k_filter(&schema, current, salt)])
        };
        let cache = Arc::new(ConditionCache::new(1 << 20));
        let scan = Some(1);
        assert_eq!(
            scan_with_condition_cache(
                &store,
                &file,
                &schema,
                &predicate(Arc::clone(&bounds), 7),
                &cache,
                None,
                scan,
            )
            .await,
            (10, 0)
        );
        // The same TopK, from the start: no bounds yet.
        let start = || logical2physical(&lit(true), &schema);
        assert_eq!(
            scan_with_condition_cache(
                &store,
                &file,
                &schema,
                &predicate(start(), 7),
                &cache,
                None,
                scan,
            )
            .await,
            (2 * PART_ROWS, 10 * GRANULE_ROWS - 2 * PART_ROWS)
        );
        // Another TopK, other files, and the static filter alone have nothing
        // recorded.
        for (predicate, scan) in [
            (predicate(start(), 8), scan),
            (predicate(start(), 7), Some(2)),
            (Arc::clone(&fixed), scan),
        ] {
            assert_eq!(
                scan_with_condition_cache(
                    &store, &file, &schema, &predicate, &cache, None, scan,
                )
                .await
                .1,
                0
            );
        }
    }

    #[tokio::test]
    async fn test_condition_cache_not_recorded_under_a_limit() {
        let (store, file, schema) = ten_granules().await;
        let first = logical2physical(&col("a").lt(lit(5)), &schema);
        let cache = Arc::new(ConditionCache::new(1 << 20));
        // A limit stops the scan before it has read every granule.
        assert_eq!(
            scan_with_condition_cache(
                &store,
                &file,
                &schema,
                &first,
                &cache,
                Some(3),
                None
            )
            .await,
            (3, 0)
        );
        assert!(cache.is_empty());
        assert_eq!(
            scan_with_condition_cache(&store, &file, &schema, &first, &cache, None, None)
                .await,
            (5, 0)
        );
        assert_eq!(
            scan_with_condition_cache(
                &store,
                &file,
                &schema,
                &first,
                &cache,
                Some(3),
                None
            )
            .await,
            (3, 10 * GRANULE_ROWS - PART_ROWS)
        );
    }

    #[tokio::test]
    async fn test_adaptive_row_filters_apply_static_filters() {
        let rows = 100_000;
        let batch = record_batch!(
            ("a", Int32, (0..rows).map(Some).collect::<Vec<_>>()),
            ("b", Int32, (0..rows).map(Some).collect::<Vec<_>>())
        )
        .unwrap();
        let schema = batch.schema();
        let first = logical2physical(&col("a").lt(lit(10)), &schema);
        let scattered = logical2physical(&(col("a") % lit(4)).eq(lit(0)), &schema);
        // While decoding, where the scan outputs a column the filter does not read.
        let num_rows = count_adaptive_scan_rows(&batch, &first, &[0, 1], None).await;
        assert_eq!(num_rows, 10);
        let num_rows = count_adaptive_scan_rows(&batch, &scattered, &[0, 1], None).await;
        assert_eq!(num_rows, 25_000);
        // After decoding, where it does not.
        let num_rows = count_adaptive_scan_rows(&batch, &first, &[0], None).await;
        assert_eq!(num_rows, 10);
        let num_rows = count_adaptive_scan_rows(&batch, &scattered, &[0], None).await;
        assert_eq!(num_rows, 25_000);
        // A limit counts only the rows every filter kept.
        let num_rows = count_adaptive_scan_rows(&batch, &scattered, &[0], Some(10)).await;
        assert_eq!(num_rows, 10);
    }

    #[tokio::test]
    async fn test_filter_drops_rows_before_projection_expressions() {
        let batch = record_batch!(
            ("a", Int32, (0..1000).map(Some).collect::<Vec<_>>()),
            ("b", Int32, (0..1000).map(Some).collect::<Vec<_>>())
        )
        .unwrap();
        // The cast of `a` to the table's type fails for the rows the filter on
        // `b` rejects. (A filter on `a` itself would cast every row: the
        // narrowing cast is not unwrapped from the comparison.)
        let table_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int8, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let predicate = logical2physical(&col("b").lt(lit(100i32)), &table_schema);
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let data_size = write_parquet(Arc::clone(&store), "test.parquet", batch).await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(store)
            .with_schema(table_schema)
            .with_projection_indices(&[0])
            .with_predicate(predicate)
            .with_adaptive_row_filters(true)
            .build();
        let mut stream = open_file(&morselizer, file).await.unwrap();
        let mut num_rows = 0;
        while let Some(batch) = stream.next().await {
            num_rows += batch.unwrap().num_rows();
        }
        assert_eq!(num_rows, 100);
    }

    /// A parquet file of a `UTF8` column `s`, whose second value is not valid
    /// UTF-8, and a column `n` numbering the rows.
    async fn write_invalid_utf8(store: &Arc<dyn ObjectStore>) -> PartitionedFile {
        use parquet::data_type::{ByteArray, ByteArrayType, Int32Type};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let schema = Arc::new(
            parse_message_type(
                "message t { required binary s (UTF8); required int32 n; }",
            )
            .unwrap(),
        );
        let mut out = vec![];
        let mut writer =
            SerializedFileWriter::new(&mut out, schema, Default::default()).unwrap();
        let mut row_group = writer.next_row_group().unwrap();
        let strings = [b"a google b".to_vec(), vec![0xff, 0xfe], b"zzz".to_vec()]
            .map(ByteArray::from);
        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ByteArrayType>()
            .write_batch(&strings, None, None)
            .unwrap();
        column.close().unwrap();
        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<Int32Type>()
            .write_batch(&[0, 1, 2], None, None)
            .unwrap();
        column.close().unwrap();
        row_group.close().unwrap();
        writer.close().unwrap();
        let size = out.len();
        store
            .put(&Path::from("invalid.parquet"), out.into())
            .await
            .unwrap();
        PartitionedFile::new("invalid.parquet".to_string(), u64::try_from(size).unwrap())
    }

    /// The batches of a scan of [`write_invalid_utf8`]'s file with
    /// `predicate`, evaluated by adaptive row filters or pushed down.
    async fn scan_invalid_utf8(
        predicate: Expr,
        projection: &[usize],
        adaptive: bool,
    ) -> Result<Vec<RecordBatch>> {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file = write_invalid_utf8(&store).await;
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8View, false),
            Field::new("n", DataType::Int32, false),
        ]));
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(store)
            .with_schema(Arc::clone(&schema))
            .with_projection_indices(projection)
            .with_predicate(logical2physical(&predicate, &schema))
            .with_adaptive_row_filters(adaptive)
            .with_pushdown_filters(!adaptive)
            .build();
        let mut stream = open_file(&morselizer, file).await?;
        let mut batches = vec![];
        while let Some(batch) = stream.next().await {
            batches.push(batch?);
        }
        Ok(batches)
    }

    fn text(value: &str) -> Expr {
        lit(ScalarValue::Utf8View(Some(value.to_string())))
    }

    fn rows(batches: &[RecordBatch]) -> Vec<String> {
        batches
            .iter()
            .flat_map(|batch| {
                let formatted = arrow::util::pretty::pretty_format_batches(
                    std::slice::from_ref(batch),
                )
                .unwrap()
                .to_string();
                formatted
                    .lines()
                    .skip(3)
                    .filter(|line| line.starts_with('|'))
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[tokio::test]
    async fn test_strings_compared_as_bytes_are_checked_only_where_kept() {
        for adaptive in [true, false] {
            // A column only the filter reads is never checked.
            let batches =
                scan_invalid_utf8(col("s").like(text("%google%")), &[1], adaptive)
                    .await
                    .unwrap();
            assert_eq!(rows(&batches), ["| 0 |"]);
            let batches = scan_invalid_utf8(col("s").not_eq(text("zzz")), &[1], adaptive)
                .await
                .unwrap();
            assert_eq!(rows(&batches), ["| 0 |", "| 1 |"]);
            // A kept value the scan returns is checked; a rejected one is not.
            let batches =
                scan_invalid_utf8(col("s").like(text("%google%")), &[0, 1], adaptive)
                    .await
                    .unwrap();
            assert_eq!(rows(&batches), ["| a google b | 0 |"]);
            let kept_invalid =
                scan_invalid_utf8(col("s").not_eq(text("zzz")), &[0, 1], adaptive).await;
            assert!(kept_invalid.is_err(), "adaptive: {adaptive}");
        }
    }

    #[tokio::test]
    async fn test_strings_matched_by_characters_are_checked() {
        // `_` matches a character, not a byte: the column is read as strings.
        let result = scan_invalid_utf8(col("s").like(text("%goo_le%")), &[1], true).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_filtered_decimals_return_the_table_type() {
        use arrow::array::{AsArray, Decimal128Array, Int32Array};
        use arrow::datatypes::Decimal128Type;

        let values =
            Decimal128Array::from_iter((0..1000i128).map(|i| (i != 3).then_some(i)))
                .with_precision_and_scale(15, 2)
                .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Decimal128(15, 2), true),
            Field::new("a", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(values),
                Arc::new(Int32Array::from_iter_values(0..1000)),
            ],
        )
        .unwrap();
        let predicate = logical2physical(
            &col("d").lt(lit(ScalarValue::Decimal128(Some(6), 15, 2))),
            &schema,
        );
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let data_size = write_parquet(Arc::clone(&store), "test.parquet", batch).await;
        // The filter while decoding, then on the decoded batches.
        for projection in [vec![0, 1], vec![0]] {
            let file = PartitionedFile::new(
                "test.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&projection)
                .with_predicate(Arc::clone(&predicate))
                .with_adaptive_row_filters(true)
                .build();
            let mut stream = open_file(&morselizer, file).await.unwrap();
            let mut kept = vec![];
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                let decimals = batch.column(0);
                assert_eq!(decimals.data_type(), &DataType::Decimal128(15, 2));
                kept.extend(decimals.as_primitive::<Decimal128Type>().iter().flatten());
            }
            assert_eq!(kept, vec![0, 1, 2, 4, 5]);
        }
    }

    #[tokio::test]
    async fn test_adaptive_row_filters_dynamic_filters() {
        let batch = record_batch!(
            ("a", Int32, (1..=8).map(Some).collect::<Vec<_>>()),
            ("b", Int32, (1..=8).map(Some).collect::<Vec<_>>())
        )
        .unwrap();
        let schema = batch.schema();
        let static_part = logical2physical(&col("b").gt(lit(0)), &schema);
        let dynamic = make_dynamic_expr(logical2physical(&col("a").eq(lit(1)), &schema));
        let predicate = conjunction([static_part, dynamic]);
        // The scan applies the dynamic filter, though `pushdown_filters` is off.
        let num_rows = count_adaptive_scan_rows(&batch, &predicate, &[0, 1], None).await;
        assert_eq!(num_rows, 1);
        // A dynamic filter that is still `true` checks nothing.
        let pending =
            make_dynamic_expr(Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))));
        let num_rows = count_adaptive_scan_rows(&batch, &pending, &[0, 1], None).await;
        assert_eq!(num_rows, 8);
    }

    /// Counts the rows a filter checks, wherever the scan evaluates it.
    #[derive(Debug)]
    struct CountingExpr {
        inner: Arc<dyn PhysicalExpr>,
        rows: Arc<AtomicUsize>,
    }

    impl PartialEq for CountingExpr {
        fn eq(&self, other: &Self) -> bool {
            self.inner.eq(&other.inner) && Arc::ptr_eq(&self.rows, &other.rows)
        }
    }

    impl Eq for CountingExpr {}

    impl std::hash::Hash for CountingExpr {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            self.inner.hash(state);
        }
    }

    impl fmt::Display for CountingExpr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{}", self.inner)
        }
    }

    impl PhysicalExpr for CountingExpr {
        fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
            self.inner.data_type(input_schema)
        }

        fn nullable(&self, input_schema: &Schema) -> Result<bool> {
            self.inner.nullable(input_schema)
        }

        fn evaluate(
            &self,
            batch: &RecordBatch,
        ) -> Result<datafusion_expr::ColumnarValue> {
            self.rows.fetch_add(batch.num_rows(), Ordering::Relaxed);
            self.inner.evaluate(batch)
        }

        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![&self.inner]
        }

        fn with_new_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn PhysicalExpr>>,
        ) -> Result<Arc<dyn PhysicalExpr>> {
            Ok(Arc::new(Self {
                inner: children.remove(0),
                rows: Arc::clone(&self.rows),
            }))
        }

        fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.inner.fmt_sql(f)
        }
    }

    /// The rows a scan outputs of `file`.
    async fn scanned_rows(
        morselizer: &ParquetMorselizer,
        file: &PartitionedFile,
    ) -> usize {
        let stream = open_file(morselizer, file.clone()).await.unwrap();
        count_batches_and_rows(stream).await.1
    }

    /// A join's dynamic filter, an IN list of 50 keys, checks each row of a
    /// scan once, wherever the scan evaluates it: after decoding in a file
    /// opened while the filter is sampled, while decoding in a file opened
    /// after, and while decoding when the scan pushes its whole predicate down.
    /// A scan that leaves the filter to the operators after it checks no row.
    #[tokio::test]
    async fn dynamic_filter_checks_each_row_once() {
        // More rows than a filter's sample.
        let rows = 100_000;
        let batch = record_batch!(
            ("a", Int32, (0..rows).map(Some).collect::<Vec<_>>()),
            ("b", Int32, (0..rows).map(Some).collect::<Vec<_>>())
        )
        .unwrap();
        let schema = batch.schema();
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let mut files = vec![];
        for name in ["first.parquet", "second.parquet"] {
            let size = write_parquet(Arc::clone(&store), name, batch.clone()).await;
            files.push(PartitionedFile::new(name.to_string(), size as u64));
        }
        let keys: Vec<Expr> = (0..rows).step_by(2_000).map(lit).collect();
        let checked = Arc::new(AtomicUsize::new(0));
        let counted: Arc<dyn PhysicalExpr> = Arc::new(CountingExpr {
            inner: logical2physical(&col("a").in_list(keys, false), &schema),
            rows: Arc::clone(&checked),
        });
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>],
            counted,
        ));
        dynamic.mark_complete();
        let predicate = dynamic as Arc<dyn PhysicalExpr>;
        let scan = |adaptive: bool, pushdown: bool, metrics: &ExecutionPlanMetricsSet| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0, 1])
                .with_predicate(Arc::clone(&predicate))
                .with_adaptive_row_filters(adaptive)
                .with_pushdown_filters(pushdown)
                .with_metrics(metrics.clone())
                .build()
        };
        let rows = rows as usize;

        let metrics = ExecutionPlanMetricsSet::new();
        let adaptive = scan(true, false, &metrics);
        // The first file evaluates the filter after decoding, as it samples it.
        assert_eq!(scanned_rows(&adaptive, &files[0]).await, 50);
        assert_eq!(checked.swap(0, Ordering::Relaxed), rows);
        assert_eq!(counter_metric_value(&metrics, "pushdown_rows_pruned"), 0);
        // The second, after a full sample, while decoding.
        assert_eq!(scanned_rows(&adaptive, &files[1]).await, 50);
        assert_eq!(checked.swap(0, Ordering::Relaxed), rows);
        assert_eq!(
            counter_metric_value(&metrics, "pushdown_rows_pruned"),
            rows - 50
        );

        let metrics = ExecutionPlanMetricsSet::new();
        let pushed_down = scan(false, true, &metrics);
        assert_eq!(scanned_rows(&pushed_down, &files[0]).await, 50);
        assert_eq!(checked.swap(0, Ordering::Relaxed), rows);
        assert_eq!(
            counter_metric_value(&metrics, "pushdown_rows_pruned"),
            rows - 50
        );

        let metrics = ExecutionPlanMetricsSet::new();
        let not_pushed_down = scan(false, false, &metrics);
        assert_eq!(scanned_rows(&not_pushed_down, &files[0]).await, rows);
        assert_eq!(checked.swap(0, Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn pending_rows_count_only_batches_emitted_before_publication() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let size =
            write_parquet(Arc::clone(&store), "pending.parquet", batch.clone()).await;
        let filter =
            make_dynamic_expr(Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))));
        let metrics = ExecutionPlanMetricsSet::new();
        let mut builder = ParquetMorselizerBuilder::new()
            .with_store(store)
            .with_schema(batch.schema())
            .with_projection_indices(&[0])
            .with_predicate(Arc::clone(&filter))
            .with_metrics(metrics.clone());
        builder.batch_size = 1;
        let file = PartitionedFile::new("pending.parquet".to_string(), size as u64);
        let mut stream = open_file(&builder.build(), file).await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap().num_rows(), 1);
        filter
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .update(logical2physical(&col("a").gt(lit(0)), &batch.schema()))
            .unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 2);
        assert_eq!(
            counter_metric_value(&metrics, "output_rows_with_pending_dynamic_filter"),
            1
        );
    }

    /// Skips the rows at the given positions of a file.
    #[derive(Debug)]
    struct SkipRows(Vec<usize>);

    #[async_trait::async_trait]
    impl crate::ParquetRowSelector for SkipRows {
        async fn row_selection(
            &self,
            metadata: &ParquetMetaData,
        ) -> Result<Option<RowSelection>> {
            use parquet::arrow::arrow_reader::RowSelector;

            let rows = usize::try_from(metadata.file_metadata().num_rows()).unwrap();
            let selectors = (0..rows)
                .map(|row| match self.0.contains(&row) {
                    true => RowSelector::skip(1),
                    false => RowSelector::select(1),
                })
                .collect::<Vec<_>>();
            Ok(Some(RowSelection::from(selectors)))
        }
    }

    #[tokio::test]
    async fn test_deferred_row_selection() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        // Three row groups of two rows.
        let batches = vec![
            record_batch!(("a", Int32, vec![Some(0), Some(1)])).unwrap(),
            record_batch!(("a", Int32, vec![Some(2), Some(3)])).unwrap(),
            record_batch!(("a", Int32, vec![Some(4), Some(5)])).unwrap(),
        ];
        let schema = batches[0].schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();
        let data_size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            batches,
            Some(props),
        )
        .await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        )
        .with_extension(DeferredParquetRowSelection::new(Arc::new(SkipRows(vec![
            1, 4,
        ]))));
        let make_opener = |predicate: Option<Arc<dyn PhysicalExpr>>| {
            let mut builder = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_pushdown_filters(true);
            if let Some(predicate) = predicate {
                builder = builder.with_predicate(predicate);
            }
            builder.build()
        };

        let stream = open_file(&make_opener(None), file.clone()).await.unwrap();
        assert_eq!(collect_int32_values(stream).await, vec![0, 2, 3, 5]);

        // The selection applies in addition to the file's access plan.
        let planned = file.clone().with_extension(ParquetAccessPlan::new(vec![
            RowGroupAccess::Skip,
            RowGroupAccess::Scan,
            RowGroupAccess::Scan,
        ]));
        let stream = open_file(&make_opener(None), planned).await.unwrap();
        assert_eq!(collect_int32_values(stream).await, vec![2, 3, 5]);

        // Filters see only the selected rows.
        let predicate = logical2physical(&col("a").gt_eq(lit(1)), &schema);
        let stream = open_file(&make_opener(Some(predicate)), file)
            .await
            .unwrap();
        assert_eq!(collect_int32_values(stream).await, vec![2, 3, 5]);
    }

    #[tokio::test]
    async fn test_files_of_one_schema_open_by_one_plan() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = |values: Vec<i32>| {
            record_batch!(("a", Int32, values.into_iter().map(Some).collect::<Vec<_>>()))
                .unwrap()
        };
        let schema = batch(vec![]).schema();
        let mut files = vec![];
        for (name, values) in [("1.parquet", vec![1, 2, 3]), ("2.parquet", vec![4, 5, 6])]
        {
            let size = write_parquet(Arc::clone(&store), name, batch(values)).await;
            files.push(PartitionedFile::new(name.to_string(), size as u64));
        }
        // A file with a column more has another schema.
        let wider = record_batch!(
            ("a", Int32, vec![Some(7), Some(8)]),
            ("b", Int32, vec![Some(0), Some(0)])
        )
        .unwrap();
        let size = write_parquet(Arc::clone(&store), "wider.parquet", wider).await;
        files.push(PartitionedFile::new(
            "wider.parquet".to_string(),
            size as u64,
        ));

        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(logical2physical(&col("a").gt(lit(3)), &schema))
            .with_row_group_stats_pruning(true)
            .build();
        let mut rows = vec![];
        let mut plans = vec![];
        for file in files {
            let stream = open_file(&morselizer, file).await.unwrap();
            rows.push(count_batches_and_rows(stream).await.1);
            plans.push(morselizer.file_plans.len());
        }
        // Statistics prune the first file whole.
        assert_eq!(rows, vec![0, 3, 2]);
        assert_eq!(plans, vec![1, 1, 2]);
    }

    #[tokio::test]
    async fn test_files_with_one_partition_value_open_by_one_plan() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2)])).unwrap();
        let mut files = vec![];
        for (name, part) in [
            ("part=1/1.parquet", 1),
            ("part=1/2.parquet", 1),
            ("part=2/3.parquet", 2),
        ] {
            let size = write_parquet(Arc::clone(&store), name, batch.clone()).await;
            let mut file = PartitionedFile::new(name.to_string(), size as u64);
            file.partition_values = vec![ScalarValue::Int32(Some(part))];
            files.push(file);
        }
        let table_schema = TableSchemaBuilder::new(batch.schema())
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "part",
                DataType::Int32,
                false,
            ))])
            .build();
        let predicate =
            logical2physical(&col("part").eq(lit(1)), table_schema.table_schema());

        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_table_schema(table_schema)
            .with_predicate(predicate)
            .with_row_group_stats_pruning(true)
            .build();
        let mut rows = vec![];
        let mut plans = vec![];
        for file in files {
            let stream = open_file(&morselizer, file).await.unwrap();
            rows.push(count_batches_and_rows(stream).await.1);
            plans.push(morselizer.file_plans.len());
        }
        // The filter of each plan holds its files' partition value.
        assert_eq!(rows, vec![2, 2, 0]);
        assert_eq!(plans, vec![1, 1, 2]);
    }

    /// A read or a prefetch of byte ranges.
    #[derive(Debug, Clone, PartialEq)]
    enum Access {
        Read(Vec<Range<u64>>),
        Prefetch(Vec<Range<u64>>),
    }

    /// A reader factory that records the byte ranges its readers read and prefetch.
    #[derive(Debug)]
    struct RecordingReaderFactory {
        inner: DefaultParquetFileReaderFactory,
        accesses: Arc<std::sync::Mutex<Vec<Access>>>,
        reach: crate::PrefetchReach,
    }

    struct RecordingReader {
        inner: Box<dyn AsyncFileReader + Send>,
        accesses: Arc<std::sync::Mutex<Vec<Access>>>,
    }

    struct RecordingPrefetch(Arc<std::sync::Mutex<Vec<Access>>>, crate::PrefetchReach);

    impl ParquetFileReaderFactory for RecordingReaderFactory {
        fn create_reader(
            &self,
            partition_index: usize,
            partitioned_file: PartitionedFile,
            metadata_size_hint: Option<usize>,
            metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            Ok(Box::new(RecordingReader {
                inner: self.inner.create_reader(
                    partition_index,
                    partitioned_file,
                    metadata_size_hint,
                    metrics,
                )?,
                accesses: Arc::clone(&self.accesses),
            }))
        }

        fn create_prefetch(
            &self,
            _partition_index: usize,
            _partitioned_file: &PartitionedFile,
        ) -> Option<Box<dyn crate::ParquetFilePrefetch>> {
            Some(Box::new(RecordingPrefetch(
                Arc::clone(&self.accesses),
                self.reach,
            )))
        }
    }

    impl AsyncFileReader for RecordingReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            self.inner.get_bytes(range)
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            self.accesses
                .lock()
                .unwrap()
                .push(Access::Read(ranges.clone()));
            self.inner.get_byte_ranges(ranges)
        }

        fn get_metadata<'a>(
            &'a mut self,
            options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            self.inner.get_metadata(options)
        }
    }

    impl crate::ParquetFilePrefetch for RecordingPrefetch {
        fn prefetch(&mut self, ranges: &[Range<u64>]) -> bool {
            self.0
                .lock()
                .unwrap()
                .push(Access::Prefetch(ranges.to_vec()));
            true
        }

        fn reach(&self) -> crate::PrefetchReach {
            self.1
        }
    }

    /// Scans a file of four row groups of ten rows, returning the rows read, the
    /// recorded accesses and the file's metadata.
    async fn scan_recording(
        configure: impl FnOnce(
            ParquetMorselizerBuilder,
            &SchemaRef,
        ) -> ParquetMorselizerBuilder,
    ) -> (usize, Vec<Access>, Arc<ParquetMetaData>) {
        scan_recording_reaching(crate::PrefetchReach::default(), configure).await
    }

    /// [`scan_recording`] through a prefetch that reaches as far as `reach`.
    async fn scan_recording_reaching(
        reach: crate::PrefetchReach,
        configure: impl FnOnce(
            ParquetMorselizerBuilder,
            &SchemaRef,
        ) -> ParquetMorselizerBuilder,
    ) -> (usize, Vec<Access>, Arc<ParquetMetaData>) {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<_> = (0..40).map(Some).collect();
        let batch = record_batch!(("a", Int32, values)).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
        let accesses = Arc::default();
        let factory = RecordingReaderFactory {
            inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
            accesses: Arc::clone(&accesses),
            reach,
        };
        let builder = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_parquet_file_reader_factory(Arc::new(factory));
        let morselizer = configure(builder, &schema).build();
        let stream = open_file(&morselizer, file).await.unwrap();
        let rows = count_batches_and_rows(stream).await.1;
        let bytes = store
            .get(&Path::from("test.parquet"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes)
            .unwrap();
        let accesses = accesses.lock().unwrap().clone();
        (rows, accesses, Arc::new(metadata))
    }

    /// Stops a scan when it asks for the `after`th time.
    #[derive(Debug)]
    struct StopAfter {
        asked: AtomicUsize,
        after: usize,
    }

    impl crate::ScanStop for StopAfter {
        fn is_stopped(&self) -> bool {
            self.asked.fetch_add(1, Ordering::Relaxed) + 1 >= self.after
        }
    }

    #[derive(Debug)]
    struct StoppingReaderFactory {
        inner: DefaultParquetFileReaderFactory,
        stop: Arc<StopAfter>,
    }

    impl ParquetFileReaderFactory for StoppingReaderFactory {
        fn create_reader(
            &self,
            partition_index: usize,
            partitioned_file: PartitionedFile,
            metadata_size_hint: Option<usize>,
            metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            self.inner.create_reader(
                partition_index,
                partitioned_file,
                metadata_size_hint,
                metrics,
            )
        }

        fn scan_stop(&self) -> Option<Arc<dyn crate::ScanStop>> {
            Some(Arc::clone(&self.stop) as _)
        }
    }

    /// A stopped scan ends after the batch at hand, also amid the row filter of
    /// a row group, rather than once it has read the row group.
    #[tokio::test]
    async fn test_a_stopped_scan_ends_amid_a_row_group() {
        const BATCHES: usize = 10;
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let rows = ParquetMorselizerBuilder::new().batch_size * BATCHES;
        let values: Vec<_> = (0..rows as i32).map(Some).collect();
        let batch = record_batch!(("a", Int32, values)).unwrap();
        let schema = batch.schema();
        let size =
            write_parquet_batches(Arc::clone(&store), "test.parquet", vec![batch], None)
                .await;
        for (filtered, after) in [(true, 8), (true, 1000), (false, 8), (false, 1000)] {
            let stop = Arc::new(StopAfter {
                asked: Default::default(),
                after,
            });
            let mut builder = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_parquet_file_reader_factory(Arc::new(StoppingReaderFactory {
                    inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
                    stop: Arc::clone(&stop),
                }))
                .with_row_group_stats_pruning(false);
            if filtered {
                builder = builder
                    .with_predicate(logical2physical(&col("a").gt(lit(-1)), &schema))
                    .with_pushdown_filters(true);
            }
            let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
            let mut stream = open_file(&builder.build(), file).await.unwrap();
            let (mut read, mut error) = (0, None);
            while let Some(batch) = stream.next().await {
                match batch {
                    Ok(batch) => read += batch.num_rows(),
                    Err(e) => {
                        error = Some(e.to_string());
                        break;
                    }
                }
            }
            let asked = stop.asked.load(Ordering::Relaxed);
            if after == 1000 {
                assert_eq!((read, error), (rows, None));
                assert!(asked >= BATCHES);
            } else {
                let error = error.expect("the scan stops");
                assert!(error.contains("the scan was stopped"), "{error}");
                assert_eq!(asked, after);
                // The row filter reads the whole row group before the first batch.
                assert!(if filtered { read == 0 } else { read < rows });
            }
        }
    }

    /// A scan whose prefetch reaches beyond what the decoder asks for: of a file
    /// of four row groups of ten rows of `a` and `b`, filtering on `a` while
    /// decoding, it prefetches the row groups ahead and, once it has seen its
    /// decoder read `b` after the filter, `b` with `a`.
    #[tokio::test]
    async fn test_prefetch_reach_takes_late_columns_and_row_groups_ahead() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let a: Vec<_> = (0..40).map(Some).collect();
        let b: Vec<_> = (0..40).map(|v| Some(v * 3)).collect();
        let batch = record_batch!(("a", Int32, a), ("b", Int32, b)).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let accesses: Arc<std::sync::Mutex<Vec<Access>>> = Arc::default();
        let factory = RecordingReaderFactory {
            inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
            accesses: Arc::clone(&accesses),
            reach: crate::PrefetchReach {
                speculative_chunk_bytes: 8 << 20,
                read_ahead_bytes: 64 << 20,
            },
        };
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_parquet_file_reader_factory(Arc::new(factory))
            .with_predicate(logical2physical(&col("a").gt(lit(5)), &schema))
            .with_pushdown_filters(true)
            .build();
        let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
        let stream = open_file(&morselizer, file).await.unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 34);
        let bytes = store
            .get(&Path::from("test.parquet"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let md = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes)
            .unwrap();
        let col = |rg: usize, c: usize| {
            let (start, len) = md.row_group(rg).column(c).byte_range();
            start..start + len
        };
        let accesses = accesses.lock().unwrap().clone();
        // The decoder asks for the filter column of the first row group; the
        // prefetch adds the filter column of the three row groups after it.
        assert_eq!(accesses[0], Access::Prefetch(vec![col(0, 0)]));
        assert_eq!(
            accesses[1],
            Access::Prefetch(vec![col(1, 0), col(2, 0), col(3, 0)])
        );
        // Once the decoder has read `b` of the first row group after its filter,
        // every range it reads was prefetched before.
        let b0 = col(0, 1);
        for (i, access) in accesses.iter().enumerate() {
            let Access::Read(ranges) = access else {
                continue;
            };
            for r in ranges
                .iter()
                .filter(|r| r.end <= b0.start || b0.end <= r.start)
            {
                let before = accesses[..i].iter().any(|a| match a {
                    Access::Prefetch(p) => {
                        p.iter().any(|p| p.start <= r.start && r.end <= p.end)
                    }
                    Access::Read(_) => false,
                });
                assert!(before, "{r:?} was read without a prefetch: {accesses:?}");
            }
        }
    }

    /// A prefetching scan whose row groups alternate between ones statistics
    /// prove fully matched, read without the row filter, and ones it filters:
    /// the filter toggles at each boundary, the rows are those that pass, and
    /// the row groups reached without a look-ahead still prefetch what follows.
    #[tokio::test]
    async fn test_prefetch_reach_with_fully_matched_row_groups() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        // For a > 5: row groups 0 and 2 partly match, 1 and 3 fully.
        let a: Vec<_> = (0..40)
            .map(|v| Some(if (v / 10) % 2 == 0 { v % 10 } else { v }))
            .collect();
        let b: Vec<_> = (0..40).map(|v| Some(v * 3)).collect();
        let batch = record_batch!(("a", Int32, a), ("b", Int32, b)).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let accesses: Arc<std::sync::Mutex<Vec<Access>>> = Arc::default();
        let factory = RecordingReaderFactory {
            inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
            accesses: Arc::clone(&accesses),
            reach: crate::PrefetchReach {
                speculative_chunk_bytes: 8 << 20,
                read_ahead_bytes: 64 << 20,
            },
        };
        let metrics = ExecutionPlanMetricsSet::new();
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_parquet_file_reader_factory(Arc::new(factory))
            .with_predicate(logical2physical(&col("a").gt(lit(5)), &schema))
            .with_pushdown_filters(true)
            .with_row_group_stats_pruning(true)
            .with_metrics(metrics.clone())
            .build();
        let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
        let stream = open_file(&morselizer, file).await.unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 4 + 10 + 4 + 10);
        assert_eq!(
            counter_metric_value(&metrics, "row_filter_skipped_fully_matched"),
            2
        );
        // Each boundary toggles the filter, so the decoder is asked for no row
        // group ahead: the plan tells what it reads. Once it has read `b` of
        // the first row group after its filter, every range it reads was
        // prefetched before.
        let bytes = store
            .get(&Path::from("test.parquet"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let md = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes)
            .unwrap();
        let (start, len) = md.row_group(0).column(1).byte_range();
        let b0 = start..start + len;
        let accesses = accesses.lock().unwrap().clone();
        let after_b0 = (accesses.iter())
            .position(|a| matches!(a, Access::Read(r) if r.contains(&b0)))
            .unwrap();
        for (i, access) in accesses.iter().enumerate().skip(after_b0 + 1) {
            let Access::Read(ranges) = access else {
                continue;
            };
            for r in ranges {
                let before = accesses[..i].iter().any(|a| match a {
                    Access::Prefetch(p) => {
                        p.iter().any(|p| p.start <= r.start && r.end <= p.end)
                    }
                    Access::Read(_) => false,
                });
                assert!(before, "{r:?} was read without a prefetch: {accesses:?}");
            }
        }
    }

    /// A reader factory whose cache holds `held` of the file, and that records the
    /// metadata ranges its readers read: `None` for a factory with no cache that
    /// tells what it holds.
    #[derive(Debug)]
    struct HoldingReaderFactory {
        inner: DefaultParquetFileReaderFactory,
        held: Option<Vec<Range<u64>>>,
        metadata_reads: Arc<std::sync::Mutex<Vec<Vec<Range<u64>>>>>,
    }

    struct MetadataRecordingReader {
        inner: Box<dyn AsyncFileReader + Send>,
        metadata_reads: Arc<std::sync::Mutex<Vec<Vec<Range<u64>>>>>,
    }

    impl ParquetFileReaderFactory for HoldingReaderFactory {
        fn create_reader(
            &self,
            partition_index: usize,
            partitioned_file: PartitionedFile,
            metadata_size_hint: Option<usize>,
            metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            Ok(Box::new(MetadataRecordingReader {
                inner: self.inner.create_reader(
                    partition_index,
                    partitioned_file,
                    metadata_size_hint,
                    metrics,
                )?,
                metadata_reads: Arc::clone(&self.metadata_reads),
            }))
        }

        fn cached_bytes(
            &self,
            _partitioned_file: &PartitionedFile,
            ranges: &[Range<u64>],
        ) -> Option<Vec<u64>> {
            let held = self.held.as_ref()?;
            Some(
                ranges
                    .iter()
                    .map(|range| {
                        held.iter()
                            .map(|h| {
                                h.end
                                    .min(range.end)
                                    .saturating_sub(h.start.max(range.start))
                            })
                            .sum()
                    })
                    .collect(),
            )
        }
    }

    impl AsyncFileReader for MetadataRecordingReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            self.inner.get_bytes(range)
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            self.inner.get_byte_ranges(ranges)
        }

        fn get_metadata_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            self.metadata_reads.lock().unwrap().push(ranges.clone());
            self.inner.get_metadata_ranges(ranges)
        }

        fn get_metadata<'a>(
            &'a mut self,
            options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            self.inner.get_metadata(options)
        }
    }

    /// Scans, for `a = 13` as a dynamic filter if `dynamic`, else as a static one,
    /// a file of four row groups of ten values of `a`, each
    /// with a small Bloom filter: row group `r` holds `r, r + 4, ..., r + 36`, so
    /// that statistics keep every row group and only the filters rule out those
    /// without 13. The factory's cache holds what `held` picks of the file's
    /// metadata. Returns the rows the scan read and the Bloom filters it read, each
    /// as the row group whose filter it is, by request.
    async fn scan_bloom_filtered(
        dynamic: bool,
        held: impl FnOnce(&ParquetMetaData) -> Option<Vec<Range<u64>>>,
    ) -> (usize, Vec<Vec<usize>>) {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<_> = (0..4)
            .flat_map(|r| (0..10).map(move |k| Some(r + 4 * k)))
            .collect();
        let batch = record_batch!(("a", Int64, values)).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(10)
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let bytes = store
            .get(&Path::from("test.parquet"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes)
            .unwrap();
        assert_eq!(metadata.num_row_groups(), 4);
        let metadata_reads = Arc::default();
        let factory = HoldingReaderFactory {
            inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
            held: held(&metadata),
            metadata_reads: Arc::clone(&metadata_reads),
        };
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_parquet_file_reader_factory(Arc::new(factory));
        let mut predicate = logical2physical(&col("a").eq(lit(13i64)), &schema);
        if dynamic {
            let filter = Arc::new(DynamicFilterPhysicalExpr::new(
                predicate.children().into_iter().map(Arc::clone).collect(),
                logical2physical(&lit(true), &schema),
            ));
            filter.update(predicate).unwrap();
            predicate = filter;
        }
        let morselizer = morselizer
            .with_predicate(predicate)
            .with_row_group_stats_pruning(true)
            .with_bloom_filter(true)
            .build();
        let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
        let stream = open_file(&morselizer, file).await.unwrap();
        let rows = count_batches_and_rows(stream).await.1;
        let filter_of = |range: &Range<u64>| {
            (0..4).find(|&r| {
                let chunk = metadata.row_group(r).column(0);
                chunk.bloom_filter_offset() == Some(range.start as i64)
            })
        };
        let filters_read = metadata_reads
            .lock()
            .unwrap()
            .iter()
            .map(|ranges| ranges.iter().filter_map(filter_of).collect::<Vec<_>>())
            .filter(|read: &Vec<usize>| !read.is_empty())
            .collect();
        (rows, filters_read)
    }

    /// The column chunks of `row_groups` of the file of `metadata`.
    fn column_chunks(
        metadata: &ParquetMetaData,
        row_groups: impl IntoIterator<Item = usize>,
    ) -> Vec<Range<u64>> {
        row_groups.into_iter().map(|r| chunk(metadata, r)).collect()
    }

    /// The Bloom filters of `row_groups` of the file of `metadata`.
    fn bloom_filters(
        metadata: &ParquetMetaData,
        row_groups: impl IntoIterator<Item = usize>,
    ) -> Vec<Range<u64>> {
        row_groups
            .into_iter()
            .map(|r| {
                let chunk = metadata.row_group(r).column(0);
                let offset = chunk.bloom_filter_offset().unwrap() as u64;
                offset..offset + chunk.bloom_filter_length().unwrap() as u64
            })
            .collect()
    }

    #[tokio::test]
    async fn test_small_bloom_filters_are_read_together() {
        for dynamic in [false, true] {
            // Without a cache that tells what it holds, every filter is read, all
            // in one request, and they rule out all row groups but the one with 13.
            let (rows, filters_read) = scan_bloom_filtered(dynamic, |_| None).await;
            assert_eq!(rows, 10);
            assert_eq!(filters_read, vec![vec![0, 1, 2, 3]]);
            // So too with a cache that holds none of the file.
            let (rows, filters_read) =
                scan_bloom_filtered(dynamic, |_| Some(vec![])).await;
            assert_eq!(rows, 10);
            assert_eq!(filters_read, vec![vec![0, 1, 2, 3]]);
        }
    }

    #[tokio::test]
    async fn test_static_filters_read_bloom_filters_of_cached_column_chunks() {
        let (rows, filters_read) =
            scan_bloom_filtered(false, |md| Some(column_chunks(md, 0..4))).await;
        assert_eq!(rows, 10);
        assert_eq!(filters_read, vec![vec![0, 1, 2, 3]]);
    }

    #[tokio::test]
    async fn test_dynamic_filters_read_no_bloom_filter_of_cached_column_chunks() {
        // The cache holds every column chunk and no filter: no filter is read,
        // and every row group is read from the cache.
        let (rows, filters_read) =
            scan_bloom_filtered(true, |md| Some(column_chunks(md, 0..4))).await;
        assert_eq!(rows, 40);
        assert!(filters_read.is_empty(), "{filters_read:?}");

        // A filter the cache holds is read, as cheap as the chunk it rules out.
        let (rows, filters_read) = scan_bloom_filtered(true, |md| {
            Some([column_chunks(md, 0..4), bloom_filters(md, [2])].concat())
        })
        .await;
        assert_eq!(rows, 30);
        assert_eq!(filters_read, vec![vec![2]]);

        // Only the filters of the row groups whose chunks the cache holds are
        // left unread.
        let (rows, filters_read) =
            scan_bloom_filtered(true, |md| Some(column_chunks(md, [0, 3]))).await;
        assert_eq!(rows, 30);
        assert_eq!(filters_read, vec![vec![1, 2]]);

        // Nor is a chunk the cache holds in part read from it alone.
        let (rows, filters_read) = scan_bloom_filtered(true, |md| {
            let mut held = column_chunks(md, 0..4);
            held[0].end -= 1;
            Some(held)
        })
        .await;
        assert_eq!(rows, 30);
        assert_eq!(filters_read, vec![vec![0]]);
    }

    /// The byte range of the only column chunk of `row_group`.
    fn chunk(metadata: &ParquetMetaData, row_group: usize) -> Range<u64> {
        let (start, length) = metadata.row_group(row_group).column(0).byte_range();
        start..start + length
    }

    #[test]
    fn test_parquet_scan_without_tokio_runtime() {
        assert!(tokio::runtime::Handle::try_current().is_err());
        futures::executor::block_on(async {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let values: Vec<_> = (0..40).map(Some).collect();
            let batch = record_batch!(("a", Int32, values)).unwrap();
            let schema = batch.schema();
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(10))
                .build();
            let size = write_parquet_batches(
                Arc::clone(&store),
                "without_tokio.parquet",
                vec![batch.clone()],
                Some(props),
            )
            .await;
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(store)
                .with_schema(Arc::clone(&schema))
                .build();
            let file = PartitionedFile::new("without_tokio.parquet", size as u64);
            let stream = open_file(&morselizer, file).await.unwrap();
            let batches: Vec<_> = stream.map(|batch| batch.unwrap()).collect().await;
            assert_eq!(
                arrow::compute::concat_batches(&schema, &batches).unwrap(),
                batch
            );
        });
    }

    #[tokio::test]
    async fn test_the_next_row_group_read_is_prefetched_while_one_decodes() {
        // Statistics rule out the last two row groups.
        let (rows, accesses, metadata) = scan_recording(|builder, schema| {
            builder
                .with_predicate(logical2physical(&col("a").lt(lit(20)), schema))
                .with_row_group_stats_pruning(true)
        })
        .await;
        assert_eq!(rows, 20);
        let (first, second) = (vec![chunk(&metadata, 0)], vec![chunk(&metadata, 1)]);
        assert_eq!(
            accesses,
            [
                Access::Prefetch(first.clone()),
                Access::Read(first),
                Access::Prefetch(second.clone()),
                Access::Read(second),
            ]
        );
    }

    #[tokio::test]
    async fn test_nothing_beyond_a_limit_is_prefetched() {
        let (rows, accesses, metadata) =
            scan_recording(|builder, _| builder.with_limit(15)).await;
        assert_eq!(rows, 15);
        // Only the first two row groups are needed for the limit.
        let (first, second) = (vec![chunk(&metadata, 0)], vec![chunk(&metadata, 1)]);
        assert_eq!(
            accesses,
            [
                Access::Prefetch(first.clone()),
                Access::Read(first),
                Access::Prefetch(second.clone()),
                Access::Read(second),
            ]
        );
    }

    #[tokio::test]
    async fn test_a_limit_reads_no_row_groups_ahead() {
        let reach = crate::PrefetchReach {
            speculative_chunk_bytes: 8 << 20,
            read_ahead_bytes: 64 << 20,
        };
        let (rows, accesses, metadata) =
            scan_recording_reaching(reach, |builder, _| builder.with_limit(15)).await;
        assert_eq!(rows, 15);
        let (first, second) = (vec![chunk(&metadata, 0)], vec![chunk(&metadata, 1)]);
        assert_eq!(
            accesses,
            [
                Access::Prefetch(first.clone()),
                Access::Read(first),
                Access::Prefetch(second.clone()),
                Access::Read(second),
            ]
        );
    }

    #[tokio::test]
    async fn test_parts_of_a_file_share_what_prunes_it() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<_> = (0..30).map(Some).collect();
        let batch = record_batch!(("a", Int32, values)).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
        let part = |row_groups: [RowGroupAccess; 3]| {
            file.clone()
                .with_extension(ParquetAccessPlan::new(row_groups.to_vec()))
        };

        let metrics = ExecutionPlanMetricsSet::new();
        let metadata_cache: Arc<FileMetadataCache> =
            Arc::new(DefaultCache::<Path, CachedFileMetadataEntry>::new(
                64 * 1024 * 1024,
            ));
        // Statistics rule out the last row group.
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(logical2physical(&col("a").lt(lit(20)), &schema))
            .with_row_group_stats_pruning(true)
            .with_metrics(metrics.clone())
            .with_parquet_file_reader_factory(Arc::new(
                CachedParquetFileReaderFactory::new(
                    Arc::clone(&store),
                    Arc::clone(&metadata_cache),
                ),
            ))
            .build();
        let mut rows = vec![];
        for part in [
            part([
                RowGroupAccess::Scan,
                RowGroupAccess::Skip,
                RowGroupAccess::Skip,
            ]),
            part([
                RowGroupAccess::Skip,
                RowGroupAccess::Scan,
                RowGroupAccess::Scan,
            ]),
        ] {
            let stream = open_file(&morselizer, part).await.unwrap();
            rows.push(count_batches_and_rows(stream).await.1);
        }
        assert_eq!(rows, vec![10, 10]);
        assert_eq!(morselizer.file_plans.files_in_parts(), 1);
        // Each part counts the row groups it reads of.
        let pruned = metrics
            .clone_inner()
            .sum_by_name("row_groups_pruned_statistics")
            .unwrap();
        assert_contains!(pruned.to_string(), "3 total");
        assert_contains!(pruned.to_string(), "2 matched");
    }

    #[tokio::test]
    async fn test_parts_of_a_file_share_its_page_pruning() {
        use parquet::arrow::arrow_reader::{RowSelection, RowSelector};

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<_> = (0..30).map(Some).collect();
        let batch = record_batch!(("a", Int32, values)).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(10))
            .set_data_page_row_count_limit(5)
            .set_write_batch_size(5)
            .build();
        let size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new("test.parquet".to_string(), size as u64);
        let half = |first: bool| {
            let selectors = if first {
                vec![RowSelector::select(5), RowSelector::skip(5)]
            } else {
                vec![RowSelector::skip(5), RowSelector::select(5)]
            };
            RowGroupAccess::Selection(RowSelection::from(selectors))
        };
        // Statistics prove the first row group fully matched and rule out the
        // last; the page index rules out the second page of the second.
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(logical2physical(&col("a").lt(lit(13)), &schema))
            .with_row_group_stats_pruning(true)
            .with_enable_page_index(true)
            .build();
        let mut rows = vec![];
        for row_groups in [
            vec![RowGroupAccess::Scan, half(true), RowGroupAccess::Skip],
            vec![RowGroupAccess::Skip, half(false), RowGroupAccess::Skip],
            vec![
                RowGroupAccess::Skip,
                RowGroupAccess::Scan,
                RowGroupAccess::Scan,
            ],
        ] {
            let part = file
                .clone()
                .with_extension(ParquetAccessPlan::new(row_groups));
            let stream = open_file(&morselizer, part).await.unwrap();
            rows.push(count_batches_and_rows(stream).await.1);
        }
        assert_eq!(rows, vec![15, 0, 5]);
        // The three parts opened by one record of the file.
        assert_eq!(morselizer.file_plans.files_in_parts(), 1);
    }

    #[tokio::test]
    async fn test_a_range_of_the_whole_file_opens_it_whole() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let schema = batch.schema();
        let mut sizes = vec![];
        for name in ["1.parquet", "2.parquet"] {
            sizes.push(
                write_parquet_batches(Arc::clone(&store), name, vec![batch.clone()], None)
                    .await as u64,
            );
        }
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .build();
        let whole = PartitionedFile::new("1.parquet".to_string(), sizes[0])
            .with_range(4, sizes[0] as i64);
        let stream = open_file(&morselizer, whole).await.unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 3);
        assert_eq!(morselizer.file_plans.files_in_parts(), 0);

        // A range that ends before the file does is a part of it.
        let part = PartitionedFile::new("2.parquet".to_string(), sizes[1])
            .with_range(0, sizes[1] as i64 - 1);
        let stream = open_file(&morselizer, part).await.unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 3);
        assert_eq!(morselizer.file_plans.files_in_parts(), 1);
    }

    #[tokio::test]
    async fn test_files_of_one_schema_prune_by_the_dynamic_filter_as_it_stands() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let schema = batch.schema();
        let mut files = vec![];
        for name in ["1.parquet", "2.parquet"] {
            let size = write_parquet(Arc::clone(&store), name, batch.clone()).await;
            files.push(PartitionedFile::new(name.to_string(), size as u64));
        }
        let inner = logical2physical(&col("a").gt(lit(0)), &schema);
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            inner.children().into_iter().map(Arc::clone).collect(),
            inner,
        ));
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(Arc::clone(&dynamic) as _)
            .with_row_group_stats_pruning(true)
            .build();

        let stream = open_file(&morselizer, files[0].clone()).await.unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 3);
        // The filter now rules out what the files hold.
        dynamic
            .update(logical2physical(&col("a").gt(lit(5)), &schema))
            .unwrap();
        let stream = open_file(&morselizer, files[1].clone()).await.unwrap();
        assert_eq!(count_batches_and_rows(stream).await.1, 0);
        assert_eq!(morselizer.file_plans.len(), 1);
    }

    #[tokio::test]
    async fn test_prune_on_statistics() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(
            ("a", Int32, vec![Some(1), Some(2), Some(2)]),
            ("b", Float32, vec![Some(1.0), Some(2.0), None])
        )
        .unwrap();

        let data_size =
            write_parquet(Arc::clone(&store), "test.parquet", batch.clone()).await;

        let schema = batch.schema();
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        )
        .with_statistics(Arc::new(
            Statistics::new_unknown(&schema)
                .add_column_statistics(ColumnStatistics::new_unknown())
                .add_column_statistics(
                    ColumnStatistics::new_unknown()
                        .with_min_value(Precision::Exact(ScalarValue::Float32(Some(1.0))))
                        .with_max_value(Precision::Exact(ScalarValue::Float32(Some(2.0))))
                        .with_null_count(Precision::Exact(1)),
                ),
        ));

        let make_opener = |predicate| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0, 1])
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .build()
        };

        // A filter on "a" should not exclude any rows even if it matches the data
        let expr = col("a").eq(lit(1));
        let predicate = logical2physical(&expr, &schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);

        // A filter on `b = 5.0` should exclude all rows
        let expr = col("b").eq(lit(ScalarValue::Float32(Some(5.0))));
        let predicate = logical2physical(&expr, &schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);
    }

    #[tokio::test]
    async fn test_no_morsel_when_every_row_group_is_pruned() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batches = vec![
            record_batch!(("a", Int32, vec![0, 2, 4])).unwrap(),
            record_batch!(("a", Int32, vec![0, 2, 4])).unwrap(),
        ];
        let schema = batches[0].schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(3))
            .set_bloom_filter_enabled(true)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();
        let data_size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            batches,
            Some(props),
        )
        .await;
        let file = PartitionedFile::new("test.parquet".to_string(), data_size as u64);

        let morsels = |expr: Expr| {
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_predicate(logical2physical(&expr, &schema))
                .with_row_group_stats_pruning(true)
                .with_enable_bloom_filter(true)
                .build();
            let file = file.clone();
            async move { count_morsels(&morselizer, file).await.unwrap() }
        };

        // Statistics prune both row groups.
        assert_eq!(morsels(col("a").gt(lit(10))).await, 0);
        // Statistics keep both row groups; their Bloom filters prune both.
        assert_eq!(morsels(col("a").eq(lit(1))).await, 0);
        assert_eq!(morsels(col("a").eq(lit(2))).await, 1);
    }

    #[tokio::test]
    async fn test_prune_on_partition_statistics_with_dynamic_expression() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "part=1/file.parquet", batch.clone()).await;

        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(
            "part=1/file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        file.partition_values = vec![ScalarValue::Int32(Some(1))];

        let table_schema = Arc::new(Schema::new(vec![
            Field::new("part", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));

        let table_schema_for_opener = TableSchemaBuilder::from(&file_schema)
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "part",
                DataType::Int32,
                false,
            ))])
            .build();
        let make_opener = |predicate| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema_for_opener.clone())
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .build()
        };

        // Filter should match the partition value
        let expr = col("part").eq(lit(1));
        // Mark the expression as dynamic even if it's not to force partition pruning to happen
        // Otherwise we assume it already happened at the planning stage and won't re-do the work here
        let predicate = make_dynamic_expr(logical2physical(&expr, &table_schema));
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);

        // Filter should not match the partition value
        let expr = col("part").eq(lit(2));
        // Mark the expression as dynamic even if it's not to force partition pruning to happen
        // Otherwise we assume it already happened at the planning stage and won't re-do the work here
        let predicate = make_dynamic_expr(logical2physical(&expr, &table_schema));
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);
    }

    #[tokio::test]
    async fn test_file_ruled_out_by_its_statistics_is_not_prepared() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "file.parquet", batch.clone()).await;
        let schema = batch.schema();
        let mut file = PartitionedFile::new(
            "file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        file.statistics = Some(Arc::new(
            Statistics::new_unknown(&Schema::empty())
                .with_num_rows(Precision::Exact(3))
                .add_column_statistics(
                    ColumnStatistics::new_unknown()
                        .with_min_value(Precision::Exact(ScalarValue::Int32(Some(1))))
                        .with_max_value(Precision::Exact(ScalarValue::Int32(Some(3)))),
                ),
        ));

        for (bound, rows, pruning, file_metrics) in [
            (5, 0, "2 total → 0 matched", 1),
            // An opened file's reader registers metrics of the file too.
            (0, 3, "2 total → 2 matched", 4),
        ] {
            let metrics = ExecutionPlanMetricsSet::new();
            let expr = col("a").gt(lit(bound));
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_predicate(make_dynamic_expr(logical2physical(&expr, &schema)))
                .with_metrics(metrics.clone())
                .build();
            for _ in 0..2 {
                let stream = open_file(&morselizer, file.clone()).await.unwrap();
                assert_eq!(count_batches_and_rows(stream).await.1, rows);
            }
            let metrics = metrics.clone_inner();
            let pruned = metrics
                .sum_by_name("files_ranges_pruned_statistics")
                .unwrap();
            assert_contains!(pruned.to_string(), pruning);
            // The files ruled out share the metrics of one file, which still
            // show how they were pruned.
            let bytes_scanned = metrics
                .iter()
                .filter(|metric| metric.value().name() == "bytes_scanned")
                .count();
            assert_eq!(bytes_scanned, file_metrics);
            assert!(metrics.sum_by_name("predicate_evaluation_errors").is_some());
        }
    }

    #[tokio::test]
    async fn test_prune_on_partition_values_and_file_statistics() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(
            ("a", Int32, vec![Some(1), Some(2), Some(3)]),
            ("b", Float64, vec![Some(1.0), Some(2.0), None])
        )
        .unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "part=1/file.parquet", batch.clone()).await;
        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(
            "part=1/file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        file.partition_values = vec![ScalarValue::Int32(Some(1))];
        file.statistics = Some(Arc::new(
            Statistics::new_unknown(&file_schema)
                .add_column_statistics(ColumnStatistics::new_unknown())
                .add_column_statistics(
                    ColumnStatistics::new_unknown()
                        .with_min_value(Precision::Exact(ScalarValue::Float64(Some(1.0))))
                        .with_max_value(Precision::Exact(ScalarValue::Float64(Some(2.0))))
                        .with_null_count(Precision::Exact(1)),
                ),
        ));
        let table_schema = Arc::new(Schema::new(vec![
            Field::new("part", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Float32, true),
        ]));
        let table_schema_for_opener = TableSchemaBuilder::from(&file_schema)
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "part",
                DataType::Int32,
                false,
            ))])
            .build();
        let make_opener = |predicate| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema_for_opener.clone())
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .build()
        };

        // Filter should match the partition value and file statistics
        let expr = col("part").eq(lit(1)).and(col("b").eq(lit(1.0)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);

        // Should prune based on partition value but not file statistics
        let expr = col("part").eq(lit(2)).and(col("b").eq(lit(1.0)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);

        // Should prune based on file statistics but not partition value
        let expr = col("part").eq(lit(1)).and(col("b").eq(lit(7.0)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);

        // Should prune based on both partition value and file statistics
        let expr = col("part").eq(lit(2)).and(col("b").eq(lit(7.0)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);
    }

    /// Row groups this scan skipped through statistics pruning.
    ///
    /// The row count alone cannot tell "pruned" from "scanned, then
    /// row-filtered" — both yield zero rows — so the tests around
    /// constant-column substitution assert on this metric instead.
    fn pruned_row_groups_statistics(metrics: &ExecutionPlanMetricsSet) -> usize {
        metrics
            .clone_inner()
            .iter()
            .find_map(|m| match m.value() {
                MetricValue::PruningMetrics {
                    name,
                    pruning_metrics,
                } if name == "row_groups_pruned_statistics" => {
                    Some(pruning_metrics.pruned())
                }
                _ => None,
            })
            .expect("row_groups_pruned_statistics metric is emitted")
    }

    /// Bloom pruning counters after a scan, as `(pruned, matched)`.
    ///
    /// Direct `MetricsSet` lookup, not plan display: idle Bloom metrics are
    /// omitted from displayed plans even when the counters remain registered.
    ///
    /// Opening one file still registers this name more than once:
    /// `prepare_open_file` creates `ParquetFileMetrics`, and each
    /// `ParquetFileReaderFactory::create_reader` call (initial reader plus
    /// Bloom replacement reader) creates another independent set. Sum the
    /// counters the same way `MetricsSet::sum_by_name` aggregates pruning
    /// metrics. Only the opener's set is incremented by Bloom pruning; the
    /// reader copies stay at zero.
    fn bloom_filter_pruning_metrics(metrics: &ExecutionPlanMetricsSet) -> (usize, usize) {
        use datafusion_physical_plan::metrics::MetricValue;
        match metrics
            .clone_inner()
            .sum_by_name("row_groups_pruned_bloom_filter")
        {
            Some(MetricValue::PruningMetrics {
                pruning_metrics, ..
            }) => (pruning_metrics.pruned(), pruning_metrics.matched()),
            Some(_) => panic!("row_groups_pruned_bloom_filter is not a pruning metric"),
            None => panic!("row_groups_pruned_bloom_filter metric is registered"),
        }
    }

    #[tokio::test]
    async fn test_prune_all_null_column_equality_from_file_statistics() {
        // Regression: a column whose file statistics say every value is
        // NULL cannot satisfy `col = <literal>`, so the file's row groups
        // must be pruned. Constant-column substitution folds the all-NULL
        // column to a NULL literal, collapsing the predicate to a
        // constant; the opener has to recognise that and skip the row
        // groups, rather than lose the pruning because the substituted
        // predicate no longer references any column.
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(
            ("a", Int32, vec![Some(1), Some(2), Some(3)]),
            ("b", Utf8, vec![None::<&str>, None, None])
        )
        .unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "file.parquet", batch.clone()).await;
        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(
            "file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        // Statistics as a collecting `ListingTable` would supply them: the
        // `b` column's null count equals the row count, i.e. every value is
        // NULL. (`new_unknown` pre-fills one entry per field, so overwrite
        // rather than append.)
        let mut statistics = Statistics::new_unknown(&file_schema);
        statistics.num_rows = Precision::Exact(3);
        statistics.column_statistics[1].null_count = Precision::Exact(3);
        file.statistics = Some(Arc::new(statistics));
        let table_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, true),
        ]));
        let table_schema_for_opener = TableSchemaBuilder::from(&file_schema).build();
        let make_opener = |predicate, metrics: ExecutionPlanMetricsSet| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema_for_opener.clone())
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .with_metrics(metrics)
                .build()
        };

        // `b = 'x'` cannot match: every `b` is NULL, so the file's one row
        // group is pruned from statistics rather than read and filtered.
        let metrics = ExecutionPlanMetricsSet::new();
        let expr = col("b").eq(lit("x"));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate, metrics.clone());
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (_, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_rows, 0);
        assert_eq!(
            pruned_row_groups_statistics(&metrics),
            1,
            "an all-NULL column cannot satisfy equality: the row group must be pruned"
        );

        // A predicate the statistics cannot disprove still reads the file,
        // so the skip above is not simply "prune everything".
        let metrics = ExecutionPlanMetricsSet::new();
        let expr = col("a").eq(lit(2));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate, metrics.clone());
        let stream = open_file(&opener, file).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);
        assert_eq!(pruned_row_groups_statistics(&metrics), 0);
    }

    #[tokio::test]
    async fn test_prune_exact_constant_column_false_predicate_from_file_statistics() {
        // The `false` half of the branch above, which the all-NULL case
        // only covers for NULL: exact min == max statistics prove `a`
        // constant, so `a = <other literal>` folds to `false` and the row
        // group is pruned on that proof.
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(("a", Int32, vec![Some(7), Some(7), Some(7)])).unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "file.parquet", batch.clone()).await;
        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(
            "file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        let mut statistics = Statistics::new_unknown(&file_schema);
        statistics.num_rows = Precision::Exact(3);
        statistics.column_statistics[0].null_count = Precision::Exact(0);
        statistics.column_statistics[0].min_value =
            Precision::Exact(ScalarValue::Int32(Some(7)));
        statistics.column_statistics[0].max_value =
            Precision::Exact(ScalarValue::Int32(Some(7)));
        file.statistics = Some(Arc::new(statistics));
        let table_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let table_schema_for_opener = TableSchemaBuilder::from(&file_schema).build();

        let metrics = ExecutionPlanMetricsSet::new();
        let expr = col("a").eq(lit(8));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_table_schema(table_schema_for_opener)
            .with_projection_indices(&[0])
            .with_predicate(predicate)
            .with_row_group_stats_pruning(true)
            .with_metrics(metrics.clone())
            .build();
        let stream = open_file(&opener, file).await.unwrap();
        let (_, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_rows, 0);
        assert_eq!(
            pruned_row_groups_statistics(&metrics),
            1,
            "a column statistics prove constant cannot equal a different literal: \
             the row group must be pruned"
        );
    }

    #[tokio::test]
    async fn test_no_prune_when_missing_column_collapses_mixed_predicate() {
        // A stats-derived constant appearing in the predicate is not proof
        // that the statistics are what made it unsatisfiable. Here `a = 1`
        // is proven true by statistics and folds away, and the collapse to
        // NULL comes from `b = 2` — a column this file does not have. That
        // is the schema-evolution path, which deliberately scans and
        // row-filters rather than pruning, so the statistics branch must not
        // fire.
        //
        // The statistics come from `statistics_from_parquet_metadata` rather
        // than being hand-built, because the shape that matters is the one it
        // synthesizes for a missing column: `Exact(null)` min/max and an
        // `Exact(num_rows)` null count, indistinguishable from a present
        // all-NULL column. Hand-building anything weaker (leaving `b`
        // unknown, say) stops `b` from ever becoming a constant, and the test
        // then passes without exercising this path at all.
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // The file has only `a`; `b` is in the table schema but missing
        // from this file.
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(1), Some(1)])).unwrap();
        let physical_schema = batch.schema();
        let logical_file_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, true),
        ]));
        let (data_size, statistics) = write_parquet_with_collected_statistics(
            Arc::clone(&store),
            "file.parquet",
            batch,
            &logical_file_schema,
        )
        .await;
        let mut file = PartitionedFile::new(
            "file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        // Assert the premise instead of trusting it: if collection ever stops
        // representing the absent `b` as an all-NULL column, this test is no
        // longer covering the case it is named for and should say so loudly.
        assert_eq!(
            statistics.column_statistics[1].null_count,
            Precision::Exact(3),
            "collection must still report the absent column as all NULL for \
             this test to exercise the missing-column path"
        );
        file.statistics = Some(Arc::new(statistics));
        let table_schema_for_opener =
            TableSchemaBuilder::from(&logical_file_schema).build();

        let metrics = ExecutionPlanMetricsSet::new();
        let expr = col("a").eq(lit(1)).and(col("b").eq(lit(2)));
        let predicate = logical2physical(&expr, &logical_file_schema);
        let opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_table_schema(table_schema_for_opener)
            .with_projection_indices(&[0])
            .with_predicate(predicate)
            .with_row_group_stats_pruning(true)
            .with_metrics(metrics.clone())
            .build();
        let stream = open_file(&opener, file).await.unwrap();
        let (_, num_rows) = count_batches_and_rows(stream).await;
        // The row group is read and its rows handed up for the filter above
        // to apply, which is the missing-column path this test protects.
        assert_eq!(
            num_rows, 3,
            "the file must be scanned, not pruned, on the missing-column path"
        );
        assert_eq!(
            pruned_row_groups_statistics(&metrics),
            0,
            "the collapse came from the missing column, not from file \
             statistics: the statistics branch must not claim the prune"
        );
        // Guard against the file schema drifting: `b` really is absent.
        assert!(physical_schema.field_with_name("b").is_err());
    }

    #[tokio::test]
    async fn test_prune_when_present_all_null_column_collapses_mixed_predicate() {
        // The mirror of the test above, and the reason its fix cannot simply
        // be "never trust a NULL constant". Identical predicate, identical
        // statistics source, one difference: `b` is physically in the file
        // and genuinely all NULL. The collapse is then real proof about this
        // file's contents, so the row group must still be pruned.
        //
        // Collected statistics describe these two files identically — an
        // `Exact(null)` min/max and an `Exact(num_rows)` null count for `b`
        // either way — which is exactly why the decision has to wait for the
        // physical file schema.
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(
            ("a", Int32, vec![Some(1), Some(1), Some(1)]),
            ("b", Int32, vec![None::<i32>, None, None])
        )
        .unwrap();
        let physical_schema = batch.schema();
        let logical_file_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, true),
        ]));
        let (data_size, statistics) = write_parquet_with_collected_statistics(
            Arc::clone(&store),
            "file.parquet",
            batch,
            &logical_file_schema,
        )
        .await;
        let mut file = PartitionedFile::new(
            "file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        assert_eq!(
            statistics.column_statistics[1].null_count,
            Precision::Exact(3),
            "the present `b` must collect as all NULL, so that it is \
             indistinguishable from the absent `b` in the test above"
        );
        file.statistics = Some(Arc::new(statistics));
        let table_schema_for_opener =
            TableSchemaBuilder::from(&logical_file_schema).build();

        let metrics = ExecutionPlanMetricsSet::new();
        let expr = col("a").eq(lit(1)).and(col("b").eq(lit(2)));
        let predicate = logical2physical(&expr, &logical_file_schema);
        let opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_table_schema(table_schema_for_opener)
            .with_projection_indices(&[0])
            .with_predicate(predicate)
            .with_row_group_stats_pruning(true)
            .with_metrics(metrics.clone())
            .build();
        let stream = open_file(&opener, file).await.unwrap();
        let (_, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_rows, 0);
        assert_eq!(
            pruned_row_groups_statistics(&metrics),
            1,
            "the all-NULL column is really in the file: the statistics do \
             prove the predicate unsatisfiable and must prune"
        );
        // Guard against the file schema drifting: `b` really is present.
        assert!(physical_schema.field_with_name("b").is_ok());
    }

    #[tokio::test]
    async fn test_prune_on_partition_value_and_data_value() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // Note: number 3 is missing!
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(4)])).unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "part=1/file.parquet", batch.clone()).await;

        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(
            "part=1/file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        file.partition_values = vec![ScalarValue::Int32(Some(1))];

        let table_schema = Arc::new(Schema::new(vec![
            Field::new("part", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));

        let table_schema_for_opener = TableSchemaBuilder::from(&file_schema)
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "part",
                DataType::Int32,
                false,
            ))])
            .build();
        let make_opener = |predicate| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema_for_opener.clone())
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .with_pushdown_filters(true) // note that this is true!
                .with_reorder_filters(true)
                .build()
        };

        // Filter should match the partition value and data value
        let expr = col("part").eq(lit(1)).or(col("a").eq(lit(1)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);

        // Filter should match the partition value but not the data value
        let expr = col("part").eq(lit(1)).or(col("a").eq(lit(3)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);

        // Filter should not match the partition value but match the data value
        let expr = col("part").eq(lit(2)).or(col("a").eq(lit(1)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 1);

        // Filter should not match the partition value or the data value
        let expr = col("part").eq(lit(2)).or(col("a").eq(lit(3)));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);
    }

    /// Test that if the filter is not a dynamic filter and we have no stats we don't do extra pruning work at the file level.
    #[tokio::test]
    async fn test_opener_pruning_skipped_on_static_filters() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "part=1/file.parquet", batch.clone()).await;

        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(
            "part=1/file.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );
        file.partition_values = vec![ScalarValue::Int32(Some(1))];
        file.statistics = Some(Arc::new(
            Statistics::default().add_column_statistics(
                ColumnStatistics::new_unknown()
                    .with_min_value(Precision::Exact(ScalarValue::Int32(Some(1))))
                    .with_max_value(Precision::Exact(ScalarValue::Int32(Some(3))))
                    .with_null_count(Precision::Exact(0)),
            ),
        ));

        let table_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("part", DataType::Int32, false),
        ]));

        let table_schema_for_opener = TableSchemaBuilder::from(&file_schema)
            .with_table_partition_cols(vec![Arc::new(Field::new(
                "part",
                DataType::Int32,
                false,
            ))])
            .build();
        let make_opener = |predicate| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema_for_opener.clone())
                .with_projection_indices(&[0])
                .with_predicate(predicate)
                .build()
        };

        // This filter could prune based on statistics, but since it's not dynamic it's not applied for pruning
        // (the assumption is this happened already at planning time)
        let expr = col("a").eq(lit(42));
        let predicate = logical2physical(&expr, &table_schema);
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);

        // If we make the filter dynamic, it should prune.
        // This allows dynamic filters to prune partitions/files even if they are populated late into execution.
        let predicate = make_dynamic_expr(logical2physical(&expr, &table_schema));
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);

        // If we have a filter that touches partition columns only and is dynamic, it should prune even if there are no stats.
        file.statistics = Some(Arc::new(Statistics::new_unknown(&file_schema)));
        let expr = col("part").eq(lit(2));
        let predicate = make_dynamic_expr(logical2physical(&expr, &table_schema));
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);

        // Similarly a filter that combines partition and data columns should prune even if there are no stats.
        let expr = col("part").eq(lit(2)).and(col("a").eq(lit(42)));
        let predicate = make_dynamic_expr(logical2physical(&expr, &table_schema));
        let opener = make_opener(predicate);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let (num_batches, num_rows) = count_batches_and_rows(stream).await;
        assert_eq!(num_batches, 0);
        assert_eq!(num_rows, 0);
    }

    #[tokio::test]
    async fn test_opener_prioritizes_partitioned_file_schema() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let batch = record_batch!(
            ("a", Int32, vec![Some(1), Some(2), Some(2)]),
            ("b", Float32, vec![Some(1.0), Some(2.0), None])
        )
        .unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "test.parquet", batch.clone()).await;

        let schema = batch.schema();
        let query_file = async |schema: SchemaRef| -> Result<(usize, usize)> {
            let file = PartitionedFile::new(
                "test.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            )
            .with_arrow_schema(schema.clone());

            let predicate = logical2physical(&col("a").eq(lit(1)), &schema);
            let opener = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_predicate(predicate)
                .build();

            let stream = open_file(&opener, file.clone()).await?;
            Ok(count_batches_and_rows(stream).await)
        };

        let (num_batches, num_rows) =
            query_file(schema.clone()).await.expect("query_file");
        assert_eq!(num_batches, 1);
        assert_eq!(num_rows, 3);

        let mismatching_schema = Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Float64, true),
        ]);
        assert_eq!(
            query_file(SchemaRef::new(mismatching_schema))
                .await
                .unwrap_err()
                .message(),
            "Arrow: Incompatible supplied Arrow schema: data type mismatch for field b: requested Float64 but found Float32"
        );
    }

    #[derive(Debug, Default)]
    struct EnumSchemaProvider(AtomicUsize);

    impl ParquetFileSchemaProvider for EnumSchemaProvider {
        fn schema(&self, parquet_schema: &SchemaDescriptor) -> Result<SchemaRef> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let schema = parquet_to_arrow_schema(parquet_schema, None)?;
            let DataType::Struct(fields) = schema.field(1).data_type() else {
                return internal_err!("expected a nested test schema");
            };
            let fields = fields
                .iter()
                .zip(parquet_schema.columns().iter().skip(1))
                .map(|(field, column)| {
                    if column.converted_type() == ConvertedType::ENUM {
                        Arc::new(field.as_ref().clone().with_data_type(DataType::Utf8))
                    } else {
                        Arc::clone(field)
                    }
                })
                .collect::<arrow::datatypes::Fields>();
            Ok(Arc::new(Schema::new(vec![
                schema.field(0).clone(),
                schema
                    .field(1)
                    .clone()
                    .with_data_type(DataType::Struct(fields)),
            ])))
        }
    }

    /// Write an ENUM beside raw bytes that are deliberately invalid UTF-8.
    async fn write_enum_file(
        store: &dyn ObjectStore,
        name: &str,
        extra_field: bool,
        props: WriterProperties,
    ) -> (PartitionedFile, SchemaRef) {
        let extra = if extra_field {
            "required int32 extra;"
        } else {
            ""
        };
        let schema = Arc::new(
            parse_message_type(&format!(
                "message test {{ required int32 id; required group nested {{
                required binary e (ENUM); required binary b; {extra}
            }} }}"
            ))
            .unwrap(),
        );
        let arrow_schema = EnumSchemaProvider::default()
            .schema(&SchemaDescriptor::new(Arc::clone(&schema)))
            .unwrap();
        let mut bytes = Vec::new();
        let mut writer =
            SerializedFileWriter::new(&mut bytes, schema, Arc::new(props)).unwrap();
        let mut row_group = writer.next_row_group().unwrap();
        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ParquetInt32Type>()
            .write_batch(&[1, 2, 3], None, None)
            .unwrap();
        column.close().unwrap();
        for values in [
            vec![
                ByteArray::from("a"),
                ByteArray::from("b"),
                ByteArray::from("c"),
            ],
            vec![ByteArray::from(vec![0xff, 0x00]); 3],
        ] {
            let mut column = row_group.next_column().unwrap().unwrap();
            column
                .typed::<ByteArrayType>()
                .write_batch(&values, None, None)
                .unwrap();
            column.close().unwrap();
        }
        if extra_field {
            let mut column = row_group.next_column().unwrap().unwrap();
            column
                .typed::<ParquetInt32Type>()
                .write_batch(&[10, 20, 30], None, None)
                .unwrap();
            column.close().unwrap();
        }
        row_group.close().unwrap();
        writer.close().unwrap();
        let path = Path::from(name);
        store.put(&path, bytes.into()).await.unwrap();
        (
            PartitionedFile::from(store.head(&path).await.unwrap()),
            arrow_schema,
        )
    }

    fn invalid_arrow_hint() -> parquet::file::properties::WriterPropertiesBuilder {
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "ARROW:schema".to_string(),
                "invalid schema".to_string(),
            )]))
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_row_count_limit(1)
            .set_write_batch_size(1)
    }

    #[tokio::test]
    async fn test_schema_provider_lazy_nested_scans() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let (file1, schema) = write_enum_file(
            store.as_ref(),
            "one.parquet",
            false,
            invalid_arrow_hint().build(),
        )
        .await;
        let (file2, _) = write_enum_file(
            store.as_ref(),
            "two.parquet",
            true,
            invalid_arrow_hint().build(),
        )
        .await;
        let cache: Arc<FileMetadataCache> = Arc::new(DefaultCache::new(1024 * 1024));
        let provider = Arc::new(EnumSchemaProvider::default());
        let source = ParquetSource::new(Arc::clone(&schema))
            .with_schema_provider(provider.clone())
            .with_parquet_file_reader_factory(Arc::new(
                CachedParquetFileReaderFactory::new(
                    Arc::clone(&store),
                    Arc::clone(&cache),
                ),
            ))
            .with_predicate(logical2physical(
                &get_field(col("nested"), "e").eq(lit("b")),
                &schema,
            ))
            .with_pushdown_filters(true)
            .with_enable_page_index(true)
            .with_batch_size(1024);
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::clone(&source),
        )
        .build();
        let morselizer = source
            .create_morselizer(Arc::clone(&store), &config, 0)
            .unwrap();
        assert_eq!(provider.0.load(Ordering::Relaxed), 0);
        for pass in 0..2 {
            for file in [&file1, &file2] {
                let batches = open_file(morselizer.as_ref(), file.clone())
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                let batch = arrow::compute::concat_batches(&schema, &batches).unwrap();
                assert_eq!(batch.num_rows(), 1);
                assert_eq!(batch.schema(), schema);
                let nested = batch.column(1).as_struct();
                let e = nested.column(0).as_string::<i32>();
                let b = nested.column(1).as_binary::<i32>();
                assert_eq!(e.value(0), "b");
                assert_eq!(b.value(0), &[0xff, 0x00]);
            }
            assert_eq!(provider.0.load(Ordering::Relaxed), (pass + 1) * 2);
        }
    }

    #[tokio::test]
    async fn test_schema_provider_preserves_metadata_and_precedence() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let (file, schema) = write_enum_file(
            store.as_ref(),
            "test.parquet",
            false,
            invalid_arrow_hint().build(),
        )
        .await;
        let cache: Arc<FileMetadataCache> = Arc::new(DefaultCache::new(1024 * 1024));
        let original = DFParquetMetadata::new(store.as_ref(), &file.object_meta)
            .with_file_metadata_cache(Some(Arc::clone(&cache)))
            .with_page_index_policy(Some(PageIndexPolicy::Optional))
            .fetch_metadata()
            .await
            .unwrap();
        assert!(
            original
                .page_index()
                .is_some_and(|page_index| page_index.is_complete())
        );
        let mut opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_parquet_file_reader_factory(Arc::new(
                CachedParquetFileReaderFactory::new(
                    Arc::clone(&store),
                    Arc::clone(&cache),
                ),
            ))
            .build();
        // The default scan still rejects an invalid advisory Arrow hint.
        assert!(
            opener
                .prepare_open_file(file.clone())
                .unwrap()
                .unwrap()
                .load()
                .await
                .unwrap()
                .prepare_filters()
                .is_err()
        );
        opener.schema_provider = Some(Arc::new(EnumSchemaProvider::default()));
        for _ in 0..2 {
            let loaded = opener
                .prepare_open_file(file.clone())
                .unwrap()
                .unwrap()
                .load()
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&original, &loaded.metadata));
            let prepared = loaded.prepare_filters().unwrap();
            assert_eq!(prepared.loaded.reader_metadata.schema(), &schema);
            assert!(Arc::ptr_eq(
                &original,
                prepared.loaded.reader_metadata.metadata()
            ));
        }
        let cached = cache.get(&file.object_meta.location).unwrap();
        let cached = cached
            .file_metadata
            .as_any()
            .downcast_ref::<CachedParquetMetaData>()
            .unwrap();
        assert!(Arc::ptr_eq(&original, cached.parquet_metadata()));

        #[derive(Debug)]
        struct RejectSchema;
        impl ParquetFileSchemaProvider for RejectSchema {
            fn schema(&self, _: &SchemaDescriptor) -> Result<SchemaRef> {
                exec_err!("schema policy rejected file")
            }
        }
        opener.schema_provider = Some(Arc::new(RejectSchema));
        let err = opener
            .prepare_open_file(file.clone())
            .unwrap()
            .unwrap()
            .load()
            .await
            .err()
            .unwrap();
        assert_contains!(err.to_string(), "schema policy rejected file");
        // Explicit schemas skip the provider, but still undergo Arrow validation.
        let loaded = opener
            .prepare_open_file(file.clone().with_arrow_schema(Arc::clone(&schema)))
            .unwrap()
            .unwrap()
            .load()
            .await
            .unwrap();
        let prepared = loaded.prepare_filters().unwrap();
        assert_eq!(prepared.loaded.reader_metadata.schema(), &schema);
        let incompatible = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Float64, false),
            schema.field(1).clone(),
        ]));
        let err = opener
            .prepare_open_file(file.clone().with_arrow_schema(Arc::clone(&incompatible)))
            .unwrap()
            .unwrap()
            .load()
            .await
            .unwrap()
            .prepare_filters()
            .err()
            .unwrap();
        assert_contains!(err.to_string(), "Incompatible supplied Arrow schema");

        #[derive(Debug)]
        struct FixedSchema(SchemaRef);
        impl ParquetFileSchemaProvider for FixedSchema {
            fn schema(&self, _: &SchemaDescriptor) -> Result<SchemaRef> {
                Ok(Arc::clone(&self.0))
            }
        }
        opener.schema_provider = Some(Arc::new(FixedSchema(incompatible)));
        let err = opener
            .prepare_open_file(file)
            .unwrap()
            .unwrap()
            .load()
            .await
            .unwrap()
            .prepare_filters()
            .err()
            .unwrap();
        assert_contains!(err.to_string(), "Incompatible supplied Arrow schema");
    }

    #[cfg(feature = "parquet_encryption")]
    #[tokio::test]
    async fn test_schema_provider_encrypted_scan() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let footer_key = b"0123456789012345".to_vec();
        let column_key = b"1234567890123450".to_vec();
        for plaintext_footer in [false, true] {
            let encrypt = FileEncryptionProperties::builder(footer_key.clone())
                .with_plaintext_footer(plaintext_footer)
                .with_column_key("nested.e", column_key.clone())
                .build()
                .unwrap();
            let decrypt = FileDecryptionProperties::builder(footer_key.clone())
                .with_column_key("nested.e", column_key.clone())
                .build()
                .unwrap();
            let (file, schema) = write_enum_file(
                store.as_ref(),
                "encrypted.parquet",
                false,
                invalid_arrow_hint()
                    .with_file_encryption_properties(encrypt)
                    .build(),
            )
            .await;
            let cache: Arc<FileMetadataCache> = Arc::new(DefaultCache::new(1024 * 1024));
            let mut opener = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_predicate(logical2physical(&col("id").eq(lit(2i32)), &schema))
                .with_pushdown_filters(true)
                .with_enable_page_index(true)
                .with_parquet_file_reader_factory(Arc::new(
                    CachedParquetFileReaderFactory::new(
                        Arc::clone(&store),
                        Arc::clone(&cache),
                    ),
                ))
                .build();
            opener.file_decryption_properties = Some(decrypt);
            opener.schema_provider = Some(Arc::new(EnumSchemaProvider::default()));
            let batches = open_file(&opener, file.clone())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let batch = arrow::compute::concat_batches(&schema, &batches).unwrap();
            assert_eq!(batch.num_rows(), 1);
            let nested = batch.column(1).as_struct();
            assert_eq!(nested.column(0).as_string::<i32>().value(0), "b");
            let page_pruning = opener
                .metrics
                .clone_inner()
                .sum_by_name("page_index_rows_pruned")
                .unwrap();
            let MetricValue::PruningMetrics {
                pruning_metrics, ..
            } = page_pruning
            else {
                panic!("expected page pruning metrics");
            };
            assert_eq!(pruning_metrics.pruned(), 2);
            assert!(
                cache.get(&file.object_meta.location).is_none(),
                "encrypted metadata must not enter the shared cache"
            );
        }
    }

    #[tokio::test]
    async fn test_reverse_scan_row_groups() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // Create multiple batches to ensure multiple row groups
        let batch1 =
            record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let batch2 =
            record_batch!(("a", Int32, vec![Some(4), Some(5), Some(6)])).unwrap();
        let batch3 =
            record_batch!(("a", Int32, vec![Some(7), Some(8), Some(9)])).unwrap();

        // Write parquet file with multiple row groups
        // Force small row groups by setting max_row_group_size
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(3)) // Force each batch into its own row group
            .build();

        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch1.clone(), batch2, batch3],
            Some(props),
        )
        .await;

        let schema = batch1.schema();
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );

        let make_opener = |reverse_scan: bool| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_reverse_row_groups(reverse_scan)
                .build()
        };

        // Test normal scan (forward)
        let opener = make_opener(false);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let forward_values = collect_int32_values(stream).await;

        // Test reverse scan
        let opener = make_opener(true);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let reverse_values = collect_int32_values(stream).await;

        // The forward scan should return data in the order written
        assert_eq!(forward_values, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);

        // With reverse scan, row groups are reversed, so we expect:
        // Row group 3 (7,8,9), then row group 2 (4,5,6), then row group 1 (1,2,3)
        assert_eq!(reverse_values, vec![7, 8, 9, 4, 5, 6, 1, 2, 3]);
    }

    #[tokio::test]
    async fn test_reverse_scan_single_row_group() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // Create a single batch (single row group)
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_parquet(Arc::clone(&store), "test.parquet", batch.clone()).await;

        let schema = batch.schema();
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_size).unwrap(),
        );

        let make_opener = |reverse_scan: bool| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_reverse_row_groups(reverse_scan)
                .build()
        };

        // With a single row group, forward and reverse should be the same
        // (only the row group order is reversed, not the rows within)
        let opener_forward = make_opener(false);
        let stream_forward = open_file(&opener_forward, file.clone()).await.unwrap();
        let (batches_forward, _) = count_batches_and_rows(stream_forward).await;

        let opener_reverse = make_opener(true);
        let stream_reverse = open_file(&opener_reverse, file).await.unwrap();
        let (batches_reverse, _) = count_batches_and_rows(stream_reverse).await;

        // Both should have the same number of batches since there's only one row group
        assert_eq!(batches_forward, batches_reverse);
    }

    #[tokio::test]
    async fn test_dynamic_pruning_preserves_external_row_selection() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        // After RG0, tighten the dynamic filter to a < 50. RG1 can then be
        // pruned, but RG2 survives and must retain its external selection.
        let batch = record_batch!((
            "a",
            Int32,
            vec![0, 1, 2, 3, 100, 101, 102, 103, 10, 11, 12, 13]
        ))
        .unwrap();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(
                WriterProperties::builder()
                    .set_max_row_group_row_count(Some(4))
                    .build(),
            ),
        )
        .await;
        let file = PartitionedFile::new("test.parquet".to_string(), data_len as u64);

        for selection in [
            None,
            Some(RowSelection::from(vec![
                RowSelector::select(1),
                RowSelector::skip(1),
                RowSelector::select(1),
                RowSelector::skip(1),
            ])),
            Some(RowSelection::from(BooleanBuffer::from(vec![
                true, false, true, false,
            ]))),
        ] {
            let has_selection = selection.is_some();
            let mut file = file.clone();
            if let Some(selection) = selection {
                file = file.with_extension(ParquetAccessPlan::new(vec![
                    RowGroupAccess::Scan,
                    RowGroupAccess::Scan,
                    RowGroupAccess::Selection(selection),
                ]));
            }
            let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
                vec![Arc::new(Column::new("a", 0))],
                logical2physical(&col("a").lt(lit(200i32)), &schema),
            ));
            let metrics = ExecutionPlanMetricsSet::new();
            let opener = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_predicate(Arc::clone(&dynamic) as Arc<dyn PhysicalExpr>)
                .with_row_group_stats_pruning(true)
                .with_preserve_order(true)
                .with_metrics(metrics.clone())
                .build();
            let mut stream = open_file(&opener, file).await.unwrap();
            let first = stream.next().await.unwrap().unwrap();
            assert_eq!(
                first
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .as_ref(),
                &[0, 1, 2, 3]
            );
            dynamic
                .update(logical2physical(&col("a").lt(lit(50i32)), &schema))
                .unwrap();

            // Apply the final predicate as the consumer would. RG2's unselected
            // rows also satisfy this predicate and must never reach the consumer.
            let remaining: Vec<i32> = collect_int32_values(stream)
                .await
                .into_iter()
                .filter(|&value| value < 50)
                .collect();
            if has_selection {
                // Replacing RG2's selection with None would also return 11/13,
                // which satisfy the predicate but not the external selection.
                assert_eq!(remaining, vec![10, 12]);
            } else {
                assert_eq!(remaining, vec![10, 11, 12, 13]);
            }
            // Prove the late update exercises runtime pruning rather than only
            // the per-row filter.
            assert_eq!(
                counter_metric_value(&metrics, "row_groups_pruned_dynamic_filter"),
                1
            );
        }
    }

    #[tokio::test]
    async fn test_reverse_scan_with_row_selection() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // Create 3 batches with DIFFERENT selection patterns
        let batch1 =
            record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3), Some(4)]))
                .unwrap(); // 4 rows
        let batch2 =
            record_batch!(("a", Int32, vec![Some(5), Some(6), Some(7), Some(8)]))
                .unwrap(); // 4 rows
        let batch3 =
            record_batch!(("a", Int32, vec![Some(9), Some(10), Some(11), Some(12)]))
                .unwrap(); // 4 rows

        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(4))
            .build();

        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch1.clone(), batch2, batch3],
            Some(props),
        )
        .await;

        let schema = batch1.schema();

        let mut access_plan = ParquetAccessPlan::new_all(3);
        // Row group 0: skip first 2, select last 2 (should get: 3, 4)
        access_plan.scan_selection(
            0,
            RowSelection::from(vec![RowSelector::skip(2), RowSelector::select(2)]),
        );
        // Row group 1: select all (should get: 5, 6, 7, 8)
        // Row group 2: select first 2, skip last 2 (should get: 9, 10)
        access_plan.scan_selection(
            2,
            RowSelection::from(vec![RowSelector::select(2), RowSelector::skip(2)]),
        );

        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        )
        .with_extension(access_plan);

        let make_opener = |reverse_scan: bool| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_reverse_row_groups(reverse_scan)
                .build()
        };

        // Forward scan: RG0(3,4), RG1(5,6,7,8), RG2(9,10)
        let opener = make_opener(false);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let forward_values = collect_int32_values(stream).await;

        // Forward scan should produce: RG0(3,4), RG1(5,6,7,8), RG2(9,10)
        assert_eq!(
            forward_values,
            vec![3, 4, 5, 6, 7, 8, 9, 10],
            "Forward scan should select correct rows based on RowSelection"
        );

        // Reverse scan
        // CORRECT behavior: reverse row groups AND their corresponding selections
        // - RG2 is read first, WITH RG2's selection (select 2, skip 2) -> 9, 10
        // - RG1 is read second, WITH RG1's selection (select all) -> 5, 6, 7, 8
        // - RG0 is read third, WITH RG0's selection (skip 2, select 2) -> 3, 4
        let opener = make_opener(true);
        let stream = open_file(&opener, file).await.unwrap();
        let reverse_values = collect_int32_values(stream).await;

        // Correct expected result: row groups reversed but each keeps its own selection
        // RG2 with its selection (9,10), RG1 with its selection (5,6,7,8), RG0 with its selection (3,4)
        assert_eq!(
            reverse_values,
            vec![9, 10, 5, 6, 7, 8, 3, 4],
            "Reverse scan should reverse row group order while maintaining correct RowSelection for each group"
        );
    }

    #[tokio::test]
    async fn test_reverse_scan_with_non_contiguous_row_groups() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // Create 4 batches (4 row groups)
        let batch0 = record_batch!(("a", Int32, vec![Some(1), Some(2)])).unwrap();
        let batch1 = record_batch!(("a", Int32, vec![Some(3), Some(4)])).unwrap();
        let batch2 = record_batch!(("a", Int32, vec![Some(5), Some(6)])).unwrap();
        let batch3 = record_batch!(("a", Int32, vec![Some(7), Some(8)])).unwrap();

        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();

        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch0.clone(), batch1, batch2, batch3],
            Some(props),
        )
        .await;

        let schema = batch0.schema();

        // KEY: Skip RG1 (non-contiguous!)
        // Only scan row groups: [0, 2, 3]
        let mut access_plan = ParquetAccessPlan::new(vec![
            RowGroupAccess::Scan, // RG0
            RowGroupAccess::Skip, // RG1 - SKIPPED!
            RowGroupAccess::Scan, // RG2
            RowGroupAccess::Scan, // RG3
        ]);

        // Add RowSelection for each scanned row group
        // RG0: select first row (1), skip second (2)
        access_plan.scan_selection(
            0,
            RowSelection::from(vec![RowSelector::select(1), RowSelector::skip(1)]),
        );
        // RG1: skipped, no selection needed
        // RG2: select first row (5), skip second (6)
        access_plan.scan_selection(
            2,
            RowSelection::from(vec![RowSelector::select(1), RowSelector::skip(1)]),
        );
        // RG3: select first row (7), skip second (8)
        access_plan.scan_selection(
            3,
            RowSelection::from(vec![RowSelector::select(1), RowSelector::skip(1)]),
        );

        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        )
        .with_extension(access_plan);

        let make_opener = |reverse_scan: bool| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_reverse_row_groups(reverse_scan)
                .build()
        };

        // Forward scan: RG0(1), RG2(5), RG3(7)
        // Note: RG1 is completely skipped
        let opener = make_opener(false);
        let stream = open_file(&opener, file.clone()).await.unwrap();
        let forward_values = collect_int32_values(stream).await;

        assert_eq!(
            forward_values,
            vec![1, 5, 7],
            "Forward scan with non-contiguous row groups"
        );

        // Reverse scan: RG3(7), RG2(5), RG0(1)
        // WITHOUT the bug fix, this would return WRONG values
        // because the RowSelection would be incorrectly mapped
        let opener = make_opener(true);
        let stream = open_file(&opener, file).await.unwrap();
        let reverse_values = collect_int32_values(stream).await;

        assert_eq!(
            reverse_values,
            vec![7, 5, 1],
            "Reverse scan with non-contiguous row groups should correctly map RowSelection"
        );
    }

    /// Test that page pruning predicates are only built and applied when `enable_page_index` is true.
    ///
    /// The file has a single row group with 10 pages (10 rows each, values 1..100).
    /// With page index enabled, pages whose max value <= 90 are pruned, returning only
    /// the last page (rows 91..100). With page index disabled, all 100 rows are returned
    /// since neither pushdown nor row-group pruning is active.
    #[tokio::test]
    async fn test_page_pruning_predicate_respects_enable_page_index() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        // 100 rows with values 1..=100, written as a single row group with 10 rows per page
        let values: Vec<i32> = (1..=100).collect();
        let batch = record_batch!((
            "a",
            Int32,
            values.iter().map(|v| Some(*v)).collect::<Vec<_>>()
        ))
        .unwrap();
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let schema = batch.schema();
        let data_size = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;

        let file = PartitionedFile::new("test.parquet".to_string(), data_size as u64);

        // predicate: a > 90 — should allow page index to prune first 9 pages
        let predicate = logical2physical(&col("a").gt(lit(90i32)), &schema);

        let make_morselizer = |enable_page_index| {
            ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_predicate(Arc::clone(&predicate))
                .with_enable_page_index(enable_page_index)
                // disable pushdown and row-group pruning so the only pruning path is page index
                .with_pushdown_filters(false)
                .with_row_group_stats_pruning(false)
                .build()
        };
        let (_, rows_with_page_index) = count_batches_and_rows(
            open_file(&make_morselizer(true), file.clone())
                .await
                .unwrap(),
        )
        .await;
        let (_, rows_without_page_index) = count_batches_and_rows(
            open_file(&make_morselizer(false), file).await.unwrap(),
        )
        .await;

        assert_eq!(
            rows_with_page_index, 10,
            "page index should prune 9 of 10 pages"
        );
        assert_eq!(
            rows_without_page_index, 100,
            "without page index all rows are returned"
        );
    }

    #[tokio::test]
    async fn fully_matched_row_groups_skip_bloom_filter_reads() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batches = vec![
            record_batch!(("a", Int32, vec![1, 1, 1])).unwrap(),
            record_batch!(("a", Int32, vec![0, 1, 2])).unwrap(),
        ];
        let schema = batches[0].schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(3))
            .set_bloom_filter_enabled(true)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();
        let data_size = write_parquet_batches(
            Arc::clone(&store),
            "bloom.parquet",
            batches,
            Some(props),
        )
        .await;
        let file = PartitionedFile::new("bloom.parquet".to_string(), data_size as u64);
        let predicate = logical2physical(&col("a").eq(lit(1)), &schema);

        let mut bloom_bytes = Vec::new();
        for stats_pruning in [false, true] {
            let metrics = ExecutionPlanMetricsSet::new();
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_predicate(Arc::clone(&predicate))
                .with_pushdown_filters(true)
                .with_row_group_stats_pruning(stats_pruning)
                .with_enable_bloom_filter(true)
                .with_metrics(metrics.clone())
                .build();
            let stream = open_file(&morselizer, file.clone()).await.unwrap();
            // The decoder has not been polled yet, so only Bloom filter reads
            // contribute to this metric.
            bloom_bytes.push(counter_metric_value(&metrics, "bytes_scanned"));
            assert_eq!(collect_int32_values(stream).await, vec![1, 1, 1, 1]);
            let (pruned, matched) = bloom_filter_pruning_metrics(&metrics);
            assert_eq!(pruned, 0);
            if stats_pruning {
                // [1,1,1] is fully matched by statistics and skips Bloom.
                // [0,1,2] still evaluates Bloom for `a = 1` and cannot prune.
                assert_eq!(matched, 1);
            } else {
                // Statistics pruning is off, so both row groups evaluate Bloom.
                assert_eq!(matched, 2);
            }
        }
        assert!(bloom_bytes[1] > 0, "partial row group needs Bloom I/O");
        assert!(
            bloom_bytes[1] < bloom_bytes[0],
            "fully matched row group should not load Bloom filters: {bloom_bytes:?}"
        );

        let all_matched = record_batch!(("a", Int32, vec![1, 1, 1])).unwrap();
        let data_size = write_parquet_batches(
            Arc::clone(&store),
            "all-matched.parquet",
            vec![all_matched],
            Some(
                WriterProperties::builder()
                    .set_bloom_filter_enabled(true)
                    .set_statistics_enabled(EnabledStatistics::Chunk)
                    .build(),
            ),
        )
        .await;
        let metrics = ExecutionPlanMetricsSet::new();
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(predicate)
            .with_pushdown_filters(true)
            .with_row_group_stats_pruning(true)
            .with_enable_bloom_filter(true)
            .with_metrics(metrics.clone())
            .build();
        let stream = open_file(
            &morselizer,
            PartitionedFile::new("all-matched.parquet".to_string(), data_size as u64),
        )
        .await
        .unwrap();
        assert_eq!(counter_metric_value(&metrics, "bytes_scanned"), 0);
        assert_eq!(collect_int32_values(stream).await, vec![1, 1, 1]);
        let (pruned, matched) = bloom_filter_pruning_metrics(&metrics);
        // Bloom reads and evaluation are skipped for an entirely fully matched file.
        assert_eq!(pruned, 0);
        assert_eq!(matched, 0);
    }

    #[test]
    fn should_load_page_index_with_row_selection() {
        let mut plan = ParquetAccessPlan::new_all(1);
        plan.scan_selection(
            0,
            RowSelection::from(vec![RowSelector::skip(9), RowSelector::select(1)]),
        );
        // Offset indexes alone suffice, even without column statistics.
        let metadata = page_index_metadata(&[("a", true)], 1);
        let row_group = metadata.row_group(0).clone();
        let column = row_group
            .column(0)
            .clone()
            .into_builder()
            .set_column_index_offset(None)
            .set_column_index_length(None)
            .build()
            .unwrap();
        let row_group = row_group
            .into_builder()
            .set_column_metadata(vec![column])
            .build()
            .unwrap();
        let metadata = metadata
            .into_builder()
            .set_row_groups(vec![row_group])
            .build();
        assert!(should_load_page_index(metadata.clone(), None, plan.clone()));

        plan.mark_fully_matched(0);
        assert!(should_load_page_index(
            metadata.clone(),
            Some(col("a").is_not_null()),
            plan.clone(),
        ));
        assert!(!should_load_page_index(
            page_index_metadata(&[("a", false)], 1),
            None,
            plan.clone(),
        ));
        let all_skipped = ParquetAccessPlan::new(vec![RowGroupAccess::Selection(
            RowSelection::from(vec![RowSelector::skip(10)]),
        )]);
        assert!(!should_load_page_index(metadata.clone(), None, all_skipped,));
        plan.skip(0);
        assert!(!should_load_page_index(metadata.clone(), None, plan));

        let plan = ParquetAccessPlan::new(vec![RowGroupAccess::Selection(
            RowSelection::from(vec![RowSelector::select(10)]),
        )]);
        assert!(!should_load_page_index(metadata.clone(), None, plan));

        // Exercise both representations, including empty and uniform selections.
        for bits in [
            vec![],
            vec![true; 10],
            vec![false; 10],
            vec![true, false],
            vec![false, true],
            vec![true, false, true, false],
        ] {
            let expected = bits.contains(&true) && bits.contains(&false);
            let selectors = RowSelection::from(
                bits.iter()
                    .map(|&selected| {
                        if selected {
                            RowSelector::select(1)
                        } else {
                            RowSelector::skip(1)
                        }
                    })
                    .collect::<Vec<_>>(),
            );
            let mask = RowSelection::from_boolean_buffer(BooleanBuffer::from(bits));
            for selection in [selectors, mask] {
                let plan =
                    ParquetAccessPlan::new(vec![RowGroupAccess::Selection(selection)]);
                assert_eq!(
                    should_load_page_index(metadata.clone(), None, plan),
                    expected,
                );
            }
        }
    }

    #[test]
    fn should_load_page_index_with_row_selection_checks_projection() {
        let metadata = page_index_metadata(&[("a", false), ("b", true)], 1);
        let plan = ParquetAccessPlan::new(vec![RowGroupAccess::Selection(
            RowSelection::from(vec![RowSelector::skip(9), RowSelector::select(1)]),
        )]);
        for (projection, expected) in [
            (vec![0], false),
            (vec![1], true),
            (vec![0, 1], true),
            (vec![], false),
        ] {
            assert_eq!(
                should_load_page_index_with_projection(
                    metadata.clone(),
                    None,
                    plan.clone(),
                    Some(&projection),
                ),
                expected,
            );
        }
        for projection in [vec![0], vec![1], vec![0, 1], vec![]] {
            assert_eq!(
                should_load_page_index_with_projection(
                    page_index_metadata(&[("a", true), ("b", true)], 1),
                    None,
                    plan.clone(),
                    Some(&projection),
                ),
                !projection.is_empty(),
            );
        }
        // A missing index in a skipped row group does not prevent loading.
        let mixed_metadata = page_index_metadata(&[("a", true)], 1)
            .into_builder()
            .set_row_groups(vec![
                page_index_metadata(&[("a", true)], 1).row_group(0).clone(),
                page_index_metadata(&[("a", false)], 1).row_group(0).clone(),
            ])
            .build();
        let mixed_plan =
            ParquetAccessPlan::new(vec![plan.inner()[0].clone(), RowGroupAccess::Skip]);
        assert!(should_load_page_index(
            mixed_metadata.clone(),
            None,
            mixed_plan
        ));
        // An index in a skipped or fully scanned row group does not help the
        // partially selected row group that lacks an index.
        for access in [RowGroupAccess::Skip, RowGroupAccess::Scan] {
            let mixed_plan =
                ParquetAccessPlan::new(vec![access, plan.inner()[0].clone()]);
            assert!(!should_load_page_index(
                mixed_metadata.clone(),
                None,
                mixed_plan
            ));
        }
        // Projection restriction applies only to the external-selection path.
        assert!(should_load_page_index_with_projection(
            metadata,
            Some(col("b").gt(lit(5i32))),
            plan,
            Some(&[0]),
        ));
    }

    #[tokio::test]
    async fn test_load_page_index_policies_and_cached_offset_index() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(("a", Int32, [1, 2, 3])).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let metrics = ExecutionPlanMetricsSet::new();
        let opener = ParquetMorselizerBuilder::new()
            .with_store(store)
            .with_schema(schema)
            .with_metrics(metrics.clone())
            .build();
        let file = PartitionedFile::new("test.parquet".to_string(), data_len as u64);
        let mut loaded = opener
            .prepare_open_file(file)
            .unwrap()
            .unwrap()
            .load()
            .await
            .unwrap();
        let options = loaded
            .options
            .clone()
            .with_column_index_policy(PageIndexPolicy::Skip)
            .with_offset_index_policy(PageIndexPolicy::Optional);
        let metadata = load_page_index(
            ArrowReaderMetadata::try_new(loaded.metadata, loaded.options).unwrap(),
            &mut loaded.prepared.async_file_reader,
            options.clone(),
            all_page_index_masks(),
            data_len as u64,
        )
        .await
        .unwrap();
        let page_index = metadata.metadata().page_index().unwrap();
        assert!(page_index.has_offset_indexes());
        assert!(!page_index.has_column_indexes());
        let bytes_scanned = counter_metric_value(&metrics, "bytes_scanned");
        let cached = load_page_index(
            metadata.clone(),
            &mut loaded.prepared.async_file_reader,
            options.clone(),
            all_page_index_masks(),
            data_len as u64,
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(metadata.metadata(), cached.metadata()));
        assert_eq!(
            counter_metric_value(&metrics, "bytes_scanned"),
            bytes_scanned
        );

        // A later predicate scan must still load the missing column index.
        let metadata = load_page_index(
            cached,
            &mut loaded.prepared.async_file_reader,
            options.with_column_index_policy(PageIndexPolicy::Optional),
            all_page_index_masks(),
            data_len as u64,
        )
        .await
        .unwrap();
        let page_index = metadata.metadata().page_index().unwrap();
        assert!(page_index.has_offset_indexes());
        assert!(page_index.has_column_indexes());
        assert!(counter_metric_value(&metrics, "bytes_scanned") > bytes_scanned);
    }

    fn all_page_index_masks() -> PageIndexMasks {
        PageIndexMasks {
            column_index: ColumnChunkMask::all(),
            offset_index: ColumnChunkMask::all(),
        }
    }

    #[tokio::test]
    async fn test_page_index_with_external_row_selection() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<i32> = (0..10_000).collect();
        let output_values: Vec<i32> = (10_000..20_000).collect();
        let batch = record_batch!(
            ("a", Int32, values.clone()),
            ("b", Int32, output_values.clone())
        )
        .unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_data_page_row_count_limit(100)
            .set_write_batch_size(100)
            .build();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let mut plan = ParquetAccessPlan::new_all(1);
        plan.scan_selection(
            0,
            RowSelection::from(vec![RowSelector::skip(9_900), RowSelector::select(100)]),
        );
        let file = PartitionedFile::new("test.parquet".to_string(), data_len as u64)
            .with_extension(plan);

        // Both no predicate and a predicate matching the entire row group must
        // still use the external selection to avoid reading unrelated pages.
        for fully_matched_predicate in [false, true] {
            let mut bytes_scanned = Vec::new();
            for enabled in [false, true] {
                let metrics = ExecutionPlanMetricsSet::new();
                let mut builder = ParquetMorselizerBuilder::new()
                    .with_store(Arc::clone(&store))
                    .with_schema(Arc::clone(&schema))
                    .with_projection_indices(&[0])
                    .with_enable_page_index(enabled)
                    .with_row_group_stats_pruning(true)
                    .with_pushdown_filters(false)
                    .with_metrics(metrics.clone());
                if fully_matched_predicate {
                    builder = builder.with_predicate(logical2physical(
                        &col("a").gt_eq(lit(0i32)),
                        &schema,
                    ));
                }
                let result = collect_int32_values(
                    open_file(&builder.build(), file.clone()).await.unwrap(),
                )
                .await;
                assert_eq!(result, values[9_900..]);
                bytes_scanned.push(counter_metric_value(&metrics, "bytes_scanned"));
            }
            // The offset index serves the selection with page pruning off too.
            assert!(
                bytes_scanned.iter().all(|&bytes| bytes * 10 < data_len),
                "offset indexes should reduce I/O: {bytes_scanned:?} of {data_len}"
            );
        }
        // Filter columns still read pages when the output projection is empty.
        // Filter-only columns must trigger index loading, but must not leak
        // into the output projection when the cached plans are reused.
        for projection in [vec![], vec![1]] {
            let mut bytes_scanned = Vec::new();
            for enabled in [false, true] {
                let metrics = ExecutionPlanMetricsSet::new();
                let opener = ParquetMorselizerBuilder::new()
                    .with_store(Arc::clone(&store))
                    .with_schema(Arc::clone(&schema))
                    .with_projection_indices(&projection)
                    .with_pushdown_filters(true)
                    .with_enable_page_index(enabled)
                    .with_predicate(logical2physical(
                        &col("a").gt_eq(lit(9950i32)),
                        &schema,
                    ))
                    .with_metrics(metrics.clone())
                    .build();
                let batches = open_file(&opener, file.clone())
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                assert_eq!(
                    batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                    50
                );
                assert!(
                    batches
                        .iter()
                        .all(|batch| batch.num_columns() == projection.len())
                );
                if !projection.is_empty() {
                    let result: Vec<i32> = batches
                        .iter()
                        .flat_map(|batch| {
                            assert_eq!(batch.schema().field(0).name(), "b");
                            batch
                                .column(0)
                                .as_primitive::<Int32Type>()
                                .values()
                                .iter()
                                .copied()
                        })
                        .collect();
                    assert_eq!(result, output_values[9950..]);
                }
                bytes_scanned.push(counter_metric_value(&metrics, "bytes_scanned"));
            }
            assert!(
                bytes_scanned.iter().all(|&bytes| bytes * 10 < data_len),
                "{bytes_scanned:?} of {data_len}"
            );
        }
    }

    #[test]
    fn should_load_page_index_without_predicate() {
        assert!(!should_load_page_index(
            page_index_metadata(&[("a", true)], 2),
            None,
            ParquetAccessPlan::new_all(2),
        ));
    }

    #[test]
    fn should_load_page_index_when_surviving_row_groups_not_fully_matched() {
        assert!(should_load_page_index(
            page_index_metadata(&[("a", true)], 2),
            Some(col("a").gt(lit(50i32))),
            ParquetAccessPlan::new_all(2),
        ));
    }

    #[test]
    fn should_load_page_index_when_all_surviving_row_groups_fully_matched() {
        let mut plan = ParquetAccessPlan::new_all(1);
        plan.mark_fully_matched(0);
        assert!(!should_load_page_index(
            page_index_metadata(&[("a", true)], 1),
            Some(col("a").is_not_null()),
            plan,
        ));
    }

    #[tokio::test]
    async fn test_page_index_skipped_when_row_groups_fully_matched() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<i32> = (1..=100).collect();
        let batch = record_batch!((
            "a",
            Int32,
            values.iter().map(|v| Some(*v)).collect::<Vec<_>>()
        ))
        .unwrap();
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );
        let predicate = logical2physical(&col("a").gt(lit(0i32)), &schema);
        let metrics = ExecutionPlanMetricsSet::new();

        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(Arc::clone(&predicate))
            .with_enable_page_index(true)
            .with_row_group_stats_pruning(true)
            .with_pushdown_filters(false)
            .with_metrics(metrics.clone())
            .build();

        let (_, rows) =
            count_batches_and_rows(open_file(&morselizer, file).await.unwrap()).await;
        assert_eq!(rows, 100);
        assert_eq!(counter_metric_value(&metrics, "page_index_load_skipped"), 1);
    }

    #[tokio::test]
    async fn test_page_index_skipped_with_cached_reader_factory() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let metadata_cache: Arc<FileMetadataCache> =
            Arc::new(DefaultCache::<Path, CachedFileMetadataEntry>::new(
                64 * 1024 * 1024,
            ));
        let values: Vec<i32> = (1..=100).collect();
        let batch = record_batch!((
            "a",
            Int32,
            values.iter().map(|v| Some(*v)).collect::<Vec<_>>()
        ))
        .unwrap();
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );
        let predicate = logical2physical(&col("a").gt(lit(0i32)), &schema);
        let metrics = ExecutionPlanMetricsSet::new();

        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(Arc::clone(&predicate))
            .with_enable_page_index(true)
            .with_row_group_stats_pruning(true)
            .with_pushdown_filters(false)
            .with_metrics(metrics.clone())
            .with_parquet_file_reader_factory(Arc::new(
                CachedParquetFileReaderFactory::new(
                    Arc::clone(&store),
                    Arc::clone(&metadata_cache),
                ),
            ))
            .build();

        let (_, rows) =
            count_batches_and_rows(open_file(&morselizer, file).await.unwrap()).await;
        assert_eq!(rows, 100);
        assert_eq!(counter_metric_value(&metrics, "page_index_load_skipped"), 1);

        let cached = metadata_cache
            .get(&Path::from("test.parquet"))
            .expect("metadata cache should contain the file");
        let extra_info = cached.file_metadata.extra_info();
        let page_index_cached = extra_info.get("page_index").map(String::as_str);
        assert_eq!(
            page_index_cached,
            Some("false"),
            "cached metadata should not include page index when opener skips it"
        );
    }

    #[tokio::test]
    async fn test_page_index_loaded_when_not_fully_matched() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let values: Vec<i32> = (1..=100).collect();
        let batch = record_batch!((
            "a",
            Int32,
            values.iter().map(|v| Some(*v)).collect::<Vec<_>>()
        ))
        .unwrap();
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );
        let predicate = logical2physical(&col("a").gt(lit(90i32)), &schema);
        let metrics = ExecutionPlanMetricsSet::new();

        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_predicate(Arc::clone(&predicate))
            .with_enable_page_index(true)
            .with_pushdown_filters(false)
            .with_row_group_stats_pruning(false)
            .with_metrics(metrics.clone())
            .build();

        let (_, rows) =
            count_batches_and_rows(open_file(&morselizer, file).await.unwrap()).await;
        assert_eq!(rows, 10);
        assert_eq!(counter_metric_value(&metrics, "page_index_load_skipped"), 0);
    }

    #[tokio::test]
    async fn test_page_index_loaded_for_row_selection() {
        use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
        use parquet::file::properties::WriterProperties;

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch =
            record_batch!(("a", Int32, (0..100_000).map(Some).collect::<Vec<_>>()))
                .unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(1_000)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let read = |access: RowGroupAccess| {
            let metrics = ExecutionPlanMetricsSet::new();
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                // Off: the offset index serves the selection all the same.
                .with_enable_page_index(false)
                .with_metrics(metrics.clone())
                .build();
            let file = PartitionedFile::new(
                "test.parquet".to_string(),
                u64::try_from(data_len).unwrap(),
            )
            .with_extension(ParquetAccessPlan::new(vec![access]));
            async move {
                let stream = open_file(&morselizer, file).await.unwrap();
                let values = collect_int32_values(stream).await;
                (values, counter_metric_value(&metrics, "bytes_scanned"))
            }
        };

        let (values, whole) = read(RowGroupAccess::Scan).await;
        assert_eq!(values.len(), 100_000);
        // A few of the row group's pages, which the page index locates.
        let selection = RowSelection::from(vec![
            RowSelector::skip(50_000),
            RowSelector::select(2_000),
            RowSelector::skip(48_000),
        ]);
        let (values, selected) = read(RowGroupAccess::Selection(selection)).await;
        assert_eq!(values, (50_000..52_000).collect::<Vec<_>>());
        assert!(selected * 10 < whole, "read {selected} of {whole} bytes");
    }

    #[tokio::test]
    async fn test_row_selection_reads_only_the_offset_index() {
        use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
        use parquet::file::properties::WriterProperties;

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch =
            record_batch!(("a", Int32, (0..100_000).map(Some).collect::<Vec<_>>()))
                .unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(1_000)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let bytes_scanned = |access: RowGroupAccess, predicate: Option<Expr>| {
            let metrics = ExecutionPlanMetricsSet::new();
            let mut builder = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_enable_page_index(true)
                .with_row_group_stats_pruning(true)
                .with_metrics(metrics.clone());
            if let Some(predicate) = predicate {
                builder = builder.with_predicate(logical2physical(&predicate, &schema));
            }
            let morselizer = builder.build();
            let file = PartitionedFile::new(
                "test.parquet".to_string(),
                u64::try_from(data_len).unwrap(),
            )
            .with_extension(ParquetAccessPlan::new(vec![access]));
            async move {
                let stream = open_file(&morselizer, file).await.unwrap();
                collect_int32_values(stream).await;
                counter_metric_value(&metrics, "bytes_scanned")
            }
        };
        let selection = || {
            RowGroupAccess::Selection(RowSelection::from(vec![
                RowSelector::skip(50_000),
                RowSelector::select(2_000),
                RowSelector::skip(48_000),
            ]))
        };

        // The pages of a selection are located by the offset index; only page
        // pruning reads the column index.
        let selected = bytes_scanned(selection(), None).await;
        let pruned_pages =
            bytes_scanned(selection(), Some(col("a").gt_eq(lit(40_000)))).await;
        assert!(
            selected < pruned_pages,
            "read {selected} and {pruned_pages} bytes"
        );
        // Nothing of the page index once statistics prune the row group.
        let pruned = col("a").gt(lit(200_000));
        assert_eq!(
            bytes_scanned(selection(), Some(pruned.clone())).await,
            bytes_scanned(RowGroupAccess::Scan, Some(pruned)).await
        );
    }

    /// A scan of two columns of a wide file loads the page index of the columns it reads and
    /// filters on, of the row groups it reads, rather than all of the file's.
    #[tokio::test]
    async fn test_page_index_loaded_for_the_scan_columns_alone() {
        use arrow::array::{ArrayRef, Int32Array};
        use parquet::file::properties::WriterProperties;

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let columns: Vec<(String, ArrayRef)> = (0..200)
            .map(|i| {
                let values =
                    Int32Array::from_iter_values((0..4_000).map(|r| r * (i + 1)));
                (format!("c{i}"), Arc::new(values) as ArrayRef)
            })
            .collect();
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_max_row_group_row_count(Some(500))
            .set_data_page_row_count_limit(50)
            .set_write_batch_size(50)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file_bytes = store
            .get(&Path::from("test.parquet"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&file_bytes)
            .unwrap();
        let index = (metadata.row_groups().iter())
            .flat_map(|group| group.columns())
            .flat_map(|chunk| {
                [
                    (chunk.column_index_offset(), chunk.column_index_length()),
                    (chunk.offset_index_offset(), chunk.offset_index_length()),
                ]
            })
            .filter_map(|(offset, length)| {
                let offset = u64::try_from(offset?).unwrap();
                Some(offset..offset + u64::try_from(length?).unwrap())
            })
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
            .unwrap();
        // The bytes a scan of `c0` and `c1` reads besides the page index: their chunks, and
        // the footer.
        let others: u64 = (metadata.row_groups().iter())
            .flat_map(|group| &group.columns()[..2])
            .map(|chunk| chunk.byte_range().1)
            .sum::<u64>()
            + (u64::try_from(data_len).unwrap() - index.end);

        let metrics = ExecutionPlanMetricsSet::new();
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_projection_indices(&[0, 1])
            .with_predicate(logical2physical(
                &col("c0").gt_eq(lit(2_210)).and(col("c0").lt(lit(2_230))),
                &schema,
            ))
            .with_enable_page_index(true)
            .with_row_group_stats_pruning(true)
            .with_metrics(metrics.clone())
            .build();
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );
        let stream = open_file(&morselizer, file).await.unwrap();
        let values = collect_int32_values(stream).await;
        // The page of 50 rows that holds them.
        assert_eq!(values, (2_200..2_250).collect::<Vec<_>>());
        let scanned = counter_metric_value(&metrics, "bytes_scanned");
        let index_bytes = index.end - index.start;
        assert!(
            (scanned as u64) < others + index_bytes / 50,
            "read {scanned} bytes, {others} of data and footer, {index_bytes} of page index"
        );
    }

    #[test]
    fn page_index_ranges_coalesce_within_the_gap() {
        assert_eq!(
            coalesce_index_ranges(&[30..40, 0..10, 12..20, 100..110, 105..130], 2),
            vec![0..20, 30..40, 100..130]
        );
        assert_eq!(coalesce_index_ranges(&[0..10, 25..30], 15), vec![0..30]);
        assert_eq!(
            coalesce_index_ranges(&[0..10, 25..30], 0),
            vec![0..10, 25..30]
        );
        assert!(coalesce_index_ranges(&[], 10).is_empty());
    }

    /// Readers of `store` whose metadata has the column indexes of every column but the
    /// offset index of column 1 alone, as a page index loaded for other columns would.
    #[derive(Debug)]
    struct PartialPageIndexFactory {
        store: Arc<dyn ObjectStore>,
    }

    struct PartialPageIndexReader {
        inner: Box<dyn AsyncFileReader + Send>,
        file: Bytes,
    }

    impl ParquetFileReaderFactory for PartialPageIndexFactory {
        fn create_reader(
            &self,
            partition_index: usize,
            partitioned_file: PartitionedFile,
            metadata_size_hint: Option<usize>,
            metrics: &ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            let file = futures::executor::block_on(async {
                self.store
                    .get(&partitioned_file.object_meta.location)
                    .await?
                    .bytes()
                    .await
            })?;
            let inner = DefaultParquetFileReaderFactory::new(Arc::clone(&self.store))
                .create_reader(
                    partition_index,
                    partitioned_file,
                    metadata_size_hint,
                    metrics,
                )?;
            Ok(Box::new(PartialPageIndexReader { inner, file }))
        }
    }

    impl AsyncFileReader for PartialPageIndexReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            self.inner.get_bytes(range)
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            let metadata = ParquetMetaDataReader::new()
                .with_page_index_policy(PageIndexPolicy::Required)
                .with_offset_index_mask(ColumnChunkMask::columns([1]))
                .parse_and_finish(&self.file)
                .map(Arc::new);
            async move { metadata }.boxed()
        }
    }

    /// Page pruning by a column whose column index came without its offset index, as from
    /// a page index loaded for other columns, leaves the column's pages unpruned: by null
    /// counts, row counts and bounds, the scan returns the rows it should.
    #[tokio::test]
    async fn test_page_pruning_without_the_filtered_column_offset_index() {
        use parquet::file::properties::WriterProperties;

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let a: Vec<Option<i32>> = (0..2_000).map(|i| (i % 7 != 0).then_some(i)).collect();
        let b: Vec<Option<i32>> = (0..2_000).map(Some).collect();
        let batch = record_batch!(("a", Int32, a), ("b", Int32, b)).unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_max_row_group_row_count(Some(500))
            .set_data_page_row_count_limit(50)
            .set_write_batch_size(50)
            .build();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        for (predicate, expected) in [
            (
                col("a").is_null().and(col("b").lt(lit(30))),
                vec![0, 7, 14, 21, 28],
            ),
            (
                col("a").is_not_null().and(col("b").lt(lit(16))),
                vec![1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15],
            ),
            (
                col("a").gt_eq(lit(1_200)).and(col("a").lt(lit(1_204))),
                vec![1_200, 1_201, 1_202, 1_203],
            ),
        ] {
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[1])
                .with_predicate(logical2physical(&predicate, &schema))
                .with_pushdown_filters(true)
                .with_enable_page_index(true)
                .with_row_group_stats_pruning(true)
                .with_parquet_file_reader_factory(Arc::new(PartialPageIndexFactory {
                    store: Arc::clone(&store),
                }))
                .build();
            let file = PartitionedFile::new(
                "test.parquet".to_string(),
                u64::try_from(data_len).unwrap(),
            );
            let stream = open_file(&morselizer, file).await.unwrap();
            assert_eq!(collect_int32_values(stream).await, expected, "{predicate}");
        }
    }

    async fn fully_matched_split_test_file(
        store: Arc<dyn ObjectStore>,
    ) -> (SchemaRef, PartitionedFile) {
        let batch0 =
            record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let batch1 =
            record_batch!(("a", Int32, vec![Some(4), Some(5), Some(6)])).unwrap();
        let batch2 =
            record_batch!(("a", Int32, vec![Some(7), Some(1), Some(2)])).unwrap();

        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(3))
            .build();

        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch0.clone(), batch1, batch2],
            Some(props),
        )
        .await;

        let schema = batch0.schema();
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );
        (schema, file)
    }

    #[tokio::test]
    async fn test_filter_toggles_preserve_external_row_selection() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        // For a > 5, the groups are fully matched, partially matched, then
        // fully matched. Both boundaries must rebuild the decoder to toggle
        // its row filter while preserving the remaining external selections.
        let batch = record_batch!((
            "a",
            Int32,
            vec![10, 11, 12, 13, 0, 20, 21, 22, 30, 31, 32, 33]
        ))
        .unwrap();
        let schema = batch.schema();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(
                WriterProperties::builder()
                    .set_max_row_group_row_count(Some(4))
                    .build(),
            ),
        )
        .await;
        let file = PartitionedFile::new("test.parquet".to_string(), data_len as u64);

        for selection in [
            RowSelection::from(vec![
                RowSelector::select(1),
                RowSelector::skip(1),
                RowSelector::select(1),
                RowSelector::skip(1),
            ]),
            RowSelection::from(BooleanBuffer::from(vec![true, false, true, false])),
        ] {
            let file = file.clone().with_extension(ParquetAccessPlan::new(vec![
                RowGroupAccess::Selection(selection.clone()),
                RowGroupAccess::Selection(selection.clone()),
                RowGroupAccess::Selection(selection),
            ]));
            let metrics = ExecutionPlanMetricsSet::new();
            let opener = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection_indices(&[0])
                .with_predicate(logical2physical(&col("a").gt(lit(5i32)), &schema))
                .with_pushdown_filters(true)
                .with_row_group_stats_pruning(true)
                .with_preserve_order(true)
                .with_metrics(metrics.clone())
                .build();

            let values =
                collect_int32_values(open_file(&opener, file).await.unwrap()).await;
            // 0 tests that the filter was enabled; unselected values that
            // also pass a > 5 detect lost selections at either boundary.
            assert_eq!(values, vec![10, 12, 21, 30, 32]);
            // One skip at initialization and one after re-enabling the filter
            // for RG1 prove that the fully-matched optimization was exercised.
            assert_eq!(
                counter_metric_value(&metrics, "row_filter_skipped_fully_matched"),
                2
            );
        }
    }

    #[tokio::test]
    async fn test_fully_matched_runs_respect_global_limit() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let (schema, file) = fully_matched_split_test_file(Arc::clone(&store)).await;
        let predicate = logical2physical(&col("a").gt_eq(lit(3)), &schema);

        let opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_projection_indices(&[0])
            .with_predicate(predicate)
            .with_pushdown_filters(true)
            .with_row_group_stats_pruning(true)
            .with_limit(4)
            .build();

        let values = collect_int32_values(open_file(&opener, file).await.unwrap()).await;
        assert_eq!(values, vec![3, 4, 5, 6]);
    }

    #[tokio::test]
    async fn test_page_limit_pruning_preserves_order() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch =
            record_batch!(("a", Int32, vec![0, 10, 0, 5, 6, 7, 0, 8, 0])).unwrap();
        let schema = batch.schema();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(9))
            .set_data_page_row_count_limit(3)
            .set_write_batch_size(3)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let data_len = write_parquet_batches(
            Arc::clone(&store),
            "test.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let file = PartitionedFile::new(
            "test.parquet".to_string(),
            u64::try_from(data_len).unwrap(),
        );
        let predicate = logical2physical(&col("a").gt_eq(lit(5)), &schema);

        let opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(schema)
            .with_predicate(predicate)
            .with_pushdown_filters(true)
            .with_row_group_stats_pruning(true)
            .with_enable_page_index(true)
            .with_preserve_order(true)
            .with_limit(3)
            .build();

        let values = collect_int32_values(open_file(&opener, file).await.unwrap()).await;
        assert_eq!(values, vec![10, 5, 6]);
    }

    #[tokio::test]
    async fn test_fully_matched_runs_preserve_reverse_order() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let (schema, file) = fully_matched_split_test_file(Arc::clone(&store)).await;
        let predicate = logical2physical(&col("a").gt_eq(lit(3)), &schema);

        let opener = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&schema))
            .with_projection_indices(&[0])
            .with_predicate(predicate)
            .with_pushdown_filters(true)
            .with_row_group_stats_pruning(true)
            .with_reverse_row_groups(true)
            .build();

        let values = collect_int32_values(open_file(&opener, file).await.unwrap()).await;
        assert_eq!(values, vec![7, 4, 5, 6, 3]);
    }

    /// Helpers for tests that exercise parquet virtual columns
    /// (e.g. `row_number`) plumbed through `TableSchema`/`ParquetOpener`.
    mod virtual_columns {
        use super::*;
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::FieldRef;
        use datafusion_common::config::ConfigOptions;
        use datafusion_expr::ScalarUDF;
        use datafusion_functions::core::input_file_name::InputFileNameFunc;
        use datafusion_physical_expr::{ScalarFunctionExpr, projection::ProjectionExpr};
        use parquet::arrow::RowNumber;

        /// Build a parquet `row_number` virtual column field. Spark's
        /// `_tmp_metadata_row_index` is declared nullable, so the default
        /// matches that contract; tests that need `nullable=false` can
        /// override via `with_nullable`.
        fn row_number_field(name: &str, nullable: bool) -> FieldRef {
            Arc::new(
                Field::new(name, DataType::Int64, nullable)
                    .with_extension_type(RowNumber),
            )
        }

        fn input_file_name_expr() -> Arc<dyn PhysicalExpr> {
            Arc::new(ScalarFunctionExpr::new(
                "input_file_name",
                Arc::new(ScalarUDF::from(InputFileNameFunc::new())),
                vec![],
                Arc::new(Field::new("input_file_name", DataType::Utf8, true)),
                Arc::new(ConfigOptions::default()),
            ))
        }

        /// Collect every `Int64` value from the given column in every batch
        /// of a stream. Used to verify the `row_number` column end to end.
        async fn collect_int64_values(
            mut stream: BoxStream<'static, Result<RecordBatch>>,
            column: usize,
        ) -> Vec<i64> {
            let mut out = vec![];
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                let array = batch
                    .column(column)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("expected Int64 column");
                for i in 0..array.len() {
                    assert!(
                        !array.is_null(i),
                        "row_number values produced by the reader must not be null"
                    );
                    out.push(array.value(i));
                }
            }
            out
        }

        /// Write a parquet file containing `num_row_groups` groups of
        /// `rows_per_group` rows with a single `value` Int64 column.
        /// Values are `0..num_row_groups*rows_per_group`.
        async fn write_grouped_file(
            store: &Arc<dyn ObjectStore>,
            path: &str,
            num_row_groups: usize,
            rows_per_group: usize,
        ) -> (SchemaRef, usize) {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "value",
                DataType::Int64,
                false,
            )]));
            let mut batches = Vec::with_capacity(num_row_groups);
            for g in 0..num_row_groups {
                let start = (g * rows_per_group) as i64;
                let values: Vec<i64> = (start..start + rows_per_group as i64).collect();
                batches.push(
                    RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![Arc::new(Int64Array::from(values))],
                    )
                    .unwrap(),
                );
            }
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(rows_per_group))
                .build();
            let data_size =
                write_parquet_batches(Arc::clone(store), path, batches, Some(props))
                    .await;
            (schema, data_size)
        }

        #[tokio::test]
        async fn test_row_index_basic() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, data_size) =
                write_grouped_file(&store, "basic.parquet", 1, 5).await;

            let rn_field = row_number_field("row_number", false);
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            // Project [value, row_number] — indices in table_schema are
            // [0 file:value, 1 virtual:row_number].
            let projection =
                ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .build();

            let file = PartitionedFile::new(
                "basic.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            let stream = open_file(&morselizer, file).await.unwrap();
            let row_numbers = collect_int64_values(stream, 1).await;
            assert_eq!(row_numbers, vec![0, 1, 2, 3, 4]);
        }

        #[tokio::test]
        async fn test_row_index_projection_only() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, data_size) =
                write_grouped_file(&store, "proj_only.parquet", 1, 4).await;

            let rn_field = row_number_field("row_number", false);
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            // Project only the virtual column (index 1).
            let projection =
                ProjectionExprs::from_indices(&[1], table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .build();

            let file = PartitionedFile::new(
                "proj_only.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            let stream = open_file(&morselizer, file).await.unwrap();
            let row_numbers = collect_int64_values(stream, 0).await;
            assert_eq!(row_numbers, vec![0, 1, 2, 3]);
        }

        #[tokio::test]
        async fn test_input_file_name_projection() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let path = "dir/input_file_name.parquet";
            let (file_schema, data_size) = write_grouped_file(&store, path, 1, 3).await;

            let projection = ProjectionExprs::new([
                ProjectionExpr::new(Arc::new(Column::new("value", 0)), "value"),
                ProjectionExpr::new(input_file_name_expr(), "file_name"),
            ]);

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(file_schema)
                .with_projection(projection)
                .build();

            let file =
                PartitionedFile::new(path.to_string(), u64::try_from(data_size).unwrap());
            let mut stream = open_file(&morselizer, file).await.unwrap();
            let batch = stream.next().await.unwrap().unwrap();
            assert!(stream.next().await.is_none());

            assert_eq!(batch.num_columns(), 2);
            assert_eq!(batch.schema().field(0).name(), "value");
            assert_eq!(batch.schema().field(1).name(), "file_name");

            let file_names = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("file_name column should be Utf8");
            assert_eq!(file_names.len(), 3);
            for i in 0..file_names.len() {
                assert_eq!(file_names.value(i), path);
            }
        }

        #[tokio::test]
        async fn files_that_name_themselves_or_hold_other_constants_share_a_plan() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let schema = Arc::new(Schema::new(vec![
                Field::new("value", DataType::Int64, false),
                Field::new("unread", DataType::Int64, false),
            ]));
            let projection = ProjectionExprs::new([
                ProjectionExpr::new(Arc::new(Column::new("value", 0)), "value"),
                ProjectionExpr::new(input_file_name_expr(), "file_name"),
            ]);
            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_schema(Arc::clone(&schema))
                .with_projection(projection)
                .build();
            for (constant, path) in [(7, "a.parquet"), (8, "b.parquet")] {
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(vec![1, 2, constant])),
                        Arc::new(Int64Array::from(vec![constant; 3])),
                    ],
                )
                .unwrap();
                let (size, statistics) = write_parquet_with_collected_statistics(
                    Arc::clone(&store),
                    path,
                    batch,
                    &schema,
                )
                .await;
                let file = PartitionedFile::new(path, size as u64)
                    .with_statistics(Arc::new(statistics));
                let mut stream = open_file(&morselizer, file).await.unwrap();
                let batch = stream.next().await.unwrap().unwrap();
                let names = batch.column(1).as_string::<i32>();
                assert!(names.iter().all(|name| name == Some(path)));
                let values = batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                assert_eq!(values.values(), &[1, 2, constant]);
            }
            assert_eq!(morselizer.file_plans.len(), 1);
        }

        #[tokio::test]
        async fn test_row_index_multi_row_group() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, data_size) =
                write_grouped_file(&store, "multi_rg.parquet", 3, 100).await;

            let rn_field = row_number_field("row_number", false);
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            let projection =
                ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .build();

            let file = PartitionedFile::new(
                "multi_rg.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            let stream = open_file(&morselizer, file).await.unwrap();
            let row_numbers = collect_int64_values(stream, 1).await;
            let expected: Vec<i64> = (0..300).collect();
            assert_eq!(row_numbers, expected);
        }

        #[tokio::test]
        async fn test_row_index_with_row_group_skip() {
            // 3 row groups of 100 rows. A predicate that excludes the middle
            // row group (values 100..200) must leave absolute row numbers
            // 0..100 and 200..300 intact — not 0..200. This guards against
            // the arrow-rs bug fixed in apache/arrow-rs#8863.
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, data_size) =
                write_grouped_file(&store, "rg_skip.parquet", 3, 100).await;

            let rn_field = row_number_field("row_number", false);
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            let projection =
                ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());

            // `value < 100 OR value >= 200` prunes the middle row group via
            // min/max statistics.
            let expr = col("value")
                .lt(lit(100i64))
                .or(col("value").gt_eq(lit(200i64)));
            let predicate = logical2physical(&expr, table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .with_predicate(predicate)
                .with_row_group_stats_pruning(true)
                .build();

            let file = PartitionedFile::new(
                "rg_skip.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            let stream = open_file(&morselizer, file).await.unwrap();
            let row_numbers = collect_int64_values(stream, 1).await;
            let expected: Vec<i64> = (0..100).chain(200..300).collect();
            assert_eq!(row_numbers, expected);
        }

        #[tokio::test]
        async fn test_row_index_with_partition_cols() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, data_size) =
                write_grouped_file(&store, "part=5/data.parquet", 1, 3).await;

            let rn_field = row_number_field("row_number", false);
            let partition_col = Arc::new(Field::new("part", DataType::Int32, false));
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_table_partition_cols(vec![Arc::clone(&partition_col)])
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            // table_schema layout: [value(0), part(1), row_number(2)].
            let projection =
                ProjectionExprs::from_indices(&[0, 1, 2], table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .build();

            let mut file = PartitionedFile::new(
                "part=5/data.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            file.partition_values = vec![ScalarValue::Int32(Some(5))];

            let stream = open_file(&morselizer, file).await.unwrap();
            let mut stream = stream;
            let batch = stream.next().await.unwrap().unwrap();
            assert!(stream.next().await.is_none());

            assert_eq!(batch.num_columns(), 3);
            assert_eq!(batch.schema().field(0).name(), "value");
            assert_eq!(batch.schema().field(1).name(), "part");
            assert_eq!(batch.schema().field(2).name(), "row_number");

            let part = batch
                .column(1)
                .as_any()
                .downcast_ref::<arrow::array::Int32Array>()
                .unwrap();
            assert!(part.iter().all(|v| v == Some(5)));

            let rn = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let rn_values: Vec<i64> = (0..rn.len()).map(|i| rn.value(i)).collect();
            assert_eq!(rn_values, vec![0, 1, 2]);
        }

        #[tokio::test]
        async fn test_row_index_nullable_int64() {
            // Spark declares `_tmp_metadata_row_index` nullable. Verify the
            // nullability flag flows through unchanged.
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, data_size) =
                write_grouped_file(&store, "nullable.parquet", 1, 3).await;

            let rn_field = row_number_field("_tmp_metadata_row_index", true);
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            let projection =
                ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .build();

            let file = PartitionedFile::new(
                "nullable.parquet".to_string(),
                u64::try_from(data_size).unwrap(),
            );
            let mut stream = open_file(&morselizer, file).await.unwrap();
            let batch = stream.next().await.unwrap().unwrap();

            let schema_field = batch.schema().field(1).clone();
            assert_eq!(schema_field.name(), "_tmp_metadata_row_index");
            assert_eq!(schema_field.data_type(), &DataType::Int64);
            assert!(
                schema_field.is_nullable(),
                "nullable flag should be preserved for Spark's row index field"
            );
        }

        #[tokio::test]
        async fn test_unsupported_virtual_extension_type_rejected() {
            // Guard: opener must reject virtual columns carrying extension
            // types outside the tested allowlist, rather than silently
            // forwarding them to arrow-rs (where they would produce columns
            // we have not validated against DataFusion's projection and
            // predicate paths).
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let (file_schema, _data_size) =
                write_grouped_file(&store, "unsupported.parquet", 1, 1).await;

            // RowGroupIndex is a real arrow-rs virtual type but is not in
            // SUPPORTED_VIRTUAL_EXTENSION_TYPES until a test is added for it.
            let rg_field = Arc::new(
                Field::new("row_group_index", DataType::Int64, false)
                    .with_extension_type(parquet::arrow::RowGroupIndex),
            );
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![rg_field])
                .build();
            let projection =
                ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());

            // Validation now happens at morselizer-build time (once per scan
            // partition), not once per file inside `prepare_open_file`.
            let err = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(&store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .try_build()
                .unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("parquet.virtual.row_group_index"),
                "error should name the unsupported extension type, got: {msg}"
            );
        }

        /// Build a morselizer + file for a 5-row single-row-group parquet at
        /// `path`, with a single `row_number` virtual column and the given
        /// physical predicate applied to
        /// `table_schema = [value(0), row_number(1)]`.
        async fn build_pushdown_morselizer(
            store: &Arc<dyn ObjectStore>,
            path: &str,
            predicate_expr: Expr,
            pushdown_filters: bool,
        ) -> Result<(ParquetMorselizer, PartitionedFile)> {
            let (file_schema, data_size) = write_grouped_file(store, path, 1, 5).await;
            let rn_field = row_number_field("row_number", false);
            let table_schema = TableSchemaBuilder::new(Arc::clone(&file_schema))
                .with_virtual_columns(vec![Arc::clone(&rn_field)])
                .build();
            let projection =
                ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());
            let predicate =
                logical2physical(&predicate_expr, table_schema.table_schema());

            let morselizer = ParquetMorselizerBuilder::new()
                .with_store(Arc::clone(store))
                .with_table_schema(table_schema)
                .with_projection(projection)
                .with_predicate(predicate)
                .with_pushdown_filters(pushdown_filters)
                .try_build()?;

            let file =
                PartitionedFile::new(path.to_string(), u64::try_from(data_size).unwrap());
            Ok((morselizer, file))
        }

        // The predicate-vs-virtual-column check rejects callers that bypass
        // `ParquetSource::try_pushdown_filters` (which keeps virtual-col
        // filters above the scan as a `FilterExec`) and set the predicate
        // directly on the source with pushdown enabled. Without this guard,
        // arrow-rs's `RowFilter` would silently drop the virtual-col conjunct
        // and produce wrong results.
        #[tokio::test]
        async fn test_row_index_predicate_pushdown_mixed_or_errors() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let expr = col("row_number")
                .eq(lit(2i64))
                .or(col("value").eq(lit(4i64)));
            let err =
                build_pushdown_morselizer(&store, "pushdown_mixed.parquet", expr, true)
                    .await
                    .unwrap_err();
            assert!(
                err.to_string().contains("try_pushdown_filters"),
                "error should mention try_pushdown_filters, got: {err}"
            );
        }

        #[tokio::test]
        async fn test_row_index_predicate_pushdown_virtual_only_errors() {
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let expr = col("row_number").eq(lit(2i64));
            let err = build_pushdown_morselizer(
                &store,
                "pushdown_virtual_only.parquet",
                expr,
                true,
            )
            .await
            .unwrap_err();
            assert!(
                err.to_string().contains("try_pushdown_filters"),
                "error should mention try_pushdown_filters, got: {err}"
            );
        }

        #[tokio::test]
        async fn test_row_index_predicate_allowed_when_pushdown_disabled() {
            // Guards the `pushdown_filters=false` path: the predicate is only
            // used for stats pruning (a no-op for row_number) and must not
            // trip the virtual-column check.
            let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
            let expr = col("row_number").eq(lit(2i64));
            let (morselizer, file) =
                build_pushdown_morselizer(&store, "pushdown_off.parquet", expr, false)
                    .await
                    .unwrap();

            let stream = open_file(&morselizer, file).await.unwrap();
            let (_batches, rows) = count_batches_and_rows(stream).await;
            assert_eq!(rows, 5);
        }
    }

    async fn collect_batches(
        morselizer: &ParquetMorselizer,
        file: PartitionedFile,
    ) -> Vec<RecordBatch> {
        let mut stream = open_file(morselizer, file).await.unwrap();
        let mut batches = Vec::new();
        while let Some(batch) = stream.next().await {
            batches.push(batch.unwrap());
        }
        batches
    }

    // Proves the opener passes a promoted binary Dictionary schema to arrow-rs.
    #[tokio::test]
    async fn test_rle_binary_column_promotion() {
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let bin_schema = Arc::new(Schema::new(vec![Field::new(
            "payload",
            DataType::Binary,
            true,
        )]));
        let values =
            Arc::new(arrow::array::BinaryArray::from_vec(vec![b"a", b"b", b"a"]));
        let batch = RecordBatch::try_new(Arc::clone(&bin_schema), vec![values]).unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .build();
        let bin_size = write_parquet_batches(
            Arc::clone(&store),
            "binary.parquet",
            vec![batch],
            Some(props),
        )
        .await;
        let dict_bin_schema = Arc::new(Schema::new(vec![Field::new(
            "payload",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary)),
            true,
        )]));
        let morselizer = ParquetMorselizerBuilder::new()
            .with_store(Arc::clone(&store))
            .with_schema(Arc::clone(&dict_bin_schema))
            .with_enable_rle_to_dictionary(true)
            .build();
        let batches = collect_batches(
            &morselizer,
            PartitionedFile::new("binary.parquet".to_string(), bin_size as u64),
        )
        .await;
        assert_eq!(
            batches[0].schema().field(0).data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary))
        );
    }
}
