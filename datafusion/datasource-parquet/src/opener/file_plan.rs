// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! What opening a file derives from the scan and the file's schema alone,
//! built once for the files of a scan that share a schema, and what the
//! partitions that open parts of one file share.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use arrow::datatypes::{SchemaRef, TimeUnit};
use datafusion_common::ScalarValue;
use datafusion_datasource::TableSchema;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, snapshot_generation};
use datafusion_physical_plan::metrics::Count;
use datafusion_pruning::{PruningPredicate, SharedPruningPredicate};
use object_store::ObjectMeta;
use object_store::path::Path;
use parking_lot::{Mutex, MutexGuard, RwLock};
use parquet::arrow::ARROW_SCHEMA_META_KEY;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaData;

use super::{build_page_pruning_predicate, build_pruning_predicates};
use crate::adaptive_row_filter::ConjunctProofs;
use crate::page_filter::PagePruningAccessPlanFilter;
use crate::row_group_filter::{FullyMatchedPredicate, StatisticsVerdict};
use crate::{ParquetFileSchemaProvider, RowGroupAccess};

/// The most file schemas a scan keeps plans for: files of further schemas
/// open each on their own.
const MAX_FILE_SCHEMAS: usize = 16;

/// How a scan prunes the row groups and pages of its files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PruningOptions {
    pub(super) enable_page_index: bool,
    pub(super) max_in_list_size: usize,
}

/// What a scan opens its files with, other than the files themselves.
#[derive(Debug, Clone)]
pub(crate) struct ScanInputs {
    pub(crate) table_schema: TableSchema,
    pub(crate) predicate: Option<Arc<dyn PhysicalExpr>>,
    pub(crate) projection: ProjectionExprs,
    /// `None` for the default adapter.
    pub(crate) expr_adapter_factory: Option<Arc<dyn PhysicalExprAdapterFactory>>,
    pub(crate) coerce_int96: Option<TimeUnit>,
    pub(crate) coerce_int96_tz: Option<Arc<str>>,
    /// Whether the scan evaluates filters while or after decoding.
    pub(crate) filters_in_scan: bool,
    pub(crate) enable_page_index: bool,
    pub(crate) max_in_list_size: usize,
    pub(crate) enable_rle_to_dictionary: bool,
    /// `None` for the schemas the files hold.
    pub(crate) schema_provider: Option<Arc<dyn ParquetFileSchemaProvider>>,
}

impl ScanInputs {
    /// Whether files open the same way with `other`.
    fn same(&self, other: &Self) -> bool {
        let same_expr = |a: &Option<Arc<dyn PhysicalExpr>>,
                         b: &Option<Arc<dyn PhysicalExpr>>| match (
            a, b,
        ) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        let same_adapter = match (&self.expr_adapter_factory, &other.expr_adapter_factory)
        {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        let same_provider = match (&self.schema_provider, &other.schema_provider) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        same_expr(&self.predicate, &other.predicate)
            && same_adapter
            && same_provider
            && self.projection == other.projection
            && self.table_schema.file_schema() == other.table_schema.file_schema()
            && self.table_schema.table_partition_cols()
                == other.table_schema.table_partition_cols()
            && self.table_schema.virtual_columns() == other.table_schema.virtual_columns()
            && self.coerce_int96 == other.coerce_int96
            && self.coerce_int96_tz == other.coerce_int96_tz
            && self.filters_in_scan == other.filters_in_scan
            && self.enable_page_index == other.enable_page_index
            && self.max_in_list_size == other.max_in_list_size
            && self.enable_rle_to_dictionary == other.enable_rle_to_dictionary
    }
}

/// The [`FileSchemaPlan`]s of the scan a source runs, shared by the scan's
/// partitions.
#[derive(Debug, Default)]
pub(crate) struct FileSchemaPlans {
    scan: Mutex<Option<(ScanInputs, Arc<ScanFileSchemaPlans>)>>,
}

impl FileSchemaPlans {
    /// The plans of the scan with `inputs`: those of the last scan if it had the
    /// same inputs, as its other partitions do.
    pub(crate) fn for_scan(&self, inputs: ScanInputs) -> Arc<ScanFileSchemaPlans> {
        let mut scan = self.scan.lock();
        match scan.as_ref() {
            Some((last, plans)) if last.same(&inputs) => Arc::clone(plans),
            _ => {
                let plans = Arc::<ScanFileSchemaPlans>::default();
                *scan = Some((inputs, Arc::clone(&plans)));
                plans
            }
        }
    }
}

/// The [`FileSchemaPlan`]s of one scan, by file schema.
#[derive(Debug, Default)]
pub(crate) struct ScanFileSchemaPlans {
    plans: RwLock<Vec<Arc<FileSchemaPlan>>>,
    /// Held while a file plans its schema.
    planning: Mutex<()>,
    /// The pruning predicate of the files whose predicate is the scan's.
    pub(super) file_pruning: Arc<SharedPruningPredicate>,
}

impl ScanFileSchemaPlans {
    /// Holds off the other files that plan their schema until the guard is
    /// dropped.
    pub(super) fn planning(&self) -> MutexGuard<'_, ()> {
        self.planning.lock()
    }

    /// The plan for files with the schema of `metadata`, the constant columns
    /// `literals` and the Arrow schema a schema provider gave, if one opened
    /// already.
    pub(super) fn get(
        &self,
        metadata: &ParquetMetaData,
        literals: &HashMap<String, ScalarValue>,
        provided_schema: Option<&SchemaRef>,
    ) -> Option<Arc<FileSchemaPlan>> {
        self.plans
            .read()
            .iter()
            .find(|plan| plan.is_for(metadata, literals, provided_schema))
            .cloned()
    }

    /// Keeps `plan` for the files with its schema and constant columns, and
    /// returns the plan they open by: another one if such a file opened
    /// meanwhile.
    pub(super) fn insert(&self, plan: FileSchemaPlan) -> Arc<FileSchemaPlan> {
        let mut plans = self.plans.write();
        if let Some(existing) = plans.iter().find(|p| {
            p.is_for(
                plan.first.metadata(),
                &plan.literals,
                plan.provided_schema.as_ref(),
            )
        }) {
            return Arc::clone(existing);
        }
        let plan = Arc::new(plan);
        if plans.len() < MAX_FILE_SCHEMAS {
            plans.push(Arc::clone(&plan));
        }
        plan
    }
}

/// How the files of a scan that have one schema, and the same values in the
/// columns they hold one value in, open: the schema they decode to, the scan's
/// filter and projection with those values and adapted to the schema, and what
/// prunes them.
#[derive(Debug)]
pub(super) struct FileSchemaPlan {
    /// The reader metadata of the first file with the schema, for `options`.
    first: ArrowReaderMetadata,
    /// The partition values and constant columns of the files.
    literals: HashMap<String, ScalarValue>,
    /// The Arrow schema that the scan's schema provider gave the files.
    provided_schema: Option<SchemaRef>,
    /// The reader options that decode a file as `physical_file_schema`.
    pub(super) options: ArrowReaderOptions,
    pub(super) physical_file_schema: SchemaRef,
    pub(super) predicate: Option<Arc<dyn PhysicalExpr>>,
    pub(super) projection: ProjectionExprs,
    /// What proves a static conjunct of `predicate` true for a file.
    pub(super) proofs: ConjunctProofs,
    pruning_options: PruningOptions,
    /// The pruning of `predicate` as of a generation of its dynamic filters.
    pruning: RwLock<Option<Arc<FilePruning>>>,
    /// The files with the schema that open in parts, by location, while a
    /// partition that opened one of their parts runs.
    in_parts: Mutex<HashMap<Path, Weak<FileInParts>>>,
    /// How many files of `in_parts` were dropped since it last left them out.
    dropped: Arc<AtomicUsize>,
}

impl FileSchemaPlan {
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts a plan of the files of one schema is made of"
    )]
    pub(super) fn new(
        reader_metadata: &ArrowReaderMetadata,
        literals: HashMap<String, ScalarValue>,
        provided_schema: Option<SchemaRef>,
        options: ArrowReaderOptions,
        physical_file_schema: SchemaRef,
        predicate: Option<Arc<dyn PhysicalExpr>>,
        projection: ProjectionExprs,
        pruning_options: PruningOptions,
    ) -> Self {
        Self {
            first: reader_metadata.clone(),
            literals,
            provided_schema,
            options,
            physical_file_schema,
            predicate,
            projection,
            proofs: ConjunctProofs::default(),
            pruning_options,
            pruning: RwLock::default(),
            in_parts: Mutex::default(),
            dropped: Arc::default(),
        }
    }

    /// Whether a file with `metadata`, constant columns `literals` and the
    /// Arrow schema `provided_schema` from a schema provider opens by the plan:
    /// it has the plan's constants and schema, the Parquet schema and the Arrow
    /// schema provided or embedded in the file, which its Arrow schema derives
    /// from.
    fn is_for(
        &self,
        metadata: &ParquetMetaData,
        literals: &HashMap<String, ScalarValue>,
        provided_schema: Option<&SchemaRef>,
    ) -> bool {
        let first = self.first.metadata().as_ref();
        self.literals == *literals
            && self.provided_schema.as_ref() == provided_schema
            && (std::ptr::eq(first, metadata)
                || (first.file_metadata().schema_descr().root_schema()
                    == metadata.file_metadata().schema_descr().root_schema()
                    && embedded_arrow_schema(first) == embedded_arrow_schema(metadata)))
    }

    /// The reader metadata of the file with `metadata`, which the plan
    /// [is for](Self::is_for), for its options. Working out how each column of a
    /// file is read can cost more than reading a few rows, so it is done for the
    /// first file only.
    pub(super) fn reader_metadata(
        &self,
        metadata: Arc<ParquetMetaData>,
    ) -> Result<ArrowReaderMetadata, ParquetError> {
        // An Arrow schema that is not supplied has the key-values of its file.
        let first = self.first.metadata().file_metadata();
        if self.options.supplied_schema().is_some()
            || first.key_value_metadata() == metadata.file_metadata().key_value_metadata()
        {
            return Ok(self.first.with_metadata_of(metadata));
        }
        ArrowReaderMetadata::try_new(metadata, self.options.clone())
    }

    /// What the parts share of the file `object`, which opens in parts:
    /// `reader_metadata` gives its reader metadata if no part opened yet.
    pub(super) fn file_in_parts(
        &self,
        object: &ObjectMeta,
        reader_metadata: impl FnOnce() -> Result<ArrowReaderMetadata, ParquetError>,
    ) -> Result<Arc<FileInParts>, ParquetError> {
        let open = |files: &HashMap<Path, Weak<FileInParts>>| {
            files
                .get(&object.location)
                .and_then(Weak::upgrade)
                .filter(|file| file.object == *object)
        };
        if let Some(file) = open(&self.in_parts.lock()) {
            return Ok(file);
        }
        // Built without the lock, which the partitions opening the other files
        // of the schema take.
        let mut file = FileInParts::new(object.clone(), reader_metadata()?);
        file.dropped = Some(Arc::clone(&self.dropped));
        let file = Arc::new(file);
        let mut files = self.in_parts.lock();
        if let Some(open) = open(&files) {
            return Ok(open);
        }
        if self.dropped.swap(0, Ordering::Relaxed) > 0 {
            files.retain(|_, file| file.strong_count() > 0);
        }
        files.insert(object.location.clone(), Arc::downgrade(&file));
        Ok(file)
    }

    /// The pruning of the plan's predicate as its dynamic filters stand.
    pub(super) fn pruning(&self, predicate_creation_errors: &Count) -> Arc<FilePruning> {
        let generation = self.predicate.as_ref().map_or(0, snapshot_generation);
        let current = |pruning: &Option<Arc<FilePruning>>| {
            pruning
                .as_ref()
                .filter(|pruning| pruning.generation == generation)
                .cloned()
        };
        if let Some(pruning) = current(&self.pruning.read()) {
            return pruning;
        }
        let mut pruning = self.pruning.write();
        if let Some(pruning) = current(&pruning) {
            return pruning;
        }
        let built = Arc::new(FilePruning::new(
            self.predicate.as_ref(),
            &self.physical_file_schema,
            self.pruning_options,
            predicate_creation_errors,
        ));
        *pruning = Some(Arc::clone(&built));
        built
    }
}

/// The Arrow schema that the writer of a file embedded in its metadata.
fn embedded_arrow_schema(metadata: &ParquetMetaData) -> Option<&str> {
    metadata
        .file_metadata()
        .key_value_metadata()?
        .iter()
        .find(|entry| entry.key == ARROW_SCHEMA_META_KEY)?
        .value
        .as_deref()
}

/// Tracks whether Bloom reads for a set of lookup values eliminate row groups.
/// Kept with the predicate snapshot so changing the values gets a fresh sample.
#[derive(Debug, Default)]
pub(super) struct BloomSample {
    keys: HashMap<String, Vec<i64>>,
    productive: AtomicBool,
}

impl BloomSample {
    fn new(predicate: &PruningPredicate) -> Option<Self> {
        use datafusion_physical_expr::utils::Guarantee;
        let mut keys = HashMap::new();
        for guarantee in predicate.literal_guarantees() {
            if guarantee.guarantee != Guarantee::In {
                continue;
            }
            if !(2..=64).contains(&guarantee.literals.len()) {
                return None;
            }
            let integers = guarantee
                .literals
                .iter()
                .map(|value| match value {
                    ScalarValue::Int32(Some(i)) => Some(i64::from(*i)),
                    ScalarValue::Int64(Some(i)) => Some(*i),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            // Multiple guarantees for one column need separate density estimates.
            if keys
                .insert(guarantee.column.name.clone(), integers)
                .is_some()
            {
                return None;
            }
        }
        (!keys.is_empty()).then_some(Self {
            keys,
            productive: AtomicBool::new(false),
        })
    }

    /// Sample dense integer lookups at the same row groups on every execution.
    /// Once a probe eliminates work, check the rest of the predicate snapshot.
    pub(super) fn take(
        &self,
        idx: usize,
        group: &parquet::file::metadata::RowGroupMetaData,
        columns: &[(String, usize, parquet::schema::types::ColumnDescPtr)],
    ) -> bool {
        use parquet::file::statistics::Statistics;
        if idx.is_multiple_of(8) || self.productive.load(Ordering::Relaxed) {
            return true;
        }
        for (name, leaf, _) in columns {
            let chunk = group.column(*leaf);
            if chunk.bloom_filter_offset().is_none() {
                continue;
            }
            let Some(keys) = self.keys.get(name) else {
                return true;
            };
            let Some(stats) = chunk.statistics() else {
                return true;
            };
            let bounds = match stats {
                Statistics::Int32(s) => s
                    .min_opt()
                    .zip(s.max_opt())
                    .map(|(&lo, &hi)| (i64::from(lo), i64::from(hi))),
                Statistics::Int64(s) => {
                    s.min_opt().zip(s.max_opt()).map(|(&lo, &hi)| (lo, hi))
                }
                _ => None,
            };
            let Some((lo, hi)) = bounds else {
                return true;
            };
            let overlap = keys.iter().filter(|&&k| lo <= k && k <= hi).count() as i128;
            let span = i128::from(hi) - i128::from(lo) + 1;
            let rows = i128::from(group.num_rows())
                - i128::from(stats.null_count_opt().unwrap_or(0));
            if overlap < 2 || span <= 0 || rows * overlap < 16 * span {
                return true;
            }
        }
        false
    }

    pub(super) fn observe(&self, ruled_out: bool) {
        if ruled_out {
            self.productive.store(true, Ordering::Relaxed);
        }
    }
}

/// What prunes the row groups and pages of files of one schema by a filter.
#[derive(Debug)]
pub(super) struct FilePruning {
    /// The generation of the filter's dynamic filters that it prunes by.
    pub(super) generation: u64,
    pub(super) bloom_sample: Option<BloomSample>,
    pub(super) row_groups: Option<Arc<PruningPredicate>>,
    pub(super) pages: Option<Arc<PagePruningAccessPlanFilter>>,
    pub(super) fully_matched: FullyMatchedPredicate,
}

impl FilePruning {
    /// The pruning of `predicate`, which is adapted to `physical_file_schema`.
    pub(super) fn new(
        predicate: Option<&Arc<dyn PhysicalExpr>>,
        physical_file_schema: &SchemaRef,
        options: PruningOptions,
        predicate_creation_errors: &Count,
    ) -> Self {
        let row_groups = build_pruning_predicates(
            predicate,
            physical_file_schema,
            predicate_creation_errors,
            options.max_in_list_size,
        );
        let pages =
            predicate
                .filter(|_| options.enable_page_index)
                .and_then(|predicate| {
                    let pages = build_page_pruning_predicate(
                        predicate,
                        physical_file_schema,
                        options.max_in_list_size,
                    );
                    (pages.filter_number() > 0).then_some(pages)
                });
        let generation = predicate.map_or(0, snapshot_generation);
        Self {
            generation,
            bloom_sample: row_groups
                .as_deref()
                .filter(|_| generation != 0)
                .and_then(BloomSample::new),
            row_groups,
            pages,
            fully_matched: FullyMatchedPredicate::default(),
        }
    }
}

/// The files that a partition opened parts of, which it keeps for the
/// partitions that open their other parts.
#[derive(Debug, Default)]
pub(crate) struct FilesInParts(Mutex<Vec<Arc<FileInParts>>>);

impl FilesInParts {
    pub(super) fn keep(&self, file: &Arc<FileInParts>) {
        // A partition opens the parts of a file it reads in parts one after
        // another, so only the last file it kept may be this one again.
        let mut files = self.0.lock();
        if !files.last().is_some_and(|kept| Arc::ptr_eq(kept, file)) {
            files.push(Arc::clone(file));
        }
    }
}

/// A file that opens in parts: several partitions open it, each for some of
/// its rows, and share what they find of the whole file.
#[derive(Debug)]
pub(super) struct FileInParts {
    object: ObjectMeta,
    /// The reader metadata of the file, with the page index once a part loaded it.
    reader_metadata: Mutex<ArrowReaderMetadata>,
    /// What prunes the file as of a generation of the scan's dynamic filters.
    pruned: Mutex<Option<(u64, Arc<PrunedFile>)>>,
    /// The reader metadata that decodes the columns the scan's filters compare
    /// as bytes, built from the reader metadata it holds.
    byte_strings: Mutex<Option<(Arc<ParquetMetaData>, ArrowReaderMetadata)>>,
    /// What counts the file's drop for the plan that keeps it.
    dropped: Option<Arc<AtomicUsize>>,
}

impl Drop for FileInParts {
    fn drop(&mut self) {
        if let Some(dropped) = &self.dropped {
            dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl FileInParts {
    fn new(object: ObjectMeta, reader_metadata: ArrowReaderMetadata) -> Self {
        Self {
            object,
            reader_metadata: Mutex::new(reader_metadata),
            pruned: Mutex::default(),
            byte_strings: Mutex::default(),
            dropped: None,
        }
    }

    /// The reader metadata that decodes the columns the scan's filters compare
    /// as bytes, as `build` makes it from `metadata`, which is built again
    /// once a part has loaded the page index.
    pub(super) fn byte_strings(
        &self,
        metadata: &Arc<ParquetMetaData>,
        build: impl FnOnce() -> datafusion_common::Result<ArrowReaderMetadata>,
    ) -> datafusion_common::Result<ArrowReaderMetadata> {
        let mut byte_strings = self.byte_strings.lock();
        if let Some((source, decoder)) = byte_strings.as_ref()
            && Arc::ptr_eq(source, metadata)
        {
            return Ok(decoder.clone());
        }
        let decoder = build()?;
        *byte_strings = Some((Arc::clone(metadata), decoder.clone()));
        Ok(decoder)
    }

    pub(super) fn reader_metadata(&self) -> ArrowReaderMetadata {
        self.reader_metadata.lock().clone()
    }

    /// Keeps the `reader_metadata` of a part that loaded the page index for the
    /// parts that open after it.
    pub(super) fn set_reader_metadata(&self, reader_metadata: &ArrowReaderMetadata) {
        *self.reader_metadata.lock() = reader_metadata.clone();
    }

    /// What `pruning` rules out of the file.
    pub(super) fn pruned(&self, pruning: &FilePruning) -> Arc<PrunedFile> {
        let mut pruned = self.pruned.lock();
        match pruned.as_ref() {
            Some((generation, pruned)) if *generation == pruning.generation => {
                Arc::clone(pruned)
            }
            _ => {
                let found = Arc::<PrunedFile>::default();
                *pruned = Some((pruning.generation, Arc::clone(&found)));
                found
            }
        }
    }
}

/// What a filter rules out of a file that opens in parts, found by the first
/// part that needs it.
#[derive(Debug, Default)]
pub(super) struct PrunedFile {
    /// What the statistics of each row group say of the filter.
    pub(super) row_groups: OnceLock<datafusion_common::Result<Vec<StatisticsVerdict>>>,
    /// The rows that the page index leaves of each row group.
    pages: OnceLock<Vec<OnceLock<RowGroupAccess>>>,
    /// The conjuncts of the filter that the statistics do not prove true for
    /// every row.
    pub(super) unproven: OnceLock<Vec<Arc<dyn PhysicalExpr>>>,
}

impl PrunedFile {
    /// The rows that the page index leaves of each of the file's
    /// `row_group_count` row groups, as far as parts asked.
    pub(super) fn pages(&self, row_group_count: usize) -> &[OnceLock<RowGroupAccess>] {
        self.pages
            .get_or_init(|| (0..row_group_count).map(|_| OnceLock::new()).collect())
    }
}

#[cfg(test)]
impl ScanFileSchemaPlans {
    /// The number of file schemas with a plan.
    pub(super) fn len(&self) -> usize {
        self.plans.read().len()
    }

    /// The number of files that opened in parts by a plan whose parts run.
    pub(super) fn files_in_parts(&self) -> usize {
        self.plans
            .read()
            .iter()
            .map(|plan| {
                let files = plan.in_parts.lock();
                files
                    .values()
                    .filter(|file| file.strong_count() > 0)
                    .count()
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int32Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema};
    use bytes::Bytes;
    use datafusion_expr::{col, lit};
    use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
    use datafusion_physical_expr::planner::logical2physical;
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::KeyValue;

    use super::*;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]))
    }

    /// The reader metadata of a file of `schema`, written anew.
    fn reader_metadata() -> ArrowReaderMetadata {
        let batch = RecordBatch::try_new(
            schema(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let mut file = vec![];
        let mut writer = ArrowWriter::try_new(&mut file, schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        ArrowReaderMetadata::load(&Bytes::from(file), ArrowReaderOptions::new()).unwrap()
    }

    fn plan(predicate: Option<Arc<dyn PhysicalExpr>>) -> FileSchemaPlan {
        FileSchemaPlan::new(
            &reader_metadata(),
            HashMap::new(),
            None,
            ArrowReaderOptions::new(),
            schema(),
            predicate,
            ProjectionExprs::from_indices(&[0], &schema()),
            PruningOptions {
                enable_page_index: true,
                max_in_list_size: 20,
            },
        )
    }

    fn inputs(predicate: Option<Arc<dyn PhysicalExpr>>) -> ScanInputs {
        ScanInputs {
            table_schema: TableSchema::from(schema()),
            predicate,
            projection: ProjectionExprs::from_indices(&[0], &schema()),
            expr_adapter_factory: None,
            coerce_int96: None,
            coerce_int96_tz: None,
            filters_in_scan: false,
            enable_page_index: true,
            max_in_list_size: 20,
            enable_rle_to_dictionary: false,
            schema_provider: None,
        }
    }

    #[test]
    fn partitions_of_a_scan_share_its_plans() {
        let predicate = logical2physical(&col("a").gt(lit(1)), &schema());
        let plans = FileSchemaPlans::default();
        let first = plans.for_scan(inputs(Some(Arc::clone(&predicate))));
        let second = plans.for_scan(inputs(Some(Arc::clone(&predicate))));
        assert!(Arc::ptr_eq(&first, &second));

        // A scan with another filter opens its files by plans of its own.
        let other = logical2physical(&col("a").gt(lit(2)), &schema());
        let third = plans.for_scan(inputs(Some(other)));
        assert!(!Arc::ptr_eq(&first, &third));
    }

    #[test]
    fn files_of_one_schema_open_by_one_plan() {
        let plans = ScanFileSchemaPlans::default();
        let none = HashMap::new();
        let first = reader_metadata();
        assert!(plans.get(first.metadata(), &none, None).is_none());
        let kept = plans.insert(plan(None));
        // Another file of the schema, and the plan of a file that opened meanwhile.
        let found = plans
            .get(reader_metadata().metadata(), &none, None)
            .unwrap();
        assert!(Arc::ptr_eq(&kept, &found));
        assert!(Arc::ptr_eq(&kept, &plans.insert(plan(None))));
        assert_eq!(plans.len(), 1);
        // A file that holds one value in a column has a plan of its own.
        let constant = HashMap::from([("a".to_string(), ScalarValue::Int32(Some(1)))]);
        assert!(
            plans
                .get(reader_metadata().metadata(), &constant, None)
                .is_none()
        );
    }

    #[test]
    fn a_file_of_one_schema_is_read_as_the_first() {
        let plan = plan(None);
        let second = reader_metadata();
        let read = plan.reader_metadata(Arc::clone(second.metadata())).unwrap();
        assert!(Arc::ptr_eq(read.metadata(), second.metadata()));
        assert!(Arc::ptr_eq(read.schema(), plan.first.schema()));

        // Its schema has the key-values that its writer added.
        let mut file = vec![];
        let mut writer = ArrowWriter::try_new(&mut file, schema(), None).unwrap();
        writer.append_key_value_metadata(KeyValue::new("k".to_string(), "v".to_string()));
        writer.close().unwrap();
        let options = ArrowReaderOptions::new();
        let third = ArrowReaderMetadata::load(&Bytes::from(file), options).unwrap();
        assert!(plan.is_for(third.metadata(), &HashMap::new(), None));
        let read = plan.reader_metadata(Arc::clone(third.metadata())).unwrap();
        assert_eq!(read.schema(), third.schema());
        assert_ne!(read.schema(), plan.first.schema());
    }

    fn object(name: &str) -> ObjectMeta {
        ObjectMeta {
            location: name.into(),
            last_modified: Default::default(),
            size: 100,
            e_tag: None,
            version: None,
        }
    }

    #[test]
    fn the_parts_of_a_file_share_its_reader_metadata_and_pruning() {
        let plan = plan(None);
        let derived = std::cell::Cell::new(0);
        let derive = || {
            derived.set(derived.get() + 1);
            Ok(reader_metadata())
        };
        let first = plan.file_in_parts(&object("a"), derive).unwrap();
        let second = plan.file_in_parts(&object("a"), derive).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(derived.get(), 1);
        let pruning = plan.pruning(&Count::new());
        assert!(Arc::ptr_eq(
            &first.pruned(&pruning),
            &second.pruned(&pruning)
        ));

        // Another file of the schema keeps its own.
        let other = plan.file_in_parts(&object("b"), derive).unwrap();
        assert!(!Arc::ptr_eq(&first, &other));

        // Once its parts are done, a file is dropped.
        drop((first, second, other));
        plan.file_in_parts(&object("a"), derive).unwrap();
        assert_eq!(derived.get(), 3);
        assert_eq!(plan.in_parts.lock().len(), 1);
    }

    #[test]
    fn the_parts_of_a_file_build_its_byte_string_metadata_once() {
        let file = FileInParts::new(object("a"), reader_metadata());
        let metadata = Arc::clone(reader_metadata().metadata());
        let builds = std::cell::Cell::new(0);
        let build = || {
            builds.set(builds.get() + 1);
            Ok(reader_metadata())
        };
        file.byte_strings(&metadata, build).unwrap();
        file.byte_strings(&metadata, build).unwrap();
        assert_eq!(builds.get(), 1);
        // Metadata with the page index loaded since makes another.
        let with_page_index = Arc::clone(reader_metadata().metadata());
        file.byte_strings(&with_page_index, build).unwrap();
        assert_eq!(builds.get(), 2);
    }

    #[test]
    fn dense_dynamic_bloom_probes_sample_until_a_filter_excludes_rows() {
        let predicate =
            logical2physical(&col("a").in_list(vec![lit(1), lit(2)], false), &schema());
        let static_plan = plan(Some(Arc::clone(&predicate)));
        assert!(static_plan.pruning(&Count::new()).bloom_sample.is_none());
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            predicate.children().into_iter().map(Arc::clone).collect(),
            Arc::clone(&predicate),
        ));
        dynamic.update(predicate).unwrap();
        let dynamic_plan = plan(Some(dynamic));
        let pruning = dynamic_plan.pruning(&Count::new());
        let sample = pruning.bloom_sample.as_ref().unwrap();

        let group_for = |values: Vec<i32>| {
            let batch =
                RecordBatch::try_new(schema(), vec![Arc::new(Int32Array::from(values))])
                    .unwrap();
            let mut file = vec![];
            let props = parquet::file::properties::WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .build();
            let mut writer =
                ArrowWriter::try_new(&mut file, schema(), Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            ArrowReaderMetadata::load(&Bytes::from(file), ArrowReaderOptions::new())
                .unwrap()
                .metadata()
                .row_group(0)
                .clone()
        };
        let dense = group_for((0..256).map(|i| i % 4).collect());
        let columns = [("a".into(), 0, dense.column(0).column_descr_ptr())];
        let sparse = group_for(vec![1, 1_000_000]);
        assert!(sample.take(0, &dense, &columns));
        assert!(!sample.take(1, &dense, &columns));
        assert!(sample.take(1, &sparse, &columns));
        sample.observe(false);
        assert!(!sample.take(1, &dense, &columns));
        sample.observe(true);
        assert!(sample.take(1, &dense, &columns));
    }

    #[test]
    fn pruning_follows_the_dynamic_filters() {
        let inner = logical2physical(&col("a").gt(lit(1)), &schema());
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            inner.children().into_iter().map(Arc::clone).collect(),
            inner,
        ));
        let plan = plan(Some(Arc::clone(&dynamic) as _));
        let file = plan
            .file_in_parts(&object("a"), || Ok(reader_metadata()))
            .unwrap();
        let errors = Count::new();
        let before = plan.pruning(&errors);
        assert!(Arc::ptr_eq(&before, &plan.pruning(&errors)));
        let pruned_before = file.pruned(&before);

        dynamic
            .update(logical2physical(&col("a").gt(lit(5)), &schema()))
            .unwrap();
        let after = plan.pruning(&errors);
        assert!(!Arc::ptr_eq(&before, &after));
        assert!(!Arc::ptr_eq(&pruned_before, &file.pruned(&after)));
    }
}
