// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! What a scan learns of its filter on a file, kept in a
//! [`ConditionCache`](datafusion_execution::cache::condition_cache::ConditionCache):
//! the parts in which no row satisfies it, which the next scan of the file
//! with the same filter skips.
//!
//! A file records only what it evaluated, and only once it has read all it
//! planned to: of a scan without a limit, only parts all of whose rows it
//! read. Rows a deletion vector removes, rows of another range of the file and
//! pages the page index ruled out leave their parts unrecorded.
//!
//! An entry of the static conjuncts of a filter holds for any scan of the
//! file: the scan reads every row group it planned (no row group pruned as it
//! reads), and its dynamic filters drop rows only after the static ones have
//! kept them.
//!
//! A scan with TopK filters records, under the TopKs' salts and a hash of the
//! scan's files, the parts no row of which passed all its filters as the
//! TopKs ran. Their bounds only tighten, so such a part holds no row of the
//! TopKs' output, and the same TopKs over the same files leave it out. Row
//! groups the bounds prune as the scan reads, and the rest of a file they end
//! early, have no row that passes either.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use arrow::array::{Array, AsArray, BooleanArray, Int64Array};
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::Int64Type;
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_datasource::PartitionedFile;
use datafusion_execution::cache::condition_cache::{ConditionEntry, PART_ROWS, parts};
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::higher_order_function::HigherOrderFunctionExpr;
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, is_volatile};
use futures::Stream;
use futures::stream::BoxStream;
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::{ArrowPredicate, RowSelection, RowSelector};
use parquet::arrow::{ProjectionMask, RowNumber};
use parquet::file::metadata::RowGroupMetaData;
use parquet::schema::types::SchemaDescriptor;

use crate::access_plan::{
    DeferredParquetRowSelection, ParquetAccessPlan, ParquetRowSelection, RowGroupAccess,
};
use crate::opener::{VirtualColumnsState, build_virtual_columns_state};
use crate::virtual_column::ParquetVirtualColumn;

/// The hidden column of row numbers that a file reads to fill its condition
/// cache entry when the scan reads none.
const CONDITION_ROW_NUMBER: &str = "__condition_cache_row_number";

/// How the files of a scan that record their filter number their rows: only
/// they decode a column of row numbers the scan does not read otherwise.
#[derive(Clone)]
pub(crate) struct ConditionRows {
    /// The virtual column of the row numbers.
    pub(crate) name: String,
    /// The virtual columns of a recording file, with the row numbers, if the
    /// scan's own lack them.
    pub(crate) virtual_state: Option<Arc<VirtualColumnsState>>,
}

impl ConditionRows {
    /// The row numbers of the scan's files, which read `virtual_columns` of
    /// `file_schema`, filtered by `predicate`.
    pub(crate) fn try_new(
        virtual_columns: &[FieldRef],
        file_schema: &SchemaRef,
        predicate: Option<&Arc<dyn PhysicalExpr>>,
        pushdown_filters: bool,
    ) -> Result<Self> {
        if let Some(field) = virtual_columns.iter().find(|field| {
            matches!(
                ParquetVirtualColumn::try_from(*field),
                Ok(ParquetVirtualColumn::RowNumber(_))
            )
        }) {
            return Ok(Self {
                name: field.name().clone(),
                virtual_state: None,
            });
        }
        let field = Field::new(CONDITION_ROW_NUMBER, DataType::Int64, false)
            .with_extension_type(RowNumber);
        let mut columns = virtual_columns.to_vec();
        columns.push(Arc::new(field));
        Ok(Self {
            name: CONDITION_ROW_NUMBER.to_string(),
            virtual_state: build_virtual_columns_state(
                &columns,
                file_schema,
                predicate,
                pushdown_filters,
            )?,
        })
    }
}

/// What a [`ConditionCache`](datafusion_execution::cache::condition_cache::ConditionCache)
/// knows a scan's filter on a file by.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConditionHashes {
    /// The static conjuncts of the filter, in any order: the parts no row
    /// of which they keep.
    pub(crate) fixed: Option<u64>,
    /// The static conjuncts with the TopK filters of the scan, over the
    /// scan's files: the parts no row of which they kept as the TopKs
    /// ran, which hold no row of the TopKs' output.
    pub(crate) top_k: Option<u64>,
    /// The smallest TopK that can tighten its bound from one output batch.
    /// The salt already accounts for the fetch, so this only guides batching.
    pub(crate) top_k_fetch: Option<usize>,
}

/// The hashes of `predicate` over `schema` that a
/// [`ConditionCache`](datafusion_execution::cache::condition_cache::ConditionCache) knows it
/// by; none if a conjunct is volatile, whose rows another scan would not see
/// the same, or holds a dynamic filter in another expression.
///
/// A static conjunct is hashed with its text, the types of the columns it
/// reads and the session time zone of its functions, so that two filters that
/// differ only where an expression's hash looks past are told apart. A TopK
/// filter is known by its condition salt, and the rows its bounds depend on by
/// `scan`, the hash of the scan's files and projection, if it has one; a
/// dynamic filter without a salt leaves the scan with no TopK hash.
pub(super) fn condition_hashes(
    predicate: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
    scan: Option<u64>,
) -> ConditionHashes {
    let mut top_k_fetch = None;
    let (mut fixed, mut salts, mut unsalted) = (vec![], vec![], false);
    for conjunct in split_conjunction(predicate) {
        if let Some(dynamic) = conjunct.downcast_ref::<DynamicFilterPhysicalExpr>() {
            match dynamic.condition_salt_with_fetch() {
                Some((salt, fetch)) => {
                    salts.push(salt);
                    top_k_fetch = top_k_fetch.into_iter().chain(fetch).min();
                }
                None => unsalted = true,
            }
            continue;
        }
        match conjunct_hash(conjunct, schema) {
            Some(hash) => fixed.push(hash),
            None => return ConditionHashes::default(),
        }
    }
    fixed.sort_unstable();
    fixed.dedup();
    salts.sort_unstable();
    let top_k = scan.filter(|_| !salts.is_empty() && !unsalted).map(|scan| {
        let mut hasher = DefaultHasher::new();
        PART_ROWS.hash(&mut hasher);
        fixed.hash(&mut hasher);
        salts.hash(&mut hasher);
        scan.hash(&mut hasher);
        hasher.finish()
    });
    let fixed = (!fixed.is_empty()).then(|| {
        let mut hasher = DefaultHasher::new();
        PART_ROWS.hash(&mut hasher);
        fixed.hash(&mut hasher);
        hasher.finish()
    });
    ConditionHashes {
        fixed,
        top_k,
        top_k_fetch,
    }
}

/// The hash that a [`ConditionKey`](datafusion_execution::cache::condition_cache::ConditionKey)
/// has for the static conjuncts of `predicate` on a file whose reader evaluates it over
/// `schema`; `None` if the cache keeps nothing of them.
///
/// Planning can tell from the entry how much of a file a scan with this filter still
/// reads. The scan makes the hash itself from the predicate as adapted to the file: one
/// adapted in another way finds no entry.
pub fn condition_hash(predicate: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Option<u64> {
    condition_hashes(predicate, schema, None).fixed
}

/// The hash of a static conjunct over `schema`, as [`condition_hashes`] takes
/// it; `None` if it is volatile, holds a dynamic filter, or a higher-order
/// function, whose lambda reads its batch by position and so cannot run on the
/// recording file's batch with its row numbers.
fn conjunct_hash(conjunct: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Option<u64> {
    if is_volatile(conjunct) {
        return None;
    }
    let higher_order = conjunct
        .exists(|node| Ok(node.downcast_ref::<HigherOrderFunctionExpr>().is_some()))
        .unwrap_or(true);
    if higher_order {
        return None;
    }
    let mut hasher = DefaultHasher::new();
    conjunct.hash(&mut hasher);
    conjunct.to_string().hash(&mut hasher);
    for column in collect_columns(conjunct) {
        schema
            .field_with_name(column.name())
            .ok()?
            .data_type()
            .hash(&mut hasher);
    }
    let mut dynamic = false;
    conjunct
        .apply(|node| {
            if node.downcast_ref::<DynamicFilterPhysicalExpr>().is_some() {
                dynamic = true;
                return Ok(TreeNodeRecursion::Stop);
            }
            if let Some(function) = node.downcast_ref::<ScalarFunctionExpr>() {
                function
                    .config_options()
                    .execution
                    .time_zone
                    .as_ref()
                    .map(|time_zone| time_zone.as_str())
                    .hash(&mut hasher);
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .ok()?;
    (!dynamic).then(|| hasher.finish())
}

/// The hash of the scan inputs of `files` that a TopK filter's bounds depend
/// on, with the scan's `projection`: the files, by what a
/// [`ConditionCache`](datafusion_execution::cache::condition_cache::ConditionCache)
/// knows a file by, with the access plans and row selections the scan is given
/// for them, in any order; `None` if one has rows left out of it that it reads
/// only as it opens, which change the rows that reach the TopK without a
/// change to the files.
pub(crate) fn scan_hash<'a>(
    files: impl IntoIterator<Item = &'a PartitionedFile>,
    projection: &impl std::fmt::Display,
) -> Option<u64> {
    let mut keys = vec![];
    for file in files {
        if file
            .extensions
            .get::<DeferredParquetRowSelection>()
            .is_some()
        {
            return None;
        }
        let meta = &file.object_meta;
        // What the scan reads of the file: its range, and the rows its plan or
        // selection keeps.
        let mut reads = DefaultHasher::new();
        file.range.hash(&mut reads);
        if let Some(plan) = file.extensions.get::<ParquetAccessPlan>() {
            for access in plan.inner() {
                match access {
                    RowGroupAccess::Skip => 0u8.hash(&mut reads),
                    RowGroupAccess::Scan => 1u8.hash(&mut reads),
                    RowGroupAccess::Selection(selection) => {
                        2u8.hash(&mut reads);
                        hash_selection(selection, &mut reads);
                    }
                }
            }
        }
        if let Some(selection) = file.extensions.get::<ParquetRowSelection>() {
            3u8.hash(&mut reads);
            hash_selection(selection.selection(), &mut reads);
        }
        keys.push((
            meta.location.as_ref(),
            meta.size,
            meta.e_tag.as_deref(),
            reads.finish(),
        ));
    }
    keys.sort_unstable();
    keys.dedup();
    let mut hasher = DefaultHasher::new();
    keys.hash(&mut hasher);
    projection.to_string().hash(&mut hasher);
    Some(hasher.finish())
}

fn hash_selection(selection: &RowSelection, hasher: &mut impl Hasher) {
    for selector in selection.iter() {
        (selector.row_count, selector.skip).hash(hasher);
    }
}

/// Leaves out of `access_plan` the parts that `entry` names, and returns the
/// number of rows that left out.
pub(super) fn skip_unmatched(
    access_plan: &mut ParquetAccessPlan,
    entry: &ConditionEntry,
    row_groups: &[RowGroupMetaData],
) -> usize {
    let mut skipped = 0;
    for idx in access_plan.row_group_indexes() {
        let Some(skipped_parts) = entry.skippable(idx) else {
            continue;
        };
        let rows = row_groups[idx].num_rows() as usize;
        let before = selected_rows(&access_plan.inner()[idx], rows);
        access_plan.scan_selection(idx, part_selection(&skipped_parts, rows));
        let after = selected_rows(&access_plan.inner()[idx], rows);
        if after == 0 {
            access_plan.skip(idx);
        }
        skipped += before - after;
    }
    skipped
}

/// The rows of a row group of `rows` rows that `access` reads.
fn selected_rows(access: &RowGroupAccess, rows: usize) -> usize {
    match access {
        RowGroupAccess::Skip => 0,
        RowGroupAccess::Scan => rows,
        RowGroupAccess::Selection(selection) => selection.row_count(),
    }
}

/// The rows of a row group of `rows` rows but those of the parts whose bits
/// `unmatched` sets.
fn part_selection(unmatched: &[u64], rows: usize) -> RowSelection {
    let mut selectors = vec![];
    let mut row = 0;
    while row < rows {
        let part = row / PART_ROWS;
        let skip = is_set(unmatched, part);
        let end = rows.min(end_of_run(unmatched, part, skip) * PART_ROWS);
        selectors.push(match skip {
            true => RowSelector::skip(end - row),
            false => RowSelector::select(end - row),
        });
        row = end;
    }
    RowSelection::from(selectors)
}

/// The first index from `start` on whose bit is not `value`, which that of
/// `start` is. The bits past the end of `bits` are not set.
fn end_of_run(bits: &[u64], start: usize, value: bool) -> usize {
    let mut index = start;
    while let Some(&word) = bits.get(index / 64) {
        let other = if value { !word } else { word } >> (index % 64);
        if other != 0 {
            return index + other.trailing_zeros() as usize;
        }
        index = (index / 64 + 1) * 64;
    }
    if value { index } else { usize::MAX / PART_ROWS }
}

fn is_set(bits: &[u64], index: usize) -> bool {
    bits.get(index / 64)
        .is_some_and(|word| word & (1 << (index % 64)) != 0)
}

fn set(bits: &mut [u64], index: usize) {
    if let Some(word) = bits.get_mut(index / 64) {
        *word |= 1 << (index % 64);
    }
}

/// The parts of a row group of `rows` rows that `access` reads every row of,
/// one bit each.
fn read_parts(access: &RowGroupAccess, rows: usize) -> Vec<u64> {
    let count = parts(rows);
    let mut bits = vec![0; count.div_ceil(64)];
    match access {
        RowGroupAccess::Skip => {}
        RowGroupAccess::Scan => (0..count).for_each(|part| set(&mut bits, part)),
        RowGroupAccess::Selection(selection) => {
            let mut read = vec![0; count];
            let mut row = 0;
            for selector in selection.iter() {
                if !selector.skip {
                    let end = row + selector.row_count;
                    let mut start = row;
                    while start < end {
                        let part = start / PART_ROWS;
                        let part_end = ((part + 1) * PART_ROWS).min(end);
                        read[part] += part_end - start;
                        start = part_end;
                    }
                }
                row += selector.row_count;
            }
            for (part, &read) in read.iter().enumerate() {
                if read == PART_ROWS.min(rows - part * PART_ROWS) {
                    set(&mut bits, part);
                }
            }
        }
    }
    bits
}

/// What one file's scan learns of its static filter as it reads the file.
#[derive(Debug)]
pub(crate) struct ConditionRecorder {
    entry: Arc<ConditionEntry>,
    /// The file row number each row group starts at.
    row_group_starts: Vec<i64>,
    /// The row groups the scan reads, each with the parts it reads every row
    /// of.
    read: Vec<(usize, Vec<u64>)>,
    /// For each row group, the parts with a row that the filter keeps.
    matched: Mutex<Vec<Vec<u64>>>,
    /// Whether the rows noted are those that pass all the scan's filters,
    /// rather than its static ones.
    observes_output: bool,
    /// Set if the recorder could not note the rows of a batch: it then
    /// records nothing.
    abandoned: AtomicBool,
}

impl ConditionRecorder {
    /// The recorder of a file whose `access_plan` the scan reads, into `entry`,
    /// of the rows that pass all the scan's filters if `observes_output`, else
    /// its static ones.
    pub(super) fn new(
        entry: Arc<ConditionEntry>,
        access_plan: &ParquetAccessPlan,
        row_groups: &[RowGroupMetaData],
        observes_output: bool,
    ) -> Self {
        let mut start = 0;
        let row_group_starts = row_groups
            .iter()
            .map(|row_group| {
                let first = start;
                start += row_group.num_rows();
                first
            })
            .collect();
        let read = access_plan
            .row_group_indexes()
            .into_iter()
            .map(|idx| {
                let rows = row_groups[idx].num_rows() as usize;
                (idx, read_parts(&access_plan.inner()[idx], rows))
            })
            .collect();
        let matched = row_groups
            .iter()
            .map(|row_group| vec![0; parts(row_group.num_rows() as usize).div_ceil(64)])
            .collect();
        Self {
            entry,
            row_group_starts,
            read,
            matched: Mutex::new(matched),
            observes_output,
            abandoned: AtomicBool::new(false),
        }
    }

    /// Whether the rows to note are those that pass all the scan's filters,
    /// rather than its static ones.
    pub(crate) fn observes_output(&self) -> bool {
        self.observes_output
    }

    /// Notes the parts of the rows of a decoded batch, numbered
    /// `row_numbers` in the file, that `kept` keeps, or all of them.
    pub(crate) fn observe(&self, row_numbers: &Int64Array, kept: Option<&BooleanArray>) {
        let kept_rows: Vec<i64>;
        let rows = match kept {
            Some(kept) => {
                let kept = match kept.nulls() {
                    Some(nulls) => kept.values() & nulls.inner(),
                    None => kept.values().clone(),
                };
                kept_rows = kept.set_indices().map(|i| row_numbers.value(i)).collect();
                &kept_rows
            }
            None => row_numbers.values().as_ref(),
        };
        let mut matched = self.matched.lock();
        let mut i = 0;
        while let Some(&row) = rows.get(i) {
            let group = self
                .row_group_starts
                .partition_point(|&start| start <= row)
                .saturating_sub(1);
            let start = self.row_group_starts[group];
            let part = (row - start) as usize / PART_ROWS;
            set(&mut matched[group], part);
            // The rows after it of the same part, which mostly come next;
            // the last part of a row group may end before the others do.
            let end = self
                .row_group_starts
                .get(group + 1)
                .copied()
                .unwrap_or(i64::MAX);
            let first = start + (part * PART_ROWS) as i64;
            let part_rows = first..(first + PART_ROWS as i64).min(end);
            i += 1 + rows[i + 1..]
                .iter()
                .take_while(|row| part_rows.contains(row))
                .count();
        }
    }

    /// Records the parts the scan read every row of and kept none of.
    fn finish(&self) {
        if self.abandoned.load(Ordering::Relaxed) {
            return;
        }
        let matched = self.matched.lock();
        for (idx, read) in &self.read {
            let unmatched: Vec<u64> = read
                .iter()
                .zip(&matched[*idx])
                .map(|(read, matched)| read & !matched)
                .collect();
            self.entry.record(*idx, &unmatched);
        }
    }
}

/// Notes, while decoding, the rows that the predicates of a row filter ahead
/// of it keep, by the row numbers the decoder gives the rows of each
/// predicate, and keeps them all.
#[derive(Clone)]
pub(crate) struct RecordingPredicate {
    recorder: Arc<ConditionRecorder>,
    /// The virtual column of the row numbers.
    row_number: String,
    /// No column of the file: the decoder adds its virtual columns.
    projection: ProjectionMask,
}

impl RecordingPredicate {
    /// The predicate that notes the rows for `recorder` by the virtual column
    /// `row_number`, of a file of `schema`.
    pub(crate) fn new(
        recorder: Arc<ConditionRecorder>,
        row_number: &str,
        schema: &SchemaDescriptor,
    ) -> Self {
        Self {
            recorder,
            row_number: row_number.to_string(),
            projection: ProjectionMask::leaves(schema, std::iter::empty()),
        }
    }
}

impl ArrowPredicate for RecordingPredicate {
    fn projection(&self) -> &ProjectionMask {
        &self.projection
    }

    fn evaluate(
        &mut self,
        batch: RecordBatch,
    ) -> std::result::Result<BooleanArray, ArrowError> {
        match batch
            .column_by_name(&self.row_number)
            .and_then(|column| column.as_primitive_opt::<Int64Type>())
        {
            Some(row_numbers) => self.recorder.observe(row_numbers, None),
            None => self.recorder.abandoned.store(true, Ordering::Relaxed),
        }
        Ok(BooleanArray::new(
            BooleanBuffer::new_set(batch.num_rows()),
            None,
        ))
    }
}

/// A file's batches, after which its [`ConditionRecorder`] records what the
/// scan learned; nothing if the stream is dropped or fails before its end.
pub(super) fn recording(
    stream: BoxStream<'static, Result<RecordBatch>>,
    recorder: Arc<ConditionRecorder>,
) -> BoxStream<'static, Result<RecordBatch>> {
    Box::pin(RecordingStream {
        stream,
        recorder: Some(recorder),
    })
}

struct RecordingStream {
    stream: BoxStream<'static, Result<RecordBatch>>,
    recorder: Option<Arc<ConditionRecorder>>,
}

impl Stream for RecordingStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let polled = self.stream.as_mut().poll_next(cx);
        match &polled {
            Poll::Ready(None) => {
                if let Some(recorder) = self.recorder.take() {
                    recorder.finish();
                }
            }
            Poll::Ready(Some(Err(_))) => self.recorder = None,
            _ => {}
        }
        polled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::ObjectMeta;

    #[test]
    fn parts_read_in_full() {
        let rows = 2 * PART_ROWS + 10;
        assert_eq!(read_parts(&RowGroupAccess::Scan, rows), vec![0b111]);
        assert_eq!(read_parts(&RowGroupAccess::Skip, rows), vec![0]);
        // Skips one row of the first part and reads the others whole.
        let selection =
            RowSelection::from(vec![RowSelector::skip(1), RowSelector::select(rows - 1)]);
        assert_eq!(
            read_parts(&RowGroupAccess::Selection(selection), rows),
            vec![0b110]
        );
    }

    #[test]
    fn recording_predicate_notes_the_rows_the_predicates_ahead_keep() {
        use arrow::array::{Int64Array, RecordBatch};
        use arrow::datatypes::Field;
        use bytes::Bytes;
        use datafusion_execution::cache::condition_cache::{
            ConditionCache, ConditionKey,
        };
        use parquet::arrow::ArrowWriter;
        use parquet::arrow::arrow_reader::{
            ArrowPredicateFn, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
            RowFilter,
        };

        let rows = 3 * PART_ROWS;
        let batch = RecordBatch::try_from_iter([(
            "a",
            Arc::new(Int64Array::from_iter_values(0..rows as i64)) as _,
        )])
        .unwrap();
        let mut file = vec![];
        let mut writer = ArrowWriter::try_new(&mut file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let row_number = Field::new("row_number", DataType::Int64, false)
            .with_extension_type(RowNumber);
        let options = ArrowReaderOptions::new()
            .with_virtual_columns(vec![Arc::new(row_number)])
            .unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
            Bytes::from(file),
            options,
        )
        .unwrap();
        let cache = ConditionCache::new(1 << 20);
        let meta = ObjectMeta {
            location: "a.parquet".into(),
            last_modified: Default::default(),
            size: 1,
            e_tag: None,
            version: None,
        };
        let entry = cache.get_or_insert(&ConditionKey::new(&meta, 0), &[rows]);
        let row_groups = builder.metadata().row_groups().to_vec();
        let recorder = Arc::new(ConditionRecorder::new(
            Arc::clone(&entry),
            &ParquetAccessPlan::new_all(1),
            &row_groups,
            false,
        ));
        let a = ProjectionMask::leaves(builder.parquet_schema(), [0]);
        // The static filter keeps the first part and some rows of the
        // second; the dynamic one after the recorder rejects every row.
        let fixed = ArrowPredicateFn::new(a.clone(), |batch: RecordBatch| {
            let a = batch.column(0).as_primitive::<Int64Type>();
            Ok(a.iter()
                .map(|a| a.map(|a| a < PART_ROWS as i64 + 5))
                .collect())
        });
        let dynamic = ArrowPredicateFn::new(a, |batch: RecordBatch| {
            Ok(BooleanArray::from(vec![false; batch.num_rows()]))
        });
        let recording = RecordingPredicate::new(
            Arc::clone(&recorder),
            "row_number",
            builder.parquet_schema(),
        );
        let reader = builder
            .with_row_filter(RowFilter::new(vec![
                Box::new(fixed),
                Box::new(recording),
                Box::new(dynamic),
            ]))
            .build()
            .unwrap();
        assert_eq!(
            reader.map(|batch| batch.unwrap().num_rows()).sum::<usize>(),
            0
        );
        recorder.finish();
        assert_eq!(entry.unmatched(0), Some(vec![0b100]));
    }

    #[test]
    fn scans_of_other_rows_hash_apart() {
        let file = || PartitionedFile::new("a.parquet", 100);
        let hash = |files: Vec<PartitionedFile>| scan_hash(files.iter(), &"a");
        let both = hash(vec![file(), PartitionedFile::new("b.parquet", 10)]);
        assert!(both.is_some());
        assert_eq!(
            hash(vec![PartitionedFile::new("b.parquet", 10), file()]),
            both
        );
        assert_ne!(hash(vec![file()]), both);
        assert_ne!(scan_hash([file()].iter(), &"b"), hash(vec![file()]));
        // The rows a plan keeps of a file are part of what the scan reads.
        let mut plan = ParquetAccessPlan::new_all(2);
        plan.skip(1);
        let planned = file().with_extension(plan);
        assert_ne!(hash(vec![planned]), hash(vec![file()]));
    }

    #[test]
    fn rows_of_the_next_row_group_note_their_own_part() {
        use datafusion_execution::cache::condition_cache::{
            ConditionCache, ConditionKey,
        };
        use parquet::file::metadata::RowGroupMetaData;
        use parquet::schema::types::{SchemaDescriptor, Type};

        // Two row groups of ten rows: one short part each.
        let schema = Arc::new(SchemaDescriptor::new(Arc::new(
            Type::group_type_builder("schema").build().unwrap(),
        )));
        let row_group = || {
            RowGroupMetaData::builder(Arc::clone(&schema))
                .set_num_rows(10)
                .build()
                .unwrap()
        };
        let row_groups = vec![row_group(), row_group()];
        let cache = ConditionCache::new(1 << 20);
        let meta = ObjectMeta {
            location: "a.parquet".into(),
            last_modified: Default::default(),
            size: 1,
            e_tag: None,
            version: None,
        };
        let entry = cache.get_or_insert(&ConditionKey::new(&meta, 0), &[10, 10]);
        let recorder = ConditionRecorder::new(
            Arc::clone(&entry),
            &ParquetAccessPlan::new_all(2),
            &row_groups,
            false,
        );
        // A row of each row group, in one batch.
        recorder.observe(&Int64Array::from(vec![9, 10]), None);
        recorder.finish();
        assert_eq!(entry.unmatched(0), None);
        assert_eq!(entry.unmatched(1), None);
        assert!(entry.recorded(1));
    }

    #[test]
    fn unmatched_parts_skipped() {
        let rows = 3 * PART_ROWS;
        let selection = part_selection(&[0b101], rows);
        assert_eq!(selection.row_count(), PART_ROWS);
        assert_eq!(
            read_parts(&RowGroupAccess::Selection(selection), rows),
            vec![0b010]
        );
    }

    #[test]
    fn selections_have_a_selector_for_each_run_of_parts() {
        let selectors = |unmatched: &[u64], rows: usize| -> Vec<(bool, usize)> {
            let selection = part_selection(unmatched, rows);
            let each = (0..parts(rows)).map(|part| {
                let len = PART_ROWS.min(rows - part * PART_ROWS);
                (is_set(unmatched, part), len)
            });
            let mut expected: Vec<(bool, usize)> = vec![];
            for (skip, len) in each {
                match expected.last_mut() {
                    Some((last, rows)) if *last == skip => *rows += len,
                    _ => expected.push((skip, len)),
                }
            }
            let selectors = selection.iter().map(|s| (s.skip, s.row_count));
            let selectors = selectors.collect::<Vec<_>>();
            assert_eq!(selectors, expected, "{unmatched:x?} {rows}");
            selectors
        };
        let rows = 130 * PART_ROWS - 1;
        assert_eq!(selectors(&[!0, !0, 0b11], rows), vec![(true, rows)]);
        assert_eq!(selectors(&[0, 0, 0], rows), vec![(false, rows)]);
        // Bits that are missing are not set.
        assert_eq!(selectors(&[!0], rows).len(), 2);
        assert_eq!(selectors(&[], rows), vec![(false, rows)]);
        assert_eq!(selectors(&[1 << 63, 1, 0b10], rows).len(), 4);
        for i in 0..200u64 {
            let word = |salt: u64| {
                let mixed = (i + salt).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                mixed & mixed.rotate_left((i % 64) as u32)
            };
            selectors(&[word(1), word(2), word(3)], rows - i as usize * 60);
        }
    }
}
