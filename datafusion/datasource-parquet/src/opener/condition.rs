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

//! What a scan learns of its static filter on a file, kept in a
//! [`ConditionCache`]: the granules in which no row satisfies it, which the
//! next scan of the file with the same filter skips.
//!
//! A file records only what it evaluated: the scan reads every row group it
//! planned (no limit, no row group pruned as it reads), its dynamic filters
//! drop rows only after the static filter has kept them, and only granules all
//! of whose rows the scan read are recorded, and only once it has read them
//! all. Rows a deletion vector removes, rows of another part of the file and
//! pages the page index ruled out leave their granules unrecorded.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::array::{Array, BooleanArray, Int64Array};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_execution::cache::condition_cache::{
    ConditionEntry, GRANULE_ROWS, granules,
};
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, is_volatile};
use futures::Stream;
use futures::stream::BoxStream;
use parking_lot::Mutex;
use parquet::arrow::RowNumber;
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use parquet::file::metadata::RowGroupMetaData;

use crate::access_plan::{ParquetAccessPlan, RowGroupAccess};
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

/// The hash of the static conjuncts of `predicate` over `schema`, in any order,
/// that a [`ConditionCache`] knows them by; `None` if there are none or one is
/// volatile, whose rows another scan would not see the same.
///
/// A conjunct is hashed with its text, the types of the columns it reads and
/// the session time zone of its functions, so that two filters that differ
/// only where an expression's hash looks past are told apart.
pub(super) fn condition_hash(
    predicate: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Option<u64> {
    let mut conjuncts = vec![];
    for conjunct in split_conjunction(predicate) {
        if conjunct
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .is_some()
        {
            continue;
        }
        if is_volatile(conjunct) {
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
        conjunct
            .apply(|node| {
                if let Some(function) = node.downcast_ref::<ScalarFunctionExpr>() {
                    function
                        .config_options()
                        .execution
                        .time_zone
                        .hash(&mut hasher);
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .ok()?;
        conjuncts.push(hasher.finish());
    }
    if conjuncts.is_empty() {
        return None;
    }
    conjuncts.sort_unstable();
    conjuncts.dedup();
    let mut hasher = DefaultHasher::new();
    GRANULE_ROWS.hash(&mut hasher);
    conjuncts.hash(&mut hasher);
    Some(hasher.finish())
}

/// Leaves out of `access_plan` the granules that `entry` names, and returns the
/// number of rows that left out.
pub(super) fn skip_unmatched(
    access_plan: &mut ParquetAccessPlan,
    entry: &ConditionEntry,
    row_groups: &[RowGroupMetaData],
) -> usize {
    let mut skipped = 0;
    for idx in access_plan.row_group_indexes() {
        let Some(unmatched) = entry.unmatched(idx) else {
            continue;
        };
        let rows = row_groups[idx].num_rows() as usize;
        let before = selected_rows(&access_plan.inner()[idx], rows);
        access_plan.scan_selection(idx, granule_selection(&unmatched, rows));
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

/// The rows of a row group of `rows` rows but those of the granules whose bits
/// `unmatched` sets.
fn granule_selection(unmatched: &[u64], rows: usize) -> RowSelection {
    let selectors = (0..granules(rows))
        .map(|granule| {
            let len = GRANULE_ROWS.min(rows - granule * GRANULE_ROWS);
            if is_set(unmatched, granule) {
                RowSelector::skip(len)
            } else {
                RowSelector::select(len)
            }
        })
        .collect::<Vec<_>>();
    RowSelection::from(selectors)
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

/// The granules of a row group of `rows` rows that `access` reads every row of,
/// one bit each.
fn read_granules(access: &RowGroupAccess, rows: usize) -> Vec<u64> {
    let count = granules(rows);
    let mut bits = vec![0; count.div_ceil(64)];
    match access {
        RowGroupAccess::Skip => {}
        RowGroupAccess::Scan => (0..count).for_each(|granule| set(&mut bits, granule)),
        RowGroupAccess::Selection(selection) => {
            let mut read = vec![0; count];
            let mut row = 0;
            for selector in selection.iter() {
                if !selector.skip {
                    let end = row + selector.row_count;
                    let mut start = row;
                    while start < end {
                        let granule = start / GRANULE_ROWS;
                        let granule_end = ((granule + 1) * GRANULE_ROWS).min(end);
                        read[granule] += granule_end - start;
                        start = granule_end;
                    }
                }
                row += selector.row_count;
            }
            for (granule, &read) in read.iter().enumerate() {
                if read == GRANULE_ROWS.min(rows - granule * GRANULE_ROWS) {
                    set(&mut bits, granule);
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
    /// The row groups the scan reads, each with the granules it reads every row
    /// of.
    read: Vec<(usize, Vec<u64>)>,
    /// For each row group, the granules with a row that the static filter keeps.
    matched: Mutex<Vec<Vec<u64>>>,
}

impl ConditionRecorder {
    /// The recorder of a file whose `access_plan` the scan reads, into `entry`.
    pub(super) fn new(
        entry: Arc<ConditionEntry>,
        access_plan: &ParquetAccessPlan,
        row_groups: &[RowGroupMetaData],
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
                (idx, read_granules(&access_plan.inner()[idx], rows))
            })
            .collect();
        let matched = row_groups
            .iter()
            .map(|row_group| {
                vec![0; granules(row_group.num_rows() as usize).div_ceil(64)]
            })
            .collect();
        Self {
            entry,
            row_group_starts,
            read,
            matched: Mutex::new(matched),
        }
    }

    /// Notes the granules of the rows of a decoded batch, numbered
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
            let granule = (row - start) as usize / GRANULE_ROWS;
            set(&mut matched[group], granule);
            // The rows after it of the same granule, which mostly come next;
            // the last granule of a row group may end before the others do.
            let end = self
                .row_group_starts
                .get(group + 1)
                .copied()
                .unwrap_or(i64::MAX);
            let first = start + (granule * GRANULE_ROWS) as i64;
            let granule_rows = first..(first + GRANULE_ROWS as i64).min(end);
            i += 1 + rows[i + 1..]
                .iter()
                .take_while(|row| granule_rows.contains(row))
                .count();
        }
    }

    /// Records the granules the scan read every row of and kept none of.
    fn finish(&self) {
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

    #[test]
    fn granules_read_in_full() {
        let rows = 2 * GRANULE_ROWS + 10;
        assert_eq!(read_granules(&RowGroupAccess::Scan, rows), vec![0b111]);
        assert_eq!(read_granules(&RowGroupAccess::Skip, rows), vec![0]);
        // Skips one row of the first granule and reads the others whole.
        let selection =
            RowSelection::from(vec![RowSelector::skip(1), RowSelector::select(rows - 1)]);
        assert_eq!(
            read_granules(&RowGroupAccess::Selection(selection), rows),
            vec![0b110]
        );
    }

    #[test]
    fn rows_of_the_next_row_group_note_their_own_granule() {
        use datafusion_execution::cache::condition_cache::{
            ConditionCache, ConditionKey,
        };
        use object_store::ObjectMeta;
        use parquet::schema::types::{SchemaDescriptor, Type};

        // Two row groups of ten rows: one short granule each.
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
        );
        // A row of each row group, in one batch.
        recorder.observe(&Int64Array::from(vec![9, 10]), None);
        recorder.finish();
        assert_eq!(entry.unmatched(0), None);
        assert_eq!(entry.unmatched(1), None);
        assert!(entry.recorded(1));
    }

    #[test]
    fn unmatched_granules_skipped() {
        let rows = 3 * GRANULE_ROWS;
        let selection = granule_selection(&[0b101], rows);
        assert_eq!(selection.row_count(), GRANULE_ROWS);
        assert_eq!(
            read_granules(&RowGroupAccess::Selection(selection), rows),
            vec![0b010]
        );
    }
}
