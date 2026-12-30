// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::fingerprint::{Fingerprint, Fingerprinter, NoFingerprint, NodeFingerprint};
use crate::reuse::{PlanArtifacts, RowsDigest, artifact_key, output_reused};
use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::Poll;
use std::time::Duration;
use std::vec;

use crate::execution_plan::{
    EmissionType, boundedness_from_children, has_same_children_properties,
    plan_contains_expression_id, stub_properties,
};
use crate::filter_pushdown::{
    ChildFilterDescription, ChildPushdownResult, FilterDescription, FilterPushdownPhase,
    FilterPushdownPropagation, PushedDownPredicate,
};
use crate::joins::Map;
use crate::joins::array_map::{
    ArrayMap, PARALLEL_FILL_MIN_ROWS, PARALLEL_FILL_ROWS_PER_THREAD,
};
use crate::joins::hash_join::build_concat::{
    concat_build_batches_in_parallel, concat_compacted,
};
use crate::joins::hash_join::build_lookup::BuildLookup;
use crate::joins::hash_join::final_rows::FinalRows;
use crate::joins::hash_join::inlist_builder::{build_struct_inlist_values, list_bytes};
use crate::joins::hash_join::not_in::{NotIn, NotInBuild};
use crate::joins::hash_join::parallel_build;
use crate::joins::hash_join::shared_bounds::{
    ColumnBounds, KeySummaries, PartitionBounds, PushdownStrategy, SharedBuildAccumulator,
};
use crate::joins::hash_join::stream::{
    BuildSide, BuildSideInitialState, HashJoinStream, HashJoinStreamState,
};
use crate::joins::join_hash_map::{JoinHashMapU32, JoinHashMapU64};
use crate::joins::key_range_bitmap::KeyRangeBitmap;
use crate::joins::probe_completion::{Completion, ProbeCompletion};
use crate::joins::utils::{
    OnceAsync, OnceFut, asymmetric_join_output_partitioning, emits_unmatched_left_rows,
    is_existence_join, reorder_output_after_swap, swap_join_projection, update_hash,
};
use crate::joins::visited::Visited;
use crate::joins::{JoinOn, JoinOnRef, PartitionMode};
use crate::metrics::{Count, MetricBuilder, MetricCategory, SpillMetrics, Time};
use crate::projection::{
    EmbeddedProjection, JoinData, ProjectionExec, ProjectionExpr, try_embed_projection,
    try_pushdown_through_join_with_column_indices,
};
use crate::repartition::REPARTITION_RANDOM_STATE;
use crate::spill::spill_manager::SpillManager;
use crate::statistics::{ChildStats, StatisticsArgs, with_per_partition_fetch};
use crate::{
    ChildrenPropertiesMode, ExecutionPlanProperties, ReplaceChildrenOptions,
    validate_child_count,
};
use crate::{
    DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
    InputDistributionRequirements, Partitioning, PlanProperties,
    SendableRecordBatchStream, Statistics,
    common::can_project,
    joins::utils::{
        BuildProbeJoinMetrics, ColumnIndex, JoinFilter, JoinHashMapType,
        build_join_schema, check_join_is_valid, estimate_join_statistics,
        need_produce_result_in_final, symmetric_join_output_partitioning,
    },
    metrics::{ExecutionPlanMetricsSet, MetricsSet},
};

use arrow::array::{
    Array, ArrayRef, AsArray, GenericByteViewArray, UInt32Array, UInt64Array,
    new_empty_array,
};
use arrow::compute::kernels::cmp::not_distinct;
use arrow::compute::{concat, concat_batches, take};
use arrow::datatypes::{ByteViewType, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::util::bit_util;
use arrow_schema::{DataType, Field, Schema};
use datafusion_common::config::ConfigOptions;
use datafusion_common::float_semantics::normalize_floats;
use datafusion_common::key_summary::KeySummary;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::utils::memory::{
    RecordBatchMemoryCounter, get_record_batch_memory_size,
};
use datafusion_common::{
    JoinSide, JoinType, NullEquality, Result, ScalarValue, assert_or_internal_err,
    exec_err, internal_datafusion_err, internal_err, plan_err, project_schema,
};
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryReclaimer, MemoryReservation,
};
use datafusion_expr::Accumulator;
use datafusion_functions_aggregate_common::min_max::{MaxAccumulator, MinAccumulator};
use datafusion_physical_expr::equivalence::{
    ProjectionMapping, join_equivalence_properties,
};
use datafusion_physical_expr::expressions::{
    Column, DynamicFilterPhysicalExpr, FilterRenewal, LambdaExpr, LambdaVariable, lit,
};
use datafusion_physical_expr::projection::{ProjectionRef, combine_projections};
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::{PhysicalExpr, PhysicalExprRef};

use datafusion_common::hash_utils::RandomState;
use datafusion_common::instant::Instant;
use datafusion_physical_expr_common::physical_expr::{fmt_sql, is_volatile};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;
use futures::StreamExt;
use futures::future::{Either, ready};
use parking_lot::Mutex;

use super::partitioned_hash_eval::SeededRandomState;
use super::spill::{
    GroupJoin, JoinSpill, Room, SpilledBuild, SpillingBuild, grow_or_fund,
};
use crate::reclaim::{ClearOnDrop, Parking};

mod prepared;
pub use prepared::PreparedHashJoinBuild;

/// Hard-coded seed to ensure hash values from the hash join differ from `RepartitionExec`, avoiding collisions.
pub const HASH_JOIN_SEED: SeededRandomState =
    SeededRandomState::with_seed(12210250226015887276);

const ARRAY_MAP_CREATED_COUNT_METRIC_NAME: &str = "array_map_created_count";

/// The least density of the keys of one partition of a hash-partitioned build
/// side for an [`ArrayMap`] to index them: at most 16 of its 4-byte slots per
/// row.
const MIN_PARTITIONED_KEY_DENSITY: f64 = 1.0 / 16.0;

/// Decides whether the build side should be joined with an [`ArrayMap`]
/// (perfect hash join), returning the `(min, max)` key range to build it over.
///
/// On `Some`, the memory of the [`ArrayMap`] has already been added to
/// `reservation`; the caller concatenates the build batches and creates the map
/// with [`ArrayMap::try_new`].
///
/// The partitions of a hash-partitioned build side each hold about an equal
/// share of its keys, spread over the whole range of them: one with
/// `build_partitions` partitions needs that many times less density of its
/// keys than a whole build side does, down to [`MIN_PARTITIONED_KEY_DENSITY`].
#[expect(clippy::too_many_arguments)]
fn array_map_key_range(
    bounds: Option<&PartitionBounds>,
    schema: &SchemaRef,
    batches: &[RecordBatch],
    on_left: &[PhysicalExprRef],
    reservation: &mut MemoryReservation,
    headroom: &mut usize,
    perfect_hash_join_small_build_threshold: usize,
    perfect_hash_join_min_key_density: f64,
    null_equality: NullEquality,
    build_partitions: usize,
) -> Result<Option<(u64, u64)>> {
    // `bounds` are also collected for dynamic filters, on any key type, so the
    // key type cannot be inferred from their presence.
    if !is_perfect_hash_join_candidate(on_left, schema)? {
        return Ok(None);
    }

    if null_equality == NullEquality::NullEqualsNull {
        for batch in batches.iter() {
            let arrays = evaluate_expressions_to_arrays(on_left, batch)?;
            if arrays[0].null_count() > 0 {
                return Ok(None);
            }
        }
    }

    let (min_val, max_val) = if let Some(bounds) = bounds {
        let (min_val, max_val) = if let Some(cb) = bounds.get_column_bounds(0) {
            (cb.min.clone(), cb.max.clone())
        } else {
            return Ok(None);
        };

        if min_val.is_null() || max_val.is_null() {
            return Ok(None);
        }

        if min_val > max_val {
            return internal_err!("min_val>max_val");
        }

        if let Some((mi, ma)) =
            ArrayMap::key_to_u64(&min_val).zip(ArrayMap::key_to_u64(&max_val))
        {
            (mi, ma)
        } else {
            return Ok(None);
        }
    } else {
        return Ok(None);
    };

    let range = ArrayMap::calculate_range(min_val, max_val);
    let num_row: usize = batches.iter().map(|x| x.num_rows()).sum();

    // TODO: support create ArrayMap<u64>
    if num_row >= u32::MAX as usize {
        return Ok(None);
    }

    // When the key range spans the full integer domain (e.g. i64::MIN to i64::MAX),
    // range is u64::MAX and `range + 1` below would overflow.
    if range == usize::MAX as u64 {
        return Ok(None);
    }

    let dense_ratio = (num_row as f64) / ((range + 1) as f64);
    let min_key_density = if build_partitions > 1 {
        (perfect_hash_join_min_key_density / build_partitions as f64)
            .max(MIN_PARTITIONED_KEY_DENSITY)
    } else {
        perfect_hash_join_min_key_density
    };

    if range >= perfect_hash_join_small_build_threshold as u64
        && dense_ratio <= min_key_density
    {
        return Ok(None);
    }

    let mem_size = ArrayMap::estimate_memory_size(min_val, max_val, num_row);
    // The array map only speeds the join up: without room for it, the join uses a hash map. What
    // it takes beyond `headroom` it asks the pool for as optional work, which neither waits nor
    // makes room.
    let held = mem_size.min(*headroom);
    if mem_size > held && reservation.try_grow_optional(mem_size - held).is_err() {
        return Ok(None);
    }
    *headroom -= held;
    reservation.backed(held);

    Ok(Some((min_val, max_val)))
}

/// The build side's join key values with each distinct key once, from one row of
/// each key the map holds; `None` if the map cannot tell its keys' rows, or if two
/// keys share a hash, which the rows of each hash are checked for. Rows with a key
/// the map omits, such as a NULL one that matches nothing, are left out.
fn distinct_key_values(map: &Map, values: &[ArrayRef]) -> Result<Option<Vec<ArrayRef>>> {
    let take_rows = |rows: Vec<u64>| -> Result<Vec<ArrayRef>> {
        let rows = UInt64Array::from(rows);
        Ok(values
            .iter()
            .map(|array| take(array.as_ref(), &rows, None))
            .collect::<std::result::Result<_, _>>()?)
    };
    let rows = match map {
        Map::ArrayMap(array_map) => return take_rows(array_map.first_rows()).map(Some),
        Map::HashMap(hash_map) => match hash_map.rows_by_hash() {
            Some(rows) => rows,
            None => return Ok(None),
        },
    };
    let distinct = take_rows(rows.first)?;
    if !rows.others.is_empty() {
        let others = UInt64Array::from(rows.others);
        let owners = UInt32Array::from(rows.owners);
        for (array, keys) in values.iter().zip(&distinct) {
            let other = take(array.as_ref(), &others, None)?;
            let owner = take(keys.as_ref(), &owners, None)?;
            match not_distinct(&other, &owner) {
                Ok(same) if same.true_count() == same.len() => {}
                _ => return Ok(None),
            }
        }
    }
    Ok(Some(distinct))
}

#[cfg(test)]
mod distinct_key_tests {
    use super::*;
    use crate::joins::join_hash_map::JoinHashMapU32;
    use arrow::array::{AsArray, Int32Array};
    use arrow::datatypes::Int32Type;

    /// A map of rows with `hashes`, added as the hash join adds them.
    fn map(hashes: &[u64]) -> Map {
        let mut map = JoinHashMapU32::with_capacity(hashes.len());
        map.update_from_iter(Box::new(hashes.iter().enumerate().rev()), 0);
        Map::HashMap(Box::new(map))
    }

    #[test]
    fn duplicate_keys_are_listed_once() {
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![3, 3, 8, 3, 8, 8, 8]));
        let hashes: Vec<u64> = vec![30, 30, 80, 30, 80, 80, 80];
        let listed = distinct_key_values(&map(&hashes), &[keys])
            .unwrap()
            .unwrap();
        let mut values: Vec<i32> =
            listed[0].as_primitive::<Int32Type>().values().to_vec();
        values.sort_unstable();
        assert_eq!(values, vec![3, 8]);
    }

    #[test]
    fn keys_that_share_a_hash_are_not_listed() {
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![3, 4, 3]));
        assert!(
            distinct_key_values(&map(&[1, 1, 1]), &[keys])
                .unwrap()
                .is_none()
        );
    }
}

/// A column is copied to buffers of its size if that frees at least this many
/// bytes, and a sixteenth of what its rows need: a copy takes a pass over the
/// rows, and both copies for a moment, which a few bytes do not repay.
const SPARE_BYTES: usize = 1024;

/// The bytes that `column` takes in buffers of the size that its rows need,
/// if it holds more and a copy is worth it: as a slice of a larger array, or
/// as views of strings whose buffers hold strings of other rows.
fn compacted_size(column: &ArrayRef) -> Option<usize> {
    let held = column.get_buffer_memory_size();
    let needed = match column.data_type() {
        DataType::Utf8View => view_bytes(column.as_string_view()),
        DataType::BinaryView => view_bytes(column.as_binary_view()),
        _ => column.to_data().get_slice_memory_size().ok()?,
    };
    let spare = held.saturating_sub(needed);
    (spare >= SPARE_BYTES && spare >= needed / 16).then_some(needed)
}

/// `column` in buffers of the size that its rows need: see
/// [`compacted_size`].
fn compact(column: &ArrayRef) -> ArrayRef {
    if compacted_size(column).is_none() {
        return Arc::clone(column);
    }
    match column.data_type() {
        DataType::Utf8View => Arc::new(column.as_string_view().gc()),
        DataType::BinaryView => Arc::new(column.as_binary_view().gc()),
        // Joined with no rows, the rows are copied to buffers of their size.
        data_type => {
            let none = new_empty_array(data_type);
            concat(&[column.as_ref(), none.as_ref()])
                .unwrap_or_else(|_| Arc::clone(column))
        }
    }
}

/// The bytes that the views of `array` need: the views, the strings that
/// are not in them, and the nulls.
pub(super) fn view_bytes<T: ByteViewType + ?Sized>(
    array: &GenericByteViewArray<T>,
) -> usize {
    let nulls = array.nulls().map_or(0, |nulls| nulls.buffer().len());
    size_of_val(array.views().as_ref()) + array.total_buffer_bytes_used() + nulls
}

/// What a join builds of the rows of its left (build) side: it depends on the
/// rows and on how the join keys them, and on nothing of the probe side or of
/// the execution that built it, so that executions can share it.
#[derive(Clone)]
pub(super) struct JoinBuild {
    payload_schema: Option<SchemaRef>,
    /// Keep the cached representation pinned while a query uses shared buffers.
    cache_parent: Option<Arc<JoinBuild>>,
    /// Charge the decoded columns for the lifetime of this query-owned build.
    decode_memory: Option<Arc<MemoryReservation>>,
    /// The hash table with indices into `batch`
    /// Arc is used to allow sharing with SharedBuildAccumulator for hash map pushdown
    map: Arc<Map>,
    /// The memory that the hash table holds.
    map_size: usize,
    /// The input rows for the build side
    batch: RecordBatch,
    /// Evaluated build-side key expressions, with float `-0.0` rewritten to
    /// `+0.0` so probe batches can compare against them without scanning the
    /// build side again. The dynamic filters (`bounds`, `membership`) and
    /// the `NOT IN` NULL masks were computed from the original keys in
    /// `collect_left_input`.
    values: Vec<ArrayRef>,
    /// The bounds of each join key column, if they were computed and the
    /// build side has rows, with the summaries of the keys if they were
    /// summarized.
    bounds: Option<PartitionBounds>,
    /// How the keys in `bounds` were summarized, if they were.
    summary_shape: Option<SummaryShape>,
    /// Membership testing strategy for filter pushdown
    /// Contains either InList values for small build sides or hash table reference for large build sides
    membership: PushdownStrategy,
    /// The time it took to collect the rows and to build the table.
    elapsed: Duration,
}

/// How a join summarizes the values of its build keys (see [`KeySummary`]): in at most
/// `max_intervals` intervals each, leaving out only gaps between keys at least as wide as the
/// key's entry of `min_gaps` (see [`HashJoinExec::key_summary_min_gaps`]).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SummaryShape {
    max_intervals: usize,
    min_gaps: Vec<u64>,
}

impl SummaryShape {
    /// The summary of the values `arrays` of the key at `key`.
    fn summarize(
        &self,
        key: usize,
        arrays: &[ArrayRef],
    ) -> Result<Option<Arc<KeySummary>>> {
        let min_gap = self.min_gaps.get(key).copied().map_or(0, u128::from);
        KeySummary::try_new_with_min_gap(arrays, self.max_intervals, min_gap)
            .map(|summary| summary.map(Arc::new))
    }
}

/// How a join under `config` with the join keys `on_left` summarizes them for its dynamic
/// filter, if it does: if `key_summaries`, leaving out gaps narrower than `min_gaps`.
fn key_summary_shape(
    config: &ConfigOptions,
    on_left: &[PhysicalExprRef],
    key_summaries: bool,
    min_gaps: &[u64],
) -> Option<SummaryShape> {
    (key_summaries
        && config.optimizer.hash_join_key_summary_pushdown
        && !on_left.iter().any(is_volatile))
    .then(|| SummaryShape {
        max_intervals: config.optimizer.hash_join_key_summary_max_intervals,
        min_gaps: min_gaps.to_vec(),
    })
}

/// The arrays of `list`, the values of an IN list of `keys` join keys for a
/// dynamic filter: the list itself for one key, or else the fields of the
/// struct of the keys that it is.
fn list_arrays(list: &ArrayRef, keys: usize) -> Vec<ArrayRef> {
    match list.as_struct_opt() {
        Some(list) if keys > 1 => list.columns().to_vec(),
        _ => vec![Arc::clone(list)],
    }
}

mod payload;
mod policy;
pub use policy::JoinBuildHistory;

fn pack_unique(rows: usize, hashes: usize, index: bool) -> bool {
    (256..=(1 << 30)).contains(&rows) && hashes == rows && index
}

impl JoinBuild {
    /// The memory that the build holds, counting once the buffers that its
    /// rows and its key values share.
    fn size(&self) -> usize {
        let mut counter = RecordBatchMemoryCounter::new();
        let summaries = self.bounds.as_ref().and_then(PartitionBounds::summaries);
        let summary_bytes: usize = summaries
            .into_iter()
            .flatten()
            .flatten()
            .map(|s| s.size())
            .sum();
        let mut size = counter.count_batch(&self.batch) + self.map_size + summary_bytes;
        for key in &self.values {
            size += counter.count_array(key.as_ref());
        }
        match &self.membership {
            PushdownStrategy::InList(list) => size += counter.count_array(list.as_ref()),
            PushdownStrategy::Map(_, Some(bitmap)) => size += bitmap.size(),
            PushdownStrategy::Map(_, None) | PushdownStrategy::Empty => {}
        }
        size
    }

    /// The bytes that [`Self::compacted`] allocates at most: the copies of
    /// columns, and a table for the hashes, which exist beside what they
    /// replace until it is let go.
    fn copies(&self, index: bool) -> usize {
        let columns = self.batch.columns();
        let keys = self
            .values
            .iter()
            .filter(|values| !columns.iter().any(|column| Arc::ptr_eq(column, values)));
        let listed = match &self.membership {
            PushdownStrategy::InList(list) => list_arrays(list, self.values.len()),
            _ => vec![],
        };
        let listed = listed.iter().filter(|listed| {
            !columns
                .iter()
                .chain(&self.values)
                .any(|key| Arc::ptr_eq(key, listed))
        });
        let copied = columns
            .iter()
            .chain(keys)
            .chain(listed)
            .filter_map(compacted_size)
            .sum::<usize>();
        // A table shrinks to the size of one for a row of each hash, and
        // keeps the chain of every row: the groups are new.
        let Map::HashMap(map) = self.map.as_ref() else {
            return copied;
        };
        let (rows, hashes) = (self.batch.num_rows(), map.len());
        let (table, chain) = match rows > u32::MAX as usize {
            true => (JoinHashMapU64::size_for(hashes), size_of::<u64>()),
            false => (JoinHashMapU32::size_for(hashes), size_of::<u32>()),
        };
        let groups = table - hashes * chain;
        let shrink_bytes = if groups + rows * chain < self.map_size {
            groups
        } else {
            0
        };
        // Packing can reject a skewed hash distribution and then shrink the
        // original index. The two allocations happen sequentially.
        let pack_bytes = if pack_unique(rows, hashes, index) {
            // u32 bucket cursors, byte offsets with an absolute u32 every 32
            // buckets, and one 64-bit word per row.
            let buckets = rows.next_power_of_two();
            (buckets + 1)
                .saturating_mul(5)
                .saturating_add((buckets / 32 + 1).saturating_mul(4))
                .saturating_add(rows.saturating_mul(8))
        } else {
            0
        };
        copied.saturating_add(pack_bytes.max(shrink_bytes))
    }

    /// The build in no more memory than it needs, for a build that is kept
    /// beyond the join that built it: columns whose buffers hold more than
    /// their rows, as the views of strings that point into the buffers of
    /// the batches they were read from, are copied to buffers of their size,
    /// and the hash table is shrunk to the hashes it holds. The rows stay in
    /// their order, so the table indexes them as before and probes find
    /// what they found in `self`.
    fn compacted(self, index: bool) -> Result<Self> {
        let JoinBuild {
            payload_schema: _,
            cache_parent: _,
            decode_memory: _,
            mut map,
            mut map_size,
            batch,
            values: keys,
            bounds,
            summary_shape,
            membership,
            elapsed,
        } = self;
        let columns = batch.columns().iter().map(compact).collect::<Vec<_>>();
        // A key that is a column of the build side is that column, compacted
        // once.
        let values = keys
            .iter()
            .map(|values| {
                let column = batch.columns().iter().position(|c| Arc::ptr_eq(c, values));
                column.map_or_else(|| compact(values), |c| Arc::clone(&columns[c]))
            })
            .collect::<Vec<_>>();
        let rows = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        let old_columns = batch.columns().to_vec();
        let batch = RecordBatch::try_new_with_options(batch.schema(), columns, &rows)?;
        // A filter that looks rows up in the table holds it too: it is let go
        // while the table shrinks, and made again of the table shrunk. A list
        // stays a list, so that a join that takes the build pushes down the
        // filter that one that builds it does: a list of the keys is made
        // again of the keys compacted, and one of each key once, of its
        // values compacted, as views of strings may hold the buffers of all
        // the rows. The bitmap of the keys that a lookup in the table prunes
        // with stays as it is.
        let membership = match membership {
            PushdownStrategy::Map(shared, bitmap) => {
                drop(shared);
                Err(bitmap)
            }
            PushdownStrategy::InList(list) => {
                let listed = list_arrays(&list, keys.len())
                    .iter()
                    .map(|listed| {
                        let compacted = old_columns
                            .iter()
                            .zip(batch.columns())
                            .chain(keys.iter().zip(&values))
                            .find(|(key, _)| Arc::ptr_eq(key, listed));
                        compacted.map_or_else(|| compact(listed), |(_, c)| Arc::clone(c))
                    })
                    .collect::<Vec<_>>();
                Ok(build_struct_inlist_values(&listed)?
                    .map_or(PushdownStrategy::InList(list), PushdownStrategy::InList))
            }
            PushdownStrategy::Empty => Ok(PushdownStrategy::Empty),
        };
        if let Some(Map::HashMap(hash_map)) = Arc::get_mut(&mut map) {
            if pack_unique(batch.num_rows(), hash_map.len(), index)
                && let Some((packed, size)) = hash_map.packed(batch.num_rows())
            {
                *hash_map = packed;
                map_size = size;
            } else if let Some(size) = hash_map.shrink_to_fit() {
                map_size = size;
            }
        }
        let membership = membership.unwrap_or_else(|bitmap| {
            PushdownStrategy::Map(BuildLookup::new(Arc::clone(&map)), bitmap)
        });
        Ok(JoinBuild {
            payload_schema: None,
            cache_parent: None,
            decode_memory: None,
            map,
            map_size,
            batch,
            values,
            bounds,
            summary_shape,
            membership,
            elapsed,
        })
    }

    /// The bounds of the keys of the build for an execution that pushes them
    /// down if `with_bounds`, with summaries of the keys of `summary_shape`,
    /// if any: those the build made, or made again of its keys for an
    /// execution that summarizes them otherwise, as one that takes the build
    /// from the artifacts of another session.
    fn bounds_for(
        &self,
        with_bounds: bool,
        summary_shape: Option<&SummaryShape>,
        on_left: &[PhysicalExprRef],
    ) -> Result<Option<PartitionBounds>> {
        let Some(bounds) = self.bounds.as_ref().filter(|_| with_bounds) else {
            return Ok(None);
        };
        if summary_shape == self.summary_shape.as_ref() {
            return Ok(Some(bounds.clone()));
        }
        let summaries = match summary_shape {
            Some(shape) => {
                // Of the keys as evaluated, as the build summarizes them, and not
                // of `values`, whose floats are normalized for the probe.
                let keys = evaluate_expressions_to_arrays(on_left, &self.batch)?;
                let summaries = keys
                    .iter()
                    .enumerate()
                    .map(|(key, keys)| shape.summarize(key, std::slice::from_ref(keys)))
                    .collect::<Result<Vec<_>>>()?;
                summaries.iter().any(Option::is_some).then_some(summaries)
            }
            None => None,
        };
        Ok(Some(bounds.clone().with_summaries(summaries)))
    }

    /// A digest of the rows of the build side, each with the values of its
    /// keys, that does not depend on their order.
    fn digest(&self) -> Result<RowsDigest> {
        let mut fields = self.batch.schema().fields().to_vec();
        let mut columns = self.batch.columns().to_vec();
        for values in &self.values {
            let key = Field::new("key", values.data_type().clone(), true);
            fields.push(Arc::new(key));
            columns.push(Arc::clone(values));
        }
        let rows = RecordBatchOptions::new().with_row_count(Some(self.batch.num_rows()));
        let rows = RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            columns,
            &rows,
        )?;
        let mut digest = RowsDigest::default();
        digest.add(&rows)?;
        Ok(digest)
    }

    /// Fails unless `built`, which a join on the keys `on` built again of its
    /// build side, is of the rows, the keys and the bounds of this table,
    /// which the artifacts hold for that build side.
    fn compare(&self, built: &JoinBuild, on: &[PhysicalExprRef]) -> Result<()> {
        let (kept, again) = (self.digest()?, built.digest()?);
        let difference = if kept.rows() != again.rows() {
            format!("{} rows kept and {} built", kept.rows(), again.rows())
        } else if kept != again {
            format!("{} rows of other values or keys", kept.rows())
        } else if self.bounds_for(true, built.summary_shape.as_ref(), on)? != built.bounds
        {
            "other bounds of the keys".to_string()
        } else {
            return Ok(());
        };
        let on = on.iter().map(|key| fmt_sql(key.as_ref()).to_string());
        exec_err!(
            "The table kept for reuse of the build side of the hash join on ({})              differs from the one built again: {difference}. This is a defect of              reuse: report it, and set lakeserve.reuse.enabled = false to run              without it.",
            on.collect::<Vec<_>>().join(", ")
        )
    }
}

/// What an execution does, for the artifacts of its session, with the table
/// that it builds of its build side: it keeps the table, or compares it with
/// the one that they hold.
struct BuildReuse {
    history: Option<policy::BuildHistory>,
    keeps: Keeps,
    /// The table that the artifacts hold, for the one that is built again to
    /// be compared with.
    expected: Option<Arc<JoinBuild>>,
    /// Counts the tables taken from the artifacts.
    reused: Count,
    /// Counts the tables that the artifacts keep of those built.
    kept: Count,
}

/// Where the table that a join builds is kept.
enum Keeps {
    /// The one table of a join that collects its build side is an artifact
    /// of its own.
    Collected {
        artifacts: Arc<dyn PlanArtifacts>,
        key: Fingerprint,
        /// The most bytes of a table that the session keeps.
        max_bytes: usize,
        /// Whether the session builds the table that it could take, to
        /// compare the two.
        verify: bool,
        /// The time that the tables taken had taken to build.
        saved: Time,
    },
    /// The table of one partition of a partitioned join is kept with those
    /// of the other partitions.
    Partition(PartitionBuild),
}

impl BuildReuse {
    /// The table that the artifacts hold for a join that collects its build
    /// side, if any.
    fn collected(
        &self,
        reservation: &MemoryReservation,
    ) -> Result<Option<Arc<JoinBuild>>> {
        let Keeps::Collected {
            artifacts,
            key,
            verify,
            ..
        } = &self.keeps
        else {
            return Ok(None);
        };
        let entry = if *verify {
            artifacts.peek(key)
        } else if self.admitted() {
            artifacts.begin_lookup(key)
        } else {
            return Ok(None);
        };
        let restored = match entry.and_then(|entry| entry.downcast::<JoinBuild>().ok()) {
            Some(build) => build.try_restore(reservation),
            None => Ok(None),
        };
        if !verify {
            artifacts.finish_lookup(key, matches!(restored, Ok(Some(_))));
        }
        restored
    }

    fn verifies(&self) -> bool {
        matches!(self.keeps, Keeps::Collected { verify: true, .. })
    }

    fn history(&self) -> Option<(&policy::BuildHistory, usize)> {
        match &self.keeps {
            Keeps::Collected { .. } => Some((self.history.as_ref()?, 0)),
            Keeps::Partition(p) => {
                Some((p.execution.tables.history.as_ref()?, p.execution.partition))
            }
        }
    }

    fn admitted(&self) -> bool {
        self.history().is_none_or(|(h, _)| h.admitted())
    }

    fn keeps(&self) -> bool {
        self.admitted()
            && self.expected.is_none()
            && match &self.keeps {
                Keeps::Collected { .. } => true,
                Keeps::Partition(partition) => partition.holds(),
            }
    }

    fn partition(&self) -> Option<&PartitionBuild> {
        match &self.keeps {
            Keeps::Collected { .. } => None,
            Keeps::Partition(partition) => Some(partition),
        }
    }

    fn into_partition(self) -> Option<PartitionBuild> {
        match self.keeps {
            Keeps::Collected { .. } => None,
            Keeps::Partition(partition) => Some(partition),
        }
    }

    fn needs_bounds(&self) -> bool {
        self.admitted() || self.expected.is_some()
    }

    /// Finish an in-memory build. Only the retained representation may have
    /// narrower payload columns. The current execution probes full-width rows.
    fn finish(
        &self,
        mut build: JoinBuild,
        reservation: &MemoryReservation,
        on_left: &[PhysicalExprRef],
    ) -> Result<(Arc<JoinBuild>, bool)> {
        if let Some(expected) = &self.expected {
            expected.compare(&build, on_left)?;
            return Ok((Arc::new(build), false));
        }
        let history = self.history();
        if !self.keeps() {
            if let Some((history, partition)) = history {
                // A first sighting needs only a size class; the query already
                // tracks build memory. Measure unique buffers on a repeat.
                let bytes = if history.first_sighting() {
                    reservation.size()
                } else {
                    build.size()
                };
                history.observe(partition, bytes);
            }
            return Ok((Arc::new(build), false));
        }
        let bytes = build.size();
        let layout = if let Some((history, partition)) = history {
            let limit = match &self.keeps {
                Keeps::Collected {
                    artifacts,
                    max_bytes,
                    ..
                } => artifacts.room().min(*max_bytes),
                Keeps::Partition(p) => {
                    let t = &p.execution.tables;
                    t.artifacts.room().min(t.max_bytes)
                }
            };
            history.observe(partition, bytes);
            history.choose(&build, bytes, limit)
        } else {
            policy::Layout::default()
        };
        let copies = build.copies(layout.index);
        if reservation.try_grow_optional(copies).is_ok() {
            build = build.compacted(layout.index)?;
            let freed = copies.saturating_add(bytes.saturating_sub(build.size()));
            reservation.shrink(freed.min(reservation.size()));
        }
        if layout.values {
            let scratch = build.packing_bytes();
            if scratch > 0 && reservation.try_grow_optional(scratch).is_ok() {
                if let Some((packed, allocated)) = build.pack_payload()? {
                    let packed = Arc::new(packed);
                    let held = self.keep(&packed);
                    if Arc::strong_count(&packed) > 1 {
                        build.cache_parent = Some(packed);
                    }
                    // Pending partitions pay for the additional columns until the group
                    // is committed to the cache. A declined insert pays for no copies.
                    reservation.shrink(if held { scratch - allocated } else { scratch });
                    return Ok((Arc::new(build), held));
                }
                reservation.shrink(scratch);
            }
        }
        let build = Arc::new(build);
        let held = self.keep(&build);
        Ok((build, held))
    }

    /// Counts `build` as taken from the artifacts.
    fn taken(&self, build: &JoinBuild) {
        self.reused.add(1);
        if let Keeps::Collected { saved, .. } = &self.keeps {
            saved.add_duration(build.elapsed);
        }
    }

    /// Returns whether the new partition table is pending admission as a group.
    fn keep(&self, build: &Arc<JoinBuild>) -> bool {
        match &self.keeps {
            Keeps::Partition(partition) => partition.hold(build, &self.kept),
            Keeps::Collected {
                artifacts,
                key,
                max_bytes,
                ..
            } => {
                let size = build.size();
                if size <= *max_bytes {
                    let artifact = Arc::clone(build) as Arc<dyn Any + Send + Sync>;
                    if artifacts.insert(*key, artifact, size, build.elapsed) {
                        self.kept.add(1);
                    }
                }
                false
            }
        }
    }
}

/// The name users see of the kind of `artifact`, if it is one of those that
/// hash joins keep: see [`crate::reuse::artifact_kind`].
pub(crate) fn artifact_kind(artifact: &(dyn Any + Send + Sync)) -> Option<&'static str> {
    if artifact.is::<JoinBuild>() {
        Some("join_table")
    } else if artifact.is::<KeptTables>() {
        Some("join_tables")
    } else {
        None
    }
}

/// The tables of the partitions of the build side of a partitioned join, as
/// the artifacts keep them: as one, with the time it took to build them all.
struct KeptTables {
    /// A decoded group pins its source as long as any partition uses shared buffers.
    _source: Option<Arc<KeptTables>>,
    /// By partition.
    tables: Vec<Arc<JoinBuild>>,
    elapsed: Duration,
}

impl KeptTables {
    /// Restore the entire group before the scheduler skips any build input.
    /// A partial decode drops every temporary reservation on a miss.
    fn try_restore(
        self: Arc<Self>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
    ) -> Result<Option<Arc<Self>>> {
        if self.tables.iter().all(|b| b.payload_schema.is_none()) {
            return Ok(Some(self));
        }
        let reservation = MemoryConsumer::new("HashJoinRetainedDecode").register(pool);
        let mut tables = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            let Some(build) = table.try_restore(&reservation)? else {
                return Ok(None);
            };
            tables.push(build);
        }
        Ok(Some(Arc::new(Self {
            tables,
            elapsed: self.elapsed,
            _source: Some(self),
        })))
    }
}

/// The tables of the partitions of the build side of a partitioned join,
/// which are one artifact: a later join takes those of all its partitions
/// and reads no row of its build side, or builds them all.
struct PartitionTables {
    history: Option<policy::BuildHistory>,
    artifacts: Arc<dyn PlanArtifacts>,
    key: Fingerprint,
    /// The tables that an earlier query kept.
    kept: Option<Arc<KeptTables>>,
    /// Whether the session builds the tables that it could take, to compare
    /// the two.
    verify: bool,
    /// The most bytes of the tables together that the session keeps.
    max_bytes: usize,
    /// Whether the build side was told that its rows were taken.
    told: AtomicBool,
    /// The tables that this execution built so far.
    held: Mutex<HeldTables>,
    /// The tables that this join built and the artifacts keep. The join
    /// holds them for as long as it is there: its dynamic filter may hold
    /// parts of them after its streams end, which the artifacts then count
    /// as in use.
    inserted: OnceLock<Arc<KeptTables>>,
}

/// The tables that an execution of a partitioned join built so far, which it
/// holds until it has those of all the partitions to keep.
struct HeldTables {
    /// By partition; `None` once they are kept, or are not to be.
    tables: Option<Vec<Option<Arc<JoinBuild>>>>,
    /// The memory that the tables hold.
    bytes: usize,
    /// The memory that the joins of the partitions that ended had reserved:
    /// their tables are still held.
    reserved: Vec<MemoryReservation>,
    /// When the first partition was executed.
    started: Option<Instant>,
}

impl HeldTables {
    /// Lets go of the tables and of the memory reserved for them, which are
    /// returned to be dropped once the lock is released: none is held from
    /// now on.
    fn let_go(&mut self) -> Self {
        let none = Self {
            tables: None,
            bytes: 0,
            reserved: vec![],
            started: self.started,
        };
        std::mem::replace(self, none)
    }
}

/// One execution of a partition of a partitioned join.
struct PartitionExecution {
    tables: Arc<PartitionTables>,
    partition: usize,
    /// Whether the execution built the table of the partition.
    built: AtomicBool,
}

impl Drop for PartitionExecution {
    fn drop(&mut self) {
        // An execution that ends without the table of its partition, as one
        // that fails or is cancelled, leaves the tables of the others without
        // it: they are let go with their memory, and not held until the join
        // itself is dropped.
        if !self.built.load(Ordering::Relaxed) {
            let let_go = self.tables.held.lock().let_go();
            drop(let_go);
        }
    }
}

/// The table of one partition of the build side of a partitioned join, as
/// the join keeps it with those of its other partitions for later queries,
/// and takes what an earlier query kept: see
/// [`HashJoinExec::partition_build`]. It stands for one execution of the
/// partition, which ends when it and its clones are dropped: if the table
/// was not built by then, those of the other partitions are let go.
#[derive(Clone)]
pub struct PartitionBuild {
    execution: Arc<PartitionExecution>,
}

impl fmt::Debug for PartitionBuild {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PartitionBuild")
            .field("key", &self.execution.tables.key)
            .field("partition", &self.execution.partition)
            .finish_non_exhaustive()
    }
}

impl PartitionBuild {
    /// Whether a join takes the table that an earlier query kept of the
    /// partition: it then reads no row of its build side, which does not
    /// run.
    pub fn is_kept(&self) -> bool {
        self.kept().is_some()
    }

    /// Tells that no table of all the rows of the partition is built in
    /// memory, as for a partition whose rows do not fit: the tables of the
    /// other partitions are then not kept. Returns whether that gave back
    /// memory that was reserved for the tables of partitions that ended, so
    /// that a join short of memory can let them go and ask again.
    pub fn abandon(&self) -> bool {
        let let_go = self.execution.tables.held.lock().let_go();
        !let_go.reserved.is_empty()
    }

    fn kept(&self) -> Option<Arc<JoinBuild>> {
        let tables = &self.execution.tables;
        let kept = tables.kept.as_ref()?;
        (!tables.verify).then(|| Arc::clone(&kept.tables[self.execution.partition]))
    }

    /// What the join that builds the table of the partition does with it,
    /// counting in `metrics` as `partition` of them.
    fn reuse(self, metrics: &ExecutionPlanMetricsSet, partition: usize) -> BuildReuse {
        let kept = self.execution.tables.kept.as_ref();
        BuildReuse {
            history: None,
            expected: kept.map(|kept| Arc::clone(&kept.tables[self.execution.partition])),
            reused: MetricBuilder::new(metrics).counter("build_reused", partition),
            kept: MetricBuilder::new(metrics).counter("build_kept", partition),
            keeps: Keeps::Partition(self),
        }
    }

    /// Whether the table of the partition would be held: the tables are not
    /// let go, and no other execution of the partition built it.
    fn holds(&self) -> bool {
        let held = self.execution.tables.held.lock();
        let partition = self.execution.partition;
        held.tables
            .as_ref()
            .is_some_and(|tables| tables[partition].is_none())
    }

    /// Holds `build`, the table of the partition, until those of all the
    /// partitions are built, which are then kept as one and counted in
    /// `kept`, a table each. Returns whether the table is held.
    fn hold(&self, build: &Arc<JoinBuild>, kept: &Count) -> bool {
        let PartitionExecution {
            tables, partition, ..
        } = self.execution.as_ref();
        // The most bytes that the session keeps, and that the artifacts have
        // room for now: tables of more could not be kept.
        let most = tables.max_bytes.min(tables.artifacts.room());
        let mut held = tables.held.lock();
        let Some(of_partitions) = &mut held.tables else {
            return false;
        };
        // Another execution of the partition built its table already.
        if of_partitions[*partition].is_some() {
            return false;
        }
        of_partitions[*partition] = Some(Arc::clone(build));
        let complete = of_partitions.iter().all(Option::is_some);
        held.bytes += build.size();
        if !complete && held.bytes <= most {
            return true;
        }
        // The partitions run side by side: the tables cost the time from the
        // start of the first to now, and not the sum of the times of each.
        let elapsed = held
            .started
            .map_or(Duration::ZERO, |started| started.elapsed());
        let let_go = held.let_go();
        drop(held);
        if complete && let_go.bytes <= most {
            let of_partitions = let_go.tables.into_iter().flatten().flatten();
            let kept_tables = Arc::new(KeptTables {
                _source: None,
                tables: of_partitions.collect(),
                elapsed,
            });
            let artifact = Arc::clone(&kept_tables) as Arc<dyn Any + Send + Sync>;
            let artifacts = &tables.artifacts;
            // Tables that the artifacts declined are no one's: only they
            // would hold them.
            if artifacts.insert(tables.key, artifact, let_go.bytes, elapsed) {
                kept.add(kept_tables.tables.len());
                let _ = tables.inserted.set(kept_tables);
            }
        }
        false
    }

    /// Holds `reservation`, the memory of the join that built the table of
    /// the partition and has ended, for as long as the table is held.
    fn hold_memory(&self, reservation: MemoryReservation) {
        let mut held = self.execution.tables.held.lock();
        if held.tables.is_some() {
            held.reserved.push(reservation);
        }
    }
}

/// Reserves `bytes` more for a build side. If they cannot be had while the
/// join holds the tables of partitions that ended, to keep them with the
/// table of `partition`, it lets those go and asks once more: a join that
/// keeps no table would have had their memory.
fn try_grow(
    reservation: &MemoryReservation,
    bytes: usize,
    partition: Option<&PartitionBuild>,
) -> Result<()> {
    match reservation.try_grow(bytes) {
        Err(_) if partition.is_some_and(PartitionBuild::abandon) => {
            reservation.try_grow(bytes)
        }
        result => result,
    }
}

/// The build side of one execution of a join with the memory it holds: what the join built of
/// the rows of the build side or took from the artifacts ([`JoinBuild`]), which the joins that
/// share a prepared build share too.
struct JoinBuildData {
    /// What the join built of the rows of the build side, or took.
    build: Arc<JoinBuild>,
    /// The groups of the build side the join spilled, if it did.
    spilled: Option<SpilledBuild>,
    /// The room a spilled parent's table left that this join's build side took bytes from.
    funded_by: Option<Arc<Room>>,
    /// For a table that is held to be kept with those of the other
    /// partitions of a partitioned join: the partition.
    held_as: Option<PartitionBuild>,
    /// For a table taken from the artifacts, which keep those of all the
    /// partitions of a partitioned join as one: the partition, through which
    /// the artifacts see their tables in use for as long as this one is.
    #[expect(
        dead_code,
        reason = "held, never read: it keeps the kept tables in use"
    )]
    taken_as: Option<PartitionBuild>,
    // Keep the reservation after the allocations it accounts for. What the table holds, for
    // the join's lifetime; once the table is gone, it goes to the joins of the spilled groups
    // or back to the room this join was funded from.
    reservation: MemoryReservation,
}

impl std::ops::Deref for JoinBuildData {
    type Target = JoinBuild;

    fn deref(&self) -> &JoinBuild {
        &self.build
    }
}

/// Once its table is gone, a join's bytes stay for the joins of its spilled groups, if it spilled
/// any, or else go back to the room it took them from, for the next of its parent's groups. A
/// table held to be kept with those of the other partitions keeps its bytes until they are.
impl Drop for JoinBuildData {
    fn drop(&mut self) {
        if let Some(partition) = self.held_as.take() {
            partition.hold_memory(self.reservation.take());
            return;
        }
        let room = match &self.spilled {
            Some(spilled) => Some(&spilled.room),
            None => self.funded_by.as_ref(),
        };
        if let Some(room) = room {
            room.keep(&self.reservation);
        }
    }
}

/// A build lease and mutable bookkeeping for one join execution.
pub(super) struct JoinLeftData {
    /// The `NOT IN` state of a null-aware join, see [`NotInBuild`].
    not_in: Option<NotInBuild>,
    /// Shared bitmap for visited left indices within this consuming join.
    pub(super) visited: Visited,
    /// Tracks the final probe partition and what every partition observed.
    /// See [`ProbeCompletion`] for the completion invariant.
    probe_completion: ProbeCompletion,
    /// Hands the final build-side rows out to every probe partition, for a
    /// build side large enough that one partition emitting them all would be a
    /// serial step of the query.
    final_rows: Option<FinalRows>,
    /// The bounds of the join keys that this execution pushes down, if it does and the build
    /// side has rows: see [`JoinBuild::bounds_for`].
    bounds: Option<PartitionBounds>,
    /// The groups a prepared build spilled, as this execution joins them with its probe rows;
    /// the build's own groups for any other build.
    spilled: Option<SpilledBuild>,
    // Drop the reservation after the mutable state it also accounts for.
    build: Arc<JoinBuildData>,
}

impl JoinLeftData {
    /// The data of an execution that probes `build`, which it took from the artifacts (as the
    /// table of `taken_as`, if it is that of a partition): with a bitmap of the build rows that
    /// probes matched if `with_visited_indices_bitmap`, for `probe_threads_count` probes, with the
    /// bounds of the join keys `on_left` if `with_bounds`, with summaries of the keys of `summary_shape` if any (see [`JoinBuild::bounds_for`]), and with the
    /// `NOT IN` state of a null-aware join. The `reservation` holds the memory of the execution.
    #[expect(clippy::too_many_arguments)]
    fn try_new(
        build: Arc<JoinBuild>,
        mut reservation: MemoryReservation,
        metrics: &BuildProbeJoinMetrics,
        with_visited_indices_bitmap: bool,
        probe_threads_count: usize,
        with_bounds: bool,
        summary_shape: Option<&SummaryShape>,
        on_left: &[PhysicalExprRef],
        not_in: Option<NotIn>,
        random_state: &RandomState,
        taken_as: Option<PartitionBuild>,
    ) -> Result<Self> {
        // Reserve additional memory for visited indices bitmap and create shared builder
        let num_rows = build.batch.num_rows();
        let visited = if with_visited_indices_bitmap {
            let bitmap_size = bit_util::ceil(num_rows, 8);
            reservation.try_grow(bitmap_size)?;
            metrics.build_mem_used.add(bitmap_size);

            Visited::new(num_rows)
        } else {
            Visited::new(0)
        };
        // The `NOT IN` state is the execution's own: it is made again of the rows of the table,
        // with the keys as evaluated.
        let not_in = not_in
            .map(|not_in| {
                let keys = evaluate_expressions_to_arrays(on_left, &build.batch)?;
                NotInBuild::try_new(
                    not_in,
                    on_left,
                    &build.batch,
                    &keys,
                    &build.values,
                    random_state,
                    &mut reservation,
                    metrics,
                )
            })
            .transpose()?;
        let final_rows = FinalRows::for_build(
            num_rows,
            probe_threads_count,
            with_visited_indices_bitmap,
            not_in.is_some(),
        );
        Ok(Self {
            not_in,
            visited,
            probe_completion: ProbeCompletion::new(probe_threads_count),
            final_rows,
            bounds: build.bounds_for(with_bounds, summary_shape, on_left)?,
            spilled: None,
            build: Arc::new(JoinBuildData {
                build,
                spilled: None,
                funded_by: None,
                held_as: None,
                taken_as,
                reservation,
            }),
        })
    }

    /// return a reference to the map
    pub(super) fn map(&self) -> &Map {
        &self.build.map
    }

    /// This build's `NOT IN` state, for a null-aware join.
    pub(super) fn not_in(&self) -> Option<&NotInBuild> {
        self.not_in.as_ref()
    }

    /// returns a reference to the build side batch
    pub(super) fn batch(&self) -> &RecordBatch {
        &self.build.batch
    }

    /// Returns `true` if the build side physically contains rows.
    ///
    /// This is distinct from [`Self::has_matchable_build_rows`]: a build side
    /// can hold rows while its hash map is empty (see that method).
    pub(super) fn has_build_rows(&self) -> bool {
        self.batch().num_rows() > 0
    }

    /// Returns `true` if the build-side hash map has any matchable entries.
    ///
    /// Under [`NullEquality::NullEqualsNothing`] build rows whose join key is
    /// NULL are omitted from the map, so this can be `false` even when
    /// [`Self::has_build_rows`] is `true`.
    pub(super) fn has_matchable_build_rows(&self) -> bool {
        !self.map().is_empty()
    }

    /// Returns the build side key values, with float `-0.0` already rewritten
    /// to `+0.0` for key comparison. The dynamic filters and the `NOT IN`
    /// NULL masks were derived from the original keys instead.
    pub(super) fn values(&self) -> &[ArrayRef] {
        &self.build.values
    }

    /// The groups of the build side the join spilled, if it did.
    pub(super) fn spilled(&self) -> Option<&SpilledBuild> {
        self.spilled.as_ref().or(self.build.spilled.as_ref())
    }

    /// returns a reference to the InList values for filter pushdown
    pub(super) fn membership(&self) -> &PushdownStrategy {
        &self.build.membership
    }

    /// Borrow bounds without sharing a consuming join's dynamic-filter state.
    pub(super) fn bounds(&self) -> Option<&PartitionBounds> {
        self.bounds.as_ref()
    }

    /// Records what a probe partition saw in one batch, for the null-aware
    /// rules evaluated in the final stage.
    pub(super) fn record_probe_batch(&self, non_empty: bool, has_null: bool) {
        self.probe_completion.record_batch(non_empty, has_null);
    }

    /// Whether some probe partition has already recorded a NULL join key.
    ///
    /// Only an early-exit hint for the probe phase: it may lag behind sibling
    /// partitions. Final-stage decisions must use the
    /// [`ProbeSideSummary`](crate::joins::probe_completion::ProbeSideSummary)
    /// returned by [`Self::report_probe_completed`] instead.
    pub(super) fn probe_side_has_null_hint(&self) -> bool {
        self.probe_completion.saw_null_key_hint()
    }

    /// Marks this probe partition as finished, returning
    /// [`Completion::Emit`] for the last one together with what every
    /// partition saw.
    ///
    /// The summary is reachable only through this call, which is what stops
    /// the final stage from reading the shared flags before its own
    /// decrement. See [`ProbeCompletion`] for why that ordering matters.
    pub(super) fn report_probe_completed(&self) -> Completion {
        self.probe_completion.report_completed()
    }

    /// The final build-side rows, when every probe partition emits a share of
    /// them rather than the last one emitting all.
    pub(super) fn final_rows(&self) -> Option<&FinalRows> {
        self.final_rows
            .as_ref()
            .filter(|_| self.spilled().is_none())
    }

    /// Marks a probe partition that stopped before it finished, so that the
    /// partitions waiting for the final rows learn that there are none.
    pub(super) fn abandon_probe(&self) {
        if let Some(final_rows) = self.final_rows()
            && self.probe_completion.abandon(1)
        {
            final_rows.publish(None);
        }
    }
}

/// Helps to build [`HashJoinExec`].
///
/// Builder can be created from an existing [`HashJoinExec`] using [`From::from`].
/// In this case, all its fields are inherited. If a field that affects the node's
/// properties is modified, they will be automatically recomputed during the build.
///
/// # Adding setters
///
/// When adding a new setter, it is necessary to ensure that the `preserve_properties`
/// flag is set to false if modifying the field requires a recomputation of the plan's
/// properties.
///
pub struct HashJoinExecBuilder {
    exec: HashJoinExec,
    preserve_properties: bool,
}

impl HashJoinExecBuilder {
    /// Make a new [`HashJoinExecBuilder`].
    pub fn new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: Vec<(PhysicalExprRef, PhysicalExprRef)>,
        join_type: JoinType,
    ) -> Self {
        Self {
            exec: HashJoinExec {
                left,
                right,
                on,
                filter: None,
                join_type,
                left_fut: Default::default(),
                prepared_build: None,
                partition_tables: Default::default(),
                as_partition: None,
                random_state: HASH_JOIN_SEED,
                mode: PartitionMode::Auto,
                fetch: None,
                metrics: ExecutionPlanMetricsSet::new(),
                projection: None,
                column_indices: vec![],
                null_equality: NullEquality::NullEqualsNothing,
                null_aware: false,
                null_aware_value_keys: 0,
                key_summaries: true,
                key_summary_min_gaps: vec![],
                dynamic_filter: None,
                spill_level: None,
                build_room: None,
                build_partitions: 1,
                // Will be computed at when plan will be built.
                cache: stub_properties(),
                join_schema: Arc::new(Schema::empty()),
            },
            // As `exec` is initialized with stub properties,
            // they will be properly computed when plan will be built.
            preserve_properties: false,
        }
    }

    /// Set join type.
    pub fn with_type(mut self, join_type: JoinType) -> Self {
        self.exec.join_type = join_type;
        self.preserve_properties = false;
        self
    }

    /// Set projection from the vector.
    pub fn with_projection(self, projection: Option<Vec<usize>>) -> Self {
        self.with_projection_ref(projection.map(Into::into))
    }

    /// Set projection from the shared reference.
    pub fn with_projection_ref(mut self, projection: Option<ProjectionRef>) -> Self {
        self.exec.projection = projection;
        self.preserve_properties = false;
        self
    }

    /// Set optional filter.
    pub fn with_filter(mut self, filter: Option<JoinFilter>) -> Self {
        self.exec.filter = filter;
        self
    }

    /// Set expressions to join on.
    pub fn with_on(mut self, on: Vec<(PhysicalExprRef, PhysicalExprRef)>) -> Self {
        self.exec.on = on;
        self.preserve_properties = false;
        self
    }

    /// Set partition mode.
    pub fn with_partition_mode(mut self, mode: PartitionMode) -> Self {
        self.exec.mode = mode;
        self.preserve_properties = false;
        self
    }

    /// Set the metrics the join records into: those of another plan, to share them with it, as
    /// with a join that runs in the place of another.
    pub fn with_metrics(mut self, metrics: ExecutionPlanMetricsSet) -> Self {
        self.exec.metrics = metrics;
        self
    }

    /// Set null equality property.
    pub fn with_null_equality(mut self, null_equality: NullEquality) -> Self {
        self.exec.null_equality = null_equality;
        self
    }

    /// Set null aware property.
    pub fn with_null_aware(mut self, null_aware: bool) -> Self {
        self.exec.null_aware = null_aware;
        self
    }

    /// Set the number of `NOT IN` value keys of a null-aware join, see
    /// [`HashJoinExec::null_aware_value_keys`].
    pub fn with_null_aware_value_keys(mut self, null_aware_value_keys: usize) -> Self {
        self.exec.null_aware_value_keys = null_aware_value_keys;
        self
    }

    /// Set whether the join's dynamic filter carries summaries of its build keys (see
    /// [`HashJoinExec::key_summaries`]).
    pub fn with_key_summaries(mut self, key_summaries: bool) -> Self {
        self.exec.key_summaries = key_summaries;
        self
    }

    /// Set the narrowest gap between build keys that the summaries of each key leave out
    /// (see [`HashJoinExec::key_summary_min_gaps`]).
    pub fn with_key_summary_min_gaps(mut self, min_gaps: Vec<u64>) -> Self {
        self.exec.key_summary_min_gaps = min_gaps;
        self
    }

    /// Set fetch property.
    pub fn with_fetch(mut self, fetch: Option<usize>) -> Self {
        self.exec.fetch = fetch;
        self
    }

    /// Require to recompute plan properties.
    pub fn recompute_properties(mut self) -> Self {
        self.preserve_properties = false;
        self
    }

    /// Replace children.
    pub fn with_new_children(
        mut self,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Self> {
        assert_or_internal_err!(
            children.len() == 2,
            "wrong number of children passed into `HashJoinExecBuilder`"
        );
        if self.exec.prepared_build.is_some()
            && !Arc::ptr_eq(&self.exec.left, &children[0])
        {
            return plan_err!(
                "Cannot replace the build child after attaching a prepared hash-join build"
            );
        }
        self.preserve_properties &= has_same_children_properties(&self.exec, &children)?;
        self.exec.right = children.swap_remove(1);
        self.exec.left = children.swap_remove(0);
        // What the join keeps of the tables of its partitions is found by
        // the left side that it had, and holds tables of the rows of that
        // one.
        self.exec.partition_tables = Default::default();
        Ok(self)
    }

    /// Reset task-local runtime state while retaining the immutable prepared build.
    pub fn reset_state(mut self) -> Self {
        self.exec.left_fut = Default::default();
        self.exec.partition_tables = Default::default();

        if let Some(dynamic_filter) = &mut self.exec.dynamic_filter {
            dynamic_filter.filter.reset();
            dynamic_filter.build_accumulator = OnceLock::new();
        }

        self.exec.metrics = ExecutionPlanMetricsSet::new();

        self
    }

    /// Build result as a dyn execution plan.
    pub fn build_exec(self) -> Result<Arc<dyn ExecutionPlan>> {
        self.build().map(|p| Arc::new(p) as _)
    }

    /// Build resulting execution plan.
    pub fn build(self) -> Result<HashJoinExec> {
        let Self {
            mut exec,
            preserve_properties,
        } = self;

        if let Some(prepared) = &exec.prepared_build {
            prepared.validate(&exec)?;
            exec.left_fut = Default::default();
            exec.metrics = ExecutionPlanMetricsSet::new();
            if let Some(filter) = &mut exec.dynamic_filter {
                filter.build_accumulator = OnceLock::new();
            }
        }
        // Before `not_in`, whose value key checks assume some keys.
        if exec.on.is_empty() {
            return plan_err!("On constraints in HashJoinExec should be non-empty");
        }
        // Validate null_aware flag
        exec.not_in()?;

        if preserve_properties {
            return Ok(exec);
        }

        let HashJoinExec {
            left,
            right,
            on,
            filter,
            join_type,
            left_fut,
            prepared_build,
            partition_tables,
            as_partition,
            random_state,
            mode,
            metrics,
            projection,
            null_equality,
            null_aware,
            null_aware_value_keys,
            key_summaries,
            key_summary_min_gaps,
            dynamic_filter,
            fetch,
            spill_level,
            build_room,
            build_partitions,
            // Recomputed.
            join_schema: _,
            column_indices: _,
            cache: _,
        } = exec;

        let left_schema = left.schema();
        let right_schema = right.schema();

        check_join_is_valid(&left_schema, &right_schema, &on)?;
        let (join_schema, column_indices) =
            build_join_schema(&left_schema, &right_schema, &join_type);

        let join_schema = Arc::new(join_schema);

        // Check if the projection is valid.
        can_project(&join_schema, projection.as_deref())?;

        let cache = HashJoinExec::compute_properties(
            &left,
            &right,
            &join_schema,
            join_type,
            &on,
            mode,
            projection.as_deref(),
            spill_level.is_some(),
        )?;

        Ok(HashJoinExec {
            left,
            right,
            on,
            filter,
            join_type,
            join_schema,
            left_fut,
            prepared_build,
            partition_tables,
            as_partition,
            random_state,
            mode,
            metrics,
            projection,
            column_indices,
            null_equality,
            null_aware,
            null_aware_value_keys,
            key_summaries,
            key_summary_min_gaps,
            cache: Arc::new(cache),
            dynamic_filter,
            fetch,
            spill_level,
            build_room,
            build_partitions,
        })
    }

    /// Sets the table that the join builds or takes: that of one partition
    /// of the build side of a partitioned join, which this join, a
    /// partitioned join of one partition or a collected join whose build
    /// side is the partition, runs in its place. The join then
    /// takes the table that an earlier query kept of the partition, and
    /// reads no row of its build side, or gives the one it builds to be kept
    /// with those of the other partitions. See
    /// [`HashJoinExec::partition_build`].
    pub fn with_partition_build(mut self, build: Option<PartitionBuild>) -> Self {
        self.exec.as_partition = build;
        self
    }

    /// Has a join that collects its build side build it as one of `partitions` partitions of a
    /// hash-partitioned build side, as when it runs one partition of a partitioned join whose
    /// probe rows several threads share: its keys are then that many times sparser than those
    /// of a whole build side, which a table of its keys' range can still hold (see
    /// `array_map_key_range`).
    pub fn with_build_partitions(mut self, partitions: usize) -> Self {
        self.exec.build_partitions = partitions.max(1);
        self
    }

    /// Has the join spill what does not fit, at `level` of splitting, or not at all: a join that
    /// may spill does not keep its probe side's order, nor, joining broadcast, its partitioning.
    pub fn with_spill_level(mut self, level: Option<usize>) -> Self {
        self.exec.spill_level = level;
        self.preserve_properties = false;
        self
    }

    /// Has the join take its build side's bytes from `room` before asking the pool: the room a
    /// spilled join's table left for the joins of its spilled groups.
    pub(super) fn with_build_room(mut self, room: Arc<Room>) -> Self {
        self.exec.build_room = Some(room);
        self
    }

    fn with_dynamic_filter(mut self, filter: Option<HashJoinExecDynamicFilter>) -> Self {
        self.exec.dynamic_filter = filter;
        self
    }
}

impl From<&HashJoinExec> for HashJoinExecBuilder {
    fn from(exec: &HashJoinExec) -> Self {
        Self {
            exec: HashJoinExec {
                left: Arc::clone(exec.left()),
                right: Arc::clone(exec.right()),
                on: exec.on.clone(),
                filter: exec.filter.clone(),
                join_type: exec.join_type,
                join_schema: Arc::clone(&exec.join_schema),
                left_fut: Arc::clone(&exec.left_fut),
                prepared_build: exec.prepared_build.clone(),
                partition_tables: Arc::clone(&exec.partition_tables),
                as_partition: exec.as_partition.clone(),
                random_state: exec.random_state.clone(),
                mode: exec.mode,
                metrics: exec.metrics.clone(),
                projection: exec.projection.clone(),
                column_indices: exec.column_indices.clone(),
                null_equality: exec.null_equality,
                null_aware: exec.null_aware,
                null_aware_value_keys: exec.null_aware_value_keys,
                key_summaries: exec.key_summaries,
                key_summary_min_gaps: exec.key_summary_min_gaps.clone(),
                cache: Arc::clone(&exec.cache),
                dynamic_filter: exec.dynamic_filter.clone(),
                fetch: exec.fetch,
                spill_level: exec.spill_level,
                build_room: exec.build_room.clone(),
                build_partitions: exec.build_partitions,
            },
            preserve_properties: true,
        }
    }
}

#[expect(rustdoc::private_intra_doc_links)]
/// Join execution plan: Evaluates equijoin predicates in parallel on multiple
/// partitions using a hash table and an optional filter list to apply post
/// join.
///
/// # Join Expressions
///
/// This implementation is optimized for evaluating equijoin predicates  (
/// `<col1> = <col2>`) expressions, which are represented as a list of `Columns`
/// in [`Self::on`].
///
/// Non-equality predicates, which can not pushed down to a join inputs (e.g.
/// `<col1> != <col2>`) are known as "filter expressions" and are evaluated
/// after the equijoin predicates.
///
/// # ArrayMap Optimization
///
/// For joins with a single integer-based join key, `HashJoinExec` may use an [`ArrayMap`]
/// (also known as a "perfect hash join") instead of a general-purpose hash map.
/// This optimization is used when:
/// 1. There is exactly one join key.
/// 2. The join key is an integer type up to 64 bits wide that can be losslessly converted
///    to `u64` (128-bit integer types such as `i128` and `u128` are not supported).
/// 3. The range of keys is small enough (controlled by `perfect_hash_join_small_build_threshold`)
///    OR the keys are sufficiently dense (controlled by `perfect_hash_join_min_key_density`).
/// 4. build_side.num_rows() < u32::MAX
/// 5. NullEqualsNothing || (NullEqualsNull && build side doesn't contain null)
///
/// See [`array_map_key_range`] for more details.
///
/// Note that when using [`PartitionMode::Partitioned`], the build side is split into multiple
/// partitions. This can cause a dense build side to become sparse within each partition,
/// potentially disabling this optimization.
///
/// For example, consider:
/// ```sql
/// SELECT t1.value, t2.value
/// FROM range(10000) AS t1
/// JOIN range(10000) AS t2
///   ON t1.value = t2.value;
/// ```
/// With 24 partitions, each partition will only receive a subset of the 10,000 rows.
/// The first partition might contain values like `3, 10, 18, 39, 43`, which are sparse
/// relative to the original range, even though the overall data set is dense.
///
/// # "Build Side" vs "Probe Side"
///
/// HashJoin takes two inputs, which are referred to as the "build" and the
/// "probe". The build side is the first child, and the probe side is the second
/// child.
///
/// The two inputs are treated differently and it is VERY important that the
/// *smaller* input is placed on the build side to minimize the work of creating
/// the hash table.
///
/// ```text
///          ┌───────────┐
///          │ HashJoin  │
///          │           │
///          └───────────┘
///              │   │
///        ┌─────┘   └─────┐
///        ▼               ▼
/// ┌────────────┐  ┌─────────────┐
/// │   Input    │  │    Input    │
/// │    [0]     │  │     [1]     │
/// └────────────┘  └─────────────┘
///
///  "build side"    "probe side"
/// ```
///
/// Execution proceeds in 2 stages:
///
/// 1. the **build phase** creates a hash table from the tuples of the build side,
///    and single concatenated batch containing data from all fetched record batches.
///    Resulting hash table stores hashed join-key fields for each row as a key, and
///    indices of corresponding rows in concatenated batch.
///
/// When using the standard `JoinHashMap`, hash join uses LIFO data structure as a hash table,
/// and in order to retain original build-side input order while obtaining data during probe phase,
/// hash table is updated by iterating batch sequence in reverse order, which keeps rows
/// with smaller indices "on the top" of hash table. The concatenated build-side batch keeps
/// the build side's input order, so each batch is inserted with the offset of its first row
/// in that concatenated batch.
///
/// Example of build phase for 3 record batches:
///
///
/// ```text
///
///  Original build-side data   Inserting build-side values into hashmap    Concatenated build-side batch
///                                                                         ┌───────────────────────────┐
///                             hashmap.insert(row-hash, row-idx + offset)  │                      idx  │
///            ┌───────┐                                                    │          ┌───────┐        │
///            │ Row 1 │        1) update_hash for batch 3 with offset 5    │          │ Row 1 │    0   │
///   Batch 1  │       │           - hashmap.insert(Row 7, idx 6)           │ Batch 1  │       │        │
///            │ Row 2 │           - hashmap.insert(Row 6, idx 5)           │          │ Row 2 │    1   │
///            └───────┘                                                    │          └───────┘        │
///                                                                         │                           │
///            ┌───────┐                                                    │          ┌───────┐        │
///            │ Row 3 │        2) update_hash for batch 2 with offset 2    │          │ Row 3 │    2   │
///            │       │           - hashmap.insert(Row 5, idx 4)           │          │       │        │
///   Batch 2  │ Row 4 │           - hashmap.insert(Row 4, idx 3)           │ Batch 2  │ Row 4 │    3   │
///            │       │           - hashmap.insert(Row 3, idx 2)           │          │       │        │
///            │ Row 5 │                                                    │          │ Row 5 │    4   │
///            └───────┘                                                    │          └───────┘        │
///                                                                         │                           │
///            ┌───────┐                                                    │          ┌───────┐        │
///            │ Row 6 │        3) update_hash for batch 1 with offset 0    │          │ Row 6 │    5   │
///   Batch 3  │       │           - hashmap.insert(Row 2, idx 1)           │ Batch 3  │       │        │
///            │ Row 7 │           - hashmap.insert(Row 1, idx 0)           │          │ Row 7 │    6   │
///            └───────┘                                                    │          └───────┘        │
///                                                                         │                           │
///                                                                         └───────────────────────────┘
/// ```
///
/// 2. the **probe phase** where the tuples of the probe side are streamed
///    through, checking for matches of the join keys in the hash table.
///
/// ```text
///                 ┌────────────────┐          ┌────────────────┐
///                 │ ┌─────────┐    │          │ ┌─────────┐    │
///                 │ │  Hash   │    │          │ │  Hash   │    │
///                 │ │  Table  │    │          │ │  Table  │    │
///                 │ │(keys are│    │          │ │(keys are│    │
///                 │ │equi join│    │          │ │equi join│    │  Stage 2: batches from
///  Stage 1: the   │ │columns) │    │          │ │columns) │    │    the probe side are
/// *entire* build  │ │         │    │          │ │         │    │  streamed through, and
///  side is read   │ └─────────┘    │          │ └─────────┘    │   checked against the
/// into the hash   │      ▲         │          │          ▲     │   contents of the hash
///     table       │       HashJoin │          │  HashJoin      │          table
///                 └──────┼─────────┘          └──────────┼─────┘
///             ─ ─ ─ ─ ─ ─                                 ─ ─ ─ ─ ─ ─ ─
///            │                                                         │
///
///            │                                                         │
///     ┌────────────┐                                            ┌────────────┐
///     │RecordBatch │                                            │RecordBatch │
///     └────────────┘                                            └────────────┘
///     ┌────────────┐                                            ┌────────────┐
///     │RecordBatch │                                            │RecordBatch │
///     └────────────┘                                            └────────────┘
///           ...                                                       ...
///     ┌────────────┐                                            ┌────────────┐
///     │RecordBatch │                                            │RecordBatch │
///     └────────────┘                                            └────────────┘
///
///        build side                                                probe side
/// ```
///
/// # Example "Optimal" Plans
///
/// The differences in the inputs means that for classic "Star Schema Query",
/// the optimal plan will be a **"Right Deep Tree"** . A Star Schema Query is
/// one where there is one large table and several smaller "dimension" tables,
/// joined on `Foreign Key = Primary Key` predicates.
///
/// A "Right Deep Tree" looks like this large table as the probe side on the
/// lowest join:
///
/// ```text
///             ┌───────────┐
///             │ HashJoin  │
///             │           │
///             └───────────┘
///                 │   │
///         ┌───────┘   └──────────┐
///         ▼                      ▼
/// ┌───────────────┐        ┌───────────┐
/// │ small table 1 │        │ HashJoin  │
/// │  "dimension"  │        │           │
/// └───────────────┘        └───┬───┬───┘
///                   ┌──────────┘   └───────┐
///                   │                      │
///                   ▼                      ▼
///           ┌───────────────┐        ┌───────────┐
///           │ small table 2 │        │ HashJoin  │
///           │  "dimension"  │        │           │
///           └───────────────┘        └───┬───┬───┘
///                               ┌────────┘   └────────┐
///                               │                     │
///                               ▼                     ▼
///                       ┌───────────────┐     ┌───────────────┐
///                       │ small table 3 │     │  large table  │
///                       │  "dimension"  │     │    "fact"     │
///                       └───────────────┘     └───────────────┘
/// ```
///
/// # Clone / Shared State
///
/// Note this structure includes a [`OnceAsync`] that is used to coordinate the
/// loading of the left side with the processing in each output stream.
/// Therefore it can not be [`Clone`]
pub struct HashJoinExec {
    /// left (build) side which gets hashed
    pub left: Arc<dyn ExecutionPlan>,
    /// right (probe) side which are filtered by the hash table
    pub right: Arc<dyn ExecutionPlan>,
    /// Set of equijoin columns from the relations: `(left_col, right_col)`
    pub on: Vec<(PhysicalExprRef, PhysicalExprRef)>,
    /// Filters which are applied while finding matching rows
    pub filter: Option<JoinFilter>,
    /// How the join is performed (`OUTER`, `INNER`, etc)
    pub join_type: JoinType,
    /// The schema after join. Please be careful when using this schema,
    /// if there is a projection, the schema isn't the same as the output schema.
    join_schema: SchemaRef,
    /// Future that consumes left input and builds the hash table
    ///
    /// For CollectLeft partition mode, this structure is *shared* across all output streams.
    ///
    /// Each output stream waits on the `OnceAsync` to signal the completion of
    /// the hash table creation.
    left_fut: Arc<OnceAsync<JoinLeftData>>,
    /// Immutable build attached by an embedding executor.
    prepared_build: Option<Arc<PreparedHashJoinBuild>>,
    /// For Partitioned partition mode: what the session keeps of the tables
    /// of the partitions, which the first partition to execute finds.
    partition_tables: Arc<OnceLock<Option<Arc<PartitionTables>>>>,
    /// For a join that runs as one partition of another join: the table of
    /// that partition, which this join builds or takes in its place.
    as_partition: Option<PartitionBuild>,
    /// Shared the `SeededRandomState` for the hashing algorithm (seeds preserved for serialization)
    random_state: SeededRandomState,
    /// Partitioning mode to use
    pub mode: PartitionMode,
    /// Execution metrics
    metrics: ExecutionPlanMetricsSet,
    /// The projection indices of the columns in the output schema of join
    pub projection: Option<ProjectionRef>,
    /// Information of index and left / right placement of columns
    column_indices: Vec<ColumnIndex>,
    /// The equality null-handling behavior of the join algorithm.
    pub null_equality: NullEquality,
    /// Flag to indicate if this join uses null-aware equality semantics.
    ///
    /// Set for the physical lowering of scalar `NOT IN` subqueries (producing
    /// `JoinType::LeftAnti` at the top level of a filter or `JoinType::LeftMark`
    /// inside a larger expression). When `true`, NULLs in the join keys follow
    /// SQL `NOT IN` three-valued logic rather than ordinary equi-join semantics.
    /// A join filter holds the non-equality part of a correlated subquery, and
    /// only the probe rows that pass it take part in the three-valued logic.
    ///
    /// `JoinSelection` may swap a null-aware `LeftAnti` into a `RightAnti`
    /// join, and a `LeftMark` into a `RightMark` join, that builds on the
    /// subquery side and decides each outer (probe) row as it streams.
    ///
    /// Key-ordering convention (relied on positionally, not enforced): for a
    /// null-aware join, `on[..V]` are the `NOT IN` value keys and `on[V..]`
    /// the correlated equality scope keys, where `V` is
    /// [`Self::null_aware_value_keys`].
    /// Reordering these keys would silently produce wrong results, which is why
    /// such joins are pinned to `PartitionMode::CollectLeft` (the only key
    /// reorderer acts solely on `PartitionMode::Partitioned`).
    pub null_aware: bool,
    /// Number of `NOT IN` value keys of a null-aware join; ignored unless
    /// [`Self::null_aware`] is set.
    ///
    /// A scalar `x NOT IN (SELECT y ...)` has one value key; a multi-column
    /// `(a, b) NOT IN (SELECT x, y ...)` has one per tuple element. The tuple
    /// comparison is UNKNOWN rather than FALSE when no element pair is a
    /// definite mismatch and at least one of them involves a NULL, so a NULL in
    /// one element does not make every comparison UNKNOWN the way a scalar
    /// NULL does.
    ///
    /// Such a join decides UNKNOWN per row, like a correlated scalar `NOT IN`:
    /// without correlation keys every NULL-valued row is paired with every row
    /// on the other side to check its other elements. See
    /// <https://github.com/apache/datafusion/issues/26088> for the follow-up.
    ///
    /// `0` leaves the count unset, the default of [`HashJoinExecBuilder::new`]
    /// and [`Self::try_new`]. An unset count is accepted only for a single-key
    /// join, a scalar `NOT IN`; a null-aware join with more keys must set it
    /// with [`HashJoinExecBuilder::with_null_aware_value_keys`].
    pub null_aware_value_keys: usize,
    /// Whether the join's dynamic filter carries summaries of its build keys, with
    /// `datafusion.optimizer.hash_join_key_summary_pushdown`: a planner turns them off for a
    /// join whose probe side has no statistics they could prune by.
    pub key_summaries: bool,
    /// For each build key, the fewest missing values that a gap between its keys that its
    /// summary leaves out spans; none for keys past the end. A planner that knows the bounds
    /// of the probe side's narrowest units, its pages, sets it: a unit fits only in a gap as
    /// wide as it, so narrower gaps prune nothing and only make the summary larger.
    pub key_summary_min_gaps: Vec<u64>,
    /// Cache holding plan properties like equivalences, output partitioning etc.
    cache: Arc<PlanProperties>,
    /// Dynamic filter for pushing down to the probe side
    /// Set when dynamic filter pushdown is detected in handle_child_pushdown_result.
    /// HashJoinExec also needs to keep a shared bounds accumulator for coordinating updates.
    dynamic_filter: Option<HashJoinExecDynamicFilter>,
    /// Maximum number of rows to return
    fetch: Option<usize>,
    /// Whether the join spills what does not fit, and at which level of splitting: see
    /// [`spill`](super::spill).
    spill_level: Option<usize>,
    /// The room a spilled join's table left, which this join of one of its groups takes its
    /// build side's bytes from before the pool.
    build_room: Option<Arc<Room>>,
    /// The partitions of a hash-partitioned build side that the build side of this join, which
    /// collects it, is one of: see [`HashJoinExecBuilder::with_build_partitions`].
    build_partitions: usize,
}

#[derive(Clone)]
struct HashJoinExecDynamicFilter {
    /// Dynamic filter that we'll update with the results of the build side once that is done.
    filter: Arc<DynamicFilterPhysicalExpr>,
    /// Build accumulator to collect build-side information (hash maps and/or bounds) from each partition.
    /// It is lazily initialized during execution to make sure we use the actual execution time partition counts.
    build_accumulator: OnceLock<Arc<SharedBuildAccumulator>>,
}

impl fmt::Debug for HashJoinExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HashJoinExec")
            .field("left", &self.left)
            .field("right", &self.right)
            .field("on", &self.on)
            .field("filter", &self.filter)
            .field("join_type", &self.join_type)
            .field("join_schema", &self.join_schema)
            .field("left_fut", &self.left_fut)
            .field("prepared_build", &self.prepared_build)
            .field("random_state", &self.random_state)
            .field("mode", &self.mode)
            .field("null_aware", &self.null_aware)
            .field("null_aware_value_keys", &self.null_aware_value_keys)
            .field("key_summaries", &self.key_summaries)
            .field("key_summary_min_gaps", &self.key_summary_min_gaps)
            .field("metrics", &self.metrics)
            .field("projection", &self.projection)
            .field("column_indices", &self.column_indices)
            .field("null_equality", &self.null_equality)
            .field("cache", &self.cache)
            // Explicitly exclude dynamic_filter to avoid runtime state differences in tests
            .finish()
    }
}

impl EmbeddedProjection for HashJoinExec {
    fn with_projection(&self, projection: Option<Vec<usize>>) -> Result<Self> {
        self.with_projection(projection)
    }
}

impl HashJoinExec {
    /// Tries to create a new [`HashJoinExec`].
    ///
    /// # Error
    /// This function errors when it is not possible to join the left and right sides on keys `on`.
    #[expect(clippy::too_many_arguments)]
    pub fn try_new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        filter: Option<JoinFilter>,
        join_type: &JoinType,
        projection: Option<Vec<usize>>,
        partition_mode: PartitionMode,
        null_equality: NullEquality,
        null_aware: bool,
    ) -> Result<Self> {
        HashJoinExecBuilder::new(left, right, on, *join_type)
            .with_filter(filter)
            .with_projection(projection)
            .with_partition_mode(partition_mode)
            .with_null_equality(null_equality)
            .with_null_aware(null_aware)
            .build()
    }

    /// Create a builder based on the existing [`HashJoinExec`].
    ///
    /// Returned builder preserves all existing fields. If a field requiring properties
    /// recomputation is modified, this will be done automatically during the node build.
    ///
    pub fn builder(&self) -> HashJoinExecBuilder {
        self.into()
    }

    fn create_dynamic_filter(on: &JoinOn) -> Arc<DynamicFilterPhysicalExpr> {
        // Extract the right-side keys (probe side keys) from the `on` clauses
        // Dynamic filter will be created from build side values (left side) and applied to probe side (right side)
        let right_keys: Vec<_> = on.iter().map(|(_, r)| Arc::clone(r)).collect();
        // Initialize with a placeholder expression (true) that will be updated when the hash table is built
        Arc::new(DynamicFilterPhysicalExpr::new(right_keys, lit(true)))
    }

    /// Join types whose output rows all carry a matching key on both sides.
    ///
    /// For these a parent filter over one side's join keys can be transferred
    /// to the other side's input: an input row that fails the transferred
    /// filter can only pair with rows that fail the original, so pruning it
    /// changes nothing, and once the transferred filter is applied exactly on
    /// one side every output row satisfies the original. Outer, anti and mark
    /// joins also emit unmatched rows, whose key on the other side is absent,
    /// so the transferred filter is not exact for them.
    fn supports_key_transfer(join_type: JoinType) -> bool {
        matches!(
            join_type,
            JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi
        )
    }

    /// Maps each output column that is a plain `Column` join key on one side
    /// to the key expression on the other side, as `(to_right, to_left)`.
    ///
    /// `column_indices` are the (projected) output columns of this join. A key
    /// column that appears in several `on` pairs maps to the first of them.
    fn key_transfer_maps(
        &self,
        column_indices: &[ColumnIndex],
    ) -> (KeyTransferMap, KeyTransferMap) {
        // A transferred filter compares the other side's key with literals
        // typed for this side's key. The planner coerces both keys to one
        // type, and `try_new` does not check it, so make the assumption
        // explicit here.
        debug_assert!(
            self.on.iter().all(|(left_key, right_key)| {
                left_key.data_type(&self.left.schema()).ok()
                    == right_key.data_type(&self.right.schema()).ok()
            }),
            "join key data types differ: {:?}",
            self.on
        );
        let mut to_right = HashMap::new();
        let mut to_left = HashMap::new();
        for (output_idx, ci) in column_indices.iter().enumerate() {
            let (map, other_key) = match ci.side {
                JoinSide::Left => (
                    &mut to_right,
                    self.on
                        .iter()
                        .find(|(left_key, _)| is_column_at(left_key, ci.index))
                        .map(|(_, right_key)| right_key),
                ),
                JoinSide::Right => (
                    &mut to_left,
                    self.on
                        .iter()
                        .find(|(_, right_key)| is_column_at(right_key, ci.index))
                        .map(|(left_key, _)| left_key),
                ),
                // Only mark joins produce mark columns, and
                // `supports_key_transfer` excludes them; this arm is here for
                // exhaustiveness.
                JoinSide::None => continue,
            };
            if let Some(other_key) = other_key {
                map.insert(output_idx, Arc::clone(other_key));
            }
        }
        (to_right, to_left)
    }

    fn allow_join_dynamic_filter_pushdown(&self, config: &ConfigOptions) -> bool {
        let (_, probe_preserved) = self.join_type.on_lr_is_preserved();
        if !probe_preserved || !config.optimizer.enable_join_dynamic_filter_pushdown {
            return false;
        }

        // Null-aware joins tolerate probe pruning only while the build side
        // has no NULL keys (the pushed filter keeps NULL-valued probe rows via
        // the `IS NULL` escape in `preserve_probe_nulls`, but prunes others):
        // - LeftAnti emits a build-side NULL only when the probe is truly
        //   empty, and pruning every probe row would surface that NULL wrongly.
        // - Null-aware LeftMark marks a NULL-valued build row UNKNOWN when any
        //   probe row shares its correlation scope, and a pruned probe row
        //   would be missed by that scan.
        // NOT NULL build keys rule out both, so the filter stays there.
        if self.null_aware
            && self.on.iter().any(|(build_key, _)| {
                build_key.nullable(&self.left.schema()).unwrap_or(true)
            })
        {
            return false;
        }

        // Under `preserve_file_partitions`, file groups can report Hash without following
        // the dynamic filter hash router and look like a real hash repartition, so reject
        // Hash. Range inputs with matching split points are safe.
        // Follow-up work: enable dynamic filtering for preserve_file_partitioned scans (issue #20195).
        // https://github.com/apache/datafusion/issues/20195
        if config.optimizer.preserve_file_partitions > 0
            && self.mode == PartitionMode::Partitioned
            && matches!(
                (
                    self.left.output_partitioning(),
                    self.right.output_partitioning()
                ),
                (Partitioning::Hash(_, _), Partitioning::Hash(_, _))
            )
        {
            return false;
        }

        if self.mode == PartitionMode::Partitioned
            && !self.has_partitioned_dynamic_filter_routing()
        {
            return false;
        }

        true
    }

    fn has_partitioned_dynamic_filter_routing(&self) -> bool {
        match (
            self.left.output_partitioning(),
            self.right.output_partitioning(),
        ) {
            (
                Partitioning::Hash(_, left_partition_count),
                Partitioning::Hash(_, right_partition_count),
            ) => left_partition_count == right_partition_count,
            (Partitioning::Range(_), Partitioning::Range(_))
            | (Partitioning::KeyGrouped(_), Partitioning::KeyGrouped(_)) => {
                let children = [self.left.as_ref(), self.right.as_ref()];
                matches!(
                    self.input_distribution_requirements()
                        .unsatisfied_co_partitioned_children(self.name(), &children),
                    Ok(unsatisfied) if unsatisfied.is_empty()
                )
            }
            (left_partitioning, right_partitioning) => {
                left_partitioning.partition_count() == 1
                    && right_partitioning.partition_count() == 1
            }
        }
    }

    /// left (build) side which gets hashed
    pub fn left(&self) -> &Arc<dyn ExecutionPlan> {
        &self.left
    }

    /// right (probe) side which are filtered by the hash table
    pub fn right(&self) -> &Arc<dyn ExecutionPlan> {
        &self.right
    }

    /// Set of common columns used to join on
    pub fn on(&self) -> &[(PhysicalExprRef, PhysicalExprRef)] {
        &self.on
    }

    /// Filters applied before join output
    pub fn filter(&self) -> Option<&JoinFilter> {
        self.filter.as_ref()
    }

    /// How the join is performed
    pub fn join_type(&self) -> &JoinType {
        &self.join_type
    }

    /// The schema after join. Please be careful when using this schema,
    /// if there is a projection, the schema isn't the same as the output schema.
    pub fn join_schema(&self) -> &SchemaRef {
        &self.join_schema
    }

    /// The set of metrics the join records into, to share with a join that runs in its place,
    /// see [`HashJoinExecBuilder::with_metrics`].
    pub fn metrics_set(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    /// The partitioning mode of this hash join
    pub fn partition_mode(&self) -> &PartitionMode {
        &self.mode
    }

    /// Get null_equality
    pub fn null_equality(&self) -> NullEquality {
        self.null_equality
    }

    /// The level of splitting at which the join spills what does not fit, if it does.
    pub fn spill_level(&self) -> Option<usize> {
        self.spill_level
    }

    /// Whether this join spills what does not fit: one with a spill level, unless it is
    /// null-aware, as its result depends on every build row, or has a fetch, as its streams
    /// may stop before all of them hand their spilled rows over.
    fn may_spill(&self) -> bool {
        self.spill_level.is_some() && !self.null_aware && self.fetch.is_none()
    }

    /// Returns the dynamic filter expression produced by this hash join, if set.
    #[deprecated(
        since = "55.0.0",
        note = "Use ExecutionPlan::dynamic_expressions_produced instead"
    )]
    pub fn dynamic_filter_expr(&self) -> Option<&Arc<DynamicFilterPhysicalExpr>> {
        self.dynamic_filter.as_ref().map(|df| &df.filter)
    }

    /// Set the dynamic filter on this hash join.
    ///
    /// Setting a dynamic filter is what makes the join compute and publish
    /// build-side bounds during execution. [`Self::handle_child_pushdown_result`]
    /// sets one after finding a consumer for it in the probe side. Callers wiring a
    /// filter up by hand take on that check themselves.
    ///
    /// Resets any internal state that depends on any existing dynamic filter.
    ///
    /// Validates that the filter's children reference valid columns in
    /// the probe (right) side's schema.
    #[deprecated(
        since = "56.0.0",
        note = "unused by DataFusion; `HashJoinExec` restores its dynamic filter in `HashJoinExec::try_from_proto`, which sets the field directly. There is no replacement; please open an issue if you have a use case for it."
    )]
    pub fn with_dynamic_filter_expr(
        self,
        filter: Arc<DynamicFilterPhysicalExpr>,
    ) -> Result<Self> {
        self.set_dynamic_filter(filter)
    }

    /// Set the dynamic filter on this hash join, resetting any internal state
    /// that depends on an existing one and validating that the filter's
    /// children reference valid columns in the probe (right) side's schema.
    ///
    /// Only used to restore the filter when decoding a serialized plan: every
    /// other code path installs the filter in
    /// [`ExecutionPlan::handle_child_pushdown_result`].
    fn set_dynamic_filter(
        mut self,
        filter: Arc<DynamicFilterPhysicalExpr>,
    ) -> Result<Self> {
        let probe_schema = self.right.schema();
        for child in filter.children() {
            child.data_type(&probe_schema)?;
        }
        self.dynamic_filter = Some(HashJoinExecDynamicFilter {
            filter,
            // Initialize with an empty accumulator which will be lazily populated
            // during execution.
            build_accumulator: OnceLock::new(),
        });
        Ok(self)
    }

    /// The null-aware semantics of this join, if [`Self::null_aware`] is set.
    ///
    /// Errors if `null_aware` is set on a join that does not support it.
    pub(super) fn not_in(&self) -> Result<Option<NotIn>> {
        self.null_aware
            .then(|| {
                NotIn::try_new(
                    self.join_type,
                    self.mode,
                    self.on.len(),
                    self.null_aware_value_keys,
                    self.filter.is_some(),
                )
            })
            .transpose()
    }

    /// Calculate order preservation flags for this hash join.
    fn maintains_input_order(join_type: JoinType) -> Vec<bool> {
        // The output follows the probe (right) order only when every output
        // row is produced while scanning the probe side. Joins that also emit
        // rows from the build-side visited bitmap at the end break that order.
        vec![false, !need_produce_result_in_final(join_type)]
    }

    /// Get probe side information for the hash join.
    pub fn probe_side() -> JoinSide {
        // In current implementation right side is always probe side.
        JoinSide::Right
    }

    /// Return whether the join contains a projection
    pub fn contains_projection(&self) -> bool {
        self.projection.is_some()
    }

    /// Returns this join with each input narrowed to the columns that the join reads of it: the
    /// ones its projection outputs and the ones its keys and filter compare.
    ///
    /// A join without a projection outputs every column of its inputs, so only a join with one
    /// can read less than its inputs produce. An input is narrowed by a [`ProjectionExec`] over
    /// it, which projection pushdown can then move further down, into the joins and scans below.
    ///
    /// Returns `None` if the join reads every column of its inputs, or if it cannot take new
    /// inputs: it holds a build prepared for its current one, or a dynamic filter over its keys.
    pub fn try_narrow_inputs(&self) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(projection) = self.projection.as_deref() else {
            return Ok(None);
        };
        if self.prepared_build.is_some() || self.dynamic_filter.is_some() {
            return Ok(None);
        }
        let has_lambda = |expr: &Arc<dyn PhysicalExpr>| {
            expr.exists(|expr| Ok(expr.is::<LambdaExpr>() || expr.is::<LambdaVariable>()))
        };
        for (left_key, right_key) in &self.on {
            if has_lambda(left_key)? || has_lambda(right_key)? {
                return Ok(None);
            }
        }

        let mut left_reads = vec![false; self.left.schema().fields().len()];
        let mut right_reads = vec![false; self.right.schema().fields().len()];
        let mut read = |side: JoinSide, index: usize| {
            let reads = match side {
                JoinSide::Left => &mut left_reads,
                JoinSide::Right => &mut right_reads,
                JoinSide::None => return,
            };
            if let Some(read) = reads.get_mut(index) {
                *read = true;
            }
        };
        for &output in projection {
            if let Some(column) = self.column_indices.get(output) {
                read(column.side, column.index);
            }
        }
        for (left_key, right_key) in &self.on {
            for column in collect_columns(left_key) {
                read(JoinSide::Left, column.index());
            }
            for column in collect_columns(right_key) {
                read(JoinSide::Right, column.index());
            }
        }
        if let Some(filter) = &self.filter {
            for column in filter.column_indices() {
                read(column.side, column.index);
            }
        }

        let (left, left_positions) = narrow_join_input(&self.left, &left_reads)?;
        let (right, right_positions) = narrow_join_input(&self.right, &right_reads)?;
        if left_positions.is_none() && right_positions.is_none() {
            return Ok(None);
        }
        let position = |side: JoinSide, index: usize| -> Result<usize> {
            let positions = match side {
                JoinSide::Left => &left_positions,
                JoinSide::Right => &right_positions,
                JoinSide::None => return Ok(index),
            };
            match positions {
                None => Ok(index),
                Some(positions) => {
                    positions.get(index).copied().flatten().ok_or_else(|| {
                        internal_datafusion_err!(
                            "Join input column {index} was narrowed away"
                        )
                    })
                }
            }
        };
        let remap = |expr: &Arc<dyn PhysicalExpr>, side: JoinSide| {
            Arc::clone(expr)
                .transform(|expr| {
                    let Some(column) = expr.downcast_ref::<Column>() else {
                        return Ok(Transformed::no(expr));
                    };
                    let index = position(side, column.index())?;
                    Ok(Transformed::yes(
                        Arc::new(Column::new(column.name(), index))
                            as Arc<dyn PhysicalExpr>,
                    ))
                })
                .map(|transformed| transformed.data)
        };
        let on = self
            .on
            .iter()
            .map(|(left_key, right_key)| {
                Ok((
                    remap(left_key, JoinSide::Left)?,
                    remap(right_key, JoinSide::Right)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let filter = self
            .filter
            .as_ref()
            .map(|filter| -> Result<JoinFilter> {
                let column_indices = filter
                    .column_indices()
                    .iter()
                    .map(|column| {
                        Ok(ColumnIndex {
                            index: position(column.side, column.index)?,
                            side: column.side,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(JoinFilter::new(
                    Arc::clone(filter.expression()),
                    column_indices,
                    Arc::clone(filter.schema()),
                ))
            })
            .transpose()?;

        // The same output columns, at their places in the narrowed inputs' join.
        let (_, narrowed_columns) =
            build_join_schema(&left.schema(), &right.schema(), &self.join_type);
        let projection = projection
            .iter()
            .map(|&output| {
                let column = self.column_indices.get(output).ok_or_else(|| {
                    internal_datafusion_err!(
                        "Join projection column {output} is out of range"
                    )
                })?;
                let index = position(column.side, column.index)?;
                narrowed_columns
                    .iter()
                    .position(|narrowed| {
                        narrowed.side == column.side && narrowed.index == index
                    })
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Join output column {output} has no place after narrowing"
                        )
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        self.builder()
            .with_new_children(vec![left, right])?
            .with_on(on)
            .with_filter(filter)
            .with_projection(Some(projection))
            .build_exec()
            .map(Some)
    }

    /// Return new instance of [HashJoinExec] with the given projection.
    pub fn with_projection(&self, projection: Option<Vec<usize>>) -> Result<Self> {
        let projection = projection.map(Into::into);
        //  check if the projection is valid
        can_project(&self.schema(), projection.as_deref())?;
        let projection =
            combine_projections(projection.as_ref(), self.projection.as_ref())?;
        self.builder().with_projection_ref(projection).build()
    }

    /// This function creates the cache object that stores the plan properties such as schema, equivalence properties, ordering, partitioning, etc.
    #[expect(clippy::too_many_arguments)]
    fn compute_properties(
        left: &Arc<dyn ExecutionPlan>,
        right: &Arc<dyn ExecutionPlan>,
        schema: &SchemaRef,
        join_type: JoinType,
        on: JoinOnRef,
        mode: PartitionMode,
        projection: Option<&[usize]>,
        spilling: bool,
    ) -> Result<PlanProperties> {
        // Calculate equivalence properties: a join that may spill emits the rows of the groups it
        // spilled last, in no order.
        let maintains_input_order = if spilling {
            vec![false, false]
        } else {
            Self::maintains_input_order(join_type)
        };
        let mut eq_properties = join_equivalence_properties(
            left.equivalence_properties().clone(),
            right.equivalence_properties().clone(),
            &join_type,
            Arc::clone(schema),
            &maintains_input_order,
            Some(Self::probe_side()),
            on,
        )?;

        let mut output_partitioning = match mode {
            // The last probe stream of a broadcast join that spills joins every group it spilled,
            // with the probe rows of all streams: its output does not keep their partitioning.
            PartitionMode::CollectLeft if spilling => Partitioning::UnknownPartitioning(
                right.output_partitioning().partition_count(),
            ),
            PartitionMode::CollectLeft => {
                asymmetric_join_output_partitioning(left, right, &join_type)?
            }
            PartitionMode::Auto => Partitioning::UnknownPartitioning(
                right.output_partitioning().partition_count(),
            ),
            PartitionMode::Partitioned => {
                symmetric_join_output_partitioning(left, right, &join_type)?
            }
        };

        let emission_type =
            // LeftSemi does not emit rows during probing. It records matching build-side
            // rows in a bitmap and can only emit them after the probe side is exhausted.
            if left.boundedness().is_unbounded() || join_type == JoinType::LeftSemi {
                EmissionType::Final
            } else if right.pipeline_behavior() == EmissionType::Incremental {
                // Unmatched build-side rows can only be emitted once the probe side
                // is exhausted; everything else is emitted incrementally.
                if emits_unmatched_left_rows(join_type) {
                    EmissionType::Both
                } else {
                    EmissionType::Incremental
                }
            } else {
                right.pipeline_behavior()
            };

        // If contains projection, update the PlanProperties.
        if let Some(projection) = projection {
            // construct a map from the input expressions to the output expression of the Projection
            let projection_mapping = ProjectionMapping::from_indices(projection, schema)?;
            let out_schema = project_schema(schema, Some(&projection))?;
            output_partitioning =
                output_partitioning.project(&projection_mapping, &eq_properties);
            eq_properties = eq_properties.project(&projection_mapping, out_schema);
        }

        Ok(PlanProperties::new(
            eq_properties,
            output_partitioning,
            emission_type,
            boundedness_from_children([left, right]),
        ))
    }

    /// Returns a new `ExecutionPlan` that computes the same join as this one,
    /// with the left and right inputs swapped using the  specified
    /// `partition_mode`.
    ///
    /// # Notes:
    ///
    /// This function is public so other downstream projects can use it to
    /// construct `HashJoinExec` with right side as the build side.
    ///
    /// For using this interface directly, please refer to below:
    ///
    /// Hash join execution may require specific input partitioning (for example,
    /// the left child may have a single partition while the right child has multiple).
    ///
    /// Calling this function on join nodes whose children have already been repartitioned
    /// (e.g., after a `RepartitionExec` has been inserted) may break the partitioning
    /// requirements of the hash join. Therefore, ensure you call this function
    /// before inserting any repartitioning operators on the join's children.
    ///
    /// In DataFusion's default SQL interface, this function is used by the `JoinSelection`
    /// physical optimizer rule to determine a good join order, which is
    /// executed before the `EnforceDistribution` rule (the rule that may
    /// insert `RepartitionExec` operators).
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    ///
    /// Direct use of this API in downstream projects is discouraged because
    /// correctness depends on strict preconditions. See the notes above for
    /// correct usage.
    ///
    /// This API may change frequently as internal join optimizations evolve.
    ///
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn swap_inputs(
        &self,
        partition_mode: PartitionMode,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        assert_or_internal_err!(
            self.dynamic_filter.is_none(),
            "Cannot swap HashJoinExec inputs after dynamic filters have been constructed. \
             Optimizer rules that reorder join inputs must run before optimizer rules `FilterPushdown::new_post_optimization()`"
        );

        let left = self.left();
        let right = self.right();
        let new_join = self
            .builder()
            .with_type(self.join_type.swap())
            .with_new_children(vec![Arc::clone(right), Arc::clone(left)])?
            .with_on(
                self.on()
                    .iter()
                    .map(|(l, r)| (Arc::clone(r), Arc::clone(l)))
                    .collect(),
            )
            .with_filter(self.filter().map(JoinFilter::swap))
            .with_projection(swap_join_projection(
                left.schema().fields().len(),
                right.schema().fields().len(),
                self.projection.as_deref(),
                self.join_type(),
            ))
            .with_partition_mode(partition_mode)
            .build()?;
        // Semi / anti / mark joins output columns from one side only, so
        // swapping does not reorder them; an embedded projection already fixes
        // the order too. Otherwise a projection restores the original order.
        if is_existence_join(self.join_type) || self.projection.is_some() {
            Ok(Arc::new(new_join))
        } else {
            reorder_output_after_swap(Arc::new(new_join), &left.schema(), &right.schema())
        }
    }

    /// Writes to `state` what a table that this join builds depends on beside
    /// the rows of its left side: their schema, and how the join keys them.
    fn write_build_key(&self, state: &mut Fingerprinter) -> Option<()> {
        state.write_schema(&self.left.schema());
        state.write_usize(self.on.len());
        for (expr, _) in &self.on {
            state.write_expr(expr).ok()?;
        }
        state.write_hash(&self.null_equality);
        state.write_u64(self.random_state.seed());
        Some(())
    }

    /// The key of the reusable hash table this join would look up when executed.
    /// A distributed scheduler can use this to prefer a node holding that table.
    /// Computing the key neither reads nor populates the cache.
    pub fn build_artifact_key(&self, config: &SessionConfig) -> Option<Fingerprint> {
        let (_, key) = match self.mode {
            PartitionMode::CollectLeft => self.collected_build_key(config),
            PartitionMode::Partitioned => self.partitioned_build_key(config),
            PartitionMode::Auto => None,
        }?;
        Some(key)
    }

    fn collected_build_key(
        &self,
        config: &SessionConfig,
    ) -> Option<(Arc<dyn PlanArtifacts>, Fingerprint)> {
        artifact_key(config, &self.left, "hash join build", |state| {
            self.write_build_key(state)
        })
    }

    fn partitioned_build_key(
        &self,
        config: &SessionConfig,
    ) -> Option<(Arc<dyn PlanArtifacts>, Fingerprint)> {
        // The rows of a partition are those whose keys hash to it, or those
        // that the fingerprint of the left side tells.
        let (keys, partitions) = match self.left.output_partitioning() {
            Partitioning::Hash(keys, partitions) => (keys.as_slice(), *partitions),
            other if self.left.partitions_by_fingerprint() => {
                (&[][..], other.partition_count())
            }
            _ => return None,
        };
        let write = |state: &mut Fingerprinter| {
            self.write_build_key(state)?;
            state.write_usize(partitions);
            state.write_usize(keys.len());
            for key in keys {
                state.write_expr(key).ok()?;
            }
            Some(())
        };
        artifact_key(config, &self.left, "hash join builds", write)
    }

    /// The artifacts of the session that keep what this join builds of its
    /// left side, by a key that covers the rows of the left side and how the
    /// join keys them: if the session reuses artifacts, and the left side
    /// returns the same rows whenever it runs.
    fn build_reuse(&self, context: &TaskContext, partition: usize) -> Option<BuildReuse> {
        let (artifacts, key) = self.collected_build_key(context.session_config())?;
        let options = context.session_config().options();
        let metrics = MetricBuilder::new(&self.metrics);
        let history = artifacts
            .join_build_history(options)
            .map(|cache| policy::BuildHistory::start(cache, key, 1));
        let max_bytes = if history.as_ref().is_none_or(policy::BuildHistory::admitted) {
            artifacts.max_bytes(options)
        } else {
            0
        };
        Some(BuildReuse {
            history,
            keeps: Keeps::Collected {
                max_bytes,
                verify: artifacts.verify(options),
                saved: metrics.subset_time("build_time_saved", partition),
                artifacts,
                key,
            },
            expected: None,
            reused: MetricBuilder::new(&self.metrics).counter("build_reused", partition),
            kept: MetricBuilder::new(&self.metrics).counter("build_kept", partition),
        })
    }

    /// The table of `partition` of the build side of this join, a
    /// partitioned join, as the session of `context` keeps it, for one
    /// execution of the partition: `None` if the session reuses no
    /// artifacts, or the left side does not return the same rows in the same
    /// partitions whenever it runs.
    ///
    /// The tables of all the partitions are kept as one, once all are built,
    /// and a later join takes them all: its left side then does not run, and
    /// is told so when the first of its partitions asks. A node that runs the
    /// partitions of this join in its place, each as a join of its own, asks
    /// for the table of each and gives it to that join
    /// ([`HashJoinExecBuilder::with_partition_build`]); one that does not
    /// build the table of a partition after all tells so
    /// ([`PartitionBuild::abandon`]), and so does dropping what this
    /// returns before the table is built.
    pub fn partition_build(
        &self,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Option<PartitionBuild>> {
        if self.mode != PartitionMode::Partitioned {
            return Ok(None);
        }
        let tables = self
            .partition_tables
            .get_or_init(|| self.tables_of_partitions(context));
        let Some(tables) = tables else {
            return Ok(None);
        };
        if let Some(kept) = &tables.kept
            && !tables.verify
            && !tables.told.swap(true, Ordering::SeqCst)
        {
            let rows = kept.tables.iter().map(|table| table.batch.clone());
            output_reused(&self.left, &rows.collect::<Vec<_>>(), context)?;
            // The tables were built side by side: the time they save is
            // that of them all, counted once.
            MetricBuilder::new(&self.metrics)
                .subset_time("build_time_saved", partition)
                .add_duration(kept.elapsed);
        }
        tables.held.lock().started.get_or_insert_with(Instant::now);
        Ok(Some(PartitionBuild {
            execution: Arc::new(PartitionExecution {
                tables: Arc::clone(tables),
                partition,
                built: AtomicBool::new(false),
            }),
        }))
    }

    fn tables_of_partitions(
        &self,
        context: &TaskContext,
    ) -> Option<Arc<PartitionTables>> {
        let (artifacts, key) = self.partitioned_build_key(context.session_config())?;
        let partitions = self.left.output_partitioning().partition_count();
        let options = context.session_config().options();
        let verify = artifacts.verify(options);
        let history = artifacts
            .join_build_history(options)
            .map(|cache| policy::BuildHistory::start(cache, key, partitions));
        let admit = history.as_ref().is_none_or(policy::BuildHistory::admitted);
        let kept = if verify {
            artifacts.peek(&key)
        } else if admit {
            artifacts.begin_lookup(&key)
        } else {
            None
        };
        let kept = kept
            .and_then(|kept| kept.downcast::<KeptTables>().ok())
            .filter(|kept| kept.tables.len() == partitions);
        let kept = kept.and_then(|tables| {
            tables
                .try_restore(context.memory_pool())
                .unwrap_or_else(|error| {
                    log::warn!("could not restore retained hash tables: {error}");
                    None
                })
        });
        if admit && !verify {
            artifacts.finish_lookup(&key, kept.is_some());
        }
        let pending = admit.then(|| vec![None; partitions]);
        Some(Arc::new(PartitionTables {
            history,
            verify,
            max_bytes: if admit {
                artifacts.max_bytes(options)
            } else {
                0
            },
            artifacts,
            key,
            kept,
            told: AtomicBool::new(false),
            held: Mutex::new(HeldTables {
                tables: pending,
                bytes: 0,
                reserved: vec![],
                started: None,
            }),
            inserted: OnceLock::new(),
        }))
    }

    /// The largest bloom filter of build-side key hashes to push down, 0 for none.
    /// The probe keys must hash as the build keys do, so both have the same types.
    fn bloom_max_size(&self, options: &ConfigOptions) -> usize {
        let keys_hash_alike = self.on.iter().all(|(left, right)| {
            matches!(
                (
                    left.data_type(&self.left.schema()),
                    right.data_type(&self.right.schema()),
                ),
                (Ok(left), Ok(right)) if left == right
            )
        });
        if keys_hash_alike {
            options.optimizer.hash_join_bloom_filter_pushdown_max_size
        } else {
            0
        }
    }
}

impl DisplayAs for HashJoinExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                let display_filter = self.filter.as_ref().map_or_else(
                    || "".to_string(),
                    |f| format!(", filter={}", f.expression()),
                );
                let display_projections = if self.contains_projection() {
                    format!(
                        ", projection=[{}]",
                        self.projection
                            .as_ref()
                            .unwrap()
                            .iter()
                            .map(|index| format!(
                                "{}@{}",
                                self.join_schema.fields().get(*index).unwrap().name(),
                                index
                            ))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                } else {
                    "".to_string()
                };
                let display_null_equality =
                    if self.null_equality() == NullEquality::NullEqualsNull {
                        ", NullsEqual: true"
                    } else {
                        ""
                    };
                let display_fetch = self
                    .fetch
                    .map_or_else(String::new, |f| format!(", fetch={f}"));
                let display_null_aware =
                    match (self.null_aware, self.null_aware_value_keys) {
                        (false, _) => String::new(),
                        (true, 0 | 1) => ", null_aware".to_string(),
                        (true, n) => format!(", null_aware(value_keys={n})"),
                    };
                let display_prepared = self
                    .prepared_build
                    .as_ref()
                    .map_or_else(String::new, |prepared| {
                        format!(", prepared_build={} rows", prepared.num_rows())
                    });
                let display_key_summaries = if !self.key_summaries {
                    ", key_summaries=off".to_string()
                } else if !self.key_summary_min_gaps.is_empty() {
                    format!(", key_summary_min_gaps={:?}", self.key_summary_min_gaps)
                } else {
                    String::new()
                };
                let on = self
                    .on
                    .iter()
                    .map(|(c1, c2)| format!("({c1}, {c2})"))
                    .collect::<Vec<String>>()
                    .join(", ");
                write!(
                    f,
                    "HashJoinExec: mode={:?}, join_type={:?}, on=[{}]{}{}{}{}{}{}{}",
                    self.mode,
                    self.join_type,
                    on,
                    display_filter,
                    display_projections,
                    display_null_equality,
                    display_fetch,
                    display_null_aware,
                    display_prepared,
                    display_key_summaries,
                )
            }
            DisplayFormatType::TreeRender => {
                let on = self
                    .on
                    .iter()
                    .map(|(c1, c2)| {
                        format!("({} = {})", fmt_sql(c1.as_ref()), fmt_sql(c2.as_ref()))
                    })
                    .collect::<Vec<String>>()
                    .join(", ");

                if *self.join_type() != JoinType::Inner {
                    writeln!(f, "join_type={:?}", self.join_type)?;
                }

                writeln!(f, "on={on}")?;

                if let Some(prepared) = &self.prepared_build {
                    writeln!(f, "prepared_build={} rows", prepared.num_rows())?;
                }

                if self.null_equality() == NullEquality::NullEqualsNull {
                    writeln!(f, "NullsEqual: true")?;
                }

                if self.null_aware {
                    if self.null_aware_value_keys <= 1 {
                        writeln!(f, "null_aware")?;
                    } else {
                        writeln!(
                            f,
                            "null_aware(value_keys={})",
                            self.null_aware_value_keys
                        )?;
                    }
                }

                if !self.key_summaries {
                    writeln!(f, "key_summaries=off")?;
                } else if !self.key_summary_min_gaps.is_empty() {
                    writeln!(f, "key_summary_min_gaps={:?}", self.key_summary_min_gaps)?;
                }

                if let Some(filter) = self.filter.as_ref() {
                    writeln!(f, "filter={filter}")?;
                }

                if let Some(fetch) = self.fetch {
                    writeln!(f, "fetch={fetch}")?;
                }

                Ok(())
            }
        }
    }
}

impl ExecutionPlan for HashJoinExec {
    fn fingerprint(
        &self,
        state: &mut Fingerprinter,
    ) -> Result<NodeFingerprint, NoFingerprint> {
        let Self {
            left: _,
            right: _,
            on,
            filter,
            join_type,
            // Follow from the inputs, the join type and the projection.
            join_schema: _,
            column_indices: _,
            left_fut: _,
            // The rows of an attached build stand in for the left side, which
            // is a placeholder then: what they are is the caller's to know.
            prepared_build,
            partition_tables: _,
            as_partition: _,
            spill_level: _,
            build_room: _,
            build_partitions: _,
            // How the rows of the build side are hashed, and whether it is
            // collected or partitioned: neither changes a row.
            random_state: _,
            mode: _,
            metrics: _,
            projection,
            null_equality,
            null_aware,
            null_aware_value_keys,
            // Summaries of the build keys prune what the probe side reads, not its rows.
            key_summaries: _,
            key_summary_min_gaps: _,
            cache: _,
            dynamic_filter,
            fetch,
        } = self;
        if prepared_build.is_some() {
            return Err(NoFingerprint::new(
                "the join probes a prepared build instead of its left side",
            ));
        }
        state.write_usize(on.len());
        for (left, right) in on {
            state.write_expr(left)?;
            state.write_expr(right)?;
        }
        state.write_bool(filter.is_some());
        if let Some(filter) = filter {
            filter.fingerprint(state)?;
        }
        state.write_hash(join_type);
        state.write_hash(projection);
        state.write_hash(null_equality);
        state.write_bool(*null_aware);
        state.write_usize(*null_aware_value_keys);
        if let Some(HashJoinExecDynamicFilter {
            filter,
            build_accumulator: _,
        }) = dynamic_filter
        {
            let Some(id) = filter.expression_id() else {
                return Err(NoFingerprint::new(
                    "the dynamic filter of the join has no expression id",
                ));
            };
            state.produce_dynamic(id);
        }
        state.write_hash(fetch);
        // The side that only filters or marks the rows of the other does so
        // by which rows it holds.
        match join_type {
            JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => {
                state.ignore_repeats(1);
            }
            JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
                state.ignore_repeats(0);
            }
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {}
        }
        Ok(match fetch {
            Some(_) => NodeFingerprint::AnyValid,
            None => {
                state.maps_rows();
                NodeFingerprint::Deterministic
            }
        })
    }

    fn name(&self) -> &'static str {
        "HashJoinExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        match self.mode {
            PartitionMode::Partitioned => {
                let (left_expr, right_expr) = self
                    .on
                    .iter()
                    .map(|(l, r)| (Arc::clone(l), Arc::clone(r)))
                    .unzip();
                InputDistributionRequirements::co_partitioned(vec![
                    Distribution::KeyPartitioned(left_expr),
                    Distribution::KeyPartitioned(right_expr),
                ])
            }
            PartitionMode::CollectLeft => InputDistributionRequirements::new(vec![
                Distribution::SinglePartition,
                Distribution::UnspecifiedDistribution,
            ]),
            PartitionMode::Auto => InputDistributionRequirements::new(vec![
                Distribution::UnspecifiedDistribution,
                Distribution::UnspecifiedDistribution,
            ]),
        }
    }

    // For [JoinType::Inner] and [JoinType::RightSemi] in hash joins, the probe phase initiates by
    // applying the hash function to convert the join key(s) in each row into a hash value from the
    // probe side table in the order they're arranged. The hash value is used to look up corresponding
    // entries in the hash table that was constructed from the build side table during the build phase.
    //
    // Because of the immediate generation of result rows once a match is found,
    // the output of the join tends to follow the order in which the rows were read from
    // the probe side table. This is simply due to the sequence in which the rows were processed.
    // Hence, it appears that the hash join is preserving the order of the probe side.
    //
    // Meanwhile, in the case of a [JoinType::RightAnti] hash join,
    // the unmatched rows from the probe side are also kept in order.
    // This is because the **`RightAnti`** join is designed to return rows from the right
    // (probe side) table that have no match in the left (build side) table. Because the rows
    // are processed sequentially in the probe phase, and unmatched rows are directly output
    // as results, these results tend to retain the order of the probe side table.
    fn maintains_input_order(&self) -> Vec<bool> {
        if self.spill_level.is_some() {
            return vec![false, false];
        }
        Self::maintains_input_order(self.join_type)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.left, &self.right]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let join_keys = self
            .on
            .iter()
            .flat_map(|(left, right)| [Arc::clone(left), Arc::clone(right)]);
        let filter = self
            .filter
            .iter()
            .map(|filter| Arc::clone(filter.expression()));
        let dynamic_filter = self.dynamic_filter.iter().map(|dynamic_filter| {
            Arc::<DynamicFilterPhysicalExpr>::clone(&dynamic_filter.filter)
                as Arc<dyn PhysicalExpr>
        });
        crate::apply_expression_roots(join_keys.chain(filter).chain(dynamic_filter), f)
    }

    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.dynamic_filter
            .iter()
            .map(|dynamic_filter| {
                Arc::<DynamicFilterPhysicalExpr>::clone(&dynamic_filter.filter)
                    as Arc<dyn PhysicalExpr>
            })
            .collect()
    }

    fn renewed(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
        renewal: &mut FilterRenewal,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // A join that already took part in a run holds what the run built.
        if self.prepared_build.is_some()
            || self.as_partition.is_some()
            || self.build_room.is_some()
        {
            return Ok(None);
        }
        let dynamic_filter = self.dynamic_filter.as_ref();
        let dynamic_filter = dynamic_filter.map(|filter| HashJoinExecDynamicFilter {
            filter: renewal.filter(&filter.filter),
            build_accumulator: OnceLock::new(),
        });
        let filter = self.filter.as_ref();
        let filter = filter.map(|filter| filter.renewed(renewal)).transpose()?;
        let join = self.builder().with_filter(filter);
        let mut join = join.with_new_children(children)?;
        // Resetting the state resets the filter, which is this join's.
        join.exec.dynamic_filter = None;
        let mut join = join.reset_state();
        join.exec.dynamic_filter = dynamic_filter;
        join.build_exec().map(Some)
    }

    /// Creates a new HashJoinExec with different children while preserving configuration.
    ///
    /// This method is called during query optimization when the optimizer creates new
    /// plan nodes. Importantly, it creates a fresh bounds_accumulator via `try_new`
    /// rather than cloning the existing one because partitioning may have changed.
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        validate_child_count!(self, children);
        match options.children_properties {
            ChildrenPropertiesMode::Keep => {
                self.builder().with_new_children(children)?.build_exec()
            }
            ChildrenPropertiesMode::Recompute => self
                .builder()
                .recompute_properties()
                .with_new_children(children)?
                .build_exec(),
        }
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        self.builder().reset_state().build_exec()
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let on_left = self
            .on
            .iter()
            .map(|on| Arc::clone(&on.0))
            .collect::<Vec<_>>();
        let left_partitions = self.left.output_partitioning().partition_count();
        let right_partitions = self.right.output_partitioning().partition_count();

        assert_or_internal_err!(
            self.mode != PartitionMode::Partitioned
                || left_partitions == right_partitions,
            "Invalid HashJoinExec, partition count mismatch {left_partitions}!={right_partitions},\
             consider using RepartitionExec"
        );

        assert_or_internal_err!(
            self.mode != PartitionMode::CollectLeft || left_partitions == 1,
            "Invalid HashJoinExec, the output partition count of the left child must be 1 in CollectLeft mode,\
             consider using CoalescePartitionsExec or the EnforceDistribution rule"
        );

        let enable_dynamic_filter_pushdown = self
            .allow_join_dynamic_filter_pushdown(context.session_config().options())
            && self.dynamic_filter.is_some();

        let join_metrics = BuildProbeJoinMetrics::new(partition, &self.metrics);

        let not_in = self.not_in()?;

        let array_map_created_count = MetricBuilder::new(&self.metrics)
            .with_category(MetricCategory::Rows)
            .counter(ARRAY_MAP_CREATED_COUNT_METRIC_NAME, partition);

        // Initialize build_accumulator lazily with runtime partition counts (only if enabled)
        // Use RepartitionExec's random state (seeds: 0,0,0,0) for partition routing
        let repartition_random_state = REPARTITION_RANDOM_STATE;
        let build_accumulator = enable_dynamic_filter_pushdown
            .then(|| {
                self.dynamic_filter.as_ref().map(|df| {
                    let filter = Arc::clone(&df.filter);
                    let on_right = self
                        .on
                        .iter()
                        .map(|(_, right_expr)| Arc::clone(right_expr))
                        .collect::<Vec<_>>();
                    Some(Arc::clone(df.build_accumulator.get_or_init(|| {
                        Arc::new(
                            SharedBuildAccumulator::new_from_partition_mode(
                                self.mode,
                                self.left.as_ref(),
                                self.right.as_ref(),
                                filter,
                                on_right,
                                repartition_random_state,
                                self.null_equality,
                                not_in,
                                &context.session_config().options().optimizer,
                                self.bloom_max_size(context.session_config().options()),
                                MemoryConsumer::new("HashJoinBloom")
                                    .register(context.memory_pool()),
                                MetricBuilder::new(&self.metrics)
                                    .with_type(crate::metrics::MetricType::Summary)
                                    .subset_time(
                                        "dynamic_filter_publish_time",
                                        partition,
                                    ),
                            )
                            .with_key_summary_min_gaps(self.key_summary_min_gaps.clone()),
                        )
                    })))
                })
            })
            .flatten()
            .flatten();

        // A join that may spill writes what does not fit to disk. One probing a prepared
        // build, which other joins share, writes only its probe rows of the groups that the
        // build spilled when it was prepared, if it did.
        let spill = self
            .spill_level
            .filter(|_| {
                self.may_spill()
                    && self
                        .prepared_build
                        .as_ref()
                        .is_none_or(|prepared| prepared.is_spilled())
            })
            .map(|level| {
                let metrics = SpillMetrics::new(&self.metrics, partition);
                let compression = context.session_config().spill_compression();
                JoinSpill {
                    level,
                    build: SpillManager::new(
                        context.runtime_env(),
                        metrics.clone(),
                        self.left.schema(),
                    )
                    .with_compression_type(compression),
                    probe: SpillManager::new(
                        context.runtime_env(),
                        metrics,
                        self.right.schema(),
                    )
                    .with_compression_type(compression),
                }
            });
        let group_join = spill.as_ref().map(|_| {
            Arc::new(GroupJoin {
                build_schema: self.left.schema(),
                probe_schema: self.right.schema(),
                on: self.on.clone(),
                filter: self.filter.clone(),
                join_type: self.join_type,
                projection: self.projection.clone(),
                null_equality: self.null_equality,
                context: Arc::clone(&context),
            })
        });

        let with_visited_indices_bitmap = need_produce_result_in_final(self.join_type);
        let summary_shape = key_summary_shape(
            context.session_config().options(),
            &on_left,
            self.key_summaries,
            &self.key_summary_min_gaps,
        );
        let left_fut = match (&self.prepared_build, self.mode) {
            (Some(prepared), _) => {
                // Public join fields can change after builder validation.
                prepared.validate(self)?;
                let prepared = Arc::clone(prepared);
                let probe = || {
                    let data = prepared.probe_data(
                        right_partitions,
                        spill.clone(),
                        context.memory_pool(),
                    )?;
                    Ok(async move { Ok(data) })
                };
                // A join that joins groups the build spilled holds memory for them, which
                // goes once its streams are done, as an ordinary build side does.
                if spill.is_some() {
                    self.left_fut.try_once_for(right_partitions, probe)?
                } else {
                    self.left_fut.try_once(probe)?
                }
            }
            // The build side is shared by every probe partition, and lives only as long as their
            // streams hold it.
            (None, PartitionMode::CollectLeft) => {
                self.left_fut.try_once_for(right_partitions, || {
                    let parking = spill
                        .as_ref()
                        .filter(|_| self.build_room.is_none())
                        .and_then(|_| build_parking());
                    let reservation = build_consumer(
                        "HashJoinInput".to_string(),
                        spill.is_some(),
                        parking.as_ref(),
                    )
                    .register(context.memory_pool());

                    // A join that runs one partition of a partitioned join's build side
                    // takes the table that an earlier query kept of the partition, or gives
                    // the one it builds to be kept with those of the other partitions, as
                    // the partitioned join's partition would.
                    if let Some(build) = &self.as_partition {
                        let reuse = build
                            .clone()
                            .reuse(&self.metrics, build.execution.partition);
                        if let Some(kept) =
                            reuse.partition().and_then(PartitionBuild::kept)
                        {
                            reuse.taken(&kept);
                            return Ok(Either::Left(ready(JoinLeftData::try_new(
                                kept,
                                reservation,
                                &join_metrics,
                                with_visited_indices_bitmap,
                                right_partitions,
                                enable_dynamic_filter_pushdown,
                                summary_shape.as_ref(),
                                &on_left,
                                not_in,
                                self.random_state.random_state(),
                                reuse.into_partition(),
                            ))));
                        }
                        let left_stream = self.left.execute(0, Arc::clone(&context))?;
                        return Ok(Either::Right(collect_left_input(
                            self.random_state.random_state().clone(),
                            left_stream,
                            on_left.clone(),
                            join_metrics.clone(),
                            reservation,
                            with_visited_indices_bitmap,
                            right_partitions,
                            enable_dynamic_filter_pushdown,
                            Arc::clone(context.session_config().options()),
                            self.null_equality,
                            not_in,
                            array_map_created_count,
                            BuildMode::Ordinary,
                            self.build_partitions,
                            summary_shape.clone(),
                            Some(reuse),
                            spill.clone(),
                            self.build_room.clone(),
                            parking,
                        )));
                    }

                    // The build side that an earlier query kept stands in for the
                    // left side, which then does not run.
                    let mut reuse = self.build_reuse(&context, partition);
                    if let Some(reuse) = &mut reuse
                        && let Some(build) = reuse.collected(&reservation)?
                    {
                        if reuse.verifies() {
                            reuse.expected = Some(build);
                        } else {
                            let rows = std::slice::from_ref(&build.batch);
                            output_reused(&self.left, rows, &context)?;
                            reuse.taken(&build);
                            return Ok(Either::Left(ready(JoinLeftData::try_new(
                                build,
                                reservation,
                                &join_metrics,
                                with_visited_indices_bitmap,
                                right_partitions,
                                enable_dynamic_filter_pushdown,
                                summary_shape.as_ref(),
                                &on_left,
                                not_in,
                                self.random_state.random_state(),
                                None,
                            ))));
                        }
                    }

                    let left_stream = self.left.execute(0, Arc::clone(&context))?;

                    Ok(Either::Right(collect_left_input(
                        self.random_state.random_state().clone(),
                        left_stream,
                        on_left.clone(),
                        join_metrics.clone(),
                        reservation,
                        with_visited_indices_bitmap,
                        right_partitions,
                        enable_dynamic_filter_pushdown,
                        Arc::clone(context.session_config().options()),
                        self.null_equality,
                        not_in,
                        array_map_created_count,
                        BuildMode::Ordinary,
                        self.build_partitions,
                        summary_shape.clone(),
                        reuse,
                        spill.clone(),
                        self.build_room.clone(),
                        parking,
                    )))
                })?
            }
            (None, PartitionMode::Partitioned) => {
                let parking = spill
                    .as_ref()
                    .filter(|_| self.build_room.is_none())
                    .and_then(|_| build_parking());
                let reservation = build_consumer(
                    format!("HashJoinInput[{partition}]"),
                    spill.is_some(),
                    parking.as_ref(),
                )
                .register(context.memory_pool());

                // The table of the partition, as the session keeps it: that
                // of the join whose partition this one runs, if it runs one.
                let partition_build = match &self.as_partition {
                    Some(build) => Some(build.clone()),
                    None => self.partition_build(&context, partition)?,
                };
                let reuse =
                    partition_build.map(|build| build.reuse(&self.metrics, partition));
                // The table that an earlier query kept stands in for the
                // partition of the left side, which then does not run.
                let kept = reuse.as_ref().and_then(|reuse| reuse.partition()?.kept());
                OnceFut::new(match (kept, reuse) {
                    (Some(kept), Some(reuse)) => {
                        reuse.taken(&kept);
                        Either::Left(ready(JoinLeftData::try_new(
                            kept,
                            reservation,
                            &join_metrics,
                            with_visited_indices_bitmap,
                            1,
                            enable_dynamic_filter_pushdown,
                            summary_shape.as_ref(),
                            &on_left,
                            not_in,
                            self.random_state.random_state(),
                            reuse.into_partition(),
                        )))
                    }
                    (_, reuse) => {
                        let left_stream =
                            self.left.execute(partition, Arc::clone(&context))?;
                        Either::Right(collect_left_input(
                            self.random_state.random_state().clone(),
                            left_stream,
                            on_left.clone(),
                            join_metrics.clone(),
                            reservation,
                            with_visited_indices_bitmap,
                            1,
                            enable_dynamic_filter_pushdown,
                            Arc::clone(context.session_config().options()),
                            self.null_equality,
                            not_in,
                            array_map_created_count,
                            BuildMode::Ordinary,
                            self.left.output_partitioning().partition_count(),
                            summary_shape.clone(),
                            reuse,
                            spill.clone(),
                            self.build_room.clone(),
                            parking,
                        ))
                    }
                })
            }
            (None, PartitionMode::Auto) => {
                return plan_err!(
                    "Invalid HashJoinExec, unsupported PartitionMode {:?} in execute()",
                    PartitionMode::Auto
                );
            }
        };

        let batch_size = context.session_config().batch_size();

        // we have the batches and the hash map with their keys. We can how create a stream
        // over the right that uses this information to issue new batches.
        let right_stream = self.right.execute(partition, context)?;

        // update column indices to reflect the projection
        let column_indices_after_projection = match self.projection.as_ref() {
            Some(projection) => projection
                .iter()
                .map(|i| self.column_indices[*i].clone())
                .collect(),
            None => self.column_indices.clone(),
        };

        let on_right = self
            .on
            .iter()
            .map(|(_, right_expr)| Arc::clone(right_expr))
            .collect::<Vec<_>>();

        Ok(Box::pin(HashJoinStream::new(
            partition,
            self.schema(),
            on_right,
            self.filter.clone(),
            self.join_type,
            right_stream,
            self.random_state.random_state().clone(),
            join_metrics,
            column_indices_after_projection,
            self.null_equality,
            HashJoinStreamState::WaitBuildSide,
            BuildSide::Initial(BuildSideInitialState { left_fut }),
            batch_size,
            vec![],
            self.right.output_ordering().is_some(),
            build_accumulator,
            self.mode,
            self.fetch,
            group_join,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner().with_output_rows_skew())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        match (partition, self.mode) {
            // Left side is broadcast, so it always needs overall stats
            // Right side is partitioned, so it needs per-partition stats
            (Some(_), PartitionMode::CollectLeft) => {
                vec![ChildStats::At(None), ChildStats::At(partition)]
            }
            // For Partitioned mode, both sides are hash-partitioned symmetrically,
            // so each output partition uses the matching partition from both sides.
            (Some(_), PartitionMode::Partitioned) => {
                vec![ChildStats::At(partition), ChildStats::At(partition)]
            }
            // Overall stats requested, look up overall child stats.
            (None, _) => vec![ChildStats::At(None), ChildStats::At(None)],
            // Auto mode hasn't decided partitioning yet, so it needs
            // overall stats from both sides.
            (Some(_), PartitionMode::Auto) => {
                vec![ChildStats::At(None), ChildStats::At(None)]
            }
        }
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let left_stats = if let Some(prepared) = &self.prepared_build {
            // The declared left child supplies the schema but is never executed.
            Statistics::new_unknown(self.left.schema().as_ref())
                .with_num_rows(Precision::Exact(prepared.num_rows()))
        } else {
            input_stats[0].as_ref().clone()
        };
        let right_stats = input_stats[1].as_ref().clone();
        let stats = estimate_join_statistics(
            left_stats,
            right_stats,
            &self.on,
            self.null_equality,
            &self.join_type,
            &self.join_schema,
        )?;
        // Project statistics if there is a projection
        let stats = stats.project(self.projection.as_ref());
        // Apply the fetch, which limits each output partition separately
        Ok(Arc::new(with_per_partition_fetch(
            stats,
            self.fetch,
            self.properties().output_partitioning().partition_count(),
            args,
        )?))
    }

    /// Tries to push `projection` down through `hash_join`. If possible, performs the
    /// pushdown and returns a new [`HashJoinExec`] as the top plan which has projections
    /// as its children. Otherwise, returns `None`.
    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // A join with a projection of its own composes `projection` with it. Projection pushdown
        // then narrows its inputs to what it reads (see `try_narrow_inputs`).
        if self.contains_projection() {
            return try_embed_projection(projection, self);
        }
        if self.prepared_build.is_some() {
            return try_embed_projection(projection, self);
        }

        let schema = self.schema();
        if let Some(JoinData {
            projected_left_child,
            projected_right_child,
            join_filter,
            join_on,
        }) = try_pushdown_through_join_with_column_indices(
            projection,
            self.left(),
            self.right(),
            self.on(),
            &schema,
            self.filter(),
            self.column_indices.as_slice(),
        )? {
            self.builder()
                .with_new_children(vec![
                    Arc::new(projected_left_child),
                    Arc::new(projected_right_child),
                ])?
                .with_on(join_on)
                .with_filter(join_filter)
                // Returned early if projection is not None
                .with_projection(None)
                .build_exec()
                .map(Some)
        } else {
            try_embed_projection(projection, self)
        }
    }

    fn gather_filters_for_pushdown(
        &self,
        phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        // This is the physical-plan equivalent of `push_down_all_join` in
        // `datafusion/optimizer/src/push_down_filter.rs`. That function uses `lr_is_preserved`
        // to decide which parent predicates can be pushed past a logical join to its children,
        // then checks column references to route each predicate to the correct side.
        //
        // We apply the same two-level logic here:
        // 1. `lr_is_preserved` gates whether a side is eligible at all.
        // 2. For each filter, we check that all column references belong to the
        //    target child (using `column_indices` to map output column positions
        //    to join sides). Columns are mapped by position, never by name:
        //    different join sides, or a nested join on one side, can produce
        //    columns with the same name (e.g. nested mark joins both producing
        //    "mark" columns, or several `id` columns).
        let (left_preserved, right_preserved) = lr_is_preserved(self.join_type);

        // Map each output position to its input position, accounting for the
        // join's projection.
        let column_indices: Vec<ColumnIndex> = match self.projection.as_ref() {
            Some(projection) => projection
                .iter()
                .map(|i| self.column_indices[*i].clone())
                .collect(),
            None => self.column_indices.clone(),
        };

        let (mut left_mapping, mut right_mapping) = (HashMap::new(), HashMap::new());
        for (output_idx, ci) in column_indices.iter().enumerate() {
            match ci.side {
                JoinSide::Left => {
                    left_mapping.insert(output_idx, ci.index);
                }
                JoinSide::Right => {
                    right_mapping.insert(output_idx, ci.index);
                }
                // Mark columns cannot be pushed to either side.
                JoinSide::None => {}
            }
        }

        // Transfer filters across the equi-join keys: a parent filter over one
        // side's join-key columns holds for every matching row of the other
        // side too, so it is also pushed there, rewritten over that side's key
        // expressions. This is how a dynamic filter from a join above reaches
        // the scans on both sides of this join, and how a semi join prunes its
        // non-output side. Like the plain column routing, a transfer only
        // targets a side that `lr_is_preserved` permits.
        let (to_right, to_left) = if Self::supports_key_transfer(self.join_type) {
            self.key_transfer_maps(&column_indices)
        } else {
            Default::default()
        };
        let describe_child = |preserved: bool,
                              column_mapping: HashMap<usize, usize>,
                              key_map: &KeyTransferMap,
                              child: &Arc<dyn ExecutionPlan>|
         -> Result<ChildFilterDescription> {
            if !preserved {
                return Ok(ChildFilterDescription::all_unsupported(&parent_filters));
            }
            let mut description = ChildFilterDescription::from_child_with_column_mapping(
                &parent_filters,
                column_mapping,
                child,
            )?;
            transfer_key_filters(&parent_filters, key_map, &mut description)?;
            Ok(description)
        };

        let left_child =
            describe_child(left_preserved, left_mapping, &to_left, self.left())?;
        let mut right_child =
            describe_child(right_preserved, right_mapping, &to_right, self.right())?;

        // Add dynamic filters in Post phase if enabled. Skip when this join
        // already carries a dynamic filter from a previous pass — the shared
        // `Arc<DynamicFilterPhysicalExpr>` is still wired into the probe-side
        // scan's predicate, and re-creating it would AND a fresh duplicate
        // onto every Post-phase invocation (apache/datafusion-ballista#1359
        // surfaces this in AQE replan loops).
        if phase == FilterPushdownPhase::Post
            && self.dynamic_filter.is_none()
            && self.allow_join_dynamic_filter_pushdown(config)
        {
            // Add actual dynamic filter to right side (probe side)
            let dynamic_filter = Self::create_dynamic_filter(&self.on);
            right_child = right_child.with_self_filter(dynamic_filter);
        }

        Ok(FilterDescription::new()
            .with_child(left_child)
            .with_child(right_child))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let mut result = FilterPushdownPropagation::if_any(child_pushdown_result.clone());
        assert_eq!(child_pushdown_result.self_filters.len(), 2); // Should always be 2, we have 2 children
        let right_child_self_filters = &child_pushdown_result.self_filters[1]; // We only push down filters to the right child
        // We expect 0 or 1 self filters
        if let Some(filter) = right_child_self_filters.first() {
            let predicate = Arc::clone(&filter.predicate);
            if let Ok(dynamic_filter) =
                Arc::downcast::<DynamicFilterPhysicalExpr>(predicate)
            {
                // Note that we don't check `PushedDownPredicate::discriminant`: a node
                // that replies `PushedDown::No` may still retain the filter for
                // statistics pruning, so the reply does not tell us whether anyone will
                // actually read the filter. Instead we look for a consumer holding the
                // expression in the probe subtree.
                //
                // `self` here is the join with its post-pushdown children, so anything
                // that accepted the filter is already wired into `self.right`. Searching
                // from `self` would always find the producer expression pushed by this
                // join. This is the last chance to make the decision: the Post-phase
                // `FilterPushdown` rule is the final rule that mutates the plan.
                let has_consumer = dynamic_filter
                    .expression_id()
                    .map(|id| plan_contains_expression_id(&self.right, id))
                    .transpose()?
                    .unwrap_or(false);
                if has_consumer {
                    // Our self filter reached a consumer: rebuild the node holding onto
                    // the dynamic filter so that `execute` populates it from the build
                    // side. If it did not, we leave `dynamic_filter` as `None` and skip
                    // the (not cheap) bounds accumulation entirely.
                    let new_node = self
                        .builder()
                        .with_dynamic_filter(Some(HashJoinExecDynamicFilter {
                            filter: dynamic_filter,
                            build_accumulator: OnceLock::new(),
                        }))
                        .build_exec()?;
                    result = result.with_updated_node(new_node);
                }
            }
        }
        Ok(result)
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        self.builder()
            .with_fetch(limit)
            .build()
            .ok()
            .map(|exec| Arc::new(exec) as _)
    }
    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &crate::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalPlanNode>> {
        use datafusion_common::internal_datafusion_err;
        use datafusion_proto_models::protobuf;

        // Destructure exhaustively (no `..`) so that a newly added field is a
        // compile error here instead of being silently left out of the proto.
        let Self {
            left,
            right,
            on,
            filter,
            join_type,
            mode,
            projection,
            null_equality,
            null_aware,
            null_aware_value_keys,
            key_summaries,
            key_summary_min_gaps,
            dynamic_filter,
            fetch,
            // derived from the children's schemas by the builder on decode
            join_schema: _,
            // runtime build-side state, not part of the plan
            left_fut: _,
            // runtime state of the reuse of build sides, set where the plan runs
            partition_tables: _,
            as_partition: _,
            prepared_build,
            // the fixed `HASH_JOIN_SEED` constant, set identically by the
            // builder on decode
            random_state: _,
            // runtime metrics, not part of the plan
            metrics: _,
            // recomputed by the builder on decode
            column_indices: _,
            // recomputed by the builder on decode
            cache: _,
            // whether the join spills is set where the plan runs, as is the room of a
            // spilled parent's table its groups' joins take bytes from
            spill_level: _,
            build_room: _,
            build_partitions: _,
        } = self;

        if prepared_build.is_some() {
            return datafusion_common::not_impl_err!(
                "HashJoinExec with a prepared build cannot be serialized"
            );
        }
        let left = ctx.encode_child(left)?;
        let right = ctx.encode_child(right)?;

        let on = on
            .iter()
            .map(|(l, r)| -> Result<protobuf::JoinOn> {
                Ok(protobuf::JoinOn {
                    left: Some(ctx.encode_expr(l)?),
                    right: Some(ctx.encode_expr(r)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let join_type = crate::joins::proto::join_type_to_proto(*join_type);
        let null_equality = crate::joins::proto::null_equality_to_proto(*null_equality);
        // `PartitionMode` is specific to `HashJoinExec`, so its conversion stays
        // inline (by-name on purpose: the enums are numbered differently).
        let partition_mode = match mode {
            PartitionMode::CollectLeft => protobuf::PartitionMode::CollectLeft,
            PartitionMode::Partitioned => protobuf::PartitionMode::Partitioned,
            PartitionMode::Auto => protobuf::PartitionMode::Auto,
        };

        let filter = filter
            .as_ref()
            .map(|f| crate::joins::proto::join_filter_to_proto(f, ctx))
            .transpose()?;

        let dynamic_filter = dynamic_filter
            .as_ref()
            .map(|df| {
                let df_expr: Arc<dyn PhysicalExpr> =
                    Arc::clone(&df.filter) as Arc<dyn PhysicalExpr>;
                ctx.encode_expr(&df_expr)
            })
            .transpose()?;

        Ok(Some(protobuf::PhysicalPlanNode {
            physical_plan_type: Some(
                protobuf::physical_plan_node::PhysicalPlanType::HashJoin(Box::new(
                    protobuf::HashJoinExecNode {
                        left: Some(Box::new(left)),
                        right: Some(Box::new(right)),
                        on,
                        join_type: join_type.into(),
                        partition_mode: partition_mode.into(),
                        null_equality: null_equality.into(),
                        filter,
                        // Proto3 `repeated` cannot distinguish `None` from
                        // `Some(vec![])`. `Some(vec![])` (reachable via
                        // `try_embed_projection` for e.g. `SELECT count(1) … JOIN …`)
                        // changes the output schema, so it is encoded with the
                        // single-element sentinel `[u32::MAX]` (never a valid column
                        // index); every other state is sent as-is. See
                        // `try_from_proto` for the matching decoder.
                        projection: match projection.as_ref() {
                            None => Vec::new(),
                            Some(v) if v.is_empty() => vec![u32::MAX],
                            Some(v) => v.iter().map(|x| *x as u32).collect(),
                        },
                        null_aware: *null_aware,
                        null_aware_value_keys: u32::try_from(*null_aware_value_keys)
                            .map_err(|_| {
                                internal_datafusion_err!(
                                    "HashJoinExec: null_aware_value_keys {null_aware_value_keys} does not fit in u32"
                                )
                            })?,
                        without_key_summaries: !*key_summaries,
                        key_summary_min_gaps: key_summary_min_gaps.clone(),
                        dynamic_filter,
                        fetch: fetch.map(|f| f as u64),
                    },
                )),
            ),
        }))
    }
}

#[cfg(feature = "proto")]
impl HashJoinExec {
    /// Reconstruct a [`HashJoinExec`] from its protobuf representation.
    pub fn try_from_proto(
        node: &datafusion_proto_models::protobuf::PhysicalPlanNode,
        ctx: &crate::proto::ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion_common::{internal_datafusion_err, utils::usize_from_wire};
        use datafusion_proto_models::protobuf;
        use std::any::Any;

        let hashjoin = crate::expect_plan_variant!(
            node,
            protobuf::physical_plan_node::PhysicalPlanType::HashJoin,
            "HashJoinExec",
        );

        // Destructure exhaustively (no `..`) so that a newly added proto field
        // is a compile error here instead of being silently ignored.
        let protobuf::HashJoinExecNode {
            left,
            right,
            on,
            join_type,
            partition_mode,
            null_equality,
            filter,
            projection,
            null_aware,
            null_aware_value_keys,
            without_key_summaries,
            key_summary_min_gaps,
            dynamic_filter,
            fetch,
        } = &**hashjoin;

        let left = ctx.decode_required_child(left.as_deref(), "HashJoinExec", "left")?;
        let right =
            ctx.decode_required_child(right.as_deref(), "HashJoinExec", "right")?;
        let left_schema = left.schema();
        let right_schema = right.schema();

        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = on
            .iter()
            .map(|col| {
                let l = ctx.decode_required_expr(
                    col.left.as_ref(),
                    left_schema.as_ref(),
                    "HashJoinExec",
                    "on.left",
                )?;
                let r = ctx.decode_required_expr(
                    col.right.as_ref(),
                    right_schema.as_ref(),
                    "HashJoinExec",
                    "on.right",
                )?;
                Ok((l, r))
            })
            .collect::<Result<_>>()?;

        let join_type =
            crate::joins::proto::join_type_from_proto(*join_type, "HashJoinExec")?;
        let null_equality = crate::joins::proto::null_equality_from_proto(
            *null_equality,
            "HashJoinExec",
        )?;
        // `PartitionMode` is specific to `HashJoinExec`, so its conversion stays
        // inline (by-name on purpose: the enums are numbered differently).
        let partition_mode = match protobuf::PartitionMode::try_from(*partition_mode)
            .map_err(|_| {
                internal_datafusion_err!(
                    "HashJoinExec: unknown PartitionMode {partition_mode}"
                )
            })? {
            protobuf::PartitionMode::CollectLeft => PartitionMode::CollectLeft,
            protobuf::PartitionMode::Partitioned => PartitionMode::Partitioned,
            protobuf::PartitionMode::Auto => PartitionMode::Auto,
        };

        let filter = filter
            .as_ref()
            .map(|f| crate::joins::proto::join_filter_from_proto(f, ctx, "HashJoinExec"))
            .transpose()?;

        // Preserve the empty-projection sentinel written by `try_to_proto`.
        let projection = match projection.as_slice() {
            [] => None,
            [u32::MAX] => Some(Vec::new()),
            indices => Some(indices.iter().map(|i| *i as usize).collect()),
        };

        // Restore the row limit that `limit_pushdown` may have pushed into the
        // join. The field is presence-tracked, so a message written before it
        // existed decodes to `None` (no limit) rather than to `Some(0)`.
        let fetch = fetch
            .map(|fetch| usize_from_wire(fetch, "HashJoinExec", "fetch"))
            .transpose()?;

        let mut hash_join = HashJoinExecBuilder::new(left, right, on, join_type)
            .with_filter(filter)
            .with_projection(projection)
            .with_partition_mode(partition_mode)
            .with_null_equality(null_equality)
            .with_null_aware(*null_aware)
            // `0` is an unset count, which `build` accepts only for a single
            // key. Messages predating the field decode it as 0; they can only
            // hold scalar `NOT IN` joins.
            .with_null_aware_value_keys(usize_from_wire(
                u64::from(*null_aware_value_keys),
                "HashJoinExec",
                "null_aware_value_keys",
            )?)
            // Absent, as from older senders, a join carries whole summaries.
            .with_key_summaries(!*without_key_summaries)
            .with_key_summary_min_gaps(key_summary_min_gaps.clone())
            .with_fetch(fetch)
            .build()?;

        if let Some(dynamic_filter_proto) = dynamic_filter {
            // The dynamic filter is a `DynamicFilterPhysicalExpr` over the probe
            // (right) side; decode against the right schema then downcast.
            let dynamic_filter_expr =
                ctx.decode_expr(dynamic_filter_proto, right_schema.as_ref())?;
            let df = (dynamic_filter_expr as Arc<dyn Any + Send + Sync>)
                .downcast::<DynamicFilterPhysicalExpr>()
                .map_err(|_| {
                    internal_datafusion_err!(
                        "HashJoinExec dynamic_filter did not decode to a DynamicFilterPhysicalExpr"
                    )
                })?;
            hash_join = hash_join.set_dynamic_filter(df)?;
        }

        Ok(Arc::new(hash_join))
    }
}

/// Field-level tests for the `try_to_proto` / `try_from_proto` hooks.
///
/// These cover the three states of `projection` that proto3 cannot express
/// directly (the `[u32::MAX]` sentinel), `fetch` presence semantics — the field
/// dropped in #24165, which the central `Debug`-comparing round-trip tests
/// could not see — and the by-name `PartitionMode` mapping, whose discriminants
/// deliberately differ between the plan and the wire.
#[cfg(all(test, feature = "proto"))]
mod proto_tests {
    use super::*;
    use crate::proto::{ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx};
    use crate::proto_test_util::{
        StubPlanDecoder, StubPlanEncoder, UnreachablePlanDecoder, column_node,
        encoded_child_node, stub_child,
    };
    use datafusion_physical_expr::expressions::Column;
    use datafusion_proto_models::protobuf;

    /// An inner hash join on `a = a` between two stub children.
    fn join_builder() -> HashJoinExecBuilder {
        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> =
            vec![(Arc::new(Column::new("a", 0)), Arc::new(Column::new("a", 0)))];
        HashJoinExecBuilder::new(stub_child(), stub_child(), on, JoinType::Inner)
    }

    /// Encode `plan` with a stub encoder, returning the `HashJoinExecNode`.
    fn encode(
        plan: &HashJoinExec,
        encoder: &StubPlanEncoder,
    ) -> protobuf::HashJoinExecNode {
        let ctx = ExecutionPlanEncodeCtx::new(encoder);
        let node = plan
            .try_to_proto(&ctx)
            .unwrap()
            .expect("HashJoinExec should encode to Some(node)");
        match node.physical_plan_type {
            Some(protobuf::physical_plan_node::PhysicalPlanType::HashJoin(join)) => *join,
            other => panic!("expected a HashJoin node, got {other:?}"),
        }
    }

    /// Encode a join whose only non-default state is its projection.
    fn encode_projection(projection: Option<Vec<usize>>) -> Vec<u32> {
        let plan = join_builder().with_projection(projection).build().unwrap();
        encode(&plan, &StubPlanEncoder::ok()).projection
    }

    /// A hand-built `HashJoinExecNode` wrapped in its `PhysicalPlanNode`.
    fn join_node(node: protobuf::HashJoinExecNode) -> protobuf::PhysicalPlanNode {
        protobuf::PhysicalPlanNode {
            physical_plan_type: Some(
                protobuf::physical_plan_node::PhysicalPlanType::HashJoin(Box::new(node)),
            ),
        }
    }

    /// A decodable `HashJoinExecNode`: two children, one join key, no filter.
    fn decodable_node() -> protobuf::HashJoinExecNode {
        protobuf::HashJoinExecNode {
            left: Some(Box::new(encoded_child_node())),
            right: Some(Box::new(encoded_child_node())),
            on: vec![protobuf::JoinOn {
                left: Some(column_node("a", 0)),
                right: Some(column_node("a", 0)),
            }],
            join_type: protobuf::JoinType::Inner.into(),
            partition_mode: protobuf::PartitionMode::Partitioned.into(),
            null_equality: protobuf::NullEquality::NullEqualsNothing.into(),
            filter: None,
            projection: vec![],
            null_aware: false,
            null_aware_value_keys: 0,
            without_key_summaries: false,
            key_summary_min_gaps: vec![],
            dynamic_filter: None,
            fetch: None,
        }
    }

    /// Decode `node` with a stub decoder.
    fn decode(node: protobuf::HashJoinExecNode) -> Arc<dyn ExecutionPlan> {
        let decoder = StubPlanDecoder::ok();
        let ctx = ExecutionPlanDecodeCtx::new(&decoder);
        HashJoinExec::try_from_proto(&join_node(node), &ctx).unwrap()
    }

    /// View a decoded plan as the `HashJoinExec` it must be.
    fn as_join(plan: &Arc<dyn ExecutionPlan>) -> &HashJoinExec {
        plan.downcast_ref::<HashJoinExec>()
            .expect("decoded plan should be a HashJoinExec")
    }

    /// "No projection" is the empty repeated field.
    #[test]
    fn try_to_proto_encodes_an_absent_projection_as_empty() {
        assert_eq!(encode_projection(None), Vec::<u32>::new());
    }

    /// An *empty* projection changes the output schema, so it cannot share the
    /// "absent" encoding: it goes out as the `[u32::MAX]` sentinel.
    #[test]
    fn try_to_proto_encodes_an_empty_projection_as_the_sentinel() {
        assert_eq!(encode_projection(Some(vec![])), vec![u32::MAX]);
    }

    #[test]
    fn try_to_proto_encodes_a_non_empty_projection_as_is() {
        assert_eq!(encode_projection(Some(vec![0, 2])), vec![0, 2]);
    }

    #[test]
    fn try_from_proto_decodes_an_empty_projection_field_as_absent() {
        let plan = decode(decodable_node());

        assert!(as_join(&plan).projection.is_none());
    }

    #[test]
    fn try_from_proto_decodes_the_sentinel_as_an_empty_projection() {
        let mut node = decodable_node();
        node.projection = vec![u32::MAX];

        let plan = decode(node);
        let projection = as_join(&plan)
            .projection
            .as_ref()
            .expect("the sentinel decodes to Some(empty)");
        assert!(projection.is_empty());
    }

    #[test]
    fn try_from_proto_decodes_a_non_empty_projection_as_is() {
        let mut node = decodable_node();
        node.projection = vec![0, 2];

        let plan = decode(node);
        assert_eq!(
            as_join(&plan).projection.as_deref(),
            Some([0, 2].as_slice())
        );
    }

    /// The regression guard for #24165: an unlimited join must not encode as
    /// `Some(0)`, and a limited one must keep its limit.
    #[test]
    fn try_to_proto_encodes_fetch_by_presence() {
        let unlimited = join_builder().build().unwrap();
        assert_eq!(encode(&unlimited, &StubPlanEncoder::ok()).fetch, None);

        let limited = join_builder().with_fetch(Some(10)).build().unwrap();
        assert_eq!(encode(&limited, &StubPlanEncoder::ok()).fetch, Some(10));

        let empty = join_builder().with_fetch(Some(0)).build().unwrap();
        assert_eq!(encode(&empty, &StubPlanEncoder::ok()).fetch, Some(0));
    }

    /// A message written before `fetch` existed has no value on the wire, and
    /// must decode to "no limit" rather than to `Some(0)` ("no rows").
    #[test]
    fn try_from_proto_decodes_an_absent_fetch_as_no_limit() {
        assert_eq!(as_join(&decode(decodable_node())).fetch, None);
    }

    #[test]
    fn try_from_proto_decodes_a_present_fetch() {
        let mut node = decodable_node();
        node.fetch = Some(10);
        assert_eq!(as_join(&decode(node)).fetch, Some(10));

        let mut node = decodable_node();
        node.fetch = Some(0);
        assert_eq!(as_join(&decode(node)).fetch, Some(0));
    }

    /// `fetch` is a `u64` on the wire and a `usize` in the plan. The conversion
    /// is checked rather than `as usize`, so a value too large for the target
    /// is reported instead of truncated — on a 64-bit target every `u64` fits,
    /// and the largest one must come back intact rather than wrapping.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn try_from_proto_decodes_the_largest_fetch_without_truncating() {
        let plan = decode({
            let mut node = decodable_node();
            node.fetch = Some(u64::MAX);
            node
        });

        assert_eq!(as_join(&plan).fetch, Some(usize::MAX));
    }

    /// The plan-side and wire-side `PartitionMode` discriminants differ, so the
    /// mapping has to be by name in both directions.
    #[test]
    fn partition_mode_round_trips_by_name() {
        for (mode, wire) in [
            (
                PartitionMode::CollectLeft,
                protobuf::PartitionMode::CollectLeft,
            ),
            (
                PartitionMode::Partitioned,
                protobuf::PartitionMode::Partitioned,
            ),
            (PartitionMode::Auto, protobuf::PartitionMode::Auto),
        ] {
            let plan = join_builder().with_partition_mode(mode).build().unwrap();
            let node = encode(&plan, &StubPlanEncoder::ok());
            assert_eq!(node.partition_mode, i32::from(wire), "encoding {mode:?}");

            let mut decodable = decodable_node();
            decodable.partition_mode = node.partition_mode;
            assert_eq!(*as_join(&decode(decodable)).partition_mode(), mode);
        }
    }

    #[test]
    fn try_from_proto_rejects_an_unknown_partition_mode() {
        let decoder = StubPlanDecoder::ok();
        let ctx = ExecutionPlanDecodeCtx::new(&decoder);
        let mut node = decodable_node();
        node.partition_mode = 42;

        let err = HashJoinExec::try_from_proto(&join_node(node), &ctx).unwrap_err();
        assert!(
            err.to_string()
                .contains("HashJoinExec: unknown PartitionMode 42")
        );
    }

    /// `null_aware` is only legal on a `LeftAnti` join, so the round trip has
    /// to carry the join type with it.
    #[test]
    fn null_aware_round_trips() {
        let plan = join_builder()
            .with_type(JoinType::LeftAnti)
            .with_null_aware(true)
            .build()
            .unwrap();
        assert!(encode(&plan, &StubPlanEncoder::ok()).null_aware);

        let mut node = decodable_node();
        node.join_type = protobuf::JoinType::Leftanti.into();
        node.null_aware = true;
        // `decodable_node` is `Partitioned`, which a null-aware join rejects
        // (see `try_from_proto_rejects_a_null_aware_partitioned_join`).
        node.partition_mode = protobuf::PartitionMode::CollectLeft.into();
        assert!(as_join(&decode(node)).null_aware);
    }

    /// A null-aware join decides in the final stage from state shared across
    /// the probe partitions, which `PartitionMode::Partitioned` does not give
    /// it. Decoding goes through the same builder as `try_new`, so a node
    /// written with that combination is rejected rather than silently
    /// returning rows for a `NOT IN` whose subquery contains NULL.
    #[test]
    fn try_from_proto_rejects_a_null_aware_partitioned_join() {
        let decoder = StubPlanDecoder::ok();
        let ctx = ExecutionPlanDecodeCtx::new(&decoder);
        let mut node = decodable_node();
        node.join_type = protobuf::JoinType::Leftanti.into();
        node.null_aware = true;
        assert_eq!(
            node.partition_mode,
            protobuf::PartitionMode::Partitioned as i32
        );

        let err = HashJoinExec::try_from_proto(&join_node(node), &ctx).unwrap_err();
        assert!(
            err.to_string()
                .contains("null_aware joins require PartitionMode::CollectLeft"),
            "{err}"
        );
    }

    /// A multi-column `NOT IN` keeps its value key count through the round
    /// trip. A count of 0, which is also how a node written before the field
    /// existed decodes it, stays unset: accepted for a single key, rejected
    /// for more.
    #[test]
    fn null_aware_value_keys_round_trip() {
        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = vec![
            (Arc::new(Column::new("a", 0)), Arc::new(Column::new("a", 0))),
            (Arc::new(Column::new("a", 0)), Arc::new(Column::new("a", 0))),
        ];
        let plan =
            HashJoinExecBuilder::new(stub_child(), stub_child(), on, JoinType::LeftAnti)
                .with_partition_mode(PartitionMode::CollectLeft)
                .with_null_aware(true)
                .with_null_aware_value_keys(2)
                .build()
                .unwrap();
        assert_eq!(
            encode(&plan, &StubPlanEncoder::ok()).null_aware_value_keys,
            2
        );

        let mut node = decodable_node();
        node.join_type = protobuf::JoinType::Leftanti.into();
        node.partition_mode = protobuf::PartitionMode::CollectLeft.into();
        node.null_aware = true;
        node.on = vec![node.on[0].clone(), node.on[0].clone()];
        node.null_aware_value_keys = 2;
        assert_eq!(as_join(&decode(node.clone())).null_aware_value_keys, 2);

        node.null_aware_value_keys = 0;
        let decoder = StubPlanDecoder::ok();
        let ctx = ExecutionPlanDecodeCtx::new(&decoder);
        let err =
            HashJoinExec::try_from_proto(&join_node(node.clone()), &ctx).unwrap_err();
        assert!(
            err.to_string().contains("with_null_aware_value_keys"),
            "{err}"
        );

        node.on.truncate(1);
        assert_eq!(as_join(&decode(node)).null_aware_value_keys, 0);
    }

    #[test]
    fn try_to_proto_encodes_both_children_and_both_key_sides() {
        let encoder = StubPlanEncoder::ok();
        let node = encode(&join_builder().build().unwrap(), &encoder);

        assert_eq!(encoder.plan_calls(), 2);
        assert_eq!(encoder.expr_calls(), 2);
        assert_eq!(node.left, Some(Box::new(encoded_child_node())));
        assert_eq!(node.right, Some(Box::new(encoded_child_node())));
    }

    #[test]
    fn try_to_proto_propagates_child_encode_error() {
        let plan = join_builder().build().unwrap();
        let encoder = StubPlanEncoder::failing_on_plan(2);
        let ctx = ExecutionPlanEncodeCtx::new(&encoder);

        let err = plan.try_to_proto(&ctx).unwrap_err();
        assert!(
            err.to_string()
                .contains("stub plan encode failure on call 2")
        );
    }

    #[test]
    fn try_from_proto_rejects_a_different_plan_variant() {
        let decoder = UnreachablePlanDecoder::new();
        let ctx = ExecutionPlanDecodeCtx::new(&decoder);

        let err = HashJoinExec::try_from_proto(&encoded_child_node(), &ctx).unwrap_err();
        assert!(err.to_string().contains("not a HashJoinExec"));
    }

    #[test]
    fn try_from_proto_rejects_a_missing_child() {
        let decoder = UnreachablePlanDecoder::new();
        let ctx = ExecutionPlanDecodeCtx::new(&decoder);
        let mut node = decodable_node();
        node.left = None;

        let err = HashJoinExec::try_from_proto(&join_node(node), &ctx).unwrap_err();
        assert!(
            err.to_string()
                .contains("HashJoinExec is missing required field 'left'")
        );
    }
}

/// Output column index of a join, mapped to the equivalent join-key expression
/// on the other side of the join (in that side's input schema).
type KeyTransferMap = HashMap<usize, PhysicalExprRef>;

fn is_column_at(expr: &PhysicalExprRef, index: usize) -> bool {
    expr.downcast_ref::<Column>()
        .is_some_and(|column| column.index() == index)
}

/// Marks every parent filter whose columns are all join keys in `key_map` as
/// supported for `child`, rewritten over the other side's key expressions.
///
/// `key_map` only holds columns of the other side, so a filter it rewrites is
/// one the plain column analysis marked unsupported for `child`. A filter that
/// references any other column is left as that analysis routed it. A filter
/// with no columns comes back unchanged and was already accepted, so
/// rewriting it is a no-op.
fn transfer_key_filters(
    parent_filters: &[Arc<dyn PhysicalExpr>],
    key_map: &KeyTransferMap,
    child: &mut ChildFilterDescription,
) -> Result<()> {
    if key_map.is_empty() {
        return Ok(());
    }
    for (filter, pushed) in parent_filters.iter().zip(child.parent_filters.iter_mut()) {
        if let Some(transferred) = transfer_filter_across_keys(filter, key_map)? {
            *pushed = PushedDownPredicate::supported(transferred);
        }
    }
    Ok(())
}

/// Rewrites `filter` over the other side's join keys, or returns `None` when
/// it references a column that is not a transferable key.
///
/// A [`DynamicFilterPhysicalExpr`] comes out as a view sharing the original's
/// state with its key columns remapped, so it keeps tracking the build side.
fn transfer_filter_across_keys(
    filter: &Arc<dyn PhysicalExpr>,
    key_map: &KeyTransferMap,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let mut all_keys = true;
    let transformed = Arc::clone(filter).transform_down(|expr| {
        let Some(column) = expr.downcast_ref::<Column>() else {
            return Ok(Transformed::no(expr));
        };
        match key_map.get(&column.index()) {
            // The replacement is in the other side's input schema, so its
            // columns are not output indices of this join: `Jump` over it.
            // Descending would substitute again whenever the key column's
            // index is also an output index, e.g. `CAST(k@0 AS Int64)` for
            // output column 0, and never terminate.
            Some(other_key) => Ok(Transformed::new(
                Arc::clone(other_key),
                true,
                TreeNodeRecursion::Jump,
            )),
            None => {
                all_keys = false;
                Ok(Transformed::new(expr, false, TreeNodeRecursion::Stop))
            }
        }
    })?;
    Ok(all_keys.then_some(transformed.data))
}

/// Determines which sides of a join are "preserved" for filter pushdown.
///
/// A preserved side means filters on that side's columns can be safely pushed
/// below the join. This mostly mirrors the logical optimizer's `lr_is_preserved`;
/// semi joins additionally allow join-key filters on the non-output side.
fn lr_is_preserved(join_type: JoinType) -> (bool, bool) {
    match join_type {
        JoinType::Inner => (true, true),
        JoinType::Left => (true, false),
        JoinType::Right => (false, true),
        JoinType::Full => (false, false),
        // A semi join emits only matched rows, so pruning either input by a
        // filter its output satisfies is exact. The non-output side has no
        // output columns, so the column routing sends it nothing but
        // column-free filters; key filters reach it through the transfer in
        // `HashJoinExec::gather_filters_for_pushdown`.
        JoinType::LeftSemi | JoinType::RightSemi => (true, true),
        JoinType::LeftAnti | JoinType::LeftMark => (true, false),
        JoinType::RightAnti | JoinType::RightMark => (false, true),
    }
}

/// Accumulator for collecting min/max bounds from build-side data during hash join.
///
/// This struct encapsulates the logic for progressively computing column bounds
/// (minimum and maximum values) for a specific join key expression as batches
/// are processed during the build phase of a hash join.
///
/// The bounds are used for dynamic filter pushdown optimization, where filters
/// based on the actual data ranges can be pushed down to the probe side to
/// eliminate unnecessary data early.
struct CollectLeftAccumulator {
    /// The physical expression to evaluate for each batch
    expr: Arc<dyn PhysicalExpr>,
    /// Accumulator for tracking the minimum value across all batches
    min: MinAccumulator,
    /// Accumulator for tracking the maximum value across all batches
    max: MaxAccumulator,
}

impl CollectLeftAccumulator {
    /// Creates a new accumulator for tracking bounds of a join key expression.
    ///
    /// # Arguments
    /// * `expr` - The physical expression to track bounds for
    /// * `schema` - The schema of the input data
    ///
    /// # Returns
    /// A new `CollectLeftAccumulator` instance configured for the expression's data type
    fn try_new(expr: Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> Result<Self> {
        /// Recursively unwraps dictionary types to get the underlying value type.
        fn dictionary_value_type(data_type: &DataType) -> DataType {
            match data_type {
                DataType::Dictionary(_, value_type) => {
                    dictionary_value_type(value_type.as_ref())
                }
                _ => data_type.clone(),
            }
        }

        let data_type = expr
            .data_type(schema)
            // Min/Max can operate on dictionary data but expect to be initialized with the underlying value type
            .map(|dt| dictionary_value_type(&dt))?;
        Ok(Self {
            expr,
            min: MinAccumulator::try_new(&data_type)?,
            max: MaxAccumulator::try_new(&data_type)?,
        })
    }

    /// Updates the accumulators with values from a new batch.
    ///
    /// Evaluates the expression on the batch and updates both min and max
    /// accumulators with the resulting values.
    ///
    /// # Arguments
    /// * `batch` - The record batch to process
    ///
    /// # Returns
    /// Ok(()) if the update succeeds, or an error if expression evaluation fails
    fn update_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let array = self.expr.evaluate(batch)?.into_array(batch.num_rows())?;
        self.min.update_batch(std::slice::from_ref(&array))?;
        self.max.update_batch(std::slice::from_ref(&array))?;
        Ok(())
    }

    /// Finalizes the accumulation and returns the computed bounds.
    ///
    /// Consumes self to extract the final min and max values from the accumulators.
    ///
    /// # Returns
    /// The `ColumnBounds` containing the minimum and maximum values observed
    fn evaluate(mut self) -> Result<ColumnBounds> {
        Ok(ColumnBounds::new(
            self.min.evaluate()?,
            self.max.evaluate()?,
        ))
    }
}

/// The bounds of the keys `on_left` of `batches`, found on `threads` threads.
fn key_bounds(
    on_left: &[PhysicalExprRef],
    schema: &SchemaRef,
    batches: &[RecordBatch],
    threads: usize,
) -> Result<Vec<ColumnBounds>> {
    let bounds = |batches: &[RecordBatch]| -> Result<Vec<ColumnBounds>> {
        let mut accumulators = on_left
            .iter()
            .map(|expr| CollectLeftAccumulator::try_new(Arc::clone(expr), schema))
            .collect::<Result<Vec<_>>>()?;
        for batch in batches {
            for accumulator in &mut accumulators {
                accumulator.update_batch(batch)?;
            }
        }
        accumulators
            .into_iter()
            .map(CollectLeftAccumulator::evaluate)
            .collect()
    };
    if threads <= 1 {
        return bounds(batches);
    }
    let per_thread = batches.len().div_ceil(threads).max(1);
    let parts = std::thread::scope(|scope| {
        let threads: Vec<_> = batches
            .chunks(per_thread)
            .map(|batches| scope.spawn(move || bounds(batches)))
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().expect("finding build key bounds panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    // The bounds of each key are the least of the minimums of the parts and the greatest of
    // their maximums, which a part without values leaves out.
    (0..on_left.len())
        .map(|key| {
            let mins = ScalarValue::iter_to_array(
                parts.iter().map(|part| part[key].min.clone()),
            )?;
            let maxes = ScalarValue::iter_to_array(
                parts.iter().map(|part| part[key].max.clone()),
            )?;
            let mut min = MinAccumulator::try_new(mins.data_type())?;
            min.update_batch(&[mins])?;
            let mut max = MaxAccumulator::try_new(maxes.data_type())?;
            max.update_batch(&[maxes])?;
            Ok(ColumnBounds::new(min.evaluate()?, max.evaluate()?))
        })
        .collect()
}

#[derive(PartialEq, Eq)]
enum BuildMode {
    Ordinary,
    Prepared,
}

/// State for collecting the build-side data during hash join
struct BuildSideState {
    batches: Vec<RecordBatch>,
    num_rows: usize,
    metrics: BuildProbeJoinMetrics,
    reservation: MemoryReservation,
    bounds_accumulators: Option<Vec<CollectLeftAccumulator>>,
    /// How the build side spills once a reservation is refused, if it may.
    spill: Option<JoinSpill>,
    /// The build side split by group, once it spills.
    spilling: Option<SpillingBuild>,
    /// What the build side may take its bytes from besides the pool: the room a spilled parent's
    /// table left, if this join joins one of its groups.
    room: Option<Arc<Room>>,
    random_state: RandomState,
    on_left: Vec<PhysicalExprRef>,
    /// Counts the memory of `batches` for `reservation`. Batches can share
    /// underlying buffers (e.g. when the input emits zero-copy slices of one
    /// larger batch), so each buffer must be reserved only once.
    memory_counter: RecordBatchMemoryCounter,
}

impl BuildSideState {
    /// Create a new BuildSideState with optional accumulators for bounds computation
    fn try_new(
        metrics: BuildProbeJoinMetrics,
        reservation: MemoryReservation,
        on_left: Vec<Arc<dyn PhysicalExpr>>,
        schema: &SchemaRef,
        should_compute_dynamic_filters: bool,
    ) -> Result<Self> {
        Ok(Self {
            batches: Vec::new(),
            num_rows: 0,
            metrics,
            reservation,
            spill: None,
            spilling: None,
            room: None,
            random_state: RandomState::default(),
            on_left: on_left.clone(),
            memory_counter: RecordBatchMemoryCounter::new(),
            bounds_accumulators: should_compute_dynamic_filters
                .then(|| {
                    on_left
                        .into_iter()
                        .map(|expr| CollectLeftAccumulator::try_new(expr, schema))
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?,
        })
    }
}

/// Gives `bytes` of what `reservation` holds back: to the room of the join's spilled groups, if
/// it spilled any, or else to the room it was funded from, if any, or else to the pool.
fn release(
    reservation: &MemoryReservation,
    spilled: Option<&SpilledBuild>,
    funded_by: Option<&Room>,
    bytes: usize,
) {
    match spilled.map(|spilled| spilled.room.as_ref()).or(funded_by) {
        Some(room) => room.keep_part(reservation, bytes),
        None => reservation.shrink(bytes.min(reservation.size())),
    }
}

/// Grows `reservation` by `bytes`, first out of `headroom`, bytes it already holds for them,
/// then from the pool or `room`; leaves both as they were if it cannot.
fn grow_into(
    reservation: &mut MemoryReservation,
    headroom: &mut usize,
    room: Option<&Room>,
    partition: Option<&PartitionBuild>,
    bytes: usize,
) -> Result<()> {
    let held = bytes.min(*headroom);
    if bytes > held
        && let Err(e) = try_grow(reservation, bytes - held, partition)
        && !room.is_some_and(|room| room.fund(reservation, bytes - held))
    {
        return Err(e);
    }
    *headroom -= held;
    // What it reserved ahead for them is about to be allocated.
    reservation.backed(held);
    Ok(())
}

/// Returns whether the build side could be joined with an [`ArrayMap`]
/// (perfect hash join): a single join key of a supported integer type.
///
/// Only a candidate: the final decision also depends on the observed key
/// range and density, see [`array_map_key_range`].
fn is_perfect_hash_join_candidate(
    on_left: &[PhysicalExprRef],
    schema: &SchemaRef,
) -> Result<bool> {
    if on_left.len() != 1 {
        return Ok(false);
    }

    let expr = &on_left[0];
    let data_type = expr.data_type(schema)?;
    Ok(ArrayMap::is_supported_type(&data_type))
}

pub(super) fn new_join_hashmap(
    num_rows: usize,
    reservation: &mut MemoryReservation,
    metrics: &BuildProbeJoinMetrics,
) -> Result<Box<dyn JoinHashMapType>> {
    new_join_hashmap_funded(num_rows, reservation, metrics, &mut 0, None, None)
}

/// [`new_join_hashmap`], reserving out of `headroom` and `room` first, see [`grow_into`].
fn new_join_hashmap_funded(
    num_rows: usize,
    reservation: &mut MemoryReservation,
    metrics: &BuildProbeJoinMetrics,
    headroom: &mut usize,
    room: Option<&Room>,
    partition: Option<&PartitionBuild>,
) -> Result<Box<dyn JoinHashMapType>> {
    fund_join_hashmap(num_rows, reservation, metrics, headroom, room, partition)?;
    Ok(empty_join_hashmap(num_rows))
}

/// Reserves the hash map of `num_rows` build rows (see [`grow_into`]).
fn fund_join_hashmap(
    num_rows: usize,
    reservation: &mut MemoryReservation,
    metrics: &BuildProbeJoinMetrics,
    headroom: &mut usize,
    room: Option<&Room>,
    partition: Option<&PartitionBuild>,
) -> Result<()> {
    let hashtable_size = if num_rows > u32::MAX as usize {
        JoinHashMapU64::size_for(num_rows)
    } else {
        JoinHashMapU32::size_for(num_rows)
    };
    grow_into(reservation, headroom, room, partition, hashtable_size)?;
    metrics.build_mem_used.add(hashtable_size);
    Ok(())
}

/// The empty hash map of `num_rows` build rows: `u32` indices when they fit.
fn empty_join_hashmap(num_rows: usize) -> Box<dyn JoinHashMapType> {
    if num_rows > u32::MAX as usize {
        Box::new(JoinHashMapU64::with_capacity(num_rows))
    } else {
        Box::new(JoinHashMapU32::with_capacity(num_rows))
    }
}

/// Estimates the memory newly allocated for `array`'s share of a concatenated
/// array.
///
/// Concatenating view arrays copies only the views and keeps sharing the data
/// buffers of the inputs, which are already accounted for.
fn estimate_concat_allocation(array: &dyn Array) -> Result<usize> {
    match array.data_type() {
        DataType::Utf8View | DataType::BinaryView => {
            let nulls = array
                .nulls()
                .map(|_| bit_util::ceil(array.len(), 8))
                .unwrap_or_default();
            Ok(array.len() * size_of::<u128>() + nulls)
        }
        _ => Ok(array.to_data().get_slice_memory_size()?),
    }
}

/// Estimates the memory newly allocated to concatenate the build side `batches`
/// into a single batch: none for a single batch, which is not copied.
fn estimate_build_copy(batches: &[RecordBatch]) -> Result<usize> {
    if batches.len() <= 1 {
        return Ok(0);
    }
    let mut copy_size = 0;
    for batch in batches {
        for array in batch.columns() {
            copy_size += estimate_concat_allocation(array.as_ref())?;
        }
    }
    Ok(copy_size)
}

/// Concatenates the build side `batches` into a single batch, keeping
/// `reservation` ahead of the actual memory usage.
///
/// `inputs_reserved` is the memory `reservation` already holds for `batches`.
/// The copy is reserved before it is made, up to `inputs_reserved`, and once
/// `batches` are dropped the reservation is set to the memory retained by the
/// returned batch.
/// On success, `batches` contains that batch; errors retain all input rows.
#[cfg(test)]
fn concat_build_batches(
    schema: &SchemaRef,
    batches: &mut Vec<RecordBatch>,
    inputs_reserved: usize,
    reservation: &mut MemoryReservation,
    metrics: &BuildProbeJoinMetrics,
) -> Result<RecordBatch> {
    concat_build_batches_funded(
        schema,
        batches,
        inputs_reserved,
        reservation,
        metrics,
        &mut 0,
        None,
        None,
        None,
    )
}

/// Concatenates the build batches as `concat_build_batches` does, reserving the copy out
/// of `headroom` and `room` first (see [`grow_into`]) and giving what the inputs held to
/// `give_back`, if any, instead of the pool:
/// a join that spilled keeps what its batches held for the joins of its spilled groups.
#[expect(clippy::too_many_arguments)]
fn concat_build_batches_funded(
    schema: &SchemaRef,
    batches: &mut Vec<RecordBatch>,
    inputs_reserved: usize,
    reservation: &mut MemoryReservation,
    metrics: &BuildProbeJoinMetrics,
    headroom: &mut usize,
    room: Option<&Room>,
    partition: Option<&PartitionBuild>,
    give_back: Option<&Room>,
) -> Result<RecordBatch> {
    concat_build_batches_funded_with(
        batches,
        inputs_reserved,
        reservation,
        metrics,
        headroom,
        room,
        partition,
        give_back,
        |batches| concat_compacted(schema, batches.iter()),
    )
}

/// [`concat_build_batches_funded`], concatenating the batches with `concat`.
#[expect(clippy::too_many_arguments)]
fn concat_build_batches_funded_with(
    batches: &mut Vec<RecordBatch>,
    inputs_reserved: usize,
    reservation: &mut MemoryReservation,
    metrics: &BuildProbeJoinMetrics,
    headroom: &mut usize,
    room: Option<&Room>,
    partition: Option<&PartitionBuild>,
    give_back: Option<&Room>,
    concat: impl FnOnce(&[RecordBatch]) -> Result<RecordBatch>,
) -> Result<RecordBatch> {
    let copy_size = estimate_build_copy(batches)?;
    // The copy is reserved up to what the inputs hold, which a join that may spill reserved
    // ahead once more for their copy. The estimate counts some buffers that the inputs share
    // once per batch; the reservation counts them once, as the copy holds them. Reserving more
    // would ask the pool, with nothing to spill, for bytes the copy may not take; what it does
    // take beyond the inputs is reserved once it is made.
    let copy_size = copy_size.min(inputs_reserved);
    grow_into(reservation, headroom, room, partition, copy_size)?;
    metrics.build_mem_used.add(copy_size);

    // View columns whose buffers hold much more than their values are copied
    // compactly; what the copy retains is reconciled below.
    let batch = concat(batches)?;
    batches.clear();
    batches.push(batch.clone());

    // The inputs are gone: only hold on to what the concatenated batch retains,
    // which includes any buffers it still shares with the inputs.
    let held = inputs_reserved + copy_size;
    let retained = get_record_batch_memory_size(&batch);
    if retained > held {
        // The copy is made, so what it holds beyond its estimate, such as a null bitmap over
        // rows whose batches had none, is counted rather than refused: out of the headroom while
        // it lasts, and past it without asking the pool, which could only fail the build.
        let more = retained - held;
        let ahead = more.min(*headroom);
        *headroom -= ahead;
        reservation.backed(ahead);
        reservation.grow(more - ahead);
        metrics.build_mem_used.add(more);
    } else {
        match give_back {
            Some(room) => room.keep_part(reservation, held - retained),
            None => reservation.shrink(held - retained),
        }
        metrics.build_mem_used.sub(held - retained);
    }

    Ok(batch)
}
/// A build of at least this many rows that is the join's only one summarizes its keys on a
/// thread of its own, beside the building of the hash table; smaller ones in line, which costs
/// less than starting a thread, as do the builds of a partitioned join, which build at once on
/// the threads that run the query: a thread more for each would only take turns with them.
const SUMMARY_BESIDE_BUILD_ROWS: usize = 1 << 16;

/// Adds `batch` to a build side, spilling by group once its reservation is refused, if the join
/// may spill.
fn add_build_batch(
    mut state: BuildSideState,
    batch: RecordBatch,
    partition: Option<&PartitionBuild>,
) -> Result<BuildSideState> {
    // Update accumulators if computing bounds: over every build row, spilled or not.
    if let Some(ref mut accumulators) = state.bounds_accumulators {
        for accumulator in accumulators {
            accumulator.update_batch(&batch)?;
        }
    }
    state.metrics.build_input_batches.add(1);
    state.metrics.build_input_rows.add(batch.num_rows());
    if let Some(spilling) = &mut state.spilling {
        return spilling.add(&batch, &mut state.reservation).map(|()| state);
    }

    // Decide if we spill or not
    let batch_size = state.memory_counter.count_batch(&batch);
    // Reserve memory for incoming batch
    let refused = match try_grow(&state.reservation, batch_size, partition) {
        Err(_)
            if state
                .room
                .as_deref()
                .is_some_and(|room| room.fund(&state.reservation, batch_size)) =>
        {
            None
        }
        grown => grown.err(),
    };
    if let Some(refused) = refused {
        let Some(spill) = state.spill.take() else {
            return Err(refused);
        };
        let mut spilling = SpillingBuild::split(
            spill,
            state.on_left.clone(),
            state.random_state.clone(),
            std::mem::take(&mut state.batches),
            &mut state.reservation,
            state.room.clone(),
        )?;
        spilling.add(&batch, &mut state.reservation)?;
        state.spilling = Some(spilling);
        return Ok(state);
    }
    // Update metrics
    state.metrics.build_mem_used.add(batch_size);
    // Update row count
    state.num_rows += batch.num_rows();
    // Push batch to output
    state.batches.push(batch);
    Ok(state)
}

/// Spills the largest groups of a build side that waits for input until it holds `bytes` fewer,
/// splitting it by group first if it has not yet: what the pool's reclaims do with it.
fn give_back(mut state: BuildSideState, bytes: usize) -> Result<BuildSideState> {
    let target = state.reservation.size().saturating_sub(bytes);
    if state.spilling.is_none() {
        let Some(spill) = state.spill.take() else {
            return Ok(state);
        };
        state.spilling = Some(SpillingBuild::split(
            spill,
            state.on_left.clone(),
            state.random_state.clone(),
            std::mem::take(&mut state.batches),
            &mut state.reservation,
            state.room.clone(),
        )?);
        state.num_rows = 0;
    }
    if let Some(spilling) = &mut state.spilling {
        while state.reservation.size() > target
            && spilling.spill_largest(&mut state.reservation)?
        {}
    }
    Ok(state)
}

/// The consumer of a join's build side `name`, which the pool may take back from while it waits
/// for input, through `parking`, if it may spill.
fn build_consumer(
    name: String,
    can_spill: bool,
    parking: Option<&Arc<Parking<BuildSideState>>>,
) -> MemoryConsumer {
    match parking {
        Some(parking) => MemoryConsumer::new(name)
            .with_reclaimer(Arc::clone(parking) as Arc<dyn MemoryReclaimer>),
        None => MemoryConsumer::new(name).with_can_spill(can_spill),
    }
}

/// A parking for a build side that may spill, if there is a runtime to spill it on.
fn build_parking() -> Option<Arc<Parking<BuildSideState>>> {
    Parking::start(
        |state: &BuildSideState| match &state.spilling {
            Some(build) => build.kept_bytes().min(state.reservation.size()),
            None if !state.batches.is_empty() => state.reservation.size(),
            None => 0,
        },
        give_back,
    )
}

/// The threads that build the hash table of a build side of `rows` rows for
/// `probe_threads` probe streams, if more than one, with what they hold besides
/// the table reserved; `None` for a build on one thread.
fn parallel_build_threads(
    rows: usize,
    probe_threads: usize,
    reservation: &MemoryReservation,
) -> Option<usize> {
    let threads = parallel_build::build_threads(rows, probe_threads);
    (threads > 1
        && u32::try_from(rows).is_ok()
        && reservation
            .try_grow(parallel_build::transient_size(rows))
            .is_ok())
    .then_some(threads)
}

/// The fewest bytes of a build side that a thread copying it takes, so that
/// a thread does enough to be worth starting: about a millisecond of copying.
const COPY_BYTES_PER_THREAD: usize = 4 << 20;

/// The threads that concatenate a build side of `bytes` bytes for `probe_threads`
/// probe streams that wait for it: one for a narrow one.
fn copy_threads(bytes: usize, probe_threads: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    probe_threads
        .min(cores)
        .min(bytes / COPY_BYTES_PER_THREAD)
        .max(1)
}

/// Collects all batches from the left (build) side stream and creates a hash map for joining.
///
/// This function is responsible for:
/// 1. Consuming the entire left stream and collecting all batches into memory
/// 2. Building a hash map from the join key columns for efficient probe operations
/// 3. Computing bounds for dynamic filter pushdown (if enabled)
/// 4. Preparing visited indices bitmap for certain join types
///
/// # Parameters
/// * `random_state` - Random state for consistent hashing across partitions
/// * `left_stream` - Stream of record batches from the build side
/// * `on_left` - Physical expressions for the left side join keys
/// * `metrics` - Metrics collector for tracking memory usage and row counts
/// * `reservation` - Memory reservation tracker for the hash table and data
/// * `with_visited_indices_bitmap` - Whether to track visited indices (for outer joins)
/// * `probe_threads_count` - Number of threads that will probe this hash table
/// * `should_compute_dynamic_filters` - Whether to compute min/max bounds for dynamic filtering
/// * `null_aware` - The null-aware join mode, including whether per-build-row
///   bitmaps and correlation-scope maps are required
///
/// # Memory Accounting
/// Build batches are added to `reservation` as they arrive. They are then copied
/// into a single batch, see `concat_build_batches_funded`: the copy is reserved
/// before it is made, and the reservation is trimmed to what the single batch
/// retains once the input batches are dropped. Join key arrays that do not
/// share the buffers of that batch are reserved as well.
///
/// # Dynamic Filter Coordination
/// When `should_compute_dynamic_filters` is true, this function computes the min/max bounds
/// for each join key column but does NOT update the dynamic filter. Instead, the
/// bounds are stored in the returned `JoinLeftData` and later coordinated by
/// `SharedBuildAccumulator` to ensure all partitions contribute their bounds
/// before updating the filter exactly once.
///
/// # Returns
/// `JoinLeftData` containing the hash map, consolidated batch, join key values,
/// visited indices bitmap, and computed bounds (if requested).
#[expect(clippy::too_many_arguments)]
async fn collect_left_input(
    random_state: RandomState,
    mut left_stream: SendableRecordBatchStream,
    on_left: Vec<PhysicalExprRef>,
    metrics: BuildProbeJoinMetrics,
    reservation: MemoryReservation,
    with_visited_indices_bitmap: bool,
    probe_threads_count: usize,
    should_compute_dynamic_filters: bool,
    config: Arc<ConfigOptions>,
    null_equality: NullEquality,
    not_in: Option<NotIn>,
    array_map_created_count: Count,
    mode: BuildMode,
    build_partitions: usize,
    summary_shape: Option<SummaryShape>,
    reuse: Option<BuildReuse>,
    spill: Option<JoinSpill>,
    room: Option<Arc<Room>>,
    parking: Option<Arc<Parking<BuildSideState>>>,
) -> Result<JoinLeftData> {
    let started = Instant::now();
    let schema = left_stream.schema();
    let prepared = mode == BuildMode::Prepared;

    let is_phj_candidate = is_perfect_hash_join_candidate(&on_left, &schema)?;

    // A build side that other executions share has the bounds of its keys,
    // for those that push them down: it is not shared if they have none.
    let compute_bounds = should_compute_dynamic_filters || is_phj_candidate;
    let reuse = reuse.filter(|reuse| {
        let shared = compute_bounds
            || on_left.iter().all(|expr| {
                CollectLeftAccumulator::try_new(Arc::clone(expr), &schema).is_ok()
            });
        if !shared && let Some(partition) = reuse.partition() {
            partition.abandon();
        }
        shared
    });
    let partition = reuse.as_ref().and_then(BuildReuse::partition);
    let with_bounds =
        compute_bounds || reuse.as_ref().is_some_and(BuildReuse::needs_bounds);
    // A build side that several probe streams share may be built on several threads, which find
    // the bounds of its keys once its input ended, rather than the one thread that collects it,
    // batch by batch. One that may spill finds them as its batches come, before it spills some.
    let later_bounds = with_bounds && probe_threads_count > 1 && spill.is_none();
    let mut state = BuildSideState::try_new(
        metrics,
        reservation,
        on_left.clone(),
        &schema,
        with_bounds && !later_bounds,
    )?;
    state.spill = spill;
    state.room = room;
    state.random_state = random_state.clone();

    // While the input is pending, the build side is the pool's to take: see [`Parking`].
    let _clear = parking.clone().map(ClearOnDrop);
    let mut max_batch_rows = 0;
    loop {
        let next = match &parking {
            Some(parking) => {
                let mut held = Some(state);
                let next = futures::future::poll_fn(|cx| {
                    if held.is_none() {
                        match parking.resume(cx) {
                            Poll::Ready(Ok(state)) => held = Some(state),
                            Poll::Ready(Err(e)) => return Poll::Ready(Some(Err(e))),
                            Poll::Pending => return Poll::Pending,
                        }
                    }
                    let next = left_stream.poll_next_unpin(cx);
                    if next.is_pending()
                        && let Some(state) = held.take()
                    {
                        parking.park(state);
                    }
                    next
                })
                .await;
                let batch = next.transpose()?;
                state = held.ok_or_else(|| {
                    internal_datafusion_err!("a build side was not back from parking")
                })?;
                batch
            }
            None => left_stream.next().await.transpose()?,
        };
        let Some(batch) = next else {
            break;
        };
        max_batch_rows = max_batch_rows.max(batch.num_rows());
        state = add_build_batch(state, batch, partition)?;
    }
    drop(left_stream);

    // A join that may spill makes room for the copy of its rows, their table and their bitmap
    // now, spilling the largest groups if they do not fit.
    let needed = |bytes: usize, rows: usize| {
        let table = if rows > u32::MAX as usize {
            JoinHashMapU64::size_for(rows)
        } else {
            JoinHashMapU32::size_for(rows)
        };
        bytes + table + bit_util::ceil(rows, 8)
    };
    // What the join reserved ahead for its table, which it builds in.
    let mut headroom = 0;
    if let Some(spill) = state.spill.take() {
        let bytes = needed(state.reservation.size(), state.num_rows);
        if grow_or_fund(&state.reservation, state.room.as_deref(), bytes, true) {
            headroom = bytes;
        } else {
            state.spilling = Some(SpillingBuild::split(
                spill,
                state.on_left.clone(),
                state.random_state.clone(),
                std::mem::take(&mut state.batches),
                &mut state.reservation,
                state.room.clone(),
            )?);
        }
    }
    let funded = headroom > 0 || state.spilling.is_some();
    let spilled = match state.spilling.take() {
        Some(mut spilling) => {
            headroom = spilling.make_room(&mut state.reservation, needed)?;
            let (batches, spilled) = spilling.finish(&state.reservation)?;
            state.num_rows = batches.iter().map(RecordBatch::num_rows).sum();
            state.batches = batches;
            // What the kept groups' table may take, which their joins take once it is gone.
            let room = state.reservation.size();
            Some(spilled.with_streams(probe_threads_count, room, needed))
        }
        None => None,
    };
    if prepared && state.batches.is_empty() {
        // Even empty UTF-8 output retains an offset buffer. A build that spilled
        // all its groups holds those few bytes regardless, as its empty table.
        let empty = RecordBatch::new_empty(Arc::clone(&schema));
        let bytes = state.memory_counter.count_batch(&empty);
        if funded {
            state.reservation.grow(bytes);
        } else {
            state.reservation.try_grow(bytes)?;
        }
        state.batches.push(empty);
    }
    let mut input_bytes = state.memory_counter.memory_usage();

    // Bind the reservation first so error paths release allocations before their charge.
    let BuildSideState {
        reservation,
        mut batches,
        num_rows,
        metrics,
        bounds_accumulators,
        room,
        ..
    } = state;

    if funded {
        // What the batches hold, not the room reserved ahead for their copy and table. The
        // reservation counts buffers that batches share once; it may not hold more than the
        // batches, counted apart, do, as when the groups a spilling join kept are none.
        let held = reservation.size().saturating_sub(headroom);
        input_bytes = held.min(batches.iter().map(get_record_batch_memory_size).sum());
        release(&reservation, None, room.as_deref(), held - input_bytes);
    }

    // Admit concatenation copies while the original batches are retained.
    // Arrow keeps a single batch as an inexpensive slice. A prepared build that
    // may spill reserved room for its copy and table ahead, as an ordinary one
    // does, and is funded as one.
    let copy_bytes = match (prepared && !funded, batches.len() > 1) {
        (true, true) => {
            let copy_bytes = prepared::prepared_copy_bytes(&batches)?;
            reservation.try_grow(copy_bytes)?;
            Some(copy_bytes)
        }
        (true, false) => Some(0),
        (false, _) => None,
    };

    // Compute bounds
    let bounds = match bounds_accumulators {
        Some(accumulators) if num_rows > 0 => {
            let bounds = accumulators
                .into_iter()
                .map(CollectLeftAccumulator::evaluate)
                .collect::<Result<Vec<_>>>()?;
            Some(PartitionBounds::new(bounds))
        }
        None if later_bounds && num_rows > 0 => {
            let threads = parallel_build::build_threads(num_rows, probe_threads_count);
            Some(PartitionBounds::new(key_bounds(
                &on_left, &schema, &batches, threads,
            )?))
        }
        _ => None,
    };

    build_in_memory(
        &random_state,
        &schema,
        &mut batches,
        num_rows,
        max_batch_rows,
        input_bytes,
        copy_bytes,
        &on_left,
        &metrics,
        reservation,
        bounds,
        with_visited_indices_bitmap,
        probe_threads_count,
        should_compute_dynamic_filters,
        &config,
        null_equality,
        not_in,
        &array_map_created_count,
        prepared,
        build_partitions,
        summary_shape,
        BuildFunding {
            headroom,
            room,
            spilled,
        },
        reuse,
        started,
    )
}

/// What a build side that may spill builds its table with besides the pool: the bytes it
/// reserved ahead, the room of a spilled parent's table it may take bytes from, and the groups it
/// spilled.
#[derive(Default)]
struct BuildFunding {
    headroom: usize,
    room: Option<Arc<Room>>,
    spilled: Option<SpilledBuild>,
}

/// Builds the hash table (or perfect-hash [`ArrayMap`]) and the bitmaps over
/// the collected build `batches`, the second half of [`collect_left_input`].
///
/// `reservation` already covers `batches`; the structures built here grow it
/// further. On error the reservation is dropped, releasing everything, while
/// `batches` keeps every build row (possibly concatenated into one batch) for
/// callers that need to recover from a failed build.
#[expect(clippy::too_many_arguments)]
fn build_in_memory(
    random_state: &RandomState,
    schema: &SchemaRef,
    batches: &mut Vec<RecordBatch>,
    num_rows: usize,
    max_batch_rows: usize,
    input_bytes: usize,
    copy_bytes: Option<usize>,
    on_left: &[PhysicalExprRef],
    metrics: &BuildProbeJoinMetrics,
    mut reservation: MemoryReservation,
    mut bounds: Option<PartitionBounds>,
    with_visited_indices_bitmap: bool,
    probe_threads_count: usize,
    should_compute_dynamic_filters: bool,
    config: &ConfigOptions,
    null_equality: NullEquality,
    not_in: Option<NotIn>,
    array_map_created_count: &Count,
    prepared: bool,
    build_partitions: usize,
    summary_shape: Option<SummaryShape>,
    funding: BuildFunding,
    reuse: Option<BuildReuse>,
    started: Instant,
) -> Result<JoinLeftData> {
    let is_phj_candidate = is_perfect_hash_join_candidate(on_left, schema)?;
    let BuildFunding {
        mut headroom,
        room,
        spilled,
    } = funding;
    let give_back = spilled
        .as_ref()
        .map(|spilled| Arc::clone(&spilled.room))
        .or_else(|| room.clone());
    // What the join does with the table for the artifacts of its session: keeps it, alone or
    // with those of the other partitions of the join, or compares it with the one they hold.
    let partition = reuse.as_ref().and_then(BuildReuse::partition);

    // The bitmap is reserved before the map, so that an array map, which may take more than the
    // hash map the room was reserved for, cannot leave it without room.
    let bitmap_size = if with_visited_indices_bitmap {
        bit_util::ceil(num_rows, 8)
    } else {
        0
    };
    grow_into(
        &mut reservation,
        &mut headroom,
        room.as_deref(),
        partition,
        bitmap_size,
    )?;

    // The summary of each key's values, which the filter's statistics pruning tests: from the
    // range of the keys, one pass that places them in a bitmap, a sort of few keys, or buckets of
    // the range; never a sort of many. A large build summarizes on a thread of its own while this
    // one builds the hash table from the same rows. A table shared with other executions has
    // them, for those that push them down, as it has the bounds of its keys.
    let summarize_keys = should_compute_dynamic_filters
        || (reuse.as_ref().is_some_and(BuildReuse::needs_bounds) && room.is_none());
    let summary_shape =
        summary_shape.filter(|_| summarize_keys && spilled.is_none() && num_rows > 0);
    let summary_inputs = match summary_shape {
        Some(_) => on_left
            .iter()
            .map(|key| {
                batches
                    .iter()
                    .map(|batch| key.evaluate(batch)?.into_array(batch.num_rows()))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?,
        None => vec![],
    };
    let summarize = |shape: &SummaryShape| -> Result<Option<KeySummaries>> {
        let summaries = summary_inputs
            .iter()
            .enumerate()
            .map(|(key, arrays)| shape.summarize(key, arrays))
            .collect::<Result<Vec<_>>>()?;
        Ok(summaries.iter().any(Option::is_some).then_some(summaries))
    };
    // A prepared build is built before the joins that probe it, whose streams are not known
    // yet: on as many threads as a query has partitions.
    let probe_threads = if prepared {
        config.execution.target_partitions
    } else {
        probe_threads_count
    };
    let (built, summaries) = std::thread::scope(|scope| {
        let beside = summary_shape
            .as_ref()
            .filter(|_| num_rows >= SUMMARY_BESIDE_BUILD_ROWS && build_partitions == 1)
            .and_then(|shape| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || summarize(shape))
                    .ok()
            });
        let built = (|| -> Result<_> {
            // The headroom holds the copy of the rows besides their table. The copy is reserved
            // once the map is built, but its share is set aside first: an array map, which may
            // take more than the hash map the headroom holds, takes the rest from the pool, not
            // from the copy, whose share no spill could make up for.
            let copy_share = match copy_bytes {
                Some(_) => 0,
                None => estimate_build_copy(batches)?.min(headroom),
            };
            let mut map_headroom = headroom - copy_share;
            let key_range = array_map_key_range(
                bounds.as_ref(),
                schema,
                batches,
                on_left,
                &mut reservation,
                &mut map_headroom,
                config.execution.perfect_hash_join_small_build_threshold,
                config.execution.perfect_hash_join_min_key_density,
                null_equality,
                build_partitions,
            );
            headroom = map_headroom + copy_share;
            Ok(if let Some((min_val, max_val)) = key_range? {
                // A large build side fills its array map on several threads, as a hash map is
                // built (see `parallel_build`), while others concatenate its rows. Filling a
                // map takes less per row than building a hash table, so it takes more rows
                // to be worth threads.
                let threads = (num_rows >= PARALLEL_FILL_MIN_ROWS)
                    .then(|| {
                        parallel_build_threads(
                            num_rows,
                            probe_threads.min(num_rows / PARALLEL_FILL_ROWS_PER_THREAD),
                            &reservation,
                        )
                    })
                    .flatten();
                let (batch, array_map) = match threads {
                    Some(threads) => {
                        let keys = batches
                            .iter()
                            .map(|batch| {
                                evaluate_expressions_to_arrays(&on_left[..1], batch)
                                    .map(|mut keys| keys.remove(0))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let mut map = None;
                        let mut build = |batches: &[RecordBatch]| {
                            let ordered: Vec<&RecordBatch> = batches.iter().collect();
                            std::thread::scope(|scope| {
                                let concat = scope.spawn(|| {
                                    concat_build_batches_in_parallel(
                                        schema, &ordered, threads,
                                    )
                                });
                                map = Some(ArrayMap::try_new_parallel(
                                    &keys, min_val, max_val, threads,
                                ));
                                concat
                                    .join()
                                    .expect("concatenating the build side panicked")
                            })
                        };
                        let batch = if copy_bytes.is_some() {
                            build(batches.as_slice())
                        } else {
                            concat_build_batches_funded_with(
                                batches,
                                input_bytes,
                                &mut reservation,
                                metrics,
                                &mut headroom,
                                room.as_deref(),
                                partition,
                                give_back.as_deref(),
                                build,
                            )
                        };
                        reservation.shrink(parallel_build::transient_size(num_rows));
                        let batch = batch?;
                        let map = map.expect("the array map is built with its batch")?;
                        (batch, map)
                    }
                    None => {
                        let batch = if copy_bytes.is_some() {
                            concat_batches(schema, batches.iter())?
                        } else {
                            concat_build_batches_funded(
                                schema,
                                batches,
                                input_bytes,
                                &mut reservation,
                                metrics,
                                &mut headroom,
                                room.as_deref(),
                                partition,
                                give_back.as_deref(),
                            )?
                        };
                        let keys = evaluate_expressions_to_arrays(on_left, &batch)?;
                        let array_map = ArrayMap::try_new(&keys[0], min_val, max_val)?;
                        (batch, array_map)
                    }
                };
                let left_values = evaluate_expressions_to_arrays(on_left, &batch)?;

                array_map_created_count.add(1);
                metrics.build_mem_used.add(array_map.size());

                (Map::ArrayMap(array_map), batch, left_values)
            } else {
                // Estimation of memory size, required for hashtable, prior to allocation.
                // Final result can be verified using `RawTable.allocation_info()`
                // Use `u32` indices for the JoinHashMap when num_rows ≤ u32::MAX, otherwise use the
                // `u64` indice variant
                // Arc is used instead of Box to allow sharing with SharedBuildAccumulator for hash map pushdown
                fund_join_hashmap(
                    num_rows,
                    &mut reservation,
                    metrics,
                    &mut headroom,
                    room.as_deref(),
                    partition,
                )?;
                let threads =
                    parallel_build_threads(num_rows, probe_threads, &reservation);
                let (hashmap, batch): (Box<dyn JoinHashMapType>, RecordBatch) =
                    match threads {
                        Some(threads) => {
                            // The map numbers the rows as the copy that it indexes
                            // concatenates them, which threads of its own make
                            // meanwhile.
                            let mut map = None;
                            let mut build = |batches: &[RecordBatch]| {
                                let ordered: Vec<&RecordBatch> = batches.iter().collect();
                                std::thread::scope(|scope| {
                                    let concat = scope.spawn(|| {
                                        concat_build_batches_in_parallel(
                                            schema, &ordered, threads,
                                        )
                                    });
                                    map = Some(parallel_build::build_map(
                                        on_left,
                                        batches,
                                        random_state,
                                        null_equality,
                                        threads,
                                    ));
                                    concat
                                        .join()
                                        .expect("concatenating the build side panicked")
                                })
                            };
                            // A prepared build reserved its copy before.
                            let batch = if copy_bytes.is_some() {
                                build(batches.as_slice())
                            } else {
                                concat_build_batches_funded_with(
                                    batches,
                                    input_bytes,
                                    &mut reservation,
                                    metrics,
                                    &mut headroom,
                                    room.as_deref(),
                                    partition,
                                    give_back.as_deref(),
                                    build,
                                )
                            };
                            reservation.shrink(parallel_build::transient_size(num_rows));
                            // The copy may have been refused before the map was built.
                            let batch = batch?;
                            let map = map.expect("the build map is built with its batch");
                            (Box::new(map?), batch)
                        }
                        None => {
                            let mut hashmap = empty_join_hashmap(num_rows);

                            let scratch_reservation = reservation.new_empty();
                            if copy_bytes.is_some() {
                                scratch_reservation.try_grow(
                                    prepared::prepared_scratch_bytes(
                                        max_batch_rows,
                                        on_left.len(),
                                        null_equality,
                                    )?,
                                )?;
                            }
                            // The maximum is known: avoid geometric growth and its excess capacity.
                            let mut hashes_buffer = Vec::with_capacity(max_batch_rows);
                            let mut hash = |batches: &[RecordBatch]| -> Result<()> {
                                let mut offset = num_rows;
                                // Update the hashmap starting from the last batch, so rows with
                                // smaller indices end up on top of the chains. Each batch is
                                // indexed at its position in the forward concatenation.
                                for batch in batches.iter().rev() {
                                    offset -= batch.num_rows();
                                    hashes_buffer.clear();
                                    hashes_buffer.resize(batch.num_rows(), 0);
                                    update_hash(
                                        on_left,
                                        batch,
                                        &mut *hashmap,
                                        offset,
                                        random_state,
                                        &mut hashes_buffer,
                                        0,
                                        true,
                                        null_equality,
                                    )?;
                                }
                                Ok(())
                            };

                            // A wide build side of too few rows to hash on several threads is
                            // still copied on several, while this one hashes it.
                            let copy_threads = copy_threads(input_bytes, probe_threads);
                            let batch = if copy_threads > 1 {
                                let mut hashed = None;
                                let mut build = |batches: &[RecordBatch]| {
                                    let ordered: Vec<&RecordBatch> =
                                        batches.iter().collect();
                                    std::thread::scope(|scope| {
                                        let concat = scope.spawn(|| {
                                            concat_build_batches_in_parallel(
                                                schema,
                                                &ordered,
                                                copy_threads,
                                            )
                                        });
                                        hashed = Some(hash(batches));
                                        concat.join().expect(
                                            "concatenating the build side panicked",
                                        )
                                    })
                                };
                                let batch = if copy_bytes.is_some() {
                                    build(batches.as_slice())
                                } else {
                                    concat_build_batches_funded_with(
                                        batches,
                                        input_bytes,
                                        &mut reservation,
                                        metrics,
                                        &mut headroom,
                                        room.as_deref(),
                                        partition,
                                        give_back.as_deref(),
                                        build,
                                    )
                                };
                                // The copy may have been refused before the map was built.
                                let batch = batch?;
                                hashed.expect("the build map is built with its batch")?;
                                batch
                            } else {
                                hash(batches.as_slice())?;
                                // Merge all batches into a single batch, so we can directly
                                // index into the arrays
                                if copy_bytes.is_some() {
                                    concat_batches(schema, batches.iter())?
                                } else {
                                    concat_build_batches_funded(
                                        schema,
                                        batches,
                                        input_bytes,
                                        &mut reservation,
                                        metrics,
                                        &mut headroom,
                                        room.as_deref(),
                                        partition,
                                        give_back.as_deref(),
                                    )?
                                }
                            };
                            (hashmap, batch)
                        }
                    };

                let left_values = evaluate_expressions_to_arrays(on_left, &batch)?;

                (Map::HashMap(hashmap), batch, left_values)
            })
        })();
        let summaries = match (beside, summary_shape.as_ref()) {
            (Some(beside), _) => beside.join().unwrap_or_else(|_| {
                datafusion_common::internal_err!("summarizing the build keys panicked")
            }),
            (None, Some(shape)) => summarize(shape),
            (None, None) => Ok(None),
        };
        (built, summaries)
    });
    let (join_hash_map, batch, left_values) = built?;
    let summaries = summaries?;

    // Rewrite float `-0.0` to `+0.0` once here, so the per probe batch key
    // comparison does not rescan the build side. Arrays without `-0.0`, and
    // non-float keys, are shared rather than copied.
    let normalized_values: Vec<ArrayRef> =
        left_values.iter().map(normalize_floats).collect();

    // Join keys that are plain columns share the buffers of `batch`, any other
    // expression evaluates to new arrays that are kept for the whole join.
    // The same goes for normalized keys: only a rewritten copy adds memory.
    let mut key_counter = RecordBatchMemoryCounter::new();
    key_counter.count_batch(&batch);
    let keys_size = left_values
        .iter()
        .chain(&normalized_values)
        .map(|values| key_counter.count_array(values.as_ref()))
        .sum::<usize>();
    grow_into(
        &mut reservation,
        &mut headroom,
        room.as_deref(),
        partition,
        keys_size,
    )?;
    metrics.build_mem_used.add(keys_size);

    // Reserved above.
    let visited = if with_visited_indices_bitmap {
        metrics.build_mem_used.add(bitmap_size);
        Visited::new(num_rows)
    } else {
        Visited::new(0)
    };

    let not_in = not_in
        .map(|not_in| {
            NotInBuild::try_new(
                not_in,
                on_left,
                &batch,
                &left_values,
                &normalized_values,
                random_state,
                &mut reservation,
                metrics,
            )
        })
        .transpose()?;

    let map_size = match &join_hash_map {
        Map::ArrayMap(m) => m.size(),
        Map::HashMap(_) if num_rows > u32::MAX as usize => {
            JoinHashMapU64::size_for(num_rows)
        }
        Map::HashMap(_) => JoinHashMapU32::size_for(num_rows),
    };
    let map = Arc::new(join_hash_map);

    // For an ordinary build, nothing reads the strategy unless this join's own
    // dynamic filter accumulator exists. A prepared build is shared with joins
    // decided later, and so is one kept for later queries: they must always be
    // ready to serve one.
    let shared = prepared || reuse.as_ref().is_some_and(BuildReuse::needs_bounds);
    let membership = if num_rows == 0 || (!shared && !should_compute_dynamic_filters) {
        PushdownStrategy::Empty
    } else {
        // If the build side has few enough distinct keys, we can use IN list pushdown,
        // listing each key once. If it's too big we fall back to pushing down a reference
        // to the hash table. See `PushdownStrategy` for more details.
        //
        // A prepared build lists its keys once too, for every join that probes it:
        // the copy is charged to the build's own reservation, as the table is.
        let distinct = map.num_of_distinct_key() < num_rows;
        let listed = if left_values.is_empty()
            || left_values[0].is_empty()
            || config.optimizer.hash_join_inlist_pushdown_max_size == 0
            || map.num_of_distinct_key()
                > config
                    .optimizer
                    .hash_join_inlist_pushdown_max_distinct_values
        {
            None
        } else if distinct {
            // Keys that share a hash cannot be told apart by the map: every row's key
            // is listed then, as many times as it occurs.
            match distinct_key_values(&map, &left_values)? {
                Some(values) => Some((values, true)),
                None => Some((left_values.clone(), false)),
            }
        } else {
            Some((left_values.clone(), false))
        };
        let in_list_values = match listed {
            Some((values, copied)) => {
                let listed = values.iter().map(|arr| list_bytes(arr)).sum::<usize>();
                let size = values
                    .iter()
                    .map(|arr| arr.get_array_memory_size())
                    .sum::<usize>();
                // The distinct keys are copies, held for the join's lifetime: charge
                // them, or else use the hash table.
                let charged = listed
                    <= config.optimizer.hash_join_inlist_pushdown_max_size
                    && (!copied || reservation.try_grow(size).is_ok());
                if charged && copied {
                    metrics.build_mem_used.add(size);
                }
                match charged {
                    true => build_struct_inlist_values(&values)?,
                    false => None,
                }
            }
            None => None,
        };

        if let Some(in_list_values) = in_list_values {
            PushdownStrategy::InList(in_list_values)
        } else {
            // Past the InList threshold use a bucket bitmap for container pruning.
            let pruning_bitmap = match (left_values.as_slice(), bounds.as_ref()) {
                ([keys], Some(bounds)) if !keys.is_empty() => bounds
                    .get_column_bounds(0)
                    .and_then(|b| {
                        KeyRangeBitmap::try_new(
                            keys,
                            &b.min,
                            &b.max,
                            map.num_of_distinct_key(),
                        )
                    })
                    .map(Arc::new),
                _ => None,
            };
            // Held for the join's lifetime, so charge it like the maps; it is
            // optional, so skip it rather than fail when the pool is full.
            let pruning_bitmap = pruning_bitmap.filter(|bitmap| {
                let ok = reservation.try_grow(bitmap.size()).is_ok();
                if ok {
                    metrics.build_mem_used.add(bitmap.size());
                }
                ok
            });
            PushdownStrategy::Map(BuildLookup::new(Arc::clone(&map)), pruning_bitmap)
        }
    };

    if is_phj_candidate
        && !should_compute_dynamic_filters
        && !reuse.as_ref().is_some_and(BuildReuse::needs_bounds)
    {
        bounds = None;
    }

    if let Some(copy_bytes) = copy_bytes {
        batches.clear();
        // Prepared keys are direct columns. An IN list of every row's key shares
        // these batch buffers, including through multi-key StructArray children;
        // one of distinct keys is a copy, charged above.
        let retained = RecordBatchMemoryCounter::new().count_batch(&batch);
        prepared::reconcile_prepared_copy_reservation(
            &reservation,
            input_bytes,
            copy_bytes,
            retained,
        )?;
    }

    // What the table did not take of what was reserved ahead goes back.
    reservation.backed(headroom);
    release(&reservation, spilled.as_ref(), room.as_deref(), headroom);
    if let Some(partition_bounds) = bounds.take() {
        bounds = Some(partition_bounds.with_summaries(summaries));
    }

    // Only a complete build can satisfy a later query. Spilled groups run separately.
    let reuse = if spilled.is_some() || room.is_some() {
        if let Some(partition) = reuse.as_ref().and_then(BuildReuse::partition) {
            partition.abandon();
        }
        None
    } else {
        reuse
    };
    let build = JoinBuild {
        payload_schema: None,
        cache_parent: None,
        decode_memory: None,
        map,
        map_size,
        batch,
        values: normalized_values,
        bounds,
        summary_shape: summary_shape.clone(),
        membership,
        elapsed: started.elapsed(),
    };
    let (build, held) = match &reuse {
        Some(reuse) => reuse.finish(build, &reservation, on_left)?,
        None => (Arc::new(build), false),
    };
    let partition = reuse.and_then(BuildReuse::into_partition);
    if let Some(partition) = &partition {
        // A complete build may already be held from another execution of this
        // partition. Dropping this execution must not abandon the pending group.
        partition.execution.built.store(true, Ordering::Relaxed);
    }
    let final_rows = FinalRows::for_build(
        build.batch.num_rows(),
        probe_threads_count,
        with_visited_indices_bitmap,
        not_in.is_some(),
    );
    let data = JoinLeftData {
        bounds: build.bounds_for(
            should_compute_dynamic_filters,
            summary_shape.as_ref(),
            on_left,
        )?,
        build: Arc::new(JoinBuildData {
            build,
            spilled,
            funded_by: room,
            // A table that is held to be kept with those of the other partitions of the join
            // is held with the memory reserved for it.
            held_as: partition.filter(|_| held),
            taken_as: None,
            reservation,
        }),
        not_in,
        visited,
        probe_completion: ProbeCompletion::new(probe_threads_count),
        final_rows,
        spilled: None,
    };

    Ok(data)
}

/// Where each column of a plan went when it was narrowed, if it was kept.
type ColumnPositions = Vec<Option<usize>>;

/// `input` narrowed to the columns in `reads`, and where each of its columns went, or `input`
/// and `None` if it keeps all of them. An input of which the join reads no column keeps them all,
/// since a join's inputs need columns.
fn narrow_join_input(
    input: &Arc<dyn ExecutionPlan>,
    reads: &[bool],
) -> Result<(Arc<dyn ExecutionPlan>, Option<ColumnPositions>)> {
    if reads.iter().all(|&read| read) || !reads.iter().any(|&read| read) {
        return Ok((Arc::clone(input), None));
    }
    let schema = input.schema();
    let mut positions = vec![None; reads.len()];
    let mut exprs = Vec::new();
    for (index, field) in schema.fields().iter().enumerate() {
        if reads.get(index).copied().unwrap_or(true) {
            positions[index] = Some(exprs.len());
            exprs.push(ProjectionExpr {
                expr: Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>,
                alias: field.name().clone(),
            });
        }
    }
    let narrowed = ProjectionExec::try_new(exprs, Arc::clone(input))?;
    Ok((Arc::new(narrowed), Some(positions)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joins::hash_join::not_in::{NotInOutput, NotInScope};

    fn assert_phj_used(metrics: &MetricsSet, use_phj: bool) {
        if use_phj {
            assert!(
                metrics
                    .sum_by_name(ARRAY_MAP_CREATED_COUNT_METRIC_NAME)
                    .expect("should have array_map_created_count metrics")
                    .as_usize()
                    >= 1
            );
        } else {
            assert_eq!(
                metrics
                    .sum_by_name(ARRAY_MAP_CREATED_COUNT_METRIC_NAME)
                    .map(|v| v.as_usize())
                    .unwrap_or(0),
                0
            )
        }
    }

    #[track_caller]
    fn assert_ratio_metric(
        metrics: &MetricsSet,
        metric_name: &str,
        expected_part: usize,
        expected_total: usize,
    ) {
        let Some(MetricValue::Ratio { ratio_metrics, .. }) =
            metrics.sum_by_name(metric_name)
        else {
            panic!("should have {metric_name} metrics")
        };
        assert_eq!(
            (ratio_metrics.part(), ratio_metrics.total()),
            (expected_part, expected_total),
            "{metric_name} (part, total) mismatch",
        );
    }

    fn build_schema_and_on() -> Result<(SchemaRef, SchemaRef, JoinOn)> {
        let left_schema = Arc::new(Schema::new(vec![
            Field::new("a1", DataType::Int32, true),
            Field::new("b1", DataType::Int32, true),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("a2", DataType::Int32, true),
            Field::new("b1", DataType::Int32, true),
        ]));
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left_schema)?) as _,
            Arc::new(Column::new_with_schema("b1", &right_schema)?) as _,
        )];
        Ok((left_schema, right_schema, on))
    }

    use crate::coalesce_partitions::CoalescePartitionsExec;
    use crate::execution_plan::Boundedness;
    use crate::filter::FilterExecBuilder;
    use crate::joins::hash_join::stream::lookup_join_hashmap;
    use crate::statistics::StatisticsContext;
    use crate::test::{TestMemoryExec, assert_join_metrics};
    use crate::{ChildrenPropertiesMode, ReplaceChildrenOptions};
    use crate::{
        common, expressions::Column, repartition::RepartitionExec, test::build_table_i32,
        test::exec::MockExec,
    };

    use crate::joins::join_hash_map::ProbeOffset::AtRow;
    use arrow::array::{
        Array, ArrayRef, AsArray, BinaryViewArray, Date32Array, DictionaryArray,
        Float32Array, Float64Array, Int32Array, Int64Array, StringArray, StringViewArray,
        StructArray, UInt32Array, UInt64Array,
    };
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::{DataType, Field, Float32Type, Float64Type, Int32Type};
    use datafusion_common::hash_utils::create_hashes;
    use datafusion_common::stats::Precision;
    use datafusion_common::test_util::{batches_to_sort_string, batches_to_string};
    use datafusion_common::{
        ScalarValue, assert_batches_eq, assert_batches_sorted_eq, assert_contains,
        exec_err, internal_err,
    };
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, Literal};
    use datafusion_physical_expr::{
        EquivalenceProperties, PhysicalSortExpr, RangePartitioning, SplitPoint,
    };
    use datafusion_physical_expr_common::metrics::MetricValue;
    use futures::StreamExt;
    use insta::{allow_duplicates, assert_snapshot};
    use rstest::*;
    use rstest_reuse::*;

    #[test]
    fn hash_map_admits_row_indices_before_allocation() -> Result<()> {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let rows = 1024;
        let bytes = JoinHashMapU32::size_for(rows);
        for (limit, succeeds) in [(bytes - 1, false), (bytes, true)] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let mut reservation = MemoryConsumer::new("row indices").register(&pool);
            let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());
            let result = new_join_hashmap(rows, &mut reservation, &metrics);
            if succeeds {
                let map = result?;
                assert_eq!(reservation.size(), bytes);
                assert_eq!(metrics.build_mem_used.value(), bytes);
                drop(map);
            } else {
                assert!(matches!(
                    result,
                    Err(datafusion_common::DataFusionError::ResourcesExhausted(_))
                ));
                assert_eq!(reservation.size(), 0);
                assert_eq!(metrics.build_mem_used.value(), 0);
            }
            drop(reservation);
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
    }

    /// Runs a join whose 200 keys spread over 2M would size a pruning bitmap
    /// at the 128 KiB cap, and reports the bytes the build side reserved.
    ///
    /// Forces the IN-list threshold off: under `force_hash_collisions` every
    /// key hashes to the same bucket, so `num_of_distinct_key()` no longer
    /// reflects the real 200 distinct keys and would otherwise take the
    /// IN-list branch instead of the one under test.
    async fn build_mem_used(limit: usize, dynamic_filters: bool) -> Result<usize> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let batch = |keys: Vec<i64>| {
            let column = Arc::new(Int64Array::from(keys)) as ArrayRef;
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column])?;
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)
        };
        let on = vec![(
            Arc::new(Column::new_with_schema("k", &schema)?) as _,
            Arc::new(Column::new_with_schema("k", &schema)?) as _,
        )];
        let build = batch((0..200).map(|i| i * 10_000).collect())?;
        let probe = batch(vec![0, 500_000, 1_500_000])?;
        let join = if dynamic_filters {
            hash_join_with_dynamic_filter(build, probe, on, JoinType::Inner)?.0
        } else {
            join(
                build,
                probe,
                on,
                &JoinType::Inner,
                NullEquality::NullEqualsNothing,
            )?
        };

        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(limit, 1.0)
            .build_arc()?;
        let mut config = SessionConfig::new();
        config
            .options_mut()
            .optimizer
            .hash_join_inlist_pushdown_max_size = 0;
        let task_ctx = Arc::new(
            TaskContext::default()
                .with_runtime(runtime)
                .with_session_config(config),
        );
        let batches = common::collect(join.execute(0, task_ctx)?).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
        Ok(join
            .metrics()
            .unwrap()
            .sum_by_name("build_mem_used")
            .unwrap()
            .as_usize())
    }

    /// The bitmap is pruning-only: never built when no dynamic filter will read
    /// it, and dropped rather than fatal when the pool cannot fit it.
    #[tokio::test]
    async fn pruning_bitmap_is_optional() -> Result<()> {
        assert!(build_mem_used(1_000_000, false).await? < 100_000);
        assert!(build_mem_used(1_000_000, true).await? > 100_000);
        build_mem_used(100_000, true).await?;
        Ok(())
    }

    /// A build of `rows` rows cut from four times as many, keyed on column
    /// `a`, a string of the row modulo `distinct` too long for its view; `b`
    /// numbers the rows. Its filter looks keys up in its table if `in_map`,
    /// or in a list of them.
    fn cut_build(rows: usize, distinct: usize, in_map: bool) -> Result<JoinBuild> {
        let all = 0..4 * rows;
        let text = all
            .clone()
            .map(|row| format!("a long key of {:08}", row % distinct));
        let schema = Schema::new(vec![
            Field::new("a", DataType::Utf8View, false),
            Field::new("b", DataType::Int64, false),
        ]);
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringViewArray::from_iter_values(text)),
            Arc::new(Int64Array::from_iter_values(all.map(|row| row as i64))),
        ];
        let batch = RecordBatch::try_new(Arc::new(schema), columns)?.slice(0, rows);
        let on: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("a", 0))];
        let mut map = JoinHashMapU32::with_capacity(rows);
        let mut hashes = vec![0; rows];
        let random_state = RandomState::with_seed(0);
        let nulls = NullEquality::NullEqualsNothing;
        update_hash(
            &on,
            &batch,
            &mut map,
            0,
            &random_state,
            &mut hashes,
            0,
            true,
            nulls,
        )?;
        let values = evaluate_expressions_to_arrays(&on, &batch)?;
        let map = Arc::new(Map::HashMap(Box::new(map)));
        let membership = match in_map {
            true => PushdownStrategy::Map(BuildLookup::new(Arc::clone(&map)), None),
            false => PushdownStrategy::InList(Arc::clone(&values[0])),
        };
        Ok(JoinBuild {
            payload_schema: None,
            cache_parent: None,
            decode_memory: None,
            map,
            map_size: JoinHashMapU32::size_for(rows),
            batch,
            values,
            bounds: None,
            membership,
            summary_shape: None,
            elapsed: Duration::ZERO,
        })
    }

    #[test]
    fn packing_needs_recurrence_a_reachable_budget_and_avoided_work() -> Result<()> {
        let mut build = cut_build(512, 512, true)?.compacted(false)?;
        let bytes = build.size();
        let cache = Arc::new(JoinBuildHistory::default());
        let key = Fingerprint::from_bytes([3; 16]);
        let next = || policy::BuildHistory::start(Arc::clone(&cache), key, 1);
        for _ in 0..2 {
            let history = next();
            assert!(!history.admitted());
            history.observe(0, bytes);
        }
        let history = next();
        assert!(history.admitted());
        let choice = history.choose(&build, bytes, bytes - 1);
        assert!(!choice.index && !choice.values); // zero build cost
        build.elapsed = Duration::from_secs(1);
        for limit in [0, 1, bytes] {
            let choice = history.choose(&build, bytes, limit);
            assert!(!choice.index && !choice.values, "limit={limit}");
        }
        let choice = history.choose(&build, bytes, bytes - 1);
        assert!(choice.values && !choice.index);
        Ok(())
    }

    #[test]
    fn packed_build_restores_schema_keys_and_accounts_for_live_memory() -> Result<()> {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        let mut build = cut_build(512, 512, true)?;
        let col: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (0..512).map(|v| i64::from(v) - 256),
        ));
        let schema = Arc::new(Schema::new_with_metadata(
            vec![Field::new("number", DataType::Int64, false)],
            std::iter::once(("version".to_owned(), "one".to_owned()))
                .collect::<HashMap<_, _>>(),
        ));
        build.batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&col)])?;
        build.values = vec![col];
        let (packed, allocated) = build.pack_payload()?.unwrap();
        assert_eq!(allocated, 1024);
        assert_eq!(packed.batch.column(0).data_type(), &DataType::Int16);
        let packed = Arc::new(packed);
        for limit in [4095, 4096] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let reservation = MemoryConsumer::new("decode").register(&pool);
            let restored = packed.try_restore(&reservation)?;
            if limit < 4096 {
                assert!(restored.is_none());
            } else {
                let restored = restored.unwrap();
                assert_eq!(restored.batch, build.batch);
                assert_eq!(restored.batch.schema(), schema);
                assert!(Arc::ptr_eq(restored.batch.column(0), &restored.values[0]));
                assert_eq!(pool.reserved(), 4096);
                assert_eq!(Arc::strong_count(&packed), 2);
            }
            assert_eq!(pool.reserved(), 0);
            assert_eq!(Arc::strong_count(&packed), 1);
        }
        let group = Arc::new(KeptTables {
            _source: None,
            tables: vec![Arc::clone(&packed), Arc::clone(&packed)],
            elapsed: Duration::ZERO,
        });
        for limit in [8191, 8192] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let restored = Arc::clone(&group).try_restore(&pool)?;
            if limit < 8192 {
                assert!(restored.is_none());
            } else {
                let restored = restored.unwrap();
                assert_eq!(restored.tables[1].batch, build.batch);
                assert_eq!(pool.reserved(), 8192);
                assert_eq!(Arc::strong_count(&group), 2);
            }
            assert_eq!(Arc::strong_count(&group), 1);
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
    }

    /// The hashes of the keys `a` of `build` of the rows `rows`, as a probe
    /// side of their strings.
    fn probe_of(rows: impl Iterator<Item = usize>) -> Result<(ArrayRef, Vec<u64>)> {
        let text = rows.map(|row| format!("a long key of {row:08}"));
        let keys: ArrayRef = Arc::new(StringViewArray::from_iter_values(text));
        let mut hashes = vec![0; keys.len()];
        create_hashes([&keys], &RandomState::with_seed(0), &mut hashes)?;
        Ok((keys, hashes))
    }

    /// The pairs of a build row and a probe row that `build` finds for
    /// `probe`, and the build rows of them.
    fn probed(
        build: &JoinBuild,
        probe: &(ArrayRef, Vec<u64>),
    ) -> Result<Vec<RecordBatch>> {
        let Map::HashMap(map) = build.map.as_ref() else {
            return internal_err!("a build of strings is hashed");
        };
        let (keys, hashes) = probe;
        let (mut probe_indices, mut build_indices) = (vec![], vec![]);
        let mut found = vec![];
        let mut offset = Some(AtRow { row: 0 });
        let mut key_comparator = None;
        while let Some(from) = offset {
            let (build_rows, probe_rows, next) = lookup_join_hashmap(
                map.as_ref(),
                &build.values,
                std::slice::from_ref(keys),
                NullEquality::NullEqualsNothing,
                hashes,
                None,
                8192,
                from,
                &mut false,
                &mut probe_indices,
                &mut build_indices,
                &mut key_comparator,
            )?;
            let mut columns = vec![Arc::new(probe_rows) as ArrayRef];
            for column in build.batch.columns() {
                columns.push(take(column.as_ref(), &build_rows, None)?);
            }
            found.push(RecordBatch::try_from_iter(
                columns
                    .into_iter()
                    .enumerate()
                    .map(|(i, c)| (format!("c{i}"), c)),
            )?);
            offset = next;
        }
        Ok(found)
    }

    #[test]
    fn a_compacted_build_answers_as_the_build_it_was() -> Result<()> {
        let (rows, distinct) = (4000, 10);
        for in_map in [true, false] {
            let built = cut_build(rows, distinct, in_map)?;
            let hashes = built.map.num_of_distinct_key();
            // What compacting it allocates: the views, the strings and the
            // numbers in buffers of their size, and the groups of a table of
            // distinct hashes.
            let copies = rows * (16 + 22 + 8) + JoinHashMapU32::size_for(hashes)
                - hashes * size_of::<u32>();
            assert_eq!(built.copies(false), copies);
            let compacted = cut_build(rows, distinct, in_map)?.compacted(false)?;
            assert_eq!(compacted.copies(false), 0);
            assert_eq!(compacted.batch, built.batch);
            assert_eq!(compacted.values, built.values);
            // A session that verifies finds them to be one table.
            assert_eq!(compacted.digest()?, built.digest()?);
            let probe = probe_of(0..2 * distinct)?;
            assert_eq!(probed(&compacted, &probe)?, probed(&built, &probe)?);

            // Its rows in buffers of their size, a view, a string of 22 bytes
            // and a number each, and a table of slots for its hashes and of a
            // chain of the rows.
            let rows_bytes = rows * (16 + 22 + 8);
            let table = JoinHashMapU32::size_for(hashes) + (rows - hashes) * 4;
            assert_eq!(compacted.map_size, table);
            assert_eq!(compacted.size(), rows_bytes + table);
            assert!(4 * compacted.size() < built.size(), "{}", built.size());
            // The filter of the build, of its table or of its keys.
            match &compacted.membership {
                PushdownStrategy::Map(map, _) => {
                    assert!(in_map && Arc::ptr_eq(&map.get().unwrap(), &compacted.map))
                }
                PushdownStrategy::InList(list) => {
                    assert!(!in_map && Arc::ptr_eq(list, &compacted.values[0]))
                }
                PushdownStrategy::Empty => panic!("a build of rows has a filter"),
            }
        }
        // Columns that hold what their rows need are not copied.
        let exact: ArrayRef = Arc::new(Int64Array::from_iter_values(0..1000));
        assert!(Arc::ptr_eq(&compact(&exact), &exact));
        Ok(())
    }

    /// A build whose IN list lists each key once, of views into the buffers
    /// of all the rows, compacts the list with its rows, and counts it in its
    /// size.
    #[test]
    fn a_compacted_build_compacts_its_list_of_distinct_keys() -> Result<()> {
        let (rows, distinct) = (4000, 10);
        let build = || -> Result<JoinBuild> {
            let mut build = cut_build(rows, distinct, false)?;
            // The first cycle contains every key once, even when table hashes collide.
            let indices = UInt32Array::from_iter_values(0..distinct as u32);
            let list = take(&build.values[0], &indices, None)?;
            build.membership = PushdownStrategy::InList(list);
            Ok(build)
        };
        let keys = |list: &ArrayRef| {
            let mut keys = list
                .as_string_view()
                .iter()
                .map(|key| key.map(str::to_string))
                .collect::<Vec<_>>();
            keys.sort();
            keys
        };
        let built = build()?;
        let PushdownStrategy::InList(list) = &built.membership else {
            panic!("a build of a list");
        };
        assert_eq!(list.len(), distinct);
        let hashes = built.map.num_of_distinct_key();
        let rows_copies = rows * (16 + 22 + 8) + JoinHashMapU32::size_for(hashes)
            - hashes * size_of::<u32>();
        assert_eq!(
            built.copies(false),
            rows_copies + compacted_size(list).unwrap()
        );

        let compacted = build()?.compacted(false)?;
        let PushdownStrategy::InList(compacted_list) = &compacted.membership else {
            panic!("a compacted build of a list keeps a list");
        };
        assert_eq!(keys(compacted_list), keys(list));
        assert_eq!(compacted.copies(false), 0);
        let mut no_list = build()?.compacted(false)?;
        no_list.membership = PushdownStrategy::Empty;
        let listed = compacted.size() - no_list.size();
        assert!(listed > 0 && listed < SPARE_BYTES, "{listed}");
        Ok(())
    }

    /// Prints the time that probing a build takes before and after it is
    /// compacted.
    #[test]
    #[ignore = "a benchmark: cargo test --profile release-nonlto -p datafusion-physical-plan --lib probing_a_compacted -- --ignored --nocapture"]
    fn probing_a_compacted_build_takes_the_time_it_took() -> Result<()> {
        // Keys of one row each, and of a hundred rows each.
        for (rows, distinct) in [(1_000_000, 1_000_000), (2_000_000, 20_000)] {
            let built = cut_build(rows, distinct, true)?;
            let compacted = cut_build(rows, distinct, true)?.compacted(false)?;
            // Half the probe rows match.
            let probes = (0..64)
                .map(|batch| {
                    let rows = (0..8192).map(|row| (batch * 8192 + row) * 7919);
                    probe_of(rows.map(|row| row % (2 * distinct)))
                })
                .collect::<Result<Vec<_>>>()?;
            let time = |build: &JoinBuild| -> Result<(Duration, usize)> {
                let started = Instant::now();
                let mut found = 0;
                for probe in &probes {
                    found += probed(build, probe)?
                        .iter()
                        .map(|b| b.num_rows())
                        .sum::<usize>();
                }
                Ok((started.elapsed(), found))
            };
            let (mut before, mut after) = (Duration::MAX, Duration::MAX);
            for _ in 0..7 {
                let (took, found) = time(&built)?;
                before = before.min(took);
                let (took, found_compacted) = time(&compacted)?;
                after = after.min(took);
                assert_eq!(found, found_compacted);
            }
            println!(
                "{rows} rows of {distinct} keys: {} bytes built, {} compacted; probed in {before:?} built, {after:?} compacted ({:.3})",
                built.size(),
                compacted.size(),
                after.as_secs_f64() / before.as_secs_f64()
            );
        }
        Ok(())
    }

    #[derive(Debug)]
    struct PartitionedTestExec {
        cache: Arc<PlanProperties>,
    }

    /// The array map only speeds a join up: a build side without room for one gets a hash map
    /// instead of an error.
    #[test]
    fn a_build_side_without_room_for_an_array_map_gets_a_hash_map() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from_iter_values(0..1000))],
        )?;
        let bounds = Some(PartitionBounds::new(vec![ColumnBounds::new(
            ScalarValue::Int32(Some(0)),
            ScalarValue::Int32(Some(999)),
        )]));
        let on: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("k", 0))];
        let array_map = |memory: usize| -> Result<bool> {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(memory));
            let mut reservation = MemoryConsumer::new("build").register(&pool);
            let mut headroom = 0;
            let map = array_map_key_range(
                bounds.as_ref(),
                &schema,
                std::slice::from_ref(&batch),
                &on,
                &mut reservation,
                &mut headroom,
                1 << 20,
                0.5,
                NullEquality::NullEqualsNothing,
                1,
            )?;
            Ok(map.is_some())
        };
        assert!(array_map(1 << 20)?);
        assert!(!array_map(0)?);
        Ok(())
    }

    impl PartitionedTestExec {
        fn try_new(schema: SchemaRef, partitioning: Partitioning) -> Result<Self> {
            Ok(Self {
                cache: Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(Arc::clone(&schema)),
                    partitioning,
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                )),
            })
        }
    }

    impl DisplayAs for PartitionedTestExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "PartitionedTestExec")
        }
    }

    impl ExecutionPlan for PartitionedTestExec {
        fn name(&self) -> &'static str {
            "PartitionedTestExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.cache
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn replace_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
            _: ReplaceChildrenOptions,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            self.replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
        }

        fn execute(
            &self,
            _partition: usize,
            _context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            unreachable!()
        }
    }

    fn div_ceil(a: usize, b: usize) -> usize {
        a.div_ceil(b)
    }

    #[template]
    #[rstest]
    fn hash_join_exec_configs(
        #[values(8192, 10, 5, 2, 1)] batch_size: usize,
        #[values(true, false)] use_perfect_hash_join_as_possible: bool,
    ) {
    }

    /// A collected join that builds one of 16 partitions of a hash-partitioned build side takes
    /// keys 16 times sparser for an array map, as a partitioned join does, and records into the
    /// metrics it is given.
    #[tokio::test]
    async fn a_collected_join_of_one_of_many_build_partitions_maps_sparser_keys()
    -> Result<()> {
        // A quarter of the keys of their range, below the density of 0.5 set here.
        let keys: Vec<i32> = (0..100).map(|k| k * 4).collect();
        let left = build_table(("a1", &keys), ("b1", &keys), ("c1", &keys));
        let right = build_table(("a2", &keys), ("b1", &keys), ("c2", &keys));
        let on: JoinOn = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];
        let mut session_config = SessionConfig::default();
        let execution = &mut session_config.options_mut().execution;
        execution.perfect_hash_join_small_build_threshold = 0;
        execution.perfect_hash_join_min_key_density = 0.5;
        let context =
            Arc::new(TaskContext::default().with_session_config(session_config));
        for (partitions, array_map) in [(1, false), (16, true)] {
            let metrics = ExecutionPlanMetricsSet::new();
            let join = HashJoinExecBuilder::new(
                Arc::clone(&left),
                Arc::clone(&right),
                on.clone(),
                JoinType::Inner,
            )
            .with_partition_mode(PartitionMode::CollectLeft)
            .with_build_partitions(partitions)
            .with_metrics(metrics.clone())
            .build_exec()?;
            let batches = common::collect(join.execute(0, Arc::clone(&context))?).await?;
            assert_eq!(
                batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                100
            );
            let recorded = metrics.clone_inner();
            assert_eq!(recorded.output_rows(), Some(100), "{partitions} partitions");
            assert_phj_used(&recorded, array_map);
        }
        Ok(())
    }

    fn prepare_task_ctx(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Arc<TaskContext> {
        let mut session_config = SessionConfig::default().with_batch_size(batch_size);

        // Either always take the perfect hash join path, or never take it.
        let (small_build_threshold, min_key_density) =
            if use_perfect_hash_join_as_possible {
                (819200, 0.0)
            } else {
                (0, f64::INFINITY)
            };
        let execution = &mut session_config.options_mut().execution;
        execution.perfect_hash_join_small_build_threshold = small_build_threshold;
        execution.perfect_hash_join_min_key_density = min_key_density;
        Arc::new(TaskContext::default().with_session_config(session_config))
    }

    fn build_table(
        a: (&str, &Vec<i32>),
        b: (&str, &Vec<i32>),
        c: (&str, &Vec<i32>),
    ) -> Arc<dyn ExecutionPlan> {
        let batch = build_table_i32(a, b, c);
        let schema = batch.schema();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// Build a table with two columns supporting nullable values
    fn build_table_two_cols(
        a: (&str, &Vec<Option<i32>>),
        b: (&str, &Vec<Option<i32>>),
    ) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(a.0, DataType::Int32, true),
            Field::new(b.0, DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(a.1.clone())),
                Arc::new(Int32Array::from(b.1.clone())),
            ],
        )
        .unwrap();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// Build a two-column table whose join key is a dictionary.
    ///
    /// `dict_values` are the dictionary entries; `keys` are all physically
    /// valid indices into that dictionary. When `dict_values` contains NULL,
    /// the resulting array can have `null_count() == 0` but
    /// `logical_null_count() > 0`.
    fn build_table_dict_key(
        key_name: &str,
        dict_values: Vec<Option<i32>>,
        keys: Vec<i32>,
        dummy_name: &str,
        dummy: Vec<Option<i32>>,
    ) -> Arc<dyn ExecutionPlan> {
        let dict_type =
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int32));
        let schema = Arc::new(Schema::new(vec![
            Field::new(key_name, dict_type, true),
            Field::new(dummy_name, DataType::Int32, true),
        ]));
        let values = Int32Array::from(dict_values);
        let key_array = Int32Array::from(keys);
        let dict: ArrayRef = Arc::new(DictionaryArray::new(key_array, Arc::new(values)));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![dict, Arc::new(Int32Array::from(dummy))],
        )
        .unwrap();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    fn join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        join_type: &JoinType,
        null_equality: NullEquality,
    ) -> Result<HashJoinExec> {
        HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            join_type,
            None,
            PartitionMode::CollectLeft,
            null_equality,
            false,
        )
    }

    fn join_with_filter(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        filter: JoinFilter,
        join_type: &JoinType,
        null_equality: NullEquality,
    ) -> Result<HashJoinExec> {
        HashJoinExec::try_new(
            left,
            right,
            on,
            Some(filter),
            join_type,
            None,
            PartitionMode::CollectLeft,
            null_equality,
            false,
        )
    }

    fn empty_build_with_probe_error_inputs()
    -> (Arc<dyn ExecutionPlan>, Arc<dyn ExecutionPlan>, JoinOn) {
        let left_batch =
            build_table_i32(("a1", &vec![]), ("b1", &vec![]), ("c1", &vec![]));
        let left_schema = left_batch.schema();
        let left: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[vec![left_batch]],
            Arc::clone(&left_schema),
            None,
        )
        .unwrap();

        let err = exec_err!("bad data error");
        let right_batch =
            build_table_i32(("a2", &vec![]), ("b1", &vec![]), ("c2", &vec![]));
        let right_schema = right_batch.schema();
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left_schema).unwrap()) as _,
            Arc::new(Column::new_with_schema("b1", &right_schema).unwrap()) as _,
        )];
        let right: Arc<dyn ExecutionPlan> = Arc::new(
            MockExec::new(vec![Ok(right_batch), err], right_schema)
                .with_use_task(false)
                // The planted error must only surface if the probe side is
                // polled, not when a parent node computes statistics during
                // planning.
                .with_unknown_statistics(),
        );

        (left, right, on)
    }

    async fn assert_empty_build_probe_behavior(
        join_types: &[JoinType],
        expect_probe_error: bool,
        with_filter: bool,
    ) {
        let (left, right, on) = empty_build_with_probe_error_inputs();
        let filter = prepare_join_filter();

        for join_type in join_types {
            let join = if with_filter {
                join_with_filter(
                    Arc::clone(&left),
                    Arc::clone(&right),
                    on.clone(),
                    filter.clone(),
                    join_type,
                    NullEquality::NullEqualsNothing,
                )
                .unwrap()
            } else {
                join(
                    Arc::clone(&left),
                    Arc::clone(&right),
                    on.clone(),
                    join_type,
                    NullEquality::NullEqualsNothing,
                )
                .unwrap()
            };

            let result = common::collect(
                join.execute(0, Arc::new(TaskContext::default())).unwrap(),
            )
            .await;

            if expect_probe_error {
                let result_string = result.unwrap_err().to_string();
                assert!(
                    result_string.contains("bad data error"),
                    "actual: {result_string}"
                );
            } else {
                let batches = result.unwrap();
                assert!(
                    batches.is_empty(),
                    "expected no output batches for {join_type}, got {batches:?}"
                );
            }
        }
    }

    fn hash_join_with_dynamic_filter(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        join_type: JoinType,
    ) -> Result<(HashJoinExec, Arc<DynamicFilterPhysicalExpr>)> {
        hash_join_with_dynamic_filter_and_mode(
            left,
            right,
            on,
            join_type,
            PartitionMode::CollectLeft,
        )
    }

    fn hash_join_with_dynamic_filter_and_mode(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        join_type: JoinType,
        mode: PartitionMode,
    ) -> Result<(HashJoinExec, Arc<DynamicFilterPhysicalExpr>)> {
        let dynamic_filter = HashJoinExec::create_dynamic_filter(&on);
        let consumer: Arc<dyn PhysicalExpr> = Arc::clone(&dynamic_filter) as _;
        let right = Arc::new(FilterExecBuilder::new(consumer, right).build()?);
        let mut join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &join_type,
            None,
            mode,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        join.dynamic_filter = Some(HashJoinExecDynamicFilter {
            filter: Arc::clone(&dynamic_filter),
            build_accumulator: OnceLock::new(),
        });

        Ok((join, dynamic_filter))
    }

    async fn join_collect(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        join_type: &JoinType,
        null_equality: NullEquality,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<String>, Vec<RecordBatch>, MetricsSet)> {
        let join = join(left, right, on, join_type, null_equality)?;
        let columns_header = columns(&join.schema());

        let stream = join.execute(0, context)?;
        let batches = common::collect(stream).await?;
        let metrics = join.metrics().unwrap();

        Ok((columns_header, batches, metrics))
    }

    async fn partitioned_join_collect(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        join_type: &JoinType,
        null_equality: NullEquality,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<String>, Vec<RecordBatch>, MetricsSet)> {
        join_collect_with_partition_mode(
            left,
            right,
            on,
            join_type,
            PartitionMode::Partitioned,
            null_equality,
            context,
        )
        .await
    }

    async fn join_collect_with_partition_mode(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        join_type: &JoinType,
        partition_mode: PartitionMode,
        null_equality: NullEquality,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<String>, Vec<RecordBatch>, MetricsSet)> {
        let partition_count = 4;

        let (left_expr, right_expr) = on
            .iter()
            .map(|(l, r)| (Arc::clone(l), Arc::clone(r)))
            .unzip();

        let left_repartitioned: Arc<dyn ExecutionPlan> = match partition_mode {
            PartitionMode::CollectLeft => Arc::new(CoalescePartitionsExec::new(left)),
            PartitionMode::Partitioned => Arc::new(RepartitionExec::try_new(
                left,
                Partitioning::Hash(left_expr, partition_count),
            )?),
            PartitionMode::Auto => {
                return internal_err!("Unexpected PartitionMode::Auto in join tests");
            }
        };

        let right_repartitioned: Arc<dyn ExecutionPlan> = match partition_mode {
            PartitionMode::CollectLeft => {
                let partition_column_name = right.schema().field(0).name().clone();
                let partition_expr = vec![Arc::new(Column::new_with_schema(
                    &partition_column_name,
                    &right.schema(),
                )?) as _];
                Arc::new(RepartitionExec::try_new(
                    right,
                    Partitioning::Hash(partition_expr, partition_count),
                )?) as _
            }
            PartitionMode::Partitioned => Arc::new(RepartitionExec::try_new(
                right,
                Partitioning::Hash(right_expr, partition_count),
            )?),
            PartitionMode::Auto => {
                return internal_err!("Unexpected PartitionMode::Auto in join tests");
            }
        };

        let join = HashJoinExec::try_new(
            left_repartitioned,
            right_repartitioned,
            on,
            None,
            join_type,
            None,
            partition_mode,
            null_equality,
            false,
        )?;

        let columns = columns(&join.schema());

        let mut batches = vec![];
        for i in 0..partition_count {
            let stream = join.execute(i, Arc::clone(&context))?;
            let more_batches = common::collect(stream).await?;
            batches.extend(
                more_batches
                    .into_iter()
                    .filter(|b| b.num_rows() > 0)
                    .collect::<Vec<_>>(),
            );
        }
        let metrics = join.metrics().unwrap();

        Ok((columns, batches, metrics))
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_inner_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 5]), // this has a repetition
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        allow_duplicates! {
            // Inner join output is expected to preserve both inputs order
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 5  | 9  | 20 | 5  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn partitioned_join_inner_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 5]), // this has a repetition
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = partitioned_join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 5  | 9  | 20 | 5  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    /// Two-column keys (Int32, Float64) take the general comparator path.
    /// Small batch sizes split each probe batch into several lookup chunks,
    /// so the key comparison must stay correct across chunk boundaries:
    /// `-0.0` still equals `0.0`. NULL keys are also present on both sides;
    /// under `NullEqualsNothing` those rows are skipped by the lookup before
    /// any key comparison, so they must not appear in the output.
    #[rstest]
    #[tokio::test]
    async fn join_inner_multi_key_float_zero_and_nulls_across_chunks(
        #[values(8192, 3, 2, 1)] batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let schema = |suffix: &str| {
            Arc::new(Schema::new(vec![
                Field::new(format!("k{suffix}"), DataType::Int32, true),
                Field::new(format!("f{suffix}"), DataType::Float64, true),
                Field::new(format!("v{suffix}"), DataType::Int32, true),
            ]))
        };
        let table = |suffix: &str,
                     k: Vec<Option<i32>>,
                     f: Vec<Option<f64>>,
                     v: Vec<i32>|
         -> Result<Arc<dyn ExecutionPlan>> {
            let schema = schema(suffix);
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(k)),
                    Arc::new(Float64Array::from(f)),
                    Arc::new(Int32Array::from(v)),
                ],
            )?;
            TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)
                .map(|exec| exec as _)
        };

        let left = table(
            "1",
            vec![Some(1), Some(1), Some(1), Some(2), Some(1)],
            vec![Some(-0.0), Some(0.0), None, Some(1.5), Some(-0.0)],
            vec![10, 11, 12, 13, 14],
        )?;
        let right = table(
            "2",
            vec![Some(1), Some(1), Some(2), Some(1)],
            vec![Some(0.0), None, Some(1.5), Some(-0.0)],
            vec![100, 101, 102, 103],
        )?;

        let on = vec![
            (
                Arc::new(Column::new_with_schema("k1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("k2", &right.schema())?) as _,
            ),
            (
                Arc::new(Column::new_with_schema("f1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("f2", &right.schema())?) as _,
            ),
        ];

        let (_, batches, _) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+------+----+----+------+-----+
            | k1 | f1   | v1 | k2 | f2   | v2  |
            +----+------+----+----+------+-----+
            | 1  | -0.0 | 10 | 1  | -0.0 | 103 |
            | 1  | -0.0 | 10 | 1  | 0.0  | 100 |
            | 1  | -0.0 | 14 | 1  | -0.0 | 103 |
            | 1  | -0.0 | 14 | 1  | 0.0  | 100 |
            | 1  | 0.0  | 11 | 1  | -0.0 | 103 |
            | 1  | 0.0  | 11 | 1  | 0.0  | 100 |
            | 2  | 1.5  | 13 | 2  | 1.5  | 102 |
            +----+------+----+----+------+-----+
            ");
        }

        Ok(())
    }

    /// Collects a single-column build side keyed on that column.
    async fn collect_float_build(
        keys: ArrayRef,
    ) -> Result<(JoinLeftData, BuildProbeJoinMetrics)> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "f",
            keys.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![keys])?;
        let exec = TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)?;
        let stream = exec.execute(0, Arc::new(TaskContext::default()))?;
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());
        let on_left: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("f", 0))];
        let left_data = collect_left_input(
            RandomState::with_seed(0),
            stream,
            on_left,
            metrics.clone(),
            MemoryConsumer::new("HashJoinInput").register(&pool),
            false,
            1,
            false,
            Arc::new(ConfigOptions::default()),
            NullEquality::NullEqualsNothing,
            None,
            Count::new(),
            BuildMode::Ordinary,
            1,
            None,
            None,
            None,
            None,
            None,
        )
        .await?;
        Ok((left_data, metrics))
    }

    /// A wide build side of too few rows to hash on several threads is copied on
    /// several while one thread hashes it, and joins as one copied on one.
    #[tokio::test]
    async fn wide_build_sides_copied_on_several_threads_join_alike() -> Result<()> {
        const COLUMNS: usize = 32;
        const ROWS: usize = 8192;
        const BATCHES: usize = 5;
        let fields: Vec<Field> = (0..COLUMNS)
            .map(|c| Field::new(format!("l{c}"), DataType::Int64, false))
            .collect();
        let left_schema = Arc::new(Schema::new(fields));
        let left_batches = (0..BATCHES)
            .map(|b| {
                let columns = (0..COLUMNS)
                    .map(|c| {
                        Arc::new(Int64Array::from_iter_values((0..ROWS).map(|r| {
                            let row = (b * ROWS + r) as i64;
                            if c == 0 {
                                row % 1000 * 1_000_003
                            } else {
                                row * c as i64
                            }
                        }))) as ArrayRef
                    })
                    .collect();
                RecordBatch::try_new(Arc::clone(&left_schema), columns)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let bytes: usize = left_batches.iter().map(get_record_batch_memory_size).sum();
        assert!(bytes >= 2 * COPY_BYTES_PER_THREAD && BATCHES * ROWS < 1 << 18);
        let left = TestMemoryExec::try_new_exec(
            &[left_batches],
            Arc::clone(&left_schema),
            None,
        )?;
        let right_schema =
            Arc::new(Schema::new(vec![Field::new("r", DataType::Int64, false)]));
        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![Arc::new(Int64Array::from_iter_values(
                (0..2000).map(|k| k * 1_000_003),
            ))],
        )?;
        let right =
            TestMemoryExec::try_new_exec(&[vec![right_batch]], right_schema, None)?;
        let on: JoinOn = vec![(
            Arc::new(Column::new_with_schema("l0", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("r", &right.schema())?) as _,
        )];
        let (_, batches, _) = join_collect_with_partition_mode(
            left,
            right,
            on,
            &JoinType::Inner,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            prepare_task_ctx(8192, false),
        )
        .await?;
        // Every left row matches one right row, of its key (sparse keys: a hash map).
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, BATCHES * ROWS);
        let mut sums = vec![0i64; COLUMNS];
        for batch in &batches {
            for (c, sum) in sums.iter_mut().enumerate() {
                *sum += batch
                    .column(c)
                    .as_primitive::<arrow::datatypes::Int64Type>()
                    .values()
                    .iter()
                    .sum::<i64>();
                if c == 0 {
                    let right = batch
                        .column(COLUMNS)
                        .as_primitive::<arrow::datatypes::Int64Type>();
                    let left = batch
                        .column(0)
                        .as_primitive::<arrow::datatypes::Int64Type>();
                    assert_eq!(left.values(), right.values());
                }
            }
        }
        let all = (BATCHES * ROWS) as i64;
        for (c, sum) in sums.iter().enumerate() {
            let expected: i64 = if c == 0 {
                (0..all).map(|row| row % 1000 * 1_000_003).sum()
            } else {
                (0..all).map(|row| row * c as i64).sum()
            };
            assert_eq!(*sum, expected, "column {c}");
        }
        Ok(())
    }

    #[test]
    fn narrow_build_sides_or_one_probe_stream_take_one_copy_thread() {
        assert_eq!(copy_threads(COPY_BYTES_PER_THREAD - 1, 16), 1);
        assert_eq!(copy_threads(64 * COPY_BYTES_PER_THREAD, 1), 1);
        assert!((1..=4).contains(&copy_threads(64 * COPY_BYTES_PER_THREAD, 4)));
    }

    /// The bounds of keys found on several threads are those found on one,
    /// whatever the batches of a thread hold: values, only nulls, or no rows.
    #[test]
    fn key_bounds_on_several_threads_are_those_on_one() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ]));
        let batch = |a: Vec<Option<i64>>, b: Vec<Option<&str>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(a)) as ArrayRef,
                    Arc::new(StringArray::from(b)),
                ],
            )
        };
        let on: Vec<PhysicalExprRef> = vec![
            Arc::new(Column::new_with_schema("a", &schema)?),
            Arc::new(Column::new_with_schema("b", &schema)?),
        ];
        let batches = vec![
            batch(
                vec![Some(5), None, Some(-3)],
                vec![Some("m"), Some("c"), None],
            )?,
            batch(vec![None, None], vec![None, None])?,
            batch(vec![Some(40)], vec![Some("z")])?,
            batch(vec![], vec![])?,
            batch(vec![Some(7), Some(-9)], vec![Some("a"), Some("q")])?,
        ];
        let serial = key_bounds(&on, &schema, &batches, 1)?;
        assert_eq!(
            serial,
            vec![
                ColumnBounds::new(
                    ScalarValue::Int64(Some(-9)),
                    ScalarValue::Int64(Some(40))
                ),
                ColumnBounds::new(
                    ScalarValue::Utf8(Some("a".into())),
                    ScalarValue::Utf8(Some("z".into()))
                ),
            ]
        );
        for threads in [2, 3, 5, 8] {
            assert_eq!(
                key_bounds(&on, &schema, &batches, threads)?,
                serial,
                "{threads} threads"
            );
        }
        let nulls = vec![
            batch(vec![None], vec![None])?,
            batch(vec![None], vec![None])?,
        ];
        assert_eq!(
            key_bounds(&on, &schema, &nulls, 2)?,
            key_bounds(&on, &schema, &nulls, 1)?
        );
        Ok(())
    }

    /// The stored build keys have `-0.0` rewritten to `+0.0`, while the build
    /// batch keeps the original value. The rewritten copy is charged to the
    /// build memory, and keys without `-0.0` are shared with the batch.
    #[tokio::test]
    async fn collect_left_input_stores_normalized_float_keys() -> Result<()> {
        let (with_neg_zero, neg_metrics) =
            collect_float_build(Arc::new(Float64Array::from(vec![-0.0, 1.0]))).await?;
        let stored = with_neg_zero.values()[0].as_primitive::<Float64Type>();
        assert_eq!(stored.value(0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(stored.value(1), 1.0);
        let original = with_neg_zero
            .batch()
            .column(0)
            .as_primitive::<Float64Type>();
        assert_eq!(original.value(0).to_bits(), (-0.0_f64).to_bits());

        let (without_neg_zero, pos_metrics) =
            collect_float_build(Arc::new(Float64Array::from(vec![0.0, 1.0]))).await?;
        assert!(Arc::ptr_eq(
            &without_neg_zero.values()[0],
            without_neg_zero.batch().column(0)
        ));

        // Both builds are the same shape, so they differ only by the copy.
        assert_eq!(
            neg_metrics.build_mem_used.value(),
            pos_metrics.build_mem_used.value() + stored.values().inner().capacity()
        );

        let (f32_build, _) =
            collect_float_build(Arc::new(Float32Array::from(vec![-0.0_f32, 1.0])))
                .await?;
        let stored = f32_build.values()[0].as_primitive::<Float32Type>();
        assert_eq!(stored.value(0).to_bits(), 0.0_f32.to_bits());
        let original = f32_build.batch().column(0).as_primitive::<Float32Type>();
        assert_eq!(original.value(0).to_bits(), (-0.0_f32).to_bits());
        Ok(())
    }

    /// A single Float64 key takes the general comparator path. Build and
    /// probe both hold `-0.0` and `0.0`, which must all match each other,
    /// while the output keeps each side's original sign.
    #[rstest]
    #[tokio::test]
    async fn join_inner_single_float_key_negative_zero(
        #[values(8192, 1)] batch_size: usize,
        #[values(NullEquality::NullEqualsNothing, NullEquality::NullEqualsNull)]
        null_equality: NullEquality,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let table = |suffix: &str,
                     f: Vec<Option<f64>>,
                     v: Vec<i32>|
         -> Result<Arc<dyn ExecutionPlan>> {
            let schema = Arc::new(Schema::new(vec![
                Field::new(format!("f{suffix}"), DataType::Float64, true),
                Field::new(format!("v{suffix}"), DataType::Int32, true),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Float64Array::from(f)),
                    Arc::new(Int32Array::from(v)),
                ],
            )?;
            TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)
                .map(|exec| exec as _)
        };

        let left = table(
            "1",
            vec![Some(-0.0), Some(0.0), Some(1.5), None],
            vec![10, 11, 12, 13],
        )?;
        let right = table(
            "2",
            vec![Some(0.0), Some(-0.0), Some(1.5), None],
            vec![20, 21, 22, 23],
        )?;
        let on = vec![(
            Arc::new(Column::new_with_schema("f1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("f2", &right.schema())?) as _,
        )];

        let (_, batches, _) =
            join_collect(left, right, on, &JoinType::Inner, null_equality, task_ctx)
                .await?;

        // The NULL keys only pair up when NULL equals NULL.
        allow_duplicates! {
            match null_equality {
                NullEquality::NullEqualsNothing => {
                    assert_snapshot!(batches_to_sort_string(&batches), @r"
                    +------+----+------+----+
                    | f1   | v1 | f2   | v2 |
                    +------+----+------+----+
                    | -0.0 | 10 | -0.0 | 21 |
                    | -0.0 | 10 | 0.0  | 20 |
                    | 0.0  | 11 | -0.0 | 21 |
                    | 0.0  | 11 | 0.0  | 20 |
                    | 1.5  | 12 | 1.5  | 22 |
                    +------+----+------+----+
                    ");
                }
                NullEquality::NullEqualsNull => {
                    assert_snapshot!(batches_to_sort_string(&batches), @r"
                    +------+----+------+----+
                    | f1   | v1 | f2   | v2 |
                    +------+----+------+----+
                    |      | 13 |      | 23 |
                    | -0.0 | 10 | -0.0 | 21 |
                    | -0.0 | 10 | 0.0  | 20 |
                    | 0.0  | 11 | -0.0 | 21 |
                    | 0.0  | 11 | 0.0  | 20 |
                    | 1.5  | 12 | 1.5  | 22 |
                    +------+----+------+----+
                    ");
                }
            }
        }

        Ok(())
    }

    /// Two probe batches carry different multi-column keys at the same row
    /// positions. Each batch has to be compared against its own key arrays;
    /// a comparator left over from the first batch would drop the second
    /// batch's match.
    #[rstest]
    #[tokio::test]
    async fn join_inner_multi_key_across_probe_batches(
        #[values(8192, 1)] batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);
        let left = build_table_two_cols(
            ("a1", &vec![Some(1), Some(1)]),
            ("b1", &vec![Some(10), Some(20)]),
        );

        let right_schema = Arc::new(Schema::new(vec![
            Field::new("a2", DataType::Int32, true),
            Field::new("b2", DataType::Int32, true),
        ]));
        let probe_batch = |b: i32| {
            RecordBatch::try_new(
                Arc::clone(&right_schema),
                vec![
                    Arc::new(Int32Array::from(vec![1])),
                    Arc::new(Int32Array::from(vec![b])),
                ],
            )
        };
        let right = TestMemoryExec::try_new_exec(
            &[vec![probe_batch(10)?, probe_batch(20)?]],
            Arc::clone(&right_schema),
            None,
        )?;

        let on = vec![
            (
                Arc::new(Column::new_with_schema("a1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("a2", &right.schema())?) as _,
            ),
            (
                Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
            ),
        ];

        let (_, batches, _) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+
            | a1 | b1 | a2 | b2 |
            +----+----+----+----+
            | 1  | 10 | 1  | 10 |
            | 1  | 20 | 1  | 20 |
            +----+----+----+----+
            ");
        }

        Ok(())
    }

    /// An integer key joined through the perfect hash (array map) path, with
    /// more candidate pairs than the batch size so each probe batch is
    /// emitted over several chunks.
    #[rstest]
    #[tokio::test]
    async fn join_inner_array_map_across_chunks(
        #[values(8192, 3, 2, 1)] batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, true);
        let left = build_table(
            ("a1", &vec![1, 2, 3, 4, 5, 6]),
            ("b1", &vec![1, 1, 1, 2, 2, 3]),
            ("c1", &vec![7, 8, 9, 10, 11, 12]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30, 40]),
            ("b1", &vec![1, 2, 3, 4]),
            ("c2", &vec![70, 80, 90, 100]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (_, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 1  | 7  | 10 | 1  | 70 |
            | 2  | 1  | 8  | 10 | 1  | 70 |
            | 3  | 1  | 9  | 10 | 1  | 70 |
            | 4  | 2  | 10 | 20 | 2  | 80 |
            | 5  | 2  | 11 | 20 | 2  | 80 |
            | 6  | 3  | 12 | 30 | 3  | 90 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 6);
        assert_phj_used(&metrics, true);

        Ok(())
    }

    #[tokio::test]
    async fn join_inner_one_no_shared_column_names() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 5]), // this has a repetition
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b2", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b2", "c2"]);

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b2 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 5  | 9  | 20 | 5  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);

        Ok(())
    }

    #[tokio::test]
    async fn join_inner_one_randomly_ordered() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left = build_table(
            ("a1", &vec![0, 3, 2, 1]),
            ("b1", &vec![4, 5, 5, 4]),
            ("c1", &vec![6, 9, 8, 7]),
        );
        let right = build_table(
            ("a2", &vec![20, 30, 10]),
            ("b2", &vec![5, 6, 4]),
            ("c2", &vec![80, 90, 70]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b2", "c2"]);

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b2 | c2 |
            +----+----+----+----+----+----+
            | 3  | 5  | 9  | 20 | 5  | 80 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 0  | 4  | 6  | 10 | 4  | 70 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 4);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_inner_two(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 2]),
            ("b2", &vec![1, 2, 2]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b2", &vec![1, 2, 2]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![
            (
                Arc::new(Column::new_with_schema("a1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("a1", &right.schema())?) as _,
            ),
            (
                Arc::new(Column::new_with_schema("b2", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
            ),
        ];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b2", "c1", "a1", "b2", "c2"]);

        let expected_batch_count = if cfg!(not(feature = "force_hash_collisions")) {
            // Expected number of hash table matches = 3
            // in case batch_size is 1 - additional empty batch for remaining 3-2 row
            let mut expected_batch_count = div_ceil(3, batch_size);
            if batch_size == 1 {
                expected_batch_count += 1;
            }
            expected_batch_count
        } else {
            // With hash collisions enabled, all records will match each other
            // and filtered later.
            div_ceil(9, batch_size)
        };

        // With batch coalescing, we may have fewer batches than expected
        assert!(
            batches.len() <= expected_batch_count,
            "expected at most {expected_batch_count} batches, got {}",
            batches.len()
        );

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b2 | c1 | a1 | b2 | c2 |
            +----+----+----+----+----+----+
            | 1  | 1  | 7  | 1  | 1  | 70 |
            | 2  | 2  | 8  | 2  | 2  | 80 |
            | 2  | 2  | 9  | 2  | 2  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);

        Ok(())
    }

    /// Test where the left has 2 parts, the right with 1 part => 1 part
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_inner_one_two_parts_left(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let batch1 = build_table_i32(
            ("a1", &vec![1, 2]),
            ("b2", &vec![1, 2]),
            ("c1", &vec![7, 8]),
        );
        let batch2 =
            build_table_i32(("a1", &vec![2]), ("b2", &vec![2]), ("c1", &vec![9]));
        let schema = batch1.schema();
        let left =
            TestMemoryExec::try_new_exec(&[vec![batch1], vec![batch2]], schema, None)
                .unwrap();
        let left = Arc::new(CoalescePartitionsExec::new(left));

        let right = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b2", &vec![1, 2, 2]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![
            (
                Arc::new(Column::new_with_schema("a1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("a1", &right.schema())?) as _,
            ),
            (
                Arc::new(Column::new_with_schema("b2", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
            ),
        ];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b2", "c1", "a1", "b2", "c2"]);

        let expected_batch_count = if cfg!(not(feature = "force_hash_collisions")) {
            // Expected number of hash table matches = 3
            // in case batch_size is 1 - additional empty batch for remaining 3-2 row
            let mut expected_batch_count = div_ceil(3, batch_size);
            if batch_size == 1 {
                expected_batch_count += 1;
            }
            expected_batch_count
        } else {
            // With hash collisions enabled, all records will match each other
            // and filtered later.
            div_ceil(9, batch_size)
        };

        // With batch coalescing, we may have fewer batches than expected
        assert!(
            batches.len() <= expected_batch_count,
            "expected at most {expected_batch_count} batches, got {}",
            batches.len()
        );

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b2 | c1 | a1 | b2 | c2 |
            +----+----+----+----+----+----+
            | 1  | 1  | 7  | 1  | 1  | 70 |
            | 2  | 2  | 8  | 2  | 2  | 80 |
            | 2  | 2  | 9  | 2  | 2  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_inner_one_two_parts_left_randomly_ordered(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let batch1 = build_table_i32(
            ("a1", &vec![0, 3]),
            ("b1", &vec![4, 5]),
            ("c1", &vec![6, 9]),
        );
        let batch2 = build_table_i32(
            ("a1", &vec![2, 1]),
            ("b1", &vec![5, 4]),
            ("c1", &vec![8, 7]),
        );
        let schema = batch1.schema();

        let left =
            TestMemoryExec::try_new_exec(&[vec![batch1], vec![batch2]], schema, None)
                .unwrap();
        let left = Arc::new(CoalescePartitionsExec::new(left));
        let right = build_table(
            ("a2", &vec![20, 30, 10]),
            ("b2", &vec![5, 6, 4]),
            ("c2", &vec![80, 90, 70]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b2", "c2"]);

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b2 | c2 |
            +----+----+----+----+----+----+
            | 3  | 5  | 9  | 20 | 5  | 80 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 0  | 4  | 6  | 10 | 4  | 70 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 4);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    /// Test where the left has 1 part, the right has 2 parts => 2 parts
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_inner_one_two_parts_right(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 5]), // this has a repetition
            ("c1", &vec![7, 8, 9]),
        );

        let batch1 = build_table_i32(
            ("a2", &vec![10, 20]),
            ("b1", &vec![4, 6]),
            ("c2", &vec![70, 80]),
        );
        let batch2 =
            build_table_i32(("a2", &vec![30]), ("b1", &vec![5]), ("c2", &vec![90]));
        let schema = batch1.schema();
        let right =
            TestMemoryExec::try_new_exec(&[vec![batch1], vec![batch2]], schema, None)
                .unwrap();

        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        // first part
        let stream = join.execute(0, Arc::clone(&task_ctx))?;
        let batches = common::collect(stream).await?;

        let expected_batch_count = if cfg!(not(feature = "force_hash_collisions")) {
            // Expected number of hash table matches for first right batch = 1
            // and additional empty batch for non-joined 20-6-80
            let mut expected_batch_count = div_ceil(1, batch_size);
            if batch_size == 1 {
                expected_batch_count += 1;
            }
            expected_batch_count
        } else {
            // With hash collisions enabled, all records will match each other
            // and filtered later.
            div_ceil(6, batch_size)
        };
        // With batch coalescing, we may have fewer batches than expected
        assert!(
            batches.len() <= expected_batch_count,
            "expected at most {expected_batch_count} batches, got {}",
            batches.len()
        );

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            +----+----+----+----+----+----+
            ");
        }

        // second part
        let stream = join.execute(1, Arc::clone(&task_ctx))?;
        let batches = common::collect(stream).await?;

        let expected_batch_count = if cfg!(not(feature = "force_hash_collisions")) {
            // Expected number of hash table matches for second right batch = 2
            div_ceil(2, batch_size)
        } else {
            // With hash collisions enabled, all records will match each other
            // and filtered later.
            div_ceil(3, batch_size)
        };
        // With batch coalescing, we may have fewer batches than expected
        assert!(
            batches.len() <= expected_batch_count,
            "expected at most {expected_batch_count} batches, got {}",
            batches.len()
        );

        // Inner join output is expected to preserve both inputs order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 2  | 5  | 8  | 30 | 5  | 90 |
            | 3  | 5  | 9  | 30 | 5  | 90 |
            +----+----+----+----+----+----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    fn build_table_two_batches(
        a: (&str, &Vec<i32>),
        b: (&str, &Vec<i32>),
        c: (&str, &Vec<i32>),
    ) -> Arc<dyn ExecutionPlan> {
        let batch = build_table_i32(a, b, c);
        let schema = batch.schema();
        TestMemoryExec::try_new_exec(&[vec![batch.clone(), batch]], schema, None).unwrap()
    }

    /// The hash map and array map paths must emit unmatched build rows of a
    /// `LeftAnti` join in the same order. Build order is not a plan-level
    /// guarantee (see #26235).
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_anti_keeps_build_order_across_batches(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let batch1 = build_table_i32(
            ("a1", &vec![1, 2]),
            ("b1", &vec![10, 20]),
            ("c1", &vec![7, 8]),
        );
        let batch2 = build_table_i32(
            ("a1", &vec![3, 4]),
            ("b1", &vec![3000, 4000]),
            ("c1", &vec![9, 10]),
        );
        let schema = batch1.schema();
        let left =
            TestMemoryExec::try_new_exec(&[vec![batch1, batch2]], schema, None).unwrap();
        let right = build_table(("a2", &vec![1]), ("b1", &vec![1]), ("c2", &vec![1]));
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::LeftAnti,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1"]);
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+------+----+
            | a1 | b1   | c1 |
            +----+------+----+
            | 1  | 10   | 7  |
            | 2  | 20   | 8  |
            | 3  | 3000 | 9  |
            | 4  | 4000 | 10 |
            +----+------+----+
            ");
        }
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[tokio::test]
    async fn empty_projection_over_a_projected_join() -> Result<()> {
        let (_, _, on) = build_schema_and_on()?;
        let build =
            build_table_two_cols(("a1", &vec![None; 2]), ("b1", &vec![Some(4); 2]));
        let probe =
            build_table_two_cols(("a2", &vec![None; 3]), ("b1", &vec![Some(4); 3]));
        let join = join(
            build,
            probe,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?
        .with_projection(Some(vec![3, 1]))?;
        let project = ProjectionExec::try_new(
            Vec::<ProjectionExpr>::new(),
            Arc::new(join.builder().build()?),
        )?;
        let pushed = join.try_swapping_with_projection(&project)?.unwrap();
        assert!(pushed.is::<HashJoinExec>());
        assert_eq!(pushed.schema(), project.schema());
        let batches =
            common::collect(pushed.execute(0, prepare_task_ctx(8, true))?).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 6);
        Ok(())
    }

    #[tokio::test]
    async fn count_repeated_probe_keys_across_chunks() -> Result<()> {
        // The first lookup ends exactly on a chain boundary at 64, in
        // the middle at 63, and can span several keys at 129. The suffix
        // has repeating misses, nulls and two different matching keys.
        let mut keys = vec![Some(-1); 64];
        keys.extend([None, Some(2), Some(2), Some(2)]);
        let probe_keys = vec![
            Some(-1),
            Some(-1),
            Some(-1),
            None,
            Some(3),
            Some(2),
            Some(3),
            Some(-1),
            Some(2),
            None,
            Some(-1),
        ];
        for array in [false, true] {
            for size in [7, 32, 63, 64, 128, 129, 512] {
                for fetch in [None, Some(159)] {
                    let (_, _, on) = build_schema_and_on()?;
                    let left = build_table_two_cols(
                        ("a1", &vec![None; keys.len()]),
                        ("b1", &keys),
                    );
                    let right = build_table_two_cols(
                        ("a2", &vec![None; probe_keys.len()]),
                        ("b1", &probe_keys),
                    );
                    let join = join(
                        left,
                        right,
                        on,
                        &JoinType::Inner,
                        NullEquality::NullEqualsNothing,
                    )?
                    .builder()
                    .with_fetch(fetch)
                    .with_projection(Some(vec![]))
                    .build()?;
                    let batches =
                        common::collect(join.execute(0, prepare_task_ctx(size, array))?)
                            .await?;
                    assert!(
                        batches
                            .iter()
                            .all(|b| b.num_columns() == 0 && b.num_rows() <= size)
                    );
                    assert_eq!(
                        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
                        fetch.unwrap_or(326)
                    );
                    if fetch.is_none() {
                        let metrics = join.metrics().unwrap();
                        assert_phj_used(&metrics, array);
                        assert_ratio_metric(&metrics, "probe_hit_rate", 7, 11);
                        assert_ratio_metric(&metrics, "avg_fanout", 326, 7);
                    }
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn empty_projection_with_a_residual_keeps_evaluating_each_pair() -> Result<()> {
        let left = build_table(
            ("a1", &vec![0; 64]),
            ("b1", &vec![1; 64]),
            ("c1", &vec![1; 64]),
        );
        let right = build_table(
            ("a2", &vec![0; 6]),
            ("b1", &vec![1; 6]),
            ("c2", &vec![0, 1, 0, 2, 0, 1]),
        );
        let (_, _, on) = build_schema_and_on()?;
        let join = join_with_filter(
            left,
            right,
            on,
            prepare_join_filter(),
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?
        .with_projection(Some(vec![]))?;
        let batches =
            common::collect(join.execute(0, prepare_task_ctx(32, true))?).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 192);
        Ok(())
    }

    #[tokio::test]
    async fn repeated_probes_mark_every_matching_build_row_once() -> Result<()> {
        let ids: Vec<_> = (0..128).collect();
        let keys: Vec<_> = ids.iter().map(|i| i / 64).collect();
        for array in [false, true] {
            for kind in [
                JoinType::LeftSemi,
                JoinType::LeftAnti,
                JoinType::LeftMark,
                JoinType::Left,
            ] {
                let (_, _, on) = build_schema_and_on()?;
                let left = build_table(("a1", &ids), ("b1", &keys), ("c1", &ids));
                let right =
                    build_table(("a2", &ids), ("b1", &vec![0; 128]), ("c2", &ids));
                let join = join(left, right, on, &kind, NullEquality::NullEqualsNothing)?;
                let join = if kind == JoinType::Left {
                    join.with_projection(Some(vec![]))?
                } else {
                    join
                };
                let batches =
                    common::collect(join.execute(0, prepare_task_ctx(32, array))?)
                        .await?;
                if kind == JoinType::Left {
                    assert_eq!(
                        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
                        64 * 128 + 64
                    );
                } else {
                    assert_eq!(
                        build_rows_with_match_flag(&batches),
                        expected_final_build_rows(kind, 128, &ids[..64])
                    );
                }
                let metrics = join.metrics().unwrap();
                assert_ratio_metric(&metrics, "probe_hit_rate", 128, 128);
                assert_ratio_metric(&metrics, "avg_fanout", 8192, 128);
            }
        }
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn left_existence_stops_after_repeated_probes(
        #[values(JoinType::LeftSemi, JoinType::LeftAnti, JoinType::LeftMark)]
        kind: JoinType,
        #[values(false, true)] perfect: bool,
    ) -> Result<()> {
        // The hot key expands across chunks without covering the build.
        // The last probe covers the remaining rows after lookup sharing.
        let ids: Vec<_> = (0..128).collect();
        let keys: Vec<_> = ids.iter().map(|i| i / 64).collect();
        let left = build_table(("a1", &ids), ("b1", &keys), ("c1", &ids));
        let mut probes = vec![0; 128];
        probes[127] = 1;
        let batch = build_table_i32(("a2", &ids), ("b1", &probes), ("c2", &ids));
        let schema = batch.schema();
        let right = MockExec::new(
            vec![Ok(batch), exec_err!("polled after all rows matched")],
            schema,
        )
        .with_use_task(false)
        .with_unknown_statistics();
        let (_, _, on) = build_schema_and_on()?;
        let join = join(
            left,
            Arc::new(right),
            on,
            &kind,
            NullEquality::NullEqualsNothing,
        )?;
        let batches =
            common::collect(join.execute(0, prepare_task_ctx(63, perfect))?).await?;
        assert_eq!(
            build_rows_with_match_flag(&batches),
            expected_final_build_rows(kind, 128, &ids)
        );
        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, perfect);
        assert_ratio_metric(&metrics, "probe_hit_rate", 128, 128);
        assert_ratio_metric(&metrics, "avg_fanout", 8192, 128);
        Ok(())
    }

    /// `probe_hit_rate` and `avg_fanout` must count each probe row once, even
    /// when a probe batch is processed in several chunks. Every probe row matches
    /// all 3 build rows, so any `batch_size` below 9 splits the probe batch into
    /// chunks, and some splits cut a single row's matches across chunks.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_probe_metrics_count_each_probe_row_once(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![2, 2, 2]),
            ("c1", &vec![3, 4, 5]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![2, 2, 2]),
            ("c2", &vec![30, 40, 50]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 2  | 3  | 10 | 2  | 30 |
            | 2  | 2  | 4  | 10 | 2  | 30 |
            | 3  | 2  | 5  | 10 | 2  | 30 |
            | 1  | 2  | 3  | 20 | 2  | 40 |
            | 2  | 2  | 4  | 20 | 2  | 40 |
            | 3  | 2  | 5  | 20 | 2  | 40 |
            | 1  | 2  | 3  | 30 | 2  | 50 |
            | 2  | 2  | 4  | 30 | 2  | 50 |
            | 3  | 2  | 5  | 30 | 2  | 50 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 9);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        assert_ratio_metric(&metrics, "probe_hit_rate", 3, 3);
        assert_ratio_metric(&metrics, "avg_fanout", 9, 3);

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn right_existence_stops_only_after_a_verified_match(
        #[values(JoinType::RightSemi, JoinType::RightAnti, JoinType::RightMark)]
        join_type: JoinType,
        #[values(false, true)] perfect: bool,
        #[values(false, true)] filtered: bool,
        #[values(1, 8192)] batch_size: usize,
    ) -> Result<()> {
        // With the filter (left.c > right.c), the first probe matches
        // immediately, the second only in the middle, the last never.
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![7, 7, 7]),
            ("c1", &vec![1, 4, 1]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b2", &vec![7, 7, 7]),
            ("c2", &vec![0, 2, 5]),
        );
        let join = HashJoinExec::try_new(
            left,
            right,
            vec![(
                Arc::new(Column::new("b1", 1)),
                Arc::new(Column::new("b2", 1)),
            )],
            filtered.then(prepare_join_filter),
            &join_type,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        let batches =
            common::collect(join.execute(0, prepare_task_ctx(batch_size, perfect))?)
                .await?;
        let ids: Vec<_> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        match join_type {
            JoinType::RightSemi if filtered => assert_eq!(ids, [10, 20]),
            JoinType::RightAnti if filtered => assert_eq!(ids, [30]),
            JoinType::RightAnti => assert!(ids.is_empty()),
            JoinType::RightMark => {
                assert_eq!(ids, [10, 20, 30]);
                let marks: Vec<_> = batches
                    .iter()
                    .flat_map(|b| b.column(3).as_boolean().iter())
                    .collect();
                assert_eq!(marks, [Some(true), Some(true), Some(!filtered)]);
            }
            _ => assert_eq!(ids, [10, 20, 30]),
        }
        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, perfect);
        // Head-only lookups work even if all nine pairs would fit in
        // one chunk. With a predicate, stop at the first matching chunk.
        let candidates = match (filtered, batch_size) {
            (false, _) => 3,
            (true, 1) => 6,
            (true, _) => 9,
        };
        assert_ratio_metric(&metrics, "avg_fanout", candidates, 3);
        Ok(())
    }

    /// Complements `join_probe_metrics_count_each_probe_row_once`: with unique
    /// build keys each probe row has at most one match, so chunks always split
    /// between probe rows. A probe row that starts a new chunk must still be
    /// counted, even though the lookup offset already points at it.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_probe_metrics_count_probe_row_starting_new_chunk(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 6]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 25, 30]),
            ("b1", &vec![4, 4, 4, 40]),
            ("c2", &vec![70, 80, 85, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 1  | 4  | 7  | 20 | 4  | 80 |
            | 1  | 4  | 7  | 25 | 4  | 85 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        assert_ratio_metric(&metrics, "probe_hit_rate", 3, 4);
        assert_ratio_metric(&metrics, "avg_fanout", 3, 3);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_multi_batch(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table_two_batches(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema()).unwrap()) as _,
        )];

        let join = join(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Left,
            NullEquality::NullEqualsNothing,
        )
        .unwrap();

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        let (_, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Left,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);
        return Ok(());
    }

    /// Build side keyed `0..num_build_rows`, probe side holding only
    /// `matched_keys`, joined on the key column.
    fn final_build_rows_inputs(
        num_build_rows: i32,
        matched_keys: &[i32],
    ) -> (Arc<dyn ExecutionPlan>, Arc<dyn ExecutionPlan>, JoinOn) {
        let build_keys: Vec<i32> = (0..num_build_rows).collect();
        let probe_keys = matched_keys.to_vec();
        let left = build_table(
            ("a1", &build_keys),
            ("b1", &build_keys),
            ("c1", &build_keys),
        );
        let right = build_table(
            ("a2", &probe_keys),
            ("b2", &probe_keys),
            ("c2", &probe_keys),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];
        (left, right, on)
    }

    /// Returns the sorted `(a1, matched)` pairs of the joined output, where
    /// `matched` is read from the mark column for `LeftMark`, from the
    /// presence of probe-side data for `Left`/`Full`, and is `None` for
    /// existence joins whose output carries no match information.
    fn build_rows_with_match_flag(batches: &[RecordBatch]) -> Vec<(i32, Option<bool>)> {
        let mut rows = vec![];
        for batch in batches {
            let a1 = batch
                .column_by_name("a1")
                .unwrap()
                .as_primitive::<Int32Type>();
            let matched: Vec<Option<bool>> = match batch.column_by_name("mark") {
                Some(mark) => mark.as_boolean().iter().collect(),
                None => match batch.column_by_name("a2") {
                    Some(a2) => (0..a2.len()).map(|i| Some(a2.is_valid(i))).collect(),
                    None => vec![None; batch.num_rows()],
                },
            };
            rows.extend(a1.values().iter().copied().zip(matched));
        }
        rows.sort_unstable();
        rows
    }

    /// The `(a1, matched)` pairs a join of [`final_build_rows_inputs`] must
    /// produce, in the format of [`build_rows_with_match_flag`].
    fn expected_final_build_rows(
        join_type: JoinType,
        num_build_rows: i32,
        matched_keys: &[i32],
    ) -> Vec<(i32, Option<bool>)> {
        (0..num_build_rows)
            .filter_map(|key| {
                let matched = matched_keys.contains(&key);
                match join_type {
                    JoinType::LeftSemi => matched.then_some((key, None)),
                    JoinType::LeftAnti => (!matched).then_some((key, None)),
                    _ => Some((key, Some(matched))),
                }
            })
            .collect()
    }

    /// The final build-side rows (unmatched rows, or matched rows for
    /// `LeftSemi`) must be emitted in chunks bounded by `batch_size` instead
    /// of one batch over the whole build side.
    #[rstest]
    #[tokio::test]
    async fn join_emits_final_build_rows_in_batch_size_chunks(
        #[values(
            JoinType::Left,
            JoinType::Full,
            JoinType::LeftAnti,
            JoinType::LeftSemi,
            JoinType::LeftMark
        )]
        join_type: JoinType,
        #[values(1, 7, 8192)] batch_size: usize,
        #[values(true, false)] use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let num_build_rows = 100;
        let matched_keys = [3, 50, 97];
        let (left, right, on) = final_build_rows_inputs(num_build_rows, &matched_keys);

        let (_, batches, metrics) = join_collect(
            left,
            right,
            on,
            &join_type,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        let expected =
            expected_final_build_rows(join_type, num_build_rows, &matched_keys);
        assert_eq!(build_rows_with_match_flag(&batches), expected);

        for batch in &batches {
            assert!(
                batch.num_rows() <= batch_size,
                "{join_type} join emitted a batch of {} rows with batch_size {batch_size}",
                batch.num_rows()
            );
        }
        assert!(
            batches.len() >= expected.len().div_ceil(batch_size),
            "{join_type} join emitted {} batches for {} rows with batch_size {batch_size}",
            batches.len(),
            expected.len()
        );

        Ok(())
    }

    /// A `fetch` limit that is reached in the middle of the final build-side
    /// rows stops the emission at exactly `fetch` rows.
    #[rstest]
    #[tokio::test]
    async fn join_fetch_stops_final_build_rows_mid_chunk(
        #[values(JoinType::Left, JoinType::LeftAnti, JoinType::LeftMark)]
        join_type: JoinType,
    ) -> Result<()> {
        let batch_size = 7;
        let fetch = 20;
        let num_build_rows = 100;
        let matched_keys = [3, 50, 97];
        let task_ctx = prepare_task_ctx(batch_size, false);
        let (left, right, on) = final_build_rows_inputs(num_build_rows, &matched_keys);

        let join = HashJoinExecBuilder::new(left, right, on, join_type)
            .with_partition_mode(PartitionMode::CollectLeft)
            .with_fetch(Some(fetch))
            .build()?;
        let batches = common::collect(join.execute(0, task_ctx)?).await?;

        let num_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(num_rows, fetch);
        for batch in &batches {
            assert!(batch.num_rows() <= batch_size);
        }
        // Every emitted row is a genuine join result row.
        let expected =
            expected_final_build_rows(join_type, num_build_rows, &matched_keys);
        for row in build_rows_with_match_flag(&batches) {
            assert!(expected.contains(&row), "unexpected output row {row:?}");
        }

        Ok(())
    }

    /// `fetch` stops each output partition separately, so the overall
    /// statistics must allow for the rows of every partition.
    #[tokio::test]
    async fn join_fetch_statistics_count_every_output_partition() -> Result<()> {
        let values: Vec<i32> = (0..100).collect();
        let left = build_table(("a1", &values), ("b1", &values), ("c1", &values));
        let batch = build_table_i32(("a2", &values), ("b2", &values), ("c2", &values));
        let schema = batch.schema();
        let right = TestMemoryExec::try_new_exec(&vec![vec![batch]; 4], schema, None)?;
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];
        let join: Arc<dyn ExecutionPlan> = Arc::new(
            HashJoinExecBuilder::new(left, right, on, JoinType::Inner)
                .with_partition_mode(PartitionMode::CollectLeft)
                .with_fetch(Some(10))
                .build()?,
        );
        assert_eq!(join.properties().output_partitioning().partition_count(), 4);

        // Each right row matches one left row, and each of the four output
        // partitions stops after 10 rows.
        let emitted: usize =
            crate::collect(Arc::clone(&join), prepare_task_ctx(8192, false))
                .await?
                .iter()
                .map(|batch| batch.num_rows())
                .sum();
        assert_eq!(emitted, 40);

        let num_rows = |partition| {
            StatisticsContext::new()
                .compute(
                    join.as_ref(),
                    &StatisticsArgs::new().with_partition(partition),
                )
                .map(|stats| stats.num_rows)
        };
        assert_eq!(num_rows(None)?, Precision::Inexact(40));
        assert_eq!(num_rows(Some(0))?, Precision::Inexact(10));
        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_full_multi_batch(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        // create two identical batches for the right side
        let right = build_table_two_batches(
            ("a2", &vec![10, 20, 30]),
            ("b2", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::Full,
            NullEquality::NullEqualsNothing,
        )
        .unwrap();

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b2", "c2"]);

        let stream = join.execute(0, task_ctx).unwrap();
        let batches = common::collect(stream).await.unwrap();
        let metrics = join.metrics().unwrap();

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b2 | c2 |
            +----+----+----+----+----+----+
            |    |    |    | 30 | 6  | 90 |
            |    |    |    | 30 | 6  | 90 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_empty_right(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table_i32(("a2", &vec![]), ("b1", &vec![]), ("c2", &vec![]));
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema()).unwrap()) as _,
        )];
        let schema = right.schema();
        let right = TestMemoryExec::try_new_exec(&[vec![right]], schema, None).unwrap();
        let join = join(
            left,
            right,
            on,
            &JoinType::Left,
            NullEquality::NullEqualsNothing,
        )
        .unwrap();

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        let stream = join.execute(0, task_ctx).unwrap();
        let batches = common::collect(stream).await.unwrap();
        let metrics = join.metrics().unwrap();

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  |    |    |    |
            | 2  | 5  | 8  |    |    |    |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_full_empty_right(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table_i32(("a2", &vec![]), ("b2", &vec![]), ("c2", &vec![]));
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];
        let schema = right.schema();
        let right = TestMemoryExec::try_new_exec(&[vec![right]], schema, None).unwrap();
        let join = join(
            left,
            right,
            on,
            &JoinType::Full,
            NullEquality::NullEqualsNothing,
        )
        .unwrap();

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b2", "c2"]);

        let stream = join.execute(0, task_ctx).unwrap();
        let batches = common::collect(stream).await.unwrap();
        let metrics = join.metrics().unwrap();

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b2 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  |    |    |    |
            | 2  | 5  | 8  |    |    |    |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Left,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    /// Under NullEqualsNothing, NULL join keys are not inserted into the hash
    /// map, so a build side whose keys are all NULL produces an empty map even
    /// though it contains rows. Join types that emit unmatched build rows must
    /// still produce them from the visited bitmap.
    #[rstest]
    #[tokio::test]
    async fn join_all_null_build_keys(
        #[values(PartitionMode::CollectLeft, PartitionMode::Partitioned)]
        partition_mode: PartitionMode,
    ) -> Result<()> {
        let left = build_table_two_cols(
            ("a1", &vec![Some(1), Some(2)]),
            ("b1", &vec![None, None]), // all build-side join keys are NULL
        );
        let right = build_table_two_cols(
            ("a2", &vec![Some(10), Some(20), Some(30)]),
            ("b1", &vec![Some(4), None, Some(6)]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        for join_type in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::LeftMark,
            JoinType::RightMark,
        ] {
            let (_, batches, metrics) = join_collect_with_partition_mode(
                Arc::clone(&left),
                Arc::clone(&right),
                on.clone(),
                &join_type,
                partition_mode,
                NullEquality::NullEqualsNothing,
                Arc::new(TaskContext::default()),
            )
            .await?;

            // `input_rows` includes the rows emitted from the final bitmap.
            // For left anti and mark, only the two build rows are needed.
            let input_rows = metrics
                .sum_by_name("input_rows")
                .map(|v| v.as_usize())
                .unwrap_or(0);
            if join_type.empty_map_produces_empty_result() {
                assert_eq!(
                    input_rows, 0,
                    "{join_type} should skip the probe side for an all-NULL build"
                );
            } else if matches!(join_type, JoinType::LeftAnti | JoinType::LeftMark) {
                assert_eq!(input_rows, 2, "{join_type} should skip the probe side");
            } else {
                assert!(input_rows >= 3, "{join_type} must scan the probe side");
            }

            match join_type {
                JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi => {
                    let num_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                    assert_eq!(num_rows, 0, "unexpected rows for {join_type}");
                }
                JoinType::Left => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+----+----+
                        | a1 | b1 | a2 | b1 |
                        +----+----+----+----+
                        | 1  |    |    |    |
                        | 2  |    |    |    |
                        +----+----+----+----+
                        ");
                    }
                }
                JoinType::Right => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+----+----+
                        | a1 | b1 | a2 | b1 |
                        +----+----+----+----+
                        |    |    | 10 | 4  |
                        |    |    | 20 |    |
                        |    |    | 30 | 6  |
                        +----+----+----+----+
                        ");
                    }
                }
                JoinType::Full => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+----+----+
                        | a1 | b1 | a2 | b1 |
                        +----+----+----+----+
                        |    |    | 10 | 4  |
                        |    |    | 20 |    |
                        |    |    | 30 | 6  |
                        | 1  |    |    |    |
                        | 2  |    |    |    |
                        +----+----+----+----+
                        ");
                    }
                }
                JoinType::LeftAnti => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+
                        | a1 | b1 |
                        +----+----+
                        | 1  |    |
                        | 2  |    |
                        +----+----+
                        ");
                    }
                }
                JoinType::RightAnti => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+
                        | a2 | b1 |
                        +----+----+
                        | 10 | 4  |
                        | 20 |    |
                        | 30 | 6  |
                        +----+----+
                        ");
                    }
                }
                JoinType::LeftMark => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+-------+
                        | a1 | b1 | mark  |
                        +----+----+-------+
                        | 1  |    | false |
                        | 2  |    | false |
                        +----+----+-------+
                        ");
                    }
                }
                JoinType::RightMark => {
                    allow_duplicates! {
                        assert_snapshot!(batches_to_sort_string(&batches), @r"
                        +----+----+-------+
                        | a2 | b1 | mark  |
                        +----+----+-------+
                        | 10 | 4  | false |
                        | 20 |    | false |
                        | 30 | 6  | false |
                        +----+----+-------+
                        ");
                    }
                }
            }
        }

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn partitioned_join_left_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = partitioned_join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Left,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    fn build_semi_anti_left_table() -> Arc<dyn ExecutionPlan> {
        // just two line match
        // b1 = 10
        build_table(
            ("a1", &vec![1, 3, 5, 7, 9, 11, 13]),
            ("b1", &vec![1, 3, 5, 7, 8, 8, 10]),
            ("c1", &vec![10, 30, 50, 70, 90, 110, 130]),
        )
    }

    fn build_semi_anti_right_table() -> Arc<dyn ExecutionPlan> {
        // just two line match
        // b2 = 10
        build_table(
            ("a2", &vec![8, 12, 6, 2, 10, 4]),
            ("b2", &vec![8, 10, 6, 2, 10, 4]),
            ("c2", &vec![20, 40, 60, 80, 100, 120]),
        )
    }

    #[tokio::test]
    async fn test_semi_left_join_reports_final_emission() -> Result<()> {
        let (left_schema, right_schema, on) = build_schema_and_on()?;

        let left = TestMemoryExec::try_new_exec(&[vec![]], left_schema, None)?;

        let right = TestMemoryExec::try_new_exec(&[vec![]], right_schema, None)?;

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftSemi,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;

        assert_eq!(join.properties().emission_type, EmissionType::Final);

        Ok(())
    }

    /// Only the second batch satisfies the residual for the other build
    /// row with key 7. The first batch matches the same row repeatedly.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn left_existence_stops_after_the_last_filtered_match(
        #[values(JoinType::LeftSemi, JoinType::LeftAnti, JoinType::LeftMark)]
        join_type: JoinType,
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![7, 7, 8]),
            ("c1", &vec![3, 5, 2]),
        );
        let first = build_table_i32(
            ("a2", &vec![1, 2, 3]),
            ("b2", &vec![7, 7, 8]),
            ("c2", &vec![4, 4, 1]),
        );
        let last = build_table_i32(("a2", &vec![4]), ("b2", &vec![7]), ("c2", &vec![2]));
        let schema = first.schema();
        let right = MockExec::new(
            vec![
                Ok(first),
                Ok(last),
                exec_err!("polled after all rows matched"),
            ],
            schema,
        )
        .with_use_task(false)
        .with_unknown_statistics();
        let join = join_with_filter(
            left,
            Arc::new(right),
            vec![(
                Arc::new(Column::new("b1", 1)),
                Arc::new(Column::new("b2", 1)),
            )],
            prepare_join_filter(), // left.c > right.c
            &join_type,
            NullEquality::NullEqualsNothing,
        )?;
        let ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let batches = common::collect(join.execute(0, ctx)?).await?;
        let expected = if join_type == JoinType::LeftAnti {
            0
        } else {
            3
        };
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            expected
        );
        if join_type == JoinType::LeftMark {
            assert!(
                batches
                    .iter()
                    .all(|b| b.column(3).as_boolean().true_count() == b.num_rows())
            );
        }
        assert_phj_used(&join.metrics().unwrap(), use_perfect_hash_join_as_possible);
        Ok(())
    }

    #[tokio::test]
    async fn left_semi_stops_independently_in_each_hash_partition() -> Result<()> {
        // The first eight rows fill one byte. The first partition gets
        // the ninth row in its second batch, the second never does.
        let keys = |start: i32, n: i32| {
            let values = (start..start + n).collect();
            build_table_i32(("a", &values), ("b", &values), ("c", &values))
        };
        let schema = keys(0, 0).schema();
        let left = TestMemoryExec::try_new_exec(
            &[vec![keys(0, 9)], vec![keys(10, 9)]],
            Arc::clone(&schema),
            None,
        )?;
        let right = TestMemoryExec::try_new_exec(
            &[
                vec![keys(0, 8), keys(8, 1), keys(0, 9)],
                vec![keys(10, 8), keys(10, 8), keys(10, 8)],
            ],
            schema,
            None,
        )?;
        let key: PhysicalExprRef = Arc::new(Column::new("a", 0));
        let join = HashJoinExec::try_new(
            left,
            right,
            vec![(Arc::clone(&key), key)],
            None,
            &JoinType::LeftSemi,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        for (i, expected) in [9, 8].into_iter().enumerate() {
            let batches =
                common::collect(join.execute(i, prepare_task_ctx(4, true))?).await?;
            assert_eq!(
                batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                expected
            );
        }
        // Two and three probe batches plus one final batch per partition.
        let metrics = join.metrics().unwrap();
        assert_eq!(metrics.sum_by_name("input_batches").unwrap().as_usize(), 7);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn left_existence_counts_matchable_rows_across_keys(
        #[values(JoinType::LeftSemi, JoinType::LeftAnti, JoinType::LeftMark)]
        join_type: JoinType,
    ) -> Result<()> {
        let left = build_table_two_cols(
            ("a", &vec![Some(1), Some(1), None, None]),
            ("b", &vec![Some(2), None, Some(3), None]),
        );
        let schema = left.schema();
        let batch = |a: Vec<Option<i32>>, b: Vec<Option<i32>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(a)), Arc::new(Int32Array::from(b))],
            )
        };
        for (equality, matched) in [
            (NullEquality::NullEqualsNothing, 1),
            (NullEquality::NullEqualsNull, 4),
        ] {
            let mut probe = vec![Ok(batch(vec![Some(1)], vec![Some(2)])?)];
            if equality == NullEquality::NullEqualsNull {
                probe.push(Ok(batch(
                    vec![Some(1), None, None],
                    vec![None, Some(3), None],
                )?));
            }
            probe.push(exec_err!("polled after all matchable rows matched"));
            let right = MockExec::new(probe, Arc::clone(&schema))
                .with_use_task(false)
                .with_unknown_statistics();
            let join = join(
                Arc::clone(&left),
                Arc::new(right),
                vec![
                    (Arc::new(Column::new("a", 0)), Arc::new(Column::new("a", 0))),
                    (Arc::new(Column::new("b", 1)), Arc::new(Column::new("b", 1))),
                ],
                &join_type,
                equality,
            )?;
            let batches =
                common::collect(join.execute(0, prepare_task_ctx(1, false))?).await?;
            let expected = match join_type {
                JoinType::LeftSemi => matched,
                JoinType::LeftAnti => 4 - matched,
                JoinType::LeftMark => {
                    let marks = batches
                        .iter()
                        .flat_map(|b| b.column(2).as_boolean().iter())
                        .collect::<Vec<_>>();
                    assert_eq!(
                        marks,
                        (0..4).map(|i| Some(i < matched)).collect::<Vec<_>>()
                    );
                    4
                }
                _ => unreachable!(),
            };
            assert_eq!(
                batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                expected
            );
        }
        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_semi(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();
        // left_table left semi join right_table on left_table.b1 = right_table.b2
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::LeftSemi,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // ignore the order
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+-----+
            | a1 | b1 | c1  |
            +----+----+-----+
            | 11 | 8  | 110 |
            | 13 | 10 | 130 |
            | 9  | 8  | 90  |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_semi_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();

        // left_table left semi join right_table on left_table.b1 = right_table.b2 and right_table.a2 != 10
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let column_indices = vec![ColumnIndex {
            index: 0,
            side: JoinSide::Right,
        }];
        let intermediate_schema =
            Schema::new(vec![Field::new("x", DataType::Int32, true)]);

        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices.clone(),
            Arc::new(intermediate_schema.clone()),
        );

        let join = join_with_filter(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            filter,
            &JoinType::LeftSemi,
            NullEquality::NullEqualsNothing,
        )?;

        let columns_header = columns(&join.schema());
        assert_eq!(columns_header.clone(), vec!["a1", "b1", "c1"]);

        let stream = join.execute(0, Arc::clone(&task_ctx))?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+-----+
            | a1 | b1 | c1  |
            +----+----+-----+
            | 11 | 8  | 110 |
            | 13 | 10 | 130 |
            | 9  | 8  | 90  |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        // left_table left semi join right_table on left_table.b1 = right_table.b2 and right_table.a2 > 10
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        )) as Arc<dyn PhysicalExpr>;
        let filter = JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema),
        );

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::LeftSemi,
            NullEquality::NullEqualsNothing,
        )?;

        let columns_header = columns(&join.schema());
        assert_eq!(columns_header, vec!["a1", "b1", "c1"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+-----+
            | a1 | b1 | c1  |
            +----+----+-----+
            | 13 | 10 | 130 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_semi(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();

        // left_table right semi join right_table on left_table.b1 = right_table.b2
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::RightSemi,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a2", "b2", "c2"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // RightSemi join output is expected to preserve right input order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+-----+
            | a2 | b2 | c2  |
            +----+----+-----+
            | 8  | 8  | 20  |
            | 12 | 10 | 40  |
            | 10 | 10 | 100 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_semi_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();

        // left_table right semi join right_table on left_table.b1 = right_table.b2 on left_table.a1!=9
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let column_indices = vec![ColumnIndex {
            index: 0,
            side: JoinSide::Left,
        }];
        let intermediate_schema =
            Schema::new(vec![Field::new("x", DataType::Int32, true)]);

        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(9)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices.clone(),
            Arc::new(intermediate_schema.clone()),
        );

        let join = join_with_filter(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            filter,
            &JoinType::RightSemi,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a2", "b2", "c2"]);

        let stream = join.execute(0, Arc::clone(&task_ctx))?;
        let batches = common::collect(stream).await?;

        // RightSemi join output is expected to preserve right input order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+-----+
            | a2 | b2 | c2  |
            +----+----+-----+
            | 8  | 8  | 20  |
            | 12 | 10 | 40  |
            | 10 | 10 | 100 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        // left_table right semi join right_table on left_table.b1 = right_table.b2 on left_table.a1!=9
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(11)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema.clone()),
        );

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::RightSemi,
            NullEquality::NullEqualsNothing,
        )?;
        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // RightSemi join output is expected to preserve right input order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+-----+
            | a2 | b2 | c2  |
            +----+----+-----+
            | 12 | 10 | 40  |
            | 10 | 10 | 100 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_anti(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();
        // left_table left anti join right_table on left_table.b1 = right_table.b2
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::LeftAnti,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+
            | a1 | b1 | c1 |
            +----+----+----+
            | 1  | 1  | 10 |
            | 3  | 3  | 30 |
            | 5  | 5  | 50 |
            | 7  | 7  | 70 |
            +----+----+----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_anti_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();
        // left_table left anti join right_table on left_table.b1 = right_table.b2 and right_table.a2!=8
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let column_indices = vec![ColumnIndex {
            index: 0,
            side: JoinSide::Right,
        }];
        let intermediate_schema =
            Schema::new(vec![Field::new("x", DataType::Int32, true)]);
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(8)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices.clone(),
            Arc::new(intermediate_schema.clone()),
        );

        let join = join_with_filter(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            filter,
            &JoinType::LeftAnti,
            NullEquality::NullEqualsNothing,
        )?;

        let columns_header = columns(&join.schema());
        assert_eq!(columns_header, vec!["a1", "b1", "c1"]);

        let stream = join.execute(0, Arc::clone(&task_ctx))?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+-----+
            | a1 | b1 | c1  |
            +----+----+-----+
            | 1  | 1  | 10  |
            | 11 | 8  | 110 |
            | 3  | 3  | 30  |
            | 5  | 5  | 50  |
            | 7  | 7  | 70  |
            | 9  | 8  | 90  |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        // left_table left anti join right_table on left_table.b1 = right_table.b2 and right_table.a2 != 13
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(8)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema),
        );

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::LeftAnti,
            NullEquality::NullEqualsNothing,
        )?;

        let columns_header = columns(&join.schema());
        assert_eq!(columns_header, vec!["a1", "b1", "c1"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+-----+
            | a1 | b1 | c1  |
            +----+----+-----+
            | 1  | 1  | 10  |
            | 11 | 8  | 110 |
            | 3  | 3  | 30  |
            | 5  | 5  | 50  |
            | 7  | 7  | 70  |
            | 9  | 8  | 90  |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_anti(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::RightAnti,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a2", "b2", "c2"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // RightAnti join output is expected to preserve right input order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+-----+
            | a2 | b2 | c2  |
            +----+----+-----+
            | 6  | 6  | 60  |
            | 2  | 2  | 80  |
            | 4  | 4  | 120 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_anti_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_semi_anti_left_table();
        let right = build_semi_anti_right_table();
        // left_table right anti join right_table on left_table.b1 = right_table.b2 and left_table.a1!=13
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        let column_indices = vec![ColumnIndex {
            index: 0,
            side: JoinSide::Left,
        }];
        let intermediate_schema =
            Schema::new(vec![Field::new("x", DataType::Int32, true)]);

        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(13)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema.clone()),
        );

        let join = join_with_filter(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            filter,
            &JoinType::RightAnti,
            NullEquality::NullEqualsNothing,
        )?;

        let columns_header = columns(&join.schema());
        assert_eq!(columns_header, vec!["a2", "b2", "c2"]);

        let stream = join.execute(0, Arc::clone(&task_ctx))?;
        let batches = common::collect(stream).await?;

        // RightAnti join output is expected to preserve right input order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+-----+
            | a2 | b2 | c2  |
            +----+----+-----+
            | 12 | 10 | 40  |
            | 6  | 6  | 60  |
            | 2  | 2  | 80  |
            | 10 | 10 | 100 |
            | 4  | 4  | 120 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        // left_table right anti join right_table on left_table.b1 = right_table.b2 and right_table.b2!=8
        let column_indices = vec![ColumnIndex {
            index: 1,
            side: JoinSide::Right,
        }];
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(8)))),
        )) as Arc<dyn PhysicalExpr>;

        let filter = JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema),
        );

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::RightAnti,
            NullEquality::NullEqualsNothing,
        )?;

        let columns_header = columns(&join.schema());
        assert_eq!(columns_header, vec!["a2", "b2", "c2"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // RightAnti join output is expected to preserve right input order
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +----+----+-----+
            | a2 | b2 | c2  |
            +----+----+-----+
            | 8  | 8  | 20  |
            | 6  | 6  | 60  |
            | 2  | 2  | 80  |
            | 4  | 4  | 120 |
            +----+----+-----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]), // 6 does not exist on the left
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Right,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            |    |    |    | 30 | 6  | 90 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn partitioned_join_right_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]), // 6 does not exist on the left
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = partitioned_join_collect(
            left,
            right,
            on,
            &JoinType::Right,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b1", "c2"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b1 | c2 |
            +----+----+----+----+----+----+
            |    |    |    | 30 | 6  | 90 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            +----+----+----+----+----+----+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_full_one(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b2", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::Full,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a1", "b1", "c1", "a2", "b2", "c2"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+----+----+----+
            | a1 | b1 | c1 | a2 | b2 | c2 |
            +----+----+----+----+----+----+
            |    |    |    | 30 | 6  | 90 |
            | 1  | 4  | 7  | 10 | 4  | 70 |
            | 2  | 5  | 8  | 20 | 5  | 80 |
            | 3  | 7  | 9  |    |    |    |
            +----+----+----+----+----+----+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_mark(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::LeftMark,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "mark"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+-------+
            | a1 | b1 | c1 | mark  |
            +----+----+----+-------+
            | 1  | 4  | 7  | true  |
            | 2  | 5  | 8  | true  |
            | 3  | 7  | 9  | false |
            +----+----+----+-------+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn partitioned_join_left_mark(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30, 40]),
            ("b1", &vec![4, 4, 5, 6]),
            ("c2", &vec![60, 70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = partitioned_join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::LeftMark,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "c1", "mark"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+-------+
            | a1 | b1 | c1 | mark  |
            +----+----+----+-------+
            | 1  | 4  | 7  | true  |
            | 2  | 5  | 8  | true  |
            | 3  | 7  | 9  | false |
            +----+----+----+-------+
            ");
        }

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_mark(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]), // 6 does not exist on the left
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::RightMark,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a2", "b1", "c2", "mark"]);

        let expected = [
            "+----+----+----+-------+",
            "| a2 | b1 | c2 | mark  |",
            "+----+----+----+-------+",
            "| 10 | 4  | 70 | true  |",
            "| 20 | 5  | 80 | true  |",
            "| 30 | 6  | 90 | false |",
            "+----+----+----+-------+",
        ];
        assert_batches_sorted_eq!(expected, &batches);

        assert_join_metrics!(metrics, 3);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn partitioned_join_right_mark(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]), // 7 does not exist on the right
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30, 40]),
            ("b1", &vec![4, 4, 5, 6]), // 6 does not exist on the left
            ("c2", &vec![60, 70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = partitioned_join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::RightMark,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a2", "b1", "c2", "mark"]);

        let expected = [
            "+----+----+----+-------+",
            "| a2 | b1 | c2 | mark  |",
            "+----+----+----+-------+",
            "| 10 | 4  | 60 | true  |",
            "| 20 | 4  | 70 | true  |",
            "| 30 | 5  | 80 | true  |",
            "| 40 | 6  | 90 | false |",
            "+----+----+----+-------+",
        ];
        assert_batches_sorted_eq!(expected, &batches);

        assert_join_metrics!(metrics, 4);
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[rstest]
    fn join_with_hash_collisions_64(
        #[values(false, true)] mut first_match_only: bool,
    ) -> Result<()> {
        let left = build_table_i32(
            ("a", &vec![10, 20]),
            ("x", &vec![100, 200]),
            ("y", &vec![200, 300]),
        );

        // Both build rows share one hash, as do both probe rows: the equality
        // check keeps only the build row of each probe row's key.
        let hash = 1;
        let mut join_hash_map = JoinHashMapU64::with_capacity(left.num_rows());
        join_hash_map
            .update_from_iter(Box::new([hash, hash].iter().enumerate().rev()), 0);

        let right = build_table_i32(
            ("a", &vec![10, 20]),
            ("b", &vec![0, 0]),
            ("c", &vec![30, 40]),
        );

        // Join key column for both join sides
        let key_column: PhysicalExprRef = Arc::new(Column::new("a", 0)) as _;

        let left_keys_values = key_column.evaluate(&left)?.into_array(left.num_rows())?;
        let right_keys_values =
            key_column.evaluate(&right)?.into_array(right.num_rows())?;
        let hashes_buffer = vec![hash; right.num_rows()];

        let mut probe_indices_buffer = Vec::new();
        let mut build_indices_buffer = Vec::new();
        let (l, r, _) = lookup_join_hashmap(
            &join_hash_map,
            &[left_keys_values],
            &[right_keys_values],
            NullEquality::NullEqualsNothing,
            &hashes_buffer,
            None,
            8192,
            AtRow { row: 0 },
            &mut first_match_only,
            &mut probe_indices_buffer,
            &mut build_indices_buffer,
            &mut None,
        )?;
        assert!(!first_match_only, "retry full chains on a hash collision");

        let left_ids: UInt64Array = vec![0, 1].into();

        let right_ids: UInt32Array = vec![0, 1].into();

        assert_eq!(left_ids, l);

        assert_eq!(right_ids, r);

        Ok(())
    }

    #[rstest]
    fn join_with_hash_collisions_u32(
        #[values(false, true)] mut first_match_only: bool,
    ) -> Result<()> {
        let left = build_table_i32(
            ("a", &vec![10, 20]),
            ("x", &vec![100, 200]),
            ("y", &vec![200, 300]),
        );

        // Both build rows share one hash, as do both probe rows: the equality
        // check keeps only the build row of each probe row's key.
        let hash = 1;
        let mut join_hash_map = JoinHashMapU32::with_capacity(left.num_rows());
        join_hash_map
            .update_from_iter(Box::new([hash, hash].iter().enumerate().rev()), 0);

        let right = build_table_i32(
            ("a", &vec![10, 20]),
            ("b", &vec![0, 0]),
            ("c", &vec![30, 40]),
        );

        let key_column: PhysicalExprRef = Arc::new(Column::new("a", 0)) as _;

        let left_keys_values = key_column.evaluate(&left)?.into_array(left.num_rows())?;
        let right_keys_values =
            key_column.evaluate(&right)?.into_array(right.num_rows())?;
        let hashes_buffer = vec![hash; right.num_rows()];

        let mut probe_indices_buffer = Vec::new();
        let mut build_indices_buffer = Vec::new();
        let (l, r, _) = lookup_join_hashmap(
            &join_hash_map,
            &[left_keys_values],
            &[right_keys_values],
            NullEquality::NullEqualsNothing,
            &hashes_buffer,
            None,
            8192,
            AtRow { row: 0 },
            &mut first_match_only,
            &mut probe_indices_buffer,
            &mut build_indices_buffer,
            &mut None,
        )?;
        assert!(!first_match_only, "retry full chains on a hash collision");

        // We still expect to match rows 0 and 1 on both sides
        let left_ids: UInt64Array = vec![0, 1].into();
        let right_ids: UInt32Array = vec![0, 1].into();

        assert_eq!(left_ids, l);
        assert_eq!(right_ids, r);

        Ok(())
    }

    #[tokio::test]
    async fn join_with_duplicated_column_names() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left = build_table(
            ("a", &vec![1, 2, 3]),
            ("b", &vec![4, 5, 7]),
            ("c", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a", &vec![10, 20, 30]),
            ("b", &vec![1, 2, 7]),
            ("c", &vec![70, 80, 90]),
        );
        let on = vec![(
            // join on a=b so there are duplicate column names on unjoined columns
            Arc::new(Column::new_with_schema("a", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b", &right.schema()).unwrap()) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a", "b", "c", "a", "b", "c"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +---+---+---+----+---+----+
            | a | b | c | a  | b | c  |
            +---+---+---+----+---+----+
            | 1 | 4 | 7 | 10 | 1 | 70 |
            | 2 | 5 | 8 | 20 | 2 | 80 |
            +---+---+---+----+---+----+
            ");
        }

        Ok(())
    }

    fn prepare_join_filter() -> JoinFilter {
        let column_indices = vec![
            ColumnIndex {
                index: 2,
                side: JoinSide::Left,
            },
            ColumnIndex {
                index: 2,
                side: JoinSide::Right,
            },
        ];
        let intermediate_schema = Schema::new(vec![
            Field::new("c", DataType::Int32, true),
            Field::new("c", DataType::Int32, true),
        ]);
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("c", 0)),
            Operator::Gt,
            Arc::new(Column::new("c", 1)),
        )) as Arc<dyn PhysicalExpr>;

        JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema),
        )
    }

    #[tokio::test]
    async fn a_probe_that_rejects_every_candidate_yields_before_finishing() -> Result<()>
    {
        let values = vec![1; 256];
        let input = build_table(("a", &values), ("b", &values), ("c", &values));
        let key: PhysicalExprRef = Arc::new(Column::new("a", 0));
        let join = join_with_filter(
            Arc::clone(&input),
            input,
            vec![(Arc::clone(&key), key)],
            prepare_join_filter(), // left.c > right.c
            &JoinType::RightSemi,
            NullEquality::NullEqualsNothing,
        )?;
        let mut stream = join.execute(0, prepare_task_ctx(8, true))?;
        let metrics = join.metrics().unwrap();
        let yielded = futures::future::poll_fn(|cx| match stream.poll_next_unpin(cx) {
            Poll::Pending
                if metrics
                    .sum_by_name("input_rows")
                    .is_some_and(|rows| rows.as_usize() > 0) =>
            {
                Poll::Ready(Ok(true))
            }
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Err(error))) => Poll::Ready(Err(error)),
            Poll::Ready(_) => Poll::Ready(Ok(false)),
        })
        .await?;
        assert!(
            yielded,
            "one probe batch must not monopolize the task until every candidate has been rejected"
        );
        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_inner_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a", &vec![0, 1, 2, 2]),
            ("b", &vec![4, 5, 7, 8]),
            ("c", &vec![7, 8, 9, 1]),
        );
        let right = build_table(
            ("a", &vec![10, 20, 30, 40]),
            ("b", &vec![2, 2, 3, 4]),
            ("c", &vec![7, 5, 6, 4]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b", &right.schema()).unwrap()) as _,
        )];
        let filter = prepare_join_filter();

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a", "b", "c", "a", "b", "c"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +---+---+---+----+---+---+
            | a | b | c | a  | b | c |
            +---+---+---+----+---+---+
            | 2 | 7 | 9 | 10 | 2 | 7 |
            | 2 | 7 | 9 | 20 | 2 | 5 |
            +---+---+---+----+---+---+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_left_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a", &vec![0, 1, 2, 2]),
            ("b", &vec![4, 5, 7, 8]),
            ("c", &vec![7, 8, 9, 1]),
        );
        let right = build_table(
            ("a", &vec![10, 20, 30, 40]),
            ("b", &vec![2, 2, 3, 4]),
            ("c", &vec![7, 5, 6, 4]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b", &right.schema()).unwrap()) as _,
        )];
        let filter = prepare_join_filter();

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::Left,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a", "b", "c", "a", "b", "c"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +---+---+---+----+---+---+
            | a | b | c | a  | b | c |
            +---+---+---+----+---+---+
            | 0 | 4 | 7 |    |   |   |
            | 1 | 5 | 8 |    |   |   |
            | 2 | 7 | 9 | 10 | 2 | 7 |
            | 2 | 7 | 9 | 20 | 2 | 5 |
            | 2 | 8 | 1 |    |   |   |
            +---+---+---+----+---+---+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_right_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a", &vec![0, 1, 2, 2]),
            ("b", &vec![4, 5, 7, 8]),
            ("c", &vec![7, 8, 9, 1]),
        );
        let right = build_table(
            ("a", &vec![10, 20, 30, 40]),
            ("b", &vec![2, 2, 3, 4]),
            ("c", &vec![7, 5, 6, 4]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b", &right.schema()).unwrap()) as _,
        )];
        let filter = prepare_join_filter();

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::Right,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a", "b", "c", "a", "b", "c"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +---+---+---+----+---+---+
            | a | b | c | a  | b | c |
            +---+---+---+----+---+---+
            |   |   |   | 30 | 3 | 6 |
            |   |   |   | 40 | 4 | 4 |
            | 2 | 7 | 9 | 10 | 2 | 7 |
            | 2 | 7 | 9 | 20 | 2 | 5 |
            +---+---+---+----+---+---+
            ");
        }

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn join_full_with_filter(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let left = build_table(
            ("a", &vec![0, 1, 2, 2]),
            ("b", &vec![4, 5, 7, 8]),
            ("c", &vec![7, 8, 9, 1]),
        );
        let right = build_table(
            ("a", &vec![10, 20, 30, 40]),
            ("b", &vec![2, 2, 3, 4]),
            ("c", &vec![7, 5, 6, 4]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b", &right.schema()).unwrap()) as _,
        )];
        let filter = prepare_join_filter();

        let join = join_with_filter(
            left,
            right,
            on,
            filter,
            &JoinType::Full,
            NullEquality::NullEqualsNothing,
        )?;

        let columns = columns(&join.schema());
        assert_eq!(columns, vec!["a", "b", "c", "a", "b", "c"]);

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        let expected = [
            "+---+---+---+----+---+---+",
            "| a | b | c | a  | b | c |",
            "+---+---+---+----+---+---+",
            "|   |   |   | 30 | 3 | 6 |",
            "|   |   |   | 40 | 4 | 4 |",
            "| 2 | 7 | 9 | 10 | 2 | 7 |",
            "| 2 | 7 | 9 | 20 | 2 | 5 |",
            "| 0 | 4 | 7 |    |   |   |",
            "| 1 | 5 | 8 |    |   |   |",
            "| 2 | 8 | 1 |    |   |   |",
            "+---+---+---+----+---+---+",
        ];
        assert_batches_sorted_eq!(expected, &batches);

        let metrics = join.metrics().unwrap();
        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        // THIS MIGRATION HALTED DUE TO ISSUE #15312
        //allow_duplicates! {
        //    assert_snapshot!(batches_to_sort_string(&batches), @r#"
        //    +---+---+---+----+---+---+
        //    | a | b | c | a  | b | c |
        //    +---+---+---+----+---+---+
        //    |   |   |   | 30 | 3 | 6 |
        //    |   |   |   | 40 | 4 | 4 |
        //    | 2 | 7 | 9 | 10 | 2 | 7 |
        //    | 2 | 7 | 9 | 20 | 2 | 5 |
        //    | 0 | 4 | 7 |    |   |   |
        //    | 1 | 5 | 8 |    |   |   |
        //    | 2 | 8 | 1 |    |   |   |
        //    +---+---+---+----+---+---+
        //        "#)
        //}

        Ok(())
    }

    /// Test for parallelized HashJoinExec with PartitionMode::CollectLeft
    #[tokio::test]
    async fn test_collect_left_multiple_partitions_join() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b2", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];

        let expected_inner = vec![
            "+----+----+----+----+----+----+",
            "| a1 | b1 | c1 | a2 | b2 | c2 |",
            "+----+----+----+----+----+----+",
            "| 1  | 4  | 7  | 10 | 4  | 70 |",
            "| 2  | 5  | 8  | 20 | 5  | 80 |",
            "+----+----+----+----+----+----+",
        ];
        let expected_left = vec![
            "+----+----+----+----+----+----+",
            "| a1 | b1 | c1 | a2 | b2 | c2 |",
            "+----+----+----+----+----+----+",
            "| 1  | 4  | 7  | 10 | 4  | 70 |",
            "| 2  | 5  | 8  | 20 | 5  | 80 |",
            "| 3  | 7  | 9  |    |    |    |",
            "+----+----+----+----+----+----+",
        ];
        let expected_right = vec![
            "+----+----+----+----+----+----+",
            "| a1 | b1 | c1 | a2 | b2 | c2 |",
            "+----+----+----+----+----+----+",
            "|    |    |    | 30 | 6  | 90 |",
            "| 1  | 4  | 7  | 10 | 4  | 70 |",
            "| 2  | 5  | 8  | 20 | 5  | 80 |",
            "+----+----+----+----+----+----+",
        ];
        let expected_full = vec![
            "+----+----+----+----+----+----+",
            "| a1 | b1 | c1 | a2 | b2 | c2 |",
            "+----+----+----+----+----+----+",
            "|    |    |    | 30 | 6  | 90 |",
            "| 1  | 4  | 7  | 10 | 4  | 70 |",
            "| 2  | 5  | 8  | 20 | 5  | 80 |",
            "| 3  | 7  | 9  |    |    |    |",
            "+----+----+----+----+----+----+",
        ];
        let expected_left_semi = vec![
            "+----+----+----+",
            "| a1 | b1 | c1 |",
            "+----+----+----+",
            "| 1  | 4  | 7  |",
            "| 2  | 5  | 8  |",
            "+----+----+----+",
        ];
        let expected_left_anti = vec![
            "+----+----+----+",
            "| a1 | b1 | c1 |",
            "+----+----+----+",
            "| 3  | 7  | 9  |",
            "+----+----+----+",
        ];
        let expected_right_semi = vec![
            "+----+----+----+",
            "| a2 | b2 | c2 |",
            "+----+----+----+",
            "| 10 | 4  | 70 |",
            "| 20 | 5  | 80 |",
            "+----+----+----+",
        ];
        let expected_right_anti = vec![
            "+----+----+----+",
            "| a2 | b2 | c2 |",
            "+----+----+----+",
            "| 30 | 6  | 90 |",
            "+----+----+----+",
        ];
        let expected_left_mark = vec![
            "+----+----+----+-------+",
            "| a1 | b1 | c1 | mark  |",
            "+----+----+----+-------+",
            "| 1  | 4  | 7  | true  |",
            "| 2  | 5  | 8  | true  |",
            "| 3  | 7  | 9  | false |",
            "+----+----+----+-------+",
        ];
        let expected_right_mark = vec![
            "+----+----+----+-------+",
            "| a2 | b2 | c2 | mark  |",
            "+----+----+----+-------+",
            "| 10 | 4  | 70 | true  |",
            "| 20 | 5  | 80 | true  |",
            "| 30 | 6  | 90 | false |",
            "+----+----+----+-------+",
        ];

        let test_cases = vec![
            (JoinType::Inner, expected_inner),
            (JoinType::Left, expected_left),
            (JoinType::Right, expected_right),
            (JoinType::Full, expected_full),
            (JoinType::LeftSemi, expected_left_semi),
            (JoinType::LeftAnti, expected_left_anti),
            (JoinType::RightSemi, expected_right_semi),
            (JoinType::RightAnti, expected_right_anti),
            (JoinType::LeftMark, expected_left_mark),
            (JoinType::RightMark, expected_right_mark),
        ];

        for (join_type, expected) in test_cases {
            let (_, batches, metrics) = join_collect_with_partition_mode(
                Arc::clone(&left),
                Arc::clone(&right),
                on.clone(),
                &join_type,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                Arc::clone(&task_ctx),
            )
            .await?;
            assert_batches_sorted_eq!(expected, &batches);
            assert_join_metrics!(metrics, expected.len() - 4);
        }

        Ok(())
    }

    #[tokio::test]
    async fn join_date32() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("date", DataType::Date32, false),
            Field::new("n", DataType::Int32, false),
        ]));

        let dates: ArrayRef = Arc::new(Date32Array::from(vec![19107, 19108, 19109]));
        let n: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![dates, n])?;
        let left =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)
                .unwrap();
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![19108, 19108, 19109]));
        let n: ArrayRef = Arc::new(Int32Array::from(vec![4, 5, 6]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![dates, n])?;
        let right = TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let on = vec![(
            Arc::new(Column::new_with_schema("date", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("date", &right.schema()).unwrap()) as _,
        )];

        let join = join(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?;

        let task_ctx = Arc::new(TaskContext::default());
        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +------------+---+------------+---+
            | date       | n | date       | n |
            +------------+---+------------+---+
            | 2022-04-26 | 2 | 2022-04-26 | 4 |
            | 2022-04-26 | 2 | 2022-04-26 | 5 |
            | 2022-04-27 | 3 | 2022-04-27 | 6 |
            +------------+---+------------+---+
            ");
        }

        Ok(())
    }

    #[tokio::test]
    async fn join_with_error_right() {
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 7]),
            ("c1", &vec![7, 8, 9]),
        );

        // right input stream returns one good batch and then one error.
        // The error should be returned.
        let err = exec_err!("bad data error");
        let right = build_table_i32(("a2", &vec![]), ("b1", &vec![]), ("c2", &vec![]));

        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema()).unwrap()) as _,
        )];
        let schema = right.schema();
        let right = build_table_i32(("a2", &vec![]), ("b1", &vec![]), ("c2", &vec![]));
        let right_input = Arc::new(MockExec::new(vec![Ok(right), err], schema));

        let join_types = vec![
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
            JoinType::RightSemi,
            JoinType::RightAnti,
        ];

        for join_type in join_types {
            let join = join(
                Arc::clone(&left),
                Arc::clone(&right_input) as Arc<dyn ExecutionPlan>,
                on.clone(),
                &join_type,
                NullEquality::NullEqualsNothing,
            )
            .unwrap();
            let task_ctx = Arc::new(TaskContext::default());

            let stream = join.execute(0, task_ctx).unwrap();

            // Expect that an error is returned
            let result_string = common::collect(stream).await.unwrap_err().to_string();
            assert!(
                result_string.contains("bad data error"),
                "actual: {result_string}"
            );
        }
    }

    #[tokio::test]
    async fn join_does_not_consume_probe_when_empty_build_fixes_output() {
        assert_empty_build_probe_behavior(
            &[
                JoinType::Inner,
                JoinType::Left,
                JoinType::LeftSemi,
                JoinType::LeftAnti,
                JoinType::LeftMark,
                JoinType::RightSemi,
            ],
            false,
            false,
        )
        .await;
    }

    #[tokio::test]
    async fn join_does_not_consume_probe_when_empty_build_fixes_output_with_filter() {
        assert_empty_build_probe_behavior(
            &[
                JoinType::Inner,
                JoinType::Left,
                JoinType::LeftSemi,
                JoinType::LeftAnti,
                JoinType::LeftMark,
                JoinType::RightSemi,
            ],
            false,
            true,
        )
        .await;
    }

    #[tokio::test]
    async fn join_still_consumes_probe_when_empty_build_needs_probe_rows() {
        assert_empty_build_probe_behavior(
            &[
                JoinType::Right,
                JoinType::Full,
                JoinType::RightAnti,
                JoinType::RightMark,
            ],
            true,
            false,
        )
        .await;
    }

    #[tokio::test]
    async fn join_still_consumes_probe_when_empty_build_needs_probe_rows_with_filter() {
        assert_empty_build_probe_behavior(
            &[
                JoinType::Right,
                JoinType::Full,
                JoinType::RightAnti,
                JoinType::RightMark,
            ],
            true,
            true,
        )
        .await;
    }

    #[tokio::test]
    async fn join_split_batch() {
        let left = build_table(
            ("a1", &vec![1, 2, 3, 4]),
            ("b1", &vec![1, 1, 1, 1]),
            ("c1", &vec![0, 0, 0, 0]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30, 40, 50]),
            ("b2", &vec![1, 1, 1, 1, 1]),
            ("c2", &vec![0, 0, 0, 0, 0]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];

        let join_types = vec![
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
        ];
        let expected_resultset_records = 20;
        let common_result = [
            "+----+----+----+----+----+----+",
            "| a1 | b1 | c1 | a2 | b2 | c2 |",
            "+----+----+----+----+----+----+",
            "| 1  | 1  | 0  | 10 | 1  | 0  |",
            "| 2  | 1  | 0  | 10 | 1  | 0  |",
            "| 3  | 1  | 0  | 10 | 1  | 0  |",
            "| 4  | 1  | 0  | 10 | 1  | 0  |",
            "| 1  | 1  | 0  | 20 | 1  | 0  |",
            "| 2  | 1  | 0  | 20 | 1  | 0  |",
            "| 3  | 1  | 0  | 20 | 1  | 0  |",
            "| 4  | 1  | 0  | 20 | 1  | 0  |",
            "| 1  | 1  | 0  | 30 | 1  | 0  |",
            "| 2  | 1  | 0  | 30 | 1  | 0  |",
            "| 3  | 1  | 0  | 30 | 1  | 0  |",
            "| 4  | 1  | 0  | 30 | 1  | 0  |",
            "| 1  | 1  | 0  | 40 | 1  | 0  |",
            "| 2  | 1  | 0  | 40 | 1  | 0  |",
            "| 3  | 1  | 0  | 40 | 1  | 0  |",
            "| 4  | 1  | 0  | 40 | 1  | 0  |",
            "| 1  | 1  | 0  | 50 | 1  | 0  |",
            "| 2  | 1  | 0  | 50 | 1  | 0  |",
            "| 3  | 1  | 0  | 50 | 1  | 0  |",
            "| 4  | 1  | 0  | 50 | 1  | 0  |",
            "+----+----+----+----+----+----+",
        ];
        let left_batch = [
            "+----+----+----+",
            "| a1 | b1 | c1 |",
            "+----+----+----+",
            "| 1  | 1  | 0  |",
            "| 2  | 1  | 0  |",
            "| 3  | 1  | 0  |",
            "| 4  | 1  | 0  |",
            "+----+----+----+",
        ];
        let right_batch = [
            "+----+----+----+",
            "| a2 | b2 | c2 |",
            "+----+----+----+",
            "| 10 | 1  | 0  |",
            "| 20 | 1  | 0  |",
            "| 30 | 1  | 0  |",
            "| 40 | 1  | 0  |",
            "| 50 | 1  | 0  |",
            "+----+----+----+",
        ];
        let right_empty = [
            "+----+----+----+",
            "| a2 | b2 | c2 |",
            "+----+----+----+",
            "+----+----+----+",
        ];
        let left_empty = [
            "+----+----+----+",
            "| a1 | b1 | c1 |",
            "+----+----+----+",
            "+----+----+----+",
        ];

        // validation of partial join results output for different batch_size setting
        for join_type in join_types {
            for batch_size in (1..21).rev() {
                let task_ctx = prepare_task_ctx(batch_size, true);

                let join = join(
                    Arc::clone(&left),
                    Arc::clone(&right),
                    on.clone(),
                    &join_type,
                    NullEquality::NullEqualsNothing,
                )
                .unwrap();

                let stream = join.execute(0, task_ctx).unwrap();
                let batches = common::collect(stream).await.unwrap();

                // For inner/right join expected batch count equals dev_ceil result,
                // as there is no need to append non-joined build side data.
                // For other join types it'll be div_ceil + 1 -- for additional batch
                // containing not visited build side rows (empty in this test case).
                let expected_batch_count = match join_type {
                    JoinType::Inner
                    | JoinType::Right
                    | JoinType::RightSemi
                    | JoinType::RightAnti => {
                        div_ceil(expected_resultset_records, batch_size)
                    }
                    _ => div_ceil(expected_resultset_records, batch_size) + 1,
                };
                // With batch coalescing, we may have fewer batches than expected
                assert!(
                    batches.len() <= expected_batch_count,
                    "expected at most {expected_batch_count} output batches for {join_type} join with batch_size = {batch_size}, got {}",
                    batches.len()
                );

                let expected = match join_type {
                    JoinType::RightSemi => right_batch.to_vec(),
                    JoinType::RightAnti => right_empty.to_vec(),
                    JoinType::LeftSemi => left_batch.to_vec(),
                    JoinType::LeftAnti => left_empty.to_vec(),
                    _ => common_result.to_vec(),
                };
                // For anti joins with empty results, we may get zero batches
                // (with coalescing) instead of one empty batch with schema
                if batches.is_empty() {
                    // Verify this is an expected empty result case
                    assert!(
                        matches!(join_type, JoinType::RightAnti | JoinType::LeftAnti),
                        "Unexpected empty result for {join_type} join"
                    );
                } else {
                    assert_batches_eq!(expected, &batches);
                }
            }
        }
    }

    #[tokio::test]
    async fn single_partition_join_overallocation() -> Result<()> {
        let left = build_table(
            ("a1", &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 0]),
            ("b1", &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 0]),
            ("c1", &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 0]),
        );
        let right = build_table(
            ("a2", &vec![10, 11]),
            ("b2", &vec![12, 13]),
            ("c2", &vec![14, 15]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema()).unwrap()) as _,
        )];

        let join_types = vec![
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::LeftMark,
            JoinType::RightMark,
        ];

        for join_type in join_types {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(100, 1.0)
                .build_arc()?;
            let task_ctx = TaskContext::default().with_runtime(runtime);
            let task_ctx = Arc::new(task_ctx);

            let join = join(
                Arc::clone(&left),
                Arc::clone(&right),
                on.clone(),
                &join_type,
                NullEquality::NullEqualsNothing,
            )?;

            let stream = join.execute(0, task_ctx)?;
            let err = common::collect(stream).await.unwrap_err();

            // Asserting that operator-level reservation attempting to overallocate
            assert_contains!(
                err.to_string(),
                "Resources exhausted: Additional allocation failed for HashJoinInput with top memory consumers (across reservations) as:\n  HashJoinInput"
            );

            assert_contains!(
                err.to_string(),
                "Failed to allocate additional 120.0 B for HashJoinInput"
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn build_side_sliced_batches_memory_accounting() -> Result<()> {
        // The build side emits zero-copy slices of one large batch, as e.g. an
        // aggregate emitting its output in batch_size chunks does. The buffers
        // shared by the slices must be reserved once in total, not once per
        // slice: per-slice accounting reserves number_of_slices x parent size
        // and aborts queries that fit in memory with room to spare.
        let n = 4096;
        let v: Vec<i32> = (0..n).collect();
        let parent = build_table_i32(("a1", &v), ("b1", &v), ("c1", &v));
        let slices: Vec<RecordBatch> =
            (0..16).map(|i| parent.slice(i * 256, 256)).collect();
        let left =
            TestMemoryExec::try_new_exec(&[slices], parent.schema(), None).unwrap();

        let right_batch = build_table_i32(
            ("a2", &vec![10, 11]),
            ("b2", &vec![0, 1]),
            ("c2", &vec![14, 15]),
        );
        let right = TestMemoryExec::try_new_exec(
            &[vec![right_batch.clone()]],
            right_batch.schema(),
            None,
        )
        .unwrap();
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &parent.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right_batch.schema())?) as _,
        )];

        // Enough for the parent batch (~48KB) plus the join hash table, but far
        // below the ~768KB that per-slice accounting would reserve
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(400_000, 1.0)
            .build_arc()?;
        let task_ctx = TaskContext::default().with_runtime(runtime);
        let task_ctx = Arc::new(task_ctx);

        let join = join(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;
        let num_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(num_rows, 2);

        Ok(())
    }

    #[tokio::test]
    async fn test_hash_join_reserves_build_side_copy() -> Result<()> {
        // The build side is concatenated into one batch beside the collected batches: a pool
        // that holds the batches and the hash table but not the copy must refuse the build.
        // A single batch is concatenated without a copy, so the build side has two.
        let left_batches: Vec<RecordBatch> = [0..2048, 2048..4096]
            .into_iter()
            .map(|rows| {
                let v: Vec<i32> = rows.map(|i| i * 7).collect();
                build_table_i32(("a1", &v), ("b1", &v), ("c1", &v))
            })
            .collect();
        let left_batch = left_batches[0].clone();
        let collected: usize =
            left_batches.iter().map(get_record_batch_memory_size).sum();
        let right_batch = build_table_i32(
            ("a2", &vec![10, 11]),
            ("b2", &vec![0, 7]),
            ("c2", &vec![14, 15]),
        );
        let run = |limit: usize| {
            let left = TestMemoryExec::try_new_exec(
                std::slice::from_ref(&left_batches),
                left_batch.schema(),
                None,
            )
            .unwrap();
            let right = TestMemoryExec::try_new_exec(
                &[vec![right_batch.clone()]],
                right_batch.schema(),
                None,
            )
            .unwrap();
            let on = vec![(
                Arc::new(Column::new_with_schema("b1", &left_batch.schema()).unwrap())
                    as _,
                Arc::new(Column::new_with_schema("b2", &right_batch.schema()).unwrap())
                    as _,
            )];
            let join = join(
                left,
                right,
                on,
                &JoinType::Inner,
                NullEquality::NullEqualsNothing,
            )
            .unwrap();
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(limit, 1.0)
                .build_arc()
                .unwrap();
            let task_ctx = Arc::new(TaskContext::default().with_runtime(runtime));
            async move {
                let result = common::collect(join.execute(0, task_ctx)?).await;
                let used = join
                    .metrics()
                    .and_then(|m| m.sum_by_name("build_mem_used"))
                    .map_or(0, |v| v.as_usize());
                result.map(|batches| (batches, used))
            }
        };
        let (batches, used) = run(usize::MAX / 2).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        // The batches and the map fit, the copy does not.
        let err = run(used + collected / 2).await.unwrap_err();
        assert_contains!(err.to_string(), "Resources exhausted");
        run(used + collected).await?;
        Ok(())
    }

    #[tokio::test]
    async fn partitioned_join_overallocation() -> Result<()> {
        // Prepare partitioned inputs for HashJoinExec
        // No need to adjust partitioning, as execution should fail with `Resources exhausted` error
        let left_batch = build_table_i32(
            ("a1", &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 0]),
            ("b1", &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 0]),
            ("c1", &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 0]),
        );
        let left = TestMemoryExec::try_new_exec(
            &[vec![left_batch.clone()], vec![left_batch.clone()]],
            left_batch.schema(),
            None,
        )
        .unwrap();
        let right_batch = build_table_i32(
            ("a2", &vec![10, 11]),
            ("b2", &vec![12, 13]),
            ("c2", &vec![14, 15]),
        );
        let right = TestMemoryExec::try_new_exec(
            &[vec![right_batch.clone()], vec![right_batch.clone()]],
            right_batch.schema(),
            None,
        )
        .unwrap();
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left_batch.schema())?) as _,
            Arc::new(Column::new_with_schema("b2", &right_batch.schema())?) as _,
        )];

        let join_types = vec![
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
            JoinType::RightSemi,
            JoinType::RightAnti,
        ];

        for join_type in join_types {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(100, 1.0)
                .build_arc()?;
            let session_config = SessionConfig::default().with_batch_size(50);
            let task_ctx = TaskContext::default()
                .with_session_config(session_config)
                .with_runtime(runtime);
            let task_ctx = Arc::new(task_ctx);

            let join = HashJoinExec::try_new(
                Arc::clone(&left) as Arc<dyn ExecutionPlan>,
                Arc::clone(&right) as Arc<dyn ExecutionPlan>,
                on.clone(),
                None,
                &join_type,
                None,
                PartitionMode::Partitioned,
                NullEquality::NullEqualsNothing,
                false,
            )?;

            let stream = join.execute(1, task_ctx)?;
            let err = common::collect(stream).await.unwrap_err();

            // Asserting that stream-level reservation attempting to overallocate
            assert_contains!(
                err.to_string(),
                "Resources exhausted: Additional allocation failed for HashJoinInput[1] with top memory consumers (across reservations) as:\n  HashJoinInput[1]"
            );

            assert_contains!(
                err.to_string(),
                "Failed to allocate additional 120.0 B for HashJoinInput[1]"
            );
        }

        Ok(())
    }

    /// Build side batches of `num_batches` x `num_rows` rows with distinct
    /// buffers: an Int32 key, a Utf8, a Utf8View and a BinaryView payload.
    fn concat_test_batches(num_batches: usize, num_rows: usize) -> Vec<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
            Field::new("v", DataType::Utf8View, true),
            Field::new("bv", DataType::BinaryView, true),
        ]));
        (0..num_batches)
            .map(|b| {
                let start = (b * num_rows) as i32;
                let keys = Int32Array::from_iter_values(start..start + num_rows as i32);
                let strings = (0..num_rows)
                    .map(|i| (i % 7 != 0).then(|| format!("string-{b}-{i}")))
                    .collect::<StringArray>();
                let views = (0..num_rows)
                    .map(|i| {
                        (i % 5 != 0).then(|| format!("a long string view value {b}-{i}"))
                    })
                    .collect::<StringViewArray>();
                let binary_views = (0..num_rows)
                    .map(|i| {
                        (i % 3 != 0).then(|| format!("a long binary view value {b}-{i}"))
                    })
                    .collect::<BinaryViewArray>();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(keys),
                        Arc::new(strings),
                        Arc::new(views),
                        Arc::new(binary_views),
                    ],
                )
                .unwrap()
            })
            .collect()
    }

    /// Reserves `batches` the way `collect_left_input` does.
    fn reserve_inputs(
        batches: &[RecordBatch],
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<(MemoryReservation, usize)> {
        let reservation = MemoryConsumer::new("HashJoinInput").register(pool);
        let mut counter = RecordBatchMemoryCounter::new();
        for batch in batches {
            reservation.try_grow(counter.count_batch(batch))?;
        }
        Ok((reservation, counter.memory_usage()))
    }

    #[test]
    fn concat_build_batches_matches_concat_batches() -> Result<()> {
        let batches = concat_test_batches(4, 100);
        let schema = batches[0].schema();
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());

        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let (mut reservation, inputs_reserved) = reserve_inputs(&batches, &pool)?;
        let expected = concat_batches(&schema, batches.iter())?;
        let batch = concat_build_batches(
            &schema,
            &mut batches.clone(),
            inputs_reserved,
            &mut reservation,
            &metrics,
        )?;
        assert_eq!(batch, expected);
        Ok(())
    }

    #[test]
    fn concat_build_batches_reserves_copy() -> Result<()> {
        let mut batches = concat_test_batches(4, 1000);
        let schema = batches[0].schema();
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());
        let inputs: usize = batches.iter().map(get_record_batch_memory_size).sum();

        // The inputs fit, but not together with their concatenated copy
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(inputs * 5 / 4));
        let (mut reservation, inputs_reserved) = reserve_inputs(&batches, &pool)?;
        assert_eq!(inputs_reserved, inputs);
        let original = batches.clone();
        let err = concat_build_batches(
            &schema,
            &mut batches,
            inputs_reserved,
            &mut reservation,
            &metrics,
        )
        .unwrap_err();
        assert_contains!(err.to_string(), "Resources exhausted");
        assert_eq!(batches, original);
        drop(original);
        drop(reservation);

        // With room for the copy, the reservation ends up at what is retained
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(inputs * 2));
        let (mut reservation, inputs_reserved) = reserve_inputs(&batches, &pool)?;
        let batch = concat_build_batches(
            &schema,
            &mut batches,
            inputs_reserved,
            &mut reservation,
            &metrics,
        )?;
        assert_eq!(reservation.size(), get_record_batch_memory_size(&batch));
        assert_eq!(pool.reserved(), reservation.size());
        assert_eq!(batches, vec![batch]);
        Ok(())
    }

    /// Concatenating a single batch is zero-copy, so nothing more is reserved.
    #[test]
    fn concat_build_batches_single_batch_not_reserved_twice() -> Result<()> {
        let mut batches = concat_test_batches(1, 1000);
        let schema = batches[0].schema();
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());
        let inputs = get_record_batch_memory_size(&batches[0]);

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(inputs));
        let (mut reservation, inputs_reserved) = reserve_inputs(&batches, &pool)?;
        let batch = concat_build_batches(
            &schema,
            &mut batches,
            inputs_reserved,
            &mut reservation,
            &metrics,
        )?;
        assert_eq!(batch.num_rows(), 1000);
        assert_eq!(reservation.size(), inputs);
        Ok(())
    }

    /// Only the views of a view array are copied, its data buffers stay shared.
    #[rstest]
    fn concat_build_batches_view_data_not_reserved_twice(
        #[values("v", "bv")] column: &str,
    ) -> Result<()> {
        let batches = concat_test_batches(4, 1000);
        let column = batches[0].schema().index_of(column)?;
        let mut batches = batches
            .into_iter()
            .map(|batch| batch.project(&[column]))
            .collect::<Result<Vec<_>, _>>()?;
        let schema = batches[0].schema();
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());
        let inputs: usize = batches.iter().map(get_record_batch_memory_size).sum();
        let views = 4 * 1000 * size_of::<u128>();
        assert!(inputs > 2 * views);

        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(inputs + views * 5 / 4));
        let (mut reservation, inputs_reserved) = reserve_inputs(&batches, &pool)?;
        let batch = concat_build_batches(
            &schema,
            &mut batches,
            inputs_reserved,
            &mut reservation,
            &metrics,
        )?;
        assert_eq!(reservation.size(), get_record_batch_memory_size(&batch));
        Ok(())
    }

    /// A join that may spill reserves ahead, for the copy of its build side, as much again as
    /// the inputs hold, and nothing beyond it may be refused. Batches sharing one dictionary hold
    /// its values once, while the estimate of their copy counts the values in every batch.
    #[test]
    fn concat_build_batches_funded_copy_stays_in_headroom() -> Result<()> {
        use arrow::array::DictionaryArray;
        use arrow::datatypes::Int32Type;
        let values: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..1000).map(|i| format!("a long dictionary value {i}")),
        ));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            false,
        )]));
        let mut batches = (0..4)
            .map(|b| {
                let keys = Int32Array::from_iter_values((0..100).map(|i| b * 100 + i));
                let dictionary =
                    DictionaryArray::<Int32Type>::try_new(keys, Arc::clone(&values))?;
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(dictionary)],
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = concat_batches(&schema, batches.iter())?;
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());

        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let (_, inputs) = reserve_inputs(&batches, &unbounded)?;
        let estimate = batches
            .iter()
            .map(|batch| estimate_concat_allocation(batch.column(0).as_ref()))
            .sum::<Result<usize>>()?;
        assert!(estimate > inputs, "{estimate} <= {inputs}");

        // The pool holds the inputs and the bytes reserved ahead for their copy, nothing more.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * inputs));
        let (mut reservation, inputs_reserved) = reserve_inputs(&batches, &pool)?;
        reservation.try_grow(inputs_reserved)?;
        let mut headroom = inputs_reserved;
        let batch = concat_build_batches_funded(
            &schema,
            &mut batches,
            inputs_reserved,
            &mut reservation,
            &metrics,
            &mut headroom,
            None,
            None,
            None,
        )?;
        assert_eq!(batch, expected);
        // What the copy retains is held, beside what is left of the headroom.
        assert!(reservation.size() >= get_record_batch_memory_size(&batch) + headroom);
        Ok(())
    }

    /// A build side that spilled holds the bytes of its rows as headroom for their copy. A copy
    /// that takes more than estimated, as one with a null bitmap over rows whose batches had
    /// none, is counted once it is made rather than refused: that memory is in use.
    #[test]
    fn concat_build_batches_counts_a_copy_beyond_its_headroom() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let mut batches = (0..4)
            .map(|b| {
                let values: Int32Array = if b == 0 {
                    (0..1000).map(|i| (i % 7 != 0).then_some(i)).collect()
                } else {
                    Int32Array::from_iter_values(0..1000)
                };
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let expected = concat_batches(&schema, batches.iter())?;
        let retained = get_record_batch_memory_size(&expected);
        let estimate = estimate_build_copy(&batches)?;
        assert!(retained > estimate, "{retained} <= {estimate}");
        let metrics = BuildProbeJoinMetrics::new(0, &ExecutionPlanMetricsSet::new());

        // As after a spill: the reservation holds the headroom for the copy and no inputs.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(estimate));
        let mut reservation = MemoryConsumer::new("HashJoinInput").register(&pool);
        reservation.try_grow(estimate)?;
        let mut headroom = estimate;
        let batch = concat_build_batches_funded(
            &schema,
            &mut batches,
            0,
            &mut reservation,
            &metrics,
            &mut headroom,
            None,
            None,
            None,
        )?;
        assert_eq!(batch, expected);
        assert_eq!(headroom, 0);
        assert_eq!(reservation.size(), retained);
        Ok(())
    }

    /// The build side is concatenated into a single batch, and that copy must
    /// be visible to the memory pool while the input batches are still alive.
    #[rstest]
    #[tokio::test]
    async fn join_build_concat_is_reserved(
        #[values(PartitionMode::CollectLeft, PartitionMode::Partitioned)]
        mode: PartitionMode,
        #[values(false, true)] use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let num_rows = 4000;
        let values = (0..num_rows).collect::<Vec<i32>>();
        let batches = (0..4)
            .map(|_| build_table_i32(("a1", &values), ("b1", &values), ("c1", &values)))
            .collect::<Vec<_>>();
        let inputs: usize = batches.iter().map(get_record_batch_memory_size).sum();
        let left_schema = batches[0].schema();
        let right = build_table(
            ("a2", &vec![10, 11]),
            ("b2", &vec![12, 13]),
            ("c2", &vec![14, 15]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a1", &left_schema)?) as _,
            Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
        )];

        // Reserved on top of the inputs and their copy
        let build_rows = batches.len() * num_rows as usize;
        let map = if use_perfect_hash_join_as_possible {
            ArrayMap::estimate_memory_size(0, num_rows as u64 - 1, build_rows)
        } else {
            JoinHashMapU32::size_for(build_rows)
        };

        for (limit, fits) in [(map + inputs * 3 / 2, false), (map + inputs * 3, true)] {
            let left = TestMemoryExec::try_new_exec(
                std::slice::from_ref(&batches),
                Arc::clone(&left_schema),
                None,
            )?;
            let join = HashJoinExec::try_new(
                left,
                Arc::clone(&right),
                on.clone(),
                None,
                &JoinType::Inner,
                None,
                mode,
                NullEquality::NullEqualsNothing,
                false,
            )?;

            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(limit, 1.0)
                .build_arc()?;
            let task_ctx = prepare_task_ctx(8192, use_perfect_hash_join_as_possible);
            let task_ctx = Arc::new(
                TaskContext::default()
                    .with_session_config(task_ctx.session_config().clone())
                    .with_runtime(runtime),
            );

            let result = common::collect(join.execute(0, task_ctx)?).await;
            if fits {
                result?;
            } else {
                assert_contains!(
                    result.unwrap_err().to_string(),
                    "Resources exhausted: Additional allocation failed for HashJoinInput"
                );
            }
        }
        Ok(())
    }

    /// Join keys that are not plain columns evaluate to new arrays, which are
    /// kept for the whole join and must be reserved.
    #[rstest]
    #[tokio::test]
    async fn join_build_key_arrays_are_reserved(
        #[values(false, true)] use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let num_rows = 16000;
        let values = (0..num_rows).collect::<Vec<i32>>();
        // A single build batch, so that there is no concatenated copy
        let batch = build_table_i32(("a1", &values), ("b1", &values), ("c1", &values));
        let inputs = get_record_batch_memory_size(&batch);
        let keys = inputs / 3;
        let left_schema = batch.schema();
        let right = build_table(
            ("a2", &vec![10, 11]),
            ("b2", &vec![12, 13]),
            ("c2", &vec![14, 15]),
        );

        let map = if use_perfect_hash_join_as_possible {
            ArrayMap::estimate_memory_size(1, num_rows as u64, num_rows as usize)
        } else {
            JoinHashMapU32::size_for(num_rows as usize)
        };

        for (computed_key, limit, fits) in [
            (false, inputs + map + keys / 2, true),
            (true, inputs + map + keys / 2, false),
            (true, inputs + map + keys * 2, true),
        ] {
            let column = Arc::new(Column::new_with_schema("a1", &left_schema)?) as _;
            let left_key: PhysicalExprRef = if computed_key {
                Arc::new(BinaryExpr::new(
                    column,
                    Operator::Plus,
                    Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
                ))
            } else {
                column
            };
            let on = vec![(
                left_key,
                Arc::new(Column::new_with_schema("b2", &right.schema())?) as _,
            )];
            let left = TestMemoryExec::try_new_exec(
                &[vec![batch.clone()]],
                Arc::clone(&left_schema),
                None,
            )?;
            let join = HashJoinExec::try_new(
                left,
                Arc::clone(&right),
                on,
                None,
                &JoinType::Inner,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )?;

            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(limit, 1.0)
                .build_arc()?;
            let task_ctx = prepare_task_ctx(8192, use_perfect_hash_join_as_possible);
            let task_ctx = Arc::new(
                TaskContext::default()
                    .with_session_config(task_ctx.session_config().clone())
                    .with_runtime(runtime),
            );

            let result = common::collect(join.execute(0, task_ctx)?).await;
            if fits {
                result?;
            } else {
                assert_contains!(
                    result.unwrap_err().to_string(),
                    "Resources exhausted: Additional allocation failed for HashJoinInput"
                );
            }
        }
        Ok(())
    }

    fn build_table_struct(
        struct_name: &str,
        field_name_and_values: (&str, &Vec<Option<i32>>),
        nulls: Option<NullBuffer>,
    ) -> Arc<dyn ExecutionPlan> {
        let (field_name, values) = field_name_and_values;
        let inner_fields = vec![Field::new(field_name, DataType::Int32, true)];
        let schema = Schema::new(vec![Field::new(
            struct_name,
            DataType::Struct(inner_fields.clone().into()),
            nulls.is_some(),
        )]);

        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(StructArray::new(
                inner_fields.into(),
                vec![Arc::new(Int32Array::from(values.clone()))],
                nulls,
            ))],
        )
        .unwrap();
        let schema_ref = batch.schema();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema_ref, None).unwrap()
    }

    #[tokio::test]
    #[expect(
        clippy::literal_string_with_formatting_args,
        reason = "The braces are part of the expected struct output, not format args"
    )]
    async fn join_on_struct() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left =
            build_table_struct("n1", ("a", &vec![None, Some(1), Some(2), Some(3)]), None);
        let right =
            build_table_struct("n2", ("a", &vec![None, Some(1), Some(2), Some(4)]), None);
        let on = vec![(
            Arc::new(Column::new_with_schema("n1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("n2", &right.schema())?) as _,
        )];

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["n1", "n2"]);

        allow_duplicates! {
            assert_snapshot!(batches_to_string(&batches), @r"
            +--------+--------+
            | n1     | n2     |
            +--------+--------+
            | {a: }  | {a: }  |
            | {a: 1} | {a: 1} |
            | {a: 2} | {a: 2} |
            +--------+--------+
            ");
        }

        assert_join_metrics!(metrics, 3);

        Ok(())
    }

    #[tokio::test]
    async fn join_on_struct_with_nulls() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left =
            build_table_struct("n1", ("a", &vec![None]), Some(NullBuffer::new_null(1)));
        let right =
            build_table_struct("n2", ("a", &vec![None]), Some(NullBuffer::new_null(1)));
        let on = vec![(
            Arc::new(Column::new_with_schema("n1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("n2", &right.schema())?) as _,
        )];

        let (_, batches_null_eq, metrics) = join_collect(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            &JoinType::Inner,
            NullEquality::NullEqualsNull,
            Arc::clone(&task_ctx),
        )
        .await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches_null_eq), @r"
            +----+----+
            | n1 | n2 |
            +----+----+
            |    |    |
            +----+----+
            ");
        }

        assert_join_metrics!(metrics, 1);

        let (_, batches_null_neq, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_join_metrics!(metrics, 0);

        // With batch coalescing, empty results may not emit any batches
        // Check that either we have no batches, or an empty batch with proper schema
        if batches_null_neq.is_empty() {
            // This is fine - no output rows
        } else {
            let expected_null_neq =
                ["+----+----+", "| n1 | n2 |", "+----+----+", "+----+----+"];
            assert_batches_eq!(expected_null_neq, &batches_null_neq);
        }

        Ok(())
    }

    /// Returns the column names on the schema
    fn columns(schema: &Schema) -> Vec<String> {
        schema.fields().iter().map(|f| f.name().clone()).collect()
    }

    /// This test verifies that the dynamic filter is marked as complete after HashJoinExec finishes building the hash table.
    #[tokio::test]
    async fn test_hash_join_marks_filter_complete() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 5, 6]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (join, dynamic_filter) =
            hash_join_with_dynamic_filter(left, right, on, JoinType::Inner)?;

        // Execute the join
        let stream = join.execute(0, task_ctx)?;
        let _batches = common::collect(stream).await?;

        // After the join completes, the dynamic filter should be marked as complete
        // wait_complete() should return immediately
        dynamic_filter.wait_complete().await;

        Ok(())
    }

    /// The summaries of the build keys in `expr`, if it holds a key set.
    fn key_summaries_in(
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Option<Vec<Option<Arc<KeySummary>>>> {
        use datafusion_common::tree_node::TreeNode;
        use datafusion_physical_expr::expressions::KeySetExpr;
        let mut found = None;
        expr.apply(|node| {
            if let Some(key_set) = node.downcast_ref::<KeySetExpr>() {
                found = Some(key_set.summaries().to_vec());
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        found
    }

    /// A join's dynamic filter carries the summary of its build keys, collected or
    /// partitioned, beyond the IN list's 150 keys and within it, and none when the option is
    /// off, or the join's own switch; its display is the join's own test of its keys.
    #[tokio::test]
    async fn test_dynamic_filter_carries_key_summaries() -> Result<()> {
        use crate::repartition::RepartitionExec;
        for (mode, keys, option, switch) in [
            // Summarized beside the hash table's build.
            (PartitionMode::CollectLeft, 70_000, true, true),
            (PartitionMode::CollectLeft, 300, true, true),
            (PartitionMode::CollectLeft, 20, true, true),
            (PartitionMode::CollectLeft, 300, false, true),
            (PartitionMode::CollectLeft, 300, true, false),
            (PartitionMode::Partitioned, 300, true, true),
            (PartitionMode::Partitioned, 300, false, true),
            (PartitionMode::Partitioned, 300, true, false),
        ] {
            let on = option && switch;
            let mut session_config = SessionConfig::default();
            session_config
                .options_mut()
                .optimizer
                .hash_join_key_summary_pushdown = option;
            let task_ctx =
                Arc::new(TaskContext::default().with_session_config(session_config));
            let values: Vec<i32> = (0..keys).map(|key| key * 10).collect();
            let table = |values: &[i32]| {
                build_table_i32(
                    ("a1", &values.to_vec()),
                    ("b1", &values.to_vec()),
                    ("c1", &values.to_vec()),
                )
            };
            let build = table(&values);
            let schema = build.schema();
            let b1: Arc<dyn PhysicalExpr> =
                Arc::new(Column::new_with_schema("b1", &schema)?);
            let side = |batch: RecordBatch| -> Result<Arc<dyn ExecutionPlan>> {
                let scan = TestMemoryExec::try_new_exec(
                    &[vec![batch]],
                    Arc::clone(&schema),
                    None,
                )?;
                Ok(match mode {
                    // Both sides hash-partitioned by the key, as the planner partitions them.
                    PartitionMode::Partitioned => Arc::new(RepartitionExec::try_new(
                        scan,
                        Partitioning::Hash(vec![Arc::clone(&b1)], 2),
                    )?),
                    _ => scan,
                })
            };
            let left = side(build)?;
            let right = side(table(&[5, 10, 2990]))?;
            let on_keys = vec![(Arc::clone(&b1), Arc::clone(&b1))];
            let (join, dynamic_filter) = hash_join_with_dynamic_filter_and_mode(
                left,
                right,
                on_keys,
                JoinType::Inner,
                mode,
            )?;
            let join = join.builder().with_key_summaries(switch).build()?;
            if !switch {
                let shown = crate::display::DisplayableExecutionPlan::new(&join)
                    .one_line()
                    .to_string();
                assert!(shown.contains("key_summaries=off"), "{shown}");
            }
            tokio::time::timeout(
                Duration::from_secs(10),
                crate::execution_plan::collect(Arc::new(join), Arc::clone(&task_ctx)),
            )
            .await
            .expect("the join should not hang")?;
            let current = dynamic_filter.current()?;
            assert!(!current.to_string().contains("key_set"), "{current}");
            let summaries = key_summaries_in(&current);
            if !on {
                assert!(summaries.is_none(), "{mode:?}: {current}");
                continue;
            }
            let summaries = summaries.unwrap_or_else(|| panic!("{mode:?}: {current}"));
            assert_eq!(summaries.len(), 1);
            let summary = summaries[0].as_ref().unwrap();
            let budget = task_ctx
                .session_config()
                .options()
                .optimizer
                .hash_join_key_summary_max_intervals;
            if keys as usize <= budget {
                assert!(summary.is_exact());
                assert_eq!(summary.num_keys(), Some(keys as u128), "{mode:?}");
            } else {
                // Keys 10 apart: more runs than intervals.
                assert!(!summary.is_exact());
                assert_eq!(summary.num_intervals(), budget);
            }
        }
        Ok(())
    }

    /// A join's summaries leave out only gaps between its keys as wide as its least gap, built
    /// whole or by partition: keys 10 apart in two clusters make two intervals, and a least
    /// gap wider than the gap between the clusters makes one, which the filter does not carry.
    /// Nor does it carry two intervals whose gap, less the least gap, holds less than a tenth
    /// of their range: 7,009 values less 6,000 of 12,991.
    #[tokio::test]
    async fn test_key_summary_min_gaps_join_narrow_gaps() -> Result<()> {
        use crate::repartition::RepartitionExec;
        for mode in [PartitionMode::CollectLeft, PartitionMode::Partitioned] {
            for (min_gap, intervals) in
                [(0, Some(600)), (10, Some(2)), (6000, None), (8000, None)]
            {
                let mut session_config = SessionConfig::default();
                session_config
                    .options_mut()
                    .optimizer
                    .hash_join_key_summary_pushdown = true;
                let task_ctx =
                    Arc::new(TaskContext::default().with_session_config(session_config));
                let values: Vec<i32> = (0..300)
                    .map(|key| key * 10)
                    .chain((0..300).map(|key| 10_000 + key * 10))
                    .collect();
                let table = |values: &[i32]| {
                    build_table_i32(
                        ("a1", &values.to_vec()),
                        ("b1", &values.to_vec()),
                        ("c1", &values.to_vec()),
                    )
                };
                let build = table(&values);
                let schema = build.schema();
                let b1: Arc<dyn PhysicalExpr> =
                    Arc::new(Column::new_with_schema("b1", &schema)?);
                let side = |batch: RecordBatch| -> Result<Arc<dyn ExecutionPlan>> {
                    let scan = TestMemoryExec::try_new_exec(
                        &[vec![batch]],
                        Arc::clone(&schema),
                        None,
                    )?;
                    Ok(match mode {
                        PartitionMode::Partitioned => Arc::new(RepartitionExec::try_new(
                            scan,
                            Partitioning::Hash(vec![Arc::clone(&b1)], 2),
                        )?),
                        _ => scan,
                    })
                };
                let (join, dynamic_filter) = hash_join_with_dynamic_filter_and_mode(
                    side(build)?,
                    side(table(&[5, 10, 2990]))?,
                    vec![(Arc::clone(&b1), Arc::clone(&b1))],
                    JoinType::Inner,
                    mode,
                )?;
                let join = join
                    .builder()
                    .with_key_summary_min_gaps(vec![min_gap])
                    .build()?;
                if min_gap > 0 {
                    let shown = crate::display::DisplayableExecutionPlan::new(&join)
                        .one_line()
                        .to_string();
                    assert!(
                        shown.contains(&format!("key_summary_min_gaps=[{min_gap}]")),
                        "{shown}"
                    );
                }
                crate::execution_plan::collect(Arc::new(join), Arc::clone(&task_ctx))
                    .await?;
                let current = dynamic_filter.current()?;
                let summaries = key_summaries_in(&current);
                match intervals {
                    Some(intervals) => {
                        let summaries =
                            summaries.unwrap_or_else(|| panic!("{mode:?}: {current}"));
                        let summary = summaries[0].as_ref().unwrap();
                        assert_eq!(
                            summary.num_intervals(),
                            intervals,
                            "{mode:?} {min_gap}"
                        );
                    }
                    None => assert!(summaries.is_none(), "{mode:?}: {current}"),
                }
            }
        }
        Ok(())
    }

    /// What summarizing the build keys costs against the hash join's own build, for builds of
    /// 10^3 to 10^7 rows of several shapes. Prints a table; run with
    /// `cargo test --profile fast-release -p datafusion-physical-plan --lib
    /// bench_key_summary_build_cost -- --ignored --nocapture`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    #[ignore = "benchmark: prints the cost of key summaries"]
    async fn bench_key_summary_build_cost() -> Result<()> {
        use arrow::array::{Int64Array, StringArray};
        use datafusion_common::instant::Instant;

        let mut state = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let rows_list = [1_000usize, 10_000, 100_000, 1_000_000, 10_000_000];
        println!(
            "| shape | build rows | join build off ms | join build on ms | on/off | summary alone ms | intervals | exact |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        for shape in ["dense", "runs", "sparse", "strings"] {
            for &rows in &rows_list {
                let keys: ArrayRef = match shape {
                    // A shuffled range: the bitmap.
                    "dense" => {
                        let mut values: Vec<i64> = (0..rows as i64).collect();
                        for index in (1..values.len()).rev() {
                            values.swap(index, next() as usize % (index + 1));
                        }
                        Arc::new(Int64Array::from(values))
                    }
                    // Ids in 100 runs over a wide range, as ingestion order makes them.
                    "runs" => Arc::new(Int64Array::from(
                        (0..rows as i64)
                            .map(|i| (i % 100) * 1_000_000_000_000 + i / 100)
                            .collect::<Vec<_>>(),
                    )),
                    // Random over 2^48: the sort below 8,192 keys, else buckets.
                    "sparse" => Arc::new(Int64Array::from(
                        (0..rows).map(|_| (next() >> 16) as i64).collect::<Vec<_>>(),
                    )),
                    _ => Arc::new(StringArray::from(
                        (0..rows)
                            .map(|_| {
                                format!("Customer#{:012}", next() % 1_000_000_000_000)
                            })
                            .collect::<Vec<_>>(),
                    )),
                };
                let schema = Arc::new(Schema::new(vec![Field::new(
                    "k",
                    keys.data_type().clone(),
                    false,
                )]));
                let batches: Vec<RecordBatch> = (0..rows)
                    .step_by(8192)
                    .map(|offset| {
                        RecordBatch::try_new(
                            Arc::clone(&schema),
                            vec![keys.slice(offset, 8192.min(rows - offset))],
                        )
                        .unwrap()
                    })
                    .collect();
                let probe =
                    RecordBatch::try_new(Arc::clone(&schema), vec![keys.slice(0, 1)])?;
                let mut timings = vec![];
                for on in [false, true] {
                    let mut runs = vec![];
                    for _ in 0..5 {
                        let mut config = SessionConfig::default();
                        config
                            .options_mut()
                            .optimizer
                            .hash_join_key_summary_pushdown = on;
                        let task_ctx =
                            Arc::new(TaskContext::default().with_session_config(config));
                        let left = TestMemoryExec::try_new_exec(
                            std::slice::from_ref(&batches),
                            Arc::clone(&schema),
                            None,
                        )?;
                        let right = TestMemoryExec::try_new_exec(
                            &[vec![probe.clone()]],
                            Arc::clone(&schema),
                            None,
                        )?;
                        let k: Arc<dyn PhysicalExpr> =
                            Arc::new(Column::new_with_schema("k", &schema)?);
                        let (join, _filter) = hash_join_with_dynamic_filter(
                            left,
                            right,
                            vec![(Arc::clone(&k), k)],
                            JoinType::Inner,
                        )?;
                        let started = Instant::now();
                        common::collect(join.execute(0, task_ctx)?).await?;
                        runs.push(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    runs.sort_by(f64::total_cmp);
                    timings.push(runs[2]);
                }
                let mut alone = vec![];
                let mut summary = None;
                for _ in 0..5 {
                    let started = Instant::now();
                    summary = KeySummary::try_new(
                        std::slice::from_ref(&keys),
                        SessionConfig::default()
                            .options()
                            .optimizer
                            .hash_join_key_summary_max_intervals,
                    )?;
                    alone.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                alone.sort_by(f64::total_cmp);
                let summary = summary.unwrap();
                println!(
                    "| {shape} | {rows} | {:.2} | {:.2} | {:.3} | {:.2} | {} | {} |",
                    timings[0],
                    timings[1],
                    timings[1] / timings[0],
                    alone[2],
                    summary.num_intervals(),
                    summary.is_exact()
                );
            }
        }
        Ok(())
    }

    /// This test verifies that the dynamic filter is marked as complete even when the build side is empty.
    #[tokio::test]
    async fn test_hash_join_marks_filter_complete_empty_build_side() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        // Empty left side (build side)
        let left = build_table(("a1", &vec![]), ("b1", &vec![]), ("c1", &vec![]));
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];

        let (join, dynamic_filter) =
            hash_join_with_dynamic_filter(left, right, on, JoinType::Inner)?;

        // Execute the join
        let stream = join.execute(0, task_ctx)?;
        let _batches = common::collect(stream).await?;

        // Even with empty build side, the dynamic filter should be marked as complete
        // wait_complete() should return immediately
        dynamic_filter.wait_complete().await;

        Ok(())
    }

    #[tokio::test]
    async fn test_partitioned_dynamic_filter_reports_empty_canceled_partitions()
    -> Result<()> {
        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_dynamic_filter_pushdown = true;
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));

        let child_left_schema = Arc::new(Schema::new(vec![
            Field::new("child_left_payload", DataType::Int32, false),
            Field::new("child_key", DataType::Int32, false),
            Field::new("child_left_extra", DataType::Int32, false),
        ]));
        let child_right_schema = Arc::new(Schema::new(vec![
            Field::new("child_right_payload", DataType::Int32, false),
            Field::new("child_right_key", DataType::Int32, false),
            Field::new("child_right_extra", DataType::Int32, false),
        ]));
        let parent_left_schema = Arc::new(Schema::new(vec![
            Field::new("parent_payload", DataType::Int32, false),
            Field::new("parent_key", DataType::Int32, false),
            Field::new("parent_extra", DataType::Int32, false),
        ]));

        let child_left: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[
                vec![build_table_i32(
                    ("child_left_payload", &vec![10]),
                    ("child_key", &vec![0]),
                    ("child_left_extra", &vec![100]),
                )],
                vec![build_table_i32(
                    ("child_left_payload", &vec![11]),
                    ("child_key", &vec![1]),
                    ("child_left_extra", &vec![101]),
                )],
                vec![build_table_i32(
                    ("child_left_payload", &vec![12]),
                    ("child_key", &vec![2]),
                    ("child_left_extra", &vec![102]),
                )],
                vec![build_table_i32(
                    ("child_left_payload", &vec![13]),
                    ("child_key", &vec![3]),
                    ("child_left_extra", &vec![103]),
                )],
            ],
            Arc::clone(&child_left_schema),
            None,
        )?;
        let child_right: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[
                vec![build_table_i32(
                    ("child_right_payload", &vec![20]),
                    ("child_right_key", &vec![0]),
                    ("child_right_extra", &vec![200]),
                )],
                vec![build_table_i32(
                    ("child_right_payload", &vec![21]),
                    ("child_right_key", &vec![1]),
                    ("child_right_extra", &vec![201]),
                )],
                vec![build_table_i32(
                    ("child_right_payload", &vec![22]),
                    ("child_right_key", &vec![2]),
                    ("child_right_extra", &vec![202]),
                )],
                vec![build_table_i32(
                    ("child_right_payload", &vec![23]),
                    ("child_right_key", &vec![3]),
                    ("child_right_extra", &vec![203]),
                )],
            ],
            Arc::clone(&child_right_schema),
            None,
        )?;
        let parent_left: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[
                vec![build_table_i32(
                    ("parent_payload", &vec![30]),
                    ("parent_key", &vec![0]),
                    ("parent_extra", &vec![300]),
                )],
                vec![RecordBatch::new_empty(Arc::clone(&parent_left_schema))],
                vec![build_table_i32(
                    ("parent_payload", &vec![32]),
                    ("parent_key", &vec![2]),
                    ("parent_extra", &vec![302]),
                )],
                vec![RecordBatch::new_empty(Arc::clone(&parent_left_schema))],
            ],
            Arc::clone(&parent_left_schema),
            None,
        )?;

        let child_on = vec![(
            Arc::new(Column::new_with_schema("child_key", &child_left_schema)?) as _,
            Arc::new(Column::new_with_schema(
                "child_right_key",
                &child_right_schema,
            )?) as _,
        )];
        let (child_join, _child_dynamic_filter) = hash_join_with_dynamic_filter_and_mode(
            child_left,
            child_right,
            child_on,
            JoinType::Inner,
            PartitionMode::Partitioned,
        )?;
        let child_join: Arc<dyn ExecutionPlan> = Arc::new(child_join);

        let parent_on = vec![(
            Arc::new(Column::new_with_schema("parent_key", &parent_left_schema)?) as _,
            Arc::new(Column::new_with_schema("child_key", &child_join.schema())?) as _,
        )];
        let parent_join = HashJoinExec::try_new(
            parent_left,
            child_join,
            parent_on,
            None,
            &JoinType::RightSemi,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?;

        let batches = tokio::time::timeout(
            Duration::from_secs(5),
            crate::execution_plan::collect(Arc::new(parent_join), task_ctx),
        )
        .await
        .expect("partitioned right-semi join should not hang")?;

        assert_batches_sorted_eq!(
            [
                "+--------------------+-----------+------------------+---------------------+-----------------+-------------------+",
                "| child_left_payload | child_key | child_left_extra | child_right_payload | child_right_key | child_right_extra |",
                "+--------------------+-----------+------------------+---------------------+-----------------+-------------------+",
                "| 10                 | 0         | 100              | 20                  | 0               | 200               |",
                "| 12                 | 2         | 102              | 22                  | 2               | 202               |",
                "+--------------------+-----------+------------------+---------------------+-----------------+-------------------+",
            ],
            &batches
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_collect_left_dynamic_filter_completes_without_dropped_probe_partitions()
    -> Result<()> {
        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_dynamic_filter_pushdown = true;
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));

        let child_left_schema = Arc::new(Schema::new(vec![
            Field::new("child_left_payload", DataType::Int32, false),
            Field::new("child_key", DataType::Int32, false),
        ]));
        let child_right_schema = Arc::new(Schema::new(vec![
            Field::new("child_right_payload", DataType::Int32, false),
            Field::new("child_right_key", DataType::Int32, false),
        ]));
        let parent_left_schema = Arc::new(Schema::new(vec![
            Field::new("parent_payload", DataType::Int32, false),
            Field::new("parent_key", DataType::Int32, false),
        ]));
        let table = |schema: &SchemaRef, payload: i32, key: i32| {
            RecordBatch::try_new(
                Arc::clone(schema),
                vec![
                    Arc::new(Int32Array::from(vec![payload])),
                    Arc::new(Int32Array::from(vec![key])),
                ],
            )
        };

        let child_left: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[vec![RecordBatch::try_new(
                Arc::clone(&child_left_schema),
                vec![
                    Arc::new(Int32Array::from(vec![10, 11, 12, 13])),
                    Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                ],
            )?]],
            Arc::clone(&child_left_schema),
            None,
        )?;
        let child_right: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[
                vec![table(&child_right_schema, 20, 0)?],
                vec![table(&child_right_schema, 21, 1)?],
                vec![table(&child_right_schema, 22, 2)?],
                vec![table(&child_right_schema, 23, 3)?],
            ],
            Arc::clone(&child_right_schema),
            None,
        )?;
        let parent_left: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[
                vec![table(&parent_left_schema, 30, 0)?],
                vec![RecordBatch::new_empty(Arc::clone(&parent_left_schema))],
                vec![table(&parent_left_schema, 32, 2)?],
                vec![RecordBatch::new_empty(Arc::clone(&parent_left_schema))],
            ],
            Arc::clone(&parent_left_schema),
            None,
        )?;

        let child_on = vec![(
            Arc::new(Column::new_with_schema("child_key", &child_left_schema)?) as _,
            Arc::new(Column::new_with_schema(
                "child_right_key",
                &child_right_schema,
            )?) as _,
        )];
        let (child_join, child_dynamic_filter) = hash_join_with_dynamic_filter_and_mode(
            child_left,
            child_right,
            child_on,
            JoinType::Inner,
            PartitionMode::CollectLeft,
        )?;
        let child_join: Arc<dyn ExecutionPlan> = Arc::new(child_join);

        let parent_on = vec![(
            Arc::new(Column::new_with_schema("parent_key", &parent_left_schema)?) as _,
            Arc::new(Column::new_with_schema("child_key", &child_join.schema())?) as _,
        )];
        let parent_join = HashJoinExec::try_new(
            parent_left,
            child_join,
            parent_on,
            None,
            &JoinType::RightSemi,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?;

        // Parent partitions 1 and 3 have empty build sides, so they drop their
        // probe partitions of the child join without polling them.
        let batches = tokio::time::timeout(
            Duration::from_secs(5),
            crate::execution_plan::collect(Arc::new(parent_join), task_ctx),
        )
        .await
        .expect("collect-left join under a partitioned join should not hang")?;
        child_dynamic_filter.wait_complete().await;

        assert_batches_sorted_eq!(
            [
                "+--------------------+-----------+---------------------+-----------------+",
                "| child_left_payload | child_key | child_right_payload | child_right_key |",
                "+--------------------+-----------+---------------------+-----------------+",
                "| 10                 | 0         | 20                  | 0               |",
                "| 12                 | 2         | 22                  | 2               |",
                "+--------------------+-----------+---------------------+-----------------+",
            ],
            &batches
        );

        Ok(())
    }

    /// A few keys in buffers with room for many, as an operator below leaves them
    /// for each batch it fills, are a short list still.
    #[tokio::test]
    async fn a_short_list_in_large_buffers_is_an_in_list() -> Result<()> {
        let limit = SessionConfig::default()
            .options()
            .optimizer
            .hash_join_inlist_pushdown_max_size;
        let mut keys = Int32Array::builder(limit);
        keys.append_slice(&[4, 6, 6_000_000]);
        let keys: ArrayRef = Arc::new(keys.finish());
        assert!(keys.get_array_memory_size() > limit);
        let schema = Schema::new(vec![Field::new("b1", DataType::Int32, false)]);
        let left = RecordBatch::try_new(Arc::new(schema), vec![keys])?;
        let right = build_table(
            ("a2", &vec![10, 20, 30]),
            ("b1", &vec![4, 5, 6]),
            ("c2", &vec![70, 80, 90]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
        )];
        let left =
            TestMemoryExec::try_new_exec(&[vec![left.clone()]], left.schema(), None)?;
        let (join, dynamic_filter) =
            hash_join_with_dynamic_filter(left, right, on, JoinType::Inner)?;
        let batches =
            common::collect(join.execute(0, Arc::new(TaskContext::default()))?).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        let filter = dynamic_filter.current()?.to_string();
        assert!(filter.contains("IN (SET) ([4, 6, 6000000])"), "{filter}");
        Ok(())
    }

    #[tokio::test]
    async fn test_dynamic_filter_lets_go_of_the_hash_table_once_the_probe_side_is_done()
    -> Result<()> {
        use datafusion_common::cast::as_boolean_array;
        use futures::StreamExt;

        let mut session_config = SessionConfig::default();
        let optimizer = &mut session_config.options_mut().optimizer;
        optimizer.enable_dynamic_filter_pushdown = true;
        // No IN list fits: the filter looks keys up in the hash table.
        optimizer.hash_join_inlist_pushdown_max_size = 0;
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));
        let left = build_table(
            ("a1", &vec![1, 2, 3]),
            ("b1", &vec![4, 6, 8]),
            ("c1", &vec![7, 8, 9]),
        );
        let right = build_table(
            ("a2", &vec![10, 20, 30, 40, 50]),
            ("b1", &vec![4, 5, 6, 7, 8]),
            ("c2", &vec![70, 80, 90, 100, 110]),
        );
        let probe_schema = right.schema();
        let on = vec![(
            Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("b1", &probe_schema)?) as _,
        )];
        let (join, dynamic_filter) = hash_join_with_dynamic_filter_and_mode(
            left,
            right,
            on,
            JoinType::Inner,
            PartitionMode::CollectLeft,
        )?;
        // Keys within the build side's bounds but not in it.
        let missing = RecordBatch::try_new(
            Arc::clone(&probe_schema),
            vec![
                Arc::new(Int32Array::from(vec![0, 0])),
                Arc::new(Int32Array::from(vec![5, 7])),
                Arc::new(Int32Array::from(vec![0, 0])),
            ],
        )?;
        let kept = |filter: &DynamicFilterPhysicalExpr| -> Result<usize> {
            let kept = filter
                .current()?
                .evaluate(&missing)?
                .into_array(missing.num_rows())?;
            Ok(as_boolean_array(&kept)?.true_count())
        };

        let mut stream = join.execute(0, Arc::clone(&task_ctx))?;
        let mut rows = 0;
        while let Some(batch) = stream.next().await {
            rows += batch?.num_rows();
            // While the probe side reads, the filter checks the hash table.
            assert_eq!(kept(&dynamic_filter)?, 0);
        }
        assert_eq!(rows, 3);
        drop(stream);
        // The probe side is done: the hash table is let go, and the filter, which plans
        // keep, lets every row through.
        assert_eq!(kept(&dynamic_filter)?, 2);
        Ok(())
    }

    #[tokio::test]
    async fn test_hash_join_skips_probe_on_empty_build_after_partition_bounds_report()
    -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let (left, right, on) = empty_build_with_probe_error_inputs();

        // Keep an extra consumer reference so execute() enables dynamic filter pushdown
        // and enters the WaitPartitionBoundsReport path before deciding whether to poll
        // the probe side.
        let (join, dynamic_filter) =
            hash_join_with_dynamic_filter(left, right, on, JoinType::Inner)?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;
        assert!(batches.is_empty());

        dynamic_filter.wait_complete().await;

        Ok(())
    }

    #[tokio::test]
    async fn test_perfect_hash_join_with_negative_numbers() -> Result<()> {
        let task_ctx = prepare_task_ctx(8192, true);
        let (left_schema, right_schema, on) = build_schema_and_on()?;

        let left_batch = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Int32Array::from(vec![-1, 0, 1])) as ArrayRef,
            ],
        )?;
        let left = TestMemoryExec::try_new_exec(&[vec![left_batch]], left_schema, None)?;

        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30, 40])) as ArrayRef,
                Arc::new(Int32Array::from(vec![1, -1, 0, 2])) as ArrayRef,
            ],
        )?;
        let right =
            TestMemoryExec::try_new_exec(&[vec![right_batch]], right_schema, None)?;

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "a2", "b1"]);

        assert_batches_sorted_eq!(
            [
                "+----+----+----+----+",
                "| a1 | b1 | a2 | b1 |",
                "+----+----+----+----+",
                "| 1  | -1 | 20 | -1 |",
                "| 2  | 0  | 30 | 0  |",
                "| 3  | 1  | 10 | 1  |",
                "+----+----+----+----+",
            ],
            &batches
        );

        assert_phj_used(&metrics, true);

        Ok(())
    }

    #[tokio::test]
    async fn test_perfect_hash_join_overflow_full_int64_range() -> Result<()> {
        let task_ctx = prepare_task_ctx(8192, true);
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![i64::MIN, i64::MAX]))],
        )?;
        let left = TestMemoryExec::try_new_exec(
            &[vec![batch.clone()]],
            Arc::clone(&schema),
            None,
        )?;
        let right = TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)?;
        let on: JoinOn = vec![(
            Arc::new(Column::new_with_schema("a", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("a", &right.schema())?) as _,
        )];
        let (_columns, batches, _metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 2);
        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_phj_null_equals_null_build_no_nulls_probe_has_nulls(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let (left_schema, right_schema, on) = build_schema_and_on()?;

        let left_batch = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef,
            ],
        )?;
        let left = TestMemoryExec::try_new_exec(&[vec![left_batch]], left_schema, None)?;

        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int32Array::from(vec![3, 4])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10), None])) as ArrayRef,
            ],
        )?;
        let right =
            TestMemoryExec::try_new_exec(&[vec![right_batch]], right_schema, None)?;

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNull,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "a2", "b1"]);
        assert_batches_sorted_eq!(
            [
                "+----+----+----+----+",
                "| a1 | b1 | a2 | b1 |",
                "+----+----+----+----+",
                "| 1  | 10 | 3  | 10 |",
                "+----+----+----+----+",
            ],
            &batches
        );

        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_phj_null_equals_nothing_build_probe_all_have_nulls(
        batch_size: usize,
        use_perfect_hash_join_as_possible: bool,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, use_perfect_hash_join_as_possible);
        let (left_schema, right_schema, on) = build_schema_and_on()?;

        let left_batch = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(2)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10), None])) as ArrayRef,
            ],
        )?;
        let left = TestMemoryExec::try_new_exec(&[vec![left_batch]], left_schema, None)?;

        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(3), Some(4)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10), None])) as ArrayRef,
            ],
        )?;
        let right =
            TestMemoryExec::try_new_exec(&[vec![right_batch]], right_schema, None)?;

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNothing,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "a2", "b1"]);
        assert_batches_sorted_eq!(
            [
                "+----+----+----+----+",
                "| a1 | b1 | a2 | b1 |",
                "+----+----+----+----+",
                "| 1  | 10 | 3  | 10 |",
                "+----+----+----+----+",
            ],
            &batches
        );

        assert_phj_used(&metrics, use_perfect_hash_join_as_possible);

        Ok(())
    }

    #[tokio::test]
    async fn test_phj_null_equals_null_build_have_nulls() -> Result<()> {
        let task_ctx = prepare_task_ctx(8192, true);
        let (left_schema, right_schema, on) = build_schema_and_on()?;

        let left_batch = RecordBatch::try_new(
            Arc::clone(&left_schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10), Some(20), None])) as ArrayRef,
            ],
        )?;
        let left = TestMemoryExec::try_new_exec(&[vec![left_batch]], left_schema, None)?;

        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(3), Some(4)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10), Some(30)])) as ArrayRef,
            ],
        )?;
        let right =
            TestMemoryExec::try_new_exec(&[vec![right_batch]], right_schema, None)?;

        let (columns, batches, metrics) = join_collect(
            left,
            right,
            on,
            &JoinType::Inner,
            NullEquality::NullEqualsNull,
            task_ctx,
        )
        .await?;

        assert_eq!(columns, vec!["a1", "b1", "a2", "b1"]);
        assert_batches_sorted_eq!(
            [
                "+----+----+----+----+",
                "| a1 | b1 | a2 | b1 |",
                "+----+----+----+----+",
                "| 1  | 10 | 3  | 10 |",
                "+----+----+----+----+",
            ],
            &batches
        );

        assert_phj_used(&metrics, false);

        Ok(())
    }

    /// Test null-aware anti join when probe side (right) contains NULL
    /// Expected: no rows should be output (NULL in subquery means all results are unknown)
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_anti_join_probe_null(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table (rows to potentially output)
        let left = build_table_two_cols(
            ("c1", &vec![Some(1), Some(2), Some(3), Some(4)]),
            ("dummy", &vec![Some(10), Some(20), Some(30), Some(40)]),
        );

        // Build right table (subquery with NULL)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), Some(2), Some(3), None]),
            ("dummy", &vec![Some(100), Some(200), Some(300), Some(400)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        // Create null-aware anti join
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true, // null_aware = true
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Expected: empty result (probe side has NULL, so no rows should be output)
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            ++
            ++
            ");
        }
        Ok(())
    }

    /// Builds a two-partition probe side for the cross-partition null-aware
    /// tests: partition 0 holds the only NULL key, partition 1 holds none.
    fn build_two_partition_probe_with_null_in_partition_0() -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("c2", DataType::Int32, true),
            Field::new("dummy", DataType::Int32, true),
        ]));
        let partition_0 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(1), None])),
                Arc::new(Int32Array::from(vec![Some(100), Some(400)])),
            ],
        )
        .unwrap();
        let partition_1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(2)])),
                Arc::new(Int32Array::from(vec![Some(200)])),
            ],
        )
        .unwrap();
        TestMemoryExec::try_new_exec(
            &[vec![partition_0], vec![partition_1]],
            schema,
            None,
        )
        .unwrap()
    }

    /// Builds the dictionary-encoded twin of
    /// [`build_two_partition_probe_with_null_in_partition_0`]: the same two
    /// probe partitions, but the join key is a dictionary and partition 0's
    /// NULL exists only logically.
    ///
    /// Every dictionary key is a physically valid index; one of them points at
    /// a NULL dictionary value. The array therefore reports
    /// `null_count() == 0` while `logical_null_count() > 0`, which is the case
    /// that a physical-NULL check silently misses.
    fn build_two_partition_dict_probe_with_logical_null_in_partition_0()
    -> Arc<dyn ExecutionPlan> {
        let dict_type =
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int32));
        let schema = Arc::new(Schema::new(vec![
            Field::new("c2", dict_type, true),
            Field::new("dummy", DataType::Int32, true),
        ]));

        // Dictionary values: [1, NULL]; keys: [0, 1] => logical [1, NULL].
        let with_logical_null: ArrayRef = Arc::new(DictionaryArray::new(
            Int32Array::from(vec![0, 1]),
            Arc::new(Int32Array::from(vec![Some(1), None])),
        ));
        assert_eq!(
            with_logical_null.null_count(),
            0,
            "the probe NULL must be logical only, or this test stops covering \
             the logical_null_count path"
        );
        assert!(
            with_logical_null.logical_null_count() > 0,
            "the probe key must carry a logical NULL"
        );

        let partition_0 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                with_logical_null,
                Arc::new(Int32Array::from(vec![Some(100), Some(400)])),
            ],
        )
        .unwrap();

        // Dictionary values: [2]; keys: [0] => logical [2], no NULL anywhere.
        let partition_1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(DictionaryArray::new(
                    Int32Array::from(vec![0]),
                    Arc::new(Int32Array::from(vec![Some(2)])),
                )),
                Arc::new(Int32Array::from(vec![Some(200)])),
            ],
        )
        .unwrap();

        TestMemoryExec::try_new_exec(
            &[vec![partition_0], vec![partition_1]],
            schema,
            None,
        )
        .unwrap()
    }

    /// Drains the probe partitions of `join` one after another in the given
    /// order and returns everything they emitted.
    async fn collect_partitions_in_order(
        join: &HashJoinExec,
        order: &[usize],
        task_ctx: &Arc<TaskContext>,
    ) -> Result<Vec<RecordBatch>> {
        let mut batches = vec![];
        for &partition in order {
            let stream = join.execute(partition, Arc::clone(task_ctx))?;
            batches.extend(common::collect(stream).await?);
        }
        Ok(batches)
    }

    /// A NULL probe key silences a null-aware anti join even when the
    /// partition that saw it is not the one emitting the final build rows.
    ///
    /// `CollectLeft` with several probe partitions is what the planner
    /// produces for `NOT IN`, and only the last partition to finish emits the
    /// build rows, reading what its siblings recorded. Both finishing orders
    /// must produce no rows.
    ///
    /// These partitions are drained sequentially, so this covers the
    /// cross-partition plumbing, not the concurrent race that motivated
    /// [`ProbeCompletion`]. The interleavings are model-checked in
    /// `probe_completion::loom_tests` instead.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_anti_join_probe_null_in_other_partition(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        for order in [[0, 1], [1, 0]] {
            let left = build_table_two_cols(
                ("c1", &vec![Some(1), Some(2), Some(3), Some(4)]),
                ("dummy", &vec![Some(10), Some(20), Some(30), Some(40)]),
            );
            let right = build_two_partition_probe_with_null_in_partition_0();

            let on = vec![(
                Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
            )];

            let join = HashJoinExec::try_new(
                left,
                right,
                on,
                None,
                &JoinType::LeftAnti,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                true, // null_aware = true
            )?;

            let batches = collect_partitions_in_order(&join, &order, &task_ctx).await?;
            let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(
                rows, 0,
                "probe order {order:?} emitted rows although a probe partition saw NULL"
            );
        }
        Ok(())
    }

    /// The dictionary counterpart of
    /// [`test_null_aware_anti_join_probe_null_in_other_partition`], where the
    /// silencing probe NULL exists only logically.
    ///
    /// A dictionary key that points at a NULL dictionary value has
    /// `null_count() == 0`, so only the `logical_null_count()` check in
    /// `NotInProbe::before_lookup` records it. This pins that check to the
    /// cross-partition summary: the partition holding the logical NULL is not
    /// the one that emits the build rows, in either drain order.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_anti_join_probe_logical_null_in_other_partition(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        for order in [[0, 1], [1, 0]] {
            // Build keys are dictionary-encoded too, and NULL-free.
            let left = build_table_dict_key(
                "c1",
                vec![Some(1), Some(2), Some(3), Some(4)],
                vec![0, 1, 2, 3],
                "dummy",
                vec![Some(10), Some(20), Some(30), Some(40)],
            );
            let right = build_two_partition_dict_probe_with_logical_null_in_partition_0();

            let on = vec![(
                Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
            )];

            let join = HashJoinExec::try_new(
                left,
                right,
                on,
                None,
                &JoinType::LeftAnti,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                true, // null_aware = true
            )?;

            let batches = collect_partitions_in_order(&join, &order, &task_ctx).await?;
            let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(
                rows, 0,
                "probe order {order:?} emitted rows although a probe partition saw a logical NULL"
            );
        }
        Ok(())
    }

    /// The null-aware mark join counterpart of
    /// [`test_null_aware_anti_join_probe_null_in_other_partition`]: an
    /// unmatched build row must get an UNKNOWN (NULL) mark when the NULL probe
    /// key was seen by a sibling partition, whichever partition finishes last.
    ///
    /// Sequentially drained, with the same caveat as that test.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_probe_null_in_other_partition(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        for order in [[0, 1], [1, 0]] {
            let left = build_table_two_cols(
                ("c1", &vec![Some(1), Some(4)]),
                ("dummy", &vec![Some(10), Some(40)]),
            );
            let right = build_two_partition_probe_with_null_in_partition_0();

            let on = vec![(
                Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
            )];

            let join = HashJoinExec::try_new(
                left,
                right,
                on,
                None,
                &JoinType::LeftMark,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                true, // null_aware = true
            )?;

            let batches = collect_partitions_in_order(&join, &order, &task_ctx).await?;

            // c1=1 matches probe row 1 (mark true); c1=4 is unmatched and the
            // probe side had a NULL, so its mark is UNKNOWN.
            allow_duplicates! {
                assert_snapshot!(batches_to_sort_string(&batches), @r"
                +----+-------+------+
                | c1 | dummy | mark |
                +----+-------+------+
                | 1  | 10    | true |
                | 4  | 40    |      |
                +----+-------+------+
                ");
            }
        }
        Ok(())
    }

    /// The dictionary counterpart of
    /// [`test_null_aware_left_mark_probe_null_in_other_partition`], where the
    /// probe NULL exists in a dictionary value instead of the key bitmap.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_probe_logical_null_in_other_partition(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        for order in [[0, 1], [1, 0]] {
            let left = build_table_dict_key(
                "c1",
                vec![Some(1), Some(4)],
                vec![0, 1],
                "dummy",
                vec![Some(10), Some(40)],
            );
            let right = build_two_partition_dict_probe_with_logical_null_in_partition_0();

            let on = vec![(
                Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
            )];

            let join = HashJoinExec::try_new(
                left,
                right,
                on,
                None,
                &JoinType::LeftMark,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                true,
            )?;

            let batches = collect_partitions_in_order(&join, &order, &task_ctx).await?;

            allow_duplicates! {
                assert_snapshot!(batches_to_sort_string(&batches), @r"
                +----+-------+------+
                | c1 | dummy | mark |
                +----+-------+------+
                | 1  | 10    | true |
                | 4  | 40    |      |
                +----+-------+------+
                ");
            }
        }
        Ok(())
    }

    /// Test null-aware anti join when build side (left) contains NULL keys
    /// Expected: rows with NULL keys should not be output
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_anti_join_build_null(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table with NULL key (this row should not be output)
        let left = build_table_two_cols(
            ("c1", &vec![Some(1), Some(4), None]),
            ("dummy", &vec![Some(10), Some(40), Some(0)]),
        );

        // Build right table (no NULL, so probe-side check passes)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), Some(2), Some(3)]),
            ("dummy", &vec![Some(100), Some(200), Some(300)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        // Create null-aware anti join
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true, // null_aware = true
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Expected: only c1=4 (not c1=1 which matches, not c1=NULL)
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c1 | dummy |
            +----+-------+
            | 4  | 40    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// Test null-aware anti join with no NULLs (should work like regular anti join)
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_anti_join_no_nulls(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table (no NULLs)
        let left = build_table_two_cols(
            ("c1", &vec![Some(1), Some(2), Some(4), Some(5)]),
            ("dummy", &vec![Some(10), Some(20), Some(40), Some(50)]),
        );

        // Build right table (no NULLs)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), Some(2), Some(3)]),
            ("dummy", &vec![Some(100), Some(200), Some(300)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        // Create null-aware anti join
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true, // null_aware = true
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Expected: c1=4 and c1=5 (they don't match anything in right)
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c1 | dummy |
            +----+-------+
            | 4  | 40    |
            | 5  | 50    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// Test null-aware RightAnti when build side (subquery) contains NULL
    /// Expected: no rows should be output
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_anti_build_null(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table (subquery with NULL)
        let left = build_table_two_cols(
            ("c1", &vec![Some(1), Some(2), Some(3), None]),
            ("dummy", &vec![Some(100), Some(200), Some(300), Some(400)]),
        );

        // Build right table (outer rows to potentially output)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), Some(2), Some(3), Some(4)]),
            ("dummy", &vec![Some(10), Some(20), Some(30), Some(40)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            ++
            ++
            ");
        }
        Ok(())
    }

    /// Test null-aware RightAnti when probe side (outer) contains NULL keys
    /// Expected: rows with NULL keys should not be output
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_anti_probe_null(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table (subquery, no NULL)
        let left = build_table_two_cols(
            ("c1", &vec![Some(1), Some(2), Some(3)]),
            ("dummy", &vec![Some(100), Some(200), Some(300)]),
        );

        // Build right table with NULL key (this row should not be output)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), Some(4), None]),
            ("dummy", &vec![Some(10), Some(40), Some(0)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Expected: only c2=4 (not c2=1 which matches, not c2=NULL)
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c2 | dummy |
            +----+-------+
            | 4  | 40    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// Test null-aware RightAnti with no NULLs (should work like regular RightAnti)
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_anti_no_nulls(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table (subquery, no NULLs)
        let left = build_table_two_cols(
            ("c1", &vec![Some(1), Some(2), Some(3)]),
            ("dummy", &vec![Some(100), Some(200), Some(300)]),
        );

        // Build right table (outer, no NULLs)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), Some(2), Some(4), Some(5)]),
            ("dummy", &vec![Some(10), Some(20), Some(40), Some(50)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Expected: c2=4 and c2=5 (they don't match anything in left)
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c2 | dummy |
            +----+-------+
            | 4  | 40    |
            | 5  | 50    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// Test null-aware RightAnti when build side (subquery) is empty
    /// Expected: all outer rows should be output, including NULL keys
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_anti_empty_build(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Build left table (empty subquery)
        let left = build_table_two_cols(("c1", &vec![]), ("dummy", &vec![]));

        // Build right table (outer)
        let right = build_table_two_cols(
            ("c2", &vec![Some(1), None, Some(4)]),
            ("dummy", &vec![Some(10), Some(0), Some(40)]),
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c2 | dummy |
            +----+-------+
            |    | 0     |
            | 1  | 10    |
            | 4  | 40    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// Null-aware RightAnti must treat dictionary keys that point at a null
    /// dictionary value as build-side NULLs, even when the key bitmap has no
    /// physical nulls (`null_count() == 0` but `logical_null_count() > 0`).
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_anti_build_logical_null(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        // Dictionary values: [1, NULL, 2]; keys: [0, 1, 2] => logical [1, NULL, 2]
        let left = build_table_dict_key(
            "c1",
            vec![Some(1), None, Some(2)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(100), Some(200), Some(300)],
        );
        let left_key = left
            .execute(0, Arc::clone(&task_ctx))?
            .next()
            .await
            .unwrap()?;
        assert_eq!(left_key.column(0).null_count(), 0);
        assert_eq!(left_key.column(0).logical_null_count(), 1);

        let right = build_table_dict_key(
            "c2",
            vec![Some(1), Some(2), Some(3), Some(4)],
            vec![0, 1, 2, 3],
            "dummy",
            vec![Some(10), Some(20), Some(30), Some(40)],
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            ++
            ++
            ");
        }
        Ok(())
    }

    /// Regression test for a `NullEqualsNull` join whose build-side join key is
    /// a dictionary with NULL stored in the dictionary *values*.
    ///
    /// Such a key is only logically NULL: `null_count() == 0` because the key
    /// bitmap has no physical nulls, but `logical_null_count() > 0`. The hash
    /// join must still treat it as a NULL key in two places:
    ///
    /// 1. The build side must not be turned into an `ArrayMap` (perfect hash
    ///    join), which only supports plain integer keys. Bounds are collected
    ///    for the dynamic filter regardless of key type, so the `ArrayMap`
    ///    path must check the key type itself instead of inferring it from
    ///    the presence of bounds; otherwise the build fails with
    ///    `Unsupported type for ArrayMap`.
    /// 2. The dynamic filter pushed to the probe side must be widened with
    ///    `c2 IS NULL OR ...`, so the probe row with a NULL key still reaches
    ///    the join and null-matches the build NULL. Without it the filter
    ///    `c2 >= 1 AND c2 <= 2 AND c2 IN (...)` evaluates to NULL for that
    ///    row and silently drops it.
    ///
    /// Setup: build keys `[1, NULL, 2]`, probe keys `[1, NULL, 4]`, inner join
    /// with a `FilterExec` consuming the join's dynamic filter on the probe side.
    /// Expected output: the `1 = 1` row and the `NULL = NULL` row.
    #[tokio::test]
    async fn test_null_equal_dynamic_filter_keeps_probe_nulls_for_build_logical_null()
    -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());

        // Dictionary values: [1, NULL, 2]; keys: [0, 1, 2] => logical [1, NULL, 2]
        let left = build_table_dict_key(
            "c1",
            vec![Some(1), None, Some(2)],
            vec![0, 1, 2],
            "d1",
            vec![Some(100), Some(200), Some(300)],
        );
        let left_key = left
            .execute(0, Arc::clone(&task_ctx))?
            .next()
            .await
            .unwrap()?;
        assert_eq!(left_key.column(0).null_count(), 0);
        assert_eq!(left_key.column(0).logical_null_count(), 1);

        // Dictionary values: [1, NULL, 4]; keys: [0, 1, 2] => logical [1, NULL, 4]
        let right = build_table_dict_key(
            "c2",
            vec![Some(1), None, Some(4)],
            vec![0, 1, 2],
            "d2",
            vec![Some(10), Some(20), Some(40)],
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        // Wire the join's dynamic filter into a FilterExec over the probe side so
        // that the filter is actually built (bounds are only collected when the
        // probe subtree contains a consumer) and applied to the probe rows.
        let dynamic_filter = HashJoinExec::create_dynamic_filter(&on);
        let consumer: Arc<dyn PhysicalExpr> = Arc::clone(&dynamic_filter) as _;
        let right = Arc::new(FilterExecBuilder::new(consumer, right).build()?);
        let mut join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNull,
            false,
        )?;
        join.dynamic_filter = Some(HashJoinExecDynamicFilter {
            filter: Arc::clone(&dynamic_filter),
            build_accumulator: OnceLock::new(),
        });

        // (1) Building the hash table must not fail on the dictionary key.
        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // (2) The build-side logical NULL must widen the pushed filter with
        // `IS NULL`, because the join is NullEqualsNull.
        dynamic_filter.wait_complete().await;
        let filter = dynamic_filter.current()?.to_string();
        assert!(
            filter.contains("c2@0 IS NULL OR"),
            "expected an IS NULL disjunct in the pushed filter, got: {filter}"
        );

        // The NULL-NULL row (d1 = 200, d2 = 20) is only produced if the probe
        // NULL survived the pushed filter.
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-----+----+----+
            | c1 | d1  | c2 | d2 |
            +----+-----+----+----+
            |    | 200 |    | 20 |
            | 1  | 100 | 1  | 10 |
            +----+-----+----+----+
            ");
        }
        Ok(())
    }

    /// The [`PartitionMode::Partitioned`] counterpart of
    /// [`test_null_equal_dynamic_filter_keeps_probe_nulls_for_build_logical_null`].
    ///
    /// Here the build-side logical NULL lives in exactly one build partition, so
    /// the `keys_have_null` flag has to survive the per-partition aggregation in
    /// `build_partitioned_filter` and widen the *routed* filter as a whole: the
    /// probe NULL is routed to a single `CASE` branch, and OR-ing `IS NULL` into
    /// that one branch would still drop it for every other route.
    #[tokio::test]
    async fn test_partitioned_null_equal_dynamic_filter_keeps_probe_nulls_for_build_logical_null()
    -> Result<()> {
        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_dynamic_filter_pushdown = true;
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));

        let partition_count = 4;

        // Dictionary values: [1, NULL, 2]; keys: [0, 1, 2] => logical [1, NULL, 2]
        let left = build_table_dict_key(
            "c1",
            vec![Some(1), None, Some(2)],
            vec![0, 1, 2],
            "d1",
            vec![Some(100), Some(200), Some(300)],
        );
        // Dictionary values: [1, NULL, 4]; keys: [0, 1, 2] => logical [1, NULL, 4]
        let right = build_table_dict_key(
            "c2",
            vec![Some(1), None, Some(4)],
            vec![0, 1, 2],
            "d2",
            vec![Some(10), Some(20), Some(40)],
        );

        let left_key =
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as PhysicalExprRef;
        let right_key =
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as PhysicalExprRef;
        let on = vec![(Arc::clone(&left_key), Arc::clone(&right_key))];

        // Hash-repartition both sides so the join runs with real partition routing:
        // the build NULL and the probe NULL land in the same partition, and every
        // other partition reports a NULL-free build.
        let left_repartitioned: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(
                left,
                Partitioning::Hash(vec![left_key], partition_count),
            )?);
        let right_repartitioned: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(
                right,
                Partitioning::Hash(vec![Arc::clone(&right_key)], partition_count),
            )?);

        // The FilterExec sits above the repartition so each probe partition is only
        // read after the join has waited for every partition's build report, which
        // makes the finalized (routed and widened) filter the one actually applied.
        let dynamic_filter = HashJoinExec::create_dynamic_filter(&on);
        let consumer: Arc<dyn PhysicalExpr> = Arc::clone(&dynamic_filter) as _;
        let right_filtered: Arc<dyn ExecutionPlan> =
            Arc::new(FilterExecBuilder::new(consumer, right_repartitioned).build()?);

        let mut join = HashJoinExec::try_new(
            left_repartitioned,
            right_filtered,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNull,
            false,
        )?;
        join.dynamic_filter = Some(HashJoinExecDynamicFilter {
            filter: Arc::clone(&dynamic_filter),
            build_accumulator: OnceLock::new(),
        });

        let batches = crate::execution_plan::collect(Arc::new(join), task_ctx).await?;

        dynamic_filter.wait_complete().await;
        let filter = dynamic_filter.current()?.to_string();
        // The aggregated build-side NULL must widen the whole merged filter once,
        // at the top: `c2 IS NULL OR <membership over every partition>`.
        assert!(
            filter.starts_with("c2@0 IS NULL OR"),
            "expected the IS NULL disjunct to wrap the whole routed filter, got: {filter}"
        );

        // The NULL-NULL row (d1 = 200, d2 = 20) is only produced if the probe
        // NULL survived the pushed filter on its route.
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-----+----+----+
            | c1 | d1  | c2 | d2 |
            +----+-----+----+----+
            |    | 200 |    | 20 |
            | 1  | 100 | 1  | 10 |
            +----+-----+----+----+
            ");
        }
        Ok(())
    }

    /// Null-aware RightAnti must drop outer rows whose dictionary key is only
    /// logically NULL (key points at a null dictionary value).
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_anti_probe_logical_null(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let left = build_table_dict_key(
            "c1",
            vec![Some(1), Some(2), Some(3)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(100), Some(200), Some(300)],
        );

        // Dictionary values: [1, NULL, 4]; keys: [0, 1, 2] => logical [1, NULL, 4]
        let right = build_table_dict_key(
            "c2",
            vec![Some(1), None, Some(4)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(10), Some(0), Some(40)],
        );
        let right_key = right
            .execute(0, Arc::clone(&task_ctx))?
            .next()
            .await
            .unwrap()?;
        assert_eq!(right_key.column(0).null_count(), 0);
        assert_eq!(right_key.column(0).logical_null_count(), 1);

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Expected: only c2=4 (not c2=1 which matches, not logically NULL c2)
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c2 | dummy |
            +----+-------+
            | 4  | 40    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// Test that null_aware validation rejects non-LeftAnti join types
    #[tokio::test]
    async fn test_null_aware_validation_wrong_join_type() {
        let left =
            build_table_two_cols(("c1", &vec![Some(1)]), ("dummy", &vec![Some(10)]));
        let right =
            build_table_two_cols(("c2", &vec![Some(1)]), ("dummy", &vec![Some(100)]));

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema()).unwrap()) as _,
        )];

        // Try to create null-aware Inner join (should fail)
        let result = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true, // null_aware = true (invalid for Inner join)
        );

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains(
            "null_aware can only be true for LeftAnti joins and RightAnti joins"
        ));
    }

    /// Test that null_aware RightAnti rejects Partitioned mode
    #[tokio::test]
    async fn test_null_aware_validation_right_anti_partitioned() {
        let left =
            build_table_two_cols(("c1", &vec![Some(1)]), ("dummy", &vec![Some(10)]));
        let right =
            build_table_two_cols(("c2", &vec![Some(1)]), ("dummy", &vec![Some(100)]));

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema()).unwrap()) as _,
        )];

        let result = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightAnti,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            true,
        );

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains(
            "null_aware can only be true for LeftAnti joins and RightAnti joins"
        ));
    }

    /// An uncorrelated null-aware `LeftAnti` must reject
    /// `PartitionMode::Partitioned` just like the correlated forms do.
    ///
    /// `LeftAnti` emits build rows in the final stage, and the "a probe
    /// partition saw a NULL `NOT IN` key" flag lives on the build data
    /// (`JoinLeftData::probe_completion`). In `Partitioned` mode every output
    /// partition builds its own build side, so a NULL probe key, hashed to a
    /// single partition, would only silence that partition's build rows while
    /// the others still emitted their unmatched ones.
    #[tokio::test]
    async fn test_null_aware_validation_left_anti_partitioned() {
        let left =
            build_table_two_cols(("c1", &vec![Some(1)]), ("dummy", &vec![Some(10)]));
        let right =
            build_table_two_cols(("c2", &vec![Some(1)]), ("dummy", &vec![Some(100)]));

        // A single join key and no filter, so this is the uncorrelated
        // `LeftAnti` form, which the partition-mode check used to let through.
        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema()).unwrap()) as _,
        )];

        let err = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            true,
        )
        .expect_err("null_aware LeftAnti must reject PartitionMode::Partitioned");

        assert!(
            err.to_string()
                .contains("null_aware joins require PartitionMode::CollectLeft"),
            "{err}"
        );
    }

    /// A null-aware join for a scalar `NOT IN` on `on[0]`, correlated by any
    /// keys after it: it states one `NOT IN` value key, which a multi-key
    /// join must.
    fn try_new_scalar_not_in(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: JoinOn,
        filter: Option<JoinFilter>,
        join_type: JoinType,
        partition_mode: PartitionMode,
    ) -> Result<HashJoinExec> {
        HashJoinExecBuilder::new(left, right, on, join_type)
            .with_filter(filter)
            .with_partition_mode(partition_mode)
            .with_null_aware(true)
            .with_null_aware_value_keys(1)
            .build()
    }

    /// Test that null_aware validation rejects PartitionMode::Partitioned (must be CollectLeft).
    #[tokio::test]
    async fn test_null_aware_validation_partitioned() {
        let left = build_table(("a", &vec![1]), ("b", &vec![2]), ("c", &vec![3]));
        let right = build_table(("x", &vec![1]), ("y", &vec![2]), ("z", &vec![3]));

        let on = vec![
            (
                Arc::new(Column::new_with_schema("a", &left.schema()).unwrap()) as _,
                Arc::new(Column::new_with_schema("x", &right.schema()).unwrap()) as _,
            ),
            (
                Arc::new(Column::new_with_schema("b", &left.schema()).unwrap()) as _,
                Arc::new(Column::new_with_schema("y", &right.schema()).unwrap()) as _,
            ),
        ];

        // A correlated (multi-key) LeftMark requires CollectLeft.
        let result = try_new_scalar_not_in(
            left,
            right,
            on,
            None,
            JoinType::LeftMark,
            PartitionMode::Partitioned,
        );

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("null_aware joins require PartitionMode::CollectLeft")
        );
    }

    /// A correlated null-aware anti join, with more than one key or a join
    /// filter (a decorrelated correlated `NOT IN`), is accepted both as
    /// `LeftAnti` and as the `RightAnti` that `JoinSelection` swaps it into.
    #[rstest]
    #[case::right_anti_multi_key(JoinType::RightAnti, true, false)]
    #[case::right_anti_filter(JoinType::RightAnti, false, true)]
    #[case::left_anti_filter(JoinType::LeftAnti, false, true)]
    fn test_null_aware_correlated_anti_join_accepted(
        #[case] join_type: JoinType,
        #[case] multi_key: bool,
        #[case] with_filter: bool,
    ) -> Result<()> {
        let left =
            build_table_two_cols(("c1", &vec![Some(1)]), ("dummy", &vec![Some(10)]));
        let right =
            build_table_two_cols(("c2", &vec![Some(1)]), ("dummy", &vec![Some(100)]));
        let key = |l: &str, r: &str| -> Result<(PhysicalExprRef, PhysicalExprRef)> {
            Ok((
                Arc::new(Column::new_with_schema(l, &left.schema())?) as _,
                Arc::new(Column::new_with_schema(r, &right.schema())?) as _,
            ))
        };
        let mut on = vec![key("c1", "c2")?];
        if multi_key {
            on.push(key("dummy", "dummy")?);
        }
        let join = try_new_scalar_not_in(
            Arc::clone(&left),
            Arc::clone(&right),
            on,
            with_filter.then(prepare_join_filter),
            join_type,
            PartitionMode::CollectLeft,
        )?;
        let scope = NotInScope::Correlated { value_keys: 1 };
        let expected = match join_type {
            JoinType::RightAnti => NotIn::ProbeRows {
                scope,
                output: NotInOutput::Rows,
            },
            _ => NotIn::BuildRows {
                scope,
                output: NotInOutput::Rows,
            },
        };
        assert_eq!(join.not_in()?, Some(expected));
        Ok(())
    }

    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_anti_probe_logical_null(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let left = build_table_dict_key(
            "c1",
            vec![Some(1), Some(2), Some(3)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(100), Some(200), Some(300)],
        );

        let right = build_table_dict_key(
            "c2",
            vec![Some(1), None, Some(4)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(10), Some(0), Some(40)],
        );
        let right_key = right
            .execute(0, Arc::clone(&task_ctx))?
            .next()
            .await
            .unwrap()?;
        assert_eq!(right_key.column(0).null_count(), 0);
        assert_eq!(right_key.column(0).logical_null_count(), 1);

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            ++
            ++
            ");
        }
        Ok(())
    }

    /// The build side counterpart of
    /// [`test_null_aware_left_anti_probe_logical_null`]: `NULL NOT IN (5, 6)`
    /// is UNKNOWN, so the build row whose key points at a NULL dictionary
    /// value is dropped.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_anti_build_logical_null(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let left = build_table_dict_key(
            "c1",
            vec![Some(1), None, Some(2)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(10), Some(0), Some(20)],
        );
        let left_key = left
            .execute(0, Arc::clone(&task_ctx))?
            .next()
            .await
            .unwrap()?;
        assert_eq!(left_key.column(0).null_count(), 0);
        assert_eq!(left_key.column(0).logical_null_count(), 1);

        let right = build_table_dict_key(
            "c2",
            vec![Some(5), Some(6)],
            vec![0, 1],
            "dummy",
            vec![Some(50), Some(60)],
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+
            | c1 | dummy |
            +----+-------+
            | 1  | 10    |
            | 2  | 20    |
            +----+-------+
            ");
        }
        Ok(())
    }

    /// A dictionary key that points to a NULL dictionary value is a NULL build
    /// key even when the dictionary key bitmap itself has no NULLs.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_build_logical_null(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let left = build_table_dict_key(
            "c1",
            vec![Some(1), None, Some(4)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(10), Some(0), Some(40)],
        );
        let left_key = left
            .execute(0, Arc::clone(&task_ctx))?
            .next()
            .await
            .unwrap()?;
        assert_eq!(left_key.column(0).null_count(), 0);
        assert_eq!(left_key.column(0).logical_null_count(), 1);

        let right = build_table_dict_key(
            "c2",
            vec![Some(1), Some(2), Some(3)],
            vec![0, 1, 2],
            "dummy",
            vec![Some(100), Some(200), Some(300)],
        );

        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftMark,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-------+-------+
            | c1 | dummy | mark  |
            +----+-------+-------+
            |    | 0     |       |
            | 1  | 10    | true  |
            | 4  | 40    | false |
            +----+-------+-------+
            ");
        }
        Ok(())
    }

    fn build_single_column_table(name: &str, array: ArrayRef) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            name,
            array.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    fn nested_dictionary_array(
        leaf_values: Vec<Option<i32>>,
        inner_keys: Vec<i32>,
        outer_keys: Vec<i32>,
    ) -> ArrayRef {
        let leaf_values: ArrayRef = Arc::new(Int32Array::from(leaf_values));
        let inner_keys = Int32Array::from(inner_keys);
        let inner_values: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::new(inner_keys, leaf_values));
        Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(outer_keys),
            inner_values,
        ))
    }

    /// A nested dictionary's logical null bitmap must be computed once for the
    /// complete build key and remain indexed by the original build row.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_nested_dictionary_logical_null(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);
        let left_key = nested_dictionary_array(
            vec![Some(1), None, Some(4)],
            vec![0, 1, 2],
            vec![0, 1, 2],
        );
        assert_eq!(left_key.logical_null_count(), 1);
        let left = build_single_column_table("c1", left_key);
        let right = build_single_column_table(
            "c2",
            nested_dictionary_array(
                vec![Some(1), Some(2), Some(3)],
                vec![0, 1, 2],
                vec![0, 1, 2],
            ),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("c1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("c2", &right.schema())?) as _,
        )];
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftMark,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let batches = common::collect(join.execute(0, task_ctx)?).await?;
        let marks = batches
            .iter()
            .flat_map(|batch| batch.column(batch.num_columns() - 1).as_boolean().iter())
            .collect::<Vec<_>>();
        assert_eq!(marks, vec![Some(true), None, Some(false)]);
        Ok(())
    }

    /// Scalar correlated null-aware left mark join where only the build side's
    /// value key contains NULL.
    ///
    /// This isolates the NULL-value scope map direction of
    /// `mark_null_candidates_for_probe_batch`: NULL-valued build rows become
    /// UNKNOWN as soon as any probe row shares their correlation scope, while
    /// non-null build rows stay `true`/`false`.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_correlated_build_null_only(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let left = build_table_two_cols(
            ("id", &vec![Some(1), None, None, Some(3)]),
            ("grp", &vec![Some(1), Some(1), Some(2), Some(3)]),
        );

        let right = build_table_two_cols(
            ("id", &vec![Some(2), Some(1)]),
            ("grp", &vec![Some(1), Some(2)]),
        );

        let on = vec![
            (
                Arc::new(Column::new_with_schema("id", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("id", &right.schema())?) as _,
            ),
            (
                Arc::new(Column::new_with_schema("grp", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("grp", &right.schema())?) as _,
            ),
        ];

        let join = try_new_scalar_not_in(
            left,
            right,
            on,
            None,
            JoinType::LeftMark,
            PartitionMode::CollectLeft,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // `(NULL, 1)` and `(NULL, 2)` have non-empty correlated scopes, so
        // their marks are UNKNOWN. `(1, 1)` finds no equal value and no NULL in
        // its scope (false); `(3, 3)` has an empty correlated scope (false).
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-----+-------+
            | id | grp | mark  |
            +----+-----+-------+
            |    | 1   |       |
            |    | 2   |       |
            | 1  | 1   | false |
            | 3  | 3   | false |
            +----+-----+-------+
            ");
        }

        Ok(())
    }

    /// Scalar correlated null-aware left mark join where only the probe side's
    /// value key contains NULL.
    ///
    /// This isolates the NULL-valued-probe-row direction of
    /// `mark_null_candidates_for_probe_batch`: every unmatched build row whose
    /// correlation scope contains a NULL-valued probe row becomes UNKNOWN.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_correlated_probe_null_only(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        let left = build_table_two_cols(
            ("id", &vec![Some(1), Some(2), Some(5), Some(7)]),
            ("grp", &vec![Some(1), Some(1), Some(2), Some(3)]),
        );

        let right = build_table_two_cols(
            ("id", &vec![Some(2), None, Some(4)]),
            ("grp", &vec![Some(1), Some(1), Some(2)]),
        );

        let on = vec![
            (
                Arc::new(Column::new_with_schema("id", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("id", &right.schema())?) as _,
            ),
            (
                Arc::new(Column::new_with_schema("grp", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("grp", &right.schema())?) as _,
            ),
        ];

        let join = try_new_scalar_not_in(
            left,
            right,
            on,
            None,
            JoinType::LeftMark,
            PartitionMode::CollectLeft,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // `(1, 1)` is unmatched and its scope contains a NULL value (UNKNOWN);
        // `(2, 1)` matches (true); `(5, 2)`'s scope holds only `4` (false);
        // `(7, 3)` has an empty correlated scope (false).
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+-----+-------+
            | id | grp | mark  |
            +----+-----+-------+
            | 1  | 1   |       |
            | 2  | 1   | true  |
            | 5  | 2   | false |
            | 7  | 3   | false |
            +----+-----+-------+
            ");
        }

        Ok(())
    }

    /// `left.z > right.z` over the second column of two-column tables: the
    /// non-equality correlation of
    /// `id NOT IN (SELECT r.id FROM r WHERE r.z < l.z)`.
    fn prepare_second_column_gt_filter() -> JoinFilter {
        let column_indices = vec![
            ColumnIndex {
                index: 1,
                side: JoinSide::Left,
            },
            ColumnIndex {
                index: 1,
                side: JoinSide::Right,
            },
        ];
        let intermediate_schema = Schema::new(vec![
            Field::new("z", DataType::Int32, true),
            Field::new("z", DataType::Int32, true),
        ]);
        let filter_expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("z", 0)),
            Operator::Gt,
            Arc::new(Column::new("z", 1)),
        )) as Arc<dyn PhysicalExpr>;

        JoinFilter::new(
            filter_expression,
            column_indices,
            Arc::new(intermediate_schema),
        )
    }

    /// Build and probe sides of a null-aware join whose only correlation is
    /// the non-equality filter from [`prepare_second_column_gt_filter`].
    ///
    /// For each build row, the probe rows with a smaller `z` form its
    /// subquery result:
    /// - `(1, 10)` and `(2, 20)`: `{1, NULL}`
    /// - `(NULL, 30)`: `{1, NULL}`
    /// - `(4, 40)`: `{1, 4, NULL}`
    /// - `(NULL, 1)` and `(5, 1)`: empty
    ///
    /// The probe row `(NULL, 50)` never passes the filter.
    fn build_null_aware_filter_only_inputs()
    -> (Arc<dyn ExecutionPlan>, Arc<dyn ExecutionPlan>, JoinOn) {
        let left = build_table_two_cols(
            ("id", &vec![Some(1), Some(2), None, Some(4), None, Some(5)]),
            (
                "z",
                &vec![Some(10), Some(20), Some(30), Some(40), Some(1), Some(1)],
            ),
        );
        let right = build_table_two_cols(
            ("id", &vec![Some(1), None, Some(4), None]),
            ("z", &vec![Some(5), Some(50), Some(35), Some(2)]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("id", &left.schema()).unwrap()) as _,
            Arc::new(Column::new_with_schema("id", &right.schema()).unwrap()) as _,
        )];
        (left, right, on)
    }

    /// Null-aware `LeftAnti` with a join filter and no correlation scope keys.
    ///
    /// A NULL on either side only makes `NOT IN` UNKNOWN for the build rows
    /// where the filter keeps the NULL, so the NULLs must not remove every row.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_anti_filter_only(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);
        let (left, right, on) = build_null_aware_filter_only_inputs();

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            Some(prepare_second_column_gt_filter()),
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Only the rows with an empty subquery result are TRUE.
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+---+
            | id | z |
            +----+---+
            |    | 1 |
            | 5  | 1 |
            +----+---+
            ");
        }

        Ok(())
    }

    /// Null-aware `LeftMark` with a join filter and no correlation scope keys.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_mark_filter_only(batch_size: usize) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);
        let (left, right, on) = build_null_aware_filter_only_inputs();

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            Some(prepare_second_column_gt_filter()),
            &JoinType::LeftMark,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // `(1, 10)` and `(4, 40)` match (true); `(2, 20)` and `(NULL, 30)`
        // keep the NULL probe row (UNKNOWN); `(NULL, 1)` and `(5, 1)` have an
        // empty subquery result (false).
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+-------+
            | id | z  | mark  |
            +----+----+-------+
            |    | 1  | false |
            |    | 30 |       |
            | 1  | 10 | true  |
            | 2  | 20 |       |
            | 4  | 40 | true  |
            | 5  | 1  | false |
            +----+----+-------+
            ");
        }

        Ok(())
    }

    /// A null-aware `LeftMark` swapped into a `RightMark`, which builds the
    /// subquery and marks the outer rows as they stream, gives every outer row
    /// the same mark: uncorrelated (NULLs on either side, an empty or all-NULL
    /// subquery), correlated by a scope key, and correlated by a filter only.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_right_mark_matches_left_mark(
        batch_size: usize,
    ) -> Result<()> {
        let outer = || {
            build_table_two_cols(
                (
                    "id",
                    &vec![Some(1), Some(2), None, Some(4), None, Some(5), Some(2)],
                ),
                (
                    "z",
                    &vec![
                        Some(10),
                        Some(20),
                        Some(30),
                        Some(40),
                        Some(1),
                        Some(1),
                        Some(3),
                    ],
                ),
            )
        };
        let subqueries = [
            (vec![Some(1), Some(4)], vec![Some(10), Some(40)]),
            (
                vec![Some(1), None, Some(4)],
                vec![Some(5), Some(50), Some(35)],
            ),
            (vec![], vec![]),
            (vec![None, None], vec![Some(20), Some(1)]),
            (
                vec![Some(2), None, Some(7)],
                vec![Some(20), Some(30), Some(3)],
            ),
        ];
        for (ids, zs) in subqueries {
            let subquery = || build_table_two_cols(("id", &ids), ("z", &zs));
            let key = |left: &Arc<dyn ExecutionPlan>,
                       right: &Arc<dyn ExecutionPlan>,
                       name: &str|
             -> Result<(PhysicalExprRef, PhysicalExprRef)> {
                Ok((
                    Arc::new(Column::new_with_schema(name, &left.schema())?) as _,
                    Arc::new(Column::new_with_schema(name, &right.schema())?) as _,
                ))
            };
            let (left, right) = (outer(), subquery());
            let shapes: Vec<(JoinOn, Option<JoinFilter>, usize)> = vec![
                (vec![key(&left, &right, "id")?], None, 1),
                (
                    vec![key(&left, &right, "id")?, key(&left, &right, "z")?],
                    None,
                    1,
                ),
                (
                    vec![key(&left, &right, "id")?],
                    Some(prepare_second_column_gt_filter()),
                    1,
                ),
            ];
            for (on, filter, value_keys) in shapes {
                let left_mark =
                    HashJoinExecBuilder::new(outer(), subquery(), on, JoinType::LeftMark)
                        .with_filter(filter)
                        .with_partition_mode(PartitionMode::CollectLeft)
                        .with_null_aware(true)
                        .with_null_aware_value_keys(value_keys)
                        .build()?;
                let right_mark = left_mark.swap_inputs(PartitionMode::CollectLeft)?;
                let right_join = right_mark
                    .downcast_ref::<HashJoinExec>()
                    .expect("a hash join");
                assert_eq!(*right_join.join_type(), JoinType::RightMark);
                assert!(right_join.null_aware);

                let expected = common::collect(
                    left_mark.execute(0, prepare_task_ctx(batch_size, false))?,
                )
                .await?;
                let actual = common::collect(
                    right_mark.execute(0, prepare_task_ctx(batch_size, false))?,
                )
                .await?;
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "subquery ids {ids:?}, z {zs:?}, join {}",
                    right_join.name()
                );
            }
        }
        Ok(())
    }

    /// The value key count must name no more keys than the join has. An
    /// unset count (`0`) is a scalar `NOT IN` with a single key, and is
    /// rejected with more keys rather than guessing which of them are `NOT IN`
    /// value keys and which are correlation scope keys.
    #[test]
    fn test_null_aware_validation_value_keys() -> Result<()> {
        let left = build_table_two_cols(("a", &vec![Some(1)]), ("b", &vec![None]));
        let right = build_table_two_cols(("x", &vec![Some(1)]), ("y", &vec![Some(5)]));
        let key = |l: &str, r: &str| -> Result<(PhysicalExprRef, PhysicalExprRef)> {
            Ok((
                Arc::new(Column::new_with_schema(l, &left.schema())?) as _,
                Arc::new(Column::new_with_schema(r, &right.schema())?) as _,
            ))
        };
        let two_keys = vec![key("a", "x")?, key("b", "y")?];
        let build = |on: JoinOn, join_type, partition_mode, value_keys| {
            HashJoinExecBuilder::new(Arc::clone(&left), Arc::clone(&right), on, join_type)
                .with_partition_mode(partition_mode)
                .with_null_aware(true)
                .with_null_aware_value_keys(value_keys)
                .build()
        };

        for (value_keys, expected) in [
            (
                0,
                "join with 2 keys needs the number of its `NOT IN` value keys, set it with `with_null_aware_value_keys`",
            ),
            (3, "needs between 1 and 2 `NOT IN` value keys"),
        ] {
            let err = build(
                two_keys.clone(),
                JoinType::LeftAnti,
                PartitionMode::CollectLeft,
                value_keys,
            )
            .unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
        }

        // `HashJoinExec::try_new` cannot set the count, so it only builds
        // single-key null-aware joins, as before value keys existed.
        let err = HashJoinExec::try_new(
            Arc::clone(&left),
            Arc::clone(&right),
            two_keys.clone(),
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("with_null_aware_value_keys"),
            "{err}"
        );

        let join = build(
            vec![key("a", "x")?],
            JoinType::LeftAnti,
            PartitionMode::CollectLeft,
            0,
        )?;
        assert_eq!(join.not_in()?.map(NotIn::value_keys), Some(1));

        // A join that no count can make valid reports what is wrong with it,
        // not the missing count.
        for (on, join_type, partition_mode, expected) in [
            (
                two_keys.clone(),
                JoinType::Inner,
                PartitionMode::CollectLeft,
                "null_aware can only be true for LeftAnti joins",
            ),
            (
                two_keys.clone(),
                JoinType::RightAnti,
                PartitionMode::Partitioned,
                "null_aware can only be true for LeftAnti joins",
            ),
            (
                two_keys,
                JoinType::LeftAnti,
                PartitionMode::Partitioned,
                "null_aware joins require PartitionMode::CollectLeft",
            ),
            (
                vec![],
                JoinType::LeftAnti,
                PartitionMode::CollectLeft,
                "On constraints in HashJoinExec should be non-empty",
            ),
        ] {
            let err = build(on, join_type, partition_mode, 0).unwrap_err();
            assert!(err.to_string().contains(expected), "{join_type}: {err}");
        }
        Ok(())
    }

    /// Correlated null-aware `LeftAnti` with a two-column correlation scope,
    /// so scope lookups compare keys with the general multi-column comparator.
    ///
    /// Each NULL-marking direction yields several scope matches for a single
    /// probe batch, which small batch sizes split across many lookup chunks.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_anti_multi_column_scope(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        fn table(
            id: Vec<Option<i32>>,
            g1: Vec<Option<i32>>,
            g2: Vec<Option<i32>>,
        ) -> Arc<dyn ExecutionPlan> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("g1", DataType::Int32, true),
                Field::new("g2", DataType::Int32, true),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(id)),
                    Arc::new(Int32Array::from(g1)),
                    Arc::new(Int32Array::from(g2)),
                ],
            )
            .unwrap();
            TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
        }

        let left = table(
            vec![
                Some(1),
                Some(2),
                None,
                None,
                Some(6),
                Some(8),
                Some(9),
                Some(10),
                None,
            ],
            vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(2),
                Some(3),
            ],
            vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                Some(2),
                Some(1),
                Some(3),
            ],
        );
        let right = table(
            vec![
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                None,
                None,
                Some(7),
                Some(11),
            ],
            vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(2),
            ],
            vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                Some(2),
                Some(1),
            ],
        );

        let on = ["id", "g1", "g2"]
            .into_iter()
            .map(|name| {
                Ok((
                    Arc::new(Column::new_with_schema(name, &left.schema())?) as _,
                    Arc::new(Column::new_with_schema(name, &right.schema())?) as _,
                ))
            })
            .collect::<Result<JoinOn>>()?;

        // The outer side `left` as the build side (`LeftAnti`), and swapped to
        // the probe side (`RightAnti`), must keep the same rows.
        let left_anti = try_new_scalar_not_in(
            Arc::clone(&left),
            Arc::clone(&right),
            on.clone(),
            None,
            JoinType::LeftAnti,
            PartitionMode::CollectLeft,
        )?;
        let right_anti = swap_for_separate_execution(&left_anti)?;
        let batches =
            common::collect(left_anti.execute(0, Arc::clone(&task_ctx))?).await?;
        let swapped = common::collect(right_anti.execute(0, task_ctx)?).await?;
        assert_eq!(
            batches_to_sort_string(&batches),
            batches_to_sort_string(&swapped)
        );

        // Scope (1, 1) holds 2, 3, 4 and 5: `(1, 1, 1)` is kept, `(2, 1, 1)`
        // matches, and both NULL-valued build rows there are UNKNOWN. Scope
        // (1, 2) holds two NULLs, so all of its build rows are UNKNOWN. Scope
        // (2, 1) holds only 11, so `(10, 2, 1)` is kept, and `(NULL, 3, 3)`
        // has an empty scope.
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+----+----+
            | id | g1 | g2 |
            +----+----+----+
            |    | 3  | 3  |
            | 1  | 1  | 1  |
            | 10 | 2  | 1  |
            +----+----+----+
            ");
        }

        Ok(())
    }

    /// Swaps a null-aware `LeftAnti` into the `RightAnti` that `JoinSelection`
    /// plans, with its own build state so that both can be executed.
    fn swap_for_separate_execution(
        left_anti: &HashJoinExec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let swapped = left_anti.swap_inputs(PartitionMode::CollectLeft)?;
        let swapped = swapped.downcast_ref::<HashJoinExec>().unwrap();
        Ok(Arc::new(swapped.builder().reset_state().build()?))
    }

    /// A correlated null-aware join whose build value keys are all NULL: under
    /// `NullEqualsNothing` its full-key map is empty, but the UNKNOWN marks
    /// still depend on each scope. `NULL NOT IN (5)` and `NULL NOT IN (7)` are
    /// UNKNOWN; `NULL NOT IN (empty)`, in scope 3, is TRUE. For `RightAnti`,
    /// `5 NOT IN (NULL)` and `7 NOT IN (NULL)` are UNKNOWN and `9 NOT IN
    /// (empty)`, in scope 4, is TRUE: only `(9, 4)` is emitted, from the same
    /// probe batch as the dropped `(7, 2)`. The probe side arrives in two
    /// batches.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_correlated_all_null_build_values(
        batch_size: usize,
    ) -> Result<()> {
        fn table(id: Vec<Option<i32>>, g: Vec<Option<i32>>) -> RecordBatch {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("g", DataType::Int32, true),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int32Array::from(id)),
                    Arc::new(Int32Array::from(g)),
                ],
            )
            .unwrap()
        }
        let build = table(vec![None, None, None], vec![Some(1), Some(2), Some(3)]);
        let probe = [
            table(vec![Some(5)], vec![Some(1)]),
            table(vec![Some(7), Some(9)], vec![Some(2), Some(4)]),
        ];

        let mut results = vec![];
        for join_type in [JoinType::LeftAnti, JoinType::LeftMark, JoinType::RightAnti] {
            let task_ctx = prepare_task_ctx(batch_size, false);
            let left = TestMemoryExec::try_new_exec(
                &[vec![build.clone()]],
                build.schema(),
                None,
            )?;
            let right =
                TestMemoryExec::try_new_exec(&[probe.to_vec()], probe[0].schema(), None)?;
            let on = ["id", "g"]
                .into_iter()
                .map(|name| {
                    Ok((
                        Arc::new(Column::new_with_schema(name, &left.schema())?) as _,
                        Arc::new(Column::new_with_schema(name, &right.schema())?) as _,
                    ))
                })
                .collect::<Result<JoinOn>>()?;
            let join = try_new_scalar_not_in(
                left,
                right,
                on,
                None,
                join_type,
                PartitionMode::CollectLeft,
            )?;
            let batches = common::collect(join.execute(0, task_ctx)?).await?;
            results.push(batches_to_sort_string(&batches));
        }

        allow_duplicates! {
            assert_snapshot!(results.join("\n"), @r"
            +----+---+
            | id | g |
            +----+---+
            |    | 3 |
            +----+---+
            +----+---+-------+
            | id | g | mark  |
            +----+---+-------+
            |    | 1 |       |
            |    | 2 |       |
            |    | 3 | false |
            +----+---+-------+
            +----+---+
            | id | g |
            +----+---+
            | 9  | 4 |
            +----+---+
            ");
        }
        Ok(())
    }

    /// Correlated null-aware `LeftAnti` whose two scope keys are Float64, with
    /// `-0.0` on the build side and `0.0` on the probe side. Both scopes must
    /// still match in every direction: the full key lookup, NULL probe values
    /// against all build rows, and NULL build values against the probe rows.
    #[apply(hash_join_exec_configs)]
    #[tokio::test]
    async fn test_null_aware_left_anti_float_scope_negative_zero(
        batch_size: usize,
    ) -> Result<()> {
        let task_ctx = prepare_task_ctx(batch_size, false);

        fn table(
            id: Vec<Option<i32>>,
            g1: Vec<f64>,
            g2: Vec<f64>,
        ) -> Arc<dyn ExecutionPlan> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("g1", DataType::Float64, true),
                Field::new("g2", DataType::Float64, true),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(id)),
                    Arc::new(Float64Array::from(g1)),
                    Arc::new(Float64Array::from(g2)),
                ],
            )
            .unwrap();
            TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
        }

        let left = table(
            vec![Some(1), Some(3), None, Some(4), Some(5), None, Some(6)],
            vec![-0.0, -0.0, -0.0, 2.0, -0.0, 3.0, 2.0],
            vec![1.0, 1.0, 1.0, -0.0, -0.0, -0.0, 1.0],
        );
        let right = table(
            vec![Some(1), Some(2), None, Some(7)],
            vec![0.0, 0.0, 2.0, 2.0],
            vec![1.0, 1.0, 0.0, 1.0],
        );

        let on = ["id", "g1", "g2"]
            .into_iter()
            .map(|name| {
                Ok((
                    Arc::new(Column::new_with_schema(name, &left.schema())?) as _,
                    Arc::new(Column::new_with_schema(name, &right.schema())?) as _,
                ))
            })
            .collect::<Result<JoinOn>>()?;

        let join = try_new_scalar_not_in(
            left,
            right,
            on,
            None,
            JoinType::LeftAnti,
            PartitionMode::CollectLeft,
        )?;

        let stream = join.execute(0, task_ctx)?;
        let batches = common::collect(stream).await?;

        // Scope (0, 1) holds 1 and 2: `1` matches and is dropped, `3` is kept,
        // and the NULL build value there is UNKNOWN. Scope (2, 0) holds a
        // NULL probe value, so `4` is UNKNOWN. Scopes (0, 0) and (3, 0) are
        // empty, so `5` and the NULL build value in (3, 0) are kept. Scope
        // (2, 1) holds only 7, so `6` is kept.
        allow_duplicates! {
            assert_snapshot!(batches_to_sort_string(&batches), @r"
            +----+------+------+
            | id | g1   | g2   |
            +----+------+------+
            |    | 3.0  | -0.0 |
            | 3  | -0.0 | 1.0  |
            | 5  | -0.0 | -0.0 |
            | 6  | 2.0  | 1.0  |
            +----+------+------+
            ");
        }

        Ok(())
    }

    #[test]
    fn test_lr_is_preserved() {
        assert_eq!(lr_is_preserved(JoinType::Inner), (true, true));
        assert_eq!(lr_is_preserved(JoinType::Left), (true, false));
        assert_eq!(lr_is_preserved(JoinType::Right), (false, true));
        assert_eq!(lr_is_preserved(JoinType::Full), (false, false));
        assert_eq!(lr_is_preserved(JoinType::LeftSemi), (true, true));
        assert_eq!(lr_is_preserved(JoinType::LeftAnti), (true, false));
        assert_eq!(lr_is_preserved(JoinType::LeftMark), (true, false));
        assert_eq!(lr_is_preserved(JoinType::RightSemi), (true, true));
        assert_eq!(lr_is_preserved(JoinType::RightAnti), (false, true));
        assert_eq!(lr_is_preserved(JoinType::RightMark), (false, true));
    }

    #[test]
    fn test_with_dynamic_filter() -> Result<()> {
        let (_, _, on) = build_schema_and_on()?;
        let left = build_table(("a1", &vec![1]), ("b1", &vec![1]), ("c1", &vec![1]));
        let right = build_table(("a2", &vec![1]), ("b1", &vec![1]), ("c2", &vec![1]));

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        assert!(join.dynamic_expressions_produced().is_empty());

        let df = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("b1", 1)) as _],
            lit(true),
        ));
        let join = join.set_dynamic_filter(Arc::clone(&df))?;

        let produced = join.dynamic_expressions_produced();
        assert_eq!(produced.len(), 1);
        assert_eq!(
            produced[0]
                .expression_id()
                .expect("DynamicFilterPhysicalExpr always has an expression_id"),
            df.expression_id()
                .expect("DynamicFilterPhysicalExpr always has an expression_id"),
        );
        Ok(())
    }

    #[test]
    fn test_swap_inputs_rejects_dynamic_filter() -> Result<()> {
        let left = build_table(
            ("l_key", &vec![1]),
            ("l_payload", &vec![10]),
            ("l_other", &vec![100]),
        );
        let right = build_table(
            ("r_payload", &vec![20]),
            ("r_key", &vec![1]),
            ("r_other", &vec![200]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("l_key", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("r_key", &right.schema())?) as _,
        )];

        let dynamic_filter = HashJoinExec::create_dynamic_filter(&on);
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftSemi,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?
        .set_dynamic_filter(dynamic_filter)?;

        let err = join.swap_inputs(PartitionMode::CollectLeft).unwrap_err();
        assert_contains!(
            err.to_string(),
            "Cannot swap HashJoinExec inputs after dynamic filters have been constructed"
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_filter_pushdown_allowed_for_null_equal_join() -> Result<()> {
        let (_, _, on) = build_schema_and_on()?;
        let left = build_table(("a1", &vec![1]), ("b1", &vec![1]), ("c1", &vec![1]));
        let right = build_table(("a2", &vec![1]), ("b1", &vec![1]), ("c2", &vec![1]));

        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::RightSemi,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNull,
            false,
        )?;

        // Null-equal joins keep dynamic filter pushdown: the pushed predicate carries an
        // `IS NULL` disjunct so a probe-side NULL still reaches the join.
        assert!(join.allow_join_dynamic_filter_pushdown(session_config.options()));

        Ok(())
    }

    #[test]
    fn test_dynamic_filter_pushdown_rejects_null_aware_nullable_build_key() -> Result<()>
    {
        let left = build_table_two_cols(
            ("a1", &vec![Some(1), None]),
            ("b1", &vec![Some(1), Some(2)]),
        );
        let right = build_table_two_cols(
            ("a2", &vec![Some(2), Some(3)]),
            ("b2", &vec![Some(1), Some(2)]),
        );
        let on = vec![(
            Arc::new(Column::new_with_schema("a1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("a2", &right.schema())?) as _,
        )];

        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        assert!(!join.allow_join_dynamic_filter_pushdown(session_config.options()));

        Ok(())
    }

    #[test]
    fn test_dynamic_filter_pushdown_allows_null_aware_non_null_build_key() -> Result<()> {
        // A NOT NULL build key cannot surface a build-side NULL, so the
        // pushdown must stay enabled.
        let left = build_table(("a1", &vec![1]), ("b1", &vec![1]), ("c1", &vec![1]));
        let right = build_table(("a2", &vec![2]), ("b2", &vec![2]), ("c2", &vec![2]));
        let on = vec![(
            Arc::new(Column::new_with_schema("a1", &left.schema())?) as _,
            Arc::new(Column::new_with_schema("a2", &right.schema())?) as _,
        )];

        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftAnti,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            true,
        )?;

        assert!(join.allow_join_dynamic_filter_pushdown(session_config.options()));

        Ok(())
    }

    fn range_partitioned_dynamic_filter_test_join(
        left_split: i32,
        right_split: i32,
    ) -> Result<(HashJoinExec, JoinOn)> {
        let (left_schema, right_schema, on) = build_schema_and_on()?;
        let left_partitioning = Partitioning::Range(RangePartitioning::try_new(
            [PhysicalSortExpr {
                expr: Arc::clone(&on[0].0),
                options: Default::default(),
            }]
            .into(),
            vec![SplitPoint::new(vec![ScalarValue::Int32(Some(left_split))])],
        )?);
        let right_partitioning = Partitioning::Range(RangePartitioning::try_new(
            [PhysicalSortExpr {
                expr: Arc::clone(&on[0].1),
                options: Default::default(),
            }]
            .into(),
            vec![SplitPoint::new(vec![ScalarValue::Int32(Some(right_split))])],
        )?);
        let left = Arc::new(PartitionedTestExec::try_new(
            left_schema,
            left_partitioning,
        )?);
        let right = Arc::new(PartitionedTestExec::try_new(
            right_schema,
            right_partitioning,
        )?);

        let join = HashJoinExec::try_new(
            left,
            right,
            on.clone(),
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        Ok((join, on))
    }

    fn with_hash_partitioned_children(
        join: &HashJoinExec,
        on: &JoinOn,
    ) -> Result<HashJoinExec> {
        join.builder()
            .with_new_children(vec![
                Arc::new(PartitionedTestExec::try_new(
                    join.left().schema(),
                    Partitioning::Hash(vec![Arc::clone(&on[0].0)], 2),
                )?),
                Arc::new(PartitionedTestExec::try_new(
                    join.right().schema(),
                    Partitioning::Hash(vec![Arc::clone(&on[0].1)], 2),
                )?),
            ])?
            .build()
    }

    #[test]
    fn test_partitioned_dynamic_filter_pushdown_allows_supported_partitioning()
    -> Result<()> {
        let (range_join, on) = range_partitioned_dynamic_filter_test_join(10, 10)?;
        let hash_join = with_hash_partitioned_children(&range_join, &on)?;
        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;

        assert!(range_join.allow_join_dynamic_filter_pushdown(session_config.options()));
        assert!(hash_join.allow_join_dynamic_filter_pushdown(session_config.options()));

        session_config
            .options_mut()
            .optimizer
            .preserve_file_partitions = 1;
        assert!(range_join.allow_join_dynamic_filter_pushdown(session_config.options()));

        Ok(())
    }

    #[test]
    fn test_partitioned_dynamic_filter_pushdown_rejects_unsupported_partitioning()
    -> Result<()> {
        let (range_join, on) = range_partitioned_dynamic_filter_test_join(10, 10)?;
        let hash_join = with_hash_partitioned_children(&range_join, &on)?;
        let (mismatched_range_join, _) =
            range_partitioned_dynamic_filter_test_join(10, 11)?;
        let mut session_config = SessionConfig::default();
        session_config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;

        assert!(
            !mismatched_range_join
                .allow_join_dynamic_filter_pushdown(session_config.options())
        );

        session_config
            .options_mut()
            .optimizer
            .preserve_file_partitions = 1;
        assert!(!hash_join.allow_join_dynamic_filter_pushdown(session_config.options()));

        Ok(())
    }

    #[test]
    fn test_with_dynamic_filter_rejects_invalid_columns() -> Result<()> {
        let (_, _, on) = build_schema_and_on()?;
        let left = build_table(("a1", &vec![1]), ("b1", &vec![1]), ("c1", &vec![1]));
        let right = build_table(("a2", &vec![1]), ("b1", &vec![1]), ("c2", &vec![1]));

        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;

        // Column index 99 is out of bounds for the right (probe) side schema.
        let df = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("bad", 99)) as _],
            lit(true),
        ));
        assert!(join.set_dynamic_filter(df).is_err());
        Ok(())
    }
    fn fallback_inputs() -> Result<(Arc<dyn ExecutionPlan>, Arc<dyn ExecutionPlan>)> {
        let side = |offset: i32| {
            let batches = (0..32)
                .map(|i| {
                    let ids: Vec<i32> = (i * 16..(i + 1) * 16).collect();
                    let keys: Vec<i32> = ids.iter().map(|id| id % 47 + offset).collect();
                    build_table_i32(("id", &ids), ("key", &keys), ("value", &ids))
                })
                .collect::<Vec<_>>();
            TestMemoryExec::try_new_exec(
                std::slice::from_ref(&batches),
                batches[0].schema(),
                None,
            )
            .map(|exec| exec as Arc<dyn ExecutionPlan>)
        };
        Ok((side(0)?, side(5)?))
    }

    fn fallback_context(limit: Option<usize>) -> Arc<TaskContext> {
        let mut runtime = RuntimeEnvBuilder::new();
        if let Some(limit) = limit {
            runtime = runtime.with_memory_limit(limit, 1.0);
        }
        Arc::new(
            TaskContext::default()
                .with_session_config(
                    SessionConfig::default()
                        .with_batch_size(16)
                        .with_sort_spill_reservation_bytes(0),
                )
                .with_runtime(runtime.build_arc().unwrap()),
        )
    }

    fn fallback_join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
    ) -> Result<HashJoinExec> {
        HashJoinExecBuilder::new(
            left,
            right,
            vec![(
                Arc::new(Column::new("key", 1)),
                Arc::new(Column::new("key", 1)),
            )],
            join_type,
        )
        .with_partition_mode(PartitionMode::Partitioned)
        .build()
    }

    #[tokio::test]
    async fn partitioned_join_memory_limit() -> Result<()> {
        let (left, right) = fallback_inputs()?;
        let reference =
            fallback_join(Arc::clone(&left), Arc::clone(&right), JoinType::Inner)?;
        let expected =
            common::collect(reference.execute(0, fallback_context(None))?).await?;
        assert!(!expected.is_empty());
        let join = fallback_join(left, right, JoinType::Inner)?;
        let error = common::collect(join.execute(0, fallback_context(Some(4 * 1024)))?)
            .await
            .unwrap_err();
        assert_contains!(error.to_string(), "Resources exhausted");
        Ok(())
    }

    #[tokio::test]
    async fn sort_merge_fallback_preserves_promised_ordering() -> Result<()> {
        let (left, right) = fallback_inputs()?;
        let right = Arc::new(crate::sorts::sort::SortExec::new(
            [PhysicalSortExpr::new_default(Arc::new(Column::new(
                "id", 0,
            )))]
            .into(),
            right,
        ));
        let join = fallback_join(left, right, JoinType::Inner)?;
        assert!(join.properties().output_ordering().is_some());
        let error = common::collect(join.execute(0, fallback_context(Some(4096)))?)
            .await
            .unwrap_err();
        assert_contains!(error.to_string(), "Resources exhausted");
        Ok(())
    }

    #[tokio::test]
    async fn memory_limited_join_keeps_streaming_inputs() -> Result<()> {
        let (left, right) = fallback_inputs()?;
        let batches = common::collect(right.execute(0, fallback_context(None))?).await?;
        let right: Arc<dyn ExecutionPlan> =
            Arc::new(crate::streaming::StreamingTableExec::try_new(
                right.schema(),
                vec![Arc::new(
                    crate::test::TestPartitionStream::new_with_batches(batches),
                )],
                None,
                [],
                true,
                None,
            )?);
        // A hash join can stream this probe. A fallback must not turn it into a
        // sort that waits forever for an unbounded source to finish.
        assert!(right.boundedness().is_unbounded());
        let join = fallback_join(left, right, JoinType::Inner)?;
        let error = common::collect(join.execute(0, fallback_context(Some(4096)))?)
            .await
            .unwrap_err();
        assert_contains!(error.to_string(), "Resources exhausted");
        Ok(())
    }

    /// A table of the same rows and keys as the one kept, whose keys have
    /// other bounds, is not the same table.
    #[test]
    fn test_compare_of_tables_with_other_bounds() -> Result<()> {
        let a = vec![1, 2];
        let batch = build_table_i32(("a", &a), ("b", &a), ("c", &a));
        let key: PhysicalExprRef = Arc::new(Column::new("a", 0));
        let build = |max: i32| {
            let bounds = ColumnBounds::new(ScalarValue::from(1), ScalarValue::from(max));
            JoinBuild {
                payload_schema: None,
                cache_parent: None,
                decode_memory: None,
                map: Arc::new(Map::HashMap(Box::new(JoinHashMapU32::with_capacity(0)))),
                map_size: 0,
                batch: batch.clone(),
                values: vec![Arc::clone(batch.column(0))],
                bounds: Some(PartitionBounds::new(vec![bounds])),
                membership: PushdownStrategy::Empty,
                summary_shape: None,
                elapsed: Duration::ZERO,
            }
        };
        let on = [key];
        build(2).compare(&build(2), &on)?;
        let error = build(2).compare(&build(3), &on).unwrap_err();
        assert_contains!(error.to_string(), "other bounds of the keys");
        Ok(())
    }

    /// A join that takes the table of its build side from the artifacts
    /// fills its dynamic filter as one that builds the table, although the
    /// session that built it pushed no filter down.
    #[tokio::test]
    async fn test_dynamic_filter_of_a_join_that_takes_its_build_side() -> Result<()> {
        use crate::repartition::RepartitionExec;
        use crate::reuse::tests::{Kept, session};
        use datafusion_common::DataFusionError;

        let context = |kept: Option<&Arc<Kept>>, pushdown: bool, summaries: bool| {
            let mut config = session(kept);
            let optimizer = &mut config.options_mut().optimizer;
            optimizer.enable_join_dynamic_filter_pushdown = pushdown;
            optimizer.hash_join_key_summary_pushdown = summaries;
            Arc::new(TaskContext::default().with_session_config(config))
        };
        let run = |join: &HashJoinExec, context: Arc<TaskContext>| {
            let partitions = join.properties().partitioning.partition_count();
            let streams = (0..partitions).map(|partition| {
                let stream = join.execute(partition, Arc::clone(&context))?;
                Ok(common::collect(stream))
            });
            let streams = streams.collect::<Result<Vec<_>>>();
            async move {
                for rows in futures::future::join_all(streams?).await {
                    rows?;
                }
                Ok::<_, DataFusionError>(())
            }
        };
        for mode in [PartitionMode::CollectLeft, PartitionMode::Partitioned] {
            let join = || {
                let table = |prefix: &str, b: &Vec<i32>| {
                    let name = |column: &str| format!("{prefix}{column}");
                    let (a, b1, c) = (name("a"), name("b"), name("c"));
                    let table = build_table((&a, b), (&b1, b), (&c, b));
                    let key: PhysicalExprRef = Arc::new(Column::new(&b1, 1));
                    if mode == PartitionMode::CollectLeft {
                        return Ok((table, key));
                    }
                    let hashed = Partitioning::Hash(vec![Arc::clone(&key)], 2);
                    let table = RepartitionExec::try_new(table, hashed)?;
                    Ok::<_, DataFusionError>((Arc::new(table) as _, key))
                };
                let (left, left_key) = table("l", &vec![4, 5, 5, 9])?;
                let (right, right_key) = table("r", &vec![4, 5, 6])?;
                let on = vec![(left_key, right_key)];
                hash_join_with_dynamic_filter_and_mode(
                    left,
                    right,
                    on,
                    JoinType::Inner,
                    mode,
                )
            };
            let (built, filter) = join()?;
            run(&built, context(None, true, true)).await?;
            filter.wait_complete().await;
            let expected_filter = filter.current()?;
            let expected = expected_filter.to_string();
            assert_contains!(&expected, "rb@1 >= 4");
            let summaries = key_summaries_in(&expected_filter);
            assert!(summaries.is_some(), "{mode:?}: {expected}");

            // The session that keeps the table pushes no filter down, and
            // summarizes the keys for those that do, or does not, which a
            // session that takes the table then does.
            for keeper_summarizes in [true, false] {
                let kept = Arc::new(Kept::default());
                let (keeping, _) = join()?;
                run(&keeping, context(Some(&kept), false, keeper_summarizes)).await?;

                let (taking, filter) = join()?;
                run(&taking, context(Some(&kept), true, true)).await?;
                filter.wait_complete().await;
                let metrics = taking.metrics().unwrap();
                assert_eq!(
                    metrics.sum_by_name("build_input_rows").unwrap().as_usize(),
                    0
                );
                assert_eq!(filter.current()?.to_string(), expected, "{mode:?}");
                assert_eq!(
                    key_summaries_in(&filter.current()?),
                    summaries,
                    "{mode:?} {keeper_summarizes}"
                );
            }
        }
        Ok(())
    }

    /// The lookup in a kept hash table that a join's dynamic filter holds is
    /// that of its execution: the join that kept the table lets go of its
    /// own once its probe side is done, and a later join that takes the
    /// table finds keys through a lookup of its own.
    #[tokio::test]
    async fn test_a_taken_table_filters_after_the_join_that_kept_it_let_go() -> Result<()>
    {
        use crate::reuse::tests::{Kept, session};
        use datafusion_common::cast::as_boolean_array;

        let context = |kept: &Arc<Kept>| {
            let mut config = session(Some(kept));
            let optimizer = &mut config.options_mut().optimizer;
            optimizer.enable_dynamic_filter_pushdown = true;
            // No IN list fits: the filter looks keys up in the hash table.
            optimizer.hash_join_inlist_pushdown_max_size = 0;
            Arc::new(TaskContext::default().with_session_config(config))
        };
        let right_schema =
            build_table(("a2", &vec![10]), ("b1", &vec![4]), ("c2", &vec![70])).schema();
        let join = || {
            let left = build_table(
                ("a1", &vec![1, 2, 3]),
                ("b1", &vec![4, 6, 8]),
                ("c1", &vec![7, 8, 9]),
            );
            let right = build_table(
                ("a2", &vec![10, 20, 30, 40, 50]),
                ("b1", &vec![4, 5, 6, 7, 8]),
                ("c2", &vec![70, 80, 90, 100, 110]),
            );
            let on = vec![(
                Arc::new(Column::new_with_schema("b1", &left.schema())?) as _,
                Arc::new(Column::new_with_schema("b1", &right.schema())?) as _,
            )];
            hash_join_with_dynamic_filter_and_mode(
                left,
                right,
                on,
                JoinType::Inner,
                PartitionMode::CollectLeft,
            )
        };
        // Keys within the build side's bounds but not in it.
        let missing = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(Int32Array::from(vec![0, 0])),
                Arc::new(Int32Array::from(vec![5, 7])),
                Arc::new(Int32Array::from(vec![0, 0])),
            ],
        )?;
        let passed = |filter: &DynamicFilterPhysicalExpr| -> Result<usize> {
            let passed = filter
                .current()?
                .evaluate(&missing)?
                .into_array(missing.num_rows())?;
            Ok(as_boolean_array(&passed)?.true_count())
        };

        let kept = Arc::new(Kept::default());
        let (keeping, keeping_filter) = join()?;
        let rows = common::collect(keeping.execute(0, context(&kept))?).await?;
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        // The join that kept the table let go of its lookup.
        assert_eq!(passed(&keeping_filter)?, 2);

        let (taking, filter) = join()?;
        let mut stream = taking.execute(0, context(&kept))?;
        let mut rows = 0;
        while let Some(batch) = stream.next().await {
            rows += batch?.num_rows();
            assert_eq!(passed(&filter)?, 0);
        }
        assert_eq!(rows, 3);
        let metrics = taking.metrics().unwrap();
        let sum = |name: &str| metrics.sum_by_name(name).map_or(0, |v| v.as_usize());
        assert_eq!(sum("build_reused"), 1);
        assert_eq!(sum("build_input_rows"), 0);
        drop(stream);
        assert_eq!(passed(&filter)?, 2);
        Ok(())
    }
}
