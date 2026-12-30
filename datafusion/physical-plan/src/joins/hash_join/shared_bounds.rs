// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Utilities for shared build-side information. Used in dynamic filter pushdown in Hash Joins.
// TODO: include the link to the Dynamic Filter blog post.

use std::cmp::Ordering as CmpOrdering;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};

use crate::ExecutionPlan;
use crate::ExecutionPlanProperties;
use crate::Partitioning;
use crate::joins::Map;
use crate::joins::PartitionMode;
use crate::joins::hash_join::bloom::{BloomLookupExpr, BuildKeys, JoinBloomFilter};
use crate::joins::hash_join::build_lookup::BuildLookup;
use crate::joins::hash_join::exec::HASH_JOIN_SEED;
use crate::joins::hash_join::inlist_builder::{build_struct_fields, list_bytes};
use crate::joins::hash_join::key_bitmap::KeyBitmap;
use crate::joins::hash_join::not_in::NotIn;
use crate::joins::hash_join::partitioned_hash_eval::{
    HashExpr, HashTableLookupExpr, PartitionRouter, SeededRandomState,
};
use crate::joins::hash_join::partitioned_lookup::{
    PartitionMembership, PartitionedLookupExpr,
};
use crate::joins::join_hash_map::{JoinHashMapType, JoinHashMapU32};
use crate::joins::key_range_bitmap::{KeyRangeBitmap, KeyRangePart};
use crate::metrics::Time;
use crate::repartition::RangeExpr;
use crate::statistics::{StatisticsArgs, StatisticsContext};
use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::concat;
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::config::{ConfigOptions, OptimizerOptions};
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::instant::Instant;
use datafusion_common::key_summary::KeySummary;
use datafusion_common::{
    DataFusionError, NullEquality, Result, ScalarValue, SharedResult,
    assert_or_internal_err, internal_err,
};
use datafusion_expr::Operator;
use datafusion_functions::core::r#struct as struct_func;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNullExpr,
    KeySetExpr, lit,
};
use datafusion_physical_expr::{
    PhysicalExpr, PhysicalExprRef, RangePartitioning, ScalarFunctionExpr,
};

use datafusion_execution::memory_pool::MemoryReservation;
use parking_lot::Mutex;
use tokio::sync::Notify;

/// Represents the minimum and maximum values for a specific column.
/// Used in dynamic filter pushdown to establish value boundaries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColumnBounds {
    /// The minimum value observed for this column
    pub(crate) min: ScalarValue,
    /// The maximum value observed for this column
    pub(crate) max: ScalarValue,
}

impl ColumnBounds {
    pub(crate) fn new(min: ScalarValue, max: ScalarValue) -> Self {
        Self { min, max }
    }
}

/// Represents the bounds for all join key columns from a single partition.
/// This contains the min/max values computed from one partition's build-side data.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PartitionBounds {
    /// Min/max bounds for each join key column in this partition.
    /// Index corresponds to the join key expression index.
    column_bounds: Vec<ColumnBounds>,
    /// The summary of each join key's values in this partition, for pruning
    /// by statistics, if `hash_join_key_summary_pushdown` is on; a key whose
    /// type has no summary has none.
    summaries: Option<KeySummaries>,
}

/// The summary of the build side's values of each join key, in the join's order.
pub(crate) type KeySummaries = Vec<Option<Arc<KeySummary>>>;

impl PartitionBounds {
    pub(crate) fn new(column_bounds: Vec<ColumnBounds>) -> Self {
        Self {
            column_bounds,
            summaries: None,
        }
    }

    /// These bounds with the summaries of the keys.
    pub(crate) fn with_summaries(mut self, summaries: Option<KeySummaries>) -> Self {
        self.summaries = summaries;
        self
    }

    pub(crate) fn get_column_bounds(&self, index: usize) -> Option<&ColumnBounds> {
        self.column_bounds.get(index)
    }

    /// Bounds covering both `self` and `other`, which must describe the same
    /// columns. A NULL bound means the partition holds no non-null key in that
    /// column, so it never widens the other side's bound.
    fn union(self, other: &PartitionBounds) -> PartitionBounds {
        // Every non-empty partition of a join reports one bound per join key.
        debug_assert_eq!(
            self.column_bounds.len(),
            other.column_bounds.len(),
            "partitions report bounds for different numbers of columns"
        );
        let column_bounds = self
            .column_bounds
            .into_iter()
            .zip(&other.column_bounds)
            .map(|(a, b)| {
                let min = if !b.min.is_null() && (a.min.is_null() || b.min < a.min) {
                    b.min.clone()
                } else {
                    a.min
                };
                let max = if !b.max.is_null() && (a.max.is_null() || b.max > a.max) {
                    b.max.clone()
                } else {
                    a.max
                };
                ColumnBounds::new(min, max)
            })
            .collect();
        PartitionBounds::new(column_bounds)
    }
    /// The summary of each key's values, if they were summarized.
    pub(crate) fn summaries(&self) -> Option<&KeySummaries> {
        self.summaries.as_ref()
    }
}

/// `filter`, a join's filter of its probe rows, with the test of its keys (the right
/// side of its top conjunction, or else all of it) wrapped in a [`KeySetExpr`] of
/// `summaries`, which statistics are tested against.
fn with_key_summaries(
    filter: Arc<dyn PhysicalExpr>,
    on_right: &[PhysicalExprRef],
    summaries: KeySummaries,
) -> Result<Arc<dyn PhysicalExpr>> {
    if let Some(binary) = filter.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::And
    {
        let right = with_key_summaries(Arc::clone(binary.right()), on_right, summaries)?;
        return Ok(Arc::new(BinaryExpr::new(
            Arc::clone(binary.left()),
            Operator::And,
            right,
        )));
    }
    Ok(Arc::new(KeySetExpr::try_new(
        on_right.to_vec(),
        summaries,
        Some(filter),
    )?))
}

/// The summary of each key's values over the partitions with rows, if every one of
/// them summarized its keys and some key's summaries have a union.
fn union_key_summaries(
    partitions: &[&PartitionData],
    keys: usize,
    max_intervals: usize,
    min_gaps: &[u64],
) -> Option<KeySummaries> {
    let mut parts = Vec::with_capacity(partitions.len());
    for partition in partitions {
        parts.push(partition.bounds.summaries()?);
    }
    let summaries: KeySummaries = (0..keys)
        .map(|key| {
            let summaries = parts
                .iter()
                .map(|part| part.get(key)?.as_deref())
                .collect::<Option<Vec<&KeySummary>>>()?;
            let min_gap = min_gaps.get(key).copied().map_or(0, u128::from);
            KeySummary::union_with_min_gap(&summaries, max_intervals, min_gap)
                .map(Arc::new)
        })
        .collect();
    informative(summaries, min_gaps)
}

/// The least share of its range that a summary's gaps hold beyond the narrowest gap it leaves
/// out (see [`KeySummary::gap_share`]) for the filter to carry it. A summary that rules out less
/// of the probe side than that, beyond the bounds of its keys, costs the scans more in loading
/// and testing their page indexes than it saves them.
const MIN_GAP_SHARE: f64 = 0.1;

/// `summaries` without those that prune too little beyond the bounds of their keys, if any is
/// left: a summary of one interval, from the least key to the greatest, prunes nothing more, and
/// one whose gaps, less `min_gaps` each, hold less than [`MIN_GAP_SHARE`] of its range little.
/// The summary of a build without keys stays: it rules every unit out.
fn informative(summaries: KeySummaries, min_gaps: &[u64]) -> Option<KeySummaries> {
    let summaries: KeySummaries = summaries
        .into_iter()
        .enumerate()
        .map(|(key, summary)| {
            let min_gap = min_gaps.get(key).copied().map_or(0, u128::from);
            summary.filter(|summary| {
                summary.is_empty() || summary.gap_share(min_gap) >= MIN_GAP_SHARE
            })
        })
        .collect();
    summaries.iter().any(Option::is_some).then_some(summaries)
}

/// Creates a membership predicate for filter pushdown.
///
/// If `inlist_values` is provided (for small build sides), creates an InList expression.
/// Otherwise, creates a HashTableLookup expression (for large build sides).
///
/// Supports both single-column and multi-column joins using struct expressions.
fn create_membership_predicate(
    on_right: &[PhysicalExprRef],
    pushdown: PushdownStrategy,
    random_state: &SeededRandomState,
    schema: &Schema,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    match pushdown {
        // Use InList expression for small build sides
        PushdownStrategy::InList(in_list_array) => {
            // Build the expression to compare against
            let expr = if on_right.len() == 1 {
                // Single column: col IN (val1, val2, ...)
                Arc::clone(&on_right[0])
            } else {
                let fields = build_struct_fields(
                    on_right
                        .iter()
                        .map(|r| r.data_type(schema))
                        .collect::<Result<Vec<_>>>()?
                        .as_ref(),
                )?;

                // The return field name and the function field name don't really matter here.
                let return_field =
                    Arc::new(Field::new("struct", DataType::Struct(fields), true));

                Arc::new(ScalarFunctionExpr::new(
                    "struct",
                    struct_func(),
                    on_right.to_vec(),
                    return_field,
                    Arc::new(ConfigOptions::default()),
                )) as Arc<dyn PhysicalExpr>
            };

            // Use InListExpr::try_new_from_array() to build an InList with static_filter optimization (hash-based lookup)
            Ok(Some(Arc::new(InListExpr::try_new_from_array(
                expr,
                in_list_array,
                false,
                schema,
            )?)))
        }
        // Use hash table lookup for large build sides
        PushdownStrategy::Map(hash_map, pruning_bitmap) => {
            Ok(Some(Arc::new(HashTableLookupExpr::shared(
                on_right.to_vec(),
                random_state.clone(),
                None,
                vec![Some(hash_map)],
                "hash_lookup".to_string(),
                pruning_bitmap,
            )?) as Arc<dyn PhysicalExpr>))
        }
        // Empty partition - should not create a filter for this
        PushdownStrategy::Empty => Ok(None),
    }
}

/// The share of the probe side's range of a key that a build side bound must
/// cut off for the dynamic filter to check it.
const MIN_BOUND_CUT: f64 = 0.01;

/// Creates a bounds predicate from partition bounds.
///
/// Returns `None` if no column bounds are available.
/// Returns a combined predicate (col >= min AND col <= max) for all columns with
/// bounds, leaving out a bound that cuts off less than [`MIN_BOUND_CUT`] of the
/// column's range in `probe_ranges`.
fn create_bounds_predicate(
    on_right: &[PhysicalExprRef],
    bounds: &PartitionBounds,
    probe_ranges: &[Option<ColumnBounds>],
) -> Option<Arc<dyn PhysicalExpr>> {
    let mut column_predicates = Vec::with_capacity(on_right.len());

    for (col_idx, right_expr) in on_right.iter().enumerate() {
        let Some(column_bounds) = bounds.get_column_bounds(col_idx) else {
            continue;
        };
        // A bound that cuts off none or a sliver of the probe side's own range
        // rejects few rows and prunes few row groups: mostly its evaluation costs.
        let probe = probe_ranges.get(col_idx).and_then(Option::as_ref);
        let narrows = |bound: &ScalarValue, probe_bound: Option<&ScalarValue>, op| {
            let Some(probe) = probe else {
                return true;
            };
            let Some(probe_bound) = probe_bound else {
                return true;
            };
            match bound.partial_cmp(probe_bound) {
                Some(ordering) if ordering != op => false,
                None => true,
                Some(_) => {
                    match (bound.distance(probe_bound), probe.max.distance(&probe.min)) {
                        (Some(cut), Some(span)) => {
                            cut as f64 >= span as f64 * MIN_BOUND_CUT
                        }
                        _ => true,
                    }
                }
            }
        };
        let mut range = vec![];
        if narrows(
            &column_bounds.min,
            probe.map(|p| &p.min),
            CmpOrdering::Greater,
        ) {
            range.push(Arc::new(BinaryExpr::new(
                Arc::clone(right_expr),
                Operator::GtEq,
                lit(column_bounds.min.clone()),
            )) as Arc<dyn PhysicalExpr>);
        }
        if narrows(&column_bounds.max, probe.map(|p| &p.max), CmpOrdering::Less) {
            range.push(Arc::new(BinaryExpr::new(
                Arc::clone(right_expr),
                Operator::LtEq,
                lit(column_bounds.max.clone()),
            )) as Arc<dyn PhysicalExpr>);
        }
        column_predicates.extend(range);
    }

    column_predicates.into_iter().reduce(|acc, pred| {
        Arc::new(BinaryExpr::new(acc, Operator::And, pred)) as Arc<dyn PhysicalExpr>
    })
}

/// The range of each of `on_right`'s columns on the probe side, by `probe`'s
/// statistics, where they tell it.
fn probe_ranges(
    probe: &dyn ExecutionPlan,
    on_right: &[PhysicalExprRef],
) -> Vec<Option<ColumnBounds>> {
    let Ok(statistics) = StatisticsContext::new().compute(probe, &StatisticsArgs::new())
    else {
        return vec![None; on_right.len()];
    };
    on_right
        .iter()
        .map(|expr| {
            let column = expr.downcast_ref::<Column>()?;
            let column = statistics.column_statistics.get(column.index())?;
            match (column.min_value.get_value(), column.max_value.get_value()) {
                (Some(min), Some(max)) if !min.is_null() && !max.is_null() => {
                    Some(ColumnBounds::new(min.clone(), max.clone()))
                }
                _ => None,
            }
        })
        .collect()
}

/// Combines a membership predicate and a bounds predicate with logical AND.
///
/// Returns `None` when neither is available; callers decide the fallback (e.g.
/// skip updating the filter vs. emit a `lit(true)` branch inside a CASE).
fn combine_membership_and_bounds(
    membership_expr: Option<Arc<dyn PhysicalExpr>>,
    bounds_expr: Option<Arc<dyn PhysicalExpr>>,
) -> Option<Arc<dyn PhysicalExpr>> {
    match (membership_expr, bounds_expr) {
        (Some(membership), Some(bounds)) => {
            Some(Arc::new(BinaryExpr::new(bounds, Operator::And, membership))
                as Arc<dyn PhysicalExpr>)
        }
        (Some(membership), None) => Some(membership),
        (None, Some(bounds)) => Some(bounds),
        (None, None) => None,
    }
}

/// Coordinates build-side information collection across multiple partitions
///
/// This structure collects information from the build side (hash tables and/or bounds) and
/// ensures that dynamic filters are built with complete information from all relevant
/// partitions before being applied to probe-side scans. Incomplete filters would
/// incorrectly eliminate valid join results.
///
/// ## Synchronization Strategy
///
/// 1. Each partition computes information from its build-side data (hash maps and/or bounds)
/// 2. Information is stored in the shared state, which tracks how many partitions have reported
/// 3. When the last partition reports, one waiter is elected as the finalizer; it merges the
///    collected information, updates the dynamic filter exactly once, and publishes the
///    terminal result by transitioning [`CompletionState`] to `Ready`
/// 4. A [`tokio::sync::Notify`] wakes any other partitions parked in `wait_for_completion`,
///    which then observe the `Ready` state under the mutex and return immediately
///
/// ## Hash Map vs Bounds
///
/// - **Hash Maps (Partitioned mode)**: Collects Arc references to hash tables from each partition.
///   Creates a `PartitionedHashLookupPhysicalExpr` that routes rows to the correct partition's hash table.
/// - **Bounds (CollectLeft mode)**: Collects min/max bounds and creates range predicates.
///
/// ## Partition Counting
///
/// The `total_partitions` count represents how many times `collect_build_side` will be called:
/// - **CollectLeft**: Number of output partitions (each accesses shared build data)
/// - **Partitioned**: Number of input partitions (each builds independently)
///
/// ## Thread Safety
///
/// All fields use a single mutex to ensure correct coordination between concurrent
/// partition executions.
pub(crate) struct SharedBuildAccumulator {
    /// Build-side data protected by a single mutex to avoid ordering concerns
    inner: Mutex<AccumulatorState>,
    /// Wakes every partition that is parked in [`Self::wait_for_completion`]
    /// once [`AccumulatorState::completion`] transitions to
    /// [`CompletionState::Ready`]. Notifications are fired once per
    /// accumulator lifetime (the elected finalizer publishes the terminal
    /// result, then broadcasts), so late subscribers simply re-check the
    /// state under the mutex and return immediately.
    completion_notify: Notify,
    /// Once per join execution, from first partition setup to publishing a predicate.
    publish_time: (Instant, Time),
    /// Dynamic filter for pushdown to probe side
    dynamic_filter: Arc<DynamicFilterPhysicalExpr>,
    /// Right side join expressions needed for creating filter expressions
    on_right: Vec<PhysicalExprRef>,
    /// Random state for partitioning (RepartitionExec's hash function with 0,0,0,0 seeds)
    /// Used for PartitionedHashLookupPhysicalExpr
    repartition_random_state: SeededRandomState,
    /// Schema of the probe (right) side for evaluating filter expressions
    probe_schema: Arc<Schema>,
    /// The range of each probe key column, by the probe side's statistics: see
    /// [`create_bounds_predicate`].
    probe_ranges: Vec<Option<ColumnBounds>>,
    /// Probe-side Range routing metadata for partitioned dynamic filters.
    probe_range_partitioning: Option<RangePartitioning>,
    /// Whether the probe side's partitions are source-declared key groups, which no
    /// expression routes a row to: its filter checks every partition's keys.
    probe_key_grouped: bool,
    /// Null equality of the join. Under `NullEqualsNull` a probe-side NULL can match a
    /// build-side NULL, so the pushed filter must keep NULL rows here too.
    null_equality: NullEquality,
    /// Null-aware anti join (`NOT IN`). A probe-side NULL must reach the join so its
    /// three-valued logic can collapse the result, so the pushed filter keeps NULL rows.
    not_in: Option<NotIn>,
    /// Largest merged IN list, in bytes, that partitioned filters keep as an IN
    /// list: `hash_join_inlist_pushdown_max_size`, as for a single build.
    in_list_max_size: usize,
    /// Largest merged IN list, in values, that partitioned filters keep as an IN
    /// list: `hash_join_inlist_pushdown_max_distinct_values`, as for a single build.
    in_list_max_values: usize,
    /// The largest bloom filter to publish, 0 for none. A bloom over the build's
    /// hashes needs probe keys that hash as the build's keys do.
    bloom_max_size: usize,
    /// The memory of the published bloom filter or key bitmap.
    bloom_reservation: MemoryReservation,
    /// The published bloom filter or key bitmap, let go with the build side's maps.
    bloom: Mutex<Option<BuildKeys>>,
    /// The hash tables built from partitions' IN lists for the filter, let go with
    /// the build side's maps.
    in_list_maps: Mutex<Vec<Arc<BuildLookup<Map>>>>,
    /// The probe-side streams that may still evaluate the filter: once the last has ended,
    /// the lookups the filter holds are let go.
    probing: AtomicIsize,
    /// The most intervals of the union of the partitions' summaries of a key.
    key_summary_max_intervals: usize,
    /// The narrowest gap between the keys of each key that the union leaves out (see
    /// [`super::HashJoinExec::key_summary_min_gaps`]).
    key_summary_min_gaps: Vec<u64>,
}

/// Strategy for filter pushdown (decided at collection time)
#[derive(Clone)]
pub(crate) enum PushdownStrategy {
    /// Use InList for small build sides (< 128MB)
    InList(ArrayRef),
    /// Use map lookup for large build sides. If `Some` the second field
    /// represents the build side's keys using a bucket bitmap. The join lets the
    /// map go once its probe side is done.
    Map(Arc<BuildLookup<Map>>, Option<Arc<KeyRangeBitmap>>),
    /// There was no data in this partition, do not build a dynamic filter for it
    Empty,
}

impl PushdownStrategy {
    /// The strategy a join reports for its own dynamic filter: a map gets a handle of
    /// the join's own, which the join lets go once its probe side is done, without
    /// taking it from other joins that share a prepared build.
    pub(crate) fn for_join(&self) -> Self {
        match self {
            Self::Map(map, bitmap) => match map.get() {
                Some(map) => Self::Map(BuildLookup::new(map), bitmap.clone()),
                None => self.clone(),
            },
            Self::InList(_) | Self::Empty => self.clone(),
        }
    }
}

/// Build-side data reported by a single partition
pub(crate) enum PartitionBuildData {
    Partitioned {
        partition_id: usize,
        pushdown: PushdownStrategy,
        bounds: PartitionBounds,
        keys_have_null: bool,
        /// The values of a single key that a [`KeyBitmap`] can hold.
        keys: Option<ArrayRef>,
    },
    CollectLeft {
        pushdown: PushdownStrategy,
        bounds: PartitionBounds,
        keys_have_null: bool,
        /// As for a partition.
        keys: Option<ArrayRef>,
    },
}

/// Per-partition accumulated data (Partitioned mode)
#[derive(Clone)]
struct PartitionData {
    bounds: PartitionBounds,
    pushdown: PushdownStrategy,
    /// Whether any build key of this partition is NULL. Decides whether the pushed
    /// filter must keep probe-side NULL rows for a null-equal join to match them.
    keys_have_null: bool,
    /// The values of a single key that a [`KeyBitmap`] can hold, until the filter is built.
    keys: Option<ArrayRef>,
}

/// Build-side data organized by partition mode
enum AccumulatedBuildData {
    Partitioned {
        partitions: Vec<PartitionStatus>,
        completed_partitions: usize,
    },
    CollectLeft {
        data: PartitionStatus,
    },
}

enum CompletionState {
    Pending,
    Finalizing,
    Ready(SharedResult<()>),
}

struct AccumulatorState {
    data: AccumulatedBuildData,
    completion: CompletionState,
}

#[derive(Clone)]
enum PartitionStatus {
    Pending,
    Reported(PartitionData),
    CanceledUnknown,
}

impl PartitionStatus {
    /// This status, which keeps all but the values of the keys: only building the filter
    /// needs them, and the join's build side may be gone long before the filter.
    fn take(&mut self) -> Self {
        let status = self.clone();
        if let Self::Reported(data) = self {
            data.keys = None;
        }
        status
    }
}

#[derive(Clone)]
enum FinalizeInput {
    Partitioned(Vec<PartitionStatus>),
    CollectLeft(PartitionStatus),
}

impl SharedBuildAccumulator {
    /// Creates a new SharedBuildAccumulator configured for the given partition mode
    ///
    /// This method calculates how many times `collect_build_side` will be called based on the
    /// partition mode's execution pattern. This count is critical for determining when we have
    /// complete information from all partitions to build the dynamic filter.
    ///
    /// ## Partition Mode Execution Patterns
    ///
    /// - **CollectLeft**: Build side is collected ONCE from partition 0 and shared via `OnceFut`
    ///   across all output partitions, so the first report already holds the whole build side
    ///   and completes the filter. Waiting for every output partition instead would strand the
    ///   reported ones whenever a sibling is dropped or never polled, as an output partition of
    ///   a parent join whose own build side is empty is.
    ///
    /// - **Partitioned**: Each partition independently builds its own hash table by calling
    ///   `collect_build_side` once. Expected calls = number of build partitions.
    ///
    /// - **Auto**: Placeholder mode resolved during optimization. Uses 1 as safe default since
    ///   the actual mode will be determined and a new accumulator created before execution.
    ///
    /// ## Why This Matters
    ///
    /// We cannot build a partial filter from some partitions - it would incorrectly eliminate
    /// valid join results. We must wait until we have complete information from ALL
    /// build partitions before updating the dynamic filter.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn new_from_partition_mode(
        partition_mode: PartitionMode,
        left_child: &dyn ExecutionPlan,
        right_child: &dyn ExecutionPlan,
        dynamic_filter: Arc<DynamicFilterPhysicalExpr>,
        on_right: Vec<PhysicalExprRef>,
        repartition_random_state: SeededRandomState,
        null_equality: NullEquality,
        not_in: Option<NotIn>,
        optimizer: &OptimizerOptions,
        bloom_max_size: usize,
        bloom_reservation: MemoryReservation,
        publish_time: Time,
    ) -> Self {
        let mode_data = match partition_mode {
            PartitionMode::Partitioned => AccumulatedBuildData::Partitioned {
                partitions: vec![
                    PartitionStatus::Pending;
                    left_child.output_partitioning().partition_count()
                ],
                completed_partitions: 0,
            },
            PartitionMode::CollectLeft => AccumulatedBuildData::CollectLeft {
                data: PartitionStatus::Pending,
            },
            PartitionMode::Auto => unreachable!(
                "PartitionMode::Auto should not be present at execution time. This is a bug in DataFusion, please report it!"
            ),
        };

        let probe_ranges = probe_ranges(right_child, &on_right);
        let probe_range_partitioning =
            match (partition_mode, right_child.output_partitioning()) {
                (PartitionMode::Partitioned, Partitioning::Range(range)) => {
                    Some(range.clone())
                }
                _ => None,
            };
        let probe_key_grouped = partition_mode == PartitionMode::Partitioned
            && matches!(
                right_child.output_partitioning(),
                Partitioning::KeyGrouped(_)
            );

        Self {
            inner: Mutex::new(AccumulatorState {
                data: mode_data,
                completion: CompletionState::Pending,
            }),
            completion_notify: Notify::new(),
            publish_time: (Instant::now(), publish_time),
            dynamic_filter,
            on_right,
            repartition_random_state,
            probe_schema: right_child.schema(),
            probe_ranges,
            probe_range_partitioning,
            probe_key_grouped,
            null_equality,
            not_in,
            in_list_max_size: optimizer.hash_join_inlist_pushdown_max_size,
            in_list_max_values: optimizer.hash_join_inlist_pushdown_max_distinct_values,
            bloom_max_size,
            bloom_reservation,
            bloom: Mutex::new(None),
            in_list_maps: Mutex::new(vec![]),
            probing: AtomicIsize::new(
                right_child.output_partitioning().partition_count() as isize,
            ),
            key_summary_max_intervals: optimizer.hash_join_key_summary_max_intervals,
            key_summary_min_gaps: vec![],
        }
    }

    /// The narrowest gap between the keys of each key that the union of the partitions'
    /// summaries leaves out.
    pub(crate) fn with_key_summary_min_gaps(mut self, min_gaps: Vec<u64>) -> Self {
        self.key_summary_min_gaps = min_gaps;
        self
    }

    /// A [`BloomLookupExpr`] over the keys of `maps`, if every one is a hash table
    /// and the filter fits both [`Self::bloom_max_size`] and the memory pool.
    /// `maps` holds the map of at least one partition with rows.
    /// `pruning_bitmap` summarizes their key range for container pruning.
    fn bloom_lookup(
        &self,
        maps: &[&Map],
        pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
    ) -> Option<BloomLookupExpr> {
        if self.bloom_max_size == 0 {
            return None;
        }
        let mut keys = 0;
        for map in maps {
            match map {
                Map::HashMap(map) => keys += map.len(),
                Map::ArrayMap(_) => return None,
            }
        }
        let size = JoinBloomFilter::capped_size_for(keys, self.bloom_max_size)?;
        if self.bloom_reservation.try_grow_optional(size).is_err() {
            return None;
        }
        let mut filter = JoinBloomFilter::with_size(size);
        for map in maps {
            if let Map::HashMap(map) = map {
                map.for_each_hash(&mut |hash| filter.insert(hash));
            }
        }
        let bloom = BuildKeys::Hashed(HASH_JOIN_SEED, BuildLookup::new(Arc::new(filter)));
        *self.bloom.lock() = Some(bloom.clone());
        Some(BloomLookupExpr::with_keys(
            self.on_right.clone(),
            bloom,
            pruning_bitmap,
        ))
    }

    /// A [`BloomLookupExpr`] over the listed key values `values` (a struct of the keys,
    /// for more than one), if it fits both [`Self::bloom_max_size`] and the memory pool.
    /// `pruning_bitmap` summarizes their key range for container pruning.
    fn bloom_of_values(
        &self,
        values: &ArrayRef,
        pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
    ) -> Result<Option<BloomLookupExpr>> {
        if self.bloom_max_size == 0 {
            return Ok(None);
        }
        let Some(size) =
            JoinBloomFilter::capped_size_for(values.len(), self.bloom_max_size)
        else {
            return Ok(None);
        };
        if self.bloom_reservation.try_grow_optional(size).is_err() {
            return Ok(None);
        }
        let columns = match values.as_struct_opt() {
            Some(columns) if self.on_right.len() > 1 => columns.columns(),
            _ => std::slice::from_ref(values),
        };
        let mut hashes = vec![0; values.len()];
        create_hashes(columns, HASH_JOIN_SEED.random_state(), &mut hashes)?;
        let mut filter = JoinBloomFilter::with_size(size);
        for hash in hashes {
            filter.insert(hash);
        }
        let bloom = BuildKeys::Hashed(HASH_JOIN_SEED, BuildLookup::new(Arc::new(filter)));
        *self.bloom.lock() = Some(bloom.clone());
        Ok(Some(BloomLookupExpr::with_keys(
            self.on_right.clone(),
            bloom,
            pruning_bitmap,
        )))
    }

    /// A [`BloomLookupExpr`] over the exact keys of the build side's `partitions` in place of
    /// their hashes, if the join has a single integer key whose range is small enough (see
    /// [`KeyBitmap::size_for`]) and the bitmap fits both [`Self::bloom_max_size`] and the
    /// memory pool. `None` if the values of some partition's keys are unknown.
    fn key_lookup(&self, partitions: &[&PartitionStatus]) -> Option<BloomLookupExpr> {
        if self.bloom_max_size == 0 || self.on_right.len() != 1 {
            return None;
        }
        let mut members = Vec::with_capacity(partitions.len());
        let mut keys = Vec::with_capacity(partitions.len());
        let mut merged: Option<PartitionBounds> = None;
        for (id, partition) in partitions.iter().enumerate() {
            let PartitionStatus::Reported(data) = partition else {
                return None;
            };
            if matches!(data.pushdown, PushdownStrategy::Empty) {
                continue;
            }
            keys.push(data.keys.as_ref()?);
            merged = Some(match merged {
                Some(merged) => merged.union(&data.bounds),
                None => data.bounds.clone(),
            });
            members.push((id, data.pushdown.clone(), data.bounds.clone()));
        }
        // Statistics and bloom filters of the probe side prune by a short list.
        let lists = members
            .iter()
            .filter_map(|(_, pushdown, _)| match pushdown {
                PushdownStrategy::InList(values) => Some(values.as_ref()),
                _ => None,
            });
        if lists.clone().count() == members.len() && self.in_lists_fit(lists) {
            return None;
        }

        let bounds = merged.as_ref()?.get_column_bounds(0)?;
        let rows = keys.iter().map(|keys| keys.len()).sum();
        let size = KeyBitmap::size_for(bounds, JoinBloomFilter::size_for(rows))?;
        if size > self.bloom_max_size {
            return None;
        }
        let mut bitmap = KeyBitmap::try_new(bounds)?;
        if self.bloom_reservation.try_grow_optional(size).is_err() {
            return None;
        }
        if !keys.iter().all(|keys| bitmap.insert(keys.as_ref())) {
            self.bloom_reservation.free();
            return None;
        }
        let bitmap = BuildKeys::Exact(BuildLookup::new(Arc::new(bitmap)));
        *self.bloom.lock() = Some(bitmap.clone());
        // A single build has summarized its key range already.
        let pruning_bitmap = match members.as_slice() {
            [(_, PushdownStrategy::Map(_, bitmap), _)] => bitmap.clone(),
            _ => self.merged_pruning_bitmap(&members, merged.as_ref()),
        };
        Some(BloomLookupExpr::with_keys(
            self.on_right.clone(),
            bitmap,
            pruning_bitmap,
        ))
    }

    /// Whether the partitions' IN lists `lists` together still fit the limits a
    /// single build uses to pick an IN list (`hash_join_inlist_pushdown_max_size`
    /// and `hash_join_inlist_pushdown_max_distinct_values`).
    fn in_lists_fit<'a>(&self, lists: impl IntoIterator<Item = &'a dyn Array>) -> bool {
        let (values, bytes) = lists.into_iter().fold((0, 0), |(values, bytes), list| {
            (values + list.len(), bytes + list_bytes(list))
        });
        values <= self.in_list_max_values && bytes <= self.in_list_max_size
    }

    /// A bloom over every partition's keys, when the probe side is hash
    /// partitioned, every partition with rows reported a hash table and none was
    /// canceled. `pruning_bitmap` gives the summary of their key range.
    fn partitioned_bloom(
        &self,
        partitions: &[PartitionStatus],
        pruning_bitmap: impl FnOnce() -> Option<Arc<KeyRangeBitmap>>,
    ) -> Option<BloomLookupExpr> {
        if self.probe_range_partitioning.is_some() {
            return None;
        }
        let mut maps = Vec::with_capacity(partitions.len());
        for partition in partitions {
            match partition {
                PartitionStatus::Reported(data) => match &data.pushdown {
                    PushdownStrategy::Map(map, _) => maps.push(map.get()?),
                    PushdownStrategy::Empty => {}
                    PushdownStrategy::InList(_) => return None,
                },
                PartitionStatus::CanceledUnknown | PartitionStatus::Pending => {
                    return None;
                }
            }
        }
        if maps.is_empty() {
            return None;
        }
        self.bloom_lookup(
            &maps.iter().map(Arc::as_ref).collect::<Vec<_>>(),
            pruning_bitmap(),
        )
    }

    /// Report build-side data from a partition
    ///
    /// This unified method handles both CollectLeft and Partitioned modes. When all partitions
    /// have reported (barrier wait), the leader builds the appropriate filter expression:
    /// - CollectLeft: Simple conjunction of bounds and membership check
    /// - Partitioned: CASE expression routing to per-partition filters
    ///
    /// # Arguments
    /// * `data` - Build data including hash map, pushdown strategy, and bounds
    ///
    /// # Returns
    /// * `Result<()>` - Ok if successful, Err if filter update failed or mode mismatch
    pub(crate) async fn report_build_data(&self, data: PartitionBuildData) -> Result<()> {
        let finalize_input = {
            let mut guard = self.inner.lock();
            self.store_build_data(&mut guard, data)?;
            self.take_finalize_input_if_ready(&mut guard)
        };

        if let Some(finalize_input) = finalize_input {
            self.finish(finalize_input);
        }

        self.wait_for_completion().await
    }

    pub(crate) fn report_canceled_partition(&self, partition_id: usize) {
        let finalize_input = {
            let mut guard = self.inner.lock();
            self.store_canceled_partition(&mut guard, partition_id);
            self.take_finalize_input_if_ready(&mut guard)
        };

        if let Some(finalize_input) = finalize_input {
            self.finish(finalize_input);
        }
    }

    fn store_build_data(
        &self,
        guard: &mut AccumulatorState,
        data: PartitionBuildData,
    ) -> Result<()> {
        match (data, &mut guard.data) {
            (
                PartitionBuildData::Partitioned {
                    partition_id,
                    pushdown,
                    bounds,
                    keys_have_null,
                    keys,
                },
                AccumulatedBuildData::Partitioned {
                    partitions,
                    completed_partitions,
                },
            ) => {
                if matches!(partitions[partition_id], PartitionStatus::Pending) {
                    *completed_partitions += 1;
                }
                partitions[partition_id] = PartitionStatus::Reported(PartitionData {
                    bounds,
                    pushdown,
                    keys_have_null,
                    keys,
                });
            }
            (
                PartitionBuildData::CollectLeft {
                    pushdown,
                    bounds,
                    keys_have_null,
                    keys,
                },
                AccumulatedBuildData::CollectLeft { data },
            ) => {
                if matches!(data, PartitionStatus::Pending) {
                    *data = PartitionStatus::Reported(PartitionData {
                        bounds,
                        pushdown,
                        keys_have_null,
                        keys,
                    });
                }
            }
            _ => {
                return datafusion_common::internal_err!(
                    "Build data mode mismatch in report_build_data"
                );
            }
        }
        Ok(())
    }

    fn store_canceled_partition(
        &self,
        guard: &mut AccumulatorState,
        partition_id: usize,
    ) {
        if let AccumulatedBuildData::Partitioned {
            partitions,
            completed_partitions,
        } = &mut guard.data
            && matches!(partitions[partition_id], PartitionStatus::Pending)
        {
            partitions[partition_id] = PartitionStatus::CanceledUnknown;
            *completed_partitions += 1;
        }
    }

    fn take_finalize_input_if_ready(
        &self,
        guard: &mut AccumulatorState,
    ) -> Option<FinalizeInput> {
        if !matches!(guard.completion, CompletionState::Pending) {
            return None;
        }

        let finalize_input = match &mut guard.data {
            AccumulatedBuildData::Partitioned {
                partitions,
                completed_partitions,
            } if *completed_partitions == partitions.len() => {
                Some(FinalizeInput::Partitioned(
                    partitions.iter_mut().map(PartitionStatus::take).collect(),
                ))
            }
            AccumulatedBuildData::CollectLeft {
                data: data @ PartitionStatus::Reported(_),
            } => Some(FinalizeInput::CollectLeft(data.take())),
            _ => None,
        }?;

        guard.completion = CompletionState::Finalizing;
        Some(finalize_input)
    }

    fn finish(&self, finalize_input: FinalizeInput) {
        let result = self.build_filter(finalize_input).map_err(Arc::new);
        self.dynamic_filter.mark_complete();

        let mut guard = self.inner.lock();
        guard.completion = CompletionState::Ready(result);
        drop(guard);
        self.completion_notify.notify_waiters();
    }

    /// Counts a probe-side stream of the join that has ended. Once the last has, nothing
    /// evaluates the filter for the join: the build side's maps and bloom filter that it holds
    /// are let go, freeing them wherever the filter is still held.
    pub(crate) fn probe_finished(&self) {
        // Only the last: a stream more, of a plan run again unreset, counts below zero.
        if self.probing.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        let mut guard = self.inner.lock();
        let reported = match &mut guard.data {
            AccumulatedBuildData::Partitioned { partitions, .. } => {
                partitions.iter_mut().collect()
            }
            AccumulatedBuildData::CollectLeft { data } => vec![data],
        };
        for partition in reported {
            if let PartitionStatus::Reported(data) = partition {
                data.keys = None;
                if let PushdownStrategy::Map(map, _) = &data.pushdown {
                    map.release();
                }
            }
        }
        drop(guard);
        for map in self.in_list_maps.lock().drain(..) {
            map.release();
        }
        if let Some(bloom) = self.bloom.lock().take() {
            bloom.release();
        }
        self.bloom_reservation.free();
    }

    async fn wait_for_completion(&self) -> Result<()> {
        loop {
            let notified = {
                let guard = self.inner.lock();
                match &guard.completion {
                    CompletionState::Ready(Ok(())) => return Ok(()),
                    CompletionState::Ready(Err(err)) => {
                        return Err(DataFusionError::Shared(Arc::clone(err)));
                    }
                    CompletionState::Pending | CompletionState::Finalizing => {
                        self.completion_notify.notified()
                    }
                }
            };
            notified.await;
        }
    }

    fn publish(&self, expr: PhysicalExprRef) -> Result<()> {
        let selective = !expr
            .downcast_ref::<datafusion_physical_expr::expressions::Literal>()
            .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)));
        self.dynamic_filter.update(expr)?;
        if selective {
            self.publish_time.1.add_elapsed(self.publish_time.0);
        }
        Ok(())
    }

    fn build_filter(&self, finalize_input: FinalizeInput) -> Result<()> {
        match finalize_input {
            FinalizeInput::CollectLeft(partition) => {
                self.build_collect_left_filter(partition)
            }
            FinalizeInput::Partitioned(partitions) => {
                self.build_partitioned_filter(&partitions)
            }
        }
    }

    /// Builds the single global filter used by a collect-left join.
    fn build_collect_left_filter(&self, partition: PartitionStatus) -> Result<()> {
        let key_lookup = self.key_lookup(&[&partition]);
        match partition {
            PartitionStatus::Reported(PartitionData {
                bounds,
                pushdown,
                keys_have_null,
                keys: _,
            }) => {
                let bloom = key_lookup.or_else(|| match &pushdown {
                    PushdownStrategy::Map(map, pruning_bitmap) => {
                        map.get().and_then(|map| {
                            self.bloom_lookup(&[map.as_ref()], pruning_bitmap.clone())
                        })
                    }
                    _ => None,
                });
                let lookup = || {
                    create_membership_predicate(
                        &self.on_right,
                        pushdown.clone(),
                        &HASH_JOIN_SEED,
                        self.probe_schema.as_ref(),
                    )
                };
                let membership_expr: Option<PhysicalExprRef> = match bloom {
                    Some(bloom) => {
                        let bloom =
                            if cfg!(feature = "experimental-verified-parquet-probe")
                                && self.on_right.len() == 1
                                && let Some(check) = lookup()?
                            {
                                bloom.with_verification(check)
                            } else {
                                bloom
                            };
                        Some(Arc::new(bloom))
                    }
                    None => lookup()?,
                };
                let summaries = bounds.summaries().and_then(|summaries| {
                    informative(summaries.clone(), &self.key_summary_min_gaps)
                });
                let membership_expr = match (membership_expr, summaries) {
                    (Some(membership), Some(summaries)) => {
                        Some(with_key_summaries(membership, &self.on_right, summaries)?)
                    }
                    (membership, _) => membership,
                };
                let bounds_expr =
                    create_bounds_predicate(&self.on_right, &bounds, &self.probe_ranges);

                if let Some(filter_expr) =
                    combine_membership_and_bounds(membership_expr, bounds_expr)
                {
                    self.publish(
                        self.preserve_probe_nulls(filter_expr, keys_have_null)?,
                    )?;
                }
                Ok(())
            }
            PartitionStatus::Pending => datafusion_common::internal_err!(
                "attempted to finalize collect-left dynamic filter without reported build data"
            ),
            PartitionStatus::CanceledUnknown => datafusion_common::internal_err!(
                "collect-left dynamic filter cannot finalize with canceled build data"
            ),
        }
    }

    /// Builds one routed probe-side filter from finalized partitioned build data.
    /// Empty partitions reject their routed rows, while canceled partitions stay
    /// permissive because their build contents are unknown.
    fn build_partitioned_filter(&self, partitions: &[PartitionStatus]) -> Result<()> {
        let mut partition_filters = Vec::with_capacity(partitions.len());
        let mut real_partition_ids = Vec::new();
        let mut empty_partition_ids = Vec::new();
        let mut has_canceled_unknown = false;
        let mut keys_have_null = false;
        // Every non-empty partition's membership strategy and bounds, merged into
        // one membership filter below; `None` once a partition cannot be merged.
        let mut members = Some(Vec::with_capacity(partitions.len()));
        let mut merged_bounds: Option<PartitionBounds> = None;
        // Checked in one pass when the merged filter cannot express the partitions
        // (a canceled partition or an array map), for hash partitioning.
        let partitioned_lookup =
            if self.probe_range_partitioning.is_none() && !self.probe_key_grouped {
                self.partitioned_lookup(partitions)
            } else {
                None
            };

        for (partition_id, partition) in partitions.iter().cloned().enumerate() {
            match partition {
                PartitionStatus::Reported(PartitionData {
                    pushdown: PushdownStrategy::Empty,
                    ..
                }) => {
                    empty_partition_ids.push(partition_id);
                    partition_filters.push(lit(false));
                }
                PartitionStatus::Reported(PartitionData {
                    bounds,
                    pushdown,
                    keys_have_null: partition_keys_have_null,
                    keys: _,
                }) => {
                    real_partition_ids.push(partition_id);
                    keys_have_null |= partition_keys_have_null;
                    let mergeable = match &pushdown {
                        PushdownStrategy::Map(map, _) => map
                            .get()
                            .is_some_and(|map| matches!(map.as_ref(), Map::HashMap(_))),
                        PushdownStrategy::InList(_) => true,
                        PushdownStrategy::Empty => false,
                    };
                    members = members.filter(|_| mergeable).map(|mut members| {
                        members.push((partition_id, pushdown.clone(), bounds.clone()));
                        members
                    });
                    merged_bounds = Some(match merged_bounds {
                        None => bounds.clone(),
                        Some(merged) => merged.union(&bounds),
                    });

                    let membership_expr = create_membership_predicate(
                        &self.on_right,
                        pushdown,
                        &HASH_JOIN_SEED,
                        self.probe_schema.as_ref(),
                    )?;
                    let bounds_expr = create_bounds_predicate(
                        &self.on_right,
                        &bounds,
                        &self.probe_ranges,
                    );
                    let then_expr =
                        combine_membership_and_bounds(membership_expr, bounds_expr)
                            .unwrap_or_else(|| lit(true));
                    partition_filters.push(then_expr);
                }
                PartitionStatus::CanceledUnknown => {
                    has_canceled_unknown = true;
                    partition_filters.push(lit(true));
                    // Rows routed here must pass, which a merged filter cannot express.
                    members = None;
                    // A canceled partition's build content is unknown, so it
                    // may hold a NULL key.
                    keys_have_null = true;
                }
                PartitionStatus::Pending => {
                    return datafusion_common::internal_err!(
                        "attempted to finalize dynamic filter with pending partition"
                    );
                }
            }
        }

        let all_partitions_canceled = has_canceled_unknown
            && real_partition_ids.is_empty()
            && empty_partition_ids.is_empty();
        let all_partitions_empty = !has_canceled_unknown && real_partition_ids.is_empty();
        let one_non_empty_partition =
            !has_canceled_unknown && real_partition_ids.len() == 1;

        // One set of every partition's exact keys needs no routing. A Range partitioned
        // probe side keeps its routed filters.
        let key_lookup =
            if has_canceled_unknown || self.probe_range_partitioning.is_some() {
                None
            } else {
                self.key_lookup(&partitions.iter().collect::<Vec<_>>())
            };

        let filter_expr = if all_partitions_canceled {
            // No build data is known, so filtering any probe row could discard a match.
            lit(true)
        } else if all_partitions_empty {
            // No build row exists, so no probe row can match.
            lit(false)
        } else if let Some(lookup) = key_lookup {
            let bounds = merged_bounds.as_ref().and_then(|bounds| {
                create_bounds_predicate(&self.on_right, bounds, &self.probe_ranges)
            });
            combine_membership_and_bounds(Some(Arc::new(lookup)), bounds)
                .unwrap_or_else(|| lit(true))
        } else if one_non_empty_partition {
            // Only one build partition contains rows, so its filter covers every
            // possible probe match without routing.
            Arc::clone(&partition_filters[real_partition_ids[0]])
        } else if self.probe_key_grouped {
            // Source-declared key groups: no expression routes a probe row to its
            // partition, so check the keys of every partition.
            self.unrouted_filter(partitions, members.as_deref(), merged_bounds.as_ref())?
                .unwrap_or_else(|| lit(true))
        } else if let Some(bloom) = self.partitioned_bloom(partitions, || {
            members.as_deref().and_then(|members| {
                self.merged_pruning_bitmap(members, merged_bounds.as_ref())
            })
        }) {
            // Hash partitioning, every partition with a hash table: one check per
            // row in a bloom over all of their keys, within the range of all
            // build-side keys. Hash partitioning routes a probe key to its build
            // table, so a single key can be verified against that table.
            let bloom = if cfg!(feature = "experimental-verified-parquet-probe")
                && self.on_right.len() == 1
                && let Some(check) = &partitioned_lookup
            {
                bloom.with_verification(Arc::clone(check))
            } else {
                bloom
            };
            let bloom: PhysicalExprRef = Arc::new(bloom);
            let bounds = merged_bounds.as_ref().and_then(|bounds| {
                create_bounds_predicate(&self.on_right, bounds, &self.probe_ranges)
            });
            combine_membership_and_bounds(Some(bloom), bounds)
                .unwrap_or_else(|| lit(true))
        } else if let Some(members) = members {
            self.merged_membership_filter(
                &members,
                merged_bounds,
                partition_filters.len(),
            )?
        } else if let Some(lookup) = partitioned_lookup {
            // One lookup per row in the table of its partition, within the range
            // of all build-side keys, which pruning can use. Rows routed to a
            // canceled partition pass, so no range bounds them then.
            let bounds =
                merged_bounds
                    .filter(|_| !has_canceled_unknown)
                    .and_then(|bounds| {
                        create_bounds_predicate(
                            &self.on_right,
                            &bounds,
                            &self.probe_ranges,
                        )
                    });
            combine_membership_and_bounds(Some(lookup), bounds)
                .unwrap_or_else(|| lit(true))
        } else {
            // Builds the shared sparse `CASE` for partition filter routing.
            // Without cancellation, omitted branches are known empty and safely fall
            // through to `ELSE false`. With cancellation, omitted canceled partitions
            // have unknown contents and must fall through to `ELSE true`, so known-empty
            // partitions are emitted explicitly as false branches.
            let mut branches = if has_canceled_unknown {
                empty_partition_ids
                    .iter()
                    .map(|&partition_id| (lit(partition_id as u64), lit(false)))
                    .collect::<Vec<_>>()
            } else {
                vec![]
            };
            branches.extend(real_partition_ids.iter().map(|&partition_id| {
                (
                    lit(partition_id as u64),
                    Arc::clone(&partition_filters[partition_id]),
                )
            }));

            let routing_expr = if let Some(range_partitioning) =
                &self.probe_range_partitioning
            {
                // Routes probe rows with the partition id selected by [`RangeExpr`].
                // CASE range_partition(keys)
                //   WHEN empty_partition_id THEN false  -- only when cancellation exists
                //   WHEN real_partition_id THEN F(real_partition_id)
                //   ...
                //   ELSE has_canceled_unknown
                // END
                assert_or_internal_err!(
                    partition_filters.len() == range_partitioning.partition_count(),
                    "Dynamic filter partition count {} does not match Range partition count {}",
                    partition_filters.len(),
                    range_partitioning.partition_count()
                );
                Arc::new(RangeExpr::try_new_with_schema(
                    self.on_right.clone(),
                    range_partitioning,
                    &self.probe_schema,
                )?) as Arc<dyn PhysicalExpr>
            } else {
                // Routes probe rows with the same `hash(keys) % partition_count` expression used
                // by Hash repartitioning.
                // CASE hash(keys) % partition_count
                //   WHEN empty_partition_id THEN false  -- only when cancellation exists
                //   WHEN real_partition_id THEN F(real_partition_id)
                //   ...
                //   ELSE has_canceled_unknown
                // END
                let routing_hash_expr = Arc::new(HashExpr::new(
                    self.on_right.clone(),
                    self.repartition_random_state.clone(),
                    "hash_repartition".to_string(),
                )) as Arc<dyn PhysicalExpr>;
                Arc::new(BinaryExpr::new(
                    routing_hash_expr,
                    Operator::Modulo,
                    lit(partition_filters.len() as u64),
                )) as Arc<dyn PhysicalExpr>
            };

            Arc::new(CaseExpr::try_new(
                Some(routing_expr),
                branches,
                Some(lit(has_canceled_unknown)),
            )?)
        };

        // Statistics are tested against the union of the partitions' summaries,
        // when every partition is known and each with rows summarized its keys.
        let reported: Vec<&PartitionData> = partitions
            .iter()
            .filter_map(|partition| match partition {
                PartitionStatus::Reported(data)
                    if !matches!(data.pushdown, PushdownStrategy::Empty) =>
                {
                    Some(data)
                }
                _ => None,
            })
            .collect();
        let filter_expr = match union_key_summaries(
            &reported,
            self.on_right.len(),
            self.key_summary_max_intervals,
            &self.key_summary_min_gaps,
        ) {
            Some(summaries) if !has_canceled_unknown && !reported.is_empty() => {
                with_key_summaries(filter_expr, &self.on_right, summaries)?
            }
            _ => filter_expr,
        };

        self.publish(self.preserve_probe_nulls(filter_expr, keys_have_null)?)
    }

    /// `members` holds each non-empty partition's id, strategy (an IN list or a
    /// hash table) and bounds, out of `num_partitions` partitions.
    fn merged_membership_filter(
        &self,
        members: &[(usize, PushdownStrategy, PartitionBounds)],
        merged_bounds: Option<PartitionBounds>,
        num_partitions: usize,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let lists = members
            .iter()
            .filter_map(|(_, pushdown, _)| match pushdown {
                PushdownStrategy::InList(values) => Some(values),
                _ => None,
            })
            .collect::<Vec<_>>();

        // Every partition is an IN list, and together they still fit the limits a
        // single build uses to pick an IN list: one combined list keeps the
        // statistics and bloom filter pruning an IN list allows. Each partition
        // lists its keys under the limits, but together they can hold many times
        // more: past them, a bloom filter of their keys checks each row, as a
        // collected build of as many keys would use one (a long IN list costs more
        // per row and prunes no more row groups). Without room for a bloom, or with
        // a partition that has a hash table, each row is looked up in its
        // partition's table, with a pruning bitmap.
        let all_in_lists = lists.len() == members.len();
        let fits = all_in_lists && self.in_lists_fit(lists.iter().map(|l| l.as_ref()));
        let bloom = if all_in_lists && !fits {
            let union = concat(&lists.iter().map(|l| l.as_ref()).collect::<Vec<_>>())?;
            self.bloom_of_values(
                &union,
                self.merged_pruning_bitmap(members, merged_bounds.as_ref()),
            )?
        } else {
            None
        };
        let membership: PhysicalExprRef = if let Some(bloom) = bloom {
            Arc::new(bloom)
        } else if fits {
            let values = concat(&lists.iter().map(|l| l.as_ref()).collect::<Vec<_>>())?;
            create_membership_predicate(
                &self.on_right,
                PushdownStrategy::InList(values),
                &HASH_JOIN_SEED,
                self.probe_schema.as_ref(),
            )?
            .expect("an IN list always has a membership predicate")
        } else {
            // Each probe row is looked up in the table of the partition its key
            // routes to, so the partitions' tables are shared as they are: no
            // merged table to build while every probe stream waits on the filter.
            let mut maps = vec![None; num_partitions];
            for (partition_id, pushdown, _) in members {
                maps[*partition_id] = Some(match pushdown {
                    PushdownStrategy::Map(map, _) => Arc::clone(map),
                    PushdownStrategy::InList(values) => self.in_list_hash_map(values)?,
                    PushdownStrategy::Empty => {
                        return internal_err!("empty partitions have no members");
                    }
                });
            }
            Arc::new(HashTableLookupExpr::shared(
                self.on_right.clone(),
                HASH_JOIN_SEED,
                Some(self.partition_router(num_partitions)?),
                maps,
                String::from("hash_lookup"),
                self.merged_pruning_bitmap(members, merged_bounds.as_ref()),
            )?)
        };

        let bounds = merged_bounds.and_then(|bounds| {
            create_bounds_predicate(&self.on_right, &bounds, &self.probe_ranges)
        });
        Ok(combine_membership_and_bounds(Some(membership), bounds)
            .expect("membership predicate is always present"))
    }

    /// A check of each probe row against the keys of every partition, for a probe
    /// side whose partitioning no expression can route a row by: a bloom filter
    /// over all of their keys if one fits, else one IN list of all of their
    /// values if every partition has one, within the range of all of their keys.
    /// `None` if a partition's keys are unknown or nothing bounds them.
    fn unrouted_filter(
        &self,
        partitions: &[PartitionStatus],
        members: Option<&[(usize, PushdownStrategy, PartitionBounds)]>,
        merged_bounds: Option<&PartitionBounds>,
    ) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        if partitions
            .iter()
            .any(|partition| !matches!(partition, PartitionStatus::Reported(_)))
        {
            return Ok(None);
        }
        let bloom = self.partitioned_bloom(partitions, || {
            members.and_then(|members| self.merged_pruning_bitmap(members, merged_bounds))
        });
        let membership = match bloom {
            Some(bloom) => Some(Arc::new(bloom) as PhysicalExprRef),
            None => {
                let mut lists = Vec::with_capacity(partitions.len());
                for partition in partitions {
                    if let PartitionStatus::Reported(data) = partition {
                        match &data.pushdown {
                            PushdownStrategy::InList(list) => lists.push(list.as_ref()),
                            PushdownStrategy::Empty => {}
                            PushdownStrategy::Map(..) => {
                                lists.clear();
                                break;
                            }
                        }
                    }
                }
                if lists.is_empty() {
                    None
                } else {
                    // Past the IN list limits, a bloom filter of the listed keys
                    // checks the rows, as in a routed partitioned join.
                    let fits = self.in_lists_fit(lists.iter().copied());
                    let union = concat(&lists)?;
                    let bloom = if fits {
                        None
                    } else {
                        self.bloom_of_values(
                            &union,
                            members.and_then(|members| {
                                self.merged_pruning_bitmap(members, merged_bounds)
                            }),
                        )?
                    };
                    match bloom {
                        Some(bloom) => Some(Arc::new(bloom) as PhysicalExprRef),
                        None => create_membership_predicate(
                            &self.on_right,
                            PushdownStrategy::InList(union),
                            &HASH_JOIN_SEED,
                            self.probe_schema.as_ref(),
                        )?,
                    }
                }
            }
        };
        let bounds = merged_bounds.and_then(|bounds| {
            create_bounds_predicate(&self.on_right, bounds, &self.probe_ranges)
        });
        Ok(combine_membership_and_bounds(membership, bounds))
    }

    /// How probe rows find their build partition: as the probe side was
    /// partitioned.
    fn partition_router(&self, num_partitions: usize) -> Result<PartitionRouter> {
        Ok(match &self.probe_range_partitioning {
            Some(range_partitioning) => {
                assert_or_internal_err!(
                    num_partitions == range_partitioning.partition_count(),
                    "Dynamic filter partition count {} does not match Range partition count {}",
                    num_partitions,
                    range_partitioning.partition_count()
                );
                PartitionRouter::Range(Arc::new(RangeExpr::try_new_with_schema(
                    self.on_right.clone(),
                    range_partitioning,
                    &self.probe_schema,
                )?))
            }
            None => PartitionRouter::Hash(self.repartition_random_state.clone()),
        })
    }

    /// A hash table of an IN list partition's keys, hashed as the probe side
    /// hashes its join keys: one column per join key. The join lets it go with the
    /// build side's maps.
    fn in_list_hash_map(&self, values: &ArrayRef) -> Result<Arc<BuildLookup<Map>>> {
        let columns = match values.as_struct_opt() {
            Some(columns) if self.on_right.len() > 1 => columns.columns(),
            _ => std::slice::from_ref(values),
        };
        let mut hashes = vec![0; values.len()];
        create_hashes(columns, HASH_JOIN_SEED.random_state(), &mut hashes)?;
        let mut map = JoinHashMapU32::with_capacity(hashes.len());
        map.update_from_iter(Box::new(hashes.iter().enumerate()), 0);
        let map = BuildLookup::new(Arc::new(Map::HashMap(Box::new(map))));
        self.in_list_maps.lock().push(Arc::clone(&map));
        Ok(map)
    }

    /// Container pruning reads one bitmap, so merge the partitions' key ranges:
    /// a hash table's bitmap, an IN list's keys, or else a partition's whole
    /// bounds. `None` when no partition narrows its bounds, as the bounds
    /// predicate already prunes that much.
    fn merged_pruning_bitmap(
        &self,
        members: &[(usize, PushdownStrategy, PartitionBounds)],
        merged_bounds: Option<&PartitionBounds>,
    ) -> Option<Arc<KeyRangeBitmap>> {
        if self.on_right.len() != 1 {
            return None;
        }
        let merged = merged_bounds?.get_column_bounds(0)?;
        let parts = members
            .iter()
            .map(|(_, pushdown, bounds)| match pushdown {
                PushdownStrategy::Map(_, Some(bitmap)) => {
                    Some(KeyRangePart::Bitmap(bitmap))
                }
                PushdownStrategy::InList(keys) => Some(KeyRangePart::Keys(keys.as_ref())),
                _ => bounds
                    .get_column_bounds(0)
                    .map(|bounds| KeyRangePart::Range {
                        min: &bounds.min,
                        max: &bounds.max,
                    }),
            })
            .collect::<Option<Vec<_>>>()?;
        if parts
            .iter()
            .all(|part| matches!(part, KeyRangePart::Range { .. }))
        {
            return None;
        }
        KeyRangeBitmap::union(&merged.min, &merged.max, &parts).map(Arc::new)
    }

    /// A [`PartitionedLookupExpr`] over the partitions' hash tables, if some
    /// partition has one and none has an `IN` list. A pending partition is
    /// rejected by [`Self::build_partitioned_filter`].
    fn partitioned_lookup(
        &self,
        partitions: &[PartitionStatus],
    ) -> Option<Arc<dyn PhysicalExpr>> {
        if !partitions.iter().any(|partition| {
            matches!(partition, PartitionStatus::Reported(data)
                if matches!(data.pushdown, PushdownStrategy::Map(..)))
        }) {
            return None;
        }
        let mut memberships = Vec::with_capacity(partitions.len());
        for partition in partitions {
            memberships.push(match partition {
                PartitionStatus::Reported(data) => match &data.pushdown {
                    PushdownStrategy::Map(map, _) => {
                        PartitionMembership::Map(Arc::clone(map))
                    }
                    PushdownStrategy::Empty => PartitionMembership::Empty,
                    PushdownStrategy::InList(_) => return None,
                },
                PartitionStatus::CanceledUnknown | PartitionStatus::Pending => {
                    PartitionMembership::Unknown
                }
            });
        }
        Some(Arc::new(PartitionedLookupExpr::new(
            self.on_right.clone(),
            self.repartition_random_state.clone(),
            HASH_JOIN_SEED,
            memberships.into(),
        )))
    }

    /// Keeps probe rows with a NULL key when the join semantics need them.
    ///
    /// The build-side predicate drops probe rows whose key is NULL. A null-aware join
    /// needs a NULL value key to reach the join for `NOT IN` three-valued logic, and a
    /// null-equal join needs NULL keys to match build-side NULLs.
    ///
    /// For a null-aware join, only the `NOT IN` value keys `on_right[..V]` need the
    /// escape, while `on_right[V..]` are correlation scope keys: a NULL in any element
    /// of a multi-column value key can make the tuple comparison UNKNOWN. For a
    /// null-equal join, every nullable key needs the escape.
    fn preserve_probe_nulls(
        &self,
        filter_expr: Arc<dyn PhysicalExpr>,
        build_keys_have_null: bool,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        // A null-aware anti join needs every probe NULL no matter what the build holds: one
        // probe NULL makes `NOT IN` unknown for every build row. A null-equal join needs probe
        // NULLs only to match an actual build-side NULL, so a NULL-free build keeps the filter
        // at full selectivity.
        let needs_probe_nulls = self.not_in.is_some()
            || (self.null_equality == NullEquality::NullEqualsNull
                && build_keys_have_null);
        if !needs_probe_nulls {
            return Ok(filter_expr);
        }
        let keys = match self.not_in {
            Some(mode) => {
                let value_keys = mode.value_keys();
                assert_or_internal_err!(
                    (1..=self.on_right.len()).contains(&value_keys),
                    "null-aware join must have between 1 and {} value keys, got {value_keys}",
                    self.on_right.len()
                );
                &self.on_right[..value_keys]
            }
            None => self.on_right.as_slice(),
        };

        // Only a key that can actually be NULL needs the disjunct; a NOT NULL key
        // never widens the filter.
        let mut any_key_is_null: Option<Arc<dyn PhysicalExpr>> = None;
        for key in keys {
            // `nullable` fails only when a key is out of sync with the probe schema. That is
            // a construction bug, so surface it instead of widening around it.
            if !key.nullable(&self.probe_schema)? {
                continue;
            }
            let is_null =
                Arc::new(IsNullExpr::new(Arc::clone(key))) as Arc<dyn PhysicalExpr>;
            any_key_is_null = Some(match any_key_is_null {
                Some(acc) => Arc::new(BinaryExpr::new(acc, Operator::Or, is_null)) as _,
                None => is_null,
            });
        }
        // Cheap null check first short-circuits before the costlier dynamic filter.
        Ok(match any_key_is_null {
            Some(any_key_is_null) => {
                Arc::new(BinaryExpr::new(any_key_is_null, Operator::Or, filter_expr))
            }
            None => filter_expr,
        })
    }
}

impl fmt::Debug for SharedBuildAccumulator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SharedBuildAccumulator")
    }
}

#[cfg(test)]
fn test_bloom_reservation() -> MemoryReservation {
    use datafusion_execution::memory_pool::{
        MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    MemoryConsumer::new("test").register(&pool)
}

#[cfg(test)]
pub(super) fn make_partitioned_accumulator_for_test(
    num_partitions: usize,
) -> SharedBuildAccumulator {
    let probe_schema = Arc::new(Schema::new(vec![Field::new(
        "probe_key",
        DataType::Int32,
        false,
    )]));
    let dynamic_filter = Arc::new(DynamicFilterPhysicalExpr::new(vec![], lit(true)));
    SharedBuildAccumulator {
        inner: Mutex::new(AccumulatorState {
            data: AccumulatedBuildData::Partitioned {
                partitions: vec![PartitionStatus::Pending; num_partitions],
                completed_partitions: 0,
            },
            completion: CompletionState::Pending,
        }),
        completion_notify: Notify::new(),
        publish_time: (Instant::now(), Time::new()),
        dynamic_filter,
        on_right: vec![],
        repartition_random_state: SeededRandomState::with_seed(1),
        probe_schema,
        probe_ranges: vec![],
        probe_range_partitioning: None,
        probe_key_grouped: false,
        null_equality: NullEquality::NullEqualsNothing,
        not_in: None,
        in_list_max_size: 128 * 1024,
        in_list_max_values: 150,
        bloom_max_size: 0,
        bloom_reservation: test_bloom_reservation(),
        bloom: Mutex::new(None),
        in_list_maps: Mutex::new(vec![]),
        probing: AtomicIsize::new(1),
        key_summary_max_intervals: datafusion_common::key_summary::DEFAULT_MAX_INTERVALS,
        key_summary_min_gaps: vec![],
    }
}

#[cfg(test)]
pub(super) fn completed_partitions_for_test(acc: &SharedBuildAccumulator) -> usize {
    let guard = acc.inner.lock();
    let AccumulatedBuildData::Partitioned {
        completed_partitions,
        ..
    } = &guard.data
    else {
        panic!("expected partitioned accumulator");
    };
    *completed_partitions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joins::hash_join::not_in::{NotInOutput, NotInScope};

    use crate::joins::join_hash_map::JoinHashMapU32;
    use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int32Array};
    use arrow::compute::SortOptions;
    use arrow::record_batch::RecordBatch;
    use datafusion_common::SplitPoint;
    use datafusion_physical_expr::{
        PhysicalSortExpr,
        expressions::{Column, Literal},
    };

    fn test_on_right() -> Vec<PhysicalExprRef> {
        vec![Arc::new(Column::new("probe_key", 0))]
    }

    fn test_probe_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "probe_key",
            DataType::Int32,
            false,
        )]))
    }

    fn test_dynamic_filter(
        on_right: &[PhysicalExprRef],
    ) -> Arc<DynamicFilterPhysicalExpr> {
        Arc::new(DynamicFilterPhysicalExpr::new(on_right.to_vec(), lit(true)))
    }

    fn make_accumulator_for_test(
        data: AccumulatedBuildData,
        on_right: Vec<PhysicalExprRef>,
    ) -> SharedBuildAccumulator {
        let dynamic_filter = test_dynamic_filter(&on_right);
        SharedBuildAccumulator {
            inner: Mutex::new(AccumulatorState {
                data,
                completion: CompletionState::Pending,
            }),
            completion_notify: Notify::new(),
            publish_time: (Instant::now(), Time::new()),
            dynamic_filter,
            on_right,
            repartition_random_state: SeededRandomState::with_seed(1),
            probe_schema: test_probe_schema(),
            probe_ranges: vec![],
            probe_range_partitioning: None,
            probe_key_grouped: false,
            null_equality: NullEquality::NullEqualsNothing,
            not_in: None,
            in_list_max_size: 128 * 1024,
            in_list_max_values: 150,
            bloom_max_size: 0,
            bloom_reservation: test_bloom_reservation(),
            bloom: Mutex::new(None),
            in_list_maps: Mutex::new(vec![]),
            probing: AtomicIsize::new(1),
            key_summary_max_intervals:
                datafusion_common::key_summary::DEFAULT_MAX_INTERVALS,
            key_summary_min_gaps: vec![],
        }
    }

    fn make_collect_left_accumulator_for_test() -> SharedBuildAccumulator {
        make_accumulator_for_test(
            AccumulatedBuildData::CollectLeft {
                data: PartitionStatus::Pending,
            },
            test_on_right(),
        )
    }

    fn make_partitioned_expr_accumulator_for_test(
        num_partitions: usize,
    ) -> SharedBuildAccumulator {
        make_accumulator_for_test(
            AccumulatedBuildData::Partitioned {
                partitions: vec![PartitionStatus::Pending; num_partitions],
                completed_partitions: 0,
            },
            test_on_right(),
        )
    }

    fn in_list(values: &[i32]) -> PushdownStrategy {
        PushdownStrategy::InList(Arc::new(Int32Array::from(values.to_vec())) as ArrayRef)
    }

    fn bounds(min: i32, max: i32) -> PartitionBounds {
        PartitionBounds::new(vec![ColumnBounds::new(
            ScalarValue::Int32(Some(min)),
            ScalarValue::Int32(Some(max)),
        )])
    }

    fn no_bounds() -> PartitionBounds {
        PartitionBounds::new(vec![])
    }

    fn reported(pushdown: PushdownStrategy, bounds: PartitionBounds) -> PartitionStatus {
        PartitionStatus::Reported(PartitionData {
            pushdown,
            bounds,
            keys_have_null: false,
            keys: None,
        })
    }

    fn current_expr(acc: &SharedBuildAccumulator) -> PhysicalExprRef {
        acc.dynamic_filter
            .current()
            .expect("dynamic filter current expression should be available")
    }

    fn in_list_expr(expr: &PhysicalExprRef) -> &InListExpr {
        expr.downcast_ref::<InListExpr>()
            .expect("expected InListExpr dynamic filter")
    }

    fn assert_in_list_column_values(
        expr: &PhysicalExprRef,
        expected_column_name: &str,
        expected_column_index: usize,
        expected_values: &[i32],
    ) {
        let in_list = in_list_expr(expr);
        let column = in_list
            .expr()
            .downcast_ref::<Column>()
            .expect("expected InListExpr child column");
        assert_eq!(column.name(), expected_column_name);
        assert_eq!(column.index(), expected_column_index);

        let actual_values = in_list
            .list()
            .iter()
            .map(|expr| {
                let literal = expr
                    .downcast_ref::<Literal>()
                    .expect("expected InListExpr literal value");
                match literal.value() {
                    ScalarValue::Int32(Some(value)) => *value,
                    value => panic!("expected Int32 in-list value, got {value:?}"),
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(actual_values, expected_values);
    }

    fn binary_expr(expr: &PhysicalExprRef) -> &BinaryExpr {
        expr.downcast_ref::<BinaryExpr>()
            .expect("expected BinaryExpr dynamic filter")
    }

    fn case_expr(expr: &PhysicalExprRef) -> &CaseExpr {
        expr.downcast_ref::<CaseExpr>()
            .expect("expected CaseExpr dynamic filter")
    }

    fn assert_literal_bool(expr: &PhysicalExprRef, expected: bool) {
        let literal = expr
            .downcast_ref::<Literal>()
            .expect("expected literal bool dynamic filter");
        assert_eq!(literal.value(), &ScalarValue::Boolean(Some(expected)));
    }

    fn assert_top_binary_op(expr: &PhysicalExprRef, expected: Operator) {
        assert_eq!(binary_expr(expr).op(), &expected);
    }

    fn partitioned_state(acc: &SharedBuildAccumulator) -> (Vec<PartitionStatus>, usize) {
        let guard = acc.inner.lock();
        let AccumulatedBuildData::Partitioned {
            partitions,
            completed_partitions,
        } = &guard.data
        else {
            panic!("expected partitioned accumulator");
        };
        (partitions.clone(), *completed_partitions)
    }

    #[test]
    fn bounds_the_probe_range_lies_within_are_left_out() {
        let probe = |min, max| {
            vec![Some(ColumnBounds::new(
                ScalarValue::Int32(Some(min)),
                ScalarValue::Int32(Some(max)),
            ))]
        };
        let on_right = test_on_right();
        let predicate = |probe_ranges: &[Option<ColumnBounds>]| {
            create_bounds_predicate(&on_right, &bounds(10, 20), probe_ranges)
                .map(|expr| expr.to_string())
        };
        assert_eq!(
            predicate(&[None]).as_deref(),
            Some("probe_key@0 >= 10 AND probe_key@0 <= 20")
        );
        assert_eq!(
            predicate(&probe(10, 30)).as_deref(),
            Some("probe_key@0 <= 20")
        );
        assert_eq!(
            predicate(&probe(0, 20)).as_deref(),
            Some("probe_key@0 >= 10")
        );
        assert_eq!(predicate(&probe(12, 18)), None);
        // A bound that cuts off under 1% of the probe range is left out too.
        let slivers =
            create_bounds_predicate(&on_right, &bounds(10, 1990), &probe(0, 2000));
        assert!(slivers.is_none());
        let cut = create_bounds_predicate(&on_right, &bounds(30, 1990), &probe(0, 2000));
        assert_eq!(cut.unwrap().to_string(), "probe_key@0 >= 30");
    }

    #[test]
    fn collect_left_updates_with_membership_only() {
        let acc = make_collect_left_accumulator_for_test();

        acc.build_filter(FinalizeInput::CollectLeft(reported(
            in_list(&[1, 2, 3]),
            no_bounds(),
        )))
        .unwrap();

        let expr = current_expr(&acc);
        assert_in_list_column_values(&expr, "probe_key", 0, &[1, 2, 3]);
        assert!(acc.publish_time.1.value() > 0);
    }

    #[test]
    fn collect_left_updates_with_bounds_only() {
        let acc = make_collect_left_accumulator_for_test();

        acc.build_filter(FinalizeInput::CollectLeft(reported(
            PushdownStrategy::Empty,
            bounds(10, 20),
        )))
        .unwrap();

        let expr = current_expr(&acc);
        assert_top_binary_op(&expr, Operator::And);
    }

    #[test]
    fn collect_left_empty_build_data_does_not_update_filter() {
        let acc = make_collect_left_accumulator_for_test();
        let initial_generation = acc.dynamic_filter.snapshot_generation();

        acc.build_filter(FinalizeInput::CollectLeft(reported(
            PushdownStrategy::Empty,
            no_bounds(),
        )))
        .unwrap();

        assert_eq!(
            acc.dynamic_filter.snapshot_generation(),
            initial_generation,
            "empty CollectLeft input must not update with a no-op filter"
        );
        assert_eq!(acc.publish_time.1.value(), 0);
        let expr = current_expr(&acc);
        assert_literal_bool(&expr, true);
    }

    fn hash_map() -> PushdownStrategy {
        PushdownStrategy::Map(
            BuildLookup::new(Arc::new(Map::HashMap(Box::new(
                JoinHashMapU32::with_capacity(1),
            )))),
            None,
        )
    }

    #[test]
    fn partitioned_hash_map_partitions_route_without_case() {
        let acc = make_partitioned_expr_accumulator_for_test(3);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(hash_map(), bounds(5, 10)),
            reported(PushdownStrategy::Empty, no_bounds()),
            reported(hash_map(), bounds(1, 7)),
        ]))
        .unwrap();

        let expr = current_expr(&acc);
        assert!(expr.downcast_ref::<CaseExpr>().is_none());
        assert_eq!(
            expr.to_string(),
            "probe_key@0 >= 1 AND probe_key@0 <= 10 AND hash_lookup"
        );
    }

    /// A hash table holding `keys`, hashed as the build side hashes them.
    #[cfg(not(feature = "force_hash_collisions"))]
    fn hash_map_of(keys: &[i32]) -> PushdownStrategy {
        use crate::joins::join_hash_map::JoinHashMapType;
        let keys: ArrayRef = Arc::new(Int32Array::from(keys.to_vec()));
        let mut hashes = vec![0; keys.len()];
        create_hashes([&keys], HASH_JOIN_SEED.random_state(), &mut hashes).unwrap();
        let mut map = JoinHashMapU32::with_capacity(keys.len());
        map.update_from_iter(Box::new(hashes.iter().enumerate()), 0);
        PushdownStrategy::Map(
            BuildLookup::new(Arc::new(Map::HashMap(Box::new(map)))),
            None,
        )
    }

    /// Splits `keys` across `num_partitions` build partitions as hash
    /// repartitioning would, reporting each non-empty partition with the
    /// strategy `strategy` picks for it.
    #[cfg(not(feature = "force_hash_collisions"))]
    fn routed_partitions(
        acc: &SharedBuildAccumulator,
        num_partitions: usize,
        keys: &[i32],
        strategy: impl Fn(usize, &[i32]) -> PushdownStrategy,
    ) -> Vec<PartitionStatus> {
        let array: ArrayRef = Arc::new(Int32Array::from(keys.to_vec()));
        let mut hashes = vec![0; keys.len()];
        create_hashes(
            [&array],
            acc.repartition_random_state.random_state(),
            &mut hashes,
        )
        .unwrap();
        (0..num_partitions)
            .map(|partition| {
                let held: Vec<i32> = keys
                    .iter()
                    .zip(&hashes)
                    .filter(|(_, hash)| *hash % num_partitions as u64 == partition as u64)
                    .map(|(key, _)| *key)
                    .collect();
                if held.is_empty() {
                    reported(PushdownStrategy::Empty, no_bounds())
                } else {
                    reported(strategy(partition, &held), no_bounds())
                }
            })
            .collect()
    }

    /// Partitions that chose an IN list and partitions that chose a hash table
    /// merge into one lookup without a `CASE`: a probe row passes exactly when
    /// the partition its key routes to holds the key.
    #[test]
    #[cfg(not(feature = "force_hash_collisions"))]
    fn partitioned_in_list_and_hash_map_partitions_merge() {
        let acc = make_partitioned_expr_accumulator_for_test(4);
        let build: Vec<i32> = (0..40).step_by(2).collect();

        acc.build_filter(FinalizeInput::Partitioned(routed_partitions(
            &acc,
            4,
            &build,
            |partition, keys| {
                if partition % 2 == 0 {
                    hash_map_of(keys)
                } else {
                    in_list(keys)
                }
            },
        )))
        .unwrap();

        assert!(
            current_expr(&acc).downcast_ref::<CaseExpr>().is_none(),
            "expected a merged lookup, got: {}",
            current_expr(&acc)
        );
        let probe: Vec<i32> = (0..40).collect();
        let expected: Vec<bool> = probe.iter().map(|key| key % 2 == 0).collect();
        assert_matches(&acc, &probe, &expected);
    }

    /// IN list partitions whose combined list passes the IN list limits merge
    /// into a hash lookup rather than one oversized IN list, which must still
    /// accept every partition's keys.
    #[test]
    #[cfg(not(feature = "force_hash_collisions"))]
    fn partitioned_in_lists_past_limit_merge_into_hash_lookup() {
        let mut acc = make_partitioned_expr_accumulator_for_test(3);
        acc.in_list_max_values = 2;
        let build: Vec<i32> = (1..=9).collect();

        acc.build_filter(FinalizeInput::Partitioned(routed_partitions(
            &acc,
            3,
            &build,
            |_, keys| in_list(keys),
        )))
        .unwrap();

        let expr = current_expr(&acc);
        assert!(
            expr.downcast_ref::<CaseExpr>().is_none()
                && expr.downcast_ref::<InListExpr>().is_none(),
            "expected a hash lookup, got: {expr}"
        );
        let probe: Vec<i32> = (0..20).collect();
        let expected: Vec<bool> = probe.iter().map(|key| (1..=9).contains(key)).collect();
        assert_matches(&acc, &probe, &expected);
    }

    /// Evaluates the current filter over probe keys `keys`.
    #[cfg(not(feature = "force_hash_collisions"))]
    fn assert_matches(acc: &SharedBuildAccumulator, keys: &[i32], expected: &[bool]) {
        let probe = RecordBatch::try_new(
            test_probe_schema(),
            vec![Arc::new(Int32Array::from(keys.to_vec()))],
        )
        .unwrap();
        let matched = current_expr(acc)
            .evaluate(&probe)
            .unwrap()
            .into_array(keys.len())
            .unwrap();
        assert_eq!(matched.as_boolean(), &BooleanArray::from(expected.to_vec()));
    }

    #[test]
    fn partitioned_one_real_partition_with_rest_empty_skips_case() {
        let acc = make_partitioned_expr_accumulator_for_test(3);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(PushdownStrategy::Empty, no_bounds()),
            reported(in_list(&[2]), no_bounds()),
            reported(PushdownStrategy::Empty, no_bounds()),
        ]))
        .unwrap();

        let expr = current_expr(&acc);
        in_list_expr(&expr);
        assert!(expr.downcast_ref::<CaseExpr>().is_none());
    }

    #[test]
    fn partitioned_lookup_checks_each_partition() -> Result<()> {
        use crate::joins::join_hash_map::{JoinHashMapType, JoinHashMapU32};
        use datafusion_common::hash_utils::create_hashes;

        let acc = make_partitioned_expr_accumulator_for_test(3);
        let probe: Vec<i32> = (0..64).collect();
        let probe_array: ArrayRef = Arc::new(Int32Array::from(probe.clone()));
        let mut routes = vec![0; probe.len()];
        create_hashes(
            &[Arc::clone(&probe_array)],
            acc.repartition_random_state.random_state(),
            &mut routes,
        )?;
        let mut lookups = vec![0; probe.len()];
        create_hashes(
            &[Arc::clone(&probe_array)],
            HASH_JOIN_SEED.random_state(),
            &mut lookups,
        )?;
        // Partition 0 holds the even keys routed to it, 1 is empty and 2 was
        // canceled.
        let mut map = JoinHashMapU32::with_capacity(probe.len());
        let held: Vec<(usize, &u64)> = lookups
            .iter()
            .enumerate()
            .filter(|(row, _)| routes[*row].is_multiple_of(3) && probe[*row] % 2 == 0)
            .collect();
        map.update_from_iter(Box::new(held.into_iter()), 0);
        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(
                PushdownStrategy::Map(
                    BuildLookup::new(Arc::new(Map::HashMap(Box::new(map)))),
                    None,
                ),
                bounds(0, 62),
            ),
            reported(PushdownStrategy::Empty, no_bounds()),
            PartitionStatus::CanceledUnknown,
        ]))?;

        let expr = current_expr(&acc);
        assert!(expr.downcast_ref::<PartitionedLookupExpr>().is_some());
        let batch = RecordBatch::try_new(test_probe_schema(), vec![probe_array])?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let expected: BooleanArray = probe
            .iter()
            .zip(&routes)
            .map(|(key, route)| {
                Some(match route % 3 {
                    0 => cfg!(feature = "force_hash_collisions") || key % 2 == 0,
                    1 => false,
                    _ => true,
                })
            })
            .collect();
        assert_eq!(
            result.as_any().downcast_ref::<BooleanArray>(),
            Some(&expected)
        );
        Ok(())
    }

    #[test]
    fn a_capped_bloom_reserves_only_its_blocks() {
        use crate::joins::join_hash_map::{JoinHashMapType, JoinHashMapU32};

        let mut map = JoinHashMapU32::with_capacity(512);
        let keys: Vec<u64> = (0..512).collect();
        map.update_from_iter(Box::new(keys.iter().enumerate()), 0);
        let map = Map::HashMap(Box::new(map));
        let mut acc = make_partitioned_expr_accumulator_for_test(1);
        acc.bloom_max_size = 321;
        assert!(acc.bloom_lookup(&[&map], None).is_some());
        assert_eq!(acc.bloom_reservation.size(), 320);
    }

    #[test]
    fn partitioned_bloom_checks_all_partitions() -> Result<()> {
        use crate::joins::join_hash_map::{JoinHashMapType, JoinHashMapU32};
        use datafusion_common::hash_utils::create_hashes;

        let mut acc = make_partitioned_expr_accumulator_for_test(3);
        acc.bloom_max_size = usize::MAX;
        let probe: Vec<i32> = (0..30_000).collect();
        let probe_array: ArrayRef = Arc::new(Int32Array::from(probe.clone()));
        let mut lookups = vec![0; probe.len()];
        create_hashes(
            &[Arc::clone(&probe_array)],
            HASH_JOIN_SEED.random_state(),
            &mut lookups,
        )?;
        // The build holds the multiples of 100, split over two partitions; the
        // third is empty.
        let held = |part: usize| {
            let mut map = JoinHashMapU32::with_capacity(probe.len());
            let rows: Vec<(usize, &u64)> = lookups
                .iter()
                .enumerate()
                .filter(|(row, _)| {
                    probe[*row] % 100 == 0 && (probe[*row] / 100) % 2 == part as i32
                })
                .collect();
            map.update_from_iter(Box::new(rows.into_iter()), 0);
            reported(
                PushdownStrategy::Map(
                    BuildLookup::new(Arc::new(Map::HashMap(Box::new(map)))),
                    None,
                ),
                bounds(0, 29_900),
            )
        };
        acc.build_filter(FinalizeInput::Partitioned(vec![
            held(0),
            held(1),
            reported(PushdownStrategy::Empty, no_bounds()),
        ]))?;

        let expr = current_expr(&acc);
        assert!(expr.to_string().contains("bloom_lookup"), "{expr}");
        let batch = RecordBatch::try_new(test_probe_schema(), vec![probe_array])?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let kept = result.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert!(
            probe
                .iter()
                .all(|key| key % 100 != 0 || kept.value(*key as usize))
        );
        if cfg!(feature = "force_hash_collisions") {
            for (row, key) in probe.iter().enumerate() {
                assert_eq!(kept.value(row), (0..=29_900).contains(key), "{key}");
            }
        } else {
            // Every build key passes, and few others do.
            assert!(kept.true_count() < 300 + 100, "{}", kept.true_count());
        }
        Ok(())
    }

    #[test]
    fn exact_keys_are_checked_over_all_partitions() -> Result<()> {
        use crate::joins::join_hash_map::JoinHashMapU32;

        let held = |keys: Vec<Option<i32>>| {
            let known: Vec<i32> = keys.iter().copied().flatten().collect();
            let map = Map::HashMap(Box::new(JoinHashMapU32::with_capacity(keys.len())));
            PartitionStatus::Reported(PartitionData {
                bounds: bounds(
                    *known.iter().min().unwrap(),
                    *known.iter().max().unwrap(),
                ),
                pushdown: PushdownStrategy::Map(BuildLookup::new(Arc::new(map)), None),
                keys_have_null: keys.len() > known.len(),
                keys: Some(Arc::new(Int32Array::from(keys))),
            })
        };
        let check = |acc: &SharedBuildAccumulator, kept: &[i32]| -> Result<()> {
            let expr = current_expr(acc);
            assert!(expr.to_string().contains("key_lookup"), "{expr}");
            let probe: ArrayRef = Arc::new(Int32Array::from_iter(
                (-20..=20).map(|key| (key != 0).then_some(key)),
            ));
            let batch = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "probe_key",
                    DataType::Int32,
                    true,
                )])),
                vec![probe],
            )?;
            let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
            let result = result.as_any().downcast_ref::<BooleanArray>().unwrap();
            let passed: Vec<i32> = (-20..=20)
                .zip(result)
                .filter(|(_, pass)| *pass == Some(true))
                .map(|(key, _)| key)
                .collect();
            assert_eq!(passed, kept);
            Ok(())
        };

        let mut acc = make_partitioned_expr_accumulator_for_test(3);
        acc.bloom_max_size = usize::MAX;
        acc.build_filter(FinalizeInput::Partitioned(vec![
            held(vec![Some(-7), Some(3), None]),
            held(vec![Some(12)]),
            reported(PushdownStrategy::Empty, no_bounds()),
        ]))?;
        check(&acc, &[-7, 3, 12])?;
        assert_eq!(acc.bloom_reservation.size(), 8);

        let mut acc = make_collect_left_accumulator_for_test();
        acc.bloom_max_size = usize::MAX;
        acc.build_filter(FinalizeInput::CollectLeft(held(vec![Some(-3), Some(9)])))?;
        check(&acc, &[-3, 9])?;

        // Without room, or with a partition whose keys are unknown, the join checks as before.
        for (bloom_max_size, last) in [
            (0, held(vec![Some(1)])),
            (usize::MAX, PartitionStatus::CanceledUnknown),
        ] {
            let mut acc = make_partitioned_expr_accumulator_for_test(2);
            acc.bloom_max_size = bloom_max_size;
            acc.build_filter(FinalizeInput::Partitioned(vec![
                held(vec![Some(5), Some(6)]),
                last,
            ]))?;
            let expr = current_expr(&acc);
            assert!(!expr.to_string().contains("key_lookup"), "{expr}");
        }
        Ok(())
    }

    #[cfg(feature = "experimental-verified-parquet-probe")]
    #[test]
    fn only_hash_routed_blooms_verify_keys_in_their_build_partition() -> Result<()> {
        use crate::joins::join_hash_map::{JoinHashMapType, JoinHashMapU32};
        use datafusion_common::hash_utils::create_hashes;

        let mut acc = make_partitioned_expr_accumulator_for_test(2);
        acc.bloom_max_size = usize::MAX;
        let rows = 4096;
        let probe: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows as i32));
        let columns = [Arc::clone(&probe)];
        let mut routes = vec![0; rows];
        create_hashes(
            &columns,
            acc.repartition_random_state.random_state(),
            &mut routes,
        )?;
        let mut hashes = vec![0; rows];
        create_hashes(&columns, HASH_JOIN_SEED.random_state(), &mut hashes)?;
        let partitions: Vec<_> = (0..2)
            .map(|partition| {
                let mut map = JoinHashMapU32::with_capacity(rows);
                let keys: Vec<_> = hashes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % 8 == 0 && routes[*i] % 2 == partition)
                    .collect();
                map.update_from_iter(Box::new(keys.into_iter()), 0);
                reported(
                    PushdownStrategy::Map(
                        BuildLookup::new(Arc::new(Map::HashMap(Box::new(map)))),
                        None,
                    ),
                    no_bounds(),
                )
            })
            .collect();
        let unrouted = acc
            .unrouted_filter(&partitions, None, None)?
            .expect("union Bloom");
        assert!(
            unrouted
                .downcast_ref::<BloomLookupExpr>()
                .expect("Bloom")
                .verification()
                .is_none()
        );
        acc.build_filter(FinalizeInput::Partitioned(partitions))?;
        let routed = current_expr(&acc);
        let verifier = routed
            .downcast_ref::<BloomLookupExpr>()
            .expect("Bloom")
            .verification()
            .expect("hash-routed verifier");
        let batch = RecordBatch::try_new(test_probe_schema(), vec![probe])?;
        let actual = verifier.evaluate(&batch)?.into_array(rows)?;
        let expected: BooleanArray = (0..rows)
            .map(|row| Some(row % 8 == 0 || cfg!(feature = "force_hash_collisions")))
            .collect();
        assert_eq!(
            actual.as_any().downcast_ref::<BooleanArray>(),
            Some(&expected)
        );
        Ok(())
    }

    #[test]
    fn partitioned_canceled_unknown_partitions_keep_unknown_routes_permissive() {
        let acc = make_partitioned_expr_accumulator_for_test(2);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            PartitionStatus::CanceledUnknown,
            reported(PushdownStrategy::Empty, no_bounds()),
        ]))
        .unwrap();

        let expr = current_expr(&acc);
        let case = case_expr(&expr);
        assert_eq!(case.when_then_expr().len(), 1);
        assert_literal_bool(&case.when_then_expr()[0].1, false);
        assert_literal_bool(
            case.else_expr().expect("expected permissive fallback"),
            true,
        );
    }

    /// Hash partitions with IN lists only: one list of all of their values, within the range of
    /// all of their keys, with no routing of rows to partitions.
    #[test]
    fn partitioned_in_lists_check_one_list_of_all_values() -> Result<()> {
        let acc = make_partitioned_expr_accumulator_for_test(3);
        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(in_list(&[1, 5]), bounds(1, 5)),
            reported(PushdownStrategy::Empty, no_bounds()),
            reported(in_list(&[20, 30]), bounds(20, 30)),
        ]))?;
        let expr = current_expr(&acc);
        assert!(expr.downcast_ref::<CaseExpr>().is_none(), "{expr}");
        assert!(!expr.to_string().contains("hash_repartition"), "{expr}");
        let batch = RecordBatch::try_new(
            test_probe_schema(),
            vec![Arc::new(Int32Array::from(vec![1, 5, 7, 20, 25, 30, 40]))],
        )?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let result = result.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [true, true, false, true, false, true, false].map(Some)
        );
        Ok(())
    }

    #[test]
    fn partitioned_in_lists_past_the_limit_check_a_bloom_filter() -> Result<()> {
        let mut acc = make_partitioned_expr_accumulator_for_test(3);
        acc.bloom_max_size = usize::MAX;
        acc.in_list_max_values = 3;
        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(in_list(&[1, 5]), bounds(1, 5)),
            reported(PushdownStrategy::Empty, no_bounds()),
            reported(in_list(&[20, 30]), bounds(20, 30)),
        ]))?;
        let expr = current_expr(&acc);
        assert!(expr.to_string().contains("bloom_lookup"), "{expr}");
        assert!(!expr.to_string().contains("IN (SET)"), "{expr}");
        assert!(!expr.to_string().contains("hash_lookup"), "{expr}");
        let batch = RecordBatch::try_new(
            test_probe_schema(),
            vec![Arc::new(Int32Array::from(vec![1, 5, 20, 30, 40]))],
        )?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let result = result.as_any().downcast_ref::<BooleanArray>().unwrap();
        // Every listed key passes; a bloom filter may also pass others within the bounds.
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [true, true, true, true, false].map(Some)
        );
        Ok(())
    }

    /// The filter of a probe side in key groups, which no expression routes rows by, checked
    /// against each probe key: whatever partition a key is in, it passes if any partition holds it.
    fn unrouted_filter_results(partitions: Vec<PartitionStatus>) -> Result<Vec<bool>> {
        let mut acc = make_partitioned_expr_accumulator_for_test(partitions.len());
        acc.probe_key_grouped = true;
        acc.build_filter(FinalizeInput::Partitioned(partitions))?;
        let expr = current_expr(&acc);
        assert!(expr.downcast_ref::<CaseExpr>().is_none(), "{expr}");
        let batch = RecordBatch::try_new(
            test_probe_schema(),
            vec![Arc::new(Int32Array::from(vec![1, 5, 7, 20, 25, 30, 40]))],
        )?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let result = result.as_any().downcast_ref::<BooleanArray>().unwrap();
        Ok(result.iter().map(|value| value == Some(true)).collect())
    }

    #[test]
    fn key_grouped_dynamic_filter_checks_the_keys_of_every_partition() -> Result<()> {
        // IN lists of each partition: one list of all of their values.
        assert_eq!(
            unrouted_filter_results(vec![
                reported(in_list(&[5, 7]), bounds(5, 7)),
                reported(PushdownStrategy::Empty, no_bounds()),
                reported(in_list(&[25]), bounds(25, 25)),
            ])?,
            [false, true, true, false, true, false, false]
        );
        // A partition whose keys are unknown keeps every row.
        assert_eq!(
            unrouted_filter_results(vec![
                reported(in_list(&[5]), bounds(5, 5)),
                PartitionStatus::CanceledUnknown,
                reported(in_list(&[25]), bounds(25, 25)),
            ])?,
            [true; 7]
        );
        Ok(())
    }

    #[test]
    fn partitioned_range_dynamic_filter_routes_with_range_expr() -> Result<()> {
        let mut acc = make_partitioned_expr_accumulator_for_test(4);
        acc.probe_range_partitioning = Some(RangePartitioning::try_new(
            [PhysicalSortExpr::new(
                Arc::clone(&acc.on_right[0]),
                Default::default(),
            )]
            .into(),
            vec![
                SplitPoint::new(vec![ScalarValue::Int32(Some(10))]),
                SplitPoint::new(vec![ScalarValue::Int32(Some(20))]),
                SplitPoint::new(vec![ScalarValue::Int32(Some(30))]),
            ],
        )?);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(PushdownStrategy::Empty, no_bounds()),
            PartitionStatus::CanceledUnknown,
            reported(in_list(&[20, 29]), no_bounds()),
            reported(in_list(&[30]), no_bounds()),
        ]))?;

        let expr = current_expr(&acc);
        let case = case_expr(&expr);
        assert!(
            case.expr()
                .and_then(|expr| expr.downcast_ref::<RangeExpr>())
                .is_some(),
            "Range routing must use RangeExpr"
        );
        assert_eq!(case.when_then_expr().len(), 3);
        assert_literal_bool(&case.when_then_expr()[0].1, false);
        assert_literal_bool(
            case.else_expr().expect("expected permissive fallback"),
            true,
        );

        let batch = RecordBatch::try_new(
            test_probe_schema(),
            vec![Arc::new(Int32Array::from(vec![
                9, 10, 19, 20, 21, 29, 30, 31,
            ]))],
        )?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let result = result
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("dynamic filter should evaluate to BooleanArray");
        assert_eq!(
            result,
            &BooleanArray::from(vec![false, true, true, true, false, true, true, false,])
        );

        Ok(())
    }

    #[test]
    fn partitioned_range_dynamic_filter_routes_compound_nullable_keys() -> Result<()> {
        let probe_schema = Arc::new(Schema::new(vec![
            Field::new("probe_key", DataType::Int32, true),
            Field::new("probe_tie", DataType::Int32, true),
        ]));
        let on_right: Vec<PhysicalExprRef> = vec![
            Arc::new(Column::new("probe_key", 0)),
            Arc::new(Column::new("probe_tie", 1)),
        ];
        let mut acc = make_accumulator_for_test(
            AccumulatedBuildData::Partitioned {
                partitions: vec![PartitionStatus::Pending; 4],
                completed_partitions: 0,
            },
            on_right,
        );
        acc.probe_schema = Arc::clone(&probe_schema);
        acc.probe_range_partitioning = Some(RangePartitioning::try_new(
            [
                PhysicalSortExpr::new(
                    Arc::clone(&acc.on_right[0]),
                    SortOptions::new(false, true),
                ),
                PhysicalSortExpr::new(
                    Arc::clone(&acc.on_right[1]),
                    SortOptions::new(false, false),
                ),
            ]
            .into(),
            vec![
                SplitPoint::new(vec![
                    ScalarValue::Int32(None),
                    ScalarValue::Int32(Some(10)),
                ]),
                SplitPoint::new(vec![ScalarValue::Int32(None), ScalarValue::Int32(None)]),
                SplitPoint::new(vec![
                    ScalarValue::Int32(Some(10)),
                    ScalarValue::Int32(None),
                ]),
            ],
        )?);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(PushdownStrategy::Empty, no_bounds()),
            PartitionStatus::CanceledUnknown,
            reported(PushdownStrategy::Empty, no_bounds()),
            PartitionStatus::CanceledUnknown,
        ]))?;

        let expr = current_expr(&acc);
        let case = case_expr(&expr);
        assert!(case.expr().is_some());
        assert_eq!(case.when_then_expr().len(), 2);
        assert_literal_bool(
            case.else_expr().expect("expected permissive fallback"),
            true,
        );

        let batch = RecordBatch::try_new(
            probe_schema,
            vec![
                Arc::new(Int32Array::from(vec![
                    None,
                    None,
                    None,
                    None,
                    Some(9),
                    Some(10),
                    Some(10),
                    Some(11),
                ])),
                Arc::new(Int32Array::from(vec![
                    Some(9),
                    Some(10),
                    Some(11),
                    None,
                    None,
                    Some(9),
                    None,
                    None,
                ])),
            ],
        )?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let result = result
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("dynamic filter should evaluate to BooleanArray");
        assert_eq!(
            result,
            &BooleanArray::from(
                vec![false, true, true, false, false, false, true, true,]
            )
        );

        Ok(())
    }

    #[test]
    fn partitioned_range_dynamic_filter_preserves_signed_zero_routing() -> Result<()> {
        let probe_schema = Arc::new(Schema::new(vec![Field::new(
            "probe_key",
            DataType::Float64,
            false,
        )]));
        let on_right: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("probe_key", 0))];
        let mut acc = make_accumulator_for_test(
            AccumulatedBuildData::Partitioned {
                partitions: vec![PartitionStatus::Pending; 2],
                completed_partitions: 0,
            },
            on_right,
        );
        acc.probe_schema = Arc::clone(&probe_schema);
        acc.probe_range_partitioning = Some(RangePartitioning::try_new(
            [PhysicalSortExpr::new(
                Arc::clone(&acc.on_right[0]),
                SortOptions::default(),
            )]
            .into(),
            vec![SplitPoint::new(vec![ScalarValue::Float64(Some(0.0))])],
        )?);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            PartitionStatus::CanceledUnknown,
            reported(PushdownStrategy::Empty, no_bounds()),
        ]))?;

        let expr = current_expr(&acc);
        let batch = RecordBatch::try_new(
            probe_schema,
            vec![Arc::new(Float64Array::from(vec![-0.0, 0.0]))],
        )?;
        let result = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        let result = result
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("dynamic filter should evaluate to BooleanArray");
        assert_eq!(result, &BooleanArray::from(vec![true, false]));

        Ok(())
    }

    // Regression guard for the build-report lifecycle fix: on `Drop`, a stream
    // in `BuildReportState::ReportScheduled` still calls `report_canceled_partition`
    // because it cannot tell whether the coordinator has already observed the
    // report (first poll of the `OnceFut` runs `store_build_data` synchronously
    // before the future's first `.await`, but the stream doesn't learn that
    // until `get_shared` returns `Ok`). Correctness therefore relies on
    // `store_canceled_partition` being a no-op when the partition is already
    // `Reported`. This test pins that invariant.
    #[test]
    fn report_canceled_partition_is_noop_after_report() {
        let acc = make_partitioned_accumulator_for_test(2);

        {
            let mut guard = acc.inner.lock();
            acc.store_build_data(
                &mut guard,
                PartitionBuildData::Partitioned {
                    partition_id: 0,
                    pushdown: PushdownStrategy::Empty,
                    bounds: PartitionBounds::new(vec![]),
                    keys_have_null: false,
                    keys: None,
                },
            )
            .unwrap();
        }
        let (partitions, completed) = partitioned_state(&acc);
        assert!(matches!(partitions[0], PartitionStatus::Reported(_)));
        assert_eq!(completed, 1);

        acc.report_canceled_partition(0);
        let (partitions, completed) = partitioned_state(&acc);
        assert!(
            matches!(partitions[0], PartitionStatus::Reported(_)),
            "late cancel must not overwrite a prior Reported status"
        );
        assert_eq!(completed, 1, "late cancel must not double-count completion");
    }

    // Drop from the `NotReported` (or first-poll-never-ran) state must
    // transition `Pending` -> `CanceledUnknown` and bump `completed_partitions`,
    // which is what unblocks sibling partitions waiting on the coordinator.
    #[test]
    fn report_canceled_partition_marks_pending_partition_canceled() {
        let acc = make_partitioned_accumulator_for_test(2);

        acc.report_canceled_partition(0);
        let (partitions, completed) = partitioned_state(&acc);
        assert!(matches!(partitions[0], PartitionStatus::CanceledUnknown));
        assert_eq!(completed, 1);

        // Idempotent: a second cancel (e.g. a stray double-drop) must not
        // double-count completion.
        acc.report_canceled_partition(0);
        let (partitions, completed) = partitioned_state(&acc);
        assert!(matches!(partitions[0], PartitionStatus::CanceledUnknown));
        assert_eq!(completed, 1);
    }

    fn null_semantics_accumulator(
        probe_schema: Arc<Schema>,
        on_right: Vec<PhysicalExprRef>,
        null_equality: NullEquality,
        null_aware: bool,
    ) -> SharedBuildAccumulator {
        SharedBuildAccumulator {
            inner: Mutex::new(AccumulatorState {
                data: AccumulatedBuildData::Partitioned {
                    partitions: vec![PartitionStatus::Pending; 1],
                    completed_partitions: 0,
                },
                completion: CompletionState::Pending,
            }),
            completion_notify: Notify::new(),
            publish_time: (Instant::now(), Time::new()),
            dynamic_filter: Arc::new(DynamicFilterPhysicalExpr::new(vec![], lit(true))),
            on_right,
            repartition_random_state: SeededRandomState::with_seed(1),
            probe_schema,
            probe_ranges: vec![],
            probe_range_partitioning: None,
            probe_key_grouped: false,
            null_equality,
            not_in: null_aware.then_some(NotIn::BuildRows {
                scope: NotInScope::Uncorrelated,
                output: NotInOutput::Rows,
            }),
            in_list_max_size: 128 * 1024,
            in_list_max_values: 150,
            bloom_max_size: 0,
            bloom_reservation: test_bloom_reservation(),
            bloom: Mutex::new(None),
            in_list_maps: Mutex::new(vec![]),
            probing: AtomicIsize::new(1),
            key_summary_max_intervals:
                datafusion_common::key_summary::DEFAULT_MAX_INTERVALS,
            key_summary_min_gaps: vec![],
        }
    }

    fn null_equal_accumulator(
        probe_schema: Arc<Schema>,
        on_right: Vec<PhysicalExprRef>,
    ) -> SharedBuildAccumulator {
        null_semantics_accumulator(
            probe_schema,
            on_right,
            NullEquality::NullEqualsNull,
            false,
        )
    }

    fn reported_with_null_keys(
        pushdown: PushdownStrategy,
        bounds: PartitionBounds,
    ) -> PartitionStatus {
        PartitionStatus::Reported(PartitionData {
            pushdown,
            bounds,
            keys_have_null: true,
            keys: None,
        })
    }

    /// A partitioned accumulator whose probe key is nullable, so that a build-side
    /// NULL can actually widen the filter.
    fn null_equal_partitioned_accumulator(
        num_partitions: usize,
    ) -> SharedBuildAccumulator {
        let mut acc = make_accumulator_for_test(
            AccumulatedBuildData::Partitioned {
                partitions: vec![PartitionStatus::Pending; num_partitions],
                completed_partitions: 0,
            },
            test_on_right(),
        );
        acc.probe_schema = Arc::new(Schema::new(vec![Field::new(
            "probe_key",
            DataType::Int32,
            true,
        )]));
        acc.null_equality = NullEquality::NullEqualsNull;
        acc
    }

    /// The IS NULL disjunct must wrap the merged filter as a whole. A probe NULL
    /// belongs to exactly one partition, so widening only the filter of the
    /// partition that reported the NULL would still drop it everywhere else.
    #[test]
    fn partitioned_null_keys_in_one_partition_widen_whole_routed_filter() {
        let acc = null_equal_partitioned_accumulator(2);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(in_list(&[1]), no_bounds()),
            reported_with_null_keys(in_list(&[2]), no_bounds()),
        ]))
        .unwrap();

        let expr = current_expr(&acc);
        assert_top_binary_op(&expr, Operator::Or);
        let widened = binary_expr(&expr);
        assert!(
            widened.left().downcast_ref::<IsNullExpr>().is_some(),
            "expected the IS NULL disjunct first, got: {expr}"
        );
        assert_in_list_column_values(widened.right(), "probe_key", 0, &[1, 2]);
        assert_eq!(
            format!("{expr}").matches("IS NULL").count(),
            1,
            "the routed filter must be widened once, not per branch"
        );
    }

    /// A canceled partition's build content is unknown, so it may hold a NULL key:
    /// the aggregated flag must be permissive even when no partition reported one.
    #[test]
    fn partitioned_canceled_partition_widens_routed_filter() {
        let acc = null_equal_partitioned_accumulator(2);

        acc.build_filter(FinalizeInput::Partitioned(vec![
            PartitionStatus::CanceledUnknown,
            reported(in_list(&[2]), no_bounds()),
        ]))
        .unwrap();

        let expr = current_expr(&acc);
        assert_top_binary_op(&expr, Operator::Or);
        assert!(
            binary_expr(&expr)
                .left()
                .downcast_ref::<IsNullExpr>()
                .is_some()
        );
    }

    #[test]
    fn preserve_probe_nulls_only_widens_nullable_keys() {
        let probe_schema = Arc::new(Schema::new(vec![
            Field::new("k_nullable", DataType::Int32, true),
            Field::new("k_not_null", DataType::Int32, false),
        ]));
        let on_right: Vec<PhysicalExprRef> = vec![
            Arc::new(Column::new("k_nullable", 0)),
            Arc::new(Column::new("k_not_null", 1)),
        ];
        let acc = null_equal_accumulator(probe_schema, on_right);

        // Only the nullable key earns an IS NULL disjunct; the NOT NULL key is left out.
        let widened = acc.preserve_probe_nulls(lit(true), true).unwrap();
        assert_eq!(format!("{widened}").matches("IS NULL").count(), 1);
    }

    #[test]
    fn preserve_probe_nulls_leaves_all_not_null_keys_untouched() {
        let probe_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let on_right: Vec<PhysicalExprRef> =
            vec![Arc::new(Column::new("a", 0)), Arc::new(Column::new("b", 1))];
        let acc = null_equal_accumulator(probe_schema, on_right);

        // Every key is NOT NULL, so there is nothing to OR in and the filter is returned as-is.
        let filter = lit(true);
        let result = acc.preserve_probe_nulls(Arc::clone(&filter), true).unwrap();
        assert_eq!(format!("{result}"), format!("{filter}"));
    }

    #[test]
    fn preserve_probe_nulls_rejects_out_of_sync_key() {
        let probe_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        // The key's column index points past the probe schema: a construction bug that
        // must surface as an error, not get widened around.
        let on_right: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("b", 1))];
        let acc = null_equal_accumulator(probe_schema, on_right);

        assert!(acc.preserve_probe_nulls(lit(true), true).is_err());
    }

    #[test]
    fn preserve_probe_nulls_skips_wrap_when_build_has_no_nulls() {
        let probe_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let on_right: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("a", 0))];
        let acc = null_equal_accumulator(probe_schema, on_right);

        // A NULL-free build has nothing for a probe NULL to null-match, so the
        // filter keeps its full selectivity.
        let filter = lit(true);
        let result = acc
            .preserve_probe_nulls(Arc::clone(&filter), false)
            .unwrap();
        assert_eq!(format!("{result}"), format!("{filter}"));
    }

    #[test]
    fn preserve_probe_nulls_wraps_null_aware_regardless_of_build() {
        let probe_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let on_right: Vec<PhysicalExprRef> = vec![Arc::new(Column::new("a", 0))];
        let acc = null_semantics_accumulator(
            probe_schema,
            on_right,
            NullEquality::NullEqualsNothing,
            true,
        );

        // One probe NULL collapses `NOT IN` for every build row, so the wrap must not
        // depend on the build content.
        let widened = acc.preserve_probe_nulls(lit(true), false).unwrap();
        assert_eq!(format!("{widened}").matches("IS NULL").count(), 1);
    }

    // A null-aware join with several probe keys has its `NOT IN` value keys
    // first (`on_right[..V]`: one for a scalar `NOT IN`, one per tuple element
    // for a multi-column one) and correlation scope keys after them. A NULL in
    // any value key can make `NOT IN` UNKNOWN, so the NULL escape must wrap
    // every value key and no scope key.
    #[test]
    fn null_aware_multi_key_filter_escapes_value_keys_only() {
        for value_keys in [1, 2] {
            let mut on_right: Vec<PhysicalExprRef> = (0..value_keys)
                .map(|i| Arc::new(Column::new(&format!("value_key_{i}"), i)) as _)
                .collect();
            on_right.push(Arc::new(Column::new("scope_key", value_keys)));
            let mut fields: Vec<Field> = (0..value_keys)
                .map(|i| Field::new(format!("value_key_{i}"), DataType::Int32, true))
                .collect();
            // Keep the scope key nullable so this test proves it is not widened.
            fields.push(Field::new("scope_key", DataType::Int32, true));

            let dynamic_filter = test_dynamic_filter(&on_right);
            let acc = SharedBuildAccumulator {
                inner: Mutex::new(AccumulatorState {
                    data: AccumulatedBuildData::CollectLeft {
                        data: PartitionStatus::Pending,
                    },
                    completion: CompletionState::Pending,
                }),
                completion_notify: Notify::new(),
                publish_time: (Instant::now(), Time::new()),
                dynamic_filter,
                on_right,
                repartition_random_state: SeededRandomState::with_seed(1),
                probe_schema: Arc::new(Schema::new(fields)),
                probe_ranges: vec![],
                probe_range_partitioning: None,
                probe_key_grouped: false,
                null_equality: NullEquality::NullEqualsNothing,
                not_in: Some(NotIn::BuildRows {
                    scope: NotInScope::Correlated { value_keys },
                    output: NotInOutput::Mark,
                }),
                in_list_max_size: 128 * 1024,
                in_list_max_values: 150,
                bloom_max_size: 0,
                bloom_reservation: test_bloom_reservation(),
                bloom: Mutex::new(None),
                in_list_maps: Mutex::new(vec![]),
                probing: AtomicIsize::new(1),
                key_summary_max_intervals:
                    datafusion_common::key_summary::DEFAULT_MAX_INTERVALS,
                key_summary_min_gaps: vec![],
            };

            let bounds = PartitionBounds::new(
                (0..=value_keys as i32)
                    .map(|i| {
                        ColumnBounds::new(
                            ScalarValue::Int32(Some(10 * i)),
                            ScalarValue::Int32(Some(10 * i + 5)),
                        )
                    })
                    .collect(),
            );
            acc.build_filter(FinalizeInput::CollectLeft(reported(
                PushdownStrategy::Empty,
                bounds,
            )))
            .unwrap();

            let expr = current_expr(&acc);
            let or = binary_expr(&expr);
            assert_eq!(or.op(), &Operator::Or);
            let mut escaped = vec![];
            collect_is_null_columns(or.left(), &mut escaped);
            assert_eq!(
                escaped,
                (0..value_keys).collect::<Vec<_>>(),
                "escape must target every NOT IN value key and nothing else"
            );
        }
    }

    /// Column indices under the `IS NULL` disjuncts of an `OR` chain.
    fn collect_is_null_columns(expr: &Arc<dyn PhysicalExpr>, out: &mut Vec<usize>) {
        if let Some(or) = expr.downcast_ref::<BinaryExpr>() {
            assert_eq!(or.op(), &Operator::Or);
            collect_is_null_columns(or.left(), out);
            collect_is_null_columns(or.right(), out);
        } else {
            let column = expr
                .downcast_ref::<IsNullExpr>()
                .expect("expected IS NULL escape")
                .arg()
                .downcast_ref::<Column>()
                .expect("expected column under IS NULL");
            out.push(column.index());
        }
    }
}
