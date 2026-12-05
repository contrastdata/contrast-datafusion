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
use crate::joins::hash_join::bloom::{BloomLookupExpr, JoinBloomFilter};
use crate::joins::hash_join::build_lookup::BuildLookup;
use crate::joins::hash_join::exec::HASH_JOIN_SEED;
use crate::joins::hash_join::inlist_builder::build_struct_fields;
use crate::joins::hash_join::partitioned_hash_eval::{
    HashExpr, HashTableLookupExpr, SeededRandomState,
};
use crate::joins::hash_join::partitioned_lookup::{
    PartitionMembership, PartitionedLookupExpr,
};
use crate::metrics::Time;
use crate::repartition::RangeExpr;
use crate::statistics::{StatisticsArgs, StatisticsContext};
use arrow::array::{ArrayRef, AsArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::config::ConfigOptions;
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::instant::Instant;
use datafusion_common::key_summary::{DEFAULT_MAX_INTERVALS, KeySummary};
use datafusion_common::{
    DataFusionError, NullEquality, Result, ScalarValue, SharedResult,
    assert_or_internal_err,
};
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_expr::Operator;
use datafusion_functions::core::r#struct as struct_func;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNullExpr,
    KeySetExpr, lit,
};
use datafusion_physical_expr::{
    PhysicalExpr, PhysicalExprRef, RangePartitioning, ScalarFunctionExpr,
};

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
        PushdownStrategy::Map(hash_map) => {
            Ok(Some(Arc::new(HashTableLookupExpr::shared(
                on_right.to_vec(),
                random_state.clone(),
                hash_map,
                "hash_lookup".to_string(),
            )) as Arc<dyn PhysicalExpr>))
        }
        // Empty partition - should not create a filter for this
        PushdownStrategy::Empty => Ok(None),
    }
}

/// Creates a bounds predicate from partition bounds.
///
/// Returns `None` if no column bounds are available.
/// Returns a combined predicate (col >= min AND col <= max) for all columns with bounds.
/// The share of the probe side's range of a key that a build side bound must
/// cut off for the dynamic filter to check it.
const MIN_BOUND_CUT: f64 = 0.01;

fn create_bounds_predicate(
    on_right: &[PhysicalExprRef],
    bounds: &PartitionBounds,
    probe_ranges: &[Option<ColumnBounds>],
) -> Option<Arc<dyn PhysicalExpr>> {
    let mut column_predicates = Vec::new();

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

// TODO: DataFusion 56 merges the bounds of all partitions (apache/datafusion#26249);
// use upstream's on upgrade.
/// The range of each join key over the partitions that reported build-side
/// rows; a key is left unbounded from the first one some partition has no
/// comparable bounds for, and every key when a partition's build is unknown.
fn merged_bounds(partitions: &[PartitionStatus]) -> PartitionBounds {
    if partitions
        .iter()
        .any(|partition| matches!(partition, PartitionStatus::CanceledUnknown))
    {
        return PartitionBounds::new(vec![]);
    }
    let reported: Vec<&PartitionBounds> = partitions
        .iter()
        .filter_map(|partition| match partition {
            PartitionStatus::Reported(data)
                if !matches!(data.pushdown, PushdownStrategy::Empty) =>
            {
                Some(&data.bounds)
            }
            _ => None,
        })
        .collect();
    let mut merged = Vec::new();
    'columns: for index in 0.. {
        let mut column: Option<ColumnBounds> = None;
        for bounds in &reported {
            let Some(next) = bounds.get_column_bounds(index) else {
                break 'columns;
            };
            // A partition whose keys are all NULL holds no value a probe key
            // can equal.
            if next.min.is_null() || next.max.is_null() {
                continue;
            }
            column = match column {
                None => Some(next.clone()),
                Some(current) => widen_bounds(current, next),
            };
            if column.is_none() {
                break 'columns;
            }
        }
        match column {
            Some(column) => merged.push(column),
            None => break,
        }
    }
    PartitionBounds::new(merged)
}

/// The range spanning `current` and `next`, or `None` if they do not compare.
fn widen_bounds(current: ColumnBounds, next: &ColumnBounds) -> Option<ColumnBounds> {
    let min_order = next.min.partial_cmp(&current.min)?;
    let max_order = next.max.partial_cmp(&current.max)?;
    Some(ColumnBounds::new(
        if min_order.is_lt() {
            next.min.clone()
        } else {
            current.min
        },
        if max_order.is_gt() {
            next.max.clone()
        } else {
            current.max
        },
    ))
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
    null_aware: bool,
    /// The largest bloom filter to publish, 0 for none. A bloom over the build's
    /// hashes needs probe keys that hash as the build's keys do.
    bloom_max_size: usize,
    /// The most keys a dynamic filter lists in an IN list
    /// (`optimizer.hash_join_inlist_pushdown_max_distinct_values`).
    in_list_max_distinct: usize,
    /// The memory of the published bloom filter.
    bloom_reservation: MemoryReservation,
    /// The published bloom filter, let go with the build side's maps.
    bloom: Mutex<Option<Arc<BuildLookup<JoinBloomFilter>>>>,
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
    /// Use map lookup for large build sides; the join lets the map go once its probe side
    /// is done
    Map(Arc<BuildLookup<Map>>),
    /// There was no data in this partition, do not build a dynamic filter for it
    Empty,
}

/// Build-side data reported by a single partition
pub(crate) enum PartitionBuildData {
    Partitioned {
        partition_id: usize,
        pushdown: PushdownStrategy,
        bounds: PartitionBounds,
        keys_have_null: bool,
    },
    CollectLeft {
        pushdown: PushdownStrategy,
        bounds: PartitionBounds,
        keys_have_null: bool,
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
        null_aware: bool,
        bloom_max_size: usize,
        in_list_max_distinct: usize,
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
            null_aware,
            bloom_max_size,
            in_list_max_distinct,
            bloom_reservation,
            bloom: Mutex::new(None),
            probing: AtomicIsize::new(
                right_child.output_partitioning().partition_count() as isize,
            ),
            key_summary_max_intervals: DEFAULT_MAX_INTERVALS,
            key_summary_min_gaps: vec![],
        }
    }

    /// The most intervals of the union of the partitions' summaries of a key.
    pub(crate) fn with_key_summary_max_intervals(mut self, max_intervals: usize) -> Self {
        self.key_summary_max_intervals = max_intervals;
        self
    }

    /// The narrowest gap between the keys of each key that the union of the partitions'
    /// summaries leaves out.
    pub(crate) fn with_key_summary_min_gaps(mut self, min_gaps: Vec<u64>) -> Self {
        self.key_summary_min_gaps = min_gaps;
        self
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
                    pushdown,
                    bounds,
                    keys_have_null,
                });
            }
            (
                PartitionBuildData::CollectLeft {
                    pushdown,
                    bounds,
                    keys_have_null,
                },
                AccumulatedBuildData::CollectLeft { data },
            ) => {
                if matches!(data, PartitionStatus::Pending) {
                    *data = PartitionStatus::Reported(PartitionData {
                        pushdown,
                        bounds,
                        keys_have_null,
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

        let finalize_input = match &guard.data {
            AccumulatedBuildData::Partitioned {
                partitions,
                completed_partitions,
            } if *completed_partitions == partitions.len() => {
                Some(FinalizeInput::Partitioned(partitions.clone()))
            }
            AccumulatedBuildData::CollectLeft {
                data: data @ PartitionStatus::Reported(_),
            } => Some(FinalizeInput::CollectLeft(data.clone())),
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
        let guard = self.inner.lock();
        let reported = match &guard.data {
            AccumulatedBuildData::Partitioned { partitions, .. } => {
                partitions.iter().collect()
            }
            AccumulatedBuildData::CollectLeft { data } => vec![data],
        };
        for partition in reported {
            if let PartitionStatus::Reported(PartitionData {
                pushdown: PushdownStrategy::Map(map),
                ..
            }) = partition
            {
                map.release();
            }
        }
        drop(guard);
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
            FinalizeInput::CollectLeft(partition) => match partition {
                PartitionStatus::Reported(partition_data) => {
                    let bloom = match &partition_data.pushdown {
                        PushdownStrategy::Map(map) => {
                            map.get().and_then(|map| self.bloom_lookup(&[map.as_ref()]))
                        }
                        _ => None,
                    };
                    let lookup = || {
                        create_membership_predicate(
                            &self.on_right,
                            partition_data.pushdown.clone(),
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
                    let summaries =
                        partition_data.bounds.summaries().and_then(|summaries| {
                            informative(summaries.clone(), &self.key_summary_min_gaps)
                        });
                    let membership_expr = match (membership_expr, summaries) {
                        (Some(membership), Some(summaries)) => Some(with_key_summaries(
                            membership,
                            &self.on_right,
                            summaries,
                        )?),
                        (membership, _) => membership,
                    };
                    let bounds_expr = create_bounds_predicate(
                        &self.on_right,
                        &partition_data.bounds,
                        &self.probe_ranges,
                    );

                    if let Some(filter_expr) =
                        combine_membership_and_bounds(membership_expr, bounds_expr)
                    {
                        self.publish(self.preserve_probe_nulls(
                            filter_expr,
                            partition_data.keys_have_null,
                        )?)?;
                    }
                }
                PartitionStatus::Pending => {
                    return datafusion_common::internal_err!(
                        "attempted to finalize collect-left dynamic filter without reported build data"
                    );
                }
                PartitionStatus::CanceledUnknown => {
                    return datafusion_common::internal_err!(
                        "collect-left dynamic filter cannot finalize with canceled build data"
                    );
                }
            },
            FinalizeInput::Partitioned(partitions) => {
                let num_partitions = partitions.len();
                let mut partition_filters = Vec::with_capacity(num_partitions);
                let mut real_partition_ids = Vec::new();
                let mut empty_partition_ids = Vec::new();
                let mut has_canceled_unknown = false;
                let mut keys_have_null = false;

                for (partition_id, partition) in partitions.iter().enumerate() {
                    match partition {
                        PartitionStatus::Reported(partition)
                            if matches!(partition.pushdown, PushdownStrategy::Empty) =>
                        {
                            empty_partition_ids.push(partition_id);
                            partition_filters.push(lit(false));
                        }
                        PartitionStatus::Reported(partition) => {
                            real_partition_ids.push(partition_id);
                            keys_have_null |= partition.keys_have_null;
                            let membership_expr = create_membership_predicate(
                                &self.on_right,
                                partition.pushdown.clone(),
                                &HASH_JOIN_SEED,
                                self.probe_schema.as_ref(),
                            )?;
                            let bounds_expr = create_bounds_predicate(
                                &self.on_right,
                                &partition.bounds,
                                &self.probe_ranges,
                            );
                            let then_expr = combine_membership_and_bounds(
                                membership_expr,
                                bounds_expr,
                            )
                            .unwrap_or_else(|| lit(true));
                            partition_filters.push(then_expr);
                        }
                        PartitionStatus::CanceledUnknown => {
                            has_canceled_unknown = true;
                            partition_filters.push(lit(true));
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

                let filter_expr = if has_canceled_unknown
                    && real_partition_ids.is_empty()
                    && empty_partition_ids.is_empty()
                {
                    lit(true)
                } else if !has_canceled_unknown && real_partition_ids.is_empty() {
                    lit(false)
                } else if !has_canceled_unknown
                    && real_partition_ids.len() == 1
                    && empty_partition_ids.len() + 1 == num_partitions
                {
                    Arc::clone(&partition_filters[real_partition_ids[0]])
                } else if self.probe_key_grouped {
                    self.unrouted_filter(&partitions)?
                        .unwrap_or_else(|| lit(true))
                } else if let Some(range_partitioning) = &self.probe_range_partitioning {
                    // Range partitioning
                    assert_or_internal_err!(
                        partition_filters.len() == range_partitioning.partition_count(),
                        "Dynamic filter partition count {} does not match Range partition count {}",
                        partition_filters.len(),
                        range_partitioning.partition_count()
                    );
                    let routing_range_expr = Arc::new(RangeExpr::try_new(
                        self.on_right.clone(),
                        range_partitioning,
                    )?)
                        as Arc<dyn PhysicalExpr>;
                    let else_expr = partition_filters
                        .pop()
                        .expect("Range partitioning always has at least one partition");

                    // CASE range_partition(key)
                    //   WHEN 0 THEN F0
                    //   WHEN 1 THEN F1
                    //   ...
                    //   ELSE Fn
                    // END
                    let when_then_expr = partition_filters
                        .into_iter()
                        .enumerate()
                        .map(|(partition_id, then_expr)| {
                            (
                                lit(ScalarValue::UInt64(Some(partition_id as u64))),
                                then_expr,
                            )
                        })
                        .collect();

                    Arc::new(CaseExpr::try_new(
                        Some(routing_range_expr),
                        when_then_expr,
                        Some(else_expr),
                    )?) as Arc<dyn PhysicalExpr>
                } else if let Some(expr) = self.partitioned_membership(&partitions) {
                    // Hash partitioning, with hash tables and no IN lists
                    expr
                } else if let Some(membership) = self.union_in_list(&partitions)? {
                    // Hash partitioning, with IN lists only: a key in one partition's
                    // list is routed to that partition, so checking all of them at once
                    // admits the rows the routed check does, without routing each row.
                    combine_membership_and_bounds(
                        Some(Arc::clone(&membership)),
                        create_bounds_predicate(
                            &self.on_right,
                            &merged_bounds(&partitions),
                            &self.probe_ranges,
                        ),
                    )
                    .unwrap_or(membership)
                } else {
                    // Hash partitioning
                    let routing_hash_expr = Arc::new(HashExpr::new(
                        self.on_right.clone(),
                        self.repartition_random_state.clone(),
                        "hash_repartition".to_string(),
                    ))
                        as Arc<dyn PhysicalExpr>;
                    let modulo_expr = Arc::new(BinaryExpr::new(
                        routing_hash_expr,
                        Operator::Modulo,
                        lit(ScalarValue::UInt64(Some(num_partitions as u64))),
                    )) as Arc<dyn PhysicalExpr>;

                    let mut when_then_branches = if has_canceled_unknown {
                        empty_partition_ids
                            .into_iter()
                            .map(|partition_id| {
                                (
                                    lit(ScalarValue::UInt64(Some(partition_id as u64))),
                                    lit(false),
                                )
                            })
                            .collect::<Vec<_>>()
                    } else {
                        vec![]
                    };
                    when_then_branches.extend(real_partition_ids.into_iter().map(
                        |partition_id| {
                            (
                                lit(ScalarValue::UInt64(Some(partition_id as u64))),
                                Arc::clone(&partition_filters[partition_id]),
                            )
                        },
                    ));

                    Arc::new(CaseExpr::try_new(
                        Some(modulo_expr),
                        when_then_branches,
                        Some(lit(has_canceled_unknown)),
                    )?) as Arc<dyn PhysicalExpr>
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

                self.publish(self.preserve_probe_nulls(filter_expr, keys_have_null)?)?;
            }
        }

        Ok(())
    }

    /// A check of each probe row against the keys of every partition, for a probe
    /// side whose partitioning no expression can route a row by: a bloom filter
    /// over all of their keys if one fits, else one IN list of all of their
    /// values if every partition has one, within the range of all of their keys.
    /// `None` if a partition's keys are unknown or nothing bounds them.
    fn unrouted_filter(
        &self,
        partitions: &[PartitionStatus],
    ) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        if partitions
            .iter()
            .any(|partition| !matches!(partition, PartitionStatus::Reported(_)))
        {
            return Ok(None);
        }
        let membership = match self.partitioned_bloom(partitions) {
            Some(bloom) => Some(Arc::new(bloom) as PhysicalExprRef),
            None => self.union_in_list(partitions)?,
        };
        Ok(combine_membership_and_bounds(
            membership,
            create_bounds_predicate(
                &self.on_right,
                &merged_bounds(partitions),
                &self.probe_ranges,
            ),
        ))
    }

    /// One IN list of the values of every partition, when every partition reported
    /// and each with rows has an IN list; `None` otherwise.
    fn union_in_list(
        &self,
        partitions: &[PartitionStatus],
    ) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        let mut lists = Vec::with_capacity(partitions.len());
        for partition in partitions {
            match partition {
                PartitionStatus::Reported(data) => match &data.pushdown {
                    PushdownStrategy::InList(list) => lists.push(list.as_ref()),
                    PushdownStrategy::Empty => {}
                    PushdownStrategy::Map(_) => return Ok(None),
                },
                PartitionStatus::CanceledUnknown | PartitionStatus::Pending => {
                    return Ok(None);
                }
            }
        }
        if lists.is_empty() {
            return Ok(None);
        }
        let union = arrow::compute::concat(&lists)?;
        // Each partition lists its keys under the limit, but together they can be many
        // times more: past the limit, a bloom filter checks them, as a collected build of
        // as many keys would use one. Checking each row in a long IN list costs more,
        // and so many values prune no more row groups.
        if union.len() > self.in_list_max_distinct
            && let Some(bloom) = self.bloom_of_values(&union)?
        {
            return Ok(Some(Arc::new(bloom)));
        }
        create_membership_predicate(
            &self.on_right,
            PushdownStrategy::InList(union),
            &HASH_JOIN_SEED,
            self.probe_schema.as_ref(),
        )
    }

    /// A [`BloomLookupExpr`] over the listed key values `values` (a struct of the keys,
    /// for more than one), if it fits both [`Self::bloom_max_size`] and the memory pool.
    fn bloom_of_values(&self, values: &ArrayRef) -> Result<Option<BloomLookupExpr>> {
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
        let keys: Vec<ArrayRef> = if self.on_right.len() == 1 {
            vec![Arc::clone(values)]
        } else {
            values.as_struct().columns().to_vec()
        };
        let mut hashes = vec![0; values.len()];
        create_hashes(&keys, HASH_JOIN_SEED.random_state(), &mut hashes)?;
        let mut filter = JoinBloomFilter::with_size(size);
        for hash in hashes {
            filter.insert(hash);
        }
        let bloom = BuildLookup::new(Arc::new(filter));
        *self.bloom.lock() = Some(Arc::clone(&bloom));
        Ok(Some(BloomLookupExpr::new(
            self.on_right.clone(),
            HASH_JOIN_SEED,
            bloom,
        )))
    }

    /// A check of each probe row against the partitions' hash tables, within the
    /// range of all build-side keys: in a bloom filter over all of their keys if
    /// one fits, otherwise in the table of the row's partition.
    fn partitioned_membership(
        &self,
        partitions: &[PartitionStatus],
    ) -> Option<Arc<dyn PhysicalExpr>> {
        // Hash partitioning routes a probe key to its build table. A key-grouped
        // or range-partitioned input does not have that routing.
        let membership: PhysicalExprRef = match self.partitioned_bloom(partitions) {
            Some(bloom) => {
                let bloom = if cfg!(feature = "experimental-verified-parquet-probe")
                    && self.on_right.len() == 1
                    && let Some(check) = self.partitioned_lookup(partitions)
                {
                    bloom.with_verification(check)
                } else {
                    bloom
                };
                Arc::new(bloom)
            }
            None => self.partitioned_lookup(partitions)?,
        };
        combine_membership_and_bounds(
            Some(membership),
            create_bounds_predicate(
                &self.on_right,
                &merged_bounds(partitions),
                &self.probe_ranges,
            ),
        )
    }

    /// A [`BloomLookupExpr`] over the keys of `maps`, if every one is a hash table
    /// and the filter fits both [`Self::bloom_max_size`] and the memory pool.
    /// `maps` holds the map of at least one partition with rows.
    fn bloom_lookup(&self, maps: &[&Map]) -> Option<BloomLookupExpr> {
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
        let bloom = BuildLookup::new(Arc::new(filter));
        *self.bloom.lock() = Some(Arc::clone(&bloom));
        Some(BloomLookupExpr::new(
            self.on_right.clone(),
            HASH_JOIN_SEED,
            bloom,
        ))
    }

    /// A bloom filter over every partition's keys, when every partition with rows
    /// reported a hash table and none was canceled.
    fn partitioned_bloom(
        &self,
        partitions: &[PartitionStatus],
    ) -> Option<BloomLookupExpr> {
        let mut maps = Vec::with_capacity(partitions.len());
        for partition in partitions {
            match partition {
                PartitionStatus::Reported(data) => match &data.pushdown {
                    PushdownStrategy::Map(map) => maps.push(map.get()?),
                    PushdownStrategy::Empty => {}
                    PushdownStrategy::InList(_) => return None,
                },
                PartitionStatus::CanceledUnknown | PartitionStatus::Pending => {
                    return None;
                }
            }
        }
        self.bloom_lookup(&maps.iter().map(Arc::as_ref).collect::<Vec<_>>())
    }

    /// A [`PartitionedLookupExpr`] over the partitions' hash tables, if some
    /// partition has one and none has an `IN` list.
    fn partitioned_lookup(
        &self,
        partitions: &[PartitionStatus],
    ) -> Option<Arc<dyn PhysicalExpr>> {
        if !partitions.iter().any(|partition| {
            matches!(partition, PartitionStatus::Reported(data)
                if matches!(data.pushdown, PushdownStrategy::Map(_)))
        }) {
            return None;
        }
        let mut memberships = Vec::with_capacity(partitions.len());
        for partition in partitions {
            memberships.push(match partition {
                PartitionStatus::Reported(data) => match &data.pushdown {
                    PushdownStrategy::Map(map) => {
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
    /// The build-side predicate drops probe rows whose key is NULL. A null-aware anti join
    /// (`NOT IN`) needs that NULL to reach the join so three-valued logic can collapse the
    /// result, and a null-equal join needs it to match a build-side NULL. OR-ing `key IS NULL`
    /// keeps those rows while preserving the filter's selectivity for the rest; the join refines
    /// whatever the widened filter lets through.
    fn preserve_probe_nulls(
        &self,
        filter_expr: Arc<dyn PhysicalExpr>,
        build_keys_have_null: bool,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        // A null-aware anti join needs every probe NULL no matter what the build holds: one
        // probe NULL makes `NOT IN` unknown for every build row. A null-equal join needs probe
        // NULLs only to match an actual build-side NULL, so a NULL-free build keeps the filter
        // at full selectivity.
        let needs_probe_nulls = self.null_aware
            || (self.null_equality == NullEquality::NullEqualsNull
                && build_keys_have_null);
        if !needs_probe_nulls {
            return Ok(filter_expr);
        }
        // Only a key that can actually be NULL needs the disjunct; a NOT NULL key never widens.
        // Null-aware joins are single-key; null-equal joins can be multi-key, so OR every nullable
        // key. If every key is NOT NULL the filter is left untouched, at full selectivity.
        let mut any_key_is_null: Option<Arc<dyn PhysicalExpr>> = None;
        for key in &self.on_right {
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
        null_aware: false,
        bloom_max_size: 0,
        in_list_max_distinct: 150,
        bloom_reservation: test_bloom_reservation(),
        bloom: Mutex::new(None),
        probing: AtomicIsize::new(1),
        key_summary_max_intervals: DEFAULT_MAX_INTERVALS,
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
            null_aware: false,
            bloom_max_size: 0,
            in_list_max_distinct: 150,
            bloom_reservation: test_bloom_reservation(),
            bloom: Mutex::new(None),
            probing: AtomicIsize::new(1),
            key_summary_max_intervals: DEFAULT_MAX_INTERVALS,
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
                PushdownStrategy::Map(BuildLookup::new(Arc::new(Map::HashMap(
                    Box::new(map),
                )))),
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
        assert!(acc.bloom_lookup(&[&map]).is_some());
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
                PushdownStrategy::Map(BuildLookup::new(Arc::new(Map::HashMap(
                    Box::new(map),
                )))),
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
                    PushdownStrategy::Map(BuildLookup::new(Arc::new(Map::HashMap(
                        Box::new(map),
                    )))),
                    no_bounds(),
                )
            })
            .collect();
        let unrouted = acc.unrouted_filter(&partitions)?.expect("union Bloom");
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
    fn merged_bounds_span_reported_partitions() {
        let merged = merged_bounds(&[
            reported(in_list(&[5]), bounds(5, 9)),
            reported(PushdownStrategy::Empty, no_bounds()),
            reported(in_list(&[1]), bounds(1, 7)),
        ]);
        let column = merged.get_column_bounds(0).expect("bounds of the key");
        assert_eq!(column.min, ScalarValue::Int32(Some(1)));
        assert_eq!(column.max, ScalarValue::Int32(Some(9)));
        let with_nulls = merged_bounds(&[
            reported(in_list(&[5]), bounds(5, 9)),
            reported(
                in_list(&[5]),
                PartitionBounds::new(vec![ColumnBounds::new(
                    ScalarValue::Int32(None),
                    ScalarValue::Int32(None),
                )]),
            ),
        ]);
        let column = with_nulls.get_column_bounds(0).expect("bounds of the key");
        assert_eq!(column.min, ScalarValue::Int32(Some(5)));
        assert_eq!(column.max, ScalarValue::Int32(Some(9)));
        let with_unknown = merged_bounds(&[
            reported(in_list(&[5]), bounds(5, 9)),
            PartitionStatus::CanceledUnknown,
        ]);
        assert!(with_unknown.get_column_bounds(0).is_none());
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
        acc.in_list_max_distinct = 3;
        acc.build_filter(FinalizeInput::Partitioned(vec![
            reported(in_list(&[1, 5]), bounds(1, 5)),
            reported(PushdownStrategy::Empty, no_bounds()),
            reported(in_list(&[20, 30]), bounds(20, 30)),
        ]))?;
        let expr = current_expr(&acc);
        assert!(expr.to_string().contains("bloom_lookup"), "{expr}");
        assert!(!expr.to_string().contains("IN (SET)"), "{expr}");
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
        assert_eq!(case.when_then_expr().len(), 3);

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
            null_aware,
            bloom_max_size: 0,
            in_list_max_distinct: 150,
            bloom_reservation: test_bloom_reservation(),
            bloom: Mutex::new(None),
            probing: AtomicIsize::new(1),
            key_summary_max_intervals: DEFAULT_MAX_INTERVALS,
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
}
