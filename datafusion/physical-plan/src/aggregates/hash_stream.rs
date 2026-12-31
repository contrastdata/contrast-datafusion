// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! 2-stage hash aggregation stream implementation.
//!
//! See comments in [`PartialHashAggregateStream`] and [`FinalHashAggregateStream`]
//! for details.

use std::mem::size_of;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::{
    DataFusionError, Result, assert_ne_or_internal_err, internal_datafusion_err,
    internal_err,
};
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryReclaimer, MemoryReservation,
};
use datafusion_execution::{SpillFile, TaskContext, TryEmitter, async_try_stream};
use futures::stream::{Stream, StreamExt};

use super::AggregateExec;
use super::aggregate_hash_table::{
    AggregateHashTable, ClusteredAggregateTableMetrics, FinalMarker, PartialMarker,
    PartialSkipMarker, SingleMarker,
};
use super::fused;
use super::group_counts::GroupCounts;
use super::grouping_set_states::GroupingSetStates;
use super::order::GroupClusteringMode;
use super::partition_spill::{MAX_LEVEL, PartitionSpill};
use super::pool_share::PoolShare;
use super::skip_partial::SkipAggregationProbe;
use super::spill::AggregateSpill;
use crate::metrics::{
    BaselineMetrics, MetricBuilder, MetricCategory, RecordOutput, SpillMetrics,
};
use crate::reclaim::{ClearOnDrop, Parking};
use crate::spill::get_record_batch_memory_size;
use crate::spill::spill_manager::SpillManager;
use crate::stream::{EmptyRecordBatchStream, RecordBatchStreamAdapter};
use crate::{SendableRecordBatchStream, metrics};

/// Hash aggregation is implemented in two stages: partial and final. This
/// stream implements the partial stage.
///
/// # Example
///
/// SELECT k, AVG(v) FROM t GROUP BY k;
///
/// ## Plan
/// AggregateExec(stage=final)
/// -- RepartitionExec(hash(k))
/// ---- AggregateExec(stage=partial)
///
/// ## Partial Stage Behavior
/// Input: raw rows
/// Output: partial states for all groups (for example, `AVG(x)` emits `SUM(x)`
/// and `COUNT(x)`)
///
/// ## Final Stage Behavior
/// Input: partial states
/// Output: results for all groups (for example, `AVG(x)` calculated from the
/// state)
///
/// # Optimization: DISTINCT LIMIT Soft Limit
///
/// This optimization applies to both [`PartialHashAggregateStream`] and
/// [`FinalHashAggregateStream`].
///
/// Unordered distinct queries such as:
///
/// ```sql
/// SELECT DISTINCT x FROM t LIMIT 10;
/// ```
///
/// are optimized into a two-stage aggregate like:
///
/// ```txt
/// LimitExec, limit=10
/// --AggregateExec(Final), group_by=[x], aggr=[], soft_limit=10
/// ---- RepartitionExec, partitioning=hash(x)
/// ------ AggregateExec(Partial), group_by=[x], aggr=[], soft_limit=10
/// -------- Scan(t)
/// ```
///
/// After each input batch, the stream checks whether the soft limit has been
/// reached. If so, it emits the accumulated groups and stops reading input.
///
/// This operator does not guarantee an exact limit because a single batch can
/// cross the threshold. The downstream limit operator enforces the exact result
/// size.
///
/// # Optimization: Partial Aggregation Skip
///
/// Partial aggregation can be counterproductive for high-cardinality inputs,
/// where most rows create distinct groups. The stream probes the ratio of
/// accumulated groups to input rows while it is still aggregating. If the ratio
/// crosses the configured threshold and all aggregate accumulators can convert
/// raw inputs directly to partial state, the stream emits any already
/// accumulated groups, then switches to a skip state. In that state, each
/// remaining input batch is converted directly to partial aggregate state rows
/// without inserting the rows into the grouped hash table.
///
/// # Feature: Grouping Sets
///
/// `GROUPING SETS`, `CUBE` and `ROLLUP` are expanded in the partial stage: every
/// grouping set of an input batch is evaluated (with the grouping expressions
/// that are not part of the set replaced by `NULL`, plus an internal
/// `__grouping_id` column) and interned into the same hash table. The final
/// stage then merges the expanded keys as a plain group by.
///
/// The partial aggregation skip optimization is disabled for grouping sets.
///
/// # Feature: Memory-limited Execution
///
/// ## Partial Aggregation
///
/// Partial aggregation can emit incomplete results because the final stage merges
/// all intermediate states for the same group. After each input batch the stream
/// reserves what the table holds and may grow into over the next batch; if that
/// exceeds its limit, it emits all accumulated states and continues aggregating
/// the remaining input with an empty table.
///
/// ## Final Aggregation
///
/// During final aggregation, group keys and states accumulate. If memory usage
/// exceeds the budget, spilling is triggered as follows:
/// 1. After aggregating a new input batch, if the memory reservation, which covers
///    what the table may grow into over the next batch, exceeds its limit, spill
///    all accumulated groups and states.
///    - Sort all groups by the group keys before spilling.
/// 2. Repeat until the input is exhausted.
/// 3. Perform a sort-preserving merge of all spill files and feed the merged output
///    into an ordered streaming aggregation, which ensures bounded memory usage and
///    evaluates the final result.
///    - [`ClusteredFinalAggregateStream`](super::clustered_final_stream::ClusteredFinalAggregateStream) is reused for the streaming aggregation.
pub(crate) struct PartialHashAggregateStream {
    /// Output schema: group columns followed by partial aggregate state columns.
    schema: SchemaRef,

    /// Input batches containing raw rows, not partial aggregate state.
    input: SendableRecordBatchStream,

    /// Target output batch size from configuration.
    batch_size: usize,

    /// Memory reservation for group keys and accumulators.
    reservation: MemoryReservation,

    /// Limits the memory reserved ahead for the table's growth.
    pool_share: PoolShare,

    /// Execution metrics shared with the aggregate plan node.
    baseline_metrics: BaselineMetrics,

    /// Tracks partial aggregation row reduction, matching `GroupedHashAggregateStream`.
    reduction_factor: metrics::RatioMetrics,

    /// Number of times accumulated states were emitted due to memory pressure.
    early_emit_count: metrics::Count,

    /// Tracks whether partial aggregation should switch to direct state conversion.
    skip_aggregation_probe: Option<SkipAggregationProbe>,

    /// Optional soft limit on the number of groups to accumulate before output.
    ///
    /// Invariant: when this is `Some(..)`, the accumulators inside `hash_table` must
    /// be empty. See struct comments for details.
    group_values_soft_limit: Option<usize>,

    /// The groups the plan's partitions reach, for later runs to allocate
    /// ahead, recorded once a partition aggregated all its input into one table.
    group_counts: Arc<GroupCounts>,
    partition: usize,

    /// Whether the table emits its groups whenever it outgrows the cache.
    cache_flush: CacheFlush,

    /// The hash table owns the lower-level state for emitting output batches.
    hash_table: Option<AggregateHashTable<PartialMarker>>,
}

/// The groups a partial aggregation's table holds in about a core's cache.
pub(super) const CACHED_GROUPS: usize = 1 << 15;

/// The fewest groups per row of clustered input at which partial aggregation
/// stops: the final aggregation finds the rows of a group together as well, and
/// merges a few rows per group more cheaply than the partial table does.
const CLUSTERED_SKIP_RATE: f64 = 0.2;

/// Whether a partial aggregation emits its groups each time its table holds
/// more than [`CACHED_GROUPS`], so that its lookups stay in the cache.
///
/// Once the table first holds more, it grows on to twice as many groups. If
/// the rows read meanwhile started new groups about as often as the rows
/// before, a larger table reduces the rows no better than a cached one: the
/// rows of a group come close together, as in input clustered by its keys.
/// The table then emits its groups each time it outgrows the cache, and the
/// final aggregation merges them; otherwise it grows as before. If it merges
/// few rows per group, partial aggregation stops instead.
#[derive(Debug, Default)]
pub(super) struct CacheFlush {
    /// The rows aggregated into the table since it was last empty.
    rows: usize,
    state: CacheFlushState,
}

#[derive(Debug, Default)]
enum CacheFlushState {
    /// The table has yet to outgrow the cache.
    #[default]
    Measuring,
    /// The table outgrew the cache with `groups` groups from `rows` rows.
    Growing { groups: usize, rows: usize },
    /// The table emits its groups each time it outgrows the cache, or stops
    /// aggregating if it `skips`.
    Emitting { skips: bool },
    /// The table grows as it needs.
    Growable,
}

impl CacheFlush {
    /// A table that grows as it needs and never emits to stay in the cache.
    fn growable() -> Self {
        Self {
            rows: 0,
            state: CacheFlushState::Growable,
        }
    }

    /// The rule for the table of the partial aggregation `agg`.
    pub(super) fn of(agg: &AggregateExec) -> Self {
        // Grouping sets keep their groups: emitting the table when it outgrows the cache
        // would emit the coarser sets' groups again each time (fork-head aggregated them in
        // the grouped hash stream, which never emits for the cache).
        if agg.states_merged_again || !agg.group_by().is_single() {
            Self::growable()
        } else {
            Self::default()
        }
    }

    /// Whether the table outgrew the cache and was found to hold its groups better
    /// than a cached one: it grows as it needs from then on.
    pub(super) fn grows(&self) -> bool {
        matches!(self.state, CacheFlushState::Growable)
    }

    /// Records `rows` more rows aggregated into a table of `groups` groups;
    /// returns whether the table emits its groups now.
    pub(super) fn emits_after(&mut self, rows: usize, groups: usize) -> bool {
        self.rows += rows;
        match self.state {
            CacheFlushState::Measuring if groups > CACHED_GROUPS => {
                self.state = CacheFlushState::Growing {
                    groups,
                    rows: self.rows,
                };
                false
            }
            CacheFlushState::Growing {
                groups: cached_groups,
                rows: cached_rows,
            } if groups >= 2 * cached_groups => {
                let cached_rate = cached_groups as f64 / cached_rows as f64;
                let growing_rate =
                    (groups - cached_groups) as f64 / (self.rows - cached_rows) as f64;
                if growing_rate >= 0.9 * cached_rate {
                    self.state = CacheFlushState::Emitting {
                        skips: cached_rate >= CLUSTERED_SKIP_RATE,
                    };
                    true
                } else {
                    self.state = CacheFlushState::Growable;
                    false
                }
            }
            CacheFlushState::Emitting { .. } => groups > CACHED_GROUPS,
            _ => false,
        }
    }

    /// Whether partial aggregation of the clustered input stops.
    pub(super) fn skips(&self) -> bool {
        matches!(self.state, CacheFlushState::Emitting { skips: true })
    }

    /// Records that the table emitted all its groups.
    fn emptied(&mut self) {
        self.rows = 0;
        if let CacheFlushState::Growing { .. } = self.state {
            self.state = CacheFlushState::Measuring;
        }
    }
}

/// Hash aggregation is implemented in two stages: partial and final. This
/// stream implements the final stage, and the single stage, which aggregates
/// raw rows until its groups do not fit and then the states of its partial
/// counterpart: see [`Self::new_single`].
///
/// See [`PartialHashAggregateStream`] for details.
pub(crate) struct FinalHashAggregateStream {
    /// Output schema: group columns followed by final aggregate value columns.
    schema: SchemaRef,

    /// Input batches containing partial aggregate state rows, or raw rows while a single
    /// aggregation's table is of rows.
    input: SendableRecordBatchStream,

    /// Execution metrics shared with the aggregate plan node.
    baseline_metrics: BaselineMetrics,

    /// Memory reservation for group keys, accumulators, and spill sorting.
    reservation: MemoryReservation,

    /// Limits the memory reserved ahead for the table's growth.
    pool_share: PoolShare,

    /// See comments for the same variable in [`PartialHashAggregateStream`].
    group_values_soft_limit: Option<usize>,

    /// See comments for the same variable in [`PartialHashAggregateStream`].
    group_counts: Arc<GroupCounts>,
    partition: usize,

    /// The hash table owns the lower-level
    /// state for emitting output batches.
    ///
    /// This will be None when creating the stream
    hash_table: Option<FinalTable>,
    /// `None` if spilling is not supported by the configured `DiskManager`.
    spill_context: Option<Box<AggregateSpill>>,

    /// The partitions of groups and the files of those spilled, if the aggregation spills by
    /// partition; deep in splitting, or once the groups of a spilled partition do not split,
    /// it spills sorted runs instead.
    partition_spill: Option<PartitionSpill>,
    /// What aggregates the spilled partitions once the table is emitted.
    replay: Option<PartitionReplay>,
    /// The aggregation of the spilled partitions, once the input is done.
    replay_stream: Option<SendableRecordBatchStream>,
    /// Where the reservation passes between the aggregations of spilled partitions, still
    /// holding its bytes, so that a sibling cannot take them in between: the table's own
    /// reservation goes there once its groups are emitted.
    handoff: Option<Handoff>,
    /// Whether this aggregates a spilled partition, whose reservation goes back to `handoff`
    /// with its bytes when done, for the next partition.
    replays_partition: bool,
    /// Lets the pool spill the table while the input is pending, if the aggregation spills by
    /// partition and is not of a spilled partition.
    reclaimer: Option<Arc<AggregateReclaimer>>,
    /// What turns a single aggregation's raw rows into states, while its table is of rows: the
    /// rest of the input is turned into states once the table is of states.
    states: Option<GroupingSetStates>,
    /// Whether the aggregation is a single aggregation, whose spilled partitions are aggregated
    /// by its final counterpart.
    single: bool,
    /// Whether to hand over to the fused aggregation, until that is decided.
    handover: Option<Box<Handover>>,
    /// The fused aggregation that goes on, once it took over.
    fused: Option<SendableRecordBatchStream>,
}

/// Where the table of a final or single aggregation grows past the cache while most of its
/// input starts new groups, each row costs a cache miss or more there. The fused aggregation
/// partitions such rows first, to aggregate each partition in the cache: the table then hands
/// it its groups, as states, and the rest of the input. An aggregation of fewer groups, or one
/// that spilled, never gets to that.
struct Handover {
    agg: AggregateExec,
    context: Arc<TaskContext>,
    /// The rows and the groups when the table was last looked at, and the rows since.
    rows: usize,
    groups: usize,
    /// The groups at which to look at the table again.
    look_at: usize,
}

/// The table hands over where at least one row in this many since the last look, when it held
/// half as many groups, starts a group.
const HANDOVER_INVERSE: usize = 2;
/// The groups past which a table that reduces its input more than that stays for good.
const HANDOVER_MOST: usize = 32 * CACHED_GROUPS;

impl Handover {
    fn new(agg: &AggregateExec, context: &Arc<TaskContext>) -> Option<Box<Self>> {
        let on = context
            .session_config()
            .options()
            .execution
            .fused_aggregation
            && agg.group_by().is_single()
            && agg.limit_options().is_none();
        on.then(|| {
            Box::new(Self {
                agg: agg.clone(),
                context: Arc::clone(context),
                rows: 0,
                groups: 0,
                look_at: context
                    .session_config()
                    .get_extension::<fused::Tuning>()
                    .map_or(CACHED_GROUPS, |tuning| tuning.go_on_groups),
            })
        })
    }

    /// Counts `rows` more rows, with which the table holds `groups` groups. Returns whether it
    /// hands over now, and `None` once it never will.
    fn after(&mut self, rows: usize, groups: usize) -> Option<bool> {
        self.rows += rows;
        if groups <= self.look_at {
            return Some(false);
        }
        if (groups - self.groups) * HANDOVER_INVERSE >= self.rows {
            return Some(true);
        }
        (groups < HANDOVER_MOST).then(|| {
            self.rows = 0;
            self.groups = groups;
            self.look_at = 2 * groups;
            false
        })
    }
}

/// A reservation that passes from one aggregation of spilled partitions to the next.
type Handoff = Arc<std::sync::Mutex<Option<MemoryReservation>>>;

/// The table of a final aggregation and what it spills to, while [`consume_input`] holds them.
///
/// [`consume_input`]: FinalHashAggregateStream::consume_input
type TableState = (FinalTable, Option<Box<AggregateSpill>>);

/// The table of a final hash aggregation. A single aggregation's table holds the groups of its
/// raw rows while they fit; then it becomes a table of their states, which spills by partition
/// as every final aggregation's does.
enum FinalTable {
    Rows(Box<RowsTable>),
    States(Box<AggregateHashTable<FinalMarker>>),
}

/// A single aggregation's table of raw rows, and what makes it a table of states.
struct RowsTable {
    table: AggregateHashTable<SingleMarker>,
    /// The single aggregation's final counterpart, which aggregates the states.
    aggregate: Arc<AggregateExec>,
    partition: usize,
    schema: SchemaRef,
    batch_size: usize,
}

impl FinalTable {
    fn of_rows(&self) -> bool {
        matches!(self, Self::Rows(_))
    }

    fn memory_size(&self) -> usize {
        match self {
            Self::Rows(rows) => rows.table.memory_size(),
            Self::States(table) => table.memory_size(),
        }
    }

    fn memory_size_for_next_batch(&self, num_rows: usize) -> usize {
        match self {
            Self::Rows(rows) => rows.table.memory_size_for_next_batch(num_rows),
            Self::States(table) => table.memory_size_for_next_batch(num_rows),
        }
    }

    fn building_group_count(&self) -> usize {
        match self {
            Self::Rows(rows) => rows.table.building_group_count(),
            Self::States(table) => table.building_group_count(),
        }
    }

    fn share_repeated_values(&mut self, reservation: &MemoryReservation) -> bool {
        match self {
            Self::Rows(rows) => rows.table.share_repeated_values(reservation),
            Self::States(table) => table.share_repeated_values(reservation),
        }
    }

    fn take_state_batch(&mut self) -> Result<Option<RecordBatch>> {
        match self {
            Self::Rows(rows) => rows.table.take_state_batch(),
            Self::States(table) => table.take_state_batch(),
        }
    }

    /// Updates the groups from raw rows, or merges states into them.
    fn aggregate_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        match self {
            Self::Rows(rows) => rows.table.aggregate_batch(batch),
            Self::States(table) => table.aggregate_batch(batch),
        }
    }

    fn start_output(&mut self) -> Result<()> {
        match self {
            Self::Rows(rows) => rows.table.start_output(),
            Self::States(table) => table.start_output(),
        }
    }

    fn next_output_batch(&mut self) -> Result<Option<RecordBatch>> {
        match self {
            Self::Rows(rows) => rows.table.next_output_batch(),
            Self::States(table) => table.next_output_batch(),
        }
    }

    fn reserve_expected_groups(
        &mut self,
        agg: &AggregateExec,
        pool: &dyn datafusion_execution::memory_pool::MemoryPool,
        reservation: &MemoryReservation,
    ) {
        match self {
            Self::Rows(rows) => {
                rows.table.reserve_expected_groups(agg, pool, reservation)
            }
            Self::States(table) => table.reserve_expected_groups(agg, pool, reservation),
        }
    }

    /// Makes a table of rows a table of states, which spills its states by partition as a table
    /// of states does: the largest partitions to disk and the rest into the table of states if
    /// `reservation`, which holds the table, makes room for a copy of them. Returns whether the
    /// table was of rows.
    fn make_states(
        &mut self,
        partition_spill: &mut PartitionSpill,
        reservation: &MemoryReservation,
    ) -> Result<bool> {
        let Self::Rows(rows) = self else {
            return Ok(false);
        };
        let state = rows.table.take_state_batch()?;
        let states = AggregateHashTable::<FinalMarker>::new(
            &rows.aggregate,
            rows.partition,
            Arc::clone(&rows.schema),
            rows.batch_size,
        )?;
        // The table of rows goes.
        *self = Self::States(Box::new(states));
        let Self::States(states) = self else {
            return internal_err!("a table of rows did not become a table of states");
        };
        if let Some(state) = state {
            // The reservation holds the states until they are spilled or copied.
            reservation.resize(get_record_batch_memory_size(&state));
            let kept = partition_spill
                .spill_state(&state, |bytes| reservation.try_grow_ahead(bytes).is_ok())?;
            // The copy of the kept rows is made.
            reservation.backed(usize::MAX);
            drop(state);
            if let Some(kept) = kept {
                states.aggregate_batch(&kept)?;
            }
        }
        reservation.resize(states.memory_size() + partition_spill.gathered_bytes());
        Ok(true)
    }

    /// The table of states, if the table is one.
    fn states(&self) -> Option<&AggregateHashTable<FinalMarker>> {
        match self {
            Self::Rows(_) => None,
            Self::States(table) => Some(table),
        }
    }
}

/// A final aggregation's table and what it spills to, parked while its input is pending, when
/// the pool may take them: see [`AggregateReclaimer`].
struct ParkedTable {
    hash_table: FinalTable,
    spill_context: Option<Box<AggregateSpill>>,
    partition_spill: PartitionSpill,
    reservation: MemoryReservation,
    /// The partition's share of what the pool allows, when the table was parked.
    share: usize,
}

impl ParkedTable {
    /// Has equal strings of the table held once, and if that does not free `bytes`, writes the
    /// rows gathered for spilled partitions, then spills partitions until the table holds
    /// `bytes` fewer than both did, or nothing: what it keeps is reserved ahead before it is
    /// copied, or every partition goes. A table of rows becomes a table of states first.
    fn spill(mut self, bytes: usize) -> Result<Self> {
        let freed = self.hash_table.memory_size();
        if self.hash_table.share_repeated_values(&self.reservation) {
            let size = self.hash_table.memory_size();
            self.reservation
                .resize(size + self.partition_spill.gathered_bytes());
            if freed.saturating_sub(size) >= bytes {
                return Ok(self);
            }
        }
        // A table of rows becomes a table of states, spilling its largest partitions first.
        self.hash_table
            .make_states(&mut self.partition_spill, &self.reservation)?;
        let bytes =
            bytes.saturating_sub(freed.saturating_sub(self.hash_table.memory_size()));
        let bytes = bytes.saturating_sub(self.partition_spill.gathered_bytes());
        self.partition_spill.write_all_gathered()?;
        let target = self.hash_table.memory_size().saturating_sub(bytes);
        while self.hash_table.memory_size() > target {
            let Some(state) = self.hash_table.take_state_batch()? else {
                break;
            };
            let reservation = &self.reservation;
            let kept = self
                .partition_spill
                .spill_state(&state, |bytes| reservation.try_grow_ahead(bytes).is_ok())?;
            self.reservation.backed(usize::MAX);
            drop(state);
            if let Some(kept) = kept {
                self.hash_table.aggregate_batch(&kept)?;
            }
        }
        self.reservation.resize(
            self.hash_table.memory_size() + self.partition_spill.gathered_bytes(),
        );
        Ok(self)
    }
}

/// Lets the memory pool take the table of a final aggregation that waits for input and have it
/// spill partitions: see [`Parking`].
type AggregateReclaimer = Parking<ParkedTable>;

/// A parking for a final aggregation's table, if there is a runtime to spill it on.
fn aggregate_reclaimer() -> Option<Arc<AggregateReclaimer>> {
    Parking::start(
        |table: &ParkedTable| {
            let gathered = table.partition_spill.gathered_bytes();
            // Taken, a table of rows becomes a table of states, and every row after costs more
            // to aggregate: it offers only what it holds beyond the partition's share, which it
            // may grow past as the pool can take it, as Spark's memory manager spills what
            // fits the need rather than the largest consumer whole.
            if table.hash_table.of_rows() && table.hash_table.building_group_count() > 1 {
                return table.reservation.size().saturating_sub(table.share);
            }
            if table.hash_table.building_group_count() > 1 {
                table
                    .reservation
                    .size()
                    .min(table.hash_table.memory_size() + gathered)
            } else {
                table.reservation.size().min(gathered)
            }
        },
        ParkedTable::spill,
    )
}

/// The aggregation of each spilled partition from its file, after the table's groups.
struct PartitionReplay {
    agg: AggregateExec,
    context: Arc<TaskContext>,
    partition: usize,
    level: usize,
    manager: SpillManager,
    files: Vec<Arc<dyn SpillFile>>,
}

impl PartitionReplay {
    fn into_stream(
        self,
        schema: SchemaRef,
        handoff: Handoff,
    ) -> SendableRecordBatchStream {
        let Self {
            agg,
            context,
            partition,
            level,
            manager,
            files,
        } = self;
        // Each partition's aggregation starts once the previous one is done, and takes the
        // reservation it handed back.
        let aggregated = futures::stream::iter(files)
            .map(move |file| {
                let input = manager.read_spill_as_stream(file, None)?;
                FinalHashAggregateStream::new_with_input_at_level(
                    &agg,
                    &context,
                    partition,
                    input,
                    level,
                    Some(Arc::clone(&handoff)),
                )
                .map(FinalHashAggregateStream::into_stream)
            })
            .flat_map(|aggregated| match aggregated {
                Ok(stream) => stream.boxed(),
                Err(e) => futures::stream::once(async move { Err(e) }).boxed(),
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, aggregated))
    }
}

/// The probe that says when partition `partition` of the partial aggregation `agg` stops
/// aggregating its input, as the session has it; none where it never does.
pub(super) fn skip_aggregation_probe(
    agg: &AggregateExec,
    context: &TaskContext,
    partition: usize,
) -> Option<SkipAggregationProbe> {
    if agg.group_by().is_single() && !agg.keeps_aggregating {
        let options = &context.session_config().options().execution;
        let probe_ratio_threshold =
            options.skip_partial_aggregation_probe_ratio_threshold;
        // A threshold >= 1.0 means the ratio (num_groups / input_rows) can
        // never exceed it, so the feature is effectively disabled.
        if probe_ratio_threshold >= 1.0 {
            None
        } else {
            let skipped_aggregation_rows = MetricBuilder::new(&agg.metrics)
                .with_category(MetricCategory::Rows)
                .counter("skipped_aggregation_rows", partition);
            let probe_rows = options.skip_partial_aggregation_probe_rows_threshold;
            let probe = SkipAggregationProbe::new(
                if agg.states_merged_again {
                    probe_rows.saturating_mul(super::MERGED_AGAIN_PROBE_FACTOR)
                } else {
                    probe_rows
                },
                probe_ratio_threshold,
                skipped_aggregation_rows,
            );
            // States that other aggregations merge again are worth reducing
            // in a table of any size, as `CacheFlush::growable` has it.
            Some(if agg.states_merged_again {
                probe
            } else {
                probe.with_uncached(
                    CACHED_GROUPS,
                    options.skip_partial_aggregation_uncached_ratio_threshold,
                    probe_rows.saturating_mul(super::UNCACHED_PROBE_FACTOR),
                )
            })
        }
    } else {
        None
    }
}

#[derive(PartialEq)]
enum HandleInputResult {
    ProcessNext,
    ReachedLimit,
    #[expect(clippy::upper_case_acronyms)]
    OOM,
    /// The table outgrew the cache on clustered input: emit its groups.
    CacheFull,
    SwitchToSkipAggregation,
}

impl PartialHashAggregateStream {
    pub fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        debug_assert_eq!(agg.mode, super::AggregateMode::Partial);
        debug_assert_eq!(agg.group_clustering_mode, GroupClusteringMode::None);

        let schema = Arc::clone(&agg.schema);
        let input = agg.input.execute(partition, Arc::clone(context))?;
        let batch_size = context.session_config().batch_size();
        let baseline_metrics = BaselineMetrics::new(&agg.metrics, partition);

        // Preserve the existing aggregate metric surface for this plan node.
        let _spill_metrics = SpillMetrics::new(&agg.metrics, partition);
        let reduction_factor = MetricBuilder::new(&agg.metrics)
            .with_type(metrics::MetricType::Summary)
            .ratio_metrics("reduction_factor", partition);
        let early_emit_count =
            MetricBuilder::new(&agg.metrics).counter("early_emit_count", partition);

        let mut hash_table = AggregateHashTable::<PartialMarker>::new(
            agg,
            partition,
            Arc::clone(&schema),
            batch_size,
        )?;
        let skip_aggregation_probe = skip_aggregation_probe(agg, context, partition);

        let reservation =
            MemoryConsumer::new(format!("PartialHashAggregateStream[{partition}]"))
                // We interpret 'can spill' as 'can handle memory back pressure'.
                // This value needs to be set to true for the default memory pool implementations
                // to ensure fair application of back pressure amongst the memory consumers.
                .with_can_spill(true)
                .register(context.memory_pool());
        hash_table.reserve_expected_groups(
            agg,
            context.memory_pool().as_ref(),
            &reservation,
        );

        // Reserve memory for the initial hash table. that we hold for the lifetime of the stream.
        // The groups an earlier run reached may be reserved and allocated already; a table that
        // allocates them as it fills keeps what was reserved for them.
        super::reserve_initial_table(&reservation, hash_table.memory_size());

        Ok(Self {
            schema,
            input,
            batch_size,
            baseline_metrics,
            reservation,
            pool_share: PoolShare::new(
                context.memory_pool(),
                agg.cache.output_partitioning().partition_count(),
            ),
            reduction_factor,
            early_emit_count,
            skip_aggregation_probe,
            group_values_soft_limit: agg.limit_options().map(|config| config.limit()),
            group_counts: agg.group_counts.shared(),
            partition,
            cache_flush: CacheFlush::of(agg),
            hash_table: Some(hash_table),
        })
    }

    pub(crate) fn into_stream(self) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);

        Box::pin(RecordBatchStreamAdapter::new(schema, self.create_stream()))
    }

    /// Entry point for the partial hash aggregate state machine.
    ///
    /// See comments in [`PartialHashAggregateStream`] for high-level ideas.
    fn create_stream(mut self) -> impl Stream<Item = Result<RecordBatch>> {
        async_try_stream(|mut emitter| async move {
            let mut hash_table = self
                .hash_table
                .take()
                .expect("hash_table should not be None");

            debug_assert!(hash_table.is_building());
            let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();

            let mut last_state = HandleInputResult::ProcessNext;
            // Whether memory pressure emitted groups before the input ended, so
            // that the table never held all of them.
            let mut emitted_early = false;
            while let Some(batch) = self.input.next().await.transpose()? {
                let timer = elapsed_compute.timer();
                last_state = self.handle_input_batch(&batch, &mut hash_table)?;

                match last_state {
                    HandleInputResult::ProcessNext => {}
                    HandleInputResult::ReachedLimit
                    | HandleInputResult::SwitchToSkipAggregation => {
                        break;
                    }
                    HandleInputResult::OOM | HandleInputResult::CacheFull => {
                        let materialized_group_states = hash_table.take_state_batch()?.ok_or_else(|| {
                            internal_datafusion_err!(
                                "Partial hash aggregate emitted early with no aggregated groups"
                            )
                        })?;

                        if last_state == HandleInputResult::OOM {
                            self.early_emit_count.add(1);
                        }
                        self.cache_flush.emptied();
                        emitted_early = true;
                        timer.done();
                        self.emit_on_memory_pressure(
                            materialized_group_states,
                            &mut emitter,
                            hash_table.memory_size(),
                        )
                        .await?;
                    }
                }
            }

            let timer = elapsed_compute.timer();

            if last_state == HandleInputResult::ProcessNext && !emitted_early {
                self.group_counts
                    .record(self.partition, hash_table.building_group_count());
            }

            let skip_hash_table =
                if last_state == HandleInputResult::SwitchToSkipAggregation {
                    Some(hash_table.partial_skip_table()?)
                } else {
                    self.close_input();

                    None
                };
            hash_table.start_output()?;

            timer.done();

            self.produce_output(hash_table, &mut emitter).await?;

            if let Some(hash_table) = skip_hash_table {
                self.skip_rest_of_aggregation(hash_table, emitter).await?;
            }

            Ok(())
        })
    }

    /// See comments in [`Self::group_values_soft_limit`] for details.
    fn hit_soft_group_limit(
        &self,
        hash_table: &AggregateHashTable<PartialMarker>,
    ) -> bool {
        self.group_values_soft_limit
            .is_some_and(|limit| limit <= hash_table.building_group_count())
    }

    /// Updates skip aggregation probe state, for a table of `table_groups` groups.
    fn update_skip_aggregation_probe(
        &mut self,
        input_rows: usize,
        new_groups: usize,
        table_groups: usize,
    ) {
        if let Some(probe) = self.skip_aggregation_probe.as_mut() {
            probe.update_state_with_table(input_rows, new_groups, table_groups);
        }
    }

    /// Returns true if the aggregation probe indicates that aggregation
    /// should be skipped.
    fn should_skip_aggregation(&self) -> bool {
        self.skip_aggregation_probe
            .as_ref()
            .is_some_and(|probe| probe.should_skip())
    }

    fn close_input(&mut self) {
        let input_schema = self.input.schema();
        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
    }

    /// Aggregate input batch into the hash table
    fn handle_input_batch(
        &mut self,
        batch: &RecordBatch,
        hash_table: &mut AggregateHashTable<PartialMarker>,
    ) -> Result<HandleInputResult> {
        // ----------------------------------
        // Step 1: Aggregate the input batch
        // ----------------------------------
        let input_rows = batch.num_rows();
        self.reduction_factor.add_total(input_rows);
        let groups_before = hash_table.building_group_count();
        hash_table.aggregate_batch(batch)?;

        // --------------------------------
        // Step 2: Soft limit optimization
        // --------------------------------
        if self.hit_soft_group_limit(hash_table) {
            return Ok(HandleInputResult::ReachedLimit);
        }

        // ----------------------------------------------
        // Step 3: Skip partial aggregation optimization
        // ----------------------------------------------
        let table_groups = hash_table.building_group_count();
        self.update_skip_aggregation_probe(
            input_rows,
            table_groups - groups_before,
            table_groups,
        );

        // True branch: a decision has been made to skip partial aggregation.
        if self.should_skip_aggregation() {
            return Ok(HandleInputResult::SwitchToSkipAggregation);
        }

        // ------------------------------------------------
        // Step 4: Clustered keys (early emit out of cache)
        // ------------------------------------------------
        if self
            .cache_flush
            .emits_after(input_rows, hash_table.building_group_count())
        {
            if self.cache_flush.skips() && self.skip_aggregation_probe.is_some() {
                return Ok(HandleInputResult::SwitchToSkipAggregation);
            }
            return Ok(HandleInputResult::CacheFull);
        }

        // -------------------------------------------------
        // Step 5: Larger-than-memory execution (early emit)
        // -------------------------------------------------
        let size = hash_table.memory_size_for_next_batch(input_rows);
        let resize_result = self.pool_share.try_reserve_ahead(
            &self.reservation,
            size,
            size.saturating_sub(hash_table.memory_size()),
        );
        match resize_result {
            Ok(()) => Ok(HandleInputResult::ProcessNext),
            Err(DataFusionError::ResourcesExhausted(_)) => Ok(HandleInputResult::OOM),
            Err(e) => Err(e),
        }
    }

    /// Emit a materialized partial-state batch in `batch_size` slices.
    async fn emit_on_memory_pressure(
        &mut self,
        mut remaining_groups: RecordBatch,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
        hash_table_mem_size: usize,
    ) -> Result<()> {
        let remaining_groups_memory = remaining_groups.get_array_memory_size();

        match self
            .reservation
            .try_resize(hash_table_mem_size + remaining_groups_memory)
        {
            Ok(()) => {}
            Err(DataFusionError::ResourcesExhausted(_)) => {
                // The emptied table can keep more capacity than the reservation
                // held for it, such as accumulator lanes, so only shrink the
                // reservation: growing could fail at the memory limit
                // (apache/datafusion#25900).
                self.reservation
                    .shrink(self.reservation.size().saturating_sub(hash_table_mem_size));
                self.reduction_factor.add_part(remaining_groups.num_rows());
                emitter
                    .emit(remaining_groups.record_output(&self.baseline_metrics))
                    .await;
                return Ok(());
            }
            Err(error) => return Err(error),
        }

        while remaining_groups.num_rows() > self.batch_size {
            let output = remaining_groups.slice(0, self.batch_size);
            remaining_groups = remaining_groups.slice(
                self.batch_size,
                remaining_groups.num_rows() - self.batch_size,
            );
            self.reduction_factor.add_part(output.num_rows());
            emitter
                .emit(output.record_output(&self.baseline_metrics))
                .await;
        }

        self.reduction_factor.add_part(remaining_groups.num_rows());
        self.reservation.try_shrink(remaining_groups_memory)?;
        emitter
            .emit(remaining_groups.record_output(&self.baseline_metrics))
            .await;
        Ok(())
    }

    /// emit partial aggregate state batches.
    async fn produce_output(
        &mut self,
        mut hash_table: AggregateHashTable<PartialMarker>,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        debug_assert!(!hash_table.is_building());

        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let mut timer = elapsed_compute.timer();

        loop {
            let Some(batch) = hash_table.next_output_batch()? else {
                // Only reachable when the table held no groups at all: a
                // non-empty table always reports its last batch together with
                // the `Done` state, which the `try_resize` below already zeroes.
                self.reservation.try_resize(0)?;
                return Ok(());
            };

            debug_assert!(batch.num_rows() > 0);

            // The table hands over its groups as they are materialized and
            // reports a size of 0 once it reaches `Done`, so this releases the
            // reservation before the final batch goes downstream.
            let _ = self.reservation.try_resize(hash_table.memory_size());
            self.reduction_factor.add_part(batch.num_rows());

            timer.done();
            emitter
                .emit(batch.record_output(&self.baseline_metrics))
                .await;
            timer = elapsed_compute.timer();
        }
    }

    /// convert raw input directly to partial states.
    async fn skip_rest_of_aggregation(
        &mut self,
        mut hash_table: AggregateHashTable<PartialSkipMarker>,
        mut emitter: TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();

        while let Some(batch) = self.input.next().await.transpose()? {
            if let Some(probe) = self.skip_aggregation_probe.as_mut() {
                probe.record_skipped(&batch);
            }

            let result = {
                let _timer = elapsed_compute.timer();
                hash_table.convert_batch_to_state(&batch)?
            };

            emitter
                .emit(result.record_output(&self.baseline_metrics))
                .await;
        }

        self.close_input();

        Ok(())
    }
}

impl FinalHashAggregateStream {
    pub fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        debug_assert!(matches!(
            agg.mode,
            super::AggregateMode::Final | super::AggregateMode::FinalPartitioned
        ));
        debug_assert_eq!(agg.group_clustering_mode, GroupClusteringMode::None);

        let input = agg.input.execute(partition, Arc::clone(context))?;
        let mut stream = Self::new_with_input(agg, context, partition, input)?;
        stream.handover = Handover::new(agg, context);
        Ok(stream)
    }

    /// Builds the stream over `input` instead of executing the plan's input.
    pub(in crate::aggregates) fn new_with_input(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
        input: SendableRecordBatchStream,
    ) -> Result<Self> {
        Self::new_with_input_at_level(agg, context, partition, input, 0, None)
    }

    /// The final aggregation of `agg` over `input`, at `level` of splitting spilled partitions,
    /// with the reservation in `handoff` if it is an aggregation of a spilled partition.
    pub(super) fn new_with_input_at_level(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
        input: SendableRecordBatchStream,
        level: usize,
        handoff: Option<Handoff>,
    ) -> Result<Self> {
        let table = FinalTable::States(Box::new(AggregateHashTable::<FinalMarker>::new(
            agg,
            partition,
            Arc::clone(&agg.schema),
            context.session_config().batch_size(),
        )?));
        let state_schema = input.schema();
        Self::with_table(
            agg,
            context,
            partition,
            input,
            &state_schema,
            level,
            handoff,
            table,
            agg,
        )
    }

    /// The single aggregation `agg` of its raw input. While its groups fit, the table updates
    /// them from raw rows. Once the memory pool refuses the table's growth, or takes the table
    /// while its input is pending, the table becomes a table of their states: the largest
    /// partitions of the states go to disk, the rest into the table of states if the pool makes
    /// room for them, and the rest of the input follows as states. From then on it is the final
    /// aggregation of `agg`'s final counterpart, which spills by partition; nothing is sorted or
    /// merged, and each spilled row is written and read once per level. The table of rows emits
    /// every grouping set of the group by, the grand total of an empty grouping set among them
    /// even over no rows.
    ///
    /// For an unordered distinct aggregation with a soft limit (`SELECT DISTINCT x FROM t LIMIT
    /// 10`), the stream emits its groups once the limit is reached, until it spills.
    pub(crate) fn new_single(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        debug_assert!(matches!(
            agg.mode,
            super::AggregateMode::Single | super::AggregateMode::SinglePartitioned
        ));
        debug_assert_eq!(agg.group_clustering_mode, GroupClusteringMode::None);
        let counterpart = agg.final_counterpart()?;
        let input = agg.input.execute(partition, Arc::clone(context))?;
        let schema = Arc::clone(&agg.schema);
        let batch_size = context.session_config().batch_size();
        let table = FinalTable::Rows(Box::new(RowsTable {
            table: AggregateHashTable::<SingleMarker>::new(
                agg,
                partition,
                Arc::clone(&schema),
                Arc::clone(&counterpart.partial.schema),
                batch_size,
            )?,
            aggregate: Arc::clone(&counterpart.aggregate),
            partition,
            schema: Arc::clone(&schema),
            batch_size,
        }));
        let mut stream = Self::with_table(
            &counterpart.aggregate,
            context,
            partition,
            input,
            &counterpart.partial.schema,
            0,
            None,
            table,
            agg,
        )?;
        stream.schema = schema;
        stream.states = Some(GroupingSetStates::new(&counterpart.partial)?);
        stream.single = true;
        stream.handover = Handover::new(agg, context);
        Ok(stream)
    }

    /// The final aggregation of `agg` over `input` into `hash_table`, where `input_schema` is
    /// the schema of `agg`'s states and `origin` the plan whose earlier runs size the table.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts of a final aggregation"
    )]
    fn with_table(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
        input: SendableRecordBatchStream,
        input_schema: &SchemaRef,
        level: usize,
        handoff: Option<Handoff>,
        mut hash_table: FinalTable,
        origin: &AggregateExec,
    ) -> Result<Self> {
        let schema = Arc::clone(&agg.schema);
        let input_schema = Arc::clone(input_schema);
        let batch_size = context.session_config().batch_size();
        let baseline_metrics = BaselineMetrics::new(&agg.metrics, partition);
        let spill_metrics = SpillMetrics::new(&agg.metrics, partition);

        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let partition_spill = (can_spill && level < MAX_LEVEL).then(|| -> Result<_> {
            let group_columns = agg
                .group_by()
                .group_schema(&agg.input().schema())?
                .fields()
                .len();
            let manager = SpillManager::new(
                context.runtime_env(),
                spill_metrics.clone(),
                Arc::clone(&input_schema),
            )
            .with_compression_type(context.session_config().spill_compression());
            Ok(PartitionSpill::new(
                level,
                group_columns,
                manager,
                batch_size,
            ))
        });
        let partition_spill = partition_spill.transpose()?;
        let spill_context = if can_spill {
            Some(Box::new(AggregateSpill::try_new(
                "FinalHashAggregateSpill",
                agg,
                context,
                batch_size,
                &GroupClusteringMode::None,
                &input_schema,
                spill_metrics,
            )?))
        } else {
            None
        };

        let handed = handoff
            .as_ref()
            .and_then(|handoff| handoff.lock().unwrap_or_else(|e| e.into_inner()).take());
        // The aggregation of the input, rather than of a spilled partition, lets the pool spill
        // its table while it waits for input.
        let reclaimer = (partition_spill.is_some() && handoff.is_none())
            .then(aggregate_reclaimer)
            .flatten();
        let stage = if hash_table.of_rows() {
            "Single"
        } else {
            "Final"
        };
        let name = format!("{stage}HashAggregateStream[{partition}]");
        let reservation = match (handed, &reclaimer) {
            (Some(reservation), _) => reservation,
            (None, Some(reclaimer)) => MemoryConsumer::new(name)
                .with_reclaimer(Arc::clone(reclaimer) as Arc<dyn MemoryReclaimer>)
                .register(context.memory_pool()),
            (None, None) => MemoryConsumer::new(name)
                .with_can_spill(can_spill)
                .register(context.memory_pool()),
        };
        hash_table.reserve_expected_groups(
            origin,
            context.memory_pool().as_ref(),
            &reservation,
        );

        // Reserve memory for the initial hash table. that we hold for the lifetime of the stream.
        // The groups an earlier run reached may be reserved and allocated already (a table that
        // allocates them as it fills keeps what was reserved for them). A handed reservation
        // keeps the bytes it holds.
        let size = hash_table.memory_size();
        // An aggregation of a spilled partition whose handed reservation holds less counts its
        // empty table rather than refusing it.
        if handoff.is_some() {
            reservation.resize(size.max(reservation.size()));
        } else {
            super::reserve_initial_table(&reservation, size);
        }

        Ok(Self {
            schema,
            input,
            baseline_metrics,
            reservation,
            pool_share: PoolShare::new(
                context.memory_pool(),
                agg.cache.output_partitioning().partition_count(),
            ),
            group_values_soft_limit: agg.limit_options().map(|config| config.limit()),
            group_counts: origin.group_counts.shared(),
            partition,
            hash_table: Some(hash_table),
            spill_context,
            replay: partition_spill.is_some().then(|| PartitionReplay {
                agg: agg.clone(),
                context: Arc::clone(context),
                partition,
                level: level + 1,
                manager: SpillManager::new(
                    context.runtime_env(),
                    SpillMetrics::new(&agg.metrics, partition),
                    Arc::clone(&input_schema),
                )
                .with_compression_type(context.session_config().spill_compression()),
                files: vec![],
            }),
            partition_spill,
            replay_stream: None,
            replays_partition: handoff.is_some(),
            handoff,
            reclaimer,
            states: None,
            single: false,
            handover: None,
            fused: None,
        })
    }

    pub(crate) fn into_stream(self) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);

        Box::pin(RecordBatchStreamAdapter::new(schema, self.create_stream()))
    }

    /// Entry point for the final hash aggregate flow
    ///
    /// See comments in [`FinalHashAggregateStream`] for high-level ideas.
    fn create_stream(mut self) -> impl Stream<Item = Result<RecordBatch>> {
        async_try_stream(|mut emitter| async move {
            // A parked table keeps its reservation, and through it the reclaimer, alive.
            let _clear = self.reclaimer.clone().map(ClearOnDrop);
            let hash_table = self
                .hash_table
                .take()
                .expect("hash_table should not be None");
            let spill_context = self.spill_context.take();

            let (hash_table, spill_context) =
                self.consume_input((hash_table, spill_context)).await?;
            self.close_input();
            if let Some(mut stream) = self.fused.take() {
                drop((hash_table, spill_context));
                // It counts its output itself.
                while let Some(batch) = stream.next().await.transpose()? {
                    emitter.emit(batch).await;
                }
                return Ok(());
            }

            match spill_context {
                // - If spilled before, perform merging spill runs
                Some(spill_context) if spill_context.has_spills() => {
                    self.produce_output_from_spills(hash_table, spill_context, emitter)
                        .await?
                }
                // Either all the input fit in memory, or hit soft group limit with no
                // spilling, or the groups of spilled partitions are aggregated next
                spill_context => {
                    // A single aggregation records the groups only of a partition that
                    // aggregated all its input as rows.
                    if !self.single || hash_table.of_rows() {
                        self.group_counts
                            .record(self.partition, hash_table.building_group_count());
                    }
                    // The spilled partitions are aggregated after the table's groups.
                    self.replay_stream = self.take_replay()?;
                    self.produce_output_from_memory(
                        hash_table,
                        spill_context,
                        &mut emitter,
                    )
                    .await?;
                    if let Some(mut stream) = self.after_table() {
                        // Passes the output of the aggregations of the spilled partitions
                        // through: they count their output themselves.
                        while let Some(batch) = stream.next().await.transpose()? {
                            emitter.emit(batch).await;
                        }
                    }
                }
            }

            self.finish_handoff();
            Ok(())
        })
    }

    /// Turns the rest of a single aggregation's raw input into states, once its table is of
    /// states.
    fn take_states_of_input(&mut self) {
        if let Some(states) = self.states.take() {
            let input_schema = self.input.schema();
            let input = std::mem::replace(
                &mut self.input,
                Box::pin(EmptyRecordBatchStream::new(input_schema)),
            );
            self.input = states.into_stream(input);
        }
    }

    /// After `rows` rows, hands the table's groups and the rest of the input over to the fused
    /// aggregation if that does better: see [`Handover`]. Returns whether it did.
    fn hands_over(&mut self, table: &mut FinalTable, rows: usize) -> Result<bool> {
        let Some(handover) = &mut self.handover else {
            return Ok(false);
        };
        match handover.after(rows, table.building_group_count()) {
            Some(false) => return Ok(false),
            Some(true) => {}
            None => {
                self.handover = None;
                return Ok(false);
            }
        }
        let Some(handover) = self.handover.take() else {
            return Ok(false);
        };
        let Some(plan) = fused::try_go_on(&handover.agg, &handover.context) else {
            return Ok(false);
        };
        let states = table.take_state_batch()?;
        let reservation = self.reservation.take();
        reservation.resize(states.as_ref().map_or(0, get_record_batch_memory_size));
        let input_schema = self.input.schema();
        let input = std::mem::replace(
            &mut self.input,
            Box::pin(EmptyRecordBatchStream::new(input_schema)),
        );
        self.fused = Some(fused::go_on(
            plan,
            &handover.agg,
            self.partition,
            &handover.context,
            fused::Handed {
                states,
                reservation,
                input,
            },
        )?);
        Ok(true)
    }

    fn close_input(&mut self) {
        let input_schema = self.input.schema();
        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
    }

    /// The bytes of the rows gathered for spilled partitions and not written yet.
    fn gathered_bytes(&self) -> usize {
        self.partition_spill
            .as_ref()
            .map_or(0, PartitionSpill::gathered_bytes)
    }

    /// Holds the bytes of the rows gathered for spilled partitions with the table's, or, if the
    /// pool refuses them, writes the rows.
    fn hold_gathered(&mut self, hash_table: &FinalTable) -> Result<()> {
        let wanted = self.held_for(hash_table.memory_size());
        if self.reservation.size() >= wanted
            || self.reservation.try_resize(wanted).is_ok()
        {
            return Ok(());
        }
        if let Some(partition_spill) = &mut self.partition_spill {
            partition_spill.write_all_gathered()?;
        }
        Ok(())
    }

    /// The aggregation of the spilled partitions, once the input is done, if any spilled.
    fn take_replay(&mut self) -> Result<Option<SendableRecordBatchStream>> {
        let Some(partition_spill) = &mut self.partition_spill else {
            return Ok(None);
        };
        if !partition_spill.any_spilled() {
            return Ok(None);
        }
        let files = partition_spill.finish()?;
        let handoff = Arc::clone(self.handoff.get_or_insert_with(Handoff::default));
        Ok(self.replay.take().map(|mut replay| {
            replay.files = files;
            replay.into_stream(Arc::clone(&self.schema), handoff)
        }))
    }

    /// The bytes to hold for a table of `size` and the rows gathered for spilled partitions: no
    /// fewer than the reservation holds while it is the reservation that passes between
    /// aggregations of spilled partitions, so that what one partition frees stays for the next
    /// instead of going back to the pool.
    fn held_for(&self, size: usize) -> usize {
        let size = size + self.gathered_bytes();
        if self.replays_partition || self.replay_stream.is_some() {
            size.max(self.reservation.size())
        } else {
            size
        }
    }

    /// What follows the table's groups: the aggregation of the spilled partitions, if any, which
    /// the table's reservation passes to with its bytes.
    fn after_table(&mut self) -> Option<SendableRecordBatchStream> {
        let stream = self.replay_stream.take()?;
        if let Some(handoff) = &self.handoff {
            *handoff.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(self.reservation.take());
        }
        Some(stream)
    }

    /// At the end, the aggregation of a spilled partition hands its reservation, with its
    /// bytes, to the next one; the aggregation that spilled gives them back to the pool.
    fn finish_handoff(&mut self) {
        if let Some(handoff) = self.handoff.clone() {
            let mut handed = handoff.lock().unwrap_or_else(|e| e.into_inner());
            if self.replays_partition {
                // The next partition takes the bytes on, unless they are already back from
                // the partitions this one spilled.
                if handed.is_none() {
                    *handed = Some(self.reservation.take());
                }
            } else {
                // The last partition is done: the bytes go back to the pool.
                handed.take();
            }
        }
        let _ = self.reservation.try_resize(0);
    }

    /// See comments in [`Self::group_values_soft_limit`] for details.
    fn hit_soft_group_limit(&self, hash_table: &FinalTable) -> bool {
        self.group_values_soft_limit
            .is_some_and(|limit| limit <= hash_table.building_group_count())
    }

    /// Reserve memory for the current aggregate table and, if it can spill, for
    /// its growth over a next batch of `num_rows` rows, so that it spills first.
    fn reserve_for_table(
        &self,
        hash_table: &FinalTable,
        spill_context: Option<&AggregateSpill>,
        num_rows: usize,
    ) -> Result<()> {
        if spill_context.is_none() {
            return self
                .reservation
                .try_resize(self.held_for(hash_table.memory_size()));
        }
        let size = self.held_for(hash_table.memory_size_for_next_batch(num_rows));
        // Count extra space needed for in-memory sorting and spilling. Only
        // count memory for indices, the payload will be materialize incrementally
        // in smaller chunks.
        // Spilling sorted runs sorts the table's indices; spilling partitions sorts nothing.
        let sort_size = match self.partition_spill {
            Some(_) => 0,
            None => hash_table
                .building_group_count()
                .saturating_mul(size_of::<u32>()),
        };
        // Only bytes beyond what the reservation already holds are reserved ahead.
        self.pool_share.try_reserve_ahead(
            &self.reservation,
            size.saturating_add(sort_size),
            size.saturating_sub(
                (hash_table.memory_size() + self.gathered_bytes())
                    .max(self.reservation.size()),
            ),
        )
    }

    /// Read input stream, if no memory, then spill and continue reading - aggregate partial state batches into the hash table.
    ///
    /// Spilling: The table cannot reserve enough memory.
    ///           Move all current states into one fully group-key-sorted spill run.
    async fn consume_input(&mut self, table: TableState) -> Result<TableState> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();

        // While the input is pending, the table may be parked for the pool to spill.
        let mut held = Some(table);
        'input: loop {
            let next =
                futures::future::poll_fn(|cx| self.poll_input(cx, &mut held)).await;
            let Some(mut input) = next.transpose()? else {
                break;
            };
            let (hash_table, spill_context) = held.as_mut().ok_or_else(|| {
                internal_datafusion_err!(
                    "a final aggregation's table was not back from parking"
                )
            })?;
            let _timer = elapsed_compute.timer();
            let batch = loop {
                // Rows of spilled partitions go to their files.
                let batch = match &mut self.partition_spill {
                    Some(partition_spill) if partition_spill.any_spilled() => {
                        let routed = partition_spill.route(&input)?;
                        // The rows gathered for spilled partitions are held with the table's.
                        self.hold_gathered(hash_table)?;
                        match routed {
                            Some(kept) => kept,
                            None => continue 'input,
                        }
                    }
                    _ => input.clone(),
                };
                // Merging a batch of states grows the table by about the bytes the batch
                // holds, far more than its rows suggest where a state holds every distinct
                // value of a group: they are reserved before the merge allocates them, so
                // that a refusal spills the table first, and the batch, routed again, is
                // merged after. A table of one group, with nothing to split, counts them;
                // an empty one merges first and spills what the batch's groups take. A table
                // of rows grows by what its next batch is estimated to add, below.
                let wanted = self.held_for(
                    hash_table
                        .memory_size()
                        .saturating_add(get_record_batch_memory_size(&batch)),
                );
                if let Some(context) = spill_context.as_mut()
                    && !hash_table.of_rows()
                    && hash_table.building_group_count() > 0
                    && self.reservation.size() < wanted
                    && self.reservation.try_resize(wanted).is_err()
                {
                    if hash_table.building_group_count() > 1 {
                        // Equal strings held once may be enough to take the batch.
                        if !hash_table.share_repeated_values(&self.reservation) {
                            self.spill_table(hash_table, context)?;
                        }
                        // Only the rows kept are routed again: those of partitions spilled
                        // before are in their files already.
                        input = batch;
                        continue;
                    }
                    self.reservation.resize(wanted);
                }
                break batch;
            };
            hash_table.aggregate_batch(&batch)?;

            // Soft group limits are usually small and rarely coincide with
            // spilling. Once spilling has occurred, skip this optimization to
            // make the internal logic simpler.
            let spilled = spill_context
                .as_ref()
                .is_some_and(|context| context.has_spills())
                || self
                    .partition_spill
                    .as_ref()
                    .is_some_and(PartitionSpill::any_spilled);
            if self.hit_soft_group_limit(hash_table) && !spilled {
                break;
            }
            if spilled {
                self.handover = None;
            }
            if self.hands_over(hash_table, batch.num_rows())? {
                break;
            }

            // Check memory reservation, and potentially spill.
            let resize_result = self.reserve_for_table(
                hash_table,
                spill_context.as_deref(),
                batch.num_rows(),
            );

            match resize_result {
                Ok(()) => {}

                // The table cannot reserve enough memory.
                // Move all current states into one fully group-key-sorted spill run.
                Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                    // OOM and don't support spilling from configuration
                    let stage = if self.single { "Single" } else { "Final" };
                    let spill_context = spill_context.as_mut().ok_or_else(|| e.context(format!(
                        "{stage} hash aggregate cannot spill because temporary files are not enabled in the DiskManager",
                    )))?;

                    // A table of one group splits no further: spilling would write the
                    // group and read it back to aggregate it again, freeing nothing, as for
                    // a grouped COUNT(DISTINCT) whose one state holds every distinct value.
                    // What it holds is counted instead, so that the pool sees it. A table of
                    // rows with no group yet counts the groups of its batch: the next refusal
                    // makes it a table of states.
                    let groups = hash_table.building_group_count();
                    if groups == 1 || groups == 0 && hash_table.of_rows() {
                        self.reservation
                            .resize(self.held_for(hash_table.memory_size()));
                        continue;
                    }

                    // Sanity check: impossible to OOM when there is no group aggregated.
                    assert_ne_or_internal_err!(
                        groups,
                        0,
                        "Final hash aggregate ran out of memory with no aggregated groups"
                    );

                    // Equal strings held once may leave room for the next batch.
                    if hash_table.share_repeated_values(&self.reservation)
                        && self
                            .reserve_for_table(
                                hash_table,
                                Some(spill_context),
                                batch.num_rows(),
                            )
                            .is_ok()
                    {
                        continue;
                    }

                    self.spill_table(hash_table, spill_context)?;

                    // One sorted run was written; resume reading the original input.
                }
                Err(e) => return Err(e),
            }
        }

        held.ok_or_else(|| {
            internal_datafusion_err!(
                "a final aggregation's table was not back from parking"
            )
        })
    }

    /// The next input batch. The table is taken back first if it was parked; while the input
    /// is pending, it is parked for the pool to spill, if the aggregation has a reclaimer.
    fn poll_input(
        &mut self,
        cx: &mut Context<'_>,
        held: &mut Option<TableState>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        if held.is_none() {
            let Some(reclaimer) = self.reclaimer.clone() else {
                return Poll::Ready(Some(Err(internal_datafusion_err!(
                    "a final aggregation parked its table without a reclaimer"
                ))));
            };
            match reclaimer.resume(cx) {
                Poll::Ready(Ok(table)) => {
                    self.partition_spill = Some(table.partition_spill);
                    self.reservation = table.reservation;
                    // The pool took a table of rows: the rest of the input follows as states.
                    if !table.hash_table.of_rows() {
                        self.take_states_of_input();
                    }
                    *held = Some((table.hash_table, table.spill_context));
                }
                Poll::Ready(Err(e)) => return Poll::Ready(Some(Err(e))),
                Poll::Pending => return Poll::Pending,
            }
        }
        let next = self.input.poll_next_unpin(cx);
        if next.is_pending()
            && let Some(reclaimer) = &self.reclaimer
            && let Some(partition_spill) = self.partition_spill.take()
            && let Some((hash_table, spill_context)) = held.take()
        {
            reclaimer.park(ParkedTable {
                hash_table,
                spill_context,
                partition_spill,
                reservation: self.reservation.take(),
                share: self.pool_share.share_now(),
            });
        }
        next
    }

    /// Moves the table's states to disk: the largest partitions with partition spilling,
    /// otherwise one fully group-key-sorted spill run.
    fn spill_table(
        &mut self,
        hash_table: &mut FinalTable,
        spill_context: &mut AggregateSpill,
    ) -> Result<()> {
        // A table of rows becomes a table of states, which spilled its largest partitions; the
        // rest of the input follows as states.
        let mut converted = false;
        if hash_table.of_rows() {
            let Some(partition_spill) = &mut self.partition_spill else {
                return internal_err!(
                    "Final hash aggregation of rows spills without spilling partitions"
                );
            };
            converted = hash_table.make_states(partition_spill, &self.reservation)?;
            self.take_states_of_input();
        }
        // The arms return the state of a spilled partition whose groups do not split.
        let unsplit = match &mut self.partition_spill {
            // What the table of states kept fits: no more partitions go.
            Some(partition_spill)
                if converted
                    && (hash_table.memory_size() + partition_spill.gathered_bytes()
                        <= self.reservation.size()
                        || self
                            .reservation
                            .try_resize(
                                hash_table.memory_size()
                                    + partition_spill.gathered_bytes(),
                            )
                            .is_ok()) =>
            {
                Ok(None)
            }
            // The largest partitions go to disk and the rest back into the
            // emptied table, until what the table keeps fits its reservation.
            Some(partition_spill) => (|| loop {
                partition_spill.write_all_gathered()?;
                let Some(state) = hash_table.take_state_batch()? else {
                    return Ok(None);
                };
                if !partition_spill.splits(&state)? {
                    return Ok(Some(state));
                }
                let reservation = &self.reservation;
                let Some(kept) = partition_spill.spill_state(&state, |bytes| {
                    reservation.try_grow_ahead(bytes).is_ok()
                })?
                else {
                    return Ok(None);
                };
                // The copy of the kept rows is made.
                self.reservation.backed(usize::MAX);
                drop(state);
                hash_table.aggregate_batch(&kept)?;
                let size = hash_table.memory_size() + partition_spill.gathered_bytes();
                if size <= self.reservation.size()
                    || self.reservation.try_resize(size).is_ok()
                {
                    return Ok(None);
                }
            })(),
            // Sorts and spills one complete in-memory state run
            None => hash_table
                .take_state_batch()
                .and_then(|batch| spill_context.sort_and_spill(batch))
                .map(|()| None),
        };
        // Spilled again, groups that do not split would be read back at the next level as they
        // are: the aggregation stops splitting and spills sorted runs, as it does at the
        // deepest level.
        let result = unsplit.and_then(|unsplit| match unsplit {
            Some(state) => {
                self.partition_spill = None;
                spill_context.sort_and_spill(Some(state))
            }
            None => Ok(()),
        });

        // Spilling empties the aggregate table and releases its
        // accumulated memory. Only shrink the reservation: the
        // emptied table can keep capacity that the refused batch
        // added, and growing could fail at the memory limit.
        let held = self.reservation.size();
        self.reservation
            .shrink(held.saturating_sub(self.held_for(hash_table.memory_size())));

        result
    }

    /// Produce output from spills
    /// 1. Spill in progress in-memory hash table
    /// 2. Switch to clustered final stream
    /// 3. passthrough stream output
    async fn produce_output_from_spills(
        &mut self,
        mut hash_table: FinalTable,
        mut spill_context: Box<AggregateSpill>,
        mut emitter: TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();

        // Input was exhausted after spilling. Spill the last in-memory run
        hash_table
            .take_state_batch()
            .and_then(|batch| spill_context.sort_and_spill(batch))?;

        // Construct the ordered input used to merge all spill files.
        let mut output_stream =
            self.switch_to_clustered_final_stream(hash_table, spill_context)?;

        timer.done();

        // Forwards output from the fully ordered stream that consumes the merged
        // spill runs.
        //
        // Not wrapping in a timer and not record output batches since this is now `merge_stream` responsibility
        // we just pass through
        while let Some(batch) = output_stream.next().await.transpose()? {
            // The final counterpart's output columns are the single aggregation's.
            let batch = if self.single {
                RecordBatch::try_new(Arc::clone(&self.schema), batch.columns().to_vec())?
            } else {
                batch
            };
            emitter.emit(batch).await;
        }

        Ok(())
    }

    /// 1. Constructs a globally ordered input stream by applying a sort-preserving
    ///    merge to all spills.
    /// 2. Constructs a replay stream: a clustered final aggregate stream over the
    ///    fully ordered input constructed from the spills.
    ///
    /// Returns the replay stream
    fn switch_to_clustered_final_stream(
        &mut self,
        hash_table: FinalTable,
        spill_context: Box<AggregateSpill>,
    ) -> Result<SendableRecordBatchStream> {
        // Only a table of states spills sorted runs: a table of rows becomes one first.
        let Some(states) = hash_table.states() else {
            return internal_err!("a table of rows spilled sorted runs");
        };
        let metrics = ClusteredAggregateTableMetrics::from_hash_table(states);
        drop(hash_table);
        // Hand the memory over to the replay: given back to the pool, a sibling
        // could take it before the replay asks for it.
        spill_context.into_replay_stream(
            &self.baseline_metrics,
            metrics,
            self.reservation.take(),
        )
    }

    /// Emit final aggregate value batches:
    /// Input was exhausted without spilling, or the soft group limit was reached.
    async fn produce_output_from_memory(
        &mut self,
        mut hash_table: FinalTable,
        spill_context: Option<Box<AggregateSpill>>,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();

        let mut timer = elapsed_compute.timer();
        hash_table.start_output()?;

        loop {
            let Some(batch) = hash_table.next_output_batch()? else {
                // Only reachable when the table held no groups at all: a
                // non-empty table always reports its last batch together with
                // the `Done` state, which the `try_resize` below already zeroes.
                // With spilled partitions to aggregate next, the reservation keeps its bytes
                // for those aggregations.
                let size = self.held_for(0);
                self.reservation.resize(size);
                return Ok(());
            };

            // The table hands over its groups as they are materialized and
            // reports a size of 0 once it reaches `Done`, so this releases the
            // reservation before the final batch goes downstream.
            let size = self.held_for(hash_table.memory_size());
            match self.reservation.try_resize(size) {
                Ok(()) => {}
                // Emitting grows the table by at most the batch it materializes, which
                // it cannot spill but hands on at once: without temporary files it is
                // counted, not refused.
                Err(DataFusionError::ResourcesExhausted(_))
                    if spill_context.is_none() =>
                {
                    self.reservation.resize(size);
                }
                // The materialized output is bigger than the table was. Write
                // it to disk and stream it back instead of failing the query.
                Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                    let spill_context = spill_context.ok_or_else(|| e.context(
                        "Final hash aggregate cannot spill its output because temporary files are not enabled in the DiskManager",
                    ))?;
                    let remaining =
                        std::iter::from_fn(|| hash_table.next_output_batch().transpose());
                    let mut output = spill_context.spill_output(
                        Arc::clone(&self.schema),
                        std::iter::once(Ok(batch)).chain(remaining),
                    )?;
                    drop(hash_table);
                    let size = self.held_for(0);
                    self.reservation.resize(size);
                    timer.done();

                    while let Some(batch) = output.next().await.transpose()? {
                        emitter
                            .emit(batch.record_output(&self.baseline_metrics))
                            .await;
                    }
                    return Ok(());
                }
                Err(e) => return Err(e),
            }

            timer.done();
            emitter
                .emit(batch.record_output(&self.baseline_metrics))
                .await;
            timer = elapsed_compute.timer();
        }
    }
}

#[cfg(test)]
// Some tests need hashes to spread groups, so under forced collisions their helpers go unused.
#[cfg_attr(
    feature = "force_hash_collisions",
    expect(unused, reason = "tests that require distinct hashes are disabled")
)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::aggregates::GroupClusteringMode;
    use crate::aggregates::clustered_test_util::collect_under_limit;
    use crate::aggregates::{AggregateMode, PhysicalGroupBy, StreamType};
    use crate::common::collect;
    use crate::execution_plan::ExecutionPlan;
    use crate::test::TestMemoryExec;
    use crate::test::exec::BarrierExec;

    use arrow::array::{
        ArrayRef, AsArray, Int16Array, Int32Array, Int64Array, StringViewArray,
    };
    use arrow::datatypes::{DataType, Field, Int32Type, Schema};
    use datafusion_common::Result;
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryLimit, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::approx_distinct::approx_distinct_udaf;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::{min_max::min_udaf, sum::sum_udaf};
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use futures::channel::mpsc;
    use futures::{FutureExt, StreamExt};
    use std::collections::BTreeMap;

    /// Under a memory limit that forces early emits before the probe threshold,
    /// both partial streams must skip unique keys but keep aggregating keys
    /// that the table still reduces.
    #[tokio::test]
    async fn test_partial_aggregation_skip_probe_after_early_emits() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int64, false),
        ]));
        let batch_rows = 256;
        let num_batches = 40;
        let probe_batches = 16;
        let group_by = PhysicalGroupBy::new_single(vec![(
            col("group_col", &schema)?,
            "group_col".to_string(),
        )]);
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("count_value")
                .build()?,
        )];

        // Each batch has new keys, each repeated `key_repeats` times.
        let ones: ArrayRef = Arc::new(Int64Array::from(vec![1; batch_rows]));
        let skipped_unique = (num_batches - probe_batches) * batch_rows;
        for (key_repeats, expected_skipped) in [(1, skipped_unique), (2, 0)] {
            let batches = (0..num_batches)
                .map(|i| {
                    let start = (i * batch_rows / key_repeats) as i32;
                    RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![
                            Arc::new(Int32Array::from_iter_values(
                                (0..batch_rows).map(|r| start + (r / key_repeats) as i32),
                            )),
                            Arc::clone(&ones),
                        ],
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;

            for enable_migration_aggregate in [true, false] {
                let session_config = SessionConfig::new()
                    .with_batch_size(batch_rows)
                    .set_usize(
                        "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
                        probe_batches * batch_rows,
                    )
                    .set_bool(
                        "datafusion.execution.enable_migration_aggregate",
                        enable_migration_aggregate,
                    );
                let runtime = RuntimeEnvBuilder::default()
                    .with_memory_limit(64 * 1024, 1.0)
                    .build_arc()?;
                let task_ctx = Arc::new(
                    TaskContext::default()
                        .with_runtime(runtime)
                        .with_session_config(session_config),
                );
                let input = TestMemoryExec::try_new_exec(
                    std::slice::from_ref(&batches),
                    Arc::clone(&schema),
                    None,
                )?;
                let aggregate_exec = AggregateExec::try_new(
                    AggregateMode::Partial,
                    group_by.clone(),
                    aggr_expr.clone(),
                    vec![None],
                    input,
                    Arc::clone(&schema),
                )?;

                let stream = aggregate_exec.execute_typed(0, &task_ctx)?;
                assert_eq!(
                    matches!(stream, StreamType::GroupedHash(_)),
                    !enable_migration_aggregate
                );
                let output = collect(stream.into()).await?;
                // Every input row is counted once, whether skipped or aggregated.
                let counted: i64 = output
                    .iter()
                    .filter_map(|b| {
                        arrow::compute::sum(
                            b.column(1).as_primitive::<arrow::datatypes::Int64Type>(),
                        )
                    })
                    .sum();
                assert_eq!(counted, (num_batches * batch_rows) as i64);

                let metrics = aggregate_exec.metrics().unwrap();
                let metric = |name| metrics.sum_by_name(name).map_or(0, |m| m.as_usize());
                if enable_migration_aggregate {
                    assert!(metric("early_emit_count") > 0, "expected an early emit");
                }
                assert_eq!(
                    metric("skipped_aggregation_rows"),
                    expected_skipped,
                    "key_repeats={key_repeats} enable_migration_aggregate={enable_migration_aggregate}"
                );
            }
        }
        Ok(())
    }

    /// Rows of each group close together: once a larger table reduces them no
    /// better, the table emits each time it outgrows the cache, or stops at a
    /// few rows per group. Rows of a group spread out: a larger table reduces
    /// them better and grows.
    #[test]
    fn cache_flush_emits_only_for_close_groups() {
        let batch = 8192;
        for (rows_per_group, skips) in [(8, false), (4, true)] {
            let mut close = CacheFlush::default();
            let mut emitted = 0;
            let mut groups = 0;
            for _ in 0..800 {
                groups += batch / rows_per_group;
                if close.emits_after(batch, groups) {
                    emitted += 1;
                    close.emptied();
                    groups = 0;
                }
            }
            assert!(matches!(close.state, CacheFlushState::Emitting { .. }));
            assert_eq!(close.skips(), skips);
            assert!(emitted > 10, "{emitted}");
        }

        let mut spread = CacheFlush::default();
        let distinct = 200_000.0;
        let mut rows = 0;
        for _ in 0..100 {
            rows += batch;
            let groups = distinct * (1.0 - (-(rows as f64) / distinct).exp());
            assert!(!spread.emits_after(batch, groups as usize));
        }
        assert!(matches!(spread.state, CacheFlushState::Growable));
    }

    /// Partially aggregates clustered input of `groups` groups of
    /// `rows_per_group` rows each, and returns each group's count of rows and
    /// the rows output.
    async fn partial_counts_of_clustered_groups(
        groups: i64,
        rows_per_group: i64,
    ) -> Result<(std::collections::HashMap<i64, i64>, usize, usize)> {
        partial_counts(groups * rows_per_group, |row| row / rows_per_group).await
    }

    /// Partially aggregates `rows` rows whose keys are `key` of their row
    /// number, and returns each group's count of rows, the rows output and the
    /// rows passed on unaggregated.
    async fn partial_counts(
        rows: i64,
        key: impl Fn(i64) -> i64,
    ) -> Result<(std::collections::HashMap<i64, i64>, usize, usize)> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int64, false),
            Field::new("value_col", DataType::Int64, false),
        ]));
        let batches = (0..rows)
            .collect::<Vec<_>>()
            .chunks(8192)
            .map(|rows| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(
                            rows.iter().map(|&r| key(r)),
                        )),
                        Arc::new(Int64Array::from_iter_values(rows.iter().copied())),
                    ],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let exec = TestMemoryExec::try_new(&[batches], Arc::clone(&schema), None)?;
        let exec = Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));
        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(
                col("group_col", &schema)?,
                "group_col".to_string(),
            )]),
            vec![Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("count_value")
                    .build()?,
            )],
            vec![None],
            exec,
            Arc::clone(&schema),
        )?;
        let task_ctx = Arc::new(TaskContext::default());
        let stream = PartialHashAggregateStream::new(&aggregate_exec, &task_ctx, 0)?;
        assert!(matches!(
            stream.cache_flush.state,
            CacheFlushState::Measuring
        ));
        let results = collect(stream.into_stream()).await?;
        let mut counts = std::collections::HashMap::new();
        for batch in &results {
            let keys = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let values = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for (key, count) in keys.values().iter().zip(values.values()) {
                *counts.entry(*key).or_insert(0) += count;
            }
        }
        let output_rows = results.iter().map(RecordBatch::num_rows).sum();
        let skipped_rows = aggregate_exec
            .metrics()
            .and_then(|metrics| metrics.sum_by_name("skipped_aggregation_rows"))
            .map_or(0, |rows| rows.as_usize());
        Ok((counts, output_rows, skipped_rows))
    }

    /// Keys that keep starting groups after ten times the probe's rows, past
    /// the cache, pass on unaggregated from then on; keys over a domain a few
    /// times the cache's, whose first rows start groups as often but whose later
    /// rows repeat them, aggregate. Every row is counted either way.
    #[tokio::test]
    async fn test_partial_hash_stream_skips_groups_that_keep_starting_past_the_cache()
    -> Result<()> {
        // Hashed keys over four times the cache's groups.
        let domain = 4 * CACHED_GROUPS as i64;
        let hashed = move |row: i64| {
            let mut x = (row as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((x ^ (x >> 31)) % domain as u64) as i64
        };
        // The first 200 000 rows over a domain of 40 000 keys, then every other
        // row a key of its own: the table outgrows the cache and grows on, as
        // the first rows repeat their keys, and after a million rows 44% of them
        // have started groups.
        let late = move |row: i64| match row {
            0..200_000 => hashed(row) % 40_000,
            _ if row % 2 == 0 => row % 64,
            _ => 1_000_000 + row,
        };
        for (rows, key, skips) in [
            (2_000_000, Box::new(late) as Box<dyn Fn(i64) -> i64>, true),
            // 70% of the probe's rows start groups, 13% of a million.
            (1_500_000, Box::new(hashed), false),
        ] {
            let mut expected = std::collections::HashMap::new();
            for row in 0..rows {
                *expected.entry(key(row)).or_insert(0) += 1;
            }
            let (counts, output_rows, skipped_rows) = partial_counts(rows, key).await?;
            assert_eq!(counts, expected, "{skips}");
            assert_eq!(skipped_rows > 0, skips);
            if !skips {
                assert_eq!(output_rows, expected.len());
            }
        }
        Ok(())
    }

    /// A partial aggregation that emits its groups out of the cache still
    /// outputs every row's count, for the final aggregation to merge.
    #[tokio::test]
    async fn test_partial_hash_stream_emits_clustered_groups_from_cache() -> Result<()> {
        let groups = 4 * CACHED_GROUPS as i64;
        let (counts, output_rows, skipped_rows) =
            partial_counts_of_clustered_groups(groups, 8).await?;
        assert_eq!(counts.len(), groups as usize);
        assert!(counts.values().all(|&count| count == 8));
        assert!(output_rows < 2 * groups as usize, "{output_rows}");
        assert_eq!(skipped_rows, 0);
        Ok(())
    }

    /// A partial aggregation of clustered input with a few rows per group stops
    /// aggregating in its table, and merges the rows of each group that come
    /// together in a batch instead.
    #[tokio::test]
    async fn test_partial_hash_stream_skips_clustered_groups_of_few_rows() -> Result<()> {
        let groups = 16 * CACHED_GROUPS as i64;
        let (counts, output_rows, skipped_rows) =
            partial_counts_of_clustered_groups(groups, 4).await?;
        assert_eq!(counts.len(), groups as usize);
        assert!(counts.values().all(|&count| count == 4));
        assert!(output_rows < 2 * groups as usize, "{output_rows}");
        assert!(skipped_rows > 3 * groups as usize, "{skipped_rows}");
        Ok(())
    }

    /// A partial aggregation that skips aggregating outputs the states of every
    /// aggregate for an empty batch too, including those whose states come
    /// from one accumulator per group.
    #[tokio::test]
    async fn test_partial_hash_stream_skips_empty_batches() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int64, false),
            Field::new("value_col", DataType::Int16, false),
        ]));
        let batch = |rows: std::ops::Range<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.clone().map(|r| r / 4))),
                    Arc::new(Int16Array::from_iter_values(rows.map(|r| r as i16))),
                ],
            )
        };
        let input = vec![batch(0..64)?, batch(64..64)?, batch(64..128)?];
        let exec = TestMemoryExec::try_new(&[input], Arc::clone(&schema), None)?;
        let exec = Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));
        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(
                col("group_col", &schema)?,
                "group_col".to_string(),
            )]),
            vec![Arc::new(
                AggregateExprBuilder::new(
                    approx_distinct_udaf(),
                    vec![col("value_col", &schema)?],
                )
                .schema(Arc::clone(&schema))
                .alias("distinct_values")
                .build()?,
            )],
            vec![None],
            exec,
            Arc::clone(&schema),
        )?;
        let session_config = SessionConfig::new()
            .set_usize(
                "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
                0,
            )
            .set(
                "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
                &datafusion_common::ScalarValue::Float64(Some(0.0)),
            );
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));
        let stream = PartialHashAggregateStream::new(&aggregate_exec, &task_ctx, 0)?;
        let results = collect(stream.into_stream()).await?;
        let output_rows = results.iter().map(RecordBatch::num_rows).sum::<usize>();
        assert!((32..128).contains(&output_rows), "{output_rows}");
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_hash_stream_double_emission_race_condition_bug() -> Result<()> {
        // Fix for https://github.com/apache/datafusion/issues/18701
        // This test specifically proves that we have fixed double emission race condition
        // where emit_early_if_necessary() and switch_to_skip_aggregation()
        // both emit in the same loop iteration, causing data loss

        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int64, false),
        ]));

        // Create data that will trigger BOTH conditions in the same iteration:
        // 1. More groups than batch_size (triggers early emission when memory pressure hits)
        // 2. High cardinality ratio (triggers skip aggregation)
        let batch_size = 1024; // We'll set this in session config
        let num_groups = batch_size + 100; // Slightly more than batch_size (1124 groups)

        // Create exactly 1 row per group = 100% cardinality ratio
        let group_ids: Vec<i32> = (0..num_groups as i32).collect();
        let values: Vec<i64> = vec![1; num_groups];

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids)),
                Arc::new(Int64Array::from(values)),
            ],
        )?;
        let input_partitions = vec![vec![batch]];

        // Create constrained memory to trigger early emission but not completely fail
        let runtime = RuntimeEnvBuilder::default()
            .with_memory_limit(5 * 1024, 1.0) // fits the initial table but will trigger pressure
            .build_arc()?;

        let mut task_ctx = TaskContext::default().with_runtime(runtime);

        // Configure to trigger BOTH conditions:
        // 1. Low probe threshold (triggers skip probe after few rows)
        // 2. Low ratio threshold (triggers skip aggregation immediately)
        // 3. Set batch_size to 1024 so our 1124 groups will trigger early emission
        // This creates the race condition where both emit paths are triggered
        let mut session_config = task_ctx.session_config().clone();
        session_config = session_config.set(
            "datafusion.execution.batch_size",
            &datafusion_common::ScalarValue::UInt64(Some(1024)),
        );
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
            &datafusion_common::ScalarValue::UInt64(Some(50)),
        );
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
            &datafusion_common::ScalarValue::Float64(Some(0.8)),
        );
        task_ctx = task_ctx.with_session_config(session_config);
        let task_ctx = Arc::new(task_ctx);

        // Create aggregate: COUNT(*) GROUP BY group_col
        let group_expr = vec![(col("group_col", &schema)?, "group_col".to_string())];
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("count_value")
                .build()?,
        )];

        let exec = TestMemoryExec::try_new(&input_partitions, Arc::clone(&schema), None)?;
        let exec = Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));

        // Use Partial mode where the race condition occurs
        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_expr),
            aggr_expr,
            vec![None],
            exec,
            Arc::clone(&schema),
        )?;

        // Execute and collect results
        let mut stream =
            PartialHashAggregateStream::new(&aggregate_exec, &Arc::clone(&task_ctx), 0)?
                .into_stream();
        let mut results = Vec::new();

        while let Some(result) = stream.next().await {
            let batch = result?;
            results.push(batch);
        }

        // Count total groups emitted
        let mut total_output_groups = 0;
        for batch in &results {
            total_output_groups += batch.num_rows();
        }

        assert_eq!(
            total_output_groups, num_groups,
            "Unexpected number of groups",
        );
        assert_eq!(
            aggregate_exec
                .metrics()
                .unwrap()
                .sum_by_name("early_emit_count")
                .unwrap()
                .as_usize(),
            0
        );

        // Disable skip aggregation so the same input is emitted on memory pressure.
        let runtime = RuntimeEnvBuilder::default()
            .with_memory_limit(5 * 1024, 1.0)
            .build_arc()?;
        let session_config = task_ctx.session_config().clone().set(
            "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
            &datafusion_common::ScalarValue::Float64(Some(2.0)),
        );
        let no_skip_task_ctx = Arc::new(
            TaskContext::default()
                .with_runtime(runtime)
                .with_session_config(session_config),
        );
        let mut stream =
            PartialHashAggregateStream::new(&aggregate_exec, &no_skip_task_ctx, 0)?
                .into_stream();
        while let Some(result) = stream.next().await {
            result?;
        }

        assert_eq!(
            aggregate_exec
                .metrics()
                .unwrap()
                .sum_by_name("early_emit_count")
                .unwrap()
                .as_usize(),
            1
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_partial_hash_stream_keeps_aggregating() -> Result<()> {
        // Rows that each start a group, which a probe of 100 rows at a ratio of 0.8 stops
        // aggregating, unless the aggregation keeps aggregating, as it does once rebuilt over
        // its input again.
        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int32, false),
        ]));
        let batches = (0..4)
            .map(|batch| {
                let groups = (batch * 250..(batch + 1) * 250).collect::<Vec<i32>>();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int32Array::from(groups)),
                        Arc::new(Int32Array::from(vec![1; 250])),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let session_config = SessionConfig::new()
            .set(
                "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
                &datafusion_common::ScalarValue::UInt64(Some(100)),
            )
            .set(
                "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
                &datafusion_common::ScalarValue::Float64(Some(0.8)),
            );
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));
        let exec = TestMemoryExec::try_new(&[batches], Arc::clone(&schema), None)?;
        let exec: Arc<dyn ExecutionPlan> =
            Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));

        for keeps_aggregating in [false, true] {
            let group_expr = vec![(col("group_col", &schema)?, "group_col".to_string())];
            let aggr_expr = vec![Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("count_value")
                    .build()?,
            )];
            let aggregate: Arc<dyn ExecutionPlan> = Arc::new(
                AggregateExec::try_new(
                    AggregateMode::Partial,
                    PhysicalGroupBy::new_single(group_expr),
                    aggr_expr,
                    vec![None],
                    Arc::clone(&exec),
                    Arc::clone(&schema),
                )?
                .with_keeps_aggregating(keeps_aggregating),
            );
            let aggregate = aggregate.replace_children(
                vec![Arc::clone(&exec)],
                crate::ReplaceChildrenOptions::new(
                    crate::ChildrenPropertiesMode::Recompute,
                ),
            )?;
            let aggregate = aggregate
                .downcast_ref::<AggregateExec>()
                .expect("an aggregation");
            assert_eq!(aggregate.keeps_aggregating(), keeps_aggregating);
            let mut stream =
                PartialHashAggregateStream::new(aggregate, &task_ctx, 0)?.into_stream();
            let mut rows = 0;
            while let Some(batch) = stream.next().await {
                rows += batch?.num_rows();
            }
            assert_eq!(rows, 1000);
            let skipped = aggregate
                .metrics()
                .unwrap()
                .sum_by_name("skipped_aggregation_rows")
                .map_or(0, |rows| rows.as_usize());
            if keeps_aggregating {
                assert_eq!(skipped, 0);
            } else {
                assert!(skipped > 0, "{skipped}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_hash_stream_skip_aggregation_probe_not_locked_until_skip()
    -> Result<()> {
        // Test that the probe is not locked until we actually decide to skip.
        // This allows us to continue evaluating the skip condition across multiple batches.
        //
        // Scenario:
        // - Batch 1: Hits rows threshold but NOT ratio threshold (low cardinality) -> don't skip
        // - Batch 2: Now hits ratio threshold (high cardinality) -> skip
        //
        // Without the fix, the probe would be locked after batch 1, preventing the skip
        // decision from being made on batch 2.

        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int32, false),
        ]));

        // Configure thresholds:
        // - probe_rows_threshold: 100 rows
        // - probe_ratio_threshold: 0.8 (80%)
        let probe_rows_threshold = 100;
        let probe_ratio_threshold = 0.8;

        // Batch 1: 100 rows with only 10 unique groups
        // Ratio: 10/100 = 0.1 (10%) < 0.8 -> should NOT skip
        // This will hit the rows threshold but not the ratio threshold
        let batch1_rows = 100;
        let batch1_groups = 10;
        let mut group_ids_batch1 = Vec::new();
        for i in 0..batch1_rows {
            group_ids_batch1.push((i % batch1_groups) as i32);
        }
        let values_batch1: Vec<i32> = vec![1; batch1_rows];

        let batch1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch1)),
                Arc::new(Int32Array::from(values_batch1)),
            ],
        )?;

        // Batch 2: 360 rows with 360 unique NEW groups (starting from group 10)
        // After batch 2, total: 460 rows, 370 groups
        // Ratio: 370/460 is about 0.804 (80.4%) > 0.8 -> SHOULD decide to skip
        let batch2_rows = 360;
        let batch2_groups = 360;
        let group_ids_batch2: Vec<i32> = (batch1_groups..(batch1_groups + batch2_groups))
            .map(|x| x as i32)
            .collect();
        let values_batch2: Vec<i32> = vec![1; batch2_rows];

        let batch2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch2)),
                Arc::new(Int32Array::from(values_batch2)),
            ],
        )?;

        // Batch 3: This batch should be skipped since we decided to skip after batch 2
        // 100 rows with 100 unique groups (continuing from where batch 2 left off)
        let batch3_rows = 100;
        let batch3_groups = 100;
        let batch3_start_group = batch1_groups + batch2_groups;
        let group_ids_batch3: Vec<i32> = (batch3_start_group
            ..(batch3_start_group + batch3_groups))
            .map(|x| x as i32)
            .collect();
        let values_batch3: Vec<i32> = vec![1; batch3_rows];

        let batch3 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch3)),
                Arc::new(Int32Array::from(values_batch3)),
            ],
        )?;

        let input_partitions = vec![vec![batch1, batch2, batch3]];

        let runtime = RuntimeEnvBuilder::default().build_arc()?;
        let mut task_ctx = TaskContext::default().with_runtime(runtime);

        // Configure skip aggregation settings
        let mut session_config = task_ctx.session_config().clone();
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
            &datafusion_common::ScalarValue::UInt64(Some(probe_rows_threshold)),
        );
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
            &datafusion_common::ScalarValue::Float64(Some(probe_ratio_threshold)),
        );
        task_ctx = task_ctx.with_session_config(session_config);
        let task_ctx = Arc::new(task_ctx);

        // Create aggregate: COUNT(*) GROUP BY group_col
        let group_expr = vec![(col("group_col", &schema)?, "group_col".to_string())];
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("count_value")
                .build()?,
        )];

        let exec = TestMemoryExec::try_new(&input_partitions, Arc::clone(&schema), None)?;
        let exec = Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));

        // Use Partial mode
        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_expr),
            aggr_expr,
            vec![None],
            exec,
            Arc::clone(&schema),
        )?;

        // Execute and collect results
        let mut stream =
            PartialHashAggregateStream::new(&aggregate_exec, &Arc::clone(&task_ctx), 0)?
                .into_stream();
        let mut results = Vec::new();

        while let Some(result) = stream.next().await {
            let batch = result?;
            results.push(batch);
        }

        // Check that skip aggregation actually happened.
        // The key metric is skipped_aggregation_rows.
        let metrics = aggregate_exec.metrics().unwrap();
        let skipped_rows = metrics
            .sum_by_name("skipped_aggregation_rows")
            .map(|m| m.as_usize())
            .unwrap_or(0);

        // We expect batch 3's rows to be skipped (100 rows)
        assert_eq!(
            skipped_rows, batch3_rows,
            "Expected batch 3's rows ({batch3_rows}) to be skipped",
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_final_hash_stream_replay_leaves_memory_for_merge() -> Result<()> {
        for (limit, num_batches, fan_in) in
            [(48 * 1024, 3, 0), (48 * 1024, 16, 2), (64 * 1024, 28, 0)]
        {
            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
            ]));
            let groups =
                PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
            let aggregates = vec![Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("count")
                    .build()?,
            )];
            let partial_schema = AggregateExec::try_new(
                AggregateMode::Partial,
                groups.clone(),
                aggregates.clone(),
                vec![None],
                TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
                Arc::clone(&schema),
            )?
            .schema();
            let batches = (0..num_batches)
                .map(|batch| {
                    RecordBatch::try_new(
                        Arc::clone(&partial_schema),
                        vec![
                            Arc::new(Int64Array::from_iter_values(
                                (batch * 128..(batch + 1) * 128).map(|key| key * 100_000),
                            )),
                            Arc::new(Int64Array::from(vec![1; 128])),
                        ],
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let aggregate = AggregateExec::try_new(
                AggregateMode::Final,
                groups.as_final(),
                aggregates,
                vec![None],
                TestMemoryExec::try_new_exec(&[batches], partial_schema, None)?,
                schema,
            )?;
            let pool = Arc::new(GreedyMemoryPool::new(limit));
            let context = Arc::new(
                TaskContext::default()
                    .with_session_config(SessionConfig::new().with_batch_size(128))
                    .with_runtime(
                        RuntimeEnvBuilder::new()
                            .with_max_spill_merge_fan_in(fan_in)
                            .with_memory_pool(Arc::clone(&pool) as _)
                            .build_arc()?,
                    ),
            );
            let stream =
                FinalHashAggregateStream::new(&aggregate, &context, 0)?.into_stream();
            let output = collect(stream).await?;
            assert!(aggregate.metrics().unwrap().spill_count().unwrap() > 0);
            let mut counts = BTreeMap::new();
            for batch in output {
                let keys = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let values = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                for (key, value) in keys.values().iter().zip(values.values()) {
                    assert!(counts.insert(*key, *value).is_none());
                }
            }
            assert_eq!(counts.len() as i64, num_batches * 128);
            assert!(
                (0..num_batches * 128)
                    .all(|key| counts.get(&(key * 100_000)) == Some(&1))
            );
        }
        Ok(())
    }

    /// Builds a partial hash aggregate stream over a single input batch of
    /// `num_groups` distinct groups, running under `memory_limit` bytes.
    ///
    /// The input does not signal end-of-stream until `wait_finish` is called
    /// on the returned [`BarrierExec`], so any output produced before that can
    /// only come from the memory pressure emission path (normal output waits
    /// for all input). Skip partial aggregation is disabled for the same reason.
    fn partial_stream_under_memory_limit(
        memory_limit: usize,
        batch_size: usize,
        num_groups: usize,
    ) -> Result<(
        SendableRecordBatchStream,
        Arc<BarrierExec>,
        Arc<datafusion_execution::runtime_env::RuntimeEnv>,
    )> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int64, false),
        ]));

        // Spread wider than a dense index spans, so the groups are hashed.
        let group_ids: Vec<i32> = (0..num_groups as i32).map(|g| g * 4099).collect();
        let values: Vec<i64> = vec![1; num_groups];

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids)),
                Arc::new(Int64Array::from(values)),
            ],
        )?;
        let input_partitions = vec![vec![batch]];

        let runtime = RuntimeEnvBuilder::default()
            .with_memory_limit(memory_limit, 1.0)
            .build_arc()?;

        let mut task_ctx = TaskContext::default().with_runtime(Arc::clone(&runtime));
        let session_config = task_ctx
            .session_config()
            .clone()
            .set(
                "datafusion.execution.batch_size",
                &datafusion_common::ScalarValue::UInt64(Some(batch_size as u64)),
            )
            .set(
                "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
                &datafusion_common::ScalarValue::Float64(Some(1.0)),
            );
        task_ctx = task_ctx.with_session_config(session_config);
        let task_ctx = Arc::new(task_ctx);

        // Create aggregate: COUNT(*) GROUP BY group_col
        let group_expr = vec![(col("group_col", &schema)?, "group_col".to_string())];
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("count_value")
                .build()?,
        )];

        let input = Arc::new(
            BarrierExec::new(input_partitions, Arc::clone(&schema))
                .without_start_barrier()
                .with_finish_barrier()
                .with_log(false),
        );

        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_expr),
            aggr_expr,
            vec![None],
            Arc::clone(&input) as Arc<dyn ExecutionPlan>,
            Arc::clone(&schema),
        )?;

        let stream =
            PartialHashAggregateStream::new(&aggregate_exec, &task_ctx, 0)?.into_stream();

        Ok((stream, input, runtime))
    }

    #[tokio::test]
    async fn test_partial_hash_stream_accounts_held_batch_on_memory_pressure_while_slicing()
    -> Result<()> {
        let batch_size = 1024;
        let num_groups = 4 * batch_size;
        let memory_limit = 100 * 1024;
        let (mut stream, input, runtime) =
            partial_stream_under_memory_limit(memory_limit, batch_size, num_groups)?;

        let first = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("early emit should occur")
            .expect("stream ended early")?;
        assert_eq!(first.num_rows(), batch_size);

        let held_size = first.get_array_memory_size();
        assert!(runtime.memory_pool.reserved() >= held_size);

        let second = stream.next().await.expect("stream ended early")?;
        assert_eq!(second.num_rows(), batch_size);
        assert_eq!(
            first
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .inner()
                .data_ptr(),
            second
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .inner()
                .data_ptr(),
            "batches should slice one materialized state batch"
        );

        input.wait_finish().await;
        let mut total_rows = first.num_rows() + second.num_rows();
        while let Some(batch) = stream.next().await {
            total_rows += batch?.num_rows();
        }
        assert_eq!(total_rows, num_groups);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_hash_stream_emits_whole_batch_when_held_batch_does_not_fit()
    -> Result<()> {
        let batch_size = 1024;
        let num_groups = 4 * batch_size;
        let memory_limit = 32 * 1024;
        let (mut stream, input, runtime) =
            partial_stream_under_memory_limit(memory_limit, batch_size, num_groups)?;

        let first = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("early emit should occur")
            .expect("stream ended early")?;
        assert_eq!(first.num_rows(), num_groups);
        assert!(first.get_array_memory_size() > memory_limit);
        assert!(runtime.memory_pool.reserved() < first.get_array_memory_size());

        input.wait_finish().await;
        let mut total_rows = first.num_rows();
        while let Some(batch) = stream.next().await {
            total_rows += batch?.num_rows();
        }
        assert_eq!(total_rows, num_groups);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_hash_stream_releases_held_batch_after_last_slice() -> Result<()>
    {
        let batch_size = 1024;
        let num_slices = 4;
        let num_groups = num_slices * batch_size;
        let memory_limit = 100 * 1024;
        let (mut stream, input, runtime) =
            partial_stream_under_memory_limit(memory_limit, batch_size, num_groups)?;

        let mut held_size = 0;
        for slice_idx in 0..num_slices {
            let slice = if slice_idx == 0 {
                tokio::time::timeout(Duration::from_secs(5), stream.next())
                    .await
                    .expect("early emit should occur")
                    .expect("stream ended early")?
            } else {
                stream.next().await.expect("stream ended early")?
            };
            assert_eq!(slice.num_rows(), batch_size);
            held_size = slice.get_array_memory_size();
            if slice_idx + 1 < num_slices {
                assert!(runtime.memory_pool.reserved() >= held_size);
            } else {
                assert!(runtime.memory_pool.reserved() < held_size);
            }
        }
        assert!(held_size > 0);

        input.wait_finish().await;
        let mut total_rows = num_groups;
        while let Some(batch) = stream.next().await {
            total_rows += batch?.num_rows();
        }
        assert_eq!(total_rows, num_groups);
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum Finish {
        Collect,
        DropDuringReplay,
        InputError,
    }

    #[tokio::test]
    async fn final_hash_spill_replay_with_other_partitions_holding_state() -> Result<()> {
        // A spill counts the files of the partitions it spills. Colliding hashes put every group
        // in one partition, whose file takes the rest of the input: it spills once.
        let spill_counts: &[usize] = if cfg!(feature = "force_hash_collisions") {
            &[1]
        } else {
            &[1, 2, 3]
        };
        for &spills in spill_counts {
            run_shared_pool_case(spills, Some(1024 * 1024), Finish::Collect).await?;
        }
        // Collision-mode scratch can exceed a fixed reference budget. Use an
        // unbounded pool so this case always exercises output without spilling.
        run_shared_pool_case(0, None, Finish::Collect).await
    }

    #[tokio::test]
    async fn final_hash_spill_replay_releases_memory_on_drop() -> Result<()> {
        run_shared_pool_case(1, Some(1024 * 1024), Finish::DropDuringReplay).await
    }

    #[tokio::test]
    async fn final_hash_spill_releases_memory_on_input_error() -> Result<()> {
        run_shared_pool_case(1, Some(1024 * 1024), Finish::InputError).await
    }

    /// Partition 0 spills `spills` times and replays while partitions 1..3
    /// keep their aggregate state in the same greedy pool. With `spills` at 0,
    /// partition 0 reads a fixed input that fits in memory.
    ///
    /// Input sizes follow the observed reservations, so the cases do not
    /// depend on the memory accounting of a platform or feature set.
    ///
    /// These cases cover the spill and replay lifecycle in a shared pool:
    /// results, spill metrics, and memory release. Case G in
    /// `aggregate_memory_spill.slt` covers the merge fan-in regression for
    /// issue #25423.
    async fn run_shared_pool_case(
        spills: usize,
        limit: Option<usize>,
        finish: Finish,
    ) -> Result<()> {
        const PARTITIONS: usize = 4;
        /// Partitions 1..3 hold at least this much state.
        const HELD_BYTES: usize = 512 * 1024;
        /// A case that never reaches its target fails instead of looping.
        const MAX_BATCHES: i64 = 1000;

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("s", DataType::Utf8View, false),
        ]));
        let groups = PhysicalGroupBy::new_single(vec![
            (col("a", &schema)?, "a".into()),
            (col("b", &schema)?, "b".into()),
        ]);
        let expressions = vec![
            Arc::new(
                AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("sum")
                    .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(min_udaf(), vec![col("s", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("min")
                    .build()?,
            ),
        ];
        let empty = TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?;
        let partial = AggregateExec::try_new(
            AggregateMode::Partial,
            groups.clone(),
            expressions.clone(),
            vec![None; 2],
            empty,
            Arc::clone(&schema),
        )?;
        let partial_schema = partial.schema();
        let input = TestMemoryExec::try_new_exec(
            &vec![vec![]; PARTITIONS],
            Arc::clone(&partial_schema),
            None,
        )?;
        let aggregate = AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            groups.as_final(),
            expressions,
            vec![None; 2],
            input,
            schema,
        )?;
        assert_eq!(
            aggregate.group_clustering_mode(),
            &GroupClusteringMode::None
        );

        let pool: Arc<dyn MemoryPool> = match limit {
            Some(limit) => Arc::new(GreedyMemoryPool::new(limit)),
            None => Arc::new(UnboundedMemoryPool::default()),
        };
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_batch_size(128))
                .with_runtime(
                    RuntimeEnvBuilder::new()
                        .with_memory_pool(Arc::clone(&pool))
                        .build_arc()?,
                ),
        );
        let make_stream = |partition| -> Result<_> {
            let (sender, receiver) = mpsc::unbounded();
            let input = Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&partial_schema),
                receiver,
            ));
            let stream = FinalHashAggregateStream::new_with_input(
                &aggregate, &context, partition, input,
            )?
            .into_stream();
            Ok((sender, stream))
        };

        // Construct the holders first. Their reservation is the baseline that
        // must survive partition 0's spill/replay lifecycle.
        let mut streams = vec![];
        let mut senders = vec![];
        for partition in 1..PARTITIONS {
            let (sender, stream) = make_stream(partition)?;
            senders.push(sender);
            streams.push(stream);
        }
        let mut expected = BTreeMap::new();
        let mut make_batch = |partition: i64, start: i64| {
            for value in start..start + 128 {
                let entry = expected
                    .entry((
                        partition,
                        if partition == 0 && value % 128 == 0 {
                            0
                        } else {
                            value
                        },
                    ))
                    .or_insert_with(|| (0, (value % 2).to_string()));
                entry.0 += value * 2;
            }
            RecordBatch::try_new(
                Arc::clone(&partial_schema),
                vec![
                    Arc::new(Int64Array::from(vec![partition; 128])),
                    Arc::new(Int64Array::from_iter_values((start..start + 128).map(
                        |value| {
                            if partition == 0 && value % 128 == 0 {
                                0
                            } else {
                                value
                            }
                        },
                    ))),
                    Arc::new(Int64Array::from_iter_values(
                        (start..start + 128).map(|v| v * 2),
                    )),
                    Arc::new(StringViewArray::from_iter_values(
                        (start..start + 128).map(|v| if v % 2 == 0 { "0" } else { "1" }),
                    )),
                ],
            )
            .unwrap()
        };
        // Channel inputs return Pending after each supplied batch, so the
        // interleaving below does not depend on task scheduling.
        let mut held_batches = 0;
        while pool.reserved() < HELD_BYTES {
            assert!(held_batches < MAX_BATCHES, "held state stays small");
            for (partition, (sender, stream)) in
                senders.iter().zip(streams.iter_mut()).enumerate()
            {
                let partition = partition + 1;
                sender
                    .unbounded_send(Ok(make_batch(partition as i64, held_batches * 128)))
                    .unwrap();
                assert!(stream.next().now_or_never().is_none());
            }
            held_batches += 1;
        }
        let held = pool.reserved();
        let spill_count = || aggregate.metrics().unwrap().spill_count().unwrap();
        assert_eq!(spill_count(), 0);

        // Do not include partition 0's empty table in `held`: it is correctly
        // released when that stream spills, errors, or is dropped.
        let (partition_zero_sender, mut first) = make_stream(0)?;
        // Feed partition 0 until it has spilled `spills` times. Key (0, 0)
        // repeats in every batch, so replay must merge its sum across runs.
        let mut batches = 0;
        loop {
            let done = if spills == 0 {
                batches == 70
            } else {
                spill_count() >= spills
            };
            if done {
                break;
            }
            assert!(batches < MAX_BATCHES, "partition 0 did not spill");
            partition_zero_sender
                .unbounded_send(Ok(make_batch(0, batches * 128)))
                .unwrap();
            assert!(first.next().now_or_never().is_none());
            batches += 1;
        }
        // Add groups after the last spill so replay also merges the final
        // in-memory run.
        for _ in 0..8 {
            partition_zero_sender
                .unbounded_send(Ok(make_batch(0, batches * 128)))
                .unwrap();
            assert!(first.next().now_or_never().is_none());
            batches += 1;
        }
        assert!(spill_count() >= spills);
        assert_eq!(spill_count() == 0, spills == 0);
        match finish {
            Finish::Collect => {
                partition_zero_sender.close_channel();
                let mut output = collect(first).await?;
                assert_eq!(pool.reserved(), held);
                for sender in &senders {
                    sender.close_channel();
                }
                for stream in streams.drain(..) {
                    output.extend(collect(stream).await?);
                }
                let mut actual = BTreeMap::new();
                for batch in output {
                    let a = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let b = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let sum = batch
                        .column(2)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let min = batch
                        .column(3)
                        .as_any()
                        .downcast_ref::<StringViewArray>()
                        .unwrap();
                    for row in 0..batch.num_rows() {
                        assert!(
                            actual
                                .insert(
                                    (a.value(row), b.value(row)),
                                    (sum.value(row), min.value(row).to_string())
                                )
                                .is_none()
                        );
                    }
                }
                assert_eq!(actual, expected);
                assert_eq!(spill_count() == 0, spills == 0);
            }
            Finish::DropDuringReplay => {
                partition_zero_sender.close_channel();
                first.next().await.unwrap()?;
                assert!(pool.reserved() > held);
                drop(first);
                assert_eq!(pool.reserved(), held);
            }
            Finish::InputError => {
                partition_zero_sender
                    .unbounded_send(datafusion_common::exec_err!(
                        "injected input failure"
                    ))
                    .unwrap();
                let error = first.next().await.unwrap().unwrap_err();
                assert!(error.to_string().contains("injected input failure"));
                assert_eq!(pool.reserved(), held);
                drop(first);
            }
        }
        drop(streams);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    /// Every row is a distinct group, so under memory pressure the stream
    /// emits every state. After the emit, `APPROX_DISTINCT` must release the
    /// hashes of the last batch (64 KB for 8192 rows), or reserving the empty
    /// table fails the limit.
    #[tokio::test]
    async fn emitted_states_release_accumulator_scratch() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batches = [0..8192, 8192..16384, 16384..24576]
            .into_iter()
            .map(|range| {
                let values: ArrayRef = Arc::new(Int64Array::from_iter_values(range));
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::clone(&values), values],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let aggregate = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]),
            vec![Arc::new(
                AggregateExprBuilder::new(
                    approx_distinct_udaf(),
                    vec![col("v", &schema)?],
                )
                .schema(Arc::clone(&schema))
                .alias("approx_distinct")
                .build()?,
            )],
            vec![None],
            input,
            schema,
        )?;
        assert_eq!(
            aggregate.group_clustering_mode(),
            &GroupClusteringMode::None
        );
        let output = collect_under_limit(&aggregate, 64 * 1024).await?;
        assert_eq!(output.iter().map(|b| b.num_rows()).sum::<usize>(), 24576);
        assert!(
            aggregate
                .metrics()
                .unwrap()
                .sum_by_name("early_emit_count")
                .unwrap()
                .as_usize()
                > 0
        );
        Ok(())
    }

    /// The replay of a spilled final hash aggregate under a pool a sibling
    /// contends for.
    mod replay_memory {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use super::*;
        use crate::stream::RecordBatchStreamAdapter;
        use crate::streaming::{PartitionStream, StreamingTableExec};
        use datafusion_common::resources_datafusion_err;
        use futures::channel::mpsc::{UnboundedReceiver, unbounded};
        use parking_lot::Mutex;

        /// A greedy pool that a sibling contends for: from [`Self::contend`] on,
        /// the sibling holds all free memory and takes every byte given back.
        #[derive(Debug)]
        struct ContendedPool {
            limit: usize,
            used: AtomicUsize,
            contended: AtomicBool,
        }

        impl ContendedPool {
            fn new(limit: usize) -> Self {
                Self {
                    limit,
                    used: AtomicUsize::new(0),
                    contended: AtomicBool::new(false),
                }
            }

            fn contend(&self) {
                self.contended.store(true, Ordering::Relaxed);
                self.used.store(self.limit, Ordering::Relaxed);
            }
        }

        impl std::fmt::Display for ContendedPool {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "contended(used: {}, limit: {})",
                    self.reserved(),
                    self.limit
                )
            }
        }

        impl MemoryPool for ContendedPool {
            fn name(&self) -> &str {
                "contended"
            }

            fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
                self.used.fetch_add(additional, Ordering::Relaxed);
            }

            fn shrink(&self, _reservation: &MemoryReservation, shrink: usize) {
                if !self.contended.load(Ordering::Relaxed) {
                    self.used.fetch_sub(shrink, Ordering::Relaxed);
                }
            }

            fn try_grow(
                &self,
                reservation: &MemoryReservation,
                additional: usize,
            ) -> Result<()> {
                self.used
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                        used.checked_add(additional)
                            .filter(|used| *used <= self.limit)
                    })
                    .map(|_| ())
                    .map_err(|used| {
                        resources_datafusion_err!(
                            "Failed to allocate {additional} bytes for {} with {used} of {} used",
                            reservation.consumer().name(),
                            self.limit
                        )
                    })
            }

            fn reserved(&self) -> usize {
                self.used.load(Ordering::Relaxed)
            }
        }

        /// A partition that streams the batches sent to it.
        #[derive(Debug)]
        struct ChannelPartition {
            schema: SchemaRef,
            receiver: Mutex<Option<UnboundedReceiver<Result<RecordBatch>>>>,
        }

        impl PartitionStream for ChannelPartition {
            fn schema(&self) -> &SchemaRef {
                &self.schema
            }

            fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
                let receiver = self.receiver.lock().take().expect("executed once");
                Box::pin(RecordBatchStreamAdapter::new(
                    Arc::clone(&self.schema),
                    receiver,
                ))
            }
        }

        /// Once its input ends, a final hash aggregate that spilled replays its
        /// runs with the memory it held, which a sibling would otherwise take.
        // Groups spread over partitions by their hashes, which colliding hashes do not.
        #[cfg(not(feature = "force_hash_collisions"))]
        #[tokio::test]
        async fn test_final_hash_stream_replay_keeps_held_memory() -> Result<()> {
            const LIMIT: usize = 256 * 1024;
            const MAX_BATCHES: i64 = 1000;

            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
            ]));
            let groups =
                PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
            let aggregates = vec![Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("count")
                    .build()?,
            )];
            let partial_schema = AggregateExec::try_new(
                AggregateMode::Partial,
                groups.clone(),
                aggregates.clone(),
                vec![None],
                TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
                Arc::clone(&schema),
            )?
            .schema();
            let (sender, receiver) = unbounded();
            let input = StreamingTableExec::try_new(
                Arc::clone(&partial_schema),
                vec![Arc::new(ChannelPartition {
                    schema: Arc::clone(&partial_schema),
                    receiver: Mutex::new(Some(receiver)),
                })],
                None,
                vec![],
                false,
                None,
            )?;
            let aggregate = AggregateExec::try_new(
                AggregateMode::Final,
                groups.as_final(),
                aggregates,
                vec![None],
                Arc::new(input),
                schema,
            )?;

            let pool = Arc::new(ContendedPool::new(LIMIT));
            let context = Arc::new(
                TaskContext::default()
                    .with_session_config(SessionConfig::new().with_batch_size(128))
                    .with_runtime(
                        RuntimeEnvBuilder::new()
                            .with_memory_pool(Arc::clone(&pool) as _)
                            .build_arc()?,
                    ),
            );
            let mut stream =
                FinalHashAggregateStream::new(&aggregate, &context, 0)?.into_stream();

            // Key 0 is in every batch, so the replay merges its count across runs.
            let make_batch = |start: i64| -> Result<RecordBatch> {
                let keys = (start..start + 128).map(|k| if k % 128 == 0 { 0 } else { k });
                Ok(RecordBatch::try_new(
                    Arc::clone(&partial_schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(keys)),
                        Arc::new(Int64Array::from(vec![1; 128])),
                    ],
                )?)
            };
            let spill_count = || aggregate.metrics().unwrap().spill_count().unwrap();
            // Spill twice, then end the input on a large run, whose reservation
            // the replay reads the runs with. The channel input returns Pending
            // after each batch.
            let mut batches = 0;
            while spill_count() < 2 || pool.reserved() < LIMIT / 2 {
                assert!(batches < MAX_BATCHES, "the aggregate did not spill");
                sender.unbounded_send(make_batch(batches * 128)).unwrap();
                assert!(stream.next().now_or_never().is_none());
                batches += 1;
            }

            pool.contend();
            sender.close_channel();
            let output = collect(stream).await?;

            let mut counts = BTreeMap::new();
            for batch in &output {
                let keys = batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                let values = batch
                    .column(1)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                for (key, value) in keys.values().iter().zip(values.values()) {
                    assert!(counts.insert(*key, *value).is_none(), "key {key} twice");
                }
            }
            assert_eq!(counts.len() as i64, batches * 127 + 1);
            assert_eq!(counts[&0], batches);
            assert!(counts.iter().all(|(key, count)| *key == 0 || *count == 1));
            Ok(())
        }

        /// A pool that refuses nothing and keeps the reclaimers of the consumers registered with
        /// it; the limit it reports, if not 0, sets a partition's share.
        #[derive(Debug, Default)]
        struct ReclaimingPool {
            reserved: AtomicUsize,
            limit: AtomicUsize,
            reclaimers: Mutex<Vec<Arc<dyn MemoryReclaimer>>>,
        }

        impl std::fmt::Display for ReclaimingPool {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "ReclaimingPool")
            }
        }

        impl MemoryPool for ReclaimingPool {
            fn name(&self) -> &str {
                "reclaiming"
            }

            fn register(&self, consumer: &MemoryConsumer) {
                if let Some(reclaimer) = consumer.reclaimer() {
                    self.reclaimers.lock().push(Arc::clone(reclaimer));
                }
            }

            fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
                self.reserved.fetch_add(additional, Ordering::Relaxed);
            }

            fn shrink(&self, _reservation: &MemoryReservation, shrink: usize) {
                self.reserved.fetch_sub(shrink, Ordering::Relaxed);
            }

            fn try_grow(
                &self,
                reservation: &MemoryReservation,
                additional: usize,
            ) -> Result<()> {
                self.grow(reservation, additional);
                Ok(())
            }

            fn reserved(&self) -> usize {
                self.reserved.load(Ordering::Relaxed)
            }

            fn memory_limit(&self) -> MemoryLimit {
                match self.limit.load(Ordering::Relaxed) {
                    0 => MemoryLimit::Infinite,
                    limit => MemoryLimit::Finite(limit),
                }
            }
        }

        /// While its input is pending, a final aggregation's table is the pool's to take: the pool
        /// has its partitions spilled, and every group still comes out once, with all its rows.
        #[tokio::test]
        async fn the_pool_spills_the_table_of_a_final_aggregation_that_waits()
        -> Result<()> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
            ]));
            let groups =
                PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
            let aggregates = vec![Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("count")
                    .build()?,
            )];
            let partial_schema = AggregateExec::try_new(
                AggregateMode::Partial,
                groups.clone(),
                aggregates.clone(),
                vec![None],
                TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
                Arc::clone(&schema),
            )?
            .schema();
            let (sender, receiver) = unbounded();
            let input = StreamingTableExec::try_new(
                Arc::clone(&partial_schema),
                vec![Arc::new(ChannelPartition {
                    schema: Arc::clone(&partial_schema),
                    receiver: Mutex::new(Some(receiver)),
                })],
                None,
                vec![],
                false,
                None,
            )?;
            let aggregate = AggregateExec::try_new(
                AggregateMode::Final,
                groups.as_final(),
                aggregates,
                vec![None],
                Arc::new(input),
                schema,
            )?;
            let pool = Arc::new(ReclaimingPool::default());
            let context = Arc::new(
                TaskContext::default()
                    .with_session_config(SessionConfig::new().with_batch_size(128))
                    .with_runtime(
                        RuntimeEnvBuilder::new()
                            .with_memory_pool(Arc::clone(&pool) as _)
                            .build_arc()?,
                    ),
            );
            let mut stream =
                FinalHashAggregateStream::new(&aggregate, &context, 0)?.into_stream();
            let reclaimer = Arc::clone(&pool.reclaimers.lock()[0]);
            let make_batch = |start: i64| -> Result<RecordBatch> {
                let keys = (start..start + 128).map(|k| if k % 128 == 0 { 0 } else { k });
                Ok(RecordBatch::try_new(
                    Arc::clone(&partial_schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(keys)),
                        Arc::new(Int64Array::from(vec![1; 128])),
                    ],
                )?)
            };
            let batches = 40;
            for batch in 0..batches {
                let mut input = make_batch(batch * 128)?;
                if batch == 0 {
                    sender.unbounded_send(Ok(input.slice(0, 1))).unwrap();
                    assert!(stream.next().now_or_never().is_none());
                    assert_eq!(reclaimer.reclaimable(), 0);
                    assert_eq!(reclaimer.reclaim(usize::MAX), 0);
                    input = input.slice(1, input.num_rows() - 1);
                }
                sender.unbounded_send(Ok(input)).unwrap();
                // The channel input returns Pending after each batch: the table is parked.
                assert!(stream.next().now_or_never().is_none());
                if batch == batches / 2 {
                    assert!(reclaimer.reclaimable() > 0);
                    assert!(reclaimer.reclaim(usize::MAX) > 0);
                    // Taken, it is no longer the pool's to take.
                    assert_eq!(reclaimer.reclaimable(), 0);
                }
            }
            sender.close_channel();
            let output = collect(stream).await?;
            assert!(aggregate.metrics().unwrap().spill_count().unwrap() > 0);
            let mut counts = BTreeMap::new();
            for batch in &output {
                let keys = batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                let values = batch
                    .column(1)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                for (key, value) in keys.values().iter().zip(values.values()) {
                    assert!(counts.insert(*key, *value).is_none(), "key {key} twice");
                }
            }
            assert_eq!(counts.len() as i64, batches * 127 + 1);
            assert_eq!(counts[&0], batches);
            assert!(counts.iter().all(|(key, count)| *key == 0 || *count == 1));
            assert_eq!(pool.reserved(), 0);
            Ok(())
        }

        /// A single aggregation whose table the pool takes while its input is pending: within
        /// its share the table of rows offers nothing; beyond it, taken, it becomes a table of
        /// states that spilled its largest partitions, the rest of the input follows as states,
        /// and every group comes out once.
        #[tokio::test]
        async fn the_pool_spills_the_table_of_a_single_aggregation_that_waits()
        -> Result<()> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
            ]));
            let groups =
                PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
            let aggregates = vec![Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("count")
                    .build()?,
            )];
            let (sender, receiver) = unbounded();
            let input = StreamingTableExec::try_new(
                Arc::clone(&schema),
                vec![Arc::new(ChannelPartition {
                    schema: Arc::clone(&schema),
                    receiver: Mutex::new(Some(receiver)),
                })],
                None,
                vec![],
                false,
                None,
            )?;
            let aggregate = AggregateExec::try_new(
                AggregateMode::Single,
                groups,
                aggregates,
                vec![None],
                Arc::new(input),
                Arc::clone(&schema),
            )?;
            let pool = Arc::new(ReclaimingPool::default());
            let context = Arc::new(
                TaskContext::default()
                    .with_session_config(SessionConfig::new().with_batch_size(128))
                    .with_runtime(
                        RuntimeEnvBuilder::new()
                            .with_memory_pool(Arc::clone(&pool) as _)
                            .build_arc()?,
                    ),
            );
            let mut stream =
                FinalHashAggregateStream::new_single(&aggregate, &context, 0)?
                    .into_stream();
            let reclaimer = Arc::clone(&pool.reclaimers.lock()[0]);
            let make_batch = |start: i64| -> Result<RecordBatch> {
                let keys = (start..start + 128).map(|k| if k % 128 == 0 { 0 } else { k });
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(keys)),
                        Arc::new(Int64Array::from(vec![1; 128])),
                    ],
                )?)
            };
            let batches = 40;
            for batch in 0..batches {
                sender.unbounded_send(Ok(make_batch(batch * 128)?)).unwrap();
                if batch == batches / 2 {
                    // The table holds twice its share once parked.
                    pool.limit.store(pool.reserved() / 2, Ordering::Relaxed);
                }
                // The channel input returns Pending after each batch: the table is parked.
                assert!(stream.next().now_or_never().is_none());
                if batch == batches / 4 {
                    assert_eq!(reclaimer.reclaimable(), 0, "a table within its share");
                }
                if batch == batches / 2 {
                    assert!(reclaimer.reclaimable() > 0);
                    assert!(reclaimer.reclaim(usize::MAX) > 0);
                }
            }
            sender.close_channel();
            let output = collect(stream).await?;
            assert!(aggregate.metrics().unwrap().spill_count().unwrap() > 0);
            let mut counts = BTreeMap::new();
            for batch in &output {
                let keys = batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                let values = batch
                    .column(1)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                for (key, value) in keys.values().iter().zip(values.values()) {
                    assert!(counts.insert(*key, *value).is_none(), "key {key} twice");
                }
            }
            assert_eq!(counts.len() as i64, batches * 127 + 1);
            assert_eq!(counts[&0], batches);
            assert!(counts.iter().all(|(key, count)| *key == 0 || *count == 1));
            assert_eq!(pool.reserved(), 0);
            Ok(())
        }
    }
}
