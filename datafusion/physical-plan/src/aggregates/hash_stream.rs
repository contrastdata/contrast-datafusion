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

//! 2-stage hash aggregation stream implementation.
//!
//! See comments in [`PartialHashAggregateStream`] and [`FinalHashAggregateStream`]
//! for details.
//!
//! Note these streams are an incremental migration of the existing
//! [`crate::aggregates::grouped_hash_stream::GroupedHashAggregateStream`].
//!
//! See issue for details: <https://github.com/apache/datafusion/issues/22710>

use std::mem::size_of;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err, internal_err};
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryReclaimer, MemoryReservation,
};
use datafusion_execution::{SpillFile, TaskContext};
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use futures::stream::{Stream, StreamExt};

use super::AggregateExec;
use super::aggregate_hash_table::{
    AggregateHashTable, FinalMarker, PartialMarker, PartialSkipMarker, SingleMarker,
};
use super::group_counts::GroupCounts;
use super::group_values::GroupByMetrics;
use super::grouping_set_states::GroupingSetStates;
use super::ordered_final_stream::OrderedFinalAggregateStream;
use super::partition_spill::{MAX_LEVEL, PartitionSpill};
use super::pool_share::PoolShare;
use super::skip_partial::SkipAggregationProbe;
use crate::metrics::{
    BaselineMetrics, MetricBuilder, MetricCategory, RecordOutput, SpillMetrics,
};
use crate::reclaim::Parking;
use crate::sorts::IncrementalSortIterator;
use crate::sorts::streaming_merge::{SortedSpillFile, StreamingMergeBuilder};
use crate::spill::get_record_batch_memory_size;
use crate::spill::spill_manager::SpillManager;
use crate::stream::{EmptyRecordBatchStream, RecordBatchStreamAdapter};
use crate::{InputOrderMode, RecordBatchStream, SendableRecordBatchStream, metrics};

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
///    - [`OrderedFinalAggregateStream`] is reused for the streaming aggregation.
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

    /// Whether memory pressure emitted groups before the input ended, so that
    /// the table never held all of them.
    emitted_early: bool,

    /// Whether the table emits its groups whenever it outgrows the cache.
    cache_flush: CacheFlush,

    /// Tracks the high-level stream lifecycle. The hash table owns the lower-level
    /// state for emitting output batches.
    state: Option<PartialHashAggregateState>,
}

/// The groups a partial aggregation's table holds in about a core's cache.
const CACHED_GROUPS: usize = 1 << 15;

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
struct CacheFlush {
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

    /// Records `rows` more rows aggregated into a table of `groups` groups;
    /// returns whether the table emits its groups now.
    fn emits_after(&mut self, rows: usize, groups: usize) -> bool {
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
    fn skips(&self) -> bool {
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

/// States for partial hash aggregation processing.
enum PartialHashAggregateState {
    ReadingInput {
        hash_table: AggregateHashTable<PartialMarker>,
    },
    /// A fully materialized partial-state batch being emitted incrementally.
    EmittingOnMemoryPressure {
        hash_table: AggregateHashTable<PartialMarker>,
        // After each incremental emitting step, the `remaining_groups` will be updated
        // with batch slicing.
        remaining_groups: RecordBatch,
    },
    ProducingOutput {
        hash_table: AggregateHashTable<PartialMarker>,
        /// If `None`, partial skip was never triggered and this state will
        /// finish in `Done`. If `Some`, partial skip has triggered and the
        /// stream will move to `SkippingAggregation` after these accumulated
        /// groups are emitted.
        skip_hash_table: Option<AggregateHashTable<PartialSkipMarker>>,
    },
    SkippingAggregation {
        hash_table: AggregateHashTable<PartialSkipMarker>,
    },
    Done,
    /// Sentinel state to use when returning error from any other states, because:
    /// - It explicitly releases state-owned resources immediately
    /// - More defensive against accidentally resuming execution after error
    Error,
}

type PartialHashAggregatePoll = Poll<Option<Result<RecordBatch>>>;
type PartialHashAggregateStateTransition = ControlFlow<
    (PartialHashAggregatePoll, PartialHashAggregateState),
    PartialHashAggregateState,
>;

/// Spill configuration and accumulated runs for final hash aggregation.
///
/// Each spill event drains all currently buffered groups, sorts their intermediate
/// states by the full group key, and writes them to one spill file. All files are
/// merged and replayed after the original input ends.
struct FinalSpillContext {
    /// Aggregate configuration used to construct the final replay stream.
    final_agg: AggregateExec,
    /// Task context.
    context: Arc<TaskContext>,
    /// Target batch size from configuration.
    batch_size: usize,
    /// Full group-key ordering kept by every spill file and the merged input.
    spill_expr: LexOrdering,
    /// Spill I/O and metrics manager.
    spill_manager: SpillManager,
    /// Spill runs waiting to be merged, they're all sorted by full group-by keys.
    spills: Vec<SortedSpillFile>,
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

    /// Tracks the high-level stream lifecycle. The hash table owns the lower-level
    /// state for emitting output batches.
    state: Option<FinalHashAggregateState>,

    /// The partitions of groups and the files of those spilled, if the aggregation spills by
    /// partition; deep in splitting, it spills sorted runs instead.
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
    /// A batch of input whose merge waits for the table to spill first.
    pending: Option<RecordBatch>,
    /// What turns a single aggregation's raw rows into states, while its table is of rows: the
    /// rest of the input is turned into states once the table is of states.
    states: Option<GroupingSetStates>,
    /// Whether the aggregation is a single aggregation, whose spilled partitions are aggregated
    /// by its final counterpart.
    single: bool,
}

/// A reservation that passes from one aggregation of spilled partitions to the next.
type Handoff = Arc<std::sync::Mutex<Option<MemoryReservation>>>;

/// The table of a final hash aggregation. A single aggregation's table holds the groups of its
/// raw rows while they fit; then it becomes a table of their states, which spills by partition
/// as every final aggregation's does.
enum FinalTable {
    Rows(Box<RowsTable>),
    States(AggregateHashTable<FinalMarker>),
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

    fn group_by_metrics(&self) -> &GroupByMetrics {
        match self {
            Self::Rows(rows) => rows.table.group_by_metrics(),
            Self::States(table) => table.group_by_metrics(),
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

    fn is_done(&self) -> bool {
        match self {
            Self::Rows(rows) => rows.table.is_done(),
            Self::States(table) => table.is_done(),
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

    /// The table of states this table is, or becomes: a table of rows spills its states by
    /// partition as a table of states does, the largest partitions to disk and the rest into
    /// the table of states if `reservation`, which holds the table, makes room for a copy of
    /// them.
    fn into_states(
        self,
        partition_spill: &mut PartitionSpill,
        reservation: &MemoryReservation,
    ) -> Result<AggregateHashTable<FinalMarker>> {
        let rows = match self {
            Self::States(table) => return Ok(table),
            Self::Rows(rows) => *rows,
        };
        let RowsTable {
            mut table,
            aggregate,
            partition,
            schema,
            batch_size,
        } = rows;
        let mut states = AggregateHashTable::<FinalMarker>::new(
            &aggregate, partition, schema, batch_size,
        )?;
        if let Some(state) = table.take_state_batch()? {
            drop(table);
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
        Ok(states)
    }
}

/// A final aggregation's table and what it spills to, parked while its input is pending, when
/// the pool may take them: see [`AggregateReclaimer`].
struct ParkedTable {
    hash_table: FinalTable,
    spill_context: Option<Box<FinalSpillContext>>,
    partition_spill: PartitionSpill,
    reservation: MemoryReservation,
    /// The partition's share of what the pool allows, when the table was parked.
    share: usize,
}

impl ParkedTable {
    /// Writes the rows gathered for spilled partitions, then spills partitions until the table
    /// holds `bytes` fewer than both did, or nothing: what it keeps is reserved ahead before it
    /// is copied, or every partition goes. A table of rows becomes a table of states first.
    fn spill(self, bytes: usize) -> Result<Self> {
        let Self {
            hash_table,
            spill_context,
            mut partition_spill,
            reservation,
            share,
        } = self;
        // A table of rows becomes a table of states, spilling its largest partitions first.
        let freed = hash_table.memory_size();
        let hash_table = match hash_table {
            rows @ FinalTable::Rows(_) => {
                let states = rows.into_states(&mut partition_spill, &reservation)?;
                FinalTable::States(states)
            }
            states => states,
        };
        let mut this = Self {
            hash_table,
            spill_context,
            partition_spill,
            reservation,
            share,
        };
        let bytes =
            bytes.saturating_sub(freed.saturating_sub(this.hash_table.memory_size()));
        this.spill_states(bytes)?;
        Ok(this)
    }

    /// Spills partitions of a table of states: see [`Self::spill`].
    fn spill_states(&mut self, bytes: usize) -> Result<()> {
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
        Ok(())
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
        let aggregated = futures::stream::iter(files)
            .map(move |file| {
                let input = manager.read_spill_as_stream(file, None)?;
                FinalHashAggregateStream::new_with_input(
                    &agg,
                    &context,
                    partition,
                    input,
                    level,
                    Some(Arc::clone(&handoff)),
                )
            })
            .flat_map(|aggregated| match aggregated {
                Ok(stream) => stream.boxed(),
                Err(e) => futures::stream::once(async move { Err(e) }).boxed(),
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, aggregated))
    }
}

/// States for final hash aggregation processing.
// The typestate pattern is used in case the inner logic becomes more complex in
// the future.
enum FinalHashAggregateState {
    ReadingInput {
        hash_table: FinalTable,
        /// `None` if spilling is not supported by the configured `DiskManager`.
        spill_context: Option<Box<FinalSpillContext>>,
    },
    Spilling {
        hash_table: FinalTable,
        spill_context: Box<FinalSpillContext>,
    },
    ProducingOutput {
        hash_table: FinalTable,
    },
    PreparingMergeInput {
        hash_table: FinalTable,
        spill_context: Box<FinalSpillContext>,
    },
    MergingSpills {
        stream: SendableRecordBatchStream,
    },
    /// The input is pending, and the table is parked for the pool: see [`AggregateReclaimer`].
    Parked,
    Done,
    /// Sentinel state to use when returning error from any other states, because:
    /// - It explicitly releases state-owned resources immediately
    /// - More defensive against accidentally resuming execution after error
    Error,
}

type FinalHashAggregatePoll = Poll<Option<Result<RecordBatch>>>;
type FinalHashAggregateStateTransition = ControlFlow<
    (FinalHashAggregatePoll, FinalHashAggregateState),
    FinalHashAggregateState,
>;

impl FinalSpillContext {
    fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        batch_size: usize,
        spill_schema: &SchemaRef,
        spill_metrics: SpillMetrics,
    ) -> Result<Self> {
        let group_schema = agg.group_by.group_schema(&agg.input().schema())?;
        let output_ordering = agg.cache.output_ordering();
        let spill_sort_exprs =
            group_schema
                .fields()
                .iter()
                .enumerate()
                .map(|(idx, field)| {
                    let output_expr = Column::new(field.name(), idx);
                    let sort_options = output_ordering
                        .and_then(|ordering| ordering.get_sort_options(&output_expr))
                        .unwrap_or_default();
                    PhysicalSortExpr::new(Arc::new(output_expr), sort_options)
                });
        let Some(spill_expr) = LexOrdering::new(spill_sort_exprs) else {
            return internal_err!("Final hash aggregate spill expression is empty");
        };

        let spill_manager = SpillManager::new(
            context.runtime_env(),
            spill_metrics,
            Arc::clone(spill_schema),
        )
        .with_compression_type(context.session_config().spill_compression());

        let mut final_agg = agg.clone();
        final_agg.input_order_mode = InputOrderMode::Sorted;

        Ok(Self {
            final_agg,
            context: Arc::clone(context),
            batch_size,
            spill_expr,
            spill_manager,
            spills: vec![],
        })
    }

    fn has_spills(&self) -> bool {
        !self.spills.is_empty()
    }

    /// Sorts and spills the aggregated groups. Memory reservation should be updated
    /// by the caller.
    ///
    /// Individual spill files are ordered by the `group by` keys.
    ///
    /// See [`FinalHashAggregateStream`] for spilling details.
    fn spill_table(&mut self, hash_table: &mut FinalTable) -> Result<()> {
        let Some(batch) = hash_table.take_state_batch()? else {
            return Ok(());
        };

        let sorted_iter =
            IncrementalSortIterator::new(batch, self.spill_expr.clone(), self.batch_size);
        let spill_file = self
            .spill_manager
            .spill_record_batch_iter_and_return_max_batch_memory(
                sorted_iter,
                "FinalHashAggregateSpill",
            )?;

        let Some((file, max_record_batch_memory)) = spill_file else {
            return internal_err!("Final hash aggregation produced an empty spill");
        };

        self.spills.push(SortedSpillFile {
            file,
            max_record_batch_memory,
        });

        Ok(())
    }

    /// Merges every sorted run, and do the aggregate evaluation with
    /// [`OrderedFinalAggregateStream`]
    fn into_replay_stream(
        self,
        baseline_metrics: &BaselineMetrics,
        group_by_metrics: GroupByMetrics,
        reservation: MemoryReservation,
    ) -> Result<SendableRecordBatchStream> {
        let Self {
            final_agg,
            context,
            batch_size,
            spill_expr,
            spill_manager,
            spills,
        } = self;

        let spill_schema = Arc::clone(spill_manager.schema());
        let merge = StreamingMergeBuilder::new()
            .with_schema(Arc::clone(&spill_schema))
            .with_spill_manager(spill_manager)
            .with_sorted_spill_files(spills)
            .with_expressions(&spill_expr)
            .with_metrics(baseline_metrics.intermediate())
            .with_batch_size(batch_size);
        let replay = OrderedFinalAggregateStream::new_replay(
            &final_agg,
            &context,
            &spill_schema,
            merge,
            baseline_metrics.clone(),
            group_by_metrics,
            reservation,
        )?;
        Ok(Box::pin(replay))
    }
}

impl PartialHashAggregateStream {
    pub fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        debug_assert_eq!(agg.mode, super::AggregateMode::Partial);
        debug_assert_eq!(agg.input_order_mode, InputOrderMode::Linear);

        let schema = Arc::clone(&agg.schema);
        let input = agg.input.execute(partition, Arc::clone(context))?;
        let batch_size = context.session_config().batch_size();
        let baseline_metrics = BaselineMetrics::new(&agg.metrics, partition);

        // Preserve the existing aggregate metric surface for this plan node.
        let _spill_metrics = SpillMetrics::new(&agg.metrics, partition);
        let reduction_factor = MetricBuilder::new(&agg.metrics)
            .with_type(metrics::MetricType::Summary)
            .ratio_metrics("reduction_factor", partition);

        let mut hash_table = AggregateHashTable::<PartialMarker>::new(
            agg,
            partition,
            Arc::clone(&schema),
            batch_size,
        )?;
        let skip_aggregation_probe = if agg.group_by.is_single() {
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
                Some(SkipAggregationProbe::new(
                    if agg.states_merged_again {
                        probe_rows.saturating_mul(super::MERGED_AGAIN_PROBE_FACTOR)
                    } else {
                        probe_rows
                    },
                    probe_ratio_threshold,
                    skipped_aggregation_rows,
                ))
            }
        } else {
            None
        };

        let reservation =
            MemoryConsumer::new(format!("PartialHashAggregateStream[{partition}]"))
                .with_can_spill(true)
                .register(context.memory_pool());
        hash_table.reserve_expected_groups(
            agg,
            context.memory_pool().as_ref(),
            &reservation,
        );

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
            skip_aggregation_probe,
            group_values_soft_limit: agg.limit_options().map(|config| config.limit()),
            group_counts: Arc::clone(&agg.group_counts),
            partition,
            emitted_early: false,
            cache_flush: if agg.states_merged_again {
                CacheFlush::growable()
            } else {
                CacheFlush::default()
            },
            state: Some(PartialHashAggregateState::ReadingInput { hash_table }),
        })
    }

    fn close_input(&mut self) {
        let input_schema = self.input.schema();
        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
    }

    fn break_with_err(error: DataFusionError) -> PartialHashAggregateStateTransition {
        ControlFlow::Break((
            Poll::Ready(Some(Err(error))),
            PartialHashAggregateState::Error,
        ))
    }

    fn break_with_internal_err(
        message: impl std::fmt::Display,
    ) -> PartialHashAggregateStateTransition {
        Self::break_with_err(internal_datafusion_err!("{message}"))
    }

    /// See comments in [`Self::group_values_soft_limit`] for details.
    fn hit_soft_group_limit(
        &self,
        hash_table: &AggregateHashTable<PartialMarker>,
    ) -> bool {
        self.group_values_soft_limit
            .is_some_and(|limit| limit <= hash_table.building_group_count())
    }

    /// Updates skip aggregation probe state.
    fn update_skip_aggregation_probe(&mut self, input_rows: usize, new_groups: usize) {
        if let Some(probe) = self.skip_aggregation_probe.as_mut() {
            probe.update_state(input_rows, new_groups);
        }
    }

    /// Returns true if the aggregation probe indicates that aggregation
    /// should be skipped.
    fn should_skip_aggregation(&self) -> bool {
        self.skip_aggregation_probe
            .as_ref()
            .is_some_and(|probe| probe.should_skip())
    }

    fn start_output(
        &mut self,
        hash_table: &mut AggregateHashTable<PartialMarker>,
        close_input: bool,
    ) -> Result<()> {
        if close_input {
            let input_schema = self.input.schema();
            self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
        }
        hash_table.start_output()
    }

    /// Handle ReadingInput state - aggregate input batches into the hash table.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_reading_input(
        &mut self,
        cx: &mut Context<'_>,
        original_state: PartialHashAggregateState,
    ) -> PartialHashAggregateStateTransition {
        let PartialHashAggregateState::ReadingInput { mut hash_table } = original_state
        else {
            return Self::break_with_internal_err(
                "Partial hash aggregate stream expected ReadingInput state",
            );
        };
        debug_assert!(hash_table.is_building());

        match self.input.poll_next_unpin(cx) {
            Poll::Pending => ControlFlow::Break((
                Poll::Pending,
                PartialHashAggregateState::ReadingInput { hash_table },
            )),
            Poll::Ready(Some(Ok(batch))) => {
                // ----------------------------------
                // Step 1: Aggregate the input batch
                // ----------------------------------
                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                let input_rows = batch.num_rows();
                self.reduction_factor.add_total(input_rows);
                let groups_before = hash_table.building_group_count();
                let result = hash_table.aggregate_batch(&batch);
                timer.done();

                if let Err(e) = result {
                    return Self::break_with_err(e);
                }

                // --------------------------------
                // Step 2: Soft limit optimization
                // --------------------------------
                if self.hit_soft_group_limit(&hash_table) {
                    let timer = elapsed_compute.timer();
                    let result = self.start_output(&mut hash_table, true);
                    timer.done();

                    if let Err(e) = result {
                        return Self::break_with_err(e);
                    }

                    return ControlFlow::Continue(
                        PartialHashAggregateState::ProducingOutput {
                            hash_table,
                            skip_hash_table: None,
                        },
                    );
                }

                // ----------------------------------------------
                // Step 3: Skip partial aggregation optimization
                // ----------------------------------------------
                self.update_skip_aggregation_probe(
                    input_rows,
                    hash_table.building_group_count() - groups_before,
                );

                // True branch: a decision has been made to skip partial aggregation.
                if self.should_skip_aggregation() {
                    return self.skip_aggregation(hash_table);
                }

                // ------------------------------------------------
                // Step 4: Clustered keys (early emit out of cache)
                // ------------------------------------------------
                if self
                    .cache_flush
                    .emits_after(input_rows, hash_table.building_group_count())
                {
                    if self.cache_flush.skips() && self.skip_aggregation_probe.is_some() {
                        return self.skip_aggregation(hash_table);
                    }
                    return self.emit_early(hash_table);
                }

                // -------------------------------------------------
                // Step 5: Larger-than-memory execution (early emit)
                // -------------------------------------------------
                let timer = elapsed_compute.timer();
                let size = hash_table.memory_size_for_next_batch(input_rows);
                let resize_result = self.pool_share.try_reserve_ahead(
                    &self.reservation,
                    size,
                    size.saturating_sub(hash_table.memory_size()),
                );
                timer.done();
                match resize_result {
                    Ok(()) => {}
                    Err(DataFusionError::ResourcesExhausted(_)) => {
                        return self.emit_early(hash_table);
                    }
                    Err(e) => return Self::break_with_err(e),
                }

                ControlFlow::Continue(PartialHashAggregateState::ReadingInput {
                    hash_table,
                })
            }
            Poll::Ready(Some(Err(e))) => Self::break_with_err(e),
            Poll::Ready(None) => {
                if !self.emitted_early {
                    self.group_counts
                        .record(self.partition, hash_table.building_group_count());
                }
                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                let result = self.start_output(&mut hash_table, true);
                timer.done();

                match result {
                    Ok(()) => ControlFlow::Continue(
                        PartialHashAggregateState::ProducingOutput {
                            hash_table,
                            skip_hash_table: None,
                        },
                    ),
                    Err(e) => Self::break_with_err(e),
                }
            }
        }
    }

    /// Outputs the groups aggregated so far, then converts the rest of the
    /// input to partial states without aggregating it.
    fn skip_aggregation(
        &mut self,
        mut hash_table: AggregateHashTable<PartialMarker>,
    ) -> PartialHashAggregateStateTransition {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();
        let result = match hash_table.partial_skip_table() {
            Ok(skip_hash_table) => self
                .start_output(&mut hash_table, false)
                .map(|()| skip_hash_table),
            Err(e) => Err(e),
        };
        timer.done();

        match result {
            // Move to `ProducingOutput` first. Its `skip_hash_table` field moves
            // the stream to skip-partial aggregation after the accumulated
            // batches have been output.
            Ok(skip_hash_table) => {
                ControlFlow::Continue(PartialHashAggregateState::ProducingOutput {
                    hash_table,
                    skip_hash_table: Some(skip_hash_table),
                })
            }
            Err(e) => Self::break_with_err(e),
        }
    }

    /// Materializes the states of all groups to emit before the input ends, and
    /// empties the table for the rest of the input.
    fn emit_early(
        &mut self,
        mut hash_table: AggregateHashTable<PartialMarker>,
    ) -> PartialHashAggregateStateTransition {
        self.emitted_early = true;
        self.cache_flush.emptied();
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        // Stops on drop
        let _timer = elapsed_compute.timer();
        let state_batch_result = hash_table.take_state_batch();

        // TODO: DataFusion 56 reserves the empty table up front,
        // so the resize only shrinks (apache/datafusion#25900);
        // use upstream's on upgrade.
        // Emitting clears the aggregate table and releases its
        // accumulated memory. Update the reservation accordingly.
        // Only shrink it: growing could fail at the memory limit.
        let held = self.reservation.size();
        self.reservation
            .shrink(held.saturating_sub(hash_table.memory_size()));

        let materialized_group_states = match state_batch_result {
            Ok(Some(batch)) => batch,
            Ok(None) => {
                return Self::break_with_err(internal_datafusion_err!(
                    "Partial hash aggregate emitted early with no aggregated groups"
                ));
            }
            Err(e) => return Self::break_with_err(e),
        };

        ControlFlow::Continue(PartialHashAggregateState::EmittingOnMemoryPressure {
            hash_table,
            remaining_groups: materialized_group_states,
        })
    }

    /// Handle EmittingOnMemoryPressure state - emit a materialized partial-state
    /// batch in `batch_size`(from configuration) slices, then resume reading input.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_emitting_on_memory_pressure(
        &mut self,
        original_state: PartialHashAggregateState,
    ) -> PartialHashAggregateStateTransition {
        let PartialHashAggregateState::EmittingOnMemoryPressure {
            hash_table,
            remaining_groups: batch,
        } = original_state
        else {
            return Self::break_with_internal_err(
                "Partial hash aggregate stream expected EmittingOnMemoryPressure state",
            );
        };

        let (output_batch, next_state) = if batch.num_rows() <= self.batch_size {
            // Last batch to output, go back to `ReadingInput`
            (
                batch,
                PartialHashAggregateState::ReadingInput { hash_table },
            )
        } else {
            // More batch to output, continue in the current state.
            let remaining =
                batch.slice(self.batch_size, batch.num_rows() - self.batch_size);
            let output = batch.slice(0, self.batch_size);
            (
                output,
                PartialHashAggregateState::EmittingOnMemoryPressure {
                    hash_table,
                    remaining_groups: remaining,
                },
            )
        };

        self.reduction_factor.add_part(output_batch.num_rows());
        debug_assert!(output_batch.num_rows() > 0);
        ControlFlow::Break((
            Poll::Ready(Some(Ok(output_batch.record_output(&self.baseline_metrics)))),
            next_state,
        ))
    }

    /// Handle ProducingOutput state - emit partial aggregate state batches.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_producing_output(
        &mut self,
        original_state: PartialHashAggregateState,
    ) -> PartialHashAggregateStateTransition {
        let PartialHashAggregateState::ProducingOutput {
            mut hash_table,
            skip_hash_table,
        } = original_state
        else {
            return Self::break_with_internal_err(
                "Partial hash aggregate stream expected ProducingOutput state",
            );
        };
        debug_assert!(!hash_table.is_building());

        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();
        let result = hash_table.next_output_batch();
        timer.done();

        match result {
            Ok(Some(batch)) => {
                let _ = self.reservation.try_resize(hash_table.memory_size());
                self.reduction_factor.add_part(batch.num_rows());
                debug_assert!(batch.num_rows() > 0);
                let next_state = if hash_table.is_done() {
                    match skip_hash_table {
                        Some(hash_table) => {
                            PartialHashAggregateState::SkippingAggregation { hash_table }
                        }
                        None => PartialHashAggregateState::Done,
                    }
                } else {
                    PartialHashAggregateState::ProducingOutput {
                        hash_table,
                        skip_hash_table,
                    }
                };

                ControlFlow::Break((
                    Poll::Ready(Some(Ok(batch.record_output(&self.baseline_metrics)))),
                    next_state,
                ))
            }
            Ok(None) => {
                let _ = self.reservation.try_resize(0);
                // If the previous `Aggregating` stage decided to skip partial
                // aggregation, go to the `SkippingAggregation` stage; otherwise finish.
                let next_state = match skip_hash_table {
                    Some(hash_table) => {
                        PartialHashAggregateState::SkippingAggregation { hash_table }
                    }
                    None => PartialHashAggregateState::Done,
                };
                ControlFlow::Continue(next_state)
            }
            Err(e) => Self::break_with_err(e),
        }
    }

    /// Handle SkippingAggregation state - convert raw input directly to partial states.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_skipping_aggregation(
        &mut self,
        cx: &mut Context<'_>,
        original_state: PartialHashAggregateState,
    ) -> PartialHashAggregateStateTransition {
        let PartialHashAggregateState::SkippingAggregation { mut hash_table } =
            original_state
        else {
            return Self::break_with_internal_err(
                "Partial hash aggregate stream expected SkippingAggregation state",
            );
        };

        match self.input.poll_next_unpin(cx) {
            Poll::Pending => ControlFlow::Break((
                Poll::Pending,
                PartialHashAggregateState::SkippingAggregation { hash_table },
            )),
            Poll::Ready(Some(Ok(batch))) => {
                if let Some(probe) = self.skip_aggregation_probe.as_mut() {
                    probe.record_skipped(&batch);
                }

                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                let result = hash_table.convert_batch_to_state(&batch);
                timer.done();

                match result {
                    Ok(batch) => ControlFlow::Break((
                        Poll::Ready(Some(
                            Ok(batch.record_output(&self.baseline_metrics)),
                        )),
                        PartialHashAggregateState::SkippingAggregation { hash_table },
                    )),
                    Err(e) => Self::break_with_err(e),
                }
            }
            Poll::Ready(Some(Err(e))) => Self::break_with_err(e),
            Poll::Ready(None) => {
                let input_schema = self.input.schema();
                self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
                ControlFlow::Continue(PartialHashAggregateState::Done)
            }
        }
    }
}

impl Stream for PartialHashAggregateStream {
    type Item = Result<RecordBatch>;

    /// Entry point for the partial hash aggregate state machine.
    ///
    /// See comments in [`PartialHashAggregateStream`] for high-level ideas.
    ///
    /// State transition graph:
    ///
    /// ```text
    /// (start)
    ///   -> ReadingInput
    ///      The stream starts by polling input and aggregating batches into the
    ///      in-memory hash table.
    ///
    /// ReadingInput
    ///   -> ReadingInput
    ///      Aggregate one batch, update the inner aggregate hash table, and
    ///      continue with the next input batch.
    ///   -> EmittingOnMemoryPressure
    ///      The table cannot reserve enough memory. Materialize all accumulated
    ///      partial states and begin emitting them incrementally.
    ///   -> ProducingOutput(skip=None)
    ///      Input was exhausted, or the soft group limit was reached. Move to
    ///      the next state to start outputting.
    ///   -> ProducingOutput(skip=Some)
    ///      Partial skip aggregation was triggered. First move to the
    ///      `ProducingOutput` state to drain the accumulated state, then move to
    ///      the `SkippingAggregation` state to convert input directly to partial
    ///      state without aggregation.
    ///
    /// EmittingOnMemoryPressure
    ///   -> EmittingOnMemoryPressure
    ///      One batch-sized slice was yielded; repeat until all materialized
    ///      partial states are emitted.
    ///   -> ReadingInput
    ///      The materialized states were emitted; continue with the empty table.
    ///
    /// ProducingOutput(skip=None)
    ///   -> ProducingOutput(skip=None)
    ///      One accumulated output batch was yielded, repeat to continue producing
    ///      output incrementally.
    ///   -> Done
    ///      All accumulated output was emitted.
    ///
    /// ProducingOutput(skip=Some)
    ///   -> ProducingOutput(skip=Some)
    ///      One accumulated output batch was yielded, repeat to continue producing
    ///      output incrementally.
    ///   -> SkippingAggregation
    ///      All accumulated output was emitted. Continue by converting raw
    ///      input batches directly to partial aggregate state.
    ///
    /// SkippingAggregation
    ///   -> SkippingAggregation
    ///      One `convert_to_state` batch was yielded; repeat to continue
    ///      processing.
    ///   -> Done
    ///      Input was exhausted.
    ///
    /// Any active state
    ///   -> Error
    ///      An error drops state-owned resources before it is returned.
    ///
    /// Error
    ///   -> (end)
    ///
    /// Done
    ///   -> (end)
    /// ```
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        loop {
            let cur_state = self
                .state
                .take()
                .expect("PartialHashAggregateStream state should not be None");

            let next_state = match cur_state {
                state @ PartialHashAggregateState::ReadingInput { .. } => {
                    self.handle_reading_input(cx, state)
                }
                state @ PartialHashAggregateState::EmittingOnMemoryPressure { .. } => {
                    self.handle_emitting_on_memory_pressure(state)
                }
                state @ PartialHashAggregateState::ProducingOutput { .. } => {
                    self.handle_producing_output(state)
                }
                state @ PartialHashAggregateState::SkippingAggregation { .. } => {
                    self.handle_skipping_aggregation(cx, state)
                }
                state @ PartialHashAggregateState::Error => {
                    self.close_input();
                    self.reservation.free();
                    self.state = Some(state);
                    return Poll::Ready(None);
                }
                state @ PartialHashAggregateState::Done => {
                    let _ = self.reservation.try_resize(0);
                    self.state = Some(state);
                    return Poll::Ready(None);
                }
            };

            match next_state {
                ControlFlow::Continue(next_state) => {
                    self.state = Some(next_state);
                    continue;
                }
                ControlFlow::Break((Poll::Ready(Some(Err(e))), next_state)) => {
                    debug_assert!(matches!(next_state, PartialHashAggregateState::Error));

                    // The handler has already discarded its state-owned resources.
                    // Release the remaining stream-owned resources before returning.
                    self.close_input();
                    self.reservation.free();
                    self.state = Some(PartialHashAggregateState::Error);
                    return Poll::Ready(Some(Err(e)));
                }
                ControlFlow::Break((poll, next_state)) => {
                    self.state = Some(next_state);
                    return poll;
                }
            }
        }
    }
}

impl RecordBatchStream for PartialHashAggregateStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl FinalHashAggregateStream {
    pub fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        let input = agg.input.execute(partition, Arc::clone(context))?;
        Self::new_with_input(agg, context, partition, input, 0, None)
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
    pub(crate) fn new_single(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        debug_assert!(matches!(
            agg.mode,
            super::AggregateMode::Single | super::AggregateMode::SinglePartitioned
        ));
        debug_assert_eq!(agg.input_order_mode, InputOrderMode::Linear);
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
        Ok(stream)
    }

    /// The final aggregation of `agg` over `input`, at `level` of splitting spilled partitions,
    /// with the reservation in `handoff` if it is an aggregation of a spilled partition.
    pub(super) fn new_with_input(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
        input: SendableRecordBatchStream,
        level: usize,
        handoff: Option<Handoff>,
    ) -> Result<Self> {
        debug_assert!(matches!(
            agg.mode,
            super::AggregateMode::Final | super::AggregateMode::FinalPartitioned
        ));
        debug_assert_eq!(agg.input_order_mode, InputOrderMode::Linear);
        let table = FinalTable::States(AggregateHashTable::<FinalMarker>::new(
            agg,
            partition,
            Arc::clone(&agg.schema),
            context.session_config().batch_size(),
        )?);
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
        let batch_size = context.session_config().batch_size();
        let baseline_metrics = BaselineMetrics::new(&agg.metrics, partition);
        let spill_metrics = SpillMetrics::new(&agg.metrics, partition);

        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let partition_spill = (can_spill && level < MAX_LEVEL).then(|| -> Result<_> {
            let group_columns = agg
                .group_by
                .group_schema(&agg.input().schema())?
                .fields()
                .len();
            let manager = SpillManager::new(
                context.runtime_env(),
                spill_metrics.clone(),
                Arc::clone(input_schema),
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
            Some(Box::new(FinalSpillContext::new(
                agg,
                context,
                batch_size,
                input_schema,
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
            group_counts: Arc::clone(&origin.group_counts),
            partition,
            state: Some(FinalHashAggregateState::ReadingInput {
                hash_table,
                spill_context,
            }),
            replay: partition_spill.is_some().then(|| PartitionReplay {
                agg: agg.clone(),
                context: Arc::clone(context),
                partition,
                level: level + 1,
                manager: SpillManager::new(
                    context.runtime_env(),
                    SpillMetrics::new(&agg.metrics, partition),
                    Arc::clone(input_schema),
                )
                .with_compression_type(context.session_config().spill_compression()),
                files: vec![],
            }),
            partition_spill,
            replay_stream: None,
            replays_partition: handoff.is_some(),
            pending: None,
            handoff,
            reclaimer,
            states: None,
            single: false,
        })
    }

    fn close_input(&mut self) {
        let input_schema = self.input.schema();
        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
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

    fn break_with_err(error: DataFusionError) -> FinalHashAggregateStateTransition {
        ControlFlow::Break((
            Poll::Ready(Some(Err(error))),
            FinalHashAggregateState::Error,
        ))
    }

    fn break_with_internal_err(
        message: impl std::fmt::Display,
    ) -> FinalHashAggregateStateTransition {
        Self::break_with_err(internal_datafusion_err!("{message}"))
    }

    /// See comments in [`Self::group_values_soft_limit`] for details.
    fn hit_soft_group_limit(&self, hash_table: &FinalTable) -> bool {
        self.group_values_soft_limit
            .is_some_and(|limit| limit <= hash_table.building_group_count())
    }

    fn start_output(&mut self, hash_table: &mut FinalTable) -> Result<()> {
        self.close_input();
        hash_table.start_output()
    }

    /// Reserve memory for the current aggregate table and, if it can spill, for
    /// its growth over a next batch of `num_rows` rows, so that it spills first.
    fn reserve_for_table(
        &self,
        hash_table: &FinalTable,
        spill_context: Option<&FinalSpillContext>,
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

    /// Handle ReadingInput state - aggregate partial state batches into the hash table.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_reading_input(
        &mut self,
        cx: &mut Context<'_>,
        original_state: FinalHashAggregateState,
    ) -> FinalHashAggregateStateTransition {
        let FinalHashAggregateState::ReadingInput {
            mut hash_table,
            mut spill_context,
        } = original_state
        else {
            return Self::break_with_internal_err(
                "Final hash aggregate stream expected ReadingInput state",
            );
        };

        let next = match self.pending.take() {
            Some(batch) => Poll::Ready(Some(Ok(batch))),
            None => self.input.poll_next_unpin(cx),
        };
        match next {
            Poll::Pending => {
                // The table waits with the input: the pool may take it meanwhile.
                if let Some(reclaimer) = &self.reclaimer
                    && let Some(partition_spill) = self.partition_spill.take()
                {
                    reclaimer.park(ParkedTable {
                        hash_table,
                        spill_context,
                        partition_spill,
                        reservation: self.reservation.take(),
                        share: self.pool_share.share_now(),
                    });
                    return ControlFlow::Break((
                        Poll::Pending,
                        FinalHashAggregateState::Parked,
                    ));
                }
                ControlFlow::Break((
                    Poll::Pending,
                    FinalHashAggregateState::ReadingInput {
                        hash_table,
                        spill_context,
                    },
                ))
            }
            Poll::Ready(Some(Ok(batch))) => {
                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                // Rows of spilled partitions go to their files.
                let batch = match &mut self.partition_spill {
                    Some(partition_spill) if partition_spill.any_spilled() => {
                        let routed = partition_spill.route(&batch).and_then(|kept| {
                            self.hold_gathered(&hash_table)?;
                            Ok(kept)
                        });
                        match routed {
                            Ok(Some(kept)) => kept,
                            Ok(None) => {
                                timer.done();
                                return ControlFlow::Continue(
                                    FinalHashAggregateState::ReadingInput {
                                        hash_table,
                                        spill_context,
                                    },
                                );
                            }
                            Err(e) => return Self::break_with_err(e),
                        }
                    }
                    _ => batch,
                };
                // Merging a batch of states grows the table by about the bytes the batch
                // holds, far more than its rows suggest where a state holds every distinct
                // value of a group: they are reserved before the merge allocates them, so that
                // a refusal spills the table first. A table with nothing to split counts them.
                // A table of rows grows by what its next batch is estimated to add, below.
                let wanted = self.held_for(
                    hash_table
                        .memory_size()
                        .saturating_add(get_record_batch_memory_size(&batch)),
                );
                if spill_context.is_some()
                    && !hash_table.of_rows()
                    && self.reservation.size() < wanted
                    && self.reservation.try_resize(wanted).is_err()
                {
                    match spill_context {
                        Some(spill_context) if hash_table.building_group_count() > 1 => {
                            timer.done();
                            self.pending = Some(batch);
                            return ControlFlow::Continue(
                                FinalHashAggregateState::Spilling {
                                    hash_table,
                                    spill_context,
                                },
                            );
                        }
                        context => {
                            self.reservation.resize(wanted);
                            spill_context = context;
                        }
                    }
                }
                let result = hash_table.aggregate_batch(&batch);
                timer.done();

                if let Err(e) = result {
                    return Self::break_with_err(e);
                }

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
                if self.hit_soft_group_limit(&hash_table) && !spilled {
                    let timer = elapsed_compute.timer();
                    let result = self.start_output(&mut hash_table);
                    timer.done();

                    return match result {
                        Ok(()) => ControlFlow::Continue(
                            FinalHashAggregateState::ProducingOutput { hash_table },
                        ),
                        Err(e) => Self::break_with_err(e),
                    };
                }

                // Check memory reservation, and potentially spill.
                let timer = elapsed_compute.timer();
                let resize_result = self.reserve_for_table(
                    &hash_table,
                    spill_context.as_deref(),
                    batch.num_rows(),
                );
                timer.done();
                match resize_result {
                    Ok(()) => {}
                    Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                        // OOM and don't support spilling from configuration
                        let Some(spill_context) = spill_context else {
                            let stage = if self.single { "Single" } else { "Final" };
                            return Self::break_with_err(e.context(format!(
                                "{stage} hash aggregate cannot spill because temporary files are not enabled in the DiskManager",
                            )));
                        };
                        // A table of one group splits no further: spilling would write the
                        // group and read it back to aggregate it again, freeing nothing, as for
                        // a grouped COUNT(DISTINCT) whose one state holds every distinct value.
                        // What it holds is counted instead, so that the pool sees it.
                        // A table of rows with no group yet counts the groups of its batch: the
                        // next refusal makes it a table of states.
                        let groups = hash_table.building_group_count();
                        if groups == 1 || groups == 0 && hash_table.of_rows() {
                            self.reservation
                                .resize(self.held_for(hash_table.memory_size()));
                            return ControlFlow::Continue(
                                FinalHashAggregateState::ReadingInput {
                                    hash_table,
                                    spill_context: Some(spill_context),
                                },
                            );
                        }
                        // Sanity check: impossible to OOM when there is no group aggregated.
                        if groups == 0 {
                            return Self::break_with_internal_err(
                                "Final hash aggregate ran out of memory with no aggregated groups",
                            );
                        }
                        // Go to the next state to perform spilling the aggregated
                        // groups so far.
                        return ControlFlow::Continue(
                            FinalHashAggregateState::Spilling {
                                hash_table,
                                spill_context,
                            },
                        );
                    }
                    Err(e) => return Self::break_with_err(e),
                }

                ControlFlow::Continue(FinalHashAggregateState::ReadingInput {
                    hash_table,
                    spill_context,
                })
            }
            Poll::Ready(Some(Err(e))) => Self::break_with_err(e),
            // Input done, move to next state:
            // - If spilled before, perform merging spill runs
            // - If not spilled, start producing outputs
            Poll::Ready(None) => {
                self.close_input();
                match spill_context {
                    Some(spill_context) if spill_context.has_spills() => {
                        ControlFlow::Continue(
                            FinalHashAggregateState::PreparingMergeInput {
                                hash_table,
                                spill_context,
                            },
                        )
                    }
                    _ => {
                        // A single aggregation records the groups only of a partition that
                        // aggregated all its input as rows.
                        if !self.single || hash_table.of_rows() {
                            self.group_counts.record(
                                self.partition,
                                hash_table.building_group_count(),
                            );
                        }
                        let elapsed_compute =
                            self.baseline_metrics.elapsed_compute().clone();
                        let timer = elapsed_compute.timer();
                        // The spilled partitions are aggregated after the table's groups.
                        let replay = self.take_replay();
                        let result = replay.and_then(|replay| {
                            self.replay_stream = replay;
                            hash_table.start_output()
                        });
                        timer.done();

                        match result {
                            Ok(()) => ControlFlow::Continue(
                                FinalHashAggregateState::ProducingOutput { hash_table },
                            ),
                            Err(e) => Self::break_with_err(e),
                        }
                    }
                }
            }
        }
    }

    /// Sorts and spills one complete in-memory state run, then resumes input.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_spilling(
        &mut self,
        original_state: FinalHashAggregateState,
    ) -> FinalHashAggregateStateTransition {
        let FinalHashAggregateState::Spilling {
            mut hash_table,
            mut spill_context,
        } = original_state
        else {
            return Self::break_with_internal_err(
                "Final hash aggregate stream expected Spilling state",
            );
        };

        // Sanity check: it is impossible to OOM when the table is empty.
        if hash_table.building_group_count() == 0 {
            return Self::break_with_internal_err(
                "Final hash aggregation entered Spilling with an empty table",
            );
        }

        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();
        // A table of rows becomes a table of states, which spilled its largest partitions; the
        // rest of the input follows as states.
        let mut converted = false;
        if hash_table.of_rows() {
            let Some(partition_spill) = &mut self.partition_spill else {
                return Self::break_with_internal_err(
                    "Final hash aggregation of rows spills without spilling partitions",
                );
            };
            match hash_table.into_states(partition_spill, &self.reservation) {
                Ok(states) => hash_table = FinalTable::States(states),
                Err(e) => return Self::break_with_err(e),
            }
            self.take_states_of_input();
            converted = true;
        }
        let result = match &mut self.partition_spill {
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
                Ok(())
            }
            // The largest partitions go to disk and the rest back into the emptied table, until
            // what the table keeps fits its reservation.
            Some(partition_spill) => (|| loop {
                partition_spill.write_all_gathered()?;
                let Some(state) = hash_table.take_state_batch()? else {
                    return Ok(());
                };
                let reservation = &mut self.reservation;
                let Some(kept) = partition_spill.spill_state(&state, |bytes| {
                    reservation.try_grow_ahead(bytes).is_ok()
                })?
                else {
                    return Ok(());
                };
                // The copy of the kept rows is made.
                self.reservation.backed(usize::MAX);
                drop(state);
                hash_table.aggregate_batch(&kept)?;
                let size = hash_table.memory_size() + partition_spill.gathered_bytes();
                if size <= self.reservation.size()
                    || self.reservation.try_resize(size).is_ok()
                {
                    return Ok(());
                }
            })(),
            None => spill_context.spill_table(&mut hash_table),
        };

        // Spilling empties the aggregate table and releases its accumulated
        // memory. Only shrink the reservation: the emptied table can keep
        // capacity that the refused batch added, and growing could fail at the
        // memory limit.
        let held = self.reservation.size();
        self.reservation
            .shrink(held.saturating_sub(self.held_for(hash_table.memory_size())));

        timer.done();

        match result {
            // Finished spilling the aggregate table, continue aggregating from input.
            Ok(()) => ControlFlow::Continue(FinalHashAggregateState::ReadingInput {
                hash_table,
                spill_context: Some(spill_context),
            }),
            Err(e) => Self::break_with_err(e),
        }
    }

    /// 1. Spills the last in-memory run.
    /// 2. Constructs a globally ordered input stream by applying a sort-preserving
    ///    merge to all spills.
    /// 3. Constructs a replay stream: an ordered final aggregate stream over the
    ///    fully ordered input constructed from the spills.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_preparing_merge_input(
        &mut self,
        original_state: FinalHashAggregateState,
    ) -> FinalHashAggregateStateTransition {
        let FinalHashAggregateState::PreparingMergeInput {
            mut hash_table,
            mut spill_context,
        } = original_state
        else {
            return Self::break_with_internal_err(
                "Final hash aggregate stream expected PreparingMergeInput state",
            );
        };

        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();
        let replay = match spill_context.spill_table(&mut hash_table) {
            Ok(()) => {
                let group_by_metrics = hash_table.group_by_metrics().clone();
                drop(hash_table);
                // Hand the memory over to the replay: given back to the pool,
                // a sibling could take it before the replay asks for it.
                (*spill_context).into_replay_stream(
                    &self.baseline_metrics,
                    group_by_metrics,
                    self.reservation.take(),
                )
            }
            Err(e) => Err(e),
        };
        timer.done();

        match replay {
            Ok(stream) => {
                ControlFlow::Continue(FinalHashAggregateState::MergingSpills { stream })
            }
            Err(e) => Self::break_with_err(e),
        }
    }

    /// Forwards output from the fully ordered stream that consumes the merged
    /// spill runs.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_merging_spills(
        &mut self,
        cx: &mut Context<'_>,
        original_state: FinalHashAggregateState,
    ) -> FinalHashAggregateStateTransition {
        let FinalHashAggregateState::MergingSpills { mut stream } = original_state else {
            return Self::break_with_internal_err(
                "Final hash aggregate stream expected MergingSpills state",
            );
        };

        match stream.poll_next_unpin(cx) {
            Poll::Pending => ControlFlow::Break((
                Poll::Pending,
                FinalHashAggregateState::MergingSpills { stream },
            )),
            Poll::Ready(Some(Ok(batch))) => {
                // The final counterpart's output columns are the single aggregation's.
                let batch = if self.single {
                    match RecordBatch::try_new(
                        Arc::clone(&self.schema),
                        batch.columns().to_vec(),
                    ) {
                        Ok(batch) => batch,
                        Err(e) => return Self::break_with_err(e.into()),
                    }
                } else {
                    batch
                };
                ControlFlow::Break((
                    Poll::Ready(Some(Ok(batch))),
                    FinalHashAggregateState::MergingSpills { stream },
                ))
            }
            Poll::Ready(Some(Err(e))) => Self::break_with_err(e),
            Poll::Ready(None) => ControlFlow::Continue(FinalHashAggregateState::Done),
        }
    }

    /// Handle ProducingOutput state - emit final aggregate value batches.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_producing_output(
        &mut self,
        original_state: FinalHashAggregateState,
    ) -> FinalHashAggregateStateTransition {
        let FinalHashAggregateState::ProducingOutput { mut hash_table } = original_state
        else {
            return Self::break_with_internal_err(
                "Final hash aggregate stream expected ProducingOutput state",
            );
        };

        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();
        let result = hash_table.next_output_batch();
        timer.done();

        match result {
            Ok(Some(batch)) => {
                let next_state = if hash_table.is_done() {
                    drop(hash_table);
                    self.after_table()
                } else {
                    // With spilled partitions to aggregate next, the reservation keeps the bytes
                    // the table frees as it emits, for those aggregations.
                    // Emitting grows the table by at most the batch it materializes, which it
                    // cannot spill but hands on at once: it is counted, not refused.
                    let size = self.held_for(hash_table.memory_size());
                    self.reservation.resize(size);
                    FinalHashAggregateState::ProducingOutput { hash_table }
                };

                ControlFlow::Break((
                    Poll::Ready(Some(Ok(batch.record_output(&self.baseline_metrics)))),
                    next_state,
                ))
            }
            Err(e) => Self::break_with_err(e),
            Ok(None) => {
                drop(hash_table);
                ControlFlow::Continue(self.after_table())
            }
        }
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

    /// Takes the table back from where it waited for input, once the pool is done with it if it
    /// took it, and reads input again.
    fn handle_parked(
        &mut self,
        cx: &mut Context<'_>,
    ) -> FinalHashAggregateStateTransition {
        let Some(reclaimer) = self.reclaimer.clone() else {
            return Self::break_with_internal_err(
                "Final hash aggregate stream parked without a reclaimer",
            );
        };
        match reclaimer.resume(cx) {
            Poll::Pending => {
                ControlFlow::Break((Poll::Pending, FinalHashAggregateState::Parked))
            }
            Poll::Ready(Err(e)) => Self::break_with_err(e),
            Poll::Ready(Ok(table)) => {
                self.partition_spill = Some(table.partition_spill);
                self.reservation = table.reservation;
                if !table.hash_table.of_rows() {
                    self.take_states_of_input();
                }
                ControlFlow::Continue(FinalHashAggregateState::ReadingInput {
                    hash_table: table.hash_table,
                    spill_context: table.spill_context,
                })
            }
        }
    }

    /// What follows the table's groups: the aggregation of the spilled partitions, if any, which
    /// the table's reservation passes to with its bytes; or the end.
    fn after_table(&mut self) -> FinalHashAggregateState {
        match self.replay_stream.take() {
            Some(stream) => {
                if let Some(handoff) = &self.handoff {
                    *handoff.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(self.reservation.take());
                }
                FinalHashAggregateState::MergingSpills { stream }
            }
            None => FinalHashAggregateState::Done,
        }
    }
}

impl Drop for FinalHashAggregateStream {
    fn drop(&mut self) {
        if let Some(reclaimer) = &self.reclaimer {
            reclaimer.clear();
        }
    }
}

impl Stream for FinalHashAggregateStream {
    type Item = Result<RecordBatch>;

    /// Entry point for the final hash aggregate state machine.
    ///
    /// See comments in [`FinalHashAggregateStream`] for high-level ideas.
    ///
    /// State transition graph:
    ///
    /// ```text
    /// (start)
    ///   -> ReadingInput
    ///      The stream starts by polling partial-state input and aggregating
    ///      those states into the final hash table.
    ///
    /// ReadingInput
    ///   -> ReadingInput
    ///      Aggregate one partial-state input batch. If it fits in memory,
    ///      continue with the next input batch.
    ///   -> Spilling
    ///      The table cannot reserve enough memory. Move all current states into
    ///      one fully group-key-sorted spill run.
    ///   -> ProducingOutput
    ///      Input was exhausted without spilling, or the soft group limit was
    ///      reached. Start outputting final aggregate values.
    ///   -> PreparingMergeInput
    ///      Input was exhausted after spilling. Spill the last in-memory run and
    ///      construct the ordered input used to merge all spill files.
    ///
    /// Spilling
    ///   -> ReadingInput
    ///      One sorted run was written; resume reading the original input.
    ///
    /// PreparingMergeInput
    ///   Spill the final in-memory run and build the input ordered replay stream.
    ///   -> MergingSpills
    ///      The final run was spilled and the ordered replay stream was built.
    ///
    /// MergingSpills
    ///   Aggregate the merged spill runs and emit final results.
    ///   -> MergingSpills
    ///      Forward one result batch from the fully ordered replay stream that
    ///      consumes the sort-preserving merge.
    ///   -> Done
    ///      The merged spill input was fully aggregated.
    ///
    /// ProducingOutput
    ///   -> ProducingOutput
    ///      One final output batch was yielded; repeat to continue producing
    ///      output incrementally.
    ///   -> Done
    ///      All final output was emitted.
    ///
    /// Any active state
    ///   -> Error
    ///      An error drops state-owned resources before it is returned.
    ///
    /// Error
    ///   -> (end)
    ///
    /// Done
    ///   -> (end)
    /// ```
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        loop {
            let cur_state = self
                .state
                .take()
                .expect("FinalHashAggregateStream state should not be None");

            let next_state = match cur_state {
                state @ FinalHashAggregateState::ReadingInput { .. } => {
                    self.handle_reading_input(cx, state)
                }
                state @ FinalHashAggregateState::Spilling { .. } => {
                    self.handle_spilling(state)
                }
                state @ FinalHashAggregateState::PreparingMergeInput { .. } => {
                    self.handle_preparing_merge_input(state)
                }
                state @ FinalHashAggregateState::MergingSpills { .. } => {
                    self.handle_merging_spills(cx, state)
                }
                state @ FinalHashAggregateState::ProducingOutput { .. } => {
                    self.handle_producing_output(state)
                }
                FinalHashAggregateState::Parked => self.handle_parked(cx),
                state @ FinalHashAggregateState::Error => {
                    self.close_input();
                    self.reservation.free();
                    self.state = Some(state);
                    return Poll::Ready(None);
                }
                state @ FinalHashAggregateState::Done => {
                    if let Some(handoff) = self.handoff.clone() {
                        let mut handed =
                            handoff.lock().unwrap_or_else(|e| e.into_inner());
                        if self.replays_partition {
                            // The next partition takes the bytes on, unless they are already
                            // back from the partitions this one spilled.
                            if handed.is_none() {
                                *handed = Some(self.reservation.take());
                            }
                        } else {
                            // The last partition is done: the bytes go back to the pool.
                            handed.take();
                        }
                    }
                    let _ = self.reservation.try_resize(0);
                    self.state = Some(state);
                    return Poll::Ready(None);
                }
            };

            match next_state {
                ControlFlow::Continue(next_state) => {
                    self.state = Some(next_state);
                    continue;
                }
                ControlFlow::Break((Poll::Ready(Some(Err(e))), next_state)) => {
                    debug_assert!(matches!(next_state, FinalHashAggregateState::Error));

                    // The handler has already discarded its state-owned resources.
                    // Release the remaining stream-owned resources before returning.
                    self.close_input();
                    self.reservation.free();
                    self.state = Some(FinalHashAggregateState::Error);
                    return Poll::Ready(Some(Err(e)));
                }
                ControlFlow::Break((poll, next_state)) => {
                    self.state = Some(next_state);
                    return poll;
                }
            }
        }
    }
}

impl RecordBatchStream for FinalHashAggregateStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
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
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::aggregates::{AggregateMode, PhysicalGroupBy, StreamType};
    use crate::common::collect;
    use crate::execution_plan::ExecutionPlan;
    use crate::stream::RecordBatchStreamAdapter;
    use crate::streaming::{PartitionStream, StreamingTableExec};
    use crate::test::TestMemoryExec;

    use arrow::array::{ArrayRef, AsArray, Int16Array, Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::{Result, resources_datafusion_err};
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::memory_pool::{MemoryLimit, MemoryPool};
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::approx_distinct::approx_distinct_udaf;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use futures::channel::mpsc::{UnboundedReceiver, unbounded};
    use futures::{FutureExt, StreamExt};
    use parking_lot::Mutex;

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
                let output = match stream {
                    StreamType::PartialHash(mut stream) => {
                        let mut batches = Vec::new();
                        while let Some(batch) = stream.next().await {
                            batches.push(batch?);
                        }
                        assert!(stream.emitted_early, "expected an early emit");
                        batches
                    }
                    stream => collect(stream.into()).await?,
                };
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
        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int64, false),
            Field::new("value_col", DataType::Int64, false),
        ]));
        let batches = (0..groups * rows_per_group)
            .collect::<Vec<_>>()
            .chunks(8192)
            .map(|rows| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(
                            rows.iter().map(|r| r / rows_per_group),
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
        let results = collect(Box::pin(stream)).await?;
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
        let results = collect(Box::pin(stream)).await?;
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
            .with_memory_limit(1024, 1.0) // small enough to start but will trigger pressure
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
            PartialHashAggregateStream::new(&aggregate_exec, &Arc::clone(&task_ctx), 0)?;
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
            PartialHashAggregateStream::new(&aggregate_exec, &Arc::clone(&task_ctx), 0)?;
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
            let pool = Arc::new(
                datafusion_execution::memory_pool::GreedyMemoryPool::new(limit),
            );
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
            let stream = FinalHashAggregateStream::new(&aggregate, &context, 0)?;
            let output = collect(Box::pin(stream)).await?;
            assert!(aggregate.metrics().unwrap().spill_count().unwrap() > 0);
            let mut counts = std::collections::BTreeMap::new();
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

    /// A greedy pool that a sibling contends for: from [`Self::contend`] on, the
    /// sibling holds all free memory and takes every byte given back.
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
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    used.checked_add(additional).filter(|used| *used <= self.limit)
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

    /// Once its input ends, a final hash aggregate that spilled replays its runs
    /// with the memory it held, which a sibling would otherwise take.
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
        let groups = PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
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
        let mut stream = FinalHashAggregateStream::new(&aggregate, &context, 0)?;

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
        let output = collect(Box::pin(stream)).await?;

        let mut counts = std::collections::BTreeMap::new();
        for batch in &output {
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
                assert!(counts.insert(*key, *value).is_none(), "key {key} twice");
            }
        }
        assert_eq!(counts.len() as i64, batches * 127 + 1);
        assert_eq!(counts[&0], batches);
        assert!(counts.iter().all(|(key, count)| *key == 0 || *count == 1));
        Ok(())
    }

    /// A pool that refuses nothing and keeps the reclaimers of the consumers registered with it;
    /// the limit it reports, if not 0, sets a partition's share.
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
    async fn the_pool_spills_the_table_of_a_final_aggregation_that_waits() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let groups = PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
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
        let mut stream = FinalHashAggregateStream::new(&aggregate, &context, 0)?;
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
        let output = collect(Box::pin(stream)).await?;
        assert!(aggregate.metrics().unwrap().spill_count().unwrap() > 0);
        let mut counts = std::collections::BTreeMap::new();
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

    /// A single aggregation whose table the pool takes while its input is pending: within its
    /// share the table of rows offers nothing; beyond it, taken, it becomes a table of states
    /// that spilled its largest partitions, the rest of the input follows as states, and every
    /// group comes out once.
    #[tokio::test]
    async fn the_pool_spills_the_table_of_a_single_aggregation_that_waits() -> Result<()>
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let groups = PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]);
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
        let mut stream = FinalHashAggregateStream::new_single(&aggregate, &context, 0)?;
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
        let output = collect(Box::pin(stream)).await?;
        assert!(aggregate.metrics().unwrap().spill_count().unwrap() > 0);
        let mut counts = std::collections::BTreeMap::new();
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
