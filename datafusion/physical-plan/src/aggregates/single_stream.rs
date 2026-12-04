// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Single-stage hash aggregation stream implementation.
//!
//! See comments in [`SingleHashAggregateStream`] for details.

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{DataFusionError, Result};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::{TaskContext, TryEmitter, async_try_stream};
use futures::stream::StreamExt;

use super::aggregate_hash_table::{AggregateHashTable, SingleMarker};
use super::group_counts::GroupCounts;
use super::grouping_set_states::GroupingSetStates;
use super::hash_stream::FinalHashAggregateStream;
use super::order::GroupClusteringMode;
use super::pool_share::PoolShare;
use super::{AggregateExec, create_schema};
use crate::aggregates::AggregateMode;
use crate::metrics::{BaselineMetrics, RecordOutput, SpillMetrics};
use crate::stream::RecordBatchStreamAdapter;
use crate::{ExecutionPlan, SendableRecordBatchStream};

/// Hash aggregation can run the full logical aggregation in one operator. This
/// stream implements the single stage for grouped hash aggregation.
///
/// This aggregation variant is useful when:
/// - There is only one partition (config `target_partitions` is set to 1)
/// - When input is already partitioned (`t` is backed by Parquet files, that is range/hash
///   partitioned on the group keys), the single aggregation mode is the most efficient
///   approach to use.
///
/// # Example
///
/// SELECT k, AVG(v) FROM t GROUP BY k;
///
/// ## Plan
/// AggregateExec(stage=single)
/// -- DataSourceExec(t)
///
/// ## Single Stage Behavior
/// Input: raw rows
/// Output: final aggregate values for all groups (for example, `AVG(x)`)
///
/// This stream implements the complete aggregation without a partial/final
/// split. It consumes raw input rows and emits final aggregate values, of
/// every grouping set of its group by, the grand total of an empty grouping
/// set among them even over no rows.
///
/// # Grouping Sets
///
/// `GROUPING SETS`, `CUBE` and `ROLLUP` are expanded while consuming raw input:
/// every grouping set of an input batch is evaluated and interned into the same
/// hash table, the same way [`super::hash_stream::PartialHashAggregateStream`]
/// does it. Grouping sets without the empty set aggregate their state rows in a
/// final hash aggregation from the start (see `grouping_set_final_hash_stream`).
///
/// # Spilling
///
/// While its groups fit, the stream updates them from raw rows. Once the memory
/// reservation, which covers what the table may grow into over the next batch,
/// is refused, it hands the aggregation over to a [`FinalHashAggregateStream`],
/// which spills by partition of the group keys. The table's intermediate states
/// spill first, as the final aggregation's own table's would: the largest
/// partitions go to disk, and the rest into the final table if the pool makes
/// room for them. The rest of the input follows, turned into states row by row.
/// Nothing is sorted or merged, and each spilled row is written and read once
/// per level, as a final aggregation's own input is.
///
/// # Optimization: DISTINCT LIMIT Soft Limit
///
/// When the input has only one partition or the input is already partitioned,
/// unordered distinct queries such as:
///
/// ```sql
/// SELECT DISTINCT x FROM t LIMIT 10;
/// ```
///
/// are optimized into a single-stage aggregate like:
///
/// ```txt
/// LimitExec, limit=10
/// --AggregateExec(Single), group_by=[x], aggr=[], soft_limit=10
/// ---- Scan(t)
/// ```
///
/// After each input batch, the stream checks whether the soft limit has been
/// reached. If so, it emits the accumulated groups and stops reading input.
///
/// This early termination is skipped once the stream handed over, which keeps the
/// limit only until it spills.
///
/// This operator does not guarantee an exact limit because a single batch can
/// cross the threshold. The downstream limit operator enforces the exact result
/// size.
pub(crate) struct SingleHashAggregateStream {
    /// Covers group keys and accumulators; a hand-over takes what it holds.
    reservation: MemoryReservation,
    context: SingleHashAggregateContext,
    stage: ExecutionStage,
}

/// Execution stages described in [`SingleHashAggregateStream::into_stream`].
enum ExecutionStage {
    Aggregating(Aggregating),
    Outputting(Outputting),
    HandedOver(SendableRecordBatchStream),
}

/// What the aggregation is handed over to once its groups do not fit: the aggregate and the
/// task, if the stream can spill.
struct HandOver {
    agg: AggregateExec,
    context: Arc<TaskContext>,
}

impl HandOver {
    /// The final aggregation, spilling by partition, of `groups`, the table's states, held in
    /// `held`, and of the states of the rows of `rest`, the raw input that remains. The table's
    /// states spill first, as the final aggregation spills its own table's.
    fn into_stream(
        self,
        partition: usize,
        groups: Option<RecordBatch>,
        held: MemoryReservation,
        rest: SendableRecordBatchStream,
    ) -> Result<SendableRecordBatchStream> {
        let Self { agg, context } = self;
        let partial = AggregateExec::try_new(
            AggregateMode::Partial,
            Arc::clone(agg.group_by()),
            agg.aggr_expr().to_vec(),
            agg.filter_expr().to_vec(),
            Arc::clone(&agg.input),
            Arc::clone(&agg.input_schema),
        )?;
        let states = GroupingSetStates::new(&partial)?;
        let partial_schema = partial.schema();
        let final_agg = AggregateExec::try_new(
            match agg.mode {
                AggregateMode::SinglePartitioned => AggregateMode::FinalPartitioned,
                _ => AggregateMode::Final,
            },
            agg.group_by().as_final(),
            agg.aggr_expr().to_vec(),
            vec![None; agg.aggr_expr().len()],
            Arc::new(partial),
            partial_schema,
        )?;
        // The soft limit of a distinct aggregation, which a final aggregation keeps until it
        // spills.
        let mut final_agg = final_agg
            .clone()
            .restore_limit_options(agg.limit_options())
            .unwrap_or(final_agg);
        // The states come in no order of the final grouping.
        final_agg.group_clustering_mode = GroupClusteringMode::None;
        final_agg.metrics = agg.metrics.clone();
        let output = FinalHashAggregateStream::new_handed_over(
            &final_agg,
            &context,
            partition,
            states.into_stream(rest),
            groups,
            held,
        )?;
        Ok(output.into_stream())
    }
}

struct Aggregating {
    /// Input batches containing raw rows, not partial aggregate state.
    input: SendableRecordBatchStream,
    /// The hash table owns the lower-level state for emitting output batches.
    hash_table: AggregateHashTable<SingleMarker>,
    /// What the aggregation hands over to once its groups do not fit; `None` if
    /// spilling is not supported by the configured `DiskManager`.
    hand_over: Option<Box<HandOver>>,
    /// The groups the plan's partitions reach, for later runs to allocate
    /// ahead, recorded once a partition aggregated all its input in memory.
    group_counts: Arc<GroupCounts>,
    partition: usize,
}

struct Outputting {
    /// Hash table that has switched to output mode; final aggregate values are
    /// emitted from it incrementally.
    hash_table: AggregateHashTable<SingleMarker>,
}

/// Immutable execution context shared by aggregation and output emission.
struct SingleHashAggregateContext {
    /// Output schema: group columns followed by final aggregate value columns.
    schema: SchemaRef,
    /// Execution metrics shared with the aggregate plan node.
    baseline_metrics: BaselineMetrics,
    /// See the "Optimization: DISTINCT LIMIT Soft Limit" section in
    /// [`SingleHashAggregateStream`] for details.
    group_values_soft_limit: Option<usize>,
    /// Limits the memory reserved ahead for the table's growth.
    pool_share: PoolShare,
}

impl SingleHashAggregateStream {
    pub fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        debug_assert!(matches!(
            agg.mode,
            AggregateMode::Single | AggregateMode::SinglePartitioned
        ));
        debug_assert_eq!(agg.group_clustering_mode, GroupClusteringMode::None);

        let schema = Arc::clone(&agg.schema);
        let input = agg.input.execute(partition, Arc::clone(context))?;
        let input_schema = input.schema();
        let batch_size = context.session_config().batch_size();
        let baseline_metrics = BaselineMetrics::new(&agg.metrics, partition);
        // Preserve the existing aggregate metric surface for this plan node: the spill metrics
        // show before any hand-over, which counts into them.
        let _spill_metrics = SpillMetrics::new(&agg.metrics, partition);
        let state_schema = Arc::new(create_schema(
            input_schema.as_ref(),
            agg.group_by(),
            agg.aggr_expr(),
            AggregateMode::Partial,
        )?);

        let mut hash_table = AggregateHashTable::<SingleMarker>::new(
            agg,
            partition,
            Arc::clone(&schema),
            state_schema,
            batch_size,
        )?;

        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let hand_over = can_spill.then(|| {
            Box::new(HandOver {
                agg: agg.clone(),
                context: Arc::clone(context),
            })
        });

        let reservation =
            MemoryConsumer::new(format!("SingleHashAggregateStream[{partition}]"))
                .with_can_spill(can_spill)
                .register(context.memory_pool());
        hash_table.reserve_expected_groups(
            agg,
            context.memory_pool().as_ref(),
            &reservation,
        );

        // Reserve memory for the initial hash table. that we hold for the lifetime of the stream.
        // The groups an earlier run reached may be reserved and allocated already; a table that
        // allocates them as it fills keeps what was reserved for them.
        reservation.try_resize(hash_table.memory_size().max(reservation.size()))?;

        Ok(Self {
            reservation,
            context: SingleHashAggregateContext {
                schema,
                baseline_metrics,
                group_values_soft_limit: agg.limit_options().map(|config| config.limit()),
                pool_share: PoolShare::new(
                    context.memory_pool(),
                    agg.cache.output_partitioning().partition_count(),
                ),
            },
            stage: ExecutionStage::Aggregating(Aggregating {
                input,
                hash_table,
                hand_over,
                group_counts: agg.group_counts.shared(),
                partition,
            }),
        })
    }

    /// Entry point for the single hash aggregate execution stages.
    ///
    /// # Stage transition graph:
    ///
    /// ```text
    ///                  +----[2]----+                +----[4]----+
    ///                  |           |                |           |
    ///                  v           |                v           |
    ///              +-------------------+         +------------------+
    ///              |                   |         |                  |
    /// (start)-[1]->|    Aggregating    |---[3]-->|    Outputting    |
    ///              |                   |         |                  |
    ///              +-------------------+         +------------------+
    ///                        |                            |
    ///                       [6]                          [5]
    ///                        |                            |
    ///                        v                            v
    ///              +-------------------+         +------------------+
    ///              |                   |         |                  |
    ///         +--->|    HandedOver     |---[8]-->|      Done        |-[9]->(end)
    ///         |    |                   |         |                  |
    ///         |    +-------------------+         +------------------+
    ///         |              |
    ///         +-----[7]------+
    /// ```
    ///
    /// ## Stages
    ///
    /// - [`Aggregating`]: Aggregate raw input batches into the hash table.
    /// - [`Outputting`]: Emit final aggregate values from the in-memory hash table.
    /// - [`ExecutionStage::HandedOver`]: Once the groups do not fit, the final
    ///   aggregation the stream handed over to finishes execution.
    ///
    /// ## Transition Edges
    ///
    /// 1. Start.
    /// 2. Aggregate one input batch while memory fits, and continue reading input.
    /// 3. Input was exhausted, or the soft group limit was reached: switch the
    ///    hash table to output mode.
    /// 4. Incremental output at `batch_size`.
    /// 5. All final aggregate values were emitted.
    /// 6. OOM: hand the table's states and the rest of the input over to a final
    ///    hash aggregation, which spills by partition.
    /// 7. Forward output of the final aggregation.
    /// 8. The final aggregation was fully consumed.
    /// 9. End.
    pub(crate) fn into_stream(self) -> SendableRecordBatchStream {
        let Self {
            reservation,
            context,
            stage,
        } = self;
        let schema = Arc::clone(&context.schema);
        let stream = async_try_stream(|mut emitter| async move {
            let mut stage = Some(stage);
            while let Some(current_stage) = stage {
                stage = match current_stage {
                    ExecutionStage::Aggregating(aggregating) => {
                        aggregating.handle_stage(&context, &reservation).await?
                    }
                    ExecutionStage::Outputting(outputting) => {
                        outputting
                            .handle_stage(&context, &reservation, &mut emitter)
                            .await?
                    }
                    // The final aggregation counts its output, and its spilled partitions' theirs.
                    ExecutionStage::HandedOver(mut stream) => {
                        while let Some(batch) = stream.next().await.transpose()? {
                            emitter.emit(batch).await;
                        }
                        None
                    }
                };
            }
            context.baseline_metrics.done();
            Ok(())
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }
}

impl Aggregating {
    /// Reserve memory for the current aggregate table and, if it can hand over,
    /// for its growth over a next batch of `num_rows` rows, so that it hands
    /// over first.
    fn reserve(
        &self,
        context: &SingleHashAggregateContext,
        reservation: &MemoryReservation,
        num_rows: usize,
    ) -> Result<()> {
        if self.hand_over.is_none() {
            return reservation.try_resize(self.hash_table.memory_size());
        }
        let size = self.hash_table.memory_size_for_next_batch(num_rows);
        context.pool_share.try_reserve_ahead(
            reservation,
            size,
            size.saturating_sub(self.hash_table.memory_size()),
        )
    }

    /// See the "Optimization: DISTINCT LIMIT Soft Limit" section in
    /// [`SingleHashAggregateStream`] for details.
    fn hit_soft_group_limit(&self, context: &SingleHashAggregateContext) -> bool {
        context
            .group_values_soft_limit
            .is_some_and(|limit| limit <= self.hash_table.building_group_count())
    }

    /// Aggregates raw input batches until the input is exhausted or the soft
    /// group limit is reached, then moves to output; or, once the groups do not
    /// fit, hands the aggregation over.
    async fn handle_stage(
        mut self,
        context: &SingleHashAggregateContext,
        reservation: &MemoryReservation,
    ) -> Result<Option<ExecutionStage>> {
        debug_assert!(self.hash_table.is_building());
        let elapsed_compute = context.baseline_metrics.elapsed_compute();

        while let Some(batch) = self.input.next().await.transpose()? {
            let _timer = elapsed_compute.timer();
            self.hash_table.aggregate_batch(&batch)?;

            match self.reserve(context, reservation, batch.num_rows()) {
                Ok(()) => {}
                Err(oom @ DataFusionError::ResourcesExhausted(_)) => {
                    let Some(hand_over) = self.hand_over.take() else {
                        return Err(oom.context(
                            "Single hash aggregate cannot spill because temporary files are not enabled in the DiskManager",
                        ));
                    };
                    if self.hash_table.building_group_count() == 0 {
                        // With nothing to hand over, the batch's groups are counted: the next
                        // refusal hands them over.
                        reservation.resize(self.hash_table.memory_size());
                        self.hand_over = Some(hand_over);
                        continue;
                    }
                    return self.hand_over(*hand_over, reservation).map(Some);
                }
                Err(e) => return Err(e),
            }

            if self.hit_soft_group_limit(context) {
                break;
            }
        }

        // Release upstream resources before producing output.
        drop(self.input);
        let _timer = elapsed_compute.timer();

        // Either all the input fit in memory or hit soft group limit
        let mut hash_table = self.hash_table;
        self.group_counts
            .record(self.partition, hash_table.building_group_count());
        hash_table.start_output()?;
        Ok(Some(ExecutionStage::Outputting(Outputting { hash_table })))
    }

    /// Hands the table's groups and the rest of the input over to the final
    /// aggregation of their states: see [`SingleHashAggregateStream`].
    fn hand_over(
        self,
        hand_over: HandOver,
        reservation: &MemoryReservation,
    ) -> Result<ExecutionStage> {
        let Self {
            input,
            mut hash_table,
            partition,
            ..
        } = self;
        let groups = hash_table.take_state_batch()?;
        drop(hash_table);
        // A reservation of its own goes on holding the states until they are taken.
        let held = reservation.split(reservation.size());
        held.resize(groups.as_ref().map_or(0, get_record_batch_memory_size));
        let stream = hand_over.into_stream(partition, groups, held, input)?;
        Ok(ExecutionStage::HandedOver(stream))
    }
}

impl Outputting {
    /// Emits final aggregate value batches:
    /// Input was exhausted without spilling, or the soft group limit was reached.
    async fn handle_stage(
        self,
        context: &SingleHashAggregateContext,
        reservation: &MemoryReservation,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<Option<ExecutionStage>> {
        let Self { mut hash_table } = self;
        debug_assert!(!hash_table.is_building());
        let elapsed_compute = context.baseline_metrics.elapsed_compute();

        loop {
            let timer = elapsed_compute.timer();
            let Some(batch) = hash_table.next_output_batch()? else {
                // Only reachable when the table held no groups at all: a
                // non-empty table always reports its last batch together with
                // the `Done` state, which the `try_resize` below already zeroes.
                reservation.try_resize(0)?;
                return Ok(None);
            };

            debug_assert!(batch.num_rows() > 0);

            // The table hands over its groups as they are materialized and
            // reports a size of 0 once it reaches `Done`, so this releases the
            // reservation before the final batch goes downstream.
            match reservation.try_resize(hash_table.memory_size()) {
                Ok(()) => {}
                // Emitting grows the table by at most the batch it materializes, which
                // it hands on at once: it is counted, not refused.
                Err(DataFusionError::ResourcesExhausted(_)) => {
                    reservation.resize(hash_table.memory_size());
                }
                Err(e) => return Err(e),
            }

            timer.done();
            emitter
                .emit(batch.record_output(&context.baseline_metrics))
                .await;
        }
    }
}
