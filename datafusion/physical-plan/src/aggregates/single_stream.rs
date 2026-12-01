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

//! Single-stage hash aggregation stream implementation.
//!
//! This stream is part of the incremental migration from
//! [`crate::aggregates::grouped_hash_stream::GroupedHashAggregateStream`].
//!
//! See issue for details: <https://github.com/apache/datafusion/issues/22710>

use std::ops::ControlFlow;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use futures::stream::{Stream, StreamExt};

use super::aggregate_hash_table::{AggregateHashTable, SingleMarker};
use super::group_counts::GroupCounts;
use super::grouping_set_states::GroupingSetStates;
use super::hash_stream::FinalHashAggregateStream;
use super::pool_share::PoolShare;
use super::{AggregateExec, create_schema};
use crate::aggregates::AggregateMode;
use crate::metrics::{BaselineMetrics, RecordOutput, SpillMetrics};
use crate::stream::EmptyRecordBatchStream;
use crate::{
    ExecutionPlan, InputOrderMode, RecordBatchStream, SendableRecordBatchStream,
};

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
pub(crate) struct SingleHashAggregateStream {
    /// Output schema: group columns followed by final aggregate value columns.
    schema: SchemaRef,

    /// Input batches containing raw rows, not partial aggregate state.
    input: SendableRecordBatchStream,

    /// Execution metrics shared with the aggregate plan node.
    baseline_metrics: BaselineMetrics,

    /// Memory reservation for group keys and accumulators.
    reservation: MemoryReservation,

    /// Limits the memory reserved ahead for the table's growth.
    pool_share: PoolShare,

    /// The groups the plan's partitions reach, for later runs to allocate
    /// ahead, recorded once a partition aggregated all its input in memory.
    group_counts: Arc<GroupCounts>,
    partition: usize,

    /// Tracks the high-level stream lifecycle. The hash table owns the lower-level
    /// state for emitting output batches.
    state: Option<SingleHashAggregateState>,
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
            agg.group_by.as_ref().clone(),
            agg.aggr_expr.to_vec(),
            agg.filter_expr.to_vec(),
            Arc::clone(&agg.input),
            Arc::clone(&agg.input_schema),
        )?;
        let states = GroupingSetStates::new(&partial)?;
        let partial_schema = partial.schema();
        let mut final_agg = AggregateExec::try_new(
            match agg.mode {
                AggregateMode::SinglePartitioned => AggregateMode::FinalPartitioned,
                _ => AggregateMode::Final,
            },
            agg.group_by.as_final(),
            agg.aggr_expr.to_vec(),
            vec![None; agg.aggr_expr.len()],
            Arc::new(partial),
            partial_schema,
        )?
        .with_limit_options(agg.limit_options());
        // The states come in no order of the final grouping.
        final_agg.input_order_mode = InputOrderMode::Linear;
        final_agg.metrics = agg.metrics.clone();
        let mut output = FinalHashAggregateStream::new_with_input(
            &final_agg,
            &context,
            partition,
            states.into_stream(rest),
            0,
            None,
        )?;
        if let Some(groups) = groups {
            output.spill_first(groups, held)?;
        }
        Ok(Box::pin(output))
    }
}

/// See comments at `poll_next()` for details.
enum SingleHashAggregateState {
    ReadingInput {
        hash_table: AggregateHashTable<SingleMarker>,
        hand_over: Option<Box<HandOver>>,
    },
    ProducingOutput {
        hash_table: AggregateHashTable<SingleMarker>,
    },
    HandedOver {
        stream: SendableRecordBatchStream,
    },
    Done,
    /// Sentinel state to use when returning error from any other states, because:
    /// - It explicitly releases state-owned resources immediately
    /// - More defensive against accidentally resuming execution after error
    Error,
}

type SingleHashAggregatePoll = Poll<Option<Result<RecordBatch>>>;
type SingleHashAggregateStateTransition = ControlFlow<
    (SingleHashAggregatePoll, SingleHashAggregateState),
    SingleHashAggregateState,
>;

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
        debug_assert_eq!(agg.input_order_mode, InputOrderMode::Linear);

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
            &agg.group_by,
            &agg.aggr_expr,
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

        Ok(Self {
            schema,
            input,
            baseline_metrics,
            reservation,
            pool_share: PoolShare::new(
                context.memory_pool(),
                agg.cache.output_partitioning().partition_count(),
            ),
            group_counts: Arc::clone(&agg.group_counts),
            partition,
            state: Some(SingleHashAggregateState::ReadingInput {
                hash_table,
                hand_over,
            }),
        })
    }

    fn close_input(&mut self) {
        let input_schema = self.input.schema();
        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
    }

    fn break_with_err(error: DataFusionError) -> SingleHashAggregateStateTransition {
        ControlFlow::Break((
            Poll::Ready(Some(Err(error))),
            SingleHashAggregateState::Error,
        ))
    }

    fn break_with_internal_err(message: &str) -> SingleHashAggregateStateTransition {
        Self::break_with_err(internal_datafusion_err!("{message}"))
    }

    /// Reserve memory for the current aggregate table and, if it can hand over,
    /// for its growth over a next batch of `num_rows` rows, so that it hands
    /// over first.
    fn reserve_for_table(
        &self,
        hash_table: &AggregateHashTable<SingleMarker>,
        can_hand_over: bool,
        num_rows: usize,
    ) -> Result<()> {
        if !can_hand_over {
            return self.reservation.try_resize(hash_table.memory_size());
        }
        let size = hash_table.memory_size_for_next_batch(num_rows);
        self.pool_share.try_reserve_ahead(
            &self.reservation,
            size,
            size.saturating_sub(hash_table.memory_size()),
        )
    }

    /// Hands the table's groups and the rest of the input over to the final
    /// aggregation of their states: see [`SingleHashAggregateStream`].
    fn hand_over(
        &mut self,
        mut hash_table: AggregateHashTable<SingleMarker>,
        hand_over: HandOver,
    ) -> Result<SendableRecordBatchStream> {
        let groups = hash_table.take_state_batch()?;
        drop(hash_table);
        // The reservation goes on holding the states until they are taken.
        let held = self.reservation.take();
        held.resize(groups.as_ref().map_or(0, get_record_batch_memory_size));
        let input_schema = self.input.schema();
        let rest = std::mem::replace(
            &mut self.input,
            Box::pin(EmptyRecordBatchStream::new(input_schema)),
        );
        hand_over.into_stream(self.partition, groups, held, rest)
    }

    /// Consumes one raw input batch and updates the single-stage hash table.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_reading_input(
        &mut self,
        cx: &mut Context<'_>,
        original_state: SingleHashAggregateState,
    ) -> SingleHashAggregateStateTransition {
        let SingleHashAggregateState::ReadingInput {
            mut hash_table,
            hand_over,
        } = original_state
        else {
            return Self::break_with_internal_err(
                "Single hash aggregate stream expected ReadingInput state",
            );
        };

        match self.input.poll_next_unpin(cx) {
            Poll::Pending => ControlFlow::Break((
                Poll::Pending,
                SingleHashAggregateState::ReadingInput {
                    hash_table,
                    hand_over,
                },
            )),
            Poll::Ready(Some(Ok(batch))) => {
                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                let result = hash_table.aggregate_batch(&batch);
                timer.done();

                if let Err(e) = result {
                    return Self::break_with_err(e);
                }

                // Check memory reservation, and potentially hand over.
                let timer = elapsed_compute.timer();
                let resize_result = self.reserve_for_table(
                    &hash_table,
                    hand_over.is_some(),
                    batch.num_rows(),
                );
                timer.done();
                match resize_result {
                    Ok(()) => {}
                    Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                        let Some(hand_over) = hand_over else {
                            return Self::break_with_err(e.context(
                                "Single hash aggregate cannot spill because temporary files are not enabled in the DiskManager",
                            ));
                        };
                        if hash_table.building_group_count() == 0 {
                            // With nothing to hand over, the batch's groups are counted: the
                            // next refusal hands them over.
                            self.reservation.resize(hash_table.memory_size());
                            return ControlFlow::Continue(
                                SingleHashAggregateState::ReadingInput {
                                    hash_table,
                                    hand_over: Some(hand_over),
                                },
                            );
                        }
                        let timer = elapsed_compute.timer();
                        let stream = self.hand_over(hash_table, *hand_over);
                        timer.done();
                        return match stream {
                            Ok(stream) => ControlFlow::Continue(
                                SingleHashAggregateState::HandedOver { stream },
                            ),
                            Err(e) => Self::break_with_err(e),
                        };
                    }
                    Err(e) => {
                        return Self::break_with_err(e);
                    }
                }

                ControlFlow::Continue(SingleHashAggregateState::ReadingInput {
                    hash_table,
                    hand_over,
                })
            }
            Poll::Ready(Some(Err(e))) => Self::break_with_err(e),
            Poll::Ready(None) => {
                self.close_input();
                self.group_counts
                    .record(self.partition, hash_table.building_group_count());
                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                let result = hash_table.start_output();
                timer.done();

                match result {
                    Ok(()) => {
                        ControlFlow::Continue(SingleHashAggregateState::ProducingOutput {
                            hash_table,
                        })
                    }
                    Err(e) => Self::break_with_err(e),
                }
            }
        }
    }

    /// Forwards output from the final aggregation the stream handed over to.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_handed_over(
        &mut self,
        cx: &mut Context<'_>,
        original_state: SingleHashAggregateState,
    ) -> SingleHashAggregateStateTransition {
        let SingleHashAggregateState::HandedOver { mut stream } = original_state else {
            return Self::break_with_internal_err(
                "Single hash aggregate stream expected HandedOver state",
            );
        };

        match stream.poll_next_unpin(cx) {
            Poll::Pending => ControlFlow::Break((
                Poll::Pending,
                SingleHashAggregateState::HandedOver { stream },
            )),
            Poll::Ready(Some(Ok(batch))) => {
                // The final aggregation's output columns are the single aggregation's.
                match RecordBatch::try_new(
                    Arc::clone(&self.schema),
                    batch.columns().to_vec(),
                ) {
                    Ok(batch) => ControlFlow::Break((
                        Poll::Ready(Some(Ok(batch))),
                        SingleHashAggregateState::HandedOver { stream },
                    )),
                    Err(e) => Self::break_with_err(e.into()),
                }
            }
            Poll::Ready(Some(Err(e))) => Self::break_with_err(e),
            Poll::Ready(None) => ControlFlow::Continue(SingleHashAggregateState::Done),
        }
    }

    /// Emits one batch after input is exhausted.
    ///
    /// See comments at `poll_next()` for details.
    ///
    /// Returns the next operator state with control flow decision.
    fn handle_producing_output(
        &mut self,
        original_state: SingleHashAggregateState,
    ) -> SingleHashAggregateStateTransition {
        let SingleHashAggregateState::ProducingOutput { mut hash_table } = original_state
        else {
            return Self::break_with_internal_err(
                "Single hash aggregate stream expected ProducingOutput state",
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
                    if let Err(e) = self.reservation.try_resize(0) {
                        return Self::break_with_err(e);
                    }
                    SingleHashAggregateState::Done
                } else {
                    // Emitting grows the table by at most the batch it materializes, which it
                    // hands on at once: it is counted, not refused.
                    self.reservation.resize(hash_table.memory_size());
                    SingleHashAggregateState::ProducingOutput { hash_table }
                };

                ControlFlow::Break((
                    Poll::Ready(Some(Ok(batch.record_output(&self.baseline_metrics)))),
                    next_state,
                ))
            }
            Err(e) => Self::break_with_err(e),
            Ok(None) => {
                drop(hash_table);
                let next_state = SingleHashAggregateState::Done;
                if let Err(e) = self.reservation.try_resize(0) {
                    return Self::break_with_err(e);
                }
                ControlFlow::Continue(next_state)
            }
        }
    }
}

impl Stream for SingleHashAggregateStream {
    type Item = Result<RecordBatch>;

    /// Entry point for the single hash aggregate state machine.
    ///
    /// See comments in [`SingleHashAggregateStream`] for high-level ideas.
    ///
    /// State transition graph:
    ///
    /// ```text
    /// (start)
    ///   -> ReadingInput
    ///      The stream starts by polling raw input rows and aggregating those
    ///      rows into the single-stage hash table.
    ///
    /// ReadingInput
    ///   -> ReadingInput
    ///      Aggregate one raw input batch. If it fits in memory, continue with
    ///      the next input batch.
    ///   -> HandedOver
    ///      The table cannot reserve enough memory. Hand its states and the
    ///      rest of the input over to a final aggregation that spills by
    ///      partition.
    ///   -> ProducingOutput
    ///      Input was exhausted in memory. Start outputting final values.
    ///
    /// HandedOver
    ///   -> HandedOver
    ///      Forward one result batch of the final aggregation.
    ///   -> Done
    ///      The final aggregation emitted all its groups.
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
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        loop {
            let cur_state = self
                .state
                .take()
                .expect("SingleHashAggregateStream state should not be None");

            let next_state = match cur_state {
                state @ SingleHashAggregateState::ReadingInput { .. } => {
                    self.handle_reading_input(cx, state)
                }
                state @ SingleHashAggregateState::HandedOver { .. } => {
                    self.handle_handed_over(cx, state)
                }
                state @ SingleHashAggregateState::ProducingOutput { .. } => {
                    self.handle_producing_output(state)
                }
                state @ SingleHashAggregateState::Error => {
                    self.close_input();
                    self.reservation.free();
                    self.state = Some(state);
                    return Poll::Ready(None);
                }
                state @ SingleHashAggregateState::Done => {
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
                    debug_assert!(matches!(next_state, SingleHashAggregateState::Error));

                    // The handler has already discarded its state-owned resources.
                    // Release the remaining stream-owned resources before returning.
                    self.close_input();
                    self.reservation.free();
                    self.state = Some(SingleHashAggregateState::Error);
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

impl RecordBatchStream for SingleHashAggregateStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}
