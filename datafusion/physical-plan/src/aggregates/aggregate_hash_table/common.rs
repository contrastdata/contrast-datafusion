// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Int64Array, new_empty_array, new_null_array,
};
use arrow::compute::{filter_record_batch, prep_null_mask_filter};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::utils::memory::GrowingSize;
use datafusion_common::{Result, internal_err};
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_execution::memory_pool::{MemoryLimit, MemoryPool, MemoryReservation};
use datafusion_expr::{AggregateMetrics, EmitTo, GroupsAccumulator};
use datafusion_physical_expr::GroupsAccumulatorAdapter;
use datafusion_physical_expr::aggregate::AggregateFunctionExpr;
use log::debug;

use crate::PhysicalExpr;
use crate::aggregates::aggregate_argument::AggregateArgument;
use crate::aggregates::group_values::{
    AccumulatorPhase, AggregateAccumulatorMetrics, AggregateArgumentMetrics,
    GroupByMetrics, GroupValues, new_group_values,
};
use crate::aggregates::order::GroupClustering;
use crate::aggregates::{
    AggregateExec, AggregateInputMode, PhysicalGroupBy, aggregate_expressions,
    evaluate_group_by, group_id_array, max_duplicate_ordinal,
};

use super::AggregateTableMetrics;

/// Marker for raw rows -> partial state aggregation.
pub(in crate::aggregates) struct PartialMarker;
/// Marker for raw rows -> final value aggregation.
pub(in crate::aggregates) struct SingleMarker;
/// Marker for partial state -> partial state aggregation.
pub(in crate::aggregates) struct PartialReduceMarker;
/// Marker for raw rows -> partial state conversion without aggregation.
pub(in crate::aggregates) struct PartialSkipMarker;
/// Marker for partial state -> final value aggregation.
pub(in crate::aggregates) struct FinalMarker;

/// Create an accumulator for `agg_expr` -- a [`GroupsAccumulator`] if
/// that is supported by the aggregate, or a
/// [`GroupsAccumulatorAdapter`] if not.
pub(in crate::aggregates) fn create_group_accumulator(
    agg_expr: &Arc<AggregateFunctionExpr>,
    metrics: Arc<dyn AggregateMetrics>,
) -> Result<Box<dyn GroupsAccumulator>> {
    if agg_expr.groups_accumulator_supported() {
        agg_expr.create_groups_accumulator_with_metrics(metrics)
    } else {
        // Note in the log when the slow path is used
        debug!(
            "Creating GroupsAccumulatorAdapter for {}: {agg_expr:?}",
            agg_expr.name()
        );
        let agg_expr = Arc::clone(agg_expr);
        let mut adapter =
            GroupsAccumulatorAdapter::new(move || agg_expr.create_accumulator());
        adapter.set_metrics(metrics);
        Ok(Box::new(adapter))
    }
}

/// Grouped hash table shared by the partial and final paths.
///
/// While building, it consumes input batches and updates group / accumulator
/// state. While outputting, it incrementally drains that state into output
/// batches.
///
/// # Logical and Physical Model
///
/// Logically, this is a hash table that maps { group keys -> accumulator states }
/// For example, `AVG(v) GROUP BY k` stores one entry per `k`, where each
/// entry owns the `sum(v)` and `count(v)` state needed to compute the final
/// average.
///
/// Physically, the group keys and accumulators are backed by [`GroupValues`] and
/// [`GroupsAccumulator`]. Both use columnar storage so aggregation can stay
/// vectorized.
///
/// # Marker Type
/// `AggrMode` selects the aggregate semantics.
///
/// e.g. `AggregateHashTable::<PartialMarker>::new(...)` creates an aggregate hash table
/// for the partial hash aggregate stage, the input schema is raw rows and output
/// schema is intermediate states.
///
/// It is a zero-sized compile-time marker, so each stage keeps its update logic
/// in a separate impl block, to make the behavior difference explicit.
pub(in crate::aggregates) struct AggregateHashTable<AggrMode> {
    /// Grouping and accumulator-specific timing metrics.
    pub(super) group_by_metrics: GroupByMetrics,

    /// Per-aggregate timing metrics for evaluating aggregate arguments.
    pub(super) aggregate_argument_metrics: AggregateArgumentMetrics,

    /// Per-aggregate timing metrics for accumulator operations.
    pub(super) aggregate_accumulator_metrics: Arc<AggregateAccumulatorMetrics>,

    /// Optional internal metrics owned by each aggregate expression.
    pub(super) aggregate_submetrics: Vec<Arc<dyn AggregateMetrics>>,

    /// Raw input schema, used to evaluate expressions and synthesize empty
    /// grouping-set rows.
    pub(super) input_schema: SchemaRef,

    /// Output schema: group columns followed by aggregate state or final values.
    pub(super) output_schema: SchemaRef,

    /// Intermediate-state schema used when memory pressure requires the table
    /// to spill its current state.
    pub(super) state_schema: SchemaRef,

    /// Maximum rows per emitted output batch, from config `batch_size`.
    pub(super) batch_size: usize,

    /// Lifecycle-specific state: building stage / outputting stage.
    pub(super) state: AggregateHashTableState,

    pub(super) _mode: PhantomData<AggrMode>,
}

/// Methods shared by all aggregate hash table modes.
impl<AggrMode> AggregateHashTable<AggrMode> {
    pub(super) fn new_with_filters(
        agg: &AggregateExec,
        partition: usize,
        output_schema: SchemaRef,
        state_schema: SchemaRef,
        batch_size: usize,
        filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
    ) -> Result<Self> {
        if batch_size == 0 {
            return internal_err!("AggregateHashTable requires config batch_size >= 1");
        }

        let input_schema = agg.input().schema();
        let metrics = AggregateTableMetrics::new(agg, partition);
        let aggregate_arguments = aggregate_expressions(
            agg.aggr_expr(),
            &agg.mode,
            agg.group_by().num_group_exprs(),
        )?;
        let accumulators: Vec<_> = agg
            .aggr_expr()
            .iter()
            .zip(aggregate_arguments)
            .zip(filters)
            .zip(metrics.submetrics.iter())
            .map(|(((agg_expr, arguments), filter), submetrics)| {
                let accumulator =
                    create_group_accumulator(agg_expr, Arc::clone(submetrics))?;
                Ok(HashAggregateAccumulator::new(
                    Arc::clone(agg_expr),
                    arguments,
                    filter,
                    accumulator,
                    Arc::clone(submetrics),
                ))
            })
            .collect::<Result<_>>()?;

        let group_schema = agg.group_by().group_schema(&input_schema)?;
        let count_rows = agg.mode.input_mode() == AggregateInputMode::Raw
            && agg.group_by().is_single()
            && !agg.group_by().has_grouping_set()
            && group_schema.fields().len() == 1
            && matches!(
                group_schema.field(0).data_type(),
                DataType::Utf8View | DataType::BinaryView
            )
            && accumulators.len() == 1
            && accumulators[0].accumulator.supports_grouped_row_counts()
            && accumulators[0].filter.is_none()
            && accumulators[0].arguments.len() == 1;
        let group_values = new_group_values(group_schema, &GroupClustering::None)?;

        Ok(Self {
            group_by_metrics: metrics.group_by,
            aggregate_argument_metrics: metrics.aggregate_arguments,
            aggregate_accumulator_metrics: metrics.accumulator,
            aggregate_submetrics: metrics.submetrics,
            input_schema,
            output_schema,
            state_schema,
            batch_size,
            state: AggregateHashTableState::Building(AggregateHashTableBuffer {
                group_by: Arc::clone(agg.group_by()),
                group_values,
                batch_group_indices: Default::default(),
                batch_group_counts: Default::default(),
                count_rows,
                accumulators,
            }),
            _mode: PhantomData,
        })
    }

    /// See comments in [`EvaluatedAggregateBatch`]
    pub(super) fn evaluate_batch(
        &mut self,
        batch: &RecordBatch,
    ) -> Result<EvaluatedAggregateBatch> {
        let state = self.state.building_mut();
        // Outer vec: one per grouping set; inner vec: group-by expressions.
        let grouping_set_args = self
            .group_by_metrics
            .time_group_key_preparation(|| evaluate_group_by(&state.group_by, batch))?;

        // The evaluated args for each accumulator.
        let accumulator_args = self.group_by_metrics.time_aggregate_arguments(|| {
            state
                .accumulators
                .iter_mut()
                .enumerate()
                .map(|(idx, acc)| {
                    self.aggregate_argument_metrics
                        .time(idx, || acc.evaluate_compacted_args(batch))
                })
                .collect::<Result<Vec<_>>>()
        })?;

        Ok(EvaluatedAggregateBatch {
            grouping_set_args,
            accumulator_args,
        })
    }

    /// Aggregates one input batch after selecting the mode-specific accumulator
    /// operation.
    ///
    /// Each aggregation mode chooses a different `aggregate_fn` according to its
    /// semantics. For example, partial aggregation takes raw inputs, and update them
    /// into stored partial states, so [`GroupsAccumulator::update_batch`] is used.
    pub(super) fn aggregate_batch_inner<const RAW: bool>(
        &mut self,
        batch: &RecordBatch,
        aggregate_fn: AggregateBatchFn,
        accumulator_phase: AccumulatorPhase,
    ) -> Result<()> {
        let evaluated_batch = self.evaluate_batch(batch)?;
        let accumulator_metrics = Arc::clone(&self.aggregate_accumulator_metrics);
        let group_by_metrics = self.group_by_metrics.clone();
        let state = self.state.building_mut();

        for group_values in &evaluated_batch.grouping_set_args {
            let counted = RAW
                && state.count_rows
                && evaluated_batch.accumulator_args[0].arguments[0].logical_null_count()
                    == 0;
            let compact = group_by_metrics.time_group_key_preparation(|| {
                if counted {
                    state.group_values.intern_counted(
                        group_values,
                        &mut state.batch_group_indices,
                        &mut state.batch_group_counts,
                    )
                } else {
                    state
                        .group_values
                        .intern(group_values, &mut state.batch_group_indices)
                        .map(|()| false)
                }
            })?;

            // Register groups from the full input. Each filtered aggregate compacts
            // this row-aligned vector independently immediately before its update.
            let group_indices = &state.batch_group_indices;
            let total_num_groups = state.group_values.len();

            if compact {
                // One row per distinct key with its row count: merge the counts.
                let counts = Arc::new(Int64Array::from(state.batch_group_counts.clone()));
                group_by_metrics.time_aggregation(|| {
                    accumulator_metrics.time(0, accumulator_phase, || {
                        state.accumulators[0].accumulator.merge_batch(
                            &[counts],
                            group_indices,
                            total_num_groups,
                        )
                    })
                })?;
                continue;
            }

            group_by_metrics.time_aggregation(|| {
                for (idx, (acc, values)) in state
                    .accumulators
                    .iter_mut()
                    .zip(evaluated_batch.accumulator_args.iter())
                    .enumerate()
                {
                    accumulator_metrics.time(idx, accumulator_phase, || {
                        aggregate_fn(acc, values, group_indices, total_num_groups)
                    })?;
                }
                Ok::<(), datafusion_common::DataFusionError>(())
            })?;
        }

        Ok(())
    }

    /// Materializes the full output once, then returns it downstream incrementally
    /// by slicing it into `batch_size` chunks.
    ///
    /// Each aggregation mode chooses a different `materialize_accumulator_fn`
    /// according to its semantics. For example, partial aggregation emits
    /// partial states to feed the final stage, so it uses [`GroupsAccumulator::state`].
    ///
    /// This is a temporary solution until blocked state management is implemented:
    /// Issue: <https://github.com/apache/datafusion/issues/7065>
    pub(super) fn next_output_batch_inner(
        &mut self,
        materialize_accumulator_fn: MaterializeAccumulatorFn,
        accumulator_phase: AccumulatorPhase,
    ) -> Result<Option<RecordBatch>> {
        let output_schema = Arc::clone(&self.output_schema);
        let batch_size = self.batch_size;
        let accumulator_metrics = Arc::clone(&self.aggregate_accumulator_metrics);

        let mut output =
            match std::mem::replace(&mut self.state, AggregateHashTableState::Done) {
                AggregateHashTableState::Outputting(mut state) => {
                    if state.group_values.is_empty() {
                        return Ok(None);
                    }

                    // Accumulator output consumes internal state. Materialize all
                    // groups once, then slice the materialized batch on later polls.
                    let emit_to = EmitTo::All;
                    let columns = self.group_by_metrics.time_emitting(|| {
                        let mut columns = state.group_values.emit(emit_to)?;
                        for (idx, acc) in state.accumulators.iter_mut().enumerate() {
                            columns.extend(accumulator_metrics.time(
                                idx,
                                accumulator_phase,
                                || materialize_accumulator_fn(acc, emit_to),
                            )?);
                        }
                        Ok::<_, datafusion_common::DataFusionError>(columns)
                    })?;

                    let batch = RecordBatch::try_new(output_schema, columns)?;
                    debug_assert!(batch.num_rows() > 0);
                    MaterializedAggregateOutput::new(batch)
                }
                AggregateHashTableState::OutputtingMaterialized(output) => output,
                AggregateHashTableState::Done => return Ok(None),
                AggregateHashTableState::Building(_) => {
                    return internal_err!(
                        "next_output_batch must be called in the outputting state"
                    );
                }
            };

        let batch = output.next_batch(batch_size);
        if output.is_exhausted() {
            self.state = AggregateHashTableState::Done;
        } else {
            self.state = AggregateHashTableState::OutputtingMaterialized(output);
        }
        Ok(batch)
    }

    pub(in crate::aggregates) fn memory_size(&self) -> usize {
        match &self.state {
            AggregateHashTableState::Building(state)
            | AggregateHashTableState::Outputting(state) => {
                let acc = state
                    .accumulators
                    .iter()
                    .map(|acc| acc.accumulator.size())
                    .sum::<usize>();

                acc + state.group_values.size()
                    + state.batch_group_indices.allocated_size()
                    + state.batch_group_counts.allocated_size()
            }
            AggregateHashTableState::OutputtingMaterialized(output) => {
                output.memory_size()
            }
            AggregateHashTableState::Done => 0,
        }
    }

    /// The most memory the table holds while it aggregates its next input batch,
    /// taken to have `num_rows` rows or the configured batch size if more: what
    /// to reserve before the batch may grow the table.
    pub(in crate::aggregates) fn memory_size_for_next_batch(
        &self,
        num_rows: usize,
    ) -> usize {
        let AggregateHashTableState::Building(state) = &self.state else {
            return self.memory_size();
        };
        let num_rows = num_rows.max(self.batch_size);
        // A table of fewer groups than the batch has rows grows over it by about
        // as much as the batch, which is not reserved either, and has little to
        // spill or emit first.
        if state.group_values.len() < num_rows {
            return self.memory_size();
        }
        // Each grouping set interns every row.
        let interned = num_rows.saturating_mul(state.group_by.groups().len());
        let groups = state.group_values.len().saturating_add(interned);
        let acc = state
            .accumulators
            .iter()
            .map(|acc| acc.accumulator.size_for_groups(groups))
            .sum::<GrowingSize>();
        let counts = if state.count_rows {
            GrowingSize::of_buffer(
                state.batch_group_counts.capacity(),
                num_rows,
                size_of::<i64>(),
            ) + num_rows * size_of::<i64>()
        } else {
            GrowingSize::default()
        };
        // The groups are interned, then each accumulator updates them.
        let size = state.group_values.size_to_intern(interned)
            + acc
            + GrowingSize::of_buffer(
                state.batch_group_indices.capacity(),
                num_rows,
                size_of::<usize>(),
            )
            + counts;
        size.peak()
    }

    /// Allocates the groups an earlier run of `agg` reached ahead, once
    /// `reservation` grew by the memory that takes, before the table
    /// aggregates its input; if it may not grow, the table grows as it goes.
    ///
    /// The tables of all the plan's partitions take at most half of what
    /// `pool` allows ahead, as ClickHouse bounds the groups it allocates ahead
    /// for all the tables of an aggregation together
    /// (`max_size_to_preallocate_for_aggregation`). The pool's memory goes to
    /// other operators and queries too: a table near its share would hold it
    /// before the rows that fill it arrive, while what they need waits. Such a
    /// table grows as it fills instead.
    pub(in crate::aggregates) fn reserve_expected_groups(
        &mut self,
        agg: &AggregateExec,
        pool: &dyn MemoryPool,
        reservation: &MemoryReservation,
    ) {
        let Some(groups) = agg.group_counts.expected(agg) else {
            return;
        };
        let group_values = &mut self.state.building_mut().group_values;
        let size = group_values.size_to_reserve(groups);
        let fits = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => {
                let partitions = agg.cache.output_partitioning().partition_count().max(1);
                size.saturating_mul(partitions) <= limit / 2
            }
            MemoryLimit::Infinite | MemoryLimit::Unknown => true,
        };
        if size == 0 || !fits || reservation.try_grow_optional(size).is_err() {
            return;
        }
        group_values.reserve_groups(groups);
    }

    /// Returns the number of distinct groups accumulated so far.
    pub(in crate::aggregates) fn building_group_count(&self) -> usize {
        self.state.building().group_values.len()
    }

    /// Has the groups hold equal values of a key column once if that takes much less memory;
    /// `reservation` grows ahead by what it needs meanwhile. Returns whether the table shrank.
    pub(in crate::aggregates) fn share_repeated_values(
        &mut self,
        reservation: &MemoryReservation,
    ) -> bool {
        let group_values = &mut self.state.building_mut().group_values;
        let shared = group_values
            .share_repeated(&mut |bytes| reservation.try_grow_ahead(bytes).is_ok());
        reservation.backed(usize::MAX);
        shared
    }

    /// Takes every intermediate aggregate state and resets the table so it can
    /// continue accumulating raw input.
    ///
    /// Unlike normal single aggregation output, this materializes intermediate
    /// states rather than final values. The states can therefore be merged after
    /// spilling without finalizing the same group more than once.
    pub(in crate::aggregates) fn take_state_batch(
        &mut self,
    ) -> Result<Option<RecordBatch>> {
        let state_schema = Arc::clone(&self.state_schema);
        let accumulator_metrics = Arc::clone(&self.aggregate_accumulator_metrics);
        let group_by_metrics = self.group_by_metrics.clone();
        let state = self.state.building_mut();
        if state.group_values.is_empty() {
            return Ok(None);
        }

        let output = group_by_metrics.time_emitting(|| {
            let mut output = state.group_values.emit(EmitTo::All)?;
            for (idx, acc) in state.accumulators.iter_mut().enumerate() {
                output.extend(accumulator_metrics.time(
                    idx,
                    AccumulatorPhase::State,
                    || acc.state(EmitTo::All),
                )?);
            }
            Ok::<_, datafusion_common::DataFusionError>(output)
        })?;

        let batch = RecordBatch::try_new(state_schema, output)?;
        debug_assert!(batch.num_rows() > 0);

        // `emit(EmitTo::All)` resets accumulator state. Explicitly shrink the
        // key/index buffers and accumulator scratch too so the memory
        // reservation can be released before the batch is sorted for spilling.
        state.group_values.clear_shrink(0);
        state.batch_group_indices.clear();
        state.batch_group_indices.shrink_to_fit();
        for acc in &mut state.accumulators {
            acc.shrink_to_fit();
        }
        state.batch_group_counts.clear();
        state.batch_group_counts.shrink_to_fit();

        Ok(Some(batch))
    }

    pub(in crate::aggregates) fn is_building(&self) -> bool {
        matches!(self.state, AggregateHashTableState::Building(_))
    }

    pub(super) fn start_outputting(&mut self) {
        let AggregateHashTableState::Building(mut state) =
            std::mem::replace(&mut self.state, AggregateHashTableState::Done)
        else {
            unreachable!("hash aggregate table is not building")
        };

        state.batch_group_indices = Vec::new();
        state.batch_group_counts = Vec::new();
        self.state = AggregateHashTableState::Outputting(state);
    }

    /// Creates the required empty grouping-set rows when the input is empty.
    ///
    /// For example, this query must still produce one grand-total group even if
    /// `t` has no rows:
    ///
    /// ```sql
    /// SELECT COUNT(v)
    /// FROM t
    /// GROUP BY GROUPING SETS (());
    /// ```
    ///
    /// Accumulators receive zero argument rows and zero group IDs, together with the
    /// full registered group count, so they produce the same state as empty input.
    ///
    /// Only the raw-input tables (partial and single aggregation) call this
    /// method: grouping sets are expanded while consuming raw rows, so the
    /// state-input stages (final and partial-reduce aggregation) receive the
    /// already expanded keys as plain group columns (see
    /// [`PhysicalGroupBy::as_final`]) and never own a grouping set.
    pub(super) fn init_empty_grouping_sets(&mut self) -> Result<()> {
        let group_by_metrics = self.group_by_metrics.clone();
        let state = self.state.building_mut();
        if !state.group_by.has_grouping_set() || !state.group_values.is_empty() {
            return Ok(());
        }

        let accumulator_metrics = Arc::clone(&self.aggregate_accumulator_metrics);
        let any_interned = group_by_metrics.time_group_key_preparation(|| {
            let max_ordinal = max_duplicate_ordinal(state.group_by.groups());
            let mut ordinals: HashMap<&[bool], usize> =
                HashMap::with_capacity(state.group_by.groups().len());
            let group_schema = state.group_by.group_schema(&self.input_schema)?;
            let n_expr = state.group_by.expr().len();
            let mut any_interned = false;

            for group in state.group_by.groups() {
                let ordinal = {
                    let entry = ordinals.entry(group.as_slice()).or_insert(0);
                    let ordinal = *entry;
                    *entry += 1;
                    ordinal
                };

                if !group.iter().all(|&is_null| is_null) {
                    continue;
                }

                let mut cols: Vec<ArrayRef> = group_schema
                    .fields()
                    .iter()
                    .take(n_expr)
                    .map(|field| new_null_array(field.data_type(), 1))
                    .collect();
                cols.push(group_id_array(group, ordinal, max_ordinal, 1)?);

                state
                    .group_values
                    .intern(&cols, &mut state.batch_group_indices)?;
                any_interned = true;
            }
            Ok::<_, datafusion_common::DataFusionError>(any_interned)
        })?;

        if any_interned {
            let total_groups = state.group_values.len();
            let values = state
                .accumulators
                .iter()
                .map(|acc| {
                    Ok(CompactedAccumulatorArgs {
                        arguments: acc.null_arguments(&self.input_schema, 0)?,
                        selection: None,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            group_by_metrics.time_aggregation(|| {
                for (idx, (acc, values)) in
                    state.accumulators.iter_mut().zip(values.iter()).enumerate()
                {
                    accumulator_metrics.time(idx, AccumulatorPhase::Update, || {
                        acc.update_batch(values, &[], total_groups)
                    })?;
                }
                Ok::<(), datafusion_common::DataFusionError>(())
            })?;
        }

        Ok(())
    }
}

/// State and argument information for a single Aggregate
///
/// For example, for `SELECT COUNT(x), SUM(y WHERE z > 10) ...`  there would be two
/// `HashAggregateAccumulator`, one each for `COUNT(x)` and `SUM(y WHERE z > 10)`
pub(super) struct HashAggregateAccumulator {
    /// Aggregate expression used to create a fresh accumulator for related
    /// hash tables, such as the partial-skip table.
    aggregate_expr: Arc<AggregateFunctionExpr>,

    /// Arguments to pass to this accumulator.
    ///
    /// Example: `CORR(x, y)` stores two arguments here, while `SUM(x)` stores one.
    arguments: Vec<AggregateArgument>,

    /// Optional `FILTER` expression for this accumulator.
    ///
    /// Example: `SUM(x) FILTER (WHERE x > 10)` stores the `x > 10` predicate.
    filter: Option<Arc<dyn PhysicalExpr>>,

    /// Accumulator state for all groups for one aggregate expression.
    accumulator: Box<dyn GroupsAccumulator>,

    /// Optional internal metrics owned by this aggregate expression.
    submetrics: Arc<dyn AggregateMetrics>,
}

pub(super) type AggregateAccumulator = HashAggregateAccumulator;

/// Function used by [`AggregateHashTable::aggregate_batch_inner`] to update one
/// accumulator with one evaluated input batch.
///
/// Arguments:
/// * accumulator to update.
/// * accumulator's compacted arguments and optional row-aligned selection.
/// * one group index per input row, mapping each row to its interned group.
/// * total number of groups currently interned in that buffer, including newly
///   interned groups.
pub(super) type AggregateBatchFn = fn(
    &mut AggregateAccumulator,
    &CompactedAccumulatorArgs,
    &[usize],
    usize,
) -> Result<()>;

/// Function used by [`AggregateHashTable::next_output_batch_inner`] to
/// materialize one accumulator's output columns.
///
/// Arguments:
/// * accumulator to materialize.
/// * group range to emit from the accumulator.
pub(super) type MaterializeAccumulatorFn =
    fn(&mut AggregateAccumulator, EmitTo) -> Result<Vec<ArrayRef>>;

/// Aggregate arguments compacted according to one aggregate's `FILTER`.
pub(super) struct CompactedAccumulatorArgs {
    /// Argument arrays containing only selected rows. Some aggregate functions take
    /// multiple arguments.
    pub(super) arguments: Vec<ArrayRef>,
    /// Original row-aligned selection used only to compact the matching group IDs.
    pub(super) selection: Option<BooleanArray>,
}

/// Evaluated aggregate arguments that preserve one output row per input row.
pub(super) struct RowAlignedAccumulatorArgs {
    /// Row-aligned argument arrays. Rejected rows are represented as nulls.
    pub(super) arguments: Vec<ArrayRef>,
    /// Original row-aligned filter passed through to state conversion.
    pub(super) filter: Option<BooleanArray>,
}

/// Evaluated all group by keys and accumulator args.
///
/// e.g., `select k+1, sum(v*v) from t group by (k+1)`, this function evaluates
/// `k+1`, `v*v`
pub(super) struct EvaluatedAggregateBatch {
    /// One entry per grouping set; each entry contains all evaluated group key
    /// arrays for the current input batch.
    pub(super) grouping_set_args: Vec<Vec<ArrayRef>>,

    /// Compacted arguments and selections, one entry per aggregate expression.
    pub(super) accumulator_args: Vec<CompactedAccumulatorArgs>,
}

/// Buffer for the aggregate hash table's group keys and accumulator states.
///
/// It accumulates input during aggregation and emits final results during the
/// outputting stage.
///
/// [`GroupValues`] stores the physical group-key layout, while
/// [`GroupsAccumulator`] stores per-group aggregate state.
pub(super) struct AggregateHashTableBuffer {
    /// GROUP BY expressions evaluated for each input batch.
    pub(super) group_by: Arc<PhysicalGroupBy>,

    /// Interned group keys. Accumulator state is stored separately by group index.
    pub(super) group_values: Box<dyn GroupValues>,

    /// Group index for each row in the current input batch.
    ///
    /// Each value indexes into `group_values`, and the same index is used by every
    /// accumulator to update that group's aggregate state.
    pub(super) batch_group_indices: Vec<usize>,
    pub(super) batch_group_counts: Vec<i64>,
    pub(super) count_rows: bool,

    /// One item per aggregate expression.
    ///
    /// Example: `COUNT(x), SUM(y)` creates two items. Each item owns the input
    /// expressions, optional filter, and accumulator state for all groups.
    pub(super) accumulators: Vec<HashAggregateAccumulator>,
}

pub(super) enum AggregateHashTableState {
    /// Accumulating input rows into group keys and aggregate state.
    Building(AggregateHashTableBuffer),
    /// Emitting results directly from group keys and aggregate state.
    Outputting(AggregateHashTableBuffer),
    /// Materialize all the output results, and then incrementally output in the `OutputtingMaterialized` state.
    ///
    /// Note this is a temporary solution until the `GroupValues` issue is solved:
    /// Issue: <https://github.com/apache/datafusion/issues/23178>
    OutputtingMaterialized(MaterializedAggregateOutput),
    Done,
}

/// Fully evaluated aggregate output and the next row offset to emit.
///
/// Final aggregate evaluation consumes accumulator state, and partial terminal
/// output should not repeatedly renumber group values with `EmitTo::First`.
/// Materialize once and then slice to honor `batch_size` across output polls.
pub(super) struct MaterializedAggregateOutput {
    batch: RecordBatch,
    offset: usize,
}

impl MaterializedAggregateOutput {
    pub(super) fn new(batch: RecordBatch) -> Self {
        Self { batch, offset: 0 }
    }

    pub(super) fn next_batch(&mut self, batch_size: usize) -> Option<RecordBatch> {
        debug_assert!(batch_size > 0);
        if self.is_exhausted() {
            return None;
        }

        let length = batch_size.min(self.batch.num_rows() - self.offset);
        let batch = self.batch.slice(self.offset, length);
        self.offset += length;
        Some(batch)
    }

    pub(super) fn is_exhausted(&self) -> bool {
        self.offset >= self.batch.num_rows()
    }

    pub(super) fn memory_size(&self) -> usize {
        self.batch.get_array_memory_size()
    }
}

/// Compacts row-aligned group indices using an aggregate filter.
///
/// Returns `None` when every row is selected so callers can reuse the input
/// slice without allocating. At high selectivity, copying contiguous selected
/// ranges avoids branching once per row.
fn compact_group_indices(
    group_indices: &[usize],
    filter: &BooleanArray,
) -> Option<Vec<usize>> {
    debug_assert_eq!(group_indices.len(), filter.len());

    let filter = match filter.null_count() {
        0 => Cow::Borrowed(filter),
        _ => Cow::Owned(prep_null_mask_filter(filter)),
    };
    let mask = filter.values();
    let selected_rows = mask.count_set_bits();

    if selected_rows == group_indices.len() {
        return None;
    }

    let mut compacted = Vec::with_capacity(selected_rows);
    // Match scatter's strategy: above 80% selectivity, copy contiguous ranges.
    if selected_rows * 5 > group_indices.len() * 4 {
        for (start, end) in mask.set_slices() {
            compacted.extend_from_slice(&group_indices[start..end]);
        }
    } else {
        compacted.extend(mask.set_indices().map(|index| group_indices[index]));
    }
    debug_assert_eq!(compacted.len(), selected_rows);

    Some(compacted)
}

impl HashAggregateAccumulator {
    pub(super) fn new(
        aggregate_expr: Arc<AggregateFunctionExpr>,
        arguments: Vec<Arc<dyn PhysicalExpr>>,
        filter: Option<Arc<dyn PhysicalExpr>>,
        accumulator: Box<dyn GroupsAccumulator>,
        submetrics: Arc<dyn AggregateMetrics>,
    ) -> Self {
        Self {
            aggregate_expr,
            arguments: arguments.into_iter().map(AggregateArgument::new).collect(),
            filter,
            accumulator,
            submetrics,
        }
    }

    /// Construct a new accumulator with the same definition, but with empty internal
    /// state buffers (empty [`GroupsAccumulator`]).
    pub(super) fn empty_like(&self) -> Result<Self> {
        let accumulator =
            create_group_accumulator(&self.aggregate_expr, Arc::clone(&self.submetrics))?;
        Ok(Self::new(
            Arc::clone(&self.aggregate_expr),
            self.arguments
                .iter()
                .map(|argument| Arc::clone(argument.expr()))
                .collect(),
            self.filter.clone(),
            accumulator,
            Arc::clone(&self.submetrics),
        ))
    }

    /// Evaluate aggregate arguments and filter for one input batch.
    ///
    /// For example, `AVG(2 / x) FILTER (WHERE x > 0)` evaluates `x > 0`
    /// first, then evaluates `2 / x` against a compact batch containing only
    /// selected rows. Filtered rows won't trigger errors such as divide by zero.
    ///
    /// Before updating [`GroupsAccumulator`], the retained selection is used to
    /// compact the matching group IDs and is not passed through.
    pub(super) fn evaluate_compacted_args(
        &mut self,
        batch: &RecordBatch,
    ) -> Result<CompactedAccumulatorArgs> {
        let selection = self.evaluate_filter(batch)?;
        let selected_rows = selection.as_ref().map(|selection| selection.true_count());
        let filtered_batch = match (selection.as_ref(), selected_rows) {
            (Some(selection), Some(selected_rows))
                if selected_rows > 0 && selected_rows < batch.num_rows() =>
            {
                Some(filter_record_batch(batch, selection)?)
            }
            _ => None,
        };
        let argument_batch = match selected_rows {
            None => Some(batch),
            Some(0) => None,
            Some(selected_rows) if selected_rows == batch.num_rows() => Some(batch),
            Some(_) => filtered_batch.as_ref(),
        };
        let arguments = self
            .arguments
            .iter_mut()
            .map(|argument| {
                if let Some(argument_batch) = argument_batch {
                    argument.evaluate(argument_batch)
                } else {
                    let data_type =
                        argument.expr().data_type(batch.schema_ref().as_ref())?;
                    Ok(new_empty_array(&data_type))
                }
            })
            .collect::<Result<_>>()?;

        Ok(CompactedAccumulatorArgs {
            arguments,
            selection,
        })
    }

    /// Evaluates selected arguments while preserving the input batch row count.
    ///
    /// Skip-partial conversion produces one state row per input row, so rejected
    /// rows remain as null argument values and the filter is passed to
    /// [`GroupsAccumulator::convert_to_state`].
    pub(super) fn evaluate_row_aligned_args(
        &mut self,
        batch: &RecordBatch,
    ) -> Result<RowAlignedAccumulatorArgs> {
        let filter = self.evaluate_filter(batch)?;
        let selection = filter.as_ref();
        let arguments = self
            .arguments
            .iter_mut()
            .map(|argument| match selection {
                Some(selection) => argument.evaluate_selection(batch, selection),
                None => argument.evaluate(batch),
            })
            .collect::<Result<_>>()?;

        Ok(RowAlignedAccumulatorArgs { arguments, filter })
    }

    fn evaluate_filter(&self, batch: &RecordBatch) -> Result<Option<BooleanArray>> {
        self.filter
            .as_ref()
            .map(|filter| {
                filter
                    .evaluate(batch)
                    .and_then(|value| value.into_array(batch.num_rows()))
                    .map(|filter| filter.as_boolean().clone())
            })
            .transpose()
    }

    pub(super) fn size(&self) -> usize {
        self.accumulator.size()
    }

    /// See [`GroupsAccumulator::shrink_to_fit`].
    pub(super) fn shrink_to_fit(&mut self) {
        self.accumulator.shrink_to_fit();
    }

    pub(super) fn size_for_merge(&self, total_num_groups: usize) -> GrowingSize {
        self.accumulator.size_for_merge(total_num_groups)
    }

    pub(super) fn update_batch(
        &mut self,
        values: &CompactedAccumulatorArgs,
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        let filtered_group_indices = values
            .selection
            .as_ref()
            .and_then(|selection| compact_group_indices(group_indices, selection));
        let group_indices = filtered_group_indices.as_deref().unwrap_or(group_indices);
        self.accumulator.update_batch(
            &values.arguments,
            group_indices,
            None,
            total_num_groups,
        )
    }

    pub(super) fn merge_batch(
        &mut self,
        values: &CompactedAccumulatorArgs,
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        debug_assert!(values.selection.is_none());
        self.accumulator
            .merge_batch(&values.arguments, group_indices, total_num_groups)
    }

    /// Evaluating final aggregate results according to `EmitTo`, and reset inner
    /// states. (e.g. after `evaluate(EmitTo::All)`, it returns all accumulated groups
    /// , and clear the inner buffers)
    pub(super) fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        self.accumulator.evaluate(emit_to)
    }

    pub(super) fn evaluate_to_columns(
        &mut self,
        emit_to: EmitTo,
    ) -> Result<Vec<ArrayRef>> {
        Ok(vec![self.evaluate(emit_to)?])
    }

    /// Evaluating partial aggregate results according to `EmitTo`, and reset inner
    /// states. (e.g. after `state(EmitTo::All)`, it returns all accumulated groups
    /// , and clear the inner buffers)
    pub(super) fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.accumulator.state(emit_to)
    }

    /// Converts evaluated row-aligned arguments directly to partial state.
    pub(super) fn convert_to_state(
        &self,
        values: &RowAlignedAccumulatorArgs,
    ) -> Result<Vec<ArrayRef>> {
        self.accumulator
            .convert_to_state(&values.arguments, values.filter.as_ref())
    }

    pub(super) fn null_arguments(
        &self,
        input_schema: &SchemaRef,
        num_rows: usize,
    ) -> Result<Vec<ArrayRef>> {
        self.arguments
            .iter()
            .map(|argument| {
                let data_type = argument.expr().data_type(input_schema)?;
                Ok(new_null_array(&data_type, num_rows))
            })
            .collect()
    }
}

impl AggregateHashTableState {
    pub(super) fn building(&self) -> &AggregateHashTableBuffer {
        let Self::Building(state) = self else {
            unreachable!("hash aggregate table is not building")
        };
        state
    }

    pub(super) fn building_mut(&mut self) -> &mut AggregateHashTableBuffer {
        let Self::Building(state) = self else {
            unreachable!("hash aggregate table is not building")
        };
        state
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Array, BooleanArray, Decimal128Array, Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_functions_aggregate::average::avg_udaf;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::sum::sum_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::Column;

    use super::*;
    use crate::aggregates::AggregateMode;
    use crate::aggregates::group_values::aggregate_sub_metrics;
    use crate::expressions::col;
    use crate::metrics::ExecutionPlanMetricsSet;
    use crate::test::TestMemoryExec;

    #[test]
    fn compact_count_growth_is_reserved_before_the_first_eligible_batch() -> Result<()> {
        use arrow::array::StringViewArray;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, false),
            Field::new("v", DataType::Int32, true),
        ]));
        let aggregates = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("n")
                .build()?,
        )];
        let agg = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]),
            aggregates,
            vec![None],
            TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
            Arc::clone(&schema),
        )?;
        let mut table = AggregateHashTable::<PartialMarker>::new(
            &agg,
            0,
            Arc::clone(&agg.schema),
            512,
        )?;
        for range in [0..4096, 4096..4097] {
            let len = range.len();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from_iter_values(
                        range.map(|i| format!("k{i}")),
                    )),
                    Arc::new(Int32Array::new_null(len)),
                ],
            )?;
            table.aggregate_batch(&batch)?;
        }
        assert_eq!(table.state.building().batch_group_counts.capacity(), 0);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringViewArray::from_iter_values(
                    (0..512).map(|i| ["k0", "k1", "k2", "k3"][i % 4]),
                )),
                Arc::new(Int32Array::from_value(1, 512)),
            ],
        )?;
        let reserved = table.memory_size_for_next_batch(batch.num_rows());
        table.aggregate_batch(&batch)?;
        assert_eq!(table.state.building().batch_group_counts, [128; 4]);
        assert!(table.memory_size() <= reserved);
        Ok(())
    }

    #[test]
    fn compact_count_states_survive_emission_reset_and_final_merge() -> Result<()> {
        use arrow::array::StringViewArray;
        use arrow::compute::concat_batches;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let aggregates = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("n")
                .build()?,
        )];
        let group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let partial = AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None],
            TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
            Arc::clone(&schema),
        )?;
        let mut table = AggregateHashTable::<PartialMarker>::new(
            &partial,
            0,
            Arc::clone(&partial.schema),
            512,
        )?;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from_iter_values(
                    (0..512).map(|i| if i % 2 == 0 { "x" } else { "y" }),
                )),
                Arc::new(Int32Array::from_value(1, 512)),
            ],
        )?;
        let mut states = Vec::new();
        for repeats in [1, 2] {
            for _ in 0..repeats {
                table.aggregate_batch(&batch)?;
            }
            assert_eq!(table.state.building().batch_group_indices.len(), 2);
            assert_eq!(table.state.building().batch_group_counts, [256, 256]);
            states.push(table.take_state_batch()?.unwrap());
            assert_eq!(table.state.building().batch_group_counts.capacity(), 0);
            assert_eq!(table.building_group_count(), 0);
        }
        let combined = concat_batches(&partial.schema, &states)?;
        let final_agg = AggregateExec::try_new(
            AggregateMode::Final,
            group_by,
            aggregates,
            vec![None],
            TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&partial.schema), None)?,
            schema,
        )?;
        let mut merged = AggregateHashTable::<FinalMarker>::new(
            &final_agg,
            0,
            Arc::clone(&final_agg.schema),
            512,
        )?;
        merged.aggregate_batch(&combined)?;
        assert!(merged.state.building().batch_group_counts.is_empty());
        merged.start_outputting();
        let result = merged.next_output_batch()?.unwrap();
        let counts = result
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(counts.values().as_ref(), &[768, 768]);
        assert!(merged.next_output_batch()?.is_none());
        Ok(())
    }

    #[test]
    fn compact_group_indices_uses_filter_bitmap() {
        let group_indices = (0..10).collect::<Vec<_>>();
        let all_true = BooleanArray::from(vec![true; 10]);
        assert_eq!(compact_group_indices(&group_indices, &all_true), None);

        let high_selectivity =
            BooleanArray::from((0..10).map(|index| index != 4).collect::<Vec<_>>());
        assert_eq!(
            compact_group_indices(&group_indices, &high_selectivity),
            Some(vec![0, 1, 2, 3, 5, 6, 7, 8, 9])
        );

        let with_nulls =
            BooleanArray::from(vec![Some(true), None, Some(false), Some(true), None]);
        assert_eq!(
            compact_group_indices(&group_indices[..5], &with_nulls),
            Some(vec![0, 3])
        );
    }

    #[test]
    fn memory_for_next_batch_covers_the_table_after_it() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Decimal128(15, 2), true),
        ]));
        let aggregates = [sum_udaf(), count_udaf(), avg_udaf()]
            .into_iter()
            .map(|udaf| {
                let name = udaf.name().to_string();
                AggregateExprBuilder::new(udaf, vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias(name)
                    .build()
                    .map(Arc::new)
            })
            .collect::<Result<Vec<_>>>()?;
        let agg = AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]),
            aggregates,
            vec![None; 3],
            TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
            Arc::clone(&schema),
        )?;
        let mut table = AggregateHashTable::<SingleMarker>::new(
            &agg,
            0,
            Arc::clone(&agg.schema),
            Arc::clone(&agg.schema),
            1000,
        )?;
        for start in (0..200_000).step_by(1000) {
            // Keys too far apart for a dense index, each a new group.
            let keys =
                Int64Array::from_iter_values((start..start + 1000).map(|k| k * 7919));
            let values = Decimal128Array::from_iter(
                (start..start + 1000).map(|v| (v % 3 > 0).then_some(i128::from(v))),
            )
            .with_precision_and_scale(15, 2)?;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(keys), Arc::new(values)],
            )?;
            // A table smaller than a batch reserves only what it holds.
            let reserved = table.memory_size_for_next_batch(batch.num_rows());
            let small = table.building_group_count() < batch.num_rows();
            table.aggregate_batch(&batch)?;
            assert!(
                small || table.memory_size() <= reserved,
                "at {start} groups"
            );
        }
        Ok(())
    }

    #[test]
    fn materialized_aggregate_output_slices_batches_until_exhausted() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "group_col",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5]))],
        )?;
        let mut output = MaterializedAggregateOutput::new(batch);

        assert_eq!(int32_values(&output.next_batch(2).unwrap(), 0), vec![1, 2]);
        assert_eq!(int32_values(&output.next_batch(2).unwrap(), 0), vec![3, 4]);
        assert_eq!(int32_values(&output.next_batch(2).unwrap(), 0), vec![5]);
        assert!(output.next_batch(2).is_none());
        assert!(output.is_exhausted());

        Ok(())
    }

    #[test]
    fn convert_to_state_preserves_rows_and_metrics() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int64, false),
            Field::new("include", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(BooleanArray::from(vec![true, false, true, false])),
            ],
        )?;
        let metrics = ExecutionPlanMetricsSet::new();
        let submetrics = aggregate_sub_metrics(&metrics, 0, ["SUM(value)"])
            .pop()
            .expect("one aggregate submetric factory");
        let mut accumulator = sum_accumulator(&schema, "include", 1, submetrics)?;
        let group_by_metrics = GroupByMetrics::new(&metrics, 0);
        let argument_metrics = AggregateArgumentMetrics::new(&metrics, 0, ["SUM(value)"]);
        let accumulator_metrics = AggregateAccumulatorMetrics::new(
            &metrics,
            0,
            ["SUM(value)"],
            &[AccumulatorPhase::ConvertToState],
        );

        let values = group_by_metrics.time_aggregate_arguments(|| {
            argument_metrics.time(0, || accumulator.evaluate_row_aligned_args(&batch))
        })?;
        let state =
            accumulator_metrics.time(0, AccumulatorPhase::ConvertToState, || {
                accumulator.convert_to_state(&values)
            })?;

        assert_eq!(
            int64_options(&state[0]),
            vec![Some(10), None, Some(30), None]
        );
        let metrics = metrics.clone_inner();
        for metric_name in [
            "aggregate_arguments_time",
            "agg_expr_0_arguments_time",
            "agg_expr_0_convert_to_state_time",
        ] {
            assert!(
                metrics
                    .sum_by_name(metric_name)
                    .is_some_and(|time| { time.as_usize() > 0 })
            );
        }

        Ok(())
    }

    fn sum_accumulator(
        schema: &SchemaRef,
        filter_name: &str,
        filter_index: usize,
        submetrics: Arc<dyn AggregateMetrics>,
    ) -> Result<HashAggregateAccumulator> {
        let argument: Arc<dyn PhysicalExpr> = Arc::new(Column::new("value", 0));
        let aggregate_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![Arc::clone(&argument)])
                .schema(Arc::clone(schema))
                .alias("SUM(value)")
                .build()?,
        );
        let accumulator =
            create_group_accumulator(&aggregate_expr, Arc::clone(&submetrics))?;
        Ok(HashAggregateAccumulator::new(
            aggregate_expr,
            vec![argument],
            Some(Arc::new(Column::new(filter_name, filter_index))),
            accumulator,
            submetrics,
        ))
    }

    fn int64_options(array: &ArrayRef) -> Vec<Option<i64>> {
        array
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .iter()
            .collect()
    }

    fn int32_values(batch: &RecordBatch, column: usize) -> Vec<i32> {
        let array = batch
            .column(column)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        (0..array.len()).map(|idx| array.value(idx)).collect()
    }
}
