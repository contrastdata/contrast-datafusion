// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Aggregate without grouping columns

use crate::aggregates::aggregate_argument::{AggregateArgument, cast_from};
use crate::aggregates::group_values::{
    AccumulatorPhase, AggregateAccumulatorMetrics, AggregateArgumentMetrics,
    aggregate_sub_metrics,
};
use crate::aggregates::{
    AccumulatorItem, AggrDynFilter, AggregateInputMode, AggregateMode,
    AggregateOutputMode, DynamicFilterAggregateType, aggregate_expressions,
    aggregate_metric_label, create_accumulators_with_metrics,
};
use crate::metrics::{BaselineMetrics, RecordOutput};
use crate::stream::EmptyRecordBatchStream;
use crate::{RecordBatchStream, SendableRecordBatchStream};
use arrow::array::ArrayRef;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Result, ScalarValue, internal_datafusion_err, internal_err};
use datafusion_execution::TaskContext;
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::{BinaryExpr, Column, lit};
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr_common::physical_expr::is_volatile;
use futures::stream::BoxStream;
use itertools::Itertools;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::task::{Context, Poll};

use super::AggregateExec;
use crate::filter::filter_and_project;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use futures::stream::{Stream, StreamExt};

/// stream struct for aggregation without grouping columns
pub(crate) struct AggregateStream {
    stream: BoxStream<'static, Result<RecordBatch>>,
    schema: SchemaRef,
}

/// Actual implementation of [`AggregateStream`].
///
/// This is wrapped into yet another struct because we need to interact with the async memory management subsystem
/// during poll. To have as little code "weirdness" as possible, we chose to just use [`BoxStream`] together with
/// [`futures::stream::unfold`].
///
/// The latter requires a state object, which is [`AggregateStreamInner`].
struct AggregateStreamInner {
    // ==== Properties ====
    schema: SchemaRef,
    mode: AggregateMode,
    input: SendableRecordBatchStream,
    aggregate_arguments: Vec<Vec<AggregateArgument>>,
    filters: AggregateFilters,
    aggregate_argument_metrics: AggregateArgumentMetrics,
    aggregate_accumulator_metrics: AggregateAccumulatorMetrics,

    // ==== Runtime States/Buffers ====
    accumulators: Vec<AccumulatorItem>,
    // None if the dynamic filter is not applicable. See details in `AggrDynFilter`.
    agg_dyn_filter_state: Option<Arc<AggrDynFilter>>,
    finished: bool,

    // ==== Execution Resources ====
    baseline_metrics: BaselineMetrics,
    reservation: MemoryReservation,
}

impl AggregateStreamInner {
    /// # Examples
    /// - Example 1
    ///   Accumulators: min(c1)
    ///   Current Bounds: min(c1)=10
    ///   --> dynamic filter PhysicalExpr: c1 < 10
    ///
    /// - Example 2
    ///   Accumulators: min(c1), max(c1), min(c2)
    ///   Current Bounds: min(c1)=10, max(c1)=100, min(c2)=20
    ///   --> dynamic filter PhysicalExpr: (c1 < 10) OR (c1>100) OR (c2 < 20)
    ///
    /// # Errors
    /// Returns internal errors if the dynamic filter is not enabled, or other
    /// invariant check fails.
    fn build_dynamic_filter_from_accumulator_bounds(
        &self,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let Some(filter_state) = self.agg_dyn_filter_state.as_ref() else {
            return internal_err!(
                "`build_dynamic_filter_from_accumulator_bounds()` is only called when dynamic filter is enabled"
            );
        };

        let mut predicates: Vec<Arc<dyn PhysicalExpr>> =
            Vec::with_capacity(filter_state.accumulator_dyn_filter_info.len());

        for acc_info in &filter_state.accumulator_dyn_filter_info {
            // Every aggregate needs a bound before we can prune rows. Otherwise,
            // another aggregate's predicate could discard its first non-NULL value.
            let bound = {
                let guard = acc_info.shared_bound.lock();
                if (*guard).is_null() {
                    return Ok(lit(true));
                }
                guard.clone()
            };

            let agg_args = self
                .aggregate_arguments
                .get(acc_info.aggr_index)
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "Invalid aggregate expression index {} for dynamic filter",
                        acc_info.aggr_index
                    )
                })?;
            // Only aggregates with a single argument are supported.
            let column_expr = agg_args
                .first()
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "Aggregate expression at index {} expected a single argument",
                        acc_info.aggr_index
                    )
                })?
                .expr();

            let literal = lit(bound);
            let predicate: Arc<dyn PhysicalExpr> = match acc_info.aggr_type {
                DynamicFilterAggregateType::Min => Arc::new(BinaryExpr::new(
                    Arc::clone(column_expr),
                    Operator::Lt,
                    literal,
                )),
                DynamicFilterAggregateType::Max => Arc::new(BinaryExpr::new(
                    Arc::clone(column_expr),
                    Operator::Gt,
                    literal,
                )),
            };
            predicates.push(predicate);
        }

        let combined = predicates.into_iter().reduce(|acc, pred| {
            Arc::new(BinaryExpr::new(acc, Operator::Or, pred)) as Arc<dyn PhysicalExpr>
        });

        Ok(combined.unwrap_or_else(|| lit(true)))
    }

    // If the dynamic filter is enabled, update it using the current accumulator's
    // values
    fn maybe_update_dyn_filter(&mut self) -> Result<()> {
        // Step 1: Update each partition's current bound
        let Some(filter_state) = self.agg_dyn_filter_state.as_ref() else {
            return Ok(());
        };

        let mut bounds_changed = false;

        for acc_info in &filter_state.accumulator_dyn_filter_info {
            let acc =
                self.accumulators
                    .get_mut(acc_info.aggr_index)
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Invalid accumulator index {} for dynamic filter",
                            acc_info.aggr_index
                        )
                    })?;
            // First get current partition's bound, then update the shared bound among
            // all partitions.
            let current_bound = acc.evaluate()?;
            {
                let mut bound = acc_info.shared_bound.lock();
                let new_bound = match acc_info.aggr_type {
                    DynamicFilterAggregateType::Max => {
                        scalar_max(&bound, &current_bound)?
                    }
                    DynamicFilterAggregateType::Min => {
                        scalar_min(&bound, &current_bound)?
                    }
                };
                if new_bound != *bound {
                    *bound = new_bound;
                    bounds_changed = true;
                }
            }
        }

        // Step 2: Sync the dynamic filter physical expression with reader,
        // but only if any bound actually changed.
        if bounds_changed {
            let predicate = self.build_dynamic_filter_from_accumulator_bounds()?;
            filter_state.filter.update(predicate)?;
        }

        Ok(())
    }
}

/// Returns the element-wise minimum of two `ScalarValue`s.
///
/// # Null semantics
/// - `min(NULL, NULL)      = NULL`
/// - `min(NULL, x)         = x`
/// - `min(x, NULL)         = x`
///
/// # Errors
/// Returns internal error if v1 and v2 has incompatible types.
fn scalar_min(v1: &ScalarValue, v2: &ScalarValue) -> Result<ScalarValue> {
    if let Some(result) = scalar_cmp_null_short_circuit(v1, v2) {
        return Ok(result);
    }

    match v1.partial_cmp(v2) {
        Some(Ordering::Less | Ordering::Equal) => Ok(v1.clone()),
        Some(Ordering::Greater) => Ok(v2.clone()),
        None => datafusion_common::internal_err!(
            "cannot compare values of different or incompatible types: {v1:?} vs {v2:?}"
        ),
    }
}

/// Returns the element-wise maximum of two `ScalarValue`s.
///
/// # Null semantics
/// - `max(NULL, NULL)      = NULL`
/// - `max(NULL, x)         = x`
/// - `max(x, NULL)         = x`
///
/// # Errors
/// Returns internal error if v1 and v2 has incompatible types.
fn scalar_max(v1: &ScalarValue, v2: &ScalarValue) -> Result<ScalarValue> {
    if let Some(result) = scalar_cmp_null_short_circuit(v1, v2) {
        return Ok(result);
    }

    match v1.partial_cmp(v2) {
        Some(Ordering::Greater | Ordering::Equal) => Ok(v1.clone()),
        Some(Ordering::Less) => Ok(v2.clone()),
        None => datafusion_common::internal_err!(
            "cannot compare values of different or incompatible types: {v1:?} vs {v2:?}"
        ),
    }
}

fn scalar_cmp_null_short_circuit(
    v1: &ScalarValue,
    v2: &ScalarValue,
) -> Option<ScalarValue> {
    match (v1.is_null(), v2.is_null()) {
        (true, _) => Some(v2.clone()),
        (_, true) => Some(v1.clone()),
        _ => None,
    }
}

/// Prepend the grouping ID column to the output columns if present.
///
/// For GROUPING SETS with no GROUP BY expressions, the schema includes a `__grouping_id`
/// column that must be present in the output. This function inserts it at the beginning
/// of the columns array to maintain schema alignment.
fn prepend_grouping_id_column(
    mut columns: Vec<Arc<dyn arrow::array::Array>>,
    grouping_id: Option<&ScalarValue>,
) -> Result<Vec<Arc<dyn arrow::array::Array>>> {
    if let Some(id) = grouping_id {
        let num_rows = columns.first().map(|array| array.len()).unwrap_or(1);
        let grouping_ids = id.to_array_of_size(num_rows)?;
        columns.insert(0, grouping_ids);
    }
    Ok(columns)
}

impl AggregateStream {
    /// Create a new AggregateStream
    pub fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        let agg_schema = Arc::clone(&agg.schema);
        let agg_filter_expr = agg.clone_filter_exprs();

        let baseline_metrics = BaselineMetrics::new(&agg.metrics, partition);
        let input = agg.input.execute(partition, Arc::clone(context))?;

        let mut argument_expressions =
            aggregate_expressions(agg.aggr_expr(), &agg.mode, 0)?;
        // Found before the filters make the arguments refer to the columns they keep.
        let input_schema = agg.input.schema();
        let casts_from = argument_expressions
            .iter()
            .map(|exprs| match exprs.as_slice() {
                [expr] if agg.mode.input_mode() == AggregateInputMode::Raw => {
                    cast_from(expr, &input_schema)
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let filters = match agg.mode.input_mode() {
            AggregateInputMode::Raw => {
                AggregateFilters::try_new(&agg_filter_expr, &mut argument_expressions)?
            }
            AggregateInputMode::Partial => AggregateFilters::none(agg.aggr_expr().len()),
        };
        let mut aggregate_arguments: Vec<Vec<AggregateArgument>> = argument_expressions
            .into_iter()
            .map(|exprs| exprs.into_iter().map(AggregateArgument::new).collect())
            .collect();
        let aggregate_labels = agg
            .aggr_expr()
            .iter()
            .map(|agg_expr| aggregate_metric_label(agg_expr))
            .collect::<Vec<_>>();
        let accumulators = create_accumulators_with_metrics(
            agg.aggr_expr(),
            &aggregate_sub_metrics(
                &agg.metrics,
                partition,
                aggregate_labels.iter().cloned(),
            ),
        )?;
        for ((arguments, accumulator), from) in aggregate_arguments
            .iter_mut()
            .zip(&accumulators)
            .zip(&casts_from)
        {
            if let ([argument], Some(from)) = (arguments.as_mut_slice(), from) {
                argument.leave_cast_to(accumulator.as_ref(), from);
            }
        }
        let aggregate_argument_metrics = AggregateArgumentMetrics::new(
            &agg.metrics,
            partition,
            aggregate_labels.clone(),
        );
        let aggregate_accumulator_metrics = AggregateAccumulatorMetrics::new(
            &agg.metrics,
            partition,
            aggregate_labels,
            accumulator_phases(&agg.mode),
        );

        let reservation = MemoryConsumer::new(format!("AggregateStream[{partition}]"))
            .register(context.memory_pool());
        // Accumulators that allocate their state at construction are invisible to the
        // per-batch size deltas in `aggregate_batch`, so charge their initial sizes up
        // front (mirroring `GroupsAccumulatorAdapter`, which charges `state.size()` when
        // it creates each accumulator).
        reservation.try_grow(accumulators.iter().map(|accum| accum.size()).sum())?;

        // Enable dynamic filter if:
        // 1. AggregateExec did the check and ensure it supports the dynamic filter
        //    (its dynamic_filter field will be Some(..))
        // 2. Aggregate dynamic filter is enabled from the config
        let mut maybe_dynamic_filter = match agg.dynamic_filter.as_ref() {
            Some(filter) => Some(Arc::clone(filter)),
            _ => None,
        };

        if !context
            .session_config()
            .options()
            .optimizer
            .enable_aggregate_dynamic_filter_pushdown
        {
            maybe_dynamic_filter = None;
        }

        let inner = AggregateStreamInner {
            schema: Arc::clone(&agg.schema),
            mode: agg.mode,
            input,
            baseline_metrics,
            aggregate_arguments,
            filters,
            aggregate_argument_metrics,
            aggregate_accumulator_metrics,
            accumulators,
            reservation,
            finished: false,
            agg_dyn_filter_state: maybe_dynamic_filter,
        };

        let stream = futures::stream::unfold(inner, |mut this| async move {
            if this.finished {
                return None;
            }

            loop {
                let result = match this.input.next().await {
                    Some(Ok(batch)) => {
                        let result = {
                            let elapsed_compute = this.baseline_metrics.elapsed_compute();
                            let _timer = elapsed_compute.timer(); // Stops on drop
                            aggregate_batch(
                                &this.mode,
                                &batch,
                                &mut this.accumulators,
                                &mut this.aggregate_arguments,
                                &this.filters,
                                &this.aggregate_argument_metrics,
                                &this.aggregate_accumulator_metrics,
                            )
                        };

                        let result = result.and_then(|allocated| {
                            this.maybe_update_dyn_filter()?;
                            Ok(allocated)
                        });

                        // allocate memory
                        // This happens AFTER we actually used the memory, but simplifies the whole accounting and we are OK with
                        // overshooting a bit. Also this means we either store the whole record batch or not.
                        match result
                            .and_then(|allocated| this.reservation.try_grow(allocated))
                        {
                            Ok(_) => continue,
                            Err(e) => Err(e),
                        }
                    }
                    Some(Err(e)) => Err(e),
                    None => {
                        this.finished = true;
                        // Release the input pipeline's resources before finalization.
                        let input_schema = this.input.schema();
                        this.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
                        let timer = this.baseline_metrics.elapsed_compute().timer();
                        let result = finalize_aggregation_with_metrics(
                            &mut this.accumulators,
                            &this.mode,
                            &this.aggregate_accumulator_metrics,
                        )
                        .and_then(|columns| prepend_grouping_id_column(columns, None))
                        .and_then(|columns| {
                            RecordBatch::try_new(Arc::clone(&this.schema), columns)
                                .map_err(Into::into)
                        })
                        .record_output(&this.baseline_metrics);

                        timer.done();

                        result
                    }
                };

                this.finished = true;
                return Some((result, this));
            }
        });

        // seems like some consumers call this stream even after it returned `None`, so let's fuse the stream.
        let stream = stream.fuse();
        let stream = Box::pin(stream);

        Ok(Self {
            schema: agg_schema,
            stream,
        })
    }
}

impl Stream for AggregateStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        this.stream.poll_next_unpin(cx)
    }
}

impl RecordBatchStream for AggregateStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

/// The `FILTER` clauses of aggregates without groups. Aggregates of the same
/// filter share the rows it keeps, of the columns that their arguments read, so
/// that many aggregates over a few filters evaluate each filter once per batch.
struct AggregateFilters {
    distinct: Vec<AggregateFilter>,
    /// The position in `distinct` of the filter of each aggregate, if it has one.
    of_aggregate: Vec<Option<usize>>,
}

struct AggregateFilter {
    predicate: Arc<dyn PhysicalExpr>,
    /// The input columns that the arguments of its aggregates read.
    columns: Vec<usize>,
}

impl AggregateFilters {
    /// No filters, for `aggregates` aggregates.
    fn none(aggregates: usize) -> Self {
        Self {
            distinct: vec![],
            of_aggregate: vec![None; aggregates],
        }
    }

    /// The `filters` of aggregates, as many as there are. The `arguments` of
    /// the aggregates that have a filter are rewritten to read the columns that
    /// [`AggregateFilter::filter`] keeps.
    fn try_new(
        filters: &[Option<Arc<dyn PhysicalExpr>>],
        arguments: &mut [Vec<Arc<dyn PhysicalExpr>>],
    ) -> Result<Self> {
        let mut distinct: Vec<(Arc<dyn PhysicalExpr>, BTreeSet<usize>)> = vec![];
        let mut of_aggregate = Vec::with_capacity(filters.len());
        for (filter, arguments) in filters.iter().zip(arguments.iter()) {
            let Some(filter) = filter else {
                of_aggregate.push(None);
                continue;
            };
            let position = distinct
                .iter()
                // A volatile filter keeps other rows each time it is evaluated.
                .position(|(other, _)| other == filter && !is_volatile(filter))
                .unwrap_or_else(|| {
                    distinct.push((Arc::clone(filter), BTreeSet::new()));
                    distinct.len() - 1
                });
            for argument in arguments {
                let columns = collect_columns(argument);
                distinct[position]
                    .1
                    .extend(columns.iter().map(Column::index));
            }
            of_aggregate.push(Some(position));
        }
        let distinct = distinct
            .into_iter()
            .map(|(predicate, columns)| AggregateFilter {
                predicate,
                columns: columns.into_iter().collect(),
            })
            .collect::<Vec<_>>();
        for (filter, arguments) in of_aggregate.iter().zip(arguments) {
            let Some(filter) = filter else {
                continue;
            };
            let columns = &distinct[*filter].columns;
            for argument in arguments {
                *argument = Arc::clone(argument)
                    .transform_up(|expr| {
                        let Some(column) = expr.downcast_ref::<Column>() else {
                            return Ok(Transformed::no(expr));
                        };
                        let Ok(index) = columns.binary_search(&column.index()) else {
                            return internal_err!(
                                "Aggregate argument reads an unknown column: {column}"
                            );
                        };
                        let column = Column::new(column.name(), index);
                        Ok(Transformed::yes(Arc::new(column) as _))
                    })
                    .data()?;
            }
        }
        Ok(Self {
            distinct,
            of_aggregate,
        })
    }
}

impl AggregateFilter {
    /// The rows of `batch` that it keeps, of its columns.
    fn filter(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        filter_and_project(batch, &self.predicate, Some(&self.columns))
    }
}

/// Perform group-by aggregation for the given [`RecordBatch`].
///
/// If successful, this returns the additional number of bytes that were allocated during this process.
///
/// TODO: Make this a member function
fn aggregate_batch(
    mode: &AggregateMode,
    batch: &RecordBatch,
    accumulators: &mut [AccumulatorItem],
    arguments: &mut [Vec<AggregateArgument>],
    filters: &AggregateFilters,
    aggregate_argument_metrics: &AggregateArgumentMetrics,
    aggregate_accumulator_metrics: &AggregateAccumulatorMetrics,
) -> Result<usize> {
    let mut allocated = 0usize;
    let mut filtered: Vec<Option<RecordBatch>> = vec![None; filters.distinct.len()];

    // 1.1 iterate accumulators and respective expressions together
    // 1.2 filter the batch if necessary, once for the aggregates of the same filter
    // 1.3 evaluate expressions
    // 1.4 update / merge accumulators with the expressions' values

    // 1.1
    accumulators
        .iter_mut()
        .zip(arguments)
        .zip(&filters.of_aggregate)
        .enumerate()
        .try_for_each(|(index, ((accum, arguments), filter))| {
            // 1.2 and 1.3
            let values = aggregate_argument_metrics.time(index, || {
                let batch: &RecordBatch = match *filter {
                    Some(filter) => match &mut filtered[filter] {
                        Some(filtered) => filtered,
                        filtered => {
                            filtered.insert(filters.distinct[filter].filter(batch)?)
                        }
                    },
                    None => batch,
                };
                arguments
                    .iter_mut()
                    .map(|argument| argument.evaluate(batch))
                    .collect::<Result<Vec<_>>>()
            })?;

            // 1.4
            let size_pre = accum.size();
            let res = match mode.input_mode() {
                AggregateInputMode::Raw => aggregate_accumulator_metrics.time(
                    index,
                    AccumulatorPhase::Update,
                    || accum.update_batch(&values),
                ),
                AggregateInputMode::Partial => aggregate_accumulator_metrics.time(
                    index,
                    AccumulatorPhase::Merge,
                    || accum.merge_batch(&values),
                ),
            };
            let size_post = accum.size();
            allocated += size_post.saturating_sub(size_pre);
            res
        })?;

    Ok(allocated)
}

fn accumulator_phases(mode: &AggregateMode) -> &'static [AccumulatorPhase] {
    match mode {
        AggregateMode::Partial => &[AccumulatorPhase::Update, AccumulatorPhase::State],
        AggregateMode::PartialReduce => {
            &[AccumulatorPhase::Merge, AccumulatorPhase::State]
        }
        AggregateMode::Final | AggregateMode::FinalPartitioned => {
            &[AccumulatorPhase::Merge, AccumulatorPhase::Evaluate]
        }
        AggregateMode::Single | AggregateMode::SinglePartitioned => {
            &[AccumulatorPhase::Update, AccumulatorPhase::Evaluate]
        }
    }
}

fn finalize_aggregation_with_metrics(
    accumulators: &mut [AccumulatorItem],
    mode: &AggregateMode,
    metrics: &AggregateAccumulatorMetrics,
) -> Result<Vec<ArrayRef>> {
    match mode.output_mode() {
        AggregateOutputMode::Final => accumulators
            .iter_mut()
            .enumerate()
            .map(|(index, accumulator)| {
                metrics
                    .time(index, AccumulatorPhase::Evaluate, || accumulator.evaluate())
                    .and_then(|value| value.to_array())
            })
            .collect(),
        AggregateOutputMode::Partial => accumulators
            .iter_mut()
            .enumerate()
            .map(|(index, accumulator)| {
                metrics
                    .time(index, AccumulatorPhase::State, || accumulator.state())
                    .and_then(|values| {
                        values
                            .iter()
                            .map(|value| value.to_array())
                            .collect::<Result<Vec<_>>>()
                    })
            })
            .flatten_ok()
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregates::PhysicalGroupBy;
    use crate::common::collect as collect_stream;
    use crate::metrics::{MetricValue, MetricsSet};
    use crate::test::TestMemoryExec;
    use crate::{ExecutionPlan, collect};
    use arrow::array::{
        AsArray, Float64Array, Int16Array, Int32Array, Int64Array, UInt32Array,
        new_null_array,
    };
    use arrow::datatypes::{DataType, Field, Float64Type, Int64Type, Schema};
    use datafusion_expr::Operator;
    use datafusion_functions_aggregate::{
        array_agg::array_agg_udaf,
        average::avg_udaf,
        min_max::{max_udaf, min_udaf},
        sum::sum_udaf,
    };
    use datafusion_physical_expr::aggregate::{
        AggregateExprBuilder, AggregateFunctionExpr,
    };
    use datafusion_physical_expr::expressions::{BinaryExpr, cast, col, lit};

    #[tokio::test]
    async fn sums_and_averages_read_integers_without_their_cast() -> Result<()> {
        // A filtered aggregate gets batches without the columns it doesn't read.
        let schema = Arc::new(Schema::new(vec![
            Field::new("unread", DataType::Boolean, true),
            Field::new("small", DataType::Int16, true),
            Field::new("large", DataType::Int64, false),
        ]));
        let large = [i64::MAX, i64::MIN, 3, 1 << 53, 1, -7];
        let batches = [
            [Some(i16::MAX), None, Some(i16::MIN)],
            [Some(1), Some(2), None],
        ]
        .into_iter()
        .zip(large.chunks(3))
        .map(|(small, large)| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    new_null_array(&DataType::Boolean, small.len()),
                    Arc::new(Int16Array::from(small.to_vec())),
                    Arc::new(Int64Array::from(large.to_vec())),
                ],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
        let aggregate = |udaf, column: &str, to: DataType, filtered: bool| {
            let value = col(column, &schema)?;
            // The same value, whose type follows from that of the column.
            let value = Arc::new(BinaryExpr::new(
                Arc::clone(&value),
                Operator::BitwiseAnd,
                value,
            ));
            let argument = cast(value, &schema, to)?;
            let expr = AggregateExprBuilder::new(udaf, vec![argument])
                .schema(Arc::clone(&schema))
                .alias(column)
                .build()?;
            let filter = filtered.then(|| {
                Arc::new(BinaryExpr::new(
                    col("small", &schema).unwrap(),
                    Operator::Gt,
                    lit(0i16),
                )) as Arc<dyn PhysicalExpr>
            });
            Result::<_>::Ok((Arc::new(expr), filter))
        };
        let (expressions, filters): (Vec<_>, Vec<_>) = [
            aggregate(sum_udaf(), "small", DataType::Int64, false)?,
            aggregate(sum_udaf(), "small", DataType::Int64, true)?,
            aggregate(avg_udaf(), "small", DataType::Float64, false)?,
            aggregate(avg_udaf(), "large", DataType::Float64, true)?,
        ]
        .into_iter()
        .unzip();
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let aggregate = AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::default(),
            expressions,
            filters,
            input,
            Arc::clone(&schema),
        )?;
        let result =
            collect(Arc::new(aggregate), Arc::new(TaskContext::default())).await?;

        let [result] = result.as_slice() else {
            panic!("one batch expected, not {}", result.len());
        };
        let sum = i64::from(i16::MAX) + i64::from(i16::MIN) + 3;
        let sums =
            |index: usize| result.column(index).as_primitive::<Int64Type>().value(0);
        assert_eq!(sums(0), sum);
        assert_eq!(sums(1), i64::from(i16::MAX) + 3);
        let averages =
            |index: usize| result.column(index).as_primitive::<Float64Type>().value(0);
        assert_eq!(averages(2), sum as f64 / 4.);
        let passing = i64::MAX as f64 + ((1i64 << 53) as f64 + 1.);
        assert_eq!(averages(3), passing / 3.);
        Ok(())
    }

    fn sum_aggregate(
        schema: &SchemaRef,
        column: &str,
        alias: &str,
    ) -> Result<Arc<AggregateFunctionExpr>> {
        Ok(Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col(column, schema)?])
                .schema(Arc::clone(schema))
                .alias(alias)
                .build()?,
        ))
    }

    fn distinct_array_aggregate(
        schema: &SchemaRef,
        column: &str,
        alias: &str,
    ) -> Result<Arc<AggregateFunctionExpr>> {
        Ok(Arc::new(
            AggregateExprBuilder::new(array_agg_udaf(), vec![col(column, schema)?])
                .schema(Arc::clone(schema))
                .distinct()
                .alias(alias)
                .build()?,
        ))
    }

    fn aggregate_metrics(metrics: &MetricsSet, phase: &str) -> Vec<(String, String)> {
        let mut result = metrics
            .iter()
            .filter_map(|metric| match metric.value() {
                MetricValue::Time { name, .. }
                    if name
                        .strip_prefix("agg_expr_")
                        .and_then(|name| name.split_once('_'))
                        .is_some_and(|(_, suffix)| suffix == format!("{phase}_time")) =>
                {
                    Some((
                        name.to_string(),
                        metric
                            .labels()
                            .iter()
                            .find(|label| label.name() == "aggregate")?
                            .value()
                            .to_string(),
                    ))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        result.sort();
        result
    }

    #[test]
    fn accumulator_phases_match_aggregate_mode() {
        let cases: [(AggregateMode, &[AccumulatorPhase]); 6] = [
            (
                AggregateMode::Partial,
                &[AccumulatorPhase::Update, AccumulatorPhase::State],
            ),
            (
                AggregateMode::PartialReduce,
                &[AccumulatorPhase::Merge, AccumulatorPhase::State],
            ),
            (
                AggregateMode::Final,
                &[AccumulatorPhase::Merge, AccumulatorPhase::Evaluate],
            ),
            (
                AggregateMode::FinalPartitioned,
                &[AccumulatorPhase::Merge, AccumulatorPhase::Evaluate],
            ),
            (
                AggregateMode::Single,
                &[AccumulatorPhase::Update, AccumulatorPhase::Evaluate],
            ),
            (
                AggregateMode::SinglePartitioned,
                &[AccumulatorPhase::Update, AccumulatorPhase::Evaluate],
            ),
        ];

        for (mode, expected) in cases {
            assert!(accumulator_phases(&mode) == expected, "{mode:?}");
        }
    }

    #[tokio::test]
    async fn aggregate_dynamic_filter_recovers_from_null_bounds() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, true),
        ]));
        let first = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 8])),
                Arc::new(Int32Array::from(vec![None, None])),
            ],
        )?;
        let second = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![2, 3])),
                Arc::new(Int32Array::from(vec![5, 7])),
            ],
        )?;
        let input = TestMemoryExec::try_new_exec(
            &[vec![first], vec![second]],
            Arc::clone(&schema),
            None,
        )?;
        let mut aggregates = Vec::new();
        for column in ["a", "b"] {
            for function in [min_udaf(), max_udaf()] {
                let alias = format!("{}({column})", function.name());
                aggregates.push(Arc::new(
                    AggregateExprBuilder::new(function, vec![col(column, &schema)?])
                        .schema(Arc::clone(&schema))
                        .alias(alias)
                        .build()?,
                ));
            }
        }
        let aggregate = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::default(),
            aggregates,
            vec![None; 4],
            input,
            schema,
        )?;
        let filter = &aggregate.dynamic_filter.as_ref().unwrap().filter;
        let context = Arc::new(TaskContext::default());

        // Execute partitions sequentially to make filter publication deterministic.
        collect_stream(aggregate.execute(0, Arc::clone(&context))?).await?;
        assert_eq!(filter.current()?.to_string(), "true");

        // Typed NULL bounds must recover so filtering resumes for every aggregate.
        collect_stream(aggregate.execute(1, context)?).await?;
        assert_eq!(
            filter.current()?.to_string(),
            "a@0 < 1 OR a@0 > 8 OR b@1 < 5 OR b@1 > 7"
        );
        Ok(())
    }

    #[tokio::test]
    async fn aggregate_stream_reports_per_aggregate_metrics() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
                Arc::new(Float64Array::from(vec![4.0, 5.0, 6.0])),
            ],
        )?;
        let input =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;
        let aggregates = vec![
            sum_aggregate(&schema, "a", "SUM(a)")?,
            sum_aggregate(&schema, "b", "SUM(b)")?,
        ];
        let aggregate = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::default(),
            aggregates,
            vec![None, None],
            input,
            schema,
        )?);

        let _ = collect(
            Arc::clone(&aggregate) as Arc<dyn ExecutionPlan>,
            Arc::new(TaskContext::default()),
        )
        .await?;

        let metrics = aggregate.metrics().unwrap();
        for phase in ["arguments", "update", "evaluate"] {
            assert_eq!(
                aggregate_metrics(&metrics, phase),
                vec![
                    (format!("agg_expr_0_{phase}_time"), "SUM(a)".to_string()),
                    (format!("agg_expr_1_{phase}_time"), "SUM(b)".to_string()),
                ]
            );
        }
        assert!(aggregate_metrics(&metrics, "merge").is_empty());
        assert!(aggregate_metrics(&metrics, "state").is_empty());
        assert!(metrics.sum_by_name("emitting_time").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn aggregate_stream_reports_distinct_array_agg_submetrics() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::UInt32, false),
            Field::new("b", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt32Array::from(vec![1, 1, 2])),
                Arc::new(UInt32Array::from(vec![3, 3, 4])),
            ],
        )?;
        let input =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;
        let aggregate = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::default(),
            vec![
                distinct_array_aggregate(&schema, "a", "first")?,
                distinct_array_aggregate(&schema, "b", "second")?,
            ],
            vec![None, None],
            input,
            schema,
        )?);

        let _ = collect(
            Arc::clone(&aggregate) as Arc<dyn ExecutionPlan>,
            Arc::new(TaskContext::default()),
        )
        .await?;

        let metrics = aggregate.metrics().unwrap();
        assert_eq!(
            aggregate_metrics(&metrics, "internal_distinct"),
            vec![
                (
                    "agg_expr_0_internal_distinct_time".to_string(),
                    "first".to_string(),
                ),
                (
                    "agg_expr_1_internal_distinct_time".to_string(),
                    "second".to_string(),
                ),
            ]
        );
        for index in 0..2 {
            assert!(
                metrics
                    .sum_by_name(&format!("agg_expr_{index}_internal_distinct_time"))
                    .expect("internal distinct time metric")
                    .as_usize()
                    > 0
            );
        }
        assert_eq!(
            aggregate_metrics(&aggregate.metrics().unwrap(), "update").len(),
            2
        );
        assert_eq!(
            aggregate_metrics(&aggregate.metrics().unwrap(), "evaluate").len(),
            2
        );

        Ok(())
    }

    #[tokio::test]
    async fn aggregate_stream_merges_submetrics_across_partitions() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::UInt32, false),
            Field::new("b", DataType::UInt32, false),
            Field::new("c", DataType::Float64, false),
        ]));
        let batches = [
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(UInt32Array::from(vec![1, 1, 2])),
                    Arc::new(UInt32Array::from(vec![3, 3, 4])),
                    Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
                ],
            )?,
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(UInt32Array::from(vec![5, 5, 6])),
                    Arc::new(UInt32Array::from(vec![7, 7, 8])),
                    Arc::new(Float64Array::from(vec![4.0, 5.0, 6.0])),
                ],
            )?,
        ];
        let input = TestMemoryExec::try_new_exec(
            &[vec![batches[0].clone()], vec![batches[1].clone()]],
            Arc::clone(&schema),
            None,
        )?;
        let aggregate = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::default(),
            vec![
                distinct_array_aggregate(&schema, "a", "first")?,
                distinct_array_aggregate(&schema, "b", "second")?,
                sum_aggregate(&schema, "c", "plain")?,
            ],
            vec![None, None, None],
            input,
            schema,
        )?);

        let context = Arc::new(TaskContext::default());
        for partition in 0..2 {
            let _ = collect_stream(aggregate.execute(partition, Arc::clone(&context))?)
                .await?;
        }

        let metrics = aggregate.metrics().unwrap();
        assert_eq!(
            aggregate_metrics(&metrics, "internal_distinct"),
            vec![
                (
                    "agg_expr_0_internal_distinct_time".to_string(),
                    "first".to_string(),
                ),
                (
                    "agg_expr_0_internal_distinct_time".to_string(),
                    "first".to_string(),
                ),
                (
                    "agg_expr_1_internal_distinct_time".to_string(),
                    "second".to_string(),
                ),
                (
                    "agg_expr_1_internal_distinct_time".to_string(),
                    "second".to_string(),
                ),
            ]
        );
        let mut internal_partitions = metrics
            .iter()
            .filter(|metric| {
                matches!(metric.value(), MetricValue::Time { name, .. } if name.ends_with("_internal_distinct_time"))
            })
            .map(|metric| metric.partition())
            .collect::<Vec<_>>();
        internal_partitions.sort_unstable();
        assert_eq!(
            internal_partitions,
            vec![Some(0), Some(0), Some(1), Some(1)]
        );
        assert!(
            metrics
                .sum_by_name("agg_expr_0_internal_distinct_time")
                .is_some_and(|metric| metric.as_usize() > 0)
        );
        assert!(!metrics.iter().any(|metric| {
            matches!(metric.value(), MetricValue::Time { name, .. } if name.starts_with("agg_expr_2_internal_"))
        }));

        Ok(())
    }

    #[tokio::test]
    async fn aggregate_stream_reports_partial_and_final_phases() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
                Arc::new(Float64Array::from(vec![4.0, 5.0, 6.0])),
            ],
        )?;
        let input =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;
        let aggregates = vec![
            sum_aggregate(&schema, "a", "SUM(a)")?,
            sum_aggregate(&schema, "b", "SUM(b)")?,
        ];
        let group_by = PhysicalGroupBy::default();
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None, None],
            input,
            Arc::clone(&schema),
        )?);
        let final_aggregate = Arc::new(AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggregates,
            vec![None, None],
            Arc::clone(&partial) as Arc<dyn ExecutionPlan>,
            partial.schema(),
        )?);
        let _ = collect(
            Arc::clone(&final_aggregate) as Arc<dyn ExecutionPlan>,
            Arc::new(TaskContext::default()),
        )
        .await?;

        let partial_metrics = partial.metrics().unwrap();
        assert_eq!(aggregate_metrics(&partial_metrics, "update").len(), 2);
        assert_eq!(aggregate_metrics(&partial_metrics, "state").len(), 2);
        assert_eq!(aggregate_metrics(&partial_metrics, "arguments").len(), 2);
        assert!(aggregate_metrics(&partial_metrics, "merge").is_empty());
        assert!(aggregate_metrics(&partial_metrics, "evaluate").is_empty());

        let final_metrics = final_aggregate.metrics().unwrap();
        assert_eq!(aggregate_metrics(&final_metrics, "merge").len(), 2);
        assert_eq!(aggregate_metrics(&final_metrics, "evaluate").len(), 2);
        assert_eq!(aggregate_metrics(&final_metrics, "arguments").len(), 2);
        assert!(aggregate_metrics(&final_metrics, "update").is_empty());
        assert!(aggregate_metrics(&final_metrics, "state").is_empty());

        Ok(())
    }

    #[tokio::test]
    async fn aggregates_share_the_rows_of_equal_filters() -> Result<()> {
        use datafusion_functions_aggregate::count::count_udaf;
        use datafusion_physical_expr::expressions::{binary, col};

        let schema = Arc::new(Schema::new(vec![
            Field::new("unused", DataType::Int64, true),
            Field::new("a", DataType::Int64, true),
            Field::new("q", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]));
        let batch = |rows: std::ops::Range<i64>| {
            let column = |value: &dyn Fn(i64) -> Option<i64>| {
                Arc::new(rows.clone().map(value).collect::<Int64Array>()) as ArrayRef
            };
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    column(&|_| None),
                    column(&|i| (i % 5 != 0).then_some(i)),
                    // Rows whose filter is null are dropped.
                    column(&|i| (i % 7 != 0).then_some(i % 10)),
                    column(&|i| Some(i * 2)),
                ],
            )
        };
        let batches = vec![batch(0..100)?, batch(0..0)?, batch(100..150)?];
        let below = |bound: i64| {
            binary(col("q", &schema)?, Operator::Lt, lit(bound), &schema).map(Some)
        };
        // Two filters that several aggregates have, in turns, one that keeps no
        // row, and none.
        let aggregates = [
            (sum_udaf(), col("b", &schema)?, below(3)?),
            (count_udaf(), lit(1i64), below(6)?),
            (sum_udaf(), col("a", &schema)?, below(3)?),
            (count_udaf(), col("a", &schema)?, below(6)?),
            (sum_udaf(), col("b", &schema)?, None),
            (max_udaf(), col("a", &schema)?, below(-1)?),
            (count_udaf(), lit(1i64), below(-1)?),
        ];
        let mut functions = vec![];
        let mut filters = vec![];
        for (index, (function, argument, filter)) in aggregates.into_iter().enumerate() {
            let function = AggregateExprBuilder::new(function, vec![argument])
                .schema(Arc::clone(&schema))
                .alias(format!("f{index}"))
                .build()?;
            functions.push(Arc::new(function));
            filters.push(filter);
        }
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let aggregate = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::default(),
            functions,
            filters,
            input,
            Arc::clone(&schema),
        )?);
        let output = collect(aggregate, Arc::new(TaskContext::default())).await?;

        let rows = || (0..150i64).filter(|i| i % 7 != 0);
        let kept = |bound: i64| rows().filter(move |i| i % 10 < bound);
        let valid = |i: &i64| i % 5 != 0;
        let sum = |rows: &mut dyn Iterator<Item = i64>| rows.sum::<i64>();
        let expected = [
            Some(sum(&mut kept(3).map(|i| i * 2))),
            Some(kept(6).count() as i64),
            Some(sum(&mut kept(3).filter(valid))),
            Some(kept(6).filter(valid).count() as i64),
            Some(sum(&mut (0..150).map(|i| i * 2))),
            None,
            Some(0),
        ];
        let actual = output[0]
            .columns()
            .iter()
            .map(|column| {
                ScalarValue::try_from_array(column, 0)?.cast_to(&DataType::Int64)
            })
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(actual, expected.map(ScalarValue::Int64));
        Ok(())
    }
}
