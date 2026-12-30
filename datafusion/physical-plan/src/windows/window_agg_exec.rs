// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Stream and channel implementations for window function expressions.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use super::partition_spill::{SpilledPartition, WindowSpill, spill_partition};
#[cfg(feature = "proto")]
use super::proto::{decode_physical_window_expr, encode_physical_window_expr};
use super::utils::{create_schema, evaluate_complete_partitions};
use crate::execution_plan::{CardinalityEffect, EmissionType};
use crate::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use crate::statistics::{ChildStats, StatisticsArgs};
use crate::stream::{EmptyRecordBatchStream, canonicalize_nans_after};
use crate::windows::{
    calc_requirements, get_ordered_partition_by_indices, get_partition_by_sort_exprs,
    window_equivalence_properties,
};
use crate::{
    ChildrenPropertiesMode, ColumnStatistics, DisplayAs, DisplayFormatType, Distribution,
    ExecutionPlan, ExecutionPlanProperties, InputDistributionRequirements, PhysicalExpr,
    PlanProperties, RecordBatchStream, ReplaceChildrenOptions, SendableRecordBatchStream,
    Statistics, WindowExpr, validate_child_count,
};

use crate::spill::get_record_batch_memory_size;
use arrow::compute::{SortColumn, concat_batches};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::evaluate_partition_ranges;
use datafusion_common::{
    DataFusionError, Result, ScalarValue, assert_eq_or_internal_err,
};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_physical_expr_common::sort_expr::{
    OrderingRequirements, PhysicalSortExpr,
};

use futures::{Stream, StreamExt, ready};

/// Window execution plan
#[derive(Debug, Clone)]
pub struct WindowAggExec {
    /// Input plan
    pub(crate) input: Arc<dyn ExecutionPlan>,
    /// Window function expression
    window_expr: Vec<Arc<dyn WindowExpr>>,
    /// Schema after the window is run
    schema: SchemaRef,
    /// Execution metrics
    metrics: ExecutionPlanMetricsSet,
    /// Partition by indices that defines preset for existing ordering
    // see `get_ordered_partition_by_indices` for more details.
    ordered_partition_by_indices: Vec<usize>,
    /// Cache holding plan properties like equivalences, output partitioning etc.
    cache: Arc<PlanProperties>,
    /// If `can_partition` is false, partition_keys is always empty.
    can_repartition: bool,
}

impl WindowAggExec {
    /// Create a new execution plan for window aggregates
    pub fn try_new(
        window_expr: Vec<Arc<dyn WindowExpr>>,
        input: Arc<dyn ExecutionPlan>,
        can_repartition: bool,
    ) -> Result<Self> {
        let schema = create_schema(&input.schema(), &window_expr)?;
        let schema = Arc::new(schema);

        let ordered_partition_by_indices =
            get_ordered_partition_by_indices(window_expr[0].partition_by(), &input)?;
        let cache = Self::compute_properties(&schema, &input, &window_expr)?;
        Ok(Self {
            input,
            window_expr,
            schema,
            metrics: ExecutionPlanMetricsSet::new(),
            ordered_partition_by_indices,
            cache: Arc::new(cache),
            can_repartition,
        })
    }

    /// Window expressions
    pub fn window_expr(&self) -> &[Arc<dyn WindowExpr>] {
        &self.window_expr
    }

    /// Input plan
    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// Return the output sort order of partition keys: For example
    /// OVER(PARTITION BY a, ORDER BY b) -> would give sorting of the column a
    // We are sure that partition by columns are always at the beginning of sort_keys
    // Hence returned `PhysicalSortExpr` corresponding to `PARTITION BY` columns can be used safely
    // to calculate partition separation points
    pub fn partition_by_sort_keys(&self) -> Result<Vec<PhysicalSortExpr>> {
        let partition_by = self.window_expr()[0].partition_by();
        get_partition_by_sort_exprs(
            &self.input,
            partition_by,
            &self.ordered_partition_by_indices,
        )
    }

    /// This function creates the cache object that stores the plan properties such as schema, equivalence properties, ordering, partitioning, etc.
    fn compute_properties(
        schema: &SchemaRef,
        input: &Arc<dyn ExecutionPlan>,
        window_exprs: &[Arc<dyn WindowExpr>],
    ) -> Result<PlanProperties> {
        // Calculate equivalence properties:
        let eq_properties = window_equivalence_properties(schema, input, window_exprs)?;

        // Get output partitioning:
        // Because we can have repartitioning using the partition keys this
        // would be either 1 or more than 1 depending on the presence of repartitioning.
        let output_partitioning = input.output_partitioning().clone();

        // Each partition is emitted once the input moves past it, so a window with partition
        // keys emits as it reads; without them, the input is one partition.
        let emission_type = if window_exprs[0].partition_by().is_empty() {
            EmissionType::Final
        } else {
            EmissionType::Both
        };
        Ok(PlanProperties::new(
            eq_properties,
            output_partitioning,
            emission_type,
            input.boundedness(),
        ))
    }

    pub fn partition_keys(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        if !self.can_repartition {
            vec![]
        } else {
            let all_partition_keys = self
                .window_expr()
                .iter()
                .map(|expr| expr.partition_by().to_vec())
                .collect::<Vec<_>>();

            all_partition_keys
                .into_iter()
                .min_by_key(|s| s.len())
                .unwrap_or_else(Vec::new)
        }
    }
}

impl DisplayAs for WindowAggExec {
    fn fmt_as(
        &self,
        t: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "WindowAggExec: ")?;
                let g: Vec<String> = self
                    .window_expr
                    .iter()
                    .map(|e| {
                        format!(
                            "{}: {:?}, frame: {:?}",
                            e.name().to_owned(),
                            e.field(),
                            e.get_window_frame()
                        )
                    })
                    .collect();
                write!(f, "wdw=[{}]", g.join(", "))?;
            }
            DisplayFormatType::TreeRender => {
                let g: Vec<String> = self
                    .window_expr
                    .iter()
                    .map(|e| e.name().to_owned().to_string())
                    .collect();
                writeln!(f, "select_list={}", g.join(", "))?;
            }
        }
        Ok(())
    }
}

impl ExecutionPlan for WindowAggExec {
    fn fingerprint(
        &self,
        state: &mut crate::fingerprint::Fingerprinter,
    ) -> Result<crate::fingerprint::NodeFingerprint, crate::fingerprint::NoFingerprint>
    {
        let Self {
            input: _,
            window_expr,
            // Follows from the input and the window expressions.
            schema: _,
            metrics: _,
            ordered_partition_by_indices: _,
            cache: _,
            can_repartition: _,
        } = self;
        state.write_usize(window_expr.len());
        for expr in window_expr {
            // Two kinds of window expression never share a fingerprint.
            state.write_hash(&expr.as_any().type_id());
            expr.fingerprint(state)?;
        }
        // Rows that sort alike within a partition take one another's place in
        // a frame of rows, and in what numbers them.
        Ok(crate::fingerprint::NodeFingerprint::AnyValid)
    }

    fn name(&self) -> &'static str {
        "WindowAggExec"
    }

    /// Return a reference to Any that can be used for downcasting
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let expressions = self.window_expr.iter().flat_map(|window_expr| {
            let expressions = window_expr.all_expressions();
            expressions
                .args
                .into_iter()
                .chain(expressions.partition_by_exprs)
                .chain(expressions.order_by_exprs)
        });
        crate::apply_expression_roots(expressions, f)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        let partition_bys = self.window_expr()[0].partition_by();
        let order_keys = self.window_expr()[0].order_by();
        if self.ordered_partition_by_indices.len() < partition_bys.len() {
            vec![calc_requirements(partition_bys, order_keys)]
        } else {
            let partition_bys = self
                .ordered_partition_by_indices
                .iter()
                .map(|idx| &partition_bys[*idx]);
            vec![calc_requirements(partition_bys, order_keys)]
        }
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        if self.partition_keys().is_empty() {
            InputDistributionRequirements::new(vec![Distribution::SinglePartition])
        } else {
            InputDistributionRequirements::new(vec![Distribution::KeyPartitioned(
                self.partition_keys(),
            )])
        }
    }

    fn renewed(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _renewal: &mut datafusion_physical_expr::expressions::FilterRenewal,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        crate::execution_plan::renewed_with_children(self.clone(), children)
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        validate_child_count!(self, children);
        match options.children_properties {
            ChildrenPropertiesMode::Keep => Ok(Arc::new(Self {
                input: children.swap_remove(0),
                metrics: ExecutionPlanMetricsSet::new(),
                ..Self::clone(&*self)
            })),
            ChildrenPropertiesMode::Recompute => Ok(Arc::new(WindowAggExec::try_new(
                self.window_expr.clone(),
                children.swap_remove(0),
                true,
            )?)),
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

    fn with_new_children_and_same_properties(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let batch_size = context.session_config().batch_size();
        let spill = context
            .runtime_env()
            .disk_manager
            .tmp_files_enabled()
            .then(|| {
                WindowSpill::new(
                    &context,
                    &crate::metrics::SpillMetrics::new(&self.metrics, partition),
                    self.input.schema(),
                )
            });
        let reservation = MemoryConsumer::new(format!("WindowAggStream[{partition}]"))
            .with_can_spill(
                spill.is_some() && self.window_expr.iter().all(WindowSpill::supports),
            )
            .register(context.memory_pool());
        let input = self.input.execute(partition, context)?;
        let mut stream = WindowAggStream::new(
            Arc::clone(&self.schema),
            self.window_expr.clone(),
            input,
            BaselineMetrics::new(&self.metrics, partition),
            self.partition_by_sort_keys()?,
            self.ordered_partition_by_indices.clone(),
            batch_size,
            reservation,
        )?;
        stream.spill = spill;
        Ok(canonicalize_nans_after(
            Box::pin(stream),
            self.input.schema().fields().len(),
        ))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner().with_output_rows_skew())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let input_stat = input_stats[0].as_ref().clone();
        let win_cols = self.window_expr.len();
        let input_cols = self.input.schema().fields().len();
        // TODO stats: some windowing function will maintain invariants such as min, max...
        let mut column_statistics = Vec::with_capacity(win_cols + input_cols);
        // copy stats of the input to the beginning of the schema.
        column_statistics.extend(input_stat.column_statistics);
        for _ in 0..win_cols {
            column_statistics.push(ColumnStatistics::new_unknown())
        }
        Ok(Arc::new(Statistics {
            num_rows: input_stat.num_rows,
            column_statistics,
            total_byte_size: Precision::Absent,
        }))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &crate::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalPlanNode>> {
        use datafusion_proto_models::protobuf;

        // Exhaustive destructure: adding a field to `WindowAggExec` without
        // deciding how it is serialized is a compile error, not a silent
        // round-trip gap.
        let Self {
            input,
            window_expr,
            // Derived at construction by `create_schema` from the input schema
            // and the window expressions.
            schema: _,
            // Runtime execution state, rebuilt empty on decode.
            metrics: _,
            // Derived at construction by `get_ordered_partition_by_indices`.
            ordered_partition_by_indices: _,
            // Derived at construction by `Self::compute_properties`.
            cache: _,
            // No wire field of its own; it is folded into `partition_keys`
            // below, since `partition_keys()` returns an empty vec when this is
            // false and the decoder recovers it as `!partition_keys.is_empty()`.
            can_repartition: _,
        } = self;

        let input = ctx.encode_child(input)?;
        let window_expr = window_expr
            .iter()
            .map(|expr| encode_physical_window_expr(expr, ctx))
            .collect::<Result<Vec<_>>>()?;
        let partition_keys = self
            .partition_keys()
            .iter()
            .map(|expr| ctx.encode_expr(expr))
            .collect::<Result<Vec<_>>>()?;

        Ok(Some(protobuf::PhysicalPlanNode {
            physical_plan_type: Some(
                protobuf::physical_plan_node::PhysicalPlanType::Window(Box::new(
                    protobuf::WindowAggExecNode {
                        input: Some(Box::new(input)),
                        window_expr,
                        partition_keys,
                        // `None` distinguishes a `WindowAggExec` from a
                        // `BoundedWindowAggExec` on the shared `Window` variant.
                        input_order_mode: None,
                    },
                )),
            ),
        }))
    }
}

#[cfg(feature = "proto")]
impl WindowAggExec {
    /// Reconstruct a window plan from its protobuf representation.
    ///
    /// This returns a [`WindowAggExec`] when `input_order_mode` is absent and a
    /// [`BoundedWindowAggExec`] when it is present.
    ///
    /// [`BoundedWindowAggExec`]: crate::windows::BoundedWindowAggExec
    pub fn try_from_proto(
        node: &datafusion_proto_models::protobuf::PhysicalPlanNode,
        ctx: &crate::proto::ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use super::BoundedWindowAggExec;
        use crate::InputOrderMode;
        use datafusion_common::utils::usize_from_wire;
        use datafusion_proto_models::protobuf;
        use protobuf::window_agg_exec_node::InputOrderMode as ProtoInputOrderMode;

        let window_agg = crate::expect_plan_variant!(
            node,
            protobuf::physical_plan_node::PhysicalPlanType::Window,
            "WindowAggExec",
        );
        // Exhaustive destructure: a new field on `WindowAggExecNode` is a
        // compile error here rather than a silently ignored wire field.
        let protobuf::WindowAggExecNode {
            input,
            window_expr,
            partition_keys,
            input_order_mode,
        } = window_agg.as_ref();

        let input =
            ctx.decode_required_child(input.as_deref(), "WindowAggExec", "input")?;
        let input_schema = input.schema();
        let window_expr = window_expr
            .iter()
            .map(|expr| decode_physical_window_expr(expr, ctx, input_schema.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        let partition_keys = partition_keys
            .iter()
            .map(|expr| ctx.decode_expr(expr, input_schema.as_ref()))
            .collect::<Result<Vec<_>>>()?;

        if let Some(input_order_mode) = input_order_mode.as_ref() {
            let input_order_mode = match input_order_mode {
                ProtoInputOrderMode::Linear(_) => InputOrderMode::Linear,
                ProtoInputOrderMode::PartiallySorted(
                    protobuf::PartiallySortedInputOrderMode { columns },
                ) => InputOrderMode::PartiallySorted(
                    columns
                        .iter()
                        .map(|column| {
                            usize_from_wire(*column, "WindowAggExec", "columns")
                        })
                        .collect::<Result<Vec<_>>>()?,
                ),
                ProtoInputOrderMode::Sorted(_) => InputOrderMode::Sorted,
            };
            Ok(Arc::new(BoundedWindowAggExec::try_new(
                window_expr,
                input,
                input_order_mode,
                // `can_repartition` has no wire field: the encoder writes an
                // empty `partition_keys` when it is false.
                !partition_keys.is_empty(),
            )?))
        } else {
            Ok(Arc::new(WindowAggExec::try_new(
                window_expr,
                input,
                // See above: `can_repartition` is recovered from `partition_keys`.
                !partition_keys.is_empty(),
            )?))
        }
    }
}

/// stream for window aggregation plan
pub struct WindowAggStream {
    spill: Option<WindowSpill>,
    writing: Option<futures::future::BoxFuture<'static, Result<SpilledPartition>>>,
    replay: Option<SendableRecordBatchStream>,
    remainder: Option<RecordBatch>,
    schema: SchemaRef,
    input: SendableRecordBatchStream,
    /// The input rows of partitions not yet complete, and what each batch of them reserves.
    batches: Vec<RecordBatch>,
    held: Vec<usize>,
    buffered_rows: usize,
    evaluation_bytes_per_row: usize,
    /// What `batches` hold, and their copy in one batch to compute the windows over.
    reservation: MemoryReservation,
    finished: bool,
    window_expr: Vec<Arc<dyn WindowExpr>>,
    partition_by_sort_keys: Vec<PhysicalSortExpr>,
    baseline_metrics: BaselineMetrics,
    ordered_partition_by_indices: Vec<usize>,
    /// The most rows that one call evaluates for an expression that evaluates
    /// several partitions at once, so that its intermediate state stays
    /// batch-sized
    batch_size: usize,
}

impl WindowAggStream {
    /// Create a new WindowAggStream
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        schema: SchemaRef,
        window_expr: Vec<Arc<dyn WindowExpr>>,
        input: SendableRecordBatchStream,
        baseline_metrics: BaselineMetrics,
        partition_by_sort_keys: Vec<PhysicalSortExpr>,
        ordered_partition_by_indices: Vec<usize>,
        batch_size: usize,
        reservation: MemoryReservation,
    ) -> Result<Self> {
        // In WindowAggExec all partition by columns should be ordered.
        assert_eq_or_internal_err!(
            window_expr[0].partition_by().len(),
            ordered_partition_by_indices.len(),
            "All partition by columns should have an ordering"
        );
        // A projection may remove every input column while the window still produces
        // one value per row. Ordered evaluators also materialize their peer ranges.
        let output_bytes = schema
            .fields()
            .iter()
            .skip(input.schema().fields().len())
            .map(|f| f.data_type().primitive_width().unwrap_or(1))
            .sum::<usize>();
        let peer_bytes = if window_expr.iter().any(|e| !e.order_by().is_empty()) {
            size_of::<std::ops::Range<usize>>()
        } else {
            0
        };
        Ok(Self {
            schema,
            input,
            spill: None,
            writing: None,
            replay: None,
            remainder: None,
            batches: vec![],
            held: vec![],
            buffered_rows: 0,
            evaluation_bytes_per_row: output_bytes + peer_bytes,
            reservation,
            finished: false,
            window_expr,
            baseline_metrics,
            partition_by_sort_keys,
            ordered_partition_by_indices,
            batch_size,
        })
    }

    /// The sort columns of `batch`'s partition keys.
    fn partition_keys(&self, batch: &RecordBatch) -> Result<Vec<SortColumn>> {
        self.ordered_partition_by_indices
            .iter()
            .map(|idx| self.partition_by_sort_keys[*idx].evaluate_to_sort_column(batch))
            .collect()
    }

    /// Where the partition that `batch` ends in starts in the rows buffered with it last: the
    /// rows before are of partitions the input is done with, as it is sorted on the partition
    /// keys. `None` while the whole buffer is of one partition.
    fn last_partition_start(&self, batch: &RecordBatch) -> Result<Option<usize>> {
        if self.partition_by_sort_keys.is_empty() {
            return Ok(None);
        }
        let buffered = self.buffered_rows;
        let keys = self.partition_keys(batch)?;
        let ranges = evaluate_partition_ranges(batch.num_rows(), &keys)?;
        let Some(last) = ranges.last() else {
            return Ok(None);
        };
        if last.start > 0 {
            return Ok(Some(buffered + last.start));
        }
        Ok(self.starts_new_partition(&keys)?.then_some(buffered))
    }

    fn starts_new_partition(&self, keys: &[SortColumn]) -> Result<bool> {
        let Some(previous) = self.batches.last() else {
            return Ok(false);
        };
        let previous_keys = self.partition_keys(previous)?;
        let same =
            keys.iter()
                .zip(&previous_keys)
                .try_fold(true, |same, (key, prev)| {
                    let first = ScalarValue::try_from_array(&key.values, 0)?;
                    let last = ScalarValue::try_from_array(
                        &prev.values,
                        previous.num_rows() - 1,
                    )?;
                    Ok::<_, DataFusionError>(same && first == last)
                })?;
        Ok(!same)
    }

    /// The windows of the first `rows` buffered rows, whose partitions are complete; the rest
    /// stay buffered.
    ///
    /// A batch split between a complete partition and the next keeps what it reserves with its
    /// rest, which shares its buffers.
    fn compute_complete(&mut self, rows: usize) -> Result<Option<RecordBatch>> {
        self.buffered_rows -= rows;
        let mut taken = 0;
        let mut whole = 0;
        for batch in &self.batches {
            if taken + batch.num_rows() > rows {
                break;
            }
            taken += batch.num_rows();
            whole += 1;
        }
        let mut complete: Vec<RecordBatch> = self.batches.drain(..whole).collect();
        let freed: usize = self.held.drain(..whole).sum();
        if taken < rows
            && let Some(rest) = self.batches.first_mut()
        {
            let wanted = rows - taken;
            complete.push(rest.slice(0, wanted));
            *rest = rest.slice(wanted, rest.num_rows() - wanted);
        }
        let result = self.compute_aggregates(&complete);
        drop(complete);
        self.reservation.shrink(freed.min(self.reservation.size()));
        result
    }

    fn compute_aggregates(&self, batches: &[RecordBatch]) -> Result<Option<RecordBatch>> {
        // record compute time on drop
        let _timer = self.baseline_metrics.elapsed_compute().timer();

        let batch = concat_batches(&self.input.schema(), batches)?;
        if batch.num_rows() == 0 {
            return Ok(None);
        }

        let partition_by_sort_keys = self.partition_keys(&batch)?;
        let partition_points =
            evaluate_partition_ranges(batch.num_rows(), &partition_by_sort_keys)?;

        // Calculate window cols
        let columns = evaluate_complete_partitions(
            &self.window_expr,
            &batch,
            &partition_points,
            self.batch_size,
            |expr, partition| expr.evaluate(partition),
        )?;

        // combine with the original cols
        // note the setup of window aggregates is that they newly calculated window
        // expression results are always appended to the columns
        let mut batch_columns = batch.columns().to_vec();
        // calculate window cols
        batch_columns.extend_from_slice(&columns);
        Ok(Some(RecordBatch::try_new(
            Arc::clone(&self.schema),
            batch_columns,
        )?))
    }
}

impl Stream for WindowAggStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = self.poll_next_inner(cx);
        self.baseline_metrics.record_poll(poll)
    }
}

impl WindowAggStream {
    #[inline]
    fn poll_next_inner(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        if self.finished {
            return Poll::Ready(None);
        }

        // The input is sorted on the partition keys: each partition is computed and emitted once
        // the input moves past it, so that what the stream holds is its largest partition, not
        // its whole input.
        loop {
            if let Some(writing) = &mut self.writing {
                let result = ready!(writing.as_mut().poll(cx));
                self.writing = None;
                self.finished = result.is_err();
                let partition = result?;
                self.input = partition.remaining_input;
                self.replay = Some(partition.output);
                self.remainder = partition.tail;
            }
            if let Some(replay) = &mut self.replay {
                if let Some(batch) = ready!(replay.poll_next_unpin(cx)) {
                    self.finished = batch.is_err();
                    return Poll::Ready(Some(batch));
                }
                self.replay = None;
            }
            let next = match self.remainder.take() {
                Some(batch) => Some(Ok(batch)),
                None => ready!(self.input.poll_next_unpin(cx)),
            };
            return Poll::Ready(Some(match next {
                Some(Ok(batch)) if batch.num_rows() == 0 => continue,
                Some(Ok(batch)) => {
                    // The batch and its part of the copy computed over.
                    let bytes = get_record_batch_memory_size(&batch)
                        .saturating_mul(2)
                        .saturating_add(
                            batch
                                .num_rows()
                                .saturating_mul(self.evaluation_bytes_per_row),
                        );
                    if let Err(e) = self.reservation.try_grow(bytes) {
                        if self.starts_new_partition(&self.partition_keys(&batch)?)? {
                            self.remainder = Some(batch);
                            let rows = self.buffered_rows;
                            return Poll::Ready(self.compute_complete(rows).transpose());
                        }
                        let Some(spill) = self.spill.clone() else {
                            return Poll::Ready(Some(Err(e)));
                        };
                        let empty =
                            Box::pin(EmptyRecordBatchStream::new(self.input.schema()));
                        let input = std::mem::replace(&mut self.input, empty);
                        let keys = self
                            .ordered_partition_by_indices
                            .iter()
                            .map(|idx| self.partition_by_sort_keys[*idx].clone())
                            .collect();
                        self.buffered_rows = 0;
                        self.writing = Some(Box::pin(spill_partition(
                            spill,
                            self.window_expr.clone(),
                            keys,
                            Arc::clone(&self.schema),
                            std::mem::take(&mut self.batches),
                            std::mem::take(&mut self.held),
                            self.reservation.take(),
                            batch,
                            input,
                        )));
                        continue;
                    }
                    let complete = self.last_partition_start(&batch)?;
                    self.buffered_rows += batch.num_rows();
                    self.batches.push(batch);
                    self.held.push(bytes);
                    match complete {
                        Some(rows) if rows > 0 => match self.compute_complete(rows)? {
                            Some(result) => Ok(result),
                            None => continue,
                        },
                        _ => continue,
                    }
                }
                Some(Err(e)) => Err(e),
                None => {
                    // Release the input pipeline's resources before computing
                    // the final aggregates.
                    let input_schema = self.input.schema();
                    self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
                    self.finished = true;
                    let rows = self.buffered_rows;
                    let Some(result) = self.compute_complete(rows)? else {
                        return Poll::Ready(None);
                    };
                    // Empty record batches should not be emitted.
                    // They need to be treated as  [`Option<RecordBatch>`]es and handled separately
                    debug_assert!(result.num_rows() > 0);
                    Ok(result)
                }
            }));
        }
    }
}

impl RecordBatchStream for WindowAggStream {
    /// Get the schema
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::TestMemoryExec;
    use crate::windows::create_window_expr;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::ScalarValue;
    use datafusion_expr::{
        WindowFrame, WindowFrameBound, WindowFrameUnits, WindowFunctionDefinition,
    };
    use datafusion_functions_aggregate::count::count_udaf;

    #[test]
    fn test_window_agg_cardinality_effect() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
        let input: Arc<dyn ExecutionPlan> =
            Arc::new(TestMemoryExec::try_new(&[], Arc::clone(&schema), None)?);
        let args = vec![crate::expressions::col("a", &schema)?];
        let window_expr = create_window_expr(
            &WindowFunctionDefinition::AggregateUDF(count_udaf()),
            "count(a)".to_string(),
            &args,
            &[],
            &[],
            Arc::new(WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                WindowFrameBound::CurrentRow,
            )),
            Arc::clone(&schema),
            false,
            false,
            None,
        )?;

        let window = WindowAggExec::try_new(vec![window_expr], input, true)?;
        assert!(matches!(
            window.cardinality_effect(),
            CardinalityEffect::Equal
        ));
        Ok(())
    }

    /// Partitions of 300 rows across batches of 1000: each is computed once the input moves
    /// past it, over its rows only.
    #[tokio::test]
    async fn partitions_are_computed_as_the_input_moves_past_them() -> Result<()> {
        use arrow::array::{AsArray, Int64Array};
        use arrow::datatypes::Int64Type;
        use datafusion_physical_expr_common::sort_expr::LexOrdering;

        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batches = (0..10)
            .map(|b| {
                let rows = (0..1000i64).map(|r| b * 1000 + r);
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(rows.clone().map(|r| r / 300).collect::<Int64Array>()),
                        Arc::new(rows.collect::<Int64Array>()),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let p = crate::expressions::col("p", &schema)?;
        let ordering = LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&p))])
            .expect("an ordering");
        let input = Arc::new(
            TestMemoryExec::try_new(&[batches], Arc::clone(&schema), None)?
                .try_with_sort_information(vec![ordering])?,
        );
        let window_expr = create_window_expr(
            &WindowFunctionDefinition::AggregateUDF(count_udaf()),
            "count(v)".to_string(),
            &[crate::expressions::col("v", &schema)?],
            &[p],
            &[],
            Arc::new(WindowFrame::new(None)),
            Arc::clone(&schema),
            false,
            false,
            None,
        )?;
        let window = WindowAggExec::try_new(vec![window_expr], input, true)?;
        let output =
            crate::common::collect(window.execute(0, Arc::new(TaskContext::default()))?)
                .await?;
        assert!(output.len() > 1, "computed at the end only");
        let mut rows = 0;
        for batch in &output {
            let p = batch.column(0).as_primitive::<Int64Type>();
            let count = batch.column(2).as_primitive::<Int64Type>();
            for row in 0..batch.num_rows() {
                let size = if p.value(row) == 33 { 100 } else { 300 };
                assert_eq!(count.value(row), size, "partition {}", p.value(row));
            }
            rows += batch.num_rows();
        }
        assert_eq!(rows, 10_000);
        Ok(())
    }

    /// The rows a window holds are reserved: with partition keys, a pool of a few batches
    /// is enough; without them the input is one partition and spills.
    #[tokio::test]
    async fn the_rows_held_are_reserved() -> Result<()> {
        use arrow::array::Int64Array;
        use datafusion_execution::runtime_env::RuntimeEnvBuilder;
        use datafusion_physical_expr_common::sort_expr::LexOrdering;

        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        // Partitions of 1000 rows across 200 batches of 512.
        let batches = (0..200)
            .map(|b| {
                let rows = (0..512i64).map(|r| b * 512 + r);
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(rows.clone().map(|r| r / 1000).collect::<Int64Array>()),
                        Arc::new(rows.collect::<Int64Array>()),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let batch_memory = get_record_batch_memory_size(&batches[0]);
        let p = crate::expressions::col("p", &schema)?;
        let ordering = LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&p))])
            .expect("an ordering");
        let input: Arc<dyn ExecutionPlan> = Arc::new(
            TestMemoryExec::try_new(&[batches], Arc::clone(&schema), None)?
                .try_with_sort_information(vec![ordering])?,
        );
        let window = |partition_by: Vec<Arc<dyn PhysicalExpr>>| -> Result<WindowAggExec> {
            let window_expr = create_window_expr(
                &WindowFunctionDefinition::AggregateUDF(count_udaf()),
                "count(v)".to_string(),
                &[crate::expressions::col("v", &schema)?],
                &partition_by,
                &[],
                Arc::new(WindowFrame::new(None)),
                Arc::clone(&schema),
                false,
                false,
                None,
            )?;
            WindowAggExec::try_new(vec![window_expr], Arc::clone(&input), true)
        };
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(batch_memory * 16, 1.0)
            .build_arc()?;
        let context =
            || Arc::new(TaskContext::default().with_runtime(Arc::clone(&runtime)));

        let partitioned = window(vec![p])?;
        assert_eq!(partitioned.properties().emission_type, EmissionType::Both);
        let output = crate::common::collect(partitioned.execute(0, context())?).await?;
        assert_eq!(
            output.iter().map(|b| b.num_rows()).sum::<usize>(),
            200 * 512
        );

        let whole = window(vec![])?;
        assert_eq!(whole.properties().emission_type, EmissionType::Final);
        let output = crate::common::collect(whole.execute(0, context())?).await?;
        assert_eq!(
            output.iter().map(RecordBatch::num_rows).sum::<usize>(),
            200 * 512
        );
        for batch in &output {
            let counts = datafusion_common::cast::as_int64_array(batch.column(2))?;
            assert!(counts.values().iter().all(|&v| v == 200 * 512));
        }
        assert_eq!(runtime.disk_manager.used_disk_space(), 0);
        let mut partial = whole.execute(0, context())?;
        assert!(partial.next().await.transpose()?.is_some());
        assert!(runtime.disk_manager.used_disk_space() > 0);
        drop(partial);
        assert_eq!(runtime.disk_manager.used_disk_space(), 0);
        assert_eq!(runtime.memory_pool.reserved(), 0);

        use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
        let no_disk = RuntimeEnvBuilder::new()
            .with_memory_limit(batch_memory * 16, 1.0)
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            )
            .build_arc()?;
        let error = crate::common::collect(
            whole.execute(0, Arc::new(TaskContext::default().with_runtime(no_disk)))?,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        Ok(())
    }
    #[tokio::test]
    async fn a_window_over_a_zero_column_projection_spills_its_output() -> Result<()> {
        use arrow::record_batch::RecordBatchOptions;
        use datafusion_execution::runtime_env::RuntimeEnvBuilder;
        use datafusion_functions_window::cume_dist::cume_dist_udwf;

        let schema = Arc::new(Schema::empty());
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(&schema),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(32768)),
        )?;
        let input = TestMemoryExec::try_new(&[vec![batch]], Arc::clone(&schema), None)?;
        let expr = create_window_expr(
            &WindowFunctionDefinition::WindowUDF(cume_dist_udwf()),
            "cume_dist".into(),
            &[],
            &[],
            &[],
            Arc::new(WindowFrame::new(None)),
            schema,
            false,
            false,
            None,
        )?;
        let window = WindowAggExec::try_new(vec![expr], Arc::new(input), true)?;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(65536, 1.0)
            .build_arc()?;
        let ctx = TaskContext::default().with_runtime(Arc::clone(&runtime));
        let mut stream = window.execute(0, Arc::new(ctx))?;
        let first = stream.next().await.transpose()?.unwrap();
        assert!(runtime.disk_manager.used_disk_space() > 0);
        let mut rows = first.num_rows();
        while let Some(batch) = stream.next().await.transpose()? {
            let values = datafusion_common::cast::as_float64_array(batch.column(0))?;
            assert!(values.values().iter().all(|&v| v == 1.0));
            rows += batch.num_rows();
        }
        assert_eq!(rows, 32768);
        assert_eq!(runtime.disk_manager.used_disk_space(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn two_pass_windows_match_whole_partitions() -> Result<()> {
        use arrow::array::{BooleanArray, Int64Array};
        use datafusion_execution::runtime_env::RuntimeEnvBuilder;
        use datafusion_functions_window::{
            cume_dist::cume_dist_udwf,
            ntile::ntile_udwf,
            rank::{dense_rank_udwf, percent_rank_udwf, rank_udwf},
            row_number::row_number_udwf,
        };
        use datafusion_physical_expr_common::sort_expr::LexOrdering;

        let schema = Arc::new(Schema::new(vec![
            Field::new("part", DataType::Int64, false),
            Field::new("peer", DataType::Int64, true),
            Field::new("keep", DataType::Boolean, false),
        ]));
        // Both small partitions and partition boundaries inside a batch. The middle
        // partitions contain a NULL peer group spanning batches and >1024 distinct peers.
        let batches = (0..192)
            .map(|b| {
                let rows = b * 256..(b + 1) * 256;
                let part = |i: i64| {
                    if i < 3 {
                        0
                    } else if i < 24579 {
                        1
                    } else if i < 49151 {
                        2
                    } else {
                        3
                    }
                };
                let peer = |i: i64| {
                    let pos = i - match part(i) {
                        1 => 3,
                        2 => 24579,
                        3 => 49151,
                        _ => 0,
                    };
                    (pos >= 768).then_some(pos / 3)
                };
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(rows.clone().map(part))),
                        Arc::new(Int64Array::from_iter(rows.clone().map(peer))),
                        Arc::new(BooleanArray::from_iter(rows.map(|i| Some(i % 3 == 0)))),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let p = crate::expressions::col("part", &schema)?;
        let v = crate::expressions::col("peer", &schema)?;
        let order = PhysicalSortExpr::new_default(Arc::clone(&v));
        let sorted = LexOrdering::new([
            PhysicalSortExpr::new_default(Arc::clone(&p)),
            order.clone(),
        ])
        .unwrap();
        let frame = Arc::new(WindowFrame::new(None));
        let mut exprs = vec![];
        for fun in [
            percent_rank_udwf(),
            cume_dist_udwf(),
            ntile_udwf(),
            rank_udwf(),
            dense_rank_udwf(),
            row_number_udwf(),
        ] {
            let args = if fun.name() == "ntile" {
                vec![crate::expressions::lit(11i64)]
            } else {
                vec![]
            };
            let name = fun.name().to_string();
            exprs.push(create_window_expr(
                &WindowFunctionDefinition::WindowUDF(fun),
                name,
                &args,
                std::slice::from_ref(&p),
                std::slice::from_ref(&order),
                Arc::clone(&frame),
                Arc::clone(&schema),
                false,
                false,
                None,
            )?);
        }
        exprs.push(create_window_expr(
            &WindowFunctionDefinition::AggregateUDF(count_udaf()),
            "filtered_count".into(),
            &[v],
            &[p],
            &[],
            frame,
            Arc::clone(&schema),
            false,
            false,
            Some(crate::expressions::col("keep", &schema)?),
        )?);
        let run = |batches, limit| {
            let input = Arc::new(
                TestMemoryExec::try_new(&[batches], Arc::clone(&schema), None)?
                    .try_with_sort_information(vec![sorted.clone()])?,
            );
            let window = WindowAggExec::try_new(exprs.clone(), input, true)?;
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_limit(limit, 1.0)
                .build_arc()?;
            let stream = window
                .execute(0, Arc::new(TaskContext::default().with_runtime(runtime)))?;
            Ok::<_, DataFusionError>((window, stream))
        };
        let oversized = concat_batches(&schema, &batches)?;
        let (reference, stream) = run(batches.clone(), 32 << 20)?;
        let expected =
            concat_batches(&reference.schema(), &crate::common::collect(stream).await?)?;
        for input in [batches, vec![oversized]] {
            let (window, stream) = run(input, 128 << 10)?;
            let actual =
                concat_batches(&window.schema(), &crate::common::collect(stream).await?)?;
            assert_eq!(actual, expected);
            assert!(window.metrics().unwrap().spill_count().unwrap() > 0);
        }
        Ok(())
    }
}
