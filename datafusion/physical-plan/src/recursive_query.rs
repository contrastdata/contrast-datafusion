// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Defines the recursive query plan

use std::any::Any;
use std::sync::Arc;
use std::task::{Context, Poll};

use super::work_table::{ReservedBatches, WorkTable};
use crate::aggregates::group_values::{GroupValues, new_group_values};
use crate::aggregates::order::GroupClustering;
use crate::common::project_plan_to_schema;
use crate::execution_plan::{Boundedness, EmissionType, reset_plan_states};
use crate::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, RecordOutput,
};
use crate::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    RecordBatchStream, ReplaceChildrenOptions, SendableRecordBatchStream,
};
use arrow::array::{BooleanArray, BooleanBuilder};
use arrow::compute::filter_record_batch;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{
    DataFusionError, RecursionLimits, Result, exec_datafusion_err,
    internal_datafusion_err,
};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::{EquivalenceProperties, Partitioning};

use futures::{Stream, StreamExt, ready};

/// Recursive query execution plan.
///
/// This plan has two components: a base part (the static term) and
/// a dynamic part (the recursive term). The execution will start from
/// the base, and as long as the previous iteration produced at least
/// a single new row (taking care of the distinction) the recursive
/// part will be continuously executed.
///
/// Before each execution of the dynamic part, the rows from the previous
/// iteration will be available in a "working table" (not a real table,
/// can be only accessed using a continuance operation).
///
/// The recursive term may refer to the working table more than once.
///
/// A recursion that never ends runs until one of its [`RecursionLimits`]
/// is reached or no more rows are read. There are no limits by default.
#[derive(Debug, Clone)]
pub struct RecursiveQueryExec {
    /// Name of the query handler
    name: String,
    /// The working table of cte
    work_table: Arc<WorkTable>,
    /// The base part (static term)
    static_term: Arc<dyn ExecutionPlan>,
    /// The dynamic part (recursive term)
    recursive_term: Arc<dyn ExecutionPlan>,
    /// Distinction
    is_distinct: bool,
    /// How far the recursion may go before the query fails
    limits: RecursionLimits,
    /// The number of rows after which the query ends
    fetch: Option<usize>,
    /// Execution metrics
    metrics: ExecutionPlanMetricsSet,
    /// Cache holding plan properties like equivalences, output partitioning etc.
    cache: Arc<PlanProperties>,
}

impl RecursiveQueryExec {
    /// Create a new RecursiveQueryExec
    pub fn try_new(
        name: String,
        output_schema: SchemaRef,
        static_term: Arc<dyn ExecutionPlan>,
        recursive_term: Arc<dyn ExecutionPlan>,
        is_distinct: bool,
    ) -> Result<Self> {
        // Each recursive query needs its own work table
        let work_table = Arc::new(WorkTable::new(name.clone()));
        // Use the same work table for both the WorkTableExec and the recursive term
        let static_term = project_plan_to_schema(static_term, &output_schema)?;
        let recursive_term = assign_work_table(recursive_term, &work_table)?;
        let recursive_term = project_plan_to_schema(recursive_term, &output_schema)?;
        let cache = Self::compute_properties(output_schema);
        Ok(RecursiveQueryExec {
            name,
            static_term,
            recursive_term,
            is_distinct,
            limits: RecursionLimits::default(),
            fetch: None,
            work_table,
            metrics: ExecutionPlanMetricsSet::new(),
            cache: Arc::new(cache),
        })
    }

    /// Returns this query with `limits` on its recursion
    pub fn with_limits(mut self, limits: RecursionLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns this query ending after `fetch` rows
    pub fn with_fetch(mut self, fetch: Option<usize>) -> Self {
        self.fetch = fetch;
        self
    }

    /// Ref to name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Ref to static term
    pub fn static_term(&self) -> &Arc<dyn ExecutionPlan> {
        &self.static_term
    }

    /// Ref to recursive term
    pub fn recursive_term(&self) -> &Arc<dyn ExecutionPlan> {
        &self.recursive_term
    }

    /// is distinct
    pub fn is_distinct(&self) -> bool {
        self.is_distinct
    }

    /// How far the recursion may go before the query fails
    pub fn limits(&self) -> RecursionLimits {
        self.limits
    }

    /// This function creates the cache object that stores the plan properties such as schema, equivalence properties, ordering, partitioning, etc.
    fn compute_properties(schema: SchemaRef) -> PlanProperties {
        let eq_properties = EquivalenceProperties::new(schema);

        PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        )
    }
}

impl ExecutionPlan for RecursiveQueryExec {
    fn name(&self) -> &'static str {
        "RecursiveQueryExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.static_term, &self.recursive_term]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    // TODO: control these hints and see whether we can
    // infer some from the child plans (static/recursive terms).
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn required_input_distribution(&self) -> Vec<crate::Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> crate::InputDistributionRequirements {
        crate::InputDistributionRequirements::new(vec![
            crate::Distribution::SinglePartition,
            crate::Distribution::SinglePartition,
        ])
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        RecursiveQueryExec::try_new(
            self.name.clone(),
            self.schema(),
            Arc::clone(&children[0]),
            Arc::clone(&children[1]),
            self.is_distinct,
        )
        .map(|e| Arc::new(e.with_limits(self.limits).with_fetch(self.fetch)) as _)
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
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // TODO: we might be able to handle multiple partitions in the future.
        if partition != 0 {
            return Err(internal_datafusion_err!(
                "RecursiveQueryExec got an invalid partition {partition} (expected 0)"
            ));
        }

        let static_stream = self.static_term.execute(partition, Arc::clone(&context))?;
        let baseline_metrics = BaselineMetrics::new(&self.metrics, partition);
        Ok(Box::pin(RecursiveQueryStream::new(
            context,
            Arc::clone(&self.work_table),
            Arc::clone(&self.recursive_term),
            static_stream,
            self.is_distinct,
            self.limits,
            self.fetch,
            baseline_metrics,
        )?))
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        Some(Arc::new(self.clone().with_fetch(limit)))
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

impl DisplayAs for RecursiveQueryExec {
    fn fmt_as(
        &self,
        t: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "RecursiveQueryExec: name={}, is_distinct={}{}",
                    self.name, self.is_distinct, self.limits
                )?;
                match self.fetch {
                    Some(fetch) => write!(f, ", fetch={fetch}"),
                    None => Ok(()),
                }
            }
            DisplayFormatType::TreeRender => {
                // TODO: collect info
                write!(f, "")
            }
        }
    }
}

/// The actual logic of the recursive queries happens during the streaming
/// process. A simplified version of the algorithm is the following:
///
/// buffer = []
///
/// while batch := static_stream.next():
///    buffer.push(batch)
///    yield buffer
///
/// while buffer.len() > 0:
///    sender, receiver = Channel()
///    register_continuation(handle_name, receiver)
///    sender.send(buffer.drain())
///    recursive_stream = recursive_term.execute()
///    while batch := recursive_stream.next():
///        buffer.append(batch)
///        yield buffer
struct RecursiveQueryStream {
    /// The context to be used for managing handlers & executing new tasks
    task_context: Arc<TaskContext>,
    /// The working table state, representing the self referencing cte table
    work_table: Arc<WorkTable>,
    /// The dynamic part (recursive term) as is (without being executed)
    recursive_term: Arc<dyn ExecutionPlan>,
    /// The static part (static term) as a stream. If the processing of this
    /// part is completed, then it will be None.
    static_stream: Option<SendableRecordBatchStream>,
    /// The dynamic part (recursive term) as a stream. If the processing of this
    /// part has not started yet, or has been completed, then it will be None.
    recursive_stream: Option<SendableRecordBatchStream>,
    /// The schema of the output.
    schema: SchemaRef,
    /// In-memory buffer for storing a copy of the current results. Will be
    /// cleared after each iteration.
    buffer: Vec<RecordBatch>,
    /// Tracks the memory used by the buffer
    reservation: MemoryReservation,
    /// If the distinct flag is set, then we use this hash table to remove duplicates from result and work tables
    distinct_deduplicator: Option<DistinctDeduplicator>,
    /// How far the recursion may go before the query fails
    limits: RecursionLimits,
    /// The number of rows after which the query ends
    fetch: Option<usize>,
    /// The level whose rows are being read: 0 for the static term
    level: usize,
    /// The number of rows of all levels so far
    rows: usize,
    /// Metrics.
    baseline_metrics: BaselineMetrics,
}

impl RecursiveQueryStream {
    /// Create a new recursive query stream
    #[expect(clippy::too_many_arguments)]
    fn new(
        task_context: Arc<TaskContext>,
        work_table: Arc<WorkTable>,
        recursive_term: Arc<dyn ExecutionPlan>,
        static_stream: SendableRecordBatchStream,
        is_distinct: bool,
        limits: RecursionLimits,
        fetch: Option<usize>,
        baseline_metrics: BaselineMetrics,
    ) -> Result<Self> {
        let schema = static_stream.schema();
        let reservation =
            MemoryConsumer::new("RecursiveQuery").register(task_context.memory_pool());
        let distinct_deduplicator = is_distinct
            .then(|| DistinctDeduplicator::new(Arc::clone(&schema), &task_context))
            .transpose()?;
        Ok(Self {
            task_context,
            work_table,
            recursive_term,
            static_stream: Some(static_stream),
            recursive_stream: None,
            schema,
            buffer: vec![],
            reservation,
            distinct_deduplicator,
            limits,
            fetch,
            level: 0,
            rows: 0,
            baseline_metrics,
        })
    }

    /// Push a clone of the given batch to the in memory buffer, and then return
    /// a poll with it.
    fn push_batch(
        mut self: std::pin::Pin<&mut Self>,
        mut batch: RecordBatch,
    ) -> Poll<Option<Result<RecordBatch>>> {
        let baseline_metrics = self.baseline_metrics.clone();

        if let Some(deduplicator) = &mut self.distinct_deduplicator {
            let _timer_guard = baseline_metrics.elapsed_compute().timer();
            batch = deduplicator.deduplicate(&batch)?;
        }

        if batch.num_rows() > 0 {
            if let Err(e) = self.limits.check_level(self.level) {
                return self.fail(e);
            }
            self.rows += batch.num_rows();
            match self.fetch {
                Some(fetch) if self.rows >= fetch => {
                    // No other row is read, so the recursion ends here.
                    let end = batch.num_rows() - (self.rows - fetch);
                    let batch = batch.slice(0, end);
                    self.finish();
                    (&batch).record_output(&baseline_metrics);
                    return Poll::Ready(Some(Ok(batch)));
                }
                Some(_) => {}
                None => {
                    if let Err(e) = self.limits.check_rows(self.rows) {
                        return self.fail(e);
                    }
                }
            }
        }

        if let Err(e) = self.reservation.try_grow(batch.get_array_memory_size()) {
            return Poll::Ready(Some(Err(e)));
        }
        self.buffer.push(batch.clone());
        (&batch).record_output(&baseline_metrics);
        Poll::Ready(Some(Ok(batch)))
    }

    /// End the query, dropping the plans and rows that it holds.
    fn finish(&mut self) {
        self.static_stream = None;
        self.recursive_stream = None;
        self.work_table.clear();
        self.buffer.clear();
        self.reservation.free();
        self.distinct_deduplicator = None;
    }

    /// End the query with an error.
    fn fail(&mut self, error: DataFusionError) -> Poll<Option<Result<RecordBatch>>> {
        self.finish();
        Poll::Ready(Some(Err(error)))
    }

    /// Start polling for the next iteration, will be called either after the static term
    /// is completed or another term is completed. It will follow the algorithm above on
    /// to check whether the recursion has ended.
    fn poll_next_iteration(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        let total_length = self
            .buffer
            .iter()
            .fold(0, |acc, batch| acc + batch.num_rows());

        if total_length == 0 {
            self.finish();
            return Poll::Ready(None);
        }
        self.level += 1;

        // Update the work table with the current buffer
        let reserved_batches = ReservedBatches::new(
            std::mem::take(&mut self.buffer),
            self.reservation.take(),
        );
        self.work_table.update(reserved_batches);

        // We always execute (and re-execute iteratively) the first partition.
        // Downstream plans should not expect any partitioning.
        let partition = 0;

        let recursive_plan = reset_plan_states(Arc::clone(&self.recursive_term))?;
        self.recursive_stream =
            Some(recursive_plan.execute(partition, Arc::clone(&self.task_context))?);
        self.poll_next(cx)
    }
}

/// Has each reference to the working table in `plan` read `work_table`.
fn assign_work_table(
    plan: Arc<dyn ExecutionPlan>,
    work_table: &Arc<WorkTable>,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_down(|plan| {
        if let Some(new_plan) =
            plan.with_new_state(Arc::clone(work_table) as Arc<dyn Any + Send + Sync>)
        {
            return Ok(Transformed::yes(new_plan));
        }
        // The recursive term of a nested query of the same name refers to the
        // nested query, whose static term may still refer to this one.
        if let Some(nested) = plan.downcast_ref::<RecursiveQueryExec>()
            && nested.name == work_table.name()
        {
            let static_term =
                assign_work_table(Arc::clone(&nested.static_term), work_table)?;
            let recursive_term = Arc::clone(&nested.recursive_term);
            let nested = plan.replace_children(
                vec![static_term, recursive_term],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
            return Ok(Transformed::new(nested, true, TreeNodeRecursion::Jump));
        }
        Ok(Transformed::no(plan))
    })
    .data()
}

impl Stream for RecursiveQueryStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        if let Some(static_stream) = &mut self.static_stream {
            // While the static term's stream is available, we'll be forwarding the batches from it (also
            // saving them for the initial iteration of the recursive term).
            let batch_result = ready!(static_stream.poll_next_unpin(cx));
            match &batch_result {
                None => {
                    // Once this is done, we can start running the setup for the recursive term.
                    self.static_stream = None;
                    self.poll_next_iteration(cx)
                }
                Some(Ok(batch)) => self.push_batch(batch.clone()),
                _ => Poll::Ready(batch_result),
            }
        } else if let Some(recursive_stream) = &mut self.recursive_stream {
            let batch_result = ready!(recursive_stream.poll_next_unpin(cx));
            match batch_result {
                None => {
                    self.recursive_stream = None;
                    self.poll_next_iteration(cx)
                }
                Some(Ok(batch)) => self.push_batch(batch),
                _ => Poll::Ready(batch_result),
            }
        } else {
            Poll::Ready(None)
        }
    }
}

impl RecordBatchStream for RecursiveQueryStream {
    /// Get the schema
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

/// Deduplicator based on a hash table.
struct DistinctDeduplicator {
    /// Grouped rows used for distinct
    group_values: Box<dyn GroupValues>,
    reservation: MemoryReservation,
    intern_output_buffer: Vec<usize>,
}

impl DistinctDeduplicator {
    fn new(schema: SchemaRef, task_context: &TaskContext) -> Result<Self> {
        let group_values = new_group_values(schema, &GroupClustering::None)?;
        let reservation = MemoryConsumer::new("RecursiveQueryHashTable")
            .register(task_context.memory_pool());
        Ok(Self {
            group_values,
            reservation,
            intern_output_buffer: Vec::new(),
        })
    }

    /// Remove duplicated rows from the given batch, keeping a state between batches.
    ///
    /// We use a hash table to allocate new group ids for the new rows.
    /// [`GroupValues`] allocate increasing group ids.
    /// Hence, if groups (i.e., rows) are new, then they have ids >= length before interning, we keep them.
    /// We also detect duplicates by enforcing that group ids are increasing.
    fn deduplicate(&mut self, batch: &RecordBatch) -> Result<RecordBatch> {
        let size_before = self.group_values.len();
        let additional = batch.num_rows();
        self.intern_output_buffer
            .try_reserve(additional)
            .map_err(|e| {
                exec_datafusion_err!(
                    "failed to reserve {additional} recursive query group ids: {e}"
                )
            })?;
        self.group_values
            .intern(batch.columns(), &mut self.intern_output_buffer)?;
        let mask = new_groups_mask(&self.intern_output_buffer, size_before);
        self.intern_output_buffer.clear();
        // We update the reservation to reflect the new size of the hash table.
        self.reservation.try_resize(self.group_values.size())?;
        Ok(filter_record_batch(batch, &mask)?)
    }
}

/// Return a mask, each element being true if, and only if, the element is greater than all previous elements and greater or equal than the provided max_already_seen_group_id
fn new_groups_mask(
    values: &[usize],
    mut max_already_seen_group_id: usize,
) -> BooleanArray {
    let mut output = BooleanBuilder::with_capacity(values.len());
    for value in values {
        if *value >= max_already_seen_group_id {
            output.append_value(true);
            max_already_seen_group_id = *value + 1; // We want to be increasing
        } else {
            output.append_value(false);
        }
    }
    output.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::collect;
    use crate::empty::EmptyExec;
    use crate::projection::ProjectionExec;
    use crate::test::TestMemoryExec;
    use crate::union::UnionExec;
    use crate::work_table::WorkTableExec;

    use arrow::array::{ArrayRef, AsArray, Int32Array};
    use arrow::datatypes::{DataType, Field, Int32Type, Schema};
    use datafusion_common::assert_contains;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{binary, col, lit};

    fn empty_exec(fields: Vec<Field>) -> Arc<dyn ExecutionPlan> {
        Arc::new(EmptyExec::new(Arc::new(Schema::new(fields))))
    }

    #[test]
    fn recursive_query_exec_projects_recursive_term_to_reconciled_schema() -> Result<()> {
        let static_term = empty_exec(vec![Field::new("value", DataType::Int32, false)]);
        let recursive_term =
            empty_exec(vec![Field::new("value + Int32(1)", DataType::Int32, false)]);

        let exec = RecursiveQueryExec::try_new(
            "numbers".to_string(),
            static_term.schema(),
            Arc::clone(&static_term),
            Arc::clone(&recursive_term),
            false,
        )?;

        assert_eq!(exec.schema(), static_term.schema());
        let projection = exec
            .recursive_term()
            .downcast_ref::<ProjectionExec>()
            .expect("recursive term should be aligned with ProjectionExec");
        assert!(Arc::ptr_eq(projection.input(), &recursive_term));
        assert!(!projection.schema().field(0).is_nullable());
        assert_eq!(projection.expr()[0].alias, "value");
        Ok(())
    }

    #[test]
    fn recursive_query_exec_reconciles_nullability() -> Result<()> {
        let static_term = empty_exec(vec![Field::new("value", DataType::Int32, false)]);
        let recursive_term =
            empty_exec(vec![Field::new("value + Int32(1)", DataType::Int32, true)]);
        let output_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            true,
        )]));

        let exec = RecursiveQueryExec::try_new(
            "numbers".to_string(),
            Arc::clone(&output_schema),
            static_term,
            recursive_term,
            false,
        )?;

        assert!(exec.schema().field(0).is_nullable());
        assert!(exec.static_term().schema().field(0).is_nullable());
        assert!(exec.recursive_term().schema().field(0).is_nullable());
        Ok(())
    }

    fn one() -> Result<Arc<dyn ExecutionPlan>> {
        let values: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        let batch = RecordBatch::try_from_iter(vec![("n", values)])?;
        Ok(TestMemoryExec::try_new_exec(
            &[vec![batch.clone()]],
            batch.schema(),
            None,
        )?)
    }

    /// The previous iteration's rows of the query `name`, plus `step`.
    fn add_to_previous(
        name: &str,
        step: i32,
        schema: &SchemaRef,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let table = WorkTableExec::new(name.to_string(), Arc::clone(schema), None)?;
        let sum = binary(col("n", schema)?, Operator::Plus, lit(step), schema)?;
        Ok(Arc::new(ProjectionExec::try_new(
            vec![(sum, "n".to_string())],
            Arc::new(table),
        )?))
    }

    /// A query that returns 1, 2, 3 and so on, and never ends by itself.
    fn endless(name: &str) -> Result<RecursiveQueryExec> {
        let first = one()?;
        let schema = first.schema();
        let next = add_to_previous(name, 1, &schema)?;
        RecursiveQueryExec::try_new(name.to_string(), schema, first, next, false)
    }

    async fn run(plan: RecursiveQueryExec) -> Result<Vec<i32>> {
        let context = Arc::new(TaskContext::default());
        let stream = plan.execute(0, Arc::clone(&context))?;
        let batches = collect(stream).await?;
        assert_eq!(context.memory_pool().reserved(), 0);
        Ok(batches
            .iter()
            .flat_map(|batch| batch.column(0).as_primitive::<Int32Type>().values().iter())
            .copied()
            .collect())
    }

    #[tokio::test]
    async fn a_recursion_that_does_not_end_fails_at_its_limits() -> Result<()> {
        let levels = RecursionLimits {
            levels: Some(3),
            rows: None,
        };
        let rows = RecursionLimits {
            levels: None,
            rows: Some(3),
        };
        let error = run(endless("t")?.with_limits(levels)).await.unwrap_err();
        assert_contains!(error.to_string(), "Recursion level limit 3 reached");
        let error = run(endless("t")?.with_limits(rows)).await.unwrap_err();
        assert_contains!(error.to_string(), "Recursion row limit 3 reached");
        Ok(())
    }

    #[tokio::test]
    async fn a_fetch_ends_the_recursion() -> Result<()> {
        let limits = RecursionLimits {
            levels: Some(5),
            rows: Some(2),
        };
        let plan = || Ok::<_, DataFusionError>(endless("t")?.with_limits(limits));
        assert_eq!(run(plan()?.with_fetch(Some(4))).await?, [1, 2, 3, 4]);
        assert_eq!(run(plan()?.with_fetch(Some(5))).await?, [1, 2, 3, 4, 5]);
        // The sixth row would be of a level over the limit.
        let error = run(plan()?.with_fetch(Some(6))).await.unwrap_err();
        assert_contains!(error.to_string(), "Recursion level limit 5 reached");
        Ok(())
    }

    #[tokio::test]
    async fn new_children_keep_the_limits_and_fetch() -> Result<()> {
        let limits = RecursionLimits {
            levels: Some(7),
            rows: Some(9),
        };
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(endless("t")?.with_limits(limits).with_fetch(Some(2)));
        let plan = reset_plan_states(plan)?;
        let plan = plan.downcast_ref::<RecursiveQueryExec>().unwrap();
        assert_eq!(plan.limits(), limits);
        assert_eq!(plan.fetch(), Some(2));
        Ok(())
    }

    #[tokio::test]
    async fn each_reference_reads_the_previous_iteration() -> Result<()> {
        let first = one()?;
        let schema = first.schema();
        let next = UnionExec::try_new(vec![
            add_to_previous("t", 1, &schema)?,
            add_to_previous("t", 10, &schema)?,
        ])?;
        let next = Arc::new(crate::coalesce_partitions::CoalescePartitionsExec::new(
            next,
        ));
        let plan =
            RecursiveQueryExec::try_new("t".to_string(), schema, first, next, false)?;
        let mut rows = run(plan.with_fetch(Some(7))).await?;
        rows.sort_unstable();
        assert_eq!(rows, [1, 2, 3, 11, 12, 12, 21]);
        Ok(())
    }

    #[tokio::test]
    async fn a_nested_query_of_the_same_name_reads_its_own_rows() -> Result<()> {
        // The nested query starts at the previous row of the outer one plus
        // 10, and returns two rows: the second refers to the nested query.
        let first = one()?;
        let schema = first.schema();
        let nested = RecursiveQueryExec::try_new(
            "t".to_string(),
            Arc::clone(&schema),
            add_to_previous("t", 10, &schema)?,
            add_to_previous("t", 100, &schema)?,
            false,
        )?
        .with_fetch(Some(2));
        let plan = RecursiveQueryExec::try_new(
            "t".to_string(),
            schema,
            first,
            Arc::new(nested),
            false,
        )?;
        assert_eq!(run(plan.with_fetch(Some(3))).await?, [1, 11, 111]);
        Ok(())
    }
}
