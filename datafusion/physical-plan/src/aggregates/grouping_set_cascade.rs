// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A partial aggregation over grouping sets that aggregates its input rows once, into the set
//! of all its group expressions, and each other set from the states of a finer set.
//!
//! ```text
//! GROUP BY ROLLUP (a, b, c)          input rows
//!                                         │  aggregated once, by (a, b, c): the root set
//!                                         ▼
//!                               states of (a, b, c) ──────────────► output
//!                                         │  merged by (a, b)
//!                                         ▼
//!                               states of (a, b) ─────────────────► output
//!                                         │  merged by (a)
//!                                         ▼
//!                                       ...
//! ```
//!
//! Each input row is hashed and compared once, by the root set, instead of once for each set:
//! TPC-DS q67's ROLLUP of eight keys hashed each row nine times. The root set runs in the
//! partial aggregation of a plain `GROUP BY` of all the expressions, so it takes that stream's
//! key encodings, preallocation, skipping and spilling. Every other set merges the states of
//! the smallest set already computed that holds all its expressions, usually far fewer rows
//! than the input.
//!
//! The output is exact because a partial aggregation may emit states for a group any number
//! of times: the final aggregation merges them. Each table of a set therefore follows one rule.
//! Every batch of states it emits, early when the memory pool refuses its growth or once its
//! input ends, goes to the output and is merged into the tables of the sets computed from it,
//! exactly once. The root set's states are emitted as its stream produces them.

use std::collections::VecDeque;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::array::{ArrayRef, BooleanArray, RecordBatch, new_null_array};
use arrow::datatypes::{Schema, SchemaRef};
use datafusion_common::{Result, internal_datafusion_err};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_expr::{EmitTo, GroupsAccumulator};
use futures::stream::{Stream, StreamExt};

use super::aggregate_hash_table::create_group_accumulator;
use super::group_id_array;
use super::group_values::{GroupValues, aggregate_sub_metrics, new_group_values};
use super::order::GroupClustering;
use super::{AggregateExec, aggregate_expressions, aggregate_metric_label};
use crate::metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder};
use crate::{ExecutionPlan, RecordBatchStream, SendableRecordBatchStream};

/// The grouping set that holds every group expression, if `groups` has it, by its null mask.
pub(super) fn root_set(groups: &[Vec<bool>]) -> Option<usize> {
    groups
        .iter()
        .position(|nulls| nulls.iter().all(|is_null| !is_null))
}

/// A table of the states of one grouping set other than the root.
struct SetTable {
    /// The index of the set in the aggregation's grouping sets.
    set: usize,
    /// The group expressions the set holds, by position.
    keys: Vec<usize>,
    /// The groups of the set's keys; `None` for the set of no keys, which has one group.
    group_values: Option<Box<dyn GroupValues>>,
    /// Whether the set of no keys holds its group.
    holds_empty_group: bool,
    accumulators: Vec<Box<dyn GroupsAccumulator>>,
    /// The tables computed from this one's states.
    children: Vec<usize>,
}

impl SetTable {
    fn size(&self) -> usize {
        self.group_values.as_ref().map_or(0, |values| values.size())
            + self
                .accumulators
                .iter()
                .map(|acc| acc.size())
                .sum::<usize>()
    }
}

/// Where a batch of states comes from: the root set's stream or a table.
#[derive(Clone, Copy)]
enum Source {
    Root,
    Table(usize),
}

/// See the [module documentation](self).
pub(crate) struct GroupingSetCascadeStream {
    /// The partial aggregation's schema: the group expressions, the grouping ID, the states.
    schema: SchemaRef,
    /// The states of the root set, without a grouping ID.
    input: SendableRecordBatchStream,
    /// The null mask of every grouping set, to write each set's grouping ID.
    groups: Vec<Vec<bool>>,
    /// The index of the root set in `groups`.
    root: usize,
    /// The columns of the states of each aggregate, by position in `schema`.
    state_columns: Vec<std::ops::Range<usize>>,
    /// The tables of the other sets, every table after the one it is computed from.
    tables: Vec<SetTable>,
    /// The tables computed from the root set's states.
    root_children: Vec<usize>,
    /// Batches ready to emit, and whether this stream derived them (rather than the root's).
    output: VecDeque<(RecordBatch, bool)>,
    batch_size: usize,
    /// The memory of all the tables.
    reservation: MemoryReservation,
    /// This stream's own compute and the rows it derives; the root's stream records its own.
    baseline_metrics: BaselineMetrics,
    /// State rows merged into the tables.
    merged_rows: Count,
    /// Tables emitted before their input ended because the pool refused their growth.
    early_emits: Count,
    group_indices: Vec<usize>,
    /// One NULL for each argument of each aggregate, to start the group of a set of no keys
    /// that no row reached.
    null_arguments: Vec<Vec<ArrayRef>>,
    /// Whether the root set's stream delivered any state.
    saw_rows: bool,
    input_done: bool,
    done: bool,
}

impl GroupingSetCascadeStream {
    /// The stream of `agg`, a partial aggregation over grouping sets that
    /// [`AggregateExec::grouping_set_cascade_root`] can take, for `partition`.
    pub(crate) fn new(
        agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        let root_agg = agg.grouping_set_cascade_root()?;
        let input = root_agg.execute(partition, Arc::clone(context))?;
        let schema = Arc::clone(&agg.schema);
        let groups = agg.group_by().groups().to_vec();
        let root = root_set(&groups).ok_or_else(|| {
            internal_datafusion_err!("grouping sets without a root set")
        })?;
        let num_keys = agg.group_by().expr().len();

        let mut state_columns = Vec::with_capacity(agg.aggr_expr().len());
        let mut start = num_keys + 1;
        for expr in agg.aggr_expr().iter() {
            let len = expr.state_fields()?.len();
            state_columns.push(start..start + len);
            start += len;
        }
        if start != schema.fields().len() {
            return Err(internal_datafusion_err!(
                "grouping set cascade expected {start} columns in the partial schema, found {}",
                schema.fields().len()
            ));
        }

        // The other sets, the ones holding most expressions first: a set is computed from the
        // smallest set before it, or the root, that holds every expression it holds.
        let mut order: Vec<usize> =
            (0..groups.len()).filter(|&set| set != root).collect();
        order.sort_by_key(|&set| {
            (
                std::cmp::Reverse(groups[set].iter().filter(|n| !**n).count()),
                set,
            )
        });
        let held = |set: usize| -> Vec<usize> {
            (0..num_keys).filter(|&key| !groups[set][key]).collect()
        };
        let mut tables: Vec<SetTable> = Vec::with_capacity(order.len());
        let mut root_children = vec![];
        for &set in &order {
            let keys = held(set);
            let parent = tables
                .iter()
                .enumerate()
                .filter(|(_, table)| keys.iter().all(|key| table.keys.contains(key)))
                .min_by_key(|(_, table)| table.keys.len())
                .map(|(index, _)| index);
            let key_schema = Arc::new(Schema::new(
                keys.iter()
                    .map(|&key| Arc::clone(&schema.fields()[key]))
                    .collect::<Vec<_>>(),
            ));
            let group_values = if keys.is_empty() {
                None
            } else {
                Some(new_group_values(key_schema, &GroupClustering::None)?)
            };
            let index = tables.len();
            tables.push(SetTable {
                set,
                keys,
                group_values,
                holds_empty_group: false,
                // The merges' metrics are a set of their own, which no plan shows: the root
                // set's partial aggregation shows the plan's.
                accumulators: agg
                    .aggr_expr()
                    .iter()
                    .zip(aggregate_sub_metrics(
                        &ExecutionPlanMetricsSet::new(),
                        partition,
                        agg.aggr_expr()
                            .iter()
                            .map(|expr| aggregate_metric_label(expr)),
                    ))
                    .map(|(expr, metrics)| create_group_accumulator(expr, metrics))
                    .collect::<Result<_>>()?,
                children: vec![],
            });
            match parent {
                Some(parent) => tables[parent].children.push(index),
                None => root_children.push(index),
            }
        }

        let null_arguments = aggregate_expressions(agg.aggr_expr(), &agg.mode, 0)?
            .iter()
            .map(|arguments| {
                arguments
                    .iter()
                    .map(|argument| {
                        Ok(new_null_array(&argument.data_type(&agg.input_schema)?, 1))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;

        let reservation = MemoryConsumer::new(format!("GroupingSetCascade[{partition}]"))
            .with_can_spill(true)
            .register(context.memory_pool());
        Ok(Self {
            schema,
            input,
            groups,
            root,
            state_columns,
            tables,
            root_children,
            output: VecDeque::new(),
            batch_size: context.session_config().batch_size().max(1),
            reservation,
            baseline_metrics: BaselineMetrics::new(&agg.metrics, partition),
            merged_rows: MetricBuilder::new(&agg.metrics)
                .counter("grouping_set_cascade_merged_rows", partition),
            early_emits: MetricBuilder::new(&agg.metrics)
                .counter("grouping_set_cascade_early_emits", partition),
            group_indices: vec![],
            null_arguments,
            saw_rows: false,
            input_done: false,
            done: false,
        })
    }

    /// A batch of the root set's states, with the root set's grouping ID.
    fn with_root_grouping_id(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let num_keys = self.groups[self.root].len();
        let mut columns = batch.columns().to_vec();
        columns.insert(
            num_keys,
            group_id_array(&self.groups[self.root], 0, 0, batch.num_rows())?,
        );
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }

    /// Sends `batch`, states of `source`, to the output and into the tables computed from it.
    fn deliver(&mut self, source: Source, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        self.saw_rows = true;
        let children = match source {
            Source::Root => self.root_children.clone(),
            Source::Table(index) => self.tables[index].children.clone(),
        };
        for child in children {
            self.merge(child, batch)?;
        }
        let derived = matches!(source, Source::Table(_));
        let rows = batch.num_rows();
        let mut offset = 0;
        while offset < rows {
            let len = self.batch_size.min(rows - offset);
            self.output.push_back((batch.slice(offset, len), derived));
            offset += len;
        }
        Ok(())
    }

    /// Merges `batch`, states of a finer set, into table `index`. If the pool refuses the
    /// table's growth, the table emits what it holds and starts again.
    fn merge(&mut self, index: usize, batch: &RecordBatch) -> Result<()> {
        let table = &mut self.tables[index];
        let keys: Vec<ArrayRef> = table
            .keys
            .iter()
            .map(|&key| Arc::clone(batch.column(key)))
            .collect();
        let total_groups = match table.group_values.as_mut() {
            Some(group_values) => {
                group_values.intern(&keys, &mut self.group_indices)?;
                group_values.len()
            }
            None => {
                self.group_indices.clear();
                self.group_indices.resize(batch.num_rows(), 0);
                table.holds_empty_group = true;
                1
            }
        };
        for (accumulator, columns) in
            table.accumulators.iter_mut().zip(self.state_columns.iter())
        {
            accumulator.merge_batch(
                &batch.columns()[columns.clone()],
                &self.group_indices,
                total_groups,
            )?;
        }
        self.merged_rows.add(batch.num_rows());
        if self.reservation.try_resize(self.tables_size()).is_err() {
            self.early_emits.add(1);
            self.emit(index)?;
            // What the tables hold now is counted, not refused: each emitted what it could.
            self.reservation.resize(self.tables_size());
        }
        Ok(())
    }

    fn tables_size(&self) -> usize {
        self.tables.iter().map(SetTable::size).sum()
    }

    /// Takes every group out of table `index` and delivers their states.
    fn emit(&mut self, index: usize) -> Result<()> {
        let table = &mut self.tables[index];
        let (keys, rows) = match table.group_values.as_mut() {
            Some(group_values) => {
                if group_values.is_empty() {
                    return Ok(());
                }
                let keys = group_values.emit(EmitTo::All)?;
                // Emitting all the groups keeps the table's map: clearing it makes the table
                // reusable, as the other streams do after they take every group.
                group_values.clear_shrink(0);
                let rows = keys.first().map(|key| key.len()).unwrap_or(0);
                (keys, rows)
            }
            None => {
                if !std::mem::take(&mut table.holds_empty_group) {
                    return Ok(());
                }
                (vec![], 1)
            }
        };
        let set = table.set;
        let mut held = keys.into_iter();
        let mut columns = Vec::with_capacity(self.schema.fields().len());
        for (key, is_null) in self.groups[set].iter().enumerate() {
            if *is_null {
                columns.push(new_null_array(self.schema.field(key).data_type(), rows));
            } else {
                columns.push(held.next().ok_or_else(|| {
                    internal_datafusion_err!("grouping set table emitted too few keys")
                })?);
            }
        }
        columns.push(group_id_array(&self.groups[set], 0, 0, rows)?);
        for accumulator in table.accumulators.iter_mut() {
            columns.extend(accumulator.state(EmitTo::All)?);
        }
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns)?;
        self.deliver(Source::Table(index), &batch)
    }

    /// Once the root set's states end: emits every table, each before those computed from it.
    ///
    /// A partition that no row reached still has the group of each set of no keys, the grand
    /// total, as the aggregation of every set from rows has: its aggregates as of no rows
    /// (`NULL` for `SUM`, `0` for `COUNT`), which the final aggregation merges with the other
    /// partitions' states.
    fn finish(&mut self) -> Result<()> {
        if !self.saw_rows {
            let no_row = BooleanArray::from(vec![false]);
            for table in self.tables.iter_mut().filter(|table| table.keys.is_empty()) {
                for (accumulator, arguments) in table
                    .accumulators
                    .iter_mut()
                    .zip(self.null_arguments.iter())
                {
                    accumulator.update_batch(arguments, &[0], Some(&no_row), 1)?;
                }
                table.holds_empty_group = true;
            }
        }
        for index in 0..self.tables.len() {
            self.emit(index)?;
        }
        self.reservation.free();
        Ok(())
    }
}

impl Stream for GroupingSetCascadeStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        loop {
            if let Some((batch, derived)) = self.output.pop_front() {
                if derived {
                    self.baseline_metrics.record_output(batch.num_rows());
                }
                return Poll::Ready(Some(Ok(batch)));
            }
            if self.done {
                return Poll::Ready(None);
            }
            if self.input_done {
                let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                let timer = elapsed_compute.timer();
                let result = self.finish();
                timer.done();
                self.done = true;
                if let Err(e) = result {
                    return Poll::Ready(Some(Err(e)));
                }
                continue;
            }
            match futures::ready!(self.input.poll_next_unpin(cx)) {
                Some(Ok(batch)) => {
                    let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                    let timer = elapsed_compute.timer();
                    let result = self
                        .with_root_grouping_id(&batch)
                        .and_then(|batch| self.deliver(Source::Root, &batch));
                    timer.done();
                    if let Err(e) = result {
                        self.done = true;
                        return Poll::Ready(Some(Err(e)));
                    }
                }
                Some(Err(e)) => {
                    self.done = true;
                    return Poll::Ready(Some(Err(e)));
                }
                None => self.input_done = true,
            }
        }
    }
}

impl RecordBatchStream for GroupingSetCascadeStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int32Array, Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::test_util::batches_to_sort_string;
    use datafusion_common::{Result, ScalarValue};
    use datafusion_execution::TaskContext;
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::memory_pool::FairSpillPool;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_expr::Operator;
    use datafusion_functions_aggregate::average::avg_udaf;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};
    use datafusion_functions_aggregate::sum::sum_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::{binary, cast, col, lit};

    use crate::ExecutionPlan;
    use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use crate::coalesce_partitions::CoalescePartitionsExec;
    use crate::common::collect;
    use crate::metrics::MetricValue;
    use crate::test::TestMemoryExec;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Int32, true),
            Field::new("c", DataType::Int64, false),
            Field::new("v", DataType::Int64, true),
        ]))
    }

    /// Three partitions of batches of `rows` rows, with NULLs in the keys `a` and `b` and in
    /// the value `v`.
    fn input(rows: usize) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = schema();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut partitions = vec![];
        for _ in 0..3 {
            let mut batches = vec![];
            for _ in 0..12 {
                let (mut a, mut b, mut c, mut v) = (vec![], vec![], vec![], vec![]);
                for _ in 0..rows {
                    let r = next();
                    a.push((r % 9 != 0).then(|| format!("category {}", r % 7)));
                    b.push((r % 11 != 0).then_some(((r >> 8) % 5) as i32));
                    c.push(((r >> 16) % 40) as i64);
                    v.push((r % 13 != 0).then_some(((r >> 24) % 1000) as i64 - 300));
                }
                batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from(a)),
                        Arc::new(Int32Array::from(b)),
                        Arc::new(Int64Array::from(c)),
                        Arc::new(Int64Array::from(v)),
                    ],
                )?);
            }
            partitions.push(batches);
        }
        Ok(TestMemoryExec::try_new_exec(&partitions, schema, None)?)
    }

    fn group_by(groups: Vec<Vec<bool>>) -> Result<PhysicalGroupBy> {
        let schema = schema();
        Ok(PhysicalGroupBy::new(
            vec![
                (col("a", &schema)?, "a".to_string()),
                (col("b", &schema)?, "b".to_string()),
                (col("c", &schema)?, "c".to_string()),
            ],
            vec![
                (lit(ScalarValue::Utf8(None)), "a".to_string()),
                (lit(ScalarValue::Int32(None)), "b".to_string()),
                (lit(ScalarValue::Int64(None)), "c".to_string()),
            ],
            groups,
            true,
        ))
    }

    fn context(cascade: bool, memory: Option<usize>) -> Arc<TaskContext> {
        let config = SessionConfig::new()
            .with_batch_size(16)
            .set_bool("datafusion.execution.enable_grouping_set_cascade", cascade);
        let mut context = TaskContext::default().with_session_config(config);
        if let Some(memory) = memory {
            context = context.with_runtime(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(Arc::new(FairSpillPool::new(memory)))
                    .build_arc()
                    .unwrap(),
            );
        }
        Arc::new(context)
    }

    /// The final answer of the aggregation, and the partial aggregation's metrics by name.
    async fn run(
        groups: Vec<Vec<bool>>,
        cascade: bool,
        memory: Option<usize>,
    ) -> Result<(String, usize, usize)> {
        run_on(input(50)?, groups, cascade, memory).await
    }

    async fn run_on(
        input: Arc<dyn ExecutionPlan>,
        groups: Vec<Vec<bool>>,
        cascade: bool,
        memory: Option<usize>,
    ) -> Result<(String, usize, usize)> {
        let schema = input.schema();
        let v = col("v", &schema)?;
        let aggregates = vec![
            Arc::new(
                AggregateExprBuilder::new(sum_udaf(), vec![Arc::clone(&v)])
                    .schema(Arc::clone(&schema))
                    .alias("sum(v)")
                    .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![Arc::clone(&v)])
                    .schema(Arc::clone(&schema))
                    .alias("count(v)")
                    .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(min_udaf(), vec![Arc::clone(&v)])
                    .schema(Arc::clone(&schema))
                    .alias("min(v)")
                    .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(max_udaf(), vec![Arc::clone(&v)])
                    .schema(Arc::clone(&schema))
                    .alias("max(v)")
                    .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(
                    avg_udaf(),
                    vec![cast(Arc::clone(&v), &schema, DataType::Float64)?],
                )
                .schema(Arc::clone(&schema))
                .alias("avg(v)")
                .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![lit(1i8)])
                    .schema(Arc::clone(&schema))
                    .alias("count(1)")
                    .build()?,
            ),
            Arc::new(
                AggregateExprBuilder::new(sum_udaf(), vec![Arc::clone(&v)])
                    .schema(Arc::clone(&schema))
                    .alias("sum(v) FILTER (WHERE b > 1)")
                    .build()?,
            ),
        ];
        let mut filters = vec![None; aggregates.len() - 1];
        filters.push(Some(binary(
            col("b", &schema)?,
            Operator::Gt,
            lit(1i32),
            &schema,
        )?));
        let group_by = group_by(groups)?;
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            filters,
            input,
            Arc::clone(&schema),
        )?);
        let final_ = Arc::new(AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggregates.clone(),
            vec![None; aggregates.len()],
            Arc::new(CoalescePartitionsExec::new(
                Arc::clone(&partial) as Arc<dyn ExecutionPlan>
            )),
            schema,
        )?);
        let batches = collect(final_.execute(0, context(cascade, memory))?).await?;
        let metrics = partial.metrics().unwrap();
        let counter = |name: &str| {
            metrics
                .iter()
                .filter_map(|m| match m.value() {
                    MetricValue::Count { name: n, count } if n == name => {
                        Some(count.value())
                    }
                    _ => None,
                })
                .sum::<usize>()
        };
        Ok((
            batches_to_sort_string(&batches),
            counter("grouping_set_cascade_merged_rows"),
            counter("grouping_set_cascade_early_emits"),
        ))
    }

    fn rollup() -> Vec<Vec<bool>> {
        vec![
            vec![false, false, false],
            vec![false, false, true],
            vec![false, true, true],
            vec![true, true, true],
        ]
    }

    fn cube() -> Vec<Vec<bool>> {
        (0..8u8)
            .map(|bits| (0..3).map(|i| bits & (1 << i) != 0).collect())
            .collect()
    }

    /// Sets in no particular order, with the root set last.
    fn sets() -> Vec<Vec<bool>> {
        vec![
            vec![true, false, true],
            vec![false, true, false],
            vec![true, true, true],
            vec![true, false, false],
            vec![false, false, false],
        ]
    }

    #[tokio::test]
    async fn cascade_answers_as_every_set_from_rows() -> Result<()> {
        for groups in [rollup(), cube(), sets()] {
            let (expected, merged, _) = run(groups.clone(), false, None).await?;
            assert_eq!(merged, 0, "the cascade is off");
            let (actual, merged, _) = run(groups.clone(), true, None).await?;
            assert!(merged > 0, "the cascade ran for {groups:?}");
            assert_eq!(actual, expected, "grouping sets {groups:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn cascade_answers_as_every_set_from_rows_when_tables_emit_early() -> Result<()>
    {
        for groups in [rollup(), cube()] {
            let (expected, _, _) = run(groups.clone(), false, None).await?;
            let (actual, merged, early) =
                run(groups.clone(), true, Some(64 * 1024)).await?;
            assert!(merged > 0);
            assert!(
                early > 0,
                "the pool refused a table's growth for {groups:?}"
            );
            assert_eq!(actual, expected, "grouping sets {groups:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn sets_without_the_root_set_keep_their_stream() -> Result<()> {
        let groups = vec![vec![false, true, false], vec![true, false, false]];
        let (expected, _, _) = run(groups.clone(), false, None).await?;
        let (actual, merged, _) = run(groups, true, None).await?;
        assert_eq!(merged, 0);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn empty_input_answers_as_every_set_from_rows() -> Result<()> {
        for groups in [rollup(), cube()] {
            let empty = || -> Result<Arc<dyn ExecutionPlan>> {
                Ok(TestMemoryExec::try_new_exec(
                    &[vec![], vec![]],
                    schema(),
                    None,
                )?)
            };
            let (expected, _, _) = run_on(empty()?, groups.clone(), false, None).await?;
            let (actual, _, _) = run_on(empty()?, groups.clone(), true, None).await?;
            assert_eq!(actual, expected, "grouping sets {groups:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn partitions_without_rows_answer_as_every_set_from_rows() -> Result<()> {
        let one_batch = input(50)?;
        let batch = collect(one_batch.execute(0, context(false, None))?).await?;
        let partitions = vec![vec![], batch, vec![]];
        for groups in [rollup(), cube()] {
            let plan = || -> Result<Arc<dyn ExecutionPlan>> {
                Ok(TestMemoryExec::try_new_exec(&partitions, schema(), None)?)
            };
            let (expected, _, _) = run_on(plan()?, groups.clone(), false, None).await?;
            let (actual, merged, _) = run_on(plan()?, groups.clone(), true, None).await?;
            assert!(merged > 0);
            assert_eq!(actual, expected, "grouping sets {groups:?}");
        }
        Ok(())
    }

    /// The states of a ROLLUP over `keys` from one partition, with the cascade on or off, and
    /// the rows its partial aggregation passed on unaggregated.
    async fn rollup_states(keys: Vec<i64>, cascade: bool) -> Result<(usize, usize)> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("g", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batches = keys
            .chunks(8192)
            .map(|k| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(k.to_vec())),
                        Arc::new(Int64Array::from(
                            k.iter().map(|k| k % 7).collect::<Vec<_>>(),
                        )),
                        Arc::new(Int64Array::from(vec![1i64; k.len()])),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let group_by = PhysicalGroupBy::new(
            vec![
                (col("k", &schema)?, "k".to_string()),
                (col("g", &schema)?, "g".to_string()),
            ],
            vec![
                (lit(ScalarValue::Int64(None)), "k".to_string()),
                (lit(ScalarValue::Int64(None)), "g".to_string()),
            ],
            vec![vec![false, false], vec![true, false], vec![true, true]],
            true,
        );
        let aggregates = vec![Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("sum(v)")
                .build()?,
        )];
        let partial = AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            aggregates,
            vec![None],
            input,
            Arc::clone(&schema),
        )?;
        let config = SessionConfig::new()
            .with_batch_size(8192)
            .set_bool("datafusion.execution.enable_grouping_set_cascade", cascade);
        let context = Arc::new(TaskContext::default().with_session_config(config));
        let states = collect(partial.execute(0, context)?)
            .await?
            .iter()
            .map(|batch| batch.num_rows())
            .sum();
        let skipped = partial
            .metrics()
            .unwrap()
            .iter()
            .filter_map(|m| match m.value() {
                MetricValue::Count { name, count }
                    if name == "skipped_aggregation_rows" =>
                {
                    Some(count.value())
                }
                _ => None,
            })
            .sum();
        Ok((states, skipped))
    }

    /// Keys that come back after more groups than a cache holds, as every item comes back on
    /// each date of an inventory sorted by date: the root set's table grows to hold them, as the
    /// aggregation of every set from rows does, rather than emitting each time it outgrows the
    /// cache, which would leave its states as many as its rows.
    #[tokio::test]
    async fn the_root_set_grows_past_the_cache_for_keys_that_come_back() -> Result<()> {
        // 80,000 keys, in 10 runs of 8,000 groups of 10 rows, three times over.
        let keys: Vec<i64> = (0..3)
            .flat_map(|_| {
                (0..800_000i64).map(|i| (i / 80_000) * 8_000 + (i % 80_000) / 10)
            })
            .collect();
        // (k, g): 80,000 groups; (g): 7; (): 1.
        assert_eq!(rollup_states(keys.clone(), false).await?, (80_008, 0));
        assert_eq!(rollup_states(keys, true).await?, (80_008, 0));
        Ok(())
    }

    /// Keys that are all new in the rows a plain `GROUP BY` probes, and come back after: the
    /// root set looks further before it stops aggregating.
    #[tokio::test]
    async fn the_root_set_probes_further_for_keys_that_come_back() -> Result<()> {
        // 150,000 keys, ten times over: the first 100,000 rows are 100,000 groups.
        let keys: Vec<i64> = (0..1_500_000i64).map(|i| i % 150_000).collect();
        assert_eq!(rollup_states(keys.clone(), false).await?, (150_008, 0));
        assert_eq!(rollup_states(keys, true).await?, (150_008, 0));
        Ok(())
    }

    /// Keys that never come back: the root set stops aggregating and passes its rows on as
    /// states, which the other sets and the final aggregation merge.
    #[tokio::test]
    async fn the_root_set_stops_aggregating_keys_that_do_not_come_back() -> Result<()> {
        let keys: Vec<i64> = (0..1_500_000i64).collect();
        // The aggregation of every set from rows aggregates them all.
        assert_eq!(rollup_states(keys.clone(), false).await?, (1_500_008, 0));
        let (states, skipped) = rollup_states(keys, true).await?;
        assert_eq!(states, 1_500_008);
        assert!(skipped > 0, "the root set passed rows on unaggregated");
        Ok(())
    }
}
