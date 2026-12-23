// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ParallelMerge`] merges sorted streams with several tasks at once.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::metrics::{BaselineMetrics, RecordOutput};
use crate::sorts::streaming_merge::StreamingMergeBuilder;
use crate::stream::RecordBatchStreamAdapter;
use crate::{RecordBatchStream, SendableRecordBatchStream};

use arrow::array::{ArrayRef, RecordBatch};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion_common::utils::get_available_parallelism;
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryPool, MemoryReservation, UnboundedMemoryPool,
};
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use futures::{StreamExt, TryStreamExt};
use tokio::runtime::{Handle, RuntimeFlavor};

/// The most batches of one input that a window waits for.
const WINDOW_BATCHES: usize = 4;

/// How many batches of each input are produced ahead of the windows.
pub(super) const INPUT_BUFFER: usize = 2;

/// The memory of the batches at which a window stops waiting for more of them.
const WINDOW_BYTES: usize = 16 * 1024 * 1024;

/// A limit of fewer rows is left to one task: it needs few of the rows that
/// windows would read ahead.
const MIN_FETCH: usize = 256 * 1024;

/// Merges sorted streams into one sorted stream like
/// [`StreamingMergeBuilder`], but in several tasks.
///
/// The rows that the inputs have delivered are cut into windows. The first key
/// that ends what an input delivered bounds a window: no row up to it can come
/// later, from any input, so the window holds the next rows of the result and
/// is merged independently of the windows after it. Finding the bound takes a
/// few comparisons for each input, so one task cuts windows for many that merge
/// them. The merged windows are returned in order.
///
/// ```text
///  input 0  1 3 5 | 8 9       the inputs delivered keys up to 9, 6 and 12,
///  input 1  2 4 6 |           so the window holds the keys up to 6
///  input 2  1 6   | 7 12
/// ```
///
/// Rows with equal keys keep the order of the inputs.
pub(super) struct ParallelMerge {
    inputs: Vec<Input>,
    expr: LexOrdering,
    converter: RowConverter,
    schema: SchemaRef,
    metrics: BaselineMetrics,
    batch_size: usize,
    /// How many rows are left to return, if there is a limit.
    fetch: Option<usize>,
    /// How many of those rows are not part of a window yet.
    fetch_uncut: Option<usize>,
    round_robin_tie_breaker: bool,
    reservation: MemoryReservation,
    /// How many batches of each input the next window waits for.
    window_batches: usize,
    /// How many windows are merged at a time.
    parallelism: usize,
    merging: VecDeque<SpawnedTask<Result<Merged>>>,
    /// The merged window that is being returned.
    merged: Option<Merged>,
    /// Merges what is left in one task, after memory ran out.
    rest: Option<SendableRecordBatchStream>,
    all_cut: bool,
}

/// A stream and what it delivered that is not yet part of a window.
struct Input {
    /// `None` once it ended.
    stream: Option<SendableRecordBatchStream>,
    batches: VecDeque<Batch>,
}

struct Batch {
    batch: RecordBatch,
    /// The sort keys of the rows.
    keys: Vec<ArrayRef>,
    /// The key of the last row.
    last: OwnedRow,
    size: usize,
}

struct Merged {
    batches: std::vec::IntoIter<RecordBatch>,
    /// Accounts for the batches until they have been returned.
    _reservation: MemoryReservation,
}

enum Cut {
    /// The batches of each input, and the memory they hold.
    Window(Vec<Vec<RecordBatch>>, MemoryReservation),
    OutOfMemory(DataFusionError),
    End,
}

/// How many tasks can merge `inputs` streams sorted by `expr` in parallel, or
/// `None` if one task should merge them.
pub(super) fn merge_parallelism(
    inputs: usize,
    expr: &LexOrdering,
    schema: &SchemaRef,
    fetch: Option<usize>,
) -> Result<Option<usize>> {
    if inputs < 2 || fetch.is_some_and(|fetch| fetch < MIN_FETCH) {
        return Ok(None);
    }
    let mut sort_fields = Vec::with_capacity(expr.len());
    for sort_expr in expr.iter() {
        // The key of a single row would cost a conversion of its dictionary.
        let data_type = sort_expr.expr.data_type(schema)?;
        if data_type.is_nested() || matches!(data_type, DataType::Dictionary(_, _)) {
            return Ok(None);
        }
        sort_fields.push(SortField::new(data_type));
    }
    if !RowConverter::supports_fields(&sort_fields) {
        return Ok(None);
    }
    let Ok(handle) = Handle::try_current() else {
        return Ok(None);
    };
    if handle.runtime_flavor() != RuntimeFlavor::MultiThread {
        return Ok(None);
    }
    let parallelism = handle
        .metrics()
        .num_workers()
        .min(get_available_parallelism())
        .min(inputs);
    Ok((parallelism > 1).then_some(parallelism))
}

impl ParallelMerge {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn try_new(
        streams: Vec<SendableRecordBatchStream>,
        expr: LexOrdering,
        schema: SchemaRef,
        metrics: BaselineMetrics,
        batch_size: usize,
        fetch: Option<usize>,
        round_robin_tie_breaker: bool,
        reservation: MemoryReservation,
        parallelism: usize,
    ) -> Result<Self> {
        let sort_fields = expr
            .iter()
            .map(|sort_expr| {
                let data_type = sort_expr.expr.data_type(&schema)?;
                Ok(SortField::new_with_options(data_type, sort_expr.options))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            inputs: streams
                .into_iter()
                .map(|stream| Input {
                    stream: Some(stream),
                    batches: VecDeque::new(),
                })
                .collect(),
            expr,
            converter: RowConverter::new(sort_fields)?,
            schema,
            metrics,
            batch_size,
            fetch,
            fetch_uncut: fetch,
            round_robin_tie_breaker,
            reservation,
            window_batches: 1,
            parallelism,
            merging: VecDeque::new(),
            merged: None,
            rest: None,
            all_cut: false,
        })
    }

    pub(super) fn into_stream(self) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);
        let batches = futures::stream::try_unfold(self, |mut merge| async move {
            if merge.fetch == Some(0) {
                return Ok(None);
            }
            let Some(mut batch) = merge.next_batch().await? else {
                return Ok(None);
            };
            if let Some(fetch) = &mut merge.fetch {
                if batch.num_rows() > *fetch {
                    batch = batch.slice(0, *fetch);
                }
                *fetch -= batch.num_rows();
            }
            let batch = batch.record_output(&merge.metrics);
            Ok(Some((batch, merge)))
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, batches))
    }

    async fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(merged) = &mut self.merged {
                if let Some(batch) = merged.batches.next() {
                    return Ok(Some(batch));
                }
                self.merged = None;
            }
            if let Some(rest) = &mut self.rest {
                return rest.next().await.transpose();
            }
            let mut front = self.merging.pop_front();
            if self.all_cut || self.merging.len() + 1 >= self.parallelism {
                let Some(front) = front else {
                    return Ok(None);
                };
                self.merged = Some(join(front).await?);
                continue;
            }
            // Cut another window, unless the first is merged before the inputs
            // deliver enough for one.
            let cut = match &mut front {
                None => self.cut().await?,
                Some(first) => {
                    tokio::select! {
                        biased;
                        merged = &mut *first => {
                            self.merged = Some(unwind(merged)?);
                            continue;
                        }
                        cut = self.cut() => cut?,
                    }
                }
            };
            let first_is_merging = front.is_some();
            if let Some(front) = front {
                self.merging.push_front(front);
            }
            match cut {
                Cut::Window(batches, reservation) => {
                    if let Some(fetch) = &mut self.fetch_uncut {
                        let rows = batches.iter().flatten().map(RecordBatch::num_rows);
                        *fetch = fetch.saturating_sub(rows.sum());
                        self.all_cut = *fetch == 0;
                    }
                    let task = self.merge(batches, reservation)?;
                    self.merging.push_back(task);
                }
                Cut::End => self.all_cut = true,
                // Try again once the memory of the first window is free.
                Cut::OutOfMemory(_) if first_is_merging => {
                    if let Some(front) = self.merging.pop_front() {
                        self.merged = Some(join(front).await?);
                    }
                }
                Cut::OutOfMemory(error) => {
                    log::debug!("Merging in one task: {error}");
                    self.rest = Some(self.merge_rest()?);
                }
            }
        }
    }

    /// Waits for batches of the inputs and cuts the next window of them.
    ///
    /// Dropping the future loses no batch.
    async fn cut(&mut self) -> Result<Cut> {
        for index in 0..self.inputs.len() {
            loop {
                let waiting = self.inputs[index].batches.len();
                if waiting >= self.window_batches
                    || waiting > 0 && self.reservation.size() >= WINDOW_BYTES
                {
                    break;
                }
                let Some(stream) = &mut self.inputs[index].stream else {
                    break;
                };
                let Some(batch) = stream.next().await.transpose()? else {
                    self.inputs[index].stream = None;
                    break;
                };
                if batch.num_rows() == 0 {
                    continue;
                }
                // The merged rows need as much memory as the batches, which are
                // held until all of their window is merged.
                let size = 2 * get_record_batch_memory_size(&batch);
                let reserved = self.reservation.try_grow_optional(size);
                let batch = self.batch(batch, if reserved.is_ok() { size } else { 0 })?;
                self.inputs[index].batches.push_back(batch);
                if let Err(error) = reserved {
                    return Ok(Cut::OutOfMemory(error));
                }
            }
        }
        self.window_batches = (self.window_batches * 2).min(WINDOW_BATCHES);

        // The first input among those whose delivered rows end with the
        // smallest key. Its later rows may have that key too, which come before
        // equal rows of the inputs after it.
        let bound = self
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| input.stream.is_some())
            .filter_map(|(index, input)| Some((index, input.batches.back()?)))
            .min_by(|(_, a), (_, b)| a.last.row().cmp(&b.last.row()))
            .map(|(index, batch)| (index, batch.last.clone()));

        let mut window = Vec::with_capacity(self.inputs.len());
        let mut size = 0;
        for index in 0..self.inputs.len() {
            let mut batches = vec![];
            while let Some(first) = self.inputs[index].batches.front() {
                let rows = match &bound {
                    None => first.batch.num_rows(),
                    Some((bound_index, bound)) => {
                        self.rows_within(first, bound, index <= *bound_index)?
                    }
                };
                if rows < first.batch.num_rows() {
                    if rows > 0 {
                        let first = &mut self.inputs[index].batches[0];
                        let rest = first.batch.num_rows() - rows;
                        batches.push(first.batch.slice(0, rows));
                        first.batch = first.batch.slice(rows, rest);
                        for keys in &mut first.keys {
                            *keys = keys.slice(rows, rest);
                        }
                    }
                    break;
                }
                let first = self.inputs[index].batches.pop_front();
                if let Some(first) = first {
                    size += first.size;
                    batches.push(first.batch);
                }
            }
            if !batches.is_empty() {
                window.push(batches);
            }
        }
        if window.is_empty() {
            return Ok(Cut::End);
        }
        Ok(Cut::Window(window, self.reservation.split(size)))
    }

    fn batch(&self, batch: RecordBatch, size: usize) -> Result<Batch> {
        let keys = self
            .expr
            .iter()
            .map(|sort_expr| {
                sort_expr
                    .expr
                    .evaluate(&batch)?
                    .into_array(batch.num_rows())
            })
            .collect::<Result<Vec<_>>>()?;
        let last = self.key(&keys, batch.num_rows() - 1)?;
        Ok(Batch {
            batch,
            keys,
            last,
            size,
        })
    }

    fn key(&self, keys: &[ArrayRef], row: usize) -> Result<OwnedRow> {
        let keys = keys
            .iter()
            .map(|keys| keys.slice(row, 1))
            .collect::<Vec<_>>();
        Ok(self.converter.convert_columns(&keys)?.row(0).owned())
    }

    /// How many rows at the start of `batch` sort before `bound`, or with it if
    /// `inclusive`.
    fn rows_within(
        &self,
        batch: &Batch,
        bound: &OwnedRow,
        inclusive: bool,
    ) -> Result<usize> {
        let within = |key: &OwnedRow| match key.row().cmp(&bound.row()) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Equal => inclusive,
            std::cmp::Ordering::Greater => false,
        };
        let num_rows = batch.batch.num_rows();
        if within(&batch.last) {
            return Ok(num_rows);
        }
        let (mut start, mut end) = (0, num_rows - 1);
        while start < end {
            let middle = start + (end - start) / 2;
            if within(&self.key(&batch.keys, middle)?) {
                start = middle + 1;
            } else {
                end = middle;
            }
        }
        Ok(start)
    }

    fn merge(
        &self,
        window: Vec<Vec<RecordBatch>>,
        reservation: MemoryReservation,
    ) -> Result<SpawnedTask<Result<Merged>>> {
        let streams = window
            .into_iter()
            .map(|batches| self.stream(batches, None))
            .collect();
        // `reservation` accounts for the batches already.
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let accounted = MemoryConsumer::new("ParallelMerge window").register(&pool);
        let merged = self.merge_streams(streams, accounted)?;
        Ok(SpawnedTask::spawn(async move {
            let batches = merged.try_collect::<Vec<_>>().await?;
            Ok(Merged {
                batches: batches.into_iter(),
                _reservation: reservation,
            })
        }))
    }

    /// Merges everything that is not part of a window yet in this task.
    fn merge_rest(&mut self) -> Result<SendableRecordBatchStream> {
        // The merge accounts for the batches it holds.
        self.reservation.free();
        let streams = std::mem::take(&mut self.inputs)
            .into_iter()
            .map(|input| {
                let batches = input.batches.into_iter().map(|batch| batch.batch);
                self.stream(batches.collect(), input.stream)
            })
            .collect();
        self.merge_streams(streams, self.reservation.new_empty())
    }

    fn stream(
        &self,
        batches: Vec<RecordBatch>,
        rest: Option<SendableRecordBatchStream>,
    ) -> SendableRecordBatchStream {
        let batches = futures::stream::iter(batches.into_iter().map(Ok));
        let schema = Arc::clone(&self.schema);
        match rest {
            None => Box::pin(RecordBatchStreamAdapter::new(schema, batches)),
            Some(rest) => {
                debug_assert_eq!(rest.schema().fields(), schema.fields());
                Box::pin(RecordBatchStreamAdapter::new(schema, batches.chain(rest)))
            }
        }
    }

    fn merge_streams(
        &self,
        streams: Vec<SendableRecordBatchStream>,
        reservation: MemoryReservation,
    ) -> Result<SendableRecordBatchStream> {
        StreamingMergeBuilder::new()
            .with_streams(streams)
            .with_schema(Arc::clone(&self.schema))
            .with_expressions(&self.expr)
            // Only the rows that are returned count as output.
            .with_metrics(self.metrics.intermediate())
            .with_batch_size(self.batch_size)
            .with_reservation(reservation)
            .with_round_robin_tie_breaker(self.round_robin_tie_breaker)
            .build()
    }
}

async fn join(task: SpawnedTask<Result<Merged>>) -> Result<Merged> {
    unwind(task.await)
}

/// The result of a task, whose panic goes on in this one.
fn unwind(
    joined: std::result::Result<Result<Merged>, tokio::task::JoinError>,
) -> Result<Merged> {
    match joined {
        Ok(merged) => merged,
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        Err(error) => Err(internal_datafusion_err!(
            "Merge task was cancelled: {error}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::ExecutionPlanMetricsSet;

    use arrow::array::{Float64Array, Int32Array, StringViewArray};
    use arrow::compute::{SortOptions, concat_batches};
    use arrow::datatypes::{Field, Schema};
    use datafusion_execution::memory_pool::GreedyMemoryPool;
    use datafusion_physical_expr::PhysicalSortExpr;
    use datafusion_physical_expr::expressions::col;

    const BATCH_SIZE: usize = 64;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8View, true),
            Field::new("c", DataType::Float64, true),
            // Tells the input and position of a row
            Field::new("row", DataType::Int32, false),
        ]))
    }

    /// Rows of `inputs` sorted streams with many equal keys, NULLs, empty
    /// batches, an empty stream and one whose keys are all before the others'.
    fn inputs(inputs: usize, rows: usize, expr: &LexOrdering) -> Vec<Vec<RecordBatch>> {
        (0..inputs)
            .map(|input| {
                let rows = if input == 1 { 0 } else { rows / (input + 1) };
                let number = |row: usize, range: usize| {
                    let hash = (row * 31 + input * 17 + 7).wrapping_mul(2_654_435_761);
                    let value = (hash >> 7) % range;
                    (value != 3)
                        .then_some(value as i32 - if input == 2 { 1000 } else { 0 })
                };
                let batch = RecordBatch::try_new(
                    schema(),
                    vec![
                        Arc::new(Int32Array::from_iter((0..rows).map(|r| number(r, 40)))),
                        Arc::new(StringViewArray::from_iter((0..rows).map(|r| {
                            number(r + 1, 9).map(|v| format!("a rather long string {v}"))
                        }))),
                        Arc::new(Float64Array::from_iter(
                            (0..rows).map(|r| number(r + 2, 5).map(f64::from)),
                        )),
                        Arc::new(Int32Array::from_iter_values(0..rows as i32)),
                    ],
                )
                .unwrap();
                // Sort by the position too, so that the order of the rows is known
                let mut by_position = expr.clone();
                by_position.push(PhysicalSortExpr::new_default(
                    col("row", &schema()).unwrap(),
                ));
                let sorted =
                    crate::sorts::sort::sort_batch(&batch, &by_position, None).unwrap();
                let position = Int32Array::from_iter_values(
                    (0..rows as i32).map(|row| row + (input as i32) * 1_000_000),
                );
                let mut columns = sorted.columns().to_vec();
                columns[3] = Arc::new(position);
                let sorted = RecordBatch::try_new(schema(), columns).unwrap();
                let mut batches = vec![sorted.slice(0, 0)];
                let mut start = 0;
                while start < rows {
                    let length = (1 + (start * 7 + input) % BATCH_SIZE).min(rows - start);
                    batches.push(sorted.slice(start, length));
                    start += length;
                }
                batches
            })
            .collect()
    }

    fn streams(inputs: &[Vec<RecordBatch>]) -> Vec<SendableRecordBatchStream> {
        inputs
            .iter()
            .map(|batches| {
                let batches = futures::stream::iter(batches.clone().into_iter().map(Ok));
                Box::pin(RecordBatchStreamAdapter::new(schema(), batches)) as _
            })
            .collect()
    }

    async fn parallel(
        inputs: &[Vec<RecordBatch>],
        expr: &LexOrdering,
        fetch: Option<usize>,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<RecordBatch> {
        let metrics = ExecutionPlanMetricsSet::new();
        let merge = ParallelMerge::try_new(
            streams(inputs),
            expr.clone(),
            schema(),
            BaselineMetrics::new(&metrics, 0),
            BATCH_SIZE,
            fetch,
            false,
            MemoryConsumer::new("test").register(pool),
            4,
        )?;
        let batches: Vec<_> = merge.into_stream().try_collect().await?;
        assert!(batches.iter().all(|batch| batch.num_rows() <= BATCH_SIZE));
        let merged = concat_batches(&schema(), &batches)?;
        assert_eq!(metrics.clone_inner().output_rows(), Some(merged.num_rows()));
        if fetch.is_none() {
            assert_eq!(pool.reserved(), 0);
        }
        Ok(merged)
    }

    /// The rows of all inputs in order, those with equal keys in the order of
    /// the inputs.
    fn expected(inputs: &[Vec<RecordBatch>], expr: &LexOrdering) -> Result<RecordBatch> {
        let all = concat_batches(&schema(), inputs.iter().flatten())?;
        let mut by_position = expr.clone();
        by_position.push(PhysicalSortExpr::new_default(col("row", &schema())?));
        crate::sorts::sort::sort_batch(&all, &by_position, None)
    }

    fn orderings() -> Vec<LexOrdering> {
        let sort = |name: &str, descending, nulls_first| {
            PhysicalSortExpr::new(
                col(name, &schema()).unwrap(),
                SortOptions::new(descending, nulls_first),
            )
        };
        vec![
            [sort("a", false, false)].into(),
            [sort("a", true, true)].into(),
            [sort("b", false, true)].into(),
            [sort("c", true, false), sort("b", false, false)].into(),
        ]
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn merges_like_a_stable_sort() -> Result<()> {
        for expr in orderings() {
            for (count, rows) in [(2, 0), (2, 1), (3, 500), (7, 5000)] {
                let inputs = inputs(count, rows, &expr);
                let expected = expected(&inputs, &expr)?;
                let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
                assert_eq!(parallel(&inputs, &expr, None, &pool).await?, expected);
                for fetch in [1, 100, 1_000_000] {
                    assert_eq!(
                        parallel(&inputs, &expr, Some(fetch), &pool).await?,
                        expected.slice(0, fetch.min(expected.num_rows()))
                    );
                }
            }
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn goes_on_in_one_task_when_memory_is_short() -> Result<()> {
        let expr = orderings().remove(0);
        let inputs = inputs(4, 5000, &expr);
        let expected = expected(&inputs, &expr)?;
        // From memory for less than a batch of each input to enough of it. One
        // task needs some memory too, and says so if there is less.
        let mut merged = 0;
        for bytes in [1 << 10, 1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 26] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(bytes));
            match parallel(&inputs, &expr, None, &pool).await {
                Ok(result) => {
                    assert_eq!(result, expected);
                    merged += 1;
                }
                Err(error) => {
                    assert!(
                        matches!(
                            error.find_root(),
                            DataFusionError::ResourcesExhausted(_)
                        ),
                        "{error}"
                    );
                }
            }
        }
        assert!(merged >= 2, "{merged}");
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn passes_on_an_error_of_an_input() -> Result<()> {
        let expr = orderings().remove(0);
        let inputs = inputs(3, 1000, &expr);
        let mut streams = streams(&inputs);
        let failing = inputs[2]
            .clone()
            .into_iter()
            .take(5)
            .map(Ok)
            .chain([datafusion_common::exec_err!("the input failed")]);
        streams[2] = Box::pin(RecordBatchStreamAdapter::new(
            schema(),
            futures::stream::iter(failing),
        ));
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let merge = ParallelMerge::try_new(
            streams,
            expr,
            schema(),
            BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            BATCH_SIZE,
            None,
            true,
            MemoryConsumer::new("test").register(&pool),
            4,
        )?;
        let error = merge
            .into_stream()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("the input failed"), "{error}");
        Ok(())
    }
}
