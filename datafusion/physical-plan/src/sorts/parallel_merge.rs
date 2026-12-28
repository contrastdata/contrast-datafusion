// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ParallelMerge`] merges sorted streams with several tasks at once.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::SendableRecordBatchStream;
use crate::metrics::{BaselineMetrics, RecordOutput};
use crate::sorts::streaming_merge::StreamingMergeBuilder;
use crate::stream::RecordBatchStreamAdapter;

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
use futures::future::try_join_all;
use futures::{StreamExt, TryStreamExt};
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::mpsc::{Receiver, Sender, channel};

/// The most batches of one input that a window waits for.
const WINDOW_BATCHES: usize = 4;

/// How many batches of each input are produced ahead of the windows: those of
/// the next one, while the last is being returned.
pub(super) const INPUT_BUFFER: usize = WINDOW_BATCHES;

/// How many merged batches wait to be returned, so that the inputs are cut and
/// merged on while the consumer is busy.
const OUTPUT_BUFFER: usize = 16;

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
/// them. The merged windows are returned in order, through a small buffer.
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
    /// How many rows to return, if there is a limit.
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

/// Why an input delivered less than a window waits for.
enum Unfilled {
    Error(DataFusionError),
    OutOfMemory(DataFusionError),
}

impl From<DataFusionError> for Unfilled {
    fn from(error: DataFusionError) -> Self {
        Self::Error(error)
    }
}

impl Input {
    /// Waits for the batches of the next window: `batches` of them, or fewer once
    /// the inputs hold enough memory.
    ///
    /// Dropping the future loses no batch.
    async fn fill(
        &mut self,
        batches: usize,
        expr: &LexOrdering,
        converter: &RowConverter,
        reservation: &MemoryReservation,
    ) -> std::result::Result<(), Unfilled> {
        while self.batches.len() < batches
            && (self.batches.is_empty() || reservation.size() < WINDOW_BYTES)
        {
            let Some(stream) = &mut self.stream else {
                break;
            };
            let Some(batch) = stream.next().await.transpose()? else {
                self.stream = None;
                break;
            };
            if batch.num_rows() == 0 {
                continue;
            }
            // The merged rows need as much memory as the batches, which are
            // held until all of their window is merged.
            let size = 2 * get_record_batch_memory_size(&batch);
            let reserved = reservation.try_grow_optional(size);
            let size = if reserved.is_ok() { size } else { 0 };
            self.batches
                .push_back(Batch::try_new(batch, size, expr, converter)?);
            reserved.map_err(Unfilled::OutOfMemory)?;
        }
        Ok(())
    }
}

impl Batch {
    fn try_new(
        batch: RecordBatch,
        size: usize,
        expr: &LexOrdering,
        converter: &RowConverter,
    ) -> Result<Self> {
        let keys = expr
            .iter()
            .map(|sort_expr| {
                sort_expr
                    .expr
                    .evaluate(&batch)?
                    .into_array(batch.num_rows())
            })
            .collect::<Result<Vec<_>>>()?;
        let last = key(converter, &keys, batch.num_rows() - 1)?;
        Ok(Self {
            batch,
            keys,
            last,
            size,
        })
    }
}

/// The sort key of a row.
fn key(converter: &RowConverter, keys: &[ArrayRef], row: usize) -> Result<OwnedRow> {
    let keys = keys
        .iter()
        .map(|keys| keys.slice(row, 1))
        .collect::<Vec<_>>();
    Ok(converter.convert_columns(&keys)?.row(0).owned())
}

struct Merged {
    batches: std::vec::IntoIter<RecordBatch>,
    reservation: Arc<MemoryReservation>,
}

/// A merged batch that waits to be returned.
struct MergedBatch {
    batch: RecordBatch,
    /// Accounts for the batches of a window until all have been returned.
    _reservation: Arc<MemoryReservation>,
}

/// Returns what the task of a [`ParallelMerge`] merged.
struct Output {
    merged: Receiver<MergedBatch>,
    /// Ends with the merge of what is left if memory ran out.
    task: Option<SpawnedTask<Result<Option<SendableRecordBatchStream>>>>,
    /// Merges what is left without another task, after memory ran out.
    rest: Option<SendableRecordBatchStream>,
    /// How many rows are left to return, if there is a limit.
    fetch: Option<usize>,
    metrics: BaselineMetrics,
}

impl Output {
    async fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if self.fetch == Some(0) {
            return Ok(None);
        }
        let batch = match self.merged.recv().await {
            Some(merged) => Some(merged.batch),
            None => {
                if let Some(task) = self.task.take() {
                    self.rest = join(task).await?;
                }
                match &mut self.rest {
                    Some(rest) => rest.next().await.transpose()?,
                    None => None,
                }
            }
        };
        let Some(mut batch) = batch else {
            return Ok(None);
        };
        if let Some(fetch) = &mut self.fetch {
            if batch.num_rows() > *fetch {
                batch = batch.slice(0, *fetch);
            }
            *fetch -= batch.num_rows();
        }
        Ok(Some(batch.record_output(&self.metrics)))
    }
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
            all_cut: false,
        })
    }

    /// Starts to merge in a task that stops when the stream is dropped.
    pub(super) fn into_stream(mut self) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);
        // Only the rows that are returned count as output.
        let merging = self.metrics.intermediate();
        let metrics = std::mem::replace(&mut self.metrics, merging);
        let fetch = self.fetch;
        let (sender, merged) = channel(OUTPUT_BUFFER);
        let output = Output {
            merged,
            task: Some(SpawnedTask::spawn(self.run(sender))),
            rest: None,
            fetch,
            metrics,
        };
        let batches = futures::stream::try_unfold(output, |mut output| async move {
            let batch = output.next_batch().await?;
            Ok(batch.map(|batch| (batch, output)))
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, batches))
    }

    /// Merges until all is merged or memory runs out, and then returns the merge
    /// of what is left.
    async fn run(
        mut self,
        sender: Sender<MergedBatch>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        loop {
            while let Some(Merged {
                batches,
                reservation,
            }) = &mut self.merged
            {
                let Some(batch) = batches.next() else {
                    self.merged = None;
                    break;
                };
                let batch = MergedBatch {
                    batch,
                    _reservation: Arc::clone(reservation),
                };
                if sender.send(batch).await.is_err() {
                    return Ok(None);
                }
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
                // Or once that of the buffered batches is.
                Cut::OutOfMemory(_) if sender.capacity() < OUTPUT_BUFFER => {
                    if sender.reserve_many(OUTPUT_BUFFER).await.is_err() {
                        return Ok(None);
                    }
                }
                Cut::OutOfMemory(error) => {
                    log::debug!("Merging in one task: {error}");
                    return Ok(Some(self.merge_rest()?));
                }
            }
        }
    }

    /// Waits for batches of the inputs and cuts the next window of them.
    ///
    /// Dropping the future loses no batch.
    async fn cut(&mut self) -> Result<Cut> {
        let batches = self.window_batches;
        let (expr, converter) = (&self.expr, &self.converter);
        let reservation = &self.reservation;
        let filled = self
            .inputs
            .iter_mut()
            .map(|input| input.fill(batches, expr, converter, reservation));
        // All inputs at once: one that is not waited for stops once its buffer is
        // full, and with it the sort that delivers it.
        match try_join_all(filled).await {
            Ok(_) => {}
            Err(Unfilled::OutOfMemory(error)) => return Ok(Cut::OutOfMemory(error)),
            Err(Unfilled::Error(error)) => return Err(error),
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
            if within(&key(&self.converter, &batch.keys, middle)?) {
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
                reservation: Arc::new(reservation),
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
            .with_metrics(self.metrics.intermediate())
            .with_batch_size(self.batch_size)
            .with_reservation(reservation)
            .with_round_robin_tie_breaker(self.round_robin_tie_breaker)
            .build()
    }
}

async fn join<T: 'static>(task: SpawnedTask<Result<T>>) -> Result<T> {
    unwind(task.await)
}

/// The result of a task, whose panic goes on in this one.
fn unwind<T>(
    joined: std::result::Result<Result<T>, tokio::task::JoinError>,
) -> Result<T> {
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
    async fn waits_for_all_inputs_at_once() -> Result<()> {
        let expr = orderings().remove(0);
        let inputs = inputs(4, 500, &expr);
        let expected = expected(&inputs, &expr)?;
        // No input delivers a batch until all of them have been asked for one.
        let asked = Arc::new(tokio::sync::Barrier::new(inputs.len()));
        let streams = streams(&inputs)
            .into_iter()
            .map(|stream| {
                let asked = Arc::clone(&asked);
                let all_asked = futures::stream::once(async move {
                    asked.wait().await;
                    Ok(RecordBatch::new_empty(schema()))
                });
                let stream = all_asked.chain(stream);
                Box::pin(RecordBatchStreamAdapter::new(schema(), stream)) as _
            })
            .collect();
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let merge = ParallelMerge::try_new(
            streams,
            expr,
            schema(),
            BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            BATCH_SIZE,
            None,
            false,
            MemoryConsumer::new("test").register(&pool),
            4,
        )?;
        let merged = merge.into_stream().try_collect::<Vec<_>>();
        let merged = tokio::time::timeout(std::time::Duration::from_secs(60), merged)
            .await
            .expect("each input waits for the others")?;
        assert_eq!(concat_batches(&schema(), &merged)?, expected);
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

    /// Waits until `pool` accounts for as much memory as `reserved` allows.
    async fn wait_for(pool: &Arc<dyn MemoryPool>, reserved: impl Fn(usize) -> bool) {
        let wait = async {
            while !reserved(pool.reserved()) {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(60), wait)
            .await
            .expect("the memory is accounted for as expected");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn accounts_for_buffered_batches_until_they_are_returned() -> Result<()> {
        let expr = orderings().remove(0);
        let batch = expected(&inputs(3, BATCH_SIZE, &expr), &expr)?;
        let size = get_record_batch_memory_size(&batch);
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let merge = |endless: bool| {
            let streams = (0..2)
                .map(|_| {
                    let batches = futures::stream::repeat(batch.slice(0, 1));
                    let batches = batches.take(if endless { usize::MAX } else { 1 });
                    let batches = batches.map(Ok);
                    Box::pin(RecordBatchStreamAdapter::new(schema(), batches)) as _
                })
                .collect();
            ParallelMerge::try_new(
                streams,
                expr.clone(),
                schema(),
                BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
                1,
                None,
                false,
                MemoryConsumer::new("test").register(&pool),
                2,
            )
            .map(ParallelMerge::into_stream)
        };

        // All rows fit into the buffer, and hold their memory there.
        let mut merged = merge(false)?;
        wait_for(&pool, |reserved| reserved > 0).await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(pool.reserved() > 0 && pool.reserved() <= 4 * size);
        while let Some(batch) = merged.next().await {
            assert_eq!(batch?.num_rows(), 1);
        }
        assert_eq!(pool.reserved(), 0);

        // The tasks go on for ever, but not without the stream.
        let mut merged = merge(true)?;
        assert_eq!(merged.next().await.unwrap()?.num_rows(), 1);
        wait_for(&pool, |reserved| reserved > 0).await;
        drop(merged);
        wait_for(&pool, |reserved| reserved == 0).await;
        Ok(())
    }
}
