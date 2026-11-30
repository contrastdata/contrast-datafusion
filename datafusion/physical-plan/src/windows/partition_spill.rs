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

//! Two-pass evaluation of one sorted window partition after a memory refusal.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, UInt64Array};
use arrow::compute::SortColumn;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::cast::{as_boolean_array, as_uint64_array};
use datafusion_common::utils::evaluate_partition_ranges;
use datafusion_common::{
    Result, ScalarValue, internal_datafusion_err, resources_datafusion_err,
};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_expr::{Accumulator, PartitionSummary};
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
use futures::{TryStreamExt, stream};

use super::{PlainAggregateWindowExpr, StandardWindowExpr, WindowExpr};
use crate::SendableRecordBatchStream;
use crate::metrics::SpillMetrics;
use crate::spill::in_progress_spill_file::InProgressSpillFile;
use crate::spill::spill_manager::GetSlicedSize;
use crate::spill::{SpillManager, get_record_batch_memory_size};
use crate::stream::RecordBatchStreamAdapter;

#[derive(Clone)]
pub(super) struct WindowSpill {
    input: SpillManager,
    peers: SpillManager,
    batch_bytes: usize,
    batch_rows: usize,
}

impl WindowSpill {
    pub(super) fn supports(expr: &Arc<dyn WindowExpr>) -> bool {
        expr.as_any()
            .downcast_ref::<PlainAggregateWindowExpr>()
            .is_some_and(|agg| agg.whole_partition_aggregate().is_some())
            || positional_summary(expr).is_ok_and(|kind| kind.is_some())
    }

    pub(super) fn new(
        ctx: &TaskContext,
        metrics: &SpillMetrics,
        schema: SchemaRef,
    ) -> Self {
        let manager = |schema| {
            SpillManager::new(ctx.runtime_env(), metrics.clone(), schema)
                .with_compression_type(ctx.session_config().spill_compression())
        };
        let batch_bytes = match ctx.memory_pool().memory_limit() {
            datafusion_execution::memory_pool::MemoryLimit::Finite(bytes) => {
                (bytes / 4).max(1)
            }
            _ => usize::MAX,
        };
        Self {
            batch_bytes,
            batch_rows: ctx.session_config().batch_size(),
            input: manager(schema),
            peers: manager(Arc::new(Schema::new(vec![Field::new(
                "peer_end",
                DataType::UInt64,
                false,
            )]))),
        }
    }
}

fn key(columns: &[SortColumn], row: usize) -> Result<Vec<ScalarValue>> {
    columns
        .iter()
        .map(|c| ScalarValue::try_from_array(&c.values, row).map(ScalarValue::compacted))
        .collect()
}

// End offsets of peer groups; the final peer can continue into the next input batch.
// Keep a batch of offsets in memory, including when every row is a distinct peer.
struct PeerWriter {
    order: Vec<PhysicalSortExpr>,
    manager: SpillManager,
    file: InProgressSpillFile,
    ends: Vec<u64>,
    last: Option<Vec<ScalarValue>>,
}

impl PeerWriter {
    fn flush(&mut self) -> Result<()> {
        if !self.ends.is_empty() {
            let array = UInt64Array::from(std::mem::take(&mut self.ends));
            self.file.append_batch(&RecordBatch::try_new(
                Arc::clone(self.manager.schema()),
                vec![Arc::new(array)],
            )?)?;
        }
        Ok(())
    }

    fn push(&mut self, end: usize) -> Result<()> {
        self.ends.push(end as u64);
        if self.ends.len() == 1024 {
            self.flush()?;
        }
        Ok(())
    }

    fn update(
        &mut self,
        columns: &[SortColumn],
        rows: usize,
        offset: usize,
    ) -> Result<()> {
        if self.last.is_some() && self.last.as_ref() != Some(&key(columns, 0)?) {
            self.push(offset)?;
        }
        for range in evaluate_partition_ranges(rows, columns)?
            .into_iter()
            .skip(1)
        {
            self.push(offset + range.start)?;
        }
        self.last = Some(key(columns, rows - 1)?);
        Ok(())
    }

    fn finish(mut self, rows: usize) -> Result<Peers> {
        self.push(rows)?;
        self.flush()?;
        let file = self
            .file
            .finish()?
            .ok_or_else(|| internal_datafusion_err!("Missing window peer offsets"))?;
        Ok(Peers {
            stream: self
                .manager
                .read_spill_as_stream_unbuffered(file, Some(1024 * 8))?,
            offsets: UInt64Array::from(Vec::<u64>::new()),
            index: 0,
            start: 0,
            end: 0,
            group: 0,
        })
    }
}

struct Peers {
    stream: SendableRecordBatchStream,
    offsets: UInt64Array,
    index: usize,
    start: usize,
    end: usize,
    group: u64,
}

impl Peers {
    async fn advance(&mut self) -> Result<()> {
        if self.index == self.offsets.len() {
            let batch =
                self.stream.try_next().await?.ok_or_else(|| {
                    internal_datafusion_err!("Missing window peer group")
                })?;
            self.offsets = as_uint64_array(batch.column(0))?.clone();
            self.index = 0;
        }
        self.start = self.end;
        self.end = self.offsets.value(self.index) as usize;
        self.group += 1;
        self.index += 1;
        Ok(())
    }
}

fn positional_summary(expr: &Arc<dyn WindowExpr>) -> Result<Option<PartitionSummary>> {
    match expr.as_any().downcast_ref::<StandardWindowExpr>() {
        Some(e) => Ok(e
            .get_standard_func_expr()
            .create_evaluator()?
            .partition_summary()),
        None => Ok(None),
    }
}

enum Summary {
    Aggregate(
        Box<dyn Accumulator>,
        Arc<dyn WindowExpr>,
        Option<Arc<dyn crate::PhysicalExpr>>,
    ),
    Position(PartitionSummary, Option<usize>),
}

impl Summary {
    fn new(
        expr: &Arc<dyn WindowExpr>,
        spill: &WindowSpill,
        buffered_rows: usize,
        writers: &mut Vec<PeerWriter>,
    ) -> Result<Self> {
        if let Some((agg, filter)) = expr
            .as_any()
            .downcast_ref::<PlainAggregateWindowExpr>()
            .and_then(|a| a.whole_partition_aggregate())
        {
            return Ok(Self::Aggregate(
                agg.create_accumulator()?,
                Arc::clone(expr),
                filter.cloned(),
            ));
        }
        if let Some(kind) = positional_summary(expr)? {
            let peers = if !expr.order_by().is_empty()
                && !matches!(
                    kind,
                    PartitionSummary::Ntile(_) | PartitionSummary::RowNumber
                ) {
                let index = writers.iter().position(|p| p.order == expr.order_by());
                Some(match index {
                    Some(index) => index,
                    None => {
                        writers.push(PeerWriter {
                            order: expr.order_by().to_vec(),
                            manager: spill.peers.clone(),
                            file: spill.peers.create_in_progress_file("window peers")?,
                            ends: vec![],
                            last: None,
                        });
                        writers.len() - 1
                    }
                })
            } else {
                None
            };
            return Ok(Self::Position(kind, peers));
        }
        Err(resources_datafusion_err!(
            "Oversized window partition (at least {buffered_rows} buffered rows): {} does not support two-pass evaluation",
            expr.name()
        ))
    }

    fn update(&mut self, batch: &RecordBatch) -> Result<()> {
        match self {
            Self::Aggregate(acc, expr, filter) => {
                let mut args = expr.evaluate_args(batch)?;
                if let Some(filter) = filter {
                    let arr = filter.evaluate(batch)?.into_array(batch.num_rows())?;
                    let mask = as_boolean_array(&arr)?;
                    for arg in &mut args {
                        *arg = arrow::compute::filter(arg, mask)?;
                    }
                }
                acc.update_batch(&args)?;
            }
            Self::Position(..) => {}
        }
        Ok(())
    }

    fn size(&self) -> usize {
        match self {
            Self::Aggregate(acc, ..) => acc.size(),
            _ => 0,
        }
    }
}

enum Output {
    Constant(ScalarValue),
    Position(PartitionSummary, Option<usize>),
}

impl Output {
    fn column(
        &self,
        offset: usize,
        len: usize,
        total: usize,
        groups: &[Vec<(usize, usize, u64)>],
    ) -> Result<ArrayRef> {
        let (kind, peers) = match self {
            Self::Constant(value) => return value.to_array_of_size(len),
            Self::Position(kind, peers) => (kind, peers),
        };
        let rows = offset..offset + len;
        if let PartitionSummary::RowNumber = kind {
            return Ok(Arc::new(UInt64Array::from_iter_values(
                rows.map(|i| i as u64 + 1),
            )));
        }
        if let PartitionSummary::Ntile(n) = kind {
            let n = n.get();
            let (size, extra) = (total as u64 / n, total as u64 % n);
            let cutoff = (size + 1) * extra;
            return Ok(Arc::new(UInt64Array::from_iter_values(rows.map(|i| {
                let i = i as u64;
                if i < cutoff {
                    1 + i / (size + 1)
                } else {
                    1 + extra + (i - cutoff) / size
                }
            }))));
        }
        let whole = [(0, total, 1)];
        let spans = match peers {
            Some(index) => groups[*index].as_slice(),
            None => &whole,
        };
        let mut integers = Vec::new();
        let mut floats = Vec::new();
        let mut row = offset;
        for &(start, end, group) in spans {
            let next = end.min(rows.end);
            let count = next - row;
            match kind {
                PartitionSummary::Rank => {
                    integers.extend(std::iter::repeat_n(start as u64 + 1, count))
                }
                PartitionSummary::DenseRank => {
                    integers.extend(std::iter::repeat_n(group, count))
                }
                PartitionSummary::PercentRank => floats.extend(std::iter::repeat_n(
                    start as f64 / (total as f64 - 1.0).max(1.0),
                    count,
                )),
                PartitionSummary::CumeDist => {
                    floats.extend(std::iter::repeat_n(end as f64 / total as f64, count))
                }
                _ => unreachable!(),
            }
            row = next;
        }
        if floats.is_empty() {
            Ok(Arc::new(UInt64Array::from(integers)))
        } else {
            Ok(Arc::new(Float64Array::from(floats)))
        }
    }
}

pub(super) struct SpilledPartition {
    pub output: SendableRecordBatchStream,
    pub remaining_input: SendableRecordBatchStream,
    pub tail: Option<RecordBatch>,
}

struct Replay {
    reader: SendableRecordBatchStream,
    output: Vec<Output>,
    peers: Vec<Peers>,
    pending: Option<RecordBatch>,
    offset: usize,
    rows: usize,
    schema: SchemaRef,
    max_batch: usize,
    row_bytes: usize,
    memory: MemoryReservation,
    _state_memory: MemoryReservation,
}

impl Replay {
    async fn next(mut self) -> Result<Option<(RecordBatch, Self)>> {
        let batch = match self.pending.take() {
            Some(batch) => batch,
            None => {
                self.memory.try_resize(self.max_batch)?;
                let Some(batch) = self.reader.try_next().await? else {
                    return Ok(None);
                };
                batch
            }
        };
        let mut len = batch.num_rows();
        let input_bytes =
            get_record_batch_memory_size(&batch).max(self.max_batch.min(128 * 1024));
        loop {
            match self.memory.try_resize(
                input_bytes.saturating_add(self.row_bytes.saturating_mul(len)),
            ) {
                Ok(()) => break,
                Err(_) if len > 1 => len = len.div_ceil(2),
                Err(e) => return Err(e),
            }
        }
        self.pending =
            (len < batch.num_rows()).then(|| batch.slice(len, batch.num_rows() - len));
        let mut columns = batch.slice(0, len).columns().to_vec();
        let mut groups = Vec::with_capacity(self.peers.len());
        for cursor in &mut self.peers {
            let mut spans = Vec::new();
            let mut row = self.offset;
            while row < self.offset + len {
                if row == cursor.end {
                    cursor.advance().await?;
                }
                spans.push((cursor.start, cursor.end, cursor.group));
                row = cursor.end;
            }
            groups.push(spans);
        }
        for expr in &self.output {
            columns.push(expr.column(self.offset, len, self.rows, &groups)?);
        }
        self.offset += len;
        Ok(Some((
            RecordBatch::try_new(Arc::clone(&self.schema), columns)?,
            self,
        )))
    }
}

/// Consume exactly one partition. The caller resumes the original input after playing its output.
#[expect(clippy::too_many_arguments)]
pub(super) async fn spill_partition(
    spill: WindowSpill,
    exprs: Vec<Arc<dyn WindowExpr>>,
    keys: Vec<PhysicalSortExpr>,
    schema: SchemaRef,
    buffered: Vec<RecordBatch>,
    held: Vec<usize>,
    reservation: MemoryReservation,
    refused: RecordBatch,
    mut input: SendableRecordBatchStream,
) -> Result<SpilledPartition> {
    let buffered_rows = buffered.iter().map(RecordBatch::num_rows).sum::<usize>();
    let mut writers = Vec::new();
    let mut summaries = exprs
        .iter()
        .map(|e| Summary::new(e, &spill, buffered_rows, &mut writers))
        .collect::<Result<Vec<_>>>()?;
    let mut writer = spill
        .input
        .create_in_progress_file("oversized window partition")?;
    let mut pending: VecDeque<_> = buffered.into_iter().zip(held).collect();
    pending.push_back((refused, 0));
    let state_memory = reservation.new_empty();
    // Even a zero-column batch has IPC framing. Size the read buffer from the
    // memory budget so that a narrow projection never degenerates into byte reads.
    let mut max_batch = spill.batch_bytes.min(128 * 1024);
    let mut partition = None;
    let mut rows = 0;
    let mut tail = None;
    loop {
        let (batch, charge) = match pending.pop_front() {
            Some(batch) => batch,
            None => match input.try_next().await? {
                Some(batch) => (batch, 0),
                None => break,
            },
        };
        if batch.num_rows() == 0 {
            continue;
        }
        let columns = keys
            .iter()
            .map(|k| k.evaluate_to_sort_column(&batch))
            .collect::<Result<Vec<_>>>()?;
        let first = key(&columns, 0)?;
        let take = if partition.get_or_insert_with(|| first.clone()) != &first {
            0
        } else if columns.is_empty() || key(&columns, batch.num_rows() - 1)? == first {
            batch.num_rows()
        } else {
            // Input is sorted: only the prefix can belong to the current partition.
            let arrays = columns.into_iter().map(|c| c.values).collect::<Vec<_>>();
            datafusion_common::utils::find_bisect_point(
                &arrays,
                &first,
                |a, b| Ok(a == b),
                1,
                batch.num_rows(),
            )?
        };
        if take > 0 {
            // The spill path no longer needs the in-memory concatenation allowance.
            reservation.shrink(charge / 2);
            let mut start = 0;
            let mut chunk_rows = spill.batch_rows.max(1);
            while start < take {
                let mut len = chunk_rows.min(take - start);
                let mut part = batch.slice(start, len);
                while len > 1 && part.get_sliced_size()? > spill.batch_bytes {
                    len = len.div_ceil(2);
                    chunk_rows = len;
                    part = batch.slice(start, len);
                }
                max_batch = max_batch.max(writer.append_batch(&part)?);
                for summary in &mut summaries {
                    summary.update(&part)?;
                }
                for writer in &mut writers {
                    let columns = writer
                        .order
                        .iter()
                        .map(|k| k.evaluate_to_sort_column(&part))
                        .collect::<Result<Vec<_>>>()?;
                    writer.update(&columns, len, rows)?;
                }
                state_memory.try_resize(
                    summaries.iter().map(Summary::size).sum::<usize>()
                        + writers
                            .iter()
                            .map(|p| {
                                p.ends.capacity() * 8
                                    + p.last
                                        .iter()
                                        .flatten()
                                        .map(ScalarValue::size)
                                        .sum::<usize>()
                            })
                            .sum::<usize>(),
                )?;
                start += len;
                rows += len;
            }
            reservation.shrink(charge - charge / 2);
        }
        if take < batch.num_rows() {
            tail = Some(batch.slice(take, batch.num_rows() - take));
            break;
        }
        tokio::task::consume_budget().await;
    }
    let file = writer
        .finish()?
        .ok_or_else(|| internal_datafusion_err!("Empty window spill"))?;
    let output = summaries
        .into_iter()
        .map(|s| match s {
            Summary::Aggregate(mut acc, ..) => Ok(Output::Constant(acc.evaluate()?)),
            Summary::Position(kind, peers) => Ok(Output::Position(kind, peers)),
        })
        .collect::<Result<Vec<_>>>()?;
    let peers = writers
        .into_iter()
        .map(|p| p.finish(rows))
        .collect::<Result<Vec<_>>>()?;
    let reader = spill
        .input
        .read_spill_as_stream_unbuffered(file, Some(max_batch))?;
    // Account for the largest decoded input before asking the reader for a batch.
    reservation.try_resize(max_batch)?;
    let row_bytes = output
        .iter()
        .map(|expr| match expr {
            Output::Constant(value) => value
                .data_type()
                .primitive_width()
                .unwrap_or_else(|| value.size())
                .saturating_add(1),
            Output::Position(..) => 8,
        })
        .fold(
            peers.len() * size_of::<(usize, usize, u64)>(),
            usize::saturating_add,
        );
    state_memory.try_resize(
        output
            .iter()
            .map(|expr| match expr {
                Output::Constant(value) => value.size(),
                Output::Position(..) => 0,
            })
            .sum::<usize>()
            + peers.len() * 1024 * 8,
    )?;
    let replay = Replay {
        reader,
        output,
        peers,
        pending: None,
        offset: 0,
        rows,
        schema: Arc::clone(&schema),
        max_batch,
        row_bytes,
        memory: reservation,
        _state_memory: state_memory,
    };
    Ok(SpilledPartition {
        output: Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::try_unfold(replay, Replay::next),
        )),
        remaining_input: input,
        tail,
    })
}
