//! Spill packed partitions without materializing Arrow states. Each frame contains a
//! block of either raw rows or states, followed by its long strings in row order.
//! Addresses never cross the file boundary. Replay keeps the backing strings alive
//! through emission, including the last incomplete batch.

use std::hash::{BuildHasher, DefaultHasher, Hasher, RandomState};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use arrow::datatypes::ToByteSlice;
use datafusion_common::{Result, exec_datafusion_err, exec_err};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::{MemoryLimit, MemoryReservation};
use datafusion_execution::{
    DiskManager, SpillFile, SpillWriter, TaskContext, async_try_stream,
};
use futures::{AsyncReadExt, Stream, TryStreamExt};
use parking_lot::Mutex;

use super::{
    FusedPlan, INLINE_BYTES, PartBuf, Phase2, RecordBatch, Shared, string_bytes,
    string_len,
};
use crate::metrics::{ExecutionPlanMetricsSet, SpillMetrics, Time};
use crate::statistics::{StatisticsArgs, StatisticsContext};

pub(super) struct Spill {
    layout: OnceLock<Layout>,
    storage: Arc<Storage>,
    limit: usize,
    compact: AtomicBool,
}

struct Layout {
    span: usize,
    buckets: Vec<Mutex<Option<Bucket>>>,
}

impl Layout {
    /// Adjacent subpartitions of one output can share a file and a reduction.
    /// Aim for three quarters of a window, leaving room for framing and skew.
    /// Statistics only affect fan-out: replay splits oversized files as usual.
    fn new(plan: &FusedPlan, target: usize, parts: usize) -> Self {
        let mut span = 1;
        if !plan.string
            && let Ok(stats) = StatisticsContext::new()
                .compute(plan.input.as_ref(), &StatisticsArgs::new())
            && let Some(&rows) = stats.num_rows.get_value()
        {
            let bytes = rows.saturating_mul(plan.stride() * 8);
            let files = bytes.div_ceil(target * 3 / 4);
            while span < plan.subs() && plan.partitions() / (span * 2) >= files {
                span *= 2;
            }
        }
        Self {
            span,
            buckets: (0..parts / span).map(|_| Mutex::new(None)).collect(),
        }
    }
}

struct Storage {
    disk: Arc<DiskManager>,
    metrics: SpillMetrics,
    target: usize,
    capacity: usize,
}

impl Spill {
    pub(super) fn new(
        plan: &FusedPlan,
        context: &TaskContext,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Option<Self> {
        let disk = Arc::clone(&context.runtime_env().disk_manager);
        if !disk.tmp_files_enabled()
            || plan.nulls.is_none()
            || plan.tuning.fallback_after_rows != usize::MAX
        {
            return None;
        }
        let limit = match context.memory_pool().memory_limit() {
            MemoryLimit::Finite(bytes) => bytes,
            _ => usize::MAX,
        };
        Some(Self {
            layout: OnceLock::new(),
            limit,
            compact: AtomicBool::new(false),
            storage: Arc::new(Storage {
                disk,
                metrics: SpillMetrics::new(metrics, 0),
                target: (limit / 3 / plan.outputs).clamp(128 << 10, 64 << 20),
                capacity: (limit / 8 / (2 * plan.partitions())).clamp(512, 64 << 10),
            }),
        })
    }

    /// Where the partial already combines many rows, streaming into a final table
    /// can avoid I/O altogether. Allow space for unseen groups in inverse proportion
    /// to the observed duplicate rate, and half the budget for table overhead.
    pub(super) fn observe_partial(&self, rows: usize, states: &RecordBatch) {
        let duplicates = rows.saturating_sub(states.num_rows());
        if rows > 0
            && duplicates >= rows.div_ceil(4)
            && (states.get_array_memory_size() as u128) * rows as u128
                <= (self.limit / 2) as u128 * duplicates as u128
        {
            self.compact.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn prefers_streaming(&self) -> bool {
        self.compact.load(Ordering::Relaxed)
    }

    pub(super) fn take(&self, part: usize) -> Option<Bucket> {
        let layout = self.layout.get()?;
        if !part.is_multiple_of(layout.span) {
            return None;
        }
        layout.buckets[part / layout.span].lock().take()
    }

    pub(super) fn replay(
        &self,
        bucket: Bucket,
        plan: Arc<FusedPlan>,
        batch_size: usize,
        held: MemoryReservation,
        elapsed: Time,
    ) -> impl Stream<Item = Result<RecordBatch>> + use<> {
        let storage = Arc::clone(&self.storage);
        async_try_stream(move |mut emitter| async move {
            let mut pending = vec![bucket];
            while let Some(mut bucket) = pending.pop() {
                if bucket.writer.is_some() {
                    bucket = blocking(move || {
                        bucket.finish()?;
                        Ok(bucket)
                    })
                    .await?;
                }
                let mut reader = bucket
                    .file
                    .read_stream_with_capacity(storage.target.min(64 << 10))?
                    .map_err(std::io::Error::other)
                    .into_async_read();
                let mut children = Children::default();
                while bucket.bytes != 0 {
                    let mut window = Window::default();
                    while bucket.bytes != 0
                        && (window.bytes < storage.target || window.rows < 2)
                    {
                        window.read(&plan, &mut bucket, &mut reader, &held).await?;
                    }
                    if bucket.bytes != 0 || children.started {
                        let storage = Arc::clone(&storage);
                        let plan = Arc::clone(&plan);
                        let reservation = held.new_empty();
                        let elapsed = elapsed.clone();
                        children = blocking(move || {
                            let _timer = elapsed.timer();
                            children.scatter(&storage, &plan, window, &reservation)?;
                            Ok(children)
                        })
                        .await?;
                    } else {
                        let timer = elapsed.timer();
                        let mut reducer = Phase2::new(Arc::clone(&plan));
                        let mut batches = vec![];
                        reducer.reduce(
                            window.states,
                            window.raw,
                            batch_size,
                            &mut batches,
                        )?;
                        held.resize(window.bytes + reducer.bytes());
                        reducer.flush(batch_size, &mut batches)?;
                        drop((reducer, window.strings));
                        timer.done();
                        held.resize(
                            batches.iter().map(RecordBatch::get_array_memory_size).sum(),
                        );
                        for batch in batches {
                            emitter.emit(batch).await;
                        }
                    }
                    held.free();
                }
                if reader.read(&mut [0]).await? != 0 {
                    return exec_err!("Trailing data in fused aggregation spill");
                }
                if children.started {
                    pending.extend(blocking(move || children.finish()).await?);
                }
            }
            Ok(())
        })
    }
}

async fn blocking<Output: Send + 'static>(
    work: impl FnOnce() -> Result<Output> + Send + 'static,
) -> Result<Output> {
    SpawnedTask::spawn_blocking(work)
        .join_unwind()
        .await
        .map_err(|error| exec_datafusion_err!("Fused spill task failed: {error}"))?
}

pub(super) async fn drain(shared: &Arc<Shared>, plan: &Arc<FusedPlan>) -> Result<()> {
    let shared = Arc::clone(shared);
    let plan = Arc::clone(plan);
    blocking(move || {
        let spill = shared.spill.as_ref().expect("native spill requested");
        let layout = spill
            .layout
            .get_or_init(|| Layout::new(&plan, spill.storage.target, shared.parts.len()));
        for plan in std::iter::once(&plan).chain(&plan.nulls) {
            for index in (0..plan.partitions()).step_by(layout.span) {
                let first = plan.first_partition() + index;
                let file = first / layout.span;
                let mut slot = layout.buckets[file].lock();
                for part in first..first + layout.span {
                    for (raw, source) in
                        [(false, &shared.parts), (true, &shared.raw_parts)]
                    {
                        let buffers = std::mem::take(&mut *source[part].lock());
                        for buffer in buffers {
                            let bucket = spill.storage.bucket(
                                &mut slot,
                                &shared.reservation,
                                layout.span,
                            )?;
                            for block in buffer.full.into_iter().chain([buffer.cur]) {
                                bucket.write(plan, block, raw, &spill.storage)?;
                            }
                            shared.reservation.shrink(buffer.bytes);
                        }
                    }
                }
                if file >= MAX_OPEN_WRITERS
                    && let Some(bucket) = slot.as_mut()
                {
                    bucket.finish()?;
                }
            }
        }
        Ok(())
    })
    .await
}

pub(super) struct Bucket {
    file: Arc<dyn SpillFile>,
    writer: Option<Box<dyn SpillWriter>>,
    reserved: MemoryReservation,
    capacity: usize,
    bytes: usize,
    max_frame: usize,
    rows: usize,
}

impl Storage {
    fn bucket<'slot>(
        &self,
        slot: &'slot mut Option<Bucket>,
        held: &MemoryReservation,
        span: usize,
    ) -> Result<&'slot mut Bucket> {
        if slot.is_none() {
            let file = self.disk.create_tmp_file("fused aggregation")?;
            self.metrics.spill_file_count.add(1);
            *slot = Some(Bucket {
                file,
                writer: None,
                reserved: held.new_empty(),
                capacity: (self.capacity * span).min(64 << 10),
                bytes: 0,
                max_frame: 0,
                rows: 0,
            });
        }
        Ok(slot.as_mut().expect("created bucket"))
    }
}

const MAX_OPEN_WRITERS: usize = 512;
const HEADER: usize = 24;

fn width(plan: &FusedPlan, raw: bool) -> usize {
    if raw {
        plan.k + plan.raw.as_ref().expect("raw plan").words
    } else {
        plan.stride()
    }
}

impl Bucket {
    fn write(
        &mut self,
        plan: &FusedPlan,
        mut words: Vec<u64>,
        raw: bool,
        storage: &Storage,
    ) -> Result<()> {
        let stride = width(plan, raw);
        let limit = storage.target / 4;
        let mut rest = words.as_mut_slice();
        while !rest.is_empty() {
            let mut count = (limit / (stride * 8)).max(1).min(rest.len() / stride);
            if plan.string {
                let mut bytes = 0;
                for (index, row) in
                    rest[..count * stride].chunks_exact(stride).enumerate()
                {
                    let length = string_len(row[plan.k - 1]);
                    bytes += stride * 8 + if length > INLINE_BYTES { length } else { 0 };
                    if bytes > limit {
                        count = index.max(1);
                        break;
                    }
                }
            }
            let (frame, tail) = rest.split_at_mut(count * stride);
            self.write_frame(plan, frame, raw, storage)?;
            rest = tail;
        }
        Ok(())
    }

    fn write_frame(
        &mut self,
        plan: &FusedPlan,
        words: &mut [u64],
        raw: bool,
        storage: &Storage,
    ) -> Result<()> {
        let stride = width(plan, raw);
        let rows = words.len() / stride;
        let mut strings = vec![];
        if plan.string {
            for row in words.chunks_exact_mut(stride) {
                if string_len(row[plan.k - 1]) > INLINE_BYTES {
                    strings
                        .extend_from_slice(unsafe { string_bytes(row.as_ptr(), plan.k) });
                    row[plan.k] = 0;
                }
            }
        }
        if self.writer.is_none() {
            self.reserved.resize(self.capacity);
            self.writer = Some(self.file.open_writer_with_capacity(self.capacity)?);
        }
        let writer = self.writer.as_mut().expect("opened writer");
        let data = words.to_byte_slice();
        let mut header = [
            ((rows as u64) << 1) | u64::from(raw),
            strings.len() as u64,
            0,
        ];
        header[2] = checksum(&header[..2], data, &strings);
        writer.write_all(header.to_byte_slice())?;
        writer.write_all(data)?;
        writer.write_all(&strings)?;
        let bytes = HEADER + data.len() + strings.len();
        self.max_frame = self.max_frame.max(bytes);
        self.bytes += bytes;
        self.rows += rows;
        storage.metrics.spilled_rows.add(rows);
        storage.metrics.spilled_bytes.add(bytes);
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if let Some(mut writer) = self.writer.take() {
            writer.finish()?;
            self.reserved.free();
        }
        Ok(())
    }
}

fn checksum(header: &[u64], data: &[u8], strings: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(header.to_byte_slice());
    hasher.write(data);
    hasher.write(strings);
    hasher.finish()
}

#[derive(Default)]
struct Window {
    states: Vec<PartBuf>,
    raw: Vec<PartBuf>,
    strings: Vec<Vec<u8>>,
    bytes: usize,
    rows: usize,
}

impl Window {
    async fn read(
        &mut self,
        plan: &FusedPlan,
        bucket: &mut Bucket,
        reader: &mut (impl futures::AsyncRead + Unpin),
        held: &MemoryReservation,
    ) -> Result<()> {
        let invalid = || exec_datafusion_err!("Invalid fused aggregation spill frame");
        let mut header = [0; HEADER];
        reader.read_exact(&mut header).await?;
        let [tag, length, digest] = std::array::from_fn(|index| {
            u64::from_ne_bytes(header[8 * index..8 * index + 8].try_into().unwrap())
        });
        let raw = tag & 1 != 0;
        let rows = usize::try_from(tag >> 1).map_err(|_| invalid())?;
        let length = usize::try_from(length).map_err(|_| invalid())?;
        if rows == 0 || rows > bucket.rows || (raw && plan.raw.is_none()) {
            return Err(invalid());
        }
        let stride = width(plan, raw);
        let size = rows.checked_mul(stride * 8).ok_or_else(invalid)?;
        let bytes = size
            .checked_add(length)
            .and_then(|value| value.checked_add(HEADER))
            .ok_or_else(invalid)?;
        if bytes > bucket.max_frame || bytes > bucket.bytes {
            return Err(invalid());
        }
        self.bytes += bytes;
        self.rows += rows;
        held.resize(self.bytes + size);
        let mut data = vec![0; size];
        let mut strings = vec![0; length];
        reader.read_exact(&mut data).await?;
        reader.read_exact(&mut strings).await?;
        if checksum(&[tag, length as u64], &data, &strings) != digest {
            return Err(invalid());
        }
        let mut words = data
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_ne_bytes)
            .collect::<Vec<_>>();
        let mut remaining = strings.as_slice();
        if plan.string {
            for row in words.chunks_exact_mut(stride) {
                let len = string_len(row[plan.k - 1]);
                let text = if len > INLINE_BYTES {
                    let (text, rest) =
                        remaining.split_at_checked(len).ok_or_else(invalid)?;
                    remaining = rest;
                    row[plan.k] = text.as_ptr() as u64;
                    text
                } else {
                    &row[plan.k - 1..=plan.k].to_byte_slice()[4..4 + len]
                };
                std::str::from_utf8(text).map_err(|_| invalid())?;
            }
        }
        if !remaining.is_empty() {
            return Err(invalid());
        }
        if !strings.is_empty() {
            self.strings.push(strings);
        }
        let buffers = if raw { &mut self.raw } else { &mut self.states };
        buffers.push(PartBuf {
            cur: words,
            rows,
            ..Default::default()
        });
        bucket.bytes -= bytes;
        bucket.rows -= rows;
        if (bucket.bytes == 0) != (bucket.rows == 0) {
            return Err(invalid());
        }
        Ok(())
    }
}

/// Compact before scattering: even a partition made up of one hot key shrinks.
/// A fresh hash per level also separates distinct keys with the same original hash.
#[derive(Default)]
struct Children {
    hash: RandomState,
    slots: [Option<Bucket>; 8],
    started: bool,
}

impl Children {
    fn scatter(
        &mut self,
        storage: &Storage,
        plan: &Arc<FusedPlan>,
        window: Window,
        held: &MemoryReservation,
    ) -> Result<()> {
        self.started = true;
        let mut reducer = Phase2::new(Arc::clone(plan));
        let mut batches = vec![];
        reducer.reduce(window.states, window.raw, window.rows + 1, &mut batches)?;
        assert!(batches.is_empty());
        held.resize(reducer.bytes());
        for (raw, words) in [(false, reducer.carry), (true, reducer.raw_carry)] {
            if words.is_empty() {
                continue;
            }
            let mut parts: [Vec<u64>; 8] = Default::default();
            for row in words.chunks_exact(width(plan, raw)) {
                let mut hash = self.hash.build_hasher();
                hash.write(row[..plan.k].to_byte_slice());
                if plan.string {
                    hash.write(unsafe { string_bytes(row.as_ptr(), plan.k) });
                }
                parts[hash.finish() as usize % parts.len()].extend_from_slice(row);
            }
            for (slot, block) in self.slots.iter_mut().zip(parts) {
                if !block.is_empty() {
                    storage
                        .bucket(slot, held, 1)?
                        .write(plan, block, raw, storage)?;
                }
            }
        }
        drop(window.strings);
        Ok(())
    }

    fn finish(self) -> Result<Vec<Bucket>> {
        self.slots
            .into_iter()
            .flatten()
            .map(|mut bucket| {
                bucket.finish()?;
                Ok(bucket)
            })
            .collect()
    }
}
