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

use datafusion_common::internal_datafusion_err;
use std::collections::VecDeque;
use std::task::{Context, Poll};

use crate::morsel::{Morsel, MorselPlanner, Morselizer, PendingMorselPlanner};
use arrow::record_batch::RecordBatch;
use datafusion_common::{DataFusionError, Result};
use datafusion_physical_plan::metrics::ScopedTimerGuard;
use futures::stream::BoxStream;
use futures::{FutureExt as _, StreamExt as _};

use super::work_source::{Wait, WorkSource};
use super::{FileStreamMetrics, OnError};
use datafusion_common::instant::Instant;
use std::time::Duration;

/// How long a stream waits for its next file before it plans more ahead: a request to an object
/// store takes longer, while a read of a local cache, which planning ahead would not hide, takes
/// less.
pub(super) const WAIT_FOR_MORE_AHEAD: Duration = Duration::from_millis(2);

/// How many times a stream under a row limit grows the files it holds when they come up short:
/// Spark's default `spark.sql.limit.scaleUpFactor`.
const LIMIT_SCALE_UP: usize = 4;

/// State [`FileStreamState::Scan`].
///
/// There is one `ScanState` per `FileStream`, and thus per output partition.
///
/// It groups together the lifecycle of scanning that partition's files:
/// unopened files, the files being planned, the active reader, and the
/// metrics associated with processing that work.
///
/// # I/O
///
/// Files are planned in order, each with at most one planner I/O outstanding: up to
/// [`Morselizer::files_ahead`] files ahead of the one being read, within `max_lookahead`, more of
/// them as planning prunes the files of a remote stream. Under a row limit nothing is planned ahead until
/// files come up short of it, and then in growing waves (see [`ScanState::wanted_under_limit`]).
/// Nothing is planned ahead while the morselizer would plan a file differently later; from a queue
/// shared with siblings, a stream plans its k-th file ahead only while k files are left for each
/// of them, so that no stream holds more than its share of the files left.
///
/// # State Transitions
///
/// ```text
/// work_source
///    |
///    v
/// morselizer.plan_file(file) ---> files (each planned as below)
///
/// ready_planners ---> plan() ---> morsels ---> into_stream() ---> reader ---> RecordBatches
///       ^               |         (of the first file)
///       |               v
///       |          pending_planner
///       |               |
///       |               v
///       +-------- poll until ready
/// ```
///
/// [`FileStreamState::Scan`]: super::FileStreamState::Scan
pub(super) struct ScanState {
    /// Unopened files that still need to be planned for this stream.
    work_source: WorkSource,
    /// Remaining row limit, if any.
    remain: Option<usize>,
    /// The row limit the stream started with, if any.
    limit: Option<usize>,
    /// The files, or morsels of files, that the stream finished, read or pruned, short of its
    /// limit: under a limit, how far it plans ahead grows with them.
    short: usize,
    /// The morselizer used to plan files.
    morselizer: Box<dyn Morselizer>,
    /// Behavior if opening or scanning a file fails.
    on_error: OnError,
    /// The files being planned, or planned and not read yet, in order.
    files: VecDeque<FilePlanning>,
    /// How many files are planned ahead of the one being read.
    lookahead: usize,
    /// The most files planned ahead, once planning prunes a file.
    max_lookahead: usize,
    /// Whether the stream has read a file, after which waiting for the next one shows that
    /// it plans too few ahead.
    read_any: bool,
    /// Since when the stream waits for the next file to be planned, having read one.
    waiting: Option<Instant>,
    /// Whether the planning of a file has waited as long as a remote read takes: the stream's
    /// files are remote, not at hand.
    remote: bool,
    /// How long a wait for the next file grows how far the stream plans ahead.
    wait_for_more_ahead: Duration,
    /// The active reader, if any.
    reader: Option<BoxStream<'static, Result<RecordBatch>>>,
    /// Metrics for the active scan queues.
    metrics: FileStreamMetrics,
}

/// The planning of one file.
#[derive(Default)]
struct FilePlanning {
    /// Planners ready for CPU work.
    ready_planners: VecDeque<Box<dyn MorselPlanner>>,
    /// The planner blocked on I/O, if any. Once the I/O completes, it yields
    /// the next planner, which is pushed onto `ready_planners`.
    pending_planner: Option<PendingMorselPlanner>,
    /// Morsels planned and not read yet.
    morsels: VecDeque<Box<dyn Morsel>>,
    /// Why planning the file failed, reported when the stream reaches it.
    error: Option<DataFusionError>,
    /// Whether planning found anything to read.
    has_data: bool,
    /// When planning began to wait for I/O, while it waits.
    pending_since: Option<Instant>,
}

impl FilePlanning {
    fn new(planner: Box<dyn MorselPlanner>) -> Self {
        Self {
            ready_planners: VecDeque::from([planner]),
            ..Default::default()
        }
    }

    fn failed(error: DataFusionError) -> Self {
        Self {
            error: Some(error),
            ..Default::default()
        }
    }

    /// Whether planning has finished: nothing is left but morsels to read.
    fn is_planned(&self) -> bool {
        self.ready_planners.is_empty() && self.pending_planner.is_none()
    }

    /// Whether nothing is left of the file: planned, read, and without an
    /// error to report.
    fn is_finished(&self) -> bool {
        self.is_planned() && self.morsels.is_empty() && self.error.is_none()
    }
}

impl ScanState {
    pub(super) fn new(
        work_source: WorkSource,
        remain: Option<usize>,
        morselizer: Box<dyn Morselizer>,
        on_error: OnError,
        max_lookahead: usize,
        wait_for_more_ahead: Duration,
        metrics: FileStreamMetrics,
    ) -> Self {
        Self {
            work_source,
            remain,
            limit: remain,
            short: 0,
            morselizer,
            on_error,
            files: VecDeque::new(),
            lookahead: max_lookahead.min(1),
            max_lookahead,
            read_any: false,
            waiting: None,
            remote: false,
            wait_for_more_ahead,
            reader: None,
            metrics,
        }
    }

    /// Updates how scan errors are handled while the stream is still active.
    pub(super) fn set_on_error(&mut self, on_error: OnError) {
        self.on_error = on_error;
    }

    /// Opens files up to the lookahead and drives the planning of every file
    /// being planned until each waits on I/O (with its waker registered) or
    /// has finished. Finished files leave, so that pruned ones make room.
    fn plan(&mut self, cx: &mut Context<'_>) {
        loop {
            let before = self.files.len();
            self.files
                .retain(|file| !(file.is_finished() && !file.has_data));
            if self.remain.is_some() {
                // A file pruned whole came up short of the limit.
                self.short += before - self.files.len();
            }
            self.files.retain(|file| !file.is_finished());
            let wanted = if !self.morselizer.plans_ahead() {
                1
            } else if self.remain.is_some() {
                self.wanted_under_limit()
            } else if self.reader.is_none() && self.lookahead == 1 {
                1
            } else {
                1 + self.lookahead
            };
            let mut progressed = false;
            while self.files.len() + usize::from(self.reader.is_some()) < wanted {
                let file = if self.files.is_empty() && self.reader.is_none() {
                    self.work_source.pop_front()
                } else {
                    // The files the stream holds ahead of the one it reads first.
                    let ahead = self.files.len() + usize::from(self.reader.is_some()) - 1;
                    self.work_source.pop_ahead(ahead)
                };
                let Some(file) = file else {
                    break;
                };
                self.files.push_back(match self.morselizer.plan_file(file) {
                    Ok(planner) => {
                        self.metrics.files_opened.add(1);
                        FilePlanning::new(planner)
                    }
                    Err(err) => FilePlanning::failed(err),
                });
                progressed = true;
            }
            for index in 0..self.files.len() {
                progressed |= self.step(index, cx);
            }
            if !progressed {
                return;
            }
        }
    }

    /// How many files a stream under a row limit holds, planned or being read: one, until files
    /// come up short of the limit, and then waves that grow as Spark's take grows the partitions
    /// it scans (`spark.sql.limit.scaleUpFactor`): by [`LIMIT_SCALE_UP`] times the files short
    /// so far while none of their rows matched, else to the files that the rows found so far
    /// suggest, with half as many again, at most that growth. The lookahead bounds it as it
    /// bounds any stream: files with data, which planning fetches the first of, are planned at
    /// most the morselizer's files ahead.
    fn wanted_under_limit(&self) -> usize {
        let (Some(limit), Some(remain)) = (self.limit, self.remain) else {
            return 1;
        };
        let short = self.short;
        if short == 0 {
            return 1;
        }
        let most = short.saturating_mul(LIMIT_SCALE_UP);
        let found = limit.saturating_sub(remain);
        let next = if found == 0 {
            most
        } else {
            // Spark: ceil(1.5 * limit * scanned / found) - scanned.
            let estimate =
                (3 * limit as u128 * short as u128).div_ceil(2 * found as u128);
            usize::try_from(estimate)
                .unwrap_or(usize::MAX)
                .saturating_sub(short)
                .clamp(1, most)
        };
        next.min(1 + self.lookahead)
    }

    /// The most files that the stream plans ahead, with data or pruned: the morselizer's files
    /// ahead, within `max_lookahead`.
    fn lookahead_cap(&self) -> usize {
        self.max_lookahead.min(self.morselizer.files_ahead())
    }

    /// Advances the planning of the file at `index` by its I/O, if it has
    /// completed, and one planner's CPU work. Returns true if anything changed.
    fn step(&mut self, index: usize, cx: &mut Context<'_>) -> bool {
        let cap = self.lookahead_cap();
        let file = &mut self.files[index];
        if file.error.is_some() {
            return false;
        }
        let mut progressed = false;
        if let Some(pending_planner) = file.pending_planner.as_mut() {
            let Poll::Ready(planned) = pending_planner.poll_unpin(cx) else {
                file.pending_since.get_or_insert_with(Instant::now);
                return false;
            };
            // Planning that waited as long as a remote read takes shows the stream's files are
            // remote.
            if file
                .pending_since
                .take()
                .is_some_and(|since| since.elapsed() >= self.wait_for_more_ahead)
            {
                self.remote = true;
            }
            match planned {
                Ok(planner) => {
                    file.ready_planners.push_back(planner);
                    progressed = true;
                }
                Err(err) => file.error = Some(err),
            }
            file.pending_planner = None;
            if file.error.is_some() {
                return true;
            }
        }
        let Some(planner) = file.ready_planners.pop_front() else {
            return progressed;
        };
        match planner.plan() {
            Ok(Some(mut plan)) => {
                let morsels = plan.take_morsels();
                if !morsels.is_empty() {
                    file.has_data = true;
                    // Files with data hold what planning fetched of them until they are read:
                    // at most the morselizer's files ahead, as many as reading waits for.
                    self.lookahead = self.lookahead.max(1).min(cap);
                }
                file.morsels.extend(morsels);
                file.ready_planners.extend(plan.take_ready_planners());
                // Polled on the next pass, which starts its I/O.
                file.pending_planner = plan.take_pending_planner();
            }
            Ok(None) => {
                self.metrics.files_processed.add(1);
                if !file.has_data && file.is_finished() && self.remote {
                    // A file pruned in planning doubles how far a stream of remote files plans
                    // ahead, as TCP's slow start doubles its window: a scan whose files prune
                    // plans as far ahead as it may within a few files, which overlaps the reads
                    // of the few that do not, while a file pruned now and then among files with
                    // data takes no more files from siblings. A stream whose planning finds
                    // what it reads at hand, as in a cache, hides no latency by planning further
                    // ahead: it would only hold, and prefetch, files that siblings could read.
                    // The doubling stops at the morselizer's files ahead, as files with data
                    // do: whether a file planned ahead prunes is known only once planned, and
                    // one with data holds what planning fetched of it until it is read.
                    self.lookahead = (self.lookahead.max(1) * 2).min(cap);
                }
            }
            Err(err) => file.error = Some(err),
        }
        true
    }

    /// Drives one iteration of the active scan state.
    ///
    /// Work is attempted in this order:
    /// 1. poll the active reader, planning files ahead meanwhile
    /// 2. report the first file's planning error, if any
    /// 3. turn the first file's next morsel into the active reader
    /// 4. move on from a first file that is read or pruned
    /// 5. wait for the first file's planner I/O
    ///
    /// The return [`ScanAndReturn`] tells `poll_inner` how to update the
    /// outer `FileStreamState`.
    pub(super) fn poll_scan(&mut self, cx: &mut Context<'_>) -> ScanAndReturn {
        let time_processing = self.metrics.time_processing.clone();
        let _processing_timer: ScopedTimerGuard<'_> = time_processing.timer();

        // Next try and get the next batch from the active reader, if any.
        if let Some(reader) = self.reader.as_mut() {
            match reader.poll_next_unpin(cx) {
                // Morsels should ideally only expose ready-to-decode streams,
                // but tolerate pending readers here.
                Poll::Pending => {
                    self.plan(cx);
                    return ScanAndReturn::Return(Poll::Pending);
                }
                Poll::Ready(Some(Ok(batch))) => {
                    self.metrics.time_scanning_until_data.stop();
                    self.metrics.time_scanning_total.stop();
                    // Apply any remaining row limit.
                    let (batch, finished) = match &mut self.remain {
                        Some(remain) => {
                            if *remain > batch.num_rows() {
                                *remain -= batch.num_rows();
                                self.metrics.time_scanning_total.start();
                                (batch, false)
                            } else {
                                let batch = batch.slice(0, *remain);
                                let done = 1 + self.work_source.skipped_on_limit();
                                self.metrics.files_processed.add(done);
                                *remain = 0;
                                (batch, true)
                            }
                        }
                        None => {
                            self.metrics.time_scanning_total.start();
                            (batch, false)
                        }
                    };
                    return if finished {
                        ScanAndReturn::Done(Some(Ok(batch)))
                    } else {
                        self.plan(cx);
                        ScanAndReturn::Return(Poll::Ready(Some(Ok(batch))))
                    };
                }
                Poll::Ready(Some(Err(err))) => {
                    self.reader = None;
                    self.metrics.file_scan_errors.add(1);
                    self.metrics.time_scanning_until_data.stop();
                    self.metrics.time_scanning_total.stop();
                    return match self.on_error {
                        OnError::Skip => {
                            self.metrics.files_processed.add(1);
                            ScanAndReturn::Continue
                        }
                        OnError::Fail => ScanAndReturn::Error(err),
                    };
                }
                Poll::Ready(None) => {
                    self.reader = None;
                    if self.remain.is_some() {
                        self.short += 1;
                    }
                    self.metrics.files_processed.add(1);
                    self.metrics.time_scanning_until_data.stop();
                    self.metrics.time_scanning_total.stop();
                    return ScanAndReturn::Continue;
                }
            }
        }

        // No active reader: what the first file being planned offers.
        self.plan(cx);
        let Some(file) = self.files.front_mut() else {
            // Nothing to plan or read: done, unless files may still arrive.
            return match self.work_source.wait(cx) {
                Wait::Done => ScanAndReturn::Done(None),
                Wait::Failed(err) => ScanAndReturn::Error(err),
                Wait::Arrived => ScanAndReturn::Continue,
                Wait::Pending => ScanAndReturn::Return(Poll::Pending),
            };
        };
        if let Some(err) = file.error.take() {
            self.files.pop_front();
            self.metrics.file_open_errors.add(1);
            self.metrics.time_opening.stop();
            return match self.on_error {
                OnError::Skip => {
                    self.metrics.files_processed.add(1);
                    ScanAndReturn::Continue
                }
                OnError::Fail => ScanAndReturn::Error(err),
            };
        }
        if let Some(morsel) = file.morsels.pop_front() {
            self.metrics.time_opening.stop();
            self.metrics.time_scanning_until_data.start();
            self.metrics.time_scanning_total.start();
            self.reader = Some(morsel.into_stream());
            // Having waited as long as a remote read takes for the file, the stream plans
            // twice as many ahead, at most the morselizer's files ahead, as a TCP sender
            // doubles what it keeps in flight while acknowledgements keep up. A stream whose
            // files are at hand, as cached ones are, waits too little, and plans one ahead.
            if let Some(since) = self.waiting.take()
                && since.elapsed() >= self.wait_for_more_ahead
            {
                let doubled = (self.lookahead.max(1) * 2).min(self.lookahead_cap());
                self.lookahead = self.lookahead.max(doubled);
            }
            self.read_any = true;
            return ScanAndReturn::Continue;
        }
        // `plan` drops files that are planned and read, so this one is not planned
        // yet: it waits on I/O, whose waker `plan` registered.
        if file.is_planned() {
            return ScanAndReturn::Error(internal_datafusion_err!(
                "Planned file without morsels in FileStream ScanState"
            ));
        }
        if self.metrics.time_opening.start.is_none() {
            self.metrics.time_opening.start();
        }
        if self.read_any && self.waiting.is_none() {
            self.waiting = Some(Instant::now());
        }
        ScanAndReturn::Return(Poll::Pending)
    }
}

/// What should be done on the next iteration of [`ScanState::poll_scan`]?
pub(super) enum ScanAndReturn {
    /// Poll again.
    Continue,
    /// Return the provided result without changing the outer state.
    Return(Poll<Option<Result<RecordBatch>>>),
    /// Update the outer `FileStreamState` to `Done` and return the provided result.
    Done(Option<Result<RecordBatch>>),
    /// Update the outer `FileStreamState` to `Error` and return the provided error.
    Error(DataFusionError),
}
