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

use std::collections::VecDeque;
use std::task::{Context, Poll};

use crate::morsel::{Morsel, MorselPlanner, Morselizer, PendingMorselPlanner};
use arrow::record_batch::RecordBatch;
use datafusion_common::{DataFusionError, Result};
use datafusion_physical_plan::metrics::ScopedTimerGuard;
use futures::stream::BoxStream;
use futures::{FutureExt as _, StreamExt as _};

use super::work_source::WorkSource;
use super::{FileStreamMetrics, OnError};

/// The most files a stream plans ahead of the one it reads.
const MAX_LOOKAHEAD: usize = 16;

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
/// Files are planned in order, ahead of the one being read, each with at most
/// one planner I/O outstanding. Planning a file reads only what decides how to
/// read it (for Parquet, its metadata, page index and bloom filters): small
/// reads whose time is mostly round trips, and that a selective scan uses to
/// prune most of its files. One file is planned ahead while files have data to
/// read; once a file is pruned without reading any, the lookahead becomes
/// [`MAX_LOOKAHEAD`], so that such a scan does not wait for its files' round
/// trips one after another, nor for a ramp of them. Planned files hold only
/// what planning read until they are read, and a stream that shares its files
/// with siblings takes no more of them ahead than its files' data requires.
/// Under a row limit, which the file being read may meet, nothing is planned
/// ahead.
///
/// # State Transitions
///
/// ```text
/// work_source
///    |
///    v
/// morselizer.plan_file(file) ---> files (in order, each with its own planning):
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
    /// The morselizer used to plan files.
    morselizer: Box<dyn Morselizer>,
    /// Behavior if opening or scanning a file fails.
    on_error: OnError,
    /// The files being planned, or planned and not read yet, in order.
    files: VecDeque<FilePlanning>,
    /// How many files are planned ahead of the one being read.
    lookahead: usize,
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
    fn planned(&self) -> bool {
        self.ready_planners.is_empty() && self.pending_planner.is_none()
    }

    /// Whether nothing is left of the file: planned, read, and without an
    /// error to report.
    fn finished(&self) -> bool {
        self.planned() && self.morsels.is_empty() && self.error.is_none()
    }
}

impl ScanState {
    pub(super) fn new(
        work_source: WorkSource,
        remain: Option<usize>,
        morselizer: Box<dyn Morselizer>,
        on_error: OnError,
        metrics: FileStreamMetrics,
    ) -> Self {
        Self {
            work_source,
            remain,
            morselizer,
            on_error,
            files: VecDeque::new(),
            lookahead: 1,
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
            self.files.retain(|file| !file.finished());
            let wanted = if self.remain.is_some()
                || (self.reader.is_none() && self.lookahead == 1)
            {
                1
            } else {
                1 + self.lookahead
            };
            let mut progressed = false;
            while self.files.len() + usize::from(self.reader.is_some()) < wanted {
                let Some(file) = self.work_source.pop_front() else {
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

    /// Advances the planning of the file at `index` by its I/O, if it has
    /// completed, and one planner's CPU work. Whether anything changed.
    fn step(&mut self, index: usize, cx: &mut Context<'_>) -> bool {
        let file = &mut self.files[index];
        if file.error.is_some() {
            return false;
        }
        let mut progressed = false;
        if let Some(pending_planner) = file.pending_planner.as_mut() {
            match pending_planner.poll_unpin(cx) {
                Poll::Pending => return false,
                Poll::Ready(Ok(planner)) => {
                    file.ready_planners.push_back(planner);
                    progressed = true;
                }
                Poll::Ready(Err(err)) => file.error = Some(err),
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
                    // Files have data to read: plan one ahead again.
                    file.has_data = true;
                    self.lookahead = 1;
                }
                file.morsels.extend(morsels);
                file.ready_planners.extend(plan.take_ready_planners());
                // Polled on the next pass, which starts its I/O.
                file.pending_planner = plan.take_pending_planner();
            }
            Ok(None) => {
                self.metrics.files_processed.add(1);
                if !file.has_data && file.finished() {
                    // Pruned without reading anything: the scan is selective, so plan
                    // as far ahead as allowed.
                    self.lookahead = MAX_LOOKAHEAD;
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
        if let Some(polled) = self
            .reader
            .as_mut()
            .map(|reader| reader.poll_next_unpin(cx))
        {
            match polled {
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
            return ScanAndReturn::Done(None);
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
            return ScanAndReturn::Continue;
        }
        if file.planned() {
            // Read, or pruned without anything to read (`plan` drops these).
            self.files.pop_front();
            self.metrics.time_opening.stop();
            return ScanAndReturn::Continue;
        }
        // The first file waits on I/O, whose waker `plan` registered.
        if self.metrics.time_opening.start.is_none() {
            self.metrics.time_opening.start();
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
