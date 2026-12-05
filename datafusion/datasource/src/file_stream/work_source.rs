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

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::Arc;
use std::task::{Context, Waker};

use crate::PartitionedFile;
use crate::file_groups::FileGroup;
use crate::file_scan_config::FileScanConfig;
use datafusion_common::DataFusionError;
use parking_lot::Mutex;

/// Source of work for `ScanState`.
///
/// Streams that may share work across siblings use [`WorkSource::Shared`],
/// while streams that can not share work (e.g. because they must preserve file
/// order) use  [`WorkSource::Local`].
#[derive(Debug, Clone)]
pub(super) enum WorkSource {
    /// Files this stream will plan locally without sharing them.
    Local(VecDeque<PartitionedFile>),
    /// Files shared with sibling streams.
    Shared(SharedWorkSource),
}

/// What a stream that has no file to plan does next, by [`WorkSource::wait`].
pub(super) enum Wait {
    /// No file is left, nor will one arrive: the stream is done.
    Done,
    /// The files stopped arriving with this error.
    Failed(DataFusionError),
    /// A file arrived since the stream last looked: it looks again.
    Arrived,
    /// The stream waits for a file to arrive, which wakes it.
    Pending,
}

impl WorkSource {
    /// Pop the next file to plan from this work source.
    pub(super) fn pop_front(&mut self) -> Option<PartitionedFile> {
        match self {
            Self::Local(files) => files.pop_front(),
            Self::Shared(shared) => shared.pop_front(),
        }
    }

    /// Pop a file to plan ahead of the one being read, by a stream that holds `ahead` files
    /// ahead of it already.
    ///
    /// A shared queue gives one only while as many files as the stream would then hold ahead
    /// are left for every sibling stream, so that planning ahead never takes the file a sibling
    /// would read next, and no stream holds more than its share of the files left: files
    /// planned ahead are read by the stream that planned them, however long its siblings wait.
    pub(super) fn pop_ahead(&mut self, ahead: usize) -> Option<PartitionedFile> {
        match self {
            Self::Local(files) => files.pop_front(),
            Self::Shared(shared) => shared.pop_ahead(ahead),
        }
    }

    /// What a stream with no file to plan does next: it is done unless files
    /// may still arrive, in which case `cx` is woken when one does.
    pub(super) fn wait(&self, cx: &mut Context<'_>) -> Wait {
        match self {
            Self::Local(_) => Wait::Done,
            Self::Shared(shared) => shared.wait(cx),
        }
    }

    /// Return how many queued files should be counted as already processed
    /// when this stream stops early after hitting a global limit.
    pub(super) fn skipped_on_limit(&self) -> usize {
        match self {
            Self::Local(files) => files.len(),
            Self::Shared(_) => 0,
        }
    }
}

/// Shared source of work for sibling `FileStream`s
///
/// The queue is created once per execution and shared by all reorderable
/// sibling streams for that execution. Whichever stream becomes idle first may
/// take the next unopened file from the front of the queue.
///
/// A queue made by [`SharedWorkSource::fed`] starts empty and receives its files
/// while the streams run, from its [`FileFeed`]: a stream that finds it empty
/// waits for the next file until the feed finishes, so a scan can read the
/// first files of a list that another operator is still producing.
///
/// It uses a [`Mutex`] internally to provide thread-safe access
/// to the shared file queue.
#[derive(Debug, Clone)]
pub struct SharedWorkSource {
    inner: Arc<SharedWorkSourceInner>,
}

#[derive(Debug, Default)]
pub(super) struct SharedWorkSourceInner {
    state: Mutex<SharedState>,
    /// The sibling streams taking files from the queue.
    streams: usize,
}

#[derive(Debug, Default)]
struct SharedState {
    files: VecDeque<PartitionedFile>,
    /// Whether files may still arrive: a fed queue until its feed finishes.
    open: bool,
    /// Why the feed stopped, which every stream waiting on it reports.
    error: Option<Arc<DataFusionError>>,
    /// The streams waiting for a file to arrive.
    waiting: Vec<Waker>,
}

impl SharedWorkSource {
    /// Create a shared work source containing the provided unopened files,
    /// which `streams` sibling streams take.
    pub fn new(files: impl IntoIterator<Item = PartitionedFile>, streams: usize) -> Self {
        let files = files.into_iter().collect();
        Self {
            inner: Arc::new(SharedWorkSourceInner {
                state: Mutex::new(SharedState {
                    files,
                    ..Default::default()
                }),
                streams,
            }),
        }
    }

    /// Create an empty shared work source that `streams` sibling streams take
    /// files from as its [`FileFeed`] gives them. The streams end once the feed
    /// finishes and the files are taken. A feed dropped before it finishes
    /// fails the streams, so that a producer that stops early never reads as
    /// a list of fewer files.
    pub fn fed(streams: usize) -> (Self, FileFeed) {
        let source = Self {
            inner: Arc::new(SharedWorkSourceInner {
                state: Mutex::new(SharedState {
                    open: true,
                    ..Default::default()
                }),
                streams,
            }),
        };
        let feed = FileFeed {
            inner: Arc::clone(&source.inner),
            finished: false,
        };
        (source, feed)
    }

    /// Create a shared work source for the unopened files in `config`.
    ///
    /// The costliest files come first, by their [`crate::ScanCost`] or else their
    /// size, so that the last files the streams take are cheap and they finish
    /// together. The file source then reorders them (e.g. by statistics for
    /// TopK), so the most promising files are processed first across all
    /// partitions.
    pub(crate) fn from_config(config: &FileScanConfig) -> Self {
        let mut files: Vec<_> = config
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .cloned()
            .collect();
        files.sort_by_key(|file| Reverse(file.scan_cost()));
        let files = config.file_source.reorder_files(files);
        Self::new(files, config.file_groups.len())
    }

    /// Pop the next file from the shared work queue.
    ///
    /// Returns `None` if the queue is empty, or its feed failed.
    fn pop_front(&self) -> Option<PartitionedFile> {
        let mut state = self.inner.state.lock();
        if state.error.is_some() {
            return None;
        }
        state.files.pop_front()
    }

    /// Pop the next file for a stream that holds `ahead` files ahead of the one it reads, if
    /// the files left after it are `ahead + 1` for every sibling: as many as the stream would
    /// then hold. While a fed queue is open, more files arrive: the next is given if one is left
    /// for every sibling that waits for one.
    fn pop_ahead(&self, ahead: usize) -> Option<PartitionedFile> {
        let mut state = self.inner.state.lock();
        let ahead = if state.open {
            state.files.len() > state.waiting.len()
        } else {
            let siblings = self.inner.streams.saturating_sub(1);
            state.files.len() > siblings.saturating_mul(ahead + 1)
        };
        if state.error.is_none() && ahead {
            state.files.pop_front()
        } else {
            None
        }
    }

    /// What a stream that found no file does next.
    fn wait(&self, cx: &mut Context<'_>) -> Wait {
        let mut state = self.inner.state.lock();
        if let Some(error) = &state.error {
            return Wait::Failed(DataFusionError::Shared(Arc::clone(error)));
        }
        if !state.files.is_empty() {
            return Wait::Arrived;
        }
        if !state.open {
            return Wait::Done;
        }
        if !state
            .waiting
            .iter()
            .any(|waker| waker.will_wake(cx.waker()))
        {
            state.waiting.push(cx.waker().clone());
        }
        Wait::Pending
    }
}

/// The producer's end of a [`SharedWorkSource::fed`] queue: gives its streams
/// files as they become known, and ends them by [`FileFeed::finish`].
/// A failure ends every stream with its error once the file it reads is done.
#[derive(Debug)]
pub struct FileFeed {
    inner: Arc<SharedWorkSourceInner>,
    finished: bool,
}

impl FileFeed {
    /// Give the streams `files`, waking those that wait for one.
    pub fn push(&self, files: impl IntoIterator<Item = PartitionedFile>) {
        let waiting = {
            let mut state = self.inner.state.lock();
            let before = state.files.len();
            state.files.extend(files);
            if state.files.len() == before {
                return;
            }
            std::mem::take(&mut state.waiting)
        };
        waiting.into_iter().for_each(Waker::wake);
    }

    /// No more files arrive: the streams end once they have taken those given.
    pub fn finish(mut self) {
        self.close(None);
    }

    /// The files stopped arriving with `error`: every stream that has not ended
    /// reports it instead of taking another file.
    pub fn fail(mut self, error: DataFusionError) {
        self.close(Some(Arc::new(error)));
    }

    fn close(&mut self, error: Option<Arc<DataFusionError>>) {
        self.finished = true;
        let waiting = {
            let mut state = self.inner.state.lock();
            state.open = false;
            if state.error.is_none() {
                state.error = error;
            }
            std::mem::take(&mut state.waiting)
        };
        waiting.into_iter().for_each(Waker::wake);
    }
}

impl Drop for FileFeed {
    fn drop(&mut self) {
        if !self.finished {
            self.close(Some(Arc::new(DataFusionError::Execution(
                "the files of a scan stopped arriving before their list ended"
                    .to_string(),
            ))));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(n: usize) -> Vec<PartitionedFile> {
        (0..n)
            .map(|i| PartitionedFile::new(format!("file{i}.parquet"), 10))
            .collect()
    }

    /// A stream plans its k-th file ahead only while k files are left for every
    /// sibling, so that none holds more than its share of the files left.
    #[test]
    fn files_ahead_are_a_share_of_the_files_left() {
        let source = SharedWorkSource::new(files(12), 4);
        // Each of the three siblings keeps as many files as the stream would hold: a
        // first file ahead leaves 11 of 12 (at least 3 × 1), a second 10 (3 × 2), a third
        // 9 (3 × 3); a fourth would leave 8, short of 3 × 4.
        assert!(source.pop_ahead(0).is_some());
        assert!(source.pop_ahead(1).is_some());
        assert!(source.pop_ahead(2).is_some());
        assert!(source.pop_ahead(3).is_none());
        // Of the 9 left, a stream with two ahead takes no third; one with none takes one.
        assert!(source.pop_ahead(2).is_none());
        assert!(source.pop_ahead(0).is_some());
        // Reads are never held back.
        for _ in 0..8 {
            assert!(source.pop_front().is_some());
        }
        assert!(source.pop_front().is_none());
    }

    /// A stream without siblings plans as far ahead as it likes.
    #[test]
    fn a_lone_stream_plans_every_file_ahead() {
        let source = SharedWorkSource::new(files(3), 1);
        assert!(source.pop_ahead(0).is_some());
        assert!(source.pop_ahead(1).is_some());
        assert!(source.pop_ahead(2).is_some());
        assert!(source.pop_ahead(3).is_none());
    }
}
