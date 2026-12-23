// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::task::{Context, Waker};

use crate::PartitionedFile;
use crate::file_groups::FileGroup;
use crate::file_scan_config::FileScanConfig;
use datafusion_common::DataFusionError;
use parking_lot::Mutex;

use super::desk::MIN_SHARED_COST;
use super::shared_scan::ScanDesk;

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

    /// Pop a file to plan ahead of the one being read.
    ///
    /// A shared queue gives one only while a file is left for every other
    /// sibling stream, so that planning ahead never takes the file a sibling
    /// would read next.
    pub(super) fn pop_ahead(&mut self) -> Option<PartitionedFile> {
        match self {
            Self::Local(files) => files.pop_front(),
            Self::Shared(shared) => shared.pop_ahead(),
        }
    }

    /// A file this stream took, of scan cost `cost`, is finished: read, pruned or failed.
    pub(super) fn finished(&self, cost: u64) {
        if let Self::Shared(shared) = self
            && let Some(observer) = &shared.inner.observer
        {
            observer.finished(cost);
        }
    }

    /// Whether sibling streams take files from this source too.
    pub(super) fn has_siblings(&self) -> bool {
        match self {
            Self::Local(_) => false,
            Self::Shared(shared) => shared.inner.streams > 1,
        }
    }

    /// Whether files are queued that no stream has taken. Never false while one is left.
    pub(super) fn has_queued(&self) -> bool {
        match self {
            Self::Local(files) => !files.is_empty(),
            Self::Shared(shared) => shared.inner.queued.load(Ordering::Relaxed) > 0,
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
    /// Whether streams plan ahead as from a queue whose files have all arrived,
    /// though more may: a [`SharedWorkSource::seeded`] queue.
    ahead_as_complete: bool,
    /// Told of the files the streams take and of the streams that wait.
    observer: Option<Arc<dyn WorkObserver>>,
    /// The files queued, as of the last change under the lock: streams that
    /// plan ahead poll the queue often, and those that would find too few
    /// files learn that without taking the lock. A stale count only delays
    /// planning ahead, never a stream's next file.
    queued: AtomicUsize,
    /// Whether files may still arrive, as [`SharedState::open`], read without
    /// the lock for the same check.
    open: AtomicBool,
    /// Whether streams that find the queue empty help their siblings with the files those read.
    shares_batches: bool,
    /// Where the streams keep what they read, if they share batches.
    desks: Mutex<Vec<Weak<ScanDesk>>>,
}

impl SharedWorkSourceInner {
    /// Records the files `state` queues, under its lock.
    fn count(&self, state: &SharedState) {
        self.queued.store(state.files.len(), Ordering::Relaxed);
    }
}

/// Observes a [`SharedWorkSource::seeded`] queue as its streams run: which
/// files they take, and when one waits for a file to arrive. Its methods are
/// called with the queue locked, so they must be quick and must not use the
/// queue.
pub trait WorkObserver: Send + Sync + std::fmt::Debug {
    /// A stream took `file` to plan, leaving `queued` files in the queue.
    /// Its cost, as [`WorkObserver::finished`] is told, is
    /// [`PartitionedFile::scan_cost`].
    fn taken(&self, file: &PartitionedFile, queued: usize);

    /// A stream finished a file it took, of scan cost `cost`: it read it,
    /// pruned it whole, or failed on it. Called without the queue locked.
    fn finished(&self, cost: u64) {
        let _ = cost;
    }

    /// A stream found the queue empty and waits for a file to arrive, as
    /// `waiting` streams now do.
    fn waiting(&self, waiting: usize) {
        let _ = waiting;
    }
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
        let files: VecDeque<_> = files.into_iter().collect();
        Self {
            inner: Arc::new(SharedWorkSourceInner {
                queued: AtomicUsize::new(files.len()),
                state: Mutex::new(SharedState {
                    files,
                    ..Default::default()
                }),
                streams,
                open: AtomicBool::new(false),
                ..Default::default()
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
                open: AtomicBool::new(true),
                ..Default::default()
            }),
        };
        let feed = FileFeed {
            inner: Arc::clone(&source.inner),
            finished: false,
        };
        (source, feed)
    }

    /// Create a queue of `files`, taken in order by `streams` sibling streams,
    /// that stays open for more files from its [`FileFeed`] and from which
    /// files not yet taken can be [taken back](Self::take_back): a queue whose
    /// files a caller may move to or from the scans of other processes while
    /// they run.
    ///
    /// Its streams plan ahead as they would from a queue of all its files
    /// ([`SharedWorkSource::new`]): only while a file is left for every
    /// sibling, so that files that may move to another process stay queued.
    /// `observer`, if any, is told of the files the streams take and of the
    /// streams that wait for one.
    pub fn seeded(
        files: impl IntoIterator<Item = PartitionedFile>,
        streams: usize,
        observer: Option<Arc<dyn WorkObserver>>,
    ) -> (Self, FileFeed) {
        let files: VecDeque<_> = files.into_iter().collect();
        let source = Self {
            inner: Arc::new(SharedWorkSourceInner {
                queued: AtomicUsize::new(files.len()),
                state: Mutex::new(SharedState {
                    files,
                    open: true,
                    ..Default::default()
                }),
                streams,
                ahead_as_complete: true,
                observer,
                open: AtomicBool::new(true),
                ..Default::default()
            }),
        };
        let feed = FileFeed {
            inner: Arc::clone(&source.inner),
            finished: false,
        };
        (source, feed)
    }

    /// The files queued that no stream has taken.
    pub fn queued(&self) -> usize {
        self.inner.state.lock().files.len()
    }

    /// The streams that wait for a file to arrive.
    pub fn waiting(&self) -> usize {
        self.inner.state.lock().waiting.len()
    }

    /// Takes back files that no stream has taken: `select` sees the queued
    /// files in the order the streams would take them and returns the
    /// positions of those to take back, which are returned in that order.
    /// Positions out of range or repeated are ignored. The queue's lock is
    /// held while `select` runs.
    pub fn take_back(
        &self,
        select: impl FnOnce(&[PartitionedFile]) -> Vec<usize>,
    ) -> Vec<PartitionedFile> {
        let mut state = self.inner.state.lock();
        let mut positions = select(state.files.make_contiguous());
        positions.sort_unstable();
        positions.dedup();
        positions.retain(|&position| position < state.files.len());
        let mut taken = Vec::with_capacity(positions.len());
        // From the back, so that the positions before each stay valid.
        for &position in positions.iter().rev() {
            if let Some(file) = state.files.remove(position) {
                taken.push(file);
            }
        }
        self.inner.count(&state);
        taken.reverse();
        taken
    }

    /// Create a shared work source for the unopened files in `config`.
    ///
    /// The costliest files come first, by their [`crate::ScanCost`] or else their
    /// size, so that the last files the streams take are cheap and they finish
    /// together. The file source then reorders them (e.g. by statistics for
    /// TopK), so the most promising files are processed first across all
    /// partitions.
    ///
    /// With `shares_batches`, streams that find the queue empty help their siblings with the
    /// large files those read. A scan under a limit does not: its streams end early.
    pub(crate) fn from_config(config: &FileScanConfig, shares_batches: bool) -> Self {
        let mut source = Self::new(Self::order_of(config), config.file_groups.len());
        if shares_batches
            && config.limit.is_none()
            && let Some(inner) = Arc::get_mut(&mut source.inner)
        {
            inner.shares_batches = inner.streams > 1
                && (inner.state.get_mut().files.iter())
                    .any(|file| file.scan_cost() >= MIN_SHARED_COST);
        }
        source
    }

    /// Whether streams that find the queue empty help their siblings.
    pub(super) fn shares_batches(&self) -> bool {
        self.inner.shares_batches
    }

    /// Adds the desk of a stream, before the stream takes a file.
    pub(super) fn register(&self, desk: &Arc<ScanDesk>) {
        self.inner.desks.lock().push(Arc::downgrade(desk));
    }

    /// The desks of the other streams than that of `desk`, from the one after it on.
    pub(super) fn siblings_of(&self, desk: &Arc<ScanDesk>) -> Vec<Arc<ScanDesk>> {
        let desks = self.inner.desks.lock();
        let own = (desks.iter())
            .position(|other| std::ptr::eq(other.as_ptr(), Arc::as_ptr(desk)))
            .unwrap_or(0);
        let (before, after) = desks.split_at(own);
        (after.iter().skip(1).chain(before))
            .filter_map(Weak::upgrade)
            .collect()
    }

    /// The files of `config` in the order its streams take them from a
    /// shared queue: see [`SharedWorkSource::from_config`].
    pub(crate) fn order_of(config: &FileScanConfig) -> Vec<PartitionedFile> {
        let mut files: Vec<_> = config
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .cloned()
            .collect();
        files.sort_by_key(|file| Reverse(file.scan_cost()));
        config.file_source.reorder_files(files)
    }

    /// Pop the next file from the shared work queue.
    ///
    /// Returns `None` if the queue is empty, or its feed failed.
    fn pop_front(&self) -> Option<PartitionedFile> {
        let mut state = self.inner.state.lock();
        if state.error.is_some() {
            return None;
        }
        let file = state.files.pop_front()?;
        self.inner.count(&state);
        if let Some(observer) = &self.inner.observer {
            observer.taken(&file, state.files.len());
        }
        Some(file)
    }

    /// Pop the next file if the files left after it are one for every sibling. While a fed
    /// queue is open, more files arrive: the next is given if one is left for every sibling
    /// that waits for one.
    fn pop_ahead(&self) -> Option<PartitionedFile> {
        let queued = self.inner.queued.load(Ordering::Relaxed);
        let complete =
            self.inner.ahead_as_complete || !self.inner.open.load(Ordering::Relaxed);
        if queued == 0 || (complete && queued < self.inner.streams) {
            return None;
        }
        let mut state = self.inner.state.lock();
        let ahead = if state.open && !self.inner.ahead_as_complete {
            state.files.len() > state.waiting.len()
        } else {
            state.files.len() >= self.inner.streams
        };
        if state.error.is_none() && ahead {
            let file = state.files.pop_front()?;
            self.inner.count(&state);
            if let Some(observer) = &self.inner.observer {
                observer.taken(&file, state.files.len());
            }
            Some(file)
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
            if let Some(observer) = &self.inner.observer {
                observer.waiting(state.waiting.len());
            }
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
            self.inner.count(&state);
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
            self.inner.open.store(false, Ordering::Relaxed);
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
