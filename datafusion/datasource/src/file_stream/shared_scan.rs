// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The scan of a stream that shares the batches of its files with its siblings: see [`Desk`].

use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, internal_datafusion_err};

use super::OnError;
use super::desk::{Desk, Found, Who};
use super::scan_state::{ScanAndReturn, ScanState};
use super::work_source::SharedWorkSource;

/// The desk of a stream, which holds the state of its scan.
pub(super) type ScanDesk = Desk<Box<ScanState>>;

/// A stream's part of a scan whose streams help each other: it polls its own scan, from its desk,
/// until that is finished, and then the scans of its siblings that are worth it.
pub(super) struct SharedScan {
    desk: Arc<ScanDesk>,
    /// Whether the stream's own scan is finished.
    finished: bool,
    work_source: SharedWorkSource,
    /// The desks the stream helps at, once its own scan is finished. That finds the queue of
    /// files empty, so by then every file is on the desk of a stream that registered it before.
    siblings: Option<Vec<Arc<ScanDesk>>>,
}

/// What polling the work of a desk gave.
enum Polled {
    Batch(RecordBatch),
    /// The stream fails, and with it the scan.
    Failed(datafusion_common::DataFusionError),
    /// The stream waits at the desk.
    Waits,
    /// The desk has nothing for the stream, now or later.
    Nothing,
}

/// Tells the streams that wait at a desk that its work is lost, should polling it panic.
struct LostOnUnwind<'a>(&'a ScanDesk);

impl Drop for LostOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.lose();
        }
    }
}

impl SharedScan {
    pub(super) fn new(scan: Box<ScanState>, work_source: SharedWorkSource) -> Self {
        let desk = Arc::new(Desk::new(scan));
        work_source.register(&desk);
        Self {
            desk,
            finished: false,
            work_source,
            siblings: None,
        }
    }

    pub(super) fn set_on_error(&self, on_error: OnError) {
        self.desk.change(|scan| scan.set_on_error(on_error));
    }

    /// The next batch, of the stream's own files or of a sibling's. After `None` or an error the
    /// stream is done.
    pub(super) fn poll_next(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        if !self.finished {
            match Self::poll_desk(&self.desk, Who::Owner, cx) {
                Polled::Batch(batch) => return Poll::Ready(Some(Ok(batch))),
                Polled::Failed(error) => return Poll::Ready(Some(Err(error))),
                Polled::Waits => return Poll::Pending,
                Polled::Nothing => self.finished = true,
            }
        }
        let siblings = self
            .siblings
            .get_or_insert_with(|| self.work_source.siblings_of(&self.desk));
        let mut index = 0;
        while let Some(desk) = siblings.get(index) {
            match Self::poll_desk(desk, Who::Helper, cx) {
                Polled::Batch(batch) => return Poll::Ready(Some(Ok(batch))),
                Polled::Failed(error) => return Poll::Ready(Some(Err(error))),
                Polled::Waits => index += 1,
                Polled::Nothing => {
                    siblings.remove(index);
                }
            }
        }
        if siblings.is_empty() {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }

    /// Takes the work off `desk`, polls it for a batch and puts it back.
    fn poll_desk(desk: &Arc<ScanDesk>, who: Who, cx: &mut Context<'_>) -> Polled {
        let mut scan = match desk.take(who, cx) {
            Found::Work(scan) => scan,
            Found::Busy => return Polled::Waits,
            Found::Nothing => return Polled::Nothing,
            Found::Lost => {
                return Polled::Failed(internal_datafusion_err!(
                    "a sibling of this stream panicked while it read a file for both"
                ));
            }
        };
        let _lost_on_unwind = LostOnUnwind(desk);
        let waker = Waker::from(Arc::clone(desk));
        let mut desk_cx = Context::from_waker(&waker);
        let action = loop {
            match scan.poll_scan(&mut desk_cx) {
                ScanAndReturn::Continue => {}
                action => break action,
            }
        };
        let result = match action {
            ScanAndReturn::Return(Poll::Pending) => {
                return if desk.put_back_pending(scan, who, cx) {
                    Polled::Waits
                } else {
                    Polled::Nothing
                };
            }
            ScanAndReturn::Return(Poll::Ready(Some(Ok(batch)))) => {
                desk.put_back(scan);
                return Polled::Batch(batch);
            }
            ScanAndReturn::Return(Poll::Ready(result)) | ScanAndReturn::Done(result) => {
                result
            }
            ScanAndReturn::Error(error) => Some(Err(error)),
            ScanAndReturn::Continue => unreachable!("the loop goes on"),
        };
        drop(scan);
        desk.close();
        match result {
            Some(Ok(batch)) => Polled::Batch(batch),
            Some(Err(error)) => Polled::Failed(error),
            None => Polled::Nothing,
        }
    }
}

impl Drop for SharedScan {
    fn drop(&mut self) {
        self.desk.close();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::Duration;

    use arrow::array::{AsArray, Int32Array};
    use arrow::datatypes::{DataType, Field, Int32Type, Schema, SchemaRef};
    use arrow::record_batch::RecordBatch;
    use datafusion_common::config::ConfigOptions;
    use datafusion_common::{Result, exec_err};
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
    use futures::channel::oneshot;
    use futures::{FutureExt, StreamExt};
    use parking_lot::Mutex;

    use super::super::desk::MIN_SHARED_COST;
    use super::super::work_source::SharedWorkSource;
    use super::super::{
        FileOpenFuture, FileOpener, FileStream, FileStreamBuilder, FileStreamState,
        OnError,
    };
    use crate::file_groups::FileGroup;
    use crate::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
    use crate::source::DataSource;
    use crate::test_util::MockSource;
    use crate::{PartitionedFile, TableSchema};

    const ROWS: i32 = 10;

    /// What reading a file does before it yields its next batch.
    #[derive(Clone)]
    enum Step {
        Batch,
        /// Pending once, woken at once, as by a resource whose budget is used up.
        Yield,
        /// Waits for the sender of the opener's gate.
        Gate,
        Fail,
        Panic,
    }

    /// Opens the file `n` as a stream that follows the steps of file `n`. The rows of each file
    /// are numbered on from `n * 1_000_000`.
    struct StepOpener {
        files: Vec<Vec<Step>>,
        gate: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        opened: Arc<AtomicUsize>,
        polls: Arc<AtomicUsize>,
    }

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]))
    }

    impl FileOpener for StepOpener {
        fn open(&self, file: PartitionedFile) -> Result<FileOpenFuture> {
            let index: usize = file.object_meta.location.as_ref().parse().unwrap();
            self.opened.fetch_add(1, Ordering::Relaxed);
            let mut steps = self.files[index].clone().into_iter();
            let gate = Arc::clone(&self.gate);
            let polls = Arc::clone(&self.polls);
            let mut next = index as i32 * 1_000_000;
            let mut waiting: Option<oneshot::Receiver<()>> = None;
            let stream = futures::stream::poll_fn(move |cx| {
                polls.fetch_add(1, Ordering::Relaxed);
                if let Some(receiver) = waiting.as_mut() {
                    if receiver.poll_unpin(cx).is_pending() {
                        return Poll::Pending;
                    }
                    waiting = None;
                }
                loop {
                    return match steps.next() {
                        None => Poll::Ready(None),
                        Some(Step::Batch) => {
                            let values = Int32Array::from_iter_values(next..next + ROWS);
                            next += ROWS;
                            Poll::Ready(Some(Ok(RecordBatch::try_new(
                                schema(),
                                vec![Arc::new(values)],
                            )
                            .unwrap())))
                        }
                        Some(Step::Yield) => {
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        }
                        Some(Step::Gate) => {
                            let mut receiver = gate.lock().take().unwrap();
                            if receiver.poll_unpin(cx).is_ready() {
                                continue;
                            }
                            waiting = Some(receiver);
                            Poll::Pending
                        }
                        Some(Step::Fail) => {
                            Poll::Ready(Some(exec_err!("reading the file failed")))
                        }
                        Some(Step::Panic) => panic!("the reader panics"),
                    };
                }
            });
            Ok(futures::future::ready(Ok(stream.boxed())).boxed())
        }
    }

    /// A scan of files that follow their steps.
    struct TestScan {
        config: FileScanConfig,
        files: Vec<Vec<Step>>,
        source: Option<SharedWorkSource>,
        metrics: ExecutionPlanMetricsSet,
        gate: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        opened: Arc<AtomicUsize>,
        polls: Arc<AtomicUsize>,
    }

    impl TestScan {
        fn new(files: Vec<Vec<Step>>, streams: usize) -> Self {
            Self::with(files, streams, MIN_SHARED_COST, None, true)
        }

        fn with(
            files: Vec<Vec<Step>>,
            streams: usize,
            size: u64,
            limit: Option<usize>,
            shares: bool,
        ) -> Self {
            let mut groups = vec![vec![]; streams];
            for index in 0..files.len() {
                groups[index % streams]
                    .push(PartitionedFile::new(index.to_string(), size));
            }
            let config = FileScanConfigBuilder::new(
                ObjectStoreUrl::parse("test:///").unwrap(),
                Arc::new(MockSource::new(TableSchema::from(schema()))),
            )
            .with_file_groups(groups.into_iter().map(FileGroup::new).collect())
            .with_limit(limit)
            .build();
            let mut options = ConfigOptions::default();
            options.execution.enable_file_stream_batch_sharing = shares;
            let source = config
                .create_sibling_state(&options)
                .and_then(|state| state.downcast_ref::<SharedWorkSource>().cloned());
            Self {
                config,
                files,
                source,
                metrics: ExecutionPlanMetricsSet::new(),
                gate: Arc::default(),
                opened: Arc::default(),
                polls: Arc::default(),
            }
        }

        /// The sender that opens the gate of [`Step::Gate`].
        fn gate(&self) -> oneshot::Sender<()> {
            let (sender, receiver) = oneshot::channel();
            *self.gate.lock() = Some(receiver);
            sender
        }

        fn stream(&self, partition: usize) -> FileStream {
            FileStreamBuilder::new(&self.config)
                .with_partition(partition)
                .with_shared_work_source(self.source.clone())
                .with_max_lookahead(4)
                .with_file_opener(Arc::new(StepOpener {
                    files: self.files.clone(),
                    gate: Arc::clone(&self.gate),
                    opened: Arc::clone(&self.opened),
                    polls: Arc::clone(&self.polls),
                }))
                .with_metrics(&self.metrics)
                .build()
                .unwrap()
        }

        fn streams(&self) -> Vec<FileStream> {
            (0..self.config.file_groups.len())
                .map(|partition| self.stream(partition))
                .collect()
        }

        /// Every row, in order.
        fn rows(&self) -> Vec<i32> {
            let mut rows = vec![];
            for (index, steps) in self.files.iter().enumerate() {
                let batches = steps
                    .iter()
                    .filter(|step| matches!(step, Step::Batch))
                    .count();
                let first = index as i32 * 1_000_000;
                rows.extend(first..first + batches as i32 * ROWS);
            }
            rows
        }

        fn metric(&self, name: &str) -> usize {
            self.metrics
                .clone_inner()
                .sum_by_name(name)
                .unwrap()
                .as_usize()
        }
    }

    /// Counts how often a stream is woken.
    #[derive(Default)]
    struct Woken(AtomicUsize);

    impl Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Woken {
        fn count(&self) -> usize {
            self.0.load(Ordering::Relaxed)
        }
    }

    fn poll(
        stream: &mut FileStream,
        woken: &Arc<Woken>,
    ) -> Poll<Option<Result<Vec<i32>>>> {
        let waker = Waker::from(Arc::clone(woken));
        stream
            .poll_next_unpin(&mut Context::from_waker(&waker))
            .map(|next| next.map(|batch| batch.map(|batch| values(&batch))))
    }

    /// The rows of the batch that `stream` has ready.
    fn ready(stream: &mut FileStream) -> Vec<i32> {
        match poll(stream, &Arc::default()) {
            Poll::Ready(Some(Ok(rows))) => rows,
            other => panic!("expected a batch, not {other:?}"),
        }
    }

    fn is_done(stream: &mut FileStream) -> bool {
        matches!(poll(stream, &Arc::default()), Poll::Ready(None))
    }

    fn values(batch: &RecordBatch) -> Vec<i32> {
        batch
            .column(0)
            .as_primitive::<Int32Type>()
            .values()
            .to_vec()
    }

    /// The idle streams of a scan of one large file read it with the stream that opened it: each
    /// batch goes to one of them, and the file is opened, counted and read once.
    #[test]
    fn idle_streams_take_batches_of_a_siblings_file() {
        let scan = TestScan::new(vec![vec![Step::Batch; 9]], 3);
        let mut streams = scan.streams();
        let mut rows = vec![];
        for _ in 0..3 {
            for stream in &mut streams {
                rows.push(ready(stream));
            }
        }
        assert_eq!(rows.concat(), scan.rows());
        assert!(streams.iter_mut().all(is_done));
        assert_eq!(scan.opened.load(Ordering::Relaxed), 1);
        assert_eq!(scan.metric("files_opened"), 1);
        assert_eq!(scan.metric("files_processed"), 1);
        assert_eq!(scan.metrics.clone_inner().output_rows(), Some(90));
    }

    /// Streams share batches only where they are told to, have siblings and no limit, and a file
    /// is large enough. Otherwise an idle stream ends at once.
    #[test]
    fn only_large_files_without_a_limit_are_shared() {
        let files = || vec![vec![Step::Batch; 3]];
        let large = MIN_SHARED_COST;
        for scan in [
            TestScan::with(files(), 2, large, None, false),
            TestScan::with(files(), 2, large, Some(100), true),
            TestScan::with(files(), 2, large - 1, None, true),
        ] {
            let mut streams = scan.streams();
            assert_eq!(ready(&mut streams[0]).len(), ROWS as usize);
            assert!(is_done(&mut streams[1]));
            assert_eq!(ready(&mut streams[0]).len(), ROWS as usize);
            assert!(matches!(streams[0].state, FileStreamState::Scan { .. }));
        }
        let single = TestScan::new(files(), 1);
        let stream = single.stream(0);
        assert!(matches!(stream.state, FileStreamState::Scan { .. }));
    }

    /// A stream reads on in a file whose owner is not polled again, as one whose consumer waits
    /// for something else.
    #[test]
    fn a_stalled_owner_holds_up_no_sibling() {
        let scan = TestScan::new(vec![vec![Step::Batch; 5]], 2);
        let mut streams = scan.streams();
        let mut rows = vec![ready(&mut streams[0])];
        for _ in 0..4 {
            rows.push(ready(&mut streams[1]));
        }
        assert!(is_done(&mut streams[1]));
        assert_eq!(rows.concat(), scan.rows());
        assert!(is_done(&mut streams[0]));
    }

    /// The I/O of a file wakes every stream that waits for it, so any of them reads on, whatever
    /// became of the one that polled it last.
    #[test]
    fn io_wakes_every_stream_that_waits() {
        for last_poller in 0..3 {
            let scan = TestScan::new(vec![vec![Step::Batch, Step::Gate, Step::Batch]], 3);
            let gate = scan.gate();
            let mut streams = scan.streams();
            assert_eq!(ready(&mut streams[0]), (0..10).collect::<Vec<_>>());
            let woken: Vec<Arc<Woken>> = (0..3).map(|_| Arc::default()).collect();
            for index in [1, 2, 0].map(|offset| (last_poller + offset) % 3) {
                assert!(poll(&mut streams[index], &woken[index]).is_pending());
            }
            gate.send(()).unwrap();
            assert!(woken.iter().all(|woken| woken.count() > 0), "{last_poller}");
            // Only a stream that did not poll last carries on.
            let next = &mut streams[(last_poller + 1) % 3];
            assert_eq!(ready(next), (10..20).collect::<Vec<_>>());
            assert!(is_done(next));
        }
    }

    /// Dropping the owner of a file ends the streams that wait for it, as nobody reads the rest
    /// of a file whose stream is dropped. Dropping a helper ends nothing.
    #[test]
    fn streams_stop_waiting_for_a_dropped_owner() {
        let scan = TestScan::new(vec![vec![Step::Batch, Step::Gate, Step::Batch]], 3);
        let gate = scan.gate();
        let mut streams = scan.streams();
        ready(&mut streams[0]);
        let woken = Arc::<Woken>::default();
        assert!(poll(&mut streams[1], &woken).is_pending());
        assert!(poll(&mut streams[2], &Arc::default()).is_pending());
        drop(streams.remove(2));
        assert_eq!(woken.count(), 0);
        drop(streams.remove(0));
        assert!(woken.count() > 0);
        assert!(is_done(&mut streams[0]));
        // What the dropped stream held is dropped with it.
        assert!(gate.is_canceled());
    }

    /// The stream that comes on an error reports it, and its siblings end.
    #[test]
    fn one_stream_reports_the_error_of_a_shared_file() {
        for reader in 0..2 {
            let steps = vec![Step::Batch, Step::Fail, Step::Batch];
            let scan = TestScan::new(vec![steps], 2);
            let mut streams = scan.streams();
            ready(&mut streams[0]);
            let failed = poll(&mut streams[reader], &Arc::default());
            assert!(matches!(failed, Poll::Ready(Some(Err(_)))), "{failed:?}");
            assert!(streams.iter_mut().all(is_done));
            assert_eq!(scan.metric("file_scan_errors"), 1);
        }
    }

    /// Streams that skip files that fail skip them whoever reads them.
    #[test]
    fn a_sibling_skips_a_failed_file_too() {
        let failing = vec![Step::Batch, Step::Fail, Step::Batch];
        let scan = TestScan::new(vec![failing, vec![Step::Batch; 2]], 3);
        let mut streams: Vec<_> = (scan.streams().into_iter())
            .map(|stream| stream.with_on_error(OnError::Skip))
            .collect();
        let mut rows = vec![ready(&mut streams[0]), ready(&mut streams[1])];
        while let Poll::Ready(Some(batch)) = poll(&mut streams[2], &Arc::default()) {
            rows.push(batch.unwrap());
        }
        assert!(streams.iter_mut().all(is_done));
        let mut rows = rows.concat();
        rows.sort_unstable();
        let expected: Vec<i32> = (0..10).chain(1_000_000..1_000_020).collect();
        assert_eq!(rows, expected);
    }

    /// A stream whose sibling panicked with the file fails, rather than ending as if the rest of
    /// the file had no rows.
    #[test]
    fn a_panic_fails_the_streams_that_shared_the_file() {
        let scan = TestScan::new(vec![vec![Step::Batch, Step::Panic]], 3);
        let mut streams = scan.streams();
        ready(&mut streams[0]);
        let helper = &mut streams[1];
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            poll(helper, &Arc::default())
        }));
        assert!(panicked.is_err());
        for index in [0, 2] {
            let failed = poll(&mut streams[index], &Arc::default());
            assert!(matches!(failed, Poll::Ready(Some(Err(_)))), "{failed:?}");
        }
    }

    /// A reader that is pending and wakes at once is polled again only after the stream yielded:
    /// it may wait for the budget of the task that polls it.
    #[test]
    fn a_reader_that_yields_is_polled_once_per_poll() {
        let scan = TestScan::new(vec![vec![Step::Yield, Step::Yield, Step::Batch]], 2);
        let mut streams = scan.streams();
        let woken = Arc::<Woken>::default();
        for polls in 1..=2 {
            assert!(poll(&mut streams[0], &woken).is_pending());
            assert_eq!(scan.polls.load(Ordering::Relaxed), polls);
            assert_eq!(woken.count(), polls);
        }
        ready(&mut streams[0]);
    }

    /// Reads `scan` with a thread per stream. A stream that `stops_after` gives a number of
    /// batches is dropped after so many. Fails if the streams do not end.
    fn read_on_threads(
        scan: &TestScan,
        stops_after: impl Fn(usize) -> Option<usize>,
    ) -> Vec<i32> {
        let (sender, receiver) = mpsc::channel();
        let streams = scan.streams();
        let count = streams.len();
        for (index, mut stream) in streams.into_iter().enumerate() {
            let sender = sender.clone();
            let stop = stops_after(index);
            std::thread::spawn(move || {
                let mut rows = vec![];
                let mut batches = 0;
                while stop != Some(batches)
                    && let Some(batch) = futures::executor::block_on(stream.next())
                {
                    rows.extend(values(&batch.unwrap()));
                    batches += 1;
                    if (batches + index).is_multiple_of(7) {
                        std::thread::yield_now();
                    }
                }
                drop(stream);
                sender.send(rows).unwrap();
            });
        }
        let mut rows = vec![];
        for _ in 0..count {
            rows.extend(
                (receiver.recv_timeout(Duration::from_secs(60)))
                    .expect("every stream ends"),
            );
        }
        rows.sort_unstable();
        rows
    }

    /// Numbers that look random, the same in every run.
    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 32) as usize
    }

    /// Many streams on as many threads read each row once, over files of all sizes that yield
    /// now and then; and when streams are dropped at random, the others still end, with no row
    /// read twice.
    #[test]
    fn many_streams_read_every_row_once() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for round in 0..400 {
            let streams = 1 + random(&mut seed) % 12;
            let files = (0..=random(&mut seed) % 5)
                .map(|_| {
                    (0..random(&mut seed) % 60)
                        .map(|_| match random(&mut seed) % 4 {
                            0 => Step::Yield,
                            _ => Step::Batch,
                        })
                        .collect()
                })
                .collect();
            let scan = TestScan::new(files, streams);
            if round % 2 == 0 {
                assert_eq!(read_on_threads(&scan, |_| None), scan.rows());
                assert_eq!(scan.metric("files_processed"), scan.files.len());
            } else {
                let stops: Vec<_> = (0..streams)
                    .map(|_| {
                        let stop = random(&mut seed) % 30;
                        (stop < 15).then_some(stop)
                    })
                    .collect();
                let mut rows = read_on_threads(&scan, |index| stops[index]);
                let read = rows.len();
                rows.dedup();
                assert_eq!(rows.len(), read);
            }
        }
    }
}
