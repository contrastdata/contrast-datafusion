// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The final build-side rows of a collected join, shared out among its probe
//! partitions.
//!
//! A join that keeps its build side (`Left`, `Full`, `LeftSemi`, `LeftAnti`,
//! `LeftMark`) emits build rows once every probe partition has finished, since
//! only then is the bitmap of the rows that probes matched complete. When the
//! last partition emitted them all, a large build side made that a serial step
//! of the query, and left one output partition with most of the rows for
//! whatever runs above the join. Instead, the partitions that finish before the
//! last one wait for it to publish the final bitmap, and then each emits an
//! even share of the build rows.
//!
//! A partition waits only if every probe partition has the build side when it
//! finishes: they are then all being run, and the last one will come. A caller
//! that runs the partitions one after another (each to its end before it starts
//! the next) never has them all at once, so no partition waits, and the last
//! one emits every row as before. A partition that stops before it finishes,
//! as one whose consumer has seen enough rows, tells the others through
//! [`ProbeCompletion::abandon`], after which there are no final rows to wait
//! for.
//!
//! [`ProbeCompletion::abandon`]: crate::joins::probe_completion::ProbeCompletion

use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};

use arrow::buffer::BooleanBuffer;
use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::Shared;
use parking_lot::Mutex;

use crate::joins::hash_join::parallel_build;
use crate::joins::probe_completion::ProbeSideSummary;

/// What the last probe partition hands the partitions that share the final
/// rows with it.
#[derive(Debug, Clone)]
pub(super) struct FinalStage {
    /// The final bitmap of the build rows that probes matched.
    pub(super) visited: BooleanBuffer,
    /// What every probe partition together saw.
    pub(super) summary: ProbeSideSummary,
    /// How many partitions share the final rows.
    sharers: usize,
}

impl FinalStage {
    /// The build rows that the sharer numbered `share` emits: an even share
    /// of them, in order.
    pub(super) fn rows(&self, share: usize) -> Range<usize> {
        let rows = self.visited.len();
        rows * share / self.sharers..rows * (share + 1) / self.sharers
    }
}

type Published = Shared<oneshot::Receiver<Option<FinalStage>>>;

/// The final rows of one execution of a collected join, which its probe
/// partitions share. See the [module docs](self).
pub(super) struct FinalRows {
    /// The probe partitions of the join.
    partitions: usize,
    /// How many probe partitions have the build side.
    started: AtomicUsize,
    /// How many partitions share the final rows so far.
    sharers: Mutex<usize>,
    sender: Mutex<Option<oneshot::Sender<Option<FinalStage>>>>,
    published: Published,
}

impl FinalRows {
    /// The final rows of a join of `partitions` probe partitions over a build
    /// side of `rows` rows, if the partitions share them: for join types that
    /// emit build rows once the probe side is exhausted (`emits_final`),
    /// except null-aware ones, whose rules apply to all the rows at once, and
    /// only for a build side that is built on several threads.
    pub(super) fn for_build(
        rows: usize,
        partitions: usize,
        emits_final: bool,
        null_aware: bool,
    ) -> Option<Self> {
        (emits_final
            && !null_aware
            && parallel_build::build_threads(rows, partitions) > 1)
            .then(|| Self::new(partitions))
    }

    fn new(partitions: usize) -> Self {
        let (sender, receiver) = oneshot::channel();
        Self {
            partitions,
            started: AtomicUsize::new(0),
            sharers: Mutex::new(0),
            sender: Mutex::new(Some(sender)),
            published: receiver.shared(),
        }
    }

    /// Records that a probe partition has the build side.
    pub(super) fn start(&self) {
        self.started.fetch_add(1, Ordering::Relaxed);
    }

    /// Joins the sharers of the final rows if every probe partition has the
    /// build side, returning the number of this partition's share. Called by a
    /// partition that has finished probing, before it reports that it has.
    pub(super) fn share(&self) -> Option<usize> {
        (self.started.load(Ordering::Relaxed) == self.partitions).then(|| {
            let mut sharers = self.sharers.lock();
            *sharers += 1;
            *sharers - 1
        })
    }

    /// Publishes the final bitmap `visited` and the `summary` of the probe
    /// side, called by the last partition to finish once every other has
    /// reported. Returns the stage with the number of the last partition's own
    /// share, `share` if it joined the sharers already.
    pub(super) fn publish_final(
        &self,
        visited: BooleanBuffer,
        summary: ProbeSideSummary,
        share: Option<usize>,
    ) -> (FinalStage, usize) {
        let (share, sharers) = {
            let mut sharers = self.sharers.lock();
            let share = share.unwrap_or_else(|| {
                *sharers += 1;
                *sharers - 1
            });
            (share, *sharers)
        };
        let stage = FinalStage {
            visited,
            summary,
            sharers,
        };
        self.publish(Some(stage.clone()));
        (stage, share)
    }

    /// Hands `stage` to the partitions that wait for it, `None` when there
    /// are no final rows. Only the first call publishes.
    pub(super) fn publish(&self, stage: Option<FinalStage>) {
        if let Some(sender) = self.sender.lock().take() {
            // Fails only once no partition waits.
            let _ = sender.send(stage);
        }
    }

    /// The wait of a partition for the published stage.
    pub(super) fn wait(&self) -> FinalRowsWait {
        FinalRowsWait(self.published.clone())
    }
}

impl fmt::Debug for FinalRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FinalRows")
            .field("partitions", &self.partitions)
            .finish_non_exhaustive()
    }
}

/// A partition's wait for the [`FinalStage`] of its join.
pub(super) struct FinalRowsWait(Published);

impl FinalRowsWait {
    /// The published stage, or `None` when there are no final rows.
    pub(super) fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Option<FinalStage>> {
        self.0
            .poll_unpin(cx)
            .map(|published| published.ok().flatten())
    }
}

impl fmt::Debug for FinalRowsWait {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FinalRowsWait").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use arrow::array::{Int32Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::{JoinType, NullEquality, Result};
    use datafusion_common_runtime::SpawnedTask;
    use datafusion_execution::TaskContext;
    use datafusion_physical_expr::expressions::Column;
    use futures::StreamExt;
    use futures::future::try_join_all;

    use super::*;
    use crate::ExecutionPlan;
    use crate::common::collect;
    use crate::joins::{HashJoinExec, PartitionMode};
    use crate::test::TestMemoryExec;
    use crate::test::exec::BarrierExec;

    const PROBE_PARTITIONS: usize = 4;

    /// Rows of a build side that is built on several threads.
    const BUILD_ROWS: i32 = 1 << 19;

    fn summary() -> ProbeSideSummary {
        ProbeSideSummary {
            non_empty: true,
            has_null: false,
        }
    }

    fn stage(rows: usize, sharers: usize) -> FinalStage {
        FinalStage {
            visited: BooleanBuffer::new_unset(rows),
            summary: summary(),
            sharers,
        }
    }

    #[test]
    fn shares_cover_every_row_once() {
        for rows in [0, 1, 7, 1000] {
            for sharers in [1, 3, 8] {
                let stage = stage(rows, sharers);
                let mut next = 0;
                for share in 0..sharers {
                    let range = stage.rows(share);
                    assert_eq!(range.start, next);
                    next = range.end;
                }
                assert_eq!(next, rows);
            }
        }
    }

    #[test]
    fn partitions_share_only_once_every_one_has_the_build_side() {
        let final_rows = FinalRows::new(3);
        final_rows.start();
        final_rows.start();
        assert_eq!(final_rows.share(), None);

        final_rows.start();
        assert_eq!(final_rows.share(), Some(0));
        assert_eq!(final_rows.share(), Some(1));
        let (stage, share) =
            final_rows.publish_final(BooleanBuffer::new_unset(9), summary(), None);
        assert_eq!((stage.sharers, share), (3, 2));
    }

    #[test]
    fn the_last_partition_alone_emits_when_none_shares() {
        let final_rows = FinalRows::new(2);
        let (stage, share) =
            final_rows.publish_final(BooleanBuffer::new_unset(9), summary(), None);
        assert_eq!((stage.sharers, share), (1, 0));
        assert_eq!(stage.rows(share), 0..9);
    }

    #[test]
    fn waiting_partitions_receive_the_published_stage() {
        let final_rows = FinalRows::new(2);
        let mut wait = final_rows.wait();
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(wait.poll(&mut cx).is_pending());

        final_rows.publish(None);
        assert!(matches!(wait.poll(&mut cx), Poll::Ready(None)));
    }

    #[test]
    fn small_and_null_aware_build_sides_are_emitted_by_one_partition() {
        let rows = BUILD_ROWS as usize;
        assert!(FinalRows::for_build(1000, PROBE_PARTITIONS, true, false).is_none());
        assert!(FinalRows::for_build(rows, PROBE_PARTITIONS, true, true).is_none());
        assert!(FinalRows::for_build(rows, PROBE_PARTITIONS, false, false).is_none());
        assert!(FinalRows::for_build(rows, 1, true, false).is_none());
    }

    fn schema(prefix: &str) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(format!("{prefix}_key"), DataType::Int32, false),
            Field::new(format!("{prefix}_value"), DataType::Int32, false),
        ]))
    }

    fn batch(schema: &SchemaRef, keys: Vec<i32>) -> Result<RecordBatch> {
        let values = Int32Array::from(keys.clone());
        Ok(RecordBatch::try_new(
            Arc::clone(schema),
            vec![Arc::new(Int32Array::from(keys)), Arc::new(values)],
        )?)
    }

    /// `PROBE_PARTITIONS` partitions that hold every third key of the build
    /// side between them.
    fn probe_partitions() -> Result<Vec<Vec<RecordBatch>>> {
        let probe_schema = schema("probe");
        (0..PROBE_PARTITIONS as i32)
            .map(|partition| {
                let keys = (0..BUILD_ROWS)
                    .step_by(3)
                    .filter(|key| key % PROBE_PARTITIONS as i32 == partition)
                    .collect();
                Ok(vec![batch(&probe_schema, keys)?])
            })
            .collect()
    }

    fn memory_probe() -> Result<Arc<dyn ExecutionPlan>> {
        Ok(TestMemoryExec::try_new_exec(
            &probe_partitions()?,
            schema("probe"),
            None,
        )?)
    }

    /// A join that collects a build side with keys `0..BUILD_ROWS`.
    fn join(
        join_type: JoinType,
        probe: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<HashJoinExec>> {
        let build_schema = schema("build");
        let build = TestMemoryExec::try_new_exec(
            &[vec![batch(&build_schema, (0..BUILD_ROWS).collect())?]],
            Arc::clone(&build_schema),
            None,
        )?;
        let on = vec![(
            Arc::new(Column::new("build_key", 0)) as _,
            Arc::new(Column::new("probe_key", 0)) as _,
        )];
        Ok(Arc::new(HashJoinExec::try_new(
            build,
            probe,
            on,
            None,
            &join_type,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    fn rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// The rows that `join_type` emits, and how many of them are final rows.
    fn expected(join_type: JoinType) -> (usize, usize) {
        let all = BUILD_ROWS as usize;
        let matched = all.div_ceil(3);
        match join_type {
            JoinType::Left | JoinType::Full => (all, all - matched),
            JoinType::LeftSemi => (matched, matched),
            JoinType::LeftAnti => (all - matched, all - matched),
            JoinType::LeftMark => (all, all),
            _ => unreachable!(),
        }
    }

    const JOIN_TYPES: [JoinType; 5] = [
        JoinType::Left,
        JoinType::Full,
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::LeftMark,
    ];

    #[rstest::rstest]
    #[tokio::test]
    async fn left_existence_wakes_pending_partitions_to_share_final_rows(
        #[values(JoinType::LeftSemi, JoinType::LeftAnti, JoinType::LeftMark)]
        join_type: JoinType,
    ) -> Result<()> {
        // No probe partition can reach EOF. Each supplies a disjoint part
        // of the build keys, then waits forever for another batch.
        let partitions = (0..PROBE_PARTITIONS as i32)
            .map(|part| {
                let keys = (part..BUILD_ROWS).step_by(PROBE_PARTITIONS).collect();
                Ok(vec![batch(&schema("probe"), keys)?])
            })
            .collect::<Result<Vec<_>>>()?;
        let probe = Arc::new(
            BarrierExec::new(partitions, schema("probe"))
                .with_finish_barrier()
                .with_log(false),
        );
        let join = join(join_type, Arc::clone(&probe) as _)?;
        let context = Arc::new(TaskContext::default());
        let streams = (0..PROBE_PARTITIONS)
            .map(|i| join.execute(i, Arc::clone(&context)))
            .collect::<Result<Vec<_>>>()?;
        let (outputs, ()) = tokio::time::timeout(Duration::from_secs(60), async {
            tokio::join!(try_join_all(streams.into_iter().map(collect)), probe.wait())
        })
        .await
        .expect("all probe streams stop without another batch");
        let outputs = outputs?;
        assert_eq!(
            outputs.iter().map(|o| rows(o)).sum::<usize>(),
            if join_type == JoinType::LeftAnti {
                0
            } else {
                BUILD_ROWS as usize
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn partitions_run_together_share_the_final_rows() -> Result<()> {
        let shared =
            parallel_build::build_threads(BUILD_ROWS as usize, PROBE_PARTITIONS) > 1;
        for join_type in JOIN_TYPES {
            // Every partition has the build side before any probes: the
            // probe side starts once all of them are waiting for it.
            let probe = Arc::new(
                BarrierExec::new(probe_partitions()?, schema("probe")).with_log(false),
            );
            let join = join(join_type, Arc::clone(&probe) as _)?;
            let context = Arc::new(TaskContext::default());
            let streams = (0..PROBE_PARTITIONS)
                .map(|partition| join.execute(partition, Arc::clone(&context)))
                .collect::<Result<Vec<_>>>()?;
            let (outputs, ()) = tokio::join!(
                try_join_all(streams.into_iter().map(collect)),
                probe.wait()
            );
            let outputs = outputs?;

            let (all, final_rows) = expected(join_type);
            assert_eq!(outputs.iter().map(|o| rows(o)).sum::<usize>(), all);
            if shared {
                // Each partition emits an even share of the final rows.
                for output in &outputs {
                    let rows = rows(output);
                    assert!(
                        rows >= final_rows / (2 * PROBE_PARTITIONS),
                        "{join_type}: {rows} rows of {all}"
                    );
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn partitions_run_one_after_another_leave_the_last_one_every_final_row()
    -> Result<()> {
        for join_type in JOIN_TYPES {
            let join = join(join_type, memory_probe()?)?;
            let context = Arc::new(TaskContext::default());
            let mut outputs = vec![];
            for partition in 0..PROBE_PARTITIONS {
                let stream = join.execute(partition, Arc::clone(&context))?;
                outputs.push(collect(stream).await?);
            }

            let (all, final_rows) = expected(join_type);
            assert_eq!(outputs.iter().map(|o| rows(o)).sum::<usize>(), all);
            let last = rows(&outputs[PROBE_PARTITIONS - 1]);
            assert!(last >= final_rows, "{join_type}: {last} rows");
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_partition_that_stops_early_does_not_hold_up_the_others() -> Result<()> {
        let join = join(JoinType::Left, memory_probe()?)?;
        let context = Arc::new(TaskContext::default());
        let mut streams = (0..PROBE_PARTITIONS)
            .map(|partition| join.execute(partition, Arc::clone(&context)))
            .collect::<Result<Vec<_>>>()?;
        let mut stopped = streams.remove(0);

        let others = SpawnedTask::spawn(try_join_all(streams.into_iter().map(collect)));
        // The first batch of the matches comes once the build side is ready.
        assert!(stopped.next().await.transpose()?.is_some());
        drop(stopped);

        let outputs = tokio::time::timeout(Duration::from_secs(60), others.join())
            .await
            .expect("the other partitions finish")
            .expect("the other partitions do not panic")?;
        // The matches of the stopped partition are missing, so no partition
        // emits the unmatched build rows.
        let matched = (BUILD_ROWS as usize).div_ceil(3);
        let rows = outputs.iter().map(|o| rows(o)).sum::<usize>();
        assert!(rows < matched, "{rows} rows");
        Ok(())
    }
}
