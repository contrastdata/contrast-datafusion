// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Aggregates the partitions of phase 1 where they are when memory runs short, before any of
//! them goes to disk.
//!
//! The table of phase 1 finds only the groups that recur soon after they came. Those that
//! recur later fill the partitions with a row each time, many times what the groups take. A
//! partition holds the rows of all tasks, though, and few enough groups to aggregate them in
//! the cache. So when the memory pool refuses a task, a round begins. Each task leaves its
//! rows to the partitions after its next batch. Once all did, the tasks aggregate the
//! partitions, each partition once. No task waits for another: they read on until the last
//! one left its rows, and take the partitions that are left when they come. Rows go to disk
//! only once a round frees little: when the groups themselves outgrow the memory.
//!
//! Phase 2 merges what a round leaves like the states that the tasks flushed, so the work of a
//! round is work that phase 2 is spared.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion_common::Result;
use log::debug;
use parking_lot::Mutex;

use super::{FusedPlan, PartBuf, Phase2, Shared};
use crate::coop::TimeSlice;
use crate::metrics::{Count, Time};

/// A round that frees less than one byte in this many held is the last.
///
/// Each new row then costs the aggregation of up to this many rows again: some 200 ns of one
/// core, that all cores share. Once rows go to disk, all that follow do too, and each is
/// written and read again, which takes about as long on fast local disks and many times that on
/// network storage. So a round pays while it frees even a small part of the memory.
const MIN_FREED_INVERSE: usize = 8;
/// A partition is aggregated again once its new rows are at least one for this many that the
/// last time left. Fewer could not free what makes a round worth it.
const MIN_FRESH_INVERSE: usize = MIN_FREED_INVERSE;

/// The rounds of one fused aggregation.
pub(super) struct Compaction {
    /// The partitions, also those of the rows with a null key column.
    partitions: usize,
    /// The rounds started.
    round: AtomicUsize,
    /// The bytes held when the last round started.
    held: Mutex<usize>,
    /// The tasks that left their rows to the partitions in the last round.
    handed: AtomicUsize,
    /// The partitions that tasks took in the last round, and those they are done with.
    taken: AtomicUsize,
    done: AtomicUsize,
    /// The bytes that the last round freed so far.
    freed: AtomicUsize,
    /// The rows that rounds merged into others.
    merged: Count,
}

/// Without the bytes held, whose lock the caller has.
impl fmt::Display for Compaction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "round {} freed {} bytes from {} of {} partitions for {} tasks",
            self.rounds(),
            self.freed.load(Ordering::Acquire),
            self.done.load(Ordering::Acquire),
            self.partitions,
            self.handed.load(Ordering::Acquire),
        )
    }
}

/// What to do about memory that runs short.
#[derive(Debug, PartialEq)]
pub(super) enum Shortage {
    /// A round frees memory: a new one, or one that goes on.
    Compact,
    /// Aggregating frees too little: rows have to go.
    Spill,
}

impl Compaction {
    /// None for keys and states that hold strings, whose rows point into the arenas of the
    /// tasks: these take most of the memory, and no round frees them.
    pub(super) fn new(plan: &FusedPlan, merged: Count) -> Option<Self> {
        let supported = plan.string_offsets().next().is_none()
            && plan.tuning.fallback_after_rows == usize::MAX
            && plan.tuning.compact;
        supported.then(|| {
            let nulls = plan.nulls.iter().map(|nulls| nulls.partitions());
            Self::of(plan.partitions() + nulls.sum::<usize>(), merged)
        })
    }

    fn of(partitions: usize, merged: Count) -> Self {
        Self {
            partitions,
            round: AtomicUsize::new(0),
            held: Mutex::new(0),
            handed: AtomicUsize::new(0),
            // No round has partitions left to take before the first one starts.
            taken: AtomicUsize::new(partitions),
            done: AtomicUsize::new(partitions),
            freed: AtomicUsize::new(0),
            merged,
        }
    }

    /// The rounds started so far.
    pub(super) fn rounds(&self) -> usize {
        self.round.load(Ordering::Acquire)
    }

    /// Whether a round is to free memory, after the pool refused some. The last round goes on
    /// while it has partitions left, and otherwise a new one starts. The pool holds `held`
    /// bytes for the aggregation.
    pub(super) fn refused(&self, held: usize) -> Shortage {
        let mut before = self.held.lock();
        if self.done.load(Ordering::Acquire) < self.partitions {
            // The tasks read on meanwhile, but not without bounds.
            return if held <= *before + *before / 4 {
                Shortage::Compact
            } else {
                debug!("{self}: {held} bytes held now, so rows spill");
                Shortage::Spill
            };
        }
        if self.rounds() > 0 {
            debug!("{self}: {held} bytes held now");
            if self.freed.load(Ordering::Acquire) < *before / MIN_FREED_INVERSE {
                return Shortage::Spill;
            }
        }
        *before = held;
        self.freed.store(0, Ordering::Release);
        self.handed.store(0, Ordering::Release);
        self.done.store(0, Ordering::Release);
        self.taken.store(0, Ordering::Release);
        self.round.fetch_add(1, Ordering::AcqRel);
        Shortage::Compact
    }

    /// Counts a task that left its rows to the partitions for the last round.
    pub(super) fn handed_over(&self) {
        self.handed.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether partitions wait to be aggregated: once the `reading` tasks that still read their
    /// input left their rows. A task whose input makes it wait is left out when the bytes
    /// `held` grow meanwhile.
    pub(super) fn has_work(&self, reading: usize, held: usize) -> bool {
        self.taken.load(Ordering::Acquire) < self.partitions
            && (self.handed.load(Ordering::Acquire) >= reading || {
                let before = *self.held.lock();
                held > before + before / 8
            })
    }

    /// The next partition of the round, which only the caller aggregates.
    fn take(&self) -> Option<usize> {
        let next = self.taken.fetch_add(1, Ordering::AcqRel);
        (next < self.partitions).then_some(next)
    }
}

/// Aggregates partitions of the round until none is left to take.
pub(super) async fn compact(
    shared: &Shared,
    plan: &Arc<FusedPlan>,
    time: &Time,
) -> Result<()> {
    let Some(compaction) = &shared.compaction else {
        return Ok(());
    };
    let mut slice = TimeSlice::begin();
    let round = compaction.rounds();
    // Partitions of the next round wait for the rows of all tasks again.
    while compaction.rounds() == round
        && let Some(mut index) = compaction.take()
    {
        let timer = time.timer();
        for plan in std::iter::once(plan).chain(&plan.nulls) {
            if index < plan.partitions() {
                let part = plan.first_partition() + index;
                compact_partition(shared, compaction, plan, part)?;
                break;
            }
            index -= plan.partitions();
        }
        compaction.done.fetch_add(1, Ordering::AcqRel);
        timer.done();
        // The readers of other queries share the threads.
        slice.give_way().await;
    }
    Ok(())
}

/// Aggregates the rows of a partition, if enough of them are new. The partition is without them
/// meanwhile, which only this task sees: phase 2 starts once all tasks ended.
fn compact_partition(
    shared: &Shared,
    compaction: &Compaction,
    plan: &Arc<FusedPlan>,
    part: usize,
) -> Result<()> {
    let (states, raws) = {
        let mut states = shared.parts[part].lock();
        let mut raws = shared.raw_parts[part].lock();
        let (mut fresh, mut kept) = (0, 0);
        for buf in states.iter().chain(raws.iter()) {
            *(if buf.compacted { &mut kept } else { &mut fresh }) += buf.rows;
        }
        if fresh == 0 || fresh < kept / MIN_FRESH_INVERSE {
            return Ok(());
        }
        (std::mem::take(&mut *states), std::mem::take(&mut *raws))
    };
    let bufs = states.iter().chain(&raws);
    let (rows, before) = bufs.fold((0, 0), |(rows, bytes), buf| {
        (rows + buf.rows, bytes + buf.bytes)
    });
    let mut reducer = Phase2::new(Arc::clone(plan));
    let mut batches = vec![];
    // A batch larger than the partition leaves its groups in the buffers of the reducer.
    reducer.reduce_window(states, raws, rows + 1, &mut batches)?;
    debug_assert!(batches.is_empty());
    let Phase2 {
        carry, raw_carry, ..
    } = reducer;
    let width = plan.k + plan.raw.as_ref().map_or(0, |raw| raw.words);
    let (mut left, mut after) = (0, 0);
    for (mut words, width, parts) in [
        (carry, plan.stride(), &shared.parts),
        (raw_carry, width, &shared.raw_parts),
    ] {
        if words.is_empty() {
            continue;
        }
        words.shrink_to_fit();
        let buf = PartBuf {
            rows: words.len() / width,
            bytes: words.capacity() * 8,
            cur: words,
            compacted: true,
            ..Default::default()
        };
        left += buf.rows;
        after += buf.bytes;
        parts[part].lock().push(buf);
    }
    compaction.merged.add(rows - left);
    if after <= before {
        shared.reservation.shrink(before - after);
        compaction.freed.fetch_add(before - after, Ordering::AcqRel);
    } else {
        // States can be larger than the raw rows they came from.
        shared.reservation.grow(after - before);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finish(compaction: &Compaction, freed: usize) {
        while compaction.take().is_some() {
            compaction.done.fetch_add(1, Ordering::AcqRel);
        }
        compaction.freed.store(freed, Ordering::Release);
    }

    #[test]
    fn partitions_are_aggregated_once_all_tasks_left_their_rows() {
        let compaction = Compaction::of(3, Count::new());
        assert!(!compaction.has_work(2, 0));
        assert_eq!(compaction.refused(1000), Shortage::Compact);
        assert!(!compaction.has_work(2, 1000));
        compaction.handed_over();
        assert!(!compaction.has_work(2, 1000));
        // A task that waits for its input holds nobody up for long.
        assert!(compaction.has_work(2, 1200));
        compaction.handed_over();
        assert!(compaction.has_work(2, 1000));
        assert_eq!(compaction.take(), Some(0));
        assert_eq!(compaction.take(), Some(1));
        assert!(compaction.has_work(2, 1000));
        assert_eq!(compaction.take(), Some(2));
        assert!(!compaction.has_work(2, 1000));
        assert_eq!(compaction.take(), None);
    }

    #[test]
    fn another_round_starts_while_the_last_freed_enough() {
        let compaction = Compaction::of(3, Count::new());
        assert_eq!(compaction.refused(1000), Shortage::Compact);
        // The round goes on.
        assert_eq!(compaction.refused(1100), Shortage::Compact);
        assert_eq!(compaction.rounds(), 1);
        finish(&compaction, 600);
        assert_eq!(compaction.refused(1000), Shortage::Compact);
        assert_eq!(compaction.rounds(), 2);
        assert!(!compaction.has_work(1, 1000));
    }

    #[test]
    fn rows_spill_once_a_round_freed_little() {
        let compaction = Compaction::of(3, Count::new());
        assert_eq!(compaction.refused(1000), Shortage::Compact);
        // The round may free more, while the memory grows little.
        assert_eq!(compaction.refused(1200), Shortage::Compact);
        assert_eq!(compaction.refused(1300), Shortage::Spill);
        finish(&compaction, 100);
        assert_eq!(compaction.refused(1000), Shortage::Spill);
        assert_eq!(compaction.rounds(), 1);
    }
}
