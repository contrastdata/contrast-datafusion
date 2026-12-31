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

//! Aggregates the partitions of phase 1 where they are when memory runs short, before any of
//! them goes to disk.
//!
//! The table of phase 1 finds only the groups that recur soon after they came. Those that
//! recur later fill the partitions with a row each time, many times what the groups take. A
//! partition holds the rows of all tasks, though, and few enough groups to aggregate them in
//! the cache. So when the memory pool refuses a task, each task leaves its rows to the
//! partitions and aggregates those that hold enough new rows, in a round that no task waits
//! for. Rows go to disk only once a round frees little: when the groups themselves outgrow the
//! memory.
//!
//! Phase 2 merges what a round leaves like the states that the tasks flushed, so the work of a
//! round is work that phase 2 is spared.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion_common::Result;
use parking_lot::Mutex;

use super::{FusedPlan, PartBuf, Phase2, Shared};
use crate::metrics::{Count, Time};

/// A round that frees less than one byte in this many held is the last.
const MIN_FREED_INVERSE: usize = 4;
/// A partition is aggregated again once its new rows are at least one for this many that the
/// last time left. So each new row costs the aggregation of a few at most.
const MIN_FRESH_INVERSE: usize = 2;

/// The rounds of one fused aggregation.
pub(super) struct Compaction {
    /// The rounds started.
    round: AtomicUsize,
    /// The bytes held when the last round started.
    held: Mutex<usize>,
    /// The bytes that the last round freed so far.
    freed: AtomicUsize,
    /// The tasks that did their part of the last round.
    did: AtomicUsize,
    /// The rows that rounds merged into others.
    merged: Count,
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
        supported.then(|| Self {
            round: AtomicUsize::new(0),
            held: Mutex::new(0),
            freed: AtomicUsize::new(0),
            did: AtomicUsize::new(0),
            merged,
        })
    }

    /// The rounds started so far.
    pub(super) fn rounds(&self) -> usize {
        self.round.load(Ordering::Acquire)
    }

    /// Whether another round is to free memory, which it starts, when the pool refused a task
    /// that did its part of `done` rounds. The pool held `held` bytes for the aggregation, of
    /// which `tasks` still read their input.
    pub(super) fn refused(&self, done: usize, held: usize, tasks: usize) -> Shortage {
        let mut before = self.held.lock();
        let round = self.rounds();
        if done < round {
            // The task has yet to do its part of the last one.
            return Shortage::Compact;
        }
        if round > 0 && self.freed.load(Ordering::Acquire) < *before / MIN_FREED_INVERSE {
            // The others may still free more, unless too much came meanwhile.
            let goes_on = self.did.load(Ordering::Acquire) < tasks;
            return if goes_on && held <= *before + *before / 8 {
                Shortage::Compact
            } else {
                Shortage::Spill
            };
        }
        *before = held;
        self.freed.store(0, Ordering::Release);
        self.did.store(0, Ordering::Release);
        self.round.fetch_add(1, Ordering::AcqRel);
        Shortage::Compact
    }
}

/// Does a task's part of a round, after it left its rows to the partitions: aggregates each
/// partition that has enough new rows and that no other task took. Tasks begin with different
/// ones.
pub(super) async fn compact(
    shared: &Shared,
    plan: &Arc<FusedPlan>,
    time: &Time,
) -> Result<()> {
    let Some(compaction) = &shared.compaction else {
        return Ok(());
    };
    let first = shared.handed.load(Ordering::Acquire);
    for plan in std::iter::once(plan).chain(&plan.nulls) {
        let count = plan.partitions();
        for index in 0..count {
            let part = plan.first_partition() + (first * 37 + index) % count;
            let timer = time.timer();
            let compacted = compact_partition(shared, compaction, plan, part)?;
            timer.done();
            if compacted {
                // The readers of other queries share the threads.
                tokio::task::yield_now().await;
            }
        }
    }
    compaction.did.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

/// Aggregates the rows of a partition, if enough of them are new. The partition is without them
/// meanwhile, which only this task sees: phase 2 starts once all tasks ended.
fn compact_partition(
    shared: &Shared,
    compaction: &Compaction,
    plan: &Arc<FusedPlan>,
    part: usize,
) -> Result<bool> {
    let (states, raws) = {
        let mut states = shared.parts[part].lock();
        let mut raws = shared.raw_parts[part].lock();
        let (mut fresh, mut kept) = (0, 0);
        for buf in states.iter().chain(raws.iter()) {
            *(if buf.compacted { &mut kept } else { &mut fresh }) += buf.rows;
        }
        if fresh == 0 || fresh < kept / MIN_FRESH_INVERSE {
            return Ok(false);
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
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compaction() -> Compaction {
        Compaction {
            round: AtomicUsize::new(0),
            held: Mutex::new(0),
            freed: AtomicUsize::new(0),
            did: AtomicUsize::new(0),
            merged: Count::new(),
        }
    }

    #[test]
    fn another_round_starts_while_the_last_freed_enough() {
        let compaction = compaction();
        assert_eq!(compaction.refused(0, 1000, 2), Shortage::Compact);
        assert_eq!(compaction.rounds(), 1);
        // The other task joins the round rather than start one.
        assert_eq!(compaction.refused(0, 1100, 2), Shortage::Compact);
        assert_eq!(compaction.rounds(), 1);
        compaction.freed.store(600, Ordering::Release);
        compaction.did.store(2, Ordering::Release);
        assert_eq!(compaction.refused(1, 1000, 2), Shortage::Compact);
        assert_eq!(compaction.rounds(), 2);
        assert_eq!(compaction.freed.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rows_spill_once_a_round_freed_little() {
        let compaction = compaction();
        assert_eq!(compaction.refused(0, 1000, 2), Shortage::Compact);
        compaction.freed.store(100, Ordering::Release);
        compaction.did.store(1, Ordering::Release);
        // The other task may free more, while the memory grows little.
        assert_eq!(compaction.refused(1, 1100, 2), Shortage::Compact);
        assert_eq!(compaction.refused(1, 1200, 2), Shortage::Spill);
        compaction.did.store(2, Ordering::Release);
        assert_eq!(compaction.refused(1, 1000, 2), Shortage::Spill);
        // Tasks that ended do no part of a round.
        compaction.did.store(1, Ordering::Release);
        assert_eq!(compaction.refused(1, 1000, 1), Shortage::Spill);
        assert_eq!(compaction.rounds(), 1);
    }
}
