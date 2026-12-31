// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Build rows matched by any probe partition of one join execution.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use arrow::array::ArrayRef;
use arrow::buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use datafusion_common::NullEquality;
use futures::channel::oneshot;
use futures::future::{FutureExt, Shared};
use parking_lot::Mutex;

use crate::joins::utils::matchable_join_keys;

pub(super) type AllMatched = Shared<oneshot::Receiver<()>>;

/// The build rows that a left semi, anti or mark join still waits for.
struct Completion {
    /// The matchable rows that no partition has matched.
    unmatched: AtomicUsize,
    /// Rows excluded at build time are done, but are not matches.
    has_unmatchable: bool,
    signal: Mutex<Option<oneshot::Sender<()>>>,
    done: AllMatched,
}

/// A bitmap of the build rows, which every probe partition marks without
/// waiting for the others.
///
/// A row's bit is only ever set, and nothing else is published by setting it,
/// so `Relaxed` suffices: [`ProbeCompletion`] orders all marks before the last
/// partition reads the final bitmap, and a partition that misses the mark of
/// another only does work again.
///
/// [`ProbeCompletion`]: crate::joins::probe_completion::ProbeCompletion
pub(super) struct Visited {
    words: Vec<AtomicU64>,
    rows: usize,
    completion: OnceLock<Completion>,
}

const WORD: usize = u64::BITS as usize;

impl Visited {
    pub(super) fn new(rows: usize) -> Self {
        Self {
            words: std::iter::repeat_with(AtomicU64::default)
                .take(rows.div_ceil(WORD))
                .collect(),
            rows,
            completion: OnceLock::new(),
        }
    }

    /// Subscribe once per probe partition for a left semi, anti or mark
    /// join, before the partition marks a row. Only the first subscriber
    /// computes the unmatchable rows.
    pub(super) fn all_matched(
        &self,
        matchable: impl FnOnce() -> Option<NullBuffer>,
    ) -> AllMatched {
        let completion = self.completion.get_or_init(|| {
            // Pre-fill unmatchable rows. We can then use the same fast
            // set-only loop for every join and keep no extra bitmap.
            let mask = matchable();
            let mut unmatched = self.rows;
            if let Some(valid) = &mask {
                unmatched -= self.set((!valid.inner()).set_indices());
            }
            let (signal, done) = oneshot::channel();
            let signal = if unmatched == 0 {
                let _ = signal.send(());
                None
            } else {
                Some(signal)
            };
            Completion {
                unmatched: AtomicUsize::new(unmatched),
                has_unmatchable: mask.is_some(),
                signal: Mutex::new(signal),
                done: done.shared(),
            }
        });
        completion.done.clone()
    }

    /// The marks of `rows` so far.
    pub(super) fn slice(&self, rows: Range<usize>) -> BooleanBuffer {
        let first = rows.start / WORD;
        let words = self.words[first..rows.end.div_ceil(WORD).max(first)]
            .iter()
            .map(|word| word.load(Ordering::Relaxed).to_le())
            .collect::<ScalarBuffer<u64>>();
        BooleanBuffer::new(words.into_inner(), rows.start % WORD, rows.len())
    }

    /// A nested loop can skip matched rows before evaluating its predicate.
    pub(super) fn next_unvisited(&self, from: usize) -> usize {
        let mut skip = from % WORD;
        for (index, word) in self.words.iter().enumerate().skip(from / WORD) {
            let unvisited = !word.load(Ordering::Relaxed) >> skip << skip;
            if unvisited != 0 {
                return (index * WORD + unvisited.trailing_zeros() as usize)
                    .min(self.rows);
            }
            skip = 0;
        }
        self.rows
    }

    /// Record the rows that passed both equality and any residual filter.
    /// Returns true if every matchable build row has now matched.
    pub(super) fn mark(&self, indices: impl IntoIterator<Item = usize>) -> bool {
        let new = self.set(indices);
        let Some(completion) = self.completion.get() else {
            return false;
        };
        if new == 0 {
            return completion.unmatched.load(Ordering::Relaxed) == 0;
        }
        // Each row is new to one partition, so one of them takes the last.
        let last = completion.unmatched.fetch_sub(new, Ordering::Relaxed) == new;
        if last && let Some(signal) = completion.signal.lock().take() {
            let _ = signal.send(());
        }
        last
    }

    /// Sets the bits of `indices`, and counts those that were not set.
    ///
    /// Probe rows often repeat the key of the row before, and most find rows
    /// that were matched long ago. Only a new match writes, so that the cores
    /// can share the cache lines of the others.
    fn set(&self, indices: impl IntoIterator<Item = usize>) -> usize {
        let mut new = 0;
        let mut flush = |word: usize, bits: u64| {
            let Some(word) = self.words.get(word) else {
                debug_assert_eq!(bits, 0, "a mark past the build rows");
                return;
            };
            if bits & !word.load(Ordering::Relaxed) != 0 {
                let before = word.fetch_or(bits, Ordering::Relaxed);
                new += (bits & !before).count_ones() as usize;
            }
        };
        let (mut word, mut bits) = (0, 0);
        for index in indices {
            debug_assert!(index < self.rows);
            if index / WORD != word {
                flush(word, bits);
                (word, bits) = (index / WORD, 0);
            }
            bits |= 1 << (index % WORD);
        }
        flush(word, bits);
        new
    }

    /// Only the last probe partition takes the bitmap. Remove any bits
    /// pre-filled for completion using the original build keys.
    pub(super) fn finish(&self, keys: &[ArrayRef]) -> BooleanBuffer {
        let mut visited = self.slice(0..self.rows);
        if self.completion.get().is_some_and(|s| s.has_unmatchable)
            && let Some(valid) =
                matchable_join_keys(keys, NullEquality::NullEqualsNothing)
        {
            visited &= valid.inner();
        }
        visited
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::Int32Array;

    use super::*;

    fn is_done(done: AllMatched) -> bool {
        done.now_or_never().is_some()
    }

    #[test]
    fn marks_of_many_partitions_complete_once_every_matchable_row_matched() {
        const ROWS: usize = 1000;
        // Every tenth key is NULL, which nothing matches.
        let keys: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..ROWS as i32).map(|key| (key % 10 != 0).then_some(key)),
        ));
        let matchable = || keys.logical_nulls();
        let visited = Visited::new(ROWS);
        let done = visited.all_matched(matchable);
        let completed = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for partition in 0..8 {
                let (visited, completed) = (&visited, &completed);
                scope.spawn(move || {
                    let _done = visited.all_matched(matchable);
                    // Each row is marked by two partitions, and twice in a row.
                    for row in 0..ROWS {
                        let mine = row % 8 == partition || row % 4 == partition % 4;
                        if row % 10 != 0 && row != 999 && mine && visited.mark([row, row])
                        {
                            completed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(completed.into_inner(), 0);
        assert!(!is_done(done.clone()));
        assert_eq!(visited.next_unvisited(1), 999);
        assert!(visited.mark([999]));
        assert!(visited.mark([999]));
        assert!(is_done(done));
        assert_eq!(visited.next_unvisited(0), ROWS);
        // The NULL keys are done, and yet no matches.
        let matched = visited.finish(&[Arc::clone(&keys)]);
        assert_eq!(matched, *keys.logical_nulls().unwrap().inner());
    }

    #[test]
    fn slices_and_the_next_unvisited_row_start_anywhere() {
        let visited = Visited::new(130);
        assert!(!visited.mark([0, 1, 63, 64, 129, 65]));
        for (from, next) in [(0, 2), (2, 2), (63, 66), (64, 66), (128, 128), (129, 130)] {
            assert_eq!(visited.next_unvisited(from), next, "{from}");
        }
        for (start, end) in [(0, 130), (1, 64), (63, 66), (100, 130), (130, 130), (5, 5)]
        {
            let expected = (start..end)
                .filter(|row| [0, 1, 63, 64, 65, 129].contains(row))
                .map(|row| row - start)
                .collect::<Vec<_>>();
            let slice = visited.slice(start..end);
            assert_eq!(slice.len(), end - start);
            assert_eq!(slice.set_indices().collect::<Vec<_>>(), expected);
        }
        let empty = Visited::new(0);
        assert!(!empty.mark([]));
        assert!(is_done(empty.all_matched(|| None)));
        assert_eq!((empty.next_unvisited(0), empty.slice(0..0).len()), (0, 0));
    }
}
