// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Build rows matched by any probe partition of one join execution.

use arrow::array::{ArrayRef, BooleanBufferBuilder};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use datafusion_common::NullEquality;
use futures::channel::oneshot;
use futures::future::{FutureExt, Shared};
use parking_lot::Mutex;

use crate::joins::utils::matchable_join_keys;

pub(super) type AllMatched = Shared<oneshot::Receiver<()>>;

/// Check for completion under the same lock as the visited bitmap.
/// A probe partition may match a row visited by any other partition.
struct Completion {
    /// All rows before this one already have their final answer.
    first_unvisited: usize,
    /// Rows excluded at build time are done, but are not matches.
    has_unmatchable: bool,
    signal: Option<oneshot::Sender<()>>,
    done: AllMatched,
}

struct State {
    bitmap: BooleanBufferBuilder,
    completion: Option<Completion>,
}

pub(super) struct Visited(Mutex<State>);

/// Skip full bytes between two possibly partial bytes. The cursor used
/// for completion only moves forward, however many rows match repeatedly.
fn first_unvisited(bitmap: &BooleanBufferBuilder, mut row: usize) -> usize {
    let bits = bitmap.as_slice();
    while row < bitmap.len() {
        let offset = row % 8;
        let matched = (bits[row / 8] >> offset).trailing_ones() as usize;
        row += matched;
        if offset + matched < 8 {
            break;
        }
    }
    row
}

impl Visited {
    pub(super) fn new(rows: usize) -> Self {
        let mut bitmap = BooleanBufferBuilder::new(rows);
        bitmap.append_n(rows, false);
        Self(Mutex::new(State {
            bitmap,
            completion: None,
        }))
    }

    /// Subscribe once per probe partition for a left semi, anti or mark
    /// join. Only the first subscriber computes the unmatchable rows.
    pub(super) fn all_matched(
        &self,
        matchable: impl FnOnce() -> Option<NullBuffer>,
    ) -> AllMatched {
        let State { bitmap, completion } = &mut *self.0.lock();
        let completion = completion.get_or_insert_with(|| {
            // Pre-fill unmatchable rows. We can then use the same fast
            // set-only loop for every join and keep no extra bitmap.
            let mask = matchable();
            if let Some(valid) = &mask {
                bitmap.truncate(0);
                bitmap.append_buffer(&!valid.inner());
            }
            let (signal, done) = oneshot::channel();
            let first_unvisited = first_unvisited(bitmap, 0);
            let signal = if first_unvisited >= bitmap.len() {
                let _ = signal.send(());
                None
            } else {
                Some(signal)
            };
            Completion {
                first_unvisited,
                has_unmatchable: mask.is_some(),
                signal,
                done: done.shared(),
            }
        });
        completion.done.clone()
    }

    pub(super) fn with_bitmap<T>(&self, f: impl FnOnce(&BooleanBufferBuilder) -> T) -> T {
        f(&self.0.lock().bitmap)
    }

    /// A nested loop can skip matched rows before evaluating its predicate.
    /// If a sibling is marking rows, probing again is safe and avoids waiting.
    pub(super) fn next_unvisited(&self, from: usize) -> usize {
        let Some(state) = self.0.try_lock() else {
            return from;
        };
        if let Some(progress) = &state.completion
            && from <= progress.first_unvisited
        {
            return progress.first_unvisited;
        }
        first_unvisited(&state.bitmap, from)
    }

    /// Record the rows that passed both equality and any residual filter.
    /// Returns true if every matchable build row has now matched.
    pub(super) fn mark(&self, indices: impl IntoIterator<Item = usize>) -> bool {
        let mut state = self.0.lock();
        let State { bitmap, completion } = &mut *state;
        for index in indices {
            bitmap.set_bit(index, true);
        }
        let Some(completion) = completion else {
            return false;
        };
        completion.first_unvisited = first_unvisited(bitmap, completion.first_unvisited);
        if completion.first_unvisited < bitmap.len() {
            return false;
        }
        if let Some(signal) = completion.signal.take() {
            drop(state);
            let _ = signal.send(());
        }
        true
    }

    /// Only the last probe partition takes the bitmap. Remove any bits
    /// pre-filled for completion using the original build keys.
    pub(super) fn finish(&self, keys: &[ArrayRef]) -> BooleanBuffer {
        let mut state = self.0.lock();
        let mut visited = state.bitmap.finish();
        if state.completion.as_ref().is_some_and(|s| s.has_unmatchable)
            && let Some(valid) =
                matchable_join_keys(keys, NullEquality::NullEqualsNothing)
        {
            visited &= valid.inner();
        }
        visited
    }
}
