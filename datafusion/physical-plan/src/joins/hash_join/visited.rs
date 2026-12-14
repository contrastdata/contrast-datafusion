// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Build rows matched by any probe partition of one hash join execution.

use arrow::array::{Array, ArrayRef, BooleanBufferBuilder, UInt64Array};
use arrow::buffer::BooleanBuffer;
use datafusion_common::NullEquality;
use futures::channel::oneshot;
use futures::future::{FutureExt, Shared};
use parking_lot::Mutex;

use crate::joins::utils::matchable_join_keys;

pub(super) type AllMatched = Shared<oneshot::Receiver<()>>;

/// Check for completion under the same lock as the visited bitmap.
/// A probe partition may match a row visited by any other partition.
struct SemiJoin {
    /// All bytes before this one are full.
    next_byte: usize,
    /// Rows excluded at build time are already done, but must not be emitted.
    has_unmatchable: bool,
    signal: Option<oneshot::Sender<()>>,
    done: AllMatched,
}

struct State {
    bitmap: BooleanBufferBuilder,
    semi: Option<SemiJoin>,
}

pub(super) struct Visited(Mutex<State>);

impl Visited {
    pub(super) fn new(rows: usize) -> Self {
        let mut bitmap = BooleanBufferBuilder::new(rows);
        bitmap.append_n(rows, false);
        Self(Mutex::new(State { bitmap, semi: None }))
    }

    /// Only a non-spilling LeftSemi subscribes. Track individual rows as a
    /// residual predicate can distinguish rows with identical keys. Use
    /// the same combined logical validity as insertion into the hash map.
    pub(super) fn all_matched(
        &self,
        keys: &[ArrayRef],
        null_equality: NullEquality,
    ) -> AllMatched {
        let State { bitmap, semi } = &mut *self.0.lock();
        let semi = semi.get_or_insert_with(|| {
            // Pre-fill unmatchable rows. We can then use the same fast
            // set-only loop for every join and keep no extra bitmap.
            let mask = matchable_join_keys(keys, null_equality);
            if let Some(valid) = &mask {
                bitmap.truncate(0);
                bitmap.append_buffer(&!valid.inner());
            }
            let (signal, done) = oneshot::channel();
            SemiJoin {
                next_byte: 0,
                has_unmatchable: mask.is_some(),
                signal: Some(signal),
                done: done.shared(),
            }
        });
        semi.done.clone()
    }

    /// Record the rows that passed both equality and any residual filter.
    /// Returns true if this LeftSemi can skip even the rest of this batch.
    pub(super) fn mark(&self, indices: &UInt64Array) -> bool {
        // No outer join padding has been added at this point.
        debug_assert_eq!(indices.null_count(), 0);
        let mut state = self.0.lock();
        let State { bitmap, semi } = &mut *state;
        for &index in indices.values() {
            bitmap.set_bit(index as usize, true);
        }
        let Some(semi) = semi else {
            return false;
        };
        // Pass each full byte once, however many batches repeat an
        // already matched row. The last byte may be partial.
        let bits = bitmap.as_slice();
        while bits.get(semi.next_byte) == Some(&u8::MAX) {
            semi.next_byte += 1;
        }
        let tail = bits
            .get(semi.next_byte)
            .map_or(0, |b| b.trailing_ones() as usize);
        if semi.next_byte * 8 + tail < bitmap.len() {
            return false;
        }
        if let Some(signal) = semi.signal.take() {
            drop(state);
            let _ = signal.send(());
        }
        true
    }

    /// Only the last probe partition takes the bitmap. Remove any bits
    /// pre-filled for LeftSemi using the original build keys.
    pub(super) fn finish(&self, keys: &[ArrayRef]) -> BooleanBuffer {
        let mut state = self.0.lock();
        let mut visited = state.bitmap.finish();
        if state.semi.as_ref().is_some_and(|s| s.has_unmatchable)
            && let Some(valid) =
                matchable_join_keys(keys, NullEquality::NullEqualsNothing)
        {
            visited &= valid.inner();
        }
        visited
    }
}
