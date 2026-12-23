// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Lets idle streams of a scan read on in the files their siblings opened.
//!
//! Sibling streams take whole files (or ranges of them) from one queue, so once the queue is
//! empty, a stream that opened a large file would read it alone, and what consumes its batches
//! would run on one thread, however many streams are idle. Instead, a stream keeps what it holds,
//! its open files and their reader, on its [`Desk`], where every sibling finds it. Whoever wants
//! a batch takes the work off the desk, polls it once and puts it back: batches go to whichever
//! stream asks for one, while reading a file stays one sequence of reads in one reader, so
//! nothing is fetched or decoded twice.
//!
//! A stream waits for another only while that one is in the middle of a poll, or together with
//! it for I/O: the work is polled with the desk's own waker, which wakes every stream waiting at
//! it, so any of them carries on, whatever becomes of the stream that polled it last or opened
//! the file.

use std::sync::Arc;
use std::task::{Context, Wake, Waker};

use parking_lot::Mutex;

/// The fewest rows left to read of a file for siblings to help with it: a few batches, below
/// which handing them over costs more than it spreads.
pub(super) const MIN_SHARED_ROWS: usize = 4 * 8192;

/// The least [`PartitionedFile::scan_cost`] of a file for siblings to help with it, as long as
/// the rows to read of it are not known: before it is opened, or if its format does not tell.
///
/// [`PartitionedFile::scan_cost`]: crate::PartitionedFile::scan_cost
pub(super) const MIN_SHARED_COST: u64 = 256 * 1024;

/// The most siblings that wait at one desk. Each batch taken from it wakes them all, and one
/// reader keeps no more consumers busy than this unless they do many times its work.
const MAX_WAITING: usize = 8;

/// Work that a stream holds and its siblings may help with.
pub(super) trait Shareable: Send {
    /// Whether enough is left of it for siblings to help.
    fn worth_sharing(&self) -> bool;

    /// Whether polling it may add to it, by taking another file from the queue.
    fn may_grow(&self) -> bool;
}

/// Where a stream keeps the work it holds between polls.
pub(super) struct Desk<W> {
    state: Mutex<DeskState<W>>,
}

struct DeskState<W> {
    work: Work<W>,
    /// While the work is taken: whether siblings wait for it to come back.
    expects: bool,
    /// Whether the work's I/O progressed since it was last taken.
    notified: bool,
    /// The owner, waiting for its work.
    owner: Option<Waker>,
    /// The siblings waiting for the work.
    helpers: Vec<Waker>,
}

/// The work of a desk.
enum Work<W> {
    /// On the desk.
    Here(W),
    /// Taken by a stream that polls it.
    Taken,
    /// Lost to a stream that panicked while it polled it.
    Lost,
    /// Finished, or gone with its owner.
    Closed,
}

/// Who takes work off a desk.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Who {
    Owner,
    Helper,
}

/// What a stream finds at a desk.
pub(super) enum Found<W> {
    /// The work, to be polled and [put back](Desk::put_back).
    Work(W),
    /// Another stream polls it. This one is woken once it is back.
    Busy,
    /// Nothing for this stream, now or later.
    Nothing,
    /// A stream panicked with the work.
    Lost,
}

impl<W> std::fmt::Debug for Desk<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Desk").finish_non_exhaustive()
    }
}

impl<W: Shareable> Desk<W> {
    pub(super) fn new(work: W) -> Self {
        Self {
            state: Mutex::new(DeskState {
                work: Work::Here(work),
                expects: false,
                notified: false,
                owner: None,
                helpers: Vec::new(),
            }),
        }
    }

    /// Takes the work, or registers `cx` to be woken once it is back.
    pub(super) fn take(&self, who: Who, cx: &Context<'_>) -> Found<W> {
        let mut state = self.state.lock();
        match &state.work {
            Work::Here(work) if who == Who::Helper && !work.worth_sharing() => {
                Found::Nothing
            }
            Work::Here(work) => {
                // Work that may grow may be worth sharing after this poll: siblings wait to see.
                let expects = work.worth_sharing() || work.may_grow();
                state.expects = expects;
                state.notified = false;
                match std::mem::replace(&mut state.work, Work::Taken) {
                    Work::Here(work) => Found::Work(work),
                    _ => unreachable!("matched above"),
                }
            }
            Work::Taken if who == Who::Helper && !state.expects => Found::Nothing,
            Work::Taken => {
                if state.wait(who, cx.waker()) {
                    Found::Busy
                } else {
                    Found::Nothing
                }
            }
            Work::Lost => Found::Lost,
            Work::Closed => Found::Nothing,
        }
    }

    /// Changes the work, if it is on the desk.
    pub(super) fn change(&self, change: impl FnOnce(&mut W)) {
        if let Work::Here(work) = &mut self.state.lock().work {
            change(work);
        }
    }

    /// Puts work back that was taken, after a poll that gave a batch, and wakes the streams that
    /// wait for it.
    pub(super) fn put_back(&self, work: W) {
        let (gone, waiting) = {
            let mut state = self.state.lock();
            (state.put(work), state.waiting())
        };
        drop(gone);
        waiting.into_iter().for_each(Waker::wake);
    }

    /// Puts work back whose I/O is pending, and registers `cx` to be woken as it progresses.
    /// Returns false if this stream need not wait for it: its owner is gone, or too little is
    /// left of it for a sibling to help.
    pub(super) fn put_back_pending(&self, work: W, who: Who, cx: &Context<'_>) -> bool {
        let worth_sharing = work.worth_sharing();
        let (gone, waiting, waits) = {
            let mut state = self.state.lock();
            let gone = state.put(work);
            let waits = gone.is_none()
                && (who == Who::Owner || worth_sharing)
                && state.wait(who, cx.waker());
            // The I/O may have progressed before anyone was registered. Then whoever waits polls
            // again, this stream after yielding: a resource whose budget for one poll is used up
            // wakes at once too.
            let waiting = if gone.is_some() || state.notified {
                state.waiting()
            } else if worth_sharing {
                vec![]
            } else {
                // Siblings that wait for what is no longer worth it learn that.
                std::mem::take(&mut state.helpers)
            };
            (gone, waiting, waits)
        };
        drop(gone);
        waiting.into_iter().for_each(Waker::wake);
        waits
    }

    /// The work is finished, or its owner gone: what a stream held goes with it, as the rest of a
    /// file does whose stream is dropped, and siblings stop waiting.
    pub(super) fn close(&self) {
        let (gone, waiting) = {
            let mut state = self.state.lock();
            let gone = match &state.work {
                Work::Lost => Work::Lost,
                _ => std::mem::replace(&mut state.work, Work::Closed),
            };
            (gone, state.waiting())
        };
        drop(gone);
        waiting.into_iter().for_each(Waker::wake);
    }

    /// A stream panicked while it polled the work: the others report that instead of ending
    /// without its rows.
    pub(super) fn lose(&self) {
        let waiting = {
            let mut state = self.state.lock();
            if matches!(state.work, Work::Taken) {
                state.work = Work::Lost;
            }
            state.waiting()
        };
        waiting.into_iter().for_each(Waker::wake);
    }
}

impl<W> DeskState<W> {
    /// Puts `work` back, or returns it to be dropped if the owner is gone.
    fn put(&mut self, work: W) -> Option<W> {
        if matches!(self.work, Work::Closed) {
            return Some(work);
        }
        self.work = Work::Here(work);
        None
    }

    /// Everyone waiting, to be woken without the lock.
    fn waiting(&mut self) -> Vec<Waker> {
        let mut waiting = std::mem::take(&mut self.helpers);
        waiting.extend(self.owner.take());
        waiting
    }

    /// Registers `waker`, unless too many siblings wait already.
    fn wait(&mut self, who: Who, waker: &Waker) -> bool {
        match who {
            Who::Owner => {
                if !self.owner.as_ref().is_some_and(|w| w.will_wake(waker)) {
                    self.owner = Some(waker.clone());
                }
                true
            }
            Who::Helper if self.helpers.iter().any(|w| w.will_wake(waker)) => true,
            Who::Helper if self.helpers.len() >= MAX_WAITING => false,
            Who::Helper => {
                self.helpers.push(waker.clone());
                true
            }
        }
    }
}

/// The waker that the work on the desk is polled with: it wakes whoever waits at the desk.
impl<W: Send + 'static> Wake for Desk<W> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let waiting = {
            let mut state = self.state.lock();
            state.notified = true;
            // While a stream polls the work, that stream sees `notified` as it puts it back.
            if matches!(state.work, Work::Taken) {
                return;
            }
            state.waiting()
        };
        waiting.into_iter().for_each(Waker::wake);
    }
}
