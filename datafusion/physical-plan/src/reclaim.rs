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

//! Lets the memory pool take back what an operator holds while the operator waits for input.
//!
//! An operator parks its state in a [`Parking`] when its input is pending, and takes it back when
//! polled again. While it is parked, the pool may take it: a reclaim hands the state to a task
//! that the operator's own work started, which spills what the pool asked for and hands the state
//! back. The state has one owner at a time, the operator takes no lock per batch, and what
//! spilling allocates and frees counts toward the operator's query, as the task inherits what
//! spawned it.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};

use datafusion_common::{Result, internal_err};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::MemoryReclaimer;
use tokio::sync::{mpsc, oneshot};

/// Where an operator's state is.
enum Slot<S> {
    /// The operator has it.
    Running,
    /// The operator waits for input: the pool may take it.
    Parked(Box<S>),
    /// The pool took it, and it is spilling.
    Reclaiming(oneshot::Receiver<Result<S>>),
}

/// A state to spill, the bytes to free, and where it goes back.
type Job<S> = (S, usize, oneshot::Sender<Result<S>>);

/// The state of an operator that the pool may take while the operator waits for input.
pub(crate) struct Parking<S> {
    slot: Mutex<Slot<S>>,
    jobs: mpsc::UnboundedSender<Job<S>>,
    /// What the state holds in the pool.
    held: fn(&S) -> usize,
    _worker: SpawnedTask<()>,
}

impl<S: Send + 'static> Parking<S> {
    /// A parking whose state holds `held` bytes in the pool and frees at least the bytes asked
    /// for with `give_back`, on a task of the current runtime, if there is one.
    pub(crate) fn start(
        held: fn(&S) -> usize,
        give_back: fn(S, usize) -> Result<S>,
    ) -> Option<Arc<Self>> {
        tokio::runtime::Handle::try_current().ok()?;
        let (jobs, mut queue) = mpsc::unbounded_channel::<Job<S>>();
        let worker = SpawnedTask::spawn(async move {
            while let Some((state, bytes, done)) = queue.recv().await {
                let _ = done.send(give_back(state, bytes));
            }
        });
        Some(Arc::new(Self {
            slot: Mutex::new(Slot::Running),
            jobs,
            held,
            _worker: worker,
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Slot<S>> {
        self.slot.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Parks `state` while the operator waits for input.
    pub(crate) fn park(&self, state: S) {
        *self.lock() = Slot::Parked(Box::new(state));
    }

    /// The state back, once the pool is done with it, if it took it.
    pub(crate) fn resume(&self, cx: &mut Context<'_>) -> Poll<Result<S>> {
        let mut slot = self.lock();
        match std::mem::replace(&mut *slot, Slot::Running) {
            Slot::Parked(state) => Poll::Ready(Ok(*state)),
            Slot::Reclaiming(mut spilling) => match Pin::new(&mut spilling).poll(cx) {
                Poll::Ready(Ok(state)) => Poll::Ready(state),
                Poll::Ready(Err(_)) => Poll::Ready(internal_err!(
                    "the task that spilled an operator's parked state stopped"
                )),
                Poll::Pending => {
                    *slot = Slot::Reclaiming(spilling);
                    Poll::Pending
                }
            },
            Slot::Running => Poll::Ready(internal_err!(
                "an operator resumed a state it had not parked"
            )),
        }
    }

    /// Drops what the slot holds: an operator that is dropped calls it, as a parked state keeps
    /// its own reservation, and through it this parking, alive.
    pub(crate) fn clear(&self) {
        *self.lock() = Slot::Running;
    }
}

impl<S> fmt::Debug for Parking<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parking").finish_non_exhaustive()
    }
}

impl<S: Send + 'static> MemoryReclaimer for Parking<S> {
    fn can_reclaim_ahead(&self) -> bool {
        // Splitting a parked table or build side can allocate retained partitions.
        false
    }

    fn reclaimable(&self) -> usize {
        match self.slot.try_lock().as_deref() {
            Ok(Slot::Parked(state)) => (self.held)(state),
            _ => 0,
        }
    }

    fn reclaim(&self, bytes: usize) -> usize {
        // An operator at work keeps its state.
        let Ok(mut slot) = self.slot.try_lock() else {
            return 0;
        };
        // A state already spilling stays so: only a parked one goes.
        let state = match std::mem::replace(&mut *slot, Slot::Running) {
            Slot::Parked(state) => state,
            other => {
                *slot = other;
                return 0;
            }
        };
        let requested = bytes.min((self.held)(&state));
        if requested == 0 {
            *slot = Slot::Parked(state);
            return 0;
        }
        let (done, spilling) = oneshot::channel();
        match self.jobs.send((*state, requested, done)) {
            Ok(()) => {
                *slot = Slot::Reclaiming(spilling);
                requested
            }
            Err(mpsc::error::SendError((state, _, _))) => {
                *slot = Slot::Parked(Box::new(state));
                0
            }
        }
    }
}

/// Clears a [`Parking`] when dropped, for an operator whose state lives in a future.
pub(crate) struct ClearOnDrop<S>(pub(crate) Arc<Parking<S>>);

impl<S> Drop for ClearOnDrop<S> {
    fn drop(&mut self) {
        *self.0.slot.lock().unwrap_or_else(|e| e.into_inner()) = Slot::Running;
    }
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;
    use std::sync::Arc;

    use datafusion_common::Result;
    use datafusion_execution::memory_pool::MemoryReclaimer;

    use super::Parking;

    /// A state of `bytes` that gives them back.
    fn parking() -> Arc<Parking<usize>> {
        Parking::start(
            |bytes| *bytes,
            |bytes, asked| Ok(bytes.saturating_sub(asked)),
        )
        .expect("a runtime")
    }

    #[tokio::test]
    async fn a_reclaim_while_spilling_leaves_the_state_to_come_back() -> Result<()> {
        let parking = parking();
        parking.park(100);
        assert_eq!(parking.reclaimable(), 100);
        assert_eq!(parking.reclaim(0), 0);
        assert_eq!(parking.reclaim(40), 40);
        // Spilling: nothing more to take, and the state still comes back.
        assert_eq!(parking.reclaimable(), 0);
        assert_eq!(parking.reclaim(40), 0);
        assert_eq!(poll_fn(|cx| parking.resume(cx)).await?, 60);
        Ok(())
    }

    #[tokio::test]
    async fn a_state_the_pool_did_not_take_comes_back_as_parked() -> Result<()> {
        let parking = parking();
        parking.park(100);
        assert_eq!(poll_fn(|cx| parking.resume(cx)).await?, 100);
        // Running: the pool takes nothing.
        assert_eq!(parking.reclaim(40), 0);
        assert!(poll_fn(|cx| parking.resume(cx)).await.is_err());
        Ok(())
    }

    /// Reclaims from other threads while the state is parked and taken back: each resume gets
    /// the state, less what reclaims took.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_reclaims_never_lose_the_state() -> Result<()> {
        let parking = parking();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reclaimers = (0..3)
            .map(|_| {
                let parking = Arc::clone(&parking);
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        parking.reclaim(1);
                    }
                })
            })
            .collect::<Vec<_>>();
        let mut state = 1_000_000;
        for _ in 0..10_000 {
            parking.park(state);
            tokio::task::yield_now().await;
            let back = poll_fn(|cx| parking.resume(cx)).await?;
            assert!(back <= state);
            state = back + 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for reclaimer in reclaimers {
            reclaimer.join().unwrap();
        }
        Ok(())
    }
}
