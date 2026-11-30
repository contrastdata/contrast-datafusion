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

//! Admission and layout selection for recurring build fingerprints.
use super::{Fingerprint, JoinBuild, Map};
use arrow::array::AsArray;
use arrow::datatypes::{DataType, Decimal128Type, Int32Type, Int64Type};
use datafusion_common::instant::Instant;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Layout {
    pub index: bool,
    pub values: bool,
}

#[derive(Clone, Copy, Debug)]
struct Observation {
    key: Fingerprint,
    bytes: usize,
    seen: Instant,
    visits: u8,
    generation: u64,
}
const MAX_AGE: Duration = Duration::from_secs(300);
const SLOTS: usize = 4096;
mod cohort;
use cohort::Cohort;

/// Bounded performance hints private to one artifact cache. Slots retain no query data.
/// A collision or expired entry simply delays admission.
#[derive(Debug)]
pub struct JoinBuildHistory {
    slots: Box<[Mutex<Option<Observation>>]>,
    cohorts: Box<[Mutex<Cohort>]>,
}

impl Default for JoinBuildHistory {
    fn default() -> Self {
        Self {
            slots: (0..SLOTS).map(|_| Mutex::new(None)).collect(),
            cohorts: (0..usize::BITS)
                .map(|_| Mutex::new(Cohort::default()))
                .collect(),
        }
    }
}

pub(super) struct BuildHistory {
    cache: Arc<JoinBuildHistory>,
    key: Fingerprint,
    parts: usize,
    admit: bool,
    previous: Observation,
    partitions_seen: Vec<AtomicBool>,
    bytes: AtomicUsize,
    completed: AtomicUsize,
}
fn slot(key: Fingerprint) -> usize {
    usize::from(u16::from_le_bytes(key.as_bytes()[..2].try_into().unwrap())) % SLOTS
}
impl BuildHistory {
    pub fn start(cache: Arc<JoinBuildHistory>, key: Fingerprint, parts: usize) -> Self {
        Self::at(cache, key, parts, Instant::now())
    }

    fn at(
        cache: Arc<JoinBuildHistory>,
        key: Fingerprint,
        parts: usize,
        now: Instant,
    ) -> Self {
        let previous = {
            let mut slot = cache.slots[slot(key)].lock();
            let generation = slot.map_or(0, |o| o.generation.wrapping_add(1));
            if slot.is_none_or(|o| {
                o.key != key || now.saturating_duration_since(o.seen) >= MAX_AGE
            }) {
                *slot = Some(Observation {
                    key,
                    bytes: 0,
                    seen: now,
                    visits: 0,
                    generation,
                });
            }
            let o = slot.as_mut().expect("slot initialized");
            o.seen = now.max(o.seen);
            *o
        };
        let admit = previous.bytes > 0
            && cache.cohorts[previous.bytes.ilog2() as usize].lock().admit(
                key,
                previous.visits.saturating_add(1),
                now,
            );
        Self {
            cache,
            key,
            parts,
            admit,
            previous,
            partitions_seen: if parts > 1 {
                (0..parts).map(|_| AtomicBool::new(false)).collect()
            } else {
                vec![]
            },
            bytes: 0.into(),
            completed: 0.into(),
        }
    }

    pub fn first_sighting(&self) -> bool {
        self.previous.visits == 0
    }

    pub fn admitted(&self) -> bool {
        self.admit
    }

    /// Count each partition once and only learn from a complete execution. Overlapping
    /// builds that started with the same evidence count as one recurrence.
    pub fn observe(&self, partition: usize, bytes: usize) {
        if self.parts > 1 && self.partitions_seen[partition].swap(true, Ordering::Relaxed)
        {
            return;
        }
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        if self.completed.fetch_add(1, Ordering::AcqRel) + 1 == self.parts {
            let mut slot = self.cache.slots[slot(self.key)].lock();
            if let Some(o) = slot.as_mut().filter(|o| {
                o.generation == self.previous.generation
                    && o.key == self.key
                    && o.visits == self.previous.visits
            }) {
                o.bytes = self.bytes.load(Ordering::Acquire);
                o.visits = o.visits.saturating_add(1);
            }
        }
    }

    pub fn choose(&self, b: &JoinBuild, bytes: usize, limit: usize) -> Layout {
        let last = self.previous;
        // A recurrence above the per-entry cap is direct evidence of a rebuild
        // packing can prevent. Only learn from complete version-identical builds.
        if !self.admit
            || last.bytes <= limit
            || limit == 0
            || (self.parts == 1 && bytes <= limit)
            || b.batch.num_rows() < 256
        {
            return Layout::default();
        }
        let target = (bytes as f64 * limit as f64 / last.bytes as f64 * 0.98) as usize;
        let rows = b.batch.num_rows();
        let value_saving = estimate_values(b);
        let index_saving = if matches!(b.map.as_ref(),Map::HashMap(m) if m.len()==rows && rows<=1<<30)
        {
            b.map_size.saturating_sub(
                rows.saturating_mul(8)
                    .saturating_add(rows.next_power_of_two().saturating_mul(9) / 8)
                    .saturating_add(256),
            )
        } else {
            0
        };
        let needed = bytes.saturating_sub(target);
        let mut best = (f64::INFINITY, Layout::default());
        for (values, index) in [(true, false), (false, true), (true, true)] {
            let saved =
                usize::from(values) * value_saving + usize::from(index) * index_saving;
            if saved < needed || saved == 0 {
                continue;
            }
            // Conservative two-use forecast on the first recurrence. Prior build
            // duration upper-bounds saved work; charge for conversion plus probes.
            let uses = f64::from(last.visits.clamp(1, 3)) + 1.;
            let work = rows as f64
                * (if values { 5. + 2. * uses } else { 0. }
                    + if index { 18. + 5. * uses } else { 0. });
            if work < best.0 && work < 0.75 * uses * b.elapsed.as_nanos() as f64 {
                best = (work, Layout { index, values });
            }
        }
        best.1
    }
}

fn estimate_values(b: &JoinBuild) -> usize {
    b.batch
        .columns()
        .iter()
        .map(|col| {
            if col.null_count() != 0 {
                return 0;
            }
            match col.data_type() {
                DataType::Int32 => {
                    sampled_savings(col.as_primitive::<Int32Type>().values())
                }
                DataType::Int64 => {
                    sampled_savings(col.as_primitive::<Int64Type>().values())
                }
                DataType::Decimal128(..) => {
                    sampled_savings(col.as_primitive::<Decimal128Type>().values())
                }
                _ => 0,
            }
        })
        .sum()
}

/// Estimate only. The encoder checks the full range before narrowing any values.
fn sampled_savings<T: Copy + Into<i128>>(values: &[T]) -> usize {
    let n = values.len();
    let last = n - 1;
    let mut width = 1;
    for i in 0..16 {
        // Even spacing with no overflow on 32-bit targets.
        let v = values[last / 15 * i + last % 15 * i / 15].into();
        let bytes = if i8::try_from(v).is_ok() {
            1
        } else if i16::try_from(v).is_ok() {
            2
        } else if i32::try_from(v).is_ok() {
            4
        } else {
            return 0;
        };
        width = width.max(bytes);
    }
    n.saturating_mul(size_of::<T>() - width)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_and_concurrent_executions_count_once() {
        let cache = Arc::new(JoinBuildHistory::default());
        let key = Fingerprint::from_bytes([0; 16]);
        let run = || BuildHistory::start(Arc::clone(&cache), key, 2);
        let (first, overlap) = (run(), run());
        first.observe(1, 32);
        first.observe(1, 32);
        assert_eq!(run().previous.visits, 0);
        overlap.observe(0, 64);
        overlap.observe(1, 32);
        first.observe(0, 64);
        let second = run();
        assert_eq!(second.previous.bytes, 96);
        assert_eq!(second.previous.visits, 1);
        assert!(!second.admitted());
        second.observe(0, 64);
        second.observe(1, 32);
        assert!(run().admitted());
    }

    #[test]
    fn expired_and_displaced_builds_cannot_publish_stale_history() {
        let cache = Arc::new(JoinBuildHistory::default());
        let now = Instant::now();
        let key = Fingerprint::from_bytes([0; 16]);
        let mut other = [0; 16];
        other[15] = 1;
        let other = Fingerprint::from_bytes(other);
        let run = |k, t| BuildHistory::at(Arc::clone(&cache), k, 1, t);
        let first = run(key, now);
        let _ = run(other, now);
        let second = run(key, now);
        first.observe(0, 42);
        assert_eq!(run(key, now).previous.visits, 0);
        let later = now + MAX_AGE;
        let third = run(key, later);
        second.observe(0, 100);
        assert_eq!(run(key, later).previous.bytes, 0);
        third.observe(0, 27);
        assert_eq!(run(key, later).previous.bytes, 27);
    }
}
