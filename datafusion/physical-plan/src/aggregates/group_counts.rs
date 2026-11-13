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

//! The number of groups earlier runs of an aggregation reached, so that a run
//! of the same aggregation allocates its hash table at that size at once
//! instead of growing it there, as ClickHouse's `HashTablesStatistics` does
//! for its aggregation (`collect_hash_table_stats_during_aggregation`).
//!
//! A table of millions of groups that grows doubles its slots a score of
//! times, moving every group it holds and faulting in fresh memory each time.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::displayable;

use super::AggregateExec;

/// The most aggregations whose sizes are kept; past it, the sizes kept so far
/// are forgotten. ClickHouse keeps as many (`max_entries_for_hash_table_stats`).
const MAX_ENTRIES: usize = 10_000;

/// The fewest groups a table is allocated for ahead: smaller tables grow in
/// cache, at little cost.
const MIN_GROUPS: usize = 1 << 14;

/// The groups of a partition of each aggregation, by the hash of its plan.
static GROUPS: LazyLock<Mutex<HashMap<u64, usize>>> = LazyLock::new(Default::default);

/// The groups each partition of an [`AggregateExec`] reached, and the hash of
/// its plan that keys them across runs.
#[derive(Debug, Default)]
pub(super) struct GroupCounts {
    key: OnceLock<u64>,
    /// By partition, for the partitions that aggregated all their input.
    groups: Mutex<Vec<Option<usize>>>,
}

impl GroupCounts {
    /// The plan of `agg` and its input, as it displays, keys its sizes: the
    /// same query over the same files plans the same.
    fn key(&self, agg: &AggregateExec) -> u64 {
        *self.key.get_or_init(|| {
            let mut hasher = DefaultHasher::new();
            displayable(agg).indent(true).to_string().hash(&mut hasher);
            hasher.finish()
        })
    }

    /// The groups an earlier run of `agg` reached in a partition, if enough
    /// to allocate them ahead.
    pub(super) fn expected(&self, agg: &AggregateExec) -> Option<usize> {
        let key = self.key(agg);
        let groups = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        groups
            .get(&key)
            .copied()
            .filter(|&groups| groups >= MIN_GROUPS)
    }

    /// Records that `partition` aggregated all its input into `groups`
    /// groups, once [`Self::expected`] keyed them. The partitions of a later
    /// run expect the median of theirs.
    pub(super) fn record(&self, partition: usize, groups: usize) {
        let Some(&key) = self.key.get() else {
            return;
        };
        let median = {
            let mut counts = self.groups.lock().unwrap_or_else(|e| e.into_inner());
            if counts.len() <= partition {
                counts.resize(partition + 1, None);
            }
            counts[partition] = Some(groups);
            let mut recorded: Vec<usize> = counts.iter().flatten().copied().collect();
            let middle = recorded.len() / 2;
            *recorded.select_nth_unstable(middle).1
        };
        let mut groups = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        if groups.len() >= MAX_ENTRIES && !groups.contains_key(&key) {
            groups.clear();
        }
        groups.insert(key, median);
    }
}
