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

//! Which granules of a file a filter matches no row of, so that a scan of the
//! file with the same filter skips them.
//!
//! This is predicate caching ("Predicate Caching: Query-Driven Secondary
//! Indexing for Cloud Data Warehouses", Schmidt et al., SIGMOD 2024), as
//! ClickHouse's query condition cache implements it. An entry is keyed by a
//! file's identity and a hash of the filter, and holds, for each row group of
//! the file, the granules of [`GRANULE_ROWS`] rows in which no row satisfied
//! the filter. It only ever says that rows can be skipped: a granule it does
//! not name may or may not match, so an entry that a scan has filled in part,
//! or not at all, is never wrong. Data files do not change once written, so
//! entries are not invalidated; one whose file is gone is evicted as the
//! least recently used.

use std::fmt::{self, Debug, Formatter};
use std::mem::size_of;
use std::sync::Arc;

use object_store::ObjectMeta;
use object_store::path::Path;
use parking_lot::Mutex;

use crate::cache::lru_queue::LruQueue;

/// The rows of a granule, which a scan skips or reads as a whole: as many as a
/// decoded batch holds by default, and ClickHouse's index granularity.
pub const GRANULE_ROWS: usize = 8192;

/// A file and a filter, as a [`ConditionCache`] knows them.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConditionKey {
    location: Path,
    size: u64,
    e_tag: Option<String>,
    condition: u64,
}

impl ConditionKey {
    /// The key of the file `meta` and the filter hashed as `condition`.
    ///
    /// The file is known by its location, size and entity tag, so that a file
    /// written again in its place is a different one.
    pub fn new(meta: &ObjectMeta, condition: u64) -> Self {
        Self {
            location: meta.location.clone(),
            size: meta.size,
            e_tag: meta.e_tag.clone(),
            condition,
        }
    }
}

/// The granules of one row group that a filter matches no row of.
#[derive(Debug)]
struct RowGroupGranules {
    /// Whether a scan has evaluated the filter on the row group: its granules
    /// that are not named may hold rows the filter keeps only if so.
    recorded: bool,
    /// One bit per granule, set if no row of the granule satisfies the filter.
    unmatched: Vec<u64>,
    /// The number of granules.
    count: usize,
}

/// What a [`ConditionCache`] knows of a filter on one file.
#[derive(Debug)]
pub struct ConditionEntry {
    row_groups: Vec<Mutex<RowGroupGranules>>,
}

impl ConditionEntry {
    fn new(row_group_rows: &[usize]) -> Self {
        let row_groups = row_group_rows
            .iter()
            .map(|&rows| {
                Mutex::new(RowGroupGranules {
                    recorded: false,
                    unmatched: vec![0; granules(rows).div_ceil(64)],
                    count: granules(rows),
                })
            })
            .collect();
        Self { row_groups }
    }

    /// The number of row groups of the file.
    pub fn row_groups(&self) -> usize {
        self.row_groups.len()
    }

    /// Whether a scan has recorded `row_group`.
    pub fn recorded(&self, row_group: usize) -> bool {
        self.row_groups
            .get(row_group)
            .is_some_and(|granules| granules.lock().recorded)
    }

    /// The granules of `row_group` that no row of satisfies the filter, one
    /// bit per granule, if there are any.
    pub fn unmatched(&self, row_group: usize) -> Option<Vec<u64>> {
        let granules = self.row_groups.get(row_group)?.lock();
        granules
            .unmatched
            .iter()
            .any(|&word| word != 0)
            .then(|| granules.unmatched.clone())
    }

    /// Whether a scan recorded that no row of any granule of `row_group`
    /// satisfies the filter.
    pub fn unmatched_all(&self, row_group: usize) -> bool {
        self.row_groups.get(row_group).is_some_and(|granules| {
            let granules = granules.lock();
            let ones: u32 = granules
                .unmatched
                .iter()
                .map(|word| word.count_ones())
                .sum();
            ones as usize == granules.count
        })
    }

    /// Records that no row satisfies the filter in the granules of
    /// `row_group` whose bits `unmatched` sets, after a scan evaluated the
    /// filter on its rows. Granules it does not name keep what earlier scans
    /// recorded.
    pub fn record(&self, row_group: usize, unmatched: &[u64]) {
        let Some(granules) = self.row_groups.get(row_group) else {
            return;
        };
        let mut granules = granules.lock();
        granules.recorded = true;
        for (word, recorded) in granules.unmatched.iter_mut().zip(unmatched) {
            *word |= recorded;
        }
    }

    fn memory_size(&self) -> usize {
        self.row_groups
            .iter()
            .map(|granules| {
                size_of::<Mutex<RowGroupGranules>>()
                    + granules.lock().unmatched.len() * size_of::<u64>()
            })
            .sum()
    }
}

/// The number of granules of `rows` rows.
pub fn granules(rows: usize) -> usize {
    rows.div_ceil(GRANULE_ROWS)
}

struct State {
    entries: LruQueue<ConditionKey, (Arc<ConditionEntry>, usize)>,
    memory_used: usize,
}

/// The granules that filters match no row of, by file and filter, within a
/// memory limit: the least recently used entries are evicted first.
pub struct ConditionCache {
    state: Mutex<State>,
    memory_limit: usize,
}

impl ConditionCache {
    /// A cache of at most `memory_limit` bytes.
    pub fn new(memory_limit: usize) -> Self {
        Self {
            state: Mutex::new(State {
                entries: LruQueue::new(),
                memory_used: 0,
            }),
            memory_limit,
        }
    }

    /// The entry of `key`, if the cache has one.
    pub fn get(&self, key: &ConditionKey) -> Option<Arc<ConditionEntry>> {
        let mut state = self.state.lock();
        state.entries.get(key).map(|(entry, _)| Arc::clone(entry))
    }

    /// The entry of `key`, added for a file of row groups of `row_group_rows`
    /// rows if the cache has none.
    pub fn get_or_insert(
        &self,
        key: &ConditionKey,
        row_group_rows: &[usize],
    ) -> Arc<ConditionEntry> {
        let mut state = self.state.lock();
        if let Some((entry, _)) = state.entries.get(key) {
            return Arc::clone(entry);
        }
        let entry = Arc::new(ConditionEntry::new(row_group_rows));
        let size =
            entry.memory_size() + size_of::<ConditionKey>() + key.location.as_ref().len();
        state.memory_used += size;
        state.entries.put(key.clone(), (Arc::clone(&entry), size));
        while state.memory_used > self.memory_limit {
            match state.entries.pop() {
                Some((_, (_, size))) => state.memory_used -= size,
                None => break,
            }
        }
        entry
    }

    /// The memory the entries take, in bytes.
    pub fn memory_used(&self) -> usize {
        self.state.lock().memory_used
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.state.lock().entries.len()
    }

    /// Whether the cache holds no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The most memory the entries may take, in bytes.
    pub fn memory_limit(&self) -> usize {
        self.memory_limit
    }

    /// Drops every entry.
    pub fn clear(&self) {
        let mut state = self.state.lock();
        state.entries.clear();
        state.memory_used = 0;
    }
}

impl Debug for ConditionCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let state = self.state.lock();
        f.debug_struct("ConditionCache")
            .field("entries", &state.entries.len())
            .field("memory_used", &state.memory_used)
            .field("memory_limit", &self.memory_limit)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(location: &str, size: u64) -> ObjectMeta {
        ObjectMeta {
            location: Path::from(location),
            last_modified: Default::default(),
            size,
            e_tag: None,
            version: None,
        }
    }

    #[test]
    fn entries_only_add_granules_to_skip() {
        let cache = ConditionCache::new(1 << 20);
        let key = ConditionKey::new(&meta("a.parquet", 10), 7);
        assert!(cache.get(&key).is_none());
        // Two row groups: three granules and one.
        let entry = cache.get_or_insert(&key, &[2 * GRANULE_ROWS + 1, 10]);
        assert_eq!(entry.row_groups(), 2);
        assert!(!entry.recorded(0) && entry.unmatched(0).is_none());
        entry.record(0, &[0b101]);
        // A later scan that found matches there does not unset them.
        entry.record(0, &[0b010]);
        assert!(entry.recorded(0));
        assert_eq!(entry.unmatched(0), Some(vec![0b111]));
        assert!(entry.unmatched_all(0) && !entry.unmatched_all(1));
        assert!(!entry.recorded(1));
        assert!(Arc::ptr_eq(&entry, &cache.get(&key).unwrap()));
    }

    #[test]
    fn files_and_filters_have_their_own_entries() {
        let cache = ConditionCache::new(1 << 20);
        let a = ConditionKey::new(&meta("a.parquet", 10), 7);
        cache.get_or_insert(&a, &[10]).record(0, &[1]);
        // Another filter, and the file written again with another size.
        for other in [
            ConditionKey::new(&meta("a.parquet", 10), 8),
            ConditionKey::new(&meta("a.parquet", 11), 7),
        ] {
            assert!(cache.get(&other).is_none());
        }
    }

    #[test]
    fn least_recently_used_entries_are_evicted() {
        let one = ConditionCache::new(usize::MAX)
            .get_or_insert(&ConditionKey::new(&meta("x.parquet", 1), 0), &[10]);
        let size = one.memory_size() + size_of::<ConditionKey>() + "a.parquet".len();
        let cache = ConditionCache::new(2 * size);
        let key = |name: &str| ConditionKey::new(&meta(name, 1), 0);
        cache.get_or_insert(&key("a.parquet"), &[10]);
        cache.get_or_insert(&key("b.parquet"), &[10]);
        // `a` is used again, so `b` is the one to go.
        cache.get(&key("a.parquet"));
        cache.get_or_insert(&key("c.parquet"), &[10]);
        assert!(cache.get(&key("a.parquet")).is_some());
        assert!(cache.get(&key("b.parquet")).is_none());
        assert!(cache.get(&key("c.parquet")).is_some());
        assert_eq!(cache.memory_used(), 2 * size);
    }
}
