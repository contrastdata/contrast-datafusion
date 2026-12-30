// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Which granules of a file a filter matches no row of, so that a scan of the
//! file with the same filter skips them.
//!
//! This is predicate caching ("Predicate Caching: Query-Driven Secondary
//! Indexing for Cloud Data Warehouses", Schmidt et al., SIGMOD 2024), as
//! ClickHouse's query condition cache implements it. An entry is keyed by a
//! file's identity and a hash of the filter, and holds, for each row group of
//! the file, the parts of [`PART_ROWS`] rows in which no row satisfied the
//! filter. A scan skips them where that leaves it much less to read than whole
//! granules of [`GRANULE_ROWS`] rows without a match would, and otherwise only
//! those: see [`ConditionEntry::skippable`]. An entry only ever says that rows
//! can be skipped: a part it does not name may or may not match, so an entry
//! that a scan has filled in part, or not at all, is never wrong. Data files do
//! not change once written, so entries are not invalidated; one whose file is
//! gone is evicted, as it is not used.

use std::fmt::{self, Debug, Formatter};
use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use object_store::ObjectMeta;
use object_store::path::Path;
use parking_lot::{Mutex, RwLock};

use crate::cache::lru_queue::LruQueue;

/// The rows of a granule, as many as a decoded batch holds by default, and
/// ClickHouse's index granularity: a scan that skips whole granules passes the
/// batches it reads on as they are.
pub const GRANULE_ROWS: usize = 8192;

/// The rows of a part of a granule, for each of which a [`ConditionCache`]
/// knows whether a filter matched any.
pub const PART_ROWS: usize = 256;

/// The parts of a granule. They fill half a word of the bits of a row group.
const GRANULE_PARTS: usize = GRANULE_ROWS / PART_ROWS;
const _: () = assert!(GRANULE_PARTS == 32);

/// A scan skips parts of granules if it then reads at most one row in this
/// many of those that skipping whole granules leaves. What is left of a batch
/// has to be put together with that of others, which costs more than reading
/// a few rows less saves.
const LEAST_GAIN: usize = 8;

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

/// The parts of one row group that a filter matches no row of.
#[derive(Debug)]
struct RowGroupParts {
    /// Whether a scan has evaluated the filter on the row group: its parts
    /// that are not named may hold rows the filter keeps only if so.
    recorded: bool,
    /// The number of parts.
    parts: usize,
    /// One bit per part, set if no row of the part satisfies the filter.
    unmatched: Vec<u64>,
}

/// What a [`ConditionCache`] knows of a filter on one file.
#[derive(Debug)]
pub struct ConditionEntry {
    row_groups: Vec<Mutex<RowGroupParts>>,
}

impl ConditionEntry {
    fn new(row_group_rows: &[usize]) -> Self {
        let row_groups = row_group_rows
            .iter()
            .map(|&rows| {
                let parts = parts(rows);
                Mutex::new(RowGroupParts {
                    recorded: false,
                    parts,
                    unmatched: vec![0; parts.div_ceil(64)],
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
            .is_some_and(|parts| parts.lock().recorded)
    }

    /// The parts of `row_group` that no row of satisfies the filter, one bit
    /// per part, if there are any.
    pub fn unmatched(&self, row_group: usize) -> Option<Vec<u64>> {
        let parts = self.row_groups.get(row_group)?.lock();
        any(&parts.unmatched).then(|| parts.unmatched.clone())
    }

    /// The parts of `row_group` that a scan should skip, one bit per part, if
    /// there are any: those that no row of satisfies the filter, if they leave
    /// the scan at most one in `LEAST_GAIN` of the rows that it would read by
    /// skipping whole granules only; otherwise the parts of those granules.
    pub fn skippable(&self, row_group: usize) -> Option<Vec<u64>> {
        let parts = self.row_groups.get(row_group)?.lock();
        let whole = whole_granules(&parts.unmatched, parts.parts);
        let left = |skipped: &[u64]| {
            let skipped: usize = skipped.iter().map(|w| w.count_ones() as usize).sum();
            parts.parts - skipped
        };
        let skipped = if left(&parts.unmatched) * LEAST_GAIN <= left(&whole) {
            parts.unmatched.clone()
        } else {
            whole
        };
        any(&skipped).then_some(skipped)
    }

    /// The number of rows of `row_group` that a scan skips: those of the parts that
    /// [`Self::skippable`] names, of which a last one with fewer rows counts as whole.
    pub fn skippable_rows(&self, row_group: usize) -> usize {
        let parts = self.skippable(row_group).unwrap_or_default();
        let parts: usize = parts.iter().map(|word| word.count_ones() as usize).sum();
        parts * PART_ROWS
    }

    /// Records that no row satisfies the filter in the parts of `row_group`
    /// whose bits `unmatched` sets, after a scan evaluated the filter on its
    /// rows. Parts it does not name keep what earlier scans recorded.
    pub fn record(&self, row_group: usize, unmatched: &[u64]) {
        let Some(parts) = self.row_groups.get(row_group) else {
            return;
        };
        let mut parts = parts.lock();
        parts.recorded = true;
        for (word, recorded) in parts.unmatched.iter_mut().zip(unmatched) {
            *word |= recorded;
        }
    }

    fn memory_size(&self) -> usize {
        self.row_groups
            .iter()
            .map(|parts| {
                size_of::<Mutex<RowGroupParts>>()
                    + parts.lock().unmatched.len() * size_of::<u64>()
            })
            .sum()
    }
}

/// The number of parts of `rows` rows.
pub fn parts(rows: usize) -> usize {
    rows.div_ceil(PART_ROWS)
}

fn any(bits: &[u64]) -> bool {
    bits.iter().any(|&word| word != 0)
}

/// The bits of `unmatched`, of a row group of `parts` parts, of the granules
/// that have all of theirs set. The last granule may have fewer parts.
fn whole_granules(unmatched: &[u64], parts: usize) -> Vec<u64> {
    let granule = (1u64 << GRANULE_PARTS) - 1;
    let words = unmatched.iter().enumerate();
    words
        .map(|(i, &word)| {
            let used = parts - i * 64;
            // No part has these bits.
            let unused = if used < 64 { !0 << used } else { 0 };
            let set = word | unused;
            [granule, granule << GRANULE_PARTS]
                .into_iter()
                .filter(|granule| set & granule == *granule)
                .fold(0, |whole, granule| whole | granule)
                & !unused
        })
        .collect()
}

/// An entry of a [`ConditionCache`].
struct Cached {
    entry: Arc<ConditionEntry>,
    /// The memory that it takes, in bytes.
    size: usize,
    /// Whether it was used since it was last put at the front of the queue.
    used: AtomicBool,
}

struct State {
    /// In the order they were added in, but for those that were found used
    /// when it was their turn to be evicted.
    entries: LruQueue<ConditionKey, Cached>,
    memory_used: usize,
}

impl State {
    /// The entry of `key`, marked as used.
    fn get(&self, key: &ConditionKey) -> Option<Arc<ConditionEntry>> {
        let cached = self.entries.peek(key)?;
        // Threads that find the entry at once then share its memory unchanged.
        if !cached.used.load(Ordering::Relaxed) {
            cached.used.store(true, Ordering::Relaxed);
        }
        Some(Arc::clone(&cached.entry))
    }

    /// Evicts the oldest entry that was not used since its last turn.
    fn evict(&mut self) -> Option<()> {
        loop {
            let (key, mut cached) = self.entries.pop()?;
            if !std::mem::take(cached.used.get_mut()) {
                self.memory_used -= cached.size;
                return Some(());
            }
            self.entries.put(key, cached);
        }
    }
}

/// The granules that filters match no row of, by file and filter, within a
/// memory limit. Entries are evicted in the order they were added in, except
/// that one used since its last turn gets another.
///
/// The partitions of a scan all look up their files as it starts, so that a
/// lookup shares the lock: it does not order the entries by their use.
pub struct ConditionCache {
    state: RwLock<State>,
    memory_limit: usize,
}

impl ConditionCache {
    /// A cache of at most `memory_limit` bytes.
    pub fn new(memory_limit: usize) -> Self {
        Self {
            state: RwLock::new(State {
                entries: LruQueue::new(),
                memory_used: 0,
            }),
            memory_limit,
        }
    }

    /// The entry of `key`, if the cache has one.
    pub fn get(&self, key: &ConditionKey) -> Option<Arc<ConditionEntry>> {
        self.state.read().get(key)
    }

    /// The entry of `key`, added for a file of row groups of `row_group_rows`
    /// rows if the cache has none.
    pub fn get_or_insert(
        &self,
        key: &ConditionKey,
        row_group_rows: &[usize],
    ) -> Arc<ConditionEntry> {
        let mut state = self.state.write();
        if let Some(entry) = state.get(key) {
            return entry;
        }
        let entry = Arc::new(ConditionEntry::new(row_group_rows));
        let size =
            entry.memory_size() + size_of::<ConditionKey>() + key.location.as_ref().len();
        // Room is made first, so that it is not made of the new entry.
        while state.memory_used + size > self.memory_limit {
            if state.evict().is_none() {
                return entry;
            }
        }
        state.memory_used += size;
        let cached = Cached {
            entry: Arc::clone(&entry),
            size,
            used: AtomicBool::new(false),
        };
        state.entries.put(key.clone(), cached);
        entry
    }

    /// The memory the entries take, in bytes.
    pub fn memory_used(&self) -> usize {
        self.state.read().memory_used
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.state.read().entries.len()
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
        let mut state = self.state.write();
        state.entries.clear();
        state.memory_used = 0;
    }
}

impl Debug for ConditionCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let state = self.state.read();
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
    fn entries_only_add_parts_to_skip() {
        let cache = ConditionCache::new(1 << 20);
        let key = ConditionKey::new(&meta("a.parquet", 10), 7);
        assert!(cache.get(&key).is_none());
        // Two row groups: three parts and one.
        let entry = cache.get_or_insert(&key, &[2 * PART_ROWS + 1, 10]);
        assert_eq!(entry.row_groups(), 2);
        assert!(!entry.recorded(0) && entry.unmatched(0).is_none());
        entry.record(0, &[0b101]);
        // A later scan that found matches there does not unset them.
        entry.record(0, &[0b010]);
        assert!(entry.recorded(0));
        assert_eq!(entry.unmatched(0), Some(vec![0b111]));
        assert!(!entry.recorded(1));
        assert!(Arc::ptr_eq(&entry, &cache.get(&key).unwrap()));
    }

    #[test]
    fn parts_of_granules_are_skipped_where_that_leaves_much_less() {
        let cache = ConditionCache::new(1 << 20);
        // Three granules and one of ten parts.
        let rows = 3 * GRANULE_ROWS + 10 * PART_ROWS - 1;
        let skippable = |hash: u64, unmatched: [u64; 2]| {
            let key = ConditionKey::new(&meta("a.parquet", 10), hash);
            let entry = cache.get_or_insert(&key, &[rows]);
            assert_eq!(entry.skippable(0), None);
            entry.record(0, &unmatched);
            entry.skippable(0)
        };
        let granule = u64::from(u32::MAX);
        let last = 0x3ff << 32;
        // Matches in one part of the first granule and in one of the last.
        let few = [!1, granule | (last & !(1 << 40))];
        assert_eq!(skippable(0, few), Some(few.to_vec()));
        // In a fourth of the parts of the first granule: it is read whole.
        let more = [!0xff, granule | last];
        let whole = vec![!granule, granule | last];
        assert_eq!(skippable(1, more), Some(whole));
        // In every granule, and in most parts.
        assert_eq!(skippable(2, [0xffff_0000_0000_ffff, 1 | (1 << 40)]), None);
        // In none.
        let none = [!0, granule | last];
        assert_eq!(skippable(3, none), Some(none.to_vec()));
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
    fn entries_not_used_since_their_last_turn_are_evicted() {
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
        // Both are used, so the older one goes once each had its turn.
        cache.get_or_insert(&key("d.parquet"), &[10]);
        assert_eq!((cache.len(), cache.memory_used()), (2, 2 * size));
        assert!(cache.get(&key("d.parquet")).is_some());
        // One that does not fit at all evicts the others and is not kept.
        let cache = ConditionCache::new(size - 1);
        cache.get_or_insert(&key("a.parquet"), &[10]);
        assert!(cache.is_empty());
        assert_eq!(cache.memory_used(), 0);
    }
}
