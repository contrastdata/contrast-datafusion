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

//! The distinct views of a byte view array, so that work on its values can be
//! done once per distinct value.
//!
//! Within one array, rows with equal views hold equal values: a short value is
//! the view itself, and a long one is the same bytes of the same buffer. A
//! Parquet column decoded from dictionary pages gives every row of a value the
//! view of its dictionary entry, so the distinct views of such a batch are its
//! dictionary.

use std::sync::atomic::{AtomicU32, Ordering};

use arrow::array::{Array, ArrayRef, AsArray, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::DataType;
use datafusion_common::Result;

/// The most slots of the table that finds equal views.
const MAX_SLOTS: usize = 1 << 11;
/// The first rows, of which more than half distinct give up early: batches
/// decoded from plain pages are found out without looking at most rows.
const PREFIX_ROWS: usize = 256;

/// The rows of a byte view array by their distinct views.
#[derive(Debug)]
pub struct DistinctViews {
    /// For each row, the index in `values` of its value.
    pub keys: Vec<u32>,
    /// One row of each distinct view, taken from the array.
    pub values: ArrayRef,
}

/// The distinct views of `array`, a Utf8View or BinaryView array, if there are
/// at most half as many as rows, and as many as the first `PREFIX_ROWS`;
/// the null rows share one, a null in `values`.
/// Views that a slot of the table shared may appear twice in `values`.
pub fn distinct_views(array: &dyn Array) -> Result<Option<DistinctViews>> {
    let views = match array.data_type() {
        DataType::Utf8View => array.as_string_view().views(),
        DataType::BinaryView => array.as_binary_view().views(),
        _ => return Ok(None),
    };
    if views.len() < 2 {
        return Ok(None);
    }
    let mut table = ViewTable::new(views.len());
    let mut keys = vec![0u32; views.len()];
    match array.nulls().filter(|nulls| nulls.null_count() > 0) {
        None => {
            // Rows of one value often come in runs.
            let mut last_view = views[0];
            let Some(mut last_key) = table.key(0, last_view) else {
                return Ok(None);
            };
            for (row, (key, &view)) in keys.iter_mut().zip(views.iter()).enumerate() {
                if view != last_view {
                    let Some(view_key) = table.key(row, view) else {
                        return Ok(None);
                    };
                    (last_view, last_key) = (view, view_key);
                }
                *key = last_key;
            }
        }
        Some(nulls) => {
            let mut null_key = None;
            for (row, (key, &view)) in keys.iter_mut().zip(views.iter()).enumerate() {
                let row_key = if nulls.is_valid(row) {
                    table.key(row, view)
                } else {
                    null_key.or_else(|| {
                        null_key = table.add(row);
                        null_key
                    })
                };
                let Some(row_key) = row_key else {
                    return Ok(None);
                };
                *key = row_key;
            }
        }
    }
    let values = take(array, &UInt32Array::from(table.rows), None)?;
    Ok(Some(DistinctViews { keys, values }))
}

/// Returns representative views and their row multiplicities without expanding row keys.
/// Representatives can repeat when table slots collide; their counts remain disjoint.
pub fn distinct_view_counts(
    array: &dyn Array,
    counts: &mut Vec<i64>,
) -> Result<Option<ArrayRef>> {
    counts.clear();
    let views = match array.data_type() {
        DataType::Utf8View => array.as_string_view().views(),
        DataType::BinaryView => array.as_binary_view().views(),
        _ => return Ok(None),
    };
    if views.len() < 2 {
        return Ok(None);
    }
    let mut table = ViewTable::new(views.len());
    let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0);
    let mut null_key = None;
    let mut row = 0;
    while row < views.len() {
        let start = row;
        let view = views[row];
        let key = if nulls.is_some_and(|nulls| nulls.is_null(row)) {
            null_key.or_else(|| {
                null_key = table.add(row);
                null_key
            })
        } else {
            table.key(row, view)
        };
        let Some(key) = key else {
            return Ok(None);
        };
        row += 1;
        if nulls.is_none() {
            while row < views.len() && views[row] == view {
                row += 1;
            }
        }
        let count = (row - start) as i64;
        if key as usize == counts.len() {
            counts.push(count);
        } else {
            counts[key as usize] += count;
        }
    }
    Ok(Some(take(array, &UInt32Array::from(table.rows), None)?))
}

/// A direct-mapped table from views to the keys of their values.
struct ViewTable {
    views: Vec<u128>,
    keys: Vec<u32>,
    shift: u32,
    /// One row of each value.
    rows: Vec<u32>,
    max_distinct: usize,
}

impl ViewTable {
    fn new(len: usize) -> Self {
        let slots = len.next_power_of_two().min(MAX_SLOTS);
        Self {
            views: vec![0; slots],
            keys: vec![u32::MAX; slots],
            shift: u64::BITS - slots.trailing_zeros(),
            rows: vec![],
            max_distinct: len / 2,
        }
    }

    /// The key of the value of `row`, whose view is `view`; none once there are
    /// too many values.
    #[inline]
    fn key(&mut self, row: usize, view: u128) -> Option<u32> {
        let folded = (view as u64) ^ ((view >> 64) as u64);
        let slot = (folded.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize
            & (self.keys.len() - 1);
        if self.keys[slot] != u32::MAX && self.views[slot] == view {
            return Some(self.keys[slot]);
        }
        let key = self.add(row)?;
        self.views[slot] = view;
        self.keys[slot] = key;
        Some(key)
    }

    /// The key of a new value, that of `row`.
    fn add(&mut self, row: usize) -> Option<u32> {
        let max_distinct = if row < PREFIX_ROWS {
            self.max_distinct.min(PREFIX_ROWS / 2)
        } else {
            self.max_distinct
        };
        if self.rows.len() == max_distinct {
            return None;
        }
        self.rows.push(row as u32);
        Some(self.rows.len() as u32 - 1)
    }
}

/// The most batches [`DistinctViewsGate`] skips after batches with mostly
/// distinct views.
const MAX_SKIPPED_BATCHES: u32 = 1 << 10;

/// Whether to look for the distinct views of the next batch: after a batch
/// whose views were mostly distinct, the next ones are skipped, twice as many
/// after each further such batch, up to `MAX_SKIPPED_BATCHES`. Shared by
/// threads, it only steers the cost of looking.
#[derive(Debug, Default)]
pub struct DistinctViewsGate {
    skip: AtomicU32,
    backoff: AtomicU32,
}

impl DistinctViewsGate {
    /// Whether to look for the distinct views of this batch.
    pub fn look(&self) -> bool {
        let skip = self.skip.load(Ordering::Relaxed);
        if skip == 0 {
            return true;
        }
        self.skip.store(skip - 1, Ordering::Relaxed);
        false
    }

    /// Records whether the views of a batch that was looked at were mostly
    /// repeated.
    pub fn record(&self, repeated: bool) {
        if repeated {
            self.backoff.store(0, Ordering::Relaxed);
            return;
        }
        let backoff =
            (self.backoff.load(Ordering::Relaxed) * 2).clamp(1, MAX_SKIPPED_BATCHES);
        self.backoff.store(backoff, Ordering::Relaxed);
        self.skip.store(backoff, Ordering::Relaxed);
    }
}

impl Clone for DistinctViewsGate {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{BinaryViewArray, StringViewArray};
    use std::sync::Arc;

    fn values_by_row(distinct: &DistinctViews) -> Vec<Option<&str>> {
        let values = distinct.values.as_string_view();
        distinct
            .keys
            .iter()
            .map(|&key| {
                let key = key as usize;
                values.is_valid(key).then(|| values.value(key))
            })
            .collect()
    }

    #[test]
    fn compact_counts_preserve_nulls_runs_slices_and_slot_collisions() {
        use std::collections::HashMap;

        let candidates =
            StringViewArray::from_iter_values((0..MAX_SLOTS * 2).map(|i| i.to_string()));
        let table = ViewTable::new(2048);
        let mut slots = HashMap::new();
        let (a, b) = candidates
            .views()
            .iter()
            .enumerate()
            .find_map(|(i, &view)| {
                let folded = (view as u64) ^ ((view >> 64) as u64);
                let slot = (folded.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> table.shift)
                    as usize
                    & (table.keys.len() - 1);
                slots.insert(slot, i).map(|previous| (previous, i))
            })
            .unwrap();
        let collisions = StringViewArray::from_iter_values(
            (0..2048).map(|i| candidates.value(if (i / 64) % 2 == 0 { a } else { b })),
        );
        let dictionary = StringViewArray::from(vec![
            Some("a shared value longer than twelve bytes"),
            None,
            Some(""),
            Some("x"),
        ]);
        let keys = UInt32Array::from_iter_values((0..2048).map(|i| (i / 17) % 4));
        let repeated = take(&dictionary, &keys, None).unwrap();
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(collisions),
            Arc::clone(&repeated),
            repeated.slice(13, 1024),
            Arc::new(StringViewArray::from(vec![None::<&str>; 1024])),
            Arc::new(StringViewArray::from(vec!["x"; 1024])),
        ];
        let mut counts = vec![123];
        for array in arrays {
            let values = distinct_view_counts(array.as_ref(), &mut counts)
                .unwrap()
                .unwrap();
            assert_eq!(values.len(), counts.len());
            assert_eq!(counts.iter().sum::<i64>(), array.len() as i64);
            let mut expected = HashMap::new();
            for value in array.as_string_view().iter() {
                *expected.entry(value).or_insert(0i64) += 1;
            }
            let mut actual = HashMap::new();
            for (value, count) in values.as_string_view().iter().zip(&counts) {
                *actual.entry(value).or_insert(0i64) += count;
            }
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn compact_counts_handle_binary_and_reject_high_cardinality() {
        let mut counts = Vec::new();
        let binary = BinaryViewArray::from_iter_values(
            (0..512).map(|i| if i % 2 == 0 { &b"a"[..] } else { &b"b"[..] }),
        );
        let values = distinct_view_counts(&binary, &mut counts).unwrap().unwrap();
        assert_eq!(values.len(), 2);
        assert_eq!(counts, [256, 256]);
        let distinct =
            StringViewArray::from_iter_values((0..1024).map(|i| i.to_string()));
        assert!(
            distinct_view_counts(&distinct, &mut counts)
                .unwrap()
                .is_none()
        );
        let empty = StringViewArray::from(Vec::<&str>::new());
        assert!(distinct_view_counts(&empty, &mut counts).unwrap().is_none());
        assert!(counts.is_empty());
        let single = StringViewArray::from(vec!["x"]);
        assert!(
            distinct_view_counts(&single, &mut counts)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn rows_keep_their_values_through_their_distinct_views() {
        let long = "a value longer than a view holds";
        let rows: Vec<Option<&str>> = (0..1000)
            .map(|row| [Some(long), Some(""), None, Some("short"), None][row % 5])
            .collect();
        // One copy of each value, as a dictionary page decodes it.
        let dictionary = StringViewArray::from(rows[..5].to_vec());
        let keys = UInt32Array::from_iter_values((0..1000).map(|row| row % 5));
        let array = take(&dictionary, &keys, None).unwrap();
        let distinct = distinct_views(array.as_ref()).unwrap().unwrap();
        assert_eq!(distinct.values.len(), 4);
        assert_eq!(distinct.values.null_count(), 1);
        assert_eq!(values_by_row(&distinct), rows);
        // Equal long values written apart are distinct views.
        let apart: ArrayRef =
            Arc::new(StringViewArray::from_iter_values(rows.iter().map(|_| long)));
        assert!(distinct_views(apart.as_ref()).unwrap().is_none());
    }

    #[test]
    fn mostly_distinct_or_other_arrays_have_none() {
        let distinct: ArrayRef = Arc::new(StringViewArray::from_iter_values(
            (0..1000).map(|row| format!("value {}", row % 600)),
        ));
        assert!(distinct_views(distinct.as_ref()).unwrap().is_none());
        // Distinct first rows give up, whatever the rows after them.
        let distinct_first: ArrayRef =
            Arc::new(StringViewArray::from_iter_values((0..10_000).map(|row| {
                if row < 200 {
                    format!("{row}")
                } else {
                    String::new()
                }
            })));
        assert!(distinct_views(distinct_first.as_ref()).unwrap().is_none());
        let one: ArrayRef = Arc::new(StringViewArray::from(vec![""]));
        assert!(distinct_views(one.as_ref()).unwrap().is_none());
        let binary: ArrayRef =
            Arc::new(BinaryViewArray::from_iter_values([b"ab", b"ab", b"ab"]));
        assert_eq!(
            distinct_views(binary.as_ref())
                .unwrap()
                .unwrap()
                .values
                .len(),
            1
        );
        let other: ArrayRef = Arc::new(UInt32Array::from(vec![1, 1, 1]));
        assert!(distinct_views(other.as_ref()).unwrap().is_none());
    }

    #[test]
    fn the_gate_skips_more_batches_after_each_mostly_distinct_one() {
        let gate = DistinctViewsGate::default();
        assert!(gate.look());
        gate.record(false);
        assert!(!gate.look());
        assert!(gate.look());
        gate.record(false);
        assert!(!gate.look());
        assert!(!gate.look());
        assert!(gate.look());
        gate.record(true);
        assert!(gate.look());
    }
}
