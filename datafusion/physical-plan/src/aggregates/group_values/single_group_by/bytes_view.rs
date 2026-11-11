// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::aggregates::group_values::GroupValues;
use arrow::array::{Array, ArrayRef, AsArray, UInt32Array};
use arrow::buffer::ScalarBuffer;
use arrow::compute::take;
use arrow::datatypes::DataType;
use datafusion_common::Result;
use datafusion_expr::{EmitTo, GroupSelection};
use datafusion_physical_expr::binary_map::OutputType;
use datafusion_physical_expr_common::binary_view_map::{
    ArrowBytesViewMap, INITIAL_MAP_CAPACITY,
};
use std::mem::size_of;

/// The longest value a view holds inline, in its last 12 bytes.
const MAX_INLINE_LEN: u32 = 12;
/// The slots of the cache of short values' groups: few enough to stay in the
/// first-level cache.
const SHORT_SLOTS: usize = 1 << 10;
/// Batches whose rows miss the cache of short values more often than they hit
/// it turn it off for this many batches, doubled after each further such batch
/// up to [`MAX_SHORT_COOLDOWN_BATCHES`].
const SHORT_COOLDOWN_BATCHES: usize = 16;
const MAX_SHORT_COOLDOWN_BATCHES: usize = 1 << 10;

/// A [`GroupValues`] storing single column of Utf8View/BinaryView values
///
/// This specialization is significantly faster than using the more general
/// purpose `Row`s format
pub struct GroupValuesBytesView {
    /// Map string/binary values to group index
    map: ArrowBytesViewMap<usize>,
    /// The total number of groups so far (used to assign group_index)
    num_groups: usize,
    /// The groups of short values, by their whole view: a view of at most 12
    /// bytes holds the value itself, so equal views are equal values. A
    /// direct-mapped cache in front of `map`, which holds every group;
    /// allocated when first used.
    short: Vec<Option<(u128, usize)>>,
    /// Batches left before the cache of short values is tried again.
    short_cooldown: usize,
    /// The batches the cache is turned off for after a batch that missed it.
    short_backoff: usize,
}

impl GroupValuesBytesView {
    pub fn new(output_type: OutputType) -> Self {
        Self {
            // One map holds every group value for the whole query, so it is
            // worth pre-allocating the hash table.
            map: ArrowBytesViewMap::with_capacity(output_type, INITIAL_MAP_CAPACITY),
            num_groups: 0,
            short: Vec::new(),
            short_cooldown: 0,
            short_backoff: SHORT_COOLDOWN_BATCHES,
        }
    }

    /// The slot of the short value whose view is `view`.
    fn short_slot(view: u128) -> usize {
        let folded = (view as u64) ^ ((view >> 64) as u64);
        (folded.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize
    }

    /// The groups of the rows of `arr` in `groups`, through the cache of short
    /// values; false, with `groups` unspecified, if most rows missed it.
    fn intern_short(&mut self, arr: &ArrayRef, groups: &mut Vec<usize>) -> Result<bool> {
        let views = match arr.data_type() {
            DataType::Utf8View => arr.as_string_view().views(),
            DataType::BinaryView => arr.as_binary_view().views(),
            _ => return Ok(false),
        };
        if self.short.is_empty() {
            self.short = vec![None; SHORT_SLOTS];
        }
        let mut missed = vec![];
        let max_missed = views.len() / 2;
        groups.clear();
        for (row, &view) in views.iter().enumerate() {
            let hit = ((view as u32) <= MAX_INLINE_LEN)
                .then(|| self.short[Self::short_slot(view)])
                .flatten()
                .filter(|(cached, _)| *cached == view);
            match hit {
                Some((_, group)) => groups.push(group),
                None if missed.len() == max_missed => return Ok(false),
                None => {
                    groups.push(usize::MAX);
                    missed.push(row as u32);
                }
            }
        }
        if !missed.is_empty() {
            self.intern_missed(arr, views, &missed, groups)?;
        }
        Ok(true)
    }

    /// Interns the rows `missed` of `arr` in the map, and caches the groups of
    /// the short ones.
    fn intern_missed(
        &mut self,
        arr: &ArrayRef,
        views: &ScalarBuffer<u128>,
        missed: &[u32],
        groups: &mut [usize],
    ) -> Result<()> {
        let indices = UInt32Array::from(missed.to_vec());
        let rows = take(arr.as_ref(), &indices, None)?;
        let mut row = 0;
        let num_groups = &mut self.num_groups;
        let short = &mut self.short;
        self.map.insert_if_new(
            &rows,
            |_value| {
                let group = *num_groups;
                *num_groups += 1;
                group
            },
            |group| {
                let index = missed[row] as usize;
                groups[index] = group;
                let view = views[index];
                if (view as u32) <= MAX_INLINE_LEN {
                    short[Self::short_slot(view)] = Some((view, group));
                }
                row += 1;
            },
        );
        Ok(())
    }

    fn clear_short(&mut self) {
        self.short.fill(None);
    }
}

impl GroupValues for GroupValuesBytesView {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);

        // look up / add entries in the table
        let arr = &cols[0];

        if arr.null_count() == 0 && self.short_cooldown == 0 {
            if self.intern_short(arr, groups)? {
                self.short_backoff = SHORT_COOLDOWN_BATCHES;
                return Ok(());
            }
            self.short_cooldown = self.short_backoff;
            self.short_backoff = (self.short_backoff * 2).min(MAX_SHORT_COOLDOWN_BATCHES);
        }
        self.short_cooldown = self.short_cooldown.saturating_sub(1);
        groups.clear();
        self.map.insert_if_new(
            arr,
            // called for each new group
            |_value| {
                // assign new group index on each insert
                let group_idx = self.num_groups;
                self.num_groups += 1;
                group_idx
            },
            // called for each group
            |group_idx| {
                groups.push(group_idx);
            },
        );

        // ensure we assigned a group to for each row
        assert_eq!(groups.len(), arr.len());
        Ok(())
    }

    fn size(&self) -> usize {
        self.map.size()
            + size_of::<Self>()
            + self.short.capacity() * size_of::<Option<(u128, usize)>>()
    }

    fn is_empty(&self) -> bool {
        self.num_groups == 0
    }

    fn len(&self) -> usize {
        self.num_groups
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        // The groups that remain take new indexes.
        self.clear_short();
        // Reset the map to default, and convert it into a single array
        let map_contents = self.map.take().into_state();

        let group_values = match emit_to {
            EmitTo::All => {
                self.num_groups -= map_contents.len();
                map_contents
            }
            EmitTo::First(n) if n == self.len() => {
                self.num_groups -= map_contents.len();
                map_contents
            }
            EmitTo::First(n) => {
                // if we only wanted to take the first n, insert the rest back
                // into the map we could potentially avoid this reallocation, at
                // the expense of much more complex code.
                // see https://github.com/apache/datafusion/issues/9195
                let emit_group_values = map_contents.slice(0, n);
                let remaining_group_values =
                    map_contents.slice(n, map_contents.len() - n);

                self.num_groups = 0;
                let mut group_indexes = Vec::with_capacity(remaining_group_values.len());
                self.intern(&[remaining_group_values], &mut group_indexes)?;

                // Verify that the group indexes were assigned in the correct order
                assert_eq!(0, group_indexes[0]);

                emit_group_values
            }
        };

        Ok(vec![group_values])
    }

    fn values_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        selection.validate_num_groups(self.len())?;
        Ok(vec![self.map.keys(selection.iter())?])
    }

    fn supports_values_preserving(&self) -> bool {
        true
    }

    fn clear_shrink(&mut self, _num_rows: usize) {
        // Callers use this to hand memory back before spilling or sorting, so
        // release the map's allocations rather than restoring the warm up
        // capacity that `take` keeps for the emit path.
        self.map.clear_and_release();
        self.num_groups = 0;
        self.short = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow::array::StringViewArray;

    /// `clear_shrink` is how the aggregate stream hands memory back before it
    /// spills and before the spilled batch is sorted, so the memory it releases
    /// has to actually show up in the size it reports afterwards.
    #[test]
    fn clear_shrink_releases_the_reported_memory() {
        let mut group_values = GroupValuesBytesView::new(OutputType::Utf8View);
        let empty = size_of::<GroupValuesBytesView>();

        // The hash table is pre-allocated at construction, so the map is
        // already well above its own struct size before a single row is
        // interned.
        let warm_size = group_values.size();
        assert!(
            warm_size > empty + INITIAL_MAP_CAPACITY,
            "expected the pre-allocated map to report more than {} bytes, got {warm_size}",
            empty + INITIAL_MAP_CAPACITY
        );

        let values: ArrayRef = Arc::new(StringViewArray::from_iter_values(
            (0..1_000).map(|i| format!("group value number {i}")),
        ));
        let mut groups = vec![];
        group_values
            .intern(&[Arc::clone(&values)], &mut groups)
            .unwrap();
        let populated_size = group_values.size();
        assert!(populated_size > warm_size);

        group_values.clear_shrink(0);

        // Everything the map held is gone: what remains is the struct itself.
        let released_size = group_values.size();
        assert!(
            released_size < empty + 128,
            "expected clear_shrink to release the map, got {released_size} with a struct size of {empty}"
        );
        assert!(
            released_size * 10 < populated_size,
            "expected {released_size} to be far below {populated_size}"
        );

        // The map still works, and warms back up on the next emit.
        group_values.intern(&[values], &mut groups).unwrap();
        assert!(group_values.size() > released_size);
        group_values.emit(EmitTo::All).unwrap();
        assert!(group_values.size() > empty + INITIAL_MAP_CAPACITY);
    }

    #[test]
    fn clear_shrink_should_reset_len() {
        let mut group_values = GroupValuesBytesView::new(OutputType::Utf8View);
        let values: ArrayRef = Arc::new(StringViewArray::from_iter_values(
            (0..10).map(|i| format!("group value number {i}")),
        ));
        let mut groups = vec![];
        group_values
            .intern(&[Arc::clone(&values)], &mut groups)
            .unwrap();
        assert_eq!(group_values.len(), 10);

        group_values.clear_shrink(0);
        assert_eq!(group_values.len(), 0);

        // The first new distinct value after clearing should get group index 0
        let values: ArrayRef = Arc::new(StringViewArray::from_iter_values([
            "new value",
            "another value",
        ]));
        group_values.intern(&[values], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1]);
        assert_eq!(group_values.len(), 2);
    }

    /// Interns `batches` and checks each row's group against the order in which its value
    /// first appeared, and the emitted values against the groups.
    fn assert_groups_by_first_appearance(batches: &[Vec<Option<&str>>]) {
        let mut values = GroupValuesBytesView::new(OutputType::Utf8View);
        let mut expected: HashMap<Option<String>, usize> = HashMap::new();
        let mut groups = vec![];
        for batch in batches {
            let array: ArrayRef = Arc::new(StringViewArray::from(batch.clone()));
            values.intern(&[array], &mut groups).unwrap();
            for (value, group) in batch.iter().zip(&groups) {
                let next = expected.len();
                let value = value.map(str::to_string);
                assert_eq!(
                    *expected.entry(value.clone()).or_insert(next),
                    *group,
                    "{value:?}"
                );
            }
        }
        let emitted = values.emit(EmitTo::All).unwrap();
        let emitted = emitted[0].as_string_view();
        for (value, group) in expected {
            let emitted =
                (!emitted.is_null(group)).then(|| emitted.value(group).to_string());
            assert_eq!(emitted, value);
        }
    }

    #[test]
    fn short_values_take_the_groups_their_first_rows_took() {
        let short: Vec<_> = (0..2_000)
            .map(|row| Some(["a", "bb", "", "ccc"][row % 4]))
            .collect();
        let long = vec![Some("a value longer than twelve bytes"); 10];
        let mixed: Vec<_> = (0..100)
            .map(|row| {
                Some(if row % 10 == 0 {
                    "another value longer than twelve"
                } else {
                    "bb"
                })
            })
            .collect();
        let distinct: Vec<String> = (0..1_000).map(|row| format!("v{row}")).collect();
        let distinct: Vec<_> =
            distinct.iter().map(|value| Some(value.as_str())).collect();
        let nulls = vec![Some("a"), None, Some("bb"), None];
        assert_groups_by_first_appearance(&[short, long, mixed, distinct, nulls]);
    }

    #[test]
    fn groups_left_after_an_emit_are_not_found_by_their_old_index() {
        let mut values = GroupValuesBytesView::new(OutputType::Utf8View);
        let mut groups = vec![];
        let batch: ArrayRef = Arc::new(StringViewArray::from(vec!["x", "y", "z", "x"]));
        values.intern(&[Arc::clone(&batch)], &mut groups).unwrap();
        assert_eq!(groups, [0, 1, 2, 0]);
        values.emit(EmitTo::First(1)).unwrap();
        values.intern(&[batch], &mut groups).unwrap();
        // "y" and "z" moved to 0 and 1; "x" is new again.
        assert_eq!(groups, [2, 0, 1, 2]);
    }
}
