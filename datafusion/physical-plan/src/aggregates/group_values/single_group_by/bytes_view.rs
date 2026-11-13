// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::aggregates::group_values::GroupValues;
use arrow::array::{Array, ArrayRef};
use datafusion_common::Result;
use datafusion_expr::{EmitTo, GroupSelection};
use datafusion_physical_expr::binary_map::OutputType;
use datafusion_physical_expr_common::binary_view_map::{
    ArrowBytesViewMap, INITIAL_MAP_CAPACITY,
};
use datafusion_physical_expr_common::distinct_views::{
    DistinctViewsGate, distinct_view_counts, distinct_views,
};
use std::mem::size_of;

/// A [`GroupValues`] storing single column of Utf8View/BinaryView values
///
/// This specialization is significantly faster than using the more general
/// purpose `Row`s format
pub struct GroupValuesBytesView {
    /// Map string/binary values to group index
    map: ArrowBytesViewMap<usize>,
    /// The total number of groups so far (used to assign group_index)
    num_groups: usize,
    /// Whether to intern the distinct views of the next batch rather than all
    /// its rows.
    distinct: DistinctViewsGate,
}

impl GroupValuesBytesView {
    pub fn new(output_type: OutputType) -> Self {
        Self {
            // One map holds every group value for the whole query, so it is
            // worth pre-allocating the hash table.
            map: ArrowBytesViewMap::with_capacity(output_type, INITIAL_MAP_CAPACITY),
            num_groups: 0,
            distinct: DistinctViewsGate::default(),
        }
    }

    /// Interns the rows of `arr` and appends their groups to `groups`.
    fn intern_rows(&mut self, arr: &ArrayRef, groups: &mut Vec<usize>) {
        let num_groups = &mut self.num_groups;
        self.map.insert_if_new(
            arr,
            // called for each new group
            |_value| {
                // assign new group index on each insert
                let group_idx = *num_groups;
                *num_groups += 1;
                group_idx
            },
            // called for each group
            |group_idx| groups.push(group_idx),
        );
    }
}

impl GroupValues for GroupValuesBytesView {
    fn intern_counted(
        &mut self,
        cols: &[ArrayRef],
        groups: &mut Vec<usize>,
        counts: &mut Vec<i64>,
    ) -> Result<bool> {
        assert_eq!(cols.len(), 1);
        groups.clear();
        counts.clear();
        if self.distinct.look() {
            let values = distinct_view_counts(cols[0].as_ref(), counts)?;
            self.distinct.record(values.is_some());
            if let Some(values) = values {
                self.intern_rows(&values, groups);
                return Ok(true);
            }
        }
        counts.clear();
        self.intern_rows(&cols[0], groups);
        Ok(false)
    }

    fn size_to_reserve(&self, groups: usize) -> usize {
        self.map.size_to_reserve(groups)
    }

    fn reserve_groups(&mut self, groups: usize) {
        self.map.reserve(groups);
    }

    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);

        // look up / add entries in the table
        let arr = &cols[0];
        groups.clear();
        // A batch decoded from dictionary pages repeats the views of its
        // dictionary: each distinct view is interned once.
        if self.distinct.look() {
            let distinct = distinct_views(arr.as_ref())?;
            self.distinct.record(distinct.is_some());
            if let Some(distinct) = distinct {
                let mut value_groups = Vec::with_capacity(distinct.values.len());
                self.intern_rows(&distinct.values, &mut value_groups);
                groups
                    .extend(distinct.keys.iter().map(|&key| value_groups[key as usize]));
                return Ok(());
            }
        }
        self.intern_rows(arr, groups);

        // ensure we assigned a group to for each row
        assert_eq!(groups.len(), arr.len());
        Ok(())
    }

    fn size(&self) -> usize {
        self.map.size() + size_of::<Self>()
    }

    fn is_empty(&self) -> bool {
        self.num_groups == 0
    }

    fn len(&self) -> usize {
        self.num_groups
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow::array::{AsArray, StringViewArray, UInt32Array};
    use arrow::compute::take;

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
    fn assert_groups_by_first_appearance(batches: &[ArrayRef]) {
        let mut values = GroupValuesBytesView::new(OutputType::Utf8View);
        let mut expected: HashMap<Option<String>, usize> = HashMap::new();
        let mut groups = vec![];
        for array in batches {
            values.intern(&[Arc::clone(array)], &mut groups).unwrap();
            let batch = array.as_string_view();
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
    fn values_take_the_groups_their_first_rows_took() {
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
        // Rows of a dictionary page share the views of its values.
        let dictionary = StringViewArray::from(vec![
            Some("a value longer than twelve bytes"),
            None,
            Some(""),
            Some("a"),
            Some("one more value longer than twelve"),
        ]);
        let keys = UInt32Array::from_iter_values((0..1_000).map(|row| row % 5));
        let dictionary = take(&dictionary, &keys, None).unwrap();
        let plain = |rows: Vec<Option<&str>>| -> ArrayRef {
            Arc::new(StringViewArray::from(rows))
        };
        assert_groups_by_first_appearance(&[
            plain(short),
            plain(long),
            plain(mixed),
            plain(distinct),
            plain(nulls),
            dictionary,
        ]);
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

    #[test]
    fn counted_groups_match_row_groups_across_batches_and_emission() {
        let mut counted = GroupValuesBytesView::new(OutputType::Utf8View);
        let mut ordinary = GroupValuesBytesView::new(OutputType::Utf8View);
        let mut groups = Vec::new();
        let mut counts = Vec::new();
        let mut row_groups = Vec::new();
        for round in 0..3 {
            let batches: Vec<ArrayRef> = vec![
                Arc::new(StringViewArray::from_iter((0..1024).map(|i| {
                    [Some("a"), None, Some(""), Some("b")][(i + round) % 4]
                }))),
                Arc::new(StringViewArray::from_iter_values(
                    (0..1024).map(|i| format!("{round}:{i}")),
                )),
                Arc::new(StringViewArray::from(vec!["a"; 1024])),
            ];
            for batch in batches {
                ordinary
                    .intern(&[Arc::clone(&batch)], &mut row_groups)
                    .unwrap();
                let compact = counted
                    .intern_counted(&[batch], &mut groups, &mut counts)
                    .unwrap();
                assert_eq!(counted.len(), ordinary.len());
                let mut expected = vec![0i64; ordinary.len()];
                for &group in &row_groups {
                    expected[group] += 1;
                }
                let mut actual = vec![0i64; counted.len()];
                for (i, &group) in groups.iter().enumerate() {
                    actual[group] += if compact { counts[i] } else { 1 };
                }
                assert_eq!(actual, expected);
            }
            let emit = if round == 0 {
                EmitTo::First(2)
            } else {
                EmitTo::All
            };
            assert_eq!(counted.emit(emit).unwrap(), ordinary.emit(emit).unwrap());
        }
    }
}
