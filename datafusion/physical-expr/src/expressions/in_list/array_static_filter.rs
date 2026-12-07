// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{
    Array, ArrayRef, BooleanArray, UInt32Array, downcast_array, make_array,
    make_comparator,
};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::{SortOptions, take};
use arrow::datatypes::DataType;
use arrow::util::bit_iterator::BitIndexIterator;
use datafusion_common::Result;
use datafusion_common::float_semantics::{has_float_leaf, normalize_floats};
use datafusion_common::hash_utils::{RandomState, with_hashes};
use datafusion_physical_expr_common::distinct_views::{
    DistinctViewsGate, distinct_views,
};
use hashbrown::HashTable;

use super::result::build_in_list_result;
use super::static_filter::StaticFilter;

/// Static filter for InList that stores the array and hash set for O(1) lookups
#[derive(Debug, Clone)]
pub(super) struct ArrayStaticFilter {
    in_array: ArrayRef,
    state: RandomState,
    /// Stores indices into `in_array` for O(1) lookups.
    table: HashTable<usize>,
    /// Whether to look up the distinct views of the next batch of byte views
    /// rather than all its rows.
    distinct: DistinctViewsGate,
}

impl ArrayStaticFilter {
    /// Computes a [`StaticFilter`] for the provided [`Array`] if there
    /// are nulls present or there are more than the configured number of
    /// elements.
    ///
    /// Note: This is split into a separate function as higher-rank trait bounds currently
    /// cause type inference to misbehave
    pub(super) fn try_new(in_array: ArrayRef) -> Result<ArrayStaticFilter> {
        // Null type has no natural order - return empty hash set
        if in_array.data_type() == &DataType::Null {
            return Ok(ArrayStaticFilter {
                in_array,
                state: RandomState::default(),
                table: HashTable::new(),
                distinct: DistinctViewsGate::default(),
            });
        }

        // Hashing treats both signed zeros alike; the comparator must do so too.
        let in_array = normalize_floats(&in_array);
        let state = RandomState::default();
        let table = Self::build_haystack_table(&in_array, &state)?;

        Ok(Self {
            in_array,
            state,
            table,
            distinct: DistinctViewsGate::default(),
        })
    }

    fn build_haystack_table(
        haystack: &ArrayRef,
        state: &RandomState,
    ) -> Result<HashTable<usize>> {
        let mut table = HashTable::with_capacity(haystack.len() - haystack.null_count());

        with_hashes([haystack.as_ref()], state, |hashes| -> Result<()> {
            let cmp = make_comparator(haystack, haystack, SortOptions::default())?;

            let insert_value = |idx| {
                let hash = hashes[idx];
                // Only insert if not already present (deduplication)
                if table.find(hash, |&x| cmp(x, idx).is_eq()).is_none() {
                    table.insert_unique(hash, idx, |&x| hashes[x]);
                }
            };

            match haystack.nulls() {
                Some(nulls) => {
                    BitIndexIterator::new(nulls.validity(), nulls.offset(), nulls.len())
                        .for_each(insert_value)
                }
                None => (0..haystack.len()).for_each(insert_value),
            }

            Ok(())
        })?;

        Ok(table)
    }

    fn find_needles_in_haystack(
        &self,
        needles: &dyn Array,
        negated: bool,
    ) -> Result<BooleanArray> {
        let needle_nulls = needles.logical_nulls();
        let haystack_has_nulls = self.in_array.null_count() != 0;

        with_hashes([needles], &self.state, |needle_hashes| {
            let cmp = make_comparator(needles, &self.in_array, SortOptions::default())?;

            Ok(build_in_list_result(
                needles.len(),
                needle_nulls.as_ref(),
                haystack_has_nulls,
                negated,
                #[inline(always)]
                |i| {
                    let hash = needle_hashes[i];
                    self.table.find(hash, |&idx| cmp(i, idx).is_eq()).is_some()
                },
            ))
        })
    }
}

impl StaticFilter for ArrayStaticFilter {
    fn null_count(&self) -> usize {
        self.in_array.null_count()
    }

    /// Checks if values in `v` are contained in the `in_array` using this hash set for lookup.
    fn contains(&self, v: &dyn Array, negated: bool) -> Result<BooleanArray> {
        // Null type comparisons always return null (SQL three-valued logic)
        if v.data_type() == &DataType::Null
            || self.in_array.data_type() == &DataType::Null
        {
            let nulls = NullBuffer::new_null(v.len());
            return Ok(BooleanArray::new(
                BooleanBuffer::new_unset(v.len()),
                Some(nulls),
            ));
        }

        if has_float_leaf(v.data_type()) {
            let normalized = normalize_floats(&make_array(v.to_data()));
            return self.find_needles_in_haystack(normalized.as_ref(), negated);
        }

        // A batch decoded from dictionary pages repeats the views of its
        // dictionary: each distinct view is looked up once.
        if matches!(v.data_type(), DataType::Utf8View | DataType::BinaryView)
            && self.distinct.look()
        {
            let distinct = distinct_views(v)?;
            self.distinct.record(distinct.is_some());
            if let Some(distinct) = distinct {
                let found =
                    self.find_needles_in_haystack(distinct.values.as_ref(), negated)?;
                let found = take(&found, &UInt32Array::from(distinct.keys), None)?;
                return Ok(downcast_array(found.as_ref()));
            }
        }

        self.find_needles_in_haystack(v, negated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::StringViewArray;
    use std::sync::Arc;

    #[test]
    fn repeated_views_find_what_each_row_finds() {
        let long = "a value longer than a view holds";
        // The rows of a dictionary page share the views of its values.
        let dictionary = StringViewArray::from(vec![
            Some(long),
            None,
            Some(""),
            Some("short"),
            Some("not in the list, and long too"),
        ]);
        let keys = UInt32Array::from_iter_values((0..1_000).map(|row| row % 5));
        let needles = take(&dictionary, &keys, None).unwrap();
        for list in [
            vec![Some(long), Some("short")],
            vec![Some(long), Some(""), None],
        ] {
            let in_array: ArrayRef = Arc::new(StringViewArray::from(list));
            let filter = ArrayStaticFilter::try_new(in_array).unwrap();
            for negated in [false, true] {
                let by_row = filter
                    .find_needles_in_haystack(needles.as_ref(), negated)
                    .unwrap();
                assert_eq!(filter.contains(needles.as_ref(), negated).unwrap(), by_row);
            }
        }
    }
}
