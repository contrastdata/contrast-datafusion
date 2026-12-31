// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! An index of a schema's fields by name, for schemas of many columns.

use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use arrow::datatypes::Fields;
use hashbrown::{DefaultHashBuilder, HashTable};

/// The fewest fields that are indexed: the names of fewer are compared in less time than one is
/// hashed and looked up.
const MIN_FIELDS: usize = 16;

/// The lookups that compare names before the index is made, which takes about as long as they do.
/// Many schemas are made for one lookup or none.
const LOOKUPS_BEFORE: u32 = 8;

/// The fields of a schema by their names: made once the schema was asked for enough of them, and
/// shared by its copies. It is of the names and places of the fields alone, and holds for any
/// schema of the same fields.
///
/// All are equal to each other: they say nothing of a schema that its fields do not.
#[derive(Default)]
pub(crate) struct FieldIndex {
    lookups: AtomicU32,
    index: OnceLock<Arc<Index>>,
}

struct Index {
    state: DefaultHashBuilder,
    /// The first field of each name.
    first: HashTable<u32>,
    /// For each field, the next one of its name, or [`NONE`]; empty if no two have the same.
    next: Vec<u32>,
}

const NONE: u32 = u32::MAX;

impl FieldIndex {
    /// The places in `fields`, the fields of the schema that this is of, of those named `name`,
    /// in order.
    pub(crate) fn positions<'a>(
        &'a self,
        fields: &'a Fields,
        name: &'a str,
    ) -> impl Iterator<Item = usize> + 'a {
        let index = self.index(fields);
        let mut last = None;
        let mut done = false;
        // Each is looked for as it is asked for: most lookups take the first.
        std::iter::from_fn(move || {
            if done {
                return None;
            }
            last = match (index, last) {
                (Some(index), None) => index.first(fields, name),
                (Some(index), Some(last)) => index.after(last),
                (None, last) => {
                    let from = last.map_or(0, |last: usize| last + 1);
                    (from..fields.len()).find(|i| fields[*i].name() == name)
                }
            };
            done = last.is_none();
            last
        })
    }

    fn index(&self, fields: &Fields) -> Option<&Index> {
        if fields.len() < MIN_FIELDS {
            return None;
        }
        if let Some(index) = self.index.get() {
            return Some(index);
        }
        if self.lookups.fetch_add(1, Ordering::Relaxed) < LOOKUPS_BEFORE {
            return None;
        }
        Some(self.index.get_or_init(|| Arc::new(Index::new(fields))))
    }
}

impl Index {
    fn new(fields: &Fields) -> Self {
        let state = DefaultHashBuilder::default();
        let mut first = HashTable::with_capacity(fields.len());
        let mut next = vec![];
        // From the last field to the first, so that each comes before those of its name after it
        for (i, field) in fields.iter().enumerate().rev() {
            let name = field.name();
            let hash = state.hash_one(name.as_str());
            match first
                .find_mut(hash, |other: &u32| fields[*other as usize].name() == name)
            {
                Some(other) => {
                    if next.is_empty() {
                        next = vec![NONE; fields.len()];
                    }
                    next[i] = std::mem::replace(other, i as u32);
                }
                None => {
                    first.insert_unique(hash, i as u32, |other| {
                        state.hash_one(fields[*other as usize].name().as_str())
                    });
                }
            }
        }
        Self { state, first, next }
    }

    fn first(&self, fields: &Fields, name: &str) -> Option<usize> {
        self.first
            .find(self.state.hash_one(name), |i| {
                fields[*i as usize].name() == name
            })
            .map(|i| *i as usize)
    }

    fn after(&self, position: usize) -> Option<usize> {
        self.next
            .get(position)
            .filter(|next| **next != NONE)
            .map(|next| *next as usize)
    }
}

impl Clone for FieldIndex {
    fn clone(&self) -> Self {
        Self {
            lookups: AtomicU32::new(self.lookups.load(Ordering::Relaxed)),
            index: self.index.clone(),
        }
    }
}

impl PartialEq for FieldIndex {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for FieldIndex {}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field};

    use super::*;

    /// Lookups give the same fields in the same order before the index is made and after, for
    /// names of no field, of one and of several, in schemas of few fields and of many.
    #[test]
    fn an_index_finds_what_a_scan_finds() {
        for len in [0, 1, MIN_FIELDS - 1, MIN_FIELDS, 100] {
            let names: Vec<String> = (0..len)
                .map(|i| match i % 10 {
                    3 => "three".to_string(),
                    7 if i > 50 => "late".to_string(),
                    _ => format!("c{i}"),
                })
                .collect();
            let fields: Fields = names
                .iter()
                .map(|name| Field::new(name, DataType::Int32, true))
                .collect();
            let index = FieldIndex::default();
            for _ in 0..LOOKUPS_BEFORE + 2 {
                for name in ["three", "late", "c0", "c99", "none", ""] {
                    let expected: Vec<usize> =
                        (0..len).filter(|i| names[*i] == name).collect();
                    let found: Vec<usize> = index.positions(&fields, name).collect();
                    assert_eq!(found, expected, "{name} of {len}");
                }
            }
            assert_eq!(index.index.get().is_some(), len >= MIN_FIELDS);
            let copy = index.clone();
            assert_eq!(copy.index.get().is_some(), len >= MIN_FIELDS);
        }
    }
}
