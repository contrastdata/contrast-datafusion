// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The distinct views of a byte view array, so that work on its values can be
//! done once per distinct value.
//!
//! Within one array, rows with equal views hold equal values: a short value is
//! the view itself, and a long one is the same bytes of the same buffer. A
//! Parquet column decoded from dictionary pages gives every row of a value the
//! view of its dictionary entry, so the distinct views of such a batch are its
//! dictionary.

use std::borrow::Cow;
use std::cell::RefCell;
use std::hint::select_unpredictable;
use std::sync::atomic::{AtomicU32, Ordering};

use arrow::array::{Array, ArrayRef, AsArray, UInt32Array, downcast_primitive_array};
use arrow::buffer::NullBuffer;
use arrow::compute::take;
use arrow::datatypes::{DataType, ToByteSlice};
use datafusion_common::Result;

/// The rows after which an array is given up if fewer than one in
/// [`SAMPLE_REPEATS`] of them repeats another, as in a batch decoded from
/// plain pages. Fewer of these repeat than of all rows: of 8192 rows that hold
/// 6144 values at random, one in four repeats one before it, but of the first
/// 1024 only one in twelve.
const SAMPLE_ROWS: usize = 1024;
const SAMPLE_REPEATS: usize = 16;

/// The most distinct views that [`count_few`] counts by comparing every row
/// with each, which up to there takes less time than looking each row up.
const FEW_VIEWS: usize = 4;

/// The rows that [`count_few`] compares with one view after another: enough to
/// compare several at once, few enough that an array of more views is given up
/// at little cost.
const FEW_VIEWS_ROWS: usize = 256;

/// The rows of a byte view array by their distinct views.
#[derive(Debug)]
pub struct DistinctViews {
    /// For each row, the index in `values` of its value.
    pub keys: Vec<u32>,
    /// One row of each distinct view, taken from the array.
    pub values: ArrayRef,
}

/// The distinct views of `array`, a Utf8View or BinaryView array, if there are
/// at most three for every four rows; the null rows share one, a null in
/// `values`.
pub fn distinct_views(array: &dyn Array) -> Result<Option<DistinctViews>> {
    let views = match array.data_type() {
        DataType::Utf8View => array.as_string_view().views(),
        DataType::BinaryView => array.as_binary_view().views(),
        _ => return Ok(None),
    };
    let mut keys = vec![0u32; views.len()];
    let rows = tell_apart(views, array.nulls(), &ToldApart::default(), |row, key| {
        keys[row] = key as u32
    });
    let Some(rows) = rows else {
        return Ok(None);
    };
    let values = take(array, &UInt32Array::from(rows), None)?;
    Ok(Some(DistinctViews { keys, values }))
}

/// The result of `f` for each row of `array`, evaluated once for each of its
/// [`distinct_views`]; `None` without them. What `f` returns for a value has
/// to depend on nothing else.
pub fn evaluate_distinct(
    array: &dyn Array,
    f: impl FnOnce(ArrayRef) -> Result<ArrayRef>,
) -> Result<Option<ArrayRef>> {
    let Some(DistinctViews { keys, values }) = distinct_views(array)? else {
        return Ok(None);
    };
    let results = f(values)?;
    Ok(Some(take(&results, &UInt32Array::from(keys), None)?))
}

/// Returns the distinct views and their row multiplicities without expanding row keys.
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
    let counted = if array.null_count() == 0 && views.len() >= SAMPLE_ROWS {
        count_few(views, counts)
    } else {
        ToldApart::default()
    };
    if counted.until == views.len() && !views.is_empty() {
        return Ok(Some(take(array, &UInt32Array::from(counted.rows), None)?));
    }
    counts.resize(views.len(), 0);
    let count = |_, key: usize| counts[key] += 1;
    let Some(rows) = tell_apart(views, array.nulls(), &counted, count) else {
        counts.clear();
        return Ok(None);
    };
    counts.truncate(rows.len());
    Ok(Some(take(array, &UInt32Array::from(rows), None)?))
}

/// The most columns [`distinct_rows`] tells the rows of apart by.
const MAX_COLUMNS: usize = 4;

/// The word of a null row in [`row_words`]: no view, as no value is that long, and no value of
/// at most 8 bytes.
const NULL_WORD: u128 = u128::MAX;

/// Whether [`distinct_rows`] can tell apart the rows of columns of these types, and that is worth
/// it: looking up a row then reads and hashes at least one string.
pub fn tells_rows_apart<'a>(types: impl IntoIterator<Item = &'a DataType>) -> bool {
    let (mut columns, mut strings) = (0, false);
    for data_type in types {
        columns += 1;
        match data_type {
            DataType::Utf8View | DataType::BinaryView => strings = true,
            DataType::Boolean => {}
            other if other.primitive_width().is_some_and(|width| width <= 16) => {}
            _ => return false,
        }
    }
    strings && (2..=MAX_COLUMNS).contains(&columns)
}

/// Tells the rows of several columns of equal length apart, if at most half of them differ: calls
/// `each` with every row and the key of its values, and returns the first row of each key. Keys
/// are numbered as they first occur. Rows of one key hold equal values; rows of two keys may too,
/// such as those that hold one long string twice in the buffers of its column.
///
/// `None` if more of the rows differ, or [`tells_rows_apart`] is false of their types; `each` may
/// then have been called for some of them.
pub fn distinct_rows(
    columns: &[ArrayRef],
    each: impl FnMut(usize, usize),
) -> Option<UInt32Array> {
    if !tells_rows_apart(columns.iter().map(|column| column.data_type()))
        || columns[0].len() < 2
    {
        return None;
    }
    let words = columns
        .iter()
        .map(|column| row_words(column.as_ref()))
        .collect::<Option<Vec<_>>>()?;
    fn of<const N: usize>(
        words: &[Cow<'_, [u128]>],
        each: impl FnMut(usize, usize),
    ) -> Option<Vec<u32>> {
        thread_local! {
            /// Kept, so that a batch of the usual size asks for no memory.
            static TABLE: RefCell<ViewTable<u16>> = RefCell::default();
        }
        let words: [&[u128]; N] = std::array::from_fn(|column| words[column].as_ref());
        if u16::try_from(words[0].len()).is_ok() {
            TABLE.with_borrow_mut(|table| table.tell_rows_apart(words, each))
        } else {
            ViewTable::<u32>::default().tell_rows_apart(words, each)
        }
    }
    let rows = match words.len() {
        2 => of::<2>(&words, each),
        3 => of::<3>(&words, each),
        _ => of::<MAX_COLUMNS>(&words, each),
    };
    rows.map(UInt32Array::from)
}

/// A word for each row of `array` that only equal values share: the views of a byte view array,
/// and the bits of the values of others. `None` if nulls have no word of their own.
fn row_words(array: &dyn Array) -> Option<Cow<'_, [u128]>> {
    /// The bits of a value of `N` bytes, from its lowest.
    fn bits(value: &[u8]) -> u128 {
        let mut bytes = [0; 16];
        bytes[..value.len()].copy_from_slice(value);
        u128::from_le_bytes(bytes)
    }
    let views = match array.data_type() {
        DataType::Utf8View => Cow::Borrowed(array.as_string_view().views().as_ref()),
        DataType::BinaryView => Cow::Borrowed(array.as_binary_view().views().as_ref()),
        DataType::Boolean => {
            Cow::Owned(array.as_boolean().values().iter().map(u128::from).collect())
        }
        _ => downcast_primitive_array!(
            array => {
                let values = array.values();
                if array.null_count() > 0 && size_of_val(&values[0]) > 8 {
                    return None;
                }
                Cow::Owned(values.iter().map(|value| bits(value.to_byte_slice())).collect())
            }
            _ => return None,
        ),
    };
    let Some(nulls) = array.nulls().filter(|nulls| nulls.null_count() > 0) else {
        return Some(views);
    };
    let word = |(&view, valid)| if valid { view } else { NULL_WORD };
    Some(Cow::Owned(views.iter().zip(nulls).map(word).collect()))
}

/// What is known of the first rows of an array.
#[derive(Debug, Default, PartialEq)]
struct ToldApart {
    /// The rows that are told apart: those before this one.
    until: usize,
    /// The first row of each of their distinct views, in order.
    rows: Vec<u32>,
}

/// Counts the rows of each distinct view of `views`, up to the chunk in which there are more
/// than [`FEW_VIEWS`] of them, if there is one. Writes the counts to the empty `counts`, in the
/// order of the rows returned.
fn count_few(views: &[u128], counts: &mut Vec<i64>) -> ToldApart {
    let mut held = [0; FEW_VIEWS];
    let mut held_counts = [0; FEW_VIEWS];
    let mut told = ToldApart {
        until: 0,
        rows: Vec::with_capacity(FEW_VIEWS),
    };
    for chunk in views.chunks(FEW_VIEWS_ROWS) {
        let before = (told.rows.len(), held_counts);
        let mut counted = 0;
        let mut compared = 0;
        loop {
            for (view, count) in held[compared..told.rows.len()]
                .iter()
                .zip(&mut held_counts[compared..])
            {
                let equal = count_equal(chunk, *view);
                *count += equal as i64;
                counted += equal;
            }
            compared = told.rows.len();
            if counted == chunk.len() {
                break;
            }
            let new = chunk
                .iter()
                .position(|view| !held[..compared].contains(view));
            let (Some(new), Some(free)) = (new, held.get_mut(compared)) else {
                // Leaves this chunk out.
                told.rows.truncate(before.0);
                counts.extend_from_slice(&before.1[..before.0]);
                return told;
            };
            *free = chunk[new];
            told.rows.push((told.until + new) as u32);
        }
        told.until += chunk.len();
    }
    counts.extend_from_slice(&held_counts[..told.rows.len()]);
    told
}

/// The number of `views` equal to `view`, compared by halves: a 128-bit comparison is not
/// done on several views at once.
fn count_equal(views: &[u128], view: u128) -> usize {
    let halves = |view: u128| (view as u64, (view >> 64) as u64);
    let (low, high) = halves(view);
    views
        .iter()
        .map(|&other| {
            let (other_low, other_high) = halves(other);
            u64::from((other_low ^ low) | (other_high ^ high) == 0)
        })
        .sum::<u64>() as usize
}

/// Calls `each` with every row that is not `told` apart yet and the key of its value: the
/// values are numbered as they first occur, those `told` first. Returns the first row of each
/// value, or none if too few rows repeat one; `each` may then have been called for some of
/// them. No row `told` apart is null.
fn tell_apart(
    views: &[u128],
    nulls: Option<&NullBuffer>,
    told: &ToldApart,
    each: impl FnMut(usize, usize),
) -> Option<Vec<u32>> {
    thread_local! {
        /// Kept, so that a batch of the usual size asks for no memory.
        static TABLE: RefCell<ViewTable<u16>> = RefCell::default();
    }
    if views.len() < 2 {
        return None;
    }
    let nulls = nulls.filter(|nulls| nulls.null_count() > 0);
    if u16::try_from(views.len()).is_ok() {
        TABLE.with_borrow_mut(|table| table.tell_apart(views, nulls, told, each))
    } else {
        ViewTable::<u32>::default().tell_apart(views, nulls, told, each)
    }
}

/// The key of a value in a slot of a [`ViewTable`], as narrow as the rows allow: the table
/// of a batch of 8192 rows then fits the first level cache.
trait Key: Copy + Eq {
    /// That of no value.
    const FREE: Self;
    fn new(key: usize) -> Self;
    fn index(self) -> usize;
}

impl Key for u16 {
    const FREE: Self = Self::MAX;
    fn new(key: usize) -> Self {
        key as Self
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}

impl Key for u32 {
    const FREE: Self = Self::MAX;
    fn new(key: usize) -> Self {
        key as Self
    }
    fn index(self) -> usize {
        self as usize
    }
}

/// An open-addressed table from views to the keys of their values.
struct ViewTable<K> {
    /// The key of the view of each slot, or that of none.
    slots: Vec<K>,
    /// The view of each key; that of the nulls is in no slot. Holds anything after the last.
    views: Vec<u128>,
    /// The first row of each key. Holds anything after the last.
    rows: Vec<u32>,
}

impl<K> Default for ViewTable<K> {
    fn default() -> Self {
        Self {
            slots: vec![],
            views: vec![],
            rows: vec![],
        }
    }
}

/// The slots of the table for `rows` rows, of which at most three in eight are taken where
/// the views are not given up.
fn slots_for(rows: usize) -> usize {
    (rows * 2).next_power_of_two()
}

/// The slot, of `1 << (64 - shift)`, where the search for `view` starts.
#[inline(always)]
fn slot_of(view: u128, shift: u32) -> usize {
    let folded = (view as u64) ^ ((view >> 64) as u64).rotate_left(23);
    let mixed = (folded ^ (folded >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> shift) as usize
}

/// The slot where the search for a row of these words starts.
#[inline(always)]
fn slot_of_words<const N: usize>(words: [u128; N], shift: u32) -> usize {
    // Odd factors, one for each column, so that the order of the words matters.
    const FACTORS: [u64; MAX_COLUMNS] = [
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0xd6e8_feb8_6659_fd93,
    ];
    let mixed = std::iter::zip(words, FACTORS).fold(0u64, |mixed, (word, factor)| {
        let folded = (word as u64) ^ ((word >> 64) as u64).rotate_left(23);
        mixed.wrapping_add((folded ^ (folded >> 32)).wrapping_mul(factor))
    });
    (mixed >> shift) as usize
}

impl<K: Key> ViewTable<K> {
    fn tell_apart(
        &mut self,
        views: &[u128],
        nulls: Option<&NullBuffer>,
        told: &ToldApart,
        mut each: impl FnMut(usize, usize),
    ) -> Option<Vec<u32>> {
        let len = views.len();
        let slots = slots_for(len);
        let shift = u64::BITS - slots.trailing_zeros();
        self.slots.clear();
        self.slots.resize(slots, K::FREE);
        if self.views.len() < len {
            self.views.resize(len, 0);
            self.rows.resize(len, 0);
        }
        let table = &mut self.slots[..slots];
        let (held, first) = (&mut self.views[..len], &mut self.rows[..len]);
        let most = len - len.div_ceil(4);
        let mut null_key = None;
        for (key, &row) in told.rows.iter().enumerate() {
            let view = views[row as usize];
            (held[key], first[key]) = (view, row);
            let mut slot = slot_of(view, shift);
            while table[slot] != K::FREE {
                slot = (slot + 1) & (slots - 1);
            }
            table[slot] = K::new(key);
        }
        // The values so far, fewer than the rows so far.
        let mut distinct = told.rows.len();
        for (block, views) in views[told.until..].chunks(SAMPLE_ROWS).enumerate() {
            let start = told.until + block * SAMPLE_ROWS;
            for (row, &view) in (start..).zip(views) {
                if nulls.is_some_and(|nulls| nulls.is_null(row)) {
                    let key = *null_key.get_or_insert_with(|| {
                        first[distinct] = row as u32;
                        distinct += 1;
                        distinct - 1
                    });
                    each(row, key);
                    continue;
                }
                // Whether a view is new is as good as random, so nothing branches on it: a
                // view is written as that of the next key, which a free slot stands for.
                held[distinct] = view;
                first[distinct] = row as u32;
                let mut slot = slot_of(view, shift);
                loop {
                    let found = table[slot];
                    let new = found == K::FREE;
                    let key = select_unpredictable(new, distinct, found.index());
                    if held[key] == view {
                        table[slot] = K::new(key);
                        distinct += usize::from(new);
                        each(row, key);
                        break;
                    }
                    slot = (slot + 1) & (slots - 1);
                }
            }
            let sampled = start == 0 && len > SAMPLE_ROWS;
            if distinct > most
                || (sampled && (SAMPLE_ROWS - distinct) * SAMPLE_REPEATS < SAMPLE_ROWS)
            {
                return None;
            }
        }
        Some(first[..distinct].to_vec())
    }

    /// Calls `each` with every row and the key of its words, one of each of the `columns`, and
    /// returns the first row of each key, if at most half of the rows have a key of their own.
    fn tell_rows_apart<const N: usize>(
        &mut self,
        columns: [&[u128]; N],
        mut each: impl FnMut(usize, usize),
    ) -> Option<Vec<u32>> {
        let len = columns[0].len();
        let columns = columns.map(|words| &words[..len]);
        let slots = slots_for(len);
        let shift = u64::BITS - slots.trailing_zeros();
        self.slots.clear();
        self.slots.resize(slots, K::FREE);
        if self.rows.len() < len {
            self.rows.resize(len, 0);
        }
        let table = &mut self.slots[..slots];
        let first = &mut self.rows[..len];
        let mut distinct = 0;
        for start in (0..len).step_by(SAMPLE_ROWS) {
            for row in start..len.min(start + SAMPLE_ROWS) {
                let words = columns.map(|words| words[row]);
                let mut slot = slot_of_words(words, shift);
                // Most rows repeat one, so unlike in `tell_apart` a new one is worth a branch:
                // the next row then waits for no write to the table.
                loop {
                    let found = table[slot];
                    if found == K::FREE {
                        table[slot] = K::new(distinct);
                        first[distinct] = row as u32;
                        each(row, distinct);
                        distinct += 1;
                        break;
                    }
                    let held = first[found.index()] as usize;
                    let differ = std::iter::zip(columns, words)
                        .fold(0, |differ, (column, word)| differ | (column[held] ^ word));
                    if differ == 0 {
                        each(row, found.index());
                        break;
                    }
                    slot = (slot + 1) & (slots - 1);
                }
            }
            let sampled = start == 0 && len > SAMPLE_ROWS;
            if distinct > len / 2
                || (sampled && (SAMPLE_ROWS - distinct) * SAMPLE_REPEATS < SAMPLE_ROWS)
            {
                return None;
            }
        }
        Some(first[..distinct].to_vec())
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

        let slots_of_table = slots_for(2048);
        let shift = u64::BITS - slots_of_table.trailing_zeros();
        let candidates = StringViewArray::from_iter_values(
            (0..=slots_of_table).map(|i| i.to_string()),
        );
        let mut slots = HashMap::new();
        let (a, b) = candidates
            .views()
            .iter()
            .enumerate()
            .find_map(|(i, &view)| {
                let previous = slots.insert(slot_of(view, shift), i);
                previous.map(|previous| (previous, i))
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
            assert_eq!(values.len(), expected.len());
        }
    }

    #[test]
    fn few_views_are_counted_in_the_order_they_occur() {
        // Values that first occur in one chunk, at its ends, in later ones and in the last
        // row, up to two more than are compared.
        let last = SAMPLE_ROWS + 100;
        for firsts in [
            &[0][..],
            &[0, 1],
            &[0, FEW_VIEWS_ROWS - 1, FEW_VIEWS_ROWS],
            &[0, 5, 6, last],
            &[0, 1, 2, 700, last],
            &[0, 1, 2, 700, 701],
            &[0, 1, 2, 3, 4, 900],
            &[0, 1, 300, 1030, 1031, last],
        ] {
            let value = |row: usize| {
                let known = firsts.iter().filter(|&&first| first <= row).count();
                match firsts.iter().position(|&first| first == row) {
                    Some(new) => new,
                    None => (row * 7) % known,
                }
            };
            let keys = (0..=last).map(value).collect::<Vec<_>>();
            // The second and third differ in one half of their views alone.
            let names = ["", "abcdefgh1234", "abcdefgh1235", "abcdefgg1235", "x", "y"];
            let array =
                StringViewArray::from_iter_values(keys.iter().map(|&key| names[key]));
            // Up to the chunk of the first value that is one too many.
            let until = firsts
                .get(FEW_VIEWS)
                .map_or(keys.len(), |&row| row / FEW_VIEWS_ROWS * FEW_VIEWS_ROWS);
            let rows = firsts.iter().filter(|&&row| row < until);
            let rows = rows.map(|&row| row as u32).collect::<Vec<_>>();
            let mut few = vec![];
            let told = count_few(array.views(), &mut few);
            assert_eq!(
                few,
                (0..rows.len())
                    .map(|key| keys[..until].iter().filter(move |&&other| other == key))
                    .map(|rows| rows.count() as i64)
                    .collect::<Vec<_>>(),
                "{firsts:?}"
            );
            assert_eq!(told, ToldApart { until, rows }, "{firsts:?}");
            let mut counts = vec![7];
            let values = distinct_view_counts(&array, &mut counts).unwrap().unwrap();
            let expected = (0..firsts.len())
                .map(|key| keys.iter().filter(|&&other| other == key).count() as i64)
                .collect::<Vec<_>>();
            assert_eq!(counts, expected, "{firsts:?}");
            assert_eq!(
                values.as_string_view().iter().flatten().collect::<Vec<_>>(),
                names[..firsts.len()]
            );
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
            (0..1000).map(|row| format!("value {}", row % 800)),
        ));
        assert!(distinct_views(distinct.as_ref()).unwrap().is_none());
        // Distinct first rows give up, whatever the rows after them.
        let distinct_first: ArrayRef =
            Arc::new(StringViewArray::from_iter_values((0..10_000).map(|row| {
                if row < 1100 {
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
    fn repeats_are_found_wherever_they_lie() {
        let dictionary = StringViewArray::from_iter_values(
            (0..3000).map(|i| format!("the value {i}, too long to be inlined")),
        );
        // Values at random over the whole batch, few of which repeat in the first rows.
        let mut state = 1u64;
        let keys = UInt32Array::from_iter_values((0..8192).map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 3000) as u32
        }));
        let array = take(&dictionary, &keys, None).unwrap();
        let first = array.slice(0, SAMPLE_ROWS);
        assert!(distinct_views(first.as_ref()).unwrap().is_none());
        let distinct = distinct_views(array.as_ref()).unwrap().unwrap();
        assert!((2500..=3000).contains(&distinct.values.len()));
        let mut evaluated = 0;
        let result = evaluate_distinct(array.as_ref(), |values| {
            evaluated = values.len();
            Ok(values)
        });
        assert_eq!(&result.unwrap().unwrap(), &array);
        assert_eq!(evaluated, distinct.values.len());
    }

    #[test]
    fn tables_of_all_sizes_tell_views_apart() {
        // In turn, so that a table finds what a larger or smaller one left. The last ones
        // have more rows than narrow keys can tell apart.
        for len in [2, 8192, 100, 65_535, 1025, 65_536, 200_000, 8192] {
            for nulls in [false, true] {
                let mut state = len as u64;
                let values = (0..len as u64)
                    .map(|row| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let value = if len > 10_000 {
                            row / 2
                        } else {
                            (state >> 33) % (len as u64).div_ceil(2)
                        };
                        (!nulls || value % 9 != 0).then(|| value.to_string())
                    })
                    .collect::<Vec<_>>();
                let array = StringViewArray::from_iter(values.iter());
                let mut expected = std::collections::HashMap::new();
                for value in &values {
                    *expected.entry(value.as_deref()).or_insert(0i64) += 1;
                }
                let mut counts = vec![];
                let kept = distinct_view_counts(&array, &mut counts).unwrap();
                if expected.len() * 4 > len * 3 {
                    assert!(kept.is_none());
                    assert!(distinct_views(&array).unwrap().is_none());
                    continue;
                }
                let kept = kept.unwrap();
                let actual = kept.as_string_view().iter().zip(counts);
                assert_eq!(kept.len(), expected.len());
                assert_eq!(
                    actual.collect::<std::collections::HashMap<_, _>>(),
                    expected
                );
                let distinct = distinct_views(&array).unwrap().unwrap();
                let rows = values.iter().map(|value| value.as_deref());
                assert_eq!(values_by_row(&distinct), rows.collect::<Vec<_>>());
            }
        }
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

    /// Rows get one key exactly if their strings are one view and their other values equal bits.
    #[test]
    fn rows_of_several_columns_are_told_apart() {
        use arrow::array::{BooleanArray, Decimal128Array, Int32Array, StringArray};

        let rows = 5000;
        let names = StringViewArray::from_iter(
            (0..40)
                .map(|i| (i % 8 > 0).then(|| format!("a name longer than a view {i}"))),
        );
        let picked = UInt32Array::from_iter_values((0..rows).map(|row| row * 7 % 40));
        let names = take(&names, &picked, None).unwrap();
        let numbers: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..rows as i32).map(|row| (row % 5 > 0).then_some(-(row % 3))),
        ));
        let flags: ArrayRef = Arc::new(BooleanArray::from_iter(
            (0..rows).map(|row| (row % 11 > 0).then_some(row % 2 == 0)),
        ));
        let decimals: ArrayRef = Arc::new(Decimal128Array::from_iter_values(
            (0..rows).map(|row| -i128::from(row % 2)),
        ));
        for columns in [
            vec![Arc::clone(&names), Arc::clone(&numbers)],
            vec![Arc::clone(&flags), Arc::clone(&names), Arc::clone(&numbers)],
            vec![names.slice(3, 4000), numbers.slice(3, 4000)],
            vec![
                Arc::clone(&numbers),
                Arc::clone(&names),
                Arc::clone(&decimals),
                Arc::clone(&flags),
            ],
        ] {
            let mut keys = vec![usize::MAX; columns[0].len()];
            let first = distinct_rows(&columns, |row, key| keys[row] = key).unwrap();
            assert!(first.values().is_sorted());
            for column in &columns {
                let by_key = take(column, &first, None).unwrap();
                let keys = UInt32Array::from_iter_values(keys.iter().map(|&k| k as u32));
                assert_eq!(&take(&by_key, &keys, None).unwrap(), column);
            }
            let rendered = |key: usize| {
                columns
                    .iter()
                    .map(|column| {
                        let row = first.value(key) as usize;
                        let valid = column.is_valid(row);
                        let value =
                            arrow::util::display::array_value_to_string(column, row);
                        (valid, value.unwrap())
                    })
                    .collect::<Vec<_>>()
            };
            let apart = (0..first.len())
                .map(rendered)
                .collect::<std::collections::HashSet<_>>();
            assert_eq!(apart.len(), first.len());
        }

        let declined = |columns: &[ArrayRef]| distinct_rows(columns, |_, _| {}).is_none();
        // No strings, one column, a type without words, and nulls among 16-byte values.
        assert!(declined(&[Arc::clone(&numbers), Arc::clone(&flags)]));
        assert!(declined(std::slice::from_ref(&names)));
        let strings: ArrayRef = Arc::new(StringArray::from(vec!["a"; rows as usize]));
        assert!(declined(&[Arc::clone(&names), strings]));
        let nulls: ArrayRef = Arc::new(Decimal128Array::from_iter(
            (0..rows).map(|row| (row % 2 > 0).then_some(-1)),
        ));
        assert!(declined(&[Arc::clone(&names), nulls]));
        // Rows that mostly differ, though each column repeats its values.
        let counter: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows as i32));
        assert!(declined(&[names, counter]));
    }
}
