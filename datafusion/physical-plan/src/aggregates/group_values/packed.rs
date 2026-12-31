// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A [`GroupValues`] for several fixed-width columns, which packs each row's
//! values into one integer key and groups the keys as a single column.

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef};
use arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion_common::utils::memory::estimate_peak_capacity;
use datafusion_common::utils::split_vec_min_alloc;
use datafusion_common::{Result, exec_datafusion_err, internal_err};
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::EmitTo;
use datafusion_physical_expr_common::group_hash_table::{
    GroupHashTable, PREFETCH_ABOVE_BYTES,
};
use datafusion_physical_expr_common::packed_keys::{
    Frame, Key128, KeyPacking, PackedKey, frame_ranges, frameable, is_short_string,
};

use crate::aggregates::group_values::GroupValues;
use crate::aggregates::group_values::multi_group_by::GroupValuesColumn;

/// The lookup table holds small keys inline beside a four-byte group ID.
/// For 128-bit keys it holds the hash and checks the key in group order.
pub(crate) trait TableKey: PackedKey {
    /// Stored alongside the group ID in a map slot.
    type Word: Copy + Eq + Send;
    /// Whether matching words also require a full key comparison.
    const APART: bool;
    fn word(self, hash: u64) -> Self::Word;
    /// Recover the lookup hash when the map grows or drops a prefix.
    fn word_hash(word: Self::Word) -> u64;
}

/// A complete packed key, including any null bits, that fits in four bytes.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Key32(u32);

impl PackedKey for Key32 {
    const BITS: u32 = u32::BITS;

    #[inline]
    fn hash(self) -> u64 {
        u64::from(self.0).hash()
    }

    #[inline]
    fn with(self, value: u64, shift: u32) -> Self {
        Self(self.0 | (value as u32).checked_shl(shift).unwrap_or(0))
    }

    #[inline]
    fn at(self, shift: u32) -> u64 {
        u64::from(self.0.checked_shr(shift).unwrap_or(0))
    }
}

impl TableKey for Key32 {
    type Word = Self;
    const APART: bool = false;

    #[inline]
    fn word(self, _hash: u64) -> Self {
        self
    }

    #[inline]
    fn word_hash(word: Self) -> u64 {
        word.hash()
    }
}

impl TableKey for u64 {
    type Word = Self;
    const APART: bool = false;

    #[inline]
    fn word(self, _hash: u64) -> Self {
        self
    }

    #[inline]
    fn word_hash(word: Self) -> u64 {
        word.hash()
    }
}

impl TableKey for Key128 {
    type Word = u64;
    const APART: bool = true;

    #[inline]
    fn word(self, hash: u64) -> u64 {
        hash
    }

    #[inline]
    fn word_hash(word: u64) -> u64 {
        word
    }
}

/// Fixed-width group keys packed into the smallest supported word.
/// The table maps each key to its index in the order of first occurrence.
pub(crate) struct GroupValuesPacked<K: TableKey> {
    packing: KeyPacking,
    /// The group of each key, by its word.
    map: GroupHashTable<(K::Word, u32)>,
    /// The number of groups.
    len: usize,
    /// The key of each group, in the order of the groups, which emitting takes as it is.
    keys: Vec<K>,
    /// The keys of the batch being interned, and their hashes.
    batch: Vec<K>,
    hashes: Vec<u64>,
}

/// The most groups of keys past 64 bits that stay packed: a table of more no
/// longer stays in cache, where [`GroupValuesColumn`] groups them as fast with
/// less memory.
const MAX_WIDE_GROUPS: usize = 1 << 12;

/// The [`GroupValues`] of `schema`'s columns by packed keys, if there are
/// several and they pack, as they do while no column holds a null.
pub(crate) fn packed_group_values(schema: &Schema) -> Option<Box<dyn GroupValues>> {
    PackedGroupValues::try_new(schema)
        .map(|values| Box::new(values) as Box<dyn GroupValues>)
}

impl PackedGroupValues {
    fn try_new(schema: &Schema) -> Option<Self> {
        if schema.fields().len() < 2 {
            return None;
        }
        let with_nulls = vec![false; schema.fields().len()];
        // Strings start at the narrowest width, and integers at a frame that
        // holds no values, which widen as they need.
        let widths = schema
            .fields()
            .iter()
            .map(|field| {
                if is_short_string(field.data_type()) {
                    2
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let frames = schema
            .fields()
            .iter()
            .map(|field| frameable(field.data_type()).then_some(Frame::EMPTY))
            .collect::<Vec<_>>();
        let (values, wide) = packed_values(schema, &with_nulls, &widths, &frames)?;
        let string_widths = widths.iter().any(|&w| w > 0).then_some(widths);
        let frames = frames.iter().any(Option::is_some).then_some(frames);
        Some(Self {
            schema: Arc::new(schema.clone()),
            with_nulls: Some(with_nulls),
            wide,
            string_widths,
            frames,
            reserved: 0,
            values,
        })
    }
}

/// The groups of packed keys of `schema`'s columns, with null bits for those
/// of `with_nulls`, strings of the bytes of `string_widths` and integers in
/// `frames`, if they pack, and whether the keys take more than 64 bits.
fn packed_values(
    schema: &Schema,
    with_nulls: &[bool],
    string_widths: &[usize],
    frames: &[Option<Frame>],
) -> Option<(Box<dyn PackedTable>, bool)> {
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .zip(with_nulls)
        .map(|(field, &nulls)| field.as_ref().clone().with_nullable(nulls))
        .collect();
    let packing = KeyPacking::try_new_with_frames(&fields, string_widths, frames)?;
    // Use the existing 64-bit map estimate until we have seen the ranges.
    Some(
        if packing.bits() <= u32::BITS && !frames.contains(&Some(Frame::EMPTY)) {
            (Box::new(GroupValuesPacked::<Key32>::new(packing)), false)
        } else if packing.bits() <= u64::BITS {
            (Box::new(GroupValuesPacked::<u64>::new(packing)), false)
        } else {
            (Box::new(GroupValuesPacked::<Key128>::new(packing)), true)
        },
    )
}

/// Groups of packed keys whose columns take a null bit only once they hold a
/// null: most keys never do, and fit fewer bits without. The first null of a
/// column moves the groups to keys with its bit, and keys past 64 bits move to
/// [`GroupValuesColumn`] once they do not pack or their groups outgrow
/// [`MAX_WIDE_GROUPS`], each group keeping its index. Likewise an integer
/// column's values take the bits of a [`Frame`] that holds those seen so far,
/// which a batch of values outside it widens.
struct PackedGroupValues {
    schema: SchemaRef,
    /// The columns whose keys take a null bit, while the keys are packed.
    with_nulls: Option<Vec<bool>>,
    /// Whether the packed keys take more than 64 bits.
    wide: bool,
    /// The bytes each string column takes in a key, while the keys are packed
    /// and hold strings: a batch of longer strings widens them, and one with a
    /// string longer than any key holds moves the groups by columns.
    string_widths: Option<Vec<usize>>,
    /// The frame of each integer column whose values take one, while the keys
    /// are packed and some column does: a batch of values outside a frame
    /// widens it, up to the column's whole width.
    frames: Option<Vec<Option<Frame>>>,
    /// Group estimate to carry over when the first batch sets the actual widths.
    reserved: usize,
    values: Box<dyn GroupValues>,
}

impl PackedGroupValues {
    /// Move the keys in group order. The accumulators keep their group indices.
    #[cold]
    fn move_to(&mut self, mut values: Box<dyn PackedTable>, rows: usize) -> Result<()> {
        if self.values.is_empty() {
            // Release any preallocated map before allocating its replacement.
            self.values = values;
            if self.reserved > 0 {
                self.values.reserve_groups(self.reserved);
            }
        } else {
            let columns = self.values.emit(EmitTo::All)?;
            values.rebuild(columns, rows)?;
            self.values = values;
        }
        Ok(())
    }

    /// The bytes each column's strings take in the keys, zero for others.
    fn widths(&self) -> Vec<usize> {
        self.string_widths
            .clone()
            .unwrap_or_else(|| vec![0; self.schema.fields().len()])
    }

    /// The frame each column's values take in the keys, if they take one.
    fn frames(&self) -> Vec<Option<Frame>> {
        self.frames
            .clone()
            .unwrap_or_else(|| vec![None; self.schema.fields().len()])
    }

    /// Widens frames, strings and null bits together to hold the values of
    /// `cols`, or moves the groups by columns if they do not pack.
    fn fit(&mut self, cols: &[ArrayRef]) -> Result<()> {
        let Some(with_nulls) = &mut self.with_nulls else {
            return Ok(());
        };
        let mut wider_strings = None;
        if let Some(widths) = &self.string_widths {
            let Some(needed) = KeyPacking::string_widths(cols) else {
                return self.group_by_columns();
            };
            if needed
                .iter()
                .zip(widths)
                .any(|(needed, width)| needed > width)
            {
                wider_strings = Some(
                    needed
                        .iter()
                        .zip(widths)
                        .map(|(&needed, &width)| needed.max(width))
                        .collect::<Vec<_>>(),
                );
            }
        }
        let mut wider_frames = None;
        if let Some(frames) = &self.frames {
            for (index, (range, frame)) in frame_ranges(cols, frames)
                .into_iter()
                .zip(frames)
                .enumerate()
            {
                let (Some((low, high)), Some(frame)) = (range, frame) else {
                    continue;
                };
                if !frame.holds(low, high) {
                    let wider: &mut Vec<Option<Frame>> =
                        wider_frames.get_or_insert_with(|| frames.clone());
                    wider[index] = frame.widened(cols[index].data_type(), low, high);
                }
            }
        }
        // A first null and a larger range in the same batch need one move.
        let mut new_null = false;
        for (col, nulls) in cols.iter().zip(with_nulls.iter_mut()) {
            if !*nulls && col.null_count() > 0 {
                *nulls = true;
                new_null = true;
            }
        }
        if !new_null && wider_strings.is_none() && wider_frames.is_none() {
            return Ok(());
        }
        let with_nulls = with_nulls.clone();
        let widths = wider_strings.unwrap_or_else(|| self.widths());
        let frames = wider_frames.unwrap_or_else(|| self.frames());
        match packed_values(&self.schema, &with_nulls, &widths, &frames) {
            Some((values, wide)) => {
                self.move_to(values, cols[0].len())?;
                self.wide = wide;
                if self.string_widths.is_some() {
                    self.string_widths = Some(widths);
                }
                if self.frames.is_some() {
                    self.frames = Some(frames);
                }
                Ok(())
            }
            None => self.group_by_columns(),
        }
    }

    /// Whether `groups` groups would outgrow the packed keys, which then move
    /// by columns before any is interned.
    fn groups_by_columns_ahead(&self, groups: usize) -> bool {
        self.values.is_empty()
            && self.with_nulls.is_some()
            && self.wide
            && groups > MAX_WIDE_GROUPS
    }

    /// Moves the groups by columns, each keeping its index.
    #[cold]
    fn group_by_columns(&mut self) -> Result<()> {
        let mut values = GroupValuesColumn::<false>::try_new(Arc::clone(&self.schema))?;
        if self.values.is_empty() {
            self.values.clear_shrink(0);
            if self.reserved > 0 {
                values.reserve_groups(self.reserved);
            }
        } else {
            // Interning them would not keep their indices: see `append_distinct`.
            let groups = self.values.emit(EmitTo::All)?;
            values.reserve_groups(groups[0].len());
            values.append_distinct(&groups)?;
        }
        self.values = Box::new(values);
        self.with_nulls = None;
        self.string_widths = None;
        self.frames = None;
        Ok(())
    }
}

impl GroupValues for PackedGroupValues {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        self.fit(cols)?;
        self.values.intern(cols, groups)?;
        self.reserved = 0;
        if self.with_nulls.is_some() && self.wide && self.values.len() > MAX_WIDE_GROUPS {
            self.group_by_columns()?;
        }
        Ok(())
    }

    fn size_to_reserve(&self, groups: usize) -> usize {
        if self.groups_by_columns_ahead(groups) {
            // The keys by columns as they start, before their map is resized.
            let columns = GroupValuesColumn::<false>::try_new(Arc::clone(&self.schema))
                .map_or(0, |columns| columns.size());
            return columns + GroupValuesColumn::<false>::size_for_groups(groups);
        }
        self.values.size_to_reserve(groups)
    }

    fn reserve_groups(&mut self, groups: usize) {
        self.reserved = self.reserved.max(groups);
        if self.groups_by_columns_ahead(groups) {
            // group_by_columns carries over the reservation.
            let _ = self.group_by_columns();
        } else {
            self.values.reserve_groups(groups);
        }
    }

    fn size(&self) -> usize {
        self.values.size()
    }

    fn size_to_intern(&self, num_rows: usize) -> usize {
        self.values.size_to_intern(num_rows)
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.values.emit(emit_to)
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear_shrink(num_rows);
    }

    fn share_repeated(&mut self, room: &mut dyn FnMut(usize) -> bool) -> bool {
        self.values.share_repeated(room)
    }
}

impl<K: TableKey> GroupValuesPacked<K> {
    fn new(packing: KeyPacking) -> Self {
        Self {
            packing,
            map: GroupHashTable::with_capacity(0),
            len: 0,
            keys: vec![],
            batch: vec![],
            hashes: vec![],
        }
    }

    /// With few groups, a single byte of the hash often distinguishes every
    /// key. Use it to look up the group directly until a new key appears.
    /// Rebuild for each batch so emitting groups or widening keys needs no
    /// extra state.
    #[inline(never)]
    fn known_groups(&mut self, groups: &mut Vec<usize>) -> bool {
        let mut slots = [u8::MAX; 256];
        for (group, key) in self.keys.iter().enumerate() {
            let slot = &mut slots[key.hash() as u8 as usize];
            if *slot != u8::MAX {
                return false;
            }
            *slot = group as u8;
        }

        for &key in &self.batch {
            let group = slots[key.hash() as u8 as usize] as usize;
            // A new key can also hash to an occupied slot.
            if self.keys.get(group) != Some(&key) {
                // An early miss may signal a batch with many new groups.
                // Keep the usual prefetched lookups for those batches.
                if groups.is_empty() {
                    return false;
                }
                for row in groups.len()..self.batch.len() {
                    let key = self.batch[row];
                    groups.push(self.group(key, key.hash()));
                }
                return true;
            }
            groups.push(group);
        }
        true
    }

    #[inline]
    fn group(&mut self, key: K, hash: u64) -> usize {
        self.find_or_insert::<false>(key, hash)
    }

    /// During a rebuild the keys are already in group order.
    #[inline]
    fn find_or_insert<const REBUILD: bool>(&mut self, key: K, hash: u64) -> usize {
        let word = key.word(hash);
        let keys = &self.keys;
        let found = self.map.find(hash, |&(found, group)| {
            found == word && (!K::APART || keys[group as usize] == key)
        });
        match found {
            Some(&(_, group)) => group as usize,
            None => {
                let group = self.len;
                self.len += 1;
                if !REBUILD {
                    self.keys.push(key);
                }
                self.map
                    .insert(hash, (word, group as u32), |&(word, _)| K::word_hash(word));
                group
            }
        }
    }
}

/// A new packed table, before it accepts the batch that widened the keys.
trait PackedTable: GroupValues {
    fn rebuild(&mut self, columns: Vec<ArrayRef>, rows: usize) -> Result<()>;
}

impl<K: TableKey> PackedTable for GroupValuesPacked<K> {
    #[cold]
    fn rebuild(&mut self, columns: Vec<ArrayRef>, rows: usize) -> Result<()> {
        // Each old group occurs once, in group order. Pack directly into
        // the output keys and free the temporary columns before allocating
        // the map. Leave space for the batch that required wider keys.
        let capacity = columns[0].len().saturating_add(rows);
        self.keys.try_reserve_exact(capacity).map_err(|e| {
            exec_datafusion_err!("failed to reserve {capacity} packed keys: {e}")
        })?;
        self.packing.pack(&columns, &mut self.keys)?;
        drop(columns);
        self.map = GroupHashTable::with_capacity(capacity);
        for group in 0..self.keys.len() {
            let key = self.keys[group];
            if self.find_or_insert::<true>(key, key.hash()) != group {
                return internal_err!("packed groups changed index as they moved");
            }
        }
        Ok(())
    }
}

impl<K: TableKey> GroupValues for GroupValuesPacked<K> {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        self.packing.pack(cols, &mut self.batch)?;
        if self.len + self.batch.len() > u32::MAX as usize {
            return internal_err!("more than {} groups of packed keys", u32::MAX);
        }
        groups.clear();
        groups.try_reserve(self.batch.len()).map_err(|e| {
            exec_datafusion_err!("failed to reserve {} groups: {e}", self.batch.len())
        })?;
        // Clustered columns often keep the same packed key over many rows. Probe
        // across the batch before trading prefetched lookups for a scan of runs.
        let stride = self.batch.len() / 8;
        if stride >= 8
            && (0..8)
                .filter(|i| {
                    let row = i * stride;
                    self.batch[row] == self.batch[row + 1]
                })
                .count()
                >= 6
        {
            let mut row = 0;
            while row < self.batch.len() {
                let key = self.batch[row];
                let end = self.batch[row + 1..]
                    .iter()
                    .position(|&next| next != key)
                    .map_or(self.batch.len(), |n| row + 1 + n);
                let group = self.group(key, key.hash());
                groups.resize(end, group);
                row = end;
            }
        } else {
            // As the table grows, collisions in a single hash byte become
            // likely. Only try a direct lookup on batches that amortize it.
            if self.batch.len() >= 64
                && (2..=32).contains(&self.len)
                && self.known_groups(groups)
            {
                return Ok(());
            }
            if K::BITS == u32::BITS && self.map.allocated_size() <= PREFETCH_ABOVE_BYTES {
                // Only the large table uses hashes ahead of its current lookup.
                for row in 0..self.batch.len() {
                    let key = self.batch[row];
                    groups.push(self.group(key, key.hash()));
                }
                return Ok(());
            }
            self.hashes.clear();
            self.hashes.extend(self.batch.iter().map(|key| key.hash()));
            for row in 0..self.batch.len() {
                self.map.prefetch_ahead(&self.hashes, row);
                groups.push(self.group(self.batch[row], self.hashes[row]));
            }
        }
        Ok(())
    }

    fn size_to_reserve(&self, groups: usize) -> usize {
        if self.len != 0 {
            return 0;
        }
        // The first batch may widen the map even before the first insert.
        GroupHashTable::<(u64, u32)>::size_for_capacity(groups)
    }

    fn reserve_groups(&mut self, groups: usize) {
        if self.len == 0 {
            self.map = GroupHashTable::with_capacity(groups);
        }
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.map.allocated_size()
            + self.keys.allocated_size()
            + self.batch.allocated_size()
            + self.hashes.allocated_size()
    }

    fn size_to_intern(&self, num_rows: usize) -> usize {
        let groups = self.len.saturating_add(num_rows);
        // The keys apart, or those emitting places in the order of the groups.
        let keys = estimate_peak_capacity(self.keys.capacity(), groups);
        // A batch outside the current frames can replace a four-byte key
        // with an eight-byte one. The old map is released before the new
        // map is allocated at its final capacity, without intermediate growth.
        let mut map = self.map.size_to_hold(groups);
        if K::BITS == u32::BITS {
            map = map.max(GroupHashTable::<(u64, u32)>::size_for_capacity(groups));
        }
        let width = size_of::<K>().max(size_of::<u64>());
        // A compact table with inline hashing has no hash buffer to
        // reallocate. A replacement can still need one batch of hashes.
        let hashes = if K::BITS == u32::BITS && self.hashes.capacity() == 0 {
            num_rows.max(4)
        } else {
            estimate_peak_capacity(self.hashes.capacity(), num_rows)
        };
        size_of::<Self>()
            + map
            + keys * width
            + estimate_peak_capacity(self.batch.capacity(), num_rows) * width
            + hashes * size_of::<u64>()
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn len(&self) -> usize {
        self.len
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let n = match emit_to {
            EmitTo::All => self.len,
            EmitTo::First(n) => n.min(self.len),
        };
        let keys = if n == self.len {
            self.map.clear_shrink(0);
            std::mem::take(&mut self.keys)
        } else {
            let keys = split_vec_min_alloc(&mut self.keys, n);
            let n = n as u32;
            self.map.retain(
                |&(word, _)| K::word_hash(word),
                |(_, group)| match group.checked_sub(n) {
                    Some(remaining) => {
                        *group = remaining;
                        true
                    }
                    None => false,
                },
            );
            keys
        };
        self.len -= keys.len();
        self.packing.unpack(&keys)
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.map.clear_shrink(num_rows);
        self.len = 0;
        self.keys.clear();
        self.keys.shrink_to(num_rows);
        self.batch.clear();
        self.batch.shrink_to(num_rows);
        self.hashes.clear();
        self.hashes.shrink_to(num_rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Int16Array, Int32Array, Int64Array, RecordBatch};
    use arrow::datatypes::DataType;

    // Two unframed i16s fill a u32. Exercise both hash tables, their growth
    // and the group renumbering on partial output before adding a 33rd bit.
    #[test]
    fn compact_keys_widen_after_partial_output() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int16, true),
            Field::new("b", DataType::Int16, true),
        ]);
        let mut values = PackedGroupValues::try_new(&schema).unwrap();
        let mut ids = vec![];
        let count = 1 << 17;
        let initial: Vec<ArrayRef> = vec![
            Arc::new(Int16Array::from_iter_values((0..count).map(|i| i as i16))),
            Arc::new(Int16Array::from_iter_values(
                (0..count).map(|i| if i < count / 2 { i16::MIN } else { i16::MAX }),
            )),
        ];
        values.intern(&initial, &mut ids)?;
        assert!(ids.into_iter().eq(0..count));
        let wide_map = GroupHashTable::<(u64, u32)>::size_for_capacity(count);
        assert!(values.size() < wide_map);
        let first = values.emit(EmitTo::First(1))?;
        for (column, expected) in first.iter().zip(&initial) {
            assert_eq!(column, &expected.slice(0, 1));
        }

        let mut ids = vec![];
        let keys = |a: Vec<Option<i16>>, b: Vec<i16>| -> Vec<ArrayRef> {
            vec![Arc::new(Int16Array::from(a)), Arc::new(Int16Array::from(b))]
        };
        // The retained map must find prior groups and reuse the emitted key as new.
        let next = keys(
            vec![Some(1), Some(-1), Some(0)],
            vec![i16::MIN, i16::MAX, i16::MIN],
        );
        values.intern(&next, &mut ids)?;
        assert_eq!(ids, [0, count - 2, count - 1]);
        let wider = keys(vec![None, Some(0), None], vec![i16::MIN; 3]);
        let forecast = values.size_to_intern(3);
        values.intern(&wider, &mut ids)?;
        assert_eq!(ids, [count, count - 1, count]);
        assert!(values.size() <= forecast);
        values.intern(&next, &mut ids)?;
        assert_eq!(ids, [0, count - 2, count - 1]);
        let rest = values.emit(EmitTo::All)?;
        for (column, expected) in rest.iter().zip(&initial) {
            assert_eq!(
                column.slice(0, count - 1).to_data(),
                expected.slice(1, count - 1).to_data()
            );
            assert_eq!(
                column.slice(count - 1, 1).to_data(),
                expected.slice(0, 1).to_data()
            );
        }
        assert!(rest[0].is_null(count));
        Ok(())
    }

    #[test]
    fn top_bit_distinguishes_null_from_zero_after_reservation() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int16, false),
            Field::new("b", DataType::Int32, true),
        ]);
        let mut values = PackedGroupValues::try_new(&schema).unwrap();
        let mut ids = vec![];
        let groups = 1 << 16;
        let reserved = values.size_to_reserve(groups);
        let before = values.size();
        values.reserve_groups(groups);
        assert!(values.size() <= before + reserved);
        // 16 bits for a, 11 bits plus four spare for b and its null bit.
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int16Array::from(vec![
                i16::MIN,
                i16::MIN,
                i16::MAX,
                i16::MIN,
            ])),
            Arc::new(Int32Array::from(vec![None, Some(0), Some(1024), None])),
        ];
        values.intern(&cols, &mut ids)?;
        assert_eq!(ids, [0, 1, 2, 0]);
        assert!(values.size() < reserved);
        let out = values.emit(EmitTo::All)?;
        for (column, expected) in out.iter().zip(&cols) {
            assert_eq!(column, &expected.slice(0, 3));
        }
        Ok(())
    }

    /// The groups of each batch, and the values emitted first and then.
    type Grouped = (Vec<Vec<usize>>, Vec<ArrayRef>, Vec<ArrayRef>);

    /// The groups and emitted values of `batches`, by packed keys and by
    /// columns.
    fn groups_both_ways(
        schema: Arc<Schema>,
        batches: &[RecordBatch],
        emit_first: usize,
    ) -> [Grouped; 2] {
        let mut packed = packed_group_values(&schema).unwrap();
        let mut columns: Box<dyn GroupValues> =
            Box::new(GroupValuesColumn::<false>::try_new(Arc::clone(&schema)).unwrap());
        [&mut packed, &mut columns].map(|values| {
            let mut groups = vec![];
            for batch in batches {
                let mut batch_groups = vec![];
                values.intern(batch.columns(), &mut batch_groups).unwrap();
                groups.push(batch_groups);
            }
            let first = values.emit(EmitTo::First(emit_first)).unwrap();
            let rest = values.emit(EmitTo::All).unwrap();
            (groups, first, rest)
        })
    }

    /// A date and two ids of 64 bits pack into one word while their values
    /// take few bits, and group as their columns do as values outside the
    /// frames widen them, to the whole width of a column, and as nulls come.
    #[test]
    fn framed_keys_group_rows_as_their_columns_do() {
        use arrow::array::Date32Array;
        let schema = Arc::new(Schema::new(vec![
            Field::new("day", DataType::Date32, true),
            Field::new("asset", DataType::Int64, true),
            Field::new("vuln", DataType::Int64, false),
        ]));
        let batch = |day: Vec<Option<i32>>, asset: Vec<Option<i64>>, vuln: Vec<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Date32Array::from(day)),
                    Arc::new(Int64Array::from(asset)),
                    Arc::new(Int64Array::from(vuln)),
                ],
            )
            .unwrap()
        };
        let small = |offset: i64| {
            batch(
                (0..64).map(|i| Some(20_400 + (i % 13))).collect(),
                (0..64)
                    .map(|i| Some(100_000_000 + offset + i % 9))
                    .collect(),
                (0..64).map(|i| 40_000 + i % 5).collect(),
            )
        };
        let mut packed = PackedGroupValues::try_new(&schema).unwrap();
        packed.intern(small(0).columns(), &mut vec![]).unwrap();
        assert!(!packed.wide);
        assert!(packed.frames.as_ref().unwrap().iter().all(Option::is_some));

        let batches = [
            small(0),
            small(3),
            // Below the frames, then far above them.
            small(-1_000_000),
            batch(
                vec![Some(-1), Some(i32::MAX), Some(20_401)],
                vec![Some(i64::MIN), Some(i64::MAX), Some(100_000_001)],
                vec![i64::MAX, -7, 40_001],
            ),
            batch(
                vec![None, Some(20_400), None],
                vec![Some(100_000_000), None, None],
                vec![40_000, 40_000, 40_000],
            ),
            small(0),
        ];
        let [packed, columns] = groups_both_ways(Arc::clone(&schema), &batches, 7);
        assert_eq!(packed.0, columns.0);
        for (packed, columns) in packed
            .1
            .iter()
            .chain(&packed.2)
            .zip(columns.1.iter().chain(&columns.2))
        {
            assert_eq!(packed.to_data(), columns.to_data());
        }
    }

    /// Rows one at a time whose first values are zero, as a table of a few
    /// inserted rows gives them: the frames widen from zero and keep it.
    #[test]
    fn framed_keys_widen_from_a_first_zero() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("col1", DataType::Int32, true),
            Field::new("col2", DataType::Int32, true),
            Field::new("col0", DataType::Int32, true),
        ]));
        let rows = [
            (0, 38, 83),
            (0, 79, 26),
            (81, 24, 43),
            (0, 38, 83),
            (-5, 0, 0),
        ];
        let batches: Vec<_> = rows
            .iter()
            .map(|&(a, b, c)| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int32Array::from(vec![a])),
                        Arc::new(Int32Array::from(vec![b])),
                        Arc::new(Int32Array::from(vec![c])),
                    ],
                )
                .unwrap()
            })
            .collect();
        let [packed, columns] = groups_both_ways(Arc::clone(&schema), &batches, 2);
        assert_eq!(packed.0, columns.0);
        for (packed, columns) in packed
            .1
            .iter()
            .chain(&packed.2)
            .zip(columns.1.iter().chain(&columns.2))
        {
            assert_eq!(packed.to_data(), columns.to_data());
        }
    }

    #[test]
    fn packed_keys_group_rows_as_their_columns_do() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int16, true),
        ]));
        let batch = |a: Vec<Option<i32>>, b: Vec<Option<i16>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(a)), Arc::new(Int16Array::from(b))],
            )
            .unwrap()
        };
        let batches = [
            batch(
                vec![Some(1), None, Some(1), Some(-1), Some(0), None],
                vec![Some(2), Some(2), Some(2), None, Some(0), None],
            ),
            batch(
                (0..1031).map(|row| Some((row / 83) % 7 - 3)).collect(),
                (0..1031)
                    .map(|row| (row / 83 % 3 != 0).then_some(-2))
                    .collect(),
            ),
            batch(
                (0..1000).map(|row| Some(row % 7 - 3)).collect(),
                (0..1000)
                    .map(|row| (row % 5 != 0).then_some(row as i16 % 3))
                    .collect(),
            ),
        ];
        let [packed, columns] = groups_both_ways(Arc::clone(&schema), &batches, 3);
        assert_eq!(packed.0, columns.0);
        for (packed, columns) in packed
            .1
            .iter()
            .chain(&packed.2)
            .zip(columns.1.iter().chain(&columns.2))
        {
            assert_eq!(packed.to_data(), columns.to_data());
        }
    }

    /// Asserts that `batches` group by packed keys as by columns.
    fn assert_groups_as_columns(
        schema: Arc<Schema>,
        batches: &[RecordBatch],
        emit_first: usize,
    ) {
        let [packed, columns] = groups_both_ways(schema, batches, emit_first);
        assert_eq!(packed.0, columns.0);
        for (packed, columns) in packed
            .1
            .iter()
            .chain(&packed.2)
            .zip(columns.1.iter().chain(&columns.2))
        {
            assert_eq!(packed.to_data(), columns.to_data());
        }
    }

    #[test]
    fn repeated_keys_and_late_groups_keep_their_indices() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, true),
        ]));
        let batch = |last: i32, nullable: bool| {
            let x = Int32Array::from_iter_values(
                (0..257).map(|i| if i == 256 { last } else { i % 3 }),
            );
            let y = Int32Array::from_iter(
                (0..257).map(|i| (!nullable || i % 5 != 0).then_some(i % 2)),
            );
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(x), Arc::new(y)])
                .unwrap()
        };
        let batches = [
            batch(1, false),
            batch(2, false),
            batch(3, false),
            batch(3, true),
            batch(1, true),
            batch(i32::MAX, true),
        ];
        assert_groups_as_columns(schema, &batches, 3);
    }

    #[test]
    fn short_strings_group_as_their_columns_do() {
        use arrow::array::{BinaryViewArray, StringViewArray};
        let schema = Arc::new(Schema::new(vec![
            Field::new("flag", DataType::Utf8View, true),
            Field::new("status", DataType::BinaryView, false),
        ]));
        let batch = |flag: Vec<Option<&str>>, status: Vec<&[u8]>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(flag)),
                    Arc::new(BinaryViewArray::from(status)),
                ],
            )
            .unwrap()
        };
        let flags = ["A", "N", "R", "", "TRUCK", "REG AIR", "\u{e9}t\u{e9}"];
        let statuses: [&[u8]; 3] = [b"F", b"O", b"1234567"];
        let short = [
            batch(
                vec![Some("A"), None, Some("A"), Some(""), Some("N"), None],
                vec![b"F", b"F", b"F", b"", b"O\0", b"O"],
            ),
            batch(
                (0..1000)
                    .map(|row| (row % 9 != 0).then_some(flags[row % 7]))
                    .collect(),
                (0..1000).map(|row| statuses[row % 3]).collect(),
            ),
        ];
        assert_groups_as_columns(Arc::clone(&schema), &short, 3);

        // A string longer than a key holds moves the groups by columns, which
        // keep their numbers.
        let mut batches = short.to_vec();
        batches.push(batch(
            vec![
                Some("A"),
                Some("a string of more than seven bytes"),
                Some("N"),
            ],
            vec![b"F", b"O", b"12345678"],
        ));
        batches.push(short[1].clone());
        assert_groups_as_columns(Arc::clone(&schema), &batches, 5);
    }

    #[test]
    fn keys_past_64_bits_group_as_128_bit_keys() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let a: Vec<_> = (0..3000)
            .map(|row| (row % 11 != 0).then_some(i64::MIN + row % 97))
            .collect();
        let b: Vec<_> = (0..3000).map(|row| Some(-(row % 13))).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(a)), Arc::new(Int32Array::from(b))],
        )
        .unwrap();
        let [packed, columns] = groups_both_ways(schema, &[batch], 10);
        assert_eq!(packed.0, columns.0);
        assert!(packed.1[0].len() == 10 && packed.2[0].len() > 900);
        for (packed, columns) in packed
            .1
            .iter()
            .chain(&packed.2)
            .zip(columns.1.iter().chain(&columns.2))
        {
            assert_eq!(packed.to_data(), columns.to_data());
        }
    }

    #[test]
    fn packed_decimals_keep_groups_when_nulls_require_columns() -> Result<()> {
        use arrow::array::{Decimal32Array, Decimal64Array};

        let cases: Vec<(ArrayRef, ArrayRef)> = vec![
            (
                Arc::new(
                    Decimal32Array::from(vec![Some(1), Some(2), None, Some(1), None])
                        .with_precision_and_scale(2, -119)?,
                ),
                Arc::new(Int64Array::from(vec![7; 5])),
            ),
            (
                Arc::new(
                    Decimal64Array::from(vec![Some(1), Some(2), None, Some(1), None])
                        .with_precision_and_scale(3, -12)?,
                ),
                Arc::new(Int32Array::from(vec![7; 5])),
            ),
        ];
        let mut failures = vec![];
        for (decimal, integer) in cases {
            let columns = vec![decimal, integer, Arc::new(Int32Array::from(vec![3; 5]))];
            let schema = Schema::new(
                columns
                    .iter()
                    .enumerate()
                    .map(|(index, array)| {
                        Field::new(format!("key{index}"), array.data_type().clone(), true)
                    })
                    .collect::<Vec<_>>(),
            );
            let mut values = packed_group_values(&schema).unwrap();
            let mut groups = vec![];
            let first = columns
                .iter()
                .map(|column| column.slice(0, 2))
                .collect::<Vec<_>>();
            values.intern(&first, &mut groups)?;
            assert_eq!(groups, vec![0, 1]);
            let second = columns
                .iter()
                .map(|column| column.slice(2, 3))
                .collect::<Vec<_>>();
            if let Err(error) = values.intern(&second, &mut groups) {
                failures.push(error);
                continue;
            }
            assert_eq!(groups, vec![2, 0, 2]);
            let output = values.emit(EmitTo::All)?;
            for (actual, expected) in output.iter().zip(columns) {
                assert_eq!(actual.to_data(), expected.slice(0, 3).to_data());
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
        Ok(())
    }

    #[test]
    fn a_first_null_moves_the_groups_and_keeps_their_indices() {
        // Two 32-bit keys pack 64 bits until a null, then 65 and 66; two 64-bit
        // keys pack 128 bits until a null, past which they do not pack.
        for (a_type, b_type) in [
            (DataType::Int32, DataType::Int32),
            (DataType::Int64, DataType::UInt64),
        ] {
            let schema = Arc::new(Schema::new(vec![
                Field::new("a", a_type.clone(), true),
                Field::new("b", b_type.clone(), true),
            ]));
            let batch = |a: Vec<Option<i64>>, b: Vec<Option<u64>>| {
                let a: ArrayRef = Arc::new(Int64Array::from(a));
                let b: ArrayRef = Arc::new(arrow::array::UInt64Array::from(b));
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        arrow::compute::cast(&a, &a_type).unwrap(),
                        arrow::compute::cast(&b, &b_type).unwrap(),
                    ],
                )
                .unwrap()
            };
            let rows = 0..500;
            let batches = [
                batch(
                    rows.clone().map(|row| Some(row % 5 - 2)).collect(),
                    rows.clone().map(|row| Some(row as u64 % 3)).collect(),
                ),
                batch(
                    rows.clone()
                        .map(|row| (row % 4 != 0).then_some(row % 7 - 3))
                        .collect(),
                    rows.clone().map(|row| Some(row as u64 % 3)).collect(),
                ),
                batch(
                    rows.clone().map(|row| Some(row % 5 - 2)).collect(),
                    rows.map(|row| (row % 6 != 0).then_some(row as u64 % 4))
                        .collect(),
                ),
            ];
            let [packed, columns] = groups_both_ways(Arc::clone(&schema), &batches, 4);
            assert_eq!(packed.0, columns.0);
            for (packed, columns) in packed
                .1
                .iter()
                .chain(&packed.2)
                .zip(columns.1.iter().chain(&columns.2))
            {
                assert_eq!(packed.to_data(), columns.to_data());
            }
        }
    }

    #[test]
    fn wide_keys_of_many_groups_move_to_columns_and_keep_their_groups() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let batch = |rows: std::ops::Range<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(
                        rows.clone().map(|row| row * 7),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        rows.map(|row| (row % 3) as i32),
                    )),
                ],
            )
            .unwrap()
        };
        let many = MAX_WIDE_GROUPS as i64 + 100;
        let batches = [batch(0..1000), batch(1000..many), batch(0..many + 10)];
        let [packed, columns] = groups_both_ways(Arc::clone(&schema), &batches, 5);
        assert_eq!(packed.0, columns.0);
        for (packed, columns) in packed
            .1
            .iter()
            .chain(&packed.2)
            .zip(columns.1.iter().chain(&columns.2))
        {
            assert_eq!(packed.to_data(), columns.to_data());
        }
    }

    /// Rows that differ share a hash where one has a null and the other its
    /// value: (a, 1, NULL) and (a, NULL, 1). Their groups keep their indices
    /// as the wide keys of many groups move to columns, which number the
    /// groups they intern otherwise.
    #[test]
    fn groups_that_share_hashes_keep_their_indices_as_they_move_to_columns() {
        use arrow::array::{Int8Array, UInt32Array};
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int8, true),
            Field::new("c", DataType::Int8, true),
        ]));
        // The values of `a` take its 64 bits, so the keys take more.
        let rows = 4 * MAX_WIDE_GROUPS;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |values: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) % values
        };
        let mut small = |values: u64| {
            let value = next(values + 1);
            (value < values).then_some(value as i8)
        };
        let a = (0..rows).map(|row| [i64::MIN, -1, 0, i64::MAX][row % 4]);
        let b = (0..rows).map(|_| small(40)).collect::<Vec<_>>();
        let c = (0..rows).map(|_| small(40)).collect::<Vec<_>>();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(a)),
            Arc::new(Int8Array::from(b)),
            Arc::new(Int8Array::from(c)),
        ];
        for batch in [rows, 1000] {
            let mut values = PackedGroupValues::try_new(&schema).unwrap();
            let mut groups = vec![];
            for from in (0..rows).step_by(batch) {
                let part = cols
                    .iter()
                    .map(|col| col.slice(from, batch.min(rows - from)))
                    .collect::<Vec<_>>();
                let mut part_groups = vec![];
                values.intern(&part, &mut part_groups).unwrap();
                groups.extend(part_groups.into_iter().map(|group| group as u32));
            }
            assert!(values.len() > MAX_WIDE_GROUPS);
            assert!(values.with_nulls.is_none(), "the groups moved to columns");
            // Each row's group is the one of its values.
            let groups = UInt32Array::from(groups);
            for (emitted, col) in values.emit(EmitTo::All).unwrap().iter().zip(&cols) {
                let of_rows = arrow::compute::take(emitted, &groups, None).unwrap();
                assert_eq!(&of_rows, col, "rows by {batch}");
            }
        }
    }

    fn assert_narrow_decimal_fallback(data_type: DataType, overflow_null_bits: bool) {
        use arrow::array::{Decimal32Array, Decimal64Array};

        let narrow = matches!(data_type, DataType::Decimal32(_, _));
        let mut fields = vec![
            Field::new("decimal", data_type.clone(), true),
            Field::new("long", DataType::Int64, false),
        ];
        if narrow {
            fields.push(Field::new("int", DataType::Int32, false));
        }
        let schema = Arc::new(Schema::new(fields));
        let with_nulls = vec![false; schema.fields().len()];
        let widths = vec![0; with_nulls.len()];
        // Keys of whole values, without frames.
        let frames = vec![None; with_nulls.len()];
        let (values, wide) =
            packed_values(&schema, &with_nulls, &widths, &frames).unwrap();
        assert!(wide);
        let mut values = PackedGroupValues {
            schema,
            with_nulls: Some(with_nulls),
            wide,
            string_widths: None,
            frames: None,
            reserved: 0,
            values,
        };
        let columns = |decimals: Vec<Option<i64>>, ids: Vec<i64>| {
            let len = decimals.len();
            let decimal: ArrayRef = match data_type {
                DataType::Decimal32(precision, scale) => Arc::new(
                    Decimal32Array::from(
                        decimals
                            .into_iter()
                            .map(|v| v.map(|v| v as i32))
                            .collect::<Vec<_>>(),
                    )
                    .with_precision_and_scale(precision, scale)
                    .unwrap(),
                ),
                DataType::Decimal64(precision, scale) => Arc::new(
                    Decimal64Array::from(decimals)
                        .with_precision_and_scale(precision, scale)
                        .unwrap(),
                ),
                _ => unreachable!(),
            };
            let mut columns = vec![decimal, Arc::new(Int64Array::from(ids)) as ArrayRef];
            if narrow {
                columns.push(Arc::new(Int32Array::from(vec![8; len])));
            }
            columns
        };
        let boundary = MAX_WIDE_GROUPS as i64;
        let (first, first_groups, second, second_groups, expected) = if overflow_null_bits
        {
            (
                columns(vec![Some(1), Some(2), Some(1)], vec![7; 3]),
                vec![0, 1, 0],
                columns(vec![Some(2), None, Some(1), None], vec![7; 4]),
                vec![1, 2, 0, 2],
                columns(vec![Some(1), Some(2), None], vec![7; 3]),
            )
        } else {
            (
                columns(vec![Some(1); MAX_WIDE_GROUPS], (0..boundary).collect()),
                (0..MAX_WIDE_GROUPS).collect(),
                columns(vec![Some(1); 3], vec![boundary - 1, boundary, 0]),
                vec![MAX_WIDE_GROUPS - 1, MAX_WIDE_GROUPS, 0],
                columns(vec![Some(1); MAX_WIDE_GROUPS + 1], (0..=boundary).collect()),
            )
        };
        let mut groups = vec![];
        values.intern(&first, &mut groups).unwrap();
        assert_eq!(groups, first_groups);
        assert!(values.with_nulls.is_some());
        values.intern(&second, &mut groups).unwrap();
        assert_eq!(groups, second_groups);
        assert!(values.with_nulls.is_none());
        values.intern(&first, &mut groups).unwrap();
        assert_eq!(groups, first_groups);
        let first_emitted = values.emit(EmitTo::First(1)).unwrap();
        let remaining = values.emit(EmitTo::All).unwrap();
        for ((first, rest), expected) in
            first_emitted.iter().zip(&remaining).zip(&expected)
        {
            assert_eq!(first.to_data(), expected.slice(0, 1).to_data());
            assert_eq!(
                rest.to_data(),
                expected.slice(1, expected.len() - 1).to_data()
            );
        }
    }

    #[test]
    fn decimal32_null_bits_overflow_packed_keys() {
        assert_narrow_decimal_fallback(DataType::Decimal32(1, -22), true);
        assert_narrow_decimal_fallback(DataType::Decimal32(9, 2), true);
    }

    #[test]
    fn decimal64_null_bits_overflow_packed_keys() {
        assert_narrow_decimal_fallback(DataType::Decimal64(1, -22), true);
        assert_narrow_decimal_fallback(DataType::Decimal64(18, 2), true);
    }

    #[test]
    fn decimal32_wide_groups_overflow_packed_keys() {
        assert_narrow_decimal_fallback(DataType::Decimal32(1, -22), false);
        assert_narrow_decimal_fallback(DataType::Decimal32(9, 2), false);
    }

    #[test]
    fn decimal64_wide_groups_overflow_packed_keys() {
        assert_narrow_decimal_fallback(DataType::Decimal64(1, -22), false);
        assert_narrow_decimal_fallback(DataType::Decimal64(18, 2), false);
    }

    #[test]
    fn single_floats_or_wide_columns_do_not_pack() {
        let one = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        assert!(packed_group_values(&one).is_none());
        let float = Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Float32, true),
        ]);
        assert!(packed_group_values(&float).is_none());
    }
}
