// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow_schema::DataType;
use num_traits::AsPrimitive;
use std::hint::select_unpredictable;
use std::mem::size_of;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::joins::chain::traverse_chain;
use crate::joins::join_hash_map::ProbeOffset;
use crate::joins::join_hash_map::ProbeOffset::{AtRow, MidChain};
use crate::joins::join_hash_table::{assume_init, uninit_vec, zeroed};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, PrimitiveArray};
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::ArrowNumericType;
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, internal_err};

/// A macro to downcast only supported integer types (up to 64-bit) and invoke a generic function.
///
/// Usage: `downcast_supported_integer!(data_type => (Method, arg1, arg2, ...))`
///
/// The `Method` must be an associated method of [`ArrayMap`] that is generic over
/// `<T: ArrowNumericType>` and allow `T::Native: AsPrimitive<u64>`.
macro_rules! downcast_supported_integer {
    ($DATA_TYPE:expr => ($METHOD:ident $(, $ARGS:expr)*)) => {
        match $DATA_TYPE {
            arrow::datatypes::DataType::Int8 => ArrayMap::$METHOD::<arrow::datatypes::Int8Type>($($ARGS),*),
            arrow::datatypes::DataType::Int16 => ArrayMap::$METHOD::<arrow::datatypes::Int16Type>($($ARGS),*),
            arrow::datatypes::DataType::Int32 => ArrayMap::$METHOD::<arrow::datatypes::Int32Type>($($ARGS),*),
            arrow::datatypes::DataType::Int64 => ArrayMap::$METHOD::<arrow::datatypes::Int64Type>($($ARGS),*),
            arrow::datatypes::DataType::UInt8 => ArrayMap::$METHOD::<arrow::datatypes::UInt8Type>($($ARGS),*),
            arrow::datatypes::DataType::UInt16 => ArrayMap::$METHOD::<arrow::datatypes::UInt16Type>($($ARGS),*),
            arrow::datatypes::DataType::UInt32 => ArrayMap::$METHOD::<arrow::datatypes::UInt32Type>($($ARGS),*),
            arrow::datatypes::DataType::UInt64 => ArrayMap::$METHOD::<arrow::datatypes::UInt64Type>($($ARGS),*),
            _ => {
                return internal_err!(
                    "Unsupported type for ArrayMap: {:?}",
                    $DATA_TYPE
                );
            }
        }
    };
}

/// A dense map for single-column integer join keys within a limited range.
///
/// Maps join keys to build-side indices using direct array indexing:
/// `data[val - min_val_in_build_side] -> val_idx_in_build_side + 1`.
///
/// NULL values are ignored on both the build side and the probe side.
///
/// # Handling Negative Numbers with `wrapping_sub`
///
/// This implementation supports signed integer ranges (e.g., `[-5, 5]`) efficiently by
/// treating them as `u64` (Two's Complement) and relying on the bitwise properties of
/// wrapping arithmetic (`wrapping_sub`).
///
/// In Two's Complement representation, `a_signed - b_signed` produces the same bit pattern
/// as `a_unsigned.wrapping_sub(b_unsigned)` (modulo 2^N). This allows us to perform
/// range calculations and zero-based index mapping uniformly for both signed and unsigned
/// types without branching.
///
/// ## Examples
///
/// Consider an `Int64` range `[-5, 5]`.
/// * `min_val (-5)` casts to `u64`: `...11111011` (`u64::MAX - 4`)
/// * `max_val (5)` casts to `u64`: `...00000101` (`5`)
///
/// **1. Range Calculation**
///
/// ```text
/// In modular arithmetic, this is equivalent to:
///   (5 - (2^64 - 5)) mod 2^64
/// = (5 - 2^64 + 5) mod 2^64
/// = (10 - 2^64) mod 2^64
/// = 10
///
/// ```
/// The resulting `range` (10) correctly represents the size of the interval `[-5, 5]`.
///
/// **2. Index Lookup (in `get_matched_indices_with_limit_offset`)**
///
/// For a probe value of `0` (which is stored as `0u64`):
/// ```text
/// In modular arithmetic, this is equivalent to:
///   (0 - (2^64 - 5)) mod 2^64
/// = (-2^64 + 5) mod 2^64
/// = 5
/// ```
/// This correctly maps `-5` to index `0`, `0` to index `5`, etc.
#[derive(Debug, PartialEq)]
pub struct ArrayMap {
    // data[probSideVal-offset] -> valIdxInBuildSide + 1; 0 for absent. One more entry at the
    // end is always 0, for keys out of range.
    data: Vec<u32>,
    // min val in buildSide
    offset: u64,
    // next[buildSideIdx] -> next matching valIdxInBuildSide + 1; 0 for end of chain.
    // If next is empty, it means there are no duplicate keys (no conflicts).
    // It uses the same chain-based conflict resolution as [`JoinHashMapType`].
    next: Vec<u32>,
    num_of_distinct_key: usize,
    present: PresentKeys,
}

/// Which entries of a large [`ArrayMap::data`] hold a row, one bit each, for
/// [`ArrayMap::contain_keys`]. The table is 32 times the size, and takes a cache miss per key
/// where this still fits the cache.
#[derive(Debug, Default)]
struct PresentKeys {
    /// The rows checked so far.
    checked: AtomicUsize,
    bits: OnceLock<Box<[u64]>>,
}

/// They follow from [`ArrayMap::data`], so maps are equal whether or not they have them yet.
impl PartialEq for PresentKeys {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The fewest entries of [`ArrayMap::data`] from which [`PresentKeys`] pays: 256 KiB of them.
const PRESENT_KEYS_MIN_ENTRIES: usize = 1 << 16;

/// The rows whose matches [`ArrayMap::lookup_single_matches`] looks up at once.
const LOOKUP_ROWS: usize = 1024;

/// The fewest rows whose array map is filled on several threads. One thread fills a
/// smaller map in about a millisecond, and listing its rows by slice costs as much as the
/// threads save, more when its keys are sorted or crowd one part of their range.
pub(crate) const PARALLEL_FILL_MIN_ROWS: usize = 1 << 20;

/// The fewest rows each thread of a parallel fill takes.
pub(crate) const PARALLEL_FILL_ROWS_PER_THREAD: usize = 1 << 17;

/// The links of rows to the rows they are chained to, as `(row, next)`, by range of rows.
type ByRange = Vec<Vec<(u32, u32)>>;

impl ArrayMap {
    pub fn is_supported_type(data_type: &DataType) -> bool {
        matches!(
            data_type,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
        )
    }

    pub(crate) fn key_to_u64(v: &ScalarValue) -> Option<u64> {
        match v {
            ScalarValue::Int8(Some(v)) => Some(*v as u64),
            ScalarValue::Int16(Some(v)) => Some(*v as u64),
            ScalarValue::Int32(Some(v)) => Some(*v as u64),
            ScalarValue::Int64(Some(v)) => Some(*v as u64),
            ScalarValue::UInt8(Some(v)) => Some(*v as u64),
            ScalarValue::UInt16(Some(v)) => Some(*v as u64),
            ScalarValue::UInt32(Some(v)) => Some(*v as u64),
            ScalarValue::UInt64(Some(v)) => Some(*v),
            _ => None,
        }
    }

    /// Estimates the maximum memory usage for an `ArrayMap` with the given parameters.
    ///
    pub fn estimate_memory_size(min_val: u64, max_val: u64, num_rows: usize) -> usize {
        let range = Self::calculate_range(min_val, max_val);
        if range >= usize::MAX as u64 {
            return usize::MAX;
        }
        let size = (range + 1) as usize;
        size.saturating_add(1)
            .saturating_mul(size_of::<u32>())
            .saturating_add(num_rows.saturating_mul(size_of::<u32>()))
            .saturating_add(Self::present_keys_size(size))
    }

    /// The bytes of [`PresentKeys`] for a range of `size` keys.
    fn present_keys_size(size: usize) -> usize {
        match size >= PRESENT_KEYS_MIN_ENTRIES {
            true => (size / 64 + 1) * size_of::<u64>(),
            false => 0,
        }
    }

    /// The number of keys in range.
    #[inline]
    fn range_len(&self) -> usize {
        self.data.len() - 1
    }

    pub fn calculate_range(min_val: u64, max_val: u64) -> u64 {
        max_val.wrapping_sub(min_val)
    }

    #[inline]
    fn key_to_index(key: u64, offset: u64, data_len: usize) -> Option<usize> {
        let idx = key.wrapping_sub(offset);
        if idx < data_len as u64 {
            Some(idx as usize)
        } else {
            None
        }
    }

    /// Creates a new [`ArrayMap`] from the given array of join keys.
    ///
    /// Note: This function processes only the non-null values in the input `array`,
    /// ignoring any rows where the key is `NULL`.
    ///
    pub(crate) fn try_new(array: &ArrayRef, min_val: u64, max_val: u64) -> Result<Self> {
        let range = Self::calculate_range(min_val, max_val);
        if range >= usize::MAX as u64 {
            return internal_err!("ArrayMap key range is too large to be allocated.");
        }
        let size = (range + 1) as usize;

        let mut data: Vec<u32> = vec![0; size + 1];
        let mut next: Vec<u32> = vec![];
        let mut num_of_distinct_key = 0;

        downcast_supported_integer!(
            array.data_type() => (
                fill_data,
                array,
                min_val,
                &mut data[..size],
                &mut next,
                &mut num_of_distinct_key
            )
        )?;

        Ok(Self {
            data,
            offset: min_val,
            next,
            num_of_distinct_key,
            present: PresentKeys::default(),
        })
    }

    /// The map of the keys of `arrays`, numbered as their concatenation numbers them (first
    /// array first), filled on up to `threads` threads: the map that [`Self::try_new`] builds
    /// from that concatenation, with each key's rows chained in the same order.
    ///
    /// Threads first list the rows of runs of the arrays by the slice of `data` that their key
    /// falls in, then fill the slices at once, one thread each. A row's key is in one slice
    /// only, so the threads write disjoint parts of `data` and of `next`.
    pub(crate) fn try_new_parallel(
        arrays: &[ArrayRef],
        min_val: u64,
        max_val: u64,
        threads: usize,
    ) -> Result<Self> {
        let range = Self::calculate_range(min_val, max_val);
        if range >= usize::MAX as u64 {
            return internal_err!("ArrayMap key range is too large to be allocated.");
        }
        let Some(first) = arrays.first() else {
            return Ok(Self {
                data: vec![0; (range + 2) as usize],
                offset: min_val,
                next: vec![],
                num_of_distinct_key: 0,
                present: PresentKeys::default(),
            });
        };
        downcast_supported_integer!(
            first.data_type() => (
                fill_data_parallel,
                arrays,
                min_val,
                (range + 1) as usize,
                threads.max(1)
            )
        )
    }

    fn fill_data_parallel<T: ArrowNumericType>(
        arrays: &[ArrayRef],
        offset_val: u64,
        size: usize,
        threads: usize,
    ) -> Result<Self>
    where
        T::Native: AsPrimitive<u64>,
    {
        let rows: usize = arrays.iter().map(|array| array.len()).sum();
        let slice_len = size.div_ceil(threads.min(size).max(1));
        let slices = size.div_ceil(slice_len);
        // Each run's rows with their key's index in `data`, by slice, in row order.
        let listed: Vec<Vec<Vec<(u32, u32)>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = array_runs(arrays, threads)
                .into_iter()
                .map(|run| {
                    scope.spawn(move || -> Result<Vec<Vec<(u32, u32)>>> {
                        let mut by_slice = vec![Vec::new(); slices];
                        for (first, array) in run {
                            for (i, val) in array.as_primitive::<T>().iter().enumerate() {
                                let Some(val) = val else { continue };
                                let key: u64 = val.as_();
                                let Some(idx) = Self::key_to_index(key, offset_val, size)
                                else {
                                    return internal_err!(
                                        "failed build Array idx >= data.len()"
                                    );
                                };
                                by_slice[idx / slice_len]
                                    .push(((first + i) as u32, idx as u32));
                            }
                        }
                        Ok(by_slice)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("listing array map keys panicked"))
                .collect::<Result<Vec<_>>>()
        })?;
        let listed_rows: usize =
            listed.iter().flat_map(|run| run.iter().map(Vec::len)).sum();

        // Each thread writes only memory of its own, which it zeroes first: a slice its part of
        // `data`, and then a range of rows their links, which the slices set aside by range as
        // they chain rows. Rows of one range have keys in every slice, so slices that set their
        // links in place would share every line of them.
        let range_shift = rows
            .div_ceil(threads.max(1))
            .max(1)
            .next_power_of_two()
            .trailing_zeros();
        let ranges = rows.div_ceil(1 << range_shift);
        let mut data = uninit_vec::<u32>(size + 1);
        data[size].write(0);
        let filled: Vec<(usize, ByRange)> = std::thread::scope(|scope| {
            let listed = &listed;
            let handles: Vec<_> = data[..size]
                .chunks_mut(slice_len)
                .enumerate()
                .map(|(slice, part)| {
                    scope.spawn(move || {
                        // SAFETY: a zero entry holds no row.
                        let part = unsafe { zeroed(part) };
                        let base = slice * slice_len;
                        let mut distinct = 0;
                        let mut links: ByRange = vec![vec![]; ranges];
                        // Last row first, as `fill_data` does, so that chains keep row order.
                        for run in listed.iter().rev() {
                            for &(row, idx) in run[slice].iter().rev() {
                                let local = idx as usize - base;
                                if part[local] != 0 {
                                    links[(row >> range_shift) as usize]
                                        .push((row, part[local]));
                                } else {
                                    distinct += 1;
                                }
                                part[local] = row + 1;
                            }
                        }
                        (distinct, links)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("filling an array map panicked"))
                .collect()
        });
        // SAFETY: the last entry is written above, and the slices zeroed all others before
        // filling them.
        let data = unsafe { assume_init(data) };
        let distinct: usize = filled.iter().map(|(distinct, _)| distinct).sum();
        // As `fill_data` leaves it, `next` is empty when no key repeats.
        let next = if distinct == listed_rows {
            vec![]
        } else {
            let mut next = uninit_vec::<u32>(rows);
            std::thread::scope(|scope| {
                for (range, next) in next.chunks_mut(1 << range_shift).enumerate() {
                    let filled = &filled;
                    scope.spawn(move || {
                        // SAFETY: a zero link ends a chain.
                        let next = unsafe { zeroed(next) };
                        let first_row = range << range_shift;
                        for (_, links) in filled {
                            for &(row, first) in &links[range] {
                                next[row as usize - first_row] = first;
                            }
                        }
                    });
                }
            });
            // SAFETY: the ranges zeroed all of `next` before linking rows.
            unsafe { assume_init(next) }
        };
        Ok(Self {
            data,
            offset: offset_val,
            next,
            num_of_distinct_key: distinct,
            present: PresentKeys::default(),
        })
    }

    fn fill_data<T: ArrowNumericType>(
        array: &ArrayRef,
        offset_val: u64,
        data: &mut [u32],
        next: &mut Vec<u32>,
        num_of_distinct_key: &mut usize,
    ) -> Result<()>
    where
        T::Native: AsPrimitive<u64>,
    {
        let arr = array.as_primitive::<T>();
        // Iterate in reverse to maintain FIFO order when there are duplicate keys.
        for (i, val) in arr.iter().enumerate().rev() {
            if let Some(val) = val {
                let key: u64 = val.as_();
                let Some(idx) = Self::key_to_index(key, offset_val, data.len()) else {
                    return internal_err!("failed build Array idx >= data.len()");
                };

                if data[idx] != 0 {
                    if next.is_empty() {
                        *next = vec![0; array.len()]
                    }
                    next[i] = data[idx]
                } else {
                    *num_of_distinct_key += 1;
                }
                data[idx] = (i) as u32 + 1;
            }
        }
        Ok(())
    }

    pub fn num_of_distinct_key(&self) -> usize {
        self.num_of_distinct_key
    }

    /// Without links to follow, each matching probe has exactly one hit.
    pub(super) fn has_unique_keys(&self) -> bool {
        self.next.is_empty()
    }

    /// One build row of each distinct key.
    pub fn first_rows(&self) -> Vec<u64> {
        self.data
            .iter()
            .filter(|&&index| index != 0)
            .map(|&index| u64::from(index) - 1)
            .collect()
    }

    /// Returns the memory usage of this [`ArrayMap`] in bytes.
    pub fn size(&self) -> usize {
        self.data.capacity() * size_of::<u32>()
            + self.next.capacity() * size_of::<u32>()
            // Set aside from the start, as the keys are only collected while probing.
            + Self::present_keys_size(self.range_len())
    }

    pub fn get_matched_indices_with_limit_offset(
        &self,
        prob_side_keys: &[ArrayRef],
        limit: usize,
        current_offset: ProbeOffset,
        existence_only: bool,
        probe_indices: &mut Vec<u32>,
        build_indices: &mut Vec<u64>,
    ) -> Result<Option<ProbeOffset>> {
        if prob_side_keys.len() != 1 {
            return internal_err!(
                "ArrayMap expects 1 join key, but got {}",
                prob_side_keys.len()
            );
        }
        let array = &prob_side_keys[0];

        downcast_supported_integer!(
            array.data_type() => (
                lookup_and_get_indices,
                self,
                array,
                limit,
                current_offset,
                existence_only,
                probe_indices,
                build_indices
            )
        )
    }

    /// The entry of `data` for `key` (a raw probe value cast to `u64`), that of the keys out of
    /// range if it is one, without a branch that depends on the key.
    #[inline]
    fn entry(&self, key: u64) -> usize {
        let past_range = self.range_len() as u64;
        let idx = key.wrapping_sub(self.offset);
        select_unpredictable(idx < past_range, idx, past_range) as usize
    }

    /// Looks up `key` in the build side, returning the 1-based build-side slot if the key maps
    /// to a non-empty bucket, or zero otherwise.
    #[inline]
    fn value_or_zero(&self, key: u64) -> u32 {
        // SAFETY: an entry is at most `range_len`, the index of the last one.
        unsafe { *self.data.get_unchecked(self.entry(key)) }
    }

    fn lookup_and_get_indices<T: ArrowNumericType>(
        &self,
        array: &ArrayRef,
        limit: usize,
        current_offset: ProbeOffset,
        existence_only: bool,
        probe_indices: &mut Vec<u32>,
        build_indices: &mut Vec<u64>,
    ) -> Result<Option<ProbeOffset>>
    where
        T::Native: Copy + AsPrimitive<u64>,
    {
        probe_indices.clear();
        build_indices.clear();

        let arr = array.as_primitive::<T>();

        let have_null = arr.null_count() > 0;

        if existence_only || self.has_unique_keys() {
            debug_assert!(
                matches!(current_offset, AtRow { .. }),
                "without chains to follow, mid-chain is not possible"
            );
            let rows = match current_offset {
                AtRow { row } => row,
                MidChain { row, .. } => row,
            };
            return self.lookup_single_matches(
                arr,
                limit,
                rows,
                probe_indices,
                build_indices,
            );
        } else {
            let mut remaining_output = limit;
            let to_skip = match current_offset {
                // `AtRow` indicates that `idx` processing hasn't been started
                AtRow { row: idx } => idx,
                // Otherwise, process remaining `idx` matches by traversing `next_chain`,
                // to start with the next index
                MidChain {
                    row: idx,
                    next: next_idx,
                } => {
                    let is_last = idx == arr.len() - 1;
                    if let Some(next_offset) = traverse_chain(
                        &self.next,
                        idx,
                        next_idx as u32,
                        &mut remaining_output,
                        probe_indices,
                        build_indices,
                        is_last,
                    ) {
                        return Ok(Some(next_offset));
                    }
                    idx + 1
                }
            };

            for prob_side_idx in to_skip..arr.len() {
                if remaining_output == 0 {
                    return Ok(Some(AtRow { row: prob_side_idx }));
                }

                if have_null && arr.is_null(prob_side_idx) {
                    continue;
                }

                let is_last = prob_side_idx == arr.len() - 1;

                // SAFETY: prob_idx is guaranteed to be within bounds by the loop range.
                let prob_val: u64 = unsafe { arr.value_unchecked(prob_side_idx) }.as_();
                let build_idx = self.value_or_zero(prob_val);
                if build_idx == 0 {
                    continue;
                }

                if let Some(offset) = traverse_chain(
                    &self.next,
                    prob_side_idx,
                    build_idx,
                    &mut remaining_output,
                    probe_indices,
                    build_indices,
                    is_last,
                ) {
                    return Ok(Some(offset));
                }
            }
        }
        Ok(None)
    }

    /// Appends the matches of the rows of `arr` from `row` on, taking the first build row of
    /// each key, until there are `limit` of them.
    ///
    /// Whether a row matches is often close to random, so each row's match is written past the
    /// end of the output and then counted or not, instead of branching on it. Only where hardly
    /// any row matches, the branch is cheaper than the writes.
    fn lookup_single_matches<T: ArrowNumericType>(
        &self,
        arr: &PrimitiveArray<T>,
        limit: usize,
        mut row: usize,
        probe_indices: &mut Vec<u32>,
        build_indices: &mut Vec<u64>,
    ) -> Result<Option<ProbeOffset>>
    where
        T::Native: AsPrimitive<u64>,
    {
        let nulls = arr.nulls().filter(|nulls| nulls.null_count() > 0);
        let is_valid = |row: usize| {
            // SAFETY: only called for rows of `arr`
            nulls.is_none_or(|nulls| unsafe { nulls.inner().value_unchecked(row) })
        };
        let mut few_match = false;
        while row < arr.len() {
            // A row has at most one match, so this many rows cannot exceed the limit.
            let rows = (arr.len() - row)
                .min(limit.saturating_sub(build_indices.len()))
                .min(LOOKUP_ROWS);
            if rows == 0 {
                return Ok(Some(AtRow { row }));
            }
            let reserved = probe_indices
                .try_reserve(rows)
                .and_then(|()| build_indices.try_reserve(rows));
            reserved.map_err(|e| {
                exec_datafusion_err!("failed to reserve {rows} join matches: {e}")
            })?;
            let probes = &mut probe_indices.spare_capacity_mut()[..rows];
            let builds = &mut build_indices.spare_capacity_mut()[..rows];

            let mut matches = 0;
            let keys = (row..).zip(&arr.values()[row..row + rows]);
            if few_match {
                for (row, key) in keys {
                    let value = self.value_or_zero(key.as_());
                    if value != 0 && is_valid(row) {
                        probes[matches].write(row as u32);
                        builds[matches].write(u64::from(value - 1));
                        matches += 1;
                    }
                }
            } else {
                for (row, key) in keys {
                    let value = self.value_or_zero(key.as_());
                    probes[matches].write(row as u32);
                    builds[matches].write(u64::from(value).wrapping_sub(1));
                    matches += usize::from((value != 0) & is_valid(row));
                }
            }

            // SAFETY: each match was written to the next entry of the spare capacity of both
            // vectors, and there are at most `rows` of them.
            unsafe {
                probe_indices.set_len(probe_indices.len() + matches);
                build_indices.set_len(build_indices.len() + matches);
            }
            row += rows;
            few_match = matches < rows / 16;
        }
        Ok(None)
    }

    pub fn contain_keys(&self, probe_side_keys: &[ArrayRef]) -> Result<BooleanArray> {
        if probe_side_keys.len() != 1 {
            return internal_err!(
                "ArrayMap join expects 1 join key, but got {}",
                probe_side_keys.len()
            );
        }
        let array = &probe_side_keys[0];

        downcast_supported_integer!(
            array.data_type() => (
                contain_keys_helper,
                self,
                array
            )
        )
    }

    fn contain_keys_helper<T: ArrowNumericType>(
        &self,
        array: &ArrayRef,
    ) -> Result<BooleanArray>
    where
        T::Native: AsPrimitive<u64>,
    {
        let arr = array.as_primitive::<T>();
        let keys = arr.values();
        let mut buffer = match self.present_keys(arr.len()) {
            Some(bits) => BooleanBuffer::collect_bool(keys.len(), |i| {
                // SAFETY: i is within bounds [0, keys.len())
                let entry = self.entry(unsafe { keys.get_unchecked(i) }.as_());
                // SAFETY: `bits` has a bit for every entry.
                (unsafe { bits.get_unchecked(entry / 64) } >> (entry % 64)) & 1 != 0
            }),
            None => BooleanBuffer::collect_bool(keys.len(), |i| {
                // SAFETY: i is within bounds [0, keys.len())
                self.value_or_zero(unsafe { keys.get_unchecked(i) }.as_()) != 0
            }),
        };
        if let Some(nulls) = arr.nulls() {
            buffer = &buffer & nulls.inner();
        }
        Ok(BooleanArray::new(buffer, None))
    }

    /// The bits of [`PresentKeys`], about to check `rows` more rows, if the map is large and
    /// was checked for enough rows to make up for reading all of it once.
    fn present_keys(&self, rows: usize) -> Option<&[u64]> {
        let PresentKeys { checked, bits } = &self.present;
        if let Some(bits) = bits.get() {
            return Some(bits);
        }
        let enough = self.range_len() / 4;
        if self.range_len() < PRESENT_KEYS_MIN_ENTRIES {
            return None;
        }
        let before = checked.fetch_add(rows, Ordering::Relaxed);
        // One thread gets here. Until it is done, the others read the table.
        (before < enough && before + rows >= enough).then(|| {
            bits.get_or_init(|| {
                self.data
                    .chunks(64)
                    .map(|entries| {
                        entries
                            .iter()
                            .rev()
                            .fold(0, |word, &entry| (word << 1) | u64::from(entry != 0))
                    })
                    .collect()
            })
            .as_ref()
        })
    }
}

/// The arrays, each with the index of its first row in their concatenation, in at most
/// `threads` runs of about as many rows each.
fn array_runs(arrays: &[ArrayRef], threads: usize) -> Vec<Vec<(usize, &ArrayRef)>> {
    let rows: usize = arrays.iter().map(|array| array.len()).sum();
    let per_run = rows.div_ceil(threads.max(1)).max(1);
    let mut runs = vec![];
    let mut run = vec![];
    let (mut first, mut run_rows) = (0, 0);
    for array in arrays {
        run.push((first, array));
        first += array.len();
        run_rows += array.len();
        if run_rows >= per_run {
            runs.push(std::mem::take(&mut run));
            run_rows = 0;
        }
    }
    if !run.is_empty() {
        runs.push(run);
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int32Array;
    use arrow::array::Int64Array;
    use arrow::array::UInt64Array;
    use arrow::datatypes::Int64Type;
    use std::sync::Arc;

    #[test]
    fn existence_probe_skips_the_chain_and_preserves_it_for_other_joins() -> Result<()> {
        let build: ArrayRef =
            Arc::new(Int32Array::from(vec![Some(1), Some(1), None, Some(2)]));
        let map = ArrayMap::try_new(&build, 1, 2)?;
        let probe = [Arc::new(Int32Array::from(vec![
            Some(1),
            Some(1),
            None,
            Some(3),
            Some(2),
        ])) as ArrayRef];
        let mut probes = Vec::new();
        let mut builds = Vec::new();
        let mut offset = map.get_matched_indices_with_limit_offset(
            &probe,
            1,
            AtRow { row: 0 },
            true,
            &mut probes,
            &mut builds,
        )?;
        assert_eq!(probes, [0]);
        assert_eq!(builds, [0]);
        let mut all_probes = probes.clone();
        while let Some(next) = offset {
            offset = map.get_matched_indices_with_limit_offset(
                &probe,
                1,
                next,
                true,
                &mut probes,
                &mut builds,
            )?;
            all_probes.extend_from_slice(&probes);
        }
        assert_eq!(all_probes, [0, 1, 4]);
        let next = map.get_matched_indices_with_limit_offset(
            &probe,
            8,
            AtRow { row: 0 },
            false,
            &mut probes,
            &mut builds,
        )?;
        assert_eq!(next, None);
        assert_eq!(probes, [0, 0, 1, 1, 4]);
        Ok(())
    }

    #[test]
    fn single_matches_are_those_of_a_row_by_row_lookup() -> Result<()> {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for (repeats, null_every) in [(false, 0), (false, 3), (true, 0), (true, 20)] {
            // Two of three keys of a range that starts below zero, each once or twice.
            let mut build: Vec<i64> = (-100..200)
                .filter(|key: &i64| key.rem_euclid(3) != 0)
                .collect();
            if repeats {
                build.extend(build.clone());
            }
            let first_row = |key| build.iter().position(|&other| other == key);
            let map = ArrayMap::try_new(
                &(Arc::new(Int64Array::from(build.clone())) as ArrayRef),
                *build.iter().min().unwrap() as u64,
                *build.iter().max().unwrap() as u64,
            )?;
            // Slices, so that values and nulls start inside a byte of the null buffer.
            let probe = Int64Array::from_iter((0..1_000).map(|_| {
                (null_every == 0 || draw(null_every) != 0).then(|| draw(400) as i64 - 150)
            }))
            .slice(5, 900);
            let expected: Vec<(u32, u64)> = probe
                .iter()
                .enumerate()
                .filter_map(|(row, key)| Some((row as u32, first_row(key?)? as u64)))
                .collect();
            let probe = [Arc::new(probe) as ArrayRef];

            for limit in [1, 7, 64, 899, 900, 8192] {
                let (mut probes, mut builds) = (vec![], vec![]);
                let mut found = vec![];
                let mut next = Some(AtRow { row: 0 });
                while let Some(offset) = next {
                    next = map.get_matched_indices_with_limit_offset(
                        &probe,
                        limit,
                        offset,
                        repeats,
                        &mut probes,
                        &mut builds,
                    )?;
                    assert!(probes.len() == limit || next.is_none());
                    assert_eq!(probes.len(), builds.len());
                    found.extend(probes.iter().copied().zip(builds.iter().copied()));
                }
                assert_eq!(found, expected, "limit {limit}");
            }

            let contained = map.contain_keys(&probe)?;
            let rows: Vec<u32> = contained
                .values()
                .set_indices()
                .map(|row| row as u32)
                .collect();
            let expected: Vec<u32> = expected.iter().map(|(row, _)| *row).collect();
            assert_eq!(rows, expected);
        }
        Ok(())
    }

    #[test]
    fn present_keys_of_large_maps() -> Result<()> {
        for range in [PRESENT_KEYS_MIN_ENTRIES - 1, PRESENT_KEYS_MIN_ENTRIES + 77] {
            // Every third key, and the last one of the range.
            let last = range as i64 - 1;
            let build = Int64Array::from_iter_values((0..last).step_by(3).chain([last]));
            let min = -1_000_i64;
            let build: ArrayRef = Arc::new(build.unary::<_, Int64Type>(|key| key + min));
            let map = ArrayMap::try_new(&build, min as u64, (min + last) as u64)?;
            let is_large = range >= PRESENT_KEYS_MIN_ENTRIES;
            assert_eq!(
                map.size(),
                ArrayMap::estimate_memory_size(min as u64, (min + last) as u64, 0)
            );

            let keys = (-10..last + 1_000).chain([i64::MIN, i64::MAX]);
            let probe = Int64Array::from_iter(
                keys.map(|key| (key % 7 != 0).then(|| key.wrapping_add(min))),
            );
            let expected = BooleanArray::from_iter(probe.iter().map(|key| {
                let key = key.map(|key| key.wrapping_sub(min));
                Some(key.is_some_and(|key| {
                    (0..=last).contains(&key) && (key % 3 == 0 || key == last)
                }))
            }));
            // The bits are there from the first or a later call on, with the same answers.
            for (at, rows) in [(0, 100), (100, probe.len() - 100), (0, probe.len())] {
                let actual =
                    map.contain_keys(&[Arc::new(probe.slice(at, rows)) as ArrayRef])?;
                assert_eq!(actual, expected.slice(at, rows));
            }
            assert_eq!(map.present.bits.get().is_some(), is_large);
        }
        Ok(())
    }

    #[test]
    fn test_array_map_limit_offset_duplicate_elements() -> Result<()> {
        let build: ArrayRef = Arc::new(Int32Array::from(vec![1, 1, 2]));
        let map = ArrayMap::try_new(&build, 1, 2)?;
        let probe = [Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef];

        let mut prob_idx = Vec::new();
        let mut build_idx = Vec::new();
        let mut next = Some(AtRow { row: 0 });
        let mut results = vec![];

        while let Some(o) = next {
            next = map.get_matched_indices_with_limit_offset(
                &probe,
                1,
                o,
                false,
                &mut prob_idx,
                &mut build_idx,
            )?;
            results.push((prob_idx.clone(), build_idx.clone(), next));
        }

        let expected = vec![
            (vec![0], vec![0], Some(MidChain { row: 0, next: 2 })),
            (vec![0], vec![1], Some(AtRow { row: 1 })),
            (vec![1], vec![2], None),
        ];
        assert_eq!(results, expected);
        Ok(())
    }

    #[test]
    fn test_array_map_with_limit_and_misses() -> Result<()> {
        let build: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        let map = ArrayMap::try_new(&build, 1, 2)?;
        let probe = [Arc::new(Int32Array::from(vec![10, 1, 2])) as ArrayRef];

        let (mut p_idx, mut b_idx) = (vec![], vec![]);
        // Skip 10, find 1, next is 2
        let next = map.get_matched_indices_with_limit_offset(
            &probe,
            1,
            AtRow { row: 0 },
            false,
            &mut p_idx,
            &mut b_idx,
        )?;
        assert_eq!(p_idx, vec![1]);
        assert_eq!(b_idx, vec![0]);
        assert_eq!(next, Some(AtRow { row: 2 }));

        // Find 2, end
        let next = map.get_matched_indices_with_limit_offset(
            &probe,
            1,
            next.unwrap(),
            false,
            &mut p_idx,
            &mut b_idx,
        )?;
        assert_eq!(p_idx, vec![2]);
        assert_eq!(b_idx, vec![1]);
        assert!(next.is_none());
        Ok(())
    }

    #[test]
    fn test_array_map_with_build_duplicates_and_misses() -> Result<()> {
        let build_array: ArrayRef = Arc::new(Int32Array::from(vec![1, 1]));
        let array_map = ArrayMap::try_new(&build_array, 1, 1)?;
        // prob: 10(m), 1(h1, h2), 20(m), 1(h1, h2)
        let probe_array: ArrayRef = Arc::new(Int32Array::from(vec![10, 1, 20, 1]));
        let prob_side_keys = [probe_array];

        let mut prob_indices = Vec::new();
        let mut build_indices = Vec::new();

        // batch_size=3, should get 2 matches from first '1' and 1 match from second '1'
        let result_offset = array_map.get_matched_indices_with_limit_offset(
            &prob_side_keys,
            3,
            AtRow { row: 0 },
            false,
            &mut prob_indices,
            &mut build_indices,
        )?;

        assert_eq!(prob_indices, vec![1, 1, 3]);
        assert_eq!(build_indices, vec![0, 1, 0]);
        assert_eq!(result_offset, Some(MidChain { row: 3, next: 2 }));
        Ok(())
    }

    #[test]
    fn test_array_map_rejects_large_out_of_range_probe_key() -> Result<()> {
        let build: ArrayRef =
            Arc::new(UInt64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
        let map = ArrayMap::try_new(&build, 0, 10)?;

        assert_eq!(ArrayMap::key_to_index(3, 0, 11), Some(3));

        // Pick a key for which the computed bucket offset is larger than
        // u32::MAX but has low 32 bits equal to 3. It must be bounds-checked
        // before casting to usize, otherwise 32-bit targets can truncate it
        // into range.
        let out_of_range_key = (1_u64 << 32) + 3;
        assert_eq!(ArrayMap::key_to_index(out_of_range_key, 0, 11), None);

        let probe = [Arc::new(UInt64Array::from(vec![
            Some(3),
            Some(out_of_range_key),
            Some(11),
            None,
        ])) as ArrayRef];

        let mut matched_probe_indices = vec![];
        let mut matched_build_indices = vec![];
        let next = map.get_matched_indices_with_limit_offset(
            &probe,
            10,
            AtRow { row: 0 },
            false,
            &mut matched_probe_indices,
            &mut matched_build_indices,
        )?;
        assert_eq!(matched_probe_indices, vec![0]);
        assert_eq!(matched_build_indices, vec![3]);
        assert!(next.is_none());

        let contains = map.contain_keys(&probe)?;
        assert!(contains.value(0));
        assert!(!contains.value(1));
        assert!(!contains.value(2));
        assert!(!contains.value(3));

        Ok(())
    }

    #[test]
    fn test_array_map_i64_with_negative_and_positive_numbers() -> Result<()> {
        // Build array with a mix of negative and positive i64 values, no duplicates
        let build_array: ArrayRef = Arc::new(Int64Array::from(vec![-5, 0, 5, -2, 3, 10]));
        let min_val = -5_i128;
        let max_val = 10_i128;

        let array_map = ArrayMap::try_new(&build_array, min_val as u64, max_val as u64)?;

        // Probe array
        let probe_array: ArrayRef = Arc::new(Int64Array::from(vec![0, -5, 10, -1]));
        let prob_side_keys = [Arc::clone(&probe_array)];

        let mut prob_indices = Vec::new();
        let mut build_indices = Vec::new();

        // Call once to get all matches
        let result_offset = array_map.get_matched_indices_with_limit_offset(
            &prob_side_keys,
            10, // A batch size larger than number of probes
            AtRow { row: 0 },
            false,
            &mut prob_indices,
            &mut build_indices,
        )?;

        // Expected matches, in probe-side order:
        // Probe 0 (value 0) -> Build 1 (value 0)
        // Probe 1 (value -5) -> Build 0 (value -5)
        // Probe 2 (value 10) -> Build 5 (value 10)
        let expected_prob_indices = vec![0, 1, 2];
        let expected_build_indices = vec![1, 0, 5];

        assert_eq!(prob_indices, expected_prob_indices);
        assert_eq!(build_indices, expected_build_indices);
        assert!(result_offset.is_none());

        Ok(())
    }

    #[test]
    fn parallel_fill_builds_the_map_of_the_concatenation() -> Result<()> {
        use arrow::array::Int64Array;
        use arrow::compute::concat;
        // Keys from a fixed seed: duplicates, NULLs, and arrays of uneven sizes.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for (range, sizes) in [
            (50, vec![0, 1, 7, 300, 0, 45]),
            (5_000, vec![2_000, 3, 1_000]),
            (3, vec![10, 10]),
            (100_000, vec![40_000, 40_000, 1]),
        ] {
            let arrays: Vec<ArrayRef> = sizes
                .iter()
                .map(|&n| {
                    Arc::new(Int64Array::from_iter(
                        (0..n)
                            .map(|_| (draw(10) != 0).then(|| 1_000 + draw(range) as i64)),
                    )) as ArrayRef
                })
                .collect();
            let refs: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
            let whole = concat(&refs)?;
            let (min, max) = (1_000, 1_000 + range - 1);
            let serial = ArrayMap::try_new(&whole, min, max)?;
            for threads in [1, 2, 3, 7, 16] {
                let parallel = ArrayMap::try_new_parallel(&arrays, min, max, threads)?;
                assert!(
                    (&parallel.data, &parallel.next, parallel.offset)
                        == (&serial.data, &serial.next, serial.offset),
                    "range {range}, {threads} threads"
                );
                assert_eq!(parallel.num_of_distinct_key, serial.num_of_distinct_key);
            }
        }
        Ok(())
    }
}
