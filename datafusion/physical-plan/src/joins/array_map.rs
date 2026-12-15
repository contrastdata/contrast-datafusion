// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow_schema::DataType;
use num_traits::AsPrimitive;
use std::mem::size_of;

use crate::joins::chain::traverse_chain;
use crate::joins::join_hash_map::ProbeOffset;
use crate::joins::join_hash_map::ProbeOffset::{AtRow, MidChain};
use crate::joins::join_hash_table::{assume_init, uninit_vec, zeroed};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray};
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::ArrowNumericType;
use datafusion_common::{Result, ScalarValue, internal_err};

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
    // data[probSideVal-offset] -> valIdxInBuildSide + 1; 0 for absent
    data: Vec<u32>,
    // min val in buildSide
    offset: u64,
    // next[buildSideIdx] -> next matching valIdxInBuildSide + 1; 0 for end of chain.
    // If next is empty, it means there are no duplicate keys (no conflicts).
    // It uses the same chain-based conflict resolution as [`JoinHashMapType`].
    next: Vec<u32>,
    num_of_distinct_key: usize,
}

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
        size.saturating_mul(size_of::<u32>())
            .saturating_add(num_rows.saturating_mul(size_of::<u32>()))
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

        let mut data: Vec<u32> = vec![0; size];
        let mut next: Vec<u32> = vec![];
        let mut num_of_distinct_key = 0;

        downcast_supported_integer!(
            array.data_type() => (
                fill_data,
                array,
                min_val,
                &mut data,
                &mut next,
                &mut num_of_distinct_key
            )
        )?;

        Ok(Self {
            data,
            offset: min_val,
            next,
            num_of_distinct_key,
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
                data: vec![0; (range + 1) as usize],
                offset: min_val,
                next: vec![],
                num_of_distinct_key: 0,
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
        let mut data = uninit_vec::<u32>(size);
        let filled: Vec<(usize, ByRange)> = std::thread::scope(|scope| {
            let listed = &listed;
            let handles: Vec<_> = data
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
        // SAFETY: the slices zeroed all of `data` before filling it.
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
        self.data.capacity() * size_of::<u32>() + self.next.capacity() * size_of::<u32>()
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

    /// Looks up `key` (a raw probe value cast to `u64`) in the build side,
    /// returning the 1-based build-side slot if the key maps to a non-empty
    /// bucket, or `None` otherwise.
    #[inline]
    fn get_value(&self, key: u64) -> Option<u32> {
        let idx = Self::key_to_index(key, self.offset, self.data.len())?;
        let value = self.data[idx];
        (value != 0).then_some(value)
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
            // At most one match per input. If the whole suffix fits and
            // has no nulls, neither check belongs in the lookup loop.
            if !have_null
                && let Some(remaining) = arr.values().get(rows..)
                && remaining.len() <= limit
            {
                for (i, &value) in remaining.iter().enumerate() {
                    if let Some(build_value) = self.get_value(value.as_()) {
                        build_indices.push(u64::from(build_value - 1));
                        probe_indices.push((rows + i) as u32);
                    }
                }
                return Ok(None);
            }
            for prob_idx in rows..arr.len() {
                if build_indices.len() == limit {
                    return Ok(Some(AtRow { row: prob_idx }));
                }

                // short circuit
                if have_null && arr.is_null(prob_idx) {
                    continue;
                }
                // SAFETY: prob_idx is guaranteed to be within bounds by the loop range.
                let prob_val: u64 = unsafe { arr.value_unchecked(prob_idx) }.as_();
                let Some(build_value) = self.get_value(prob_val) else {
                    continue;
                };
                build_indices.push((build_value - 1) as u64);
                probe_indices.push(prob_idx as u32);
            }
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
                let Some(build_idx) = self.get_value(prob_val) else {
                    continue;
                };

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
        let buffer = BooleanBuffer::collect_bool(arr.len(), |i| {
            if arr.is_null(i) {
                return false;
            }
            // SAFETY: i is within bounds [0, arr.len())
            let key: u64 = unsafe { arr.value_unchecked(i) }.as_();
            self.get_value(key).is_some()
        });
        Ok(BooleanArray::new(buffer, None))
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
                assert_eq!(parallel, serial, "range {range}, {threads} threads");
            }
        }
        Ok(())
    }
}
