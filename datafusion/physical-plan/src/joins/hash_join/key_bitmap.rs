// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! An exact set of a hash join's build-side keys as one bit per value of their
//! range, which the join's dynamic filter checks instead of a bloom filter.
//!
//! The keys of a join are often integers that number the rows of a table, so
//! their range is not much larger than their count. A bitmap of the range is
//! then about as small as a bloom filter. It needs no hash of the probe side's
//! keys and passes no key that is not in the build side. Keys that are close to
//! each other share a cache line, so a probe side stored in the order of its key,
//! such as the lines of orders, stays in the cache, where a bloom filter reads a
//! random block for every row.

use arrow::array::{Array, ArrayRef, downcast_integer_array};
use arrow::buffer::{BooleanBuffer, Buffer};
use arrow::datatypes::DataType;
use num_traits::AsPrimitive;

use crate::joins::array_map::ArrayMap;
use crate::joins::hash_join::shared_bounds::ColumnBounds;

/// The largest bitmap that is preferred to a bloom filter however small that would be: it
/// fits a core's L2 cache.
const SMALL_BYTES: usize = 256 << 10;
/// How many times the size of the bloom filter a larger bitmap may have.
const MAX_BLOOM_RATIO: usize = 4;
/// Bitmaps larger than this do not stay in a core's L2 cache.
const IN_CACHE_BYTES: usize = 1 << 20;
/// How many rows ahead a check of a bitmap larger than the cache prefetches, as
/// for a bloom filter.
const PREFETCH_ROWS: usize = 32;

/// The keys of a build side, one bit for each value from the smallest to the largest.
pub struct KeyBitmap {
    /// The smallest key, as an `u64` that keeps the distances of the keys' type.
    min: u64,
    /// The place of the bit after the largest key's, which is never set: keys out of
    /// range are looked up there.
    outside: u64,
    words: Vec<u64>,
}

impl KeyBitmap {
    /// Whether keys of `data_type` can be in a bitmap.
    pub(super) fn supports(data_type: &DataType) -> bool {
        ArrayMap::is_supported_type(data_type)
    }

    /// The bytes of a bitmap for keys within `bounds`, if it is worth having in place of a
    /// bloom filter of `bloom_bytes`.
    pub(super) fn size_for(bounds: &ColumnBounds, bloom_bytes: usize) -> Option<usize> {
        let bytes = Self::range(bounds)?.checked_add(2)?.div_ceil(64) * 8;
        let bytes = usize::try_from(bytes).ok()?;
        let limit = SMALL_BYTES.max(bloom_bytes.saturating_mul(MAX_BLOOM_RATIO));
        (bytes <= limit).then_some(bytes)
    }

    /// The distance of the largest key from the smallest.
    fn range(bounds: &ColumnBounds) -> Option<u64> {
        let min = ArrayMap::key_to_u64(&bounds.min)?;
        Some(ArrayMap::key_to_u64(&bounds.max)?.wrapping_sub(min))
    }

    /// An empty bitmap for keys within `bounds`, for which [`Self::size_for`] gave a size.
    pub(super) fn try_new(bounds: &ColumnBounds) -> Option<Self> {
        let outside = Self::range(bounds)?.checked_add(1)?;
        Some(Self {
            min: ArrayMap::key_to_u64(&bounds.min)?,
            outside,
            words: vec![0; usize::try_from(outside / 64).ok()? + 1],
        })
    }

    /// The place of `key`'s bit.
    #[inline(always)]
    fn place(&self, key: u64) -> u64 {
        key.wrapping_sub(self.min).min(self.outside)
    }

    /// Adds the keys of `keys` that are not NULL and lie within the bounds. Returns whether
    /// all of them did.
    pub(super) fn insert(&mut self, keys: &dyn Array) -> bool {
        let mut inside = true;
        let mut insert = |key: u64| {
            let place = self.place(key);
            inside &= place != self.outside;
            self.words[(place / 64) as usize] |= 1 << (place % 64);
        };
        downcast_integer_array!(
            keys => {
                if keys.null_count() == 0 {
                    keys.values().iter().for_each(|key| insert((*key).as_()));
                } else {
                    keys.iter().flatten().for_each(|key| insert(key.as_()));
                }
            }
            _ => return false
        );
        inside
    }

    /// Whether each of `keys` is in the bitmap. What it says of a NULL has no meaning.
    pub(super) fn contains_each(&self, keys: &ArrayRef) -> BooleanBuffer {
        downcast_integer_array!(
            keys => {
                let keys = keys.values();
                let words = if self.size() <= IN_CACHE_BYTES {
                    self.check_words::<_, false>(keys)
                } else {
                    self.check_words::<_, true>(keys)
                };
                BooleanBuffer::new(Buffer::from_vec(words), 0, keys.len())
            }
            // The planner compares keys of one type, which the bitmap was made for.
            _ => BooleanBuffer::new_set(keys.len())
        )
    }

    /// The checks of `keys`, 64 to a word.
    fn check_words<K: AsPrimitive<u64>, const PREFETCH: bool>(
        &self,
        keys: &[K],
    ) -> Vec<u64> {
        let mut words = Vec::with_capacity(keys.len().div_ceil(64));
        for (chunk, rows) in keys.chunks(64).enumerate() {
            let mut word = 0;
            for (bit, key) in rows.iter().enumerate() {
                if PREFETCH
                    && let Some(ahead) = keys.get(chunk * 64 + bit + PREFETCH_ROWS)
                {
                    let place = self.place(ahead.as_());
                    crate::common::prefetch(&self.words[(place / 64) as usize]);
                }
                let place = self.place(key.as_());
                // SAFETY: a place is at most `outside`, for which there is a word.
                let found = unsafe { self.words.get_unchecked((place / 64) as usize) };
                word |= ((found >> (place % 64)) & 1) << bit;
            }
            words.push(word.to_le());
        }
        words
    }

    /// The bytes held.
    pub fn size(&self) -> usize {
        self.words.len() * size_of::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, Int64Array, UInt64Array};
    use datafusion_common::ScalarValue;
    use std::sync::Arc;

    fn bounds(min: ScalarValue, max: ScalarValue) -> ColumnBounds {
        ColumnBounds::new(min, max)
    }

    fn check(
        build: &[&ArrayRef],
        bounds: &ColumnBounds,
        probe: &ArrayRef,
        expected: &[bool],
    ) {
        let mut bitmap = KeyBitmap::try_new(bounds).unwrap();
        for keys in build {
            assert!(bitmap.insert(keys.as_ref()));
        }
        assert_eq!(KeyBitmap::size_for(bounds, usize::MAX), Some(bitmap.size()));
        let found = bitmap.contains_each(probe);
        assert_eq!(found.iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn a_bitmap_holds_the_keys_it_was_given() {
        // Negative keys, a NULL, and probe keys at and past both ends.
        let first: ArrayRef = Arc::new(Int64Array::from(vec![Some(-70), None, Some(5)]));
        let second: ArrayRef = Arc::new(Int64Array::from(vec![Some(57), Some(-1)]));
        let probe: ArrayRef = Arc::new(Int64Array::from(vec![
            i64::MIN,
            -71,
            -70,
            -69,
            -1,
            0,
            5,
            56,
            57,
            58,
            i64::MAX,
        ]));
        let found = [2, 4, 6, 8];
        check(
            &[&first, &second],
            &bounds(ScalarValue::from(-70_i64), ScalarValue::from(57_i64)),
            &probe,
            &std::array::from_fn::<_, 11, _>(|i| found.contains(&i)),
        );

        // The ends of an unsigned type, and of a narrow one.
        let keys: ArrayRef = Arc::new(UInt64Array::from(vec![u64::MAX, u64::MAX - 9]));
        let probe: ArrayRef = Arc::new(UInt64Array::from(vec![
            0,
            u64::MAX,
            u64::MAX - 1,
            u64::MAX - 9,
        ]));
        check(
            &[&keys],
            &bounds(ScalarValue::from(u64::MAX - 9), ScalarValue::from(u64::MAX)),
            &probe,
            &[false, true, false, true],
        );
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![i32::MIN, i32::MIN + 63]));
        let probe: ArrayRef = Arc::new(Int32Array::from(vec![
            i32::MIN + 64,
            i32::MIN + 63,
            i32::MAX,
        ]));
        check(
            &[&keys],
            &bounds(
                ScalarValue::from(i32::MIN),
                ScalarValue::from(i32::MIN + 63),
            ),
            &probe,
            &[false, true, false],
        );
    }

    #[test]
    fn large_bitmaps_check_like_a_set() {
        let keys: Vec<i64> = (0..40_000).map(|i| (i * 7919) % 10_000_019).collect();
        let set: std::collections::HashSet<i64> = keys.iter().copied().collect();
        let build: ArrayRef = Arc::new(Int64Array::from(keys));
        let probe: Vec<i64> = (0..10_007)
            .map(|i| (i * 104_729) % 10_100_000 - 50)
            .collect();
        let expected: Vec<bool> = probe.iter().map(|key| set.contains(key)).collect();
        let range = bounds(ScalarValue::from(0_i64), ScalarValue::from(10_000_018_i64));
        assert!(KeyBitmap::try_new(&range).unwrap().size() > IN_CACHE_BYTES);
        let probe: ArrayRef = Arc::new(Int64Array::from(probe));
        check(&[&build], &range, &probe, &expected);
    }

    #[test]
    fn a_bitmap_is_chosen_by_its_size() {
        let up_to = |max: i64| bounds(ScalarValue::from(0_i64), ScalarValue::from(max));
        // Small ones always.
        assert_eq!(
            KeyBitmap::size_for(&up_to(1 << 20), 32),
            Some((1 << 17) + 8)
        );
        // Larger ones up to four times the bloom filter.
        let max = 100_000_000;
        assert!(KeyBitmap::size_for(&up_to(max), 4 << 20).is_some());
        assert_eq!(KeyBitmap::size_for(&up_to(max), 1 << 20), None);
        assert_eq!(KeyBitmap::size_for(&up_to(i64::MAX), 32 << 20), None);
        let all = bounds(ScalarValue::from(i64::MIN), ScalarValue::from(i64::MAX));
        assert_eq!(KeyBitmap::size_for(&all, usize::MAX), None);
        // Neither without a key nor for other types.
        let none = bounds(ScalarValue::Int64(None), ScalarValue::Int64(None));
        assert_eq!(KeyBitmap::size_for(&none, usize::MAX), None);
        assert!(!KeyBitmap::supports(&DataType::Utf8));
    }
}
