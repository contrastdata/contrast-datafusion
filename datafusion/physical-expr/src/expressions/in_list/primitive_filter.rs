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

//! Optimized primitive type filters for InList expressions.
//!
//! This module provides membership tests for Arrow primitive types.

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::*;
use arrow::util::bit_iterator::BitIndexIterator;
use datafusion_common::{HashSet, Result, exec_datafusion_err};
use std::hash::{Hash, Hasher};

use super::result::build_in_list_result;
use super::static_filter::{StaticFilter, handle_dictionary};

/// Storage for the bits used by [`BitmapFilter`].
///
/// `BitmapFilter` represents an `IN` list with one bit for each possible
/// value, so membership checks become direct bit tests. This trait lets the
/// same filter code use different storage sizes for different integer widths.
pub(super) trait BitmapStorage: Send + Sync {
    fn new_zeroed() -> Self;
    fn set_bit(&mut self, index: usize);
    fn get_bit(&self, index: usize) -> bool;
}

// `UInt8` has 256 possible values, 0 through 255. One bit per value takes
// 256 bits, which fits in four `u64` words.
impl BitmapStorage for [u64; 4] {
    #[inline]
    fn new_zeroed() -> Self {
        [0u64; 4]
    }
    #[inline]
    fn set_bit(&mut self, index: usize) {
        self[index / 64] |= 1u64 << (index % 64);
    }
    #[inline(always)]
    fn get_bit(&self, index: usize) -> bool {
        (self[index / 64] >> (index % 64)) & 1 != 0
    }
}

// `UInt16` has 65,536 possible values. One bit per value takes 65,536 bits,
// which is 1,024 `u64` words, or 8 KiB. Box the array so the filter stores a
// pointer instead of carrying an 8 KiB array inline.
impl BitmapStorage for Box<[u64; 1024]> {
    #[inline]
    fn new_zeroed() -> Self {
        Box::new([0u64; 1024])
    }
    #[inline]
    fn set_bit(&mut self, index: usize) {
        self[index / 64] |= 1u64 << (index % 64);
    }
    #[inline(always)]
    fn get_bit(&self, index: usize) -> bool {
        (self[index / 64] >> (index % 64)) & 1 != 0
    }
}

/// Arrow primitive types supported by [`BitmapFilter`].
///
/// Arrow already defines the Rust value type as `T::Native`. This trait only
/// supplies the bitmap storage size and maps values to their bit-pattern index
/// for the primitive domains that are small enough to represent with one bit
/// per possible value.
pub(super) trait BitmapFilterType:
    ArrowPrimitiveType + Send + Sync + 'static
{
    type Storage: BitmapStorage;

    /// Returns the index in the bitmap to check for this value.
    fn index(value: Self::Native) -> usize;
}

/// `Int8` has 256 possible bit patterns, so four `u64` words cover the full domain.
impl BitmapFilterType for Int8Type {
    type Storage = [u64; 4];

    #[inline(always)]
    fn index(value: Self::Native) -> usize {
        // Reinterpret the signed value's bit pattern into a bitmap index.
        value as u8 as usize
    }
}

/// `UInt8` has 256 possible values, so four `u64` words cover the full domain.
impl BitmapFilterType for UInt8Type {
    type Storage = [u64; 4];

    #[inline(always)]
    fn index(value: Self::Native) -> usize {
        value as usize
    }
}

/// `Int16` has 65,536 possible bit patterns, so 1,024 `u64` words cover the full
/// domain.
impl BitmapFilterType for Int16Type {
    type Storage = Box<[u64; 1024]>;

    #[inline(always)]
    fn index(value: Self::Native) -> usize {
        // Reinterpret the signed value's bit pattern into a bitmap index.
        value as u16 as usize
    }
}

/// `UInt16` has 65,536 possible values, so 1,024 `u64` words cover the full
/// domain.
impl BitmapFilterType for UInt16Type {
    type Storage = Box<[u64; 1024]>;

    #[inline(always)]
    fn index(value: Self::Native) -> usize {
        value as usize
    }
}

/// `Float16` has 65,536 possible bit patterns, so 1,024 `u64` words cover the
/// full domain.
impl BitmapFilterType for Float16Type {
    type Storage = Box<[u64; 1024]>;

    #[inline(always)]
    fn index(value: Self::Native) -> usize {
        value.to_bits() as usize
    }
}

/// `IN` filter backed by one bit per possible value.
///
/// Building the filter scans the non-null values in the IN-list and turns on
/// the bit selected by each value. Evaluating input values checks the same bit
/// position. Null handling and `NOT IN` inversion are handled by
/// `build_in_list_result`.
pub(super) struct BitmapFilter<T: BitmapFilterType> {
    null_count: usize,
    bits: T::Storage,
}

impl<T> BitmapFilter<T>
where
    T: BitmapFilterType,
{
    pub(super) fn try_new(in_array: &ArrayRef) -> Result<Self> {
        let prim_array = in_array.as_primitive_opt::<T>().ok_or_else(|| {
            exec_datafusion_err!("BitmapFilter: expected {} array", T::DATA_TYPE)
        })?;
        let mut bits = T::Storage::new_zeroed();
        let values = prim_array.values();
        match prim_array.nulls() {
            None => {
                for &v in values {
                    bits.set_bit(T::index(v));
                }
            }
            Some(nulls) => {
                for i in
                    BitIndexIterator::new(nulls.validity(), nulls.offset(), nulls.len())
                {
                    bits.set_bit(T::index(values[i]));
                }
            }
        }
        Ok(Self {
            null_count: prim_array.null_count(),
            bits,
        })
    }

    #[inline(always)]
    fn check(&self, needle: T::Native) -> bool {
        self.bits.get_bit(T::index(needle))
    }
}

impl<T> StaticFilter for BitmapFilter<T>
where
    T: BitmapFilterType,
{
    fn null_count(&self) -> usize {
        self.null_count
    }

    fn contains(&self, v: &dyn Array, negated: bool) -> Result<BooleanArray> {
        handle_dictionary!(self, v, negated);
        let v = v.as_primitive_opt::<T>().ok_or_else(|| {
            exec_datafusion_err!("BitmapFilter: expected {} array", T::DATA_TYPE)
        })?;
        let input_values = v.values();
        Ok(build_in_list_result(
            v.len(),
            v.nulls(),
            self.null_count > 0,
            negated,
            #[inline(always)]
            |i| {
                // SAFETY: `build_in_list_result` invokes this closure for
                // indices in `0..v.len()`, which matches `input_values.len()`.
                let needle = unsafe { *input_values.get_unchecked(i) };
                self.check(needle)
            },
        ))
    }
}

/// Integer Arrow types supported by [`RangeBitmapFilter`]: 4- and 8-byte
/// integers, whose values are offsets from the list's minimum.
pub(super) trait RangeBitmapType:
    ArrowPrimitiveType + Send + Sync + 'static
{
    /// `value - min` as an unsigned distance, wrapping for values below `min`.
    fn offset(value: Self::Native, min: Self::Native) -> u64;
}

macro_rules! range_bitmap_type {
    ($arrow_type:ty, $unsigned:ty) => {
        impl RangeBitmapType for $arrow_type {
            #[inline(always)]
            fn offset(value: Self::Native, min: Self::Native) -> u64 {
                (value as $unsigned).wrapping_sub(min as $unsigned) as u64
            }
        }
    };
}

range_bitmap_type!(Int32Type, u32);
range_bitmap_type!(UInt32Type, u32);
range_bitmap_type!(Int64Type, u64);
range_bitmap_type!(UInt64Type, u64);

/// A bitmap of any range up to this many bits is used, whatever the list
/// length: 256 KiB, which stays in the L2 cache of current server cores.
const RANGE_BITMAP_MIN_BITS: u64 = 1 << 21;
/// Bits a longer list may spend per value: 8 bytes, about what a hash set
/// spends on one.
const RANGE_BITMAP_BITS_PER_VALUE: u64 = 64;
/// No bitmap is larger than this: 2 MiB. Past it, random probes miss the
/// cache and a hash set is faster.
const RANGE_BITMAP_MAX_BITS: u64 = 1 << 24;

/// `IN` filter for integer lists whose values span a short range: one bit per
/// value from the list's minimum to its maximum.
///
/// A value is checked by its offset from the minimum, clamped to a bit past
/// the maximum that is never set, so the check takes no branch. Measured on
/// Graviton4 cores, it takes about 1 ns a value while the bitmap fits in L2,
/// where a hash set takes 2–12 ns.
pub(super) struct RangeBitmapFilter<T: RangeBitmapType> {
    null_count: usize,
    min: T::Native,
    /// The offset of a bit past the maximum, which is never set.
    past_max: u64,
    bits: Box<[u64]>,
}

impl<T: RangeBitmapType> RangeBitmapFilter<T> {
    /// The filter for `in_array`, or `None` if it has no non-null values or
    /// they span too wide a range for a bitmap.
    pub(super) fn try_new(in_array: &ArrayRef) -> Result<Option<Self>> {
        let in_array = in_array.as_primitive_opt::<T>().ok_or_else(|| {
            exec_datafusion_err!("RangeBitmapFilter: expected {} array", T::DATA_TYPE)
        })?;
        let values = || in_array.iter().flatten();
        let (Some(min), Some(max)) = (
            values().reduce(|a, b| if b < a { b } else { a }),
            values().reduce(|a, b| if b > a { b } else { a }),
        ) else {
            return Ok(None);
        };
        let non_null_count = (in_array.len() - in_array.null_count()) as u64;
        let budget = RANGE_BITMAP_MIN_BITS
            .max(non_null_count.saturating_mul(RANGE_BITMAP_BITS_PER_VALUE))
            .min(RANGE_BITMAP_MAX_BITS);
        let span = T::offset(max, min);
        if span >= budget {
            return Ok(None);
        }
        let past_max = span + 1;
        let mut bits = vec![0u64; past_max as usize / 64 + 1].into_boxed_slice();
        for value in values() {
            let offset = T::offset(value, min);
            bits[(offset / 64) as usize] |= 1 << (offset % 64);
        }
        Ok(Some(Self {
            null_count: in_array.null_count(),
            min,
            past_max,
            bits,
        }))
    }

    #[inline(always)]
    fn check(&self, needle: T::Native) -> bool {
        let offset = T::offset(needle, self.min).min(self.past_max);
        // SAFETY: `offset <= past_max`, and `bits` holds `past_max / 64 + 1` words.
        let word = unsafe { *self.bits.get_unchecked((offset / 64) as usize) };
        (word >> (offset % 64)) & 1 != 0
    }
}

impl<T: RangeBitmapType> StaticFilter for RangeBitmapFilter<T> {
    fn null_count(&self) -> usize {
        self.null_count
    }

    fn contains(&self, v: &dyn Array, negated: bool) -> Result<BooleanArray> {
        handle_dictionary!(self, v, negated);
        let v = v.as_primitive_opt::<T>().ok_or_else(|| {
            exec_datafusion_err!("RangeBitmapFilter: expected {} array", T::DATA_TYPE)
        })?;
        let input_values = v.values();
        Ok(build_in_list_result(
            v.len(),
            v.nulls(),
            self.null_count > 0,
            negated,
            #[inline(always)]
            |i| {
                // SAFETY: `build_in_list_result` invokes this closure for
                // indices in `0..v.len()`, which matches `input_values.len()`.
                let needle = unsafe { *input_values.get_unchecked(i) };
                self.check(needle)
            },
        ))
    }
}

/// Wrapper for f32 that implements Hash and Eq using bit comparison.
/// This treats NaN values as equal to each other when they have the same bit pattern.
#[derive(Clone, Copy)]
struct OrderedFloat32(f32);

impl Hash for OrderedFloat32 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_ne_bytes().hash(state);
    }
}

impl PartialEq for OrderedFloat32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for OrderedFloat32 {}

impl From<f32> for OrderedFloat32 {
    fn from(v: f32) -> Self {
        Self(v)
    }
}

/// Wrapper for f64 that implements Hash and Eq using bit comparison.
/// This treats NaN values as equal to each other when they have the same bit pattern.
#[derive(Clone, Copy)]
struct OrderedFloat64(f64);

impl Hash for OrderedFloat64 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_ne_bytes().hash(state);
    }
}

impl PartialEq for OrderedFloat64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for OrderedFloat64 {}

impl From<f64> for OrderedFloat64 {
    fn from(v: f64) -> Self {
        Self(v)
    }
}

// Macro to generate specialized StaticFilter implementations for primitive types
macro_rules! primitive_static_filter {
    ($Name:ident, $ArrowType:ty) => {
        primitive_static_filter!(
            $Name,
            $ArrowType,
            <$ArrowType as ArrowPrimitiveType>::Native,
            |v| v
        );
    };
    ($Name:ident, $ArrowType:ty, $SetValueType:ty, $to_set_value:expr) => {
        pub(super) struct $Name {
            null_count: usize,
            values: HashSet<$SetValueType>,
        }

        impl $Name {
            pub(super) fn try_new(in_array: &ArrayRef) -> Result<Self> {
                let in_array =
                    in_array.as_primitive_opt::<$ArrowType>().ok_or_else(|| {
                        exec_datafusion_err!(
                            "Failed to downcast an array to a '{}' array",
                            stringify!($ArrowType)
                        )
                    })?;

                let mut values = HashSet::with_capacity(in_array.len());
                let null_count = in_array.null_count();

                for v in in_array.iter().flatten() {
                    values.insert(($to_set_value)(v));
                }

                Ok(Self { null_count, values })
            }
        }

        impl StaticFilter for $Name {
            fn null_count(&self) -> usize {
                self.null_count
            }

            fn contains(&self, v: &dyn Array, negated: bool) -> Result<BooleanArray> {
                handle_dictionary!(self, v, negated);

                let v = v.as_primitive_opt::<$ArrowType>().ok_or_else(|| {
                    exec_datafusion_err!(
                        "Failed to downcast an array to a '{}' array",
                        stringify!($ArrowType)
                    )
                })?;

                let haystack_has_nulls = self.null_count > 0;
                let needle_values = v.values();
                let needle_nulls = v.nulls();
                let needle_has_nulls = v.null_count() > 0;

                // Truth table for `value [NOT] IN (set)` with SQL three-valued logic:
                // ("-" means the value doesn't affect the result)
                //
                // | needle_null | haystack_null | negated | in set? | result |
                // |-------------|---------------|---------|---------|--------|
                // | true        | -             | false   | -       | null   |
                // | true        | -             | true    | -       | null   |
                // | false       | true          | false   | yes     | true   |
                // | false       | true          | false   | no      | null   |
                // | false       | true          | true    | yes     | false  |
                // | false       | true          | true    | no      | null   |
                // | false       | false         | false   | yes     | true   |
                // | false       | false         | false   | no      | false  |
                // | false       | false         | true    | yes     | false  |
                // | false       | false         | true    | no      | true   |

                // Compute the "contains" result using collect_bool (fast batched approach)
                // This ignores nulls - we handle them separately
                let contains_buffer = if negated {
                    BooleanBuffer::collect_bool(needle_values.len(), |i| {
                        !self.values.contains(&($to_set_value)(needle_values[i]))
                    })
                } else {
                    BooleanBuffer::collect_bool(needle_values.len(), |i| {
                        self.values.contains(&($to_set_value)(needle_values[i]))
                    })
                };

                // Compute the null mask
                // Output is null when:
                // 1. needle value is null, OR
                // 2. needle value is not in set AND haystack has nulls
                let result_nulls = match (needle_has_nulls, haystack_has_nulls) {
                    (false, false) => {
                        // No nulls anywhere
                        None
                    }
                    (true, false) => {
                        // Only needle has nulls - just use needle's null mask
                        needle_nulls.cloned()
                    }
                    (false, true) => {
                        // Only haystack has nulls - result is null when value not in set
                        // Valid (not null) when original "in set" is true
                        // For NOT IN: contains_buffer = !original, so validity = !contains_buffer
                        let validity = if negated {
                            !&contains_buffer
                        } else {
                            contains_buffer.clone()
                        };
                        Some(NullBuffer::new(validity))
                    }
                    (true, true) => {
                        // Both have nulls - combine needle nulls with haystack-induced nulls
                        let needle_validity =
                            needle_nulls.map(|n| n.inner().clone()).unwrap_or_else(
                                || BooleanBuffer::new_set(needle_values.len()),
                            );

                        // Valid when original "in set" is true (see above)
                        let haystack_validity = if negated {
                            !&contains_buffer
                        } else {
                            contains_buffer.clone()
                        };

                        // Combined validity: valid only where both are valid
                        let combined_validity = &needle_validity & &haystack_validity;
                        Some(NullBuffer::new(combined_validity))
                    }
                };

                Ok(BooleanArray::new(contains_buffer, result_nulls))
            }
        }
    };
}

primitive_static_filter!(Int32StaticFilter, Int32Type);
primitive_static_filter!(Int64StaticFilter, Int64Type);
primitive_static_filter!(UInt32StaticFilter, UInt32Type);
primitive_static_filter!(UInt64StaticFilter, UInt64Type);

// Macro to generate specialized StaticFilter implementations for float types
// Floats require a wrapper type (OrderedFloat*) to implement Hash/Eq due to NaN semantics
macro_rules! float_static_filter {
    ($Name:ident, $ArrowType:ty, $OrderedType:ty) => {
        primitive_static_filter!($Name, $ArrowType, $OrderedType, <$OrderedType>::from);
    };
}

// Generate specialized filters for float types using ordered wrappers
float_static_filter!(Float32StaticFilter, Float32Type, OrderedFloat32);
float_static_filter!(Float64StaticFilter, Float64Type, OrderedFloat64);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow::array::{
        DictionaryArray, Float16Array, Int8Array, Int16Array, Int32Array, Int64Array,
        UInt8Array, UInt16Array, UInt64Array,
    };
    use half::f16;

    fn assert_contains(
        filter: &dyn StaticFilter,
        needles: &dyn Array,
        expected: Vec<Option<bool>>,
    ) -> Result<()> {
        assert_eq!(
            filter.contains(needles, false)?,
            BooleanArray::from(expected)
        );
        Ok(())
    }

    #[test]
    fn bitmap_filter_u8_handles_nulls() -> Result<()> {
        let haystack: ArrayRef = Arc::new(UInt8Array::from(vec![Some(1), None, Some(3)]));
        let filter = BitmapFilter::<UInt8Type>::try_new(&haystack)?;
        let needles = UInt8Array::from(vec![Some(1), Some(2), None, Some(3)]);

        assert_contains(&filter, &needles, vec![Some(true), None, None, Some(true)])?;
        assert_eq!(
            filter.contains(&needles, true)?,
            BooleanArray::from(vec![Some(false), None, None, Some(false)])
        );

        Ok(())
    }

    #[test]
    fn bitmap_filter_u8_handles_dictionary_needles() -> Result<()> {
        let haystack: ArrayRef = Arc::new(UInt8Array::from(vec![Some(1), None, Some(3)]));
        let filter = BitmapFilter::<UInt8Type>::try_new(&haystack)?;

        let keys = Int8Array::from(vec![Some(0), Some(1), None, Some(2)]);
        let values = Arc::new(UInt8Array::from(vec![Some(1), Some(2), Some(3)]));
        let needles = DictionaryArray::try_new(keys, values)?;

        assert_contains(&filter, &needles, vec![Some(true), None, None, Some(true)])
    }

    #[test]
    fn bitmap_filter_i8_handles_signed_boundaries_and_slices() -> Result<()> {
        let haystack: ArrayRef = Arc::new(
            Int8Array::from(vec![Some(99), Some(i8::MIN), None, Some(-1), Some(42)])
                .slice(1, 3),
        );
        let filter = BitmapFilter::<Int8Type>::try_new(&haystack)?;
        let needles =
            Int8Array::from(vec![Some(7), Some(i8::MIN), Some(-1), None]).slice(1, 3);

        assert_eq!(
            filter.contains(&needles, false)?,
            BooleanArray::from(vec![Some(true), Some(true), None])
        );
        assert_eq!(
            filter.contains(&needles, true)?,
            BooleanArray::from(vec![Some(false), Some(false), None])
        );

        Ok(())
    }

    #[test]
    fn bitmap_filter_u16_handles_boundaries_and_nulls() -> Result<()> {
        let haystack: ArrayRef = Arc::new(UInt16Array::from(vec![
            Some(0),
            None,
            Some(1024),
            Some(u16::MAX),
        ]));
        let filter = BitmapFilter::<UInt16Type>::try_new(&haystack)?;
        let needles =
            UInt16Array::from(vec![Some(0), Some(1), Some(1024), Some(u16::MAX), None]);

        assert_contains(
            &filter,
            &needles,
            vec![Some(true), None, Some(true), Some(true), None],
        )?;
        assert_eq!(
            filter.contains(&needles, true)?,
            BooleanArray::from(vec![Some(false), None, Some(false), Some(false), None])
        );

        Ok(())
    }

    #[test]
    fn bitmap_filter_i16_handles_signed_boundaries_and_slices() -> Result<()> {
        let haystack: ArrayRef = Arc::new(
            Int16Array::from(vec![
                Some(123),
                Some(i16::MIN),
                None,
                Some(-1),
                Some(i16::MAX),
            ])
            .slice(1, 4),
        );
        let filter = BitmapFilter::<Int16Type>::try_new(&haystack)?;
        let needles =
            Int16Array::from(vec![Some(0), Some(i16::MIN), Some(7), Some(i16::MAX)])
                .slice(1, 3);

        assert_eq!(
            filter.contains(&needles, false)?,
            BooleanArray::from(vec![Some(true), None, Some(true)])
        );
        assert_eq!(
            filter.contains(&needles, true)?,
            BooleanArray::from(vec![Some(false), None, Some(false)])
        );

        Ok(())
    }

    #[test]
    fn bitmap_filter_f16_handles_bit_patterns_and_slices() -> Result<()> {
        let nan_a = f16::from_bits(0x7e01);
        let nan_b = f16::from_bits(0x7e02);
        let haystack: ArrayRef = Arc::new(
            Float16Array::from(vec![
                Some(f16::from_f32(9.0)),
                Some(f16::from_f32(1.5)),
                None,
                Some(f16::from_f32(-0.0)),
                Some(nan_a),
            ])
            .slice(1, 4),
        );
        let filter = BitmapFilter::<Float16Type>::try_new(&haystack)?;
        let needles = Float16Array::from(vec![
            Some(f16::from_f32(0.0)),
            Some(f16::from_f32(-0.0)),
            Some(nan_a),
            Some(nan_b),
            None,
        ])
        .slice(1, 4);

        assert_eq!(
            filter.contains(&needles, false)?,
            BooleanArray::from(vec![Some(true), Some(true), None, None])
        );
        assert_eq!(
            filter.contains(&needles, true)?,
            BooleanArray::from(vec![Some(false), Some(false), None, None])
        );

        Ok(())
    }

    /// The bitmap's answers to `needles`, `IN` and `NOT IN`, match the hash
    /// set's.
    fn assert_matches_hash_set<T>(
        haystack: ArrayRef,
        needles: &dyn Array,
        hash_set: &dyn StaticFilter,
    ) -> Result<()>
    where
        T: RangeBitmapType,
    {
        let bitmap = RangeBitmapFilter::<T>::try_new(&haystack)?
            .expect("the list spans a short range");
        for negated in [false, true] {
            assert_eq!(
                bitmap.contains(needles, negated)?,
                hash_set.contains(needles, negated)?,
                "negated: {negated}"
            );
        }
        Ok(())
    }

    #[test]
    fn range_bitmap_filter_i64_matches_hash_set_with_nulls() -> Result<()> {
        // 51 keys over 1..=204_000, as a join on item keys pushes down.
        let mut keys: Vec<Option<i64>> = (0..51).map(|i| Some(1 + i * 3_997)).collect();
        for haystack_nulls in [false, true] {
            if haystack_nulls {
                keys.push(None);
            }
            let haystack: ArrayRef = Arc::new(Int64Array::from(keys.clone()));
            let mut needles: Vec<Option<i64>> =
                (-10..210_000).step_by(7).map(Some).collect();
            needles.extend(keys.iter().copied());
            needles.extend([
                None,
                Some(i64::MIN),
                Some(i64::MAX),
                Some(0),
                Some(204_000),
            ]);
            let needles = Int64Array::from(needles);
            let hash_set = Int64StaticFilter::try_new(&haystack)?;
            assert_matches_hash_set::<Int64Type>(haystack, &needles, &hash_set)?;
        }
        Ok(())
    }

    #[test]
    fn range_bitmap_filter_i32_spans_zero() -> Result<()> {
        let haystack: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(-40),
            Some(-1),
            Some(0),
            None,
            Some(17),
            Some(4_000),
        ]));
        let needles = Int32Array::from(vec![
            Some(i32::MIN),
            Some(-41),
            Some(-40),
            Some(-1),
            Some(0),
            Some(1),
            None,
            Some(17),
            Some(4_000),
            Some(4_001),
            Some(i32::MAX),
        ]);
        let hash_set = Int32StaticFilter::try_new(&haystack)?;
        assert_matches_hash_set::<Int32Type>(Arc::clone(&haystack), &needles, &hash_set)?;
        assert_contains(
            &RangeBitmapFilter::<Int32Type>::try_new(&haystack)?.unwrap(),
            &needles,
            vec![
                None,
                None,
                Some(true),
                Some(true),
                Some(true),
                None,
                None,
                Some(true),
                Some(true),
                None,
                None,
            ],
        )
    }

    #[test]
    fn range_bitmap_filter_u64_at_the_top_of_the_domain() -> Result<()> {
        let haystack: ArrayRef = Arc::new(UInt64Array::from(vec![
            u64::MAX - 70,
            u64::MAX - 3,
            u64::MAX,
        ]));
        let needles = UInt64Array::from(vec![
            0,
            1,
            u64::MAX - 71,
            u64::MAX - 70,
            u64::MAX - 4,
            u64::MAX - 3,
            u64::MAX,
        ]);
        let hash_set = UInt64StaticFilter::try_new(&haystack)?;
        assert_matches_hash_set::<UInt64Type>(haystack, &needles, &hash_set)
    }

    #[test]
    fn range_bitmap_filter_handles_dictionary_and_sliced_needles() -> Result<()> {
        let haystack: ArrayRef = Arc::new(Int64Array::from(vec![5, 9, 300]));
        let filter = RangeBitmapFilter::<Int64Type>::try_new(&haystack)?.unwrap();
        let keys = Int8Array::from(vec![Some(0), Some(1), None, Some(2)]);
        let values = Arc::new(Int64Array::from(vec![Some(9), Some(10), Some(300)]));
        let needles = DictionaryArray::try_new(keys, values)?;
        assert_contains(
            &filter,
            &needles,
            vec![Some(true), Some(false), None, Some(true)],
        )?;
        let needles = Int64Array::from(vec![1, 5, 6, 300, 301]).slice(1, 3);
        assert_contains(&filter, &needles, vec![Some(true), Some(false), Some(true)])
    }

    #[test]
    fn range_bitmap_filter_declines_empty_and_wide_lists() -> Result<()> {
        let empty: ArrayRef = Arc::new(Int64Array::from(Vec::<i64>::new()));
        assert!(RangeBitmapFilter::<Int64Type>::try_new(&empty)?.is_none());
        let nulls: ArrayRef = Arc::new(Int64Array::from(vec![None, None]));
        assert!(RangeBitmapFilter::<Int64Type>::try_new(&nulls)?.is_none());

        // A short list may span the minimum budget, and no more.
        let span = |width: i64| -> ArrayRef {
            Arc::new(Int64Array::from(vec![7, 7 + width - 1]))
        };
        let min_bits = RANGE_BITMAP_MIN_BITS as i64;
        assert!(RangeBitmapFilter::<Int64Type>::try_new(&span(min_bits))?.is_some());
        assert!(RangeBitmapFilter::<Int64Type>::try_new(&span(min_bits + 1))?.is_none());
        let wide: ArrayRef = Arc::new(Int64Array::from(vec![i64::MIN, i64::MAX]));
        assert!(RangeBitmapFilter::<Int64Type>::try_new(&wide)?.is_none());

        // A longer list may spend its bits per value, up to the maximum.
        let long = |values: i64, width: i64| -> ArrayRef {
            Arc::new(Int64Array::from_iter_values(
                (0..values - 1).chain([width - 1]),
            ))
        };
        let per_value = RANGE_BITMAP_BITS_PER_VALUE as i64;
        let values = 2 * min_bits / per_value;
        assert!(
            RangeBitmapFilter::<Int64Type>::try_new(&long(values, values * per_value))?
                .is_some()
        );
        assert!(
            RangeBitmapFilter::<Int64Type>::try_new(&long(
                values,
                values * per_value + 1
            ))?
            .is_none()
        );
        let max_bits = RANGE_BITMAP_MAX_BITS as i64;
        let values = 2 * max_bits / per_value;
        assert!(
            RangeBitmapFilter::<Int64Type>::try_new(&long(values, max_bits))?.is_some()
        );
        assert!(
            RangeBitmapFilter::<Int64Type>::try_new(&long(values, max_bits + 1))?
                .is_none()
        );
        Ok(())
    }
}
