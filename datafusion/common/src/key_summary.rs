// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A summary of a set of join keys that statistics can be tested against.
//!
//! The only question the statistics of a storage unit (a file, a row group, a page) answer about
//! a set of keys is whether the unit's bounds `[lo, hi]` hold one of them. For a budget of `N`
//! intervals, the cover of a key set that admits the fewest units is the one that leaves out the
//! `N - 1` largest gaps between consecutive keys. A [`KeySummary`] is that cover: the exact set of
//! keys, as runs of consecutive values, while there are at most `N` runs, and beyond that the runs
//! joined across all but the largest gaps.
//!
//! Every key lies in the cover; values that are not keys may too. A unit whose bounds meet no
//! interval of the cover holds no key.
//!
//! Keys are compared as unsigned 128-bit *ordinals* that preserve their order: integers and
//! integer-backed types (dates, times, timestamps, durations, decimals) by value, and strings and
//! binary by the first 16 bytes after the prefix that all keys share. Building costs one pass over
//! the keys to find their range and one more to place them: into a bitmap of the range when it is
//! dense, a sort when the keys are few, or else buckets of the range that keep each bucket's
//! smallest and largest key. No large build is sorted.

use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray};
use arrow::compute::cast;
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Int8Type, Int16Type, Int32Type, Int64Type, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimeUnit,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};

use crate::{Result, ScalarValue};

/// The default number of intervals a [`KeySummary`] of a hash join's build keys keeps.
pub const DEFAULT_MAX_INTERVALS: usize = 16384;

/// How the keys of a [`KeySummary`] map to ordinals, and which statistics compare with them.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KeyKind {
    /// Integers of any width and signedness, by value.
    Integer,
    /// A type backed by integers that compares only with itself by value: dates, times,
    /// durations and timestamps of one unit (in any time zone).
    Typed(DataType),
    /// Decimals of one scale, by their unscaled value.
    Decimal(i8),
    /// Strings and binary by their bytes: the first 16 bytes after this prefix, which every key
    /// starts with, as a big-endian number.
    Bytes(Vec<u8>),
}

impl KeyKind {
    /// The kind of keys of `data_type`, if it has one. Floating-point keys have none: NaN and
    /// signed zeros order differently in statistics and in joins. Booleans and nested types have
    /// none either.
    pub fn of(data_type: &DataType) -> Option<Self> {
        Some(match data_type {
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Self::Integer,
            DataType::Date32
            | DataType::Date64
            | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond)
            | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
            | DataType::Duration(_) => Self::Typed(data_type.clone()),
            DataType::Timestamp(unit, _) => Self::Typed(DataType::Timestamp(*unit, None)),
            DataType::Decimal32(_, scale)
            | DataType::Decimal64(_, scale)
            | DataType::Decimal128(_, scale)
            | DataType::Decimal256(_, scale) => Self::Decimal(*scale),
            DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_) => Self::Bytes(vec![]),
            DataType::Dictionary(_, value) => Self::of(value)?,
            _ => return None,
        })
    }

    /// Whether values of this kind and `other` compare: the same kind, whatever prefix strings
    /// have.
    fn compares_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bytes(_), Self::Bytes(_)) => true,
            _ => self == other,
        }
    }
}

/// A 256-bit decimal's unscaled value, saturated at the range of 128 bits, which keeps the order
/// of values if not every distinction between them.
#[inline]
fn saturated(value: arrow::datatypes::i256) -> i128 {
    value.to_i128().unwrap_or_else(|| {
        if value.is_negative() {
            i128::MIN
        } else {
            i128::MAX
        }
    })
}

/// The ordinal of a signed value: its order as an unsigned number.
#[inline]
fn signed(value: i128) -> u128 {
    (value as u128) ^ (1 << 127)
}

/// The bytes after the prefix that a string's ordinal holds.
const SUFFIX_BYTES: usize = 15;

/// The ordinal of `bytes` among strings whose keys all start with `prefix`: the first
/// [`SUFFIX_BYTES`] bytes after the prefix, zero-padded, strictly between the least ordinal,
/// that of strings before every string that starts with the prefix, and the greatest, that of
/// strings after them. Never decreases as `bytes` grows.
#[inline]
fn bytes_ordinal(prefix: &[u8], bytes: &[u8]) -> u128 {
    if let Some(rest) = bytes.strip_prefix(prefix) {
        let mut buffer = [0u8; 16];
        let len = rest.len().min(SUFFIX_BYTES);
        buffer[..len].copy_from_slice(&rest[..len]);
        // The suffix in the upper 15 bytes, and the lowest byte in the middle of its range.
        buffer[SUFFIX_BYTES] = 0x80;
        u128::from_be_bytes(buffer)
    } else if bytes < prefix {
        0
    } else {
        u128::MAX
    }
}

/// The suffix bytes that a key's ordinal holds: the inverse of [`bytes_ordinal`] for keys.
#[inline]
fn ordinal_suffix(ordinal: u128) -> [u8; SUFFIX_BYTES] {
    let bytes = ordinal.to_be_bytes();
    let mut suffix = [0u8; SUFFIX_BYTES];
    suffix.copy_from_slice(&bytes[..SUFFIX_BYTES]);
    suffix
}

/// `array` with dictionaries unpacked.
fn unpacked(array: &ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Dictionary(_, value) => Ok(cast(array, value)?),
        _ => Ok(Arc::clone(array)),
    }
}

/// Calls `f` with the index and ordinal of each non-null value of `array` as keys of `kind`
/// order it; `false` if the array's values do not compare with keys of `kind`.
fn visit(array: &dyn Array, kind: &KeyKind, mut f: impl FnMut(usize, u128)) -> bool {
    macro_rules! primitive {
        ($type:ty, $convert:expr) => {{
            let values = array.as_primitive::<$type>();
            let convert = $convert;
            match values.nulls() {
                None => values
                    .values()
                    .iter()
                    .enumerate()
                    .for_each(|(index, value)| f(index, convert(*value))),
                Some(nulls) => nulls
                    .valid_indices()
                    .for_each(|index| f(index, convert(values.value(index)))),
            }
        }};
    }
    macro_rules! integer {
        ($type:ty) => {
            primitive!($type, |value| signed(i128::from(value)))
        };
    }
    macro_rules! bytes {
        ($values:expr, $prefix:expr) => {{
            let values = $values;
            for index in 0..values.len() {
                if values.is_valid(index) {
                    let value: &[u8] = values.value(index).as_ref();
                    f(index, bytes_ordinal($prefix, value));
                }
            }
        }};
    }
    let data_type = array.data_type();
    let Some(array_kind) = KeyKind::of(data_type) else {
        return false;
    };
    if !array_kind.compares_with(kind) {
        return false;
    }
    match (data_type, kind) {
        (DataType::Int8, _) => integer!(Int8Type),
        (DataType::Int16, _) => integer!(Int16Type),
        (DataType::Int32, _) => integer!(Int32Type),
        (DataType::Int64, _) => integer!(Int64Type),
        (DataType::UInt8, _) => integer!(UInt8Type),
        (DataType::UInt16, _) => integer!(UInt16Type),
        (DataType::UInt32, _) => integer!(UInt32Type),
        (DataType::UInt64, _) => integer!(UInt64Type),
        (DataType::Date32, _) => integer!(Date32Type),
        (DataType::Date64, _) => integer!(Date64Type),
        (DataType::Time32(TimeUnit::Second), _) => integer!(Time32SecondType),
        (DataType::Time32(TimeUnit::Millisecond), _) => integer!(Time32MillisecondType),
        (DataType::Time64(TimeUnit::Microsecond), _) => integer!(Time64MicrosecondType),
        (DataType::Time64(TimeUnit::Nanosecond), _) => integer!(Time64NanosecondType),
        (DataType::Duration(TimeUnit::Second), _) => integer!(DurationSecondType),
        (DataType::Duration(TimeUnit::Millisecond), _) => {
            integer!(DurationMillisecondType)
        }
        (DataType::Duration(TimeUnit::Microsecond), _) => {
            integer!(DurationMicrosecondType)
        }
        (DataType::Duration(TimeUnit::Nanosecond), _) => integer!(DurationNanosecondType),
        (DataType::Timestamp(TimeUnit::Second, _), _) => integer!(TimestampSecondType),
        (DataType::Timestamp(TimeUnit::Millisecond, _), _) => {
            integer!(TimestampMillisecondType)
        }
        (DataType::Timestamp(TimeUnit::Microsecond, _), _) => {
            integer!(TimestampMicrosecondType)
        }
        (DataType::Timestamp(TimeUnit::Nanosecond, _), _) => {
            integer!(TimestampNanosecondType)
        }
        (DataType::Decimal32(_, _), _) => integer!(Decimal32Type),
        (DataType::Decimal64(_, _), _) => integer!(Decimal64Type),
        (DataType::Decimal128(_, _), _) => primitive!(Decimal128Type, signed),
        (DataType::Decimal256(_, _), _) => {
            // Saturating at the range of 128 bits keeps the order, if not every distinction.
            let values = array.as_primitive::<arrow::datatypes::Decimal256Type>();
            for index in 0..values.len() {
                if values.is_valid(index) {
                    let value = values.value(index);
                    f(index, signed(saturated(value)));
                }
            }
        }
        (DataType::Utf8, KeyKind::Bytes(prefix)) => {
            bytes!(array.as_string::<i32>(), prefix)
        }
        (DataType::LargeUtf8, KeyKind::Bytes(prefix)) => {
            bytes!(array.as_string::<i64>(), prefix)
        }
        (DataType::Utf8View, KeyKind::Bytes(prefix)) => {
            bytes!(array.as_string_view(), prefix)
        }
        (DataType::Binary, KeyKind::Bytes(prefix)) => {
            bytes!(array.as_binary::<i32>(), prefix)
        }
        (DataType::LargeBinary, KeyKind::Bytes(prefix)) => {
            bytes!(array.as_binary::<i64>(), prefix)
        }
        (DataType::BinaryView, KeyKind::Bytes(prefix)) => {
            bytes!(array.as_binary_view(), prefix)
        }
        (DataType::FixedSizeBinary(_), KeyKind::Bytes(prefix)) => {
            bytes!(array.as_fixed_size_binary(), prefix)
        }
        _ => return false,
    }
    true
}

/// The least and greatest ordinal of the non-null values of `arrays`, by Arrow's aggregate
/// kernels, with the prefix of `kind` set first if it is strings; `None` if there are none or
/// they do not compare with `kind`.
fn ordinal_range(arrays: &[ArrayRef], kind: &mut KeyKind) -> Option<(u128, u128)> {
    use arrow::compute::{max, min};
    if let KeyKind::Bytes(prefix) = kind {
        let mut range: Option<(Vec<u8>, Vec<u8>)> = None;
        for array in arrays {
            macro_rules! bounds {
                ($min:expr, $max:expr) => {{
                    let (lo, hi): (Option<&[u8]>, Option<&[u8]>) =
                        ($min.map(|v| v.as_ref()), $max.map(|v| v.as_ref()));
                    (lo, hi)
                }};
            }
            let (lo, hi) = match array.data_type() {
                DataType::Utf8 => {
                    let a = array.as_string::<i32>();
                    bounds!(arrow::compute::min_string(a), arrow::compute::max_string(a))
                }
                DataType::LargeUtf8 => {
                    let a = array.as_string::<i64>();
                    bounds!(arrow::compute::min_string(a), arrow::compute::max_string(a))
                }
                DataType::Utf8View => {
                    let a = array.as_string_view();
                    bounds!(
                        arrow::compute::min_string_view(a),
                        arrow::compute::max_string_view(a)
                    )
                }
                DataType::Binary => {
                    let a = array.as_binary::<i32>();
                    bounds!(arrow::compute::min_binary(a), arrow::compute::max_binary(a))
                }
                DataType::LargeBinary => {
                    let a = array.as_binary::<i64>();
                    bounds!(arrow::compute::min_binary(a), arrow::compute::max_binary(a))
                }
                DataType::BinaryView => {
                    let a = array.as_binary_view();
                    bounds!(
                        arrow::compute::min_binary_view(a),
                        arrow::compute::max_binary_view(a)
                    )
                }
                DataType::FixedSizeBinary(_) => {
                    let a = array.as_fixed_size_binary();
                    bounds!(
                        arrow::compute::min_fixed_size_binary(a),
                        arrow::compute::max_fixed_size_binary(a)
                    )
                }
                _ => return None,
            };
            let (Some(lo), Some(hi)) = (lo, hi) else {
                continue;
            };
            range = Some(match range {
                None => (lo.to_vec(), hi.to_vec()),
                Some((min, max)) => (
                    if lo < min.as_slice() {
                        lo.to_vec()
                    } else {
                        min
                    },
                    if hi > max.as_slice() {
                        hi.to_vec()
                    } else {
                        max
                    },
                ),
            });
        }
        let (min, max) = range?;
        *prefix = common_prefix(&min, &max).to_vec();
        return Some((bytes_ordinal(prefix, &min), bytes_ordinal(prefix, &max)));
    }
    let mut range: Option<(u128, u128)> = None;
    for array in arrays {
        macro_rules! primitive {
            ($type:ty, $convert:expr) => {{
                let values = array.as_primitive::<$type>();
                let convert = $convert;
                (min(values).map(convert), max(values).map(convert))
            }};
        }
        macro_rules! integer {
            ($type:ty) => {
                primitive!($type, |value| signed(i128::from(value)))
            };
        }
        let (lo, hi) = match array.data_type() {
            DataType::Int8 => integer!(Int8Type),
            DataType::Int16 => integer!(Int16Type),
            DataType::Int32 => integer!(Int32Type),
            DataType::Int64 => integer!(Int64Type),
            DataType::UInt8 => integer!(UInt8Type),
            DataType::UInt16 => integer!(UInt16Type),
            DataType::UInt32 => integer!(UInt32Type),
            DataType::UInt64 => integer!(UInt64Type),
            DataType::Date32 => integer!(Date32Type),
            DataType::Date64 => integer!(Date64Type),
            DataType::Time32(TimeUnit::Second) => integer!(Time32SecondType),
            DataType::Time32(TimeUnit::Millisecond) => integer!(Time32MillisecondType),
            DataType::Time64(TimeUnit::Microsecond) => integer!(Time64MicrosecondType),
            DataType::Time64(TimeUnit::Nanosecond) => integer!(Time64NanosecondType),
            DataType::Duration(TimeUnit::Second) => integer!(DurationSecondType),
            DataType::Duration(TimeUnit::Millisecond) => {
                integer!(DurationMillisecondType)
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                integer!(DurationMicrosecondType)
            }
            DataType::Duration(TimeUnit::Nanosecond) => integer!(DurationNanosecondType),
            DataType::Timestamp(TimeUnit::Second, _) => integer!(TimestampSecondType),
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                integer!(TimestampMillisecondType)
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                integer!(TimestampMicrosecondType)
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                integer!(TimestampNanosecondType)
            }
            DataType::Decimal32(_, _) => integer!(Decimal32Type),
            DataType::Decimal64(_, _) => integer!(Decimal64Type),
            DataType::Decimal128(_, _) => primitive!(Decimal128Type, signed),
            DataType::Decimal256(_, _) => primitive!(
                arrow::datatypes::Decimal256Type,
                |value: arrow::datatypes::i256| signed(saturated(value))
            ),
            _ => return None,
        };
        let (Some(lo), Some(hi)) = (lo, hi) else {
            continue;
        };
        range = Some(match range {
            None => (lo, hi),
            Some((least, greatest)) => (least.min(lo), greatest.max(hi)),
        });
    }
    range
}

/// The longest common prefix of `a` and `b`.
fn common_prefix<'a>(a: &'a [u8], b: &[u8]) -> &'a [u8] {
    let len = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    &a[..len]
}

/// Ranges no larger than this many values are summarized from a bitmap, whatever the number of
/// keys: 64 KiB of bits.
const MIN_BITMAP_BITS: u128 = 1 << 19;
/// A bitmap of a range has at most this many bits per key, and at most [`MAX_BITMAP_BITS`].
const BITMAP_BITS_PER_KEY: u128 = 64;
/// 32 MiB of bits.
const MAX_BITMAP_BITS: u128 = 1 << 28;
/// A union's bitmap has at most this many bits per interval it joins, and at most
/// [`MAX_BITMAP_BITS`]: cells finer than half the mean gap between the intervals, which
/// leaves a gap out only if it is among the smallest, and a cover cuts the largest.
const UNION_BITS_PER_INTERVAL: u128 = 4;
/// Sparse keys no more than this many are sorted rather than bucketed.
const MAX_SORTED_KEYS: usize = 1 << 13;
/// Sparse keys are placed in at most this many buckets of their range.
const MAX_BUCKETS: usize = 1 << 16;

/// The class of a gap of `gap` missing values for choosing the gaps a cover leaves out: exact for
/// gaps below 4,096, then within 1/16 of their size. Never decreases as the gap grows.
#[inline]
fn gap_class(gap: u128) -> usize {
    if gap < 4096 {
        gap as usize
    } else {
        let log = 127 - gap.leading_zeros() as usize;
        let mantissa = ((gap >> (log - 4)) & 15) as usize;
        4096 + (log - 12) * 16 + mantissa
    }
}

const GAP_CLASSES: usize = 4096 + (127 - 12) * 16 + 16;

/// Runs of consecutive keys, as offsets from the least key, in ascending order and separated by
/// at least one missing value. A source can be read twice.
trait Runs {
    fn each(&self, f: &mut dyn FnMut(u128, u128));
}

impl Runs for Vec<(u128, u128)> {
    fn each(&self, f: &mut dyn FnMut(u128, u128)) {
        for &(start, end) in self.iter() {
            f(start, end);
        }
    }
}

/// The runs of set bits of a bitmap.
struct BitmapRuns(Vec<u64>);

impl BitmapRuns {
    /// The first position at or after `from` whose bit is `set`, if any.
    fn next(&self, from: usize, set: bool) -> Option<usize> {
        let words = &self.0;
        let mut index = from / 64;
        let flip = |word: u64| if set { word } else { !word };
        let mut word = flip(*words.get(index)?) & (u64::MAX << (from % 64));
        loop {
            if word != 0 {
                return Some(index * 64 + word.trailing_zeros() as usize);
            }
            index += 1;
            word = flip(*words.get(index)?);
        }
    }
}

impl Runs for BitmapRuns {
    fn each(&self, f: &mut dyn FnMut(u128, u128)) {
        let bits = self.0.len() * 64;
        let mut from = 0;
        while let Some(start) = self.next(from, true) {
            let end = self.next(start, false).unwrap_or(bits);
            f(start as u128, (end - 1) as u128);
            from = end;
        }
    }
}

/// Sets the bits of `words` from position `from` to `to`, both included.
fn set_bits(words: &mut [u64], from: usize, to: usize) {
    let (first, last) = (from >> 6, to >> 6);
    let low = u64::MAX << (from & 63);
    let high = u64::MAX >> (63 - (to & 63));
    if first == last {
        words[first] |= low & high;
        return;
    }
    words[first] |= low;
    words[first + 1..last].fill(u64::MAX);
    words[last] |= high;
}

/// The runs of the cells of `2^shift` values of a range of `span + 1` values whose bits are set.
struct CellRuns {
    bits: BitmapRuns,
    shift: u32,
    span: u128,
}

impl Runs for CellRuns {
    fn each(&self, f: &mut dyn FnMut(u128, u128)) {
        let (shift, span) = (self.shift, self.span);
        let cell = (1u128 << shift) - 1;
        self.bits
            .each(&mut |start, end| f(start << shift, ((end << shift) | cell).min(span)));
    }
}

/// The intervals that cover `runs` in at most `max` intervals, cut at the largest gaps between
/// them of at least `min_gap` missing values, shifted by `base`; and whether every run kept its
/// own interval.
fn cover(
    runs: &dyn Runs,
    max: usize,
    base: u128,
    min_gap: u128,
) -> (Vec<(u128, u128)>, bool) {
    let max = max.max(1);
    // The number of runs, and of intervals if every gap that may be cut is.
    let mut runs_count = 0usize;
    let mut count = 0usize;
    let mut classes = vec![0usize; GAP_CLASSES];
    let mut last: Option<u128> = None;
    runs.each(&mut |start, end| {
        match last {
            Some(last) => {
                let gap = start - last - 1;
                if gap >= min_gap {
                    classes[gap_class(gap)] += 1;
                    count += 1;
                }
            }
            None => count += 1,
        }
        last = Some(end);
        runs_count += 1;
    });
    // Cut the gaps of the classes from `threshold` up: as many of the largest as fit in `max`,
    // and with what is left, gaps of the class below, the first that come.
    let (threshold, mut ties) = if count <= max {
        (0, 0)
    } else {
        let mut cuts = 0;
        let mut threshold = GAP_CLASSES;
        while threshold > 0 && cuts + classes[threshold - 1] < max {
            threshold -= 1;
            cuts += classes[threshold];
        }
        (threshold, max - 1 - cuts)
    };
    let mut intervals = Vec::with_capacity(count.min(max));
    let mut current: Option<(u128, u128)> = None;
    runs.each(&mut |start, end| {
        current = Some(match current {
            Some((first, last)) => {
                let gap = start - last - 1;
                let class = gap_class(gap);
                let cut = gap >= min_gap
                    && (class >= threshold || (ties > 0 && class + 1 == threshold));
                if cut && class < threshold {
                    ties -= 1;
                }
                if cut {
                    intervals.push((first, last));
                    (start, end)
                } else {
                    (first, end)
                }
            }
            None => (start, end),
        });
    });
    intervals.extend(current);
    let exact = intervals.len() == runs_count;
    for interval in &mut intervals {
        interval.0 += base;
        interval.1 += base;
    }
    (intervals, exact)
}

/// The number of values from `lo` to `hi` beyond `lo`, as a [`KeySummary`] of keys of their
/// type counts the gaps between keys: for the least gap that a unit with these bounds fits in
/// (see [`KeySummary::try_new_with_min_gap`]). `None` for strings and binary, whose ordinals
/// depend on the keys, for types without summaries, and if `hi` is below `lo` or either is
/// null.
pub fn ordinal_distance(lo: &ScalarValue, hi: &ScalarValue) -> Option<u128> {
    let kind = KeyKind::of(&lo.data_type())?;
    if matches!(kind, KeyKind::Bytes(_))
        || KeyKind::of(&hi.data_type()) != Some(kind.clone())
    {
        return None;
    }
    let ordinal = |value: &ScalarValue| {
        let array = unpacked(&value.to_array().ok()?).ok()?;
        let mut ordinal = None;
        visit(array.as_ref(), &kind, |_, value| ordinal = Some(value)).then_some(())?;
        ordinal
    };
    ordinal(hi)?.checked_sub(ordinal(lo)?)
}

/// A cover of a set of join keys by at most a given number of intervals, to test the bounds of
/// storage units against. See the [module documentation](self).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct KeySummary {
    kind: KeyKind,
    /// Closed intervals of ordinals, ascending, disjoint and not adjacent.
    intervals: Vec<(u128, u128)>,
    /// Whether every value in the intervals is a key.
    exact: bool,
}

impl fmt::Debug for KeySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeySummary")
            .field("kind", &self.kind)
            .field("intervals", &self.intervals.len())
            .field("exact", &self.exact)
            .finish()
    }
}

impl fmt::Display for KeySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {}",
            self.intervals.len(),
            if self.exact {
                "exact runs"
            } else {
                "intervals"
            }
        )
    }
}

impl KeySummary {
    /// The summary of the non-null values of `arrays`, which hold values of one type, in at most
    /// `max_intervals` intervals; `None` if keys of that type have no summary (see
    /// [`KeyKind::of`]) or `arrays` is empty.
    pub fn try_new(arrays: &[ArrayRef], max_intervals: usize) -> Result<Option<Self>> {
        Self::try_new_with_min_gap(arrays, max_intervals, 0)
    }

    /// [`Self::try_new`], leaving out only gaps of at least `min_gap` missing values: the
    /// fewest values that the bounds of a unit to prune span, as of the narrowest pages of the
    /// probe side. A unit fits only in a gap at least as wide as it, so narrower gaps prune
    /// nothing, and a build whose keys leave none has one interval.
    pub fn try_new_with_min_gap(
        arrays: &[ArrayRef],
        max_intervals: usize,
        min_gap: u128,
    ) -> Result<Option<Self>> {
        let Some(first) = arrays.first() else {
            return Ok(None);
        };
        let Some(mut kind) = KeyKind::of(first.data_type()) else {
            return Ok(None);
        };
        if arrays
            .iter()
            .any(|array| KeyKind::of(array.data_type()).as_ref() != Some(&kind))
        {
            return Ok(None);
        }
        let arrays = arrays.iter().map(unpacked).collect::<Result<Vec<_>>>()?;
        // The number of keys and their least and greatest ordinal.
        let keys: usize = arrays
            .iter()
            .map(|array| array.len() - array.null_count())
            .sum();
        if keys == 0 {
            return Ok(Some(Self {
                kind,
                intervals: vec![],
                exact: true,
            }));
        }
        // Keys whose range cannot be found have no summary: an empty one would hold no key.
        let Some((least, greatest)) = ordinal_range(&arrays, &mut kind) else {
            return Ok(None);
        };
        let span = greatest - least;
        let bitmap_bits =
            (keys as u128 * BITMAP_BITS_PER_KEY).clamp(MIN_BITMAP_BITS, MAX_BITMAP_BITS);
        let (intervals, exact) = if span < bitmap_bits {
            let mut words = vec![0u64; (span as usize >> 6) + 1];
            for array in &arrays {
                visit(array.as_ref(), &kind, |_, ordinal| {
                    let offset = (ordinal - least) as usize;
                    words[offset >> 6] |= 1 << (offset & 63);
                });
            }
            cover(&BitmapRuns(words), max_intervals, least, min_gap)
        } else if keys <= MAX_SORTED_KEYS {
            let mut values = Vec::with_capacity(keys);
            for array in &arrays {
                visit(array.as_ref(), &kind, |_, ordinal| {
                    values.push(ordinal - least)
                });
            }
            values.sort_unstable();
            values.dedup();
            let mut runs: Vec<(u128, u128)> = Vec::with_capacity(values.len());
            for value in values {
                match runs.last_mut() {
                    Some((_, end)) if *end + 1 == value => *end = value,
                    _ => runs.push((value, value)),
                }
            }
            cover(&runs, max_intervals, least, min_gap)
        } else {
            // Buckets of 2^shift values, at most `MAX_BUCKETS` of them and at least 16 per
            // interval kept.
            let target =
                max_intervals.saturating_mul(16).clamp(1024, MAX_BUCKETS) as u128;
            let mut shift = 0u32;
            while (span >> shift) >= target {
                shift += 1;
            }
            let buckets = (span >> shift) as usize + 1;
            // Each bucket's least and greatest offset, side by side: of 64 bits when the
            // range allows, which keeps the buckets in a quarter of the memory.
            let bounds: Vec<(u128, u128)> = if span <= u128::from(u64::MAX) {
                let mut cells = vec![(u64::MAX, 0u64); buckets];
                for array in &arrays {
                    visit(array.as_ref(), &kind, |_, ordinal| {
                        let offset = (ordinal - least) as u64;
                        let cell = &mut cells[(offset >> shift) as usize];
                        cell.0 = cell.0.min(offset);
                        cell.1 = cell.1.max(offset);
                    });
                }
                cells
                    .into_iter()
                    .map(|(low, high)| (u128::from(low), u128::from(high)))
                    .collect()
            } else {
                let mut cells = vec![(u128::MAX, 0u128); buckets];
                for array in &arrays {
                    visit(array.as_ref(), &kind, |_, ordinal| {
                        let offset = ordinal - least;
                        let cell = &mut cells[(offset >> shift) as usize];
                        cell.0 = cell.0.min(offset);
                        cell.1 = cell.1.max(offset);
                    });
                }
                cells
            };
            let mut runs: Vec<(u128, u128)> = Vec::with_capacity(buckets);
            let mut singletons = true;
            for (low, high) in bounds {
                // An empty bucket's low is above its high.
                if low > high {
                    continue;
                }
                singletons &= low == high;
                match runs.last_mut() {
                    Some((_, end)) if *end + 1 == low => *end = high,
                    _ => runs.push((low, high)),
                }
            }
            let (intervals, exact) = cover(&runs, max_intervals, least, min_gap);
            (intervals, exact && singletons)
        };
        Ok(Some(Self {
            kind,
            intervals,
            exact,
        }))
    }

    /// The union of `summaries`, of keys that compare, in at most `max_intervals` intervals;
    /// `None` if their keys do not compare.
    pub fn union(summaries: &[&KeySummary], max_intervals: usize) -> Option<Self> {
        Self::union_with_min_gap(summaries, max_intervals, 0)
    }

    /// [`Self::union`], leaving out only gaps of at least `min_gap` missing values, as
    /// [`Self::try_new_with_min_gap`] does.
    pub fn union_with_min_gap(
        summaries: &[&KeySummary],
        max_intervals: usize,
        min_gap: u128,
    ) -> Option<Self> {
        let first = summaries.first()?;
        if summaries
            .iter()
            .any(|summary| !summary.kind.compares_with(&first.kind))
        {
            return None;
        }
        // Strings are compared after the prefix that all the summaries' keys share.
        let kind = match &first.kind {
            KeyKind::Bytes(_) => {
                let mut prefix: Option<&[u8]> = None;
                for summary in summaries {
                    if let KeyKind::Bytes(other) = &summary.kind
                        && !summary.intervals.is_empty()
                    {
                        prefix = Some(match prefix {
                            None => other,
                            Some(prefix) => common_prefix(prefix, other),
                        });
                    }
                }
                KeyKind::Bytes(prefix.unwrap_or_default().to_vec())
            }
            kind => kind.clone(),
        };
        // Each summary's intervals ascend and are disjoint: merged as they come, rather than
        // sorted together, the intervals of every summary make runs in one pass.
        let mut exact = true;
        let mut lists: Vec<Vec<(u128, u128)>> = Vec::with_capacity(summaries.len());
        for summary in summaries {
            exact &= summary.exact;
            match (&summary.kind, &kind) {
                (KeyKind::Bytes(from), KeyKind::Bytes(to))
                    if from != to && !summary.intervals.is_empty() =>
                {
                    // `to` is a prefix of `from`: the bytes of `from` after it come first, which
                    // keeps the intervals in order.
                    let extra = &from[to.len()..];
                    let rebase = |ordinal: u128| {
                        let mut bytes = extra.to_vec();
                        bytes.extend_from_slice(&ordinal_suffix(ordinal));
                        bytes_ordinal(&[], &bytes)
                    };
                    exact = false;
                    lists.push(
                        summary
                            .intervals
                            .iter()
                            .map(|&(start, end)| (rebase(start), rebase(end)))
                            .collect(),
                    );
                }
                _ => lists.push(summary.intervals.clone()),
            }
        }
        let (Some(least), Some(greatest)) = (
            lists
                .iter()
                .filter_map(|list| list.first())
                .map(|&(start, _)| start)
                .min(),
            lists
                .iter()
                .filter_map(|list| list.last())
                .map(|&(_, end)| end)
                .max(),
        ) else {
            return Some(Self {
                kind,
                intervals: vec![],
                exact: true,
            });
        };
        // The summaries of the partitions of a hash join's build each hold every so many of
        // its keys, without runs: many intervals, which a bitmap of their range joins in one
        // pass, as `try_new` summarizes keys. A range wider than the bitmap is divided into
        // as many cells, and a cell that an interval meets is covered whole.
        let count: usize = lists.iter().map(Vec::len).sum();
        let span = greatest - least;
        let bitmap_bits = (count as u128 * UNION_BITS_PER_INTERVAL)
            .clamp(MIN_BITMAP_BITS, MAX_BITMAP_BITS);
        let mut shift = 0u32;
        while (span >> shift) >= bitmap_bits {
            shift += 1;
        }
        let mut words = vec![0u64; ((span >> shift) as usize >> 6) + 1];
        for &(start, end) in lists.iter().flatten() {
            set_bits(
                &mut words,
                ((start - least) >> shift) as usize,
                ((end - least) >> shift) as usize,
            );
        }
        let (mut intervals, kept) = cover(
            &CellRuns {
                bits: BitmapRuns(words),
                shift,
                span,
            },
            max_intervals,
            least,
            min_gap,
        );
        if shift > 0 {
            // Each interval holds whole intervals of the summaries, as their cells are runs of
            // it: it starts at the first of them and ends at the last, as at keys.
            let mut tight = vec![(u128::MAX, 0u128); intervals.len()];
            for list in &lists {
                let mut at = 0;
                for &(start, end) in list {
                    while intervals[at].1 < start {
                        at += 1;
                    }
                    tight[at] = (tight[at].0.min(start), tight[at].1.max(end));
                }
            }
            intervals = tight;
        }
        let kept = kept && shift == 0;
        Some(Self {
            kind,
            intervals,
            exact: exact && kept,
        })
    }

    /// How the keys compare.
    pub fn kind(&self) -> &KeyKind {
        &self.kind
    }

    /// The summary in bytes, which [`Self::try_from_bytes`] reads back: for plans that carry a
    /// summary to another process.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![1u8];
        let mut put = |tag: u8, payload: &[u8]| {
            bytes.push(tag);
            bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            bytes.extend_from_slice(payload);
        };
        match &self.kind {
            KeyKind::Integer => put(0, &[]),
            KeyKind::Typed(data_type) => put(1, data_type.to_string().as_bytes()),
            KeyKind::Decimal(scale) => put(2, &scale.to_le_bytes()),
            KeyKind::Bytes(prefix) => put(3, prefix),
        }
        bytes.push(u8::from(self.exact));
        bytes.extend_from_slice(&(self.intervals.len() as u64).to_le_bytes());
        for (start, end) in &self.intervals {
            bytes.extend_from_slice(&start.to_le_bytes());
            bytes.extend_from_slice(&end.to_le_bytes());
        }
        bytes
    }

    /// The summary that [`Self::to_bytes`] wrote.
    pub fn try_from_bytes(bytes: &[u8]) -> Result<Self> {
        use crate::DataFusionError;
        let invalid = || {
            DataFusionError::Plan(format!("invalid key summary of {} bytes", bytes.len()))
        };
        /// The bytes not read yet.
        struct Reader<'a>(&'a [u8]);
        impl<'a> Reader<'a> {
            fn take(&mut self, len: usize) -> Option<&'a [u8]> {
                if self.0.len() < len {
                    return None;
                }
                let (head, tail) = self.0.split_at(len);
                self.0 = tail;
                Some(head)
            }
            fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
                self.take(N)?.try_into().ok()
            }
        }
        let mut reader = Reader(bytes);
        if reader.array::<1>() != Some([1]) {
            return Err(invalid());
        }
        let tag = reader.array::<1>().ok_or_else(invalid)?[0];
        let len = u32::from_le_bytes(reader.array().ok_or_else(invalid)?) as usize;
        let payload = reader.take(len).ok_or_else(invalid)?;
        let kind = match tag {
            0 => KeyKind::Integer,
            1 => {
                let text = std::str::from_utf8(payload).map_err(|_| invalid())?;
                KeyKind::Typed(text.parse::<DataType>().map_err(|e| {
                    DataFusionError::Plan(format!("invalid key summary type {text}: {e}"))
                })?)
            }
            2 => KeyKind::Decimal(i8::from_le_bytes(
                payload.try_into().map_err(|_| invalid())?,
            )),
            3 => KeyKind::Bytes(payload.to_vec()),
            _ => return Err(invalid()),
        };
        let exact = reader.array::<1>().ok_or_else(invalid)?[0] != 0;
        let count = u64::from_le_bytes(reader.array().ok_or_else(invalid)?) as usize;
        if count.checked_mul(32) != Some(reader.0.len()) {
            return Err(invalid());
        }
        let mut intervals = Vec::with_capacity(count);
        for _ in 0..count {
            let start = u128::from_le_bytes(reader.array().ok_or_else(invalid)?);
            let end = u128::from_le_bytes(reader.array().ok_or_else(invalid)?);
            intervals.push((start, end));
        }
        if intervals.windows(2).any(|pair| pair[0].1 >= pair[1].0)
            || intervals.iter().any(|(start, end)| start > end)
        {
            return Err(invalid());
        }
        Ok(Self {
            kind,
            intervals,
            exact,
        })
    }

    /// The number of intervals of the cover.
    pub fn num_intervals(&self) -> usize {
        self.intervals.len()
    }

    /// Whether the cover holds no value: there are no keys.
    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    /// Whether every value the cover holds is a key: the summary is the exact set.
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// The share of the summary's range, from its least value to its greatest, that its gaps
    /// hold beyond `min_gap` values each: where a unit of values `min_gap` wide, such as a
    /// page, can lie between keys, so that the summary rules it out and the keys' bounds do not.
    /// 0 for a summary of fewer than two intervals.
    pub fn gap_share(&self, min_gap: u128) -> f64 {
        let (Some(first), Some(last)) = (self.intervals.first(), self.intervals.last())
        else {
            return 0.0;
        };
        let range = (last.1 - first.0).saturating_add(1) as f64;
        let held: f64 = self
            .intervals
            .windows(2)
            .map(|pair| (pair[1].0 - pair[0].1 - 1).saturating_sub(min_gap) as f64)
            .sum();
        held / range
    }

    /// Distinct non-null integer-backed keys in ascending order, without expanding
    /// more than `limit` values. Returns `None` unless the entire set can be
    /// recovered. Dates and times use their physical units, decimals their unscaled
    /// values. Byte ordinals truncate suffixes. The end points of the decimal
    /// domain may represent saturated Decimal256 values.
    pub fn exact_integer_keys(
        &self,
        limit: usize,
    ) -> Option<impl Iterator<Item = i128> + '_> {
        if !self.exact
            || self.intervals.len() > limit
            || matches!(self.kind, KeyKind::Bytes(_))
            || (matches!(self.kind, KeyKind::Decimal(_))
                && (self.intervals.first().is_some_and(|i| i.0 == 0)
                    || self.intervals.last().is_some_and(|i| i.1 == u128::MAX)))
        {
            return None;
        }
        // Check closed intervals before yielding any key. Even the full u128
        // domain must fail the budget check without overflowing its length.
        let mut left = limit;
        for &(lo, hi) in &self.intervals {
            if hi - lo >= left as u128 {
                return None;
            }
            left -= (hi - lo) as usize + 1;
        }
        Some(
            self.intervals
                .iter()
                .flat_map(|&(lo, hi)| lo..=hi)
                .map(|ordinal| (ordinal ^ (1 << 127)) as i128),
        )
    }

    /// The number of keys, if the summary is exact.
    pub fn num_keys(&self) -> Option<u128> {
        self.exact.then(|| {
            self.intervals
                .iter()
                .map(|(start, end)| end - start + 1)
                .sum()
        })
    }

    /// The bytes the summary holds.
    pub fn size(&self) -> usize {
        size_of::<Self>()
            + self.intervals.capacity() * size_of::<(u128, u128)>()
            + match &self.kind {
                KeyKind::Bytes(prefix) => prefix.capacity(),
                _ => 0,
            }
    }

    /// Whether an interval of the cover meets the ordinals `[lo, hi]`; true if `lo > hi`.
    #[inline]
    fn meets(&self, lo: u128, hi: u128) -> bool {
        if lo > hi {
            return true;
        }
        let index = self.intervals.partition_point(|&(_, end)| end < lo);
        index < self.intervals.len() && self.intervals[index].0 <= hi
    }

    /// The ordinal of each row of `array`, `None` where it is null; `None` if its values do not
    /// compare with the keys.
    fn ordinals(&self, array: &ArrayRef) -> Option<Vec<Option<u128>>> {
        let array = unpacked(array).ok()?;
        let mut ordinals = vec![None; array.len()];
        visit(array.as_ref(), &self.kind, |index, ordinal| {
            ordinals[index] = Some(ordinal)
        })
        .then_some(ordinals)
    }

    /// For each row of `mins` and `maxes`, the bounds of the values of a unit, whether the unit
    /// may hold a key: false only if both bounds are known, compare with the keys, and meet no
    /// interval of the cover.
    pub fn may_contain(&self, mins: &ArrayRef, maxes: &ArrayRef) -> BooleanArray {
        let rows = mins.len().min(maxes.len());
        match (self.ordinals(mins), self.ordinals(maxes)) {
            (Some(lows), Some(highs)) => lows
                .into_iter()
                .zip(highs)
                .take(rows)
                .map(|bounds| match bounds {
                    (Some(lo), Some(hi)) => Some(self.meets(lo, hi)),
                    _ => Some(true),
                })
                .collect(),
            _ => BooleanArray::from(vec![true; rows]),
        }
    }

    /// Whether a unit whose values lie within `[lo, hi]` may hold a key: false only if both
    /// bounds are non-null, compare with the keys, and meet no interval of the cover.
    pub fn may_contain_scalars(&self, lo: &ScalarValue, hi: &ScalarValue) -> bool {
        if lo.is_null() || hi.is_null() {
            return true;
        }
        let (Ok(lo), Ok(hi)) = (lo.to_array(), hi.to_array()) else {
            return true;
        };
        self.may_contain(&lo, &hi).value(0)
    }

    /// For each row of `values`, whether it lies in the cover: true for every key; false for
    /// nulls and, if the summary is exact, for every value that is not a key. Values that do not
    /// compare with the keys are all in it.
    pub fn contains(&self, values: &ArrayRef) -> BooleanArray {
        match self.ordinals(values) {
            Some(ordinals) => ordinals
                .into_iter()
                .map(|ordinal| Some(ordinal.is_some_and(|o| self.meets(o, o))))
                .collect(),
            None => BooleanArray::from(vec![true; values.len()]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BinaryArray, Date32Array, Decimal128Array, Decimal256Array, DictionaryArray,
        Int8Array, Int32Array, Int64Array, StringArray, StringViewArray,
        TimestampMicrosecondArray, UInt64Array,
    };
    use arrow::datatypes::{Int32Type as DictKey, i256};

    /// The cost of summarizing build keys at two interval budgets, for the default: run with
    /// `cargo test -p datafusion-common --release key_summary_budget_cost -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore = "timing, not a check"]
    fn key_summary_budget_cost() {
        use crate::instant::Instant;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for (rows, distinct) in [
            (1_000usize, 100u64),
            (100_000, 1_000),
            (100_000, 10_000),
            (1_000_000, 10_000),
            (1_000_000, 100_000),
            (10_000_000, 1_000_000),
        ] {
            let keys: Vec<i64> = (0..rows).map(|_| (next(distinct) * 7) as i64).collect();
            let array: ArrayRef = Arc::new(Int64Array::from(keys));
            for budget in [1024, 16_384, 65_536] {
                let started = Instant::now();
                let runs = if rows <= 100_000 { 20 } else { 3 };
                let mut intervals = 0;
                for _ in 0..runs {
                    let summary =
                        KeySummary::try_new(std::slice::from_ref(&array), budget)
                            .unwrap()
                            .unwrap();
                    intervals = summary.num_intervals();
                }
                println!(
                    "rows {rows} distinct {distinct} budget {budget}: {:.3} ms, {intervals} intervals",
                    started.elapsed().as_secs_f64() * 1e3 / runs as f64
                );
            }
        }
    }

    /// A small deterministic generator, so that failures reproduce.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn build(arrays: &[ArrayRef], max: usize) -> KeySummary {
        KeySummary::try_new(arrays, max).unwrap().unwrap()
    }

    /// The invariants of a cover of `keys` (ordinals) in at most `max` intervals.
    fn check_cover(summary: &KeySummary, keys: &[u128], max: usize) {
        let intervals = &summary.intervals;
        assert!(intervals.len() <= max.max(1), "{} > {max}", intervals.len());
        for window in intervals.windows(2) {
            assert!(window[0].0 <= window[0].1);
            assert!(window[0].1 + 1 < window[1].0, "not disjoint: {window:?}");
        }
        for &key in keys {
            assert!(summary.meets(key, key), "key {key} outside the cover");
        }
        let mut distinct = keys.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if summary.is_exact() {
            assert_eq!(summary.num_keys(), Some(distinct.len() as u128));
        }
        // Every interval starts and ends at a key.
        for &(start, end) in intervals {
            assert!(distinct.binary_search(&start).is_ok());
            assert!(distinct.binary_search(&end).is_ok());
        }
    }

    /// The fewest values any cover of `keys` by `max` intervals holds.
    fn optimal_size(keys: &[u128], max: usize) -> u128 {
        let mut distinct = keys.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.is_empty() {
            return 0;
        }
        let mut gaps: Vec<u128> = distinct.windows(2).map(|w| w[1] - w[0] - 1).collect();
        gaps.sort_unstable_by(|a, b| b.cmp(a));
        let left_out: u128 = gaps.iter().take(max.max(1) - 1).sum();
        distinct.last().unwrap() - distinct[0] + 1 - left_out
    }

    fn size(summary: &KeySummary) -> u128 {
        summary.intervals.iter().map(|(s, e)| e - s + 1).sum()
    }

    #[test]
    fn integer_covers_against_brute_force() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for case in 0..400 {
            // Dense, clustered and sparse keys over ranges from tiny to wide.
            let count = [0, 1, 2, 10, 100, 1000, 5000, 20_000][case % 8];
            let range = [16u64, 1000, 100_000, 1 << 40][(case / 8) % 4];
            let cluster = case % 3 == 0;
            let max = [1, 2, 7, 64, 1024, 100_000][(case / 32) % 6];
            let mut values: Vec<Option<i64>> = (0..count)
                .map(|_| {
                    if rng.below(10) == 0 {
                        return None;
                    }
                    let base = if cluster {
                        (rng.below(8) * (range / 8)) as i64
                    } else {
                        0
                    };
                    Some(
                        base + rng.below(if cluster { range / 64 + 1 } else { range })
                            as i64
                            - (range / 2) as i64,
                    )
                })
                .collect();
            if case % 5 == 0 {
                values.extend(values.clone());
            }
            let array: ArrayRef = Arc::new(Int64Array::from(values.clone()));
            let summary = build(&[Arc::clone(&array)], max);
            let keys: Vec<u128> =
                values.iter().flatten().map(|&v| signed(v.into())).collect();
            check_cover(&summary, &keys, max);
            let optimal = optimal_size(&keys, max);
            assert!(size(&summary) >= optimal);
            // Gaps below 4096 are classified exactly: the cover can only be wider than the
            // optimum by gaps tied at its threshold or within 1/16 of the larger ones.
            if range <= 1000 && !summary.is_exact() {
                let distinct = {
                    let mut d = keys.clone();
                    d.sort_unstable();
                    d.dedup();
                    d
                };
                let span = distinct.last().unwrap() - distinct[0] + 1;
                assert!(size(&summary) <= span);
            }
            // Containment of brute-force bounds: a unit holding a key is never ruled out.
            let mut sorted: Vec<i64> = values.iter().flatten().copied().collect();
            sorted.sort_unstable();
            for _ in 0..50 {
                let lo = rng.below(range + 10) as i64 - (range / 2) as i64 - 5;
                let hi = lo + rng.below(range / 4 + 2) as i64;
                let holds = sorted.iter().any(|v| *v >= lo && *v <= hi);
                let may = summary.may_contain_scalars(
                    &ScalarValue::Int64(Some(lo)),
                    &ScalarValue::Int64(Some(hi)),
                );
                assert!(may || !holds, "case {case}: [{lo}, {hi}] holds a key");
                if summary.is_exact() {
                    assert_eq!(may, holds, "exact case {case}: [{lo}, {hi}]");
                }
            }
            // Membership of values.
            let probe: ArrayRef = Arc::new(Int64Array::from(
                (0..200)
                    .map(|_| Some(rng.below(range + 10) as i64 - (range / 2) as i64 - 5))
                    .chain(std::iter::once(None))
                    .collect::<Vec<_>>(),
            ));
            let contains = summary.contains(&probe);
            let probe = probe.as_primitive::<Int64Type>();
            for index in 0..probe.len() {
                if probe.is_null(index) {
                    assert!(!contains.value(index));
                    continue;
                }
                let is_key = sorted.binary_search(&probe.value(index)).is_ok();
                if is_key {
                    assert!(contains.value(index));
                }
                if summary.is_exact() {
                    assert_eq!(contains.value(index), is_key);
                }
            }
        }
    }

    #[test]
    fn distinct_gaps_give_the_optimal_cover() {
        // Keys whose gaps are all different sizes below 4096: the cover is the optimum.
        let mut keys = vec![0i64];
        for gap in 1..200 {
            keys.push(keys.last().unwrap() + gap * 7 % 199 + 2);
        }
        let array: ArrayRef = Arc::new(Int64Array::from(keys.clone()));
        let ordinals: Vec<u128> = keys.iter().map(|&k| signed(k.into())).collect();
        for max in [1, 2, 3, 10, 50, 199, 200, 500] {
            let summary = build(&[Arc::clone(&array)], max);
            check_cover(&summary, &ordinals, max);
            assert_eq!(size(&summary), optimal_size(&ordinals, max), "max {max}");
            assert_eq!(summary.num_intervals(), max.min(200));
            assert_eq!(summary.is_exact(), max >= 200);
        }
    }

    #[test]
    fn every_path_covers_its_keys() {
        // A dense range (bitmap), few sparse keys (sort) and many sparse keys (buckets).
        let mut rng = Rng(42);
        let dense: Vec<i64> = (0..100_000).map(|_| rng.below(300_000) as i64).collect();
        let few: Vec<i64> = (0..5000).map(|_| (rng.next() >> 4) as i64).collect();
        let many: Vec<i64> = (0..200_000).map(|_| (rng.next() >> 4) as i64).collect();
        let runs: Vec<i64> = (0..50)
            .flat_map(|run| (0..1000).map(move |i| run * 1_000_000_000 + i))
            .collect();
        for values in [dense, few, many, runs] {
            let array: ArrayRef = Arc::new(Int64Array::from(values.clone()));
            let keys: Vec<u128> = values.iter().map(|&v| signed(v.into())).collect();
            for max in [1, 16, 1024, 1 << 20] {
                let summary = build(&[Arc::clone(&array)], max);
                check_cover(&summary, &keys, max);
            }
        }
        // Runs of consecutive keys are summarized exactly by one interval each, however many.
        let values: Vec<i64> = (0..50)
            .flat_map(|run| (0..1000).map(move |i| run * 1_000_000_000 + i))
            .collect();
        let summary = build(&[Arc::new(Int64Array::from(values)) as ArrayRef], 64);
        assert_eq!(summary.num_intervals(), 50);
    }

    #[test]
    fn tied_gaps_fill_the_budget() {
        // Keys 10 apart: every gap is the same, and the cover still has as many intervals as
        // it may.
        let values: Vec<i64> = (0..5000).map(|i| i * 10).collect();
        let keys: Vec<u128> = values.iter().map(|&v| signed(v.into())).collect();
        let array: ArrayRef = Arc::new(Int64Array::from(values));
        for max in [2, 100, 1024] {
            let summary = build(&[Arc::clone(&array)], max);
            assert_eq!(summary.num_intervals(), max);
            check_cover(&summary, &keys, max);
            assert_eq!(size(&summary), optimal_size(&keys, max));
        }
    }

    #[test]
    fn bitmap_runs_at_word_boundaries() {
        for (start, end) in [(0, 63), (0, 64), (63, 64), (64, 127), (5, 200), (127, 128)]
        {
            let values: Vec<i64> = (start..=end).chain([300, 301, 1000]).collect();
            let array: ArrayRef = Arc::new(Int64Array::from(values));
            let summary = build(&[array], 100);
            let base = signed(i128::from(start));
            assert_eq!(
                summary.intervals,
                vec![
                    (base, base + (end - start) as u128),
                    (base + (300 - start) as u128, base + (301 - start) as u128),
                    (base + (1000 - start) as u128, base + (1000 - start) as u128),
                ],
                "{start}..={end}"
            );
        }
    }

    #[test]
    fn nulls_and_empty_builds() {
        let nulls: ArrayRef = Arc::new(Int32Array::from(vec![None, None]));
        let empty: ArrayRef = Arc::new(Int32Array::from(Vec::<i32>::new()));
        for array in [nulls, empty] {
            let summary = build(&[array], 10);
            assert!(summary.is_empty());
            assert!(summary.is_exact());
            assert!(!summary.may_contain_scalars(
                &ScalarValue::Int32(Some(i32::MIN)),
                &ScalarValue::Int32(Some(i32::MAX))
            ));
            // Unknown bounds keep the unit.
            assert!(summary.may_contain_scalars(
                &ScalarValue::Int32(None),
                &ScalarValue::Int32(Some(1))
            ));
        }
        assert!(KeySummary::try_new(&[], 10).unwrap().is_none());
    }

    #[test]
    fn types_without_summaries() {
        use arrow::array::{BooleanArray as B, Float64Array};
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0]));
        let booleans: ArrayRef = Arc::new(B::from(vec![true]));
        assert!(KeySummary::try_new(&[floats], 10).unwrap().is_none());
        assert!(KeySummary::try_new(&[booleans], 10).unwrap().is_none());
    }

    #[test]
    fn integers_compare_across_widths_but_not_with_other_types() {
        let keys: ArrayRef = Arc::new(Int64Array::from(vec![10, 20, 30]));
        let summary = build(&[keys], 10);
        let check =
            |lo: ScalarValue, hi: ScalarValue| summary.may_contain_scalars(&lo, &hi);
        assert!(check(
            ScalarValue::Int8(Some(15)),
            ScalarValue::Int8(Some(25))
        ));
        assert!(!check(
            ScalarValue::Int8(Some(11)),
            ScalarValue::Int8(Some(19))
        ));
        assert!(!check(
            ScalarValue::UInt64(Some(31)),
            ScalarValue::UInt64(Some(u64::MAX))
        ));
        assert!(!check(
            ScalarValue::Int32(Some(-5)),
            ScalarValue::Int32(Some(9))
        ));
        // Another kind of value is never ruled out.
        assert!(check(
            ScalarValue::Date32(Some(11)),
            ScalarValue::Date32(Some(19))
        ));
        assert!(check(
            ScalarValue::Utf8(Some("a".into())),
            ScalarValue::Utf8(Some("b".into()))
        ));
        // Bounds that are out of order keep the unit.
        assert!(check(
            ScalarValue::Int8(Some(19)),
            ScalarValue::Int8(Some(11))
        ));
    }

    #[test]
    fn typed_and_decimal_keys() {
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![100, 200]));
        let summary = build(&[dates], 10);
        assert!(!summary.may_contain_scalars(
            &ScalarValue::Date32(Some(101)),
            &ScalarValue::Date32(Some(199))
        ));
        assert!(summary.may_contain_scalars(
            &ScalarValue::Date32(Some(150)),
            &ScalarValue::Date32(Some(200))
        ));
        // Integers are not dates.
        assert!(summary.may_contain_scalars(
            &ScalarValue::Int32(Some(101)),
            &ScalarValue::Int32(Some(199))
        ));

        let stamps: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![1_000, 5_000]).with_timezone("UTC"),
        );
        let summary = KeySummary::try_new(&[stamps], 10).unwrap().unwrap();
        // Any time zone, the same unit.
        assert!(!summary.may_contain_scalars(
            &ScalarValue::TimestampMicrosecond(Some(1_001), None),
            &ScalarValue::TimestampMicrosecond(Some(4_999), Some("+01:00".into()))
        ));
        // Another unit does not compare.
        assert!(summary.may_contain_scalars(
            &ScalarValue::TimestampMillisecond(Some(2), None),
            &ScalarValue::TimestampMillisecond(Some(3), None)
        ));

        let decimals: ArrayRef = Arc::new(
            Decimal128Array::from(vec![-5_00i128, 7_25])
                .with_precision_and_scale(10, 2)
                .unwrap(),
        );
        let summary = build(&[decimals], 10);
        assert!(!summary.may_contain_scalars(
            &ScalarValue::Decimal128(Some(-4_99), 12, 2),
            &ScalarValue::Decimal128(Some(7_24), 12, 2)
        ));
        assert!(summary.may_contain_scalars(
            &ScalarValue::Decimal128(Some(-4_99), 12, 3),
            &ScalarValue::Decimal128(Some(7_24), 12, 3)
        ));
        let wide: ArrayRef = Arc::new(
            Decimal256Array::from(vec![i256::from_i128(3), i256::MAX])
                .with_precision_and_scale(76, 0)
                .unwrap(),
        );
        let summary = build(&[wide], 10);
        assert!(summary.may_contain_scalars(
            &ScalarValue::Decimal256(Some(i256::from_i128(i128::MAX)), 76, 0),
            &ScalarValue::Decimal256(Some(i256::MAX), 76, 0)
        ));
        assert!(!summary.may_contain_scalars(
            &ScalarValue::Decimal256(Some(i256::from_i128(4)), 76, 0),
            &ScalarValue::Decimal256(Some(i256::from_i128(100)), 76, 0)
        ));
    }

    /// Random strings with a long shared prefix, as keys such as `Customer#000012345` are.
    fn strings(rng: &mut Rng, count: usize) -> Vec<String> {
        (0..count)
            .map(|_| {
                let tail: String = (0..rng.below(24))
                    .map(|_| (b'0' + rng.below(75) as u8) as char)
                    .collect();
                format!("Customer#{:06}{tail}", rng.below(5000))
            })
            .collect()
    }

    #[test]
    fn string_covers_against_brute_force() {
        let mut rng = Rng(7);
        for case in 0..120 {
            let count = [1, 3, 50, 500, 12_000][case % 5];
            let max = [1, 4, 64, 1024][(case / 5) % 4];
            let mut values = strings(&mut rng, count);
            let array: ArrayRef = match case % 3 {
                0 => Arc::new(StringArray::from(values.clone())),
                1 => Arc::new(StringViewArray::from(values.clone())),
                _ => Arc::new(BinaryArray::from_iter_values(values.iter())),
            };
            let summary = build(&[array], max);
            assert!(summary.num_intervals() <= max);
            values.sort();
            for _ in 0..100 {
                let mut bounds = strings(&mut rng, 2);
                if rng.below(4) == 0 {
                    bounds[0] = String::from("A");
                }
                if rng.below(4) == 0 {
                    bounds[1] = String::from("D");
                }
                bounds.sort();
                let (lo, hi) = (&bounds[0], &bounds[1]);
                let holds = values.iter().any(|v| v >= lo && v <= hi);
                let may = summary.may_contain_scalars(
                    &ScalarValue::Utf8View(Some(lo.clone())),
                    &ScalarValue::Utf8View(Some(hi.clone())),
                );
                assert!(may || !holds, "case {case}: [{lo}, {hi}] holds a key");
            }
            for value in &values {
                let scalar = ScalarValue::Binary(Some(value.as_bytes().to_vec()));
                assert!(summary.may_contain_scalars(&scalar, &scalar));
            }
        }
    }

    #[test]
    fn short_strings_are_summarized_exactly() {
        // One key: the shared prefix is the whole key, and strings before or after it are told
        // apart from it.
        let one: ArrayRef = Arc::new(StringArray::from(vec!["0616"]));
        let summary = build(&[one], 10);
        let check = |lo: &str, hi: &str| {
            summary.may_contain_scalars(
                &ScalarValue::Utf8(Some(lo.into())),
                &ScalarValue::Utf8(Some(hi.into())),
            )
        };
        assert!(!check("0204", "0394"));
        assert!(!check("0617", "0999"));
        assert!(!check("06160", "07"));
        assert!(check("0204", "0616"));
        assert!(check("0616", "0616"));
        assert!(check("06", "0617"));
        // Keys that differ within 15 bytes of their shared prefix: exact.
        let mut rng = Rng(3);
        let values: Vec<String> = (0..300)
            .map(|_| format!("{:04}", rng.below(10_000)))
            .collect();
        let summary = build(
            &[Arc::new(StringArray::from(values.clone())) as ArrayRef],
            1024,
        );
        for _ in 0..500 {
            let (a, b) = (rng.below(10_000), rng.below(10_000));
            let (lo, hi) = (format!("{:04}", a.min(b)), format!("{:04}", a.max(b)));
            let holds = values.iter().any(|v| *v >= lo && *v <= hi);
            let may = summary.may_contain_scalars(
                &ScalarValue::Utf8(Some(lo.clone())),
                &ScalarValue::Utf8(Some(hi.clone())),
            );
            assert_eq!(may, holds, "[{lo}, {hi}]");
        }
    }

    #[test]
    fn dictionaries_summarize_their_values() {
        let keys: DictionaryArray<DictKey> =
            vec!["b", "d", "b", "f"].into_iter().collect();
        let summary = build(&[Arc::new(keys) as ArrayRef], 10);
        assert!(matches!(summary.kind(), KeyKind::Bytes(_)));
        assert!(!summary.may_contain_scalars(
            &ScalarValue::Utf8(Some("c".into())),
            &ScalarValue::Utf8(Some("c~".into()))
        ));
        assert!(summary.may_contain_scalars(
            &ScalarValue::Utf8(Some("c".into())),
            &ScalarValue::Utf8(Some("d".into()))
        ));
        let small: ArrayRef = Arc::new(Int8Array::from(vec![1, 3]));
        let dictionary = cast(
            &small,
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int8)),
        )
        .unwrap();
        let summary = build(&[dictionary], 10);
        assert_eq!(summary.kind(), &KeyKind::Integer);
        assert!(!summary.may_contain_scalars(
            &ScalarValue::Int64(Some(2)),
            &ScalarValue::Int64(Some(2))
        ));
    }

    #[test]
    fn summaries_round_trip_through_bytes() {
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 10, 400])),
            Arc::new(Date32Array::from(vec![5, 9])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![1_000]).with_timezone("+01:00"),
            ),
            Arc::new(
                Decimal128Array::from(vec![5_00i128])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(StringArray::from(vec!["abc1", "abc2"])),
            Arc::new(Int32Array::from(Vec::<i32>::new())),
        ];
        for array in arrays {
            let summary = build(&[array], 2);
            let bytes = summary.to_bytes();
            assert_eq!(KeySummary::try_from_bytes(&bytes).unwrap(), summary);
            assert!(KeySummary::try_from_bytes(&bytes[..bytes.len() - 1]).is_err());
        }
        assert!(KeySummary::try_from_bytes(&[]).is_err());
    }

    /// The partitions of a hash join's build each hold every so many keys: their
    /// summaries have an interval per key, and their union the runs of all of them.
    #[test]
    fn unions_of_interleaved_parts_join_their_runs() {
        let parts: Vec<KeySummary> = (0..32u64)
            .map(|part| {
                let keys: Vec<u64> = (0..10_000u64)
                    .filter(|key| key % 32 == part && key % 1000 != 999)
                    .collect();
                build(&[Arc::new(UInt64Array::from(keys)) as ArrayRef], 1 << 14)
            })
            .collect();
        assert!(parts.iter().all(|part| part.num_intervals() > 100));
        let union =
            KeySummary::union(&parts.iter().collect::<Vec<_>>(), 1 << 14).unwrap();
        assert!(union.is_exact());
        // Runs of 999 keys, each ended by a missing one.
        assert_eq!(union.num_intervals(), 10);
        let narrow = KeySummary::union(&parts.iter().collect::<Vec<_>>(), 4).unwrap();
        assert!(!narrow.is_exact());
        assert_eq!(narrow.num_intervals(), 4);
    }

    #[test]
    fn unions_cover_every_part() {
        let mut rng = Rng(99);
        for case in 0..100 {
            let parts: Vec<Vec<u64>> = (0..=(case % 6))
                .map(|_| {
                    (0..rng.below(3000))
                        .map(|_| rng.below(if case % 2 == 0 { 50_000 } else { 1 << 50 }))
                        .collect()
                })
                .collect();
            let max = [1, 8, 1024][case % 3];
            let summaries: Vec<KeySummary> = parts
                .iter()
                .map(|part| {
                    build(
                        &[Arc::new(UInt64Array::from(part.clone())) as ArrayRef],
                        max,
                    )
                })
                .collect();
            let union =
                KeySummary::union(&summaries.iter().collect::<Vec<_>>(), max).unwrap();
            let keys: Vec<u128> = parts
                .iter()
                .flatten()
                .map(|&v| signed(i128::from(v)))
                .collect();
            check_cover(&union, &keys, max);
            if summaries.iter().all(KeySummary::is_exact) {
                let all: ArrayRef = Arc::new(UInt64Array::from(
                    parts.iter().flatten().copied().collect::<Vec<_>>(),
                ));
                let whole = build(&[all], max);
                if whole.is_exact() {
                    assert!(union.is_exact());
                    assert_eq!(union.intervals, whole.intervals);
                }
            }
        }
        // Strings of parts with different prefixes are rebased to the prefix they share.
        let a: ArrayRef = Arc::new(StringArray::from(vec!["abcx1", "abcx9"]));
        let b: ArrayRef = Arc::new(StringArray::from(vec!["abdy1", "abdy2"]));
        let (a, b) = (build(&[a], 10), build(&[b], 10));
        let union = KeySummary::union(&[&a, &b], 10).unwrap();
        assert_eq!(union.kind(), &KeyKind::Bytes(b"ab".to_vec()));
        for key in ["abcx1", "abcx9", "abdy1", "abdy2"] {
            let key = ScalarValue::Utf8(Some(key.into()));
            assert!(union.may_contain_scalars(&key, &key));
        }
        assert!(!union.may_contain_scalars(
            &ScalarValue::Utf8(Some("abcy".into())),
            &ScalarValue::Utf8(Some("abcz".into()))
        ));
        // Keys that do not compare have no union.
        let ints = build(&[Arc::new(Int32Array::from(vec![1])) as ArrayRef], 10);
        assert!(KeySummary::union(&[&a, &ints], 10).is_none());
    }

    /// Gaps narrower than the least gap are never cut: keys that leave none have one
    /// interval, and the gaps that are wide enough are cut as before.
    #[test]
    fn narrow_gaps_are_not_cut() {
        let keys: Vec<u64> = (0..10)
            .chain([20])
            .chain(1000..1010)
            .chain([1100])
            .collect();
        let array: ArrayRef = Arc::new(UInt64Array::from(keys.clone()));
        let exact = build(std::slice::from_ref(&array), 16);
        assert!(exact.is_exact());
        assert_eq!(exact.num_intervals(), 4);
        // Gaps of 10, 979 and 90 missing values.
        for min_gap in [0, 9, 10] {
            let summary = KeySummary::try_new_with_min_gap(
                std::slice::from_ref(&array),
                16,
                min_gap,
            )
            .unwrap()
            .unwrap();
            assert_eq!(summary.intervals, exact.intervals, "min gap {min_gap}");
        }
        let wide = KeySummary::try_new_with_min_gap(std::slice::from_ref(&array), 16, 91)
            .unwrap()
            .unwrap();
        assert!(!wide.is_exact());
        let at = |value: i128| signed(value);
        assert_eq!(wide.intervals, vec![(at(0), at(20)), (at(1000), at(1100))]);
        let whole = KeySummary::try_new_with_min_gap(&[array], 16, 980)
            .unwrap()
            .unwrap();
        assert_eq!(whole.num_intervals(), 1);
        // Every path: sorted, bucketed and bitmapped keys.
        let mut rng = Rng(7);
        for (count, range) in [(3000, 1u64 << 40), (100_000, 1 << 40), (50_000, 100_000)]
        {
            let keys: Vec<u64> = (0..count).map(|_| rng.below(range)).collect();
            let array: ArrayRef = Arc::new(UInt64Array::from(keys.clone()));
            let ordinals: Vec<u128> =
                keys.iter().map(|&v| signed(i128::from(v))).collect();
            for min_gap in [range / 100_000, range / 1000] {
                let summary = KeySummary::try_new_with_min_gap(
                    std::slice::from_ref(&array),
                    1024,
                    u128::from(min_gap),
                )
                .unwrap()
                .unwrap();
                check_cover(&summary, &ordinals, 1024);
                for pair in summary.intervals.windows(2) {
                    assert!(pair[1].0 - pair[0].1 > u128::from(min_gap));
                }
            }
        }
    }

    /// Unions cut only the gaps that are wide enough too, and a build whose parts leave no
    /// such gap has one interval.
    #[test]
    fn unions_cut_only_wide_gaps() {
        let parts: Vec<KeySummary> = (0..32u64)
            .map(|part| {
                let keys: Vec<u64> = (0..100_000u64)
                    .filter(|key| key % 32 == part && !(50_000..60_000).contains(key))
                    .collect();
                build(&[Arc::new(UInt64Array::from(keys)) as ArrayRef], 1 << 14)
            })
            .collect();
        let parts: Vec<&KeySummary> = parts.iter().collect();
        let fine = KeySummary::union(&parts, 1 << 14).unwrap();
        assert_eq!(fine.num_intervals(), 2);
        let coarse = KeySummary::union_with_min_gap(&parts, 1 << 14, 5000).unwrap();
        assert_eq!(coarse.intervals, fine.intervals);
        let whole = KeySummary::union_with_min_gap(&parts, 1 << 14, 10_001).unwrap();
        assert_eq!(whole.num_intervals(), 1);
    }

    #[test]
    fn gap_shares() {
        let summary = |values: Vec<i64>| {
            let array: ArrayRef = Arc::new(Int64Array::from(values));
            KeySummary::try_new(&[array], 16).unwrap().unwrap()
        };
        // Keys 0..=9 and 90..=99: a gap of 80 in a range of 100.
        let two = summary((0..10).chain(90..100).collect());
        assert_eq!(two.gap_share(0), 0.8);
        assert_eq!(two.gap_share(30), 0.5);
        assert_eq!(two.gap_share(80), 0.0);
        assert_eq!(summary((0..10).collect()).gap_share(0), 0.0);
        assert_eq!(summary(vec![]).gap_share(0), 0.0);
    }

    #[test]
    fn ordinal_distances() {
        use ScalarValue as S;
        assert_eq!(
            ordinal_distance(&S::Int32(Some(-5)), &S::Int64(Some(5))),
            Some(10)
        );
        assert_eq!(
            ordinal_distance(&S::Int32(Some(5)), &S::Int32(Some(-5))),
            None
        );
        assert_eq!(
            ordinal_distance(&S::Date32(Some(10)), &S::Date32(Some(40))),
            Some(30)
        );
        assert_eq!(
            ordinal_distance(
                &S::Decimal128(Some(100), 10, 2),
                &S::Decimal128(Some(350), 10, 2)
            ),
            Some(250)
        );
        assert_eq!(ordinal_distance(&S::Int32(None), &S::Int32(Some(5))), None);
        assert_eq!(
            ordinal_distance(&S::Utf8(Some("a".into())), &S::Utf8(Some("b".into()))),
            None
        );
        assert_eq!(
            ordinal_distance(&S::Date32(Some(1)), &S::Int32(Some(2))),
            None
        );
    }
}
