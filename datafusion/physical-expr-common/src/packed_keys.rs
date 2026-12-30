// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Keys of several fixed-width columns packed into one integer, so that rows
//! are grouped or looked up by a single comparison, as ClickHouse's `keys64`
//! and `keys128` aggregation methods do.
//!
//! Each column takes the bytes of its values, and a nullable column one more
//! bit, set for a null row whose value bits are zero. Equal keys are equal
//! rows: the columns hold integers, dates, times or decimals, whose values are
//! equal exactly when their bytes are, or short strings, which take their
//! length and bytes as ClickHouse packs short fixed strings.
//!
//! A column of integers, dates, times, timestamps, durations or decimals may
//! take fewer bits than its values do, given a [`Frame`] that holds them: its
//! values' offsets from the frame's base, as frame-of-reference encodings
//! store them and as DuckDB's compressed materialization narrows keys to the
//! range their statistics give. A date and two ids of 64 bits, say, then pack
//! into one word.

use arrow::array::{
    Array, ArrayData, ArrayRef, AsArray, BinaryViewArray, StringViewArray, make_array,
};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow::datatypes::{DataType, Field};
use datafusion_common::{Result, internal_err};

/// An integer that holds packed keys.
pub trait PackedKey: Copy + Default + Eq + Send + Sync + 'static {
    /// The bits the key holds.
    const BITS: u32;
    /// The hash of the key, whose high and low bits both vary with it.
    fn hash(self) -> u64;
    /// Adds `value` at `shift`.
    fn with(self, value: u64, shift: u32) -> Self;
    /// The 64 bits at `shift`.
    fn at(self, shift: u32) -> u64;
}

/// The high and low halves of the product of `a` and `b` folded together, as
/// foldhash mixes.
#[inline]
fn folded_multiply(a: u64, b: u64) -> u64 {
    let product = (a as u128).wrapping_mul(b as u128);
    (product as u64) ^ ((product >> 64) as u64)
}

const SEED: [u64; 3] = [
    0x243f_6a88_85a3_08d3,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d1,
];

impl PackedKey for u64 {
    const BITS: u32 = u64::BITS;

    #[inline]
    fn hash(self) -> u64 {
        folded_multiply(self ^ SEED[0], SEED[1])
    }

    #[inline]
    fn with(self, value: u64, shift: u32) -> Self {
        self | value.checked_shl(shift).unwrap_or(0)
    }

    #[inline]
    fn at(self, shift: u32) -> u64 {
        self.checked_shr(shift).unwrap_or(0)
    }
}

/// A key of 128 bits, as two words: aligned to 8 bytes, so that a table entry
/// of it and a 4-byte group takes 24.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Key128 {
    low: u64,
    high: u64,
}

impl PackedKey for Key128 {
    const BITS: u32 = u128::BITS;

    #[inline]
    fn hash(self) -> u64 {
        let low = folded_multiply(self.low ^ SEED[0], SEED[1]);
        folded_multiply(low ^ self.high, SEED[2])
    }

    #[inline]
    fn with(self, value: u64, shift: u32) -> Self {
        let wide = (value as u128).checked_shl(shift).unwrap_or(0);
        Self {
            low: self.low | wide as u64,
            high: self.high | (wide >> 64) as u64,
        }
    }

    #[inline]
    fn at(self, shift: u32) -> u64 {
        let wide = ((self.high as u128) << 64) | self.low as u128;
        wide.checked_shr(shift).unwrap_or(0) as u64
    }
}

/// The most bytes of a string a packed key holds: with its length, it takes a
/// word. Longer strings do not pack: [`KeyPacking::string_widths`].
pub const MAX_PACKED_STRING_BYTES: usize = 7;

/// Whether a column of `data_type` packs as strings of up to
/// [`MAX_PACKED_STRING_BYTES`] bytes.
pub fn is_short_string(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Utf8View | DataType::BinaryView)
}

/// The values a framed column's keys hold: those from `base` on that take at
/// most `bits` bits as offsets from it. A key holds a value's offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// The value at offset zero, as the column's values read: signed for
    /// signed types.
    pub base: i128,
    /// The bits of an offset, fewer than a value's.
    pub bits: u32,
}

impl Frame {
    /// The frame that holds no values yet, which the first values widen. Its
    /// base is past every value, so that it holds none, not even zero.
    pub const EMPTY: Frame = Frame {
        base: i128::MAX,
        bits: 0,
    };

    /// Whether the frame holds every value of `low..=high`.
    pub fn holds(&self, low: i128, high: i128) -> bool {
        *self != Self::EMPTY && low >= self.base && high - self.base < 1_i128 << self.bits
    }

    /// A frame of a column of `data_type` that holds `low..=high` and this
    /// frame's values, with room for as many values again as it holds on
    /// each side, of at least `spare_bits` bits more than the values need,
    /// and of more bits than this frame; `None` if that takes as many bits
    /// as the column's values, which the keys then hold whole.
    pub fn widened(&self, data_type: &DataType, low: i128, high: i128) -> Option<Frame> {
        const SPARE_BITS: u32 = 4;
        let (low, high) = if *self == Self::EMPTY {
            (low, high)
        } else {
            (
                low.min(self.base),
                high.max(self.base + (1_i128 << self.bits) - 1),
            )
        };
        let (min, max) = value_range(data_type)?;
        let span = high - low + 1;
        let needed = 128 - (span - 1).leading_zeros();
        let bits = (needed + SPARE_BITS).max(self.bits + 1);
        if bits >= 8 * data_type.primitive_width()? as u32 {
            return None;
        }
        // Centered on the values, within those of the type.
        let spare = (1_i128 << bits) - span;
        let base = (low - spare / 2).max(min).min(max + 1 - (1_i128 << bits));
        Some(Frame { base, bits })
    }
}

/// The values a column of `data_type` may hold, as frames read them, if a
/// frame may hold them.
fn value_range(data_type: &DataType) -> Option<(i128, i128)> {
    let width = data_type.primitive_width()?;
    if !frameable(data_type) {
        return None;
    }
    let bits = 8 * width as u32;
    Some(if signed(data_type) {
        (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1)
    } else {
        (0, (1_i128 << bits) - 1)
    })
}

/// Whether a column of `data_type` may take a [`Frame`]: its values are
/// integers of at most 8 bytes that order as numbers.
pub fn frameable(data_type: &DataType) -> bool {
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
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Decimal32(_, _)
            | DataType::Decimal64(_, _)
    )
}

/// Whether the values of a column of `data_type` are signed.
fn signed(data_type: &DataType) -> bool {
    !matches!(
        data_type,
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64
    )
}

/// The least and greatest valid value of each of `columns` that `frames`
/// gives a frame, read as frames read them; `None` for other columns and for
/// one with no valid value.
pub fn frame_ranges(
    columns: &[ArrayRef],
    frames: &[Option<Frame>],
) -> Vec<Option<(i128, i128)>> {
    columns
        .iter()
        .zip(frames)
        .map(|(column, frame)| {
            frame.as_ref()?;
            let data_type = column.data_type();
            let width = data_type.primitive_width()?;
            let data = column.to_data();
            let start = data.offset() * width;
            let bytes =
                &data.buffers()[0].as_slice()[start..start + column.len() * width];
            let nulls = column.nulls().filter(|nulls| nulls.null_count() > 0);
            let signed = signed(data_type);
            macro_rules! scan {
                ($t:ty) => {{
                    let values = bytes
                        .chunks_exact(width)
                        .map(|value| <$t>::from_le_bytes(value.try_into().unwrap()));
                    let (mut low, mut high) = (<$t>::MAX, <$t>::MIN);
                    let mut any = false;
                    match nulls {
                        None => {
                            for value in values {
                                low = low.min(value);
                                high = high.max(value);
                                any = true;
                            }
                        }
                        Some(nulls) => {
                            // A select rather than a branch on scattered nulls.
                            for (value, valid) in values.zip(nulls) {
                                low = low.min(if valid { value } else { <$t>::MAX });
                                high = high.max(if valid { value } else { <$t>::MIN });
                            }
                            any = nulls.null_count() < nulls.len();
                        }
                    }
                    any.then(|| (i128::from(low), i128::from(high)))
                }};
            }
            match (width, signed) {
                (1, true) => scan!(i8),
                (2, true) => scan!(i16),
                (4, true) => scan!(i32),
                (8, true) => scan!(i64),
                (1, false) => scan!(u8),
                (2, false) => scan!(u16),
                (4, false) => scan!(u32),
                _ => scan!(u64),
            }
        })
        .collect()
}

/// Where a column's values sit in a packed key.
#[derive(Debug, Clone)]
struct PackedColumn {
    data_type: DataType,
    /// The bytes of a value.
    width: usize,
    shift: u32,
    /// The bit set for a null row, if the column is nullable.
    null_bit: Option<u32>,
    /// The frame the column's values take as offsets, if they take one.
    frame: Option<Frame>,
}

/// How the values of some columns pack into one key.
#[derive(Debug, Clone)]
pub struct KeyPacking {
    columns: Vec<PackedColumn>,
    bits: u32,
}

impl KeyPacking {
    /// The packing of `fields`, if each is an integer, date, time, timestamp,
    /// duration, interval or decimal of at most 8 bytes, and their keys fit in
    /// 128 bits.
    pub fn try_new<'a>(fields: impl IntoIterator<Item = &'a Field>) -> Option<Self> {
        Self::try_new_with(fields, None, &[])
    }

    /// As [`Self::try_new`], with string and binary views too, each taking
    /// the bytes `string_widths` gives it, by field: its length and up to one
    /// byte less of the string. A caller packs only columns whose strings fit
    /// those widths: [`Self::string_widths`].
    pub fn try_new_with_strings<'a>(
        fields: impl IntoIterator<Item = &'a Field>,
        string_widths: &[usize],
    ) -> Option<Self> {
        Self::try_new_with(fields, Some(string_widths), &[])
    }

    /// As [`Self::try_new_with_strings`], with each column that `frames`
    /// gives a frame taking its bits rather than its values'. A caller packs
    /// only columns whose values their frames hold: [`frame_ranges`].
    pub fn try_new_with_frames<'a>(
        fields: impl IntoIterator<Item = &'a Field>,
        string_widths: &[usize],
        frames: &[Option<Frame>],
    ) -> Option<Self> {
        Self::try_new_with(fields, Some(string_widths), frames)
    }

    fn try_new_with<'a>(
        fields: impl IntoIterator<Item = &'a Field>,
        string_widths: Option<&[usize]>,
        frames: &[Option<Frame>],
    ) -> Option<Self> {
        let mut columns = vec![];
        let mut bits = 0;
        for (index, field) in fields.into_iter().enumerate() {
            let data_type = field.data_type();
            let width = match string_widths {
                Some(widths) if is_short_string(data_type) => {
                    *widths.get(index).filter(|&&w| matches!(w, 2 | 4 | 8))?
                }
                _ => data_type.primitive_width()?,
            };
            if data_type.is_floating() || width > 8 {
                return None;
            }
            let frame =
                frames.get(index).copied().flatten().filter(|frame| {
                    frameable(data_type) && frame.bits < 8 * width as u32
                });
            let shift = bits;
            bits += frame.map_or(width as u32 * 8, |frame| frame.bits);
            let null_bit = field.is_nullable().then(|| {
                bits += 1;
                bits - 1
            });
            columns.push(PackedColumn {
                data_type: data_type.clone(),
                width,
                shift,
                null_bit,
                frame,
            });
        }
        (bits <= u128::BITS).then_some(Self { columns, bits })
    }

    /// The bits of a key.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The bytes each column of `columns` needs in a key: for a string or
    /// binary view, its longest value's and its length's, as 2, 4 or 8;
    /// `None` if a value is longer than [`MAX_PACKED_STRING_BYTES`]. Other
    /// columns need none.
    pub fn string_widths(columns: &[ArrayRef]) -> Option<Vec<usize>> {
        columns
            .iter()
            .map(|column| {
                let views = match column.data_type() {
                    DataType::Utf8View => column.as_string_view().views(),
                    DataType::BinaryView => column.as_binary_view().views(),
                    _ => return Some(0),
                };
                let longest = views.iter().map(|&view| view as u32).max().unwrap_or(0);
                match longest as usize {
                    0..=1 => Some(2),
                    2..=3 => Some(4),
                    4..=MAX_PACKED_STRING_BYTES => Some(8),
                    _ => None,
                }
            })
            .collect()
    }

    /// Sets `keys` to the keys of the rows of `columns`, of the packed fields.
    /// The frame of a framed column must hold its valid values.
    pub fn pack<K: PackedKey>(
        &self,
        columns: &[ArrayRef],
        keys: &mut Vec<K>,
    ) -> Result<()> {
        assert!(self.bits <= K::BITS);
        assert_eq!(columns.len(), self.columns.len());
        let rows = columns.first().map_or(0, |column| column.len());
        keys.clear();
        keys.resize(rows, K::default());
        for (packed, column) in self.columns.iter().zip(columns) {
            if is_short_string(&packed.data_type) {
                pack_strings(keys, column, packed)?;
                continue;
            }
            let data = column.to_data();
            let start = data.offset() * packed.width;
            let bytes = &data.buffers()[0].as_slice()[start..start + rows * packed.width];
            let signed = signed(&packed.data_type);
            match column.nulls().filter(|nulls| nulls.null_count() > 0) {
                None => match packed.frame {
                    None => pack_values(keys, bytes, packed.width, packed.shift),
                    Some(frame) => pack_offsets(
                        keys,
                        bytes,
                        packed.width,
                        signed,
                        frame.base as u64,
                        packed.shift,
                    ),
                },
                Some(nulls) => {
                    let Some(null_bit) = packed.null_bit else {
                        return internal_err!(
                            "null values in non-nullable group key {:?}",
                            packed.data_type
                        );
                    };
                    pack_nullable(
                        keys,
                        bytes,
                        packed.width,
                        signed && packed.frame.is_some(),
                        packed.frame.map_or(0, |frame| frame.base as u64),
                        packed.shift,
                        nulls,
                        null_bit,
                    );
                }
            }
        }
        Ok(())
    }

    /// The columns whose rows `keys` packed.
    pub fn unpack<K: PackedKey>(&self, keys: &[K]) -> Result<Vec<ArrayRef>> {
        self.columns
            .iter()
            .map(|packed| {
                let nulls = packed.null_bit.and_then(|null_bit| {
                    let valid = BooleanBuffer::collect_bool(keys.len(), |row| {
                        keys[row].at(null_bit) & 1 == 0
                    });
                    Some(NullBuffer::new(valid)).filter(|nulls| nulls.null_count() > 0)
                });
                if is_short_string(&packed.data_type) {
                    return Ok(unpack_strings(keys, packed, nulls));
                }
                let values = match packed.frame {
                    None => unpack_values(keys, packed.width, packed.shift),
                    Some(frame) => unpack_offsets(
                        keys,
                        packed.width,
                        packed.shift,
                        frame,
                        packed.null_bit,
                    ),
                };
                let data = ArrayData::builder(packed.data_type.clone())
                    .len(keys.len())
                    .add_buffer(values)
                    .nulls(nulls)
                    .build()?;
                Ok(make_array(data))
            })
            .collect()
    }
}

/// A word holding the length of a short string view and its bytes after it.
#[inline]
fn short_string_word(view: u128) -> u64 {
    // An inline view holds the length in its first 4 bytes and the string
    // from the fifth on; the bytes past the length are masked off, so that
    // equal strings take equal words however their views are padded.
    let len = (view as u32 as u64).min(MAX_PACKED_STRING_BYTES as u64);
    let bytes = ((view >> 32) as u64) & ((1_u64 << (len * 8)) - 1);
    len | (bytes << 8)
}

/// The low `width` bytes of a word.
#[inline]
fn low_bytes(word: u64, width: usize) -> u64 {
    if width >= 8 {
        word
    } else {
        word & ((1_u64 << (width * 8)) - 1)
    }
}

/// Adds the strings of the view `column` to `keys`, at the column's place.
fn pack_strings<K: PackedKey>(
    keys: &mut [K],
    column: &ArrayRef,
    packed: &PackedColumn,
) -> Result<()> {
    let views = match packed.data_type {
        DataType::Utf8View => column.as_string_view().views(),
        _ => column.as_binary_view().views(),
    };
    match column.nulls().filter(|nulls| nulls.null_count() > 0) {
        None => {
            for (key, &view) in keys.iter_mut().zip(views.iter()) {
                *key = key.with(short_string_word(view), packed.shift);
            }
        }
        Some(nulls) => {
            let Some(null_bit) = packed.null_bit else {
                return internal_err!(
                    "null values in non-nullable group key {:?}",
                    packed.data_type
                );
            };
            pack_valid(
                keys,
                views,
                nulls,
                null_bit,
                packed.shift,
                short_string_word,
            );
        }
    }
    Ok(())
}

/// The view column of the strings at the column's place in `keys`.
fn unpack_strings<K: PackedKey>(
    keys: &[K],
    packed: &PackedColumn,
    nulls: Option<NullBuffer>,
) -> ArrayRef {
    let views = keys
        .iter()
        .map(|key| {
            let word = low_bytes(key.at(packed.shift), packed.width);
            let len = word & 0xff;
            // Bytes past the length are zero, as an inline view needs them.
            len as u128 | (((word >> 8) as u128) << 32)
        })
        .collect::<Vec<u128>>();
    // SAFETY: each view is inline, of at most 7 bytes, which are those of a
    // value of a column of this type, so valid UTF-8 for strings.
    unsafe {
        match packed.data_type {
            DataType::Utf8View => std::sync::Arc::new(StringViewArray::new_unchecked(
                views.into(),
                Vec::new().into(),
                nulls,
            )),
            _ => std::sync::Arc::new(BinaryViewArray::new_unchecked(
                views.into(),
                Vec::new().into(),
                nulls,
            )),
        }
    }
}

/// Adds the values of `width` bytes in `bytes` to `keys`, at `shift`.
fn pack_values<K: PackedKey>(keys: &mut [K], bytes: &[u8], width: usize, shift: u32) {
    macro_rules! pack {
        ($t:ty) => {
            for (key, value) in keys.iter_mut().zip(bytes.chunks_exact(width)) {
                let value = <$t>::from_le_bytes(value.try_into().unwrap());
                *key = key.with(value as u64, shift);
            }
        };
    }
    match width {
        1 => pack!(u8),
        2 => pack!(u16),
        4 => pack!(u32),
        _ => pack!(u64),
    }
}

/// The values of `width` bytes at `shift` in `keys`.
fn unpack_values<K: PackedKey>(keys: &[K], width: usize, shift: u32) -> Buffer {
    macro_rules! unpack {
        ($t:ty) => {
            Buffer::from_vec(
                keys.iter()
                    .map(|key| key.at(shift) as $t)
                    .collect::<Vec<$t>>(),
            )
        };
    }
    match width {
        1 => unpack!(u8),
        2 => unpack!(u16),
        4 => unpack!(u32),
        _ => unpack!(u64),
    }
}

/// Adds to `keys` the offsets from `base` of the values of `width` bytes in
/// `bytes`, read signed if `signed`, at `shift`.
fn pack_offsets<K: PackedKey>(
    keys: &mut [K],
    bytes: &[u8],
    width: usize,
    signed: bool,
    base: u64,
    shift: u32,
) {
    macro_rules! pack {
        ($t:ty, $wide:ty) => {
            for (key, value) in keys.iter_mut().zip(bytes.chunks_exact(width)) {
                let value =
                    <$t>::from_le_bytes(value.try_into().unwrap()) as $wide as u64;
                *key = key.with(value.wrapping_sub(base), shift);
            }
        };
    }
    match (width, signed) {
        (1, true) => pack!(i8, i64),
        (2, true) => pack!(i16, i64),
        (4, true) => pack!(i32, i64),
        (8, true) => pack!(i64, i64),
        (1, false) => pack!(u8, u64),
        (2, false) => pack!(u16, u64),
        (4, false) => pack!(u32, u64),
        _ => pack!(u64, u64),
    }
}

/// As [`pack_offsets`] for the rows valid in `nulls`, and sets `null_bit` in the keys of the
/// others.
#[expect(clippy::too_many_arguments)]
fn pack_nullable<K: PackedKey>(
    keys: &mut [K],
    bytes: &[u8],
    width: usize,
    signed: bool,
    base: u64,
    shift: u32,
    nulls: &NullBuffer,
    null_bit: u32,
) {
    macro_rules! pack {
        ($t:ty, $wide:ty) => {{
            let (values, _) = bytes.as_chunks::<{ size_of::<$t>() }>();
            pack_valid(keys, values, nulls, null_bit, shift, |value| {
                (<$t>::from_le_bytes(value) as $wide as u64).wrapping_sub(base)
            })
        }};
    }
    match (width, signed) {
        (1, true) => pack!(i8, i64),
        (2, true) => pack!(i16, i64),
        (4, true) => pack!(i32, i64),
        (8, true) => pack!(i64, i64),
        (1, false) => pack!(u8, u64),
        (2, false) => pack!(u16, u64),
        (4, false) => pack!(u32, u64),
        _ => pack!(u64, u64),
    }
}

/// Adds the `bits` of the values valid in `nulls` to `keys`, at `shift`, and sets `null_bit` in
/// the keys of the others. Takes the validity of 64 rows at a time, and no branch on that of a
/// row, which a processor cannot foresee where nulls are scattered.
#[inline]
fn pack_valid<K: PackedKey, V: Copy>(
    keys: &mut [K],
    values: &[V],
    nulls: &NullBuffer,
    null_bit: u32,
    shift: u32,
    bits: impl Fn(V) -> u64,
) {
    let valid = nulls.inner().bit_chunks();
    let rows = keys.chunks_mut(64).zip(values.chunks(64));
    for ((keys, values), valid) in rows.zip(valid.iter_padded()) {
        let rows = keys.iter_mut().zip(values);
        if valid == u64::MAX {
            for (key, &value) in rows {
                *key = key.with(bits(value), shift);
            }
            continue;
        }
        for (row, (key, &value)) in rows.enumerate() {
            let valid = (valid >> row) & 1;
            let value = bits(value) & valid.wrapping_neg();
            *key = key.with(value, shift).with(valid ^ 1, null_bit);
        }
    }
}

/// The values of `width` bytes whose offsets from the base of `frame` are at
/// `shift` in `keys`; zero for the rows whose `null_bit` is set.
fn unpack_offsets<K: PackedKey>(
    keys: &[K],
    width: usize,
    shift: u32,
    frame: Frame,
    null_bit: Option<u32>,
) -> Buffer {
    let mask = (1_u64 << frame.bits) - 1;
    let base = frame.base as u64;
    let value = |key: &K| {
        if null_bit.is_some_and(|bit| key.at(bit) & 1 == 1) {
            0
        } else {
            (key.at(shift) & mask).wrapping_add(base)
        }
    };
    macro_rules! unpack {
        ($t:ty) => {
            Buffer::from_vec(keys.iter().map(|key| value(key) as $t).collect::<Vec<$t>>())
        };
    }
    match width {
        1 => unpack!(u8),
        2 => unpack!(u16),
        4 => unpack!(u32),
        _ => unpack!(u64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        Date32Array, Int8Array, Int16Array, Int32Array, Int64Array,
        TimestampMicrosecondArray, UInt64Array,
    };
    use std::sync::Arc;

    fn round_trip<K: PackedKey>(fields: &[Field], columns: Vec<ArrayRef>) -> Vec<K> {
        let packing = KeyPacking::try_new(fields).unwrap();
        let mut keys = vec![];
        packing.pack(&columns, &mut keys).unwrap();
        let unpacked = packing.unpack(&keys).unwrap();
        for (column, unpacked) in columns.iter().zip(&unpacked) {
            assert_eq!(column.to_data(), unpacked.to_data());
        }
        keys
    }

    #[test]
    fn keys_unpack_to_their_rows_and_are_equal_for_equal_rows() {
        let fields = [
            Field::new("a", DataType::Int16, true),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int8, true),
        ];
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int16Array::from(vec![
                Some(-1),
                None,
                Some(-1),
                Some(i16::MAX),
            ])),
            Arc::new(Int32Array::from(vec![i32::MIN, 0, i32::MIN, -5])),
            Arc::new(Int8Array::from(vec![Some(0), Some(0), Some(0), None])),
        ];
        let keys: Vec<u64> = round_trip(&fields, columns);
        assert_eq!(keys[0], keys[2]);
        assert_ne!(keys[0], keys[1]);
        // A null is not the value zero.
        let zero_or_null: Vec<ArrayRef> = vec![
            Arc::new(Int16Array::from(vec![Some(0), None])),
            Arc::new(Int32Array::from(vec![1, 1])),
            Arc::new(Int8Array::from(vec![Some(0), Some(0)])),
        ];
        let keys: Vec<u64> = round_trip(&fields, zero_or_null);
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn short_strings_pack_by_length_and_bytes() {
        use arrow::array::StringViewArray;
        let fields = [
            Field::new("a", DataType::Utf8View, true),
            Field::new("b", DataType::Int16, false),
        ];
        assert!(KeyPacking::try_new(&fields).is_none());
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringViewArray::from(vec![
                Some(""),
                Some("\0"),
                None,
                Some("abc"),
                Some("ab"),
                Some(""),
            ])),
            Arc::new(Int16Array::from(vec![1, 1, 1, 1, 1, 1])),
        ];
        assert_eq!(KeyPacking::string_widths(&columns), Some(vec![4, 0]));
        for width in [4, 8] {
            let packing = KeyPacking::try_new_with_strings(&fields, &[width, 0]).unwrap();
            // A width of 8 and the null bit take more than 64 bits.
            let mut keys: Vec<Key128> = vec![];
            packing.pack(&columns, &mut keys).unwrap();
            // The empty string, a zero byte and null are three values.
            assert_ne!(keys[0], keys[1]);
            assert_ne!(keys[0], keys[2]);
            assert_ne!(keys[1], keys[2]);
            assert_eq!(keys[0], keys[5]);
            let unpacked = packing.unpack(&keys).unwrap();
            assert_eq!(unpacked[0].to_data(), columns[0].to_data());
            assert_eq!(unpacked[1].to_data(), columns[1].to_data());
        }
        let flags: Vec<ArrayRef> = vec![Arc::new(StringViewArray::from(vec!["A", "N"]))];
        assert_eq!(KeyPacking::string_widths(&flags), Some(vec![2]));
        let long: Vec<ArrayRef> = vec![Arc::new(StringViewArray::from(vec!["abcdefgh"]))];
        assert_eq!(KeyPacking::string_widths(&long), None);
    }

    #[test]
    fn wide_keys_take_128_bits_and_sliced_columns_pack_their_rows() {
        let tz: Arc<str> = "+02:00".into();
        let fields = [
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Date32, true),
            Field::new(
                "c",
                DataType::Timestamp(
                    arrow::datatypes::TimeUnit::Microsecond,
                    Some(Arc::clone(&tz)),
                ),
                false,
            ),
        ];
        // 64 + 1 + 32 + 1 + 64 bits do not fit; without the timestamp they do.
        assert!(KeyPacking::try_new(&fields).is_none());
        let columns: Vec<ArrayRef> = vec![
            Arc::new(
                Int64Array::from(vec![Some(7), Some(i64::MIN), None, Some(-1)])
                    .slice(1, 3),
            ),
            Arc::new(
                Date32Array::from(vec![Some(1), None, Some(3), Some(4)]).slice(1, 3),
            ),
            Arc::new(
                TimestampMicrosecondArray::from(vec![1, 2, 3, i64::MAX])
                    .with_timezone(tz)
                    .slice(1, 3),
            ),
        ];
        let packing = KeyPacking::try_new(&fields[..2]).unwrap();
        assert_eq!(packing.bits(), 64 + 1 + 32 + 1);
        round_trip::<Key128>(&fields[..2], columns[..2].to_vec());
        let fields = [fields[1].clone(), fields[2].clone()];
        round_trip::<Key128>(&fields, columns[1..].to_vec());
    }

    /// Nullable columns of each width, more rows than a word of a null mask has bits, and from
    /// the middle of a word: a key is that of its values, or has the null bit alone.
    #[test]
    fn nullable_columns_pack_as_their_rows_one_by_one() {
        fn check(column: &dyn Array, frame: Option<Frame>) {
            let field = Field::new("a", column.data_type().clone(), true);
            for (offset, len) in [(0, 200), (3, 64), (61, 139), (64, 128), (130, 1)] {
                let column = column.slice(offset, len);
                let packing =
                    KeyPacking::try_new_with_frames([&field], &[0], &[frame]).unwrap();
                let mut keys: Vec<Key128> = vec![];
                packing.pack(&[Arc::clone(&column)], &mut keys).unwrap();
                for (row, key) in keys.iter().enumerate() {
                    let mut one: Vec<Key128> = vec![];
                    packing.pack(&[column.slice(row, 1)], &mut one).unwrap();
                    assert!(*key == one[0], "{column:?} {row}");
                    let null = Key128::default().with(1, packing.bits() - 1);
                    assert_eq!(*key == null, column.is_null(row));
                }
                let unpacked = packing.unpack(&keys).unwrap();
                assert_eq!(unpacked[0].to_data(), column.to_data());
            }
        }
        // Nulls at random, none in the second word, and values below zero.
        let value = |row: i32| {
            (row % 7 != 3 || (64..128).contains(&row)).then_some(row * 37 % 101 - 50)
        };
        let ints: ArrayRef = Arc::new(Int32Array::from_iter((0..200).map(value)));
        for data_type in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Date32,
        ] {
            let column = arrow::compute::cast(&ints, &data_type).unwrap();
            check(&column, None);
            let frame = Frame::EMPTY.widened(&data_type, -50, 50);
            if frame.is_some() {
                check(&column, frame);
            }
        }
    }

    /// Framed columns take only their frames' bits, and their values,
    /// negative, unsigned past `i64::MAX` or null, unpack as they were.
    #[test]
    fn framed_columns_take_their_frames_bits_and_unpack_their_values() {
        let fields = [
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::UInt64, false),
            Field::new("c", DataType::Date32, false),
        ];
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![
                Some(-5),
                None,
                Some(-1_000),
                Some(-5),
            ])),
            Arc::new(UInt64Array::from(vec![
                u64::MAX,
                u64::MAX - 3,
                u64::MAX - 70,
                u64::MAX,
            ])),
            Arc::new(Date32Array::from(vec![-3, 20_000, 7, -3])),
        ];
        let ranges = frame_ranges(&columns, &[Some(Frame::EMPTY); 3]);
        assert_eq!(ranges[0], Some((-1_000, -5)));
        assert_eq!(ranges[1], Some((u64::MAX as i128 - 70, u64::MAX as i128)));
        let frames: Vec<Option<Frame>> = ranges
            .iter()
            .zip(&fields)
            .map(|(range, field)| {
                let (low, high) = range.unwrap();
                let frame = Frame::EMPTY.widened(field.data_type(), low, high).unwrap();
                assert!(frame.holds(low, high));
                Some(frame)
            })
            .collect();
        // Ten bits and four spare, seven and four, fifteen and four, and a null bit.
        let packing = KeyPacking::try_new_with_frames(&fields, &[0; 3], &frames).unwrap();
        assert_eq!(packing.bits(), 14 + 1 + 11 + 19);
        let mut keys: Vec<u64> = vec![];
        packing.pack(&columns, &mut keys).unwrap();
        assert_eq!(keys[0], keys[3]);
        assert_ne!(keys[0], keys[1]);
        let unpacked = packing.unpack(&keys).unwrap();
        for (column, unpacked) in columns.iter().zip(&unpacked) {
            assert_eq!(column.to_data(), unpacked.to_data());
        }
    }

    /// A frame widens to hold new values and the old ones, by at least a bit,
    /// stays within its type's values, and gives way to the whole width.
    #[test]
    fn frames_widen_within_their_types() {
        let frame = Frame::EMPTY
            .widened(&DataType::Int16, 32_700, 32_720)
            .unwrap();
        assert!(frame.holds(32_700, 32_720));
        assert!(frame.base + (1 << frame.bits) - 1 <= i16::MAX as i128);
        let wider = frame.widened(&DataType::Int16, 32_600, 32_605).unwrap();
        assert!(wider.holds(32_600, 32_720) && wider.bits > frame.bits);
        assert_eq!(frame.widened(&DataType::Int16, -32_768, 32_767), None);
        // A byte's values take a frame only while few bits hold them.
        assert!(Frame::EMPTY.widened(&DataType::Int8, 1, 3).is_some());
        assert_eq!(Frame::EMPTY.widened(&DataType::Int8, 1, 100), None);
        let date = Frame::EMPTY
            .widened(&DataType::Date32, 20_000, 20_000)
            .unwrap();
        assert_eq!(date.bits, 4);
        assert!(date.holds(20_000, 20_000));
        assert_eq!(Frame::EMPTY.widened(&DataType::Float64, 0, 1), None);
    }

    #[test]
    fn floats_wide_values_and_too_many_bits_do_not_pack() {
        let float = [
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Float64, false),
        ];
        assert!(KeyPacking::try_new(&float).is_none());
        let decimal = [Field::new("a", DataType::Decimal128(38, 0), false)];
        assert!(KeyPacking::try_new(&decimal).is_none());
        let wide = [
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, true),
        ];
        assert!(KeyPacking::try_new(&wide).is_none());
        let fits = [
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::UInt64, false),
        ];
        assert_eq!(KeyPacking::try_new(&fits).unwrap().bits(), 128);
        let _: Vec<Key128> = round_trip(
            &fits,
            vec![
                Arc::new(Int64Array::from(vec![-1, 2])),
                Arc::new(UInt64Array::from(vec![u64::MAX, 0])),
            ],
        );
    }
}
