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

//! Keys of several fixed-width columns packed into one integer, so that rows
//! are grouped or looked up by a single comparison, as ClickHouse's `keys64`
//! and `keys128` aggregation methods do.
//!
//! Each column takes the bytes of its values, and a nullable column one more
//! bit, set for a null row whose value bits are zero. Equal keys are equal
//! rows: the columns hold integers, dates, times or decimals, whose values are
//! equal exactly when their bytes are, or short strings, which take their
//! length and bytes as ClickHouse packs short fixed strings.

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

/// Where a column's values sit in a packed key.
#[derive(Debug, Clone)]
struct PackedColumn {
    data_type: DataType,
    /// The bytes of a value.
    width: usize,
    shift: u32,
    /// The bit set for a null row, if the column is nullable.
    null_bit: Option<u32>,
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
        Self::try_new_with(fields, None)
    }

    /// As [`Self::try_new`], with string and binary views too, each taking
    /// the bytes `string_widths` gives it, by field: its length and up to one
    /// byte less of the string. A caller packs only columns whose strings fit
    /// those widths: [`Self::string_widths`].
    pub fn try_new_with_strings<'a>(
        fields: impl IntoIterator<Item = &'a Field>,
        string_widths: &[usize],
    ) -> Option<Self> {
        Self::try_new_with(fields, Some(string_widths))
    }

    fn try_new_with<'a>(
        fields: impl IntoIterator<Item = &'a Field>,
        string_widths: Option<&[usize]>,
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
            let shift = bits;
            bits += width as u32 * 8;
            let null_bit = field.is_nullable().then(|| {
                bits += 1;
                bits - 1
            });
            columns.push(PackedColumn {
                data_type: data_type.clone(),
                width,
                shift,
                null_bit,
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
            match column.nulls().filter(|nulls| nulls.null_count() > 0) {
                None => pack_values(keys, bytes, packed.width, packed.shift),
                Some(nulls) => {
                    let Some(null_bit) = packed.null_bit else {
                        return internal_err!(
                            "null values in non-nullable group key {:?}",
                            packed.data_type
                        );
                    };
                    for (row, key) in keys.iter_mut().enumerate() {
                        *key = if nulls.is_valid(row) {
                            let value = &bytes[row * packed.width..][..packed.width];
                            key.with(read(value), packed.shift)
                        } else {
                            key.with(1, null_bit)
                        };
                    }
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
                let values = unpack_values(keys, packed.width, packed.shift);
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
            for (row, (key, &view)) in keys.iter_mut().zip(views.iter()).enumerate() {
                *key = if nulls.is_valid(row) {
                    key.with(short_string_word(view), packed.shift)
                } else {
                    key.with(1, null_bit)
                };
            }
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
                vec![],
                nulls,
            )),
            _ => std::sync::Arc::new(BinaryViewArray::new_unchecked(
                views.into(),
                vec![],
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

/// The value of the little-endian `bytes`.
fn read(bytes: &[u8]) -> u64 {
    let mut value = [0; 8];
    value[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(value)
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
