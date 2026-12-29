// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArrayType, ByteView, GenericStringArray,
    MAX_INLINE_VIEW_LEN, OffsetSizeTrait, PrimitiveArray, StringArrayType,
    StringViewArray,
};
use arrow::datatypes::{DataType, Field, FieldRef, Int32Type};
use datafusion_common::exec_err;
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_physical_expr_common::distinct_views::evaluate_distinct;
use std::sync::Arc;

/// Spark-compatible `length` expression
/// <https://spark.apache.org/docs/latest/api/sql/index.html#length>
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkLengthFunc {
    signature: Signature,
    aliases: Vec<String>,
}

impl Default for SparkLengthFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkLengthFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::uniform(
                1,
                vec![
                    DataType::Utf8View,
                    DataType::Utf8,
                    DataType::LargeUtf8,
                    DataType::Binary,
                    DataType::LargeBinary,
                    DataType::BinaryView,
                ],
                Volatility::Immutable,
            ),
            aliases: vec![
                String::from("character_length"),
                String::from("char_length"),
                String::from("len"),
            ],
        }
    }
}

impl ScalarUDFImpl for SparkLengthFunc {
    fn name(&self) -> &str {
        "length"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _args: &[DataType]) -> datafusion_common::Result<DataType> {
        datafusion_common::internal_err!(
            "return_type should not be called, use return_field_from_args instead"
        )
    }

    fn invoke_with_args(
        &self,
        args: ScalarFunctionArgs,
    ) -> datafusion_common::Result<ColumnarValue> {
        make_scalar_function(spark_length, vec![])(&args.args)
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn return_field_from_args(
        &self,
        args: ReturnFieldArgs,
    ) -> datafusion_common::Result<FieldRef> {
        let nullable = args.arg_fields.iter().any(|f| f.is_nullable());
        // spark length always returns Int32
        Ok(Arc::new(Field::new(self.name(), DataType::Int32, nullable)))
    }
}

fn spark_length(args: &[ArrayRef]) -> datafusion_common::Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => offset_character_length(args[0].as_string::<i32>()),
        DataType::LargeUtf8 => offset_character_length(args[0].as_string::<i64>()),
        DataType::Utf8View => {
            let array = args[0].as_string_view();
            // A string within its view takes no longer to count than to recognize.
            if !array.data_buffers().is_empty()
                && let Some(lengths) = evaluate_distinct(array, |distinct| {
                    view_character_length(distinct.as_string_view())
                })?
            {
                return Ok(lengths);
            }
            view_character_length(array)
        }
        DataType::Binary => {
            let binary_array = args[0].as_binary::<i32>();
            byte_length::<_>(&binary_array)
        }
        DataType::LargeBinary => {
            let binary_array = args[0].as_binary::<i64>();
            byte_length::<_>(&binary_array)
        }
        DataType::BinaryView => {
            let binary_array = args[0].as_binary_view();
            byte_length::<_>(&binary_array)
        }
        other => exec_err!("Unsupported data type {other:?} for function `length`"),
    }
}

/// The number of characters of each value of `array`, counted value by value.
fn character_length<'a, V>(array: &V) -> datafusion_common::Result<ArrayRef>
where
    V: StringArrayType<'a>,
{
    let values: Vec<i32> = (0..array.len())
        .map(|i| {
            // Safety: `i` is below `array.len()`.
            let value = unsafe { array.value_unchecked(i) }.as_bytes();
            (value.len() - continuation_bytes(value)) as i32
        })
        .collect();
    Ok(Arc::new(PrimitiveArray::<Int32Type>::new(
        values.into(),
        array.nulls().cloned(),
    )))
}

/// The number of characters of each value of `array`, whose values share one
/// buffer: checking that buffer for ASCII, where a value's characters are its
/// bytes, costs little next to counting them.
fn view_character_length(array: &StringViewArray) -> datafusion_common::Result<ArrayRef> {
    let buffers = array.data_buffers();
    let length = |view: u128| {
        let len = view as u32 as usize;
        let continuation = if len <= MAX_INLINE_VIEW_LEN as usize {
            word_continuation_bytes((view >> 32) as u64)
                + word_continuation_bytes((view >> 96) as u64)
        } else {
            let view = ByteView::from(view);
            let start = view.offset as usize;
            // SAFETY: the view of a valid slot of a valid array addresses bytes of its data
            // buffers; null slots never reach here.
            let value = unsafe {
                buffers
                    .get_unchecked(view.buffer_index as usize)
                    .get_unchecked(start..start + len)
            };
            continuation_bytes(value)
        };
        (len - continuation) as i32
    };
    let views = array.views();
    // The view of a null slot may hold anything, so it is never read.
    let values: Vec<i32> = match array.nulls().filter(|nulls| nulls.null_count() > 0) {
        None => views.iter().map(|&view| length(view)).collect(),
        Some(nulls) => views
            .iter()
            .zip(nulls.iter())
            .map(|(&view, valid)| if valid { length(view) } else { 0 })
            .collect(),
    };
    Ok(Arc::new(PrimitiveArray::<Int32Type>::new(
        values.into(),
        array.nulls().cloned(),
    )))
}

fn offset_character_length<O: OffsetSizeTrait>(
    array: &GenericStringArray<O>,
) -> datafusion_common::Result<ArrayRef> {
    if !array.is_ascii() {
        return character_length(&array);
    }
    let values: Vec<i32> = array
        .offsets()
        .windows(2)
        .map(|window| (window[1] - window[0]).as_usize() as i32)
        .collect();
    Ok(Arc::new(PrimitiveArray::<Int32Type>::new(
        values.into(),
        array.nulls().cloned(),
    )))
}

/// The continuation bytes of the UTF-8 `bytes` (`0b10xx_xxxx`), which follow
/// the first byte of every character that takes more than one: their number
/// subtracted from the bytes' is the number of characters. Counted in 16-byte
/// chunks the compiler vectorizes, then in words, the last one ending with the
/// bytes, so that no byte is counted one at a time past the first eight.
fn continuation_bytes(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "aarch64")]
    if bytes.len() >= 16 {
        return neon_continuation_bytes(bytes);
    }
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 16 {
        return sse2_continuation_bytes(bytes);
    }
    let is_continuation = |byte: &u8| (*byte as i8) < -0x40;
    if bytes.len() < 8 {
        return bytes.iter().filter(|byte| is_continuation(byte)).count();
    }
    let (chunks, mut rest) = bytes.as_chunks::<16>();
    let mut count = 0;
    for chunk in chunks {
        // At most 16, so a byte holds the sum.
        count += chunk
            .iter()
            .map(|byte| is_continuation(byte) as u8)
            .sum::<u8>() as usize;
    }
    if rest.len() >= 8 {
        count += word_continuation_bytes(word(&rest[..8]));
        rest = &rest[8..];
    }
    if !rest.is_empty() {
        // The word that ends with the bytes, of which the last `rest.len()` are left.
        let last = word(&bytes[bytes.len() - 8..]);
        count += word_continuation_bytes(last >> (8 * (8 - rest.len())));
    }
    count
}

/// The 8 `bytes` as a little-endian word.
/// Counts continuation bytes 16 at a time in per-lane counters, summed once at the end, and
/// covers a partial last block with an overlapping load whose already counted lanes are masked.
#[cfg(target_arch = "aarch64")]
fn neon_continuation_bytes(bytes: &[u8]) -> usize {
    use std::arch::aarch64::*;
    const LANES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    debug_assert!(bytes.len() >= 16);
    // SAFETY: NEON is part of the aarch64 baseline, and each load reads 16 bytes that lie
    // within `bytes`, which holds at least 16.
    unsafe {
        let p = bytes.as_ptr();
        let threshold = vdupq_n_s8(-0x40);
        let mut count = 0;
        let mut counts = vdupq_n_u8(0);
        let mut blocks = 0;
        let mut i = 0;
        while i + 16 <= bytes.len() {
            let is_continuation = vcltq_s8(vld1q_s8(p.add(i).cast()), threshold);
            counts = vsubq_u8(counts, is_continuation);
            i += 16;
            blocks += 1;
            if blocks == u8::MAX {
                count += vaddlvq_u8(counts) as usize;
                counts = vdupq_n_u8(0);
                blocks = 0;
            }
        }
        if i < bytes.len() {
            let new = vcgeq_u8(
                vld1q_u8(LANES.as_ptr()),
                vdupq_n_u8((16 - (bytes.len() - i)) as u8),
            );
            let last = vld1q_s8(p.add(bytes.len() - 16).cast());
            counts = vsubq_u8(counts, vandq_u8(vcltq_s8(last, threshold), new));
        }
        count + vaddlvq_u8(counts) as usize
    }
}

/// `neon_continuation_bytes` with SSE2, which every x86-64 CPU has: counts continuation
/// bytes 16 at a time in per-lane counters, summed once per 255 blocks rather than once per
/// block, and covers a partial last block with an overlapping load whose already counted
/// lanes are masked.
#[cfg(target_arch = "x86_64")]
fn sse2_continuation_bytes(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;
    debug_assert!(bytes.len() >= 16);
    // SAFETY: SSE2 is part of the x86-64 baseline, and each load reads 16 bytes that lie
    // within `bytes`, which holds at least 16.
    unsafe {
        let p = bytes.as_ptr();
        let threshold = _mm_set1_epi8(-0x40);
        let zero = _mm_setzero_si128();
        // Two 64-bit sums of the per-lane counters.
        let mut sums = zero;
        let blocks = bytes.len() / 16;
        let mut block = 0;
        while block < blocks {
            // A lane counts at most 255 blocks.
            let end = blocks.min(block + u8::MAX as usize);
            let mut counts = zero;
            for block in block..end {
                let bytes = _mm_loadu_si128(p.add(16 * block).cast());
                // A continuation byte is below -0x40 as a signed byte; the comparison sets
                // its lane to -1, so subtracting adds one.
                counts = _mm_sub_epi8(counts, _mm_cmpgt_epi8(threshold, bytes));
            }
            sums = _mm_add_epi64(sums, _mm_sad_epu8(counts, zero));
            block = end;
        }
        let left = bytes.len() % 16;
        if left != 0 {
            let lanes =
                _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            // The last 16 bytes, of which the lanes from `16 - left` on are not counted yet.
            let new = _mm_cmpgt_epi8(lanes, _mm_set1_epi8(15 - left as i8));
            let last = _mm_loadu_si128(p.add(bytes.len() - 16).cast());
            let counts =
                _mm_sub_epi8(zero, _mm_and_si128(_mm_cmpgt_epi8(threshold, last), new));
            sums = _mm_add_epi64(sums, _mm_sad_epu8(counts, zero));
        }
        (_mm_cvtsi128_si64(sums) + _mm_cvtsi128_si64(_mm_unpackhi_epi64(sums, sums)))
            as usize
    }
}

fn word(bytes: &[u8]) -> u64 {
    let mut word = [0; 8];
    word.copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

/// The continuation bytes among the 8 bytes of `word`: those whose top bits are 10.
fn word_continuation_bytes(word: u64) -> usize {
    const HIGH: u64 = 0x8080_8080_8080_8080;
    ((word & HIGH) & !((word << 1) & HIGH)).count_ones() as usize
}

fn byte_length<'a, V>(array: &V) -> datafusion_common::Result<ArrayRef>
where
    V: BinaryArrayType<'a>,
{
    let nulls = array.nulls().cloned();
    let values: Vec<_> = (0..array.len())
        .map(|i| {
            // Safety: we are iterating with array.len() so the index is always valid
            let value = unsafe { array.value_unchecked(i) };
            value.len() as i32
        })
        .collect();
    Ok(Arc::new(PrimitiveArray::<Int32Type>::new(
        values.into(),
        nulls,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{Int32Array, LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::DataType::Int32;
    use datafusion_common::{Result, ScalarValue};

    macro_rules! test_spark_length_string {
        ($INPUT:expr, $EXPECTED:expr) => {
            test_scalar_function!(
                SparkLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::Utf8($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );

            test_scalar_function!(
                SparkLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::LargeUtf8($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );

            test_scalar_function!(
                SparkLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::Utf8View($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );
        };
    }

    macro_rules! test_spark_length_binary {
        ($INPUT:expr, $EXPECTED:expr) => {
            test_scalar_function!(
                SparkLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::Binary($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );

            test_scalar_function!(
                SparkLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::LargeBinary($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );

            test_scalar_function!(
                SparkLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::BinaryView($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );
        };
    }

    #[test]
    fn test_functions() -> Result<()> {
        test_spark_length_string!(Some(String::from("chars")), Ok(Some(5)));
        test_spark_length_string!(Some(String::from("josé")), Ok(Some(4)));
        // test long strings (more than 12 bytes for StringView)
        test_spark_length_string!(Some(String::from("joséjoséjoséjosé")), Ok(Some(16)));
        test_spark_length_string!(Some(String::from("")), Ok(Some(0)));
        test_spark_length_string!(None, Ok(None));

        test_spark_length_binary!(Some(String::from("chars").into_bytes()), Ok(Some(5)));
        test_spark_length_binary!(Some(String::from("josé").into_bytes()), Ok(Some(5)));
        // test long strings (more than 12 bytes for BinaryView)
        test_spark_length_binary!(
            Some(String::from("joséjoséjoséjosé").into_bytes()),
            Ok(Some(20))
        );
        test_spark_length_binary!(Some(String::from("").into_bytes()), Ok(Some(0)));
        test_spark_length_binary!(None, Ok(None));

        Ok(())
    }

    #[test]
    fn character_lengths_match_chars() -> Result<()> {
        // Characters of one to four bytes, in values from empty to longer than
        // two chunks, so that every way a value's tail is counted is reached.
        let characters = ["a", "é", "€", "😀"];
        let values: Vec<String> = (0..=40)
            .flat_map(|len| {
                (0..characters.len()).map(move |shift| {
                    (0..len)
                        .map(|i| characters[(i * 7 + shift) % characters.len()])
                        .collect::<String>()
                })
            })
            // Values of whole and partial groups of the 255 16-byte blocks whose per-lane
            // counts are summed at once, with every lane at its most.
            .chain(["a".repeat(40), "é".repeat(3000) + "a", "é".repeat(2040)])
            .chain([
                "é".repeat(2040) + "a",
                "é".repeat(2048),
                "é".repeat(4080) + "€",
            ])
            .collect();
        let expected: Vec<i32> =
            values.iter().map(|v| v.chars().count() as i32).collect();
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(&values)),
            Arc::new(LargeStringArray::from_iter_values(&values)),
            Arc::new(StringViewArray::from_iter_values(&values)),
            Arc::new(StringArray::from_iter_values(["ascii", "only"])),
        ];
        for array in arrays {
            let lengths = spark_length(&[Arc::clone(&array)])?;
            let lengths = lengths.as_primitive::<Int32Type>();
            let expected = if array.len() == 2 {
                vec![5, 4]
            } else {
                expected.clone()
            };
            assert_eq!(lengths.values().to_vec(), expected, "{}", array.data_type());
        }
        Ok(())
    }

    #[test]
    fn view_lengths_ignore_null_views() -> Result<()> {
        let valid =
            StringViewArray::from(vec!["héllo", "a value longer than twelve bytes, é"]);
        let mut views = valid.views().to_vec();
        // A null slot whose view claims a long value in a buffer that does not exist.
        views.insert(1, u128::from_le_bytes([0xff; 16]));
        let nulls = arrow::buffer::NullBuffer::from(vec![true, false, true]);
        // SAFETY: the valid slots' views address the array's buffer; the null slot's view is
        // garbage on purpose, which Arrow allows.
        let array = unsafe {
            StringViewArray::new_unchecked(
                views.into(),
                Arc::clone(valid.data_buffers()),
                Some(nulls),
            )
        };
        let lengths = spark_length(&[Arc::new(array)])?;
        assert_eq!(
            lengths
                .as_primitive::<Int32Type>()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(5), None, Some(35)]
        );
        Ok(())
    }

    #[test]
    fn rows_that_share_a_view_get_its_length() -> Result<()> {
        let strings = StringViewArray::from_iter((0..500).map(|i| match i % 4 {
            0 => None,
            1 => Some(format!("é{i}")),
            _ => Some(format!("a value longer than twelve bytes, é{i}")),
        }));
        let rows = (0..8000).map(|row| (row * 7 % 500) as u32);
        let rows = arrow::array::UInt32Array::from_iter_values(rows);
        let array = arrow::compute::take(&strings, &rows, None)?;
        assert!(evaluate_distinct(&array, Ok)?.is_some());
        let expected = array
            .as_string_view()
            .iter()
            .map(|value| value.map(|value| value.chars().count() as i32))
            .collect::<Int32Array>();
        // All of it, and a part with too few repeats.
        for array in [array.slice(3, 7000), array.slice(0, 500)] {
            let at = if array.len() == 7000 { 3 } else { 0 };
            let lengths = spark_length(&[Arc::clone(&array)])?;
            assert_eq!(
                lengths.as_primitive::<Int32Type>(),
                &expected.slice(at, array.len())
            );
        }
        Ok(())
    }

    #[test]
    fn test_spark_length_nullability() -> Result<()> {
        let func = SparkLengthFunc::new();

        let nullable_field: FieldRef = Arc::new(Field::new("col", DataType::Utf8, true));

        let out_nullable = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[nullable_field],
            scalar_arguments: &[None],
        })?;

        assert!(
            out_nullable.is_nullable(),
            "length(col) should be nullable when child is nullable"
        );

        let non_nullable_field: FieldRef =
            Arc::new(Field::new("col", DataType::Utf8, false));

        let out_non_nullable = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[non_nullable_field],
            scalar_arguments: &[None],
        })?;

        assert!(
            !out_non_nullable.is_nullable(),
            "length(col) should NOT be nullable when child is NOT nullable"
        );

        Ok(())
    }
}
