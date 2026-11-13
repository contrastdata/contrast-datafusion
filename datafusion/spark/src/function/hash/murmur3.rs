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

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, DictionaryArray, Int32Array, types::ArrowDictionaryKeyType,
};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::compute::take;
use arrow::datatypes::{ArrowNativeType, DataType, Field, FieldRef};
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};

use crate::create_hashes_internal;
use crate::function::hash::utils::check_hash_input_types;

const DEFAULT_SEED: u32 = 42;

/// Spark-compatible `hash` function: 32-bit Murmur3 of the arguments, seeded with 42.
/// <https://spark.apache.org/docs/latest/api/sql/index.html#hash>
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkMurmur3Hash {
    signature: Signature,
}

impl Default for SparkMurmur3Hash {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkMurmur3Hash {
    pub fn new() -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkMurmur3Hash {
    fn name(&self) -> &str {
        "hash"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        check_hash_input_types(self.name(), args.arg_fields)?;
        // Spark's HashExpression overrides nullable to false: NULL inputs are
        // skipped and the seed is used, so the result is never null.
        Ok(Arc::new(Field::new(self.name(), DataType::Int32, false)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let num_rows = args.number_rows;
        let mut hashes: Vec<u32> = vec![DEFAULT_SEED; num_rows];

        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        create_murmur3_hashes(&arrays, &mut hashes)?;

        if num_rows == 1 {
            Ok(ColumnarValue::Scalar(ScalarValue::Int32(Some(
                hashes[0] as i32,
            ))))
        } else {
            // Reinterpret Vec<u32> as ScalarBuffer<i32> without copying — both
            // types have identical layout, and `as i32` is a bitcast.
            let buffer = ScalarBuffer::<i32>::from(Buffer::from_vec(hashes));
            Ok(ColumnarValue::Array(Arc::new(Int32Array::new(
                buffer, None,
            ))))
        }
    }
}

/// Spark's `Murmur3_x86_32.hashUnsafeBytes`: each 4-byte word is mixed as a little-endian
/// integer and, unlike standard Murmur3, each remaining byte as a sign-extended word of its own.
#[inline]
pub fn spark_compatible_murmur3_hash<T: AsRef<[u8]>>(data: T, seed: u32) -> u32 {
    #[inline]
    fn mix_k1(k1: u32) -> u32 {
        k1.wrapping_mul(0xcc9e2d51)
            .rotate_left(15)
            .wrapping_mul(0x1b873593)
    }

    #[inline]
    fn mix_h1(h1: u32, k1: u32) -> u32 {
        (h1 ^ k1)
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xe6546b64)
    }

    #[inline]
    fn fmix(h1: u32, len: u32) -> u32 {
        let mut h1 = h1 ^ len;
        h1 ^= h1 >> 16;
        h1 = h1.wrapping_mul(0x85ebca6b);
        h1 ^= h1 >> 13;
        h1 = h1.wrapping_mul(0xc2b2ae35);
        h1 ^ (h1 >> 16)
    }

    let data = data.as_ref();
    let mut h1 = seed;
    let mut words = data.chunks_exact(4);
    for word in &mut words {
        h1 = mix_h1(
            h1,
            mix_k1(u32::from_le_bytes([word[0], word[1], word[2], word[3]])),
        );
    }
    for &byte in words.remainder() {
        h1 = mix_h1(h1, mix_k1(byte as i8 as i32 as u32));
    }
    fmix(h1, data.len() as u32)
}

/// Hash the values in a dictionary array using Murmur3.
fn create_murmur3_hashes_dictionary<K: ArrowDictionaryKeyType>(
    array: &ArrayRef,
    hashes_buffer: &mut [u32],
    first_col: bool,
) -> Result<()> {
    let dict_array = array.as_any().downcast_ref::<DictionaryArray<K>>().unwrap();
    if !first_col {
        let unpacked = take(dict_array.values().as_ref(), dict_array.keys(), None)?;
        create_murmur3_hashes(&[unpacked], hashes_buffer)?;
    } else {
        // Hash each dictionary value once, then look up by key. This avoids
        // redundant hashing of large dictionary entries (e.g. long strings).
        let dict_values = Arc::clone(dict_array.values());
        let mut dict_hashes = vec![DEFAULT_SEED; dict_values.len()];
        create_murmur3_hashes(&[dict_values], &mut dict_hashes)?;

        for (hash, key) in hashes_buffer.iter_mut().zip(dict_array.keys().iter()) {
            if let Some(key) = key {
                *hash = dict_hashes[key.as_usize()]
            }
            // No update for Null keys, consistent with other types.
        }
    }
    Ok(())
}

/// Create Murmur3 hash values for every row, based on the values in the columns.
///
/// The number of rows to hash is determined by `hashes_buffer.len()`.
/// `hashes_buffer` should be pre-sized appropriately and seeded with the
/// initial hash value (Spark uses `42`).
fn create_murmur3_hashes(arrays: &[ArrayRef], hashes_buffer: &mut [u32]) -> Result<()> {
    create_hashes_internal!(
        arrays,
        hashes_buffer,
        spark_compatible_murmur3_hash,
        create_murmur3_hashes_dictionary,
        create_murmur3_hashes
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{StringArray, StringViewArray};

    #[test]
    fn test_murmur3_nullability() -> Result<()> {
        let func = SparkMurmur3Hash::new();
        let nullable: FieldRef = Arc::new(Field::new("a", DataType::Int32, true));
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[nullable],
            scalar_arguments: &[None],
        })?;
        assert!(!out.is_nullable());
        assert_eq!(out.data_type(), &DataType::Int32);
        Ok(())
    }

    #[test]
    fn test_murmur3_bytes() {
        // Spark 4.1: hash(42), hash(-1), hash(''), hash('abcde').
        assert_eq!(
            spark_compatible_murmur3_hash(42i32.to_le_bytes(), 42) as i32,
            29417773
        );
        assert_eq!(
            spark_compatible_murmur3_hash((-1i32).to_le_bytes(), 42) as i32,
            -1604776387
        );
        assert_eq!(spark_compatible_murmur3_hash(b"", 42) as i32, 142593372);
        assert_eq!(
            spark_compatible_murmur3_hash(b"abcde", 42) as i32,
            814637928
        );
    }

    #[test]
    fn test_murmur3_string_views_hash_like_strings() -> Result<()> {
        let values = vec![Some("Spark"), None, Some("héllo wörld ☃"), Some("")];
        let strings: ArrayRef = Arc::new(StringArray::from(values.clone()));
        let views: ArrayRef = Arc::new(StringViewArray::from(values));
        let mut from_strings = vec![DEFAULT_SEED; 4];
        let mut from_views = vec![DEFAULT_SEED; 4];
        create_murmur3_hashes(&[strings], &mut from_strings)?;
        create_murmur3_hashes(&[views], &mut from_views)?;
        assert_eq!(from_strings, from_views);
        // Spark 4.1: hash('Spark'), hash(NULL), hash('héllo wörld ☃'), hash('').
        let expected: Vec<i32> = vec![228093765, 42, -1320684065, 142593372];
        assert_eq!(
            from_views.iter().map(|h| *h as i32).collect::<Vec<_>>(),
            expected
        );
        Ok(())
    }
}
