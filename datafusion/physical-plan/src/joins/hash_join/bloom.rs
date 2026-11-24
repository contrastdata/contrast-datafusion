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

//! A bloom filter over a hash join's build-side key hashes, which the join's
//! dynamic filter checks instead of the build side's hash tables.
//!
//! It has the split-block layout of Parquet's bloom filters (256-bit blocks,
//! one bit set in each 32-bit word), so a check reads one 32-byte block, where
//! a hash table lookup costs about as much as the join's own probe.

use std::fmt::Display;
use std::hash::Hash;
use std::sync::Arc;

use arrow::array::{Array, BooleanArray};
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::hash_utils::with_hashes;
use datafusion_expr::ColumnarValue;
use datafusion_expr_common::dyn_eq::DynHash;
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, PhysicalExprRef};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;

use crate::joins::hash_join::build_lookup::BuildLookup;
use crate::joins::hash_join::partitioned_hash_eval::SeededRandomState;
use crate::joins::key_range_bitmap::KeyRangeBitmap;

/// The largest filter that stays in a core's L2 cache.
const IN_CACHE_BYTES: usize = 1 << 20;
/// Bits per key of a filter that stays in cache: about 0.1% false positives.
const BITS_PER_KEY_IN_CACHE: usize = 16;
/// Bits per key of a larger filter: about 1% false positives.
const BITS_PER_KEY: usize = 10;
/// Below five bits per key the eight-bit probes become too likely to pass absent keys.
const MIN_BITS_PER_KEY: usize = 5;
/// How many rows ahead a check of a filter larger than the cache prefetches,
/// enough to cover a memory access.
const PREFETCH_ROWS: usize = 32;
/// The salts of Parquet's split-block bloom filter.
const SALT: [u32; 8] = [
    0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d, 0x705495c7, 0x2df1424b, 0x9efc4947,
    0x5c6bfb31,
];

/// One 256-bit block, aligned so that it never straddles cache lines.
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
struct Block([u32; 8]);

/// A split-block bloom filter over 64-bit key hashes.
pub struct JoinBloomFilter {
    blocks: Vec<Block>,
}

impl JoinBloomFilter {
    /// The bytes a filter for `keys` distinct keys takes.
    pub fn size_for(keys: usize) -> usize {
        Self::blocks_for(keys) * size_of::<Block>()
    }

    /// Fit a block-aligned filter below the cap while retaining enough bits
    /// to reject most keys absent from the build side.
    pub(super) fn capped_size_for(keys: usize, cap: usize) -> Option<usize> {
        let max_blocks = cap / size_of::<Block>();
        let min_bits = keys.max(1) as u128 * MIN_BITS_PER_KEY as u128;
        if (max_blocks as u128) * 256 < min_bits {
            return None;
        }
        Some(Self::blocks_for(keys).min(max_blocks) * size_of::<Block>())
    }

    /// The blocks of a filter for `keys` distinct keys: 16 bits per key while
    /// the filter stays in cache, otherwise 10.
    fn blocks_for(keys: usize) -> usize {
        let blocks = |bits_per_key: usize| {
            (keys.max(1) as u128 * bits_per_key as u128).div_ceil(256) as usize
        };
        let in_cache = blocks(BITS_PER_KEY_IN_CACHE);
        if in_cache <= IN_CACHE_BYTES / size_of::<Block>() {
            in_cache
        } else {
            blocks(BITS_PER_KEY)
        }
    }

    /// A filter sized for `keys` distinct keys.
    pub fn with_keys(keys: usize) -> Self {
        Self::with_size(Self::size_for(keys))
    }

    pub(super) fn with_size(bytes: usize) -> Self {
        debug_assert!(bytes > 0 && bytes.is_multiple_of(size_of::<Block>()));
        Self {
            blocks: vec![Block::default(); bytes / size_of::<Block>()],
        }
    }

    fn block(&self, hash: u64) -> usize {
        (((hash >> 32) * self.blocks.len() as u64) >> 32) as usize
    }

    fn mask(hash: u64) -> [u32; 8] {
        let key = hash as u32;
        SALT.map(|salt| 1 << (key.wrapping_mul(salt) >> 27))
    }

    pub fn insert(&mut self, hash: u64) {
        let index = self.block(hash);
        let block = &mut self.blocks[index].0;
        for (word, bit) in block.iter_mut().zip(Self::mask(hash)) {
            *word |= bit;
        }
    }

    /// Whether each of `hashes` may be in the filter. A filter larger than the
    /// cache prefetches the blocks of rows ahead, so that their memory accesses
    /// overlap.
    pub fn contains_each(&self, hashes: &[u64]) -> BooleanBuffer {
        if self.size() <= IN_CACHE_BYTES {
            return BooleanBuffer::collect_bool(hashes.len(), |row| {
                self.contains(hashes[row])
            });
        }
        BooleanBuffer::collect_bool(hashes.len(), |row| {
            if let Some(&ahead) = hashes.get(row + PREFETCH_ROWS) {
                crate::common::prefetch(&self.blocks[self.block(ahead)]);
            }
            self.contains(hashes[row])
        })
    }

    /// Whether `hash` may be in the filter. It checks every word without a
    /// branch: the filters worth checking reject most keys, on which an early
    /// exit would mispredict.
    pub fn contains(&self, hash: u64) -> bool {
        let block = &self.blocks[self.block(hash)].0;
        let mask = Self::mask(hash);
        let mut missing = 0;
        for (word, bit) in block.iter().zip(mask) {
            missing |= bit & !word;
        }
        missing == 0
    }

    pub fn size(&self) -> usize {
        self.blocks.len() * size_of::<Block>()
    }
}

/// Physical expression that keeps the rows whose join keys may be in a hash
/// join's build side, by a [`JoinBloomFilter`] over the build's key hashes. A row
/// with a NULL key does not match.
pub struct BloomLookupExpr {
    /// Columns in the ON clause used to compute the join key
    on_columns: Vec<PhysicalExprRef>,
    /// Random state the build side hashed its keys with
    random_state: SeededRandomState,
    /// The filter, which the join lets go once its probe side is done
    bloom: Arc<BuildLookup<JoinBloomFilter>>,
    /// Shared pruning-only view of the build side's key range, as
    /// [`HashTableLookupExpr::pruning_bitmap`](crate::joins::HashTableLookupExpr::pruning_bitmap).
    pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
    /// Optional verification against the existing join build for selective readers.
    verification: Option<PhysicalExprRef>,
}

impl BloomLookupExpr {
    pub fn new(
        on_columns: Vec<PhysicalExprRef>,
        random_state: SeededRandomState,
        bloom: Arc<BuildLookup<JoinBloomFilter>>,
        pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
    ) -> Self {
        Self {
            on_columns,
            random_state,
            bloom,
            pruning_bitmap,
            verification: None,
        }
    }

    /// Which parts of this build side's key range hold keys, for container pruning.
    pub fn pruning_bitmap(&self) -> Option<&Arc<KeyRangeBitmap>> {
        self.pruning_bitmap.as_ref()
    }

    /// Attach the build's verifier only for a single join key. Composite keys
    /// keep the usual approximate Bloom check.
    pub fn with_verification(mut self, verification: PhysicalExprRef) -> Self {
        if self.on_columns.len() == 1 {
            self.verification = Some(verification);
        }
        self
    }

    /// The build's membership predicate, when the join published one for this Bloom.
    pub fn verification(&self) -> Option<&PhysicalExprRef> {
        self.verification.as_ref()
    }
}

impl std::fmt::Debug for BloomLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let columns = self
            .on_columns
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let bytes = self.bloom.get().map_or(0, |bloom| bloom.size());
        write!(f, "{self}({columns}; {bytes} bytes)")
    }
}

impl Hash for BloomLookupExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.on_columns.dyn_hash(state);
        self.random_state.seed().hash(state);
        // The filter is compared by identity.
        Arc::as_ptr(&self.bloom).hash(state);
        self.verification.hash(state);
    }
}

impl PartialEq for BloomLookupExpr {
    fn eq(&self, other: &Self) -> bool {
        self.on_columns == other.on_columns
            && self.random_state.seed() == other.random_state.seed()
            && Arc::ptr_eq(&self.bloom, &other.bloom)
            && self.verification == other.verification
    }
}

impl Eq for BloomLookupExpr {}

impl Display for BloomLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bloom_lookup")
    }
}

impl PhysicalExpr for BloomLookupExpr {
    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.on_columns
            .iter()
            .chain(self.verification.iter())
            .collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let verification = self.verification.as_ref().and_then(|_| children.pop());
        let mut lookup = BloomLookupExpr::new(
            children,
            self.random_state.clone(),
            Arc::clone(&self.bloom),
            self.pruning_bitmap.clone(),
        );
        lookup.verification = verification;
        Ok(Arc::new(lookup))
    }

    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let Some(bloom) = self.bloom.get() else {
            // The join's probe side is done: let every row through.
            return Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                true;
                batch.num_rows()
            ]))));
        };
        let keys = evaluate_expressions_to_arrays(&self.on_columns, batch)?;
        let mut matched =
            with_hashes(&keys, self.random_state.random_state(), |hashes| {
                Ok(bloom.contains_each(hashes))
            })?;
        for key in &keys {
            if let Some(nulls) = key.logical_nulls() {
                matched = &matched & nulls.inner();
            }
        }
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::new(
            matched, None,
        ))))
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        _ctx: &datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalExprNode>> {
        use datafusion_proto_models::protobuf;
        use datafusion_proto_models::protobuf::physical_expr_node::ExprType;

        // The filter is runtime state; as for `HashTableLookupExpr`, `true`
        // keeps the result correct.
        let value = datafusion_proto_common::ScalarValue {
            value: Some(datafusion_proto_common::scalar_value::Value::BoolValue(
                true,
            )),
        };
        Ok(Some(protobuf::PhysicalExprNode {
            expr_id: None,
            expr_type: Some(ExprType::Literal(value)),
        }))
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bloom_lookup")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::joins::hash_join::exec::HASH_JOIN_SEED;
    use arrow::array::{ArrayRef, Int64Array};
    use datafusion_common::hash_utils::create_hashes;

    fn join_hashes(columns: &[ArrayRef]) -> Vec<u64> {
        let mut hashes = vec![0; columns[0].len()];
        create_hashes(columns, HASH_JOIN_SEED.random_state(), &mut hashes).unwrap();
        hashes
    }

    #[test]
    fn test_bloom_false_positives() {
        // Sequential keys and two-column keys, hashed as the join hashes them.
        let single: ArrayRef = Arc::new(Int64Array::from_iter_values(0..110_000));
        let pairs: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values((0..110_000).map(|i| i / 7))),
            Arc::new(Int64Array::from_iter_values((0..110_000).map(|i| i % 7))),
        ];
        for hashes in [join_hashes(&[single]), join_hashes(&pairs)] {
            let mut bloom = JoinBloomFilter::with_keys(10_000);
            hashes[..10_000].iter().for_each(|&hash| bloom.insert(hash));
            assert!(hashes[..10_000].iter().all(|&hash| bloom.contains(hash)));
            let false_positives = hashes[10_000..]
                .iter()
                .filter(|&&hash| bloom.contains(hash))
                .count();
            if cfg!(feature = "force_hash_collisions") {
                assert_eq!(false_positives, hashes.len() - 10_000);
            } else {
                // 16 bits per key while in cache: well under 1%.
                assert!(false_positives < 500, "{false_positives} of 100000");
            }
            assert_eq!(bloom.size(), JoinBloomFilter::size_for(10_000));
        }
    }

    #[test]
    fn test_bloom_contains_each_with_prefetch() {
        let keys = 1_000_000;
        let mut bloom = JoinBloomFilter::with_keys(keys);
        assert!(bloom.size() > IN_CACHE_BYTES);
        let hashes =
            join_hashes(&[Arc::new(Int64Array::from_iter_values(0..3 * keys as i64))]);
        hashes[..keys].iter().for_each(|&hash| bloom.insert(hash));
        let each = bloom.contains_each(&hashes);
        assert!(
            (0..hashes.len()).all(|row| each.value(row) == bloom.contains(hashes[row]))
        );
        assert!((0..keys).all(|row| each.value(row)));
    }

    #[test]
    fn capped_bloom_respects_block_and_density_limits() {
        assert_eq!(JoinBloomFilter::capped_size_for(512, 319), None);
        assert_eq!(JoinBloomFilter::capped_size_for(512, 321), Some(320));
        assert_eq!(JoinBloomFilter::capped_size_for(0, 0), None);
        assert_eq!(JoinBloomFilter::capped_size_for(usize::MAX, 1024), None);
        let bytes = JoinBloomFilter::capped_size_for(10_000, 6272).unwrap();
        assert_eq!(bytes, 6272);
        let mut filter = JoinBloomFilter::with_size(bytes);
        let hashes = join_hashes(&[Arc::new(Int64Array::from_iter_values(0..110_000))]);
        hashes[..10_000]
            .iter()
            .for_each(|&hash| filter.insert(hash));
        let matches = filter.contains_each(&hashes);
        assert!((0..10_000).all(|i| matches.value(i)));
        if !cfg!(feature = "force_hash_collisions") {
            assert!(matches.count_set_bits() - 10_000 < 30_000);
        }
    }

    #[test]
    fn test_bloom_bits_per_key() {
        assert!(JoinBloomFilter::size_for(10_000) <= IN_CACHE_BYTES);
        assert!(
            JoinBloomFilter::size_for(5_000_000) * 8 / 5_000_000 < BITS_PER_KEY_IN_CACHE
        );
    }
}
