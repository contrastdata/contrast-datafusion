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

//! A bloom filter over a hash join's build-side keys, for the dynamic
//! filter the join publishes to its probe side.
//!
//! Checking a probe key in the build's hash table costs a probe of a large
//! table, about as much as the join's own probe. A split-block bloom filter
//! (the layout Parquet's bloom filters use: 256-bit blocks, eight bits set per
//! key, one in each 32-bit word) answers from one 32-byte block, which stays
//! in cache for the small builds whose filters reject most probe rows. It
//! keeps every probe row whose key the build holds, and a small share of
//! others.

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

use crate::joins::hash_join::partitioned_hash_eval::SeededRandomState;
use crate::joins::key_range_bitmap::KeyRangeBitmap;

/// Bits per key for a filter small enough to stay in a core's L2 cache: about
/// 0.1% false positives ...
const BITS_PER_KEY_IN_CACHE: usize = 16;
const IN_CACHE_BYTES: usize = 1 << 20;
/// ... and for larger ones: about 1%.
const BITS_PER_KEY: usize = 10;
/// The largest filter: past the reach of the TLB, each check misses it as well
/// as the cache, and costs about what the hash table's lookup does.
pub(crate) const MAX_BYTES: usize = 8 << 20;
const SALT: [u32; 8] = [
    0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d, 0x705495c7, 0x2df1424b, 0x9efc4947,
    0x5c6bfb31,
];

/// One 256-bit block, aligned so that it never straddles cache lines.
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
struct Block([u32; 8]);

/// A split-block bloom filter over 64-bit key hashes.
pub(crate) struct JoinBloom {
    blocks: Vec<Block>,
}

impl JoinBloom {
    /// The bytes a filter for `keys` distinct keys takes.
    pub(crate) fn size_for(keys: usize) -> usize {
        Self::blocks_for(keys) * size_of::<Block>()
    }

    /// A power of two, so that filters can later be folded or merged.
    fn blocks_for(keys: usize) -> usize {
        let blocks = |bits_per_key: usize| {
            (keys.max(1) * bits_per_key)
                .div_ceil(256)
                .next_power_of_two()
        };
        let in_cache = blocks(BITS_PER_KEY_IN_CACHE);
        if in_cache * size_of::<Block>() <= IN_CACHE_BYTES {
            in_cache
        } else {
            blocks(BITS_PER_KEY)
        }
    }

    /// A filter sized for `keys` distinct keys.
    pub(crate) fn with_keys(keys: usize) -> Self {
        Self {
            blocks: vec![Block::default(); Self::blocks_for(keys)],
        }
    }

    fn block(&self, hash: u64) -> usize {
        (((hash >> 32) * self.blocks.len() as u64) >> 32) as usize
    }

    fn mask(hash: u64) -> [u32; 8] {
        let key = hash as u32;
        SALT.map(|salt| 1 << (key.wrapping_mul(salt) >> 27))
    }

    pub(crate) fn insert(&mut self, hash: u64) {
        let index = self.block(hash);
        let block = &mut self.blocks[index].0;
        for (word, bit) in block.iter_mut().zip(Self::mask(hash)) {
            *word |= bit;
        }
    }

    /// Without a branch per word: the filters that pay are those that reject
    /// most keys, on which an early exit would mispredict.
    /// Whether each of `hashes` may be in the filter. A filter larger than a
    /// core's cache costs a memory access a row: the blocks of rows ahead are
    /// prefetched, so the accesses overlap instead of following one another.
    pub(crate) fn contains_each(&self, hashes: &[u64]) -> BooleanBuffer {
        if self.size() <= PREFETCH_ABOVE_BYTES {
            return BooleanBuffer::collect_bool(hashes.len(), |row| {
                self.contains(hashes[row])
            });
        }
        BooleanBuffer::collect_bool(hashes.len(), |row| {
            if let Some(&ahead) = hashes.get(row + PREFETCH_ROWS) {
                prefetch(&self.blocks[self.block(ahead)]);
            }
            self.contains(hashes[row])
        })
    }

    pub(crate) fn contains(&self, hash: u64) -> bool {
        let block = &self.blocks[self.block(hash)].0;
        let mask = Self::mask(hash);
        let mut missing = 0;
        for (word, bit) in block.iter().zip(mask) {
            missing |= bit & !word;
        }
        missing == 0
    }

    pub(crate) fn size(&self) -> usize {
        self.blocks.len() * size_of::<Block>()
    }
}

/// Filters larger than this are checked with the blocks of rows ahead
/// prefetched.
const PREFETCH_ABOVE_BYTES: usize = 1 << 20;
/// How many rows ahead a check prefetches, enough to cover a memory access at a
/// few nanoseconds a row.
const PREFETCH_ROWS: usize = 32;

/// Asks the core to load the cache line holding `value` without waiting for it.
#[inline(always)]
fn prefetch<T>(value: &T) {
    let address = std::ptr::from_ref(value);
    // SAFETY: a prefetch is a hint: it loads no register and cannot fault.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) address,
            options(nostack, preserves_flags, readonly)
        );
    }
    // SAFETY: as above.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!(
            "prefetcht0 [{0}]",
            in(reg) address,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

/// Physical expression that keeps the rows whose join keys may be in a hash
/// join's build side, by a [`JoinBloom`] over the build's key hashes. A row with
/// a NULL key does not match.
pub struct BloomLookupExpr {
    /// Columns in the ON clause used to compute the join key
    on_columns: Vec<PhysicalExprRef>,
    /// Random state the build side hashed its keys with
    random_state: SeededRandomState,
    bloom: Arc<JoinBloom>,
    /// Shared pruning-only view of the build side's key range, as
    /// [`HashTableLookupExpr::pruning_bitmap`](crate::joins::HashTableLookupExpr::pruning_bitmap).
    pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
}

impl BloomLookupExpr {
    pub(crate) fn new(
        on_columns: Vec<PhysicalExprRef>,
        random_state: SeededRandomState,
        bloom: Arc<JoinBloom>,
        pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
    ) -> Self {
        Self {
            on_columns,
            random_state,
            bloom,
            pruning_bitmap,
        }
    }

    /// Which parts of this build side's key range hold keys, for container pruning.
    pub fn pruning_bitmap(&self) -> Option<&Arc<KeyRangeBitmap>> {
        self.pruning_bitmap.as_ref()
    }
}

impl std::fmt::Debug for BloomLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self}")
    }
}

impl Hash for BloomLookupExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.on_columns.dyn_hash(state);
        self.random_state.seed().hash(state);
        // The filter is compared by identity.
        Arc::as_ptr(&self.bloom).hash(state);
    }
}

impl PartialEq for BloomLookupExpr {
    fn eq(&self, other: &Self) -> bool {
        self.on_columns == other.on_columns
            && self.random_state.seed() == other.random_state.seed()
            && Arc::ptr_eq(&self.bloom, &other.bloom)
    }
}

impl Eq for BloomLookupExpr {}

impl Display for BloomLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let columns = self
            .on_columns
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "bloom_lookup({columns}; {} bytes)", self.bloom.size())
    }
}

impl PhysicalExpr for BloomLookupExpr {
    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.on_columns.iter().collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(BloomLookupExpr::new(
            children,
            self.random_state.clone(),
            Arc::clone(&self.bloom),
            self.pruning_bitmap.clone(),
        )))
    }

    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let rows = batch.num_rows();
        let keys = self
            .on_columns
            .iter()
            .map(|c| c.evaluate(batch)?.into_array(rows))
            .collect::<Result<Vec<_>>>()?;
        let mut matched =
            with_hashes(&keys, self.random_state.random_state(), |hashes| {
                Ok(self.bloom.contains_each(hashes))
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
    fn a_bloom_holds_every_key_it_was_given_and_few_others() {
        // Sequential keys and two-column keys, hashed as the join hashes them.
        let single: ArrayRef = Arc::new(Int64Array::from_iter_values(0..110_000));
        let pairs: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values((0..110_000).map(|i| i / 7))),
            Arc::new(Int64Array::from_iter_values((0..110_000).map(|i| i % 7))),
        ];
        for hashes in [join_hashes(&[single]), join_hashes(&pairs)] {
            let mut bloom = JoinBloom::with_keys(10_000);
            hashes[..10_000].iter().for_each(|&hash| bloom.insert(hash));
            assert!(hashes[..10_000].iter().all(|&hash| bloom.contains(hash)));
            let false_positives = hashes[10_000..]
                .iter()
                .filter(|&&hash| bloom.contains(hash))
                .count();
            // 16 bits per key while in cache: well under 1%.
            assert!(false_positives < 500, "{false_positives} of 100000");
            assert_eq!(bloom.size(), JoinBloom::size_for(10_000));
        }
    }

    #[test]
    fn a_filter_beyond_the_caches_checks_a_batch_as_it_checks_each_key() {
        let keys = 1_000_000;
        let mut bloom = JoinBloom::with_keys(keys);
        assert!(bloom.size() > PREFETCH_ABOVE_BYTES);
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
    fn large_filters_take_fewer_bits_per_key() {
        assert!(JoinBloom::size_for(10_000) <= IN_CACHE_BYTES);
        assert!(JoinBloom::size_for(5_000_000) <= MAX_BYTES);
        assert!(JoinBloom::size_for(5_000_000) * 8 / 5_000_000 < BITS_PER_KEY_IN_CACHE);
    }
}
