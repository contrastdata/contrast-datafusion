// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A bloom filter over a hash join's build-side key hashes, which the join's
//! dynamic filter checks instead of the build side's hash tables.
//!
//! It has the split-block layout of Parquet's bloom filters (256-bit blocks,
//! one bit set in each 32-bit word), so a check reads one 32-byte block, where
//! a hash table lookup costs about as much as the join's own probe.

use std::fmt::Display;
use std::hash::Hash;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray};
use arrow::buffer::{BooleanBuffer, Buffer};
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::hash_utils::with_hashes;
use datafusion_expr::ColumnarValue;
use datafusion_expr_common::dyn_eq::DynHash;
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, PhysicalExprRef};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;

use crate::joins::hash_join::build_lookup::BuildLookup;
use crate::joins::hash_join::key_bitmap::KeyBitmap;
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

    #[inline(always)]
    fn block(&self, hash: u64) -> usize {
        (((hash >> 32) * self.blocks.len() as u64) >> 32) as usize
    }

    #[inline(always)]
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
    ///
    /// A check shifts eight words by as many distances, for which x86-64 has an
    /// instruction only from AVX2 on. Without it, a check takes several times as
    /// long, so this looks for it at run time.
    pub fn contains_each(&self, hashes: &[u64]) -> BooleanBuffer {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, all that the function requires.
            return unsafe { self.contains_each_avx2(hashes) };
        }
        self.check_each(hashes)
    }

    /// [`Self::check_each`], compiled for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn contains_each_avx2(&self, hashes: &[u64]) -> BooleanBuffer {
        self.check_each(hashes)
    }

    /// Always inlined, down to the check of one hash, so that it is compiled for
    /// the CPU features of its caller. `BooleanBuffer::collect_bool` may not be.
    #[inline(always)]
    fn check_each(&self, hashes: &[u64]) -> BooleanBuffer {
        let words = if self.size() <= IN_CACHE_BYTES {
            self.check_words::<false>(hashes)
        } else {
            self.check_words::<true>(hashes)
        };
        BooleanBuffer::new(Buffer::from_vec(words), 0, hashes.len())
    }

    /// The checks of `hashes`, 64 to a word.
    #[inline(always)]
    fn check_words<const PREFETCH: bool>(&self, hashes: &[u64]) -> Vec<u64> {
        let mut words = Vec::with_capacity(hashes.len().div_ceil(64));
        for (chunk, rows) in hashes.chunks(64).enumerate() {
            let mut word = 0;
            for (bit, &hash) in rows.iter().enumerate() {
                if PREFETCH
                    && let Some(&ahead) = hashes.get(chunk * 64 + bit + PREFETCH_ROWS)
                {
                    crate::common::prefetch(&self.blocks[self.block(ahead)]);
                }
                word |= u64::from(self.contains(hash)) << bit;
            }
            words.push(word.to_le());
        }
        words
    }

    /// Whether `hash` may be in the filter. It checks every word without a
    /// branch: the filters worth checking reject most keys, on which an early
    /// exit would mispredict.
    #[inline(always)]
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

/// The build side's keys, which the join lets go once its probe side is done.
#[derive(Clone)]
pub(super) enum BuildKeys {
    /// A bloom filter over the hashes of the keys, by the random state they were hashed with.
    Hashed(SeededRandomState, Arc<BuildLookup<JoinBloomFilter>>),
    /// The values of a single integer key.
    Exact(Arc<BuildLookup<KeyBitmap>>),
}

impl BuildKeys {
    /// What identifies the keys, which are compared by identity.
    fn id(&self) -> (Option<u64>, usize) {
        match self {
            Self::Hashed(random_state, bloom) => {
                (Some(random_state.seed()), Arc::as_ptr(bloom).addr())
            }
            Self::Exact(bitmap) => (None, Arc::as_ptr(bitmap).addr()),
        }
    }

    /// Whether each row of `keys` may be among the keys, unless they were let go. What it says
    /// of a NULL has no meaning.
    fn contains_each(&self, keys: &[ArrayRef]) -> Result<Option<BooleanBuffer>> {
        match self {
            Self::Hashed(random_state, bloom) => bloom
                .get()
                .map(|bloom| {
                    with_hashes(keys, random_state.random_state(), |hashes| {
                        Ok(bloom.contains_each(hashes))
                    })
                })
                .transpose(),
            Self::Exact(bitmap) => {
                Ok(bitmap.get().map(|bitmap| bitmap.contains_each(&keys[0])))
            }
        }
    }

    /// The bytes held, none once released.
    fn size(&self) -> usize {
        match self {
            Self::Hashed(_, bloom) => bloom.get().map_or(0, |bloom| bloom.size()),
            Self::Exact(bitmap) => bitmap.get().map_or(0, |bitmap| bitmap.size()),
        }
    }

    /// Lets the keys go: every row passes from then on.
    pub(super) fn release(&self) {
        match self {
            Self::Hashed(_, bloom) => bloom.release(),
            Self::Exact(bitmap) => bitmap.release(),
        }
    }
}

/// Physical expression that keeps the rows whose join keys may be in a hash
/// join's build side, by a [`JoinBloomFilter`] over the build's key hashes or by a
/// bitmap of the keys themselves. A row with a NULL key does not match.
pub struct BloomLookupExpr {
    /// Columns in the ON clause used to compute the join key
    on_columns: Vec<PhysicalExprRef>,
    /// What holds the build side's keys
    keys: BuildKeys,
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
        let keys = BuildKeys::Hashed(random_state, bloom);
        Self::with_keys(on_columns, keys, pruning_bitmap)
    }

    pub(super) fn with_keys(
        on_columns: Vec<PhysicalExprRef>,
        keys: BuildKeys,
        pruning_bitmap: Option<Arc<KeyRangeBitmap>>,
    ) -> Self {
        Self {
            on_columns,
            keys,
            pruning_bitmap,
            verification: None,
        }
    }

    /// The probe side's join key expressions the filter tests. Unlike
    /// [`PhysicalExpr::children`], these leave out the verification.
    pub fn on_columns(&self) -> &[PhysicalExprRef] {
        &self.on_columns
    }

    /// Which parts of this build side's key range hold keys, for container pruning.
    pub fn pruning_bitmap(&self) -> Option<&Arc<KeyRangeBitmap>> {
        self.pruning_bitmap.as_ref()
    }

    /// Attach the build's verifier only for a single join key. Composite keys
    /// keep the usual approximate Bloom check, and an exact check needs none.
    pub fn with_verification(mut self, verification: PhysicalExprRef) -> Self {
        if self.on_columns.len() == 1 && matches!(self.keys, BuildKeys::Hashed(..)) {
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
        let bytes = self.keys.size();
        write!(f, "{self}({columns}; {bytes} bytes)")
    }
}

impl Hash for BloomLookupExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.on_columns.dyn_hash(state);
        self.keys.id().hash(state);
        self.verification.hash(state);
    }
}

impl PartialEq for BloomLookupExpr {
    fn eq(&self, other: &Self) -> bool {
        self.on_columns == other.on_columns
            && self.keys.id() == other.keys.id()
            && self.verification == other.verification
    }
}

impl Eq for BloomLookupExpr {}

impl Display for BloomLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.keys {
            BuildKeys::Hashed(..) => "bloom_lookup",
            BuildKeys::Exact(_) => "key_lookup",
        })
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
        let mut lookup = BloomLookupExpr::with_keys(
            children,
            self.keys.clone(),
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
        let keys = evaluate_expressions_to_arrays(&self.on_columns, batch)?;
        let Some(mut matched) = self.keys.contains_each(&keys)? else {
            // The join's probe side is done: let every row through.
            return Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                true;
                batch.num_rows()
            ]))));
        };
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
        f.write_str(match self.keys {
            BuildKeys::Hashed(..) => "bloom_lookup",
            BuildKeys::Exact(_) => "key_lookup",
        })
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

    /// Every way of checking a batch gives what checking its rows gives, for
    /// filters with and without prefetches and batches that end within a word.
    #[test]
    fn test_bloom_contains_each_matches_contains() {
        for keys in [1, 1_000, 1_000_000] {
            let mut bloom = JoinBloomFilter::with_keys(keys);
            let hashes = join_hashes(&[Arc::new(Int64Array::from_iter_values(
                0..2 * keys as i64 + 200,
            ))]);
            hashes[..keys].iter().for_each(|&hash| bloom.insert(hash));
            for rows in [0, 1, 63, 64, 65, 127, 200, hashes.len()] {
                let hashes = &hashes[hashes.len() - rows..];
                let expected =
                    BooleanBuffer::from_iter(hashes.iter().map(|&h| bloom.contains(h)));
                assert_eq!(bloom.contains_each(hashes), expected);
                assert_eq!(bloom.check_each(hashes), expected);
            }
        }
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
