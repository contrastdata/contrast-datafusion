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

//! Read-only index for a retained dimension with a unique hash for every row.
use super::{
    BooleanArray, BooleanBuffer, JoinHashMapType, MapOffset, NullBuffer, RowsByHash,
};
use crate::joins::join_hash_table::JoinHashTable;

pub(super) struct Packed {
    bits: u32,
    // Each word contains the full hash suffix and the original row number.
    words: Vec<u64>,
    // Every 32 buckets have an absolute offset. The rest are byte deltas.
    base: Vec<u32>,
    delta: Vec<u8>,
}

impl Packed {
    pub(super) fn build(table: &JoinHashTable<u32>, rows: usize) -> Option<Self> {
        if rows != table.len() || !(256..=1 << 30).contains(&rows) {
            return None;
        }
        let buckets = rows.next_power_of_two();
        let bits = buckets.trailing_zeros();
        let bucket = |h: u64| (h >> (64 - bits)) as usize;
        let mut starts = vec![0u32; buckets + 1];
        let mut valid_rows = true;
        table.each_slot(|h, row| {
            valid_rows &= (row as usize) < rows;
            starts[bucket(h) + 1] += 1;
        });
        if !valid_rows {
            return None;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut base = Vec::with_capacity(buckets / 32 + 1);
        let mut delta = Vec::with_capacity(buckets + 1);
        for group in starts.chunks(32) {
            base.push(group[0]);
            for &offset in group {
                delta.push(u8::try_from(offset - group[0]).ok()?);
            }
        }
        let mut words = vec![0; rows];
        table.each_slot(|h, row| {
            let at = &mut starts[bucket(h)];
            words[*at as usize] = (h << bits) | u64::from(row);
            *at += 1;
        });
        Some(Self {
            bits,
            words,
            base,
            delta,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.words.capacity() * 8
            + self.base.capacity() * 4
            + self.delta.capacity()
    }

    fn offset(&self, b: usize) -> usize {
        self.base[b / 32] as usize + usize::from(self.delta[b])
    }

    #[inline]
    fn lookup(&self, h: u64) -> Option<u64> {
        let b = (h >> (64 - self.bits)) as usize;
        let mask = (1u64 << self.bits) - 1;
        self.words[self.offset(b)..self.offset(b + 1)]
            .iter()
            .find(|&&w| (w & !mask) == h << self.bits)
            .map(|w| w & mask)
    }
}

impl JoinHashMapType for Packed {
    fn extend_zero(&mut self, _: usize) {
        unreachable!("retained map is immutable")
    }
    fn update_from_iter<'a>(
        &mut self,
        _: Box<dyn Iterator<Item = (usize, &'a u64)> + Send + 'a>,
        _: usize,
    ) {
        unreachable!("retained map is immutable")
    }
    fn get_matched_indices<'a>(
        &self,
        iter: Box<dyn Iterator<Item = (usize, &'a u64)> + 'a>,
        deleted: Option<usize>,
    ) -> (Vec<u32>, Vec<u64>) {
        iter.filter_map(|(i, &h)| {
            Some((
                i as u32,
                self.lookup(h)?.checked_sub(deleted.unwrap_or(0) as u64)?,
            ))
        })
        .unzip()
    }
    fn get_matched_indices_with_limit_offset(
        &self,
        hashes: &[u64],
        valid: Option<&NullBuffer>,
        limit: usize,
        offset: MapOffset,
        inputs: &mut Vec<u32>,
        rows: &mut Vec<u64>,
    ) -> Option<MapOffset> {
        inputs.clear();
        rows.clear();
        let start = offset.0 + usize::from(offset.1.is_some());
        for (i, &h) in hashes.iter().enumerate().skip(start) {
            if valid.is_some_and(|v| v.is_null(i)) {
                continue;
            }
            if let Some(row) = self.lookup(h) {
                inputs.push(i as u32);
                rows.push(row);
                if rows.len() == limit {
                    return (i + 1 < hashes.len()).then_some((i, Some(0)));
                }
            }
        }
        None
    }
    fn contain_hashes(&self, h: &[u64]) -> BooleanArray {
        BooleanArray::new(
            BooleanBuffer::collect_bool(h.len(), |i| self.lookup(h[i]).is_some()),
            None,
        )
    }
    fn for_each_hash(&self, f: &mut dyn FnMut(u64)) {
        for b in 0..self.delta.len() - 1 {
            for &w in &self.words[self.offset(b)..self.offset(b + 1)] {
                f(((b as u64) << (64 - self.bits)) | (w >> self.bits));
            }
        }
    }
    fn rows_by_hash(&self) -> Option<RowsByHash> {
        let mask = (1u64 << self.bits) - 1;
        Some(RowsByHash {
            first: self.words.iter().map(|&w| w & mask).collect(),
            ..Default::default()
        })
    }
    fn len(&self) -> usize {
        self.words.len()
    }
    fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // The same lookup with every continuation boundary, including NULL, absent
    // and repeated probe hashes. Include the highest and lowest possible hash.
    #[test]
    fn packed_matches_mutable_table() {
        for n in [256, 257, 4099] {
            let mut hashes: Vec<_> = (0..n)
                .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .collect();
            hashes[n - 1] = u64::MAX;
            let mut src = JoinHashTable::<u32>::with_capacity(n);
            src.extend(hashes.iter().enumerate().rev(), 0);
            let packed = Packed::build(&src, n).unwrap();
            let mut keys = Vec::new();
            packed.for_each_hash(&mut |h| keys.push(h));
            keys.sort_unstable();
            let mut expected = hashes.clone();
            expected.sort_unstable();
            assert_eq!(keys, expected);
            let probe = [
                hashes[n - 1],
                hashes[n - 1],
                17,
                0,
                hashes[n / 2],
                hashes[1],
            ];
            for deleted in [None, Some(0), Some(1), Some(n / 2), Some(n)] {
                assert_eq!(
                    packed
                        .get_matched_indices(Box::new(probe.iter().enumerate()), deleted),
                    src.matched_indices(probe.iter().enumerate(), deleted)
                );
            }
            assert_eq!(packed.contain_hashes(&probe), src.contain_hashes(&probe));
            let mut grouped = packed.rows_by_hash().unwrap();
            grouped.first.sort_unstable();
            assert_eq!(grouped.first, (0..n as u64).collect::<Vec<_>>());
            assert!(grouped.others.is_empty() && grouped.owners.is_empty());
            let nulls = NullBuffer::from(vec![true, false, true, true, true, true]);
            for limit in 1..=probe.len() {
                let mut offset = Some((0, None));
                while let Some(start) = offset {
                    let (mut a, mut b, mut c, mut d) = (vec![], vec![], vec![], vec![]);
                    offset = src.matched_indices_with_limit_offset(
                        &probe,
                        Some(&nulls),
                        limit,
                        start,
                        &mut a,
                        &mut b,
                    );
                    let next = packed.get_matched_indices_with_limit_offset(
                        &probe,
                        Some(&nulls),
                        limit,
                        start,
                        &mut c,
                        &mut d,
                    );
                    assert_eq!((a, b, offset), (c, d, next));
                }
            }
        }
    }

    #[test]
    fn duplicate_or_skewed_hashes_keep_original_index() {
        for hashes in [vec![5; 512], (0..512).collect()] {
            let mut table = JoinHashTable::<u32>::with_capacity(hashes.len());
            table.extend(hashes.iter().enumerate(), 0);
            assert!(Packed::build(&table, hashes.len()).is_none());
        }
    }
}
