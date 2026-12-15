// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A join that counts matches or only marks rows on its build side can
//! represent repeated probe keys by one row and their multiplicity. If
//! the initial lookups fill batches from a fraction of its input, try
//! each repeated probe key in the untouched suffix once. The ordinary lookup
//! still checks every candidate for equality, including hash collisions.

use std::sync::Arc;

use arrow::array::downcast_integer_array;
use arrow::array::{Array, ArrayRef, PrimitiveArray};
use arrow::buffer::NullBuffer;

use crate::joins::join_hash_map::ProbeOffset;

/// Probe rows represented by each lookup. A representative and the rows it
/// replaces must have identical keys. A slot collision only misses a saving.
#[derive(Debug)]
pub(super) struct Multiplicity(Vec<u16>);

impl Multiplicity {
    /// Only rows that have not started can be folded. In particular, the
    /// chain straddling the last chunk still has to finish as a single row.
    pub(super) fn try_fold(
        keys: &mut [ArrayRef],
        valid: &mut Option<NullBuffer>,
        array_map: bool,
        offset: ProbeOffset,
        matched: &[u32],
        observed: usize,
        batch_size: usize,
    ) -> Option<Self> {
        let start = match offset {
            ProbeOffset::AtRow { row } => row,
            ProbeOffset::MidChain { row, .. } => row + 1,
        };
        let [key] = keys else { return None };
        let len = key.len();
        let matches = matched.len();
        // Require strong expansion before paying for any extra key lookups.
        // A single lookup can then represent at most batch_size * len rows.
        if start == 0
            || matches == 0
            || start > observed / 32
            || len > u16::MAX as usize
            || len <= start + 1
            || batch_size.checked_mul(len).is_none()
        {
            return None;
        }
        // Bound scratch independently of the build. Compare actual integers,
        // never hashes, even when the join uses a perfect hash table.
        let (counts, masked) = downcast_integer_array!(key => {
            // A hot prefix followed by many repeated *misses* would
            // make deduplication pointless. Look for a key responsible
            // for the expansion across the remainder of the batch.
            // A cyclic input can have disjoint keys at the two ends,
            // so sample the middle of each interval.
            const SAMPLE: usize = 256;
            let slot_for = |i: usize| {
                ((key.value(i) as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 54) as usize
            };
            let mut slots = [u16::MAX; 1024];
            for &i in matched.iter().step_by(matches.div_ceil(SAMPLE)) {
                slots[slot_for(i as usize)] = i as u16;
            }
            let remaining = len - start;
            let samples = remaining.min(SAMPLE);
            if !(0..samples).any(|sample| {
                let i = start + (2 * sample + 1) * remaining / (2 * samples);
                let prev = slots[slot_for(i)];
                prev != u16::MAX && key.is_valid(i) && key.value(prev as usize) == key.value(i)
            }) {
                return None;
            }
            slots.fill(u16::MAX);
            let mut counts = vec![1u16; len];
            let mut folded = 0;
            for i in start..len {
                if key.is_null(i) {
                    continue;
                }
                let value = key.value(i);
                let slot = &mut slots[slot_for(i)];
                let prev = usize::from(*slot);
                if prev != u16::MAX as usize && key.value(prev) == value {
                    counts[prev] += 1;
                    counts[i] = 0;
                    folded += 1;
                } else {
                    *slot = i as u16;
                }
            }
            // The weighted path has to read each surviving index. Aim
            // to save at least eight pairs per remaining input row.
            if (observed / start).saturating_mul(folded) < 8 * (len - start) {
                return None;
            }
            // ArrayMap reads validity from the key itself. The hash table
            // uses a separate mask, so it can keep a null-free key and
            // use the fast equality check on the remaining candidates.
            let keep = NullBuffer::from_iter((0..len).map(|i| counts[i] != 0 && key.is_valid(i)));
            let masked = array_map.then(|| with_validity(key, keep.clone()));
            *valid = Some(keep);
            (counts, masked)
        }
        _ => return None);
        if let Some(masked) = masked {
            *key = masked;
        }
        Some(Self(counts))
    }

    /// Logical matches and newly matched probe rows, accounting for both
    /// repeated keys and a chain continuing from the preceding lookup.
    pub(super) fn tally(
        &self,
        indices: &[u32],
        last: &mut Option<u32>,
    ) -> (usize, usize) {
        let mut matches = 0;
        let mut hits = 0;
        for &i in indices {
            let weight = usize::from(self.0[i as usize]);
            matches += weight;
            if Some(i) != *last {
                hits += weight;
                *last = Some(i);
            }
        }
        (matches, hits)
    }
}

fn with_validity<T: arrow::datatypes::ArrowPrimitiveType>(
    a: &PrimitiveArray<T>,
    keep: NullBuffer,
) -> ArrayRef {
    Arc::new(PrimitiveArray::<T>::new(a.values().clone(), Some(keep)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ProbeOffset::{AtRow, MidChain};
    use arrow::array::UInt64Array;

    #[test]
    fn skip_low_fanout_and_distinct_suffixes() {
        let matched = vec![0; 8192];
        for (keys, offset) in [
            (vec![7; 8192], AtRow { row: 1024 }),
            ((0..8192).collect(), AtRow { row: 1 }),
            ([vec![1; 3], vec![2; 8189]].concat(), AtRow { row: 2 }),
            (vec![7; 65536], AtRow { row: 1 }),
        ] {
            let key: ArrayRef = Arc::new(UInt64Array::from(keys));
            let mut values = [Arc::clone(&key)];
            let mut valid = None;
            assert!(
                Multiplicity::try_fold(
                    &mut values,
                    &mut valid,
                    true,
                    offset,
                    &matched,
                    matched.len(),
                    8192
                )
                .is_none()
            );
            assert!(Arc::ptr_eq(&key, &values[0]));
            assert!(valid.is_none());
        }
    }

    #[test]
    fn detects_repetition_between_distinct_ends_of_a_batch() {
        let keys = UInt64Array::from_iter_values((0..8192).map(|i| i % 1024));
        let mut values: [ArrayRef; 1] = [Arc::new(keys)];
        let mut valid = None;
        let matched: Vec<_> = (0..8192).map(|i| i / 64).collect();
        let weights = Multiplicity::try_fold(
            &mut values,
            &mut valid,
            false,
            AtRow { row: 128 },
            &matched,
            matched.len(),
            8192,
        )
        .unwrap();
        assert_eq!(
            weights.0.iter().copied().map(usize::from).sum::<usize>(),
            8192
        );
        assert!(weights.0.contains(&0));
        assert_eq!(values[0].null_count(), 0);
        assert_eq!(
            valid.unwrap().null_count(),
            weights.0.iter().filter(|&&w| w == 0).count()
        );
    }

    #[test]
    fn folding_keeps_partial_chains_and_original_row_numbers() {
        let mut values: [ArrayRef; 1] = [Arc::new(UInt64Array::from(vec![
            Some(u64::MAX),
            Some(u64::MAX),
            None,
            Some(0),
            Some(u64::MAX),
            Some(0),
        ]))];
        let mut valid = None;
        let weights = Multiplicity::try_fold(
            &mut values,
            &mut valid,
            true,
            MidChain { row: 0, next: 1 },
            &[0; 64],
            64,
            64,
        )
        .unwrap();
        assert_eq!(weights.0, [1, 2, 1, 2, 0, 0]);
        assert_eq!(valid.as_ref(), values[0].nulls());
        assert_eq!(
            valid.unwrap().valid_indices().collect::<Vec<_>>(),
            [0, 1, 3]
        );
        let mut last = Some(0);
        assert_eq!(weights.tally(&[0, 1, 1], &mut last), (5, 2));
        assert_eq!(weights.tally(&[1, 3], &mut last), (4, 2));
    }
}
