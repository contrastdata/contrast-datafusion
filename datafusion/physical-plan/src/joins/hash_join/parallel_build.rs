// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The hash table of a large build side, built on several threads at once.
//!
//! A join that collects its build side builds one table that all its probe
//! streams share, and they wait for it. Built on one thread, that table is a
//! serial step of the query: tens of millions of rows take a core a second or
//! more while the others idle. Here threads first hash runs of the batches,
//! each sorting its rows by the region of the table their lookups start in,
//! then fill the regions of the table at once, one thread each (see
//! [`JoinHashTable::build_in_regions`]). The table is the one a build on one
//! thread makes, with each hash's rows chained in the same order.
//!
//! [`JoinHashTable::build_in_regions`]: crate::joins::join_hash_table::JoinHashTable::build_in_regions

use std::num::NonZero;

use arrow::record_batch::RecordBatch;
use datafusion_common::hash_utils::{RandomState, create_hashes};
use datafusion_common::{NullEquality, Result};
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;

use crate::joins::join_hash_map::JoinHashMapU32;
use crate::joins::join_hash_table::{RegionRows, Regions};
use crate::joins::utils::matchable_join_keys;

/// Build sides of fewer rows are built on one thread, which takes a few
/// milliseconds for them.
const MIN_ROWS: usize = 1 << 18;
/// The fewest rows a thread of a build takes, so that a thread does enough to
/// be worth starting.
const MIN_ROWS_PER_THREAD: usize = 1 << 16;

/// The threads that build the table of `rows` build rows for a join of
/// `partitions` probe streams: as many as the streams that wait for it, on
/// the cores the process may run on, but one for a small build side.
pub(super) fn build_threads(rows: usize, partitions: usize) -> usize {
    if rows < MIN_ROWS {
        return 1;
    }
    let cores = std::thread::available_parallelism().map_or(1, NonZero::get);
    partitions.min(cores).min(rows / MIN_ROWS_PER_THREAD).max(1)
}

/// The bytes a build of `rows` rows on several threads holds besides its
/// table: each row with its hash, by the region of the table it starts in,
/// and each row's link to the row it is chained to, by its range of rows.
pub(super) fn transient_size(rows: usize) -> usize {
    rows * (size_of::<u64>() + 3 * size_of::<u32>())
}

/// The table of the rows of `batches`, numbered as the join concatenates them
/// (first batch first), built on `threads` threads. It is the table that
/// `update_hash` builds from the batches one by one, last batch first, each at
/// the index of its first row.
pub(super) fn build_map(
    on_left: &[PhysicalExprRef],
    batches: &[RecordBatch],
    random_state: &RandomState,
    null_equality: NullEquality,
    threads: usize,
) -> Result<JoinHashMapU32> {
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let regions = &Regions::new(rows, threads);
    let parts = std::thread::scope(|scope| {
        let threads: Vec<_> = runs(batches, threads)
            .into_iter()
            .map(|run| {
                scope.spawn(move || {
                    hash_run(on_left, &run, random_state, null_equality, regions)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().expect("hashing build rows panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    // Rows are added last batch first: the last run's first.
    let mut parts = parts;
    parts.reverse();
    Ok(JoinHashMapU32::build_in_regions(rows, &parts, regions))
}

/// The batches, each with the index of its first row, in at most `threads`
/// runs of about as many rows each.
fn runs(batches: &[RecordBatch], threads: usize) -> Vec<Vec<(usize, &RecordBatch)>> {
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let per_run = rows.div_ceil(threads.max(1)).max(1);
    let mut runs = vec![];
    let mut run = vec![];
    let (mut first, mut run_rows) = (0, 0);
    for batch in batches {
        run.push((first, batch));
        first += batch.num_rows();
        run_rows += batch.num_rows();
        if run_rows >= per_run {
            runs.push(std::mem::take(&mut run));
            run_rows = 0;
        }
    }
    if !run.is_empty() {
        runs.push(run);
    }
    runs
}

/// The rows of `run` that can match, with their hashes, by the region of
/// `regions` that their lookups start in, in the order `update_hash` adds
/// them: last batch first, each batch's rows last first.
fn hash_run(
    on_left: &[PhysicalExprRef],
    run: &[(usize, &RecordBatch)],
    random_state: &RandomState,
    null_equality: NullEquality,
    regions: &Regions,
) -> Result<Vec<RegionRows>> {
    let run_rows: usize = run.iter().map(|(_, batch)| batch.num_rows()).sum();
    // A region takes about its share of the rows; a few take more.
    let share = run_rows / regions.len();
    let mut parts: Vec<RegionRows> = (0..regions.len())
        .map(|_| RegionRows::with_capacity(share + share / 8))
        .collect();
    let mut hashes = vec![];
    for &(first, batch) in run.iter().rev() {
        let rows = batch.num_rows();
        let keys = evaluate_expressions_to_arrays(on_left, batch)?;
        hashes.clear();
        hashes.resize(rows, 0);
        create_hashes(&keys, random_state, &mut hashes)?;
        let valid = matchable_join_keys(&keys, null_equality);
        for row in (0..rows).rev() {
            if valid.as_ref().is_some_and(|valid| valid.is_null(row)) {
                continue;
            }
            let hash = hashes[row];
            parts[regions.of(hash)].push((first + row) as u32, hash);
        }
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_physical_expr::expressions::col;

    use super::*;
    use crate::joins::join_hash_map::{JoinHashMapType, ProbeOffset};
    use crate::joins::utils::update_hash;

    /// Batches of `keys`, `per_batch` rows each.
    fn batches(
        keys: &[Option<i64>],
        per_batch: usize,
    ) -> (Arc<Schema>, Vec<RecordBatch>) {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let batches = keys
            .chunks(per_batch)
            .map(|chunk| {
                let column: ArrayRef = Arc::new(Int64Array::from(chunk.to_vec()));
                RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap()
            })
            .collect();
        (schema, batches)
    }

    /// The table `update_hash` builds from `batches`, last batch first, each at
    /// its position in their concatenation, as the join builds it on one thread.
    fn serial_map(
        on: &[PhysicalExprRef],
        batches: &[RecordBatch],
        random_state: &RandomState,
    ) -> JoinHashMapU32 {
        let rows = batches.iter().map(RecordBatch::num_rows).sum();
        let mut map = JoinHashMapU32::with_capacity(rows);
        let mut offset = rows;
        for batch in batches.iter().rev() {
            offset -= batch.num_rows();
            let mut hashes = vec![0; batch.num_rows()];
            update_hash(
                on,
                batch,
                &mut map,
                offset,
                random_state,
                &mut hashes,
                0,
                true,
                NullEquality::NullEqualsNothing,
            )
            .unwrap();
        }
        map
    }

    /// Every match of each probe hash, in the order the map gives them.
    fn matches(map: &JoinHashMapU32, probe: &[u64]) -> Vec<(u32, u64)> {
        let (mut input, mut matched) = (vec![], vec![]);
        let mut all = vec![];
        let mut offset = Some(ProbeOffset::AtRow { row: 0 });
        while let Some(from) = offset {
            offset = map.get_matched_indices_with_limit_offset(
                probe,
                None,
                1000,
                from,
                &mut input,
                &mut matched,
            );
            all.extend(input.iter().copied().zip(matched.iter().copied()));
        }
        all
    }

    fn hashes_of(keys: &[Option<i64>], random_state: &RandomState) -> Vec<u64> {
        let column: ArrayRef = Arc::new(Int64Array::from(keys.to_vec()));
        let mut hashes = vec![0; keys.len()];
        create_hashes(&[column], random_state, &mut hashes).unwrap();
        hashes
    }

    /// A parallel build matches every probe key to the same rows in the same
    /// order as a build on one thread, across many repeated keys, NULL keys,
    /// and regions full enough that rows spill past their region's end.
    #[test]
    fn a_parallel_build_chains_rows_as_a_serial_build() {
        let random_state = RandomState::with_seed(0);
        // Forced hash collisions match every probe row to every build row.
        let rows = if cfg!(feature = "force_hash_collisions") {
            3_000
        } else {
            300_000
        };
        let keys: Vec<Option<i64>> = (0..rows)
            .map(|i| match i % 97 {
                0 => None,
                r if r < 30 => Some(i % 1_000),
                _ => Some(i * 7_919 % 200_003),
            })
            .collect();
        let (schema, batches) = batches(&keys, 4_096);
        let on = vec![col("k", &schema).unwrap()];
        let serial = serial_map(&on, &batches, &random_state);
        for threads in [2, 3, 8, 61] {
            let parallel = build_map(
                &on,
                &batches,
                &random_state,
                NullEquality::NullEqualsNothing,
                threads,
            )
            .unwrap();
            assert_eq!(parallel.len(), serial.len(), "{threads} threads");
            let probe: Vec<Option<i64>> = if cfg!(feature = "force_hash_collisions") {
                (0..20).map(Some).collect()
            } else {
                (0..1_100).chain(200_000..200_100).map(Some).collect()
            };
            let probe = hashes_of(&probe, &random_state);
            assert_eq!(
                matches(&parallel, &probe),
                matches(&serial, &probe),
                "{threads} threads"
            );
        }
    }

    #[test]
    fn small_build_sides_take_one_thread() {
        assert_eq!(build_threads(MIN_ROWS - 1, 64), 1);
        assert!(build_threads(MIN_ROWS * 64, 64) >= 1);
        assert!(build_threads(MIN_ROWS * 64, 4) <= 4);
    }
}
