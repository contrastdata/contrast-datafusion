// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Evaluating a scan's filters while decoding only where that pays.
//!
//! A filter evaluated while decoding (a `RowFilter`) saves decoding the other
//! columns of the rows it rejects. Each conjunct of the scan's predicate counts
//! the rows it checks and keeps, the runs its results form and the time it
//! takes, across the scan's files, and is evaluated while decoding while that
//! pays: a static filter while it rejects long runs of rows, a dynamic filter
//! while it costs less than the work it saves the operators after the scan.
//! Before it is measured, a static filter is evaluated while decoding if the
//! scan outputs its columns and the other columns it may spare decoding dwarf
//! them; so is a dynamic filter that static filters evaluated while decoding
//! would keep rows from.
//! Those evaluated while decoding go in the order of what a row they reject
//! costs, cheapest first. Behind static filters that keep few rows, static
//! filters that do not pay alone follow them: they check only the rows kept,
//! whose columns are decoded anyway. Other conjuncts are evaluated on the
//! decoded batches, except dynamic ones that do not pay, which the operator
//! that made them applies. A conjunct that stopped paying is measured again
//! some files later.

mod counted;

use std::cell::LazyCell;
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::Poll;

use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, ScalarValue};
use datafusion_physical_expr::expressions::{
    DynamicFilterPhysicalExpr, Literal, is_infallible,
};
use datafusion_physical_expr::utils::{collect_columns, conjunction, split_conjunction};
use datafusion_physical_expr_common::physical_expr::{
    PhysicalExpr, is_volatile, snapshot_generation,
};
use datafusion_physical_plan::coalesce::{LimitedBatchCoalescer, PushBatchStatus};
use datafusion_physical_plan::joins::BloomLookupExpr;
use datafusion_pruning::PruningPredicate;
use futures::stream::BoxStream;
use futures::{StreamExt, ready};
use parking_lot::Mutex;
use parquet::file::metadata::ParquetMetaData;

use self::counted::{BaselineExpr, CountedExpr, Counts, DeferredExpr, MIN_MEAN_RUN};
use crate::row_filter::{is_row_filter_candidate, root_column_bytes};
use crate::row_group_filter::{proven_by_statistics, proving_predicate};

/// Bytes occupied by one decoded Arrow string or binary view.
const VIEW_BYTES: usize = size_of::<u128>();

/// Files a scan opens after a filter proved not to pay before it is sampled
/// again.
const RESAMPLE_FILES: u64 = 16;
/// How many times larger than their own columns the columns that static filters
/// save decoding must be for a file to evaluate them while decoding before
/// they are measured.
const PROMISING_RATIO: f64 = 4.0;
/// The share of rows that static filters evaluated while decoding may keep for
/// the static filters that do not pay alone to follow them there.
const MAX_TRAILED_KEPT: f64 = 1.0 / 16.0;

/// The filters one file evaluates.
pub(crate) struct FileFilters<R> {
    /// Evaluated while decoding.
    pub(crate) row_filter: Option<R>,
    /// Evaluated on each decoded batch.
    pub(crate) after_decoding: Option<Arc<dyn PhysicalExpr>>,
    /// The dynamic conjuncts evaluated on each decoded batch after
    /// `after_decoding`, in turn: see [`checks_every_row`].
    pub(crate) dynamic_after_decoding: Vec<Arc<dyn PhysicalExpr>>,
    /// Where the file notes the rows its static conjuncts keep, for the
    /// recording predicate it was given.
    pub(crate) records: Recording,
}

/// Where a file that records its static filter notes the rows that filter
/// keeps.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Recording {
    /// Nowhere: the file was given no recording predicate, or a dynamic
    /// filter drops rows before any static one sees them.
    #[default]
    None,
    /// In the row filter, by the recording predicate, ahead of the dynamic
    /// filters there.
    WhileDecoding,
    /// On the decoded batches, after the static conjuncts there and before
    /// the dynamic ones: the row filter has only static ones.
    AfterDecoding,
}

impl<R> Default for FileFilters<R> {
    fn default() -> Self {
        Self {
            row_filter: None,
            after_decoding: None,
            dynamic_after_decoding: vec![],
            records: Recording::None,
        }
    }
}

/// A static filter's counts if the next file evaluates it, and its counts so far.
type SampledAndMeasured = (Option<Arc<Counts>>, Option<Arc<Counts>>);

/// The conjuncts of a scan's predicate, placed where one file evaluates them.
#[derive(Debug, Default)]
struct PlacedConjuncts {
    /// Static conjuncts to evaluate while decoding.
    static_row_filters: Vec<StaticRowFilter>,
    /// Dynamic conjuncts to evaluate while decoding, each with what a row it
    /// rejects costs.
    dynamic_row_filters: Vec<(f64, Arc<dyn PhysicalExpr>)>,
    /// Static conjuncts that do not pay alone, to evaluate while decoding after
    /// the others, each with what a row it rejects costs.
    trailing_row_filters: Vec<(f64, Arc<dyn PhysicalExpr>)>,
    /// Conjuncts to evaluate on each decoded batch, the static ones first.
    after_decoding: Vec<Arc<dyn PhysicalExpr>>,
    /// How many of `after_decoding` are static.
    static_after_decoding: usize,
    /// The flags that turn on the Bloom tests deferred behind exact membership
    /// checks placed while decoding: a file that builds no row filter must set
    /// them, or neither test would check its rows.
    verified_stops: Vec<Arc<AtomicBool>>,
}

/// A static conjunct one file evaluates while decoding.
#[derive(Debug)]
struct StaticRowFilter {
    /// Evaluated while decoding, until it proves not to pay.
    while_decoding: Arc<dyn PhysicalExpr>,
    /// Twin checked on decoded batches once `while_decoding` stops; `None` when the
    /// scan does not output the filter's columns.
    after_decoding: Option<Arc<dyn PhysicalExpr>>,
    /// The conjunct, for a file whose decoder cannot evaluate it.
    conjunct: Arc<dyn PhysicalExpr>,
    /// What a row it rejects costs.
    cost: f64,
}

/// What the conjuncts of one scan's predicate checked and kept, shared by all
/// of the scan's files.
#[derive(Debug, Default)]
pub(crate) struct AdaptiveRowFilters {
    counts: Mutex<HashMap<Key, Arc<Counts>>>,
    files: AtomicU64,
    /// Whether the scan leaves completed join filters' exact membership checks
    /// out of its row filters: the `verified_join_probe` Parquet option, off.
    no_verified_probe: AtomicBool,
}

/// A dynamic filter is known by its expression id, which its updates keep; a
/// static one by its hash, so a collision only shares a sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Static(u64),
    Dynamic(u64),
    Verified(u64),
}

impl AdaptiveRowFilters {
    /// Sets whether the scan may evaluate a completed join filter's exact
    /// membership check while decoding (the `verified_join_probe` option).
    pub(crate) fn set_verified_join_probe(&self, enabled: bool) {
        self.no_verified_probe.store(!enabled, Ordering::Relaxed);
    }

    /// The row filter and after-decoding filter one file evaluates of
    /// `conjuncts`, the [`unproven_conjuncts`] of the scan's predicate.
    /// `row_filter` builds the row filter over the conjunction to evaluate while
    /// decoding, in the order to evaluate them, with a predicate and the
    /// conjunction after it if it goes in between.
    ///
    /// With a `recording` predicate, the file notes the rows its static
    /// conjuncts keep where its order of evaluation lets it: see
    /// [`FileFilters::records`].
    pub(crate) fn file_filters<R, P>(
        &self,
        conjuncts: &[Arc<dyn PhysicalExpr>],
        file_schema: &SchemaRef,
        metadata: &ParquetMetaData,
        projected: &[usize],
        recording: Option<P>,
        mut row_filter: impl FnMut(
            &Arc<dyn PhysicalExpr>,
            Option<(P, Option<&Arc<dyn PhysicalExpr>>)>,
        ) -> Option<R>,
    ) -> Result<FileFilters<R>> {
        if conjuncts.is_empty() {
            return Ok(FileFilters::default());
        }
        let PlacedConjuncts {
            static_row_filters,
            dynamic_row_filters,
            trailing_row_filters,
            mut after_decoding,
            static_after_decoding,
            verified_stops,
        } = self.place_in_file(
            &conjunction(conjuncts.to_vec()),
            file_schema,
            projected,
            |roots| {
                root_column_bytes(roots, metadata) as f64
                    / metadata.file_metadata().num_rows().max(1) as f64
            },
        );
        // The dynamic conjuncts follow the static ones on the decoded batches,
        // and a file that records after decoding notes the rows the static
        // ones keep there before the dynamic ones see them.
        let dynamic_after_decoding = after_decoding.split_off(static_after_decoding);
        // A static filter the decoder cannot evaluate in this file is evaluated
        // after it.
        let mut decoded = Vec::with_capacity(static_row_filters.len());
        for filter in static_row_filters {
            if is_row_filter_candidate(&filter.while_decoding, file_schema, metadata)? {
                decoded.push(filter);
            } else {
                after_decoding.push(filter.conjunct);
            }
        }
        // Trailing filters need a static filter ahead of them.
        let mut trailing = Vec::with_capacity(trailing_row_filters.len());
        for (cost, filter) in trailing_row_filters {
            if !decoded.is_empty()
                && is_row_filter_candidate(&filter, file_schema, metadata)?
            {
                trailing.push((cost, filter));
            } else {
                after_decoding.push(filter);
            }
        }
        trailing.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        // The order the file evaluates its conjuncts in while decoding.
        let dynamic = dynamic_row_filters.clone();
        let mut while_decoding = cheapest_first(&decoded, dynamic_row_filters);
        let first_dynamic = while_decoding.iter().position(|filter| {
            dynamic
                .iter()
                .any(|(_, dynamic)| Arc::ptr_eq(dynamic, filter))
        });
        while_decoding.extend(trailing.iter().map(|(_, filter)| Arc::clone(filter)));
        // A recording file evaluates its conjuncts in that order too, and
        // notes the rows that the static ones ahead of the first dynamic one
        // keep. Static conjuncts after it only ever keep granules it would
        // have left out. If a dynamic filter comes first, nothing ahead of it
        // to note, the file records nothing, as ClickHouse writes no entry for
        // a filter that other filters dropped rows ahead of.
        let (recording_filter, records) = match (recording, first_dynamic) {
            (Some(recording), Some(position)) if position > 0 => {
                let after = while_decoding.split_off(position);
                let recording_filter = row_filter(
                    &conjunction(while_decoding.clone()),
                    Some((recording, Some(&conjunction(after.clone())))),
                );
                while_decoding.extend(after);
                match recording_filter {
                    Some(row_filter) => (Some(row_filter), Recording::WhileDecoding),
                    None => (None, Recording::None),
                }
            }
            (Some(_), None) => (None, Recording::AfterDecoding),
            _ => (None, Recording::None),
        };
        let row_filter = match recording_filter {
            Some(recording_filter) => Some(recording_filter),
            None => {
                let row_predicate =
                    (!while_decoding.is_empty()).then(|| conjunction(while_decoding));
                // The filters come in the order they are to be evaluated.
                row_predicate
                    .as_ref()
                    .and_then(|predicate| row_filter(predicate, None))
            }
        };
        // A static filter evaluated while decoding is checked after decoding
        // once it stops checking there.
        after_decoding.extend(decoded.into_iter().filter_map(|filter| {
            if row_filter.is_some() {
                filter.after_decoding
            } else {
                Some(filter.conjunct)
            }
        }));
        if row_filter.is_none() {
            after_decoding.extend(trailing.into_iter().map(|(_, filter)| filter));
            // No exact check runs while decoding: the Bloom tests deferred
            // behind them check the decoded batches instead.
            for stopped in &verified_stops {
                stopped.store(true, Ordering::Release);
            }
        }
        // Those that may fail follow all others, in the order of the query, in which
        // one may guard the next.
        after_decoding.sort_by_cached_key(|filter| {
            let conjunct = placed_conjunct(filter);
            (!is_infallible(conjunct, file_schema))
                .then(|| conjuncts.iter().position(|c| Arc::ptr_eq(c, conjunct)))
        });
        Ok(FileFilters {
            row_filter,
            after_decoding: (!after_decoding.is_empty())
                .then(|| conjunction(after_decoding)),
            dynamic_after_decoding,
            records,
        })
    }

    /// Where the next file evaluates the conjuncts of `predicate`, of which the scan
    /// outputs the `projected` file columns; `column_bytes` gives the compressed
    /// bytes a row of file columns takes.
    fn place_in_file(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        file_schema: &Schema,
        projected: &[usize],
        column_bytes: impl Fn(&[usize]) -> f64,
    ) -> PlacedConjuncts {
        let files = self.files.fetch_add(1, Ordering::Relaxed);
        let (mut dynamic, mut fixed) = (vec![], vec![]);
        // A `true` left by planning checks nothing.
        for conjunct in split_conjunction(predicate) {
            match conjunct.downcast_ref::<DynamicFilterPhysicalExpr>() {
                Some(filter) => dynamic.push((conjunct, filter)),
                None if !is_true(conjunct) => fixed.push(conjunct),
                None => {}
            }
        }
        let mut placed = PlacedConjuncts::default();
        placed.place_static(
            fixed,
            file_schema,
            &self.counts,
            files,
            projected,
            &column_bytes,
        );
        placed.static_after_decoding = placed.after_decoding.len();
        let verified_probe = !self.no_verified_probe.load(Ordering::Relaxed);
        placed.place_dynamic(
            dynamic,
            &self.counts,
            files,
            projected,
            &column_bytes,
            verified_probe,
        );
        placed
    }
}

impl PlacedConjuncts {
    /// Places the static conjuncts `fixed`. One is evaluated while
    /// decoding if the rows it rejects spare decoding output columns that no static
    /// conjunct reads, or the other conjuncts' columns where those outweigh its
    /// own, and it has proved that it pays or, before it is measured, promises to;
    /// one that does not pay follows filters evaluated while decoding that keep
    /// few rows; the others are evaluated on the decoded batches.
    fn place_static(
        &mut self,
        fixed: Vec<&Arc<dyn PhysicalExpr>>,
        file_schema: &Schema,
        counts: &Mutex<HashMap<Key, Arc<Counts>>>,
        files: u64,
        projected: &[usize],
        column_bytes: &impl Fn(&[usize]) -> f64,
    ) {
        let keys: Vec<Key> = fixed
            .iter()
            .map(|conjunct| Key::Static(hash(conjunct)))
            .collect();
        let reads: Vec<Vec<usize>> =
            fixed.iter().map(|conjunct| columns(conjunct)).collect();
        let read: HashSet<usize> = reads.iter().flatten().copied().collect();
        // Only price the other output columns when sampling or weighing
        // the cost of caching a projected view. Share the work across conjuncts.
        let saved = LazyCell::new(|| {
            projected
                .iter()
                .copied()
                .filter(|index| !read.contains(index))
                .collect::<Vec<_>>()
        });
        let saved_bytes = LazyCell::new(|| column_bytes(&saved));
        let promising = LazyCell::new(|| {
            let read: Vec<_> = read.iter().copied().collect();
            *saved_bytes >= column_bytes(&read) * PROMISING_RATIO
        });
        // Dictionary encoding can hide a wide output too. Keep the ordinary
        // decision if the other columns already fill a view per decoded row.
        // For variable-width or nested data we cannot establish a narrow row.
        let narrow_payload = LazyCell::new(|| {
            saved
                .iter()
                .try_fold(0usize, |width, &i| {
                    let field = file_schema.fields().get(i)?;
                    Some(width + field.data_type().primitive_width()?)
                })
                .is_some_and(|width| width < VIEW_BYTES)
        });
        // The share of rows the filters evaluated while decoding keep.
        let mut kept = 1.0;
        let mut unpaying = vec![];
        let spares_output = projected.iter().any(|column| !read.contains(column));
        // A conjunct that may fail for the rows that those before it reject is not
        // evaluated ahead of them, unless its twin can check the rest of the rows.
        let guarded: Vec<bool> = fixed
            .iter()
            .enumerate()
            .map(|(index, conjunct)| index > 0 && !is_infallible(conjunct, file_schema))
            .collect();
        let hands_off =
            |index: usize| reads[index].iter().all(|column| projected.contains(column));
        // A volatile filter is evaluated once, after decoding.
        let candidates: Vec<bool> = fixed
            .iter()
            .enumerate()
            .map(|(index, conjunct)| {
                // Rows it rejects spare decoding the other conjuncts' columns. A
                // filter decodes columns the scan does not output once, whether it
                // checks rows while decoding or after, so it is measured if it
                // spares any; one whose columns the scan outputs reads them in two
                // passes, which pays only where the columns it spares outweigh its own.
                let others: HashSet<usize> = reads
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != index)
                    .flat_map(|(_, columns)| columns)
                    .copied()
                    .filter(|column| !reads[index].contains(column))
                    .collect();
                let others: Vec<usize> = others.into_iter().collect();
                let outputs_own =
                    reads[index].iter().any(|column| projected.contains(column));
                let spares = spares_output
                    || (!others.is_empty()
                        && (!outputs_own
                            || column_bytes(&others) >= column_bytes(&reads[index])));
                spares && !is_volatile(conjunct) && (!guarded[index] || hands_off(index))
            })
            .collect();
        // Files share the counts, the lock only while they look them up.
        let looked_up: Vec<SampledAndMeasured> = {
            let mut counts = counts.lock();
            keys.iter()
                .zip(&candidates)
                .map(|(key, &candidate)| {
                    let sampled = candidate
                        .then(|| sampled(&mut counts, *key, false, 0, files))
                        .flatten();
                    (sampled, counts.get(key).cloned())
                })
                .collect()
        };
        for (index, (conjunct, (sampled, measured))) in
            fixed.into_iter().zip(looked_up).enumerate()
        {
            // A filter whose columns the scan outputs can hand its rows to the
            // decoded batches when it stops paying; one whose columns it does
            // not would have them decoded twice for that, so it is measured on
            // decoded batches before files evaluate it while decoding, and
            // checks to the end of the files that do.
            let hands_off = hands_off(index);
            let decode_early = |counts: &Counts| {
                let sampling = counts.sampling();
                if sampling && !(hands_off && *promising) {
                    return false;
                }
                // A filter-only column needs no cache. Keep the existing
                // decision for filters that spare only other predicates.
                if !hands_off || !spares_output {
                    return true;
                }
                if !compares_view(conjunct, file_schema) || !*narrow_payload {
                    return true;
                }
                // Each cached view takes 16 bytes, however small its dictionary
                // index. At the reader's shortest skippable run, require at
                // least that much payload per row. Longer measured runs can
                // amortize the second pass even over a narrow payload.
                let run = if sampling {
                    MIN_MEAN_RUN
                } else {
                    counts.mean_run()
                };
                run * *saved_bytes >= MIN_MEAN_RUN * VIEW_BYTES as f64
            };
            match sampled {
                Some(counts) if !decode_early(&counts) => {
                    self.after_decoding.push(counted(conjunct, counts));
                }
                Some(counts) => {
                    kept *= counts.kept_share();
                    let stopped = hands_off.then(|| Arc::new(AtomicBool::new(false)));
                    let cost = counts.nanos_per_rejected_row(column_bytes(&reads[index]));
                    self.static_row_filters.push(StaticRowFilter {
                        while_decoding: Arc::new(CountedExpr::new(
                            Arc::clone(conjunct),
                            counts,
                            stopped.clone(),
                        )),
                        after_decoding: stopped.map(|stopped| {
                            Arc::new(DeferredExpr::new(Arc::clone(conjunct), stopped))
                                as Arc<dyn PhysicalExpr>
                        }),
                        conjunct: Arc::clone(conjunct),
                        cost,
                    });
                }
                None if !is_volatile(conjunct) && !guarded[index] => {
                    unpaying.push((conjunct, measured, index))
                }
                None => self.after_decoding.push(Arc::clone(conjunct)),
            }
        }
        for (conjunct, measured, index) in unpaying {
            if !self.static_row_filters.is_empty() && kept <= MAX_TRAILED_KEPT {
                // Measured alone, which orders the trailing filters by what a
                // row they reject costs; one never measured goes last.
                let cost = measured.map_or(f64::MAX, |counts| {
                    counts.nanos_per_rejected_row(column_bytes(&reads[index]))
                });
                self.trailing_row_filters.push((cost, Arc::clone(conjunct)));
            } else {
                self.after_decoding.push(Arc::clone(conjunct));
            }
        }
    }

    /// Places the dynamic conjuncts, after the static ones: while decoding
    /// those that pay in runs the decoder can skip and, before they are
    /// measured, those that check something and promise to save behind static
    /// filters evaluated there; the others still checking or pending on the
    /// decoded batches.
    fn place_dynamic(
        &mut self,
        dynamic: Vec<(&Arc<dyn PhysicalExpr>, &DynamicFilterPhysicalExpr)>,
        counts: &Mutex<HashMap<Key, Arc<Counts>>>,
        files: u64,
        projected: &[usize],
        column_bytes: &impl Fn(&[usize]) -> f64,
        verified_probe: bool,
    ) {
        // Competing build predicates on different probe keys can each require
        // another dependent column read. The single-predicate cost below cannot
        // assign the same payload savings to several such passes.
        let single_probe = dynamic.len() == 1;
        let mut skipping = vec![];
        let dynamic: Vec<_> = dynamic
            .into_iter()
            .map(|(conjunct, filter)| (conjunct, DynamicState::of(filter)))
            .filter(|(_, state)| *state != DynamicState::Settled)
            .filter_map(|(conjunct, state)| {
                let key = Key::Dynamic(conjunct.expression_id()?);
                Some((conjunct, state, key, snapshot_generation(conjunct)))
            })
            .collect();
        let sampled: Vec<_> = {
            let mut counts = counts.lock();
            dynamic
                .into_iter()
                .filter_map(|(conjunct, state, key, generation)| {
                    let Some(sample) = sampled(&mut counts, key, true, generation, files)
                    else {
                        // Keep a generation check on open files while the producer can
                        // still replace the predicate. A completed predicate needs none.
                        let filter =
                            conjunct.downcast_ref::<DynamicFilterPhysicalExpr>()?;
                        if !filter.is_complete()
                            || snapshot_generation(conjunct) != generation
                        {
                            self.after_decoding
                                .push(counted(conjunct, Arc::clone(counts.get(&key)?)));
                        }
                        return None;
                    };
                    // The exact check is sampled on counts of its own: it costs
                    // and rejects differently from the Bloom test it strengthens.
                    let verified =
                        (cfg!(feature = "experimental-verified-parquet-probe")
                            && verified_probe
                            && single_probe
                            && state == DynamicState::Checking
                            && conjunct
                                .downcast_ref::<DynamicFilterPhysicalExpr>()
                                .is_some_and(|filter| filter.is_complete()))
                        .then(|| conjunct.expression_id())
                        .flatten()
                        .and_then(|id| {
                            gated_sample(
                                &mut counts,
                                Key::Verified(id),
                                generation,
                                files,
                            )
                        });
                    Some((conjunct, state, sample, verified))
                })
                .collect()
        };
        for (conjunct, state, counts, verified_counts) in sampled {
            let read = columns(conjunct);
            let bytes = column_bytes(&read);
            // A complete build-map lookup can disprove the sparse false positives
            // that would otherwise open every payload chunk. Try this only when
            // those chunks can pay for a second decode of the projected key;
            // subsequent files use the observed share of wholly rejected batches.
            let saved_bytes = || {
                let saved: Vec<_> = projected
                    .iter()
                    .copied()
                    .filter(|i| !read.contains(i))
                    .collect();
                column_bytes(&saved)
            };
            if let Some(verification) = verified_counts {
                let empty_share = if verification.sampling() {
                    1.0
                } else {
                    verification.empty_batch_rows.load(Ordering::Relaxed) as f64
                        / verification.checked.load(Ordering::Relaxed).max(1) as f64
                };
                if single_probe
                    && state == DynamicState::Checking
                    && bytes > 0.0
                    && read.iter().all(|i| projected.contains(i))
                    && saved_bytes() * empty_share > bytes
                    && let Some(verified) =
                        verified_membership(conjunct, Some(&verification))
                {
                    verification.baseline.set_decoding(saved_bytes(), bytes);
                    // The reader now evaluates a fixed snapshot of this completed
                    // predicate. Keep the producer generation for re-sampling.
                    verification
                        .generation
                        .store(snapshot_generation(conjunct), Ordering::Relaxed);
                    // The exact lookup and the original Bloom test have different costs.
                    // If the exact test stops within an open file, sample the original
                    // predicate on its decoded batches before handing rows to the join.
                    let stopped = Arc::new(AtomicBool::new(false));
                    self.dynamic_row_filters.push((
                        verification.nanos_per_rejected_row(bytes),
                        Arc::new(CountedExpr::new(
                            verified,
                            verification,
                            Some(Arc::clone(&stopped)),
                        )),
                    ));
                    self.after_decoding.push(Arc::new(DeferredExpr::new(
                        counted(conjunct, counts),
                        Arc::clone(&stopped),
                    )));
                    self.verified_stops.push(stopped);
                    continue;
                }
                // Turned down on a full sample: measure it afresh some files
                // later, as a filter that did not pay is, since the files that
                // reject whole batches may come later in the scan.
                if !verification.sampling() {
                    let _ = verification.resample_after.compare_exchange(
                        u64::MAX,
                        files + RESAMPLE_FILES,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
            }
            if state == DynamicState::Checking && counts.keeps_runs() {
                skipping.push((conjunct, counts, bytes));
                continue;
            }
            // Static filters evaluated while decoding would leave it few rows
            // to be measured on; alone, it is measured on every decoded row,
            // and a file does not decode in two passes for a filter that may
            // keep them all. The scan outputs its columns, so checking them
            // first decodes nothing twice, and the other columns are large
            // enough to be worth sparing.
            let while_decoding = state == DynamicState::Checking
                && counts.sampling()
                && !self.static_row_filters.is_empty()
                && read.iter().all(|index| projected.contains(index))
                && saved_bytes() >= bytes * PROMISING_RATIO;
            if while_decoding {
                let cost = counts.nanos_per_rejected_row(bytes);
                self.dynamic_row_filters
                    .push((cost, counted(conjunct, counts)));
            } else {
                // The decoder masks rows kept here and there rather than
                // skipping the others, at a cost of its own: such a filter,
                // one that does not promise to save before it is sampled, and
                // one that its producer (a join still building) has yet to
                // publish, check the decoded batches, which still spares the
                // operators after the scan.
                self.after_decoding.push(counted(conjunct, counts));
            }
        }
        // The decoder skips by the rows that all the filters it evaluates
        // keep, whose runs the runs of each cut: measured alone, a filter's
        // runs overstate theirs. Those keeping runs alone go there in the
        // order the decoder evaluates them, cheapest first, while the ends of
        // their runs together, added up, leave runs long enough; the others
        // check the decoded batches, which hold only the rows those kept.
        let mut skipping: Vec<_> = skipping
            .into_iter()
            .map(|(conjunct, counts, bytes)| {
                (counts.nanos_per_rejected_row(bytes), conjunct, counts)
            })
            .collect();
        skipping.sort_by(|(a, ..), (b, ..)| a.total_cmp(b));
        let mut ends_per_row = 0.0;
        for (cost, conjunct, counts) in skipping {
            let ends = ends_per_row + 1.0 / counts.mean_run();
            if ends * MIN_MEAN_RUN <= 1.0 {
                ends_per_row = ends;
                self.dynamic_row_filters
                    .push((cost, counted(conjunct, counts)));
            } else {
                self.after_decoding.push(counted(conjunct, counts));
            }
        }
    }
}

/// Whether the dynamic conjunct `filter`, evaluated on the decoded batches,
/// checks every row of a batch rather than only the rows the conjuncts before
/// it keep: one still sampled, to be measured on the rows the decoder would
/// skip by, and one that proved not to pay, which keeps every row without
/// checking.
pub(crate) fn checks_every_row(filter: &Arc<dyn PhysicalExpr>) -> bool {
    filter
        .downcast_ref::<CountedExpr>()
        .is_some_and(CountedExpr::checks_every_row)
}

/// For a completed predicate, replace positive conjunctive Bloom tests with
/// their build-map checks. Keep all bounds and avoid strengthening a test
/// inside a negation, an outer-join null guard, or a conditional expression.
/// With `counts`, a single Bloom test counts what it does alone into their
/// baseline, so that the check is credited only with what it adds.
fn verified_membership(
    conjunct: &Arc<dyn PhysicalExpr>,
    counts: Option<&Arc<Counts>>,
) -> Option<Arc<dyn PhysicalExpr>> {
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, KeySetExpr};
    fn verified(
        expr: &Arc<dyn PhysicalExpr>,
        counts: Option<&Arc<Counts>>,
        blooms: &mut usize,
    ) -> Option<Arc<dyn PhysicalExpr>> {
        if let Some(bloom) = expr.downcast_ref::<BloomLookupExpr>() {
            let check = Arc::clone(bloom.verification()?);
            *blooms += 1;
            let bloom: Arc<dyn PhysicalExpr> = match counts {
                Some(counts) => {
                    Arc::new(BaselineExpr::new(Arc::clone(expr), Arc::clone(counts)))
                }
                None => Arc::clone(expr),
            };
            return Some(Arc::new(BinaryExpr::new(bloom, Operator::And, check)));
        }
        if let Some(keys) = expr.downcast_ref::<KeySetExpr>() {
            // Key summaries change pruning, not row evaluation.
            return verified(keys.inner()?, counts, blooms);
        }
        let binary = expr.downcast_ref::<BinaryExpr>()?;
        if *binary.op() != Operator::And {
            return None;
        }
        let left = verified(binary.left(), counts, blooms);
        let right = verified(binary.right(), counts, blooms);
        if left.is_none() && right.is_none() {
            return None;
        }
        Some(Arc::new(BinaryExpr::new(
            left.unwrap_or_else(|| Arc::clone(binary.left())),
            Operator::And,
            right.unwrap_or_else(|| Arc::clone(binary.right())),
        )))
    }
    let filter = conjunct.downcast_ref::<DynamicFilterPhysicalExpr>()?;
    if !filter.is_complete() {
        return None;
    }
    let current = filter.current().ok()?;
    let mut blooms = 0;
    let checked = verified(&current, counts, &mut blooms)?;
    if counts.is_some() && blooms > 1 {
        // Several Bloom tests' counts would add up to no one baseline: the
        // check is measured whole, as before.
        return verified(&current, None, &mut 0);
    }
    Some(checked)
}

/// For each conjunct of a filter over files of one schema, the predicate whose
/// pruning of a file's row groups proves it true for every row of the file;
/// built on first use. A dynamic conjunct has none.
#[derive(Debug, Default)]
pub(crate) struct ConjunctProofs(OnceLock<Vec<Option<PruningPredicate>>>);

impl ConjunctProofs {
    pub(crate) fn get(
        &self,
        conjuncts: &[&Arc<dyn PhysicalExpr>],
        file_schema: &SchemaRef,
    ) -> &[Option<PruningPredicate>] {
        self.0.get_or_init(|| {
            conjuncts
                .iter()
                .map(|conjunct| {
                    if conjunct
                        .downcast_ref::<DynamicFilterPhysicalExpr>()
                        .is_some()
                    {
                        None
                    } else {
                        proving_predicate(conjunct, file_schema)
                    }
                })
                .collect()
        })
    }
}

/// The conjuncts of `predicate` but the static ones that the file's statistics
/// prove true for every row, by the `proofs` of the predicate.
pub(crate) fn unproven_conjuncts(
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    proofs: &ConjunctProofs,
    file_schema: &SchemaRef,
    metadata: &ParquetMetaData,
) -> Vec<Arc<dyn PhysicalExpr>> {
    let conjuncts = predicate.map(split_conjunction).unwrap_or_default();
    let proofs = proofs.get(&conjuncts, file_schema);
    conjuncts
        .into_iter()
        .zip(proofs)
        .filter(|(_, proof)| {
            !proof.as_ref().is_some_and(|proving| {
                proven_by_statistics(proving, file_schema, metadata)
            })
        })
        .map(|(conjunct, _)| Arc::clone(conjunct))
        .collect()
}

/// `stream` with its batches merged into batches of about `batch_size` rows,
/// ending after `limit` rows: filters evaluated after the decoder leave its
/// batches short, and the decoder then does not apply the limit.
pub(crate) fn coalesce_batches(
    mut stream: BoxStream<'static, Result<RecordBatch>>,
    batch_size: usize,
    limit: Option<usize>,
) -> BoxStream<'static, Result<RecordBatch>> {
    let mut coalescer: Option<LimitedBatchCoalescer> = None;
    let mut done = false;
    futures::stream::poll_fn(move |cx| {
        loop {
            if let Some(batch) = coalescer.as_mut().and_then(|c| c.next_completed_batch())
            {
                return Poll::Ready(Some(Ok(batch)));
            }
            if done {
                return Poll::Ready(None);
            }
            done = match ready!(stream.poll_next_unpin(cx)) {
                Some(Ok(batch)) if batch.num_rows() == 0 => continue,
                Some(Ok(batch)) => {
                    let coalescer = coalescer.get_or_insert_with(|| {
                        LimitedBatchCoalescer::new(batch.schema(), batch_size, limit)
                    });
                    match coalescer.push_batch(batch) {
                        Ok(status) => status == PushBatchStatus::LimitReached,
                        Err(e) => return Poll::Ready(Some(Err(e))),
                    }
                }
                Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                None => true,
            };
            if done && let Some(Err(e)) = coalescer.as_mut().map(|c| c.finish()) {
                return Poll::Ready(Some(Err(e)));
            }
        }
    })
    .boxed()
}

/// The counts of the filter `key` if it is to be evaluated in the next file:
/// it has not proved that it does not pay, or it did long enough ago to be
/// measured again, or it is a dynamic filter that has changed since, as its
/// `generation` tells.
fn sampled(
    counts: &mut HashMap<Key, Arc<Counts>>,
    key: Key,
    dynamic: bool,
    generation: u64,
    files: u64,
) -> Option<Arc<Counts>> {
    let entry = counts
        .entry(key)
        .or_insert_with(|| Arc::new(Counts::new(dynamic)));
    if !entry.pays() {
        if !entry.logged.swap(true, Ordering::Relaxed) {
            entry
                .resample_after
                .store(files + RESAMPLE_FILES, Ordering::Relaxed);
            let checked = entry.checked.load(Ordering::Relaxed) as f64;
            log::debug!(
                "row filter {key:?} does not pay: kept {:.4} of {checked} rows, {:.1} ns a row, runs of {:.0}",
                entry.kept.load(Ordering::Relaxed) as f64 / checked,
                entry.nanos.load(Ordering::Relaxed) as f64 / checked,
                checked / entry.runs.load(Ordering::Relaxed).max(1) as f64,
            );
        }
        if files < entry.resample_after.load(Ordering::Relaxed)
            && entry.generation.load(Ordering::Relaxed) == generation
        {
            return None;
        }
        // Files still decoding keep the old counts, and with them the
        // decision not to check.
        *entry = Arc::new(Counts::new(dynamic));
    }
    Some(Arc::clone(entry))
}

/// The counts of a dynamic filter whose placement a gate on its sample decides,
/// as an exact membership check placed only while it rejects whole batches: as
/// [`sampled`], and afresh once the files the gate set have opened since it
/// last turned the filter down, which [`sampled`] alone would not notice of a
/// filter that pays wherever it is evaluated.
fn gated_sample(
    counts: &mut HashMap<Key, Arc<Counts>>,
    key: Key,
    generation: u64,
    files: u64,
) -> Option<Arc<Counts>> {
    let sample = sampled(counts, key, true, generation, files)?;
    let after = sample.resample_after.load(Ordering::Relaxed);
    if after != u64::MAX && files >= after && sample.pays() {
        let fresh = Arc::new(Counts::new(true));
        counts.insert(key, Arc::clone(&fresh));
        return Some(fresh);
    }
    Some(sample)
}

/// The filters to evaluate while decoding, in the order of what a row they
/// reject costs: each spares the ones after it the rows it rejects.
fn cheapest_first(
    fixed: &[StaticRowFilter],
    dynamic: Vec<(f64, Arc<dyn PhysicalExpr>)>,
) -> Vec<Arc<dyn PhysicalExpr>> {
    let mut filters: Vec<(f64, Arc<dyn PhysicalExpr>)> = fixed
        .iter()
        .map(|filter| (filter.cost, Arc::clone(&filter.while_decoding)))
        .chain(dynamic)
        .collect();
    filters.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    filters.into_iter().map(|(_, filter)| filter).collect()
}

/// Only trade a cache pass for a direct equality or inequality on decoded views.
/// Pattern matching and computed keys can cost more than the cache saves.
fn compares_view(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column};

    let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    if !matches!(binary.op(), Operator::Eq | Operator::NotEq) {
        return false;
    }
    let column = if binary.right().downcast_ref::<Literal>().is_some() {
        binary.left()
    } else if binary.left().downcast_ref::<Literal>().is_some() {
        binary.right()
    } else {
        return false;
    };
    column
        .downcast_ref::<Column>()
        .and_then(|c| schema.fields().get(c.index()))
        .is_some_and(|field| {
            matches!(field.data_type(), DataType::Utf8View | DataType::BinaryView)
        })
}

/// The file columns that `filter` reads.
fn columns(filter: &Arc<dyn PhysicalExpr>) -> Vec<usize> {
    collect_columns(filter)
        .iter()
        .map(|column| column.index())
        .collect()
}

fn counted(filter: &Arc<dyn PhysicalExpr>, counts: Arc<Counts>) -> Arc<dyn PhysicalExpr> {
    Arc::new(CountedExpr::new(Arc::clone(filter), counts, None))
}

/// The conjunct that `filter`, which one file evaluates, checks.
fn placed_conjunct(filter: &Arc<dyn PhysicalExpr>) -> &Arc<dyn PhysicalExpr> {
    if filter.is::<CountedExpr>() || filter.is::<DeferredExpr>() {
        filter.children()[0]
    } else {
        filter
    }
}

fn is_true(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>()
        .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)))
}

fn hash(expr: &Arc<dyn PhysicalExpr>) -> u64 {
    let mut hasher = DefaultHasher::new();
    expr.hash(&mut hasher);
    hasher.finish()
}

/// Whether a conjunct of `predicate` is a dynamic filter that checks nothing
/// yet and may come to.
pub(crate) fn awaits_dynamic_filter(predicate: &Arc<dyn PhysicalExpr>) -> bool {
    split_conjunction(predicate)
        .into_iter()
        .any(dynamic_conjunct_pending)
}

/// Whether this dynamic conjunct is still waiting for its first predicate.
pub(crate) fn dynamic_conjunct_pending(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<DynamicFilterPhysicalExpr>()
        .is_some_and(|filter| DynamicState::of(filter) == DynamicState::Pending)
}

/// What a dynamic filter checks when a file opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DynamicState {
    /// It checks something.
    Checking,
    /// It is still `true` and may change: evaluating it while decoding would
    /// only cost the decoding of its columns.
    Pending,
    /// It is `true` for good.
    Settled,
}

impl DynamicState {
    fn of(filter: &DynamicFilterPhysicalExpr) -> Self {
        match filter.current() {
            Ok(current) if !is_true(&current) => Self::Checking,
            Ok(_) if !filter.is_complete() => Self::Pending,
            _ => Self::Settled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::counted::SAMPLE_ROWS;
    use super::*;
    use arrow::array::{BooleanArray, Int32Array};
    use arrow::datatypes::Field;
    use datafusion_expr::ColumnarValue;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, col, lit};

    impl AdaptiveRowFilters {
        fn place_conjuncts(
            &self,
            predicate: &Arc<dyn PhysicalExpr>,
            projected: &[usize],
            column_bytes: impl Fn(&[usize]) -> f64,
        ) -> PlacedConjuncts {
            self.place_in_file(predicate, &schema(), projected, column_bytes)
        }
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]))
    }

    fn batch(schema: &Arc<Schema>, rows: i32) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int32Array::from_iter_values(0..rows)),
                Arc::new(Int32Array::from_iter_values(0..rows)),
            ],
        )
        .unwrap()
    }

    fn compare(schema: &Arc<Schema>, op: Operator, value: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(col("a", schema).unwrap(), op, lit(value)))
    }

    fn kept(filter: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> ColumnarValue {
        filter.evaluate(batch).unwrap()
    }

    fn sizes(columns: &[usize]) -> f64 {
        columns
            .iter()
            .map(|&column| if column == 0 { 1.0 } else { 8.0 })
            .sum()
    }

    /// Sets what checking every filter has cost so far to `nanos` per row
    /// checked, so that a test decides on a known cost: measured, the cost of
    /// a sample includes any time the test's thread was descheduled.
    fn set_cost_per_row(filters: &AdaptiveRowFilters, nanos: u64) {
        for counts in filters.counts.lock().values() {
            let checked = counts.checked.load(Ordering::Relaxed);
            counts.nanos.store(checked * nanos, Ordering::Relaxed);
        }
    }

    fn true_count(value: ColumnarValue, rows: usize) -> usize {
        let array = value.into_array(rows).unwrap();
        array
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .true_count()
    }

    #[cfg(feature = "experimental-verified-parquet-probe")]
    #[test]
    fn verify_completed_positive_membership_only_when_payload_pays() {
        use datafusion_physical_expr::expressions::NotExpr;
        use datafusion_physical_plan::joins::{
            BuildLookup, HASH_JOIN_SEED, JoinBloomFilter,
        };
        let schema = schema();
        let key = col("a", &schema).unwrap();
        let bloom: Arc<dyn PhysicalExpr> = Arc::new(
            BloomLookupExpr::new(
                vec![Arc::clone(&key)],
                HASH_JOIN_SEED,
                BuildLookup::new(Arc::new(JoinBloomFilter::with_keys(1))),
                None,
            )
            .with_verification(compare(&schema, Operator::Lt, 0)),
        );
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![key.clone()],
            bloom.clone(),
        ));
        let expr: Arc<dyn PhysicalExpr> = dynamic.clone();
        // A single predicate can still hash a composite key. Even two copies of
        // the same projected column constitute two physical key expressions.
        let repeated_key = col("a", &schema).unwrap();
        let composite: Arc<dyn PhysicalExpr> = Arc::new(
            BloomLookupExpr::new(
                vec![Arc::clone(&repeated_key), Arc::clone(&repeated_key)],
                HASH_JOIN_SEED,
                BuildLookup::new(Arc::new(JoinBloomFilter::with_keys(1))),
                None,
            )
            .with_verification(compare(&schema, Operator::Lt, 0)),
        );
        let completed = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![repeated_key],
            composite,
        ));
        completed.mark_complete();
        let completed: Arc<dyn PhysicalExpr> = completed;
        assert!(verified_membership(&completed, None).is_none());
        // An incomplete producer may change its bounds.
        assert!(verified_membership(&expr, None).is_none());
        dynamic.mark_complete();
        assert!(verified_membership(&expr, None).is_some());
        let negated = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![key],
            Arc::new(NotExpr::new(bloom)),
        ));
        negated.mark_complete();
        let negated: Arc<dyn PhysicalExpr> = negated;
        assert!(verified_membership(&negated, None).is_none());

        // Two independent probes cannot both claim the same payload savings.
        let other: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("b", &schema).unwrap()],
            compare(&schema, Operator::Gt, 0),
        ));
        let competing = conjunction(vec![expr.clone(), other]);
        assert!(
            AdaptiveRowFilters::default()
                .place_conjuncts(&competing, &[0, 1], sizes)
                .dynamic_row_filters
                .is_empty()
        );

        // No payload to spare. Ordinary adaptive placement stays active.
        let filters = AdaptiveRowFilters::default();
        assert!(
            filters
                .place_conjuncts(&expr, &[0], sizes)
                .dynamic_row_filters
                .is_empty()
        );
        let mut wide = filters.place_conjuncts(&expr, &[0, 1], sizes);
        let check = wide.dynamic_row_filters.pop().unwrap().1;
        let batch = batch(&schema, SAMPLE_ROWS as i32);
        assert_eq!(true_count(kept(&check, &batch), batch.num_rows()), 0);
        set_cost_per_row(&filters, 1);
        assert_eq!(
            filters
                .place_conjuncts(&expr, &[0, 1], sizes)
                .dynamic_row_filters
                .len(),
            1
        );
        // Dense, scattered matches provide no whole-batch rejection signal, to
        // the exact check or to the Bloom test.
        for counts in filters.counts.lock().values() {
            counts.empty_batch_rows.store(0, Ordering::Relaxed);
            counts.runs.store(SAMPLE_ROWS, Ordering::Relaxed);
        }
        assert!(
            filters
                .place_conjuncts(&expr, &[0, 1], sizes)
                .dynamic_row_filters
                .is_empty()
        );
    }

    /// A completed dynamic filter whose Bloom test carries an exact check on
    /// column `a`, and the scan's filters over the projected columns `a` and `b`.
    #[cfg(feature = "experimental-verified-parquet-probe")]
    fn verified_probe_fixture() -> (Arc<Schema>, Arc<dyn PhysicalExpr>) {
        use datafusion_physical_plan::joins::{
            BuildLookup, HASH_JOIN_SEED, JoinBloomFilter,
        };
        let schema = schema();
        let key = col("a", &schema).unwrap();
        let bloom: Arc<dyn PhysicalExpr> = Arc::new(
            BloomLookupExpr::new(
                vec![Arc::clone(&key)],
                HASH_JOIN_SEED,
                BuildLookup::new(Arc::new(JoinBloomFilter::with_keys(1))),
                None,
            )
            .with_verification(compare(&schema, Operator::Lt, 0)),
        );
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(vec![key], bloom));
        dynamic.mark_complete();
        (schema, dynamic)
    }

    #[cfg(feature = "experimental-verified-parquet-probe")]
    #[test]
    fn the_bloom_test_under_an_exact_check_counts_what_it_does_alone() {
        let (schema, expr) = verified_probe_fixture();
        let filters = AdaptiveRowFilters::default();
        let placed = filters.place_conjuncts(&expr, &[0, 1], sizes);
        assert_eq!(placed.dynamic_row_filters.len(), 1);
        let (_, check) = &placed.dynamic_row_filters[0];
        check.evaluate(&batch(&schema, 1000)).unwrap();
        let counts = filters
            .counts
            .lock()
            .iter()
            .find(|(key, _)| matches!(key, Key::Verified(_)))
            .map(|(_, counts)| Arc::clone(counts))
            .unwrap();
        assert_eq!(counts.baseline.checked.load(Ordering::Relaxed), 1000);
        assert_eq!(counts.checked.load(Ordering::Relaxed), 1000);
        // The exact check rejects no more than the Bloom test it strengthens.
        assert!(
            counts.kept.load(Ordering::Relaxed)
                <= counts.baseline.kept.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn an_exact_check_is_credited_only_with_what_it_adds_to_the_bloom_test() {
        let counts = Counts::new(true);
        let rows = SAMPLE_ROWS;
        // The Bloom test alone keeps 50.5% at 3 ns a row; with the exact check,
        // 50% at 10 ns a row. Spared decoding 80 ns a row, the key again 8 ns.
        counts.checked.store(rows, Ordering::Relaxed);
        counts.kept.store(rows / 2, Ordering::Relaxed);
        counts.runs.store(rows / 4, Ordering::Relaxed);
        counts.nanos.store(10 * rows, Ordering::Relaxed);
        counts.baseline.checked.store(rows, Ordering::Relaxed);
        counts
            .baseline
            .kept
            .store(rows / 2 + rows / 200, Ordering::Relaxed);
        counts.baseline.nanos.store(3 * rows, Ordering::Relaxed);
        counts.baseline.set_decoding(40.0, 4.0);
        // Rejecting half the rows at 10 ns a row pays, measured whole; what the
        // check adds, 0.5% of the rows, does not pay for 7 ns and a key decode.
        assert!(!counts.pays());
        // Unless it rejects whole batches, sparing their other columns.
        counts
            .empty_batch_rows
            .store(rows * 3 / 10, Ordering::Relaxed);
        assert!(counts.pays());
        // Without a baseline, the check is measured whole.
        let whole = Counts::new(true);
        whole.checked.store(rows, Ordering::Relaxed);
        whole.kept.store(rows / 2, Ordering::Relaxed);
        whole.nanos.store(10 * rows, Ordering::Relaxed);
        assert!(whole.pays());
    }

    #[cfg(feature = "experimental-verified-parquet-probe")]
    #[test]
    fn verified_probe_follows_the_session_option() {
        let (_, expr) = verified_probe_fixture();
        let filters = AdaptiveRowFilters::default();
        filters.set_verified_join_probe(false);
        let placed = filters.place_conjuncts(&expr, &[0, 1], sizes);
        // Off, the completed filter is placed as an ordinary dynamic filter:
        // before it is measured, without static filters, after decoding.
        assert!(placed.dynamic_row_filters.is_empty());
        assert!(placed.verified_stops.is_empty());
        assert!(
            !filters
                .counts
                .lock()
                .keys()
                .any(|key| matches!(key, Key::Verified(_)))
        );
        filters.set_verified_join_probe(true);
        let placed = filters.place_conjuncts(&expr, &[0, 1], sizes);
        assert_eq!(placed.dynamic_row_filters.len(), 1);
        assert_eq!(placed.verified_stops.len(), 1);
    }

    #[cfg(feature = "experimental-verified-parquet-probe")]
    #[test]
    fn verified_probe_sampled_again_after_being_turned_down() {
        let (_, expr) = verified_probe_fixture();
        let filters = AdaptiveRowFilters::default();
        let verified = || {
            filters
                .counts
                .lock()
                .iter()
                .find(|(key, _)| matches!(key, Key::Verified(_)))
                .map(|(_, counts)| Arc::clone(counts))
                .unwrap()
        };
        assert_eq!(
            filters
                .place_conjuncts(&expr, &[0, 1], sizes)
                .dynamic_row_filters
                .len(),
            1
        );
        // A full sample in which no batch was wholly rejected: turned down.
        let counts = verified();
        counts.checked.store(SAMPLE_ROWS, Ordering::Relaxed);
        counts.kept.store(SAMPLE_ROWS / 2, Ordering::Relaxed);
        counts.runs.store(SAMPLE_ROWS, Ordering::Relaxed);
        assert!(
            filters
                .place_conjuncts(&expr, &[0, 1], sizes)
                .dynamic_row_filters
                .is_empty()
        );
        let resample_after = counts.resample_after.load(Ordering::Relaxed);
        assert_ne!(resample_after, u64::MAX);
        // Turned down until the files it set have opened, then sampled afresh.
        while filters.files.load(Ordering::Relaxed) < resample_after {
            assert!(
                filters
                    .place_conjuncts(&expr, &[0, 1], sizes)
                    .dynamic_row_filters
                    .is_empty()
            );
        }
        let placed = filters.place_conjuncts(&expr, &[0, 1], sizes);
        assert_eq!(placed.dynamic_row_filters.len(), 1);
        assert!(verified().sampling());
    }

    #[cfg(feature = "experimental-verified-parquet-probe")]
    #[test]
    fn verified_probe_defers_its_bloom_test_until_stopped() {
        let (schema, expr) = verified_probe_fixture();
        let filters = AdaptiveRowFilters::default();
        let placed = filters.place_conjuncts(&expr, &[0, 1], sizes);
        let [stopped] = placed.verified_stops.as_slice() else {
            panic!("one exact check placed while decoding");
        };
        // The Bloom test checks decoded batches only once the exact check stops,
        // as when a file builds no row filter to evaluate it in.
        let deferred = placed.after_decoding.last().unwrap();
        let rows = batch(&schema, 16);
        assert_eq!(true_count(kept(deferred, &rows), rows.num_rows()), 16);
        stopped.store(true, Ordering::Release);
        assert!(true_count(kept(deferred, &rows), rows.num_rows()) < 16);
    }

    #[test]
    fn recording_follows_static_prefix_without_reordering_dynamic_filters() {
        use crate::ParquetFileMetrics;
        use crate::row_filter::{
            prebuild_row_filter_candidates, predicates_from_prebuilt,
        };
        use arrow::compute::filter_record_batch;
        use bytes::Bytes;
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use parquet::arrow::ArrowWriter;
        use parquet::arrow::ProjectionMask;
        use parquet::arrow::arrow_reader::{
            ArrowPredicate, ArrowPredicateFn, ParquetRecordBatchReaderBuilder, RowFilter,
        };

        let schema = schema();
        let mut bytes = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), None).unwrap();
        writer.write(&batch(&schema, 16)).unwrap();
        writer.close().unwrap();
        let bytes = Bytes::from(bytes);
        for (
            dynamic_cost,
            dynamic_runs,
            handoff,
            expected_recording,
            expected_recorded,
        ) in [
            (0, 2, false, Recording::None, vec![]),
            (10, 2, false, Recording::WhileDecoding, (0..8).collect()),
            (10, 2, true, Recording::WhileDecoding, (0..16).collect()),
            (
                10,
                SAMPLE_ROWS,
                false,
                Recording::AfterDecoding,
                (4..8).collect(),
            ),
        ] {
            let first = compare(&schema, Operator::Lt, 8);
            let last = compare(&schema, Operator::GtEq, 4);
            let dynamic: Arc<dyn PhysicalExpr> =
                Arc::new(DynamicFilterPhysicalExpr::new(
                    vec![col("a", &schema).unwrap()],
                    compare(&schema, Operator::Lt, 6),
                ));
            let filters = AdaptiveRowFilters::default();
            for (filter, cost, runs, is_dynamic) in [
                (&first, 1, 2, false),
                (&last, 20, 2, false),
                (&dynamic, dynamic_cost, dynamic_runs, true),
            ] {
                let counts = Arc::new(Counts::new(is_dynamic));
                counts.checked.store(SAMPLE_ROWS, Ordering::Relaxed);
                counts.kept.store(SAMPLE_ROWS / 4, Ordering::Relaxed);
                counts.runs.store(runs, Ordering::Relaxed);
                counts.nanos.store(SAMPLE_ROWS * cost, Ordering::Relaxed);
                counts
                    .generation
                    .store(snapshot_generation(filter), Ordering::Relaxed);
                let key = if is_dynamic {
                    Key::Dynamic(filter.expression_id().unwrap())
                } else {
                    Key::Static(hash(filter))
                };
                filters.counts.lock().insert(key, counts);
            }
            let builder =
                ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).unwrap();
            let recorded = Arc::new(Mutex::new(Vec::<i32>::new()));
            let observed = Arc::clone(&recorded);
            let recording = ArrowPredicateFn::new(
                ProjectionMask::roots(builder.parquet_schema(), [0]),
                move |batch: RecordBatch| {
                    observed.lock().extend_from_slice(
                        batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .values(),
                    );
                    Ok(BooleanArray::from(vec![true; batch.num_rows()]))
                },
            );
            let metrics = ParquetFileMetrics::new(
                0,
                "recording.parquet",
                &ExecutionPlanMetricsSet::new(),
            );
            let first_key = Key::Static(hash(&first));
            let FileFilters {
                row_filter,
                after_decoding,
                dynamic_after_decoding,
                records,
            } = filters
                .file_filters(
                    &[first, dynamic, last],
                    &schema,
                    builder.metadata(),
                    &[0, 1],
                    Some(Box::new(recording) as Box<dyn ArrowPredicate>),
                    |predicate, around| {
                        let predicates = |expr: &Arc<dyn PhysicalExpr>| {
                            prebuild_row_filter_candidates(
                                expr,
                                &schema,
                                builder.metadata(),
                            )
                            .unwrap()
                            .map(|prebuilt| {
                                predicates_from_prebuilt(&prebuilt, false, &metrics)
                            })
                            .unwrap_or_default()
                        };
                        let mut filters = predicates(predicate);
                        if filters.is_empty() {
                            return None;
                        }
                        if let Some((recording, after)) = around {
                            filters.push(recording);
                            filters.extend(after.map(predicates).unwrap_or_default());
                        }
                        Some(RowFilter::new(filters))
                    },
                )
                .unwrap();
            assert_eq!(records, expected_recording);
            if handoff {
                filters.counts.lock()[&first_key]
                    .kept
                    .store(SAMPLE_ROWS, Ordering::Relaxed);
            }
            let mut output = Vec::new();
            for batch in builder
                .with_row_filter(row_filter.unwrap())
                .build()
                .unwrap()
            {
                let mut batch = batch.unwrap();
                let dynamic_after_decoding = (!dynamic_after_decoding.is_empty())
                    .then(|| conjunction(dynamic_after_decoding.clone()));
                for (index, filter) in
                    [after_decoding.as_ref(), dynamic_after_decoding.as_ref()]
                        .into_iter()
                        .enumerate()
                {
                    if index == 1 && records == Recording::AfterDecoding {
                        recorded.lock().extend_from_slice(
                            batch
                                .column(0)
                                .as_any()
                                .downcast_ref::<Int32Array>()
                                .unwrap()
                                .values(),
                        );
                    }
                    if let Some(filter) = filter {
                        let selected = filter
                            .evaluate(&batch)
                            .unwrap()
                            .into_array(batch.num_rows())
                            .unwrap();
                        batch = filter_record_batch(
                            &batch,
                            selected.as_any().downcast_ref::<BooleanArray>().unwrap(),
                        )
                        .unwrap();
                    }
                }
                output.extend_from_slice(
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .values(),
                );
            }
            assert_eq!(output, vec![4, 5]);
            assert_eq!(*recorded.lock(), expected_recorded);
        }
    }

    #[test]
    fn unselective_dynamic_filter_left_out() {
        let schema = schema();
        let a = col("a", &schema).unwrap();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&a)],
            lit(true),
        ));
        let filters = AdaptiveRowFilters::default();
        // Still `true`: nothing to check while decoding.
        assert!(
            filters
                .place_conjuncts(&filter, &[0], sizes)
                .dynamic_row_filters
                .is_empty()
        );
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic.update(compare(&schema, Operator::GtEq, 0)).unwrap();
        let rows = SAMPLE_ROWS as i32 + 1;
        let batch = batch(&schema, rows);
        // Not yet sampled, it checks the decoded batches.
        let mut file = filters.place_conjuncts(&filter, &[0], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        let counted = file.after_decoding.remove(0);
        assert_eq!(
            true_count(kept(&counted, &batch), batch.num_rows()),
            rows as usize
        );
        // It kept every row of a full sample: it stops checking, and is left out
        // from now on.
        assert!(matches!(
            kept(&counted, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        dynamic.mark_complete();
        let file = filters.place_conjuncts(&filter, &[0], sizes);
        assert!(file.dynamic_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn changed_dynamic_filter_measured_again() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic.update(compare(&schema, Operator::GtEq, 0)).unwrap();
        let filters = AdaptiveRowFilters::default();
        let batch = batch(&schema, SAMPLE_ROWS as i32);
        // It keeps every row of a full sample, and is left out.
        let counted = filters
            .place_conjuncts(&filter, &[0], sizes)
            .after_decoding
            .remove(0);
        kept(&counted, &batch);
        let file = filters.place_conjuncts(&filter, &[0], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        let dormant = &file.after_decoding[0];
        assert!(matches!(
            kept(dormant, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        // Its producer narrows it: the next file measures what it has become.
        dynamic.update(compare(&schema, Operator::Lt, 10)).unwrap();
        // Both files opened before the update use it on their next batch.
        assert_eq!(true_count(kept(dormant, &batch), batch.num_rows()), 10);
        assert_eq!(true_count(kept(&counted, &batch), batch.num_rows()), 10);
        let counted = filters
            .place_conjuncts(&filter, &[0], sizes)
            .after_decoding
            .remove(0);
        assert_eq!(true_count(kept(&counted, &batch), batch.num_rows()), 10);
    }

    #[test]
    fn scattered_dynamic_filter_after_decoding() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        filter
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .update(compare(&schema, Operator::Lt, SAMPLE_ROWS as i32 / 4))
            .unwrap();
        let filters = AdaptiveRowFilters::default();
        // A permutation of the values: the filter keeps a quarter of the rows,
        // scattered.
        let rows = SAMPLE_ROWS as i32;
        let scattered =
            Int32Array::from_iter_values((0..rows).map(|i| (i * 7919) % rows));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(scattered.clone()), Arc::new(scattered)],
        )
        .unwrap();
        // The other column is not large enough for it to check while decoding
        // before it is measured.
        let even = |columns: &[usize]| columns.len() as f64;
        let mut file = filters.place_conjuncts(&filter, &[0, 1], even);
        let after = file.after_decoding.remove(0);
        // Sampled, it checks every decoded row.
        assert!(checks_every_row(&after));
        assert_eq!(
            true_count(kept(&after, &batch), batch.num_rows()),
            batch.num_rows() / 4
        );
        set_cost_per_row(&filters, 2);
        // It pays, in runs too short for the decoder to skip rows: it goes on
        // checking decoded batches, the rows the conjuncts before it keep.
        let file = filters.place_conjuncts(&filter, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        assert_eq!(file.after_decoding.len(), 1);
        assert!(!checks_every_row(&file.after_decoding[0]));
    }

    #[test]
    fn dynamic_filter_behind_static_while_decoding_before_measured() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        filter
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .update(compare(&schema, Operator::Lt, 10))
            .unwrap();
        // Alone, it is measured on the decoded batches, which hold every row:
        // a filter that keeps them all must not have the file decoded in two
        // passes.
        let filters = AdaptiveRowFilters::default();
        let file = filters.place_conjuncts(&filter, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        assert_eq!(file.after_decoding.len(), 1);
        // A static filter evaluated while decoding would keep rows from it: it
        // is evaluated there too, on a column the scan outputs, much smaller
        // than the other.
        let predicate =
            conjunction([compare(&schema, Operator::Gt, 5), Arc::clone(&filter)]);
        let filters = AdaptiveRowFilters::default();
        let file = filters.place_conjuncts(&predicate, &[0, 1], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(file.dynamic_row_filters.len(), 1);
        assert!(file.after_decoding.is_empty());
    }

    #[test]
    fn dynamic_filters_while_decoding_keep_runs_together() {
        let schema = schema();
        let dynamic = |bound: i32| -> Arc<dyn PhysicalExpr> {
            let filter = Arc::new(DynamicFilterPhysicalExpr::new(
                vec![col("a", &schema).unwrap()],
                lit(true),
            ));
            filter
                .update(compare(&schema, Operator::Lt, bound))
                .unwrap();
            filter
        };
        // Measured alone, each keeps a tenth of the rows in runs of 200, 40
        // and 33 rows on average, at a cost a row checked.
        let place = |nanos: [u64; 3]| {
            let filters = AdaptiveRowFilters::default();
            let measured = [(dynamic(100), 200), (dynamic(200), 40), (dynamic(300), 33)];
            for ((filter, mean_run), nanos) in measured.iter().zip(nanos) {
                let counts = Arc::new(Counts::new(true));
                let checked = 4 * SAMPLE_ROWS;
                counts.checked.store(checked, Ordering::Relaxed);
                counts.kept.store(checked / 10, Ordering::Relaxed);
                counts.runs.store(checked / mean_run, Ordering::Relaxed);
                counts.nanos.store(checked * nanos, Ordering::Relaxed);
                filters
                    .counts
                    .lock()
                    .insert(Key::Dynamic(filter.expression_id().unwrap()), counts);
            }
            let predicate =
                conjunction(measured.iter().map(|(filter, _)| Arc::clone(filter)));
            let file = filters.place_conjuncts(&predicate, &[0, 1], sizes);
            let after: Vec<String> =
                file.after_decoding.iter().map(|f| f.to_string()).collect();
            (file.dynamic_row_filters.len(), after)
        };
        // The cheapest first: together, the first two leave runs of 33 rows,
        // all three of 18.
        let (decoding, after) = place([1, 2, 3]);
        assert_eq!(decoding, 2);
        assert!(after.len() == 1 && after[0].contains("300"));
        // The one of the shortest runs first: no other may follow it.
        let (decoding, after) = place([3, 2, 1]);
        assert_eq!(decoding, 1);
        assert!(after.len() == 2 && after.iter().all(|f| !f.contains("300")));
    }

    #[test]
    fn dynamic_filter_after_decoding_measured_on_every_decoded_row() {
        use crate::decoder_projection::{BatchFilters, DecoderProjection};
        use datafusion_physical_expr::projection::ProjectionExprs;
        use parquet::arrow::ArrowSchemaConverter;

        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        filter
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .update(compare(&schema, Operator::Lt, rows / 2))
            .unwrap();
        let filters = AdaptiveRowFilters::default();
        let mut file = filters.place_conjuncts(&filter, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        let dynamic = file.after_decoding.remove(0);
        // A static filter on the decoded batches keeps every eighth row,
        // scattered: few enough for a conjunction to compact the rows before
        // the dynamic filter sees them.
        let every_eighth: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                col("a", &schema).unwrap(),
                Operator::Modulo,
                lit(8),
            )),
            Operator::Eq,
            lit(0),
        ));
        let projection = DecoderProjection::try_new(
            &ProjectionExprs::from_indices(&[0, 1], &schema),
            &schema,
            &ArrowSchemaConverter::new().convert(&schema).unwrap(),
            &schema,
            None,
            BatchFilters {
                filter: Some(&every_eighth),
                dynamic_filters: std::slice::from_ref(&dynamic),
                recorder: None,
                observed: None,
            },
            None,
        )
        .unwrap();
        let output = projection.map(&batch(&schema, rows)).unwrap();
        assert_eq!(output.num_rows(), rows as usize / 16);
        // It checked every decoded row: a full sample, in which it keeps one
        // long run.
        let checked = || {
            filters.counts.lock()[&Key::Dynamic(filter.expression_id().unwrap())]
                .checked
                .load(Ordering::Relaxed)
        };
        assert_eq!(checked(), SAMPLE_ROWS);
        // Measured, and paying, it checks only the rows the static filter
        // keeps, as a conjunction would.
        set_cost_per_row(&filters, 1);
        let output = projection.map(&batch(&schema, rows)).unwrap();
        assert_eq!(output.num_rows(), rows as usize / 16);
        assert_eq!(checked(), SAMPLE_ROWS + SAMPLE_ROWS / 8);
        // The next file has the decoder skip the rows it rejects.
        set_cost_per_row(&filters, 1);
        let file = filters.place_conjuncts(&filter, &[0, 1], sizes);
        assert_eq!(file.dynamic_row_filters.len(), 1);
        assert!(file.after_decoding.is_empty());
    }

    #[test]
    fn pending_dynamic_filter_after_decoding() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let filters = AdaptiveRowFilters::default();
        let mut file = filters.place_conjuncts(&filter, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty());
        let after = file.after_decoding.remove(0);
        let rows = SAMPLE_ROWS as i32 + 1;
        let batch = batch(&schema, rows);
        // Unpublished, it keeps every row without counting them against it.
        for _ in 0..2 {
            assert!(matches!(
                kept(&after, &batch),
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
            ));
        }
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic.update(compare(&schema, Operator::Lt, 10)).unwrap();
        assert_eq!(true_count(kept(&after, &batch), batch.num_rows()), 10);
        // It paid: the next file checks it while decoding.
        assert_eq!(
            filters
                .place_conjuncts(&filter, &[0, 1], sizes)
                .dynamic_row_filters
                .len(),
            1
        );
        // One that settled as `true` is not evaluated.
        let settled: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        settled
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap()
            .mark_complete();
        let file = filters.place_conjuncts(&settled, &[0, 1], sizes);
        assert!(file.dynamic_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn static_filters_always_evaluated() {
        let schema = schema();
        let fixed = compare(&schema, Operator::Gt, 5);
        let pending: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let predicate = conjunction([Arc::clone(&fixed), pending]);
        let filters = AdaptiveRowFilters::default();
        // The scan outputs only the column the filter reads: nothing to skip.
        let file = filters.place_conjuncts(&predicate, &[0], sizes);
        assert!(
            file.static_row_filters.is_empty() && file.dynamic_row_filters.is_empty()
        );
        assert_eq!(file.after_decoding.len(), 2);
        assert_eq!(file.after_decoding[0].to_string(), fixed.to_string());
        let file = filters.place_conjuncts(&predicate, &[0, 1], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(file.after_decoding.len(), 1);
    }

    #[test]
    fn filter_that_may_fail_waits_for_its_guard() {
        let rows = SAMPLE_ROWS as i32;
        let fields = ["a", "b", "c"].map(|name| Field::new(name, DataType::Int32, false));
        let schema = Arc::new(Schema::new(fields.to_vec()));
        let numbers = || Arc::new(Int32Array::from_iter_values(0..rows)) as _;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![numbers(), numbers(), numbers()],
        )
        .unwrap();
        let column = |name: &str| col(name, &schema).unwrap();
        let binary = |left, op, right| -> Arc<dyn PhysicalExpr> {
            Arc::new(BinaryExpr::new(left, op, right))
        };
        let guard = binary(column("b"), Operator::GtEq, lit(rows / 32 * 31));
        let quotient = binary(column("a"), Operator::Divide, column("b"));
        let quotient = binary(quotient, Operator::Eq, lit(1));
        let predicate = conjunction([Arc::clone(&guard), Arc::clone(&quotient)]);

        // The scan does not output what it divides, so nothing could check the rows
        // later for which it fails while decoding, whatever its guard is known to keep.
        let filters = AdaptiveRowFilters::default();
        let first = filters.place_in_file(&predicate, &schema, &[2], sizes);
        kept(&first.after_decoding[0], &batch);
        let file = filters.place_in_file(&predicate, &schema, &[2], sizes);
        let [only] = file.static_row_filters.as_slice() else {
            panic!("{file:?}");
        };
        assert!(Arc::ptr_eq(&only.conjunct, &guard));
        assert!(file.trailing_row_filters.is_empty());
        assert_eq!(file.after_decoding.len(), 1);
        assert!(Arc::ptr_eq(&file.after_decoding[0], &quotient));

        // Where the scan outputs its columns, its twin takes over.
        let wide = |columns: &[usize]| {
            let bytes = |&column: &usize| if column == 2 { 100.0 } else { 1.0 };
            columns.iter().map(bytes).sum()
        };
        let filters = AdaptiveRowFilters::default();
        let file = filters.place_in_file(&predicate, &schema, &[0, 1, 2], wide);
        let [_, second] = file.static_row_filters.as_slice() else {
            panic!("{file:?}");
        };
        let twin = second.after_decoding.as_ref().unwrap();
        let rows = rows as usize;
        assert_eq!(true_count(kept(twin, &batch), rows), rows);
        assert_eq!(true_count(kept(&second.while_decoding, &batch), rows), rows);
        assert!(twin.evaluate(&batch).is_err());
        let checked = binary(guard, Operator::And, Arc::clone(twin));
        assert_eq!(true_count(kept(&checked, &batch), rows), rows / 32);
    }

    #[test]
    fn projected_view_cache_weighs_payload_and_measured_runs() {
        use arrow::array::StringViewArray;
        let schema = Arc::new(Schema::new(vec![
            Field::new("label", DataType::Utf8View, false),
            Field::new("value", DataType::Int32, false),
        ]));
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("label", &schema).unwrap(),
            Operator::Eq,
            lit(ScalarValue::Utf8View(Some("keep".to_owned()))),
        ));
        let rows = SAMPLE_ROWS as usize;
        let batch = |period| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from_iter_values((0..rows).map(|i| {
                        if i % period < period / 8 {
                            "keep"
                        } else {
                            "drop"
                        }
                    }))),
                    Arc::new(Int32Array::from_value(1, rows)),
                ],
            )
            .unwrap()
        };
        let filters = AdaptiveRowFilters::default();
        let place = |payload| {
            filters.place_in_file(&predicate, &schema, &[0, 1], |columns| {
                columns
                    .iter()
                    .map(|&i| if i == 0 { 0.125 } else { payload })
                    .sum()
            })
        };
        // A wide payload pays even before the filter has been measured.
        assert_eq!(place(16.0).static_row_filters.len(), 1);
        let mut first = place(4.0);
        assert!(first.static_row_filters.is_empty());
        let measured = first.after_decoding.remove(0);
        // Moderate runs clear the reader's 32-row threshold, but skipping
        // four bytes per row still does not pay for the cached views.
        assert_eq!(true_count(kept(&measured, &batch(128)), rows), rows / 8);
        assert_eq!(place(16.0).static_row_filters.len(), 1);
        let mut next = place(4.0);
        assert!(next.static_row_filters.is_empty());
        // Keep measuring after decoding. The same narrow payload can pay
        // once the filter starts rejecting much longer runs.
        let measured = next.after_decoding.remove(0);
        for _ in 0..3 {
            assert_eq!(true_count(kept(&measured, &batch(rows)), rows), rows / 8);
        }
        assert_eq!(place(4.0).static_row_filters.len(), 1);
    }

    #[test]
    fn compressed_payload_width_and_predicate_work_limit_deferral() {
        use datafusion_physical_expr::expressions::LikeExpr;

        let schema = Schema::new(vec![
            Field::new("tag", DataType::Utf8View, false),
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, false),
            Field::new("z", DataType::Utf8View, false),
        ]);
        let filters = AdaptiveRowFilters::default();
        let tag = col("tag", &schema).unwrap();
        let value = lit(ScalarValue::Utf8View(Some("local".into())));
        let eq: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(value, Operator::Eq, Arc::clone(&tag)));
        let like: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
            false,
            false,
            tag,
            lit(ScalarValue::Utf8View(Some("l%".into()))),
        ));
        let early = |expr: &Arc<dyn PhysicalExpr>, projected: &[usize]| {
            filters
                .place_in_file(expr, &schema, projected, |cols| {
                    cols.iter().map(|&i| if i == 0 { 0.1 } else { 1.0 }).sum()
                })
                .static_row_filters
                .len()
        };
        // The encoded values each take only one byte. Two decoded i64s
        // already cost as much as a view. A variable payload can be wider.
        assert_eq!(early(&eq, &[0, 1]), 0);
        assert_eq!(early(&eq, &[0, 1, 2]), 1);
        assert_eq!(early(&eq, &[0, 3]), 1);
        assert_eq!(early(&like, &[0, 1]), 1);

        let counts = Arc::new(Counts::new(false));
        counts.checked.store(SAMPLE_ROWS, Ordering::Relaxed);
        counts.kept.store(SAMPLE_ROWS / 8, Ordering::Relaxed);
        counts.runs.store(SAMPLE_ROWS / 64, Ordering::Relaxed);
        for expr in [&eq, &like] {
            filters
                .counts
                .lock()
                .insert(Key::Static(hash(expr)), Arc::clone(&counts));
        }
        assert_eq!(early(&eq, &[0, 1]), 0);
        assert_eq!(early(&eq, &[0, 1, 2]), 1);
        assert_eq!(early(&like, &[0, 1]), 1);
    }

    #[test]
    fn only_the_projected_view_pays_for_its_cache() {
        let schema = Schema::new(vec![
            Field::new("tag", DataType::BinaryView, true),
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Int64, true),
        ]);
        let tag: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("tag", &schema).unwrap(),
            Operator::Eq,
            lit(ScalarValue::BinaryView(Some(vec![1]))),
        ));
        let id: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("id", &schema).unwrap(),
            Operator::Gt,
            lit(0i32),
        ));
        let predicate = conjunction([Arc::clone(&tag), Arc::clone(&id)]);
        let filters = AdaptiveRowFilters::default();
        let sizes =
            |cols: &[usize]| cols.iter().map(|&col| [0.125, 0.25, 4.0][col]).sum();
        let file = filters.place_in_file(&predicate, &schema, &[0, 1, 2], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(file.after_decoding.len(), 1);
        assert!(Arc::ptr_eq(&file.static_row_filters[0].conjunct, &id));

        // When only the payload is returned, a selective filter reads its
        // key once. The width of a view should not prevent skipping rows.
        let counts = Arc::new(Counts::new(false));
        counts.checked.store(SAMPLE_ROWS, Ordering::Relaxed);
        counts.kept.store(SAMPLE_ROWS / 8, Ordering::Relaxed);
        counts.runs.store(SAMPLE_ROWS / 64, Ordering::Relaxed);
        filters
            .counts
            .lock()
            .insert(Key::Static(hash(&tag)), counts);
        let file = filters.place_in_file(&tag, &schema, &[2], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
    }

    #[test]
    fn unpromising_static_filter_measured_after_decoding() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        // Keeps the first eighth of the rows: one long run.
        let fixed = compare(&schema, Operator::Lt, rows / 8);
        let filters = AdaptiveRowFilters::default();
        // The column it would save decoding is no larger than its own.
        let even = |columns: &[usize]| columns.len() as f64;
        let mut first = filters.place_conjuncts(&fixed, &[0, 1], even);
        assert!(first.static_row_filters.is_empty());
        // However many files open before it is measured.
        for _ in 0..16 {
            let file = filters.place_conjuncts(&fixed, &[0, 1], even);
            assert!(file.static_row_filters.is_empty());
            assert_eq!(file.after_decoding.len(), 1);
        }
        let measured = first.after_decoding.remove(0);
        let batch = batch(&schema, rows);
        assert_eq!(
            true_count(kept(&measured, &batch), batch.num_rows()),
            rows as usize / 8
        );
        // It pays: the next file evaluates it while decoding.
        assert_eq!(
            filters
                .place_conjuncts(&fixed, &[0, 1], even)
                .static_row_filters
                .len(),
            1
        );
    }

    #[test]
    fn filter_on_unprojected_columns_measured_first() {
        let schema = schema();
        // Reads `b`; the scan outputs only `a`.
        let other: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema).unwrap(),
            Operator::Lt,
            lit(10),
        ));
        let filters = AdaptiveRowFilters::default();
        let wide = |columns: &[usize]| columns.len() as f64 * 100.0;
        let mut first = filters.place_conjuncts(&other, &[0], wide);
        assert!(first.static_row_filters.is_empty());
        let measured = first.after_decoding.remove(0);
        let batch = batch(&schema, SAMPLE_ROWS as i32);
        assert_eq!(true_count(kept(&measured, &batch), batch.num_rows()), 10);
        // It pays, and checks to the end of the files that evaluate it while
        // decoding: it has no twin to hand its rows to.
        let next = filters.place_conjuncts(&other, &[0], wide);
        assert_eq!(next.static_row_filters.len(), 1);
        assert!(next.static_row_filters[0].after_decoding.is_none());
    }

    #[test]
    fn filter_sparing_another_filters_column_measured() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        // Keeps the first eighth of the rows. The scan outputs no column, but the
        // rows it rejects spare decoding `b` for the other filter.
        let first = compare(&schema, Operator::Lt, rows / 8);
        let other: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema).unwrap(),
            Operator::GtEq,
            lit(0),
        ));
        let predicate = conjunction([Arc::clone(&first), Arc::clone(&other)]);
        let filters = AdaptiveRowFilters::default();
        let file = filters.place_conjuncts(&predicate, &[], sizes);
        assert!(file.static_row_filters.is_empty());
        let batch = batch(&schema, rows);
        for filter in &file.after_decoding {
            kept(filter, &batch);
        }
        // It pays; the other, which keeps every row, does not, and the eighth
        // the first keeps is too many rows for it to follow while decoding.
        let file = filters.place_conjuncts(&predicate, &[], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(
            file.static_row_filters[0].conjunct.to_string(),
            first.to_string()
        );
        assert!(file.trailing_row_filters.is_empty());
        assert_eq!(file.after_decoding.len(), 1);
        assert_eq!(file.after_decoding[0].to_string(), other.to_string());
    }

    #[test]
    fn unpaying_filter_follows_selective_one_while_decoding() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        let batch = batch(&schema, rows);
        // Keeps every fourth row, of a column that outweighs the selective
        // filter's: it is not measured alone.
        let scattered: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                col("b", &schema).unwrap(),
                Operator::Modulo,
                lit(4),
            )),
            Operator::Eq,
            lit(0),
        ));
        let placed = |kept_rows: i32| {
            let selective = compare(&schema, Operator::Lt, kept_rows);
            let predicate = conjunction([Arc::clone(&scattered), selective]);
            let filters = AdaptiveRowFilters::default();
            let first = filters.place_conjuncts(&predicate, &[0, 1], sizes);
            for filter in first
                .static_row_filters
                .iter()
                .map(|filter| &filter.while_decoding)
                .chain(&first.after_decoding)
            {
                kept(filter, &batch);
            }
            filters.place_conjuncts(&predicate, &[0, 1], sizes)
        };
        // Behind a filter that keeps a sixty-fourth of the rows, it checks the
        // rows kept while decoding.
        let file = placed(rows / 64);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(file.trailing_row_filters.len(), 1);
        assert_eq!(
            file.trailing_row_filters[0].1.to_string(),
            scattered.to_string()
        );
        assert!(file.after_decoding.is_empty());
        // Behind one that keeps an eighth, on the decoded batches.
        let file = placed(rows / 8);
        assert_eq!(file.static_row_filters.len(), 1);
        assert!(file.trailing_row_filters.is_empty());
        assert_eq!(file.after_decoding.len(), 1);
    }

    #[test]
    fn unprojected_filter_measured_for_a_smaller_filter_column() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        // Keeps 10 rows of `b`, the larger column; the scan outputs no column,
        // and the other filter, on `a`, keeps every row.
        let selective: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("b", &schema).unwrap(),
            Operator::Lt,
            lit(10),
        ));
        let all = compare(&schema, Operator::GtEq, 0);
        let predicate = conjunction([Arc::clone(&all), Arc::clone(&selective)]);
        let filters = AdaptiveRowFilters::default();
        let file = filters.place_conjuncts(&predicate, &[], sizes);
        assert!(file.static_row_filters.is_empty());
        let batch = batch(&schema, rows);
        for filter in &file.after_decoding {
            kept(filter, &batch);
        }
        // `b` is decoded once either way, so the filter on it is measured and
        // pays; the one on `a` follows it while decoding.
        let file = filters.place_conjuncts(&predicate, &[], sizes);
        assert_eq!(file.static_row_filters.len(), 1);
        assert_eq!(
            file.static_row_filters[0].conjunct.to_string(),
            selective.to_string()
        );
        assert_eq!(file.trailing_row_filters.len(), 1);
        assert_eq!(file.trailing_row_filters[0].1.to_string(), all.to_string());
        assert!(file.after_decoding.is_empty());
    }

    #[test]
    fn row_filters_ordered_by_cost_per_rejected_row() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        let batch = batch(&schema, rows);
        // A static filter on one column and a dynamic one on the other, each
        // rejecting most rows in one run.
        let placed = |fixed: &str, dynamic: &str| {
            let fixed: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                col(fixed, &schema).unwrap(),
                Operator::Lt,
                lit(rows / 8),
            ));
            let pending: Arc<dyn PhysicalExpr> =
                Arc::new(DynamicFilterPhysicalExpr::new(
                    vec![col(dynamic, &schema).unwrap()],
                    lit(true),
                ));
            pending
                .downcast_ref::<DynamicFilterPhysicalExpr>()
                .unwrap()
                .update(Arc::new(BinaryExpr::new(
                    col(dynamic, &schema).unwrap(),
                    Operator::Lt,
                    lit(10),
                )))
                .unwrap();
            let predicate = conjunction([Arc::clone(&fixed), pending]);
            let filters = AdaptiveRowFilters::default();
            let first = filters.place_conjuncts(&predicate, &[0, 1], sizes);
            // Wherever the first file evaluates them, each checks a full sample.
            for filter in first
                .static_row_filters
                .iter()
                .map(|filter| &filter.while_decoding)
                .chain(first.dynamic_row_filters.iter().map(|(_, filter)| filter))
                .chain(&first.after_decoding)
            {
                kept(filter, &batch);
            }
            set_cost_per_row(&filters, 2);
            let PlacedConjuncts {
                static_row_filters,
                dynamic_row_filters,
                ..
            } = filters.place_conjuncts(&predicate, &[0, 1], sizes);
            assert_eq!(
                (static_row_filters.len(), dynamic_row_filters.len()),
                (1, 1)
            );
            cheapest_first(&static_row_filters, dynamic_row_filters)
                .iter()
                .map(|filter| filter.to_string())
                .collect::<Vec<_>>()
        };
        // The filter on the small column goes first, whichever it is.
        assert_eq!(
            placed("b", "a"),
            ["DynamicFilter [ a@0 < 10 ]", "b@1 < 8192"]
        );
        assert_eq!(
            placed("a", "b"),
            ["a@0 < 8192", "DynamicFilter [ b@1 < 10 ]"]
        );
    }

    #[test]
    fn predicate_awaits_its_pending_dynamic_filters() {
        let schema = schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));
        let predicate =
            conjunction([compare(&schema, Operator::Gt, 5), Arc::clone(&filter)]);
        assert!(awaits_dynamic_filter(&predicate));
        let dynamic = filter.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        dynamic.update(compare(&schema, Operator::Lt, 10)).unwrap();
        assert!(!awaits_dynamic_filter(&predicate));
        // Back to `true`, it may come to check something until it settles.
        dynamic.update(lit(true)).unwrap();
        assert!(awaits_dynamic_filter(&predicate));
        dynamic.mark_complete();
        assert!(!awaits_dynamic_filter(&predicate));
        assert!(!awaits_dynamic_filter(&compare(&schema, Operator::Gt, 5)));
    }

    #[test]
    fn true_literal_is_not_a_filter() {
        let filters = AdaptiveRowFilters::default();
        let file = filters.place_conjuncts(&lit(true), &[0, 1], sizes);
        assert!(file.static_row_filters.is_empty() && file.after_decoding.is_empty());
    }

    #[test]
    fn static_filter_resampled() {
        let schema = schema();
        let rows = SAMPLE_ROWS as i32;
        let batch = batch(&schema, rows);
        let projected = [0, 1];

        // Keeps the first eighth of the rows: one long run.
        let long_runs = compare(&schema, Operator::Lt, rows / 8);
        let filters = AdaptiveRowFilters::default();
        let counted = filters
            .place_conjuncts(&long_runs, &projected, sizes)
            .static_row_filters
            .remove(0)
            .while_decoding;
        assert_eq!(
            true_count(kept(&counted, &batch), batch.num_rows()),
            rows as usize / 8
        );
        assert_eq!(
            filters
                .place_conjuncts(&long_runs, &projected, sizes)
                .static_row_filters
                .len(),
            1
        );

        // Keeps every fourth row: runs of one and three rows, decoded and masked.
        let modulo: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                col("a", &schema).unwrap(),
                Operator::Modulo,
                lit(4),
            )),
            Operator::Eq,
            lit(0),
        ));
        let filters = AdaptiveRowFilters::default();
        let StaticRowFilter {
            while_decoding,
            after_decoding,
            ..
        } = filters
            .place_conjuncts(&modulo, &projected, sizes)
            .static_row_filters
            .remove(0);
        let after_decoding = after_decoding.expect("the scan outputs its columns");
        // Until it stops checking while decoding, its twin keeps every row.
        assert!(matches!(
            kept(&after_decoding, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        kept(&while_decoding, &batch);
        // Then the file checks it after decoding.
        assert!(matches!(
            kept(&while_decoding, &batch),
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
        assert_eq!(
            true_count(kept(&after_decoding, &batch), batch.num_rows()),
            rows as usize / 4
        );
        // Later files evaluate it after decoding, until the scan has opened
        // enough files to sample it again, in one file while the sample lasts.
        let after = (0..RESAMPLE_FILES)
            .map(|_| filters.place_conjuncts(&modulo, &projected, sizes))
            .take_while(|file| {
                file.static_row_filters.is_empty() && file.after_decoding.len() == 1
            })
            .count() as u64;
        assert_eq!(after, RESAMPLE_FILES);
        // Then, measured again, it promises to save decoding: files evaluate
        // it while decoding until it has checked enough rows.
        for _ in 0..2 {
            assert_eq!(
                filters
                    .place_conjuncts(&modulo, &projected, sizes)
                    .static_row_filters
                    .len(),
                1
            );
        }
    }
}
