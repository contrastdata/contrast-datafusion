// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Stream implementation for Hash Join
//!
//! This module implements [`HashJoinStream`], the streaming engine for
//! [`super::HashJoinExec`]. See comments in [`HashJoinStream`] for more details.

use std::sync::Arc;
use std::task::Poll;

use super::multiplicity::Multiplicity;
use super::spill::{GroupJoin, SpillingProbe};
use crate::coalesce::{LimitedBatchCoalescer, PushBatchStatus};
use crate::joins::Map;
use crate::joins::PartitionMode;
use crate::joins::hash_join::exec::JoinLeftData;
use crate::joins::hash_join::final_rows::{FinalRowsWait, FinalStage};
use crate::joins::hash_join::key_bitmap::KeyBitmap;
use crate::joins::hash_join::not_in::NotInProbe;
use crate::joins::hash_join::shared_bounds::{
    PartitionBounds, PartitionBuildData, SharedBuildAccumulator,
};
use crate::joins::join_hash_map::ProbeOffset;
use crate::joins::join_hash_map::ProbeOffset::AtRow;
use crate::joins::probe_completion::{Completion, ProbeSideSummary};
use crate::joins::utils::{
    JoinKeyComparator, OnceFut, equal_rows_arr_with_normalized_left,
    is_left_existence_join, is_right_existence_join, matchable_join_keys,
};
use crate::joins::visited::AllMatched;
use crate::stream::EmptyRecordBatchStream;
use crate::{
    RecordBatchStream, SendableRecordBatchStream, handle_state,
    hash_utils::create_hashes,
    joins::utils::{
        BuildProbeJoinMetrics, ColumnIndex, JoinFilter, JoinHashMapType,
        StatefulStreamResult, adjust_indices_by_join_type, apply_join_filter_to_indices,
        build_batch_empty_build_side, build_batch_from_indices,
        need_produce_result_in_final, new_empty_schema_batch,
    },
};

use arrow::array::{Array, ArrayRef, UInt32Array, UInt64Array};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion_common::{
    JoinSide, JoinType, NullEquality, Result, internal_datafusion_err, internal_err,
};
use datafusion_physical_expr::PhysicalExprRef;

use datafusion_common::hash_utils::RandomState;
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;
use futures::{FutureExt, Stream, StreamExt, ready};

/// Represents build-side of hash join.
pub(super) enum BuildSide {
    /// Indicates that build-side not collected yet
    Initial(BuildSideInitialState),
    /// Indicates that build-side data has been collected
    Ready(BuildSideReadyState),
    /// The stream is done with the build side: a join that spills lets it go before it joins
    /// the groups it spilled, which take the memory.
    Released,
}

/// Container for BuildSide::Initial related data
pub(super) struct BuildSideInitialState {
    /// Future for building hash table from build-side input
    pub(super) left_fut: OnceFut<JoinLeftData>,
}

/// Container for BuildSide::Ready related data
pub(super) struct BuildSideReadyState {
    /// Collected build-side data
    left_data: Arc<JoinLeftData>,
}

impl BuildSide {
    /// Tries to extract BuildSideInitialState from BuildSide enum.
    /// Returns an error if state is not Initial.
    fn try_as_initial_mut(&mut self) -> Result<&mut BuildSideInitialState> {
        match self {
            BuildSide::Initial(state) => Ok(state),
            _ => internal_err!("Expected build side in initial state"),
        }
    }

    /// Tries to extract BuildSideReadyState from BuildSide enum.
    /// Returns an error if state is not Ready.
    fn try_as_ready(&self) -> Result<&BuildSideReadyState> {
        match self {
            BuildSide::Ready(state) => Ok(state),
            _ => internal_err!("Expected build side in ready state"),
        }
    }

    /// Tries to extract BuildSideReadyState from BuildSide enum.
    /// Returns an error if state is not Ready.
    fn try_as_ready_mut(&mut self) -> Result<&mut BuildSideReadyState> {
        match self {
            BuildSide::Ready(state) => Ok(state),
            _ => internal_err!("Expected build side in ready state"),
        }
    }
}

/// Represents state of HashJoinStream
///
/// Expected state transitions performed by HashJoinStream are:
///
/// ```text
///
///       WaitBuildSide
///             │
///             ▼
///  ┌─► FetchProbeBatch ───► ExhaustedProbeSide ──────────► Completed
///  │          │                │       │                   ▲
///  │          ▼                │       ▼                   │
///  └─ ProcessProbeBatch        │  WaitFinalRows ───────────┤
///                              │       │                   │
///                              ▼       ▼                   │
///                       ┌─► EmitUnmatchedBuildRows ────────┘
///                       └──────────┘
/// ```
///
/// `ExhaustedProbeSide` moves to `EmitUnmatchedBuildRows` only for join types
/// that emit build-side rows after the probe side is exhausted (see
/// [`need_produce_result_in_final`]), and only in the partition that finished
/// probing last, or in those that share the final rows of a large collected
/// build side with it after `WaitFinalRows` (see [`FinalRows`]). That state
/// re-enters itself once per emitted chunk of at most `batch_size` rows.
///
/// [`FinalRows`]: crate::joins::hash_join::final_rows::FinalRows
#[derive(Debug)]
pub(super) enum HashJoinStreamState {
    /// Initial state for HashJoinStream indicating that build-side data not collected yet
    WaitBuildSide,
    /// Waiting for bounds to be reported by all partitions
    WaitPartitionBoundsReport,
    /// Indicates that build-side has been collected, and stream is ready for fetching probe-side
    FetchProbeBatch,
    /// Indicates that non-empty batch has been fetched from probe-side, and is ready to be processed
    ProcessProbeBatch(ProcessProbeBatchState),
    /// Indicates that probe-side has been fully processed
    ExhaustedProbeSide,
    /// This partition has finished probing and waits for the last one to
    /// finish, after which it emits the share of the final build-side rows
    /// numbered by the second field
    WaitFinalRows(FinalRowsWait, usize),
    /// Indicates that the probe side has been fully processed by every
    /// partition, and this stream is emitting the final build-side rows
    /// (unmatched rows, or matched rows for `LeftSemi`) in chunks
    EmitUnmatchedBuildRows(EmitUnmatchedBuildRowsState),
    /// Indicates that HashJoinStream execution is completed
    Completed,
}

impl HashJoinStreamState {
    /// Tries to extract ProcessProbeBatchState from HashJoinStreamState enum.
    /// Returns an error if state is not ProcessProbeBatchState.
    fn try_as_process_probe_batch_mut(&mut self) -> Result<&mut ProcessProbeBatchState> {
        match self {
            HashJoinStreamState::ProcessProbeBatch(state) => Ok(state),
            _ => internal_err!("Expected hash join stream in ProcessProbeBatch state"),
        }
    }

    /// Tries to extract EmitUnmatchedBuildRowsState from HashJoinStreamState enum.
    /// Returns an error if state is not EmitUnmatchedBuildRows.
    fn try_as_emit_unmatched_build_rows_mut(
        &mut self,
    ) -> Result<&mut EmitUnmatchedBuildRowsState> {
        match self {
            HashJoinStreamState::EmitUnmatchedBuildRows(state) => Ok(state),
            _ => {
                internal_err!("Expected hash join stream in EmitUnmatchedBuildRows state")
            }
        }
    }
}

/// Container for HashJoinStreamState::ProcessProbeBatch related data
#[derive(Debug)]
pub(super) struct ProcessProbeBatchState {
    /// Current probe-side batch
    batch: RecordBatch,
    /// Probe-side on expressions values
    values: Vec<ArrayRef>,
    /// Combined validity of the probe-side key columns, set when NULL keys
    /// exist and cannot match (`NullEquality::NullEqualsNothing`); NULL rows
    /// are skipped during JoinHashMap lookups
    valid_keys: Option<NullBuffer>,
    /// An unfiltered probe-side existence join starts by looking up one
    /// candidate per hash. A collision disables this for the rest of the batch.
    first_match_only: bool,
    /// Starting offset for JoinHashMap lookups
    offset: ProbeOffset,
    /// Max joined probe-side index from current batch
    joined_probe_idx: Option<usize>,
    /// Max probe-side index with a join-key match from current batch, before
    /// the join filter is applied (unlike `joined_probe_idx`). Lets
    /// `probe_hit_rate` and `avg_fanout` count a probe row whose matches span
    /// several chunks only once.
    matched_probe_idx: Option<u32>,
    /// Key comparator for this batch, built on first use and reused by every
    /// chunk
    key_comparator: Option<JoinKeyComparator>,
    /// How many equal probe keys an unprocessed row represents, after observing expansion.
    multiplicity: Option<Multiplicity>,
    /// Matches seen before deciding whether to share build-side existence lookups.
    existence_matches: usize,
}

impl ProcessProbeBatchState {
    fn advance(&mut self, offset: ProbeOffset, joined_probe_idx: Option<usize>) {
        self.offset = offset;
        if joined_probe_idx.is_some() {
            self.joined_probe_idx = joined_probe_idx;
        }
    }

    /// Returns how many probe rows in `right_indices`, the join-key matches of
    /// the current chunk, have not been counted by a previous chunk of this
    /// probe batch, and records the last matched index in `matched_probe_idx`.
    fn count_new_matched_probe_rows(&mut self, right_indices: &UInt32Array) -> usize {
        let values = right_indices.values();
        let mut count = count_distinct_sorted_indices(right_indices);
        // A probe row whose matches span a chunk boundary is the last index of the
        // previous chunk and the first index of this one; count it only once.
        if let (Some(&first), Some(&last)) = (values.first(), values.last()) {
            if Some(first) == self.matched_probe_idx {
                count -= 1;
            }
            self.matched_probe_idx = Some(last);
        }
        count
    }

    /// Returns whether the next lookup is the first chunk of this probe batch.
    ///
    /// A probe batch starts at `AtRow { row: 0 }`, and a lookup never returns
    /// that offset (see [`ProbeOffset`]), so this holds only before the first
    /// lookup.
    fn is_first_chunk(&self) -> bool {
        self.offset == AtRow { row: 0 }
    }
}

/// Container for HashJoinStreamState::EmitUnmatchedBuildRows related data
#[derive(Debug, Clone)]
pub(super) struct EmitUnmatchedBuildRowsState {
    /// Snapshot of the build-side visited bitmap, one bit per build row.
    ///
    /// Taken once every probe partition has reported completion, so no
    /// further updates to the shared bitmap are possible and the snapshot
    /// can be scanned without holding its lock.
    visited: BooleanBuffer,
    /// Index of the next build row to examine
    cursor: usize,
    /// Index past the last build row that this partition examines
    end: usize,
    /// What every probe partition together saw, needed by the null-aware
    /// post-processing of each chunk. Captured with the bitmap snapshot
    /// because [`JoinLeftData::report_probe_completed`] hands it out once.
    probe_summary: ProbeSideSummary,
}

/// Lifecycle of this partition's build-data report to the shared coordinator.
///
/// `Scheduled` means the reporting `OnceFut` has been constructed but is lazy:
/// the coordinator has not necessarily observed the report. Only `Delivered`
/// guarantees the coordinator saw it, so `Drop` must still cancel a `Scheduled`
/// partition — otherwise sibling partitions can wait forever for a report that
/// never runs.
#[derive(Debug, PartialEq, Eq)]
enum BuildReportState {
    NotReported,
    Scheduled,
    Delivered,
    Canceled,
    Finalized,
}

/// Owns the stream-side lifecycle for one partition's build-data report.
struct BuildReportHandle {
    partition: usize,
    mode: PartitionMode,
    build_accumulator: Option<Arc<SharedBuildAccumulator>>,
    waiter: Option<OnceFut<()>>,
    state: BuildReportState,
}

impl BuildReportHandle {
    fn new(
        partition: usize,
        mode: PartitionMode,
        build_accumulator: Option<Arc<SharedBuildAccumulator>>,
    ) -> Self {
        Self {
            partition,
            mode,
            build_accumulator,
            waiter: None,
            state: BuildReportState::NotReported,
        }
    }

    fn has_accumulator(&self) -> bool {
        self.build_accumulator.is_some()
    }

    fn schedule(&mut self, build_data: PartitionBuildData) {
        let Some(build_accumulator) = &self.build_accumulator else {
            // Defensive no-op terminal state; current callers avoid scheduling
            // unless an accumulator is present.
            self.finalize();
            return;
        };

        debug_assert!(matches!(self.state, BuildReportState::NotReported));
        let acc = Arc::clone(build_accumulator);
        self.waiter = Some(OnceFut::new(async move {
            acc.report_build_data(build_data).await
        }));
        self.state = BuildReportState::Scheduled;
    }

    fn poll_delivery(&mut self, cx: &mut std::task::Context<'_>) -> Poll<Result<()>> {
        if let Some(ref mut fut) = self.waiter {
            ready!(fut.get_shared(cx))?;
            if !matches!(self.state, BuildReportState::Delivered) {
                debug_assert!(matches!(self.state, BuildReportState::Scheduled));
                self.state = BuildReportState::Delivered;
            }
        }
        Poll::Ready(Ok(()))
    }

    fn cancel_pending(&mut self) {
        if matches!(
            self.state,
            BuildReportState::Delivered
                | BuildReportState::Canceled
                | BuildReportState::Finalized
        ) {
            return;
        }

        if self.mode == PartitionMode::Partitioned
            && let Some(build_accumulator) = &self.build_accumulator
        {
            build_accumulator.report_canceled_partition(self.partition);
            self.state = BuildReportState::Canceled;
        } else {
            self.finalize();
        }
    }

    fn finalize(&mut self) {
        self.state = BuildReportState::Finalized;
    }

    #[cfg(test)]
    fn state(&self) -> &BuildReportState {
        &self.state
    }
}

impl Drop for BuildReportHandle {
    fn drop(&mut self) {
        self.cancel_pending();
        // The partition's probe side no longer evaluates the join's filter.
        if let Some(build_accumulator) = &self.build_accumulator {
            build_accumulator.probe_finished();
        }
    }
}

/// [`Stream`] for [`super::HashJoinExec`] that does the actual join.
///
/// This stream:
///
/// - Collecting the build side (left input) into a hash map
/// - Iterating over the probe side (right input) in streaming fashion
/// - Looking up matches against the hash table and applying join filters
/// - Producing joined [`RecordBatch`]es incrementally
/// - Emitting unmatched rows for outer/semi/anti joins in the final stage
pub(super) struct HashJoinStream {
    /// Partition identifier for debugging and determinism
    partition: usize,
    /// Input schema
    schema: Arc<Schema>,
    /// equijoin columns from the right (probe side)
    on_right: Vec<PhysicalExprRef>,
    /// optional join filter
    filter: Option<JoinFilter>,
    /// type of the join (left, right, semi, etc)
    join_type: JoinType,
    /// right (probe) input
    right: SendableRecordBatchStream,
    /// Random state used for hashing initialization
    random_state: RandomState,
    /// Metrics
    join_metrics: BuildProbeJoinMetrics,
    /// Information of index and left / right placement of columns
    column_indices: Vec<ColumnIndex>,
    /// Defines the null equality for the join.
    null_equality: NullEquality,
    /// State of the stream
    state: HashJoinStreamState,
    /// Build side
    build_side: BuildSide,
    /// Maximum output batch size
    batch_size: usize,
    /// Scratch space for computing hashes
    hashes_buffer: Vec<u64>,
    /// Scratch space for probe indices during hash lookup
    probe_indices_buffer: Vec<u32>,
    /// Scratch space for build indices during hash lookup
    build_indices_buffer: Vec<u64>,

    /// This stream's `NOT IN` work, for a null-aware join (the build side
    /// says whether it is one, see [`JoinLeftData::not_in`]).
    not_in: NotInProbe,

    /// Specifies whether the right side has an ordering to potentially preserve
    right_side_ordered: bool,
    /// Owns this partition's build-data report lifecycle.
    build_report: BuildReportHandle,
    /// Partitioning mode to use
    mode: PartitionMode,
    /// Output buffer for coalescing small batches into larger ones with optional fetch limit.
    /// Uses `LimitedBatchCoalescer` to efficiently combine batches and absorb limit with 'fetch'
    output_buffer: LimitedBatchCoalescer,
    /// Logical rows left to emit from a weighted lookup, in bounded batches.
    pending_rows: usize,
    /// Joins the groups of the build side that spilled, if the join may spill.
    group_join: Option<Arc<GroupJoin>>,
    /// The probe rows of spilled groups, as this stream writes them.
    spilling_probe: Option<SpillingProbe>,
    /// The joins of the spilled groups, once the probe side is done, in the stream that runs them.
    spilled_groups: Option<SendableRecordBatchStream>,
    /// Wakes even a partition waiting on probe I/O when a sibling matches
    /// every matchable row in a left existence join.
    all_matched: Option<AllMatched>,
    /// Whether this partition reported that it finished probing
    probe_reported: bool,
}

impl Drop for HashJoinStream {
    fn drop(&mut self) {
        self.stop_probing();
    }
}

impl RecordBatchStream for HashJoinStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

/// Executes lookups by hash against JoinHashMap and resolves potential
/// hash collisions.
/// Returns build/probe indices satisfying the equality condition, along with
/// (optional) starting point for next iteration.
///
/// `build_side_values` must come from [`JoinLeftData::values()`] (or be
/// derived from it), where float `-0.0` is already rewritten to `+0.0`. The
/// key comparison does not normalize the build side again, so raw build keys
/// holding `-0.0` would fail to match `+0.0` on the probe side.
///
/// # Example
///
/// For `LEFT.b1 = RIGHT.b2`:
/// LEFT (build) Table:
/// ```text
///  a1  b1  c1
///  1   1   10
///  3   3   30
///  5   5   50
///  7   7   70
///  9   8   90
///  11  8   110
///  13   10  130
/// ```
///
/// RIGHT (probe) Table:
/// ```text
///  a2   b2  c2
///  2    2   20
///  4    4   40
///  6    6   60
///  8    8   80
/// 10   10  100
/// 12   10  120
/// ```
///
/// The result is
/// ```text
/// "+----+----+-----+----+----+-----+",
/// "| a1 | b1 | c1  | a2 | b2 | c2  |",
/// "+----+----+-----+----+----+-----+",
/// "| 9  | 8  | 90  | 8  | 8  | 80  |",
/// "| 11 | 8  | 110 | 8  | 8  | 80  |",
/// "| 13 | 10 | 130 | 10 | 10 | 100 |",
/// "| 13 | 10 | 130 | 12 | 10 | 120 |",
/// "+----+----+-----+----+----+-----+"
/// ```
///
/// And the result of build and probe indices are:
/// ```text
/// Build indices: 4, 5, 6, 6
/// Probe indices: 3, 3, 4, 5
/// ```
#[expect(clippy::too_many_arguments)]
pub(super) fn lookup_join_hashmap(
    build_hashmap: &dyn JoinHashMapType,
    build_side_values: &[ArrayRef],
    probe_side_values: &[ArrayRef],
    null_equality: NullEquality,
    hashes_buffer: &[u64],
    valid_keys: Option<&NullBuffer>,
    limit: usize,
    offset: ProbeOffset,
    first_match_only: &mut bool,
    probe_indices_buffer: &mut Vec<u32>,
    build_indices_buffer: &mut Vec<u64>,
    key_comparator: &mut Option<JoinKeyComparator>,
) -> Result<(UInt64Array, UInt32Array, Option<ProbeOffset>)> {
    loop {
        let lookup = if *first_match_only {
            JoinHashMapType::get_first_indices_with_limit_offset
        } else {
            JoinHashMapType::get_matched_indices_with_limit_offset
        };
        let next_offset = lookup(
            build_hashmap,
            hashes_buffer,
            valid_keys,
            limit,
            offset,
            probe_indices_buffer,
            build_indices_buffer,
        );

        let build_indices_unfiltered: UInt64Array =
            std::mem::take(build_indices_buffer).into();
        let probe_indices_unfiltered: UInt32Array =
            std::mem::take(probe_indices_buffer).into();

        let (build_indices, probe_indices) = equal_rows_arr_with_normalized_left(
            &build_indices_unfiltered,
            &probe_indices_unfiltered,
            build_side_values,
            probe_side_values,
            null_equality,
            key_comparator,
        )?;

        // A hash hit alone cannot decide existence. If even one head was a
        // collision, replay this chunk in order before publishing any matches.
        if !*first_match_only || build_indices.len() == build_indices_unfiltered.len() {
            return Ok((build_indices, probe_indices, next_offset));
        }

        // Only a retry needs the scratch buffers here. The caller reclaims
        // successful lookups after it finishes using the returned indices.
        *build_indices_buffer = build_indices_unfiltered.into_parts().1.into();
        *probe_indices_buffer = probe_indices_unfiltered.into_parts().1.into();
        *first_match_only = false;
    }
}

/// Counts the number of distinct elements in the input array.
///
/// The input array must be sorted (e.g., `[0, 1, 1, 2, 2, ...]`) and contain no null values.
#[inline]
fn count_distinct_sorted_indices(indices: &UInt32Array) -> usize {
    if indices.is_empty() {
        return 0;
    }

    debug_assert_eq!(indices.null_count(), 0);

    1 + indices.values().windows(2).filter(|w| w[0] != w[1]).count()
}

impl HashJoinStream {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn new(
        partition: usize,
        schema: Arc<Schema>,
        on_right: Vec<PhysicalExprRef>,
        filter: Option<JoinFilter>,
        join_type: JoinType,
        right: SendableRecordBatchStream,
        random_state: RandomState,
        join_metrics: BuildProbeJoinMetrics,
        column_indices: Vec<ColumnIndex>,
        null_equality: NullEquality,
        state: HashJoinStreamState,
        build_side: BuildSide,
        batch_size: usize,
        hashes_buffer: Vec<u64>,
        right_side_ordered: bool,
        build_accumulator: Option<Arc<SharedBuildAccumulator>>,
        mode: PartitionMode,
        fetch: Option<usize>,
        group_join: Option<Arc<GroupJoin>>,
    ) -> Self {
        // Create output buffer with coalescing and optional fetch limit.
        let output_buffer =
            LimitedBatchCoalescer::new(Arc::clone(&schema), batch_size, fetch);

        Self {
            partition,
            schema,
            on_right,
            filter,
            join_type,
            right,
            random_state,
            join_metrics,
            column_indices,
            null_equality,
            state,
            build_side,
            batch_size,
            hashes_buffer,
            probe_indices_buffer: Vec::with_capacity(batch_size),
            build_indices_buffer: Vec::with_capacity(batch_size),
            not_in: NotInProbe::default(),
            right_side_ordered,
            build_report: BuildReportHandle::new(partition, mode, build_accumulator),
            mode,
            output_buffer,
            pending_rows: 0,
            group_join,
            spilling_probe: None,
            spilled_groups: None,
            all_matched: None,
            probe_reported: false,
        }
    }

    /// Ends this partition's probe if it has not reported that it finished,
    /// as when it reached its limit or its consumer has seen enough rows: the
    /// other partitions must not wait for it to share the final rows.
    fn stop_probing(&mut self) {
        if std::mem::replace(&mut self.probe_reported, true) {
            return;
        }
        if let BuildSide::Ready(state) = &self.build_side {
            state.left_data.abandon_probe();
        }
    }

    /// Returns the next state after the build side has been fully collected
    /// and any required build-side coordination has completed.
    fn state_after_build_ready(
        join_type: JoinType,
        left_data: &JoinLeftData,
    ) -> HashJoinStreamState {
        let build_empty = !left_data.has_build_rows();
        // The map can be empty even when the build side has rows: under
        // `NullEqualsNothing`, build rows with a NULL join key are omitted. For
        // join types whose every output row requires a build match, that still
        // guarantees an empty result, so we can skip scanning the probe side.
        let map_empty = !left_data.has_matchable_build_rows();

        if (build_empty && join_type.empty_build_side_produces_empty_result())
            || (map_empty && join_type.empty_map_produces_empty_result())
        {
            HashJoinStreamState::Completed
        } else {
            HashJoinStreamState::FetchProbeBatch
        }
    }

    /// Transitions state after build-side data has been collected, automatically
    /// reporting build data to the accumulator when one is present.
    ///
    /// If a `build_accumulator` is configured, this method constructs the
    /// appropriate [`PartitionBuildData`], schedules the reporting future, and
    /// returns [`HashJoinStreamState::WaitPartitionBoundsReport`]. Otherwise it
    /// delegates to [`Self::state_after_build_ready`].
    fn transition_after_build_collected(
        &mut self,
        left_data: &Arc<JoinLeftData>,
    ) -> HashJoinStreamState {
        if left_data.spilled().is_some() {
            // The hash table holds only the groups kept in memory, so the filter cannot know
            // which keys match: it lets every row through. Even an empty table has spilled
            // groups to join.
            self.build_report.cancel_pending();
            self.spilling_probe = Some(SpillingProbe::new(
                self.on_right.clone(),
                self.random_state.clone(),
            ));
            return HashJoinStreamState::FetchProbeBatch;
        }
        if !self.build_report.has_accumulator() {
            return Self::state_after_build_ready(self.join_type, left_data.as_ref());
        }

        let pushdown = left_data.membership().for_join();
        let bounds = left_data
            .bounds()
            .cloned()
            .unwrap_or_else(|| PartitionBounds::new(vec![]));
        // Use the logical null count: a dictionary key whose entry points at a
        // NULL dictionary value is a NULL key even though the key bitmap has no
        // physical nulls (`null_count() == 0` but `logical_null_count() > 0`).
        let keys_have_null = left_data
            .values()
            .iter()
            .any(|array| array.logical_null_count() > 0);

        let keys = match left_data.values() {
            [keys] if KeyBitmap::supports(keys.data_type()) => Some(Arc::clone(keys)),
            _ => None,
        };

        let build_data = match self.mode {
            PartitionMode::Partitioned => PartitionBuildData::Partitioned {
                partition_id: self.partition,
                pushdown,
                bounds,
                keys_have_null,
                keys,
            },
            PartitionMode::CollectLeft => PartitionBuildData::CollectLeft {
                pushdown,
                bounds,
                keys_have_null,
                keys,
            },
            PartitionMode::Auto => unreachable!(
                "PartitionMode::Auto should not be present at execution time. This is a bug in DataFusion, please report it!"
            ),
        };

        self.build_report.schedule(build_data);
        HashJoinStreamState::WaitPartitionBoundsReport
    }

    /// Separate implementation function that unpins the [`HashJoinStream`] so
    /// that partial borrows work correctly
    fn poll_next_impl(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        loop {
            // First, check if we have any completed batches ready to emit
            if let Some(batch) = self.output_buffer.next_completed_batch() {
                return self
                    .join_metrics
                    .baseline
                    .record_poll(Poll::Ready(Some(Ok(batch))));
            }

            // Check if the coalescer has finished (limit reached and flushed)
            if self.output_buffer.is_finished() {
                self.stop_probing();
                return Poll::Ready(None);
            }

            if self.pending_rows > 0 {
                let budget = ready!(tokio::task::coop::poll_proceed(cx));
                budget.made_progress();
                let rows = self.pending_rows.min(self.batch_size);
                self.pending_rows -= rows;
                let batch = new_empty_schema_batch(&self.schema, rows)?;
                if self.output_buffer.push_batch(batch)? == PushBatchStatus::LimitReached
                {
                    self.output_buffer.finish()?;
                    self.state = HashJoinStreamState::Completed;
                }
                continue;
            }

            return match self.state {
                HashJoinStreamState::WaitBuildSide => {
                    handle_state!(ready!(self.collect_build_side(cx)))
                }
                HashJoinStreamState::WaitPartitionBoundsReport => {
                    handle_state!(ready!(self.wait_for_partition_bounds_report(cx)))
                }
                HashJoinStreamState::FetchProbeBatch => {
                    handle_state!(ready!(self.fetch_probe_batch(cx)))
                }
                HashJoinStreamState::ProcessProbeBatch(_) => {
                    // A single probe batch can expand into many chunks of candidates,
                    // even when a residual predicate rejects every row.
                    let budget = ready!(tokio::task::coop::poll_proceed(cx));
                    budget.made_progress();
                    handle_state!(self.process_probe_batch())
                }
                HashJoinStreamState::ExhaustedProbeSide => {
                    if let Err(e) = self.hand_over_spilled_probe() {
                        return Poll::Ready(Some(Err(e)));
                    }
                    handle_state!(self.prepare_unmatched_build_rows())
                }
                HashJoinStreamState::WaitFinalRows(..) => {
                    handle_state!(ready!(self.wait_final_rows(cx)))
                }
                HashJoinStreamState::EmitUnmatchedBuildRows(_) => {
                    handle_state!(self.emit_unmatched_build_rows())
                }
                HashJoinStreamState::Completed if self.spilled_groups.is_some() => {
                    self.build_side = BuildSide::Released;
                    let Some(groups) = self.spilled_groups.as_mut() else {
                        continue;
                    };
                    match ready!(groups.poll_next_unpin(cx)) {
                        Some(Ok(batch)) => {
                            if self.output_buffer.push_batch(batch)?
                                == PushBatchStatus::LimitReached
                            {
                                self.output_buffer.finish()?;
                                self.spilled_groups = None;
                            }
                        }
                        Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                        None => self.spilled_groups = None,
                    }
                    continue;
                }
                HashJoinStreamState::Completed
                    if self.group_join.is_some()
                        && matches!(self.build_side, BuildSide::Ready(_)) =>
                {
                    // The table of the groups kept in memory goes once every stream is done.
                    self.build_side = BuildSide::Released;
                    continue;
                }
                HashJoinStreamState::Completed if !self.output_buffer.is_empty() => {
                    // Flush any remaining buffered data
                    self.output_buffer.finish()?;
                    // Continue loop to emit the flushed batch
                    continue;
                }
                HashJoinStreamState::Completed => {
                    self.stop_probing();
                    Poll::Ready(None)
                }
            };
        }
    }

    /// Optional step to wait until build-side information (hash maps or bounds) has been reported by all partitions.
    /// This state is only entered if a build accumulator is present.
    ///
    /// ## Why wait?
    ///
    /// The dynamic filter is only built once all partitions have reported their information (hash maps or bounds).
    /// If we do not wait here, the probe-side scan may start before the filter is ready.
    /// This can lead to the probe-side scan missing the opportunity to apply the filter
    /// and skip reading unnecessary data.
    fn wait_for_partition_bounds_report(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        ready!(self.build_report.poll_delivery(cx))?;
        let build_side = self.build_side.try_as_ready()?;
        self.state =
            Self::state_after_build_ready(self.join_type, build_side.left_data.as_ref());
        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Collects build-side data by polling `OnceFut` future from initialized build-side
    ///
    /// Updates build-side to `Ready`, and state to `FetchProbeSide`
    fn collect_build_side(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        let build_timer = self.join_metrics.build_time.timer();
        // build hash table from left (build) side, if not yet done
        let left_data = ready!(
            self.build_side
                .try_as_initial_mut()?
                .left_fut
                .get_shared(cx)
        )?;
        build_timer.done();
        if let Some(final_rows) = left_data.final_rows() {
            final_rows.start();
        }

        // Note: For null-aware anti join, we need to check the probe side (right) for NULLs,
        // not the build side (left). The probe-side NULL check happens during process_probe_batch.
        // The probe_side_has_null flag will be set there if any probe batch contains NULL.

        // The in-memory table cannot tell us whether spilled groups
        // still need probe rows. Those groups are joined separately.
        // A null-aware anti or mark may still learn UNKNOWN from a later row.
        if is_left_existence_join(self.join_type)
            && left_data.spilled().is_none()
            && left_data.not_in().is_none()
            && left_data.has_build_rows()
        {
            self.all_matched = Some(left_data.visited.all_matched(|| {
                matchable_join_keys(left_data.values(), self.null_equality)
            }));
        }
        self.state = self.transition_after_build_collected(&left_data);

        self.build_side = BuildSide::Ready(BuildSideReadyState { left_data });
        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Fetches next batch from probe-side
    ///
    /// If non-empty batch has been fetched, updates state to `ProcessProbeBatchState`,
    /// otherwise updates state to `ExhaustedProbeSide`
    fn fetch_probe_batch(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        let next = if self
            .all_matched
            .as_mut()
            .is_some_and(|done| done.poll_unpin(cx).is_ready())
        {
            // Follow normal EOF, including probe completion and final row sharing.
            None
        } else {
            ready!(self.right.poll_next_unpin(cx))
        };
        match next {
            None => {
                // Release the probe-side input pipeline's resources. The schema
                // is preserved so callers that still query `self.right.schema()`
                // (e.g. for unmatched-build emission) keep working.
                let right_schema = self.right.schema();
                self.right = Box::pin(EmptyRecordBatchStream::new(right_schema));
                self.state = HashJoinStreamState::ExhaustedProbeSide;
            }
            Some(Ok(batch)) => {
                // Rows of groups the build side spilled go to their files.
                let batch = match &mut self.spilling_probe {
                    Some(probe) => {
                        let left_data =
                            Arc::clone(&self.build_side.try_as_ready()?.left_data);
                        let spilled = left_data.spilled().ok_or_else(|| {
                            internal_datafusion_err!(
                                "a spilling probe without spilled groups"
                            )
                        })?;
                        match probe.route(&batch, spilled)? {
                            Some(kept) => kept,
                            None => {
                                return Poll::Ready(Ok(StatefulStreamResult::Continue));
                            }
                        }
                    }
                    None => batch,
                };
                // Precalculate hash values for fetched batch
                let keys_values = evaluate_expressions_to_arrays(&self.on_right, &batch)?;

                let valid_keys = if let Map::HashMap(_) =
                    self.build_side.try_as_ready()?.left_data.map()
                {
                    self.hashes_buffer.clear();
                    self.hashes_buffer.resize(batch.num_rows(), 0);
                    create_hashes(
                        &keys_values,
                        &self.random_state,
                        &mut self.hashes_buffer,
                    )?;
                    matchable_join_keys(&keys_values, self.null_equality)
                } else {
                    None
                };

                self.join_metrics.input_batches.add(1);
                self.join_metrics.input_rows.add(batch.num_rows());

                self.state =
                    HashJoinStreamState::ProcessProbeBatch(ProcessProbeBatchState {
                        batch,
                        values: keys_values,
                        valid_keys,
                        first_match_only: self.filter.is_none()
                            && is_right_existence_join(self.join_type),
                        offset: AtRow { row: 0 },
                        joined_probe_idx: None,
                        matched_probe_idx: None,
                        key_comparator: None,
                        multiplicity: None,
                        existence_matches: 0,
                    });
            }
            Some(Err(err)) => return Poll::Ready(Err(err)),
        }

        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Joins current probe batch with build-side data and produces batch with matched output
    ///
    /// Updates state to `FetchProbeBatch`
    fn process_probe_batch(
        &mut self,
    ) -> Result<StatefulStreamResult<Option<RecordBatch>>> {
        let state = self.state.try_as_process_probe_batch_mut()?;
        let build_side = self.build_side.try_as_ready_mut()?;

        // A probe batch may be processed in several chunks; count its rows once,
        // on the first chunked lookup (offset == AtRow {row: 0}).
        if state.is_first_chunk() {
            self.join_metrics
                .probe_hit_rate
                .add_total(state.batch.num_rows());
        }

        let timer = self.join_metrics.join_time.timer();

        // Before the empty-build-map return below: a correlated `NOT IN`
        // marks UNKNOWN rows even when every build key is NULL.
        let skip = self.not_in.before_lookup(
            &build_side.left_data,
            &state.batch,
            &state.values,
            state.is_first_chunk(),
            self.filter.as_ref(),
            &self.random_state,
            self.batch_size,
        )?;
        if skip {
            timer.done();
            self.state = HashJoinStreamState::FetchProbeBatch;
            return Ok(StatefulStreamResult::Continue);
        }

        let is_empty = !build_side.left_data.has_matchable_build_rows();

        if is_empty {
            let result = self.not_in.after_empty_build(
                &build_side.left_data,
                build_batch_empty_build_side(
                    &self.schema,
                    build_side.left_data.batch(),
                    &state.batch,
                    &self.column_indices,
                    self.join_type,
                )?,
                &self.column_indices,
                &state.values,
                state.valid_keys.as_ref(),
            )?;
            timer.done();
            self.output_buffer.push_batch(result)?;
            self.state = HashJoinStreamState::FetchProbeBatch;

            return Ok(StatefulStreamResult::Continue);
        }

        let mut at_most_one_match = false;

        // get the matched by join keys indices
        let (left_indices, right_indices, next_offset) = match build_side.left_data.map()
        {
            Map::HashMap(map) => lookup_join_hashmap(
                map.as_ref(),
                build_side.left_data.values(),
                &state.values,
                self.null_equality,
                &self.hashes_buffer,
                state.valid_keys.as_ref(),
                self.batch_size,
                state.offset,
                &mut state.first_match_only,
                &mut self.probe_indices_buffer,
                &mut self.build_indices_buffer,
                &mut state.key_comparator,
            )?,
            Map::ArrayMap(array_map) => {
                at_most_one_match = state.first_match_only || array_map.has_unique_keys();
                let next_offset = array_map.get_matched_indices_with_limit_offset(
                    &state.values,
                    self.batch_size,
                    state.offset,
                    state.first_match_only,
                    &mut self.probe_indices_buffer,
                    &mut self.build_indices_buffer,
                )?;
                let build_indices: UInt64Array =
                    std::mem::take(&mut self.build_indices_buffer).into();
                let probe_indices: UInt32Array =
                    std::mem::take(&mut self.probe_indices_buffer).into();
                (build_indices, probe_indices, next_offset)
            }
        };

        // Both lookups can return the original scratch buffers when all
        // candidates match. Reclaim them once the output is built.
        let build_buffer = left_indices.values().clone();
        let probe_buffer = right_indices.values().clone();
        let (matches, hits) = if at_most_one_match {
            // No probe index repeats, including across chunk boundaries.
            (right_indices.len(), right_indices.len())
        } else if let Some(weights) = &state.multiplicity {
            weights.tally(right_indices.values(), &mut state.matched_probe_idx)
        } else {
            (
                left_indices.len(),
                state.count_new_matched_probe_rows(&right_indices),
            )
        };
        self.join_metrics.probe_hit_rate.add_part(hits);
        self.join_metrics.avg_fanout.add_part(matches);
        self.join_metrics.avg_fanout.add_total(hits);

        // This also excludes a repeat from the preceding chunk. Filtering
        // can only remove rows, so distinct indices stay distinct.
        let distinct_matches = matches == hits;

        // apply join filter if exists
        let (left_indices, right_indices) = if let Some(filter) = &self.filter {
            apply_join_filter_to_indices(
                build_side.left_data.batch(),
                &state.batch,
                left_indices,
                right_indices,
                filter,
                JoinSide::Left,
                None,
                self.join_type,
            )?
        } else {
            (left_indices, right_indices)
        };

        // The index arrays must let go of the scratch buffers
        // before we take them back, whether this chunk produces rows or not.
        let reclaim_buffers = |left_indices, right_indices| {
            drop((left_indices, right_indices));
            self.build_indices_buffer = build_buffer.into();
            self.probe_indices_buffer = probe_buffer.into();
        };

        // Even an empty chunk can have more candidates. Check whether
        // another partition has already finished before looking up more.
        let done = if need_produce_result_in_final(self.join_type) {
            debug_assert_eq!(left_indices.null_count(), 0);
            (!left_indices.is_empty() || next_offset.is_some())
                && build_side
                    .left_data
                    .visited
                    .mark(left_indices.values().iter().map(|&i| i as usize))
        } else {
            false
        };

        // Only the final bitmap contributes to a build-side existence join.
        // Null-aware joins also need the UNKNOWN bookkeeping after alignment.
        let left_existence = is_left_existence_join(self.join_type)
            && build_side.left_data.not_in().is_none();
        let count_only = matches!(self.join_type, JoinType::Inner | JoinType::Left)
            && self.schema.fields().is_empty();

        // Without a residual, equal keys visit the same rows. Counts also
        // need the multiplicity of each key, but no individual pairs.
        if (left_existence || count_only)
            && !done
            && !at_most_one_match
            && let Some(offset) = next_offset
            && self.filter.is_none()
            && self.null_equality == NullEquality::NullEqualsNothing
        {
            let observed = if left_existence {
                // Give semi, anti and mark joins enough lookups to cover the
                // build and stop before paying to scan the remaining probes.
                let rows = build_side.left_data.batch().num_rows();
                let before = state.existence_matches;
                state.existence_matches = before.saturating_add(matches);
                (before < rows && state.existence_matches >= rows)
                    .then_some(state.existence_matches)
            } else {
                state.is_first_chunk().then_some(matches)
            };
            if let Some(observed) = observed {
                state.multiplicity = Multiplicity::try_fold(
                    &mut state.values,
                    &mut state.valid_keys,
                    matches!(build_side.left_data.map(), Map::ArrayMap(_)),
                    offset,
                    right_indices.values(),
                    observed,
                    self.batch_size,
                );
            }
        }

        if left_existence {
            reclaim_buffers(left_indices, right_indices);
            timer.done();
            if !done && let Some(offset) = next_offset {
                state.advance(offset, None);
            } else {
                self.state = HashJoinStreamState::FetchProbeBatch;
            }
            return Ok(StatefulStreamResult::Continue);
        }

        // The goals of index alignment for different join types are:
        //
        // 1) Right & FullJoin -- to append all missing probe-side indices between
        //    previous (excluding) and current joined indices.
        // 2) SemiJoin -- deduplicate probe indices in range between previous
        //    (excluding) and current joined indices.
        // 3) AntiJoin -- return only missing indices in range between
        //    previous and current joined indices.
        //    Inclusion/exclusion of the indices themselves don't matter
        //
        // As a summary -- alignment range can be produced based only on
        // joined (matched with filters applied) probe side indices, excluding starting one
        // (left from previous iteration).

        // if any rows have been joined -- get last joined probe-side (right) row
        // it's important that index counts as "joined" after hash collisions checks
        // and join filters applied.
        let last_joined_right_idx = match right_indices.len() {
            0 => None,
            n => Some(right_indices.value(n - 1) as usize),
        };

        // A residual predicate may reject any number of candidates. Once a
        // match survives both equality and the predicate, skip any remaining
        // chunks for that probe row, even for a non-unique array map.
        let next_offset = match next_offset {
            Some(ProbeOffset::MidChain { row, .. })
                if last_joined_right_idx == Some(row)
                    && is_right_existence_join(self.join_type) =>
            {
                (row + 1 < state.batch.num_rows()).then_some(AtRow { row: row + 1 })
            }
            other => other,
        };

        // Calculate range and perform alignment.
        // In case probe batch has been processed -- align all remaining rows.
        let index_alignment_range_start = state.joined_probe_idx.map_or(0, |v| v + 1);
        let index_alignment_range_end = if next_offset.is_none() {
            state.batch.num_rows()
        } else {
            last_joined_right_idx.map_or(0, |v| v + 1)
        };

        let (left_indices, mut right_indices) =
            if self.join_type == JoinType::RightSemi && distinct_matches {
                (left_indices, right_indices)
            } else {
                adjust_indices_by_join_type(
                    left_indices,
                    right_indices,
                    index_alignment_range_start..index_alignment_range_end,
                    self.join_type,
                    self.right_side_ordered,
                )?
            };

        let mut mark_column = None;
        if let Some(not_in) = build_side.left_data.not_in() {
            right_indices = self.not_in.after_lookup(
                not_in,
                &state.values,
                state.valid_keys.as_ref(),
                right_indices,
            );
            // A null-aware `RightMark` (probe rows in `left_indices`, their
            // matches in `right_indices`) marks UNKNOWN rows NULL.
            mark_column = self.not_in.probe_marks(
                not_in,
                build_side.left_data.batch().num_rows(),
                &state.values,
                state.valid_keys.as_ref(),
                &left_indices,
                Some(&right_indices),
            );
        }

        // Build output batch and push to coalescer
        let (build_batch, probe_batch, join_side) =
            if self.join_type == JoinType::RightMark {
                (&state.batch, build_side.left_data.batch(), JoinSide::Right)
            } else {
                (build_side.left_data.batch(), &state.batch, JoinSide::Left)
            };

        let batch = if count_only && state.multiplicity.is_some() {
            let rows = matches.min(self.batch_size);
            self.pending_rows = matches - rows;
            new_empty_schema_batch(&self.schema, rows)?
        } else {
            build_batch_from_indices(
                &self.schema,
                build_batch,
                probe_batch,
                &left_indices,
                &right_indices,
                &self.column_indices,
                join_side,
                self.join_type,
                mark_column.as_ref(),
            )?
        };

        reclaim_buffers(left_indices, right_indices);

        let push_status = self.output_buffer.push_batch(batch)?;

        timer.done();

        // If limit reached, finish and move to Completed state
        if push_status == PushBatchStatus::LimitReached {
            self.output_buffer.finish()?;
            self.state = HashJoinStreamState::Completed;
            return Ok(StatefulStreamResult::Continue);
        }

        if next_offset.is_none() {
            self.state = HashJoinStreamState::FetchProbeBatch;
        } else {
            state.advance(
                next_offset
                    .ok_or_else(|| internal_datafusion_err!("unexpected None offset"))?,
                last_joined_right_idx,
            )
        }

        Ok(StatefulStreamResult::Continue)
    }

    /// Hands the probe rows this stream wrote for the spilled groups over to the build side, and
    /// in the last stream to finish, starts joining the spilled groups.
    fn hand_over_spilled_probe(&mut self) -> Result<()> {
        let Some(probe) = self.spilling_probe.take() else {
            return Ok(());
        };
        let left_data = Arc::clone(&self.build_side.try_as_ready()?.left_data);
        let Some(spilled) = left_data.spilled() else {
            return Ok(());
        };
        if spilled.hand_over(probe.finish()?)
            && let Some(group_join) = &self.group_join
        {
            self.spilled_groups = Some(Arc::clone(group_join).join_groups(
                spilled.take_groups(),
                &spilled.spill,
                spilled.parallelism(),
                Arc::clone(&self.schema),
                Arc::clone(&spilled.room),
            ));
        }
        Ok(())
    }

    /// Decides whether this stream emits the final build-side rows (unmatched
    /// rows, or matched rows for `LeftSemi`) once the probe side is exhausted.
    ///
    /// The shared visited bitmap is complete only once the last partition
    /// finishes probing. That partition emits them, alone or, for a large
    /// collected build side, with the partitions that wait to share them (see
    /// [`FinalRows`]). Updates state to `EmitUnmatchedBuildRows` when there are
    /// rows to emit, to `WaitFinalRows` for a partition that waits, and to
    /// `Completed` otherwise.
    ///
    /// [`FinalRows`]: crate::joins::hash_join::final_rows::FinalRows
    fn prepare_unmatched_build_rows(
        &mut self,
    ) -> Result<StatefulStreamResult<Option<RecordBatch>>> {
        let timer = self.join_metrics.join_time.timer();

        if !need_produce_result_in_final(self.join_type) {
            timer.done();
            self.state = HashJoinStreamState::Completed;
            return Ok(StatefulStreamResult::Continue);
        }

        let left_data = Arc::clone(&self.build_side.try_as_ready()?.left_data);

        // A partition that shares the final rows joins the sharers before it
        // reports, so that the last partition counts it.
        let final_rows = left_data.final_rows();
        let share = final_rows.and_then(|final_rows| final_rows.share());

        // Only the last probe partition to finish receives the shared
        // probe-side summary (see `JoinLeftData::report_probe_completed` for
        // why the flags are not readable any other way here).
        let completion = left_data.report_probe_completed();
        self.probe_reported = true;

        if let Some(final_rows) = final_rows {
            timer.done();
            match (completion, share) {
                (Completion::NotLast, Some(share)) => {
                    self.state =
                        HashJoinStreamState::WaitFinalRows(final_rows.wait(), share);
                }
                (Completion::NotLast, None) => {
                    self.state = HashJoinStreamState::Completed;
                }
                (Completion::Emit(summary), share) => {
                    let visited = left_data.visited.finish(left_data.values());
                    let (stage, share) =
                        final_rows.publish_final(visited, summary, share);
                    self.start_final_share(Some(stage), share);
                }
                (Completion::Abandoned, _) => {
                    final_rows.publish(None);
                    self.state = HashJoinStreamState::Completed;
                }
            }
            return Ok(StatefulStreamResult::Continue);
        }

        // Otherwise only the last partition emits them.
        let Completion::Emit(probe_summary) = completion else {
            timer.done();
            self.state = HashJoinStreamState::Completed;
            return Ok(StatefulStreamResult::Continue);
        };

        // Every probe partition has finished, so the bitmap is final: snapshot
        // it once and release the lock for the whole emission phase.
        let visited = left_data.visited.finish(left_data.values());

        // The final build rows count as one logical input batch; the rows are
        // added chunk by chunk in `emit_unmatched_build_rows`.
        self.join_metrics.input_batches.add(1);

        timer.done();
        self.state =
            HashJoinStreamState::EmitUnmatchedBuildRows(EmitUnmatchedBuildRowsState {
                end: visited.len(),
                visited,
                cursor: 0,
                probe_summary,
            });

        Ok(StatefulStreamResult::Continue)
    }

    /// Waits for the last probe partition to publish the final bitmap, then
    /// emits this partition's share of the final build-side rows.
    fn wait_final_rows(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Result<StatefulStreamResult<Option<RecordBatch>>>> {
        let HashJoinStreamState::WaitFinalRows(wait, share) = &mut self.state else {
            return Poll::Ready(internal_err!(
                "Expected hash join stream in WaitFinalRows state"
            ));
        };
        let share = *share;
        let stage = ready!(wait.poll(cx));
        self.start_final_share(stage, share);
        Poll::Ready(Ok(StatefulStreamResult::Continue))
    }

    /// Starts emitting the share numbered `share` of the final build-side rows
    /// of `stage`, or completes when there are none.
    fn start_final_share(&mut self, stage: Option<FinalStage>, share: usize) {
        let Some(stage) = stage else {
            self.state = HashJoinStreamState::Completed;
            return;
        };
        let rows = stage.rows(share);
        if rows.is_empty() {
            self.state = HashJoinStreamState::Completed;
            return;
        }
        // This partition's share of the final build rows counts as one
        // logical input batch, as all of them do when one partition emits them.
        self.join_metrics.input_batches.add(1);
        self.state =
            HashJoinStreamState::EmitUnmatchedBuildRows(EmitUnmatchedBuildRowsState {
                visited: stage.visited,
                cursor: rows.start,
                end: rows.end,
                probe_summary: stage.summary,
            });
    }

    /// Emits the next chunk of at most `batch_size` final build-side rows and
    /// stays in `EmitUnmatchedBuildRows` until every build row has been
    /// examined, then updates state to `Completed`.
    ///
    /// Emitting in chunks instead of one batch over the whole build side keeps
    /// the output within `batch_size` and bounds the memory materialized at
    /// once, which otherwise grows with the number of unmatched build rows
    /// (e.g. a highly selective `LeftAnti` join over a large build side).
    fn emit_unmatched_build_rows(
        &mut self,
    ) -> Result<StatefulStreamResult<Option<RecordBatch>>> {
        let timer = self.join_metrics.join_time.timer();

        let state = self.state.try_as_emit_unmatched_build_rows_mut()?;
        if state.cursor >= state.end {
            timer.done();
            self.state = HashJoinStreamState::Completed;
            return Ok(StatefulStreamResult::Continue);
        }

        let build_side = self.build_side.try_as_ready()?;

        let probe_summary = state.probe_summary;

        // use the global left bitmap to produce the left indices and right indices
        let (left_side, right_side) = next_final_indices_chunk(
            &state.visited,
            &mut state.cursor,
            state.end,
            self.join_type,
            self.batch_size,
        );

        let (left_side, right_side, mark_column) = match build_side.left_data.not_in() {
            Some(not_in) => not_in.final_chunk(probe_summary, left_side, right_side),
            None => (left_side, right_side, None),
        };

        self.join_metrics.input_rows.add(left_side.len());

        // Push this chunk of final indices to output buffer
        if !left_side.is_empty() {
            let empty_right_batch = RecordBatch::new_empty(self.right.schema());
            let batch = build_batch_from_indices(
                &self.schema,
                build_side.left_data.batch(),
                &empty_right_batch,
                &left_side,
                &right_side,
                &self.column_indices,
                JoinSide::Left,
                self.join_type,
                mark_column.as_ref(),
            )?;
            let push_status = self.output_buffer.push_batch(batch)?;

            // If limit reached, finish the coalescer and stop emitting
            if push_status == PushBatchStatus::LimitReached {
                self.output_buffer.finish()?;
                self.state = HashJoinStreamState::Completed;
            }
        }

        timer.done();

        Ok(StatefulStreamResult::Continue)
    }
}

/// Returns the next chunk of final build-side indices for join types that
/// produce build rows once the probe side is exhausted, starting at `cursor`
/// and holding at most `batch_size` rows of those before `end`. Advances
/// `cursor` past the build rows examined; `cursor == end` means every row up
/// to `end` has been examined.
///
/// The build indices are always valid. The probe indices are NULL for every
/// row (`Left`, `LeftAnti`, `Full`, `LeftSemi`), except for `LeftMark`, where
/// every build row is emitted and a NULL probe index marks an unmatched row.
///
/// For example, with `visited = [true, false, true, true, false]`:
/// - `Left`: build `[1, 4]`, probe `[null, null]`
/// - `LeftSemi`: build `[0, 2, 3]`, probe `[null, null, null]`
/// - `LeftMark`: build `[0, 1, 2, 3, 4]`, probe `[0, null, 0, 0, null]`
fn next_final_indices_chunk(
    visited: &BooleanBuffer,
    cursor: &mut usize,
    end: usize,
    join_type: JoinType,
    batch_size: usize,
) -> (UInt64Array, UInt32Array) {
    let start = *cursor;

    if join_type == JoinType::LeftMark {
        // Every build row is emitted, so a chunk is a plain range of rows.
        let chunk_end = (start + batch_size).min(end);
        let build_indices = (start as u64..chunk_end as u64).collect::<UInt64Array>();
        let probe_indices = (start..chunk_end)
            .map(|idx| visited.value(idx).then_some(0))
            .collect::<UInt32Array>();
        *cursor = chunk_end;
        return (build_indices, probe_indices);
    }

    // `LeftSemi` emits the matched build rows; `Left`, `LeftAnti` and `Full`
    // emit the unmatched ones.
    let emit_visited = join_type == JoinType::LeftSemi;
    let mut build_indices = Vec::with_capacity(batch_size.min(end - start));
    let mut idx = start;
    while idx < end && build_indices.len() < batch_size {
        if visited.value(idx) == emit_visited {
            build_indices.push(idx as u64);
        }
        idx += 1;
    }
    *cursor = idx;

    let probe_indices = UInt32Array::new_null(build_indices.len());
    (UInt64Array::from(build_indices), probe_indices)
}

impl Stream for HashJoinStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        self.poll_next_impl(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joins::hash_join::shared_bounds::{
        PushdownStrategy, completed_partitions_for_test,
        make_partitioned_accumulator_for_test,
    };

    fn empty_build_data(partition_id: usize) -> PartitionBuildData {
        PartitionBuildData::Partitioned {
            partition_id,
            pushdown: PushdownStrategy::Empty,
            bounds: PartitionBounds::new(vec![]),
            keys_have_null: false,
            keys: None,
        }
    }

    fn partitioned_handle(acc: &Arc<SharedBuildAccumulator>) -> BuildReportHandle {
        BuildReportHandle::new(0, PartitionMode::Partitioned, Some(Arc::clone(acc)))
    }

    #[test]
    fn build_report_handle_cancels_scheduled_partition_on_drop() {
        let acc = Arc::new(make_partitioned_accumulator_for_test(2));

        {
            let mut handle = partitioned_handle(&acc);
            handle.schedule(empty_build_data(0));
            assert_eq!(handle.state(), &BuildReportState::Scheduled);
        }

        assert_eq!(completed_partitions_for_test(&acc), 1);
    }

    #[test]
    fn build_report_handle_does_not_cancel_delivered_partition_on_drop() {
        let acc = Arc::new(make_partitioned_accumulator_for_test(1));

        {
            let mut handle = partitioned_handle(&acc);
            handle.schedule(empty_build_data(0));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(matches!(handle.poll_delivery(&mut cx), Poll::Ready(Ok(()))));
            assert_eq!(handle.state(), &BuildReportState::Delivered);
        }

        assert_eq!(completed_partitions_for_test(&acc), 1);
    }

    #[test]
    fn build_report_handle_cancel_pending_is_idempotent() {
        let acc = Arc::new(make_partitioned_accumulator_for_test(2));
        let mut handle = partitioned_handle(&acc);
        handle.schedule(empty_build_data(0));

        handle.cancel_pending();
        handle.cancel_pending();

        assert_eq!(handle.state(), &BuildReportState::Canceled);
        assert_eq!(completed_partitions_for_test(&acc), 1);
    }

    #[test]
    fn build_report_handle_no_accumulator_finalizes() {
        let mut handle = BuildReportHandle::new(0, PartitionMode::Partitioned, None);

        handle.schedule(empty_build_data(0));
        handle.cancel_pending();

        assert_eq!(handle.state(), &BuildReportState::Finalized);
    }
}
