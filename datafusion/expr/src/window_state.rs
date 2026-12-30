// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Structures used to hold window function state (for implementing WindowUDFs)

use std::{collections::VecDeque, ops::Range, sync::Arc};

use crate::{WindowFrame, WindowFrameBound, WindowFrameUnits};

use arrow::compute::kernels::numeric::{add, sub};
use arrow::compute::kernels::sort::{LexicographicalComparator, SortColumn};
use arrow::{
    array::{
        Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, AsArray, PrimitiveArray,
        downcast_primitive,
    },
    compute::{SortOptions, concat, concat_batches, partition},
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion_common::{
    Result, ScalarValue, internal_datafusion_err, internal_err,
    utils::{compare_rows, get_row_at_idx, search_in_slice},
};

/// Holds the state of evaluating a window function
#[derive(Debug, Clone)]
pub struct WindowAggState {
    /// The range that we calculate the window function
    pub window_frame_range: Range<usize>,
    pub window_frame_ctx: Option<WindowFrameContext>,
    /// The index of the first row in the partition's buffered record batch
    /// whose result has not been calculated yet; equivalently, the number
    /// of buffered rows with calculated results. The next evaluation pass
    /// resumes from this index.
    pub last_calculated_index: usize,
    /// The offset of the deleted row number
    pub offset_pruned_rows: usize,
    /// Stores the results calculated by window frame
    pub out_col: ArrayRef,
    /// Keeps track of how many rows should be generated to be in sync with input record_batch
    // (For each row in the input record batch we need to generate a window result).
    pub n_row_result_missing: usize,
    /// Snapshot of [`PartitionBatchState::n_rows_received`] as of this
    /// partition's last evaluation pass
    pub n_rows_received: usize,
    /// Snapshot of [`PartitionBatchState::is_end`] as of this partition's
    /// last evaluation pass
    pub is_end: bool,
}

impl WindowAggState {
    pub fn prune_state(&mut self, n_prune: usize) {
        self.window_frame_range = Range {
            start: self.window_frame_range.start - n_prune,
            end: self.window_frame_range.end - n_prune,
        };
        self.last_calculated_index -= n_prune;
        self.offset_pruned_rows += n_prune;

        match self.window_frame_ctx.as_mut() {
            // Rows have no state do nothing
            Some(WindowFrameContext::Rows(_)) => {}
            Some(WindowFrameContext::Range { state, .. }) => {
                // Release the old ORDER BY arrays early. Replacement arrays would
                // also invalidate the cache by identity when it is next used.
                state.peer_comparator = None;
            }
            Some(WindowFrameContext::Groups { state, .. }) => {
                let mut n_group_to_del = 0;
                for (_, end_idx) in &state.group_end_indices {
                    if n_prune < *end_idx {
                        break;
                    }
                    n_group_to_del += 1;
                }
                state.group_end_indices.drain(0..n_group_to_del);
                state
                    .group_end_indices
                    .iter_mut()
                    .for_each(|(_, start_idx)| *start_idx -= n_prune);
                state.current_group_idx -= n_group_to_del;
            }
            None => {}
        }
    }

    pub fn update(
        &mut self,
        out_col: &ArrayRef,
        partition_batch_state: &PartitionBatchState,
    ) -> Result<()> {
        self.last_calculated_index += out_col.len();
        // no need to use concat if the current `out_col` is empty
        if self.out_col.is_empty() {
            self.out_col = Arc::clone(out_col);
        } else {
            self.out_col = concat(&[&self.out_col, &out_col])?;
        }
        self.n_row_result_missing =
            partition_batch_state.record_batch.num_rows() - self.last_calculated_index;
        self.n_rows_received = partition_batch_state.n_rows_received;
        self.is_end = partition_batch_state.is_end;
        Ok(())
    }

    /// Returns true when this state is fully up to date with the partition's
    /// buffered batch, meaning another evaluation pass over the partition could
    /// not produce any new results or change any state:
    ///
    /// - `last_calculated_index` has reached the end of the partition's
    ///   buffered batch, so every row of this partition that has arrived so
    ///   far already has a result.
    /// - When a partition ends, a final evaluation pass is needed to bring
    ///   derived state up to date.
    #[inline]
    pub fn is_up_to_date_with(
        &self,
        partition_batch_state: &PartitionBatchState,
    ) -> bool {
        let all_rows_have_results =
            self.last_calculated_index == partition_batch_state.record_batch.num_rows();
        if all_rows_have_results {
            debug_assert_eq!(self.n_row_result_missing, 0);
        }

        // `self.is_end` holds the flag as of the previous evaluation pass.
        let partition_just_ended = !self.is_end && partition_batch_state.is_end;
        all_rows_have_results && !partition_just_ended
    }

    /// Returns true when the partition's input is unchanged since the last
    /// evaluation pass: no new rows have arrived and the end flag has not
    /// changed.
    ///
    /// Standard (non-aggregate) window functions read nothing outside their
    /// partition, so we can skip re-evaluating them when their input hasn't
    /// changed. Aggregate window functions cannot use this test to skip
    /// evaluation, because they also consult the ORDER BY values of the most
    /// recent input row across *all* partitions.
    #[inline]
    pub fn is_input_unchanged(
        &self,
        partition_batch_state: &PartitionBatchState,
    ) -> bool {
        self.n_rows_received == partition_batch_state.n_rows_received
            && self.is_end == partition_batch_state.is_end
    }

    pub fn new(out_type: &DataType) -> Result<Self> {
        let empty_out_col = ScalarValue::try_from(out_type)?.to_array_of_size(0)?;
        Ok(Self {
            window_frame_range: Range { start: 0, end: 0 },
            window_frame_ctx: None,
            last_calculated_index: 0,
            offset_pruned_rows: 0,
            out_col: empty_out_col,
            n_row_result_missing: 0,
            n_rows_received: 0,
            is_end: false,
        })
    }
}

/// This object stores the window frame state for use in incremental calculations.
#[derive(Debug, Clone)]
pub enum WindowFrameContext {
    /// ROWS frames are inherently stateless.
    Rows(Arc<WindowFrame>),
    /// RANGE frames are stateful, they store indices specifying where the
    /// previous search left off. This amortizes the overall cost to O(n)
    /// where n denotes the row count.
    Range {
        window_frame: Arc<WindowFrame>,
        state: WindowFrameStateRange,
    },
    /// GROUPS frames are stateful, they store group boundaries and indices
    /// specifying where the previous search left off. This amortizes the
    /// overall cost to O(n) where n denotes the row count.
    Groups {
        window_frame: Arc<WindowFrame>,
        state: WindowFrameStateGroups,
    },
}

impl WindowFrameContext {
    /// Create a new state object for the given window frame.
    pub fn new(window_frame: Arc<WindowFrame>, sort_options: Vec<SortOptions>) -> Self {
        match window_frame.units {
            WindowFrameUnits::Rows => WindowFrameContext::Rows(window_frame),
            WindowFrameUnits::Range => WindowFrameContext::Range {
                window_frame,
                state: WindowFrameStateRange::new(sort_options),
            },
            WindowFrameUnits::Groups => WindowFrameContext::Groups {
                window_frame,
                state: WindowFrameStateGroups::default(),
            },
        }
    }

    /// This function calculates beginning/ending indices for the frame of the current row.
    pub fn calculate_range(
        &mut self,
        range_columns: &[ArrayRef],
        last_range: &Range<usize>,
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        match self {
            WindowFrameContext::Rows(window_frame) => {
                Self::calculate_range_rows(window_frame, length, idx)
            }
            // Sort options is used in RANGE mode calculations because the
            // ordering or position of NULLs impact range calculations and
            // comparison of rows.
            WindowFrameContext::Range {
                window_frame,
                state,
            } => state.calculate_range(
                window_frame,
                last_range,
                range_columns,
                length,
                idx,
            ),
            // Sort options is not used in GROUPS mode calculations as the
            // inequality of two rows indicates a group change, and ordering
            // or position of NULLs do not impact inequality.
            WindowFrameContext::Groups {
                window_frame,
                state,
            } => state.calculate_range(window_frame, range_columns, length, idx),
        }
    }

    /// The frames of many rows at once, in the order of `partitions`: for each row what
    /// [`Self::calculate_range`] returns, called for one row after the other with the frame of
    /// the row before.
    ///
    /// `range_columns` are the `ORDER BY` columns. Returns `None` for frames that have to be
    /// calculated row by row: those of `GROUPS`, those over `ORDER BY` columns of some types,
    /// and those where an offset leads out of the range of the type.
    pub fn calculate_ranges(
        &self,
        range_columns: &[ArrayRef],
        partitions: &[FrameRows],
    ) -> Result<Option<Vec<Range<usize>>>> {
        match self {
            WindowFrameContext::Rows(window_frame) => {
                let (start, end) = RowOffset::of_frame(window_frame)?;
                let rows = partitions.iter().map(|p| p.rows.len()).sum();
                let mut ranges = Vec::with_capacity(rows);
                for FrameRows {
                    partition, rows, ..
                } in partitions
                {
                    let (first, length) = (partition.start, partition.len());
                    ranges.extend(rows.clone().map(|row| {
                        let row = row - first;
                        first + start.from(row, length)..first + end.from(row + 1, length)
                    }));
                }
                Ok(Some(ranges))
            }
            WindowFrameContext::Range {
                window_frame,
                state,
            } => state.calculate_ranges(window_frame, range_columns, partitions),
            WindowFrameContext::Groups { .. } => Ok(None),
        }
    }

    /// This function calculates beginning/ending indices for the frame of the current row.
    fn calculate_range_rows(
        window_frame: &Arc<WindowFrame>,
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        let (start, end) = RowOffset::of_frame(window_frame)?;
        Ok(start.from(idx, length)..end.from(idx + 1, length))
    }
}

/// How far a bound of a `ROWS` frame is from the current row
#[derive(Debug, Clone, Copy)]
enum RowOffset {
    Preceding(usize),
    Following(usize),
}

impl RowOffset {
    /// The offset of the start of `frame` from the current row, and that of its end from the row
    /// after it
    fn of_frame(frame: &WindowFrame) -> Result<(Self, Self)> {
        let offset = |bound: &WindowFrameBound| match bound {
            WindowFrameBound::CurrentRow => Ok(Self::Preceding(0)),
            // `n` comes from the query and can be as large as `u64::MAX`, as if unbounded
            WindowFrameBound::Preceding(ScalarValue::UInt64(n)) => {
                Ok(Self::Preceding(n.map_or(usize::MAX, |n| n as usize)))
            }
            WindowFrameBound::Following(ScalarValue::UInt64(n)) => {
                Ok(Self::Following(n.map_or(usize::MAX, |n| n as usize)))
            }
            WindowFrameBound::Preceding(_) | WindowFrameBound::Following(_) => {
                internal_err!("Rows should be UInt64")
            }
        };
        if frame.start_bound == WindowFrameBound::Following(ScalarValue::UInt64(None)) {
            return internal_err!(
                "Frame start cannot be UNBOUNDED FOLLOWING '{frame:?}'"
            );
        }
        if frame.end_bound == WindowFrameBound::Preceding(ScalarValue::UInt64(None)) {
            return internal_err!("Frame end cannot be UNBOUNDED PRECEDING '{frame:?}'");
        }
        Ok((offset(&frame.start_bound)?, offset(&frame.end_bound)?))
    }

    /// The bound this leads to from `row` in a partition of `length` rows
    #[inline]
    fn from(self, row: usize, length: usize) -> usize {
        match self {
            Self::Preceding(n) => row.saturating_sub(n),
            Self::Following(n) => row.saturating_add(n).min(length),
        }
    }
}

/// The rows of a partition to find the frames of, with
/// [`WindowFrameContext::calculate_ranges`]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRows {
    /// The rows of the partition
    pub partition: Range<usize>,
    /// The rows to find the frames of, which are some of the partition
    pub rows: Range<usize>,
    /// The frame of the row before `rows`. An empty range at the start of the partition if
    /// there is none.
    pub last_range: Range<usize>,
}

impl FrameRows {
    /// All rows of `partition`
    pub fn whole(partition: Range<usize>) -> Self {
        Self {
            rows: partition.clone(),
            last_range: partition.start..partition.start,
            partition,
        }
    }
}

/// State for each unique partition determined according to PARTITION BY column(s)
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionBatchState {
    /// The record batch belonging to current partition
    pub record_batch: RecordBatch,
    /// Total number of rows this partition has ever received
    pub n_rows_received: usize,
    /// Flag indicating whether we have received all data for this partition
    pub is_end: bool,
    /// Number of rows emitted for this partition since the last pruning pass
    pub n_out_row: usize,
}

impl PartitionBatchState {
    pub fn new(schema: SchemaRef) -> Self {
        Self {
            record_batch: RecordBatch::new_empty(schema),
            n_rows_received: 0,
            is_end: false,
            n_out_row: 0,
        }
    }

    pub fn new_with_batch(batch: RecordBatch) -> Self {
        let n_rows_received = batch.num_rows();
        Self {
            record_batch: batch,
            n_rows_received,
            is_end: false,
            n_out_row: 0,
        }
    }

    pub fn extend(&mut self, batch: &RecordBatch) -> Result<()> {
        self.record_batch =
            concat_batches(&self.record_batch.schema(), [&self.record_batch, batch])?;
        self.n_rows_received += batch.num_rows();
        Ok(())
    }
}

/// This structure encapsulates all the state information we require as we scan
/// ranges of data while processing RANGE frames.
/// Attribute `sort_options` stores the column ordering specified by the ORDER
/// BY clause. This information is used to calculate the range.
#[derive(Debug, Default)]
pub struct WindowFrameStateRange {
    sort_options: Vec<SortOptions>,
    peer_comparator: Option<RangePeerComparator>,
}

/// Reuse comparators to avoid per-row setup work, including logical-null masks
/// that can take O(n) to build for dictionary arrays.
struct RangePeerComparator {
    columns: Vec<ArrayRef>,
    comparator: LexicographicalComparator,
}

impl RangePeerComparator {
    fn matches_columns(&self, columns: &[ArrayRef]) -> bool {
        // Sliced arrays have different row indices even when they share buffers.
        self.columns.len() == columns.len()
            && self
                .columns
                .iter()
                .zip(columns)
                .all(|(old, new)| Arc::ptr_eq(old, new))
    }
}

impl Clone for WindowFrameStateRange {
    fn clone(&self) -> Self {
        // A clone builds its own comparator when it first sees nested keys.
        Self::new(self.sort_options.clone())
    }
}

// Preserve the public WindowFrameStateRange type's existing unwind-safety traits.
// The cached Arrow arrays and comparison closures are immutable, so a comparison
// that unwinds cannot leave this cache partially updated.
impl std::panic::UnwindSafe for RangePeerComparator {}
impl std::panic::RefUnwindSafe for RangePeerComparator {}

impl std::fmt::Debug for RangePeerComparator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangePeerComparator")
            .field("num_columns", &self.columns.len())
            .finish_non_exhaustive()
    }
}

impl WindowFrameStateRange {
    /// Create a new object to store the search state.
    fn new(sort_options: Vec<SortOptions>) -> Self {
        Self {
            sort_options,
            peer_comparator: None,
        }
    }

    fn peer_boundary<const START: bool>(
        &mut self,
        range_columns: &[ArrayRef],
        idx: usize,
        mut boundary: usize,
        length: usize,
    ) -> Result<usize> {
        let cached = match &self.peer_comparator {
            Some(cached) if cached.matches_columns(range_columns) => cached,
            _ => {
                let sort_columns = range_columns
                    .iter()
                    .zip(&self.sort_options)
                    .map(|(values, options)| SortColumn {
                        values: Arc::clone(values),
                        options: Some(*options),
                    })
                    .collect::<Vec<_>>();
                self.peer_comparator.insert(RangePeerComparator {
                    columns: range_columns.to_vec(),
                    comparator: LexicographicalComparator::try_new(&sort_columns)?,
                })
            }
        };
        // ScalarValue equality can distinguish encodings of the same nested value:
        // a list with a null dictionary key and one with a key referencing null.
        while boundary < length {
            let is_peer = cached.comparator.compare(boundary, idx).is_eq();
            if is_peer == START {
                break;
            }
            boundary += 1;
        }
        Ok(boundary)
    }

    /// See [`WindowFrameContext::calculate_ranges`].
    fn calculate_ranges(
        &self,
        window_frame: &WindowFrame,
        range_columns: &[ArrayRef],
        partitions: &[FrameRows],
    ) -> Result<Option<Vec<Range<usize>>>> {
        let start = &window_frame.start_bound;
        let end = &window_frame.end_bound;
        let Some(starts) =
            self.calculate_bounds::<true>(start, range_columns, partitions)?
        else {
            return Ok(None);
        };
        let Some(ends) =
            self.calculate_bounds::<false>(end, range_columns, partitions)?
        else {
            return Ok(None);
        };
        Ok(Some(
            starts
                .into_iter()
                .zip(ends)
                .map(|(start, end)| start..end)
                .collect(),
        ))
    }

    /// Where the frames of `partitions` start, or where they end if not `SIDE`.
    fn calculate_bounds<const SIDE: bool>(
        &self,
        bound: &WindowFrameBound,
        range_columns: &[ArrayRef],
        partitions: &[FrameRows],
    ) -> Result<Option<Vec<usize>>> {
        let (delta, is_preceding) = match bound {
            WindowFrameBound::CurrentRow => (None, false),
            WindowFrameBound::Preceding(delta) => (Some(delta), true),
            WindowFrameBound::Following(delta) => (Some(delta), false),
        };
        let rows = partitions.iter().map(|p| p.rows.len()).sum();
        if delta.is_some_and(|delta| delta.is_null()) {
            let mut bounds = Vec::with_capacity(rows);
            for FrameRows {
                partition, rows, ..
            } in partitions
            {
                let bound = if SIDE { partition.start } else { partition.end };
                bounds.resize(bounds.len() + rows.len(), bound);
            }
            return Ok(Some(bounds));
        }

        // The rows in question, as a frame may hold many more.
        let (Some(first), Some(last)) = (partitions.first(), partitions.last()) else {
            return Ok(Some(vec![]));
        };
        let column = match range_columns {
            [column]
                if column.data_type().is_primitive()
                    && !matches!(column.data_type(), DataType::Interval(_)) =>
            {
                column
            }
            _ if delta.is_none() => {
                return peer_bounds::<SIDE>(range_columns, partitions);
            }
            _ => return Ok(None),
        };
        let Some(&options) = self.sort_options.first() else {
            return internal_err!("Sort options unexpectedly absent in a window frame");
        };
        let first = first.rows.start;
        let mut targets = column.slice(first, last.rows.end - first);
        if let Some(delta) = delta {
            // Row by row, what cannot be calculated ends at the edge of the partition.
            let delta = delta.to_scalar()?;
            let moved = if is_preceding == options.descending {
                add(&targets, &delta)
            } else {
                sub(&targets, &delta)
            };
            targets = match moved {
                Ok(moved) if is_comparable(moved.data_type(), column.data_type()) => {
                    moved
                }
                _ => return Ok(None),
            };
        }
        let mut bounds = Vec::with_capacity(rows);
        macro_rules! search {
            ($t:ty) => {
                search_targets::<$t, SIDE>(
                    column.as_primitive(),
                    targets.as_primitive(),
                    first,
                    options,
                    partitions,
                    &mut bounds,
                )
            };
        }
        downcast_primitive! {
            column.data_type() => (search),
            _ => return Ok(None),
        }
        Ok(Some(bounds))
    }

    /// This function calculates beginning/ending indices for the frame of the current row.
    // Argument `last_range` stores the resulting indices from the previous search. Since the indices only
    // advance forward, we start from `last_range` subsequently. Thus, the overall
    // time complexity of linear search amortizes to O(n) where n denotes the total
    // row count.
    fn calculate_range(
        &mut self,
        window_frame: &Arc<WindowFrame>,
        last_range: &Range<usize>,
        range_columns: &[ArrayRef],
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        let has_current_row = window_frame.start_bound == WindowFrameBound::CurrentRow
            || window_frame.end_bound == WindowFrameBound::CurrentRow;
        let nested_current_row = has_current_row
            && range_columns
                .iter()
                .any(|column| column.data_type().is_nested());
        let start = match window_frame.start_bound {
            WindowFrameBound::Preceding(ref n) => {
                if n.is_null() {
                    // UNBOUNDED PRECEDING
                    0
                } else {
                    self.calculate_index_of_row::<true, true>(
                        range_columns,
                        last_range,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
            WindowFrameBound::CurrentRow if nested_current_row => {
                self.peer_boundary::<true>(range_columns, idx, last_range.start, length)?
            }
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<true, true>(
                range_columns,
                last_range,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => self
                .calculate_index_of_row::<true, false>(
                    range_columns,
                    last_range,
                    idx,
                    Some(n),
                    length,
                )?,
        };
        let end = match window_frame.end_bound {
            WindowFrameBound::Preceding(ref n) => self
                .calculate_index_of_row::<false, true>(
                    range_columns,
                    last_range,
                    idx,
                    Some(n),
                    length,
                )?,
            WindowFrameBound::CurrentRow if nested_current_row => {
                // An equality scan cannot skip preceding non-peers if evaluation
                // starts partway through a partition.
                self.peer_boundary::<false>(
                    range_columns,
                    idx,
                    last_range.end.max(idx),
                    length,
                )?
            }
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<false, false>(
                range_columns,
                last_range,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => {
                if n.is_null() {
                    // UNBOUNDED FOLLOWING
                    length
                } else {
                    self.calculate_index_of_row::<false, false>(
                        range_columns,
                        last_range,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
        };
        Ok(Range { start, end })
    }

    /// This function does the heavy lifting when finding range boundaries. It is meant to be
    /// called twice, in succession, to get window frame start and end indices (with `SIDE`
    /// supplied as true and false, respectively).
    fn calculate_index_of_row<const SIDE: bool, const SEARCH_SIDE: bool>(
        &self,
        range_columns: &[ArrayRef],
        last_range: &Range<usize>,
        idx: usize,
        delta: Option<&ScalarValue>,
        length: usize,
    ) -> Result<usize> {
        let mut end_range = get_row_at_idx(range_columns, idx)?;
        let search_start = if SIDE {
            last_range.start
        } else {
            last_range.end
        };
        if let Some(delta) = delta {
            let is_descending: bool = self
                .sort_options
                .first()
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "Sort options unexpectedly absent in a window frame"
                    )
                })?
                .descending;

            // On overflow the boundary exceeds the type's range and is
            // effectively unbounded within the partition. Collapse to the
            // partition edge rather than feeding `search_in_slice` a
            // wrapped-around target: PRECEDING searches reach `search_start`,
            // FOLLOWING searches reach `length`.
            let unbounded_edge = if SEARCH_SIDE { search_start } else { length };
            // Turn the current row values into search targets in place
            for value in &mut end_range {
                if value.is_null() {
                    continue;
                }
                let target = if SEARCH_SIDE == is_descending {
                    match value.add_checked(delta) {
                        Ok(v) => v,
                        Err(_) => return Ok(unbounded_edge),
                    }
                } else if value.is_unsigned() && *value < *delta {
                    // NOTE: This gets a polymorphic zero without having long coercion code for ScalarValue.
                    //       If we decide to implement a "default" construction mechanism for ScalarValue,
                    //       change the following statement to use that.
                    value.sub(&*value)?
                } else {
                    match value.sub_checked(delta) {
                        Ok(v) => v,
                        Err(_) => return Ok(unbounded_edge),
                    }
                };
                *value = target;
            }
        }
        let compare_fn = |current: &[ScalarValue], target: &[ScalarValue]| {
            let cmp = compare_rows(current, target, &self.sort_options)?;
            Ok(if SIDE { cmp.is_lt() } else { cmp.is_le() })
        };
        search_in_slice(range_columns, &end_range, compare_fn, search_start, length)
    }
}

/// Whether values of both types compare like their native values. The arithmetic of frame bounds
/// makes decimals more precise.
fn is_comparable(left: &DataType, right: &DataType) -> bool {
    use DataType::*;
    match (left, right) {
        (Decimal32(_, left), Decimal32(_, right))
        | (Decimal64(_, left), Decimal64(_, right))
        | (Decimal128(_, left), Decimal128(_, right))
        | (Decimal256(_, left), Decimal256(_, right)) => left == right,
        _ => left == right,
    }
}

/// Appends to `bounds` where the frame of each row starts, or where it ends if not `SIDE`:
/// where the search for its target ends that began at the bound of the row before.
///
/// `targets` are those of the rows from `first_target` on.
fn search_targets<T: ArrowPrimitiveType, const SIDE: bool>(
    column: &PrimitiveArray<T>,
    targets: &PrimitiveArray<T>,
    first_target: usize,
    options: SortOptions,
    partitions: &[FrameRows],
    bounds: &mut Vec<usize>,
) {
    #[inline(always)]
    fn search<const SIDE: bool>(
        partitions: &[FrameRows],
        bounds: &mut Vec<usize>,
        is_before: impl Fn(usize, usize) -> bool,
    ) {
        for FrameRows {
            partition,
            rows,
            last_range,
        } in partitions
        {
            let mut bound = if SIDE {
                last_range.start
            } else {
                last_range.end
            };
            bounds.extend(rows.clone().map(|row| {
                while bound < partition.end && is_before(bound, row) {
                    bound += 1;
                }
                bound
            }));
        }
    }

    let values = column.values();
    let target_values = targets.values();
    let is_before = |value: T::Native, target: T::Native| {
        let (left, right) = if options.descending {
            (target, value)
        } else {
            (value, target)
        };
        if SIDE {
            left.is_lt(right)
        } else {
            left.is_le(right)
        }
    };
    if column.null_count() == 0 && targets.null_count() == 0 {
        search::<SIDE>(partitions, bounds, |row, target| {
            is_before(values[row], target_values[target - first_target])
        });
    } else {
        search::<SIDE>(partitions, bounds, |row, target| {
            let target = target - first_target;
            match (column.is_null(row), targets.is_null(target)) {
                (true, true) => !SIDE,
                (true, false) => options.nulls_first,
                (false, true) => !options.nulls_first,
                (false, false) => is_before(values[row], target_values[target]),
            }
        });
    }
}

/// The first of each row's peers, or the row after the last one if not `SIDE`. `None` if they
/// cannot be told by comparing neighbors: frames compare floats and nested values in their own
/// way.
fn peer_bounds<const SIDE: bool>(
    range_columns: &[ArrayRef],
    partitions: &[FrameRows],
) -> Result<Option<Vec<usize>>> {
    let compares_neighbors = |column: &ArrayRef| {
        use DataType::*;
        match column.data_type() {
            Boolean | Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView
            | FixedSizeBinary(_) => true,
            Interval(_) => false,
            data_type => data_type.is_primitive() && !data_type.is_floating(),
        }
    };
    let (Some(first), Some(last)) = (partitions.first(), partitions.last()) else {
        return Ok(Some(vec![]));
    };
    if range_columns.is_empty() || !range_columns.iter().all(compares_neighbors) {
        return Ok(None);
    }
    let from = if SIDE {
        first.last_range.start.min(first.rows.start)
    } else {
        first.rows.start
    };
    let columns = range_columns
        .iter()
        .map(|column| column.slice(from, last.partition.end - from))
        .collect::<Vec<_>>();
    // Rows with the same values follow each other, also from one partition to the next.
    let peers = partition(&columns)?.ranges();
    let mut peers = peers.iter().map(|p| p.start + from..p.end + from);
    let mut current = 0..0;
    let mut bounds = Vec::with_capacity(partitions.iter().map(|p| p.rows.len()).sum());
    for FrameRows {
        partition, rows, ..
    } in partitions
    {
        let mut row = rows.start;
        while row < rows.end {
            while current.end <= row {
                let Some(next) = peers.next() else {
                    return internal_err!("A row of a window without peers");
                };
                current = next;
            }
            let bound = if SIDE {
                current.start.max(partition.start)
            } else {
                current.end.min(partition.end)
            };
            let end = current.end.min(rows.end);
            bounds.resize(bounds.len() + end - row, bound);
            row = end;
        }
    }
    Ok(Some(bounds))
}

// In GROUPS mode, rows with duplicate sorting values are grouped together.
// Therefore, there must be an ORDER BY clause in the window definition to use GROUPS mode.
// The syntax is as follows:
//     GROUPS frame_start [ frame_exclusion ]
//     GROUPS BETWEEN frame_start AND frame_end [ frame_exclusion ]
// The optional frame_exclusion specifier is not yet supported.
// The frame_start and frame_end parameters allow us to specify which rows the window
// frame starts and ends with. They accept the following values:
//    - UNBOUNDED PRECEDING: Start with the first row of the partition. Possible only in frame_start.
//    - offset PRECEDING: When used in frame_start, it refers to the first row of the group
//                        that comes "offset" groups before the current group (i.e. the group
//                        containing the current row). When used in frame_end, it refers to the
//                        last row of the group that comes "offset" groups before the current group.
//    - CURRENT ROW: When used in frame_start, it refers to the first row of the group containing
//                   the current row. When used in frame_end, it refers to the last row of the group
//                   containing the current row.
//    - offset FOLLOWING: When used in frame_start, it refers to the first row of the group
//                        that comes "offset" groups after the current group (i.e. the group
//                        containing the current row). When used in frame_end, it refers to the
//                        last row of the group that comes "offset" groups after the current group.
//    - UNBOUNDED FOLLOWING: End with the last row of the partition. Possible only in frame_end.

/// This structure encapsulates all the state information we require as we
/// scan groups of data while processing window frames.
#[derive(Debug, Default, Clone)]
pub struct WindowFrameStateGroups {
    /// A tuple containing group values and the row index where the group ends.
    /// Example: [[1, 1], [1, 1], [2, 1], [2, 1], ...] would correspond to
    ///          [([1, 1], 2), ([2, 1], 4), ...].
    pub group_end_indices: VecDeque<(Vec<ScalarValue>, usize)>,
    /// The group index to which the row index belongs.
    pub current_group_idx: usize,
}

impl WindowFrameStateGroups {
    fn calculate_range(
        &mut self,
        window_frame: &Arc<WindowFrame>,
        range_columns: &[ArrayRef],
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        let start = match window_frame.start_bound {
            WindowFrameBound::Preceding(ref n) => {
                if n.is_null() {
                    // UNBOUNDED PRECEDING
                    0
                } else {
                    self.calculate_index_of_row::<true, true>(
                        range_columns,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<true, true>(
                range_columns,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => self
                .calculate_index_of_row::<true, false>(
                    range_columns,
                    idx,
                    Some(n),
                    length,
                )?,
        };
        let end = match window_frame.end_bound {
            WindowFrameBound::Preceding(ref n) => self
                .calculate_index_of_row::<false, true>(
                    range_columns,
                    idx,
                    Some(n),
                    length,
                )?,
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<false, false>(
                range_columns,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => {
                if n.is_null() {
                    // UNBOUNDED FOLLOWING
                    length
                } else {
                    self.calculate_index_of_row::<false, false>(
                        range_columns,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
        };
        Ok(Range { start, end })
    }

    /// This function does the heavy lifting when finding range boundaries. It is meant to be
    /// called twice, in succession, to get window frame start and end indices (with `SIDE`
    /// supplied as true and false, respectively). Generic argument `SEARCH_SIDE` determines
    /// the sign of `delta` (where true/false represents negative/positive respectively).
    fn calculate_index_of_row<const SIDE: bool, const SEARCH_SIDE: bool>(
        &mut self,
        range_columns: &[ArrayRef],
        idx: usize,
        delta: Option<&ScalarValue>,
        length: usize,
    ) -> Result<usize> {
        let delta = if let Some(delta) = delta {
            if let ScalarValue::UInt64(Some(value)) = delta {
                *value as usize
            } else {
                return internal_err!(
                    "Unexpectedly got a non-UInt64 value in a GROUPS mode window frame"
                );
            }
        } else {
            0
        };
        let mut group_start = 0;
        let last_group = self.group_end_indices.back_mut();
        if let Some((group_row, group_end)) = last_group {
            if *group_end < length {
                let new_group_row = get_row_at_idx(range_columns, *group_end)?;
                // If last/current group keys are the same, we extend the last group:
                if new_group_row.eq(group_row) {
                    // Update the end boundary of the group (search right boundary):
                    *group_end = search_in_slice(
                        range_columns,
                        group_row,
                        check_equality,
                        *group_end,
                        length,
                    )?;
                }
            }
            // Start searching from the last group boundary:
            group_start = *group_end;
        }

        // Advance groups until `idx` is inside a group:
        while idx >= group_start {
            let group_row = get_row_at_idx(range_columns, group_start)?;
            // Find end boundary of the group (search right boundary):
            let group_end = search_in_slice(
                range_columns,
                &group_row,
                check_equality,
                group_start,
                length,
            )?;
            self.group_end_indices.push_back((group_row, group_end));
            group_start = group_end;
        }

        // Update the group index `idx` belongs to:
        while self.current_group_idx < self.group_end_indices.len()
            && idx >= self.group_end_indices[self.current_group_idx].1
        {
            self.current_group_idx += 1;
        }

        // Find the group index of the frame boundary:
        let group_idx = if SEARCH_SIDE {
            self.current_group_idx.saturating_sub(delta)
        } else {
            self.current_group_idx + delta
        };

        // Extend `group_start_indices` until it includes at least `group_idx`:
        while self.group_end_indices.len() <= group_idx && group_start < length {
            let group_row = get_row_at_idx(range_columns, group_start)?;
            // Find end boundary of the group (search right boundary):
            let group_end = search_in_slice(
                range_columns,
                &group_row,
                check_equality,
                group_start,
                length,
            )?;
            self.group_end_indices.push_back((group_row, group_end));
            group_start = group_end;
        }

        // Calculate index of the group boundary:
        Ok(match (SIDE, SEARCH_SIDE) {
            // Window frame start:
            (true, _) => {
                let group_idx = std::cmp::min(group_idx, self.group_end_indices.len());
                if group_idx > 0 {
                    // Normally, start at the boundary of the previous group.
                    self.group_end_indices[group_idx - 1].1
                } else {
                    // If previous group is out of the table, start at zero.
                    0
                }
            }
            // Window frame end, PRECEDING n
            (false, true) => {
                if self.current_group_idx >= delta {
                    let group_idx = self.current_group_idx - delta;
                    self.group_end_indices[group_idx].1
                } else {
                    // Group is out of the table, therefore end at zero.
                    0
                }
            }
            // Window frame end, FOLLOWING n
            (false, false) => {
                let group_idx = std::cmp::min(
                    self.current_group_idx + delta,
                    self.group_end_indices.len() - 1,
                );
                self.group_end_indices[group_idx].1
            }
        })
    }
}

fn check_equality(current: &[ScalarValue], target: &[ScalarValue]) -> Result<bool> {
    Ok(current == target)
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::{Float64Array, UInt64Array};
    use arrow::datatypes::{Field, Schema};

    /// Frames of many rows at once against those of one row after the other.
    #[test]
    fn frames_of_many_rows_match_those_of_each_row() -> Result<()> {
        use WindowFrameBound::{CurrentRow, Following, Preceding};
        use arrow::array::{
            Date32Array, Decimal128Array, Int64Array, StringArray, TimestampSecondArray,
        };
        use arrow::compute::{SortColumn, lexsort_to_indices, partition, take};

        let mut seed = 11u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let rows = 400;
        // Partition keys, and values with nulls and ties that are up to 60 apart
        let keys: ArrayRef = Arc::new(
            (0..rows)
                .map(|_| Some(next(12) as i64))
                .collect::<Int64Array>(),
        );
        let mut ints = || -> Vec<Option<i64>> {
            (0..rows)
                .map(|_| (next(9) != 0).then(|| next(60) as i64 - 20))
                .collect()
        };
        let floats = [-0.0, 0.0, f64::NAN, f64::INFINITY, -7.5];
        let days = |days| ScalarValue::new_interval_mdn(0, days, 0);
        let (values, more_values, no_nulls) = (ints(), ints(), ints());
        let int = |x| ScalarValue::Int64(Some(x));
        let decimal = |x| ScalarValue::Decimal128(Some(x), 10, 2);
        // The columns to order by, and offsets of RANGE frames
        let cases: Vec<(Vec<ArrayRef>, Vec<ScalarValue>)> = vec![
            (
                vec![Arc::new(Int64Array::from(values.clone()))],
                vec![int(0), int(7), int(i64::MAX)],
            ),
            (
                vec![Arc::new(
                    no_nulls
                        .iter()
                        .map(|x| Some(x.unwrap_or(3)))
                        .collect::<Int64Array>(),
                )],
                vec![int(2)],
            ),
            (
                vec![Arc::new(
                    values
                        .iter()
                        .map(|x| x.map(|x| (x + 20) as u64))
                        .collect::<UInt64Array>(),
                )],
                vec![ScalarValue::UInt64(Some(5))],
            ),
            (
                vec![Arc::new(
                    values
                        .iter()
                        .map(|x| {
                            x.map(|x| match x {
                                0..5 => floats[x as usize],
                                x => x as f64 * 0.5,
                            })
                        })
                        .collect::<Float64Array>(),
                )],
                vec![ScalarValue::Float64(Some(2.5))],
            ),
            (
                vec![Arc::new(
                    values
                        .iter()
                        .map(|x| x.map(i128::from))
                        .collect::<Decimal128Array>()
                        .with_precision_and_scale(10, 2)?,
                )],
                vec![decimal(4), decimal(0)],
            ),
            (
                vec![Arc::new(
                    values
                        .iter()
                        .map(|x| x.map(|x| x as i32))
                        .collect::<Date32Array>(),
                )],
                vec![days(3)],
            ),
            (
                vec![Arc::new(
                    values
                        .iter()
                        .map(|x| x.map(|x| x * 86_400))
                        .collect::<TimestampSecondArray>(),
                )],
                vec![days(3), ScalarValue::new_interval_mdn(1, 0, 0)],
            ),
            (
                vec![Arc::new(
                    values
                        .iter()
                        .map(|x| x.map(|x| format!("{x}")))
                        .collect::<StringArray>(),
                )],
                vec![],
            ),
            (
                vec![
                    Arc::new(
                        values
                            .iter()
                            .map(|x| x.map(|x| x / 10))
                            .collect::<Int64Array>(),
                    ),
                    Arc::new(Int64Array::from(more_values.clone())),
                ],
                vec![],
            ),
        ];

        let mut compared = 0;
        for (columns, offsets) in cases {
            for (descending, nulls_first) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let options = SortOptions {
                    descending,
                    nulls_first,
                };
                let mut sort_columns = vec![SortColumn {
                    values: Arc::clone(&keys),
                    options: None,
                }];
                sort_columns.extend(columns.iter().map(|column| SortColumn {
                    values: Arc::clone(column),
                    options: Some(options),
                }));
                let order = lexsort_to_indices(&sort_columns, None)?;
                let columns = columns
                    .iter()
                    .map(|column| take(column, &order, None))
                    .collect::<Result<Vec<_>, _>>()?;
                let partitions = partition(&[take(&keys, &order, None)?])?.ranges();

                let null = offsets.first().map_or(ScalarValue::Null, |offset| {
                    ScalarValue::try_from(offset.data_type()).unwrap()
                });
                let mut starts = vec![Preceding(null.clone()), CurrentRow];
                let mut ends = vec![CurrentRow, Following(null)];
                for offset in &offsets {
                    for bounds in [&mut starts, &mut ends] {
                        bounds.push(Preceding(offset.clone()));
                        bounds.push(Following(offset.clone()));
                    }
                }
                let range_frames = starts
                    .iter()
                    .flat_map(|start| ends.iter().map(move |end| (start, end)))
                    .map(|(start, end)| (WindowFrameUnits::Range, start, end));
                let unsigned = |x| ScalarValue::UInt64(Some(x));
                let (some, more) = (Preceding(unsigned(4)), Following(unsigned(2)));
                let row_frames = [
                    (WindowFrameUnits::Rows, &some, &CurrentRow),
                    (WindowFrameUnits::Rows, &some, &more),
                    (WindowFrameUnits::Rows, &more, &more),
                    (WindowFrameUnits::Rows, &some, &some),
                ];
                for (units, start, end) in range_frames.chain(row_frames) {
                    let frame =
                        WindowFrame::new_bounds(units, start.clone(), end.clone());
                    let new_context = || {
                        WindowFrameContext::new(
                            Arc::new(frame.clone()),
                            vec![options; columns.len()],
                        )
                    };
                    let mut expected: Vec<Range<usize>> = vec![];
                    for rows in &partitions {
                        let columns = columns
                            .iter()
                            .map(|column| column.slice(rows.start, rows.len()))
                            .collect::<Vec<_>>();
                        let mut context = new_context();
                        let mut last = 0..0;
                        for idx in 0..rows.len() {
                            last = context.calculate_range(
                                &columns,
                                &last,
                                rows.len(),
                                idx,
                            )?;
                            expected.push(rows.start + last.start..rows.start + last.end);
                        }
                    }
                    let context = new_context();
                    let all = partitions
                        .iter()
                        .cloned()
                        .map(FrameRows::whole)
                        .collect::<Vec<_>>();
                    let label =
                        format!("{:?} {options:?} {frame}", columns[0].data_type());
                    let Some(actual) = context.calculate_ranges(&columns, &all)? else {
                        continue;
                    };
                    assert_eq!(actual, expected, "{label}");
                    // The later rows of each partition, on their own
                    for rows in &partitions {
                        let middle = rows.start + rows.len() / 2;
                        if middle == rows.start {
                            continue;
                        }
                        let some_rows = FrameRows {
                            partition: rows.clone(),
                            rows: middle..rows.end,
                            last_range: expected[middle - 1].clone(),
                        };
                        assert_eq!(
                            context.calculate_ranges(&columns, &[some_rows])?.unwrap(),
                            expected[middle..rows.end],
                            "{label} from {middle}"
                        );
                    }
                    compared += 1;
                }
            }
        }
        // All but those whose offsets lead out of the type
        assert!(compared > 400, "{compared}");
        Ok(())
    }

    #[test]
    fn nested_range_peers_across_cloning_and_pruning() -> Result<()> {
        use arrow::array::ListArray;
        use arrow::datatypes::Int64Type;

        fn assert_unwind_safe<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
        assert_unwind_safe::<WindowFrameStateRange>();

        let frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Range,
            WindowFrameBound::CurrentRow,
            WindowFrameBound::CurrentRow,
        ));
        let columns: [ArrayRef; 1] =
            [Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
                [1, 1, 2, 2].into_iter().map(|v| Some(vec![Some(v)])),
            ))];
        let mut range = WindowFrameStateRange::new(vec![SortOptions::default()]);
        assert_eq!(
            range.calculate_range(&frame, &(0..0), &columns, 4, 0)?,
            0..2
        );
        assert_eq!(
            range
                .clone()
                .calculate_range(&frame, &(0..2), &columns, 4, 1)?,
            0..2
        );

        let columns = [columns[0].slice(1, 3)];
        assert_eq!(
            range.calculate_range(&frame, &(0..0), &columns, 3, 0)?,
            0..1
        );
        let retained = Arc::downgrade(&columns[0]);
        let mut state = WindowAggState::new(&DataType::Int64)?;
        state.window_frame_range =
            range.calculate_range(&frame, &(0..1), &columns, 3, 1)?;
        assert_eq!(state.window_frame_range, 1..3);
        state.last_calculated_index = 1;
        state.window_frame_ctx = Some(WindowFrameContext::Range {
            window_frame: frame,
            state: range,
        });
        let pruned = [columns[0].slice(1, 2)];
        drop(columns);
        assert!(retained.upgrade().is_some());
        state.prune_state(1);
        assert!(retained.upgrade().is_none());
        assert_eq!(
            state.window_frame_ctx.as_mut().unwrap().calculate_range(
                &pruned,
                &state.window_frame_range,
                2,
                0,
            )?,
            0..2
        );
        Ok(())
    }

    #[test]
    fn range_peers_compare_nested_dictionary_nulls_logically() -> Result<()> {
        use arrow::array::{DictionaryArray, Int8Array, Int32Array, ListArray};
        use arrow::buffer::OffsetBuffer;
        use arrow::datatypes::Int8Type;

        // Both lists contain NULL: one dictionary key is null, the other
        // references a null value. ScalarValue equality distinguishes them.
        let values: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![None, Some(0)]),
            Arc::new(Int32Array::from(vec![None])),
        )?);
        let columns: [ArrayRef; 1] = [Arc::new(ListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 1]),
            values,
            None,
        ))];
        let frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Range,
            WindowFrameBound::CurrentRow,
            WindowFrameBound::CurrentRow,
        ));
        let mut state = WindowFrameContext::new(frame, vec![SortOptions::default()]);
        let mut range = 0..0;
        for idx in 0..2 {
            range = state.calculate_range(&columns, &range, 2, idx)?;
            assert_eq!(range, 0..2);
        }
        Ok(())
    }

    fn get_test_data() -> (Vec<ArrayRef>, Vec<SortOptions>) {
        let range_columns: Vec<ArrayRef> = vec![Arc::new(Float64Array::from(vec![
            5.0, 7.0, 8.0, 8.0, 9., 10., 10., 10., 11.,
        ]))];
        let sort_options = vec![SortOptions {
            descending: false,
            nulls_first: false,
        }];

        (range_columns, sort_options)
    }

    #[test]
    fn test_is_input_unchanged() -> Result<()> {
        let schema =
            Arc::new(Schema::new(vec![Field::new("ts", DataType::UInt64, false)]));
        let batch = |values: &[u64]| -> Result<RecordBatch> {
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(UInt64Array::from(values.to_vec()))],
            )?)
        };
        let results = |n: usize| ScalarValue::UInt64(Some(0)).to_array_of_size(n);

        let mut partition = PartitionBatchState::new_with_batch(batch(&[1, 2, 3])?);
        assert_eq!(partition.n_rows_received, 3);

        // A freshly created state has seen none of the partition's rows, so
        // it must not report the input as unchanged.
        let mut state = WindowAggState::new(&DataType::UInt64)?;
        assert!(!state.is_input_unchanged(&partition));

        // After an evaluation pass (here producing results for two of the
        // three rows), the state has seen the partition's current input.
        state.update(&results(2)?, &partition)?;
        assert!(state.is_input_unchanged(&partition));

        // New rows must be detected...
        partition.extend(&batch(&[4])?)?;
        assert_eq!(partition.n_rows_received, 4);
        assert!(!state.is_input_unchanged(&partition));
        // ...until the next evaluation pass catches up again.
        state.update(&results(2)?, &partition)?;
        assert!(state.is_input_unchanged(&partition));

        // Pruning rows whose results are already calculated shrinks the
        // buffer but not the received-row count, so it must not make the
        // input appear changed.
        let n_prune = 2;
        let batch_ref = &partition.record_batch;
        partition.record_batch = batch_ref.slice(n_prune, batch_ref.num_rows() - n_prune);
        // An evaluator would have advanced the frame at least past the
        // pruned rows; prune_state requires this.
        state.window_frame_range = n_prune..n_prune;
        state.prune_state(n_prune);
        assert_eq!(partition.n_rows_received, 4);
        assert!(state.is_input_unchanged(&partition));

        // The end-of-partition transition must trigger one final pass, even
        // though no rows arrived.
        partition.is_end = true;
        assert!(!state.is_input_unchanged(&partition));
        state.update(&results(0)?, &partition)?;
        assert!(state.is_input_unchanged(&partition));

        Ok(())
    }

    fn assert_group_ranges(
        window_frame: &Arc<WindowFrame>,
        expected_results: Vec<(Range<usize>, usize)>,
    ) -> Result<()> {
        let mut window_frame_groups = WindowFrameStateGroups::default();
        let (range_columns, _) = get_test_data();
        let n_row = range_columns[0].len();
        for (idx, (expected_range, expected_group_idx)) in
            expected_results.into_iter().enumerate()
        {
            let range = window_frame_groups.calculate_range(
                window_frame,
                &range_columns,
                n_row,
                idx,
            )?;
            assert_eq!(range, expected_range);
            assert_eq!(window_frame_groups.current_group_idx, expected_group_idx);
        }
        Ok(())
    }

    fn assert_frame_ranges(
        window_frame: &Arc<WindowFrame>,
        expected_results: Vec<Range<usize>>,
    ) -> Result<()> {
        let mut window_frame_context =
            WindowFrameContext::new(Arc::clone(window_frame), vec![]);
        let (range_columns, _) = get_test_data();
        let n_row = range_columns[0].len();
        let mut last_range = Range { start: 0, end: 0 };
        for (idx, expected_range) in expected_results.into_iter().enumerate() {
            let range = window_frame_context.calculate_range(
                &range_columns,
                &last_range,
                n_row,
                idx,
            )?;
            assert_eq!(range, expected_range);
            last_range = range;
        }
        Ok(())
    }

    #[test]
    fn test_default_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new(None));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
            ],
        )?;

        assert_frame_ranges(
            &window_frame,
            vec![
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
            ],
        )?;

        Ok(())
    }

    #[test]
    fn test_unordered_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new(Some(false)));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 1 }, 0),
                (Range { start: 0, end: 2 }, 1),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 5 }, 3),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 9 }, 5),
            ],
        )?;

        assert_frame_ranges(
            &window_frame,
            vec![
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
            ],
        )?;

        Ok(())
    }

    #[test]
    fn test_ordered_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new(Some(true)));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 1 }, 0),
                (Range { start: 0, end: 2 }, 1),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 5 }, 3),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 9 }, 5),
            ],
        )?;

        assert_frame_ranges(
            &window_frame,
            vec![
                Range { start: 0, end: 1 },
                Range { start: 0, end: 2 },
                Range { start: 0, end: 3 },
                Range { start: 0, end: 4 },
                Range { start: 0, end: 5 },
                Range { start: 0, end: 6 },
                Range { start: 0, end: 7 },
                Range { start: 0, end: 8 },
                Range { start: 0, end: 9 },
            ],
        )?;

        Ok(())
    }

    #[test]
    fn test_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Groups,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
            WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
        ));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 2 }, 0),
                (Range { start: 0, end: 4 }, 1),
                (Range { start: 1, end: 5 }, 2),
                (Range { start: 1, end: 5 }, 2),
                (Range { start: 2, end: 8 }, 3),
                (Range { start: 4, end: 9 }, 4),
                (Range { start: 4, end: 9 }, 4),
                (Range { start: 4, end: 9 }, 4),
                (Range { start: 5, end: 9 }, 5),
            ],
        )
    }

    #[test]
    fn test_window_frame_group_boundaries_both_following() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Groups,
            WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
            WindowFrameBound::Following(ScalarValue::UInt64(Some(2))),
        ));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range::<usize> { start: 1, end: 4 }, 0),
                (Range::<usize> { start: 2, end: 5 }, 1),
                (Range::<usize> { start: 4, end: 8 }, 2),
                (Range::<usize> { start: 4, end: 8 }, 2),
                (Range::<usize> { start: 5, end: 9 }, 3),
                (Range::<usize> { start: 8, end: 9 }, 4),
                (Range::<usize> { start: 8, end: 9 }, 4),
                (Range::<usize> { start: 8, end: 9 }, 4),
                (Range::<usize> { start: 9, end: 9 }, 5),
            ],
        )
    }

    #[test]
    fn test_window_frame_group_boundaries_both_preceding() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Groups,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(2))),
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
        ));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range::<usize> { start: 0, end: 0 }, 0),
                (Range::<usize> { start: 0, end: 1 }, 1),
                (Range::<usize> { start: 0, end: 2 }, 2),
                (Range::<usize> { start: 0, end: 2 }, 2),
                (Range::<usize> { start: 1, end: 4 }, 3),
                (Range::<usize> { start: 2, end: 5 }, 4),
                (Range::<usize> { start: 2, end: 5 }, 4),
                (Range::<usize> { start: 2, end: 5 }, 4),
                (Range::<usize> { start: 4, end: 8 }, 5),
            ],
        )
    }
}
