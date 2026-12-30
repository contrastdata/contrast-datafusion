// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::cmp::Ordering;
use std::fmt::Debug;

use arrow::array::{
    Array, ArrowPrimitiveType, GenericByteArray, GenericByteViewArray, OffsetSizeTrait,
    PrimitiveArray, StringViewArray, types::ByteArrayType,
};
use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow::compute::SortOptions;
use arrow::datatypes::ArrowNativeTypeOp;
use datafusion_execution::memory_pool::MemoryReservation;

use crate::sorts::row_code::{RowCode, SharedRows};

/// A comparable collection of values for use with [`Cursor`]
///
/// This is a trait as there are several specialized implementations, such as for
/// single columns or for normalized multi column keys ([`RowValues`])
pub trait CursorValues: Debug + Sync + Send {
    /// An owned copy of a single value, decoupled from any buffer that this
    /// `CursorValues` holds (e.g. a shared `Buffer`/`Rows`).
    type SingleRowValue: Send + Sync + Unpin;

    /// What the merge keeps of a row to compare it without a cursor, or `()`.
    type Code: MergeCode;

    fn len(&self) -> usize;

    /// Returns true if `l[l_idx] == r[r_idx]`
    fn eq(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> bool;

    /// Returns true if `row[idx] == row[idx - 1]`
    /// Given `idx` should be greater than 0
    fn eq_to_previous(cursor: &Self, idx: usize) -> bool;

    /// Returns comparison of `l[l_idx]` and `r[r_idx]`
    fn compare(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> Ordering;

    /// The code of the row at `idx` for the row before it, which may be the last
    /// one of the values before these.
    #[inline(always)]
    fn code(&self, idx: usize) -> Self::Code {
        let _ = idx;
        Self::Code::EQUAL
    }

    /// Compares `l[l_idx]` and `r[r_idx]` if [`MergeCode::compare`] cannot tell,
    /// as both have the code `code`. Returns the code of the greater one for the
    /// lesser one, too.
    #[inline(always)]
    fn compare_same_code(
        l: &Self,
        l_idx: usize,
        r: &Self,
        r_idx: usize,
        code: Self::Code,
    ) -> (Ordering, Self::Code) {
        let _ = code;
        (Self::compare(l, l_idx, r, r_idx), Self::Code::EQUAL)
    }

    /// Extract an owned copy of the value at `idx`.
    fn get_value(&self, idx: usize) -> Self::SingleRowValue;

    /// Returns true if `l[l_idx] == r`, where `r` was previously extracted
    /// via [`Self::get_value`].
    fn eq_to_single_row_value(l: &Self, l_idx: usize, r: &Self::SingleRowValue) -> bool;

    /// Notifies the values that the owning [`Cursor`] moved to `offset` (always
    /// `< len()`), so caching implementations can refresh the value(s) read by
    /// the hot comparisons. Default no-op (e.g. byte/row cursors don't benefit).
    #[inline]
    fn set_offset(&mut self, offset: usize) {
        let _ = offset;
    }
}

/// What a merge keeps of a row next to the number of its input.
///
/// It tells how the row compares to an earlier one, which is the same for all rows
/// that the merge compares with each other.
pub trait MergeCode: Copy + Debug + Send + Sync + Unpin {
    /// The code of a row that is equal to the earlier one.
    const EQUAL: Self;

    /// The code of an input without more rows, which comes after all others.
    const FINISHED: Self;

    /// How two rows compare, if their codes tell. The order of two inputs without
    /// more rows does not matter, but it is not `Equal`.
    fn compare(self, other: Self) -> Option<Ordering>;
}

/// Leaves all comparisons to the cursors.
impl MergeCode for () {
    const EQUAL: Self = ();
    const FINISHED: Self = ();

    #[inline(always)]
    fn compare(self, _: Self) -> Option<Ordering> {
        None
    }
}

/// A comparable cursor, used by sort operations
///
/// A `Cursor` is a pointer into a collection of rows, stored in
/// [`CursorValues`]
///
/// ```text
///
/// ┌───────────────────────┐
/// │                       │           ┌──────────────────────┐
/// │ ┌─────────┐ ┌─────┐   │    ─ ─ ─ ─│      Cursor<T>       │
/// │ │    1    │ │  A  │   │   │       └──────────────────────┘
/// │ ├─────────┤ ├─────┤   │
/// │ │    2    │ │  A  │◀─ ┼ ─ ┘          Cursor<T> tracks an
/// │ └─────────┘ └─────┘   │                offset within a
/// │     ...       ...     │                  CursorValues
/// │                       │
/// │ ┌─────────┐ ┌─────┐   │
/// │ │    3    │ │  E  │   │
/// │ └─────────┘ └─────┘   │
/// │                       │
/// │     CursorValues      │
/// └───────────────────────┘
/// ```
///
/// Store logical rows using one of several  formats, with specialized
/// implementations depending on the column types
#[derive(Debug)]
pub struct Cursor<T: CursorValues> {
    offset: usize,
    values: T,
}

impl<T: CursorValues> Cursor<T> {
    /// Create a [`Cursor`] from the given [`CursorValues`]
    pub fn new(values: T) -> Self {
        Self { offset: 0, values }
    }

    /// Returns true if there are no more rows in this cursor
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.offset == self.values.len()
    }

    /// Advance the cursor, returning the previous row index
    #[inline]
    pub fn advance(&mut self) -> usize {
        let t = self.offset;
        self.offset += 1;
        // Refresh the cache for the new position. The guard keeps `set_offset`
        // in bounds; a finished cursor's stale cache is never read (it is taken
        // before the next comparison).
        if self.offset < self.values.len() {
            self.values.set_offset(self.offset);
        }
        t
    }

    /// The code of the current row for the one before it.
    #[inline(always)]
    pub fn code(&self) -> T::Code {
        self.values.code(self.offset)
    }

    /// See [`CursorValues::compare_same_code`].
    #[inline(always)]
    pub fn compare_same_code(&self, other: &Self, code: T::Code) -> (Ordering, T::Code) {
        T::compare_same_code(&self.values, self.offset, &other.values, other.offset, code)
    }

    pub fn is_eq_to_prev_one(&self, prev_value: Option<&T::SingleRowValue>) -> bool {
        if self.offset > 0 {
            self.is_eq_to_prev_row()
        } else if let Some(prev_value) = prev_value {
            T::eq_to_single_row_value(&self.values, self.offset, prev_value)
        } else {
            false
        }
    }

    /// Extract an owned copy of the last row in this cursor, decoupled from
    /// any buffer the cursor's [`CursorValues`] holds. Used to remember a
    /// partition's last row across a batch boundary without keeping the
    /// whole exhausted batch's memory alive (see [`Self::is_eq_to_prev_one`]).
    pub fn last_value(&self) -> T::SingleRowValue {
        self.values.get_value(self.values.len() - 1)
    }
}

impl<T: CursorValues> PartialEq for Cursor<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        T::eq(&self.values, self.offset, &other.values, other.offset)
    }
}

impl<T: CursorValues> Cursor<T> {
    fn is_eq_to_prev_row(&self) -> bool {
        T::eq_to_previous(&self.values, self.offset)
    }
}

impl<T: CursorValues> Eq for Cursor<T> {}

impl<T: CursorValues> PartialOrd for Cursor<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: CursorValues> Ord for Cursor<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        T::compare(&self.values, self.offset, &other.values, other.offset)
    }
}

/// Implements [`CursorValues`] for rows in the row format
///
/// Used for sorting when there are multiple columns in the sort key. The merge
/// compares the [`RowCode`]s of rows, and reads the rows themselves only if these
/// are the same.
#[derive(Debug)]
pub struct RowValues {
    rows: SharedRows,

    /// Tracks for the memory used by in the `rows` of this
    /// cursor. Freed on drop
    _reservation: MemoryReservation,
}

impl RowValues {
    /// Create a new [`RowValues`] from `rows` and a `reservation`
    /// that tracks its memory. There must be at least one row
    ///
    /// The reservation must cover exactly `rows.size()` bytes, or be empty when
    /// the caller accounts for `rows` elsewhere for its whole lifetime.
    ///
    /// Panics if the reservation is neither of those, or if `rows` is empty.
    pub(super) fn new(rows: SharedRows, reservation: MemoryReservation) -> Self {
        assert!(
            reservation.size() == 0 || reservation.size() == rows.size(),
            "memory reservation mismatch"
        );
        assert!(rows.num_rows() > 0);
        Self {
            rows,
            _reservation: reservation,
        }
    }
}

impl CursorValues for RowValues {
    type SingleRowValue = Box<[u8]>;
    type Code = RowCode;

    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.num_rows()
    }

    fn eq(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> bool {
        l.rows.row(l_idx) == r.rows.row(r_idx)
    }

    #[inline(always)]
    fn eq_to_previous(cursor: &Self, idx: usize) -> bool {
        assert!(idx > 0);
        cursor.rows.code(idx) == RowCode::EQUAL
    }

    fn compare(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> Ordering {
        l.rows.row(l_idx).cmp(r.rows.row(r_idx))
    }

    #[inline(always)]
    fn code(&self, idx: usize) -> RowCode {
        self.rows.code(idx)
    }

    // Seldom needed, so it stays out of the merge's loop.
    #[inline(never)]
    fn compare_same_code(
        l: &Self,
        l_idx: usize,
        r: &Self,
        r_idx: usize,
        code: RowCode,
    ) -> (Ordering, RowCode) {
        code.compare_rows(l.rows.row(l_idx), r.rows.row(r_idx))
    }

    fn get_value(&self, idx: usize) -> Box<[u8]> {
        self.rows.row(idx).into()
    }

    fn eq_to_single_row_value(l: &Self, l_idx: usize, r: &Box<[u8]>) -> bool {
        l.rows.row(l_idx) == r.as_ref()
    }
}

/// An [`Array`] that can be converted into [`CursorValues`]
pub trait CursorArray: Array + 'static {
    type Values: CursorValues;

    fn values(&self) -> Self::Values;
}

impl<T: ArrowPrimitiveType> CursorArray for PrimitiveArray<T>
where
    T::Native: Unpin,
{
    type Values = PrimitiveValues<T::Native>;

    fn values(&self) -> Self::Values {
        PrimitiveValues::new(self.values().clone())
    }
}

/// [`CursorValues`] for a primitive column.
///
/// Caches the value at the current (and previous) offset, refreshed once per
/// [`Cursor::advance`] via [`CursorValues::set_offset`], so the hot loser-tree
/// comparisons read a cached field instead of indexing the buffer each time.
#[derive(Debug)]
pub struct PrimitiveValues<T: ArrowNativeTypeOp> {
    values: ScalarBuffer<T>,
    /// Cached `values[offset]`.
    current: T,
    /// Cached `values[offset - 1]` (read by `eq_to_previous`, only past offset 0).
    previous: T,
    /// Current offset; used only to `debug_assert!` the cache is read in sync.
    offset: usize,
}

impl<T: ArrowNativeTypeOp> PrimitiveValues<T> {
    fn new(values: ScalarBuffer<T>) -> Self {
        // Non-empty in practice; `unwrap_or_default` just avoids a panic.
        let first = values.first().copied().unwrap_or_default();
        Self {
            values,
            current: first,
            previous: first,
            offset: 0,
        }
    }
}

impl<T: ArrowNativeTypeOp + Unpin> CursorValues for PrimitiveValues<T> {
    // Already `Copy`, so no buffer is retained by holding one.
    type SingleRowValue = T;
    type Code = ();

    #[inline(always)]
    fn len(&self) -> usize {
        self.values.len()
    }

    #[inline(always)]
    fn eq(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> bool {
        // Arbitrary indices (cross-batch comparison), so index directly.
        l.values[l_idx].is_eq(r.values[r_idx])
    }

    #[inline(always)]
    fn eq_to_previous(cursor: &Self, idx: usize) -> bool {
        assert!(idx > 0);
        debug_assert_eq!(idx, cursor.offset);
        cursor.current.is_eq(cursor.previous)
    }

    #[inline(always)]
    fn compare(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> Ordering {
        debug_assert_eq!(l_idx, l.offset);
        debug_assert_eq!(r_idx, r.offset);
        l.current.compare(r.current)
    }

    #[inline(always)]
    fn set_offset(&mut self, offset: usize) {
        // The caller (`Cursor::advance`) guarantees `offset < len`; inlined, that
        // guard dominates the index below so its bounds check is elided — the
        // length is checked once per row, not per comparison. The old `current`
        // is `values[offset - 1]`, so it becomes `previous`.
        self.previous = self.current;
        self.current = self.values[offset];
        self.offset = offset;
    }

    #[inline(always)]
    fn get_value(&self, idx: usize) -> T {
        self.values[idx]
    }

    #[inline(always)]
    fn eq_to_single_row_value(l: &Self, l_idx: usize, r: &T) -> bool {
        l.values[l_idx].is_eq(*r)
    }
}

#[derive(Debug)]
pub struct ByteArrayValues<T: OffsetSizeTrait> {
    offsets: OffsetBuffer<T>,
    values: Buffer,
}

impl<T: OffsetSizeTrait> ByteArrayValues<T> {
    #[inline]
    fn value(&self, idx: usize) -> &[u8] {
        assert!(idx < self.len());
        // Safety: offsets are valid and checked bounds above
        unsafe {
            let start = self.offsets.get_unchecked(idx).as_usize();
            let end = self.offsets.get_unchecked(idx + 1).as_usize();
            self.values.get_unchecked(start..end)
        }
    }
}

impl<T: OffsetSizeTrait> CursorValues for ByteArrayValues<T> {
    type SingleRowValue = Box<[u8]>;
    type Code = ();

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    fn eq(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> bool {
        l.value(l_idx) == r.value(r_idx)
    }

    #[inline]
    fn eq_to_previous(cursor: &Self, idx: usize) -> bool {
        assert!(idx > 0);
        cursor.value(idx) == cursor.value(idx - 1)
    }

    #[inline]
    fn compare(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> Ordering {
        l.value(l_idx).cmp(r.value(r_idx))
    }

    fn get_value(&self, idx: usize) -> Box<[u8]> {
        self.value(idx).into()
    }

    fn eq_to_single_row_value(l: &Self, l_idx: usize, r: &Box<[u8]>) -> bool {
        l.value(l_idx) == r.as_ref()
    }
}

impl<T: ByteArrayType> CursorArray for GenericByteArray<T> {
    type Values = ByteArrayValues<T::Offset>;

    fn values(&self) -> Self::Values {
        ByteArrayValues {
            offsets: self.offsets().clone(),
            values: self.values().clone(),
        }
    }
}

impl CursorArray for StringViewArray {
    type Values = StringViewArray;
    fn values(&self) -> Self {
        self.gc()
    }
}

impl CursorValues for StringViewArray {
    type SingleRowValue = Box<[u8]>;
    type Code = ();

    fn len(&self) -> usize {
        self.views().len()
    }

    #[inline(always)]
    fn eq(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> bool {
        // SAFETY: Both l_idx and r_idx are guaranteed to be within bounds,
        // and any null-checks are handled in the outer layers.
        // Fast path: Compare the lengths before full byte comparison.
        let l_view = unsafe { l.views().get_unchecked(l_idx) };
        let r_view = unsafe { r.views().get_unchecked(r_idx) };

        if l.data_buffers().is_empty() && r.data_buffers().is_empty() {
            return l_view == r_view;
        }

        let l_len = *l_view as u32;
        let r_len = *r_view as u32;
        if l_len != r_len {
            return false;
        }

        unsafe { GenericByteViewArray::compare_unchecked(l, l_idx, r, r_idx).is_eq() }
    }

    #[inline(always)]
    fn eq_to_previous(cursor: &Self, idx: usize) -> bool {
        // SAFETY: The caller guarantees that idx > 0 and the indices are valid.
        // Already checked it in is_eq_to_prev_one function
        // Fast path: Compare the lengths of the current and previous views.
        let l_view = unsafe { cursor.views().get_unchecked(idx) };
        let r_view = unsafe { cursor.views().get_unchecked(idx - 1) };
        if cursor.data_buffers().is_empty() {
            return l_view == r_view;
        }

        let l_len = *l_view as u32;
        let r_len = *r_view as u32;

        if l_len != r_len {
            return false;
        }

        unsafe {
            GenericByteViewArray::compare_unchecked(cursor, idx, cursor, idx - 1).is_eq()
        }
    }

    #[inline(always)]
    fn compare(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> Ordering {
        // SAFETY: Prior assertions guarantee that l_idx and r_idx are valid indices.
        // Null-checks are assumed to have been handled in the wrapper (e.g., ArrayValues).
        // And the bound is checked in is_finished, it is safe to call get_unchecked
        if l.data_buffers().is_empty() && r.data_buffers().is_empty() {
            let l_view = unsafe { l.views().get_unchecked(l_idx) };
            let r_view = unsafe { r.views().get_unchecked(r_idx) };
            return StringViewArray::inline_key_fast(*l_view)
                .cmp(&StringViewArray::inline_key_fast(*r_view));
        }

        unsafe { GenericByteViewArray::compare_unchecked(l, l_idx, r, r_idx) }
    }

    fn get_value(&self, idx: usize) -> Box<[u8]> {
        self.value(idx).as_bytes().into()
    }

    fn eq_to_single_row_value(l: &Self, l_idx: usize, r: &Box<[u8]>) -> bool {
        l.value(l_idx).as_bytes() == r.as_ref()
    }
}

/// A collection of sorted, nullable [`CursorValues`]
///
/// Note: comparing cursors with different `SortOptions` will yield an arbitrary ordering
#[derive(Debug)]
pub struct ArrayValues<T: CursorValues> {
    values: T,
    // If nulls first, the first non-null index
    // Otherwise, the first null index
    null_threshold: usize,
    options: SortOptions,
    /// `true` when this array has at least one null. When `false`, the hot
    /// `compare` / `eq` paths skip the two `is_null(idx)` checks entirely
    /// (sort keys are usually null-free, so this branch is common).
    has_nulls: bool,

    /// Tracks the memory used by the values array,
    /// freed on drop.
    _reservation: MemoryReservation,
}

impl<T: CursorValues> ArrayValues<T> {
    /// Create a new [`ArrayValues`] from the provided `values` sorted according
    /// to `options`.
    ///
    /// Panics if the array is empty
    pub fn new<A: CursorArray<Values = T>>(
        options: SortOptions,
        array: &A,
        reservation: MemoryReservation,
    ) -> Self {
        assert!(array.len() > 0, "Empty array passed to FieldCursor");
        let null_count = array.null_count();
        let null_threshold = match options.nulls_first {
            true => null_count,
            false => array.len() - null_count,
        };

        Self {
            values: array.values(),
            null_threshold,
            options,
            has_nulls: null_count > 0,
            _reservation: reservation,
        }
    }

    #[inline(always)]
    fn is_null(&self, idx: usize) -> bool {
        (idx < self.null_threshold) == self.options.nulls_first
    }
}

impl<T: CursorValues> CursorValues for ArrayValues<T> {
    // `None` represents a null value.
    type SingleRowValue = Option<T::SingleRowValue>;
    type Code = ();

    #[inline(always)]
    fn len(&self) -> usize {
        self.values.len()
    }

    #[inline(always)]
    fn eq(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> bool {
        // Fast path: neither array has nulls, so the match below would take
        // the (false, false) arm every time.
        if !l.has_nulls && !r.has_nulls {
            return T::eq(&l.values, l_idx, &r.values, r_idx);
        }
        match (l.is_null(l_idx), r.is_null(r_idx)) {
            (true, true) => true,
            (false, false) => T::eq(&l.values, l_idx, &r.values, r_idx),
            _ => false,
        }
    }

    #[inline(always)]
    fn eq_to_previous(cursor: &Self, idx: usize) -> bool {
        assert!(idx > 0);
        if !cursor.has_nulls {
            return T::eq_to_previous(&cursor.values, idx);
        }
        match (cursor.is_null(idx), cursor.is_null(idx - 1)) {
            (true, true) => true,
            // Delegate to inner `eq_to_previous` so a caching cursor can answer
            // without indexing.
            (false, false) => T::eq_to_previous(&cursor.values, idx),
            _ => false,
        }
    }

    #[inline(always)]
    fn compare(l: &Self, l_idx: usize, r: &Self, r_idx: usize) -> Ordering {
        // Fast path: neither array has nulls, so skip both is_null checks.
        if !l.has_nulls && !r.has_nulls {
            return match l.options.descending {
                true => T::compare(&r.values, r_idx, &l.values, l_idx),
                false => T::compare(&l.values, l_idx, &r.values, r_idx),
            };
        }
        match (l.is_null(l_idx), r.is_null(r_idx)) {
            (true, true) => Ordering::Equal,
            (true, false) => match l.options.nulls_first {
                true => Ordering::Less,
                false => Ordering::Greater,
            },
            (false, true) => match l.options.nulls_first {
                true => Ordering::Greater,
                false => Ordering::Less,
            },
            (false, false) => match l.options.descending {
                true => T::compare(&r.values, r_idx, &l.values, l_idx),
                false => T::compare(&l.values, l_idx, &r.values, r_idx),
            },
        }
    }

    #[inline(always)]
    fn set_offset(&mut self, offset: usize) {
        // Forward to the wrapped values (e.g. caching `PrimitiveValues`).
        self.values.set_offset(offset);
    }

    #[inline(always)]
    fn get_value(&self, idx: usize) -> Option<T::SingleRowValue> {
        if self.is_null(idx) {
            None
        } else {
            Some(T::get_value(&self.values, idx))
        }
    }

    #[inline(always)]
    fn eq_to_single_row_value(
        l: &Self,
        l_idx: usize,
        r: &Option<T::SingleRowValue>,
    ) -> bool {
        match (l.is_null(l_idx), r) {
            (true, None) => true,
            (false, Some(r)) => T::eq_to_single_row_value(&l.values, l_idx, r),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    use super::*;

    fn new_primitive(
        options: SortOptions,
        values: ScalarBuffer<i32>,
        null_count: usize,
    ) -> Cursor<ArrayValues<PrimitiveValues<i32>>> {
        let null_threshold = match options.nulls_first {
            true => null_count,
            false => values.len() - null_count,
        };

        let memory_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(10000));
        let consumer = MemoryConsumer::new("test");
        let reservation = consumer.register(&memory_pool);

        let values = ArrayValues {
            values: PrimitiveValues::new(values),
            null_threshold,
            options,
            has_nulls: null_count > 0,
            _reservation: reservation,
        };

        Cursor::new(values)
    }

    /// Builds a `RowValues` cursor from a single string column, so tests can
    /// drive the multi-column path with concrete data.
    fn new_row_values(strings: &[&str]) -> Cursor<RowValues> {
        use crate::sorts::row_code::CodedRows;
        use arrow::array::{ArrayRef, StringArray};
        use arrow::datatypes::DataType;
        use arrow::row::{RowConverter, SortField};

        let array: ArrayRef = Arc::new(StringArray::from(strings.to_vec()));
        let converter = RowConverter::new(vec![SortField::new(DataType::Utf8)]).unwrap();
        let mut rows = CodedRows::empty(&converter);
        rows.convert(&converter, &[array], &mut None).unwrap();

        let memory_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1_000_000));
        let consumer = MemoryConsumer::new("test");
        let reservation = consumer.register(&memory_pool);
        reservation.grow(rows.size());

        Cursor::new(RowValues::new(Arc::new(rows), reservation))
    }

    #[test]
    fn test_row_values() {
        let mut a = new_row_values(&["apple", "apple", "banana", "cherry"]);
        let mut b = new_row_values(&["apple", "apricot", "blueberry", "cherry"]);
        let mut got = Vec::with_capacity(4);
        for _ in 0..4 {
            got.push(a.cmp(&b));
            a.advance();
            b.advance();
        }
        use Ordering::{Equal, Less};
        assert_eq!(got, [Equal, Less, Less, Equal]);
        assert!(a.is_finished());

        assert!(RowValues::eq_to_previous(&a.values, 1));
        assert!(!RowValues::eq_to_previous(&a.values, 2));
        assert!(RowValues::eq(&a.values, 1, &b.values, 0));
        assert!(!RowValues::eq(&a.values, 2, &b.values, 2));
        let last = a.last_value();
        assert!(RowValues::eq_to_single_row_value(&b.values, 3, &last));
    }

    #[test]
    fn test_primitive_nulls_first() {
        let options = SortOptions {
            descending: false,
            nulls_first: true,
        };

        let buffer = ScalarBuffer::from(vec![i32::MAX, 1, 2, 3]);
        let mut a = new_primitive(options, buffer, 1);
        let buffer = ScalarBuffer::from(vec![1, 2, -2, -1, 1, 9]);
        let mut b = new_primitive(options, buffer, 2);

        // NULL == NULL
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        // NULL == NULL
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        // NULL < -2
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // 1 > -2
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Greater);

        // 1 > -1
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Greater);

        // 1 == 1
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        // 9 > 1
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // 9 > 2
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        let options = SortOptions {
            descending: false,
            nulls_first: false,
        };

        let buffer = ScalarBuffer::from(vec![0, 1, i32::MIN, i32::MAX]);
        let mut a = new_primitive(options, buffer, 2);
        let buffer = ScalarBuffer::from(vec![-1, i32::MAX, i32::MIN]);
        let mut b = new_primitive(options, buffer, 2);

        // 0 > -1
        assert_eq!(a.cmp(&b), Ordering::Greater);

        // 0 < NULL
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // 1 < NULL
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // NULL = NULL
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        let options = SortOptions {
            descending: true,
            nulls_first: false,
        };

        let buffer = ScalarBuffer::from(vec![6, 1, i32::MIN, i32::MAX]);
        let mut a = new_primitive(options, buffer, 3);
        let buffer = ScalarBuffer::from(vec![67, -3, i32::MAX, i32::MIN]);
        let mut b = new_primitive(options, buffer, 2);

        // 6 > 67
        assert_eq!(a.cmp(&b), Ordering::Greater);

        // 6 < -3
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // 6 < NULL
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // 6 < NULL
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // NULL == NULL
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        let options = SortOptions {
            descending: true,
            nulls_first: true,
        };

        let buffer = ScalarBuffer::from(vec![i32::MIN, i32::MAX, 6, 3]);
        let mut a = new_primitive(options, buffer, 2);
        let buffer = ScalarBuffer::from(vec![i32::MAX, 4546, -3]);
        let mut b = new_primitive(options, buffer, 1);

        // NULL == NULL
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        // NULL == NULL
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(a, b);

        // NULL < 4546
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);

        // 6 > 4546
        a.advance();
        assert_eq!(a.cmp(&b), Ordering::Greater);

        // 6 < -3
        b.advance();
        assert_eq!(a.cmp(&b), Ordering::Less);
    }

    /// Builds a cursor over `values` positioned at `idx`.
    ///
    /// With `with_null`, the array carries one extra null in the slot where
    /// `options` sorts nulls, so `ArrayValues` takes its null-aware path while
    /// every value the test touches stays non-null. Both variants therefore
    /// hold the same logical value at `idx`, which is what lets the two paths
    /// be compared directly.
    fn new_primitive_at(
        options: SortOptions,
        values: &[i32],
        with_null: bool,
        idx: usize,
    ) -> Cursor<ArrayValues<PrimitiveValues<i32>>> {
        let (buffer, shift, null_count) = match (with_null, options.nulls_first) {
            (false, _) => (values.to_vec(), 0, 0),
            (true, true) => ([&[0i32][..], values].concat(), 1, 1),
            (true, false) => ([values, &[0i32][..]].concat(), 0, 1),
        };

        let mut cursor = new_primitive(options, ScalarBuffer::from(buffer), null_count);
        for _ in 0..idx + shift {
            cursor.advance();
        }
        cursor
    }

    /// Every `ArrayValues` method carrying a `has_nulls` fast path must answer
    /// exactly as the null-aware path does on the same values, for both sort
    /// directions and both null placements.
    #[test]
    fn test_array_values_has_nulls_fast_path_agrees_with_slow_path() {
        // Repeated values so `eq` / `eq_to_previous` see ties as well as
        // differences; `i32::MAX` catches a compare that overflows.
        let values = [1i32, 2, 2, 5, i32::MAX];

        for descending in [false, true] {
            for nulls_first in [false, true] {
                let options = SortOptions {
                    descending,
                    nulls_first,
                };

                for i in 0..values.len() {
                    for j in 0..values.len() {
                        let fast_l = new_primitive_at(options, &values, false, i);
                        let fast_r = new_primitive_at(options, &values, false, j);
                        let slow_l = new_primitive_at(options, &values, true, i);
                        let slow_r = new_primitive_at(options, &values, true, j);

                        assert!(!fast_l.values.has_nulls && !fast_r.values.has_nulls);
                        assert!(slow_l.values.has_nulls && slow_r.values.has_nulls);

                        assert_eq!(
                            fast_l.cmp(&fast_r),
                            slow_l.cmp(&slow_r),
                            "compare({i}, {j}) disagreed for {options:?}"
                        );
                        assert_eq!(
                            fast_l == fast_r,
                            slow_l == slow_r,
                            "eq({i}, {j}) disagreed for {options:?}"
                        );
                    }

                    if i > 0 {
                        let fast = new_primitive_at(options, &values, false, i);
                        let slow = new_primitive_at(options, &values, true, i);
                        assert_eq!(
                            fast.is_eq_to_prev_row(),
                            slow.is_eq_to_prev_row(),
                            "eq_to_previous({i}) disagreed for {options:?}"
                        );
                    }
                }
            }
        }
    }
}
