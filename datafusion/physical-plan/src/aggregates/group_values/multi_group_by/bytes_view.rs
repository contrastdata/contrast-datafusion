// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::aggregates::group_values::multi_group_by::{
    GroupColumn, Nulls, nulls_equal_to,
};
use crate::aggregates::group_values::null_builder::NullBufferBuilderExt;
use crate::common::prefetch;
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanBufferBuilder, ByteView, GenericByteViewArray,
    NullBufferBuilder, make_view,
};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::ByteViewType;
use datafusion_common::Result;
use datafusion_common::hash_utils::RandomState;
use datafusion_common::utils::memory::GrowingSize;
use datafusion_common::utils::split_vec_min_alloc;
use datafusion_expr::GroupSelection;
use datafusion_physical_expr_common::group_hash_table::{
    PREFETCH_ABOVE_BYTES, PREFETCH_DISTANCE,
};
use hashbrown::hash_table::{Entry, HashTable};
use std::hash::BuildHasher;
use std::marker::PhantomData;
use std::mem::{replace, size_of};
use std::sync::Arc;

const BYTE_VIEW_MAX_BLOCK_SIZE: usize = 2 * 1024 * 1024;

/// The fewest long values worth sharing: the bytes of fewer take little memory.
const SHARE_FROM: usize = 16 * 1024;
/// About how many long values are sampled to estimate how many repeat.
const SHARE_SAMPLE: usize = 16 * 1024;
/// The fewest long values looked up before the builder judges whether sharing them still pays.
const SHARE_TRIAL: usize = 64 * 1024;

/// Finds the long values that a [`ByteViewGroupValueBuilder`] already stores, so that a new group
/// with an equal one points at its bytes rather than copy them.
///
/// The columns of a composite key often repeat one by one where the key does not: a report by
/// product, store and day has a product's name in thousands of groups. A lookup costs more than
/// a copy, so values are shared only once memory runs out, by [`GroupColumn::share_repeated`].
struct SharedValues {
    /// For each distinct value, 32 bits of its hash and the group that stores it.
    groups: HashTable<(u32, u32)>,
    random_state: RandomState,
    /// The values looked up, and how many when the next check is due.
    lookups: usize,
    check_after: usize,
    /// The bytes not copied since the table was made.
    saved_bytes: usize,
}

impl SharedValues {
    fn new() -> Self {
        Self {
            groups: HashTable::new(),
            random_state: RandomState::default(),
            lookups: 0,
            check_after: SHARE_TRIAL,
            saved_bytes: 0,
        }
    }

    /// The most bytes the table takes while it grows to `values` distinct values: its slots, at
    /// most seven in eight of a power of two of them full, beside half as many it had before.
    fn size_to_hold(values: usize) -> usize {
        let slots = (values.saturating_mul(8) / 7).next_power_of_two();
        slots.saturating_mul(size_of::<(u32, u32)>() + 1) / 2 * 3
    }

    /// Whether sharing has saved more memory than the table takes, or is not to be judged yet.
    fn pays(&mut self) -> bool {
        if self.lookups < self.check_after {
            return true;
        }
        self.check_after = self.lookups * 2;
        self.saved_bytes > self.groups.allocation_size()
    }
}

/// An implementation of [`GroupColumn`] for binary view and utf8 view types.
///
/// Stores a collection of binary view or utf8 view group values in a buffer
/// whose structure is similar to `GenericByteViewArray`, and we can get benefits:
///
/// 1. Efficient comparison of incoming rows to existing rows
/// 2. Efficient construction of the final output array
/// 3. Efficient to perform `take_n` comparing to use `GenericByteViewBuilder`
pub struct ByteViewGroupValueBuilder<B: ByteViewType> {
    /// The views of string values
    ///
    /// If string len <= 12, the view's format will be:
    ///   string(12B) | len(4B)
    ///
    /// If string len > 12, its format will be:
    ///     offset(4B) | buffer_index(4B) | prefix(4B) | len(4B)
    views: Vec<u128>,

    /// The progressing block
    ///
    /// New values will be inserted into it until its capacity
    /// is not enough(detail can see `max_block_size`).
    in_progress: Vec<u8>,

    /// The completed blocks
    completed: Vec<Buffer>,

    /// The max size of `in_progress`
    ///
    /// `in_progress` will be flushed into `completed`, and create new `in_progress`
    /// when found its remaining capacity(`max_block_size` - `len(in_progress)`),
    /// is no enough to store the appended value.
    ///
    /// Currently it is fixed at 2MB.
    max_block_size: usize,

    /// Nulls
    nulls: NullBufferBuilder,

    /// How many values longer than a view holds were appended
    long_values: usize,

    /// The distinct long values, while equal ones share their bytes
    shared: Option<Box<SharedValues>>,

    /// Whether views may share bytes, so that the order of the views is not that of the bytes
    shares: bool,

    /// phantom data so the type requires `<B>`
    _phantom: PhantomData<B>,
}

impl<B: ByteViewType> Default for ByteViewGroupValueBuilder<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: ByteViewType> ByteViewGroupValueBuilder<B> {
    pub fn new() -> Self {
        Self {
            views: Vec::new(),
            in_progress: Vec::new(),
            completed: Vec::new(),
            max_block_size: BYTE_VIEW_MAX_BLOCK_SIZE,
            nulls: NullBufferBuilder::empty(),
            long_values: 0,
            shared: None,
            shares: false,
            _phantom: PhantomData {},
        }
    }

    /// Set the max block size
    fn with_max_block_size(mut self, max_block_size: usize) -> Self {
        self.max_block_size = max_block_size;
        self
    }

    fn equal_to_inner(&self, lhs_row: usize, array: &ArrayRef, rhs_row: usize) -> bool {
        let array = array.as_byte_view::<B>();
        // since this is a single row comparison, don't bother specializing for nulls/buffers
        self.do_equal_to_inner::<true, true>(lhs_row, array, rhs_row)
    }

    fn append_val_inner(&mut self, array: &ArrayRef, row: usize) {
        let arr = array.as_byte_view::<B>();

        // Null row case, set and return
        if arr.is_null(row) {
            self.nulls.append_null();
            self.views.push(0);
            return;
        }

        // Not null row case
        self.nulls.append_non_null();
        self.do_append_val_inner(arr, row);
    }

    fn vectorized_equal_to_inner<const HAS_NULLS: bool, const HAS_BUFFERS: bool>(
        &self,
        lhs_rows: &[usize],
        array: &GenericByteViewArray<B>,
        rhs_rows: &[usize],
        equal_to_results: &mut BooleanBufferBuilder,
    ) {
        // The groups' views are read at random, and the bytes of the long ones
        // at the views: past the cache, prefetching overlaps their loads.
        if size_of_val(self.views.as_slice()) > PREFETCH_ABOVE_BYTES {
            self.compare_rows::<HAS_NULLS, HAS_BUFFERS, true>(
                lhs_rows,
                array,
                rhs_rows,
                equal_to_results,
            );
        } else {
            self.compare_rows::<HAS_NULLS, HAS_BUFFERS, false>(
                lhs_rows,
                array,
                rhs_rows,
                equal_to_results,
            );
        }
    }

    /// With `PREFETCH`, the views of the rows far ahead load while these
    /// compare, and the bytes of the rows half as far ahead.
    // Don't inline to keep the code small and give LLVM the best chance of
    // vectorizing the inner loop
    #[inline(never)]
    fn compare_rows<
        const HAS_NULLS: bool,
        const HAS_BUFFERS: bool,
        const PREFETCH: bool,
    >(
        &self,
        lhs_rows: &[usize],
        array: &GenericByteViewArray<B>,
        rhs_rows: &[usize],
        equal_to_results: &mut BooleanBufferBuilder,
    ) {
        for (idx, (&lhs_row, &rhs_row)) in
            lhs_rows.iter().zip(rhs_rows.iter()).enumerate()
        {
            if PREFETCH {
                if let Some(&ahead) = lhs_rows.get(idx + PREFETCH_DISTANCE)
                    && let Some(view) = self.views.get(ahead)
                {
                    prefetch(view);
                }
                if let Some(&near) = lhs_rows.get(idx + PREFETCH_DISTANCE / 2)
                    && let Some(&view) = self.views.get(near)
                {
                    self.prefetch_bytes(view);
                }
            }
            if !equal_to_results.get_bit(idx) {
                continue;
            }

            if !self.do_equal_to_inner::<HAS_NULLS, HAS_BUFFERS>(lhs_row, array, rhs_row)
            {
                equal_to_results.set_bit(idx, false);
            }
        }
    }

    fn vectorized_append_inner(
        &mut self,
        array: &ArrayRef,
        rows: &[usize],
    ) -> Result<()> {
        let arr = array.as_byte_view::<B>();
        let null_count = array.null_count();
        let num_rows = array.len();
        let all_null_or_non_null = if null_count == 0 {
            Nulls::None
        } else if null_count == num_rows {
            Nulls::All
        } else {
            Nulls::Some
        };

        match all_null_or_non_null {
            Nulls::Some => {
                for &row in rows {
                    self.append_val_inner(array, row);
                }
            }

            Nulls::None => {
                self.nulls.append_n_non_nulls(rows.len());
                if arr.data_buffers().is_empty() {
                    // Fast path: all strings are inline (≤12 bytes).
                    // The input array's u128 views are already in the correct format;
                    // copy them directly instead of going through value() → make_view().
                    self.views.extend(rows.iter().map(|&row| arr.views()[row]));
                } else {
                    // Slow path: some strings may be non-inline (>12 bytes).
                    // Pre-reserve and delegate to do_append_val_inner which
                    // reads raw views directly and reuses source prefixes.
                    self.views.try_reserve(rows.len()).map_err(|e| {
                        datafusion_common::exec_datafusion_err!(
                            "failed to reserve {0} views: {e}",
                            rows.len()
                        )
                    })?;
                    for &row in rows {
                        self.do_append_val_inner(arr, row);
                    }
                }
            }

            Nulls::All => {
                self.nulls.append_n_nulls(rows.len());
                let new_len = self.views.len() + rows.len();
                self.views.resize(new_len, 0);
            }
        }
        Ok(())
    }

    fn do_append_val_inner(&mut self, array: &GenericByteViewArray<B>, row: usize)
    where
        B: ByteViewType,
    {
        // SAFETY: the caller ensures `row` is valid
        let view = unsafe { *array.views().get_unchecked(row) };
        let len = view as u32;

        if len <= 12 {
            // Inline value: the view is already self-contained, push as-is.
            self.views.push(view);
        } else {
            // Non-inline value: copy the buffer data, unless an equal value is
            // stored, and construct a new view that points into our own
            // buffers, reusing the source prefix.
            let src = ByteView::from(view);
            let src_buf = &array.data_buffers()[src.buffer_index as usize];
            let value = &src_buf[src.offset as usize..(src.offset + src.length) as usize];
            self.long_values += 1;
            if self.shared.is_some()
                && let Some(stored) = self.find_or_share(self.views.len(), view, value)
            {
                self.views.push(stored);
                return;
            }
            let new_view = self.store(src, value);
            self.views.push(new_view);
        }
    }

    /// Copies `value`, whose view elsewhere is `src`, into the blocks; returns its view here.
    fn store(&mut self, src: ByteView, value: &[u8]) -> u128 {
        self.ensure_in_progress_big_enough(value.len());
        let new_buffer_index = self.completed.len() as u32;
        let new_offset = self.in_progress.len() as u32;
        self.in_progress.extend_from_slice(value);
        ByteView {
            length: src.length,
            prefix: src.prefix,
            buffer_index: new_buffer_index,
            offset: new_offset,
        }
        .as_u128()
    }

    /// The view of a stored value equal to `value`, whose view elsewhere is `view`. If there is
    /// none, `group`, which is about to store it, is the one found from now on.
    #[inline(never)]
    fn find_or_share(&mut self, group: usize, view: u128, value: &[u8]) -> Option<u128> {
        let group = u32::try_from(group).ok()?;
        // Dropped if it does not pay: the values that repeat too rarely are copied again.
        let mut shared = self.shared.take()?;
        if !shared.pays() {
            return None;
        }
        shared.lookups += 1;
        let tag = (shared.random_state.hash_one(value) >> 32) as u32;
        // The length and the first four bytes.
        let head = view as u64;
        let found = shared.groups.entry(
            table_hash(tag),
            |&(other, stored)| {
                other == tag
                    && self.views[stored as usize] as u64 == head
                    && self.value(stored as usize) == value
            },
            |&(tag, _)| table_hash(tag),
        );
        let stored = match found {
            Entry::Occupied(entry) => Some(self.views[entry.get().1 as usize]),
            Entry::Vacant(entry) => {
                entry.insert((tag, group));
                None
            }
        };
        if stored.is_some() {
            shared.saved_bytes += value.len();
            self.shares = true;
        }
        self.shared = Some(shared);
        stored
    }

    /// The bytes that sharing the long values would save and how many distinct ones there are,
    /// estimated from those whose hash falls in a sample: all the equal ones or none of them.
    fn estimate_repeated(&self) -> (usize, usize) {
        let one_in = (self.long_values / SHARE_SAMPLE).max(1).next_power_of_two();
        let random_state = RandomState::default();
        let mut sampled: HashTable<u64> = HashTable::new();
        let mut repeated_bytes = 0;
        for (group, &view) in self.views.iter().enumerate() {
            if view as u32 <= 12 {
                continue;
            }
            let value = self.value(group);
            let hash = random_state.hash_one(value);
            // Not the bits that place the hash in the table.
            if (hash >> 32) as usize & (one_in - 1) != 0 {
                continue;
            }
            match sampled.entry(hash, |&other| other == hash, |&hash| hash) {
                Entry::Occupied(_) => repeated_bytes += value.len(),
                Entry::Vacant(entry) => {
                    entry.insert(hash);
                }
            }
        }
        (repeated_bytes * one_in, sampled.len() * one_in)
    }

    fn share_repeated_inner(&mut self, room: &mut dyn FnMut(usize) -> bool) -> bool {
        if self.shared.is_some() || self.shares || self.long_values < SHARE_FROM {
            return false;
        }
        let (saved, distinct) = self.estimate_repeated();
        let table = SharedValues::size_to_hold(distinct);
        // Little to save, or the table takes most of it.
        if saved < self.size() / 4 || saved < table.saturating_mul(2) || !room(table) {
            return false;
        }

        // The values move into new blocks in the order of the old ones, which go one by one.
        // The estimate holds for all of them, not for the first, which may repeat only later.
        let mut shared = SharedValues::new();
        shared.check_after = usize::MAX;
        self.shared = Some(Box::new(shared));
        let mut blocks = std::mem::take(&mut self.completed);
        blocks.push(Buffer::from_vec(std::mem::take(&mut self.in_progress)));
        let mut current = 0;
        for group in 0..self.views.len() {
            let view = self.views[group];
            if view as u32 <= 12 {
                continue;
            }
            let src = ByteView::from(view);
            let block = src.buffer_index as usize;
            while current < block {
                blocks[current] = Buffer::from_vec(Vec::<u8>::new());
                current += 1;
            }
            let start = src.offset as usize;
            let value = &blocks[block][start..start + src.length as usize];
            self.views[group] = match self.find_or_share(group, view, value) {
                Some(stored) => stored,
                None => self.store(src, value),
            };
        }
        if let Some(shared) = &mut self.shared {
            shared.check_after = shared.lookups * 2;
        }
        self.shares
    }

    fn ensure_in_progress_big_enough(&mut self, value_len: usize) {
        debug_assert!(value_len > 12);
        let require_cap = self.in_progress.len() + value_len;

        // If current block isn't big enough, flush it and create a new in progress block
        if require_cap > self.max_block_size {
            let flushed_block = replace(
                &mut self.in_progress,
                Vec::with_capacity(self.max_block_size),
            );
            let buffer = Buffer::from_vec(flushed_block);
            self.completed.push(buffer);
        }
    }

    /// Hints the CPU to load the first bytes of a value stored outside its view.
    #[inline]
    fn prefetch_bytes(&self, view: u128) {
        if view as u32 <= 12 {
            return;
        }
        let view = ByteView::from(view);
        let block = match self.completed.get(view.buffer_index as usize) {
            Some(block) => block.as_slice(),
            None => self.in_progress.as_slice(),
        };
        if let Some(byte) = block.get(view.offset as usize) {
            prefetch(byte);
        }
    }

    /// Compare the value at `lhs_row` in this builder with
    /// the value at `rhs_row` in input `array`
    ///
    /// Templated so that the inner compare loop can be
    /// specialized based on the input array
    #[inline(always)]
    fn do_equal_to_inner<const HAS_NULLS: bool, const HAS_BUFFERS: bool>(
        &self,
        lhs_row: usize,
        array: &GenericByteViewArray<B>,
        rhs_row: usize,
    ) -> bool {
        // Check if nulls equal firstly
        if HAS_NULLS {
            let exist_null = self.nulls.is_null(lhs_row);
            let input_null = array.is_null(rhs_row);
            if let Some(result) = nulls_equal_to(exist_null, input_null) {
                return result;
            }
        }

        // Otherwise, we need to check their values

        // SAFETY: the `lhs_row` and rhs_row` are valid
        let exist_view = unsafe { *self.views.get_unchecked(lhs_row) };
        let exist_view_len = exist_view as u32;

        let input_view = unsafe { *array.views().get_unchecked(rhs_row) };
        let input_view_len = input_view as u32;

        // fast path, if we know there are no buffers, then the view must be inlined
        // so we can simply compare the u128 views
        if !HAS_BUFFERS {
            return exist_view == input_view;
        }

        // The check logic
        //   - Check len equality
        //   - If inlined, check inlined value
        //   - If non-inlined, check prefix and then check value in buffer
        //     when needed
        if exist_view_len != input_view_len {
            return false;
        }

        if exist_view_len <= 12 {
            // both inlined, so compare inlined value
            exist_view == input_view
        } else {
            let exist_prefix =
                unsafe { GenericByteViewArray::<B>::inline_value(&exist_view, 4) };
            let input_prefix =
                unsafe { GenericByteViewArray::<B>::inline_value(&input_view, 4) };

            if exist_prefix != input_prefix {
                return false;
            }

            // get the full values and compare
            let exist_full = {
                let byte_view = ByteView::from(exist_view);
                let buffer_index = byte_view.buffer_index as usize;
                let offset = byte_view.offset as usize;
                let length = byte_view.length as usize;
                debug_assert!(buffer_index <= self.completed.len());

                unsafe {
                    if buffer_index < self.completed.len() {
                        let block = self.completed.get_unchecked(buffer_index);
                        block.as_slice().get_unchecked(offset..offset + length)
                    } else {
                        self.in_progress.get_unchecked(offset..offset + length)
                    }
                }
            };
            let input_full: &[u8] = unsafe { array.value_unchecked(rhs_row).as_ref() };
            exist_full == input_full
        }
    }

    /// Returns the bytes stored at `index`, irrespective of nullness.
    fn value(&self, index: usize) -> &[u8] {
        let view = &self.views[index];
        let byte_view = ByteView::from(*view);
        let length = byte_view.length as usize;
        if length <= 12 {
            // SAFETY: `view` is a valid inline view with `length` bytes.
            unsafe { GenericByteViewArray::<B>::inline_value(view, length) }
        } else {
            let buffer_index = byte_view.buffer_index as usize;
            let offset = byte_view.offset as usize;
            if buffer_index < self.completed.len() {
                &self.completed[buffer_index][offset..offset + length]
            } else {
                &self.in_progress[offset..offset + length]
            }
        }
    }

    fn values_preserving_inner(&self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        selection.validate_num_groups(self.len())?;
        Ok(self.copy_values(selection.iter()).build_inner())
    }

    /// A builder of the values at `groups`, each with bytes of its own.
    fn copy_values(&self, groups: impl Iterator<Item = usize>) -> Self {
        let mut selected = Self::new().with_max_block_size(self.max_block_size);
        for index in groups {
            let is_null = self.nulls.is_null(index);
            selected.nulls.append(!is_null);
            if is_null {
                selected.views.push(0);
                continue;
            }

            let value = self.value(index);
            let view = if value.len() <= 12 {
                make_view(value, 0, 0)
            } else {
                selected.ensure_in_progress_big_enough(value.len());
                let buffer_index = selected.completed.len() as u32;
                let offset = selected.in_progress.len() as u32;
                selected.in_progress.extend_from_slice(value);
                selected.long_values += 1;
                make_view(value, buffer_index, offset)
            };
            selected.views.push(view);
        }
        selected
    }

    fn build_inner(self) -> ArrayRef {
        let Self {
            views,
            in_progress,
            mut completed,
            nulls,
            ..
        } = self;

        // Build nulls
        let null_buffer = nulls.build();

        // Build values
        // Flush `in_process` firstly
        if !in_progress.is_empty() {
            let buffer = Buffer::from(in_progress);
            completed.push(buffer);
        }

        let views = ScalarBuffer::from(views);

        // Safety:
        // * all views were correctly made
        // * (if utf8): Input was valid Utf8 so buffer contents are
        // valid utf8 as well
        unsafe {
            Arc::new(GenericByteViewArray::<B>::new_unchecked(
                views,
                completed.into(),
                null_buffer,
            ))
        }
    }

    fn take_n_inner(&mut self, n: usize) -> ArrayRef {
        debug_assert!(self.len() >= n);

        // The `n == len` case, we need to take all
        if self.len() == n {
            let new_builder = Self::new().with_max_block_size(self.max_block_size);
            let cur_builder = replace(self, new_builder);
            return cur_builder.build_inner();
        }

        // The bytes of views that share them do not split where the views do:
        // copy the values of both parts.
        if self.shares {
            let num_groups = self.len();
            let taken = self.copy_values(0..n);
            let rest = self.copy_values(n..num_groups);
            *self = rest;
            return taken.build_inner();
        }
        // The groups that store the values shift.
        self.shared = None;

        // The `n < len` case
        // Take n for nulls
        let null_buffer = self.nulls.take_n(n);

        // Take n for values:
        //   - Take first n `view`s from `views`
        //
        //   - Find the last non-inlined `view`, if all inlined,
        //     we can build array and return happily, otherwise we
        //     we need to continue to process related buffers
        //
        //   - Get the last related `buffer index`(let's name it `buffer index n`)
        //     from last non-inlined `view`
        //
        //   - Take buffers, the key is that we need to know if we need to take
        //     the whole last related buffer. The logic is a bit complex, you can
        //     detail in `take_buffers_with_whole_last`, `take_buffers_with_partial_last`
        //     and other related steps in following
        //
        //   - Shift the `buffer index` of remaining non-inlined `views`
        //
        let first_n_views = split_vec_min_alloc(&mut self.views, n);

        let last_non_inlined_view =
            first_n_views.iter().rfind(|view| ((**view) as u32) > 12);

        // All taken views inlined
        let Some(view) = last_non_inlined_view else {
            let views = ScalarBuffer::from(first_n_views);

            // Safety:
            // * all views were correctly made
            // * (if utf8): Input was valid Utf8 so buffer contents are
            // valid utf8 as well
            unsafe {
                return Arc::new(GenericByteViewArray::<B>::new_unchecked(
                    views,
                    Vec::new().into(),
                    null_buffer,
                ));
            }
        };

        // Unfortunately, some taken views non-inlined
        let view = ByteView::from(*view);
        let last_remaining_buffer_index = view.buffer_index as usize;

        // Check should we take the whole `last_remaining_buffer_index` buffer
        let take_whole_last_buffer = self.should_take_whole_buffer(
            last_remaining_buffer_index,
            (view.offset + view.length) as usize,
        );

        // Take related buffers
        let buffers = if take_whole_last_buffer {
            self.take_buffers_with_whole_last(last_remaining_buffer_index)
        } else {
            self.take_buffers_with_partial_last(
                last_remaining_buffer_index,
                (view.offset + view.length) as usize,
            )
        };

        // Shift `buffer index`s finally
        let shifts = if take_whole_last_buffer {
            last_remaining_buffer_index + 1
        } else {
            last_remaining_buffer_index
        };

        self.views.iter_mut().for_each(|view| {
            if (*view as u32) > 12 {
                let mut byte_view = ByteView::from(*view);
                byte_view.buffer_index -= shifts as u32;
                *view = byte_view.as_u128();
            }
        });

        // Build array and return
        let views = ScalarBuffer::from(first_n_views);

        // Safety:
        // * all views were correctly made
        // * (if utf8): Input was valid Utf8 so buffer contents are
        // valid utf8 as well
        unsafe {
            Arc::new(GenericByteViewArray::<B>::new_unchecked(
                views,
                buffers.into(),
                null_buffer,
            ))
        }
    }

    fn take_buffers_with_whole_last(
        &mut self,
        last_remaining_buffer_index: usize,
    ) -> Vec<Buffer> {
        if last_remaining_buffer_index == self.completed.len() {
            self.flush_in_progress();
        }
        self.completed
            .drain(0..=last_remaining_buffer_index)
            .collect()
    }

    fn take_buffers_with_partial_last(
        &mut self,
        last_remaining_buffer_index: usize,
        last_take_len: usize,
    ) -> Vec<Buffer> {
        let mut take_buffers = Vec::with_capacity(last_remaining_buffer_index + 1);
        debug_assert!(last_remaining_buffer_index <= self.completed.len());

        // Process the `last_remaining_buffer_index` buffer before draining so the index is valid.
        let last_buffer = if last_remaining_buffer_index < self.completed.len() {
            // If it is in `completed`, simply clone
            self.completed[last_remaining_buffer_index].clone()
        } else {
            // If it is `in_progress`, copied `0 ~ offset` part
            debug_assert!(last_take_len <= self.in_progress.len());
            let taken_last_buffer = self.in_progress[0..last_take_len].to_vec();
            Buffer::from_vec(taken_last_buffer)
        };

        // Take `0 ~ last_remaining_buffer_index - 1` buffers
        if last_remaining_buffer_index > 0 {
            take_buffers.extend(self.completed.drain(0..last_remaining_buffer_index));
        }
        take_buffers.push(last_buffer);

        take_buffers
    }

    #[inline]
    fn should_take_whole_buffer(&self, buffer_index: usize, take_len: usize) -> bool {
        if buffer_index < self.completed.len() {
            take_len == self.completed[buffer_index].len()
        } else {
            take_len == self.in_progress.len()
        }
    }

    fn flush_in_progress(&mut self) {
        let flushed_block = replace(
            &mut self.in_progress,
            Vec::with_capacity(self.max_block_size),
        );
        let buffer = Buffer::from_vec(flushed_block);
        self.completed.push(buffer);
    }
}

/// The hash that [`SharedValues`] finds a value at, from the 32 bits it keeps of the value's: the
/// table takes the slot from the low bits and a tag from the high ones.
#[inline]
fn table_hash(kept: u32) -> u64 {
    (kept as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

impl<B: ByteViewType> GroupColumn for ByteViewGroupValueBuilder<B> {
    fn equal_to(&self, lhs_row: usize, array: &ArrayRef, rhs_row: usize) -> bool {
        self.equal_to_inner(lhs_row, array, rhs_row)
    }

    fn append_val(&mut self, array: &ArrayRef, row: usize) -> Result<()> {
        self.append_val_inner(array, row);
        Ok(())
    }

    fn vectorized_equal_to(
        &mut self,
        group_indices: &[usize],
        array: &ArrayRef,
        rows: &[usize],
        equal_to_results: &mut BooleanBufferBuilder,
    ) {
        let has_nulls = array.null_count() != 0;
        let array = array.as_byte_view::<B>();
        let has_buffers = !array.data_buffers().is_empty();
        // call specialized version based on nulls and buffers presence
        match (has_nulls, has_buffers) {
            (true, true) => self.vectorized_equal_to_inner::<true, true>(
                group_indices,
                array,
                rows,
                equal_to_results,
            ),
            (true, false) => self.vectorized_equal_to_inner::<true, false>(
                group_indices,
                array,
                rows,
                equal_to_results,
            ),
            (false, true) => self.vectorized_equal_to_inner::<false, true>(
                group_indices,
                array,
                rows,
                equal_to_results,
            ),
            (false, false) => self.vectorized_equal_to_inner::<false, false>(
                group_indices,
                array,
                rows,
                equal_to_results,
            ),
        }
    }

    fn vectorized_append(&mut self, array: &ArrayRef, rows: &[usize]) -> Result<()> {
        self.vectorized_append_inner(array, rows)
    }

    fn len(&self) -> usize {
        self.views.len()
    }

    fn size(&self) -> usize {
        let buffers_size = self
            .completed
            .iter()
            .map(|buf| buf.capacity() * size_of::<u8>())
            .sum::<usize>();

        self.nulls.allocated_size()
            + self.views.capacity() * size_of::<u128>()
            + self.in_progress.capacity() * size_of::<u8>()
            + buffers_size
            + self.shared.as_ref().map_or(0, |shared| {
                size_of::<SharedValues>() + shared.groups.allocation_size()
            })
            + size_of::<Self>()
    }

    fn size_to_append(&self, num_rows: usize) -> GrowingSize {
        let len = self.len().saturating_add(num_rows);
        // Values longer than a view holds are taken to be as long as the stored
        // ones on average; each block they fill is kept and a new one started.
        let stored = self.completed.iter().map(Buffer::len).sum::<usize>()
            + self.in_progress.len();
        let appended = (stored / self.len().max(1)).saturating_mul(num_rows);
        let room = self.in_progress.capacity() - self.in_progress.len();
        let blocks = appended
            .saturating_sub(room)
            .div_ceil(self.max_block_size)
            .saturating_mul(self.max_block_size);
        // The table of shared values, which every new value may be added to.
        let (shared, shared_size) =
            self.shared
                .as_ref()
                .map_or((GrowingSize::default(), 0), |shared| {
                    let held = shared.groups.allocation_size();
                    let grows = GrowingSize::of_hash_table(
                        held,
                        shared.groups.capacity(),
                        shared.groups.len().saturating_add(num_rows),
                        size_of::<(u32, u32)>(),
                    );
                    (grows, held)
                });
        let rest = self.size()
            - self.views.capacity() * size_of::<u128>()
            - self.nulls.allocated_size()
            - shared_size;
        GrowingSize::of_buffer(self.views.capacity(), len, size_of::<u128>())
            + self.nulls.allocated_size_to_hold(len)
            + shared
            + blocks
            + rest
    }

    fn build(self: Box<Self>) -> ArrayRef {
        Self::build_inner(*self)
    }

    fn values_preserving(&self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        self.values_preserving_inner(selection)
    }

    fn take_n(&mut self, n: usize) -> ArrayRef {
        self.take_n_inner(n)
    }

    fn share_repeated(&mut self, room: &mut dyn FnMut(usize) -> bool) -> bool {
        self.share_repeated_inner(room)
    }

    fn share_from_start(&mut self) {
        if self.is_empty() {
            self.shared = Some(Box::new(SharedValues::new()));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::aggregates::group_values::multi_group_by::bytes_view::ByteViewGroupValueBuilder;
    use arrow::array::{
        ArrayRef, AsArray, BooleanBufferBuilder, NullBufferBuilder, StringViewArray,
    };
    use arrow::datatypes::StringViewType;
    use datafusion_expr::GroupSelection;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::GroupColumn;

    fn make_true_buffer(n: usize) -> BooleanBufferBuilder {
        let mut buf = BooleanBufferBuilder::new(n);
        buf.append_n(n, true);
        buf
    }

    fn to_vec(buf: &BooleanBufferBuilder) -> Vec<bool> {
        (0..buf.len()).map(|i| buf.get_bit(i)).collect()
    }

    /// `rows` values, one in `nulls` of them NULL and the others out of `distinct` ones, of
    /// which one in four fits a view.
    fn values(rng: &mut StdRng, rows: usize, distinct: usize, nulls: u32) -> ArrayRef {
        let value = |id: usize| match id % 4 {
            0 => format!("short {id}"),
            _ => format!("a value too long for a view, number {id}"),
        };
        Arc::new(StringViewArray::from_iter((0..rows).map(|_| {
            (!rng.random_ratio(1, nulls)).then(|| value(rng.random_range(0..distinct)))
        })))
    }

    fn builder() -> ByteViewGroupValueBuilder<StringViewType> {
        ByteViewGroupValueBuilder::new().with_max_block_size(4096)
    }

    fn strings(array: &ArrayRef) -> Vec<Option<String>> {
        let array = array.as_string_view();
        array.iter().map(|v| v.map(str::to_owned)).collect()
    }

    #[test]
    fn equal_long_values_share_their_bytes_once_asked() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut builder = builder();
        let mut expected = vec![];
        let mut append = |builder: &mut ByteViewGroupValueBuilder<StringViewType>| {
            let array = values(&mut rng, 1000, 500, 10);
            let rows: Vec<usize> = (0..array.len()).collect();
            builder.vectorized_append(&array, &rows).unwrap();
            expected.extend(strings(&array));
        };
        for _ in 0..100 {
            append(&mut builder);
        }
        let copied = builder.size();
        assert!(!builder.share_repeated(&mut |_| false));
        assert_eq!(builder.size(), copied);

        let mut asked = 0;
        assert!(builder.share_repeated(&mut |bytes| {
            asked += bytes;
            true
        }));
        assert!(asked >= builder.shared.as_ref().unwrap().groups.allocation_size());
        assert!(builder.size() * 2 < copied);
        assert!(!builder.share_repeated(&mut |_| true));

        // The values appended later share the same bytes.
        let bytes = |builder: &ByteViewGroupValueBuilder<StringViewType>| {
            builder.completed.iter().map(|b| b.len()).sum::<usize>()
                + builder.in_progress.len()
        };
        let shared = bytes(&builder);
        for _ in 0..20 {
            append(&mut builder);
        }
        assert_eq!(bytes(&builder), shared);
        assert_eq!(strings(&Box::new(builder).build()), expected);
    }

    /// A column that shared its bytes does not claim to again, so that who asks spills next.
    #[test]
    fn values_that_repeat_only_later_are_shared_once() {
        let mut builder = builder();
        let names = 2 * super::SHARE_TRIAL;
        let all = StringViewArray::from_iter_values(
            (0..names).map(|id| format!("a value too long for a view, number {id}")),
        );
        let array: ArrayRef = Arc::new(all);
        let rows: Vec<usize> = (0..names).collect();
        for _ in 0..4 {
            builder.vectorized_append(&array, &rows).unwrap();
        }
        let copied = builder.size();
        assert!(builder.share_repeated(&mut |_| true));
        assert!(builder.shares && builder.size() < copied);
        assert!(!builder.share_repeated(&mut |_| true));
        let actual = Box::new(builder).build();
        for round in 0..4 {
            assert_eq!(&actual.slice(round * names, names), &array);
        }
    }

    #[test]
    fn values_that_do_not_repeat_are_not_shared() {
        let distinct = |from: usize| -> ArrayRef {
            Arc::new(StringViewArray::from_iter_values((0..1000).map(|id| {
                format!("a value too long for a view, distinct {}", from + id)
            })))
        };
        let rows: Vec<usize> = (0..1000).collect();
        let mut builder = builder();
        for batch in 0..100 {
            builder
                .vectorized_append(&distinct(batch * 1000), &rows)
                .unwrap();
        }
        let size = builder.size();
        assert!(!builder.share_repeated(&mut |_| panic!("needs no room")));
        assert_eq!(builder.size(), size);

        // A column that follows one that shared its bytes stops looking.
        let mut next = self::builder();
        next.share_from_start();
        for batch in 0..100 {
            next.vectorized_append(&distinct(batch * 1000), &rows)
                .unwrap();
        }
        assert!(next.shared.is_none() && !next.shares);
    }

    #[test]
    fn shared_values_agree_with_the_values_appended() {
        for seed in 0..40 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut builder = builder();
            if rng.random_bool(0.3) {
                builder.share_from_start();
            }
            let distinct = rng.random_range(1..4000);
            let mut expected: Vec<Option<String>> = vec![];
            for _ in 0..rng.random_range(5..60) {
                match rng.random_range(0..12) {
                    0 if !expected.is_empty() => {
                        let n = rng.random_range(1..=expected.len());
                        let rest = expected.split_off(n);
                        assert_eq!(strings(&builder.take_n(n)), expected);
                        expected = rest;
                    }
                    1 if !expected.is_empty() => {
                        let picked: Vec<usize> =
                            (0..expected.len()).filter(|i| i % 3 == 1).collect();
                        let selection =
                            GroupSelection::try_from_indices(&picked, expected.len())
                                .unwrap();
                        assert_eq!(
                            strings(&builder.values_preserving(selection).unwrap()),
                            picked
                                .iter()
                                .map(|&i| expected[i].clone())
                                .collect::<Vec<_>>()
                        );
                    }
                    2 | 3 => {
                        builder.share_repeated(&mut |_| true);
                    }
                    _ => {
                        let nulls = if rng.random_bool(0.5) { 7 } else { u32::MAX };
                        let array = values(&mut rng, 3000, distinct, nulls);
                        let rows: Vec<usize> =
                            (0..3000).filter(|_| rng.random_bool(0.8)).collect();
                        let all = strings(&array);
                        let before = expected.len();
                        expected.extend(rows.iter().map(|&row| all[row].clone()));
                        builder.vectorized_append(&array, &rows).unwrap();

                        let groups: Vec<usize> = (before..expected.len()).collect();
                        let mut equal = make_true_buffer(rows.len());
                        builder.vectorized_equal_to(&groups, &array, &rows, &mut equal);
                        assert!(to_vec(&equal).iter().all(|equal| *equal));
                    }
                }
                assert_eq!(builder.len(), expected.len());
            }
            assert_eq!(strings(&Box::new(builder).build()), expected);
        }
    }

    #[test]
    fn test_byte_view_append_val() {
        let mut builder =
            ByteViewGroupValueBuilder::<StringViewType>::new().with_max_block_size(60);
        let builder_array = StringViewArray::from(vec![
            Some("this string is quite long"), // in buffer 0
            Some("foo"),
            None,
            Some("bar"),
            Some("this string is also quite long"), // buffer 0
            Some("this string is quite long"),      // buffer 1
            Some("bar"),
        ]);
        let builder_array: ArrayRef = Arc::new(builder_array);
        for row in 0..builder_array.len() {
            builder.append_val(&builder_array, row).unwrap();
        }

        let output = Box::new(builder).build();
        // should be 2 output buffers to hold all the data
        assert_eq!(output.as_string_view().data_buffers().len(), 2);
        assert_eq!(&output, &builder_array)
    }

    #[test]
    fn test_byte_view_equal_to() {
        let append = |builder: &mut ByteViewGroupValueBuilder<StringViewType>,
                      builder_array: &ArrayRef,
                      append_rows: &[usize]| {
            for &index in append_rows {
                builder.append_val(builder_array, index).unwrap();
            }
        };

        let equal_to =
            |builder: &mut ByteViewGroupValueBuilder<StringViewType>,
             lhs_rows: &[usize],
             input_array: &ArrayRef,
             rhs_rows: &[usize],
             equal_to_results: &mut BooleanBufferBuilder| {
                let iter = lhs_rows.iter().zip(rhs_rows.iter());
                for (idx, (&lhs_row, &rhs_row)) in iter.enumerate() {
                    equal_to_results
                        .set_bit(idx, builder.equal_to(lhs_row, input_array, rhs_row));
                }
            };

        test_byte_view_equal_to_internal(append, equal_to);
    }

    #[test]
    fn test_byte_view_vectorized_equal_to() {
        let append = |builder: &mut ByteViewGroupValueBuilder<StringViewType>,
                      builder_array: &ArrayRef,
                      append_rows: &[usize]| {
            builder
                .vectorized_append(builder_array, append_rows)
                .unwrap();
        };

        let equal_to =
            |builder: &mut ByteViewGroupValueBuilder<StringViewType>,
             lhs_rows: &[usize],
             input_array: &ArrayRef,
             rhs_rows: &[usize],
             equal_to_results: &mut BooleanBufferBuilder| {
                builder.vectorized_equal_to(
                    lhs_rows,
                    input_array,
                    rhs_rows,
                    equal_to_results,
                );
            };

        test_byte_view_equal_to_internal(append, equal_to);
    }

    #[test]
    fn test_byte_view_vectorized_operation_special_case() {
        // Test the special `all nulls` or `not nulls` input array case
        // for vectorized append and equal to

        let mut builder =
            ByteViewGroupValueBuilder::<StringViewType>::new().with_max_block_size(60);

        // All nulls input array
        let all_nulls_input_array = Arc::new(StringViewArray::from(vec![
            Option::<&str>::None,
            None,
            None,
            None,
            None,
        ])) as _;
        builder
            .vectorized_append(&all_nulls_input_array, &[0, 1, 2, 3, 4])
            .unwrap();

        let mut equal_to_results = make_true_buffer(all_nulls_input_array.len());
        builder.vectorized_equal_to(
            &[0, 1, 2, 3, 4],
            &all_nulls_input_array,
            &[0, 1, 2, 3, 4],
            &mut equal_to_results,
        );
        let results = to_vec(&equal_to_results);

        assert!(results[0]);
        assert!(results[1]);
        assert!(results[2]);
        assert!(results[3]);
        assert!(results[4]);

        // All not nulls input array
        let all_not_nulls_input_array = Arc::new(StringViewArray::from(vec![
            Some("stringview1"),
            Some("stringview2"),
            Some("stringview3"),
            Some("stringview4"),
            Some("stringview5"),
        ])) as _;
        builder
            .vectorized_append(&all_not_nulls_input_array, &[0, 1, 2, 3, 4])
            .unwrap();

        let mut equal_to_results = make_true_buffer(all_not_nulls_input_array.len());
        builder.vectorized_equal_to(
            &[5, 6, 7, 8, 9],
            &all_not_nulls_input_array,
            &[0, 1, 2, 3, 4],
            &mut equal_to_results,
        );
        let results = to_vec(&equal_to_results);

        assert!(results[0]);
        assert!(results[1]);
        assert!(results[2]);
        assert!(results[3]);
        assert!(results[4]);
    }

    fn test_byte_view_equal_to_internal<A, E>(mut append: A, mut equal_to: E)
    where
        A: FnMut(&mut ByteViewGroupValueBuilder<StringViewType>, &ArrayRef, &[usize]),
        E: FnMut(
            &mut ByteViewGroupValueBuilder<StringViewType>,
            &[usize],
            &ArrayRef,
            &[usize],
            &mut BooleanBufferBuilder,
        ),
    {
        // Will cover such cases:
        //   - exist null, input not null
        //   - exist null, input null; values not equal
        //   - exist null, input null; values equal
        //   - exist not null, input null
        //   - exist not null, input not null; value lens not equal
        //   - exist not null, input not null; value not equal(inlined case)
        //   - exist not null, input not null; value equal(inlined case)
        //
        //   - exist not null, input not null; value not equal
        //     (non-inlined case + prefix not equal)
        //
        //   - exist not null, input not null; value not equal
        //     (non-inlined case + value in `completed`)
        //
        //   - exist not null, input not null; value equal
        //     (non-inlined case + value in `completed`)
        //
        //   - exist not null, input not null; value not equal
        //     (non-inlined case + value in `in_progress`)
        //
        //   - exist not null, input not null; value equal
        //     (non-inlined case + value in `in_progress`)

        // Set the block size to 40 for ensuring some unlined values are in `in_progress`,
        // and some are in `completed`, so both two branches in `value` function can be covered.
        let mut builder =
            ByteViewGroupValueBuilder::<StringViewType>::new().with_max_block_size(60);
        let builder_array = Arc::new(StringViewArray::from(vec![
            None,
            None,
            None,
            Some("foo"),
            Some("bazz"),
            Some("foo"),
            Some("bar"),
            Some("I am a long string for test eq in completed"),
            Some("I am a long string for test eq in progress"),
        ])) as ArrayRef;
        append(&mut builder, &builder_array, &[0, 1, 2, 3, 4, 5, 6, 7, 8]);

        // Define input array
        let (views, buffer, _nulls) = StringViewArray::from(vec![
            Some("foo"),
            Some("bar"),
            None,
            None,
            Some("baz"),
            Some("oof"),
            Some("bar"),
            Some("i am a long string for test eq in completed"),
            Some("I am a long string for test eq in COMPLETED"),
            Some("I am a long string for test eq in completed"),
            Some("I am a long string for test eq in PROGRESS"),
            Some("I am a long string for test eq in progress"),
        ])
        .into_parts();

        // explicitly build a null buffer where one of the null values also happens to match
        let mut nulls = NullBufferBuilder::new(9);
        nulls.append_non_null();
        nulls.append_null();
        nulls.append_null();
        nulls.append_null();
        nulls.append_non_null();
        nulls.append_non_null();
        nulls.append_non_null();
        nulls.append_non_null();
        nulls.append_non_null();
        nulls.append_non_null();
        nulls.append_non_null();
        nulls.append_non_null();
        let input_array =
            Arc::new(StringViewArray::new(views, buffer, nulls.finish())) as ArrayRef;

        // Check
        let mut equal_to_results = make_true_buffer(input_array.len());
        equal_to(
            &mut builder,
            &[0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8],
            &input_array,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            &mut equal_to_results,
        );
        let results = to_vec(&equal_to_results);

        assert!(!results[0]);
        assert!(results[1]);
        assert!(results[2]);
        assert!(!results[3]);
        assert!(!results[4]);
        assert!(!results[5]);
        assert!(results[6]);
        assert!(!results[7]);
        assert!(!results[8]);
        assert!(results[9]);
        assert!(!results[10]);
        assert!(results[11]);
    }

    #[test]
    fn test_byte_view_take_n() {
        // ####### Define cases and init #######

        // `take_n` is really complex, we should consider and test following situations:
        //   1. Take nulls
        //   2. Take all `inlined`s
        //   3. Take non-inlined + partial last buffer in `completed`
        //   4. Take non-inlined + whole last buffer in `completed`
        //   5. Take non-inlined + partial last `in_progress`
        //   6. Take non-inlined + whole last buffer in `in_progress`
        //   7. Take all views at once

        let mut builder =
            ByteViewGroupValueBuilder::<StringViewType>::new().with_max_block_size(60);
        let input_array = StringViewArray::from(vec![
            //  Test situation 1
            None,
            None,
            // Test situation 2 (also test take null together)
            None,
            Some("foo"),
            Some("bar"),
            // Test situation 3 (also test take null + inlined)
            None,
            Some("foo"),
            Some("this string is quite long"),
            Some("this string is also quite long"),
            // Test situation 4 (also test take null + inlined)
            None,
            Some("bar"),
            Some("this string is quite long"),
            // Test situation 5 (also test take null + inlined)
            None,
            Some("foo"),
            Some("another string that is is quite long"),
            Some("this string not so long"),
            // Test situation 6 (also test take null + inlined + insert again after taking)
            None,
            Some("bar"),
            Some("this string is quite long"),
            // Insert 4 and just take 3 to ensure it will go the path of situation 6
            None,
            // Finally, we create a new builder,  insert the whole array and then
            // take whole at once for testing situation 7
        ]);

        let input_array: ArrayRef = Arc::new(input_array);
        let first_ones_to_append = 16; // For testing situation 1~5
        let second_ones_to_append = 4; // For testing situation 6
        let final_ones_to_append = input_array.len(); // For testing situation 7

        // ####### Test situation 1~5 #######
        for row in 0..first_ones_to_append {
            builder.append_val(&input_array, row).unwrap();
        }

        assert_eq!(builder.completed.len(), 2);
        assert_eq!(builder.in_progress.len(), 59);

        // Situation 1
        let taken_array = builder.take_n(2);
        assert_eq!(&taken_array, &input_array.slice(0, 2));

        // Situation 2
        let taken_array = builder.take_n(3);
        assert_eq!(&taken_array, &input_array.slice(2, 3));

        // Situation 3
        let taken_array = builder.take_n(3);
        assert_eq!(&taken_array, &input_array.slice(5, 3));

        let taken_array = builder.take_n(1);
        assert_eq!(&taken_array, &input_array.slice(8, 1));

        // Situation 4
        let taken_array = builder.take_n(3);
        assert_eq!(&taken_array, &input_array.slice(9, 3));

        // Situation 5
        let taken_array = builder.take_n(3);
        assert_eq!(&taken_array, &input_array.slice(12, 3));

        let taken_array = builder.take_n(1);
        assert_eq!(&taken_array, &input_array.slice(15, 1));

        // ####### Test situation 6 #######
        assert!(builder.completed.is_empty());
        assert!(builder.in_progress.is_empty());
        assert!(builder.views.is_empty());

        for row in first_ones_to_append..first_ones_to_append + second_ones_to_append {
            builder.append_val(&input_array, row).unwrap();
        }

        assert!(builder.completed.is_empty());
        assert_eq!(builder.in_progress.len(), 25);

        let taken_array = builder.take_n(3);
        assert_eq!(&taken_array, &input_array.slice(16, 3));

        // ####### Test situation 7 #######
        // Create a new builder
        let mut builder =
            ByteViewGroupValueBuilder::<StringViewType>::new().with_max_block_size(60);

        for row in 0..final_ones_to_append {
            builder.append_val(&input_array, row).unwrap();
        }

        assert_eq!(builder.completed.len(), 3);
        assert_eq!(builder.in_progress.len(), 25);

        let taken_array = builder.take_n(final_ones_to_append);
        assert_eq!(&taken_array, &input_array);
    }

    #[test]
    fn test_byte_view_take_n_partial_completed_nonzero_index() {
        let mut builder =
            ByteViewGroupValueBuilder::<StringViewType>::new().with_max_block_size(30);
        let input_array = StringViewArray::from(vec![
            Some("aaaaaaaaaaaaaa"),
            Some("bbbbbbbbbbbbbb"),
            Some("cccccccccccccc"),
            Some("dddddddddddddd"),
            Some("eeeeeeeeeeeeee"),
        ]);
        let input_array: ArrayRef = Arc::new(input_array);

        for row in 0..input_array.len() {
            builder.append_val(&input_array, row).unwrap();
        }

        assert_eq!(builder.completed.len(), 2);
        assert_eq!(builder.in_progress.len(), 14);

        let taken_array = builder.take_n(3);
        assert_eq!(&taken_array, &input_array.slice(0, 3));
    }
}
