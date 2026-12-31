// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sorts batches by numeric keys, packed into one integer per row.
//!
//! The values of a key column usually span a small part of what their type
//! holds: a year of dates takes 9 bits, 100,000 ids take 17. The distances of the
//! values from the least one, side by side, order like the rows do, and often fit
//! in an integer together. Sorting such integers takes a few passes over them,
//! however many key columns there are, and compares no rows.
//!
//! [`KeyPacking`] packs the keys of groups and joins, which only have to be equal
//! when the rows are. Here their order counts: the first column takes the highest
//! bits, and NULLs and the direction of a column decide its codes.
//!
//! [`KeyPacking`]: datafusion_physical_expr_common::packed_keys::KeyPacking

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, Int8Array, RecordBatch,
    RecordBatchOptions, UInt32Array,
};
use arrow::compute::{SortColumn, SortOptions, cast, interleave, max, min};
use arrow::datatypes::{
    DataType, Decimal32Type, Decimal64Type, Decimal128Type, Float32Type, Float64Type,
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type,
};
use datafusion_common::Result;
use datafusion_execution::memory_pool::MemoryReservation;
use num_traits::AsPrimitive;

use crate::metrics::Time;
use crate::sorts::builder::retry_interleave;

/// Below this many rows, comparing the packed keys is faster than passes over them.
const MIN_RADIX_ROWS: usize = 512;

/// About how many rows one [`PackedSorter::step`] works on while it packs.
const ROWS_PER_STEP: usize = 1 << 20;

/// Calls `$body` with `$t` as the type of the integers `$array` holds, which come
/// from [`as_integers`].
macro_rules! with_integers {
    ($array:expr, $t:ident => $body:expr) => {
        match $array.data_type() {
            DataType::Int8 => {
                type $t = Int8Type;
                $body
            }
            DataType::Int16 => {
                type $t = Int16Type;
                $body
            }
            DataType::Int32 => {
                type $t = Int32Type;
                $body
            }
            DataType::Int64 => {
                type $t = Int64Type;
                $body
            }
            DataType::UInt8 => {
                type $t = UInt8Type;
                $body
            }
            DataType::UInt16 => {
                type $t = UInt16Type;
                $body
            }
            DataType::UInt32 => {
                type $t = UInt32Type;
                $body
            }
            DataType::UInt64 => {
                type $t = UInt64Type;
                $body
            }
            DataType::Decimal128(_, _) => {
                type $t = Decimal128Type;
                $body
            }
            other => unreachable!("not integers: {other}"),
        }
    };
}

/// Whether keys of `data_type` can be packed.
pub(super) fn can_pack(data_type: &DataType) -> bool {
    use DataType::*;
    matches!(
        data_type,
        Boolean
            | Int8
            | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Float32
            | Float64
            | Date32
            | Date64
            | Time32(_)
            | Time64(_)
            | Timestamp(_, _)
            | Duration(_)
            | Decimal32(_, _)
            | Decimal64(_, _)
            | Decimal128(_, _)
    )
}

/// `array`, whose type [`can_pack`], as integers that order like its values.
fn as_integers(array: &ArrayRef) -> Result<ArrayRef> {
    use DataType::*;
    Ok(match array.data_type() {
        Boolean => Arc::new(Int8Array::from_iter(
            array.as_boolean().iter().map(|value| value.map(i8::from)),
        )),
        // The integers that order like `total_cmp`, which sorts use for floats
        Float32 => Arc::new(array.as_primitive::<Float32Type>().unary::<_, Int32Type>(
            |value| {
                let bits = value.to_bits() as i32;
                bits ^ (((bits >> 31) as u32) >> 1) as i32
            },
        )),
        Float64 => Arc::new(array.as_primitive::<Float64Type>().unary::<_, Int64Type>(
            |value| {
                let bits = value.to_bits() as i64;
                bits ^ (((bits >> 63) as u64) >> 1) as i64
            },
        )),
        Decimal32(_, _) => Arc::new(
            array
                .as_primitive::<Decimal32Type>()
                .reinterpret_cast::<Int32Type>(),
        ),
        Decimal64(_, _) => Arc::new(
            array
                .as_primitive::<Decimal64Type>()
                .reinterpret_cast::<Int64Type>(),
        ),
        Date32 | Time32(_) => cast(array, &Int32)?,
        Date64 | Time64(_) | Timestamp(_, _) | Duration(_) => cast(array, &Int64)?,
        _ => Arc::clone(array),
    })
}

/// How the values of a key column become codes that order like them.
#[derive(Debug, Clone, Copy)]
struct Coding {
    least: i128,
    greatest: i128,
    options: SortOptions,
    /// Whether NULLs take a code of their own.
    nullable: bool,
}

impl Coding {
    fn new<'a>(arrays: impl Iterator<Item = &'a ArrayRef>, options: SortOptions) -> Self {
        let mut range: Option<(i128, i128)> = None;
        let mut nullable = false;
        for array in arrays {
            nullable |= array.null_count() > 0;
            if let Some((least, greatest)) =
                with_integers!(array, T => value_range::<T>(array))
            {
                range = Some(match range {
                    Some((low, high)) => (low.min(least), high.max(greatest)),
                    None => (least, greatest),
                });
            }
        }
        let (least, greatest) = range.unwrap_or_default();
        Self {
            least,
            greatest,
            options,
            nullable,
        }
    }

    /// The largest code, or `None` if it does not fit.
    fn largest_code(&self) -> Option<u64> {
        let width = self.greatest.wrapping_sub(self.least) as u128;
        u64::try_from(width)
            .ok()?
            .checked_add(u64::from(self.nullable))
    }

    /// Moves `keys` up by `bits` and puts the codes of `array` below.
    fn append_codes<T>(&self, array: &ArrayRef, bits: u32, keys: &mut [u64])
    where
        T: ArrowPrimitiveType,
        T::Native: AsPrimitive<u64>,
    {
        let array = array.as_primitive::<T>();
        // The distances fit in 64 bits, so that wrapping the operands is harmless.
        let (least, greatest) = (self.least as u64, self.greatest as u64);
        let first = u64::from(self.nullable && self.options.nulls_first);
        let descending = self.options.descending;
        let code = |value: T::Native| {
            let value: u64 = value.as_();
            let distance = if descending {
                greatest.wrapping_sub(value)
            } else {
                value.wrapping_sub(least)
            };
            distance.wrapping_add(first)
        };
        // A column that takes all bits is the only one that takes any.
        let append = |key: &mut u64, code| *key = key.unbounded_shl(bits) | code;
        let rows = keys.iter_mut().zip(array.values());
        match array.nulls().filter(|nulls| nulls.null_count() > 0) {
            None => rows.for_each(|(key, value)| append(key, code(*value))),
            Some(nulls) => {
                let null = if self.options.nulls_first {
                    0
                } else {
                    (greatest.wrapping_sub(least)).wrapping_add(1)
                };
                rows.zip(nulls).for_each(|((key, value), valid)| {
                    append(key, if valid { code(*value) } else { null })
                });
            }
        }
    }
}

fn value_range<T>(array: &ArrayRef) -> Option<(i128, i128)>
where
    T: ArrowPrimitiveType,
    T::Native: AsPrimitive<i128>,
{
    let array = array.as_primitive::<T>();
    Some((min(array)?.as_(), max(array)?.as_()))
}

/// The key columns of some batches, when each row of them fits in 64 bits.
#[derive(Debug)]
pub(super) struct PackedKeys {
    /// The key columns of each batch, as integers.
    batches: Vec<Vec<ArrayRef>>,
    /// The coding of each key column, and the bits its codes take.
    columns: Vec<(Coding, u32)>,
    rows: usize,
    ids: RowIds,
}

/// Numbers rows by the batch and their place in it.
#[derive(Debug, Clone, Copy)]
struct RowIds {
    batch_bits: u32,
    row_bits: u32,
}

impl RowIds {
    fn bits(&self) -> u32 {
        self.batch_bits + self.row_bits
    }

    fn id(&self, batch: usize, row: usize) -> u64 {
        (batch as u64).unbounded_shl(self.row_bits) | row as u64
    }

    /// The batch and row of `id`, which can have other bits above.
    fn locate(&self, id: u64) -> (usize, usize) {
        let low = |value: u64, bits: u32| value & !u64::MAX.unbounded_shl(bits);
        (
            low(id.unbounded_shr(self.row_bits), self.batch_bits) as usize,
            low(id, self.row_bits) as usize,
        )
    }
}

/// How many bits the values up to `largest` take.
fn bits_of(largest: u64) -> u32 {
    u64::BITS - largest.leading_zeros()
}

impl PackedKeys {
    /// The keys of batches whose sort columns are `batches`. Returns `None` if a
    /// column is not of a type that [`can_pack`], or a row takes more than 64 bits.
    pub(super) fn try_new(batches: &[Vec<SortColumn>]) -> Result<Option<Self>> {
        let Some(first) = batches.first() else {
            return Ok(None);
        };
        let mut columns = batches.iter().flatten();
        if !columns.all(|column| can_pack(column.values.data_type())) {
            return Ok(None);
        }
        let options = first
            .iter()
            .map(|column| column.options.unwrap_or_default())
            .collect::<Vec<_>>();
        let batches = batches
            .iter()
            .map(|columns| {
                columns
                    .iter()
                    .map(|column| as_integers(&column.values))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;

        let mut columns = Vec::with_capacity(options.len());
        let mut key_bits = 0;
        for (index, options) in options.into_iter().enumerate() {
            let coding = Coding::new(batches.iter().map(|batch| &batch[index]), options);
            let Some(largest) = coding.largest_code() else {
                return Ok(None);
            };
            let bits = bits_of(largest);
            key_bits += bits;
            if key_bits > u64::BITS {
                return Ok(None);
            }
            columns.push((coding, bits));
        }
        let lens = || batches.iter().map(|batch| batch[0].len());
        let ids = RowIds {
            batch_bits: bits_of(batches.len() as u64 - 1),
            row_bits: bits_of(lens().max().unwrap_or(0).saturating_sub(1) as u64),
        };
        // The passes count rows in 32 bits
        if u32::try_from(lens().sum::<usize>()).is_err() {
            return Ok(None);
        }
        Ok(Some(Self {
            rows: lens().sum(),
            batches,
            columns,
            ids,
        }))
    }

    fn key_bits(&self) -> u32 {
        self.columns.iter().map(|(_, bits)| bits).sum()
    }

    /// Whether a key and the number of its row fit in one integer.
    fn fits_with_id(&self) -> bool {
        self.key_bits() + self.ids.bits() <= u64::BITS
    }

    /// The bytes that sorting the keys takes. Half of them stay taken by the order.
    pub(super) fn workspace_bytes(&self) -> usize {
        let row = if self.fits_with_id() {
            size_of::<u64>()
        } else {
            size_of::<(u64, u64)>()
        };
        2 * row * self.rows
    }

    /// A sorter of these keys, with all of the work ahead of it.
    pub(super) fn into_sorter(self) -> PackedSorter {
        if self.fits_with_id() {
            PackedSorter::Narrow(RadixSort::new(self))
        } else {
            PackedSorter::Wide(RadixSort::new(self))
        }
    }

    /// The packed keys of the rows of `batch`.
    fn pack(&self, batch: usize, keys: &mut Vec<u64>) {
        keys.clear();
        keys.resize(self.batches[batch][0].len(), 0);
        for (array, (coding, bits)) in self.batches[batch].iter().zip(&self.columns) {
            with_integers!(array, T => coding.append_codes::<T>(array, *bits, keys));
        }
    }
}

/// A row to sort: its packed key and its number (see [`RowIds`]).
pub(super) trait Element: Copy + Default + Ord {
    /// Whether the number takes the low bits of [`Self::bits`].
    const ID_IN_BITS: bool;

    fn new(key: u64, id: u64, id_bits: u32) -> Self;

    /// What the passes sort by.
    fn bits(self) -> u64;

    /// The number, with any bits above it.
    fn id(self) -> u64;
}

impl Element for u64 {
    const ID_IN_BITS: bool = true;

    fn new(key: u64, id: u64, id_bits: u32) -> Self {
        key.unbounded_shl(id_bits) | id
    }

    fn bits(self) -> u64 {
        self
    }

    fn id(self) -> u64 {
        self
    }
}

impl Element for (u64, u64) {
    const ID_IN_BITS: bool = false;

    fn new(key: u64, id: u64, _id_bits: u32) -> Self {
        (key, id)
    }

    fn bits(self) -> u64 {
        self.0
    }

    fn id(self) -> u64 {
        self.1
    }
}

/// Sorts the rows of [`PackedKeys`] in steps, between which other work can run.
#[derive(Debug)]
pub(super) enum PackedSorter {
    Narrow(RadixSort<u64>),
    Wide(RadixSort<(u64, u64)>),
}

impl PackedSorter {
    /// Does some of the work and returns whether any is left.
    pub(super) fn step(&mut self) -> bool {
        match self {
            Self::Narrow(sort) => sort.step(),
            Self::Wide(sort) => sort.step(),
        }
    }

    /// Does the rest of the work. Rows with equal keys keep their order.
    pub(super) fn finish(mut self) -> PackedOrder {
        while self.step() {}
        match self {
            Self::Narrow(sort) => PackedOrder {
                ids: sort.keys.ids,
                rows: OrderedRows::Narrow(sort.rows),
            },
            Self::Wide(sort) => PackedOrder {
                ids: sort.keys.ids,
                rows: OrderedRows::Wide(sort.rows),
            },
        }
    }
}

/// The rows of some batches in the order of their keys.
#[derive(Debug)]
pub(super) struct PackedOrder {
    ids: RowIds,
    rows: OrderedRows,
}

#[derive(Debug)]
enum OrderedRows {
    Narrow(Vec<u64>),
    Wide(Vec<(u64, u64)>),
}

impl PackedOrder {
    pub(super) fn len(&self) -> usize {
        match &self.rows {
            OrderedRows::Narrow(rows) => rows.len(),
            OrderedRows::Wide(rows) => rows.len(),
        }
    }

    /// The rows of the only batch in order.
    pub(super) fn indices(&self) -> UInt32Array {
        debug_assert_eq!(self.ids.batch_bits, 0);
        let index = |id| self.ids.locate(id).1 as u32;
        match &self.rows {
            OrderedRows::Narrow(rows) => {
                UInt32Array::from_iter_values(rows.iter().map(|row| index(row.id())))
            }
            OrderedRows::Wide(rows) => {
                UInt32Array::from_iter_values(rows.iter().map(|row| index(row.id())))
            }
        }
    }

    /// The batches and the rows in them that come at `range`.
    pub(super) fn rows(&self, range: Range<usize>) -> Vec<(usize, usize)> {
        let locate = |id| self.ids.locate(id);
        match &self.rows {
            OrderedRows::Narrow(rows) => {
                rows[range].iter().map(|row| locate(row.id())).collect()
            }
            OrderedRows::Wide(rows) => {
                rows[range].iter().map(|row| locate(row.id())).collect()
            }
        }
    }
}

/// Gathers the rows of `batches` in `order` into batches of `batch_size` rows.
pub(super) struct GatherInOrder {
    pub(super) batches: Vec<RecordBatch>,
    pub(super) order: PackedOrder,
    pub(super) next_row: usize,
    pub(super) batch_size: usize,
    /// Covers `batches` and `order`.
    pub(super) reservation: MemoryReservation,
    pub(super) elapsed_compute: Time,
}

impl GatherInOrder {
    fn gather(&mut self) -> Result<RecordBatch> {
        let end = self.order.len().min(self.next_row + self.batch_size);
        let rows = self.order.rows(self.next_row..end);
        let schema = self.batches[0].schema();
        let (taken, columns) = retry_interleave(rows.len(), rows.len(), |count| {
            (0..schema.fields().len())
                .map(|column| {
                    let arrays = self
                        .batches
                        .iter()
                        .map(|batch| batch.column(column).as_ref())
                        .collect::<Vec<_>>();
                    Ok(interleave(&arrays, &rows[..count])?)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        self.next_row += taken;
        let options = RecordBatchOptions::new().with_row_count(Some(taken));
        Ok(RecordBatch::try_new_with_options(
            schema, columns, &options,
        )?)
    }
}

impl Iterator for GatherInOrder {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_row >= self.order.len() {
            return None;
        }
        let elapsed_compute = self.elapsed_compute.clone();
        let _timer = elapsed_compute.timer();
        let batch = self.gather();
        if batch.is_err() || self.next_row >= self.order.len() {
            self.next_row = self.order.len();
            self.batches = Vec::new();
            self.reservation.free();
        }
        Some(batch)
    }
}

/// A sort by the digits of the packed keys, the least significant first. Each
/// pass keeps the order of rows whose digits are equal.
#[derive(Debug)]
pub(super) struct RadixSort<T> {
    keys: PackedKeys,
    /// The batches before this one are packed into `rows`.
    packed: usize,
    rows: Vec<T>,
    scratch: Vec<T>,
    /// The passes ahead in reverse, planned once all batches are packed.
    passes: Option<Vec<Pass>>,
}

/// Moves rows to where those with their digit begin.
#[derive(Debug)]
struct Pass {
    shift: u32,
    starts: Vec<u32>,
}

impl Pass {
    fn digit(&self, bits: u64) -> usize {
        (bits >> self.shift) as usize & (self.starts.len() - 1)
    }
}

impl<T: Element> RadixSort<T> {
    fn new(keys: PackedKeys) -> Self {
        Self {
            packed: 0,
            rows: Vec::with_capacity(keys.rows),
            scratch: Vec::new(),
            passes: None,
            keys,
        }
    }

    fn step(&mut self) -> bool {
        if self.packed < self.keys.batches.len() {
            self.pack();
            return true;
        }
        match &mut self.passes {
            None => {
                let passes = self.plan();
                // The arrays are not needed any more
                self.keys.batches = Vec::new();
                self.packed = 0;
                if !passes.is_empty() {
                    self.scratch = vec![T::default(); self.rows.len()];
                }
                self.passes = Some(passes);
            }
            Some(passes) => {
                if let Some(mut pass) = passes.pop() {
                    for row in &self.rows {
                        let digit = pass.digit(row.bits());
                        let place = &mut pass.starts[digit];
                        self.scratch[*place as usize] = *row;
                        *place += 1;
                    }
                    std::mem::swap(&mut self.rows, &mut self.scratch);
                }
            }
        }
        let more = self
            .passes
            .as_ref()
            .is_some_and(|passes| !passes.is_empty());
        if !more {
            self.scratch = Vec::new();
        }
        more
    }

    /// Packs the keys of about [`ROWS_PER_STEP`] more rows.
    fn pack(&mut self) {
        let id_bits = self.keys.ids.bits();
        let end = self.rows.len() + ROWS_PER_STEP;
        let mut keys = Vec::new();
        while self.packed < self.keys.batches.len() && self.rows.len() < end {
            let first = self.keys.ids.id(self.packed, 0);
            self.keys.pack(self.packed, &mut keys);
            self.rows.extend(
                keys.iter()
                    .zip(first..)
                    .map(|(key, id)| T::new(*key, id, id_bits)),
            );
            self.packed += 1;
        }
    }

    /// The passes that sort the rows, the last one first. Sorts the rows right away
    /// and returns none if there are few.
    fn plan(&mut self) -> Vec<Pass> {
        if self.rows.is_sorted() {
            return Vec::new();
        }
        if self.rows.len() < MIN_RADIX_ROWS {
            // The numbers of the rows decide between equal keys
            self.rows.sort_unstable();
            return Vec::new();
        }
        let first_bit = if T::ID_IN_BITS {
            self.keys.ids.bits()
        } else {
            0
        };
        let key_bits = self.keys.key_bits();
        // Digits of more bits save passes and take more counters
        let cost = |digit_bits: &u32| {
            key_bits.div_ceil(*digit_bits) as usize
                * (self.rows.len() + (1 << digit_bits))
        };
        let digit_bits = (8..=11).min_by_key(cost).unwrap_or(8);
        let mut passes = (0..key_bits.div_ceil(digit_bits))
            .rev()
            .map(|digit| Pass {
                shift: first_bit + digit * digit_bits,
                starts: vec![0; 1 << digit_bits],
            })
            .collect::<Vec<_>>();
        for row in &self.rows {
            for pass in &mut passes {
                let digit = pass.digit(row.bits());
                pass.starts[digit] += 1;
            }
        }
        let rows = self.rows.len() as u32;
        // A digit that all rows share sorts nothing
        passes.retain(|pass| !pass.starts.contains(&rows));
        for pass in &mut passes {
            let mut start = 0;
            for count in &mut pass.starts {
                start += std::mem::replace(count, start);
            }
        }
        passes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::{
        BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array,
        Int32Array, Int64Array, StringArray, TimestampMicrosecondArray, UInt64Array,
    };
    use arrow::compute::LexicographicalComparator;

    /// A number below `range` that looks random, or `None` for some rows if `nulls`.
    fn number(row: usize, column: usize, range: u64, nulls: bool) -> Option<u64> {
        let mut value = (row * 31 + column * 7 + 1) as u64;
        for _ in 0..3 {
            value ^= value << 13;
            value ^= value >> 7;
            value ^= value << 17;
        }
        (!nulls || !value.is_multiple_of(11)).then_some(value % range)
    }

    /// Columns of `rows` rows of every type, with values from a small range in half of them.
    fn columns(rows: usize, nulls: bool) -> Vec<ArrayRef> {
        let values =
            |column, range| (0..rows).map(move |row| number(row, column, range, nulls));
        vec![
            Arc::new(Int32Array::from_iter(
                values(0, 90).map(|v| v.map(|v| v as i32 - 45)),
            )),
            Arc::new(Int64Array::from_iter(
                values(1, 1 << 40).map(|v| v.map(|v| v as i64 - (1 << 39))),
            )),
            Arc::new(Date32Array::from_iter(
                values(2, 365).map(|v| v.map(|v| v as i32 + 11_000)),
            )),
            Arc::new(BooleanArray::from_iter(
                values(3, 2).map(|v| v.map(|v| v == 1)),
            )),
            Arc::new(Float32Array::from_iter(values(4, 6).map(|v| {
                v.map(|v| {
                    [0.0, -0.0, -1.5, f32::NAN, f32::NEG_INFINITY, -f32::NAN][v as usize]
                })
            }))),
            Arc::new(Float64Array::from_iter(
                values(5, 1 << 20).map(|v| v.map(|v| v as f64 - 500_000.5)),
            )),
            Arc::new(Decimal128Array::from_iter(
                values(6, 1 << 30).map(|v| v.map(|v| v as i128 - (1 << 70))),
            )),
            Arc::new(TimestampMicrosecondArray::from_iter(
                values(7, u64::MAX).map(|v| v.map(|v| v as i64)),
            )),
            Arc::new(UInt64Array::from_iter(values(8, 1000))),
            Arc::new(Int64Array::from_iter(
                values(9, 5)
                    .map(|v| v.map(|v| [i64::MIN, i64::MAX, 0, -1, 1][v as usize])),
            )),
        ]
    }

    fn sort_columns(columns: &[ArrayRef], options: usize) -> Vec<SortColumn> {
        columns
            .iter()
            .enumerate()
            .map(|(index, values)| SortColumn {
                values: Arc::clone(values),
                options: Some(SortOptions::new((options + index) % 2 == 1, options >= 2)),
            })
            .collect()
    }

    /// Sorts `columns` cut into batches of the given sizes and checks the order.
    /// Returns whether the keys could be packed.
    fn check(columns: &[SortColumn], sizes: &[usize]) -> Result<bool> {
        let mut start = 0;
        let batches = sizes
            .iter()
            .map(|size| {
                let columns = columns
                    .iter()
                    .map(|column| SortColumn {
                        values: column.values.slice(start, *size),
                        options: column.options,
                    })
                    .collect::<Vec<_>>();
                start += size;
                columns
            })
            .collect::<Vec<_>>();
        assert_eq!(start, columns[0].values.len());
        let Some(keys) = PackedKeys::try_new(&batches)? else {
            return Ok(false);
        };
        let order = keys.into_sorter().finish();
        assert_eq!(order.len(), start);
        if sizes.len() == 1 {
            let rows = order.rows(0..start).into_iter().map(|(_, row)| row as u32);
            assert!(rows.eq(order.indices().values().iter().copied()));
        }
        let starts = sizes
            .iter()
            .scan(0, |next, size| {
                let start = *next;
                *next += size;
                Some(start)
            })
            .collect::<Vec<_>>();
        let rows = order
            .rows(0..start)
            .into_iter()
            .map(|(batch, row)| starts[batch] + row)
            .collect::<Vec<_>>();
        let comparator = LexicographicalComparator::try_new(columns)?;
        for pair in rows.windows(2) {
            let order = comparator.compare(pair[0], pair[1]);
            assert!(order.then(pair[0].cmp(&pair[1])).is_lt(), "{pair:?}");
        }
        Ok(true)
    }

    #[test]
    fn sorts_like_the_columns_compare() -> Result<()> {
        let mut packed = 0;
        for (rows, sizes) in [
            (1, vec![1]),
            (2, vec![1, 1]),
            (300, vec![300]),
            (300, vec![7, 0, 193, 100]),
            (5000, vec![5000]),
            (5000, vec![1, 2999, 1000, 0, 1000]),
        ] {
            for nulls in [false, true] {
                let all = columns(rows, nulls);
                for first in 0..all.len() {
                    for second in 0..all.len() {
                        for options in 0..4 {
                            let mut keys = vec![Arc::clone(&all[first])];
                            if first != second {
                                keys.push(Arc::clone(&all[second]));
                            }
                            let keys = sort_columns(&keys, options);
                            packed += usize::from(check(&keys, &sizes)?);
                        }
                    }
                }
            }
        }
        // Without NULLs every column fits on its own, and so do most pairs
        assert!(packed > 2500, "{packed}");
        Ok(())
    }

    #[test]
    fn packs_what_fits() -> Result<()> {
        let fits = |columns: Vec<ArrayRef>| -> Result<bool> {
            let rows = columns[0].len();
            check(&sort_columns(&columns, 0), &[rows])
        };
        let full: ArrayRef = Arc::new(Int64Array::from(vec![i64::MIN, 3, i64::MAX]));
        let null: ArrayRef =
            Arc::new(Int64Array::from(vec![Some(i64::MIN), None, Some(i64::MAX)]));
        let same: ArrayRef = Arc::new(Int32Array::from(vec![7, 7, 7]));
        let two: ArrayRef = Arc::new(Int32Array::from(vec![7, 8, 7]));
        let nothing: ArrayRef = Arc::new(Int32Array::from(vec![None, None, None]));
        let huge: ArrayRef =
            Arc::new(Decimal128Array::from(vec![i128::MIN, 0, i128::MAX]));
        assert!(fits(vec![Arc::clone(&full)])?);
        assert!(fits(vec![
            Arc::clone(&same),
            Arc::clone(&full),
            Arc::clone(&same)
        ])?);
        assert!(!fits(vec![Arc::clone(&full), Arc::clone(&two)])?);
        assert!(!fits(vec![null])?);
        assert!(!fits(vec![huge])?);
        let text: ArrayRef = Arc::new(StringArray::from(vec!["b", "a", "c"]));
        assert!(!fits(vec![Arc::clone(&two), text])?);
        assert!(fits(vec![Arc::clone(&nothing)])?);
        assert!(fits(vec![nothing, two, same])?);
        Ok(())
    }
}
