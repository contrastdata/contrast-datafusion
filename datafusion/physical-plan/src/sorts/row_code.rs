// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Codes by which a merge orders rows in the row format, mostly without reading
//! them.
//!
//! In a merge, every row that is compared comes after the row that was returned
//! last, or is equal to it. A [`RowCode`] tells where a row first differs from
//! such an earlier row, and what it has there. Of two rows with codes for the
//! same earlier row, the one that differs from it further back comes first. If
//! both first differ from it at the same place, the one with the lesser bytes
//! there comes first. Only if these are the same, too, the rows are compared,
//! from the bytes after them on.
//!
//! Whichever row comes first, the code of the other one is then also right for
//! that row as the earlier one:
//!
//! - If it was greater, the two rows differ first where the code says.
//! - If the codes were the same, comparing the rows found the place.
//!
//! So the rows that wait in a loser tree always have the codes to be compared
//! with the next row of the input whose row they lost to. This is known as
//! offset-value coding. Each byte of a row is compared about once, however many
//! inputs there are.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::buffer::ScalarBuffer;
use arrow::row::{RowConverter, Rows};
use datafusion_common::{Result, internal_datafusion_err};

use crate::sorts::cursor::MergeCode;

/// How many bytes of a row one code can hold. A place in a row is a multiple of it.
///
/// Many keys of two or three columns fit in it, so that few rows have to be read.
const CHUNK: usize = 14;

/// The first place that has no code of its own.
const FAR: usize = u16::MAX as usize - 2;

/// Where a row first differs from an earlier one, and its bytes there.
///
/// The upper 16 bits are greater the closer to the start the place is. The lower
/// 112 bits are the [`CHUNK`] bytes at that place, with zeros after the end of the
/// row. Rows that differ from chunk [`FAR`] on, or only in how many zeros they end
/// with, all have the code [`RowCode::FAR`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCode(u128);

impl RowCode {
    const FAR: Self = Self(1 << (8 * CHUNK));

    /// The code of a row that first differs from an earlier one in `chunk`, where it
    /// has `bytes`.
    #[inline(always)]
    fn new(chunk: usize, bytes: u128) -> Self {
        if chunk >= FAR {
            return Self::FAR;
        }
        let place = (u16::MAX as usize - 1 - chunk) as u128;
        Self((place << (8 * CHUNK)) | bytes)
    }

    /// The code of the first row of an input, for an earlier one before all rows.
    fn first(row: &[u8]) -> Self {
        Self::new(0, chunk_of(row, 0))
    }

    /// The code of `row` for the row `earlier`.
    #[inline(always)]
    fn after(earlier: &[u8], row: &[u8]) -> Self {
        let end = earlier.len().max(row.len());
        let mut chunk = 0;
        while chunk * CHUNK < end {
            let bytes = chunk_of(row, chunk);
            if bytes != chunk_of(earlier, chunk) {
                return Self::new(chunk, bytes);
            }
            chunk += 1;
        }
        if earlier.len() == row.len() {
            Self::EQUAL
        } else {
            Self::FAR
        }
    }

    /// Compares two rows that both have this code for the same earlier row.
    /// Returns the code of the greater one for the lesser one, too.
    pub(super) fn compare_rows(self, left: &[u8], right: &[u8]) -> (Ordering, Self) {
        let place = (self.0 >> (8 * CHUNK)) as usize;
        let same = if self == Self::FAR {
            FAR
        } else {
            u16::MAX as usize - place
        };
        let Some(at) = first_difference(left, right, same * CHUNK) else {
            // No row that a converter makes is the start of another one, but this
            // does not rely on it.
            let order = left.len().cmp(&right.len());
            let code = if order.is_eq() {
                Self::EQUAL
            } else {
                Self::FAR
            };
            return (order, code);
        };
        let chunk = at / CHUNK;
        let left_byte = left.get(at).copied().unwrap_or_default();
        let right_byte = right.get(at).copied().unwrap_or_default();
        if left_byte < right_byte {
            (Ordering::Less, Self::new(chunk, chunk_of(right, chunk)))
        } else {
            (Ordering::Greater, Self::new(chunk, chunk_of(left, chunk)))
        }
    }
}

impl MergeCode for RowCode {
    const EQUAL: Self = Self(0);
    const FINISHED: Self = Self(u128::MAX);

    #[inline(always)]
    fn compare(self, other: Self) -> Option<Ordering> {
        if self != other {
            Some(self.0.cmp(&other.0))
        } else if self == Self::EQUAL {
            Some(Ordering::Equal)
        } else if self == Self::FINISHED {
            Some(Ordering::Greater)
        } else {
            None
        }
    }
}

/// The [`CHUNK`] bytes of `row` at a place, with zeros after its end.
#[inline(always)]
fn chunk_of(row: &[u8], chunk: usize) -> u128 {
    const REST: usize = 8 * (16 - CHUNK);
    let at = chunk * CHUNK;
    let (start, end) = (bytes_at(row, at), bytes_at(row, at + 8));
    (u128::from(start) << (64 - REST)) | u128::from(end >> REST)
}

/// The 8 bytes of `row` from `at` on, with zeros after its end. They order like the
/// bytes do.
#[inline(always)]
pub(super) fn bytes_at(row: &[u8], at: usize) -> u64 {
    const BYTES: usize = size_of::<u64>();
    if let Some(bytes) = row.get(at..).and_then(|rest| rest.first_chunk::<BYTES>()) {
        return u64::from_be_bytes(*bytes);
    }
    let missing = (at + BYTES).saturating_sub(row.len());
    if missing >= BYTES {
        return 0;
    }
    // Reading the last bytes at once is faster than copying some of them.
    let last = match row.last_chunk::<BYTES>() {
        Some(bytes) => u64::from_be_bytes(*bytes),
        None => row
            .iter()
            .fold(0, |bytes, byte| (bytes << 8) | u64::from(*byte)),
    };
    last << (8 * missing)
}

/// The first byte from `from` on that differs between `left` and `right`, where a
/// row has zeros after its end.
#[inline(always)]
fn first_difference(left: &[u8], right: &[u8], from: usize) -> Option<usize> {
    let end = left.len().max(right.len());
    let mut at = from;
    while at < end {
        let difference = bytes_at(left, at) ^ bytes_at(right, at);
        if difference != 0 {
            return Some(at + difference.leading_zeros() as usize / 8);
        }
        at += 8;
    }
    None
}

/// Rows in the row format, sorted, each with its code for the row before it.
///
/// Clones share the rows and codes.
#[derive(Debug, Clone)]
pub(crate) struct CodedRows {
    /// The [`RowCode`]s. A merge reads one for each row that it returns, from many
    /// inputs in turn, so they are one step away from here.
    codes: ScalarBuffer<u128>,
    rows: Arc<Rows>,
}

impl CodedRows {
    pub(super) fn empty(converter: &RowConverter) -> Self {
        Self {
            codes: ScalarBuffer::from(vec![]),
            rows: Arc::new(converter.empty_rows(0, 0)),
        }
    }

    /// Replaces the rows with those of `columns`, keeping the allocations. `last` is
    /// the row before them, if there is one, and then their last row.
    ///
    /// Returns an error if there are clones.
    pub(super) fn convert(
        self,
        converter: &RowConverter,
        columns: &[ArrayRef],
        last: &mut Option<Vec<u8>>,
    ) -> Result<Self> {
        let in_use =
            || internal_datafusion_err!("Rows of a merge are still in use by a cursor");
        let mut rows = Arc::try_unwrap(self.rows).map_err(|_| in_use())?;
        let codes = self.codes.into_inner().into_vec::<u128>();
        let mut codes = codes.map_err(|_| in_use())?;

        rows.clear();
        converter.append(&mut rows, columns)?;
        codes.clear();
        codes.reserve_exact(rows.num_rows());
        let mut previous = last.as_deref();
        for row in &rows {
            let row = row.data();
            let code = match previous {
                Some(previous) => RowCode::after(previous, row),
                None => RowCode::first(row),
            };
            codes.push(code.0);
            previous = Some(row);
        }
        if rows.num_rows() > 0 {
            *last = previous.map(<[u8]>::to_vec);
        }
        Ok(Self {
            codes: ScalarBuffer::from(codes),
            rows: Arc::new(rows),
        })
    }

    #[inline(always)]
    pub(super) fn num_rows(&self) -> usize {
        self.codes.len()
    }

    #[inline(always)]
    pub(super) fn row(&self, index: usize) -> &[u8] {
        self.rows.row(index).data()
    }

    #[inline(always)]
    pub(super) fn code(&self, index: usize) -> RowCode {
        RowCode(self.codes[index])
    }

    /// The memory of the rows and codes.
    pub(super) fn size(&self) -> usize {
        self.rows.size() + self.codes.inner().capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows that are alike in many ways, up to and beyond what codes can tell.
    fn rows() -> Vec<Vec<u8>> {
        let mut rows = vec![vec![], vec![0], vec![0, 0], vec![0; 20], vec![255; 20]];
        for len in [1, 5, 6, 7, 8, 11, 12, 13, 30] {
            for at in [0, len / 2, len - 1] {
                for byte in [0, 1, 255] {
                    let mut row = vec![7; len];
                    row[at] = byte;
                    rows.push(row);
                }
            }
        }
        for at in [
            FAR * CHUNK - 1,
            FAR * CHUNK,
            FAR * CHUNK + 1,
            FAR * CHUNK + 40,
        ] {
            for byte in [6, 8] {
                let mut row = vec![7; FAR * CHUNK + 50];
                row[at] = byte;
                rows.push(row);
            }
        }
        rows.sort();
        rows.dedup();
        rows
    }

    #[test]
    fn bytes_have_zeros_after_the_end_of_a_row() {
        for len in 0..20_u8 {
            let row: Vec<u8> = (1..=len).collect();
            let padded = [row.as_slice(), &[0; 30]].concat();
            for at in 0..22 {
                let expected = u64::from_be_bytes(padded[at..at + 8].try_into().unwrap());
                assert_eq!(bytes_at(&row, at), expected);
            }
        }
    }

    #[test]
    fn codes_order_like_the_rows() {
        let rows = rows();
        for (index, earlier) in rows.iter().enumerate() {
            // `None` is the row before all others.
            for earlier in [Some(earlier), None] {
                let from = if earlier.is_some() { index } else { 0 };
                let code = |row: &Vec<u8>| match earlier {
                    Some(earlier) => RowCode::after(earlier, row),
                    None => RowCode::first(row),
                };
                for left in &rows[from..] {
                    for right in &rows[from..] {
                        let (left_code, right_code) = (code(left), code(right));
                        let (order, greater) = match left_code.compare(right_code) {
                            Some(order) if order.is_gt() => (order, left_code),
                            Some(order) => (order, right_code),
                            None => left_code.compare_rows(left, right),
                        };
                        assert_eq!(order, left.cmp(right));
                        // The code of the greater row now holds for the other one.
                        let expected = match order {
                            Ordering::Less => RowCode::after(left, right),
                            Ordering::Equal => RowCode::EQUAL,
                            Ordering::Greater => RowCode::after(right, left),
                        };
                        assert_eq!(greater, expected);
                        assert!(left_code.0 < RowCode::FINISHED.0);
                    }
                }
                if from == 0 && index > 0 {
                    break;
                }
            }
        }
    }
}
