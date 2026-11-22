// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! What a file scan prefetches beyond the byte ranges its decoder asks for.
//!
//! The decoder asks for a row group's data in phases: the columns its row
//! filter reads, then, once the filter has chosen rows, the pages of the other
//! columns that hold them. On object storage each phase is a round trip of tens
//! of milliseconds, and a scan whose row groups are small waits on them one
//! after another. A [`PrefetchPlan`] starts those reads early, as Velox loads a
//! row group's streams together and Arrow's datasets pre-buffer the column
//! chunks of the row groups they read:
//!
//! - with the columns the decoder asks for first, the row group's other
//!   columns, each up to [`PrefetchReach::speculative_chunk_bytes`], once the
//!   scan has seen that its decoders read most of them;
//! - the columns of the row groups after it, while what is prefetched ahead
//!   and not read yet fits [`PrefetchReach::read_ahead_bytes`].
//!
//! Each column's ranges are those the decoder reads of it under the scan's row
//! selection: the selected pages if the file has an offset index, else the
//! whole chunk, as the decoder reads it then. What the row filter rules out of
//! a selected page is the only data fetched that the decoder may not read: a
//! scan whose filter keeps rows in few pages reads only what it needs, as
//! DuckDB fetches the other columns of a row group lazily under a filter, and
//! one that reads most of them fetches them with the filter's, as Velox does.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::RowSelection;
use parquet::file::metadata::ParquetMetaData;

use crate::PrefetchReach;

/// What the decoders of a scan's files read of the columns that they ask for
/// after their filters, against what fetching those with the filters' columns
/// would have fetched: shared by the files a partition of a scan reads.
#[derive(Debug, Default)]
pub(crate) struct LateReads {
    /// The bytes the decoders read of the late columns of the row groups seen.
    read: AtomicU64,
    /// The bytes of those columns' ranges in those row groups.
    offered: AtomicU64,
}

impl LateReads {
    /// Whether to fetch the late columns with the filter's: once the decoders
    /// read at least half of what that fetches.
    fn speculates(&self) -> bool {
        let offered = self.offered.load(Ordering::Relaxed);
        offered > 0 && 2 * self.read.load(Ordering::Relaxed) >= offered
    }
}

/// A row group the scan reads, and the rows of it that its selection keeps.
#[derive(Debug)]
struct PlannedRowGroup {
    index: usize,
    /// `None` for every row.
    selection: Option<RowSelection>,
}

/// The ranges a file scan prefetches beyond those its decoder asks for, by its
/// [`PrefetchReach`].
#[derive(Debug)]
pub(crate) struct PrefetchPlan {
    metadata: Arc<ParquetMetaData>,
    /// The row groups the scan reads, in order.
    planned: Vec<PlannedRowGroup>,
    /// The leaf columns the decoder reads, in the order of the file's schema.
    leaves: Vec<usize>,
    reach: PrefetchReach,
    late: Arc<LateReads>,
    /// The position in `planned` of the first row group not prefetched ahead.
    next: usize,
    /// The row groups prefetched ahead and not reached yet, by position, and
    /// their bytes.
    ahead: VecDeque<(usize, u64)>,
    /// The current row group and its byte ranges eligible for speculation.
    current: Option<(usize, Vec<Range<u64>>)>,
    /// Whether each row group's late columns were prefetched, by position.
    speculated: Vec<bool>,
    /// The leaf columns the decoder last asked for first of a row group whose
    /// other columns it read after its filter.
    filtered_first: Option<Vec<usize>>,
}

/// What [`PrefetchPlan::after`] would prefetch, to be [committed] once the
/// prefetch starts on it.
///
/// [committed]: PrefetchPlan::commit
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Beyond {
    pub(crate) ranges: Vec<Range<u64>>,
    /// The row groups prefetched ahead, by position, and their bytes.
    ahead: Vec<(usize, u64)>,
    /// The row groups whose late columns are among `ranges`, by position.
    speculated: Vec<usize>,
}

impl PrefetchPlan {
    /// The plan of a scan of `row_groups` of the file of `metadata`, in order,
    /// each with the selection of its rows it keeps (`None` for every row),
    /// through `mask`, learning from and adding to `late`; `None` if `reach`
    /// prefetches nothing beyond what the decoder asks for.
    pub(crate) fn try_new(
        metadata: Arc<ParquetMetaData>,
        row_groups: Vec<(usize, Option<RowSelection>)>,
        mask: &ProjectionMask,
        reach: PrefetchReach,
        late: Arc<LateReads>,
    ) -> Option<Self> {
        if reach == PrefetchReach::default() {
            return None;
        }
        let speculated = vec![false; row_groups.len()];
        let planned = (row_groups.into_iter())
            .map(|(index, selection)| PlannedRowGroup { index, selection })
            .collect();
        let leaves = (0..metadata.file_metadata().schema_descr().num_columns())
            .filter(|&leaf| mask.leaf_included(leaf))
            .collect();
        Some(Self {
            metadata,
            planned,
            speculated,
            leaves,
            reach,
            late,
            next: 0,
            ahead: VecDeque::new(),
            current: None,
            filtered_first: None,
        })
    }

    /// What to prefetch now that the decoder asked for `ranges`, the first of
    /// the row group it reads next: its other columns, if the scan's decoders
    /// read most of those, and the row groups after it, while what is ahead
    /// fits the read-ahead budget. Nothing changes until [`Self::commit`].
    pub(crate) fn after(&mut self, ranges: &[Range<u64>]) -> Beyond {
        let Some(pos) = self.position_of(ranges) else {
            return Beyond::default();
        };
        let index = self.planned[pos].index;
        let asked: Vec<usize> = (0..self.metadata.row_group(index).num_columns())
            .filter(|&leaf| {
                let chunk = self.chunk(index, leaf);
                ranges
                    .iter()
                    .any(|r| r.start < chunk.end && chunk.start < r.end)
            })
            .collect();
        let late: Vec<usize> = (self.leaves.iter().copied())
            .filter(|leaf| !asked.contains(leaf))
            .collect();
        // Decided by the row groups before this one; what fetching its late
        // columns would take then counts toward what the scan learns.
        let speculative =
            self.reach.speculative_chunk_bytes > 0 && self.late.speculates();
        let mut eligible = Vec::new();
        if self.reach.speculative_chunk_bytes > 0 {
            for &leaf in &late {
                eligible.extend(self.speculative_ranges(pos, leaf));
            }
            // Physical chunk order need not match schema order.
            eligible.sort_unstable_by_key(|range| range.start);
            self.late
                .offered
                .fetch_add(bytes(&eligible), Ordering::Relaxed);
        }
        if !late.is_empty() {
            self.filtered_first = Some(asked.clone());
        }
        self.ahead.retain(|&(p, _)| p > pos);

        let mut beyond = Beyond::default();
        if speculative && !self.speculated[pos] {
            beyond.ranges.extend_from_slice(&eligible);
            beyond.speculated.push(pos);
        }
        self.current = Some((pos, eligible));
        if self.reach.read_ahead_bytes == 0 {
            return beyond;
        }
        let mut held: u64 = self.ahead.iter().map(|&(_, b)| b).sum();
        let mut next = self.next.max(pos + 1);
        while let Some(later) = self.planned.get(next) {
            let mut these: Vec<_> = (asked.iter())
                .flat_map(|&leaf| self.column_ranges(later, leaf))
                .collect();
            if speculative {
                for &leaf in &late {
                    these.extend(self.speculative_ranges(next, leaf));
                }
            }
            let size = bytes(&these);
            if held + size > self.reach.read_ahead_bytes {
                break;
            }
            held += size;
            beyond.ranges.extend(these);
            beyond.ahead.push((next, size));
            if speculative {
                beyond.speculated.push(next);
            }
            next += 1;
        }
        beyond
    }

    /// What to prefetch of row group `index`, which the decoder reads next but
    /// cannot ask for yet: the row filter toggles at its boundary, between a
    /// row group statistics prove fully matched and one it filters. Unfiltered,
    /// the decoder reads all its columns at once; filtered, the columns the
    /// last filtered row group read first, with its other columns if the scan
    /// speculates. The prefetch is taken to start on all of it.
    pub(crate) fn before_toggle(
        &mut self,
        index: usize,
        filtered: bool,
    ) -> Vec<Range<u64>> {
        let from = self.current.as_ref().map_or(0, |(pos, _)| *pos);
        let Some(pos) =
            (from..self.planned.len()).find(|&pos| self.planned[pos].index == index)
        else {
            return vec![];
        };
        if !filtered {
            return (self.leaves.iter())
                .flat_map(|&leaf| self.column_ranges(&self.planned[pos], leaf))
                .collect();
        }
        let Some(first) = &self.filtered_first else {
            return vec![];
        };
        let mut ranges: Vec<_> = (first.iter())
            .flat_map(|&leaf| self.column_ranges(&self.planned[pos], leaf))
            .collect();
        let speculative =
            self.reach.speculative_chunk_bytes > 0 && self.late.speculates();
        if speculative && !self.speculated[pos] {
            for &leaf in self.leaves.iter().filter(|leaf| !first.contains(leaf)) {
                ranges.extend(self.speculative_ranges(pos, leaf));
            }
            self.speculated[pos] = true;
        }
        ranges
    }

    /// Records that the prefetch started on all of `beyond`.
    pub(crate) fn commit(&mut self, beyond: Beyond) {
        if let Some(&(last, _)) = beyond.ahead.last() {
            self.next = last + 1;
        } else if let Some((pos, _)) = self.current {
            self.next = self.next.max(pos + 1);
        }
        self.ahead.extend(beyond.ahead);
        for pos in beyond.speculated {
            self.speculated[pos] = true;
        }
    }

    /// Whether `ranges`, which the decoder asks for, are the first of a row group
    /// other than the one it reads: one it reaches without a look-ahead.
    pub(crate) fn starts_row_group(&self, ranges: &[Range<u64>]) -> bool {
        let current = self.current.as_ref().map(|(pos, _)| *pos);
        self.position_of(ranges)
            .is_some_and(|pos| Some(pos) != current)
    }

    /// Counts `ranges`, which the decoder asked for after the first of its row
    /// group, as read of the late columns.
    pub(crate) fn read(&self, ranges: &[Range<u64>]) {
        let Some((_, eligible)) = &self.current else {
            return;
        };
        if eligible.is_empty() {
            return;
        }
        let late = ranges
            .iter()
            .map(|read| {
                let first =
                    eligible.partition_point(|candidate| candidate.end <= read.start);
                eligible[first..]
                    .iter()
                    .take_while(|candidate| candidate.start < read.end)
                    .map(|candidate| {
                        candidate.end.min(read.end) - candidate.start.max(read.start)
                    })
                    .sum::<u64>()
            })
            .sum();
        self.late.read.fetch_add(late, Ordering::Relaxed);
    }

    /// The position in `planned` of the row group that `ranges` read of: the
    /// current one or one after it.
    fn position_of(&self, ranges: &[Range<u64>]) -> Option<usize> {
        let first = ranges.iter().find(|r| !r.is_empty())?;
        let from = self.current.as_ref().map_or(0, |(pos, _)| *pos);
        (from..self.planned.len()).find(|&pos| {
            let rg = self.metadata.row_group(self.planned[pos].index);
            (0..rg.num_columns()).any(|c| {
                let (start, len) = rg.column(c).byte_range();
                first.start < start + len && start < first.end
            })
        })
    }

    /// The bytes of column `leaf` of row group `index`.
    fn chunk(&self, index: usize, leaf: usize) -> Range<u64> {
        let (start, len) = self.metadata.row_group(index).column(leaf).byte_range();
        start..start + len
    }

    /// What the decoder reads of column `leaf` of `planned`: the selected pages
    /// and the dictionary page before them, by the offset index, or the chunk.
    fn column_ranges(&self, planned: &PlannedRowGroup, leaf: usize) -> Vec<Range<u64>> {
        let chunk = self.chunk(planned.index, leaf);
        let Some(selection) = &planned.selection else {
            return vec![chunk];
        };
        if !selection.selects_any() {
            return vec![];
        }
        let page_index = self.metadata.page_index_for_row_group(planned.index);
        let pages = (page_index.offset_index(leaf)).map(|column| column.page_locations());
        let Some(pages) = pages.filter(|pages| !pages.is_empty()) else {
            return vec![chunk];
        };
        let mut ranges = vec![];
        let first_page = pages[0].offset as u64;
        if first_page > chunk.start {
            ranges.push(chunk.start..first_page);
        }
        ranges.extend(selection.scan_ranges(pages));
        ranges
    }

    /// [`Self::column_ranges`] of the row group at `pos`, if they fit
    /// [`PrefetchReach::speculative_chunk_bytes`].
    fn speculative_ranges(&self, pos: usize, leaf: usize) -> Vec<Range<u64>> {
        let ranges = self.column_ranges(&self.planned[pos], leaf);
        if bytes(&ranges) > self.reach.speculative_chunk_bytes {
            return vec![];
        }
        ranges
    }
}

fn bytes(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().map(|r| r.end - r.start).sum()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use bytes::Bytes;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
    use parquet::file::metadata::{
        PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader,
    };
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use super::*;

    /// A file of four row groups of 1000 rows: `a` an int column, `b` a string
    /// column ten times its size, `c` another int column, `d` a dictionary
    /// encoded string column; pages of 100 rows.
    fn metadata(page_index: bool) -> Arc<ParquetMetaData> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Int64, false),
            Field::new("d", DataType::Utf8, false),
        ]));
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1000))
            .set_data_page_row_count_limit(100)
            .set_write_batch_size(100)
            .set_dictionary_enabled(false)
            .set_column_dictionary_enabled("d".into(), true)
            .set_statistics_enabled(if page_index {
                EnabledStatistics::Page
            } else {
                EnabledStatistics::Chunk
            })
            .build();
        let mut out = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap();
        for g in 0..4i64 {
            let a = Int64Array::from_iter_values((0..1000).map(|i| g * 1000 + i));
            let b = StringArray::from_iter_values(
                (0..1000).map(|i| format!("{:080}", g * 1000 + i)),
            );
            let c = Int64Array::from_iter_values((0..1000).map(|i| i * 7 + g));
            let d =
                StringArray::from_iter_values((0..1000).map(|i| format!("v{}", i % 5)));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(a), Arc::new(b), Arc::new(c), Arc::new(d)],
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        let bytes = Bytes::from(out);
        let policy = if page_index {
            PageIndexPolicy::Required
        } else {
            PageIndexPolicy::Skip
        };
        Arc::new(
            ParquetMetaDataReader::new()
                .with_page_index_policy(policy)
                .parse_and_finish(&bytes)
                .unwrap(),
        )
    }

    fn chunk(md: &ParquetMetaData, rg: usize, leaf: usize) -> Range<u64> {
        let (start, len) = md.row_group(rg).column(leaf).byte_range();
        start..start + len
    }

    /// Late reads as of a scan whose decoders read all they were offered.
    fn read_all() -> Arc<LateReads> {
        let late = LateReads::default();
        late.read.store(1, Ordering::Relaxed);
        late.offered.store(1, Ordering::Relaxed);
        Arc::new(late)
    }

    /// `row_groups` of `md` with the parts of `selection`, over all of them in
    /// order, that select their rows.
    fn split(
        md: &ParquetMetaData,
        row_groups: &[usize],
        selection: Option<&RowSelection>,
    ) -> Vec<(usize, Option<RowSelection>)> {
        let mut rest = selection.cloned();
        (row_groups.iter())
            .map(|&index| {
                let rows = md.row_group(index).num_rows() as usize;
                (index, rest.as_mut().map(|rest| rest.split_off(rows)))
            })
            .collect()
    }

    fn plan(
        md: &Arc<ParquetMetaData>,
        row_groups: &[usize],
        selection: Option<&RowSelection>,
        mask: ProjectionMask,
        reach: PrefetchReach,
        late: Arc<LateReads>,
    ) -> PrefetchPlan {
        let row_groups = split(md, row_groups, selection);
        PrefetchPlan::try_new(Arc::clone(md), row_groups, &mask, reach, late).unwrap()
    }

    const SPECULATE: PrefetchReach = PrefetchReach {
        speculative_chunk_bytes: 8 << 20,
        read_ahead_bytes: 0,
    };

    #[test]
    fn no_reach_no_plan() {
        let md = metadata(true);
        let none = PrefetchPlan::try_new(
            Arc::clone(&md),
            vec![(0, None), (1, None)],
            &ProjectionMask::all(),
            PrefetchReach::default(),
            Arc::default(),
        );
        assert!(none.is_none());
    }

    #[test]
    fn speculation_waits_until_the_decoders_read_most_late_columns() {
        let md = metadata(true);
        let late = Arc::new(LateReads::default());
        let mut p = plan(
            &md,
            &[0, 1, 2],
            None,
            ProjectionMask::all(),
            SPECULATE,
            Arc::clone(&late),
        );
        // Nothing learned yet: the decoder asks for the filter column `a` alone.
        let beyond = p.after(&[chunk(&md, 0, 0)]);
        assert!(beyond.ranges.is_empty());
        p.commit(beyond);
        // It then reads all of `b`, `c` and `d` after its filter.
        p.read(&[chunk(&md, 0, 1), chunk(&md, 0, 2), chunk(&md, 0, 3)]);
        assert!(late.speculates());
        let beyond = p.after(&[chunk(&md, 1, 0)]);
        assert_eq!(
            beyond.ranges,
            vec![chunk(&md, 1, 1), chunk(&md, 1, 2), chunk(&md, 1, 3)]
        );
    }

    #[test]
    fn speculation_stays_off_while_the_decoders_read_little_of_late_columns() {
        let md = metadata(true);
        let late = Arc::new(LateReads::default());
        let mut p = plan(
            &md,
            &[0, 1, 2],
            None,
            ProjectionMask::all(),
            SPECULATE,
            Arc::clone(&late),
        );
        let beyond = p.after(&[chunk(&md, 0, 0)]);
        p.commit(beyond);
        // A selective filter: one page of `c`.
        let c = chunk(&md, 0, 2);
        let page = c.start..c.start + 100;
        p.read(std::slice::from_ref(&page));
        assert!(!late.speculates());
        assert!(p.after(&[chunk(&md, 1, 0)]).ranges.is_empty());
    }

    #[test]
    fn speculation_skips_chunks_over_the_cap() {
        let md = metadata(true);
        let cap = {
            let c = chunk(&md, 0, 2);
            c.end - c.start
        };
        assert!(chunk(&md, 0, 1).end - chunk(&md, 0, 1).start > cap);
        let reach = PrefetchReach {
            speculative_chunk_bytes: cap,
            read_ahead_bytes: 0,
        };
        let mask = ProjectionMask::leaves(md.file_metadata().schema_descr(), [0, 1, 2]);
        let mut p = plan(&md, &[0, 1], None, mask, reach, read_all());
        assert_eq!(p.after(&[chunk(&md, 0, 0)]).ranges, vec![chunk(&md, 0, 2)]);
    }

    #[test]
    fn reading_an_ineligible_column_does_not_enable_speculation() {
        let md = metadata(true);
        let c = chunk(&md, 0, 2);
        let large = chunk(&md, 0, 1);
        let cap = c.end - c.start;
        assert!(large.end - large.start > cap);
        let late = Arc::new(LateReads::default());
        let mask = ProjectionMask::leaves(md.file_metadata().schema_descr(), [0, 1, 2]);
        let mut p = plan(
            &md,
            &[0, 1],
            None,
            mask,
            PrefetchReach {
                speculative_chunk_bytes: cap,
                read_ahead_bytes: 0,
            },
            Arc::clone(&late),
        );
        let beyond = p.after(&[chunk(&md, 0, 0)]);
        p.commit(beyond);
        p.read(&[large]);
        assert!(!late.speculates());
        p.read(&[c]);
        assert!(late.speculates());
    }

    #[test]
    fn selections_take_the_selected_pages_and_the_dictionary_only() {
        let md = metadata(true);
        // Rows 200..300 of row group 0 and none of row group 1.
        let selection = RowSelection::from(vec![
            RowSelector::skip(200),
            RowSelector::select(100),
            RowSelector::skip(1700),
        ]);
        let reach = PrefetchReach {
            speculative_chunk_bytes: 8 << 20,
            read_ahead_bytes: 64 << 20,
        };
        let mut p = plan(
            &md,
            &[0, 1],
            Some(&selection),
            ProjectionMask::all(),
            reach,
            read_all(),
        );
        let beyond = p.after(&[chunk(&md, 0, 0)]);
        let index = md.page_index_for_row_group(0);
        let page = &index.offset_index(1).unwrap().page_locations()[2];
        let wanted =
            page.offset as u64..page.offset as u64 + page.compressed_page_size as u64;
        assert!(
            beyond.ranges.contains(&wanted),
            "{:?} lacks {wanted:?}",
            beyond.ranges
        );
        // The dictionary page of `d`, before its first data page.
        let d = chunk(&md, 0, 3);
        let first = index.offset_index(3).unwrap().page_locations()[0].offset as u64;
        assert!(first > d.start);
        assert!(beyond.ranges.contains(&(d.start..first)));
        assert!(bytes(&beyond.ranges) < bytes(&[chunk(&md, 0, 1), chunk(&md, 0, 2)]) / 5);
        // Row group 1 has no selected rows: nothing of it.
        assert!(
            beyond
                .ranges
                .iter()
                .all(|r| r.end <= chunk(&md, 1, 0).start)
        );
    }

    #[test]
    fn without_an_offset_index_a_selection_reads_whole_chunks() {
        let md = metadata(false);
        let selection = RowSelection::from(vec![
            RowSelector::skip(200),
            RowSelector::select(100),
            RowSelector::skip(700),
        ]);
        let mut p = plan(
            &md,
            &[0],
            Some(&selection),
            ProjectionMask::all(),
            SPECULATE,
            read_all(),
        );
        assert_eq!(
            p.after(&[chunk(&md, 0, 0)]).ranges,
            vec![chunk(&md, 0, 1), chunk(&md, 0, 2), chunk(&md, 0, 3)]
        );
    }

    /// A read-ahead of the filter column `a` alone, of `rows` row groups' worth.
    fn read_ahead_of_a(md: &Arc<ParquetMetaData>, row_groups: u64) -> PrefetchPlan {
        let a = bytes(&[chunk(md, 1, 0)]);
        let reach = PrefetchReach {
            speculative_chunk_bytes: 0,
            read_ahead_bytes: row_groups * a + a / 2,
        };
        plan(
            md,
            &[0, 1, 2, 3],
            None,
            ProjectionMask::all(),
            reach,
            Arc::default(),
        )
    }

    #[test]
    fn read_ahead_keeps_a_window_of_its_budget() {
        let md = metadata(true);
        let mut p = read_ahead_of_a(&md, 2);
        let beyond = p.after(&[chunk(&md, 0, 0)]);
        assert_eq!(beyond.ranges, vec![chunk(&md, 1, 0), chunk(&md, 2, 0)]);
        p.commit(beyond);
        // Row group 2 is still ahead: one more fits.
        let beyond = p.after(&[chunk(&md, 1, 0)]);
        assert_eq!(beyond.ranges, vec![chunk(&md, 3, 0)]);
        p.commit(beyond);
        assert!(p.after(&[chunk(&md, 2, 0)]).ranges.is_empty());
    }

    #[test]
    fn read_ahead_the_prefetch_did_not_start_is_asked_for_again() {
        let md = metadata(true);
        let mut p = read_ahead_of_a(&md, 2);
        let refused = p.after(&[chunk(&md, 0, 0)]);
        assert_eq!(refused.ranges, vec![chunk(&md, 1, 0), chunk(&md, 2, 0)]);
        // Not committed: row group 2 is asked for again with row group 3.
        assert_eq!(
            p.after(&[chunk(&md, 1, 0)]).ranges,
            vec![chunk(&md, 2, 0), chunk(&md, 3, 0)]
        );
    }

    #[test]
    fn a_row_group_read_ahead_before_speculation_gets_its_late_columns_later() {
        let md = metadata(true);
        let late = Arc::new(LateReads::default());
        let reach = PrefetchReach {
            speculative_chunk_bytes: 8 << 20,
            read_ahead_bytes: 64 << 20,
        };
        let mut p = plan(
            &md,
            &[0, 1, 2],
            None,
            ProjectionMask::all(),
            reach,
            Arc::clone(&late),
        );
        let beyond = p.after(&[chunk(&md, 0, 0)]);
        // Nothing learned: row groups 1 and 2 ahead, their filter column alone.
        assert_eq!(beyond.ranges, vec![chunk(&md, 1, 0), chunk(&md, 2, 0)]);
        p.commit(beyond);
        p.read(&[chunk(&md, 0, 1), chunk(&md, 0, 2), chunk(&md, 0, 3)]);
        let beyond = p.after(&[chunk(&md, 1, 0)]);
        assert_eq!(
            beyond.ranges,
            vec![chunk(&md, 1, 1), chunk(&md, 1, 2), chunk(&md, 1, 3)]
        );
        p.commit(beyond);
        let beyond = p.after(&[chunk(&md, 2, 0)]);
        assert_eq!(
            beyond.ranges,
            vec![chunk(&md, 2, 1), chunk(&md, 2, 2), chunk(&md, 2, 3)]
        );
    }

    #[test]
    fn a_toggled_row_group_takes_its_columns_by_its_filter() {
        let md = metadata(true);
        let mut p = plan(
            &md,
            &[0, 1, 2],
            None,
            ProjectionMask::all(),
            SPECULATE,
            read_all(),
        );
        // Nothing known of the filter yet: all of an unfiltered row group only.
        assert!(p.before_toggle(1, true).is_empty());
        let all = |rg| (0..4).map(|leaf| chunk(&md, rg, leaf)).collect::<Vec<_>>();
        assert_eq!(p.before_toggle(0, false), all(0));
        let beyond = p.after(&all(0));
        p.commit(beyond);
        // Row group 1 filtered by `a`, its other columns speculated.
        let beyond = p.after(&[chunk(&md, 1, 0)]);
        assert_eq!(beyond.ranges, all(1)[1..].to_vec());
        p.commit(beyond);
        p.read(&all(1)[1..]);
        assert_eq!(p.before_toggle(2, true), all(2));
        // Its late columns are prefetched once.
        assert!(p.after(&[chunk(&md, 2, 0)]).ranges.is_empty());
    }

    #[test]
    fn read_ahead_takes_filter_columns_outside_the_projection() {
        let md = metadata(true);
        let reach = PrefetchReach {
            speculative_chunk_bytes: 0,
            read_ahead_bytes: 64 << 20,
        };
        // `SELECT b WHERE a ..`: the output projects `b` alone.
        let mask = ProjectionMask::leaves(md.file_metadata().schema_descr(), [1]);
        let mut p = plan(&md, &[0, 1], None, mask, reach, Arc::default());
        assert_eq!(p.after(&[chunk(&md, 0, 0)]).ranges, vec![chunk(&md, 1, 0)]);
    }

    #[test]
    fn only_the_projected_columns_are_speculated() {
        let md = metadata(true);
        let mask = ProjectionMask::leaves(md.file_metadata().schema_descr(), [0, 2]);
        let mut p = plan(&md, &[0], None, mask, SPECULATE, read_all());
        assert_eq!(p.after(&[chunk(&md, 0, 0)]).ranges, vec![chunk(&md, 0, 2)]);
    }
}
