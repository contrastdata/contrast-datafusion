// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Reading the distinct values of a column from the dictionaries of its chunks.
//!
//! A scan whose reader ignores how often a row repeats (see
//! [`ParquetSource::with_distinct_values`](crate::source::ParquetSource::with_distinct_values))
//! and that reads one column needs none of the column's data pages where all of
//! them refer to the chunk's dictionary: the dictionary holds each value of the
//! chunk once, and the chunk's statistics count its nulls. Such a row group is
//! read as the values of its dictionary, and one null if it has any.
//!
//! The values are decoded by the reader that decodes any page of the column,
//! which is handed the dictionary as a data page of plain values, so that every
//! type comes out as it does from the data pages.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::DataType;
use bytes::Bytes;
use datafusion_common::Result;
use datafusion_physical_plan::metrics::Time;
use futures::StreamExt;
use futures::stream::BoxStream;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ParquetRecordBatchReader, RowGroups,
};
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::arrow::{FieldLevels, parquet_to_arrow_field_levels};
use parquet::basic::Encoding;
use parquet::column::page::{Page, PageIterator, PageMetadata, PageReader};
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::metadata::{ColumnChunkMetaData, ParquetMetaData, RowGroupMetaData};
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::serialized_reader::SerializedPageReader;

use crate::access_plan::{ParquetAccessPlan, RowGroupAccess};
use crate::decoder_projection::DecoderProjection;
use crate::metrics::ByteProgress;

/// The writers that give a dictionary only values that the chunk holds, as the
/// start of the `created_by` of their files. The format allows others too, which
/// some writers keep of the dictionaries they are given.
const EXACT_WRITERS: [&str; 2] = ["parquet-rs ", "lakeserve "];

/// The dictionaries that a stream fetches at once.
const FETCHED_AT_ONCE: usize = 8;

/// The dictionaries that one opening of a file reads in place of rows.
pub(super) struct Dictionaries {
    metadata: ArrowReaderMetadata,
    /// The leaf column the scan reads.
    column: usize,
    levels: FieldLevels,
    row_groups: VecDeque<usize>,
}

impl Dictionaries {
    /// Takes the row groups off `access_plan` whose values `projection` can
    /// have from their dictionaries. The part of the file that reads the first
    /// row of such a row group reads its dictionary, and the others nothing.
    ///
    /// `None` if the scan reads anything but one column that is not nested.
    pub(super) fn take(
        metadata: &ArrowReaderMetadata,
        projection: &DecoderProjection,
        access_plan: &mut ParquetAccessPlan,
    ) -> Result<Option<Self>> {
        let file = metadata.metadata().file_metadata();
        let exact = file.created_by().is_some_and(|writer| {
            EXACT_WRITERS.iter().any(|exact| writer.starts_with(exact))
        });
        if !exact {
            return Ok(None);
        }
        let schema = metadata.parquet_schema();
        let mask = projection.projection_mask();
        let mut read = (0..schema.num_columns()).filter(|leaf| mask.leaf_included(*leaf));
        let (Some(column), None) = (read.next(), read.next()) else {
            return Ok(None);
        };
        let leaf = schema.column(column);
        let field = metadata.schema().field(schema.get_column_root_idx(column));
        if leaf.path().parts().len() != 1
            || leaf.max_rep_level() != 0
            || leaf.max_def_level() > 1
            || field.data_type().is_nested()
            || matches!(field.data_type(), DataType::Dictionary(..))
        {
            return Ok(None);
        }
        let mut row_groups = VecDeque::new();
        for index in access_plan.row_group_indexes() {
            let row_group = metadata.metadata().row_group(index);
            if !holds_every_value(row_group.column(column)) {
                continue;
            }
            if reads_first_row(&access_plan.inner()[index]) {
                row_groups.push_back(index);
            }
            access_plan.skip(index);
        }
        let levels = parquet_to_arrow_field_levels(
            schema,
            mask.clone(),
            Some(metadata.schema().fields()),
        )?;
        Ok(Some(Self {
            metadata: metadata.clone(),
            column,
            levels,
            row_groups,
        }))
    }

    /// The number of row groups read by their dictionaries.
    pub(super) fn len(&self) -> usize {
        self.row_groups.len()
    }

    /// The values of the dictionaries, fetched by `reader`, in batches of at
    /// most `batch_size` rows of `projection`'s output. `byte_progress`, if
    /// nothing else of the file is read, is credited as the stream ends.
    pub(super) fn into_stream(
        self,
        reader: Box<dyn AsyncFileReader>,
        projection: Arc<DecoderProjection>,
        batch_size: usize,
        elapsed_compute: Time,
        byte_progress: Option<ByteProgress>,
    ) -> BoxStream<'static, Result<RecordBatch>> {
        let state = DictionaryStream {
            dictionaries: self,
            reader,
            projection,
            batch_size,
            elapsed_compute,
            fetched: VecDeque::new(),
            values: None,
            _byte_progress: byte_progress,
        };
        futures::stream::try_unfold(state, |mut state| async move {
            Ok(state.next().await?.map(|batch| (batch, state)))
        })
        .boxed()
    }

    fn chunk(&self, row_group: usize) -> &ColumnChunkMetaData {
        self.metadata
            .metadata()
            .row_group(row_group)
            .column(self.column)
    }

    /// The values of the dictionary of `row_group`, whose page `bytes` hold.
    fn values(
        &self,
        row_group: usize,
        bytes: Bytes,
        batch_size: usize,
    ) -> Result<ParquetRecordBatchReader> {
        let chunk = self.chunk(row_group);
        let (start, _) = chunk.byte_range();
        let rows = self.metadata.metadata().row_group(row_group).num_rows();
        let rows = usize::try_from(rows).unwrap_or(0);
        let source = Arc::new(PageBytes { start, bytes });
        let page = SerializedPageReader::new(source, chunk, rows, None)?.next();
        let Some(Page::DictionaryPage {
            buf, num_values, ..
        }) = page.transpose()?
        else {
            return Err(ParquetError::General(format!(
                "Row group {row_group} has no dictionary where its metadata says"
            ))
            .into());
        };
        let nulls = nulls(chunk).unwrap_or(0).min(1);
        let nullable = chunk.column_descr().max_def_level() > 0;
        let page = DictionaryAsRows {
            metadata: self.metadata.metadata(),
            row_group,
            rows: num_values as usize + nulls as usize,
            page: Page::DataPage {
                buf: match nullable {
                    true => with_levels(&buf, num_values, nulls > 0),
                    false => buf,
                },
                num_values: num_values + nulls as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        };
        let levels = &self.levels;
        Ok(ParquetRecordBatchReader::try_new_with_row_groups(
            levels, &page, batch_size, None,
        )?)
    }
}

/// Whether the dictionary of `chunk` holds every value of it, and its
/// statistics tell whether it holds a null.
fn holds_every_value(chunk: &ColumnChunkMetaData) -> bool {
    #[cfg(feature = "parquet_encryption")]
    if chunk.crypto_metadata().is_some() {
        return false;
    }
    let of_dictionary = chunk.page_encoding_stats_mask().is_some_and(|encodings| {
        encodings.is_only(Encoding::RLE_DICTIONARY)
            || encodings.is_only(Encoding::PLAIN_DICTIONARY)
    });
    of_dictionary && dictionary_range(chunk).is_some() && nulls(chunk).is_some()
}

/// The bytes of the dictionary page of `chunk`, with its header: those before
/// its first data page.
fn dictionary_range(chunk: &ColumnChunkMetaData) -> Option<std::ops::Range<u64>> {
    let start = u64::try_from(chunk.dictionary_page_offset()?).ok()?;
    let end = u64::try_from(chunk.data_page_offset()).ok()?;
    (start == chunk.byte_range().0 && start < end).then_some(start..end)
}

/// The nulls of `chunk`, if known.
fn nulls(chunk: &ColumnChunkMetaData) -> Option<u64> {
    if chunk.column_descr().max_def_level() == 0 {
        return Some(0);
    }
    chunk.statistics()?.null_count_opt()
}

/// Whether `access` reads the first row of its row group.
fn reads_first_row(access: &RowGroupAccess) -> bool {
    match access {
        RowGroupAccess::Skip => false,
        RowGroupAccess::Scan => true,
        RowGroupAccess::Selection(selection) => match selection.as_mask() {
            Some(mask) => !mask.is_empty() && mask.value(0),
            None => selection
                .iter()
                .find(|selector| selector.row_count > 0)
                .is_some_and(|selector| !selector.skip),
        },
    }
}

/// The body of a data page of `count` plain `values` of an optional column,
/// followed by a null if `null`: the length and runs of the definition levels,
/// then the values.
fn with_levels(values: &Bytes, count: u32, null: bool) -> Bytes {
    let mut levels = Vec::with_capacity(8);
    let mut run = |length: u32, level: u8| {
        let mut header = u64::from(length) << 1;
        while header >= 0x80 {
            levels.push(header as u8 | 0x80);
            header >>= 7;
        }
        levels.push(header as u8);
        levels.push(level);
    };
    if count > 0 {
        run(count, 1);
    }
    if null {
        run(1, 0);
    }
    let mut page = Vec::with_capacity(4 + levels.len() + values.len());
    page.extend_from_slice(&(levels.len() as u32).to_le_bytes());
    page.extend_from_slice(&levels);
    page.extend_from_slice(values);
    page.into()
}

struct DictionaryStream {
    dictionaries: Dictionaries,
    reader: Box<dyn AsyncFileReader>,
    projection: Arc<DecoderProjection>,
    batch_size: usize,
    elapsed_compute: Time,
    /// The pages fetched and not yet decoded, each with its row group.
    fetched: VecDeque<(usize, Bytes)>,
    /// The values left of the dictionary being read.
    values: Option<ParquetRecordBatchReader>,
    /// Credits the rest of the file's range as the stream is dropped.
    _byte_progress: Option<ByteProgress>,
}

impl DictionaryStream {
    async fn next(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            let timer = self.elapsed_compute.timer();
            if let Some(values) = &mut self.values {
                if let Some(batch) = values.next() {
                    return self.projection.map(&batch?).map(Some);
                }
                self.values = None;
            }
            if let Some((row_group, page)) = self.fetched.pop_front() {
                let values =
                    self.dictionaries.values(row_group, page, self.batch_size)?;
                self.values = Some(values);
                continue;
            }
            drop(timer);
            let pending = &mut self.dictionaries.row_groups;
            let next: Vec<_> = pending
                .drain(..pending.len().min(FETCHED_AT_ONCE))
                .collect();
            if next.is_empty() {
                return Ok(None);
            }
            let ranges = next
                .iter()
                .filter_map(|&index| dictionary_range(self.dictionaries.chunk(index)))
                .collect();
            let pages = self.reader.get_byte_ranges(ranges).await?;
            self.fetched = next.into_iter().zip(pages).collect();
        }
    }
}

/// The bytes of a file from `start` on that a page is read from.
struct PageBytes {
    start: u64,
    bytes: Bytes,
}

impl PageBytes {
    fn from(&self, offset: u64) -> ParquetResult<Bytes> {
        let from = offset
            .checked_sub(self.start)
            .and_then(|from| usize::try_from(from).ok())
            .filter(|from| *from <= self.bytes.len());
        from.map(|from| self.bytes.slice(from..))
            .ok_or_else(|| ParquetError::EOF("Read outside of a dictionary".to_string()))
    }
}

impl Length for PageBytes {
    fn len(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }
}

impl ChunkReader for PageBytes {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        Ok(bytes::Buf::reader(self.from(start)?))
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        let bytes = self.from(start)?;
        if length > bytes.len() {
            return Err(ParquetError::EOF("Read past a dictionary".to_string()));
        }
        Ok(bytes.slice(..length))
    }
}

/// A row group with the values of a dictionary as the rows of its column.
struct DictionaryAsRows<'a> {
    metadata: &'a ParquetMetaData,
    row_group: usize,
    rows: usize,
    page: Page,
}

impl RowGroups for DictionaryAsRows<'_> {
    fn num_rows(&self) -> usize {
        self.rows
    }

    fn column_chunks(&self, _column: usize) -> ParquetResult<Box<dyn PageIterator>> {
        let page = OnePage(Some(self.page.clone()));
        Ok(Box::new(OneChunk(Some(page))))
    }

    fn row_groups(&self) -> Box<dyn Iterator<Item = &RowGroupMetaData> + '_> {
        Box::new(std::iter::once(self.metadata.row_group(self.row_group)))
    }

    fn metadata(&self) -> &ParquetMetaData {
        self.metadata
    }
}

struct OneChunk(Option<OnePage>);

impl Iterator for OneChunk {
    type Item = ParquetResult<Box<dyn PageReader>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.take().map(|page| Ok(Box::new(page) as _))
    }
}

impl PageIterator for OneChunk {}

struct OnePage(Option<Page>);

impl Iterator for OnePage {
    type Item = ParquetResult<Page>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.take().map(Ok)
    }
}

impl PageReader for OnePage {
    fn get_next_page(&mut self) -> ParquetResult<Option<Page>> {
        Ok(self.0.take())
    }

    fn peek_next_page(&mut self) -> ParquetResult<Option<PageMetadata>> {
        Ok(self.0.as_ref().map(|page| PageMetadata {
            num_rows: None,
            num_levels: Some(page.num_values() as usize),
            is_dict: false,
        }))
    }

    fn skip_next_page(&mut self) -> ParquetResult<()> {
        self.0 = None;
        Ok(())
    }

    fn at_record_boundary(&mut self) -> ParquetResult<bool> {
        Ok(true)
    }
}
