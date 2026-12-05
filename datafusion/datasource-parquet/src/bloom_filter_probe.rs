// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Probing of large Parquet Bloom filters: reading only the blocks that a
//! predicate's values map to, so row groups and whole files can be pruned without
//! reading the filters whole.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use crate::bloom_filter::{
    BLOOM_FILTER_BLOCK_BYTES, BloomFilterStatistics, ProbedBloomFilter,
};

use arrow::datatypes::{Field, Schema};
use bytes::Bytes;
use datafusion_physical_expr::utils::{Guarantee, LiteralGuarantee};
use datafusion_physical_plan::metrics::Count;
use datafusion_pruning::PruningPredicate;
use log::debug;
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::{ColumnChunkMetaData, ParquetMetaData};
use parquet::schema::types::{ColumnDescPtr, SchemaDescriptor};

/// Filters at most this large are read whole: a block or the whole filter is one request.
const PROBE_ABOVE_BYTES: i32 = 64 * 1024;
/// Probing reads a block per value, so a predicate on more values reads whole filters.
const MAX_PROBED_VALUES: usize = 64;

/// A column with a Bloom filter that a predicate's literals may be checked against:
/// its name, leaf index and descriptor.
type BloomFilterColumn = (String, usize, ColumnDescPtr);

/// A Bloom filter can establish absence. For a negative membership predicate
/// pruning would require establishing that every row has an excluded value.
pub(crate) fn bloom_columns(predicate: &PruningPredicate) -> impl Iterator<Item = &str> {
    let mut seen = HashSet::new();
    predicate
        .literal_guarantees()
        .iter()
        .filter(|g| g.guarantee == Guarantee::In)
        .map(|g| g.column.name.as_str())
        .filter(move |name| seen.insert(*name))
}

/// The reads that probe one column chunk's Bloom filter.
struct Probe {
    /// Size of the filter's bitset, which its header must confirm.
    num_bytes: u64,
    /// Index of the header among the reads.
    header: usize,
    /// Each block's index in the filter and its index among the reads.
    blocks: Vec<(usize, usize)>,
}

impl Probe {
    /// The filter of the blocks in `read`, or `None` if the header does not confirm
    /// the filter's size or a block was cut short.
    fn filter(&self, read: &[Bytes]) -> Option<ProbedBloomFilter> {
        if header_num_bytes(&read[self.header]) != Some(self.num_bytes)
            || self
                .blocks
                .iter()
                .any(|(_, range)| read[*range].len() != BLOOM_FILTER_BLOCK_BYTES)
        {
            return None;
        }
        let num_blocks = (self.num_bytes / BLOOM_FILTER_BLOCK_BYTES as u64) as usize;
        let blocks = self
            .blocks
            .iter()
            .map(|(index, range)| (*index, Sbbf::new(&read[*range])));
        Some(ProbedBloomFilter::new(num_blocks, blocks))
    }
}

/// Reads, of the large Bloom filters of `columns` in `row_groups`, only the blocks
/// that the predicate's values map to, in one request. Filters that are small or not
/// confirmed by their header are left out for the caller to read whole.
async fn probe_bloom_filters(
    reader: &mut dyn AsyncFileReader,
    metadata: &ParquetMetaData,
    guarantees: &[LiteralGuarantee],
    columns: &[BloomFilterColumn],
    row_groups: &[usize],
    wanted: &(dyn Fn(usize, usize) -> bool + Sync),
) -> HashMap<(usize, usize), ProbedBloomFilter> {
    let mut ranges = vec![];
    let mut probes = vec![];
    for (name, column, descriptor) in columns {
        let Some(values) = guarantees
            .iter()
            .find(|g| g.guarantee == Guarantee::In && g.column.name() == name)
            .map(|g| &g.literals)
        else {
            continue;
        };
        let encoded: Vec<Vec<u8>> = values
            .iter()
            .filter_map(|v| BloomFilterStatistics::plain_encode(v, descriptor))
            .collect();
        if encoded.is_empty()
            || encoded.len() != values.len()
            || values.len() > MAX_PROBED_VALUES
        {
            continue;
        }
        for &row_group in row_groups.iter().filter(|&&rg| wanted(rg, *column)) {
            let chunk = metadata.row_group(row_group).column(*column);
            if let Some(probe) = plan_probe(chunk, &encoded, &mut ranges) {
                probes.push(((row_group, *column), probe));
            }
        }
    }
    if probes.is_empty() {
        return HashMap::new();
    }
    let read = match reader.get_byte_ranges(ranges).await {
        Ok(read) => read,
        Err(e) => {
            debug!("Reading whole Bloom filters after probing failed: {e}");
            return HashMap::new();
        }
    };
    probes
        .into_iter()
        .filter_map(|(key, probe)| Some((key, probe.filter(&read)?)))
        .collect()
}

/// Plans the reads that probe `chunk`'s Bloom filter for the `encoded` values, adding
/// them to `ranges`; `None` if the filter is small or its location unknown.
fn plan_probe(
    chunk: &ColumnChunkMetaData,
    encoded: &[Vec<u8>],
    ranges: &mut Vec<Range<u64>>,
) -> Option<Probe> {
    let offset = u64::try_from(chunk.bloom_filter_offset()?).ok()?;
    let length = u64::try_from(chunk.bloom_filter_length()?).ok()?;
    if length <= PROBE_ABOVE_BYTES as u64 {
        return None;
    }
    // A header of a few bytes, then a bitset of a power of two of bytes, as writers
    // size it: the header read alongside confirms the size before any block is used.
    let num_bytes = 1u64 << length.ilog2();
    let header_len = length - num_bytes;
    if header_len == 0 || header_len > 64 {
        return None;
    }
    let num_blocks = (num_bytes / BLOOM_FILTER_BLOCK_BYTES as u64) as usize;
    let header = ranges.len();
    ranges.push(offset..offset + header_len);
    let mut blocks: Vec<(usize, usize)> = vec![];
    for value in encoded {
        let index = ProbedBloomFilter::block_index(num_blocks, value);
        if blocks.iter().any(|(read, _)| *read == index) {
            continue;
        }
        let start = offset + header_len + (index * BLOOM_FILTER_BLOCK_BYTES) as u64;
        blocks.push((index, ranges.len()));
        ranges.push(start..start + BLOOM_FILTER_BLOCK_BYTES as u64);
    }
    Some(Probe {
        num_bytes,
        header,
        blocks,
    })
}

/// Adds the probed Bloom filters of `columns` in `row_groups` to `statistics`, which
/// holds an entry for every row group of the file, and returns the row group columns
/// whose filters are left to read whole. Of the filters of a row group and leaf
/// column that `wanted` rejects, it reads nothing.
pub(crate) async fn load_probed<'a>(
    reader: &mut dyn AsyncFileReader,
    metadata: &ParquetMetaData,
    guarantees: &[LiteralGuarantee],
    columns: &'a [BloomFilterColumn],
    row_groups: &[usize],
    wanted: &(dyn Fn(usize, usize) -> bool + Sync),
    statistics: &mut [BloomFilterStatistics],
) -> Vec<(usize, &'a BloomFilterColumn)> {
    let mut probed =
        probe_bloom_filters(reader, metadata, guarantees, columns, row_groups, wanted)
            .await;
    let mut unprobed = vec![];
    for &row_group in row_groups {
        for column in columns.iter().filter(|column| wanted(row_group, column.1)) {
            let (name, index, descriptor) = column;
            match probed.remove(&(row_group, *index)) {
                Some(filter) => statistics[row_group].insert_probed(
                    name,
                    filter,
                    Arc::clone(descriptor),
                ),
                None if metadata
                    .row_group(row_group)
                    .column(*index)
                    .bloom_filter_offset()
                    .is_some() =>
                {
                    unprobed.push((row_group, column))
                }
                None => {}
            }
        }
    }
    unprobed
}

/// The most bytes of whole Bloom filters that one request reads together.
const WHOLE_FILTERS_PER_READ_BYTES: u64 = 8 * 1024 * 1024;

/// Reads the whole Bloom filters of `chunks`, each a row group and one of its columns,
/// together rather than one after another: those whose offset and length the metadata
/// records, in requests of at most [`WHOLE_FILTERS_PER_READ_BYTES`] through
/// [`AsyncFileReader::get_metadata_ranges`], whose ranges a reader may fetch at once.
/// Adds each filter it reads to `statistics`, counts in `errors` those a request
/// failed for, and returns the chunks it leaves to read one by one: those whose
/// filter's length the metadata does not record, or whose bytes are not a filter of
/// exactly that length.
pub(crate) async fn load_whole<'a>(
    reader: &mut dyn AsyncFileReader,
    metadata: &ParquetMetaData,
    chunks: Vec<(usize, &'a BloomFilterColumn)>,
    statistics: &mut [BloomFilterStatistics],
    errors: &Count,
) -> Vec<(usize, &'a BloomFilterColumn)> {
    let mut left = vec![];
    let mut located = vec![];
    for (row_group, column) in chunks {
        let chunk = metadata.row_group(row_group).column(column.1);
        let range = chunk
            .bloom_filter_offset()
            .zip(chunk.bloom_filter_length())
            .and_then(|(offset, length)| {
                let offset = u64::try_from(offset).ok()?;
                Some(offset..offset.checked_add(u64::try_from(length).ok()?)?)
            });
        match range {
            Some(range) => located.push((row_group, column, range)),
            None => left.push((row_group, column)),
        }
    }
    let mut rest = located.as_slice();
    while !rest.is_empty() {
        let mut bytes = 0;
        let len = rest
            .iter()
            .take_while(|(_, _, range)| {
                bytes += range.end - range.start;
                bytes <= WHOLE_FILTERS_PER_READ_BYTES
            })
            .count()
            .max(1);
        let (batch, after) = rest.split_at(len);
        rest = after;
        let ranges = batch.iter().map(|(_, _, range)| range.clone()).collect();
        match reader.get_metadata_ranges(ranges).await {
            Ok(read) if read.len() == batch.len() => {
                for ((row_group, column, _), bytes) in batch.iter().zip(read) {
                    match Sbbf::from_bytes(&bytes) {
                        Ok(filter) => statistics[*row_group].insert(
                            column.0.as_str(),
                            filter,
                            Arc::clone(&column.2),
                        ),
                        Err(_) => left.push((*row_group, *column)),
                    }
                }
            }
            Ok(_) => left.extend(
                batch
                    .iter()
                    .map(|(row_group, column, _)| (*row_group, *column)),
            ),
            Err(e) => {
                debug!("Ignoring error reading bloom filters: {e}");
                errors.add(batch.len());
            }
        }
    }
    left
}

/// Return true if the probed Bloom filters of every row group rule out `predicate`.
/// Only filters large enough to probe are read.
pub async fn bloom_filters_rule_out_file(
    reader: &mut dyn AsyncFileReader,
    metadata: &ParquetMetaData,
    predicate: &PruningPredicate,
    file_schema: &Schema,
) -> bool {
    let num_row_groups = metadata.num_row_groups();
    if num_row_groups == 0 {
        return false;
    }
    let parquet_schema = metadata.file_metadata().schema_descr();
    let columns: Vec<BloomFilterColumn> = bloom_columns(predicate)
        .filter_map(|name| {
            let field = file_schema.field_with_name(name).ok()?;
            let index = top_level_leaf(parquet_schema, field)?;
            Some((name.to_owned(), index, parquet_schema.column(index)))
        })
        .collect();
    if columns.is_empty() {
        return false;
    }
    let row_groups: Vec<usize> = (0..num_row_groups).collect();
    let mut statistics = vec![BloomFilterStatistics::new(); num_row_groups];
    load_probed(
        reader,
        metadata,
        predicate.literal_guarantees(),
        &columns,
        &row_groups,
        &|_, _| true,
        &mut statistics,
    )
    .await;
    statistics.iter().all(|statistics| {
        !statistics.is_empty()
            && predicate
                .prune(statistics)
                .is_ok_and(|keep| keep.first() == Some(&false))
    })
}

/// The file's top-level primitive column holding `field`: the one with the field's
/// id where the table records ids, as Iceberg does, else the one of its name.
fn top_level_leaf(parquet_schema: &SchemaDescriptor, field: &Field) -> Option<usize> {
    let id = field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)
        .map(|id| id.parse::<i32>().ok());
    (0..parquet_schema.num_columns()).find(|&index| {
        let column = parquet_schema.column(index);
        if column.path().parts().len() != 1 {
            return false;
        }
        let info = column.self_type().get_basic_info();
        match id {
            Some(Some(id)) => info.has_id() && info.id() == id,
            Some(None) => false,
            None => column.name() == field.name(),
        }
    })
}

/// The bitset size of a Bloom filter header that is exactly `num_bytes` followed by
/// the only algorithm, hash and compression the format defines.
fn header_num_bytes(header: &[u8]) -> Option<u64> {
    /// Fields 2 to 4, each a union holding its one empty variant, and the struct's end.
    const DEFINED_FIELDS: [u8; 13] = [
        0x1c, 0x1c, 0x00, 0x00, 0x1c, 0x1c, 0x00, 0x00, 0x1c, 0x1c, 0x00, 0x00, 0x00,
    ];
    // Field 1 is a Thrift compact i32: a short-form field header, then a zigzag varint.
    let (&first, rest) = header.split_first()?;
    if first != 0x15 {
        return None;
    }
    let mut value = 0u64;
    for (i, &byte) in rest.iter().take(5).enumerate() {
        value |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            if rest[i + 1..] != DEFINED_FIELDS {
                return None;
            }
            let decoded = ((value >> 1) as i64) ^ -((value & 1) as i64);
            return u64::try_from(decoded).ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::{ArrayRef, Int32Array, Int64Array, RecordBatch};
    use arrow::datatypes::DataType;
    use datafusion_common::{Column, ScalarValue};
    use datafusion_expr::{Expr, col, lit};
    use datafusion_physical_expr::planner::logical2physical;
    use datafusion_pruning::PruningPredicateBuilder;
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::ParquetMetaDataReader;
    use parquet::file::properties::WriterProperties;

    /// A Parquet file of `batch` with a Bloom filter per column sized for `ndv`.
    fn write_with_bloom_filters(batch: &RecordBatch, ndv: u64) -> Bytes {
        let properties = WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(ndv)
            .set_bloom_filter_fpp(0.01)
            .build();
        let mut out = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut out, batch.schema(), Some(properties)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        Bytes::from(out)
    }

    /// A file of one Int64 column `a` holding `values`, with a Bloom filter sized for
    /// `ndv`.
    fn file_with_bloom_filter(values: Vec<i64>, ndv: u64) -> Bytes {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))])
                .unwrap();
        write_with_bloom_filters(&batch, ndv)
    }

    fn parse_metadata(data: &Bytes) -> ParquetMetaData {
        ParquetMetaDataReader::new().parse_and_finish(data).unwrap()
    }

    fn pruning_predicate(expr: Expr, schema: &Schema) -> PruningPredicate {
        let expr = logical2physical(&expr, schema);
        PruningPredicateBuilder::new()
            .with_file_schema(Arc::new(schema.clone()))
            .try_build(expr)
            .unwrap()
    }

    fn equal_to(values: impl IntoIterator<Item = i64>) -> LiteralGuarantee {
        LiteralGuarantee {
            column: Column::from_name("a"),
            guarantee: Guarantee::In,
            literals: values
                .into_iter()
                .map(|v| ScalarValue::Int64(Some(v)))
                .collect(),
        }
    }

    #[test]
    fn only_positive_membership_can_prune_with_a_bloom_filter() {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]);
        let not_in = col("a").in_list(vec![lit(1i64), lit(2i64)], true);
        let predicate = pruning_predicate(not_in.clone(), &schema);
        assert_eq!(bloom_columns(&predicate).count(), 0);
        let predicate = pruning_predicate(not_in.and(col("b").eq(lit(4i64))), &schema);
        assert_eq!(bloom_columns(&predicate).collect::<Vec<_>>(), ["b"]);
    }

    #[tokio::test]
    async fn test_probe_bloom_filters_matches_whole_filter() {
        let data = file_with_bloom_filter((0..200_000).map(|i| i * 7).collect(), 200_000);
        let metadata = parse_metadata(&data);
        let chunk = metadata.row_group(0).column(0);
        assert!(chunk.bloom_filter_length().unwrap() > PROBE_ABOVE_BYTES);
        let whole = Sbbf::read_from_column_chunk(chunk, &data).unwrap().unwrap();
        let columns = [(
            "a".to_string(),
            0,
            metadata.file_metadata().schema_descr().column(0),
        )];
        // Present values, absent ones, and absent ones the filter wrongly keeps alike.
        let mut kept_absent = 0;
        for start in (0..20_000i64).step_by(64) {
            let values: Vec<i64> = (start..start + 64).collect();
            let probed = probe_bloom_filters(
                &mut std::io::Cursor::new(data.to_vec()),
                &metadata,
                &[equal_to(values.iter().copied())],
                &columns,
                &[0],
                &|_, _| true,
            )
            .await;
            let probed = &probed[&(0, 0)];
            for value in values {
                let expected = whole.check(&value);
                assert_eq!(probed.check(&value.to_le_bytes()), expected, "{value}");
                if value % 7 == 0 {
                    assert!(expected);
                } else if expected {
                    kept_absent += 1;
                }
            }
        }
        assert!(kept_absent < 20_000 / 20, "{kept_absent} false positives");
    }

    #[tokio::test]
    async fn test_probe_bloom_filters_skips_small_filters_and_many_values() {
        let data = file_with_bloom_filter((0..1000).collect(), 1000);
        let metadata = parse_metadata(&data);
        let columns = [(
            "a".to_string(),
            0,
            metadata.file_metadata().schema_descr().column(0),
        )];
        let probed = probe_bloom_filters(
            &mut std::io::Cursor::new(data.to_vec()),
            &metadata,
            &[equal_to([5])],
            &columns,
            &[0],
            &|_, _| true,
        )
        .await;
        assert!(probed.is_empty());

        let data = file_with_bloom_filter((0..200_000).collect(), 200_000);
        let probed = probe_bloom_filters(
            &mut std::io::Cursor::new(data.to_vec()),
            &parse_metadata(&data),
            &[equal_to(0..(MAX_PROBED_VALUES as i64 + 1))],
            &columns,
            &[0],
            &|_, _| true,
        )
        .await;
        assert!(probed.is_empty());
    }

    #[tokio::test]
    async fn test_bloom_filters_rule_out_file() {
        let data = file_with_bloom_filter((0..200_000).map(|i| i * 7).collect(), 200_000);
        let metadata = parse_metadata(&data);
        let chunk = metadata.row_group(0).column(0);
        let whole = Sbbf::read_from_column_chunk(chunk, &data).unwrap().unwrap();
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        let rules_out = |value: i64| {
            let predicate = pruning_predicate(col("a").eq(lit(value)), &schema);
            let data = data.to_vec();
            let metadata = &metadata;
            let schema = &schema;
            async move {
                bloom_filters_rule_out_file(
                    &mut std::io::Cursor::new(data),
                    metadata,
                    &predicate,
                    schema,
                )
                .await
            }
        };
        assert!(!rules_out(7 * 1234).await);
        let absent = (1..1000).find(|v| v % 7 != 0 && !whole.check(v)).unwrap();
        assert!(rules_out(absent).await);
        // Without a filter large enough to probe, nothing is ruled out.
        let small = file_with_bloom_filter((0..1000).collect(), 1000);
        let predicate = pruning_predicate(col("a").eq(lit(5000i64)), &schema);
        assert!(
            !bloom_filters_rule_out_file(
                &mut std::io::Cursor::new(small.to_vec()),
                &parse_metadata(&small),
                &predicate,
                &schema,
            )
            .await
        );
    }

    #[tokio::test]
    async fn test_bloom_filters_rule_out_file_type_or_field_id_mismatch() {
        // A column written as int and later widened to long by the table, and one whose
        // field id is not the table's.
        let write = |field: Field, values: ArrayRef| {
            let schema = Arc::new(Schema::new(vec![field]));
            let batch = RecordBatch::try_new(schema, vec![values]).unwrap();
            write_with_bloom_filters(&batch, 200_000)
        };
        let with_id = |id: &str| {
            Field::new("a", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )]))
        };
        let rules_out = |data: Bytes, table: Schema, value: i64| async move {
            let predicate = pruning_predicate(col("a").eq(lit(value)), &table);
            bloom_filters_rule_out_file(
                &mut std::io::Cursor::new(data.to_vec()),
                &parse_metadata(&data),
                &predicate,
                &table,
            )
            .await
        };
        let long_table = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        let ints = write(
            Field::new("a", DataType::Int32, false),
            Arc::new(Int32Array::from_iter_values(0..200_000)),
        );
        // A long of a column that Iceberg widened from int hashes as the int the file
        // stores: present, it is kept, and absent, ruled out.
        assert!(!rules_out(ints.clone(), long_table.clone(), 1234).await);
        let int_filter = Sbbf::read_from_column_chunk(
            parse_metadata(&ints).row_group(0).column(0),
            &ints,
        )
        .unwrap()
        .unwrap();
        let absent_int = (300_000..).find(|v: &i32| !int_filter.check(v)).unwrap();
        assert!(rules_out(ints, long_table, i64::from(absent_int)).await);

        let longs = write(
            with_id("1"),
            Arc::new(Int64Array::from_iter_values(0..200_000)),
        );
        let whole = Sbbf::read_from_column_chunk(
            parse_metadata(&longs).row_group(0).column(0),
            &longs,
        )
        .unwrap()
        .unwrap();
        let absent = (300_000..).find(|v: &i64| !whole.check(v)).unwrap();
        assert!(rules_out(longs.clone(), Schema::new(vec![with_id("1")]), absent).await);
        assert!(!rules_out(longs, Schema::new(vec![with_id("2")]), absent).await);
    }

    #[tokio::test]
    async fn test_bloom_filters_rule_out_file_reordered_columns() {
        let field = |name: &str, id: Option<&str>| {
            let field = Field::new(name, DataType::Int64, false);
            match id {
                Some(id) => field.with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    id.to_string(),
                )])),
                None => field,
            }
        };
        for ids in [false, true] {
            let id = |n: &'static str| ids.then_some(n);
            let file_schema =
                Arc::new(Schema::new(vec![field("a", id("1")), field("b", id("2"))]));
            let batch = RecordBatch::try_new(
                file_schema,
                vec![
                    Arc::new(Int64Array::from_iter_values(0..200_000)),
                    Arc::new(Int64Array::from_iter_values(0..200_000)),
                ],
            )
            .unwrap();
            let data = write_with_bloom_filters(&batch, 200_000);
            let metadata = parse_metadata(&data);
            let whole =
                Sbbf::read_from_column_chunk(metadata.row_group(0).column(1), &data)
                    .unwrap()
                    .unwrap();
            let absent = (300_000..).find(|v: &i64| !whole.check(v)).unwrap();
            // The table lists the columns in another order.
            let table = Schema::new(vec![field("b", id("2")), field("a", id("1"))]);
            let predicate = pruning_predicate(col("b").eq(lit(absent)), &table);
            assert!(
                bloom_filters_rule_out_file(
                    &mut std::io::Cursor::new(data.to_vec()),
                    &metadata,
                    &predicate,
                    &table,
                )
                .await,
                "ids: {ids}"
            );
        }
    }

    #[test]
    fn test_header_num_bytes() {
        // Field 1 (i32, short form), zigzag varint of 1024, then the other fields.
        let fields = [
            0x1c, 0x1c, 0x00, 0x00, 0x1c, 0x1c, 0x00, 0x00, 0x1c, 0x1c, 0x00, 0x00, 0x00,
        ];
        let header = |prefix: &[u8]| [prefix, &fields[..]].concat();
        assert_eq!(header_num_bytes(&header(&[0x15, 0x80, 0x10])), Some(1024));
        assert_eq!(header_num_bytes(&header(&[0x15, 0x40])), Some(32));
        assert_eq!(header_num_bytes(&header(&[0x16, 0x40])), None);
        assert_eq!(header_num_bytes(&[0x15, 0x80]), None);
        assert_eq!(header_num_bytes(&[]), None);
        // Only num_bytes, or bytes after the header: not trusted.
        assert_eq!(header_num_bytes(&[0x15, 0x40]), None);
        assert_eq!(
            header_num_bytes(&[header(&[0x15, 0x40]), vec![0]].concat()),
            None
        );
    }
}
