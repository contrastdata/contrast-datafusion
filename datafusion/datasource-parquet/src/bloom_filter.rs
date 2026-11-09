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

//! Loaded Parquet Split Block Bloom Filter (SBBF) data, with a
//! [`PruningStatistics`] adapter so the predicate-pruning machinery in
//! [`datafusion_pruning`] can consume it.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use arrow::array::{ArrayRef, BooleanArray};
use arrow::datatypes::{Field, Schema};
use datafusion_common::pruning::PruningStatistics;
use datafusion_common::{Column, ScalarValue};
use datafusion_physical_expr::utils::{Guarantee, LiteralGuarantee};
use datafusion_pruning::PruningPredicate;
use log::debug;
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::basic::Type;
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::ParquetMetaData;
use parquet::schema::types::SchemaDescriptor;

/// In memory Parquet Split Block Bloom Filters (SBBF).
///
/// This structure implements [`PruningStatistics`] and is used to prune
/// Parquet row groups and data pages based on the query predicate.
#[derive(Debug, Clone, Default)]
pub struct BloomFilterStatistics {
    /// Per-column Bloom filters keyed by predicate column name.
    column_sbbf: HashMap<String, ColumnBloomFilter>,
}

#[derive(Debug, Clone)]
struct ColumnBloomFilter {
    /// The Bloom filter, whole or the blocks the predicate's literals map to.
    filter: ColumnFilter,
    /// Parquet physical [`Type`] needed to evaluate literals against the filter.
    physical_type: Type,
    /// Type length from the Parquet column descriptor.
    type_length: i32,
}

#[derive(Debug, Clone)]
enum ColumnFilter {
    Whole(Sbbf),
    Probed(ProbedBloomFilter),
}

impl ColumnFilter {
    fn check(&self, encoded: &[u8]) -> bool {
        match self {
            Self::Whole(sbbf) => sbbf.check(encoded),
            Self::Probed(probed) => probed.check(encoded),
        }
    }
}

/// The blocks of a Split Block Bloom Filter that given values map to, read without the rest:
/// a row group of tens of millions of distinct values has a filter of tens of MiB, of which a
/// lookup needs one 32-byte block per value.
#[derive(Debug, Clone)]
pub struct ProbedBloomFilter {
    num_blocks: usize,
    /// Each read block as a filter of one block, by its index in the whole filter.
    blocks: HashMap<usize, Sbbf>,
}

/// The size of a filter block.
pub const BLOOM_FILTER_BLOCK_BYTES: usize = 32;

impl ProbedBloomFilter {
    /// The index of the block that `encoded`, a value's Parquet plain encoding, maps to in a
    /// filter of `num_blocks` blocks: the high half of its XXH64 hash (seed 0) scaled to the
    /// number of blocks, as the Parquet specification defines.
    pub fn block_index(num_blocks: usize, encoded: &[u8]) -> usize {
        let hash = twox_hash::XxHash64::oneshot(0, encoded);
        (((hash >> 32).saturating_mul(num_blocks as u64)) >> 32) as usize
    }

    /// A filter of `num_blocks` blocks of which `blocks` were read, by index.
    pub fn new(
        num_blocks: usize,
        blocks: impl IntoIterator<Item = (usize, Sbbf)>,
    ) -> Self {
        Self {
            num_blocks,
            blocks: blocks.into_iter().collect(),
        }
    }

    /// Whether the value may be in the filter: a value whose block was not read may be.
    fn check(&self, encoded: &[u8]) -> bool {
        // In a filter of one block every value maps to that block, and the bits a value sets in
        // its block do not depend on the number of blocks.
        self.blocks
            .get(&Self::block_index(self.num_blocks, encoded))
            .is_none_or(|block| block.check(encoded))
    }
}

impl BloomFilterStatistics {
    /// Create an empty [`BloomFilterStatistics`]
    pub fn new() -> Self {
        Default::default()
    }

    /// Create an empty [`BloomFilterStatistics`] with the specified capacity
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            column_sbbf: HashMap::with_capacity(capacity),
        }
    }

    /// Add a Bloom filter for the specified column, along with the column's
    /// Parquet physical [`Type`] and type length from the column descriptor.
    pub fn insert(
        &mut self,
        column: impl Into<String>,
        sbbf: Sbbf,
        ty: Type,
        type_length: i32,
    ) {
        self.column_sbbf.insert(
            column.into(),
            ColumnBloomFilter {
                filter: ColumnFilter::Whole(sbbf),
                physical_type: ty,
                type_length,
            },
        );
    }

    /// Whether a filter for `column` was added.
    pub fn has_column(&self, column: &str) -> bool {
        self.column_sbbf.contains_key(column)
    }

    /// Add the probed blocks of a column's Bloom filter.
    pub fn insert_probed(
        &mut self,
        column: impl Into<String>,
        probed: ProbedBloomFilter,
        ty: Type,
        type_length: i32,
    ) {
        self.column_sbbf.insert(
            column.into(),
            ColumnBloomFilter {
                filter: ColumnFilter::Probed(probed),
                physical_type: ty,
                type_length,
            },
        );
    }

    /// The Parquet plain encoding of `value` in a column of `parquet_type`, which a Bloom filter
    /// hashes; `None` for values a filter cannot be asked about.
    pub fn encoded(
        value: &ScalarValue,
        parquet_type: &Type,
        type_length: i32,
    ) -> Option<Vec<u8>> {
        // A filter hashes values as the column stores them: a value of another physical type,
        // such as a long looked up in a column written as int before the type was widened,
        // hashes differently and would be wrongly ruled out.
        let stored_as = |physical: Type| (*parquet_type == physical).then_some(());
        Some(match value {
            ScalarValue::Utf8(Some(v))
            | ScalarValue::Utf8View(Some(v))
            | ScalarValue::LargeUtf8(Some(v)) => {
                stored_as(Type::BYTE_ARRAY)?;
                v.as_bytes().to_vec()
            }
            ScalarValue::Binary(Some(v))
            | ScalarValue::BinaryView(Some(v))
            | ScalarValue::LargeBinary(Some(v)) => {
                stored_as(Type::BYTE_ARRAY)?;
                v.clone()
            }
            ScalarValue::FixedSizeBinary(_, Some(v)) => {
                stored_as(Type::FIXED_LEN_BYTE_ARRAY)?;
                v.clone()
            }
            ScalarValue::Boolean(Some(v)) => {
                stored_as(Type::BOOLEAN)?;
                vec![u8::from(*v)]
            }
            ScalarValue::Float64(Some(v)) => {
                stored_as(Type::DOUBLE)?;
                v.to_le_bytes().to_vec()
            }
            ScalarValue::Float32(Some(v)) => {
                stored_as(Type::FLOAT)?;
                v.to_le_bytes().to_vec()
            }
            ScalarValue::Int64(Some(v)) => {
                stored_as(Type::INT64)?;
                v.to_le_bytes().to_vec()
            }
            ScalarValue::Int32(Some(v)) => {
                stored_as(Type::INT32)?;
                v.to_le_bytes().to_vec()
            }
            ScalarValue::UInt64(Some(v)) => {
                stored_as(Type::INT64)?;
                v.to_le_bytes().to_vec()
            }
            ScalarValue::UInt32(Some(v)) => {
                stored_as(Type::INT32)?;
                v.to_le_bytes().to_vec()
            }
            //https://github.com/apache/parquet-format/blob/eb4b31c1d64a01088d02a2f9aefc6c17c54cc6fc/Encodings.md?plain=1#L35-L42
            // DECIMAL annotates int32 for precision 1-9, int64 for 1-18, and fixed-length byte
            // arrays (big-endian) of the column's length.
            ScalarValue::Decimal128(Some(v), p, _) => match parquet_type {
                Type::INT32 if *p <= 9 => (*v as i32).to_le_bytes().to_vec(),
                Type::INT64 if *p <= 18 => (*v as i64).to_le_bytes().to_vec(),
                Type::FIXED_LEN_BYTE_ARRAY => {
                    let type_length = usize::try_from(type_length)
                        .ok()
                        .filter(|length| (1..=16).contains(length))?;
                    let b = v.to_be_bytes();
                    b[(b.len() - type_length)..].to_vec()
                }
                _ => return None,
            },
            ScalarValue::Dictionary(_, inner) => {
                return Self::encoded(inner, parquet_type, type_length);
            }
            _ => return None,
        })
    }

    /// Whether `filter` may contain `value`: values it cannot be asked about may be present.
    fn check_scalar(
        filter: &ColumnFilter,
        value: &ScalarValue,
        parquet_type: &Type,
        type_length: i32,
    ) -> bool {
        Self::encoded(value, parquet_type, type_length)
            .is_none_or(|encoded| filter.check(&encoded))
    }
}

/// Filters at most this large are read whole: a block or the whole filter is one request.
const PROBE_ABOVE_BYTES: i32 = 64 * 1024;
/// Probing reads a block per value, so a predicate on more values reads whole filters.
const MAX_PROBED_VALUES: usize = 64;

/// A column with a Bloom filter that a predicate's literals may be checked against: its name,
/// leaf index, physical type and type length.
pub type BloomFilterColumn = (String, usize, Type, i32);

/// Reads, for each of `row_groups` and `columns` whose filter is large, only the blocks that the
/// values the predicate requires of the column map to, in one request for the whole file.
/// Filters that are small, of unknown length, or not confirmed by their header are left out:
/// the caller reads them whole.
pub async fn probe_bloom_filters(
    reader: &mut dyn AsyncFileReader,
    metadata: &ParquetMetaData,
    guarantees: &[LiteralGuarantee],
    columns: &[BloomFilterColumn],
    row_groups: &[usize],
) -> HashMap<(usize, usize), ProbedBloomFilter> {
    struct Probe {
        row_group: usize,
        column: usize,
        num_bytes: u64,
        header: usize,
        /// Each block's index in the filter and its range among the reads.
        blocks: Vec<(usize, usize)>,
    }
    let mut ranges: Vec<Range<u64>> = vec![];
    let mut probes = vec![];
    for (name, column, physical_type, type_length) in columns {
        let Some(values) = guarantees
            .iter()
            .find(|g| g.guarantee == Guarantee::In && g.column.name() == name)
            .map(|g| &g.literals)
        else {
            continue;
        };
        let encoded: Vec<Vec<u8>> = values
            .iter()
            .filter_map(|v| {
                BloomFilterStatistics::encoded(v, physical_type, *type_length)
            })
            .collect();
        if encoded.is_empty()
            || encoded.len() != values.len()
            || values.len() > MAX_PROBED_VALUES
        {
            continue;
        }
        for &row_group in row_groups {
            let chunk = metadata.row_group(row_group).column(*column);
            let (Some(offset), Some(length)) =
                (chunk.bloom_filter_offset(), chunk.bloom_filter_length())
            else {
                continue;
            };
            let (Ok(offset), Ok(length)) = (u64::try_from(offset), u64::try_from(length))
            else {
                continue;
            };
            if length <= PROBE_ABOVE_BYTES as u64 {
                continue;
            }
            // A header of a few bytes, then a bitset of a power of two of bytes, as writers
            // size it: the header read alongside confirms the size before any block is used.
            let num_bytes = 1u64 << length.ilog2();
            let header_len = length - num_bytes;
            if header_len == 0 || header_len > 64 {
                continue;
            }
            let num_blocks = (num_bytes / BLOOM_FILTER_BLOCK_BYTES as u64) as usize;
            let header = ranges.len();
            ranges.push(offset..offset + header_len);
            let mut blocks: Vec<(usize, usize)> = vec![];
            for value in &encoded {
                let index = ProbedBloomFilter::block_index(num_blocks, value);
                if blocks.iter().any(|(read, _)| *read == index) {
                    continue;
                }
                let start =
                    offset + header_len + (index * BLOOM_FILTER_BLOCK_BYTES) as u64;
                blocks.push((index, ranges.len()));
                ranges.push(start..start + BLOOM_FILTER_BLOCK_BYTES as u64);
            }
            probes.push(Probe {
                row_group,
                column: *column,
                num_bytes,
                header,
                blocks,
            });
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
        .filter(|probe| {
            header_num_bytes(&read[probe.header]) == Some(probe.num_bytes)
                && probe
                    .blocks
                    .iter()
                    .all(|(_, range)| read[*range].len() == BLOOM_FILTER_BLOCK_BYTES)
        })
        .map(|probe| {
            let num_blocks = (probe.num_bytes / BLOOM_FILTER_BLOCK_BYTES as u64) as usize;
            let blocks = probe
                .blocks
                .iter()
                .map(|(index, range)| (*index, Sbbf::new(&read[*range])));
            (
                (probe.row_group, probe.column),
                ProbedBloomFilter::new(num_blocks, blocks),
            )
        })
        .collect()
}

/// Whether the Bloom filters of a file rule out every row group for `predicate`, telling by
/// probing large filters through `reader`: what a planner can learn before handing the file to a
/// scan. False when any row group might match or its filters cannot tell.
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
    let columns: Vec<BloomFilterColumn> = predicate
        .literal_columns()
        .into_iter()
        .filter_map(|name| {
            let field = file_schema.field_with_name(&name).ok()?;
            let index = top_level_leaf(parquet_schema, field)?;
            let column = parquet_schema.column(index);
            Some((name, index, column.physical_type(), column.type_length()))
        })
        .collect();
    if columns.is_empty() {
        return false;
    }
    let row_groups: Vec<usize> = (0..num_row_groups).collect();
    let mut probed = probe_bloom_filters(
        reader,
        metadata,
        predicate.literal_guarantees(),
        &columns,
        &row_groups,
    )
    .await;
    row_groups.into_iter().all(|row_group| {
        let mut statistics = BloomFilterStatistics::with_capacity(columns.len());
        for (name, index, physical_type, type_length) in &columns {
            if let Some(filter) = probed.remove(&(row_group, *index)) {
                statistics.insert_probed(
                    name.clone(),
                    filter,
                    *physical_type,
                    *type_length,
                );
            }
        }
        !statistics.column_sbbf.is_empty()
            && predicate
                .prune(&statistics)
                .is_ok_and(|keep| keep.first() == Some(&false))
    })
}

/// The file's top-level primitive column that holds `field` of the table: the one with the
/// field's id where the table records one, as Iceberg does (a renamed or reordered column keeps
/// its id), else the one of the field's name.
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

/// The bitset size a Bloom filter header gives, if the header is the whole of `header`: field 1,
/// `num_bytes`, a Thrift compact i32 (short-form field header, zigzag varint), then the block
/// algorithm, XXHASH and no compression, the only ones the format defines, and the end of the
/// struct. A header of any other shape, or with bytes after it, is not trusted: the filter is then
/// read whole.
fn header_num_bytes(header: &[u8]) -> Option<u64> {
    /// Fields 2 to 4, each a union holding its one empty variant, and the struct's end.
    const DEFINED_FIELDS: [u8; 13] = [
        0x1c, 0x1c, 0x00, 0x00, 0x1c, 0x1c, 0x00, 0x00, 0x1c, 0x1c, 0x00, 0x00, 0x00,
    ];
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

impl PruningStatistics for BloomFilterStatistics {
    fn min_values(&self, _column: &Column) -> Option<ArrayRef> {
        None
    }

    fn max_values(&self, _column: &Column) -> Option<ArrayRef> {
        None
    }

    fn num_containers(&self) -> usize {
        1
    }

    fn null_counts(&self, _column: &Column) -> Option<ArrayRef> {
        None
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        None
    }

    /// Use bloom filters to determine if we are sure this column can not
    /// possibly contain `values`
    ///
    /// The `contained` API returns false if the bloom filters knows that *ALL*
    /// of the values in a column are not present.
    fn contained(
        &self,
        column: &Column,
        values: &HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        let column_bloom_filter = self.column_sbbf.get(column.name.as_str())?;

        // Bloom filters are probabilistic data structures that can return false
        // positives (i.e. it might return true even if the value is not
        // present) however, the bloom filter will return `false` if the value is
        // definitely not present.

        let known_not_present = values
            .iter()
            .map(|value| {
                BloomFilterStatistics::check_scalar(
                    &column_bloom_filter.filter,
                    value,
                    &column_bloom_filter.physical_type,
                    column_bloom_filter.type_length,
                )
            })
            // The row group doesn't contain any of the values if
            // all the checks are false
            .all(|v| !v);

        let contains = if known_not_present {
            Some(false)
        } else {
            // Given the bloom filter is probabilistic, we can't be sure that
            // the row group actually contains the values. Return `None` to
            // indicate this uncertainty
            None
        };

        Some(BooleanArray::from(vec![contains]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::reader::ParquetFileReader;
    use crate::test_util::ExpectedPruning;
    use crate::{ParquetAccessPlan, ParquetFileMetrics, RowGroupAccessPlanFilter};

    use arrow::array::Decimal128Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use bytes::{BufMut, BytesMut};
    use datafusion_common::Result;
    use datafusion_expr::{Expr, col, lit};
    use datafusion_physical_expr::planner::logical2physical;
    use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion_pruning::{PruningPredicate, PruningPredicateBuilder};
    use object_store::{ObjectStore, ObjectStoreExt};
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::ParquetRecordBatchStreamBuilder;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    fn build_test_pruning_predicate(
        expr: Arc<dyn datafusion_physical_plan::PhysicalExpr>,
        schema: Schema,
    ) -> PruningPredicate {
        PruningPredicateBuilder::new()
            .with_file_schema(Arc::new(schema))
            .try_build(expr)
            .unwrap()
    }

    /// A file of one Int64 column `a` holding `values`, with a Bloom filter sized for `ndv`.
    fn file_with_bloom_filter(values: Vec<i64>, ndv: u64) -> bytes::Bytes {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(arrow::array::Int64Array::from(values))],
        )
        .unwrap();
        let properties = WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(ndv)
            .set_bloom_filter_fpp(0.01)
            .build();
        let mut out = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut out, schema, Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        bytes::Bytes::from(out)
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

    #[tokio::test]
    async fn probed_blocks_of_a_large_filter_answer_as_the_whole_filter() {
        let data = file_with_bloom_filter((0..200_000).map(|i| i * 7).collect(), 200_000);
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&data)
            .unwrap();
        let chunk = metadata.row_group(0).column(0);
        assert!(chunk.bloom_filter_length().unwrap() > PROBE_ABOVE_BYTES);
        let whole = Sbbf::read_from_column_chunk(chunk, &data).unwrap().unwrap();
        let columns = [("a".to_string(), 0, Type::INT64, -1)];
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
    async fn small_filters_and_many_values_read_whole_filters() {
        let data = file_with_bloom_filter((0..1000).collect(), 1000);
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&data)
            .unwrap();
        let columns = [("a".to_string(), 0, Type::INT64, -1)];
        let probed = probe_bloom_filters(
            &mut std::io::Cursor::new(data.to_vec()),
            &metadata,
            &[equal_to([5])],
            &columns,
            &[0],
        )
        .await;
        assert!(probed.is_empty());

        let data = file_with_bloom_filter((0..200_000).collect(), 200_000);
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&data)
            .unwrap();
        let probed = probe_bloom_filters(
            &mut std::io::Cursor::new(data.to_vec()),
            &metadata,
            &[equal_to(0..(MAX_PROBED_VALUES as i64 + 1))],
            &columns,
            &[0],
        )
        .await;
        assert!(probed.is_empty());
    }

    #[tokio::test]
    async fn a_planner_rules_out_files_whose_filters_hold_no_wanted_value() {
        let data = file_with_bloom_filter((0..200_000).map(|i| i * 7).collect(), 200_000);
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&data)
            .unwrap();
        let chunk = metadata.row_group(0).column(0);
        let whole = Sbbf::read_from_column_chunk(chunk, &data).unwrap().unwrap();
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        let rules_out = |value: i64| {
            let expr = logical2physical(&col("a").eq(lit(value)), &schema);
            let predicate = build_test_pruning_predicate(expr, schema.clone());
            let data = data.to_vec();
            let metadata = &metadata;
            async move {
                bloom_filters_rule_out_file(
                    &mut std::io::Cursor::new(data),
                    metadata,
                    &predicate,
                    &Schema::new(vec![Field::new("a", DataType::Int64, false)]),
                )
                .await
            }
        };
        assert!(!rules_out(7 * 1234).await);
        let absent = (1..1000).find(|v| v % 7 != 0 && !whole.check(v)).unwrap();
        assert!(rules_out(absent).await);
        // Without a filter large enough to probe, nothing is ruled out.
        let small = file_with_bloom_filter((0..1000).collect(), 1000);
        let small_metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&small)
            .unwrap();
        let expr = logical2physical(&col("a").eq(lit(5000i64)), &schema);
        let predicate = build_test_pruning_predicate(expr, schema.clone());
        assert!(
            !bloom_filters_rule_out_file(
                &mut std::io::Cursor::new(small.to_vec()),
                &small_metadata,
                &predicate,
                &schema,
            )
            .await
        );
    }

    #[tokio::test]
    async fn a_planner_does_not_rule_out_files_of_another_type_or_field() {
        use arrow::array::Int32Array;
        use std::collections::HashMap;
        // A column written as int and later widened to long by the table, and one whose field id
        // is not the table's.
        let write = |field: Field, values: ArrayRef| {
            let schema = Arc::new(Schema::new(vec![field]));
            let batch = arrow::record_batch::RecordBatch::try_new(
                Arc::clone(&schema),
                vec![values],
            )
            .unwrap();
            let properties = WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .set_bloom_filter_max_ndv(200_000)
                .set_bloom_filter_fpp(0.01)
                .build();
            let mut out = vec![];
            let mut writer =
                ArrowWriter::try_new(&mut out, schema, Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            bytes::Bytes::from(out)
        };
        let with_id = |id: &str| {
            Field::new("a", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )]))
        };
        let rules_out = |data: bytes::Bytes, table: Schema, value: i64| async move {
            let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
                .parse_and_finish(&data)
                .unwrap();
            let expr = logical2physical(&col("a").eq(lit(value)), &table);
            let predicate = build_test_pruning_predicate(expr, table.clone());
            bloom_filters_rule_out_file(
                &mut std::io::Cursor::new(data.to_vec()),
                &metadata,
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
        // Present, and absent: neither is ruled out, since the values hash as longs.
        assert!(!rules_out(ints.clone(), long_table.clone(), 1234).await);
        assert!(!rules_out(ints, long_table, 900_000).await);
        assert_eq!(
            BloomFilterStatistics::encoded(
                &ScalarValue::Int64(Some(5)),
                &Type::INT32,
                -1
            ),
            None
        );

        let longs = write(
            with_id("1"),
            Arc::new(arrow::array::Int64Array::from_iter_values(0..200_000)),
        );
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&longs)
            .unwrap();
        let whole = Sbbf::read_from_column_chunk(metadata.row_group(0).column(0), &longs)
            .unwrap()
            .unwrap();
        let absent = (300_000..).find(|v: &i64| !whole.check(v)).unwrap();
        assert!(rules_out(longs.clone(), Schema::new(vec![with_id("1")]), absent).await);
        assert!(!rules_out(longs, Schema::new(vec![with_id("2")]), absent).await);
    }

    #[tokio::test]
    async fn a_planner_finds_columns_by_field_id_or_name_whatever_the_order() {
        use std::collections::HashMap;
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
            let batch = arrow::record_batch::RecordBatch::try_new(
                Arc::clone(&file_schema),
                vec![
                    Arc::new(arrow::array::Int64Array::from_iter_values(0..200_000)),
                    Arc::new(arrow::array::Int64Array::from_iter_values(0..200_000)),
                ],
            )
            .unwrap();
            let properties = WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .set_bloom_filter_max_ndv(200_000)
                .set_bloom_filter_fpp(0.01)
                .build();
            let mut out = vec![];
            let mut writer =
                ArrowWriter::try_new(&mut out, file_schema, Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            let data = bytes::Bytes::from(out);
            let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
                .parse_and_finish(&data)
                .unwrap();
            let whole =
                Sbbf::read_from_column_chunk(metadata.row_group(0).column(1), &data)
                    .unwrap()
                    .unwrap();
            let absent = (300_000..).find(|v: &i64| !whole.check(v)).unwrap();
            // The table lists the columns in another order.
            let table = Schema::new(vec![field("b", id("2")), field("a", id("1"))]);
            let expr = logical2physical(&col("b").eq(lit(absent)), &table);
            let predicate = build_test_pruning_predicate(expr, table.clone());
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
    fn bloom_filter_headers_give_their_bitset_size() {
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

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_simple_expr() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_all_pruned()
            // generate pruning predicate `(String = "Hello_Not_exists")`
            .run(col(r#""String""#).eq(lit("Hello_Not_Exists")))
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_multiple_expr() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_all_pruned()
            // generate pruning predicate `(String = "Hello_Not_exists" OR String = "Hello_Not_exists2")`
            .run(
                lit("1").eq(lit("1")).and(
                    col(r#""String""#)
                        .eq(lit("Hello_Not_Exists"))
                        .or(col(r#""String""#).eq(lit("Hello_Not_Exists2"))),
                ),
            )
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_multiple_expr_view() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_all_pruned()
            // generate pruning predicate `(String = "Hello_Not_exists" OR String = "Hello_Not_exists2")`
            .run(
                lit("1").eq(lit("1")).and(
                    col(r#""String""#)
                        .eq(Expr::Literal(
                            ScalarValue::Utf8View(Some(String::from("Hello_Not_Exists"))),
                            None,
                        ))
                        .or(col(r#""String""#).eq(Expr::Literal(
                            ScalarValue::Utf8View(Some(String::from(
                                "Hello_Not_Exists2",
                            ))),
                            None,
                        ))),
                ),
            )
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_sql_in() {
        // load parquet file
        let testdata = datafusion_common::test_util::parquet_test_data();
        let file_name = "data_index_bloom_encoding_stats.parquet";
        let path = format!("{testdata}/{file_name}");
        let data = bytes::Bytes::from(std::fs::read(path).unwrap());

        // generate pruning predicate
        let schema = Schema::new(vec![Field::new("String", DataType::Utf8, false)]);

        let expr = col(r#""String""#).in_list(
            (1..25)
                .map(|i| lit(format!("Hello_Not_Exists{i}")))
                .collect::<Vec<_>>(),
            false,
        );
        let expr = logical2physical(&expr, &schema);
        let pruning_predicate = build_test_pruning_predicate(expr, schema);

        let pruned_row_groups = test_row_group_bloom_filter_pruning_predicate(
            file_name,
            data,
            &pruning_predicate,
        )
        .await
        .unwrap();
        assert!(
            pruned_row_groups
                .access_plan()
                .row_group_indexes()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_with_exists_value() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_none_pruned()
            // generate pruning predicate `(String = "Hello")`
            .run(col(r#""String""#).eq(lit("Hello")))
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_with_exists_2_values() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_none_pruned()
            // generate pruning predicate `(String = "Hello") OR (String = "the quick")`
            .run(
                col(r#""String""#)
                    .eq(lit("Hello"))
                    .or(col(r#""String""#).eq(lit("the quick"))),
            )
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_with_exists_3_values() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_none_pruned()
            // generate pruning predicate `(String = "Hello") OR (String = "the quick") OR (String = "are you")`
            .run(
                col(r#""String""#)
                    .eq(lit("Hello"))
                    .or(col(r#""String""#).eq(lit("the quick")))
                    .or(col(r#""String""#).eq(lit("are you"))),
            )
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_with_exists_3_values_view() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_none_pruned()
            // generate pruning predicate `(String = "Hello") OR (String = "the quick") OR (String = "are you")`
            .run(
                col(r#""String""#)
                    .eq(Expr::Literal(
                        ScalarValue::Utf8View(Some(String::from("Hello"))),
                        None,
                    ))
                    .or(col(r#""String""#).eq(Expr::Literal(
                        ScalarValue::Utf8View(Some(String::from("the quick"))),
                        None,
                    )))
                    .or(col(r#""String""#).eq(Expr::Literal(
                        ScalarValue::Utf8View(Some(String::from("are you"))),
                        None,
                    ))),
            )
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_with_or_not_eq() {
        BloomFilterTest::new_data_index_bloom_encoding_stats()
            .with_expect_none_pruned()
            // generate pruning predicate `(String = "foo") OR (String != "bar")`
            .run(
                col(r#""String""#)
                    .not_eq(lit("foo"))
                    .or(col(r#""String""#).not_eq(lit("bar"))),
            )
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_without_bloom_filter() {
        // generate pruning predicate on a column without a bloom filter
        BloomFilterTest::new_all_types()
            .with_expect_none_pruned()
            .run(col(r#""string_col""#).eq(lit("0")))
            .await
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_decimal128() {
        for precision in [19, 20, 21, 28, 38] {
            let scale = 2;
            let data = parquet_decimal128_with_bloom_filter(
                precision,
                scale,
                vec![100, 200, 300, 400, 500, 600],
            );
            let schema = Schema::new(vec![Field::new(
                "decimal_col",
                DataType::Decimal128(precision, scale),
                true,
            )]);
            let expr = col("decimal_col").eq(Expr::Literal(
                ScalarValue::Decimal128(Some(500), precision, scale),
                None,
            ));
            let expr = logical2physical(&expr, &schema);
            let pruning_predicate = build_test_pruning_predicate(expr, schema);

            let pruned_row_groups = test_row_group_bloom_filter_pruning_predicate(
                &format!("decimal128-{precision}.parquet"),
                data,
                &pruning_predicate,
            )
            .await
            .unwrap();

            assert_eq!(
                pruned_row_groups.access_plan().row_group_indexes(),
                vec![2],
                "precision {precision}"
            );
        }
    }

    #[tokio::test]
    async fn test_row_group_bloom_filter_pruning_predicate_negative_decimal128() {
        for precision in [19, 20, 21, 28, 38] {
            let scale = 2;
            let data = parquet_decimal128_with_bloom_filter(
                precision,
                scale,
                vec![-100, -200, -300, -400, -500, -600],
            );
            let schema = Schema::new(vec![Field::new(
                "decimal_col",
                DataType::Decimal128(precision, scale),
                true,
            )]);
            let expr = col("decimal_col").eq(Expr::Literal(
                ScalarValue::Decimal128(Some(-500), precision, scale),
                None,
            ));
            let expr = logical2physical(&expr, &schema);
            let pruning_predicate = build_test_pruning_predicate(expr, schema);

            let pruned_row_groups = test_row_group_bloom_filter_pruning_predicate(
                &format!("negative-decimal128-{precision}.parquet"),
                data,
                &pruning_predicate,
            )
            .await
            .unwrap();

            assert_eq!(
                pruned_row_groups.access_plan().row_group_indexes(),
                vec![2],
                "precision {precision}"
            );
        }
    }

    struct BloomFilterTest {
        file_name: String,
        schema: Schema,
        // which row groups are expected to be left after pruning
        post_pruning_row_groups: ExpectedPruning,
    }

    impl BloomFilterTest {
        /// Return a test for data_index_bloom_encoding_stats.parquet
        /// Note the values in the `String` column are:
        /// ```sql
        /// > select * from './parquet-testing/data/data_index_bloom_encoding_stats.parquet';
        /// +-----------+
        /// | String    |
        /// +-----------+
        /// | Hello     |
        /// | This is   |
        /// | a         |
        /// | test      |
        /// | How       |
        /// | are you   |
        /// | doing     |
        /// | today     |
        /// | the quick |
        /// | brown fox |
        /// | jumps     |
        /// | over      |
        /// | the lazy  |
        /// | dog       |
        /// +-----------+
        /// ```
        fn new_data_index_bloom_encoding_stats() -> Self {
            Self {
                file_name: String::from("data_index_bloom_encoding_stats.parquet"),
                schema: Schema::new(vec![Field::new("String", DataType::Utf8, false)]),
                post_pruning_row_groups: ExpectedPruning::None,
            }
        }

        // Return a test for alltypes_plain.parquet
        fn new_all_types() -> Self {
            Self {
                file_name: String::from("alltypes_plain.parquet"),
                schema: Schema::new(vec![Field::new(
                    "string_col",
                    DataType::Utf8,
                    false,
                )]),
                post_pruning_row_groups: ExpectedPruning::None,
            }
        }

        /// Expect all row groups to be pruned
        pub fn with_expect_all_pruned(mut self) -> Self {
            self.post_pruning_row_groups = ExpectedPruning::All;
            self
        }

        /// Expect all row groups not to be pruned
        pub fn with_expect_none_pruned(mut self) -> Self {
            self.post_pruning_row_groups = ExpectedPruning::None;
            self
        }

        /// Prune this file using the specified expression and check that the expected row groups are left
        async fn run(self, expr: Expr) {
            let Self {
                file_name,
                schema,
                post_pruning_row_groups,
            } = self;

            let testdata = datafusion_common::test_util::parquet_test_data();
            let path = format!("{testdata}/{file_name}");
            let data = bytes::Bytes::from(std::fs::read(path).unwrap());

            let expr = logical2physical(&expr, &schema);
            let pruning_predicate = build_test_pruning_predicate(expr, schema);

            let pruned_row_groups = test_row_group_bloom_filter_pruning_predicate(
                &file_name,
                data,
                &pruning_predicate,
            )
            .await
            .unwrap();

            post_pruning_row_groups.assert(&pruned_row_groups);
        }
    }

    fn parquet_decimal128_with_bloom_filter(
        precision: u8,
        scale: i8,
        values: Vec<i128>,
    ) -> bytes::Bytes {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "decimal_col",
            DataType::Decimal128(precision, scale),
            true,
        )]));
        let array = Arc::new(
            Decimal128Array::from(values)
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        ) as ArrayRef;
        let batch =
            arrow::array::RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .set_bloom_filter_enabled(true)
            .set_statistics_enabled(EnabledStatistics::None)
            .build();
        let mut out = BytesMut::new().writer();
        {
            let mut writer = ArrowWriter::try_new(&mut out, schema, Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        out.into_inner().freeze()
    }

    /// Evaluates the pruning predicate on the specified row groups and returns the row groups that are left
    async fn test_row_group_bloom_filter_pruning_predicate(
        file_name: &str,
        data: bytes::Bytes,
        pruning_predicate: &PruningPredicate,
    ) -> Result<RowGroupAccessPlanFilter> {
        use datafusion_datasource::PartitionedFile;
        use object_store::ObjectMeta;

        let object_meta = ObjectMeta {
            location: object_store::path::Path::parse(file_name).expect("creating path"),
            last_modified: chrono::DateTime::from(std::time::SystemTime::now()),
            size: data.len() as u64,
            e_tag: None,
            version: None,
        };
        let in_memory = object_store::memory::InMemory::new();
        in_memory
            .put(&object_meta.location, data.into())
            .await
            .expect("put parquet file into in memory object store");

        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics =
            ParquetFileMetrics::new(0, object_meta.location.as_ref(), &metrics);
        let store: Arc<dyn ObjectStore> = Arc::new(in_memory);
        let partitioned_file = PartitionedFile::new_from_meta(object_meta);

        let reader =
            ParquetFileReader::new(file_metrics.clone(), store, partitioned_file);
        let mut builder = ParquetRecordBatchStreamBuilder::new(reader).await.unwrap();

        let access_plan = ParquetAccessPlan::new_all(builder.metadata().num_row_groups());
        let mut pruned_row_groups = RowGroupAccessPlanFilter::new(access_plan);
        let literal_columns = pruning_predicate.literal_columns();
        let parquet_columns: Vec<_> = literal_columns
            .into_iter()
            .filter_map(|column_name| {
                let (column_idx, _) = parquet::arrow::parquet_column(
                    builder.parquet_schema(),
                    pruning_predicate.schema(),
                    &column_name,
                )?;
                Some((
                    column_name.to_string(),
                    column_idx,
                    builder.parquet_schema().column(column_idx).physical_type(),
                    builder.parquet_schema().column(column_idx).type_length(),
                ))
            })
            .collect::<Vec<_>>();
        let mut row_group_bloom_filters =
            Vec::with_capacity(builder.metadata().num_row_groups());
        row_group_bloom_filters.resize_with(
            builder.metadata().num_row_groups(),
            BloomFilterStatistics::new,
        );
        for idx in pruned_row_groups.row_group_indexes() {
            let mut bloom_filters =
                BloomFilterStatistics::with_capacity(parquet_columns.len());
            for (column_name, column_idx, physical_type, type_length) in &parquet_columns
            {
                let bf = match builder
                    .get_row_group_column_bloom_filter(idx, *column_idx)
                    .await
                {
                    Ok(Some(bf)) => bf,
                    Ok(None) => continue,
                    Err(e) => {
                        log::debug!("Ignoring error reading bloom filter: {e}");
                        file_metrics.predicate_evaluation_errors.add(1);
                        continue;
                    }
                };
                bloom_filters.insert(
                    column_name.clone(),
                    bf,
                    *physical_type,
                    *type_length,
                );
            }
            row_group_bloom_filters[idx] = bloom_filters;
        }
        pruned_row_groups.prune_by_bloom_filters(
            pruning_predicate,
            &file_metrics,
            &row_group_bloom_filters,
        );

        Ok(pruned_row_groups)
    }
}
