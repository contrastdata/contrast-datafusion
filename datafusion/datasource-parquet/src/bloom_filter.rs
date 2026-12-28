// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Loaded Parquet Split Block Bloom Filter (SBBF) data, with a
//! [`PruningStatistics`] adapter so the predicate-pruning machinery in
//! [`datafusion_pruning`] can consume it.

use std::collections::{HashMap, HashSet};

use arrow::array::{ArrayRef, BooleanArray};
use datafusion_common::pruning::PruningStatistics;
use datafusion_common::{Column, ScalarValue};
use datafusion_physical_expr::utils::{Guarantee, LiteralGuarantee};
use parquet::basic::Type;
use parquet::bloom_filter::Sbbf;
use parquet::schema::types::{ColumnDescPtr, ColumnDescriptor};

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
    /// The column whose values the filter hashes, as the column stores them.
    column: ColumnDescPtr,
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

/// The blocks of a Split Block Bloom Filter that some values map to: a lookup needs
/// one block per value of a filter that can be tens of MiB.
#[derive(Debug, Clone)]
pub(crate) struct ProbedBloomFilter {
    num_blocks: usize,
    /// Each read block as a filter of one block, by its index in the whole filter.
    blocks: HashMap<usize, Sbbf>,
}

/// Size in bytes of a Bloom filter block.
pub(crate) const BLOOM_FILTER_BLOCK_BYTES: usize = 32;

impl ProbedBloomFilter {
    /// Index of the block that `encoded`, a value's plain encoding, maps to in a filter
    /// of `num_blocks` blocks, as the Parquet specification defines.
    pub(crate) fn block_index(num_blocks: usize, encoded: &[u8]) -> usize {
        let hash = twox_hash::XxHash64::oneshot(0, encoded);
        (((hash >> 32).saturating_mul(num_blocks as u64)) >> 32) as usize
    }

    /// A filter of `num_blocks` blocks of which `blocks` were read, by index.
    pub(crate) fn new(
        num_blocks: usize,
        blocks: impl IntoIterator<Item = (usize, Sbbf)>,
    ) -> Self {
        Self {
            num_blocks,
            blocks: blocks.into_iter().collect(),
        }
    }

    /// Return true if the filter may contain `encoded`, as it does if its block was
    /// not read.
    pub(crate) fn check(&self, encoded: &[u8]) -> bool {
        // In a filter of one block every value maps to that block, and the bits a
        // value sets in its block do not depend on the number of blocks.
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

    /// Returns true if no per-column Bloom filters have been loaded.
    pub fn is_empty(&self) -> bool {
        self.column_sbbf.is_empty()
    }

    /// Add a Bloom filter for the specified column, along with the column's
    /// Parquet descriptor, which says how the column stores the values it hashes.
    pub fn insert(
        &mut self,
        column: impl Into<String>,
        sbbf: Sbbf,
        descriptor: ColumnDescPtr,
    ) {
        self.column_sbbf.insert(
            column.into(),
            ColumnBloomFilter {
                filter: ColumnFilter::Whole(sbbf),
                column: descriptor,
            },
        );
    }

    /// Add the probed blocks of a column's Bloom filter.
    pub(crate) fn insert_probed(
        &mut self,
        column: impl Into<String>,
        probed: ProbedBloomFilter,
        descriptor: ColumnDescPtr,
    ) {
        self.column_sbbf.insert(
            column.into(),
            ColumnBloomFilter {
                filter: ColumnFilter::Probed(probed),
                column: descriptor,
            },
        );
    }

    /// The Parquet plain encoding of `value` as `column` stores it, which the column's
    /// Bloom filter hashes; `None` for values a filter cannot be asked about.
    ///
    /// A column may store a value narrower than its table reads it: an int column that a
    /// table reads as long after Iceberg widened its type, or a decimal in the fewest digits
    /// its values take, as Snowflake stores a `NUMBER` of `decimal(38, 0)`. A value that the
    /// column's type holds exactly is encoded as that type. One that it does not hold, or of
    /// a type the column does not store (another decimal scale, a long in a float column),
    /// is not asked about: hashed as it is, it would be wrongly ruled out.
    pub(crate) fn plain_encode(
        value: &ScalarValue,
        column: &ColumnDescriptor,
    ) -> Option<Vec<u8>> {
        let physical_type = column.physical_type();
        let stored_as = |physical: Type| (physical_type == physical).then_some(());
        // An integer as an int or long column stores it, if the column holds it.
        let integer = |value: i128| -> Option<Vec<u8>> {
            match physical_type {
                Type::INT32 => Some(i32::try_from(value).ok()?.to_le_bytes().to_vec()),
                Type::INT64 => Some(i64::try_from(value).ok()?.to_le_bytes().to_vec()),
                _ => None,
            }
        };
        // DECIMAL annotates int32 for precision 1-9, int64 for 1-18, and fixed-length
        // byte arrays (big-endian) of the column's length, each of the unscaled value:
        // https://github.com/apache/parquet-format/blob/eb4b31c1d64a01088d02a2f9aefc6c17c54cc6fc/Encodings.md?plain=1#L35-L42
        let decimal = |value: i128, scale: i8| -> Option<Vec<u8>> {
            if i32::from(scale) != column.type_scale() {
                return None;
            }
            match physical_type {
                Type::FIXED_LEN_BYTE_ARRAY => {
                    let length = usize::try_from(column.type_length())
                        .ok()
                        .filter(|length| (1..=16).contains(length))?;
                    let bytes = value.to_be_bytes();
                    Some(bytes[(bytes.len() - length)..].to_vec())
                }
                _ => integer(value),
            }
        };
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
            // A filter hashes a float by its bits, while SQL equality holds between the two
            // zeros and, in Spark, between NaNs of any payload: those values are not asked
            // about, and every other float equals only the value of its bits. A double that
            // a float holds exactly is that float in a float column.
            ScalarValue::Float64(Some(v)) => {
                if *v == 0.0 || v.is_nan() {
                    return None;
                }
                match physical_type {
                    Type::DOUBLE => v.to_le_bytes().to_vec(),
                    Type::FLOAT => {
                        let float = *v as f32;
                        (f64::from(float) == *v).then_some(())?;
                        float.to_le_bytes().to_vec()
                    }
                    _ => return None,
                }
            }
            ScalarValue::Float32(Some(v)) => {
                stored_as(Type::FLOAT)?;
                if *v == 0.0 || v.is_nan() {
                    return None;
                }
                v.to_le_bytes().to_vec()
            }
            ScalarValue::Int64(Some(v)) => integer(i128::from(*v))?,
            ScalarValue::Int32(Some(v)) => integer(i128::from(*v))?,
            // Unsigned columns store the bits of their values in ints and longs.
            ScalarValue::UInt64(Some(v)) => match physical_type {
                Type::INT64 => v.to_le_bytes().to_vec(),
                Type::INT32 => u32::try_from(*v).ok()?.to_le_bytes().to_vec(),
                _ => return None,
            },
            ScalarValue::UInt32(Some(v)) => match physical_type {
                Type::INT32 => v.to_le_bytes().to_vec(),
                Type::INT64 => u64::from(*v).to_le_bytes().to_vec(),
                _ => return None,
            },
            ScalarValue::Decimal128(Some(v), _, scale) => decimal(*v, *scale)?,
            ScalarValue::Decimal64(Some(v), _, scale) => decimal(i128::from(*v), *scale)?,
            ScalarValue::Decimal32(Some(v), _, scale) => decimal(i128::from(*v), *scale)?,
            ScalarValue::Dictionary(_, inner) => {
                return Self::plain_encode(inner, column);
            }
            _ => return None,
        })
    }

    /// A Bloom filter can disprove an IN guarantee if every alternative is
    /// absent. A possible match proves neither presence nor a NOT IN violation.
    /// Missing filters and values we cannot encode leave the group in play.
    pub(crate) fn rules_out(&self, guarantees: &[LiteralGuarantee]) -> bool {
        guarantees.iter().any(|g| {
            g.guarantee == Guarantee::In
                && self.all_absent(&g.column, &g.literals) == Some(true)
        })
    }

    fn all_absent<'a>(
        &self,
        column: &Column,
        values: impl IntoIterator<Item = &'a ScalarValue>,
    ) -> Option<bool> {
        let bloom = self.column_sbbf.get(column.name.as_str())?;
        Some(
            values
                .into_iter()
                .all(|value| !Self::check_scalar(&bloom.filter, value, &bloom.column)),
        )
    }

    /// Helper function for checking if [`Sbbf`] filter contains [`ScalarValue`].
    ///
    /// In case the type of scalar is not supported, returns `true`, assuming that the
    /// value may be present.
    fn check_scalar(
        filter: &ColumnFilter,
        value: &ScalarValue,
        column: &ColumnDescriptor,
    ) -> bool {
        Self::plain_encode(value, column).is_none_or(|encoded| filter.check(&encoded))
    }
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
        // The trait represents known absence as false and uncertainty as null.
        let contains = self.all_absent(column, values)?.then_some(false);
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
    async fn test_row_group_bloom_filter_keeps_possible_matches() {
        let field = col(r#""String""#);
        let absent = lit("Hello_Not_Exists");
        for expr in [
            field.clone().not_eq(absent.clone()),
            field
                .clone()
                .in_list(vec![absent.clone(), lit("Hello")], false),
            field.clone().eq(absent).or(field.gt(lit("A"))),
        ] {
            BloomFilterTest::new_data_index_bloom_encoding_stats()
                .with_expect_none_pruned()
                .run(expr)
                .await;
        }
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

    #[test]
    fn test_plain_encode_floats_leaves_zeros_and_nans_unchecked() {
        let double = |value: f64| {
            BloomFilterStatistics::plain_encode(
                &ScalarValue::Float64(Some(value)),
                &column_of(DataType::Float64),
            )
        };
        let float = |value: f32| {
            BloomFilterStatistics::plain_encode(
                &ScalarValue::Float32(Some(value)),
                &column_of(DataType::Float32),
            )
        };
        // -0.0 = 0.0 in SQL, but a filter that holds the bits of one does not hold the other.
        assert_eq!(double(0.0), None);
        assert_eq!(double(-0.0), None);
        assert_eq!(double(f64::NAN), None);
        assert_eq!(double(-f64::NAN), None);
        assert_eq!(double(1.5), Some(1.5f64.to_le_bytes().to_vec()));
        assert_eq!(float(0.0), None);
        assert_eq!(float(-0.0), None);
        assert_eq!(float(f32::NAN), None);
        assert_eq!(float(-2.25), Some((-2.25f32).to_le_bytes().to_vec()));
    }

    /// The descriptor of a column of `data_type` as an Arrow writer stores it.
    fn column_of(data_type: DataType) -> ColumnDescPtr {
        let schema = Schema::new(vec![Field::new("c", data_type, true)]);
        parquet::arrow::ArrowSchemaConverter::new()
            .convert(&schema)
            .unwrap()
            .column(0)
    }

    #[test]
    fn test_plain_encode_values_as_their_column_stores_them() {
        let encode = |value: ScalarValue, data_type: DataType| {
            BloomFilterStatistics::plain_encode(&value, &column_of(data_type))
        };
        let decimal64 = |value: i64| ScalarValue::Decimal64(Some(value), 15, 2);
        assert_eq!(
            encode(decimal64(-500), DataType::Decimal128(15, 2)),
            Some((-500i64).to_le_bytes().to_vec())
        );
        assert_eq!(
            encode(decimal64(-500), DataType::Decimal128(9, 2)),
            Some((-500i32).to_le_bytes().to_vec())
        );
        assert_eq!(
            encode(
                decimal64(i64::from(i32::MAX) + 1),
                DataType::Decimal128(9, 2)
            ),
            None
        );
        // Snowflake stores a `NUMBER` of `decimal(38, 0)` in the fewest digits its values
        // take: a key of the table's type is hashed as the int the column holds.
        let number =
            |value: i128, scale: i8| ScalarValue::Decimal128(Some(value), 38, scale);
        assert_eq!(
            encode(number(18_869_634, 0), DataType::Decimal128(8, 0)),
            Some(18_869_634i32.to_le_bytes().to_vec())
        );
        // Another scale is another value.
        assert_eq!(encode(number(5, 2), DataType::Decimal128(8, 0)), None);
        // Fixed-length columns hold the value's low bytes, big-endian.
        assert_eq!(
            encode(number(-500, 2), DataType::Decimal128(20, 2)),
            Some((-500i128).to_be_bytes()[7..].to_vec())
        );
        // A long in an int column that Iceberg widened, and a double in a float column.
        assert_eq!(
            encode(ScalarValue::Int64(Some(5)), DataType::Int32),
            Some(5i32.to_le_bytes().to_vec())
        );
        assert_eq!(
            encode(ScalarValue::Int64(Some(i64::MAX)), DataType::Int32),
            None
        );
        assert_eq!(
            encode(ScalarValue::Int32(Some(-7)), DataType::Int64),
            Some((-7i64).to_le_bytes().to_vec())
        );
        assert_eq!(
            encode(ScalarValue::Float64(Some(1.5)), DataType::Float32),
            Some(1.5f32.to_le_bytes().to_vec())
        );
        assert_eq!(
            encode(ScalarValue::Float64(Some(0.1)), DataType::Float32),
            None
        );
        assert_eq!(encode(ScalarValue::Int64(Some(5)), DataType::Float64), None);
        assert_eq!(encode(number(5, 0), DataType::Int64), None);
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
                    builder.parquet_schema().column(column_idx),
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
            for (column_name, column_idx, descriptor) in &parquet_columns {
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
                bloom_filters.insert(column_name.clone(), bf, Arc::clone(descriptor));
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
