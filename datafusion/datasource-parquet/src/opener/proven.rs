// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Conjuncts of a scan's filter that the statistics of the rows an opening of a file reads prove
//! every row satisfies, which then need not be evaluated on its rows. An opening that reads some
//! of a file's row groups, or some of the pages of a row group, may have bounds narrower than
//! those of the whole file, which prove conjuncts the file's do not.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, UInt64Array};
use arrow::datatypes::SchemaRef;
use datafusion_common::pruning::PrunableStatistics;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
use datafusion_physical_expr::expressions::{DynamicFilterTracking, Literal};
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use parquet::arrow::arrow_reader::RowSelection;
use parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use parquet::file::metadata::ParquetMetaData;

use crate::adaptive_row_filter::ConjunctProofs;
use crate::metadata::{has_untrusted_byte_array_stats, has_untrusted_min_max_order};
use crate::{ParquetAccessPlan, RowGroupAccess};

/// The `conjuncts`, some of those of `predicate` over the file's `schema`, but those that the
/// bounds of the rows `access_plan` reads of the file with `metadata` prove every row satisfies,
/// by the `proofs` of `predicate`. A plan that reads every row group whole is bounded as the
/// file is, whose proofs the conjuncts are already rid of.
pub(super) fn unproven_in_rows(
    conjuncts: &[Arc<dyn PhysicalExpr>],
    predicate: &Arc<dyn PhysicalExpr>,
    proofs: &ConjunctProofs,
    access_plan: &ParquetAccessPlan,
    metadata: &ParquetMetaData,
    schema: &SchemaRef,
) -> Vec<Arc<dyn PhysicalExpr>> {
    let whole = access_plan
        .inner()
        .iter()
        .all(|access| matches!(access, RowGroupAccess::Scan));
    if conjuncts.is_empty() || whole {
        return conjuncts.to_vec();
    }
    unproven_under(conjuncts, predicate, proofs, schema, |columns| {
        read_bounds(access_plan, metadata, schema, columns)
    })
}

/// The `conjuncts`, some of those of `predicate` over `schema`, but those that the statistics
/// `bounds` gives of the columns they read prove every row satisfies, by the `proofs` of
/// `predicate`.
fn unproven_under(
    conjuncts: &[Arc<dyn PhysicalExpr>],
    predicate: &Arc<dyn PhysicalExpr>,
    proofs: &ConjunctProofs,
    schema: &SchemaRef,
    bounds: impl FnOnce(&[usize]) -> Statistics,
) -> Vec<Arc<dyn PhysicalExpr>> {
    let all = split_conjunction(predicate);
    let proofs = proofs.get(&all, schema);
    let candidates: Vec<_> = conjuncts
        .iter()
        .map(|conjunct| {
            all.iter()
                .position(|candidate| *candidate == conjunct)
                .and_then(|index| proofs[index].as_ref())
                .filter(|_| provable(conjunct))
        })
        .collect();
    let mut columns: Vec<usize> = conjuncts
        .iter()
        .zip(&candidates)
        .filter(|(_, proof)| proof.is_some())
        .flat_map(|(conjunct, _)| collect_columns(conjunct))
        .map(|column| column.index())
        .collect();
    if columns.is_empty() {
        return conjuncts.to_vec();
    }
    columns.sort_unstable();
    columns.dedup();
    let statistics = Arc::new(bounds(&columns));
    let rows = PrunableStatistics::new(vec![statistics], Arc::clone(schema));
    conjuncts
        .iter()
        .zip(candidates)
        .filter(|(_, proof)| {
            !proof
                .is_some_and(|proof| matches!(proof.prune(&rows).as_deref(), Ok([false])))
        })
        .map(|(conjunct, _)| Arc::clone(conjunct))
        .collect()
}

/// Whether the bounds of a column can prove `conjunct`, of which there is a proof (none reads a
/// floating-point column, see [`proving_predicate`]): not if it is dynamic, or compares with a
/// null literal, which it is never true for.
///
/// [`proving_predicate`]: crate::row_group_filter::proving_predicate
fn provable(conjunct: &Arc<dyn PhysicalExpr>) -> bool {
    !DynamicFilterTracking::classify(conjunct).contains_dynamic_filter()
        && !has_null_literal(conjunct)
}

/// The statistics, over `schema`, of the rows that `access_plan` reads of the file with
/// `metadata`: of its `columns`, the bounds and null counts of the row groups read whole and of
/// the pages that hold the rows read of the others, exact if there are no nulls; of the other
/// columns, none.
///
/// A row group without a page index is bounded by its own statistics. A column whose statistics
/// some row group or page read lacks has none.
fn read_bounds(
    access_plan: &ParquetAccessPlan,
    metadata: &ParquetMetaData,
    schema: &SchemaRef,
    columns: &[usize],
) -> Statistics {
    let mut statistics = Statistics::new_unknown(schema);
    let read: Vec<ReadRows> = access_plan
        .inner()
        .iter()
        .enumerate()
        .filter_map(|(row_group, access)| {
            let rows =
                usize::try_from(metadata.row_groups().get(row_group)?.num_rows()).ok()?;
            let selection = match access {
                RowGroupAccess::Skip => return None,
                RowGroupAccess::Scan => None,
                RowGroupAccess::Selection(selection) => {
                    Some(selection).filter(|selection| selection.row_count() != rows)
                }
            };
            Some(ReadRows {
                row_group,
                rows,
                selection,
            })
        })
        .collect();
    statistics.num_rows = Precision::Exact(
        read.iter()
            .map(|read| read.selection.map_or(read.rows, RowSelection::row_count))
            .sum(),
    );
    for &column in columns {
        if let Some(bounds) = column_bounds(metadata, schema, column, &read) {
            statistics.column_statistics[column] = bounds;
        }
    }
    statistics
}

/// The rows read of a row group.
struct ReadRows<'a> {
    row_group: usize,
    /// The number of rows of the row group.
    rows: usize,
    /// Those read, or `None` if all are.
    selection: Option<&'a RowSelection>,
}

/// The bounds and null count of `column` of `schema` over the rows `read` of row groups of the
/// file with `metadata`.
fn column_bounds(
    metadata: &ParquetMetaData,
    schema: &SchemaRef,
    column: usize,
    read: &[ReadRows],
) -> Option<ColumnStatistics> {
    let field = schema.fields().get(column)?;
    let converter = StatisticsConverter::try_new(
        field.name(),
        schema,
        metadata.file_metadata().schema_descr(),
    )
    .ok()?
    .with_missing_null_counts_as_zero(false);
    let leaf = converter.parquet_column_index()?;
    let file_metadata = metadata.file_metadata();
    // Bounds not in Arrow's order prove nothing.
    if has_untrusted_min_max_order(
        file_metadata.schema_descr(),
        file_metadata.column_orders().map(Vec::as_slice),
        leaf,
    ) {
        return None;
    }
    let mut bounds = Bounds::default();
    for ReadRows {
        row_group,
        rows,
        selection,
    } in read
    {
        let pages = selection
            .zip(metadata.page_index())
            .filter(|(_, page_index)| page_index.is_complete())
            .and_then(|(selection, page_index)| {
                let page_index = page_index.as_ref();
                let locations =
                    page_index.offset_index(*row_group, leaf)?.page_locations();
                let row_groups = [row_group];
                Some((
                    selection,
                    locations,
                    converter.data_page_mins(page_index, row_groups).ok()?,
                    converter.data_page_maxes(page_index, row_groups).ok()?,
                    converter
                        .data_page_null_counts(page_index, row_groups)
                        .ok()?,
                ))
            });
        match pages {
            Some((selection, locations, mins, maxes, nulls)) => {
                // The pages that hold rows read, in order, by the bytes they start at.
                let mut selected =
                    selection.scan_ranges(locations).into_iter().peekable();
                for (page, location) in locations.iter().enumerate() {
                    let offset = u64::try_from(location.offset).ok()?;
                    if selected.next_if(|bytes| bytes.start == offset).is_none() {
                        continue;
                    }
                    let first = usize::try_from(location.first_row_index).ok()?;
                    let end = match locations.get(page + 1) {
                        Some(next) => usize::try_from(next.first_row_index).ok()?,
                        None => *rows,
                    };
                    bounds.add(&mins, &maxes, &nulls, page, end - first)?;
                }
                // A page read whose bounds were not added would leave them too narrow.
                if selected.next().is_some() {
                    return None;
                }
            }
            None => {
                let row_group = [&metadata.row_groups()[*row_group]];
                if has_untrusted_byte_array_stats(
                    file_metadata.schema_descr(),
                    Some(leaf),
                    row_group,
                ) {
                    return None;
                }
                let mins = converter.row_group_mins(row_group).ok()?;
                let maxes = converter.row_group_maxes(row_group).ok()?;
                let nulls = converter.row_group_null_counts(row_group).ok()?;
                bounds.add(&mins, &maxes, &nulls, 0, *rows)?;
            }
        }
    }
    Some(bounds.into_statistics())
}

/// The least and greatest values and the number of nulls of the containers of a column added.
#[derive(Default)]
struct Bounds {
    range: Option<(ScalarValue, ScalarValue)>,
    nulls: u64,
}

impl Bounds {
    /// Adds the container at `index` of `mins`, `maxes` and `nulls`, which has `rows` rows; `None`
    /// if it lacks a statistic, or its bounds do not compare with the others'.
    fn add(
        &mut self,
        mins: &ArrayRef,
        maxes: &ArrayRef,
        nulls: &UInt64Array,
        index: usize,
        rows: usize,
    ) -> Option<()> {
        let container_nulls = nulls.is_valid(index).then(|| nulls.value(index))?;
        self.nulls += container_nulls;
        if usize::try_from(container_nulls).ok()? == rows {
            return Some(());
        }
        let min = ScalarValue::try_from_array(mins, index).ok()?;
        let max = ScalarValue::try_from_array(maxes, index).ok()?;
        if min.is_null() || max.is_null() {
            return None;
        }
        self.range = Some(match self.range.take() {
            None => (min, max),
            Some((least, greatest)) => (
                match min.partial_cmp(&least)? {
                    std::cmp::Ordering::Less => min,
                    _ => least,
                },
                match max.partial_cmp(&greatest)? {
                    std::cmp::Ordering::Greater => max,
                    _ => greatest,
                },
            ),
        });
        Some(())
    }

    /// The column statistics of the containers added: exact bounds and null count if none of
    /// their rows is null, else none.
    fn into_statistics(self) -> ColumnStatistics {
        if self.nulls > 0 {
            return ColumnStatistics::new_unknown();
        }
        let (min_value, max_value) = match self.range {
            Some((min, max)) => (Precision::Exact(min), Precision::Exact(max)),
            None => (Precision::Absent, Precision::Absent),
        };
        ColumnStatistics {
            null_count: Precision::Exact(0),
            min_value,
            max_value,
            ..ColumnStatistics::new_unknown()
        }
    }
}

/// Whether `expr` holds a null literal.
fn has_null_literal(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let mut null = false;
    let _ = expr.apply(|node| {
        null = node
            .downcast_ref::<Literal>()
            .is_some_and(|literal| literal.value().is_null());
        Ok(if null {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    null
}

#[cfg(test)]
// Rows read are given as ranges of them, often one.
#[expect(clippy::single_range_in_vec_init)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Float64Array, Int32Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use bytes::Bytes;
    use datafusion_common::stats::Precision;
    use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{
        BinaryExpr, CastExpr, Column, IsNotNullExpr, Literal, NotExpr, lit,
    };
    use datafusion_physical_expr::utils::{conjunction, split_conjunction};
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
    use parquet::file::metadata::{
        PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader,
    };
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use super::{unproven_in_rows, unproven_under};
    use crate::adaptive_row_filter::ConjunctProofs;
    use crate::{ParquetAccessPlan, RowGroupAccess};

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("d", DataType::Date32, true),
            Field::new("i", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
            Field::new("s", DataType::Utf8, true),
        ]))
    }

    /// Exact statistics: `d` in [100, 200] and `i` in [10, 20] without nulls, `f` in [1, 2]
    /// without nulls, `s` in `["b", "c"]` with one null.
    fn statistics() -> Statistics {
        let column = |min: ScalarValue, max: ScalarValue, nulls| ColumnStatistics {
            null_count: Precision::Exact(nulls),
            min_value: Precision::Exact(min),
            max_value: Precision::Exact(max),
            ..ColumnStatistics::new_unknown()
        };
        Statistics {
            num_rows: Precision::Exact(1000),
            total_byte_size: Precision::Absent,
            column_statistics: vec![
                column(
                    ScalarValue::Date32(Some(100)),
                    ScalarValue::Date32(Some(200)),
                    0,
                ),
                column(
                    ScalarValue::Int64(Some(10)),
                    ScalarValue::Int64(Some(20)),
                    0,
                ),
                column(
                    ScalarValue::Float64(Some(1.0)),
                    ScalarValue::Float64(Some(2.0)),
                    0,
                ),
                column(ScalarValue::from("b"), ScalarValue::from("c"), 1),
            ],
        }
    }

    fn col(name: &str) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new_with_schema(name, &schema()).unwrap())
    }

    fn cmp(
        left: Arc<dyn PhysicalExpr>,
        op: Operator,
        right: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, op, right))
    }

    fn date(value: i32) -> Arc<dyn PhysicalExpr> {
        lit(ScalarValue::Date32(Some(value)))
    }

    fn int(value: i64) -> Arc<dyn PhysicalExpr> {
        lit(ScalarValue::Int64(Some(value)))
    }

    /// The conjuncts of `predicate` that remain under `statistics`, joined with AND as displayed,
    /// or "true" if none does.
    fn remaining(predicate: Arc<dyn PhysicalExpr>, statistics: &Statistics) -> String {
        let conjuncts: Vec<_> =
            split_conjunction(&predicate).into_iter().cloned().collect();
        let kept = unproven_under(
            &conjuncts,
            &predicate,
            &ConjunctProofs::default(),
            &schema(),
            |_| statistics.clone(),
        );
        if kept.is_empty() {
            return "true".to_string();
        }
        conjunction(kept).to_string()
    }

    #[test]
    fn conjuncts_the_bounds_prove_are_dropped() {
        let statistics = statistics();
        // d in [100, 200]: d >= 50 and d < 300 hold everywhere, i < 15 does not.
        let predicate = conjunction(vec![
            cmp(col("d"), Operator::GtEq, date(50)),
            cmp(col("d"), Operator::Lt, date(300)),
            cmp(col("i"), Operator::Lt, int(15)),
        ]);
        assert_eq!(remaining(predicate, &statistics), "i@1 < 15");
        // Every operator, with the literal on either side.
        for (op, value, proven) in [
            (Operator::GtEq, 100, true),
            (Operator::GtEq, 101, false),
            (Operator::Gt, 99, true),
            (Operator::Gt, 100, false),
            (Operator::LtEq, 200, true),
            (Operator::LtEq, 199, false),
            (Operator::Lt, 201, true),
            (Operator::Lt, 200, false),
            (Operator::NotEq, 300, true),
            (Operator::NotEq, 150, false),
            (Operator::Eq, 150, false),
        ] {
            let predicate = cmp(col("d"), op, date(value));
            let expected = if proven {
                "true".to_string()
            } else {
                predicate.to_string()
            };
            assert_eq!(
                remaining(Arc::clone(&predicate), &statistics),
                expected,
                "{predicate}"
            );
            let flipped = cmp(date(value), op.swap().unwrap(), col("d"));
            let expected = if proven {
                "true".to_string()
            } else {
                flipped.to_string()
            };
            assert_eq!(
                remaining(Arc::clone(&flipped), &statistics),
                expected,
                "{flipped}"
            );
        }
        // A single value proves equality.
        let mut single = statistics.clone();
        single.column_statistics[1].min_value =
            Precision::Exact(ScalarValue::Int64(Some(7)));
        single.column_statistics[1].max_value =
            Precision::Exact(ScalarValue::Int64(Some(7)));
        assert_eq!(
            remaining(cmp(col("i"), Operator::Eq, int(7)), &single),
            "true"
        );
    }

    #[test]
    fn nulls_or_unknown_statistics_keep_conjuncts() {
        let predicate = cmp(col("d"), Operator::GtEq, date(50));
        for change in [
            |s: &mut ColumnStatistics| s.null_count = Precision::Exact(3),
            |s: &mut ColumnStatistics| s.null_count = Precision::Inexact(0),
            |s: &mut ColumnStatistics| s.null_count = Precision::Absent,
            |s: &mut ColumnStatistics| {
                s.min_value = Precision::Inexact(ScalarValue::Date32(Some(100)))
            },
            |s: &mut ColumnStatistics| s.min_value = Precision::Absent,
        ] {
            let mut statistics = statistics();
            change(&mut statistics.column_statistics[0]);
            assert_eq!(
                remaining(Arc::clone(&predicate), &statistics),
                predicate.to_string()
            );
        }
    }

    #[test]
    fn conjuncts_the_bounds_cannot_decide_are_kept() {
        let statistics = statistics();
        let kept: Vec<Arc<dyn PhysicalExpr>> = vec![
            // Floating-point bounds leave out NaN.
            cmp(col("f"), Operator::GtEq, lit(0.0f64)),
            // A null literal makes the comparison null on every row.
            cmp(col("d"), Operator::GtEq, lit(ScalarValue::Date32(None))),
            // Two columns, or no comparison of a column with literals.
            cmp(col("d"), Operator::GtEq, col("d")),
            cmp(cmp(col("i"), Operator::Plus, int(1)), Operator::Gt, int(0)),
            // A disjunction neither of whose comparisons holds everywhere.
            cmp(
                cmp(col("i"), Operator::Gt, int(15)),
                Operator::Or,
                cmp(col("i"), Operator::Lt, int(12)),
            ),
            // A column with nulls.
            cmp(col("s"), Operator::GtEq, lit("a")),
            Arc::new(IsNotNullExpr::new(col("s"))),
        ];
        for predicate in kept {
            assert_eq!(
                remaining(Arc::clone(&predicate), &statistics),
                predicate.to_string()
            );
        }
        // A negation or a disjunction holds where one of its terms does, and a cast of a
        // column compares by its bounds.
        let negated: Arc<dyn PhysicalExpr> =
            Arc::new(NotExpr::new(cmp(col("i"), Operator::Lt, int(5))));
        assert_eq!(remaining(negated, &statistics), "true");
        let either = cmp(
            cmp(col("i"), Operator::Gt, int(0)),
            Operator::Or,
            cmp(col("i"), Operator::Lt, int(0)),
        );
        assert_eq!(remaining(either, &statistics), "true");
        let cast: Arc<dyn PhysicalExpr> =
            Arc::new(CastExpr::new(col("i"), DataType::Decimal128(20, 2), None));
        let decimal = Arc::new(Literal::new(ScalarValue::Decimal128(Some(500), 20, 2)));
        assert_eq!(
            remaining(cmp(cast, Operator::GtEq, decimal), &statistics),
            "true"
        );
    }

    /// A file of 3000 rows in row groups of 1000 and pages of 100 rows: `d` is the row number,
    /// `n` too but null in rows 1500 to 1549, `f` the row number as a float and `s` the row
    /// number in five digits; with its page index, or without.
    fn file(page_index: bool) -> (ParquetMetaData, SchemaRef) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Int32, false),
            Field::new("n", DataType::Int32, true),
            Field::new("f", DataType::Float64, false),
            Field::new("s", DataType::Utf8, false),
        ]));
        let rows = 0..3000;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values(rows.clone())),
                Arc::new(Int32Array::from_iter(
                    rows.clone()
                        .map(|row| (!(1500..1550).contains(&row)).then_some(row)),
                )),
                Arc::new(Float64Array::from_iter_values(rows.clone().map(f64::from))),
                Arc::new(StringArray::from_iter_values(
                    rows.map(|row| format!("{row:05}")),
                )),
            ],
        )
        .unwrap();
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1000))
            .set_data_page_row_count_limit(100)
            .set_write_batch_size(100)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut bytes = vec![];
        let mut writer =
            ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), Some(properties))
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let policy = if page_index {
            PageIndexPolicy::Required
        } else {
            PageIndexPolicy::Skip
        };
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(policy)
            .parse_and_finish(&Bytes::from(bytes))
            .unwrap();
        assert_eq!(metadata.num_row_groups(), 3);
        (metadata, schema)
    }

    /// A plan of the file that reads the rows `ranges` of each of its row groups: whole if
    /// `None`, else none of them if there are none.
    fn plan(row_groups: [Option<&[std::ops::Range<usize>]>; 3]) -> ParquetAccessPlan {
        let mut plan = ParquetAccessPlan::new_none(3);
        for (index, ranges) in row_groups.into_iter().enumerate() {
            match ranges {
                None => plan.scan(index),
                Some([]) => {}
                Some(ranges) => {
                    let mut selectors = vec![];
                    let mut at = 0;
                    for range in ranges {
                        selectors.push(RowSelector::skip(range.start - at));
                        selectors.push(RowSelector::select(range.len()));
                        at = range.end;
                    }
                    selectors.push(RowSelector::skip(1000 - at));
                    plan.scan(index);
                    plan.scan_selection(index, RowSelection::from(selectors));
                }
            }
        }
        plan
    }

    /// The conjuncts of `predicate` that an opening of the file with `metadata` by `plan`
    /// evaluates, with `proofs`, as displayed. The same whether the rows read are given as runs or
    /// as a mask.
    fn kept_in_rows(
        predicate: &Arc<dyn PhysicalExpr>,
        proofs: &ConjunctProofs,
        plan: &ParquetAccessPlan,
        (metadata, schema): &(ParquetMetaData, SchemaRef),
    ) -> Vec<String> {
        let conjuncts: Vec<_> =
            split_conjunction(predicate).into_iter().cloned().collect();
        let kept = |plan: &ParquetAccessPlan| -> Vec<String> {
            unproven_in_rows(&conjuncts, predicate, proofs, plan, metadata, schema)
                .iter()
                .map(ToString::to_string)
                .collect()
        };
        let runs = kept(plan);
        let masks = plan.inner().iter().map(|access| match access {
            RowGroupAccess::Selection(rows) => {
                RowGroupAccess::Selection(rows.clone().force_mask())
            }
            other => other.clone(),
        });
        assert_eq!(kept(&ParquetAccessPlan::new(masks.collect())), runs);
        runs
    }

    fn on(file: &(ParquetMetaData, SchemaRef), name: &str) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new_with_schema(name, &file.1).unwrap())
    }

    fn int32(value: i32) -> Arc<dyn PhysicalExpr> {
        lit(ScalarValue::Int32(Some(value)))
    }

    #[test]
    fn the_rows_read_prove_by_their_pages_or_row_groups() {
        let file = file(true);
        let predicate = |ops: &[(Operator, i32)]| {
            conjunction(
                ops.iter()
                    .map(|&(op, value)| cmp(on(&file, "d"), op, int32(value))),
            )
        };
        let kept = |ops: &[(Operator, i32)], plan: &ParquetAccessPlan| {
            kept_in_rows(&predicate(ops), &ConjunctProofs::default(), plan, &file)
        };
        // Rows 1200 to 1299, one page: d in [1200, 1299].
        let page = plan([Some(&[]), Some(&[200..300]), Some(&[])]);
        assert_eq!(
            kept(&[(Operator::GtEq, 1200), (Operator::Lt, 1300)], &page),
            Vec::<String>::new()
        );
        assert_eq!(
            kept(&[(Operator::GtEq, 1201), (Operator::Lt, 1299)], &page),
            ["d@0 >= 1201", "d@0 < 1299"]
        );
        // Some rows of a page are bounded by the whole page.
        let within = plan([Some(&[]), Some(&[250..260]), Some(&[])]);
        assert_eq!(
            kept(&[(Operator::GtEq, 1200), (Operator::GtEq, 1250)], &within),
            ["d@0 >= 1250"]
        );
        // Rows across two pages, and in two row groups.
        let across = plan([Some(&[]), Some(&[290..310]), Some(&[])]);
        assert_eq!(
            kept(&[(Operator::Lt, 1300), (Operator::Lt, 1400)], &across),
            ["d@0 < 1300"]
        );
        let apart = plan([Some(&[]), Some(&[200..300]), Some(&[500..600])]);
        assert_eq!(
            kept(&[(Operator::GtEq, 1200), (Operator::Lt, 2000)], &apart),
            ["d@0 < 2000"]
        );
        // A row group read whole is bounded by its statistics.
        let row_group = plan([Some(&[]), None, Some(&[])]);
        assert_eq!(
            kept(
                &[
                    (Operator::GtEq, 1000),
                    (Operator::Lt, 2000),
                    (Operator::GtEq, 1001)
                ],
                &row_group
            ),
            ["d@0 >= 1001"]
        );
        // The proofs of a predicate serve every opening of the file, each with its own rows.
        let shared = predicate(&[(Operator::Lt, 1300), (Operator::GtEq, 1200)]);
        let proofs = ConjunctProofs::default();
        for _ in 0..2 {
            assert!(kept_in_rows(&shared, &proofs, &page, &file).is_empty());
            assert_eq!(
                kept_in_rows(&shared, &proofs, &apart, &file),
                ["d@0 < 1300"]
            );
        }
        // No rows read hold every conjunct.
        let none = plan([Some(&[]), Some(&[]), Some(&[])]);
        assert!(kept(&[(Operator::Lt, 0)], &none).is_empty());
        // A plan that reads every row group whole leaves the conjuncts to the file's proofs.
        let whole = plan([None, None, None]);
        assert_eq!(kept(&[(Operator::GtEq, 0)], &whole), ["d@0 >= 0"]);
    }

    #[test]
    fn rows_read_with_nulls_or_without_page_bounds_keep_conjuncts() {
        let file = file(true);
        let proofs = ConjunctProofs::default();
        let nonnegative = cmp(on(&file, "n"), Operator::GtEq, int32(0));
        let floating = cmp(on(&file, "f"), Operator::GtEq, lit(0.0f64));
        // Pages with nulls in them, by the rows read or not.
        for rows in [&[500..520][..], &[540..560], &[400..600]] {
            let plan = plan([Some(&[]), Some(rows), Some(&[])]);
            assert_eq!(
                kept_in_rows(&nonnegative, &proofs, &plan, &file),
                ["n@1 >= 0"],
                "{rows:?}"
            );
        }
        let row_group = plan([Some(&[]), None, Some(&[])]);
        assert_eq!(
            kept_in_rows(&nonnegative, &proofs, &row_group, &file),
            ["n@1 >= 0"]
        );
        // Pages without nulls in a row group with some.
        let clean = plan([Some(&[]), Some(&[600..700]), Some(&[])]);
        assert!(kept_in_rows(&nonnegative, &proofs, &clean, &file).is_empty());
        // Floating-point bounds leave out NaN; strings compare by their bounds.
        assert_eq!(
            kept_in_rows(&floating, &ConjunctProofs::default(), &clean, &file),
            ["f@2 >= 0"]
        );
        let string = conjunction(vec![
            cmp(on(&file, "s"), Operator::GtEq, lit("01600")),
            cmp(on(&file, "s"), Operator::Lt, lit("01650")),
        ]);
        assert_eq!(
            kept_in_rows(&string, &ConjunctProofs::default(), &clean, &file),
            ["s@3 < 01650"]
        );
        // Without a page index, a row group read in part is bounded by its statistics.
        let file = file_without_page_index();
        let predicate = conjunction(vec![
            cmp(on(&file, "d"), Operator::GtEq, int32(1000)),
            cmp(on(&file, "d"), Operator::GtEq, int32(1200)),
        ]);
        let page = plan([Some(&[]), Some(&[200..300]), Some(&[])]);
        assert_eq!(
            kept_in_rows(&predicate, &ConjunctProofs::default(), &page, &file),
            ["d@0 >= 1200"]
        );
    }

    fn file_without_page_index() -> (ParquetMetaData, SchemaRef) {
        let (metadata, schema) = file(false);
        assert!(metadata.page_index().is_none());
        (metadata, schema)
    }
}
