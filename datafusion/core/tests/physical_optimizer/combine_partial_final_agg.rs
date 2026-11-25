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

//! Tests for [`CombinePartialFinalAggregate`] physical optimizer rule
//!
//! Note these tests are not in the same module as the optimizer pass because
//! they rely on `DataSourceExec` which is in the core crate.

use insta::assert_snapshot;
use std::sync::Arc;

use crate::physical_optimizer::test_utils::parquet_exec;

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion_common::ScalarValue;
use datafusion_common::config::ConfigOptions;
use datafusion_functions_aggregate::count::count_udaf;
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::Partitioning;
use datafusion_physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
use datafusion_physical_expr::expressions::{col, lit};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_optimizer::PhysicalOptimizerRule;
use datafusion_physical_optimizer::combine_partial_final_agg::CombinePartialFinalAggregate;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::{
    AggregateExec, AggregateMode, LimitOptions, PhysicalGroupBy,
};
use datafusion_physical_plan::displayable;
use datafusion_physical_plan::repartition::RepartitionExec;

/// Runs the CombinePartialFinalAggregate optimizer and asserts the plan against the expected
macro_rules! assert_optimized {
    ($PLAN: expr, @ $EXPECTED_LINES: literal $(,)?) => {
        // run optimizer
        let optimizer = CombinePartialFinalAggregate {};
        let config = ConfigOptions::new();
        let optimized = optimizer.optimize($PLAN, &config)?;
        // Now format correctly
        let plan = displayable(optimized.as_ref()).indent(true).to_string();
        let actual_lines = plan.trim();

        assert_snapshot!(actual_lines, @ $EXPECTED_LINES);
    };
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
        Field::new("c", DataType::Int64, true),
    ]))
}

fn partial_aggregate_exec(
    input: Arc<dyn ExecutionPlan>,
    group_by: PhysicalGroupBy,
    aggr_expr: Vec<Arc<AggregateFunctionExpr>>,
) -> Arc<dyn ExecutionPlan> {
    let schema = input.schema();
    let n_aggr = aggr_expr.len();
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            aggr_expr,
            vec![None; n_aggr],
            input,
            schema,
        )
        .unwrap(),
    )
}

fn final_aggregate_exec(
    input: Arc<dyn ExecutionPlan>,
    group_by: PhysicalGroupBy,
    aggr_expr: Vec<Arc<AggregateFunctionExpr>>,
) -> Arc<dyn ExecutionPlan> {
    let schema = input.schema();
    let n_aggr = aggr_expr.len();
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            group_by,
            aggr_expr,
            vec![None; n_aggr],
            input,
            schema,
        )
        .unwrap(),
    )
}

fn repartition_exec(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    Arc::new(RepartitionExec::try_new(input, Partitioning::RoundRobinBatch(10)).unwrap())
}

// Return appropriate expr depending if COUNT is for col or table (*)
fn count_expr(
    expr: Arc<dyn PhysicalExpr>,
    name: &str,
    schema: &Schema,
) -> Arc<AggregateFunctionExpr> {
    AggregateExprBuilder::new(count_udaf(), vec![expr])
        .schema(Arc::new(schema.clone()))
        .alias(name)
        .build()
        .map(Arc::new)
        .unwrap()
}

#[test]
fn aggregations_not_combined() -> datafusion_common::Result<()> {
    let schema = schema();

    let aggr_expr = vec![count_expr(lit(1i8), "COUNT(1)", &schema)];

    let plan = final_aggregate_exec(
        repartition_exec(partial_aggregate_exec(
            parquet_exec(schema.clone()),
            PhysicalGroupBy::default(),
            aggr_expr.clone(),
        )),
        PhysicalGroupBy::default(),
        aggr_expr,
    );
    // should not combine the Partial/Final AggregateExecs
    assert_optimized!(
        plan,
        @ r"
    AggregateExec: mode=Final, gby=[], aggr=[COUNT(1)]
      RepartitionExec: partitioning=RoundRobinBatch(10), input_partitions=1
        AggregateExec: mode=Partial, gby=[], aggr=[COUNT(1)]
          DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );

    let aggr_expr1 = vec![count_expr(lit(1i8), "COUNT(1)", &schema)];
    let aggr_expr2 = vec![count_expr(lit(1i8), "COUNT(2)", &schema)];

    let plan = final_aggregate_exec(
        partial_aggregate_exec(
            parquet_exec(schema),
            PhysicalGroupBy::default(),
            aggr_expr1,
        ),
        PhysicalGroupBy::default(),
        aggr_expr2,
    );
    // should not combine the Partial/Final AggregateExecs
    assert_optimized!(
        plan,
        @ r"
    AggregateExec: mode=Final, gby=[], aggr=[COUNT(2)]
      AggregateExec: mode=Partial, gby=[], aggr=[COUNT(1)]
        DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );

    Ok(())
}

#[test]
fn aggregations_combined() -> datafusion_common::Result<()> {
    let schema = schema();
    let aggr_expr = vec![count_expr(lit(1i8), "COUNT(1)", &schema)];

    let plan = final_aggregate_exec(
        partial_aggregate_exec(
            parquet_exec(schema),
            PhysicalGroupBy::default(),
            aggr_expr.clone(),
        ),
        PhysicalGroupBy::default(),
        aggr_expr,
    );
    // should combine the Partial/Final AggregateExecs to the Single AggregateExec
    assert_optimized!(
        plan,
        @ r"
    AggregateExec: mode=Single, gby=[], aggr=[COUNT(1)]
      DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );
    Ok(())
}

#[test]
fn aggregations_with_group_combined() -> datafusion_common::Result<()> {
    let schema = schema();
    let aggr_expr = vec![
        AggregateExprBuilder::new(sum_udaf(), vec![col("b", &schema)?])
            .schema(Arc::clone(&schema))
            .alias("Sum(b)")
            .build()
            .map(Arc::new)
            .unwrap(),
    ];
    let groups: Vec<(Arc<dyn PhysicalExpr>, String)> =
        vec![(col("c", &schema)?, "c".to_string())];

    let partial_group_by = PhysicalGroupBy::new_single(groups);
    let partial_agg =
        partial_aggregate_exec(parquet_exec(schema), partial_group_by, aggr_expr.clone());

    let groups: Vec<(Arc<dyn PhysicalExpr>, String)> =
        vec![(col("c", &partial_agg.schema())?, "c".to_string())];
    let final_group_by = PhysicalGroupBy::new_single(groups);

    let plan = final_aggregate_exec(partial_agg, final_group_by, aggr_expr);
    // should combine the Partial/Final AggregateExecs to the Single AggregateExec
    assert_optimized!(
        plan,
        @ r"
    AggregateExec: mode=Single, gby=[c@2 as c], aggr=[Sum(b)]
      DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );
    Ok(())
}

#[test]
fn aggregations_with_limit_combined() -> datafusion_common::Result<()> {
    let schema = schema();
    let aggr_expr = vec![];

    let groups: Vec<(Arc<dyn PhysicalExpr>, String)> =
        vec![(col("c", &schema)?, "c".to_string())];

    let partial_group_by = PhysicalGroupBy::new_single(groups);
    let partial_agg =
        partial_aggregate_exec(parquet_exec(schema), partial_group_by, aggr_expr.clone());

    let groups: Vec<(Arc<dyn PhysicalExpr>, String)> =
        vec![(col("c", &partial_agg.schema())?, "c".to_string())];
    let final_group_by = PhysicalGroupBy::new_single(groups);

    let schema = partial_agg.schema();
    let final_agg = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            final_group_by,
            aggr_expr,
            vec![],
            partial_agg,
            schema,
        )
        .unwrap()
        .with_limit_options(Some(LimitOptions::new(5))),
    );
    let plan: Arc<dyn ExecutionPlan> = final_agg;
    // should combine the Partial/Final AggregateExecs to a Single AggregateExec
    // with the final limit preserved
    assert_optimized!(
        plan,
        @ r"
    AggregateExec: mode=Single, gby=[c@2 as c], aggr=[], lim=[5]
      DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );
    Ok(())
}

/// A final aggregate over the grouping sets of `a` and `b` that `groups` give,
/// `groups` marking what each set leaves out, above its partial aggregate over
/// `input`, in `mode`.
fn grouping_set_aggregate(
    input: Arc<dyn ExecutionPlan>,
    groups: Vec<Vec<bool>>,
    mode: AggregateMode,
) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let group_by = PhysicalGroupBy::new(
        vec![
            (col("a", &schema)?, "a".to_string()),
            (col("b", &schema)?, "b".to_string()),
        ],
        vec![
            (lit(ScalarValue::Int64(None)), "a".to_string()),
            (lit(ScalarValue::Int64(None)), "b".to_string()),
        ],
        groups,
        true,
    );
    let aggr_expr = vec![count_expr(col("c", &schema)?, "COUNT(c)", &schema)];
    let partial = partial_aggregate_exec(input, group_by.clone(), aggr_expr.clone());
    let partial_schema = partial.schema();
    Ok(Arc::new(AggregateExec::try_new(
        mode,
        group_by.as_final(),
        aggr_expr,
        vec![None],
        partial,
        partial_schema,
    )?))
}

fn hashed_on_a() -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
    let input = parquet_exec(schema());
    let a = col("a", &input.schema())?;
    Ok(Arc::new(RepartitionExec::try_new(
        input,
        Partitioning::Hash(vec![a], 4),
    )?))
}

#[test]
fn grouping_set_aggregations_combined_on_a_key_every_set_holds()
-> datafusion_common::Result<()> {
    // `GROUPING SETS ((a), (a, b))`: the rows of a group share their `a`.
    let plan = grouping_set_aggregate(
        hashed_on_a()?,
        vec![vec![false, true], vec![false, false]],
        AggregateMode::FinalPartitioned,
    )?;
    assert_optimized!(
        plan,
        @ "
    AggregateExec: mode=SinglePartitioned, gby=[(a@0 as a, NULL as b), (a@0 as a, b@1 as b)], aggr=[COUNT(c)]
      RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
        DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );
    Ok(())
}

#[test]
fn grouping_set_aggregations_not_combined_on_a_key_a_set_leaves_out()
-> datafusion_common::Result<()> {
    // `GROUPING SETS ((a), (b))`: the set `(b)` writes NULL for `a`.
    let plan = grouping_set_aggregate(
        hashed_on_a()?,
        vec![vec![false, true], vec![true, false]],
        AggregateMode::FinalPartitioned,
    )?;
    assert_optimized!(
        plan,
        @ "
    AggregateExec: mode=FinalPartitioned, gby=[a@0 as a, b@1 as b, __grouping_id@2 as __grouping_id], aggr=[COUNT(c)]
      AggregateExec: mode=Partial, gby=[(a@0 as a, NULL as b), (NULL as a, b@1 as b)], aggr=[COUNT(c)]
        RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
          DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );
    Ok(())
}

#[test]
fn grouping_set_aggregations_combined_in_one_partition() -> datafusion_common::Result<()>
{
    // `ROLLUP (a, b)` over one partition, where its grand total is one row.
    let plan = grouping_set_aggregate(
        parquet_exec(schema()),
        vec![vec![true, true], vec![false, true], vec![false, false]],
        AggregateMode::Final,
    )?;
    assert_optimized!(
        plan,
        @ "
    AggregateExec: mode=Single, gby=[(NULL as a, NULL as b), (a@0 as a, NULL as b), (a@0 as a, b@1 as b)], aggr=[COUNT(c)]
      DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c], file_type=parquet
    "
    );
    Ok(())
}
