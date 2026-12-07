// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`SingleDistinctToGroupBy`] replaces `AGG(DISTINCT ..)` with `AGG(..) GROUP BY ..`

use std::sync::Arc;

use crate::aggregate_state::{AggregateMerge, AggregateState};
use crate::optimizer::ApplyOrder;
use crate::{OptimizerConfig, OptimizerRule};

use arrow::datatypes::DataType;
use datafusion_common::{
    Column, DataFusionError, HashSet, Result, assert_or_internal_err,
    internal_datafusion_err, tree_node::Transformed,
};
use datafusion_expr::builder::project;
use datafusion_expr::expr::{AggregateFunctionParams, GroupingSet, ScalarFunction};
use datafusion_expr::utils::grouping_set_to_exprlist;
use datafusion_expr::{
    AggregateUDF, Expr, ExprSchemable, LogicalPlanBuilder, ScalarUDF, bitwise_and,
    bitwise_or, bitwise_shift_left, bitwise_shift_right, cast, col,
    expr::AggregateFunction,
    lit,
    logical_plan::{Aggregate, LogicalPlan},
};

/// single distinct to group by optimizer rule
///  ```text
///    Before:
///    SELECT a, count(DISTINCT b), sum(c)
///    FROM t
///    GROUP BY a
///
///    After:
///    SELECT a, count(alias1), sum(alias2)
///    FROM (
///      SELECT a, b as alias1, sum(c) as alias2
///      FROM t
///      GROUP BY a, b
///    )
///    GROUP BY a
///  ```
///
/// Beside the distinct aggregates, the aggregate may have `sum`, `min`, `max`
/// and `count`. The inner aggregate computes them for each distinct value and
/// the outer one combines them: a `sum` of sums, a `min` of minimums, a `max`
/// of maximums. A `count` is the `sum` of the inner counts, or 0 where that
/// sum is NULL, over no rows, so it stays a non-null count:
///
///  ```text
///    Before:
///    SELECT a, count(DISTINCT b), count(*)
///    FROM t
///    GROUP BY a
///
///    After:
///    SELECT a, count(alias1), coalesce(sum(alias2), 0)
///    FROM (
///      SELECT a, b as alias1, count(*) as alias2
///      FROM t
///      GROUP BY a, b
///    )
///    GROUP BY a
///  ```
///
/// # Why the aggregate is rewritten
///
/// The plan as written keeps the distinct values of each group in the
/// accumulator of the distinct aggregate: its partial stage finds the values
/// of each partition, and its final stage finds them again among those, all
/// the values of a group in the one partition of the group. The rewritten
/// plan finds the distinct values once, in an aggregation on the group keys
/// and the argument that every partition shares in evenly, however few
/// groups there are, and that skips its partial stage and spills as any
/// aggregation does. `datafusion.optimizer.enable_single_distinct_to_group_by`
/// turns the rewrite off.
///
/// # Counts beside the distinct aggregates
///
/// The outer aggregate needs a `sum` that adds up 64-bit counts and a
/// `coalesce`. The rule takes them from [`Self::with_sum_of_counts`], or else
/// from the session's function registry by these names; without them, an
/// aggregate with a `count` that is not distinct is kept as written.
///
/// # Other aggregates beside the distinct aggregates
///
/// With [`Self::with_merged_states`], the aggregates of `MERGED_STATES`
/// (`avg`, `stddev`, `var`, `covar`, `corr`, the `bit_` and `bool_`
/// aggregates, `approx_distinct`), whose values do not depend on the order
/// of their rows, are taken too, over arguments that are not literals: the inner aggregate keeps
/// its state for each distinct value, and the outer one merges the states
/// ([`AggregateState`], [`AggregateMerge`]). The value is made by the
/// accumulators of the function itself, as between the partial and final
/// stages of one aggregate. It is off by default: a plan with these
/// functions is serialized only by a codec that knows them.
#[derive(Default, Debug)]
pub struct SingleDistinctToGroupBy {
    sum_of_counts: Option<SumOfCounts>,
    merged_states: bool,
}

const SINGLE_DISTINCT_ALIAS: &str = "alias1";

impl SingleDistinctToGroupBy {
    #[expect(missing_docs)]
    pub fn new() -> Self {
        Self::default()
    }

    /// The rule with the `sum` and `coalesce` that make a `count` of the
    /// counts of the inner groups, `coalesce(sum(count), 0)`, for sessions
    /// whose registry has none by these names, or others.
    pub fn with_sum_of_counts(
        mut self,
        sum: Arc<AggregateUDF>,
        coalesce: Arc<ScalarUDF>,
    ) -> Self {
        self.sum_of_counts = SumOfCounts::try_new(sum, coalesce);
        self
    }

    /// The rule that also takes, beside the distinct aggregates, aggregates
    /// it plans as [`AggregateState`] below [`AggregateMerge`].
    pub fn with_merged_states(mut self, merged_states: bool) -> Self {
        self.merged_states = merged_states;
        self
    }
}

/// The functions planned as a state below a merge of states: those whose
/// value does not depend on the order of their rows. A function does not
/// declare that, so they are listed.
const MERGED_STATES: &[&str] = &[
    "avg",
    "mean",
    "stddev",
    "stddev_pop",
    "stddev_samp",
    "var",
    "var_pop",
    "var_samp",
    "variance",
    "covar",
    "covar_pop",
    "covar_samp",
    "corr",
    "bit_and",
    "bit_or",
    "bit_xor",
    "bool_and",
    "bool_or",
    "approx_distinct",
];

/// Whether `function` over `args`, an aggregate that is not distinct and has
/// no filter or order, can be planned as its state below a merge of states.
fn merges_states(function: &AggregateUDF, args: &[Expr], ignores_nulls: bool) -> bool {
    !args.is_empty()
        && !ignores_nulls
        && args.iter().all(|arg| !matches!(arg, Expr::Literal(..)))
        && MERGED_STATES.contains(&function.name())
}

/// Check whether all aggregate exprs are distinct on a single field.
///
/// A `count` that is not distinct is one of the other aggregates the rewrite
/// takes with `counts_summed`: where the outer aggregate can add up inner
/// counts.
fn is_single_distinct_agg(
    aggr_expr: &[Expr],
    counts_summed: bool,
    merged_states: bool,
) -> Result<bool> {
    let mut fields_set = HashSet::new();
    let mut aggregate_count = 0;
    for expr in aggr_expr {
        if let Expr::AggregateFunction(AggregateFunction {
            func,
            params:
                AggregateFunctionParams {
                    distinct,
                    args,
                    filter,
                    order_by,
                    null_treatment,
                },
        }) = unaliased(expr)
        {
            if filter.is_some() || !order_by.is_empty() {
                return Ok(false);
            }
            aggregate_count += 1;
            if *distinct {
                for e in args {
                    fields_set.insert(e);
                }
            } else if func.name() != "sum"
                && func.name().to_lowercase() != "min"
                && func.name().to_lowercase() != "max"
                && !(counts_summed && func.name() == "count")
                && !(merged_states && merges_states(func, args, null_treatment.is_some()))
            {
                return Ok(false);
            }
        } else {
            return Ok(false);
        }
    }
    Ok(aggregate_count == aggr_expr.len() && fields_set.len() == 1)
}

/// `expr` without its alias: the projection above the rewrite gives each
/// aggregate the name of its field.
fn unaliased(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => &alias.expr,
        expr => expr,
    }
}

/// The functions that make a `count` of the counts of the inner groups:
/// `coalesce(sum(count), 0)`.
#[derive(Debug, Clone)]
struct SumOfCounts {
    sum: Arc<AggregateUDF>,
    coalesce: Arc<ScalarUDF>,
}

impl SumOfCounts {
    /// The `sum` and `coalesce` of the session's functions.
    fn try_from_registry(config: &dyn OptimizerConfig) -> Option<Self> {
        let registry = config.function_registry()?;
        Self::try_new(registry.udaf("sum").ok()?, registry.udf("coalesce").ok()?)
    }

    /// The functions, if that `sum` of counts is of the type of a count: a
    /// 64-bit integer.
    fn try_new(sum: Arc<AggregateUDF>, coalesce: Arc<ScalarUDF>) -> Option<Self> {
        let sum_type = sum.return_type(&[DataType::Int64]).ok()?;
        (sum_type == DataType::Int64).then_some(Self { sum, coalesce })
    }

    /// The count from the outer aggregate's sum of counts `sum`: 0 where the
    /// sum is NULL, which it is over no rows.
    fn count(&self, sum: Expr) -> Expr {
        Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::clone(&self.coalesce),
            vec![sum, lit(0i64)],
        ))
    }
}

/// Check if the first expr is [Expr::GroupingSet].
fn contains_grouping_set(expr: &[Expr]) -> bool {
    matches!(expr.first(), Some(Expr::GroupingSet(_)))
}

/// The most expressions of a `CUBE` the rewrite expands into its sets.
const MAX_CUBE_EXPRS: usize = 8;

/// The expressions of the grouping set that is the only group expression of
/// `group_expr`, and its sets, if the rewrite takes it: its expressions are
/// columns, which the outer aggregate reads from the inner one by name, and
/// no two of its sets group by the same expressions, which would number
/// their rows by ordinals in the grouping ID.
fn expanded_grouping_sets(group_expr: &[Expr]) -> Option<(Vec<Expr>, Vec<Vec<Expr>>)> {
    let [Expr::GroupingSet(set)] = group_expr else {
        return None;
    };
    let exprs = set.distinct_expr().into_iter().cloned().collect::<Vec<_>>();
    if !exprs.iter().all(|expr| matches!(expr, Expr::Column(_))) {
        return None;
    }
    let sets = match set {
        GroupingSet::Rollup(exprs) => {
            (0..=exprs.len()).map(|i| exprs[..i].to_vec()).collect()
        }
        GroupingSet::Cube(exprs) if exprs.len() <= MAX_CUBE_EXPRS => (0..1usize
            << exprs.len())
            .map(|mask| {
                exprs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, expr)| expr.clone())
                    .collect()
            })
            .collect(),
        GroupingSet::Cube(_) => return None,
        GroupingSet::GroupingSets(sets) => sets.clone(),
    };
    let mut seen = HashSet::new();
    let unique = sets.iter().all(|set| {
        seen.insert(
            exprs
                .iter()
                .map(|expr| set.contains(expr))
                .collect::<Vec<_>>(),
        )
    });
    unique.then_some((exprs, sets))
}

/// The name of the inner grouping ID in an outer aggregate over grouping sets
/// of its own.
const INNER_GROUPING_ID: &str = "inner_grouping_id";

/// The rewrite of an aggregate over the grouping sets `sets` of the columns
/// `exprs`: the inner aggregate groups by each set and the distinct argument,
/// `distinct`, which finds the distinct values of each set's groups, and the
/// outer one groups by the columns and the inner grouping ID, which tells the
/// sets apart. The projection above makes the grouping ID of the original
/// aggregate from the inner one's bits, as its columns are in another order.
///
/// An empty set gives the original aggregate a grand-total row even over no
/// rows, which the inner sets, all of which hold the distinct argument, do
/// not. The outer aggregate then also groups by the empty set and sums a 1
/// for each inner row, and a filter keeps that group only where the sum is
/// NULL: it is the grand total over no rows, the aggregates' values over no
/// rows.
#[expect(clippy::too_many_arguments)]
fn rewrite_grouping_sets(
    input: Arc<LogicalPlan>,
    schema: &datafusion_common::DFSchemaRef,
    exprs: Vec<Expr>,
    sets: Vec<Vec<Expr>>,
    distinct: &[Expr],
    inner_aggr_exprs: Vec<Expr>,
    outer_aggr_exprs: Vec<Expr>,
    summed_counts: &HashSet<usize>,
    sum_of_counts: Option<&SumOfCounts>,
) -> Result<LogicalPlan> {
    let grand_total = sets.iter().any(Vec::is_empty);
    let inner_sets = sets
        .into_iter()
        .map(|set| set.into_iter().chain(distinct.iter().cloned()).collect())
        .collect();
    let inner_agg = Aggregate::try_new(
        input,
        vec![Expr::GroupingSet(GroupingSet::GroupingSets(inner_sets))],
        inner_aggr_exprs,
    )?;
    let inner_exprs = grouping_set_to_exprlist(&inner_agg.group_expr)?;
    let inner_count = inner_exprs.len();
    let count = exprs.len();
    let inner_id_name = match grand_total {
        true => INNER_GROUPING_ID,
        false => Aggregate::INTERNAL_GROUPING_ID,
    };
    let inner_id = cast(col(inner_id_name), DataType::UInt64);
    let grouping_id = exprs
        .iter()
        .enumerate()
        .map(|(i, expr)| {
            let position = inner_exprs
                .iter()
                .position(|inner| *inner == expr)
                .ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "{expr} is missing from the inner grouping sets"
                    ))
                })?;
            let bit = bitwise_and(
                bitwise_shift_right(
                    inner_id.clone(),
                    lit((inner_count - 1 - position) as u64),
                ),
                lit(1u64),
            );
            Ok(bitwise_shift_left(bit, lit((count - 1 - i) as u64)))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .reduce(bitwise_or)
        .unwrap_or_else(|| lit(0u64));
    let mut outer_group_exprs = exprs.clone();
    let aggr_count = outer_aggr_exprs.len();
    let mut outer_aggr_exprs = outer_aggr_exprs;
    let (outer_group_exprs, grouping_id) = if grand_total {
        outer_group_exprs
            .push(col(Aggregate::INTERNAL_GROUPING_ID).alias(INNER_GROUPING_ID));
        let sum_of_counts = sum_of_counts.ok_or_else(|| {
            internal_datafusion_err!(
                "a grand total over grouping sets needs a sum of counts"
            )
        })?;
        outer_aggr_exprs.push(Expr::AggregateFunction(AggregateFunction::new_udf(
            Arc::clone(&sum_of_counts.sum),
            vec![lit(1i64)],
            false,
            None,
            vec![],
            None,
        )));
        // The grand total has no inner grouping ID: every column is left out.
        let grand_total_id = lit(u64::MAX.checked_shr((64 - count) as u32).unwrap_or(0));
        (
            vec![Expr::GroupingSet(GroupingSet::GroupingSets(vec![
                outer_group_exprs,
                vec![],
            ]))],
            Expr::ScalarFunction(ScalarFunction::new_udf(
                Arc::clone(&sum_of_counts.coalesce),
                vec![grouping_id, grand_total_id],
            )),
        )
    } else {
        outer_group_exprs.push(col(Aggregate::INTERNAL_GROUPING_ID));
        (outer_group_exprs, grouping_id)
    };
    let outer = Aggregate::try_new(
        Arc::new(LogicalPlan::Aggregate(inner_agg)),
        outer_group_exprs,
        outer_aggr_exprs,
    )?;
    let first_aggr = outer.group_expr_len()?;
    let outer_schema = Arc::clone(&outer.schema);
    let mut outer_aggr = LogicalPlan::Aggregate(outer);
    if grand_total {
        let (_, rows) = outer_schema.qualified_field(first_aggr + aggr_count);
        let no_rows = col(Column::from_name(rows.name())).is_null();
        outer_aggr = LogicalPlanBuilder::from(outer_aggr)
            .filter(col(INNER_GROUPING_ID).is_not_null().or(no_rows))?
            .build()?;
    }
    let (_, id_field) = schema.qualified_field(count);
    let mut alias_expr = exprs;
    alias_expr.push(
        cast(grouping_id, id_field.data_type().clone())
            .alias(Aggregate::INTERNAL_GROUPING_ID),
    );
    for position in 0..aggr_count {
        let value = Expr::Column(Column::from(
            outer_schema.qualified_field(first_aggr + position),
        ));
        let expr = match sum_of_counts {
            Some(sum_of_counts) if summed_counts.contains(&position) => {
                sum_of_counts.count(value)
            }
            _ => value,
        };
        let (qualifier, field) = schema.qualified_field(position + count + 1);
        alias_expr.push(expr.alias_qualified(qualifier.cloned(), field.name()));
    }
    project(outer_aggr, alias_expr)
}

impl OptimizerRule for SingleDistinctToGroupBy {
    fn name(&self) -> &str {
        "single_distinct_aggregation_to_group_by"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>, DataFusionError> {
        let LogicalPlan::Aggregate(aggregate) = &plan else {
            return Ok(Transformed::no(plan));
        };
        if !config
            .options()
            .optimizer
            .enable_single_distinct_to_group_by
        {
            return Ok(Transformed::no(plan));
        }
        let sum_of_counts = self
            .sum_of_counts
            .clone()
            .or_else(|| SumOfCounts::try_from_registry(config));
        if !is_single_distinct_agg(
            &aggregate.aggr_expr,
            sum_of_counts.is_some(),
            self.merged_states,
        )? {
            return Ok(Transformed::no(plan));
        }
        let grouping_sets = if contains_grouping_set(&aggregate.group_expr) {
            // A grand total over no rows is told apart by a sum of the inner rows.
            let Some(sets) =
                expanded_grouping_sets(&aggregate.group_expr).filter(|(_, sets)| {
                    sum_of_counts.is_some() || !sets.iter().any(Vec::is_empty)
                })
            else {
                return Ok(Transformed::no(plan));
            };
            Some(sets)
        } else {
            None
        };
        match plan {
            LogicalPlan::Aggregate(Aggregate {
                input,
                aggr_expr,
                schema,
                group_expr,
                ..
            }) => {
                let group_size = group_expr.len();
                // alias all original group_by exprs
                let (mut inner_group_exprs, out_group_expr_with_alias): (
                    Vec<Expr>,
                    Vec<(Expr, _)>,
                ) = group_expr
                    .into_iter()
                    .filter(|_| grouping_sets.is_none())
                    .enumerate()
                    .map(|(i, group_expr)| {
                        if let Expr::Column(_) = group_expr {
                            // For Column expressions we can use existing expression as is.
                            (group_expr.clone(), (group_expr, None))
                        } else {
                            // For complex expression write is as alias, to be able to refer
                            // if from parent operators successfully.
                            // Consider plan below.
                            //
                            // Aggregate: groupBy=[[group_alias_0]], aggr=[[count(alias1)]] [group_alias_0:Int32, count(alias1):Int64;N]\
                            // --Aggregate: groupBy=[[test.a + Int32(1) AS group_alias_0, test.c AS alias1]], aggr=[[]] [group_alias_0:Int32, alias1:UInt32]\
                            // ----TableScan: test [a:UInt32, b:UInt32, c:UInt32]
                            //
                            // First aggregate(from bottom) refers to `test.a` column.
                            // Second aggregate refers to the `group_alias_0` column, Which is a valid field in the first aggregate.

                            // If we were to write plan above as below without alias
                            //
                            // Aggregate: groupBy=[[test.a + Int32(1)]], aggr=[[count(alias1)]] [group_alias_0:Int32, count(alias1):Int64;N]\
                            // --Aggregate: groupBy=[[test.a + Int32(1), test.c AS alias1]], aggr=[[]] [group_alias_0:Int32, alias1:UInt32]\
                            // ----TableScan: test [a:UInt32, b:UInt32, c:UInt32]
                            //
                            // Second aggregate refers to the `test.a + Int32(1)` expression However, its input do not have `test.a` expression in it.
                            let alias_str = format!("group_alias_{i}");
                            let (qualifier, field) = schema.qualified_field(i);
                            (
                                group_expr.alias(alias_str.clone()),
                                (col(alias_str), Some((qualifier, field.name()))),
                            )
                        }
                    })
                    .unzip();

                // replace the distinct arg with alias
                let mut index = 1;
                let mut group_fields_set = HashSet::new();
                let mut inner_aggr_exprs = vec![];
                // The positions, among the aggregates, of the counts the
                // outer aggregate adds up.
                let mut summed_counts = HashSet::new();
                let outer_aggr_exprs = aggr_expr
                    .into_iter()
                    .enumerate()
                    .map(|(position, aggr_expr)| {
                    // An alias names its outer aggregate, which two equal distinct
                    // aggregates would otherwise share.
                    let (aggr_expr, name) = match aggr_expr {
                        Expr::Alias(alias) => (*alias.expr, Some(alias.name)),
                        aggr_expr => (aggr_expr, None),
                    };
                    let outer: Result<Expr> = match aggr_expr {
                        Expr::AggregateFunction(AggregateFunction {
                            func,
                            params:
                                AggregateFunctionParams {
                                    mut args,
                                    distinct,
                                    filter,
                                    order_by,
                                    null_treatment,
                                },
                        }) => {
                            if distinct {
                                // `is_single_distinct_agg` checked that every
                                // distinct argument in the plan is the same
                                // expression. A call may still take it more than
                                // once, as `corr(DISTINCT x, x)` does, and keeps
                                // its arity here: its distinct argument tuples
                                // are the distinct values of that expression.
                                assert_or_internal_err!(
                                    args.first()
                                        .is_some_and(|f| args.iter().all(|a| a == f)),
                                    "DISTINCT aggregate arguments should be the same expression"
                                );
                                let arity = args.len();
                                let arg = args.swap_remove(0);

                                if group_fields_set.insert(arg.schema_name().to_string())
                                {
                                    inner_group_exprs
                                        .push(arg.alias(SINGLE_DISTINCT_ALIAS));
                                }
                                Ok(Expr::AggregateFunction(AggregateFunction::new_udf(
                                    func,
                                    vec![col(SINGLE_DISTINCT_ALIAS); arity],
                                    false, // intentional to remove distinct here
                                    filter,
                                    order_by,
                                    null_treatment,
                                )))
                                // if the aggregate function is not distinct, we need to rewrite it like two phase aggregation
                            } else {
                                index += 1;
                                let alias_str = format!("alias{index}");
                                let is_split = func.name() == "sum"
                                    || func.name().to_lowercase() == "min"
                                    || func.name().to_lowercase() == "max";
                                let (inner, outer) = match &sum_of_counts {
                                    Some(sum_of_counts) if func.name() == "count" => {
                                        summed_counts.insert(position);
                                        (func, Arc::clone(&sum_of_counts.sum))
                                    }
                                    _ if is_split => (Arc::clone(&func), func),
                                    _ => {
                                        // The state of the function for each
                                        // distinct value, merged above.
                                        let arg_fields = args
                                            .iter()
                                            .map(|arg| {
                                                let (_, field) =
                                                    arg.to_field(input.schema())?;
                                                Ok(field)
                                            })
                                            .collect::<Result<Vec<_>>>()?;
                                        (
                                            Arc::new(AggregateUDF::new_from_impl(
                                                AggregateState::new(Arc::clone(&func)),
                                            )),
                                            Arc::new(AggregateUDF::new_from_impl(
                                                AggregateMerge::new(func, arg_fields),
                                            )),
                                        )
                                    }
                                };
                                inner_aggr_exprs.push(
                                    Expr::AggregateFunction(AggregateFunction::new_udf(
                                        inner,
                                        args,
                                        false,
                                        filter,
                                        order_by,
                                        null_treatment,
                                    ))
                                    .alias(&alias_str),
                                );
                                Ok(Expr::AggregateFunction(AggregateFunction::new_udf(
                                    outer,
                                    vec![col(&alias_str)],
                                    false,
                                    None,
                                    vec![],
                                    None,
                                )))
                            }
                        }
                        aggr_expr => Ok(aggr_expr),
                    };
                    Ok(match name {
                        Some(name) => outer?.alias(name),
                        None => outer?,
                    })
                    })
                    .collect::<Result<Vec<_>>>()?;

                if let Some((exprs, sets)) = grouping_sets {
                    return rewrite_grouping_sets(
                        input,
                        &schema,
                        exprs,
                        sets,
                        &inner_group_exprs,
                        inner_aggr_exprs,
                        outer_aggr_exprs,
                        &summed_counts,
                        sum_of_counts.as_ref(),
                    )
                    .map(Transformed::yes);
                }

                // construct the inner AggrPlan
                let inner_agg = LogicalPlan::Aggregate(Aggregate::try_new(
                    input,
                    inner_group_exprs,
                    inner_aggr_exprs,
                )?);

                let outer_group_exprs = out_group_expr_with_alias
                    .iter()
                    .map(|(expr, _)| expr.clone())
                    .collect();

                let aggr_count = outer_aggr_exprs.len();
                let outer_aggr = LogicalPlan::Aggregate(Aggregate::try_new(
                    Arc::new(inner_agg),
                    outer_group_exprs,
                    outer_aggr_exprs,
                )?);

                // so the aggregates are displayed in the same way even after the rewrite
                // this optimizer has two kinds of alias:
                // - group_by aggr
                // - aggr expr
                let mut alias_expr: Vec<_> = out_group_expr_with_alias
                    .into_iter()
                    .map(|(group_expr, original_name)| match original_name {
                        Some((qualifier, name)) => {
                            group_expr.alias_qualified(qualifier.cloned(), name)
                        }
                        None => group_expr,
                    })
                    .collect();
                for position in 0..aggr_count {
                    let idx = position + group_size;
                    let value = Expr::Column(Column::from(
                        outer_aggr.schema().qualified_field(idx),
                    ));
                    let expr = match &sum_of_counts {
                        Some(sum_of_counts) if summed_counts.contains(&position) => {
                            sum_of_counts.count(value)
                        }
                        _ => value,
                    };
                    let (qualifier, field) = schema.qualified_field(idx);
                    let current_type = outer_aggr.schema().field(idx).data_type();
                    let expr = if current_type != field.data_type() {
                        cast(expr, field.data_type().clone())
                    } else {
                        expr
                    };
                    alias_expr
                        .push(expr.alias_qualified(qualifier.cloned(), field.name()));
                }

                Ok(Transformed::yes(project(outer_aggr, alias_expr)?))
            }
            _ => Ok(Transformed::no(plan)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_optimized_plan_eq_display_indent_snapshot;
    use crate::test::*;
    use crate::{Optimizer, OptimizerContext};
    use arrow::datatypes::{DataType, Field, Schema};
    use chrono::{DateTime, Utc};
    use datafusion_common::alias::AliasGenerator;
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::ExprFunctionExt;
    use datafusion_expr::expr::GroupingSet;
    use datafusion_expr::function::AccumulatorArgs;
    use datafusion_expr::registry::{FunctionRegistry, MemoryFunctionRegistry};
    use datafusion_expr::{Accumulator, AggregateUDFImpl, Signature, Volatility};
    use datafusion_expr::{
        lit,
        logical_plan::builder::{LogicalPlanBuilder, table_scan},
    };
    use datafusion_functions_aggregate::correlation::corr_udaf;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::expr_fn::{count, count_distinct, max, min, sum};
    use datafusion_functions_aggregate::min_max::max_udaf;
    use datafusion_functions_aggregate::sum::sum_udaf;

    fn max_distinct(expr: Expr) -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            max_udaf(),
            vec![expr],
            true,
            None,
            vec![],
            None,
        ))
    }

    fn corr_distinct(y: Expr, x: Expr) -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            corr_udaf(),
            vec![y, x],
            true,
            None,
            vec![],
            None,
        ))
    }

    fn sum_distinct(expr: Expr) -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![expr],
            true,
            None,
            vec![],
            None,
        ))
    }

    /// An aggregate that leaves
    /// [`AggregateUDFImpl::groups_accumulator_supported_for_types`] at its
    /// default, which is what almost every function in the wild does.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct SilentUdaf {
        signature: Signature,
    }

    impl SilentUdaf {
        fn new() -> Self {
            Self {
                signature: Signature::any(1, Volatility::Immutable),
            }
        }
    }

    impl AggregateUDFImpl for SilentUdaf {
        fn name(&self) -> &str {
            "silent"
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::UInt32)
        }

        fn accumulator(
            &self,
            _acc_args: AccumulatorArgs,
        ) -> Result<Box<dyn Accumulator>> {
            unimplemented!("not needed for this test")
        }
    }

    fn silent_distinct(expr: Expr) -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            Arc::new(AggregateUDF::from(SilentUdaf::new())),
            vec![expr],
            true,
            None,
            vec![],
            None,
        ))
    }

    fn count_star() -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            count_udaf(),
            vec![lit(1_i64)],
            false,
            None,
            vec![],
            None,
        ))
    }

    /// `test` with a `Utf8` `b`, the column the distinct aggregate reads.
    fn test_table_scan_utf8_b() -> Result<LogicalPlan> {
        let schema = Schema::new(vec![
            Field::new("a", DataType::UInt32, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::UInt32, false),
        ]);
        table_scan(Some("test"), &schema, None)?.build()
    }

    /// An [`OptimizerConfig`] that resolves functions the way a session does.
    /// The rule needs `count` and `sum` from the registry to rewrite a
    /// non-distinct `count`.
    #[derive(Debug)]
    struct RegistryOptimizerContext {
        inner: OptimizerContext,
        registry: MemoryFunctionRegistry,
    }

    impl RegistryOptimizerContext {
        fn new() -> Self {
            let mut registry = MemoryFunctionRegistry::new();
            registry.register_udaf(count_udaf()).unwrap();
            registry.register_udaf(sum_udaf()).unwrap();
            registry
                .register_udf(datafusion_functions::core::coalesce())
                .unwrap();
            Self {
                inner: OptimizerContext::new(),
                registry,
            }
        }
    }

    impl OptimizerConfig for RegistryOptimizerContext {
        fn query_execution_start_time(&self) -> Option<DateTime<Utc>> {
            self.inner.query_execution_start_time()
        }

        fn alias_generator(&self) -> &Arc<AliasGenerator> {
            self.inner.alias_generator()
        }

        fn options(&self) -> Arc<ConfigOptions> {
            self.inner.options()
        }

        fn function_registry(&self) -> Option<&dyn FunctionRegistry> {
            Some(&self.registry)
        }
    }

    /// The plan the rule makes of `plan`, with the rewrite enabled or not
    /// and with the functions that add up counts or without.
    fn optimized(
        plan: LogicalPlan,
        enabled: bool,
        sum_of_counts: bool,
    ) -> Result<String> {
        let mut options = ConfigOptions::new();
        options.optimizer.enable_single_distinct_to_group_by = enabled;
        let context = OptimizerContext::new_with_config_options(Arc::new(options));
        let rule = match sum_of_counts {
            true => SingleDistinctToGroupBy::new()
                .with_sum_of_counts(sum_udaf(), datafusion_functions::core::coalesce()),
            false => SingleDistinctToGroupBy::new(),
        };
        let optimizer = Optimizer::with_rules(vec![Arc::new(rule)]);
        let optimized = optimizer.optimize(plan, &context, |_, _| {})?;
        Ok(optimized.display_indent_schema().to_string())
    }

    macro_rules! assert_optimized_plan_equal {
        (
            $plan:expr,
            @ $expected:literal $(,)?
        ) => {{
            let rule: Arc<dyn crate::OptimizerRule + Send + Sync> =
                Arc::new(SingleDistinctToGroupBy::new());
            let optimizer = Optimizer::with_rules(vec![rule]);
            let optimized_plan = optimizer
                .optimize($plan, &RegistryOptimizerContext::new(), |_, _| {})
                .expect("failed to optimize plan");
            insta::assert_snapshot!(optimized_plan.display_indent_schema(), @ $expected);

            Ok::<(), DataFusionError>(())
        }};
    }

    #[test]
    fn not_exist_distinct() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(Vec::<Expr>::new(), vec![max(col("b"))])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[]], aggr=[[max(test.b)]] [max(test.b):UInt32;N]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn single_distinct() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(Vec::<Expr>::new(), vec![count_distinct(col("b"))])?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: count(alias1) AS count(DISTINCT test.b) [count(DISTINCT test.b):Int64]
          Aggregate: groupBy=[[]], aggr=[[count(alias1)]] [count(alias1):Int64]
            Aggregate: groupBy=[[test.b AS alias1]], aggr=[[]] [alias1:UInt32]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn single_distinct_and_grouping_set() -> Result<()> {
        let table_scan = test_table_scan()?;

        let grouping_set = Expr::GroupingSet(GroupingSet::GroupingSets(vec![
            vec![col("a")],
            vec![col("b")],
        ]));

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![grouping_set], vec![count_distinct(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, test.b, CAST(CAST(__grouping_id AS UInt64) >> UInt64(2) & UInt64(1) << UInt64(1) | CAST(__grouping_id AS UInt64) >> UInt64(0) & UInt64(1) << UInt64(0) AS UInt8) AS __grouping_id, count(alias1) AS count(DISTINCT test.c) [a:UInt32;N, b:UInt32;N, __grouping_id:UInt8, count(DISTINCT test.c):Int64]
          Aggregate: groupBy=[[test.a, test.b, __grouping_id]], aggr=[[count(alias1)]] [a:UInt32;N, b:UInt32;N, __grouping_id:UInt8, count(alias1):Int64]
            Aggregate: groupBy=[[GROUPING SETS ((test.a, test.c AS alias1), (test.b, test.c AS alias1))]], aggr=[[]] [a:UInt32;N, alias1:UInt32;N, b:UInt32;N, __grouping_id:UInt8]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn single_distinct_and_cube() -> Result<()> {
        let table_scan = test_table_scan()?;

        let grouping_set = Expr::GroupingSet(GroupingSet::Cube(vec![col("a"), col("b")]));

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![grouping_set], vec![count_distinct(col("c"))])?
            .build()?;

        // The grand total of the empty set is the sum of no inner rows.
        insta::assert_snapshot!(
            optimized(plan, true, true)?,
            @"
        Projection: test.a, test.b, CAST(coalesce(CAST(inner_grouping_id AS UInt64) >> UInt64(1) & UInt64(1) << UInt64(1) | CAST(inner_grouping_id AS UInt64) >> UInt64(0) & UInt64(1) << UInt64(0), UInt64(3)) AS UInt8) AS __grouping_id, count(alias1) AS count(DISTINCT test.c) [a:UInt32;N, b:UInt32;N, __grouping_id:UInt8, count(DISTINCT test.c):Int64]
          Filter: inner_grouping_id IS NOT NULL OR sum(Int64(1)) IS NULL [a:UInt32;N, b:UInt32;N, inner_grouping_id:UInt8;N, __grouping_id:UInt8, count(alias1):Int64, sum(Int64(1)):Int64;N]
            Aggregate: groupBy=[[GROUPING SETS ((test.a, test.b, __grouping_id AS inner_grouping_id), ())]], aggr=[[count(alias1), sum(Int64(1))]] [a:UInt32;N, b:UInt32;N, inner_grouping_id:UInt8;N, __grouping_id:UInt8, count(alias1):Int64, sum(Int64(1)):Int64;N]
              Aggregate: groupBy=[[GROUPING SETS ((test.c AS alias1), (test.a, test.c AS alias1), (test.b, test.c AS alias1), (test.a, test.b, test.c AS alias1))]], aggr=[[]] [alias1:UInt32;N, a:UInt32;N, b:UInt32;N, __grouping_id:UInt8]
                TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn single_distinct_and_rollup() -> Result<()> {
        let table_scan = test_table_scan()?;

        let grouping_set =
            Expr::GroupingSet(GroupingSet::Rollup(vec![col("a"), col("b")]));

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![grouping_set], vec![count_distinct(col("c"))])?
            .build()?;

        // The grand total of the empty set is the sum of no inner rows.
        insta::assert_snapshot!(
            optimized(plan, true, true)?,
            @"
        Projection: test.a, test.b, CAST(coalesce(CAST(inner_grouping_id AS UInt64) >> UInt64(1) & UInt64(1) << UInt64(1) | CAST(inner_grouping_id AS UInt64) >> UInt64(0) & UInt64(1) << UInt64(0), UInt64(3)) AS UInt8) AS __grouping_id, count(alias1) AS count(DISTINCT test.c) [a:UInt32;N, b:UInt32;N, __grouping_id:UInt8, count(DISTINCT test.c):Int64]
          Filter: inner_grouping_id IS NOT NULL OR sum(Int64(1)) IS NULL [a:UInt32;N, b:UInt32;N, inner_grouping_id:UInt8;N, __grouping_id:UInt8, count(alias1):Int64, sum(Int64(1)):Int64;N]
            Aggregate: groupBy=[[GROUPING SETS ((test.a, test.b, __grouping_id AS inner_grouping_id), ())]], aggr=[[count(alias1), sum(Int64(1))]] [a:UInt32;N, b:UInt32;N, inner_grouping_id:UInt8;N, __grouping_id:UInt8, count(alias1):Int64, sum(Int64(1)):Int64;N]
              Aggregate: groupBy=[[GROUPING SETS ((test.c AS alias1), (test.a, test.c AS alias1), (test.a, test.b, test.c AS alias1))]], aggr=[[]] [alias1:UInt32;N, a:UInt32;N, b:UInt32;N, __grouping_id:UInt8]
                TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn grouping_sets_with_a_grand_total_need_a_sum_of_counts() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                vec![Expr::GroupingSet(GroupingSet::Rollup(vec![col("a")]))],
                vec![count_distinct(col("c"))],
            )?
            .build()?;
        let kept = plan.display_indent_schema().to_string();
        assert_eq!(optimized(plan, true, false)?, kept);
        Ok(())
    }

    #[test]
    fn counts_beside_a_distinct_count_under_rollup() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                vec![Expr::GroupingSet(GroupingSet::Rollup(vec![
                    col("a"),
                    col("b"),
                ]))],
                vec![count_distinct(col("c")), count(lit(1i64))],
            )?
            .build()?;
        insta::assert_snapshot!(
            optimized(plan, true, true)?,
            @"
        Projection: test.a, test.b, CAST(coalesce(CAST(inner_grouping_id AS UInt64) >> UInt64(1) & UInt64(1) << UInt64(1) | CAST(inner_grouping_id AS UInt64) >> UInt64(0) & UInt64(1) << UInt64(0), UInt64(3)) AS UInt8) AS __grouping_id, count(alias1) AS count(DISTINCT test.c), coalesce(sum(alias2), Int64(0)) AS count(Int64(1)) [a:UInt32;N, b:UInt32;N, __grouping_id:UInt8, count(DISTINCT test.c):Int64, count(Int64(1)):Int64]
          Filter: inner_grouping_id IS NOT NULL OR sum(Int64(1)) IS NULL [a:UInt32;N, b:UInt32;N, inner_grouping_id:UInt8;N, __grouping_id:UInt8, count(alias1):Int64, sum(alias2):Int64;N, sum(Int64(1)):Int64;N]
            Aggregate: groupBy=[[GROUPING SETS ((test.a, test.b, __grouping_id AS inner_grouping_id), ())]], aggr=[[count(alias1), sum(alias2), sum(Int64(1))]] [a:UInt32;N, b:UInt32;N, inner_grouping_id:UInt8;N, __grouping_id:UInt8, count(alias1):Int64, sum(alias2):Int64;N, sum(Int64(1)):Int64;N]
              Aggregate: groupBy=[[GROUPING SETS ((test.c AS alias1), (test.a, test.c AS alias1), (test.a, test.b, test.c AS alias1))]], aggr=[[count(Int64(1)) AS alias2]] [alias1:UInt32;N, a:UInt32;N, b:UInt32;N, __grouping_id:UInt8, alias2:Int64]
                TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn aliased_aggregates_keep_their_names() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                vec![col("a")],
                vec![
                    count_distinct(col("c")).alias("values"),
                    count(lit(1i64)),
                    count(lit(1i64)).alias("input_rows"),
                ],
            )?
            .build()?;
        insta::assert_snapshot!(
            optimized(plan, true, true)?,
            @"
        Projection: test.a, values AS values, coalesce(sum(alias2), Int64(0)) AS count(Int64(1)), coalesce(input_rows, Int64(0)) AS input_rows [a:UInt32, values:Int64, count(Int64(1)):Int64, input_rows:Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1) AS values, sum(alias2), sum(alias3) AS input_rows]] [a:UInt32, values:Int64, sum(alias2):Int64;N, input_rows:Int64;N]
            Aggregate: groupBy=[[test.a, test.c AS alias1]], aggr=[[count(Int64(1)) AS alias2, count(Int64(1)) AS alias3]] [a:UInt32, alias1:UInt32, alias2:Int64, alias3:Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn equal_distinct_aggregates_keep_their_aliases() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                vec![col("a")],
                vec![
                    count_distinct(col("c")).alias("x"),
                    count_distinct(col("c")).alias("y"),
                ],
            )?
            .build()?;
        insta::assert_snapshot!(
            optimized(plan, true, true)?,
            @"
        Projection: test.a, x AS x, y AS y [a:UInt32, x:Int64, y:Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1) AS x, count(alias1) AS y]] [a:UInt32, x:Int64, y:Int64]
            Aggregate: groupBy=[[test.a, test.c AS alias1]], aggr=[[]] [a:UInt32, alias1:UInt32]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn single_distinct_expr() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(Vec::<Expr>::new(), vec![count_distinct(lit(2) * col("b"))])?
            .build()?;

        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: count(alias1) AS count(DISTINCT Int32(2) * test.b) [count(DISTINCT Int32(2) * test.b):Int64]
          Aggregate: groupBy=[[]], aggr=[[count(alias1)]] [count(alias1):Int64]
            Aggregate: groupBy=[[Int32(2) * test.b AS alias1]], aggr=[[]] [alias1:Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn single_distinct_and_groupby() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("a")], vec![count_distinct(col("b"))])?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, count(alias1) AS count(DISTINCT test.b) [a:UInt32, count(DISTINCT test.b):Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1)]] [a:UInt32, count(alias1):Int64]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[]] [a:UInt32, alias1:UInt32]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn two_distinct_and_groupby() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![count_distinct(col("b")), count_distinct(col("c"))],
            )?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.a]], aggr=[[count(DISTINCT test.b), count(DISTINCT test.c)]] [a:UInt32, count(DISTINCT test.b):Int64, count(DISTINCT test.c):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn single_distinct_repeated_arg_and_groupby() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("a")], vec![corr_distinct(col("b"), col("b"))])?
            .build()?;

        // Should work: the call takes the distinct argument twice, so it keeps
        // both arguments after the rewrite.
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, corr(alias1,alias1) AS corr(DISTINCT test.b,test.b) [a:UInt32, corr(DISTINCT test.b,test.b):Float64;N]
          Aggregate: groupBy=[[test.a]], aggr=[[corr(alias1, alias1)]] [a:UInt32, corr(alias1,alias1):Float64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[]] [a:UInt32, alias1:UInt32]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn single_distinct_two_args_and_groupby() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("a")], vec![corr_distinct(col("b"), col("c"))])?
            .build()?;

        // Do nothing: the arguments are different expressions, so there is no
        // single field to group by.
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.a]], aggr=[[corr(DISTINCT test.b, test.c)]] [a:UInt32, corr(DISTINCT test.b,test.c):Float64;N]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn one_field_two_distinct_and_groupby() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![count_distinct(col("b")), max_distinct(col("b"))],
            )?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, count(alias1) AS count(DISTINCT test.b), max(alias1) AS max(DISTINCT test.b) [a:UInt32, count(DISTINCT test.b):Int64, max(DISTINCT test.b):UInt32;N]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1), max(alias1)]] [a:UInt32, count(alias1):Int64, max(alias1):UInt32;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[]] [a:UInt32, alias1:UInt32]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_and_common() -> Result<()> {
        let table_scan = test_table_scan_utf8_b()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![count_distinct(col("b")), count(col("c"))],
            )?
            .build()?;

        // Should work: the non-distinct count becomes a sum of the counts the
        // inner group-by produces per (test.a, test.b) pair
        assert_optimized_plan_equal!(
            plan,
            @"
        Projection: test.a, count(alias1) AS count(DISTINCT test.b), coalesce(sum(alias2), Int64(0)) AS count(test.c) [a:UInt32, count(DISTINCT test.b):Int64, count(test.c):Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1), sum(alias2)]] [a:UInt32, count(alias1):Int64, sum(alias2):Int64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[count(test.c) AS alias2]] [a:UInt32, alias1:Utf8, alias2:Int64]
              TableScan: test [a:UInt32, b:Utf8, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_and_count_over_a_natively_supported_type() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![count_distinct(col("b")), count(col("c"))],
            )?
            .build()?;

        // Should work: the rewrite does not depend on whether the distinct
        // aggregate has a `GroupsAccumulator` for its type; the inner group-by
        // shares the distinct values out over all partitions
        assert_optimized_plan_equal!(
            plan,
            @"
        Projection: test.a, count(alias1) AS count(DISTINCT test.b), coalesce(sum(alias2), Int64(0)) AS count(test.c) [a:UInt32, count(DISTINCT test.b):Int64, count(test.c):Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1), sum(alias2)]] [a:UInt32, count(alias1):Int64, sum(alias2):Int64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[count(test.c) AS alias2]] [a:UInt32, alias1:UInt32, alias2:Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_over_a_natively_supported_type_without_a_count() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![count_distinct(col("b")), sum(col("c"))],
            )?
            .build()?;

        // Should work: a plan that qualifies through `sum`, `min` or `max` is
        // rewritten whatever the distinct argument's type
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, count(alias1) AS count(DISTINCT test.b), sum(alias2) AS sum(test.c) [a:UInt32, count(DISTINCT test.b):Int64, sum(test.c):UInt64;N]
          Aggregate: groupBy=[[test.a]], aggr=[[count(alias1), sum(alias2)]] [a:UInt32, count(alias1):Int64, sum(alias2):UInt64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[sum(test.c) AS alias2]] [a:UInt32, alias1:UInt32, alias2:UInt64;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_over_a_function_with_no_opinion_and_count() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![silent_distinct(col("b")), count(col("c"))],
            )?
            .build()?;

        // Should work: `silent` leaves `groups_accumulator_supported_for_types`
        // at its default, which the rewrite does not consult
        assert_optimized_plan_equal!(
            plan,
            @"
        Projection: test.a, silent(alias1) AS silent(DISTINCT test.b), coalesce(sum(alias2), Int64(0)) AS count(test.c) [a:UInt32, silent(DISTINCT test.b):UInt32;N, count(test.c):Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[silent(alias1), sum(alias2)]] [a:UInt32, silent(alias1):UInt32;N, sum(alias2):Int64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[count(test.c) AS alias2]] [a:UInt32, alias1:UInt32, alias2:Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_sum_and_count() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![sum_distinct(col("b")), count(col("c"))],
            )?
            .build()?;

        // Should work: a distinct `sum` beside a `count`
        assert_optimized_plan_equal!(
            plan,
            @"
        Projection: test.a, sum(alias1) AS sum(DISTINCT test.b), coalesce(sum(alias2), Int64(0)) AS count(test.c) [a:UInt32, sum(DISTINCT test.b):UInt64;N, count(test.c):Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[sum(alias1), sum(alias2)]] [a:UInt32, sum(alias1):UInt64;N, sum(alias2):Int64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[count(test.c) AS alias2]] [a:UInt32, alias1:UInt32, alias2:Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn group_by_with_expr() -> Result<()> {
        let table_scan = test_table_scan().unwrap();

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("a") + lit(1)], vec![count_distinct(col("c"))])?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: group_alias_0 AS test.a + Int32(1), count(alias1) AS count(DISTINCT test.c) [test.a + Int32(1):Int64, count(DISTINCT test.c):Int64]
          Aggregate: groupBy=[[group_alias_0]], aggr=[[count(alias1)]] [group_alias_0:Int64, count(alias1):Int64]
            Aggregate: groupBy=[[test.a + Int32(1) AS group_alias_0, test.c AS alias1]], aggr=[[]] [group_alias_0:Int64, alias1:UInt32]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn two_distinct_and_one_common() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![
                    sum(col("c")),
                    count_distinct(col("b")),
                    max_distinct(col("b")),
                ],
            )?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, sum(alias2) AS sum(test.c), count(alias1) AS count(DISTINCT test.b), max(alias1) AS max(DISTINCT test.b) [a:UInt32, sum(test.c):UInt64;N, count(DISTINCT test.b):Int64, max(DISTINCT test.b):UInt32;N]
          Aggregate: groupBy=[[test.a]], aggr=[[sum(alias2), count(alias1), max(alias1)]] [a:UInt32, sum(alias2):UInt64;N, count(alias1):Int64, max(alias1):UInt32;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[sum(test.c) AS alias2]] [a:UInt32, alias1:UInt32, alias2:UInt64;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn one_distinct_and_two_common() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![sum(col("c")), max(col("c")), count_distinct(col("b"))],
            )?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.a, sum(alias2) AS sum(test.c), max(alias3) AS max(test.c), count(alias1) AS count(DISTINCT test.b) [a:UInt32, sum(test.c):UInt64;N, max(test.c):UInt32;N, count(DISTINCT test.b):Int64]
          Aggregate: groupBy=[[test.a]], aggr=[[sum(alias2), max(alias3), count(alias1)]] [a:UInt32, sum(alias2):UInt64;N, max(alias3):UInt32;N, count(alias1):Int64]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[sum(test.c) AS alias2, max(test.c) AS alias3]] [a:UInt32, alias1:UInt32, alias2:UInt64;N, alias3:UInt32;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn one_distinct_and_one_common() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("c")],
                vec![min(col("a")), count_distinct(col("b"))],
            )?
            .build()?;

        // Should work
        assert_optimized_plan_equal!(
            plan,
            @r"
        Projection: test.c, min(alias2) AS min(test.a), count(alias1) AS count(DISTINCT test.b) [c:UInt32, min(test.a):UInt32;N, count(DISTINCT test.b):Int64]
          Aggregate: groupBy=[[test.c]], aggr=[[min(alias2), count(alias1)]] [c:UInt32, min(alias2):UInt32;N, count(alias1):Int64]
            Aggregate: groupBy=[[test.c, test.b AS alias1]], aggr=[[min(test.a) AS alias2]] [c:UInt32, alias1:UInt32, alias2:UInt32;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn common_with_filter() -> Result<()> {
        let table_scan = test_table_scan()?;

        // sum(a) FILTER (WHERE a > 5)
        let expr = Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![col("a")],
            false,
            Some(Box::new(col("a").gt(lit(5)))),
            vec![],
            None,
        ));
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![expr, count_distinct(col("b"))])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[sum(test.a) FILTER (WHERE test.a > Int32(5)), count(DISTINCT test.b)]] [c:UInt32, sum(test.a) FILTER (WHERE test.a > Int32(5)):UInt64;N, count(DISTINCT test.b):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_with_filter() -> Result<()> {
        let table_scan = test_table_scan()?;

        // count(DISTINCT a) FILTER (WHERE a > 5)
        let expr = count_udaf()
            .call(vec![col("a")])
            .distinct()
            .filter(col("a").gt(lit(5)))
            .build()?;
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![sum(col("a")), expr])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[sum(test.a), count(DISTINCT test.a) FILTER (WHERE test.a > Int32(5))]] [c:UInt32, sum(test.a):UInt64;N, count(DISTINCT test.a) FILTER (WHERE test.a > Int32(5)):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn common_with_order_by() -> Result<()> {
        let table_scan = test_table_scan()?;

        // SUM(a ORDER BY a)
        let expr = Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![col("a")],
            false,
            None,
            vec![col("a").sort(true, false)],
            None,
        ));
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![expr, count_distinct(col("b"))])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[sum(test.a) ORDER BY [test.a ASC NULLS LAST], count(DISTINCT test.b)]] [c:UInt32, sum(test.a) ORDER BY [test.a ASC NULLS LAST]:UInt64;N, count(DISTINCT test.b):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn distinct_with_order_by() -> Result<()> {
        let table_scan = test_table_scan()?;

        // count(DISTINCT a ORDER BY a)
        let expr = count_udaf()
            .call(vec![col("a")])
            .distinct()
            .order_by(vec![col("a").sort(true, false)])
            .build()?;
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![sum(col("a")), expr])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[sum(test.a), count(DISTINCT test.a) ORDER BY [test.a ASC NULLS LAST]]] [c:UInt32, sum(test.a):UInt64;N, count(DISTINCT test.a) ORDER BY [test.a ASC NULLS LAST]:Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn aggregate_with_filter_and_order_by() -> Result<()> {
        let table_scan = test_table_scan()?;

        // count(DISTINCT a ORDER BY a) FILTER (WHERE a > 5)
        let expr = count_udaf()
            .call(vec![col("a")])
            .distinct()
            .filter(col("a").gt(lit(5)))
            .order_by(vec![col("a").sort(true, false)])
            .build()?;
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![sum(col("a")), expr])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[sum(test.a), count(DISTINCT test.a) FILTER (WHERE test.a > Int32(5)) ORDER BY [test.a ASC NULLS LAST]]] [c:UInt32, sum(test.a):UInt64;N, count(DISTINCT test.a) FILTER (WHERE test.a > Int32(5)) ORDER BY [test.a ASC NULLS LAST]:Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn count_star_and_distinct_without_groupby() -> Result<()> {
        let table_scan = test_table_scan_utf8_b()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                Vec::<Expr>::new(),
                vec![count_star(), count_distinct(col("b"))],
            )?
            .build()?;

        // Should work. Without a group by the outer aggregate sees no rows at
        // all for an empty input, so the projection has to turn the NULL that
        // `sum` reports there back into the 0 `count` reports.
        assert_optimized_plan_equal!(
            plan,
            @"
        Projection: coalesce(sum(alias2), Int64(0)) AS count(Int64(1)), count(alias1) AS count(DISTINCT test.b) [count(Int64(1)):Int64, count(DISTINCT test.b):Int64]
          Aggregate: groupBy=[[]], aggr=[[sum(alias2), count(alias1)]] [sum(alias2):Int64;N, count(alias1):Int64]
            Aggregate: groupBy=[[test.b AS alias1]], aggr=[[count(Int64(1)) AS alias2]] [alias1:Utf8, alias2:Int64]
              TableScan: test [a:UInt32, b:Utf8, c:UInt32]
        "
        )
    }

    #[test]
    fn count_star_min_max_sum_and_distinct_with_groupby() -> Result<()> {
        let table_scan = test_table_scan_utf8_b()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                vec![col("a")],
                vec![
                    count_star(),
                    count_distinct(col("b")),
                    min(col("c")),
                    max(col("c")),
                    sum(col("c")),
                ],
            )?
            .build()?;

        // Should work: this is the shape a `count(*)` alongside a
        // `count(DISTINCT ..)`, a min, a max and a sum produces
        assert_optimized_plan_equal!(
            plan,
            @"
        Projection: test.a, coalesce(sum(alias2), Int64(0)) AS count(Int64(1)), count(alias1) AS count(DISTINCT test.b), min(alias3) AS min(test.c), max(alias4) AS max(test.c), sum(alias5) AS sum(test.c) [a:UInt32, count(Int64(1)):Int64, count(DISTINCT test.b):Int64, min(test.c):UInt32;N, max(test.c):UInt32;N, sum(test.c):UInt64;N]
          Aggregate: groupBy=[[test.a]], aggr=[[sum(alias2), count(alias1), min(alias3), max(alias4), sum(alias5)]] [a:UInt32, sum(alias2):Int64;N, count(alias1):Int64, min(alias3):UInt32;N, max(alias4):UInt32;N, sum(alias5):UInt64;N]
            Aggregate: groupBy=[[test.a, test.b AS alias1]], aggr=[[count(Int64(1)) AS alias2, min(test.c) AS alias3, max(test.c) AS alias4, sum(test.c) AS alias5]] [a:UInt32, alias1:Utf8, alias2:Int64, alias3:UInt32;N, alias4:UInt32;N, alias5:UInt64;N]
              TableScan: test [a:UInt32, b:Utf8, c:UInt32]
        "
        )
    }

    #[test]
    fn count_with_filter_is_not_rewritten() -> Result<()> {
        let table_scan = test_table_scan()?;

        // count(a) FILTER (WHERE a > 5)
        let expr = count_udaf()
            .call(vec![col("a")])
            .filter(col("a").gt(lit(5)))
            .build()?;
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![expr, count_distinct(col("b"))])?
            .build()?;

        // Do nothing: the filter would have to be applied per input row, but
        // the inner aggregate has already collapsed them
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[count(test.a) FILTER (WHERE test.a > Int32(5)), count(DISTINCT test.b)]] [c:UInt32, count(test.a) FILTER (WHERE test.a > Int32(5)):Int64, count(DISTINCT test.b):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn count_with_order_by_is_not_rewritten() -> Result<()> {
        let table_scan = test_table_scan()?;

        // count(a ORDER BY a)
        let expr = count_udaf()
            .call(vec![col("a")])
            .order_by(vec![col("a").sort(true, false)])
            .build()?;
        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("c")], vec![expr, count_distinct(col("b"))])?
            .build()?;

        // Do nothing
        assert_optimized_plan_equal!(
            plan,
            @r"
        Aggregate: groupBy=[[test.c]], aggr=[[count(test.a) ORDER BY [test.a ASC NULLS LAST], count(DISTINCT test.b)]] [c:UInt32, count(test.a) ORDER BY [test.a ASC NULLS LAST]:Int64, count(DISTINCT test.b):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        )
    }

    #[test]
    fn count_without_function_registry_is_not_rewritten() -> Result<()> {
        let table_scan = test_table_scan()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(vec![col("a")], vec![count_star(), count_distinct(col("b"))])?
            .build()?;

        // Do nothing: without a registry the rule cannot resolve the `sum` the
        // outer phase needs
        let rule: Arc<dyn OptimizerRule + Send + Sync> =
            Arc::new(SingleDistinctToGroupBy::new());
        assert_optimized_plan_eq_display_indent_snapshot!(
            rule,
            plan,
            @r"
        Aggregate: groupBy=[[test.a]], aggr=[[count(Int64(1)), count(DISTINCT test.b)]] [a:UInt32, count(Int64(1)):Int64, count(DISTINCT test.b):Int64]
          TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        ",
        )
    }

    #[test]
    fn sum_decimal_with_distinct_preserves_declared_type() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("d", DataType::Decimal128(5, 2), false),
            Field::new("x", DataType::Int32, false),
        ]);
        let table_scan = table_scan(Some("test"), &schema, None)?.build()?;

        let plan = LogicalPlanBuilder::from(table_scan)
            .aggregate(
                Vec::<Expr>::new(),
                vec![sum(col("d")), count_distinct(col("x"))],
            )?
            .build()?;

        let rule: Arc<dyn OptimizerRule + Send + Sync> =
            Arc::new(SingleDistinctToGroupBy::new());
        let optimizer = Optimizer::with_rules(vec![rule]);
        let optimized_plan = optimizer
            .optimize(plan.clone(), &RegistryOptimizerContext::new(), |_, _| {})
            .expect("failed to optimize plan");

        assert_eq!(plan.schema().as_ref(), optimized_plan.schema().as_ref());
        Ok(())
    }

    /// The aggregates of the next tests, by `c`: a distinct count beside
    /// counts and a maximum.
    fn counts_beside_distinct_count(group: bool) -> Result<LogicalPlan> {
        let group_expr = if group { vec![col("c")] } else { vec![] };
        LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                group_expr,
                vec![
                    count(lit(1i64)),
                    count_distinct(col("b")),
                    count(col("a")),
                    max(col("a")),
                ],
            )?
            .build()
    }

    #[test]
    fn counts_beside_a_distinct_count_add_up_inner_counts() -> Result<()> {
        // The counts stay non-null 64-bit integers.
        insta::assert_snapshot!(
            optimized(counts_beside_distinct_count(true)?, true, true)?,
            @r"
        Projection: test.c, coalesce(sum(alias2), Int64(0)) AS count(Int64(1)), count(alias1) AS count(DISTINCT test.b), coalesce(sum(alias3), Int64(0)) AS count(test.a), max(alias4) AS max(test.a) [c:UInt32, count(Int64(1)):Int64, count(DISTINCT test.b):Int64, count(test.a):Int64, max(test.a):UInt32;N]
          Aggregate: groupBy=[[test.c]], aggr=[[sum(alias2), count(alias1), sum(alias3), max(alias4)]] [c:UInt32, sum(alias2):Int64;N, count(alias1):Int64, sum(alias3):Int64;N, max(alias4):UInt32;N]
            Aggregate: groupBy=[[test.c, test.b AS alias1]], aggr=[[count(Int64(1)) AS alias2, count(test.a) AS alias3, max(test.a) AS alias4]] [c:UInt32, alias1:UInt32, alias2:Int64, alias3:Int64, alias4:UInt32;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn counts_without_group_keys_are_zero_over_no_rows() -> Result<()> {
        // Over no rows the outer sums are NULL and the counts 0.
        insta::assert_snapshot!(
            optimized(counts_beside_distinct_count(false)?, true, true)?,
            @r"
        Projection: coalesce(sum(alias2), Int64(0)) AS count(Int64(1)), count(alias1) AS count(DISTINCT test.b), coalesce(sum(alias3), Int64(0)) AS count(test.a), max(alias4) AS max(test.a) [count(Int64(1)):Int64, count(DISTINCT test.b):Int64, count(test.a):Int64, max(test.a):UInt32;N]
          Aggregate: groupBy=[[]], aggr=[[sum(alias2), count(alias1), sum(alias3), max(alias4)]] [sum(alias2):Int64;N, count(alias1):Int64, sum(alias3):Int64;N, max(alias4):UInt32;N]
            Aggregate: groupBy=[[test.b AS alias1]], aggr=[[count(Int64(1)) AS alias2, count(test.a) AS alias3, max(test.a) AS alias4]] [alias1:UInt32, alias2:Int64, alias3:Int64, alias4:UInt32;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
        "
        );
        Ok(())
    }

    #[test]
    fn counts_are_kept_without_a_sum_of_counts() -> Result<()> {
        let plan = counts_beside_distinct_count(true)?;
        let kept = plan.display_indent_schema().to_string();
        assert_eq!(optimized(plan, true, false)?, kept);
        Ok(())
    }

    #[test]
    fn the_setting_keeps_aggregates_as_written() -> Result<()> {
        for (group, aggregates) in [
            (true, vec![count_distinct(col("b"))]),
            (false, vec![count_distinct(col("b"))]),
            (
                true,
                vec![count_distinct(col("b")), max(col("a")), sum(col("a"))],
            ),
            (true, vec![count_distinct(col("b")), count(col("a"))]),
            (true, vec![sum_distinct(col("b"))]),
        ] {
            let group_expr = if group { vec![col("c")] } else { vec![] };
            let plan = LogicalPlanBuilder::from(test_table_scan()?)
                .aggregate(group_expr, aggregates)?
                .build()?;
            let kept = plan.display_indent_schema().to_string();
            assert_eq!(optimized(plan.clone(), false, true)?, kept);
            assert_ne!(optimized(plan, true, true)?, kept);
        }
        Ok(())
    }

    #[test]
    fn other_aggregates_keep_states_that_the_outer_aggregate_merges() -> Result<()> {
        use datafusion_functions_aggregate::expr_fn::{avg, first_value, stddev};
        let aggregate = |aggregates: Vec<Expr>| {
            LogicalPlanBuilder::from(test_table_scan()?)
                .aggregate(vec![col("c")], aggregates)?
                .build()
        };
        let rule = || SingleDistinctToGroupBy::new().with_merged_states(true);
        let optimize = |rule: SingleDistinctToGroupBy, plan: LogicalPlan| {
            Optimizer::with_rules(vec![Arc::new(rule)]).optimize(
                plan,
                &OptimizerContext::new(),
                |_, _| {},
            )
        };
        let plan = aggregate(vec![
            count_distinct(col("b")),
            avg(col("a")),
            stddev(col("a")),
            max(col("a")),
        ])?;
        let optimized = optimize(rule(), plan.clone())?;
        // The names, types and nullability of the plan as written.
        assert_eq!(plan.schema().fields(), optimized.schema().fields());
        insta::assert_snapshot!(optimized.display_indent(), @r"
        Projection: test.c, count(alias1) AS count(DISTINCT test.b), merge(avg)(alias2) AS avg(test.a), merge(stddev)(alias3) AS stddev(test.a), max(alias4) AS max(test.a)
          Aggregate: groupBy=[[test.c]], aggr=[[count(alias1), merge(avg)(alias2), merge(stddev)(alias3), max(alias4)]]
            Aggregate: groupBy=[[test.c, test.b AS alias1]], aggr=[[state(avg)(test.a) AS alias2, state(stddev)(test.a) AS alias3, max(test.a) AS alias4]]
              TableScan: test
        ");
        // Not without the option, and not what depends on the order of its
        // rows or takes a literal.
        let kept = plan.display_indent().to_string();
        assert_eq!(
            optimize(SingleDistinctToGroupBy::new(), plan)?
                .display_indent()
                .to_string(),
            kept
        );
        for other in [
            first_value(col("a"), vec![]),
            datafusion_functions_aggregate::expr_fn::approx_percentile_cont(
                col("a").sort(true, false),
                lit(0.5),
                None,
            ),
        ] {
            let plan = aggregate(vec![count_distinct(col("b")), other])?;
            let kept = plan.display_indent().to_string();
            assert_eq!(optimize(rule(), plan)?.display_indent().to_string(), kept);
        }
        Ok(())
    }
}
