// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`WindowTopN`] optimizer rule for per-partition top-K window queries.
//!
//! Detects queries of the form:
//!
//! ```sql
//! SELECT * FROM (
//!     SELECT *, ROW_NUMBER() OVER (PARTITION BY pk ORDER BY val) as rn
//!     FROM t
//! ) WHERE rn <= K;
//! ```
//!
//! or with `RANK()` / `DENSE_RANK()` in place of `ROW_NUMBER()`:
//!
//! ```sql
//! SELECT * FROM (
//!     SELECT *, RANK() OVER (PARTITION BY pk ORDER BY val) as rk
//!     FROM t
//! ) WHERE rk <= K;
//! ```
//!
//! And replaces the `FilterExec → BoundedWindowAggExec` pipeline with
//! `PartitionedTopKExec(fetch=K)`, removing the `FilterExec`. When the window
//! node holds a single ranking expression the operator emits that expression's
//! column itself and the `BoundedWindowAggExec` is removed too; with two or
//! more it is kept above the operator to compute its columns.
//!
//! The appropriate [`WindowFnKind`] is forwarded to `PartitionedTopKExec`.
//! `RANK` and `DENSE_RANK` require a non-empty `ORDER BY` clause (otherwise
//! all rows tie at rank 1 and the optimization is degenerate).
//!
//! See [`PartitionedTopKExec`] for details on the replacement operator.
//!
//! [`PartitionedTopKExec`]: datafusion_physical_plan::sorts::partitioned_topk::PartitionedTopKExec
//! [`WindowFnKind`]: datafusion_physical_plan::sorts::partitioned_topk::WindowFnKind

use std::sync::Arc;

use crate::PhysicalOptimizerRule;
use arrow::datatypes::DataType;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::Operator;
use datafusion_functions_window::rank::{dense_rank_udwf, rank_udwf};
use datafusion_functions_window::row_number::row_number_udwf;
use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion_physical_expr::window::StandardWindowExpr;
use datafusion_physical_expr::{
    LexOrdering, PhysicalSortExpr, conjunction_opt, split_conjunction,
};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::execution_plan::replace_children_if_necessary;
use datafusion_physical_plan::filter::{FilterExec, FilterExecBuilder};
use datafusion_physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::sorts::partitioned_topk::{
    PartitionedTopKExec, WindowFnKind,
};
use datafusion_physical_plan::windows::{BoundedWindowAggExec, WindowUDFExpr};

/// Physical optimizer rule that converts per-partition `ROW_NUMBER`,
/// `RANK`, and `DENSE_RANK` top-K queries into a more efficient plan
/// using [`PartitionedTopKExec`].
///
/// # Pattern Detected
///
/// ```text
/// FilterExec(<ranking fn output> <= K)
///   [optional ProjectionExec]
///     BoundedWindowAggExec(<ranking fn> PARTITION BY ... ORDER BY ...)
/// ```
///
/// # Replacement
///
/// ```text
/// [optional ProjectionExec]
///   PartitionedTopKExec(fn=<row_number|rank|dense_rank>, partition_keys, order_keys, fetch=K, emit=[<ranking fn> PARTITION BY ... ORDER BY ...])
/// ```
///
/// or, when the window node holds two or more window expressions and so still
/// has columns to compute:
///
/// ```text
/// [optional ProjectionExec]
///   BoundedWindowAggExec(<ranking fns> PARTITION BY ... ORDER BY ...)
///     PartitionedTopKExec(fn=<row_number|rank|dense_rank>, partition_keys, order_keys, fetch=K)
/// ```
///
/// The `FilterExec` is removed entirely, and `PartitionedTopKExec` maintains
/// per-partition top-K state (a heap for `ROW_NUMBER`, a heap plus boundary
/// ties for `RANK`, a K-bounded distinct-ob map for `DENSE_RANK`) instead of
/// sorting the whole dataset. In the first shape it also appends the ranking
/// column, which it can derive from the retained rows as it emits them, so
/// nothing is left for the window node to do and it is removed as well. The
/// column keeps the window expression's name, not the query's alias (`rn`):
/// the alias is applied by the `ProjectionExec` above.
///
/// The bound is removed from the filter. The predicate's other conjuncts, and
/// the filter's projection, stay in a filter (or a projection) above the
/// rewritten plan.
///
/// # Supported Predicates
///
/// Any conjunct of the predicate of these forms:
///
/// - `rn <= K` → fetch = K
/// - `rn < K` → fetch = K - 1
/// - `K >= rn` (flipped) → fetch = K
/// - `K > rn` (flipped) → fetch = K - 1
/// - `rn = 1` or `1 = rn` → fetch = 1
///
/// # When the Rule Fires
///
/// All of the following must be true:
/// - Config flag `enable_window_topn` is `true`
/// - The plan matches `FilterExec → [ProjectionExec] → BoundedWindowAggExec`
///   and the filter has no `fetch`
/// - Every `ProjectionExec` between the filter and the window passes the
///   filtered column through as a bare column, possibly at another position
///   (as when a column the query no longer needs is dropped)
/// - The window function is `ROW_NUMBER`, `RANK`, or `DENSE_RANK`
/// - Every window expression in the `BoundedWindowAggExec` is `ROW_NUMBER`,
///   `RANK`, or `DENSE_RANK` over the same `PARTITION BY` / `ORDER BY`. A
///   sibling that reads pruned rows (e.g. `LEAD`, or an aggregate whose
///   frame is not strictly backward-looking) would be computed over the
///   pruned input and give wrong results.
/// - The window function has a `PARTITION BY` clause (global top-K is
///   already handled by `SortExec` with `fetch`)
/// - At least one `ORDER BY` key survives past the `PARTITION BY` prefix
///   (so the operator has a non-empty ORDER BY). This rejects both a
///   missing `ORDER BY` and one fully covered by the partition prefix
///   such as `PARTITION BY pk ORDER BY pk`; for `RANK` / `DENSE_RANK`
///   such orderings also make every row tie at rank 1 (degenerate).
/// - A conjunct of the filter predicate compares the window output column to
///   an integer literal using `<=`, `<`, `>=`, `>` or `= 1`, and keeps at
///   least one row
///
/// [`PartitionedTopKExec`]: datafusion_physical_plan::sorts::partitioned_topk::PartitionedTopKExec
#[derive(Default, Clone, Debug)]
pub struct WindowTopN;

impl WindowTopN {
    pub fn new() -> Self {
        Self
    }

    /// Attempt to transform a single plan node.
    ///
    /// Returns `Some(new_plan)` if the node matches the
    /// `FilterExec → [ProjectionExec] → BoundedWindowAggExec`
    /// pattern and can be rewritten, or `None` if the node should be
    /// left unchanged.
    fn try_transform(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
        // Step 1: Match FilterExec at the top
        let filter = plan.downcast_ref::<FilterExec>()?;

        // The rewrite replaces the `FilterExec` entirely, so anything it
        // carries beyond the predicate has to be reproduced or declined.
        // `fetch` is applied by `FilterExec::execute` *after* the predicate,
        // and the rewritten plan has nowhere to put it: a
        // `PartitionedTopKExec` bounds rows per partition, which is not the
        // same as a row limit over the filtered output. Declining keeps the
        // rule from silently returning more rows than were asked for.
        //
        // The default rule list runs `LimitPushdown` after this rule, so no
        // plan reaches here with a fetch today. The guard is cheap insurance
        // for pipelines that reorder the two.
        if filter.fetch().is_some() {
            return None;
        }

        // Step 2: Walk through optional ProjectionExec and RepartitionExec to
        // find BoundedWindowAggExec
        let (window_exec, intermediates) = find_window_below(filter.input())?;
        let window_exec_typed = window_exec.downcast_ref::<BoundedWindowAggExec>()?;
        let input_field_count = window_exec_typed.input().schema().fields().len();
        let window_exprs = window_exec_typed.window_expr();

        // Step 3: Find a conjunct of the predicate that bounds a supported
        // window function output column (rn <= K, rn < K, rn = 1, ...). The
        // other conjuncts stay in a filter above the rewritten plan.
        let conjuncts = split_conjunction(filter.predicate());
        let (conjunct_idx, window_expr_idx, limit_n, fn_kind) =
            conjuncts.iter().enumerate().find_map(|(idx, conjunct)| {
                let (col_idx, limit_n) = extract_window_limit(conjunct)?;
                // `col_idx` indexes the filter's input; resolve it to the
                // window's output first, since a projection in between can
                // drop or reorder columns.
                let col_idx = column_index_below(col_idx, &intermediates)?;
                // A filter on an input column is not a window limit
                let window_expr_idx = col_idx.checked_sub(input_field_count)?;
                let fn_kind = supported_window_fn(window_exprs.get(window_expr_idx)?)?;
                Some((idx, window_expr_idx, limit_n, fn_kind))
            })?;

        // A predicate such as `rn < 1` (or the flipped `1 > rn`) yields a fetch of
        // 0. `ROW_NUMBER`/`RANK`/`DENSE_RANK` are always >= 1, so no row can satisfy
        // it and the correct result is empty. `PartitionedTopKExec` requires `k > 0`
        // and would panic on `k = 0`, so bail out here and let the regular
        // `FilterExec` produce the (empty) result instead of rewriting.
        if limit_n == 0 {
            return None;
        }

        // Tail-pruning drops the rows that rank after the retained top-K,
        // and every window expression in this `BoundedWindowAggExec` is
        // then evaluated over the *pruned* input. The rewrite is only valid
        // if each expression's value for a *retained* row is unaffected by
        // the dropped rows. ROW_NUMBER / RANK / DENSE_RANK over the same
        // PARTITION BY / ORDER BY satisfy this — each depends only on rows
        // at or before the current row in that order, all of which are
        // retained. A sibling like `LEAD(x)` reads following (pruned) rows,
        // so at the retained boundary it would resolve to a dropped row and
        // give a wrong result. Bail out unless every window expression is a
        // supported ranking function sharing the matched expression's
        // partition/order keys.
        let matched_expr = &window_exprs[window_expr_idx];
        let all_prune_safe = window_exprs.iter().all(|e| {
            supported_window_fn(e).is_some()
                && e.partition_by() == matched_expr.partition_by()
                && e.order_by() == matched_expr.order_by()
        });
        if !all_prune_safe {
            return None;
        }

        // Step 4: Validate PARTITION BY / ORDER BY and collect sort keys from the window expr
        let partition_by = matched_expr.partition_by();
        let partition_prefix_len = partition_by.len();

        // Without PARTITION BY, this is just a global top-K which
        // SortExec with fetch already handles efficiently.
        if partition_prefix_len == 0 {
            return None;
        }

        // Step 5: Build PartitionedTopKExec from the window's partition/order keys
        let order_by = matched_expr.order_by();
        let expr_iterator = partition_by
            .iter()
            .map(|e| PhysicalSortExpr::new_default(Arc::clone(e)))
            .chain(order_by.iter().cloned());
        let expr = LexOrdering::new(expr_iterator)?;

        // `PartitionedTopKExec` derives its ORDER BY keys from the ordering
        // *beyond* the partition prefix (`expr[partition_prefix_len..]`).
        // That slice is empty in two cases:
        //   * no ORDER BY at all (e.g. `ROW_NUMBER() OVER (PARTITION BY pk)`);
        //   * ORDER BY keys fully covered by the partition prefix (e.g.
        //     `DENSE_RANK() OVER (PARTITION BY pk ORDER BY pk)`, whose
        //     deduplicated ordering is just `[pk]`).
        // With zero order keys the operator panics on execution (it
        // requires at least one), and for RANK / DENSE_RANK every row
        // would tie at rank 1 (a degenerate, unbounded retained set).
        // `order_by()` alone does not catch the second case — it reports
        // `[pk]` even though no order key survives past the partition
        // prefix — so guard on the effective order-key count instead.
        if expr.len() <= partition_prefix_len {
            return None;
        }

        // The operator can emit the ranking column itself, which makes the
        // `BoundedWindowAggExec` above it redundant — see step 6. All three
        // ranking functions are derivable from the retained set as it is
        // emitted (`PartitionedTopKExec` documents how per policy), so the only
        // condition is that there is exactly one window expression: the
        // operator appends a single column, and it has to reproduce the whole
        // of the window node's output schema. With two or more the window node
        // stays and computes them as before.
        let ranking_field = if window_exprs.len() == 1 {
            Some(matched_expr.field().ok()?)
        } else {
            None
        };

        let mut partitioned_topk = PartitionedTopKExec::try_new(
            Arc::clone(window_exec_typed.input()),
            expr,
            partition_prefix_len,
            limit_n,
            fn_kind,
        )
        .ok()?;
        if let Some(field) = &ranking_field {
            partitioned_topk = partitioned_topk
                .with_ranking_field(Arc::clone(field))
                .ok()?;
        }

        // Step 6: Rebuild the pipeline above the operator.
        //
        // When the operator emits the ranking column itself, the
        // `BoundedWindowAggExec` has nothing left to compute: it would
        // re-derive, over the retained rows, exactly the values already in
        // that column. Its output schema is the input's fields followed by
        // its window expressions' fields, which is what the operator now
        // produces, so the nodes above it keep referencing the same column
        // indices. Drop it.
        let mut result: Arc<dyn ExecutionPlan> = Arc::new(partitioned_topk);
        if ranking_field.is_none() {
            result = replace_children_if_necessary(window_exec, vec![result]).ok()?;
        }

        // Step 7: Rebuild intermediate nodes (ProjectionExec/RepartitionExec)
        for node in intermediates.into_iter().rev() {
            result = replace_children_if_necessary(node, vec![result]).ok()?;
        }

        // Step 8: Every row left satisfies the matched conjunct. Keep the
        // others, and the filter's projection.
        let remaining = conjuncts
            .iter()
            .enumerate()
            .filter(|(idx, _)| *idx != conjunct_idx)
            .map(|(_, conjunct)| Arc::clone(conjunct))
            .collect::<Vec<_>>();
        if let Some(predicate) = conjunction_opt(remaining) {
            let filter = FilterExecBuilder::from(filter)
                .with_input(result)
                .with_predicate(predicate)
                .build()
                .ok()?;
            return Some(Arc::new(filter));
        }
        if let Some(projection) = filter.projection() {
            let schema = result.schema();
            let exprs = projection
                .iter()
                .map(|&idx| {
                    let name = schema.fields().get(idx)?.name().clone();
                    let expr = Arc::new(Column::new(&name, idx)) as _;
                    Some(ProjectionExpr { expr, alias: name })
                })
                .collect::<Option<Vec<_>>>()?;
            result = Arc::new(ProjectionExec::try_new(exprs, result).ok()?);
        }
        Some(result)
    }
}

impl PhysicalOptimizerRule for WindowTopN {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !config.optimizer.enable_window_topn {
            return Ok(plan);
        }

        plan.transform_down(|node| {
            Ok(
                if let Some(transformed) = WindowTopN::try_transform(&node) {
                    Transformed::yes(transformed)
                } else {
                    Transformed::no(node)
                },
            )
        })
        .data()
    }

    fn name(&self) -> &str {
        "WindowTopN"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Extract a window limit from a predicate expression.
///
/// Returns `(column_index, fetch)` if the predicate constrains a column
/// to at most N rows.
///
/// # Supported Patterns
///
/// | Predicate | Returns |
/// |-----------|---------|
/// | `Column(idx) <= Literal(N)` | `(idx, N)` |
/// | `Column(idx) < Literal(N)` | `(idx, N-1)` |
/// | `Literal(N) >= Column(idx)` | `(idx, N)` |
/// | `Literal(N) > Column(idx)` | `(idx, N-1)` |
/// | `Column(idx) = Literal(1)`, `Literal(1) = Column(idx)` | `(idx, 1)` |
///
/// # Examples
///
/// - `rn <= 5` → `Some((2, 5))` (assuming rn is column index 2)
/// - `rn < 3` → `Some((2, 2))`
/// - `10 >= rn` → `Some((2, 10))`
/// - `rn = 1` → `Some((2, 1))`; `rn = 2` → `None` (not a top-K)
/// - `val <= 5` → `Some((1, 5))` (caller must verify it's a window column)
fn extract_window_limit(
    predicate: &Arc<dyn datafusion_physical_expr::PhysicalExpr>,
) -> Option<(usize, usize)> {
    let binary = predicate.downcast_ref::<BinaryExpr>()?;
    let op = binary.op();
    let left = binary.left();
    let right = binary.right();

    // Try Column op Literal
    if let (Some(col), Some(lit_val)) = (
        left.downcast_ref::<Column>(),
        right.downcast_ref::<Literal>(),
    ) {
        let n = scalar_to_usize(lit_val.value())?;
        return match *op {
            Operator::LtEq => Some((col.index(), n)),
            Operator::Lt => Some((col.index(), n - 1)),
            // A ranking function is at least 1, so `rn = 1` is `rn <= 1`
            Operator::Eq if n == 1 => Some((col.index(), 1)),
            _ => None,
        };
    }

    // Try Literal op Column (flipped)
    if let (Some(lit_val), Some(col)) = (
        left.downcast_ref::<Literal>(),
        right.downcast_ref::<Column>(),
    ) {
        let n = scalar_to_usize(lit_val.value())?;
        return match *op {
            Operator::GtEq => Some((col.index(), n)),
            Operator::Gt => Some((col.index(), n - 1)),
            Operator::Eq if n == 1 => Some((col.index(), 1)),
            _ => None,
        };
    }

    None
}

/// Convert a [`ScalarValue`] to `usize` if it's a positive integer.
///
/// Returns `None` for null values, zero, negative integers, and
/// non-integer types (floats, strings, decimals, etc.).
fn scalar_to_usize(value: &ScalarValue) -> Option<usize> {
    if !value.data_type().is_integer() {
        return None;
    }
    let casted = value.cast_to(&DataType::UInt64).ok()?;
    match casted {
        ScalarValue::UInt64(Some(v)) if v > 0 => usize::try_from(v).ok(),
        _ => None,
    }
}

/// Identify which supported ranking window function `expr` is.
///
/// Downcasts through `StandardWindowExpr` → `WindowUDFExpr` and compares
/// the UDF with the built-in one. Returns:
/// - `Some(WindowFnKind::RowNumber)` for the built-in `row_number`
/// - `Some(WindowFnKind::Rank)` for the built-in `rank`
/// - `Some(WindowFnKind::DenseRank)` for the built-in `dense_rank`
/// - `None` for everything else
///
/// The comparison is `WindowUDF` equality rather than the name: a user-defined
/// function registered as `row_number` (say) can compute anything, and the
/// rewrite both prunes its input and, with a single window expression, drops
/// its evaluator.
fn supported_window_fn(
    expr: &Arc<dyn datafusion_physical_expr::window::WindowExpr>,
) -> Option<WindowFnKind> {
    let swe = expr.as_any().downcast_ref::<StandardWindowExpr>()?;
    let swfe = swe.get_standard_func_expr();
    let udf = swfe.as_any().downcast_ref::<WindowUDFExpr>()?;
    let fun = udf.fun();
    if fun == &row_number_udwf() {
        Some(WindowFnKind::RowNumber)
    } else if fun == &rank_udwf() {
        Some(WindowFnKind::Rank)
    } else if fun == &dense_rank_udwf() {
        Some(WindowFnKind::DenseRank)
    } else {
        None
    }
}

type PlanAndIntermediates = (Arc<dyn ExecutionPlan>, Vec<Arc<dyn ExecutionPlan>>);

/// Walk below a plan node looking for a [`BoundedWindowAggExec`].
///
/// Handles sequences of `ProjectionExec` and `RepartitionExec`.
/// This is safe because `PartitionedTopKExec` can be pushed below them:
/// projections only rename, drop, reorder or compute over the window's
/// columns (the filter's column is mapped back through them by
/// [`column_index_below`]), and pushing the limit below repartitions is safe
/// because the limit is computed per-partition.
///
/// Returns the window exec and a list of intermediate nodes to rebuild,
/// or `None` if no `BoundedWindowAggExec` is found.
fn find_window_below(plan: &Arc<dyn ExecutionPlan>) -> Option<PlanAndIntermediates> {
    let mut current = Arc::clone(plan);
    let mut intermediates = Vec::new();

    loop {
        if current.downcast_ref::<BoundedWindowAggExec>().is_some() {
            return Some((current, intermediates));
        } else if current.downcast_ref::<ProjectionExec>().is_some()
            || current.downcast_ref::<RepartitionExec>().is_some()
        {
            let next = Arc::clone(current.children().first()?);
            intermediates.push(current);
            current = next;
        } else {
            return None;
        }
    }
}

/// Maps `col_idx`, an index into the output of `intermediates[0]` (the
/// filter's input), to the index of the same column in the output of the
/// node below the last intermediate (the window).
///
/// `intermediates` is top-down, as [`find_window_below`] returns it, so each
/// step reads an index into the node's output and yields one into its input.
/// A `RepartitionExec` keeps its input's schema. A `ProjectionExec` must pass
/// the column through as a bare [`Column`]: one it computes (e.g. `rn + 1`)
/// has no single input column to follow, so this returns `None`.
fn column_index_below(
    col_idx: usize,
    intermediates: &[Arc<dyn ExecutionPlan>],
) -> Option<usize> {
    intermediates.iter().try_fold(col_idx, |idx, node| {
        if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
            let expr = &projection.expr().get(idx)?.expr;
            Some(expr.downcast_ref::<Column>()?.index())
        } else if node.downcast_ref::<RepartitionExec>().is_some() {
            Some(idx)
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::datatypes::{Field, Schema, SchemaRef};
    use datafusion_expr::{WindowFrame, WindowFrameBound, WindowFrameUnits};
    use datafusion_functions_window::lead_lag::lead_udwf;
    use datafusion_functions_window::rank::rank_udwf;
    use datafusion_functions_window::row_number::row_number_udwf;
    use datafusion_physical_expr::expressions::{col, lit};
    use datafusion_physical_plan::displayable;
    use datafusion_physical_plan::filter::FilterExecBuilder;
    use datafusion_physical_plan::placeholder_row::PlaceholderRowExec;
    use datafusion_physical_plan::windows::create_udwf_window_expr;
    use datafusion_physical_plan::{ExecutionPlanProperties, InputOrderMode};

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("pk", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]))
    }

    /// `fun() OVER (PARTITION BY pk ORDER BY val)` for each of `funs`, in one
    /// `BoundedWindowAggExec`; its columns follow `pk` and `val`
    fn window(
        funs: &[Arc<datafusion_expr::WindowUDF>],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let s = schema();
        let input: Arc<dyn ExecutionPlan> =
            Arc::new(PlaceholderRowExec::new(Arc::clone(&s)));
        let exprs = funs
            .iter()
            .map(|fun| {
                let args = if fun.name() == "lead" {
                    vec![col("val", &s)?]
                } else {
                    vec![]
                };
                Ok(Arc::new(StandardWindowExpr::new(
                    create_udwf_window_expr(
                        fun,
                        &args,
                        &s,
                        fun.name().to_string(),
                        false,
                    )?,
                    &[col("pk", &s)?],
                    &[PhysicalSortExpr::new_default(col("val", &s)?).asc()],
                    Arc::new(WindowFrame::new_bounds(
                        WindowFrameUnits::Rows,
                        WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                        WindowFrameBound::CurrentRow,
                    )),
                )) as _)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(BoundedWindowAggExec::try_new(
            exprs,
            input,
            InputOrderMode::Sorted,
            true,
        )?))
    }

    fn cmp(
        left: Arc<dyn datafusion_physical_expr::PhysicalExpr>,
        op: Operator,
        right: Arc<dyn datafusion_physical_expr::PhysicalExpr>,
    ) -> Arc<dyn datafusion_physical_expr::PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, op, right))
    }

    fn column(name: &str, idx: usize) -> Arc<dyn datafusion_physical_expr::PhysicalExpr> {
        Arc::new(Column::new(name, idx))
    }

    fn uint(value: u64) -> Arc<dyn datafusion_physical_expr::PhysicalExpr> {
        lit(ScalarValue::UInt64(Some(value)))
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Result<String> {
        let mut config = ConfigOptions::new();
        config.optimizer.enable_window_topn = true;
        let plan = WindowTopN::new().optimize(plan, &config)?;
        Ok(displayable(plan.as_ref()).indent(false).to_string())
    }

    fn filter(
        predicate: Arc<dyn datafusion_physical_expr::PhysicalExpr>,
        input: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(FilterExec::try_new(predicate, input)?))
    }

    #[test]
    fn rn_eq_1_is_a_top_1() -> Result<()> {
        let plan = filter(
            cmp(column("row_number", 2), Operator::Eq, uint(1)),
            window(&[row_number_udwf()])?,
        )?;
        let plan = optimize(plan)?;
        assert!(
            plan.contains("PartitionedTopKExec: fn=row_number, fetch=1"),
            "{plan}"
        );
        assert!(!plan.contains("FilterExec"), "{plan}");
        // flipped
        let plan = filter(
            cmp(uint(1), Operator::Eq, column("rank", 2)),
            window(&[rank_udwf()])?,
        )?;
        let plan = optimize(plan)?;
        assert!(
            plan.contains("PartitionedTopKExec: fn=rank, fetch=1"),
            "{plan}"
        );
        Ok(())
    }

    #[test]
    fn rn_eq_2_and_rn_lt_1_are_not_rewritten() -> Result<()> {
        for predicate in [
            cmp(column("row_number", 2), Operator::Eq, uint(2)),
            cmp(column("row_number", 2), Operator::Lt, uint(1)),
            cmp(uint(1), Operator::Gt, column("row_number", 2)),
        ] {
            let plan = optimize(filter(predicate, window(&[row_number_udwf()])?)?)?;
            assert!(!plan.contains("PartitionedTopKExec"), "{plan}");
        }
        Ok(())
    }

    #[test]
    fn other_conjuncts_stay_in_the_filter() -> Result<()> {
        let s = schema();
        let other = cmp(
            col("val", &s)?,
            Operator::Gt,
            lit(ScalarValue::Int64(Some(5))),
        );
        let predicate = cmp(
            other,
            Operator::And,
            cmp(column("row_number", 2), Operator::LtEq, uint(3)),
        );
        let plan = optimize(filter(predicate, window(&[row_number_udwf()])?)?)?;
        assert!(
            plan.contains("PartitionedTopKExec: fn=row_number, fetch=3"),
            "{plan}"
        );
        assert!(plan.contains("FilterExec: val@1 > 5\n"), "{plan}");
        Ok(())
    }

    #[test]
    fn the_filter_projection_is_kept() -> Result<()> {
        let window = window(&[row_number_udwf()])?;
        // FilterExec: row_number@2 = 1, projection=[pk@0]
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            FilterExecBuilder::new(
                cmp(column("row_number", 2), Operator::Eq, uint(1)),
                window,
            )
            .apply_projection(Some(vec![0]))?
            .build()?,
        );
        let output_schema = plan.schema();
        let optimized = {
            let mut config = ConfigOptions::new();
            config.optimizer.enable_window_topn = true;
            WindowTopN::new().optimize(plan, &config)?
        };
        assert_eq!(optimized.schema(), output_schema);
        let plan = displayable(optimized.as_ref()).indent(false).to_string();
        assert!(
            plan.starts_with("ProjectionExec: expr=[pk@0 as pk]"),
            "{plan}"
        );
        assert!(
            plan.contains("PartitionedTopKExec: fn=row_number, fetch=1"),
            "{plan}"
        );

        // with another conjunct, a filter keeps both the conjunct and the projection
        let s = schema();
        let predicate = cmp(
            cmp(column("row_number", 2), Operator::Eq, uint(1)),
            Operator::And,
            cmp(
                col("val", &s)?,
                Operator::Gt,
                lit(ScalarValue::Int64(Some(5))),
            ),
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            FilterExecBuilder::new(predicate, window_for_projection()?)
                .apply_projection(Some(vec![0]))?
                .build()?,
        );
        let plan = optimize(plan)?;
        assert!(
            plan.contains("FilterExec: val@1 > 5, projection=[pk@0]"),
            "{plan}"
        );
        assert!(plan.contains("PartitionedTopKExec"), "{plan}");
        Ok(())
    }

    fn window_for_projection() -> Result<Arc<dyn ExecutionPlan>> {
        window(&[row_number_udwf()])
    }

    #[test]
    fn the_column_is_followed_through_projections() -> Result<()> {
        // Projection [rank@3 as rk, row_number@2 as rn, pk@0]: the filter's
        // column 1 is the window's column 2 (row_number)
        let window = window(&[row_number_udwf(), rank_udwf()])?;
        let projection: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr {
                    expr: column("rank", 3),
                    alias: "rk".to_string(),
                },
                ProjectionExpr {
                    expr: column("row_number", 2),
                    alias: "rn".to_string(),
                },
                ProjectionExpr {
                    expr: column("pk", 0),
                    alias: "pk".to_string(),
                },
            ],
            window,
        )?);
        let plan = optimize(filter(
            cmp(column("rn", 1), Operator::LtEq, uint(2)),
            Arc::clone(&projection),
        )?)?;
        assert!(
            plan.contains("PartitionedTopKExec: fn=row_number, fetch=2"),
            "{plan}"
        );
        // the filter's column 2 is `pk`, an input column: no rewrite
        let plan = optimize(filter(
            cmp(
                column("pk", 2),
                Operator::LtEq,
                lit(ScalarValue::Int64(Some(2))),
            ),
            projection,
        )?)?;
        assert!(!plan.contains("PartitionedTopKExec"), "{plan}");

        // a computed column (row_number + 1) has no single input column
        let window = window_for_projection()?;
        let projection: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr {
                expr: cmp(column("row_number", 2), Operator::Plus, uint(1)),
                alias: "rn1".to_string(),
            }],
            window,
        )?);
        let plan = optimize(filter(
            cmp(column("rn1", 0), Operator::LtEq, uint(2)),
            projection,
        )?)?;
        assert!(!plan.contains("PartitionedTopKExec"), "{plan}");
        Ok(())
    }

    #[test]
    fn a_sibling_that_reads_following_rows_prevents_the_rewrite() -> Result<()> {
        let plan = optimize(filter(
            cmp(column("row_number", 2), Operator::LtEq, uint(2)),
            window(&[row_number_udwf(), lead_udwf()])?,
        )?)?;
        assert!(!plan.contains("PartitionedTopKExec"), "{plan}");
        Ok(())
    }

    #[test]
    fn a_filter_with_fetch_is_not_rewritten() -> Result<()> {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            FilterExecBuilder::new(
                cmp(column("row_number", 2), Operator::LtEq, uint(2)),
                window(&[row_number_udwf()])?,
            )
            .with_fetch(Some(1))
            .build()?,
        );
        assert_eq!(plan.output_partitioning().partition_count(), 1);
        let plan = optimize(plan)?;
        assert!(!plan.contains("PartitionedTopKExec"), "{plan}");
        Ok(())
    }
}
