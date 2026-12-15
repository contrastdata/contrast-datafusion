// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! An optimizer rule that detects aggregate operations that could use a limited bucket count

use std::sync::Arc;

use crate::PhysicalOptimizerRule;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_physical_expr::LexOrdering;
use datafusion_physical_expr::expressions::{Column, Literal};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::execution_plan::{
    CardinalityEffect, replace_children_if_necessary,
};
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use itertools::Itertools;

/// An optimizer rule that passes a `limit` hint to aggregations if the whole result is not needed
#[derive(Debug)]
pub struct TopKAggregation {}

impl TopKAggregation {
    /// Create a new `LimitAggregation`
    pub fn new() -> Self {
        Self {}
    }

    fn prune_completed_groups(
        plan: &Arc<dyn ExecutionPlan>,
        order: LexOrdering,
        fetch: usize,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
            return Ok(aggregate
                .clone()
                .try_optimize_fused_topk(fetch, &order)
                .map(|aggregate| Arc::new(aggregate) as _));
        }
        let Some(projection) = plan.downcast_ref::<ProjectionExec>() else {
            return Ok(None);
        };
        if !projection
            .expr()
            .iter()
            .all(|item| item.expr.is::<Column>() || item.expr.is::<Literal>())
        {
            return Ok(None);
        }
        let order = order
            .into_iter()
            .map(|mut sort| {
                sort.expr = projection.projection_expr().unproject_expr(&sort.expr)?;
                Ok(sort)
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(order) = LexOrdering::new(order)
            && let Some(input) =
                Self::prune_completed_groups(projection.input(), order, fetch)?
        {
            return Ok(Some(replace_children_if_necessary(
                Arc::clone(plan),
                vec![input],
            )?));
        }
        Ok(None)
    }

    /// Push the bound into eligible aggregates to retain fewer groups; keep the
    /// sort to enforce the final ordering and row count.
    ///
    /// ```txt
    /// Before:
    /// Sort(fetch=K)
    ///   Aggregate
    ///     input
    ///
    /// After:
    /// Sort(fetch=K)
    ///   Aggregate(TopK(k))
    ///     input
    /// ```
    fn transform_sort(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
        let sort = plan.downcast_ref::<SortExec>()?;

        let children = sort.children();
        let child = children.into_iter().exactly_one().ok()?;
        let order = sort.properties().output_ordering()?;
        let order = order.iter().exactly_one().ok()?;
        let sort_options = order.options;
        let order = order.expr.downcast_ref::<Column>()?;
        let mut sort_col_name = order.name().to_string();
        let limit = sort.fetch()?;

        let mut cardinality_preserved = true;
        let closure = |plan: Arc<dyn ExecutionPlan>| {
            if !cardinality_preserved {
                return Ok(Transformed::no(plan));
            }
            if let Some(aggr) = plan.downcast_ref::<AggregateExec>() {
                match aggr
                    .clone()
                    .try_optimize_topk(limit, &sort_col_name, sort_options)
                {
                    None => cardinality_preserved = false,
                    Some(aggr) => return Ok(Transformed::yes(Arc::new(aggr.data))),
                }
            } else if let Some(proj) = plan.downcast_ref::<ProjectionExec>() {
                // track renames due to successive projections
                for proj_expr in proj.expr() {
                    let Some(src_col) = proj_expr.expr.downcast_ref::<Column>() else {
                        continue;
                    };
                    if proj_expr.alias == sort_col_name {
                        sort_col_name = src_col.name().to_string();
                    }
                }
            } else {
                // or we continue down through types that don't reduce cardinality
                match plan.cardinality_effect() {
                    CardinalityEffect::Equal | CardinalityEffect::GreaterEqual => {}
                    CardinalityEffect::Unknown | CardinalityEffect::LowerEqual => {
                        cardinality_preserved = false;
                    }
                }
            }
            Ok(Transformed::no(plan))
        };
        let child = Arc::clone(child).transform_down(closure).data().ok()?;
        let sort = SortExec::new(sort.expr().clone(), child)
            .with_fetch(sort.fetch())
            .with_preserve_partitioning(sort.preserve_partitioning());
        Some(Arc::new(sort))
    }
}

impl Default for TopKAggregation {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalOptimizerRule for TopKAggregation {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if config.optimizer.enable_topk_aggregation {
            plan.transform_down(|plan| {
                let transformed = Self::transform_sort(&plan);
                let current = transformed.as_ref().unwrap_or(&plan);
                if config.execution.fused_aggregation
                    && let Some(sort) = current.downcast_ref::<SortExec>()
                    && let Some(fetch) = sort.fetch()
                    && sort.expr().iter().all(|item| item.expr.is::<Column>())
                    && let Some(input) = Self::prune_completed_groups(
                        sort.input(),
                        sort.expr().clone(),
                        fetch,
                    )?
                {
                    return Ok(Transformed::yes(replace_children_if_necessary(
                        Arc::clone(current),
                        vec![input],
                    )?));
                }
                Ok(match transformed {
                    Some(plan) => Transformed::yes(plan),
                    None => Transformed::no(plan),
                })
            })
            .data()
        } else {
            Ok(plan)
        }
    }

    fn name(&self) -> &str {
        "LimitAggregation"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

// see `aggregate.slt` for tests
