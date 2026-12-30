// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Tells an aggregation which of its grouping keys are only counted.

use std::collections::HashSet;
use std::sync::Arc;

use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::{AggregateExec, AggregateInputMode};
use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion_physical_plan::execution_plan::replace_children_if_necessary;
use datafusion_physical_plan::projection::ProjectionExec;

use crate::PhysicalOptimizerRule;

/// `COUNT(DISTINCT s)` is planned as `COUNT(s)` over the groups of `s`. Counting reads of `s`
/// only whether it is null, yet the aggregation below would copy every distinct string into
/// its result. This rule tells it which keys nothing reads the values of.
///
/// ```txt
/// Aggregate(Partial, COUNT(s))
///   Aggregate(FinalPartitioned, GROUP BY s, counted_keys=[s])
///     Repartition(Hash(s))
///       Aggregate(Partial, GROUP BY s)
/// ```
///
/// Only an aggregation directly above the other one counts, or one with nothing between them
/// but operators that move rows and projections. A rule that comes later must not read the
/// values of these keys.
#[derive(Debug, Default)]
pub struct CountedKeys {}

impl CountedKeys {
    /// Create a new `CountedKeys`
    pub fn new() -> Self {
        Self {}
    }

    /// The columns of its input whose values `aggregate` reads, if that reads rows.
    fn read_by(aggregate: &AggregateExec) -> Option<HashSet<usize>> {
        if aggregate.mode().input_mode() != AggregateInputMode::Raw {
            return None;
        }
        let mut read = HashSet::new();
        let groups = aggregate.group_expr();
        for (expr, _) in groups.expr().iter().chain(groups.null_expr()) {
            read.extend(collect_columns(expr).iter().map(Column::index));
        }
        for filter in aggregate.filter_expr().iter().flatten() {
            read.extend(collect_columns(filter).iter().map(Column::index));
        }
        for function in aggregate.aggr_expr() {
            let args = function.expressions();
            if function.fun().name() == "count"
                && !function.is_distinct()
                && args.iter().all(|arg| arg.is::<Column>())
            {
                continue;
            }
            for expr in args
                .iter()
                .chain(function.order_bys().iter().map(|sort| &sort.expr))
            {
                read.extend(collect_columns(expr).iter().map(Column::index));
            }
        }
        Some(read)
    }

    /// `plan` with the hint, if it returns the keys of an aggregation of which `read` are read.
    fn hint(
        plan: &Arc<dyn ExecutionPlan>,
        read: &HashSet<usize>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
            return Ok(aggregate
                .with_counted_keys(|key| !read.contains(&key))
                .map(|aggregate| Arc::new(aggregate) as _));
        }
        let (input, read) = if let Some(projection) =
            plan.downcast_ref::<ProjectionExec>()
        {
            let mut below = HashSet::new();
            for (index, item) in projection.expr().iter().enumerate() {
                if read.contains(&index) || !item.expr.is::<Column>() {
                    below.extend(collect_columns(&item.expr).iter().map(Column::index));
                }
            }
            (projection.input(), below)
        } else if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
            (coalesce.input(), read.clone())
        } else {
            return Ok(None);
        };
        Self::hint(input, &read)?
            .map(|input| replace_children_if_necessary(Arc::clone(plan), vec![input]))
            .transpose()
    }
}

impl PhysicalOptimizerRule for CountedKeys {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !config.execution.fused_aggregation {
            return Ok(plan);
        }
        plan.transform_down(|plan| {
            let Some(aggregate) = plan.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(plan));
            };
            let Some(read) = Self::read_by(aggregate) else {
                return Ok(Transformed::no(plan));
            };
            match Self::hint(aggregate.input(), &read)? {
                Some(input) => {
                    replace_children_if_necessary(plan, vec![input]).map(Transformed::yes)
                }
                None => Ok(Transformed::no(plan)),
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "CountedKeys"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
