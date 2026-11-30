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

//! Sort Pushdown Optimization
//!
//! This optimizer attempts to push sort requirements down through the execution plan
//! tree to data sources that can natively handle them (e.g., by scanning files in
//! reverse order).
//!
//! A filtered scalar timestamp MIN or MAX can also request a visit order when
//! the aggregate supplies a dynamic threshold and cached file bounds favor a
//! different first file. The aggregate still computes the result.
//!
//! ## How it works
//!
//! 1. Detects `SortExec` nodes in the plan
//! 2. Calls `try_pushdown_sort()` on the input to recursively push the sort requirement
//! 3. Each node type defines its own pushdown behavior:
//!    - **Transparent nodes** (CoalesceBatchesExec, RepartitionExec, etc.) delegate to
//!      their children and wrap the result
//!    - **Data sources** (DataSourceExec) check if they can optimize for the ordering
//!    - **Blocking nodes** return `Unsupported` to stop pushdown
//! 4. Based on the result:
//!    - `Exact`: Remove the Sort operator (data source guarantees perfect ordering)
//!    - `Inexact`: Keep Sort but use optimized input (enables early termination for TopK)
//!    - `Unsupported`: No change
//!
//! ## Capabilities
//!
//! - **Sort elimination**: when a data source's natural ordering satisfies the
//!   request, return `Exact` and remove the `SortExec` entirely. Preserves
//!   `fetch` (LIMIT) from the eliminated `SortExec` for early termination.
//! - **Statistics-based file sorting**: sort files within each partition by
//!   min/max statistics. When files are non-overlapping but listed in wrong
//!   order (e.g., alphabetical order ≠ sort key order), this fixes the ordering
//!   and enables sort elimination. Works for both single-partition and
//!   multi-partition plans with multi-file groups.
//! - **Reverse scan optimization**: when required sort is the reverse of the data source's
//!   natural ordering, enable reverse scanning (reading row groups in reverse order)
//! - **Prefix matching**: if data has ordering [A DESC, B ASC] and query needs
//!   [A DESC], the existing ordering satisfies the requirement (`Exact`).
//!   If the query needs [A ASC] (reverse of the prefix), a reverse scan is
//!   used (`Inexact`, `SortExec` retained)
//!
//! Related issue: <https://github.com/apache/datafusion/issues/17348>

use crate::PhysicalOptimizerRule;
use arrow::datatypes::DataType;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr_common::physical_expr::is_volatile;
use datafusion_physical_plan::SortOrderPushdownResult;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::buffer::BufferExec;
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, replace_children_if_necessary,
};
use std::sync::Arc;

/// A PhysicalOptimizerRule that attempts to push down sort requirements to data sources.
///
/// See module-level documentation for details.
#[derive(Debug, Clone, Default)]
pub struct PushdownSort;

impl PushdownSort {
    pub fn new() -> Self {
        Self {}
    }
}

impl PhysicalOptimizerRule for PushdownSort {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Check if sort pushdown optimization is enabled
        if !config.optimizer.enable_sort_pushdown {
            return Ok(plan);
        }

        let buffer_capacity = config.execution.sort_pushdown_buffer_capacity;

        // Use transform_down to find and optimize all SortExec nodes (including nested ones)
        // Also handles SPM → SortExec pattern to insert BufferExec when sort is eliminated
        plan.transform_down(|plan: Arc<dyn ExecutionPlan>| {
            // Pattern 1: SPM → SortExec(preserve_partitioning)
            // When we eliminate the SortExec, SPM loses its memory buffer and reads
            // directly from I/O-bound sources. Insert a BufferExec to compensate.
            if let Some(spm) = plan.downcast_ref::<SortPreservingMergeExec>()
                && let Some(sort_child) = spm.input().downcast_ref::<SortExec>()
                && sort_child.preserve_partitioning()
            {
                let sort_input = Arc::clone(sort_child.input());
                let required_ordering = sort_child.expr();
                match sort_input.try_pushdown_sort(required_ordering)? {
                    SortOrderPushdownResult::Exact { inner } => {
                        // Preserve fetch (LIMIT) from the eliminated SortExec.
                        // Use LocalLimitExec (not Global) since input is multi-partition.
                        let inner = if let Some(fetch) = sort_child.fetch() {
                            inner.with_fetch(Some(fetch)).unwrap_or_else(|| {
                                Arc::new(LocalLimitExec::new(inner, fetch))
                            })
                        } else {
                            inner
                        };
                        // Insert BufferExec to replace SortExec's buffering role.
                        // SortExec buffered all data in memory; BufferExec provides
                        // bounded buffering so SPM doesn't stall on I/O.
                        let buffered: Arc<dyn ExecutionPlan> =
                            Arc::new(BufferExec::new(inner, buffer_capacity));
                        let new_spm =
                            SortPreservingMergeExec::new(spm.expr().clone(), buffered)
                                .with_fetch(spm.fetch());
                        return Ok(Transformed::yes(Arc::new(new_spm)));
                    }
                    SortOrderPushdownResult::Inexact { inner } => {
                        let new_sort = SortExec::new(required_ordering.clone(), inner)
                            .with_fetch(sort_child.fetch())
                            .with_preserve_partitioning(true);
                        let new_spm = SortPreservingMergeExec::new(
                            spm.expr().clone(),
                            Arc::new(new_sort),
                        )
                        .with_fetch(spm.fetch());
                        // The replacement already has the required
                        // `SortPreservingMergeExec` parent. Do not descend
                        // into its `SortExec` child and treat it as a
                        // standalone TopK.
                        return Ok(Transformed::new(
                            Arc::new(new_spm),
                            true,
                            TreeNodeRecursion::Jump,
                        ));
                    }
                    SortOrderPushdownResult::Unsupported => {
                        return Ok(Transformed::no(plan));
                    }
                }
            }

            if config.optimizer.enable_aggregate_dynamic_filter_pushdown
                && let Some(agg) = plan.downcast_ref::<AggregateExec>()
                && let Some(input) = reorder_extremum_input(agg, config)?
            {
                return Ok(Transformed::yes(replace_children_if_necessary(
                    plan,
                    vec![input],
                )?));
            }

            // Pattern 2: Standalone SortExec (no SPM parent)
            let Some(sort_exec) = plan.downcast_ref::<SortExec>() else {
                return Ok(Transformed::no(plan));
            };

            let sort_input = Arc::clone(sort_exec.input());
            let required_ordering = sort_exec.expr();

            // Try to push the sort requirement down through the plan tree
            // Each node type defines its own pushdown behavior via try_pushdown_sort()
            match sort_input.try_pushdown_sort(required_ordering)? {
                SortOrderPushdownResult::Exact { inner } => {
                    // Data source guarantees perfect ordering - remove the Sort operator.
                    //
                    // If the SortExec carried a fetch (LIMIT), we must preserve it.
                    // First try pushing the limit into the source via `with_fetch()`.
                    // If the source doesn't support `with_fetch`, fall back to
                    // wrapping with GlobalLimitExec.
                    if let Some(fetch) = sort_exec.fetch() {
                        let inner = inner.with_fetch(Some(fetch)).unwrap_or_else(|| {
                            Arc::new(GlobalLimitExec::new(inner, 0, Some(fetch)))
                        });
                        Ok(Transformed::yes(inner))
                    } else {
                        Ok(Transformed::yes(inner))
                    }
                }
                SortOrderPushdownResult::Inexact { inner } => {
                    // Data source is optimized for the ordering but not perfectly sorted
                    // Keep the Sort operator but use the optimized input
                    // Benefits: TopK queries can terminate early, better cache locality
                    // A standalone multi-partition TopK still needs a global
                    // merge; otherwise a later coalesce can concatenate
                    // locally sorted partitions.
                    let preserve_partitioning = sort_exec.preserve_partitioning();
                    let needs_global_topk =
                        preserve_partitioning && sort_exec.fetch().is_some();
                    let input_partitions = inner.output_partitioning().partition_count();
                    let new_sort: Arc<dyn ExecutionPlan> = Arc::new(
                        SortExec::new(required_ordering.clone(), inner)
                            .with_fetch(sort_exec.fetch())
                            .with_preserve_partitioning(preserve_partitioning),
                    );
                    if needs_global_topk && input_partitions > 1 {
                        let new_spm = SortPreservingMergeExec::new(
                            required_ordering.clone(),
                            new_sort,
                        )
                        .with_fetch(sort_exec.fetch());
                        // Do not descend into the newly inserted
                        // `SortExec`, or this standalone branch will wrap it
                        // in another `SortPreservingMergeExec`.
                        Ok(Transformed::new(
                            Arc::new(new_spm),
                            true,
                            TreeNodeRecursion::Jump,
                        ))
                    } else {
                        Ok(Transformed::yes(new_sort))
                    }
                }
                SortOrderPushdownResult::Unsupported => {
                    // Cannot optimize for this ordering - no change
                    Ok(Transformed::no(plan))
                }
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "PushdownSort"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Prefer promising files and row groups for the threshold produced by one
/// scalar MIN or MAX. A residual filter may have projected away its predicate
/// columns, so resolve the aggregate's column in the scan's input schema.
fn reorder_extremum_input(
    agg: &AggregateExec,
    options: &ConfigOptions,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let input = agg.input();
    let filter = input.downcast_ref::<FilterExec>();
    let scan = filter.map_or(input, FilterExec::input);
    let Some(inner) = preferred_extremum_scan(agg, filter, scan, options) else {
        return Ok(None);
    };
    if filter.is_some() {
        Ok(Some(replace_children_if_necessary(
            Arc::clone(input),
            vec![inner],
        )?))
    } else {
        Ok(Some(inner))
    }
}

/// Resolve the aggregate argument through a residual filter's output projection.
fn preferred_extremum_scan(
    agg: &AggregateExec,
    filter: Option<&FilterExec>,
    scan: &Arc<dyn ExecutionPlan>,
    options: &ConfigOptions,
) -> Option<Arc<dyn ExecutionPlan>> {
    let [expr] = agg.aggr_expr() else { return None };
    if !agg.group_expr().is_true_no_grouping()
        || agg.filter_expr().iter().any(Option::is_some)
        || agg.dynamic_expressions_produced().is_empty()
    {
        return None;
    }
    let descending = expr.fun().is_descending()?;
    let args = expr.expressions();
    let [arg] = args.as_slice() else { return None };
    let col = arg.downcast_ref::<Column>()?;
    let source = scan.downcast_ref::<DataSourceExec>()?;
    let config = source.data_source().downcast_ref::<FileScanConfig>()?;
    let file_source = config.file_source();
    let predicate = file_source.filter();

    // A fetch can make the row set depend on scan order. Keep volatile
    // predicates in their original evaluation order as well.
    if file_source.file_type() != "parquet"
        || config.limit.is_some()
        || filter.is_some_and(|f| f.fetch().is_some() || is_volatile(f.predicate()))
        || (filter.is_none() && predicate.is_none())
        || predicate.as_ref().is_some_and(is_volatile)
    {
        return None;
    }
    let index = match filter.and_then(|f| f.projection().as_deref()) {
        Some(projection) => *projection.get(col.index())?,
        None => col.index(),
    };
    let schema = scan.schema();
    let field = schema.fields().get(index)?;
    if !matches!(field.data_type(), DataType::Timestamp(_, _)) {
        return None;
    }
    let scan =
        config.with_preferred_extremum(index, descending, filter.is_some(), options)?;
    Some(Arc::new(source.clone().with_data_source(Arc::new(scan))))
}
