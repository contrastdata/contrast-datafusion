// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Copies of the dynamic filters of a plan for another run of it, and of what
//! else its nodes and expressions share.

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use datafusion_common::Result;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_expr::physical_planning_context::ScalarSubqueryResults;
use parking_lot::RwLock;
use tokio::sync::watch;

use super::{DerivedCaches, DynamicFilterPhysicalExpr, EXPR_ID_SOURCE, new_cache};
use crate::PhysicalExpr;
use crate::scalar_subquery::ScalarSubqueryExpr;

/// Replaces the dynamic filters of the expressions of one plan by filters of
/// a copy of the plan. Two instances of a filter, such as the one that a sort
/// fills and the one that a scan below it applies, become two instances of
/// the same new filter, each with its own children.
///
/// The filters replaced must be as planning left them: a new filter starts
/// with the expression that the one it replaces holds.
///
/// What else the nodes of a plan share is replaced alike, once for the whole
/// copy: the results of its scalar subqueries, which the expressions that
/// read them hold too, and what nodes share among themselves
/// ([`Self::shared`]).
#[derive(Debug, Default)]
pub struct FilterRenewal {
    /// An instance of each new filter, by the id of the one it replaces.
    filters: HashMap<u64, DynamicFilterPhysicalExpr>,
    /// Containers of the results of scalar subqueries, with the new ones.
    results: Vec<(ScalarSubqueryResults, ScalarSubqueryResults)>,
    /// What replaces a value that nodes share, by the address of that value,
    /// which the plan that is copied keeps alive.
    shared: HashMap<usize, Arc<dyn Any + Send + Sync>>,
}

impl FilterRenewal {
    /// The instance of the new filter that replaces `filter`.
    pub fn filter(
        &mut self,
        filter: &DynamicFilterPhysicalExpr,
    ) -> Arc<DynamicFilterPhysicalExpr> {
        let id = filter.inner.read().expression_id;
        let new = self
            .filters
            .entry(id)
            .or_insert_with(|| filter.independent());
        Arc::new(new.instance_with_children_of(filter))
    }

    /// The container that replaces `results`.
    pub fn results(&mut self, results: &ScalarSubqueryResults) -> ScalarSubqueryResults {
        if let Some((_, new)) = self.results.iter().find(|(old, _)| old == results) {
            return new.clone();
        }
        let new = results.for_another_run();
        self.results.push((results.clone(), new.clone()));
        new
    }

    /// The value that replaces `value`, which nodes of the plan share: `new`
    /// makes it for the first of them.
    pub fn shared<T: Any + Send + Sync>(
        &mut self,
        value: &Arc<T>,
        new: impl FnOnce() -> T,
    ) -> Arc<T> {
        let address = Arc::as_ptr(value).addr();
        let known = self.shared.get(&address).cloned();
        if let Some(known) = known.and_then(|known| known.downcast::<T>().ok()) {
            return known;
        }
        let new = Arc::new(new());
        let shared = Arc::clone(&new) as Arc<dyn Any + Send + Sync>;
        self.shared.insert(address, shared);
        new
    }

    /// Whether the plan has scalar subqueries.
    pub fn has_results(&self) -> bool {
        !self.results.is_empty()
    }

    /// Whether `expr` reads a result where the plan that is copied has it.
    pub fn reads_replaced_results(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<bool> {
        let replaced = |expr: &ScalarSubqueryExpr| {
            let mut results = self.results.iter();
            results.any(|(old, _)| old == expr.results())
        };
        expr.exists(|expr| Ok(expr.downcast_ref().is_some_and(replaced)))
    }

    /// `expr` with its dynamic filters and the results that it reads replaced:
    /// `expr` itself if it has none.
    pub fn expr(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Arc::clone(expr)
            .transform_down(|expr| {
                // What a filter has below it are columns, for its bounds.
                let new: Arc<dyn PhysicalExpr> = if let Some(filter) = expr.downcast_ref()
                {
                    self.filter(filter)
                } else if let Some(subquery) = expr.downcast_ref::<ScalarSubqueryExpr>() {
                    let results = self.results(subquery.results());
                    Arc::new(subquery.with_results(results))
                } else {
                    return Ok(Transformed::no(expr));
                };
                Ok(Transformed::new(new, true, TreeNodeRecursion::Jump))
            })
            .data()
    }
}

impl DynamicFilterPhysicalExpr {
    /// A filter of its own, in the state that this one is in.
    fn independent(&self) -> Self {
        let mut inner = self.inner.read().clone();
        inner.expression_id = EXPR_ID_SOURCE.next();
        let (state_watch, _) = watch::channel(inner.state());
        let caches = DerivedCaches::default();
        Self {
            children: self.children.clone(),
            remapped_children: self.remapped_children.clone(),
            generation: Arc::new(AtomicU64::new(inner.generation)),
            inner: Arc::new(RwLock::new(inner)),
            current_cache: new_cache(&caches),
            caches,
            state_watch,
            data_type: Arc::new(RwLock::new(None)),
            nullable: Arc::new(RwLock::new(None)),
        }
    }

    /// Another instance of this filter, with the children that `other` has.
    fn instance_with_children_of(&self, other: &Self) -> Self {
        Self {
            children: other.children.clone(),
            remapped_children: other.remapped_children.clone(),
            inner: Arc::clone(&self.inner),
            generation: Arc::clone(&self.generation),
            current_cache: new_cache(&self.caches),
            caches: Arc::clone(&self.caches),
            state_watch: self.state_watch.clone(),
            data_type: Arc::clone(&self.data_type),
            nullable: Arc::clone(&self.nullable),
        }
    }
}

#[cfg(test)]
mod tests {
    use datafusion_expr::Operator;

    use super::*;
    use crate::expressions::{BinaryExpr, Column, lit};

    fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    fn greater(left: Arc<dyn PhysicalExpr>, right: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, Operator::Gt, lit(right)))
    }

    #[test]
    fn the_new_instances_of_a_filter_share_its_updates() -> Result<()> {
        let produced = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![column("a", 0)],
            lit(true),
        ));
        let salt = produced.expression_id().unwrap_or_default();
        produced.set_condition_salt_with_fetch(salt, Some(10));
        // The scan reads the column at another index.
        let applied = Arc::clone(&produced).with_new_children(vec![column("a", 3)])?;
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            greater(column("b", 1), 1),
            Operator::And,
            applied,
        ));

        let mut renewal = FilterRenewal::default();
        let new_predicate = renewal.expr(&predicate)?;
        let new = renewal.filter(&produced);
        drop(renewal);

        assert_ne!(new.expression_id(), produced.expression_id());
        assert_eq!(new.condition_salt_with_fetch(), Some((salt, Some(10))));
        new.update(greater(column("a", 0), 5))?;
        assert_eq!(
            new_predicate.to_string(),
            "b@1 > 1 AND DynamicFilter [ a@3 > 5 ]"
        );
        // The plan that was copied sees none of it.
        assert_eq!(predicate.to_string(), "b@1 > 1 AND DynamicFilter [ empty ]");
        Ok(())
    }

    #[test]
    fn copies_of_one_filter_are_independent() -> Result<()> {
        let filter = DynamicFilterPhysicalExpr::new(vec![column("a", 0)], lit(true));
        let one = FilterRenewal::default().filter(&filter);
        let other = FilterRenewal::default().filter(&filter);
        one.update(greater(column("a", 0), 5))?;
        one.mark_complete();
        assert!(!other.is_complete());
        assert_eq!(other.to_string(), "DynamicFilter [ empty ]");
        assert_eq!(filter.to_string(), "DynamicFilter [ empty ]");
        Ok(())
    }

    #[test]
    fn an_expression_without_dynamic_filters_is_shared() -> Result<()> {
        let expr = greater(column("a", 0), 5);
        let same = FilterRenewal::default().expr(&expr)?;
        assert!(Arc::ptr_eq(&expr, &same));
        Ok(())
    }
}
