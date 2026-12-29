// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Fingerprints of plans: a digest for each node of a plan that two nodes
//! share only if they return the same rows, whatever their order and however
//! they are laid out, so that the rows one returned can stand in for the rows
//! the other would. See [`ExecutionPlan::fingerprint`] for the rule of a node.
//!
//! A fingerprint covers rows as a set with repeats, and nothing else: two
//! nodes that share one may return their rows in different orders and in
//! different partitions, and one of them in an order that the other does not
//! keep. Whoever keys what it keeps by a fingerprint, for a reader that counts
//! on an order or on a partitioning, must add what the reader counts on to
//! the key.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use crate::display::DisplayableExecutionPlan;
use crate::{ExecutionPlan, ExecutionPlanProperties};

pub use datafusion_physical_expr_common::fingerprint::{
    Fingerprint, Fingerprinter, NoFingerprint, NodeFingerprint,
};

/// The fingerprint of a plan node, with those of its inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanFingerprint {
    /// The fingerprint of the node, or why it has none.
    pub fingerprint: Result<Fingerprint, NoFingerprint>,
    /// Whether the node, or a node under it, returns one of several results
    /// that are all valid: see [`NodeFingerprint::AnyValid`].
    pub any_valid: bool,
    /// Whether the node returns the states of an aggregation that no node
    /// has finished: see [`NodeFingerprint::Partial`]. Its fingerprint then
    /// tells its rows from those of other plans, and is that of no rows to
    /// keep.
    pub partial: bool,
    /// The fingerprints of the inputs of the node, in their order.
    pub inputs: Vec<PlanFingerprint>,
}

/// A rule that stands in for [`ExecutionPlan::fingerprint`] on the nodes it
/// returns a value for: for what a node holds that only its user can tell
/// apart, such as what a scan carries with each of its files.
pub type NodeRule<'a> = dyn Fn(
        &dyn ExecutionPlan,
        &mut Fingerprinter,
    ) -> Option<Result<NodeFingerprint, NoFingerprint>>
    + 'a;

/// A [`NodeRule`] that leaves every node to its own rule.
pub fn no_rule(
    _plan: &dyn ExecutionPlan,
    _state: &mut Fingerprinter,
) -> Option<Result<NodeFingerprint, NoFingerprint>> {
    None
}

/// The fingerprints of `plan` and of every node under it, under `salt`: see
/// [`Fingerprinter::new`].
///
/// A node has a fingerprint if it and every node under it have a rule, and if
/// every dynamic filter read under it is filled under it: what a node reads
/// through a filter that a node above it fills depends on when the filter is
/// filled.
pub fn fingerprint_plan(
    plan: &dyn ExecutionPlan,
    salt: &Fingerprint,
    rule: &NodeRule<'_>,
) -> PlanFingerprint {
    walk(plan, salt, rule).1
}

/// A [`NodeRule`] that the fingerprints of a query keep for its plans.
pub type QueryNodeRule = dyn Fn(
        &dyn ExecutionPlan,
        &mut Fingerprinter,
    ) -> Option<Result<NodeFingerprint, NoFingerprint>>
    + Send
    + Sync;

/// The fingerprints of the nodes of the plans of one query, under one salt and
/// one rule, each computed once for every part of the query that asks for it:
/// a node under many nodes that are asked about, such as a scan of many files,
/// is written once. Each is the one that [`fingerprint_plan`] has for the node.
///
/// A node is known by its identity. The fingerprints hold a weak reference to
/// each node they know: it keeps the place of the node in memory, so that no
/// other node takes its identity while they live, and it does not keep the
/// node. A node rewritten after it was asked about is replaced by a new node,
/// which is walked when it is first asked about; the nodes under it that the
/// rewrite kept are known. A node that reads a value that is not known yet
/// (see [`Fingerprinter::pending`]) is not kept, nor any node above it: it is
/// walked again whenever it is asked about, until the value is known.
pub struct PlanFingerprints {
    salt: Fingerprint,
    rule: Box<QueryNodeRule>,
    nodes: Mutex<HashMap<usize, Known>>,
}

/// What the fingerprints of a query know of a node.
struct Known {
    /// The node, whose place in memory this keeps.
    node: Weak<dyn ExecutionPlan>,
    walked: Arc<Walked>,
}

impl PlanFingerprints {
    /// The fingerprints of a query under `salt` and `rule`: see
    /// [`fingerprint_plan`].
    pub fn new(
        salt: Fingerprint,
        rule: impl Fn(
            &dyn ExecutionPlan,
            &mut Fingerprinter,
        ) -> Option<Result<NodeFingerprint, NoFingerprint>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            salt,
            rule: Box::new(rule),
            nodes: Mutex::default(),
        }
    }

    /// The fingerprint of `plan`, without those of the nodes under it.
    pub fn of(&self, plan: &Arc<dyn ExecutionPlan>) -> PlanFingerprint {
        self.walk(plan).plan(vec![])
    }

    /// The fingerprints of `plan` and of every node under it.
    pub fn plan(&self, plan: &Arc<dyn ExecutionPlan>) -> PlanFingerprint {
        let walked = self.walk(plan);
        let inputs = plan.children().into_iter().map(|input| self.plan(input));
        walked.plan(inputs.collect())
    }

    fn walk(&self, plan: &Arc<dyn ExecutionPlan>) -> Arc<Walked> {
        let at = Arc::as_ptr(plan).cast::<()>() as usize;
        let known = self.nodes.lock().get(&at).and_then(|known| {
            let same = std::ptr::addr_eq(known.node.as_ptr(), Arc::as_ptr(plan));
            same.then(|| Arc::clone(&known.walked))
        });
        if let Some(walked) = known {
            return walked;
        }
        let inputs = plan.children().into_iter().map(|input| self.walk(input));
        let inputs = inputs.collect::<Vec<_>>();
        let inputs = inputs.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let walked = walk_node(plan.as_ref(), &inputs, &self.salt, &*self.rule);
        let walked = Arc::new(walked);
        if walked.pending {
            return walked;
        }
        let mut nodes = self.nodes.lock();
        let known = nodes.entry(at).or_insert_with(|| Known {
            node: Arc::downgrade(plan),
            walked,
        });
        Arc::clone(&known.walked)
    }
}

struct Walked {
    /// The fingerprint of the node, or why it has none.
    fingerprint: Result<Fingerprint, NoFingerprint>,
    any_valid: bool,
    partial: bool,
    /// The digest of the node with those of its inputs, before asking where
    /// the dynamic filters read under it are filled.
    digest: Result<Fingerprint, NoFingerprint>,
    /// The dynamic filters read at the node and under it that no node so far
    /// fills, by expression id: once for each node that reads one, in the
    /// order of the nodes.
    dynamic: Vec<u64>,
    /// The dynamic filters that the node fills for the node that reads its
    /// rows, by expression id: see [`Fingerprinter::feed_dynamic`].
    fed: Vec<u64>,
    /// Whether the node returns states of which the node that finishes them
    /// makes one of several valid results: see
    /// [`Fingerprinter::any_valid_states`].
    any_valid_states: bool,
    /// Whether the node returns states only in that the number of times it
    /// returns each of its rows changes from one run to the next: see
    /// [`Fingerprinter::repeated_groups`].
    repeats: bool,
    /// Whether the node, or a node under it, returns its rows in no order
    /// that it keeps: see [`Fingerprinter::no_order`].
    no_order: bool,
    /// Whether the node, or a node under it, reads a value that is not known
    /// yet: see [`Fingerprinter::pending`].
    pending: bool,
}

impl Walked {
    /// The fingerprint of the node, with `inputs`, those of its inputs.
    fn plan(&self, inputs: Vec<PlanFingerprint>) -> PlanFingerprint {
        PlanFingerprint {
            fingerprint: self.fingerprint.clone(),
            any_valid: self.any_valid,
            partial: self.partial,
            inputs,
        }
    }
}

/// Writes the orders in which `plan` returns its rows, if it returns only the
/// first of them: which rows those are follows from the order they reach the
/// node in, and no node under it need have written that order, which a scan
/// has of its files. With `no_order`, a node under it keeps none, and the
/// first rows are those of no order, whatever the node says of them.
fn write_order_of_first_rows(
    plan: &dyn ExecutionPlan,
    no_order: bool,
    state: &mut Fingerprinter,
) -> Result<(), NoFingerprint> {
    if plan.fetch().is_none() {
        return Ok(());
    }
    if !no_order {
        for ordering in plan.equivalence_properties().oeq_class().iter() {
            state.write_bool(true);
            state.write_sort_exprs(ordering.iter())?;
        }
    }
    state.write_bool(false);
    Ok(())
}

/// The fingerprint of a node within one query, with those of its inputs: see
/// [`fingerprint_plan_in_query`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InQueryFingerprint {
    /// The digest of the node with its inputs, and the dynamic filters read at
    /// it and under it that no node under it fills, by expression id, once for
    /// each node that reads one in the order of the nodes; or why it has none.
    pub key: Result<(Fingerprint, Vec<u64>), NoFingerprint>,
    /// Whether the node returns the states of an aggregation that no node has
    /// finished.
    pub partial: bool,
    /// The fingerprints of the inputs of the node, in their order.
    pub inputs: Vec<InQueryFingerprint>,
}

/// The fingerprints of `plan` and of every node under it within one query, as
/// [`fingerprint_plan`] has them, except that a node that reads a dynamic
/// filter that a node above it fills has one too: its digest with the filters
/// it reads that way. Two nodes of one plan with the same such fingerprint read
/// the same data, the same filters and the same values, and return the same
/// rows, as the same plan run twice on the same data would; a node of another
/// plan, or of another run of the plan, reads other filters.
pub fn fingerprint_plan_in_query(
    plan: &dyn ExecutionPlan,
    salt: &Fingerprint,
    rule: &NodeRule<'_>,
) -> InQueryFingerprint {
    fn walk_in_query(
        plan: &dyn ExecutionPlan,
        salt: &Fingerprint,
        rule: &NodeRule<'_>,
    ) -> (Walked, InQueryFingerprint) {
        let (inputs, plans): (Vec<Walked>, Vec<InQueryFingerprint>) = plan
            .children()
            .into_iter()
            .map(|input| walk_in_query(input.as_ref(), salt, rule))
            .unzip();
        let walked = walk_node(plan, &inputs.iter().collect::<Vec<_>>(), salt, rule);
        let key = walked
            .digest
            .clone()
            .map(|digest| (digest, walked.dynamic.clone()));
        let fingerprint = InQueryFingerprint {
            key,
            partial: walked.partial,
            inputs: plans,
        };
        (walked, fingerprint)
    }
    walk_in_query(plan, salt, rule).1
}

/// What the walk knows of `plan` and of every node under it, and their
/// fingerprints.
fn walk(
    plan: &dyn ExecutionPlan,
    salt: &Fingerprint,
    rule: &NodeRule<'_>,
) -> (Walked, PlanFingerprint) {
    let (inputs, plans): (Vec<Walked>, Vec<PlanFingerprint>) = plan
        .children()
        .into_iter()
        .map(|input| walk(input.as_ref(), salt, rule))
        .unzip();
    let walked = walk_node(plan, &inputs.iter().collect::<Vec<_>>(), salt, rule);
    let plan = walked.plan(plans);
    (walked, plan)
}

/// What the walk knows of `plan`, of whose inputs it knows `inputs`.
fn walk_node(
    plan: &dyn ExecutionPlan,
    inputs: &[&Walked],
    salt: &Fingerprint,
    rule: &NodeRule<'_>,
) -> Walked {
    let mut state = Fingerprinter::new(salt);
    // Two kinds of node never share a fingerprint, whatever their rules
    // write.
    state.write_hash(&(plan as &dyn Any).type_id());
    let node = match rule(plan, &mut state) {
        Some(node) => node,
        None => plan.fingerprint(&mut state),
    };
    let no_order = state.has_no_order() || inputs.iter().any(|input| input.no_order);
    let node = node.and_then(|node| {
        write_order_of_first_rows(plan, no_order, &mut state).map(|()| node)
    });
    let any_valid = inputs.iter().any(|input| input.any_valid);
    let started = inputs.iter().any(|input| input.partial);
    // The states whose only repeats the node ignores, it finishes.
    let unfinished = inputs
        .iter()
        .enumerate()
        .filter(|(index, input)| {
            input.partial && !(input.repeats && state.ignores_repeats(*index))
        })
        .map(|(_, input)| *input)
        .collect::<Vec<_>>();
    // What it reads otherwise, it passes on only if it makes each of its rows
    // of single rows.
    let maps_rows =
        state.has_maps_rows() || matches!(node, Ok(NodeFingerprint::Transparent));
    let repeats_read = unfinished.iter().all(|input| input.repeats);
    let any_valid_states =
        state.has_any_valid_states() || inputs.iter().any(|input| input.any_valid_states);
    let (node, partial) = match node {
        Ok(NodeFingerprint::Finishing { .. }) if !started => (
            Err(NoFingerprint::new(format!(
                "{} finishes an aggregation that no node under it starts",
                plan.name()
            ))),
            false,
        ),
        // What the states under the node leave open, the node cannot close.
        Ok(NodeFingerprint::Finishing { any_valid }) => {
            match any_valid || any_valid_states {
                true => (Ok(NodeFingerprint::AnyValid), false),
                false => (Ok(NodeFingerprint::Deterministic), false),
            }
        }
        Ok(NodeFingerprint::Partial) => (Ok(NodeFingerprint::Deterministic), true),
        // Any other node over the states passes on rows that depend on them.
        node => (node, !unfinished.is_empty()),
    };
    let repeats = partial
        && !any_valid_states
        && repeats_read
        && (state.has_repeated_groups() || (maps_rows && !unfinished.is_empty()));
    let mut fed = state.fed().to_vec();
    let pending = state.is_pending() || inputs.iter().any(|input| input.pending);
    let (digest, dynamic, any_valid) = match node {
        Err(reason) => (Err(reason), vec![], any_valid),
        Ok(NodeFingerprint::Transparent) => match inputs {
            [input] => {
                // What its input feeds the node above, it passes on with the
                // rows.
                fed.extend(&input.fed);
                (input.digest.clone(), input.dynamic.clone(), any_valid)
            }
            _ => (
                Err(NoFingerprint::new(format!(
                    "{} passes rows on and has {} inputs",
                    plan.name(),
                    inputs.len()
                ))),
                vec![],
                any_valid,
            ),
        },
        Ok(kind) => {
            let any_valid = any_valid || kind == NodeFingerprint::AnyValid;
            match inputs.iter().find_map(|input| input.digest.as_ref().err()) {
                Some(reason) => (Err(reason.clone()), vec![], any_valid),
                None => {
                    let mut dynamic = state.dynamic().to_vec();
                    state.write_usize(inputs.len());
                    for input in inputs {
                        if let Ok(digest) = &input.digest {
                            state.write_fingerprint(digest);
                        }
                        dynamic.extend(&input.dynamic);
                    }
                    // A filter that the node fills, or that an input fills
                    // for it, is written as the places where the node and
                    // its inputs read it.
                    let mut produced = state.produced().to_vec();
                    for id in inputs.iter().flat_map(|input| &input.fed) {
                        if !produced.contains(id) {
                            produced.push(*id);
                        }
                    }
                    for id in produced {
                        let read = dynamic.iter().filter(|other| **other == id);
                        state.write_usize(read.count());
                        for (position, other) in dynamic.iter().enumerate() {
                            if *other == id {
                                state.write_usize(position);
                            }
                        }
                        dynamic.retain(|other| *other != id);
                    }
                    (Ok(state.finish()), dynamic, any_valid)
                }
            }
        }
    };
    let fingerprint = match &digest {
        Ok(_) if !dynamic.is_empty() => Err(NoFingerprint::new(
            "reads a dynamic filter that a node above it fills",
        )),
        digest => digest.clone(),
    };
    Walked {
        fingerprint,
        any_valid,
        partial,
        digest,
        dynamic,
        fed,
        any_valid_states: partial && any_valid_states,
        repeats,
        no_order,
        pending,
    }
}

impl PlanFingerprint {
    /// Displays `plan`, whose fingerprints these are, a node to a line: the
    /// fingerprint of the node, the node under its parent, and why it has no
    /// fingerprint if it has none for a reason of its own.
    pub fn display<'a>(&'a self, plan: &'a dyn ExecutionPlan) -> impl fmt::Display + 'a {
        struct Wrapper<'a> {
            fingerprint: &'a PlanFingerprint,
            plan: &'a dyn ExecutionPlan,
        }

        impl fmt::Display for Wrapper<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.fingerprint.fmt_node(self.plan, 0, f)
            }
        }

        Wrapper {
            fingerprint: self,
            plan,
        }
    }

    fn fmt_node(
        &self,
        plan: &dyn ExecutionPlan,
        depth: usize,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match &self.fingerprint {
            Ok(fingerprint) => write!(f, "{fingerprint}")?,
            Err(_) => write!(f, "{:<32}", "-")?,
        }
        let node = DisplayableExecutionPlan::new(plan).one_line().to_string();
        write!(f, "  {:depth$}{}", "", node.trim_end(), depth = depth * 2)?;
        match &self.fingerprint {
            Ok(_) if self.partial => writeln!(f, "  [states of an aggregation]")?,
            Ok(_) if self.any_valid => writeln!(f, "  [one of several valid results]")?,
            Ok(_) => writeln!(f)?,
            // The reason is shown at the node it comes from, and not at each
            // node above it.
            Err(reason)
                if self
                    .inputs
                    .iter()
                    .any(|input| input.fingerprint.as_ref().err() == Some(reason)) =>
            {
                writeln!(f)?
            }
            Err(reason) => writeln!(f, "  [no fingerprint: {reason}]")?,
        }
        self.inputs
            .iter()
            .zip(plan.children())
            .try_for_each(|(input, plan)| input.fmt_node(plan.as_ref(), depth + 1, f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::InputOrderMode;
    use crate::aggregates::{
        AggregateExec, AggregateMode, LimitOptions, PhysicalGroupBy,
    };
    use crate::buffer::BufferExec;
    #[expect(deprecated)]
    use crate::coalesce_batches::CoalesceBatchesExec;
    use crate::coalesce_partitions::CoalescePartitionsExec;
    use crate::coop::CooperativeExec;
    use crate::empty::EmptyExec;
    use crate::execution_plan::{
        ChildrenPropertiesMode, ReplaceChildrenOptions, reset_plan_states,
    };
    use crate::filter::{FilterExec, FilterExecBuilder};
    use crate::joins::utils::{ColumnIndex, JoinFilter};
    use crate::joins::{
        CrossJoinExec, HashJoinExec, HashJoinExecBuilder, NestedLoopJoinExec,
        PartitionMode,
    };
    use crate::limit::{GlobalLimitExec, LocalLimitExec};
    use crate::placeholder_row::PlaceholderRowExec;
    use crate::projection::{ProjectionExec, ProjectionExpr};
    use crate::repartition::RepartitionExec;
    use crate::scalar_subquery::{ScalarSubqueryExec, ScalarSubqueryLink};
    use crate::sorts::sort::SortExec;
    use crate::sorts::sort_preserving_merge::SortPreservingMergeExec;
    use crate::test::TestMemoryExec;
    use crate::union::{InterleaveExec, UnionExec};
    use crate::windows::{BoundedWindowAggExec, WindowAggExec, create_window_expr};

    use arrow::compute::{CastOptions, SortOptions};
    use datafusion_expr::physical_planning_context::{
        ScalarSubqueryResults, SubqueryIndex,
    };
    use datafusion_expr::{
        AggregateUDF, WindowFrame, WindowFrameBound, WindowFrameUnits,
        WindowFunctionDefinition,
    };
    use datafusion_functions_aggregate::any_value::any_value_udaf;
    use datafusion_functions_aggregate::approx_distinct::approx_distinct_udaf;
    use datafusion_functions_aggregate::bit_and_or_xor::bit_and_udaf;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::first_last::first_value_udaf;
    use datafusion_functions_aggregate::median::median_udaf;
    use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};
    use datafusion_functions_aggregate::sum::sum_udaf;
    use datafusion_functions_window::rank::rank_udwf;
    use datafusion_functions_window::row_number::row_number_udwf;
    use datafusion_physical_expr::aggregate::{
        AggregateExprBuilder, AggregateFunctionExpr,
    };
    use datafusion_physical_expr::scalar_subquery::ScalarSubqueryExpr;
    use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};

    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::config::ConfigOptions;
    use datafusion_common::metadata::FieldMetadata;
    use datafusion_common::{
        JoinSide, JoinType, NullEquality, ScalarValue, not_impl_err,
    };
    use datafusion_execution::TaskContext;
    use datafusion_expr::function::{AccumulatorArgs, PartitionEvaluatorFactory};
    use datafusion_expr::{
        Accumulator, AggregateUDFImpl, PartitionEvaluator, create_udaf, create_udf,
        create_udwf,
    };
    use datafusion_expr::{
        ColumnarValue, Operator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
        Volatility,
    };
    use datafusion_physical_expr::expressions::{
        BinaryExpr, CastExpr, Column, DynamicFilterPhysicalExpr, Literal, case, cast,
        in_list, is_not_null, is_null, like, lit, negative, not, try_cast,
    };
    use datafusion_physical_expr::{Partitioning, PhysicalExpr, ScalarFunctionExpr};

    type Plan = Arc<dyn ExecutionPlan>;

    fn of(plan: &Plan) -> PlanFingerprint {
        let salt = Fingerprint::from_bytes([1; 16]);
        let fingerprint = fingerprint_plan(plan.as_ref(), &salt, &no_rule);
        // Those of a query are the same, for every node.
        assert_eq!(PlanFingerprints::new(salt, no_rule).plan(plan), fingerprint);
        fingerprint
    }

    /// `fingerprint` without those of the inputs of its node.
    fn alone(mut fingerprint: PlanFingerprint) -> PlanFingerprint {
        fingerprint.inputs.clear();
        fingerprint
    }

    /// The fingerprints of a query, with the count of the nodes that they
    /// have walked.
    fn counted() -> (PlanFingerprints, Arc<AtomicUsize>) {
        let walked = Arc::new(AtomicUsize::new(0));
        let counts = Arc::clone(&walked);
        let fingerprints =
            PlanFingerprints::new(Fingerprint::from_bytes([1; 16]), move |_, _| {
                counts.fetch_add(1, Ordering::Relaxed);
                None
            });
        (fingerprints, walked)
    }

    fn schema(names: &[&str]) -> SchemaRef {
        let fields = names
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, true))
            .collect::<Vec<_>>();
        Arc::new(Schema::new(fields))
    }

    fn table(names: &[&str]) -> Plan {
        Arc::new(EmptyExec::new(schema(names)))
    }

    fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    fn compare(
        column: Arc<dyn PhysicalExpr>,
        op: Operator,
        value: i32,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(column, op, lit(value)))
    }

    fn filter(predicate: Arc<dyn PhysicalExpr>, input: Plan) -> Plan {
        Arc::new(FilterExec::try_new(predicate, input).unwrap())
    }

    fn project(alias: &str, input: Plan) -> Plan {
        let expr = ProjectionExpr {
            expr: column("a", 0),
            alias: alias.to_string(),
        };
        Arc::new(ProjectionExec::try_new(vec![expr], input).unwrap())
    }

    fn join(
        left: Plan,
        right: Plan,
        key: (&str, usize),
        join_type: JoinType,
        null_equality: NullEquality,
    ) -> HashJoinExec {
        HashJoinExec::try_new(
            left,
            right,
            vec![(column("a", 0), column(key.0, key.1))],
            None,
            &join_type,
            None,
            PartitionMode::CollectLeft,
            null_equality,
            false,
        )
        .unwrap()
    }

    fn inner(left: Plan, right: Plan) -> HashJoinExec {
        join(
            left,
            right,
            ("c", 0),
            JoinType::Inner,
            NullEquality::NullEqualsNothing,
        )
    }

    #[test]
    fn the_same_plan_has_the_same_fingerprint() {
        let plan = || {
            let left =
                filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
            Arc::new(inner(left, table(&["c", "d"]))) as Plan
        };
        let fingerprint = of(&plan());
        assert!(fingerprint.fingerprint.is_ok());
        assert!(!fingerprint.any_valid);
        assert_eq!(fingerprint, of(&plan()));
    }

    #[test]
    fn every_parameter_changes_the_fingerprint() {
        let a = || column("a", 0);
        let ab = || table(&["a", "b"]);
        let cd = || table(&["c", "d"]);
        let limited = FilterExec::try_new(compare(a(), Operator::Gt, 1), ab())
            .unwrap()
            .with_fetch(Some(3))
            .unwrap();
        let projecting = |projection: Vec<usize>| -> Plan {
            let filter = FilterExecBuilder::new(compare(a(), Operator::Gt, 1), ab())
                .apply_projection(Some(projection))
                .unwrap();
            Arc::new(filter.build().unwrap())
        };
        let plans: Vec<Plan> = vec![
            ab(),
            table(&["a", "c"]),
            projecting(vec![0]),
            projecting(vec![1]),
            projecting(vec![1, 0]),
            filter(compare(a(), Operator::Gt, 1), ab()),
            filter(compare(a(), Operator::Gt, 2), ab()),
            filter(compare(a(), Operator::Lt, 1), ab()),
            filter(compare(column("b", 1), Operator::Gt, 1), ab()),
            filter(compare(a(), Operator::Gt, 1), table(&["a", "c"])),
            limited,
            project("x", ab()),
            project("y", ab()),
            Arc::new(inner(ab(), cd())),
            Arc::new(inner(ab(), table(&["c", "e"]))),
            Arc::new(join(
                ab(),
                cd(),
                ("d", 1),
                JoinType::Inner,
                NullEquality::NullEqualsNothing,
            )),
            Arc::new(join(
                ab(),
                cd(),
                ("c", 0),
                JoinType::Left,
                NullEquality::NullEqualsNothing,
            )),
            Arc::new(join(
                ab(),
                cd(),
                ("c", 0),
                JoinType::Inner,
                NullEquality::NullEqualsNull,
            )),
            UnionExec::try_new(vec![ab(), ab()]).unwrap(),
        ];
        let fingerprints = plans
            .iter()
            .map(|plan| of(plan).fingerprint.unwrap())
            .collect::<HashSet<_>>();
        assert_eq!(fingerprints.len(), plans.len());
    }

    #[test]
    fn how_rows_are_laid_out_does_not_change_the_fingerprint() {
        let repartition = |input: Plan, partitions: usize| {
            let partitioning = Partitioning::RoundRobinBatch(partitions);
            Arc::new(RepartitionExec::try_new(input, partitioning).unwrap()) as Plan
        };
        let predicate = || compare(column("a", 0), Operator::Gt, 1);
        let plain = filter(predicate(), table(&["a", "b"]));
        let spread = filter(predicate(), repartition(table(&["a", "b"]), 4));
        let gathered: Plan = Arc::new(CoalescePartitionsExec::new(repartition(
            filter(predicate(), repartition(table(&["a", "b"]), 7)),
            3,
        )));
        let expected = of(&plain).fingerprint.unwrap();
        assert_eq!(of(&spread).fingerprint, Ok(expected));
        assert_eq!(of(&gathered).fingerprint, Ok(expected));
    }

    #[test]
    fn a_node_without_a_rule_has_no_fingerprint_and_neither_has_what_reads_it() {
        let memory: Plan =
            TestMemoryExec::try_new_exec(&[vec![]], schema(&["a", "b"]), None).unwrap();
        let plan = UnionExec::try_new(vec![
            table(&["a", "b"]),
            filter(compare(column("a", 0), Operator::Gt, 1), memory),
        ])
        .unwrap();
        let fingerprint = of(&plan);
        let reason = fingerprint.fingerprint.clone().unwrap_err();
        assert!(reason.reason().contains("TestMemoryExec"), "{reason}");
        assert!(fingerprint.inputs[0].fingerprint.is_ok());
        assert_eq!(fingerprint.inputs[1].fingerprint, Err(reason.clone()));
        assert_eq!(fingerprint.inputs[1].inputs[0].fingerprint, Err(reason));
    }

    #[test]
    fn a_limit_returns_one_of_several_valid_results() {
        let limit: Plan = Arc::new(GlobalLimitExec::new(table(&["a", "b"]), 0, Some(5)));
        let plan = filter(compare(column("a", 0), Operator::Gt, 1), limit);
        let fingerprint = of(&plan);
        assert!(fingerprint.fingerprint.is_ok());
        assert!(fingerprint.any_valid);
        assert!(fingerprint.inputs[0].any_valid);
        assert!(!fingerprint.inputs[0].inputs[0].any_valid);
    }

    #[test]
    #[expect(deprecated)]
    fn a_dynamic_filter_is_told_by_where_it_is_filled_and_read() {
        let dynamic = || {
            Arc::new(DynamicFilterPhysicalExpr::new(
                vec![column("c", 0)],
                lit(true),
            ))
        };
        // The join fills the filter that its probe side reads, or another.
        let plan = |read: bool| {
            let filled = dynamic();
            let other = dynamic();
            let predicate = if read { &filled } else { &other };
            let probe = filter(
                Arc::clone(predicate) as Arc<dyn PhysicalExpr>,
                table(&["c", "d"]),
            );
            let join = inner(table(&["a", "b"]), probe)
                .with_dynamic_filter_expr(Arc::clone(&filled))
                .unwrap();
            (Arc::new(join) as Plan, filled)
        };

        let (join, filled) = plan(true);
        let fingerprint = of(&join);
        assert!(fingerprint.fingerprint.is_ok());
        assert!(fingerprint.inputs[0].fingerprint.is_ok());
        let probe = fingerprint.inputs[1].fingerprint.clone().unwrap_err();
        assert!(probe.reason().contains("dynamic filter"), "{probe}");

        // Neither the identity of the filter nor what it holds counts.
        assert_eq!(of(&plan(true).0), fingerprint);
        filled.update(lit(false)).unwrap();
        assert_eq!(of(&join), fingerprint);

        // A filter that nothing in the plan fills leaves the plan without a
        // fingerprint.
        let unfilled = of(&plan(false).0);
        assert!(unfilled.fingerprint.is_err());
    }

    #[test]
    fn copies_that_read_the_same_unfilled_filter_share_an_in_query_key() {
        let dynamic = || {
            Arc::new(DynamicFilterPhysicalExpr::new(
                vec![column("c", 0)],
                lit(true),
            ))
        };
        let (same, other) = (dynamic(), dynamic());
        let copy = |read: &Arc<DynamicFilterPhysicalExpr>| {
            filter(
                Arc::clone(read) as Arc<dyn PhysicalExpr>,
                table(&["c", "d"]),
            )
        };
        let plan =
            UnionExec::try_new(vec![copy(&same), copy(&same), copy(&other)]).unwrap();
        let salt = Fingerprint::from_bytes([1; 16]);
        let keys = fingerprint_plan_in_query(plan.as_ref(), &salt, &no_rule);
        let [first, second, third] = keys.inputs.as_slice() else {
            panic!("three copies");
        };
        // The copies read the same filter: the same rows within the query.
        assert!(first.key.is_ok());
        assert_eq!(first.key, second.key);
        // Another filter may hold other values.
        assert_ne!(first.key, third.key);
        // Across queries what the filter holds is not known: no fingerprint.
        assert!(of(&plan).inputs[0].fingerprint.is_err());
        // A copy whose node has no rule has no key either.
        let memory: Plan =
            TestMemoryExec::try_new_exec(&[vec![]], schema(&["a", "b"]), None).unwrap();
        let keys = fingerprint_plan_in_query(memory.as_ref(), &salt, &no_rule);
        assert!(keys.key.is_err());
    }

    #[test]
    fn a_plan_is_displayed_with_its_fingerprints() {
        let memory: Plan =
            TestMemoryExec::try_new_exec(&[vec![]], schema(&["a", "b"]), None).unwrap();
        let plan = UnionExec::try_new(vec![table(&["a", "b"]), memory]).unwrap();
        let fingerprint = of(&plan);
        let displayed = fingerprint.display(plan.as_ref()).to_string();
        let lines = displayed.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 3, "{displayed}");
        assert!(lines[0].starts_with("-  "), "{displayed}");
        assert!(lines[0].contains("UnionExec"), "{displayed}");
        assert!(!lines[0].contains("no fingerprint"), "{displayed}");
        assert!(
            lines[2].contains("[no fingerprint: no rule for"),
            "{displayed}"
        );
        let table = fingerprint.inputs[0].fingerprint.clone().unwrap();
        assert!(
            lines[1].starts_with(&format!("{table}    EmptyExec")),
            "{displayed}"
        );
    }

    /// A table of two integers and a string.
    fn typed() -> Plan {
        Arc::new(EmptyExec::new(Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
            Field::new("s", DataType::Utf8, true),
        ]))))
    }

    /// The fingerprint of the rows of `expr` over the table.
    fn projected(expr: Arc<dyn PhysicalExpr>) -> Result<Fingerprint, NoFingerprint> {
        let expr = ProjectionExpr {
            expr,
            alias: "x".to_string(),
        };
        let plan: Plan = Arc::new(ProjectionExec::try_new(vec![expr], typed()).unwrap());
        of(&plan).fingerprint
    }

    fn value(value: ScalarValue) -> Arc<dyn PhysicalExpr> {
        Arc::new(Literal::new(value))
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct Function {
        name: &'static str,
        signature: Signature,
    }

    impl ScalarUDFImpl for Function {
        fn name(&self) -> &str {
            self.name
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _: &[DataType]) -> datafusion_common::Result<DataType> {
            Ok(DataType::Int32)
        }

        fn invoke_with_args(
            &self,
            args: ScalarFunctionArgs,
        ) -> datafusion_common::Result<ColumnarValue> {
            Ok(args.args[0].clone())
        }
    }

    fn call(name: &'static str, volatility: Volatility) -> Arc<dyn PhysicalExpr> {
        let function = Function {
            name,
            signature: Signature::exact(vec![DataType::Int32], volatility),
        };
        Arc::new(ScalarFunctionExpr::new(
            name,
            Arc::new(ScalarUDF::from(function)),
            vec![column("a", 0)],
            Arc::new(Field::new(name, DataType::Int32, true)),
            Arc::new(ConfigOptions::default()),
        ))
    }

    #[test]
    fn separate_registrations_with_the_same_udf_hash_have_distinct_keys() {
        let first = call("registered", Volatility::Immutable);
        let second = call("registered", Volatility::Immutable);
        let key = projected(Arc::clone(&first)).unwrap();
        assert_eq!(key, projected(first).unwrap());
        assert_ne!(key, projected(second).unwrap());
    }

    #[test]
    fn every_parameter_of_an_expression_changes_the_fingerprint() {
        let schema = typed().schema();
        let a = || column("a", 0);
        let b = || column("b", 1);
        let s = || column("s", 2);
        let binary = |left, op, right| {
            Arc::new(BinaryExpr::new(left, op, right)) as Arc<dyn PhysicalExpr>
        };
        let greater = || binary(a(), Operator::Gt, lit(1));
        let timestamp = |zone: Option<&str>| {
            value(ScalarValue::TimestampMicrosecond(
                Some(1),
                zone.map(Into::into),
            ))
        };
        let pattern = |negated, insensitive, pattern: &str| {
            like(negated, insensitive, s(), lit(pattern), &schema).unwrap()
        };
        let among = |values: &[i32], negated: bool| {
            let list = values.iter().map(|value| lit(*value)).collect();
            in_list(a(), list, &negated, &schema).unwrap()
        };
        let lenient = CastOptions {
            safe: true,
            ..Default::default()
        };
        let implicit = CastExpr::new(a(), DataType::Int64, None);
        let explicit = CastExpr::new_with_target_field(
            a(),
            Arc::clone(implicit.target_field()),
            None,
        );
        let described = FieldMetadata::new(
            std::iter::once(("unit".to_string(), "m".to_string())).collect(),
        );
        let returning = |data_type: DataType| -> Arc<dyn PhysicalExpr> {
            let function = Function {
                name: "f",
                signature: Signature::exact(vec![DataType::Int32], Volatility::Immutable),
            };
            Arc::new(ScalarFunctionExpr::new(
                "f",
                Arc::new(ScalarUDF::from(function)),
                vec![a()],
                Arc::new(Field::new("f", data_type, true)),
                Arc::new(ConfigOptions::default()),
            ))
        };
        let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
            // Values of the same digits and of different types.
            lit(1i32),
            lit(1i64),
            lit(2i32),
            value(ScalarValue::Date32(Some(1))),
            value(ScalarValue::Int32(None)),
            value(ScalarValue::Int64(None)),
            value(ScalarValue::Utf8(Some("x".into()))),
            value(ScalarValue::LargeUtf8(Some("x".into()))),
            value(ScalarValue::Utf8View(Some("x".into()))),
            value(ScalarValue::Utf8(Some(String::new()))),
            value(ScalarValue::Utf8(None)),
            value(ScalarValue::Float64(Some(0.0))),
            value(ScalarValue::Float64(Some(-0.0))),
            // NaNs of either sign and of other payloads: equality takes them
            // for one value, and orderings tell them apart.
            value(ScalarValue::Float64(Some(f64::NAN))),
            value(ScalarValue::Float64(Some(-f64::NAN))),
            value(ScalarValue::Float64(Some(f64::from_bits(
                f64::NAN.to_bits() | 1,
            )))),
            value(ScalarValue::Decimal128(Some(100), 10, 2)),
            value(ScalarValue::Decimal128(Some(100), 10, 3)),
            value(ScalarValue::Decimal128(Some(100), 11, 2)),
            timestamp(None),
            timestamp(Some("UTC")),
            timestamp(Some("+08:00")),
            // A value with what its field says of it.
            Arc::new(Literal::new_with_metadata(
                ScalarValue::Int32(Some(1)),
                Some(described),
            )),
            // Columns and what is computed from them.
            a(),
            b(),
            // How a cast fails, and the field it is told to return.
            Arc::new(CastExpr::new(a(), DataType::Int64, Some(lenient))),
            Arc::new(explicit),
            // The same columns added in another shape, and an addition that
            // fails when it overflows.
            binary(binary(a(), Operator::Plus, b()), Operator::Plus, a()),
            binary(a(), Operator::Plus, binary(b(), Operator::Plus, a())),
            Arc::new(
                BinaryExpr::new(a(), Operator::Plus, b()).with_fail_on_overflow(true),
            ),
            cast(a(), &schema, DataType::Int64).unwrap(),
            cast(a(), &schema, DataType::Float64).unwrap(),
            try_cast(a(), &schema, DataType::Int64).unwrap(),
            negative(a(), &schema).unwrap(),
            binary(a(), Operator::Plus, b()),
            binary(a(), Operator::Minus, b()),
            binary(b(), Operator::Minus, a()),
            // Predicates.
            greater(),
            not(greater()).unwrap(),
            is_null(a()).unwrap(),
            is_not_null(a()).unwrap(),
            is_null(b()).unwrap(),
            pattern(false, false, "x%"),
            pattern(true, false, "x%"),
            pattern(false, true, "x%"),
            pattern(false, false, "y%"),
            among(&[1, 2], false),
            among(&[1, 3], false),
            among(&[1, 2], true),
            among(&[1, 2, 3], false),
            // Branches.
            case(None, vec![(greater(), lit(1))], Some(lit(2))).unwrap(),
            case(None, vec![(greater(), lit(2))], Some(lit(1))).unwrap(),
            case(None, vec![(greater(), lit(1))], None).unwrap(),
            case(Some(a()), vec![(lit(1), lit(1))], Some(lit(2))).unwrap(),
            case(Some(a()), vec![(lit(1), lit(1)), (lit(2), lit(1))], None).unwrap(),
            // Functions.
            call("f", Volatility::Immutable),
            call("g", Volatility::Immutable),
            returning(DataType::Int64),
        ];
        let mut seen = HashMap::new();
        for expr in &exprs {
            let fingerprint = projected(Arc::clone(expr)).unwrap();
            if let Some(other) = seen.insert(fingerprint, expr.to_string()) {
                panic!("{expr} and {other} share a fingerprint");
            }
        }
        // The same expression made again has the same fingerprint.
        for expr in [greater(), value(ScalarValue::Float64(Some(f64::NAN)))] {
            let again = projected(Arc::clone(&expr)).unwrap();
            assert_eq!(projected(expr), Ok(again));
        }
        assert!(seen.contains_key(&projected(pattern(false, false, "x%")).unwrap()));
        // A column is told by its name and by its place, which a projection
        // takes to agree.
        let written = |expr: Arc<dyn PhysicalExpr>| {
            let mut state = Fingerprinter::part();
            state.write_expr(&expr).unwrap();
            state.finish()
        };
        assert_ne!(written(a()), written(column("b", 0)));
        assert_ne!(written(a()), written(column("a", 1)));
    }

    #[test]
    fn an_expression_whose_values_can_change_has_no_fingerprint() {
        let stable = projected(call("now", Volatility::Stable)).unwrap_err();
        assert!(stable.reason().contains("not an immutable"), "{stable}");
        assert!(projected(call("random", Volatility::Volatile)).is_err());
        // A function that is not immutable leaves what it is part of without
        // a fingerprint too.
        let part =
            BinaryExpr::new(call("random", Volatility::Volatile), Operator::Plus, lit(1));
        assert!(projected(Arc::new(part)).is_err());
        // The hash of a nested value is not the value.
        let list = ScalarValue::new_list_nullable(
            &[ScalarValue::Int32(Some(1))],
            &DataType::Int32,
        );
        let nested = projected(value(ScalarValue::List(list))).unwrap_err();
        assert!(nested.reason().contains("no rule for a value"), "{nested}");
    }

    #[test]
    fn every_parameter_of_a_join_changes_the_fingerprint() {
        let ab = || table(&["a", "b"]);
        let cd = || table(&["c", "d"]);
        let with = |change: &dyn Fn(HashJoinExecBuilder) -> HashJoinExecBuilder| {
            let on = vec![(column("a", 0), column("c", 0))];
            let builder = HashJoinExecBuilder::new(ab(), cd(), on, JoinType::Inner);
            let plan: Plan = Arc::new(change(builder).build().unwrap());
            of(&plan).fingerprint.unwrap()
        };
        let filter = |op: Operator, side: JoinSide| {
            let intermediate = schema(&["x", "y"]);
            let expression =
                Arc::new(BinaryExpr::new(column("x", 0), op, column("y", 1)));
            let indices = vec![
                ColumnIndex {
                    index: 1,
                    side: JoinSide::Left,
                },
                ColumnIndex { index: 1, side },
            ];
            Some(JoinFilter::new(expression, indices, intermediate))
        };
        let fingerprints = [
            with(&|join| join),
            with(&|join| join.with_filter(filter(Operator::Lt, JoinSide::Right))),
            with(&|join| join.with_filter(filter(Operator::Gt, JoinSide::Right))),
            with(&|join| join.with_filter(filter(Operator::Lt, JoinSide::Left))),
            with(&|join| join.with_projection(Some(vec![0, 2]))),
            with(&|join| join.with_projection(Some(vec![2, 0]))),
            with(&|join| join.with_null_equality(NullEquality::NullEqualsNull)),
            with(&|join| join.with_fetch(Some(5))),
        ];
        let distinct = fingerprints.iter().collect::<HashSet<_>>();
        assert_eq!(distinct.len(), fingerprints.len());
        // How the build side is hashed and partitioned changes no row.
        assert_eq!(
            with(&|join| join.with_partition_mode(PartitionMode::Partitioned)),
            fingerprints[0]
        );
    }

    /// How many keys of a null-aware join are the values of its `NOT IN`,
    /// and which are the keys of its correlation, changes its rows.
    #[test]
    fn the_value_keys_of_a_null_aware_join_change_the_fingerprint() {
        let with = |null_aware: bool, value_keys: usize| {
            let on = vec![
                (column("a", 0), column("c", 0)),
                (column("b", 1), column("d", 1)),
            ];
            let (left, right) = (table(&["a", "b"]), table(&["c", "d"]));
            let join = HashJoinExecBuilder::new(left, right, on, JoinType::LeftAnti)
                .with_partition_mode(PartitionMode::CollectLeft)
                .with_null_aware(null_aware)
                .with_null_aware_value_keys(value_keys)
                .build()
                .unwrap();
            of(&(Arc::new(join) as Plan)).fingerprint.unwrap()
        };
        let fingerprints = [with(false, 0), with(true, 1), with(true, 2)];
        let distinct = fingerprints.iter().collect::<HashSet<_>>();
        assert_eq!(distinct.len(), fingerprints.len());
    }

    #[test]
    fn the_inputs_of_a_node_are_told_apart_and_in_their_order() {
        let ab = || table(&["a", "b"]);
        let ac = || filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
        let union = |inputs: Vec<Plan>| of(&UnionExec::try_new(inputs).unwrap());
        let first = union(vec![ab(), ac()]);
        let swapped = union(vec![ac(), ab()]);
        assert_ne!(first.fingerprint, swapped.fingerprint);
        assert_ne!(first.fingerprint, union(vec![ab(), ab()]).fingerprint);
        assert_ne!(first.fingerprint, union(vec![ab(), ac(), ac()]).fingerprint);
        // A plan has the same fingerprint wherever it is an input.
        assert_eq!(first.inputs[0], swapped.inputs[1]);
        assert_eq!(first.inputs[0], of(&ab()));
    }

    #[test]
    fn the_salt_changes_the_fingerprint_of_every_node() {
        let plan = filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
        let other =
            fingerprint_plan(plan.as_ref(), &Fingerprint::from_bytes([2; 16]), &no_rule);
        let fingerprint = of(&plan);
        assert_ne!(fingerprint.fingerprint, other.fingerprint);
        assert_ne!(
            fingerprint.inputs[0].fingerprint,
            other.inputs[0].fingerprint
        );
    }

    #[test]
    fn a_rule_given_for_a_node_stands_in_for_its_own() {
        let plan = filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
        let salt = Fingerprint::from_bytes([1; 16]);
        let none = fingerprint_plan(plan.as_ref(), &salt, &|plan, _| {
            plan.is::<EmptyExec>()
                .then(|| Err(NoFingerprint::new("not this table")))
        });
        assert!(none.fingerprint.is_err());
        let other = fingerprint_plan(plan.as_ref(), &salt, &|plan, state| {
            plan.is::<EmptyExec>().then(|| {
                state.write_str("another table");
                Ok(NodeFingerprint::Deterministic)
            })
        });
        assert!(other.fingerprint.is_ok());
        assert_ne!(other.fingerprint, of(&plan).fingerprint);
    }

    #[test]
    fn a_limit_with_an_offset_is_told_from_one_without() {
        let limit = |skip, fetch| {
            let plan: Plan =
                Arc::new(GlobalLimitExec::new(table(&["a", "b"]), skip, fetch));
            of(&plan)
        };
        assert_ne!(limit(0, Some(5)).fingerprint, limit(1, Some(5)).fingerprint);
        assert_ne!(limit(0, Some(5)).fingerprint, limit(0, Some(6)).fingerprint);
        assert!(limit(1, None).any_valid);
        assert!(!limit(0, None).any_valid);
    }

    /// The fingerprints among `fingerprints`, each of which is one.
    fn distinct(
        fingerprints: &[Result<Fingerprint, NoFingerprint>],
    ) -> HashSet<Fingerprint> {
        let fingerprints = fingerprints.iter().cloned().map(Result::unwrap);
        fingerprints.collect()
    }

    /// A table of the columns `a` and `b`, both of `data_type`.
    fn numbers(data_type: DataType) -> Plan {
        let fields = ["a", "b"].map(|name| Field::new(name, data_type.clone(), true));
        Arc::new(EmptyExec::new(Arc::new(Schema::new(fields.to_vec()))))
    }

    fn aggregate_of(
        mode: AggregateMode,
        function: Arc<AggregateUDF>,
        alias: &str,
        distinct: bool,
        filter: Option<Arc<dyn PhysicalExpr>>,
        input: Plan,
    ) -> Plan {
        let input_schema = numbers(DataType::Int64).schema();
        let aggregate = AggregateExprBuilder::new(function, vec![column("b", 1)])
            .schema(Arc::clone(&input_schema))
            .alias(alias)
            .with_distinct(distinct)
            .build()
            .unwrap();
        let group_by =
            PhysicalGroupBy::new_single(vec![(column("a", 0), "a".to_string())]);
        let aggregate = AggregateExec::try_new(
            mode,
            group_by,
            vec![Arc::new(aggregate)],
            vec![filter],
            input,
            input_schema,
        );
        Arc::new(aggregate.unwrap())
    }

    /// The sums of the column `b` of `input` for each `a`.
    fn sums(mode: AggregateMode, input: Plan) -> Plan {
        aggregate_of(mode, sum_udaf(), "s", false, None, input)
    }

    fn repartitioned(input: Plan) -> Plan {
        let partitioning = Partitioning::Hash(vec![column("a", 0)], 4);
        Arc::new(RepartitionExec::try_new(input, partitioning).unwrap())
    }

    #[test]
    fn an_aggregation_in_two_steps_stands_for_its_rows_once_it_is_finished() {
        let rows = || numbers(DataType::Int64);
        let states = sums(AggregateMode::Partial, rows());
        let fingerprint = of(&states);
        assert!(fingerprint.fingerprint.is_ok());
        assert!(fingerprint.partial);
        assert!(!fingerprint.any_valid);
        // What passes the states on, or reads them, returns states too.
        let passed = of(&repartitioned(Arc::clone(&states)));
        assert!(passed.partial);
        assert_eq!(passed.fingerprint, fingerprint.fingerprint);
        let above = || -> Arc<dyn PhysicalExpr> {
            Arc::new(BinaryExpr::new(column("a", 0), Operator::Gt, lit(1i64)))
        };
        let read = filter(above(), Arc::clone(&states));
        assert!(of(&read).partial);

        let finished = |input: Plan| sums(AggregateMode::FinalPartitioned, input);
        let whole = of(&finished(repartitioned(Arc::clone(&states))));
        assert!(whole.fingerprint.is_ok());
        assert!(!whole.partial);
        assert!(!whole.any_valid);
        assert!(whole.inputs[0].partial);
        // In one partition or several, the aggregation is the same.
        let single = of(&sums(AggregateMode::Final, Arc::clone(&states)));
        assert!(!single.partial);
        assert_eq!(single.fingerprint, whole.fingerprint);
        // In one step it is another plan, of rows that follow from its input
        // as well.
        let once = of(&sums(AggregateMode::Single, rows()));
        assert!(once.fingerprint.is_ok());
        assert!(!once.partial && !once.any_valid);
        assert_ne!(once.fingerprint, whole.fingerprint);
        assert_eq!(
            once.fingerprint,
            of(&sums(AggregateMode::SinglePartitioned, rows())).fingerprint
        );
        // States merged on the way are states still.
        let merged = sums(AggregateMode::PartialReduce, Arc::clone(&states));
        assert!(of(&merged).partial);
        assert!(!of(&finished(merged)).partial);

        // A node that finishes what no node started has no fingerprint.
        let unstarted = of(&finished(rows()));
        let reason = unstarted.fingerprint.unwrap_err();
        assert!(
            reason.reason().contains("no node under it starts"),
            "{reason}"
        );
        // The rows that the aggregation is over tell it from another.
        let other = sums(AggregateMode::Partial, numbers(DataType::Int64));
        assert_eq!(of(&finished(other)).fingerprint, whole.fingerprint);
        let fewer = finished(sums(AggregateMode::Partial, filter(above(), rows())));
        assert_ne!(of(&fewer).fingerprint, whole.fingerprint);
    }

    /// The groups of the column `a` of `input`, without aggregates.
    fn groups(mode: AggregateMode, input: Plan) -> Plan {
        let input_schema = input.schema();
        let group_by =
            PhysicalGroupBy::new_single(vec![(column("a", 0), "a".to_string())]);
        let groups =
            AggregateExec::try_new(mode, group_by, vec![], vec![], input, input_schema);
        Arc::new(groups.unwrap())
    }

    #[test]
    fn groups_that_repeat_are_finished_by_a_node_that_ignores_repeats() {
        let rows = || numbers(DataType::Int64);
        let joined = |left: Plan, right: Plan, join_type| -> Plan {
            let nulls = NullEquality::NullEqualsNothing;
            Arc::new(join(left, right, ("a", 0), join_type, nulls))
        };
        // How many times each group is returned changes from run to run.
        let repeated = || repartitioned(groups(AggregateMode::Partial, rows()));
        assert!(of(&repeated()).partial);
        // It does as well in what is made of single rows of them.
        let positive = || -> Arc<dyn PhysicalExpr> {
            Arc::new(BinaryExpr::new(column("a", 0), Operator::Gt, lit(0i64)))
        };
        let mapped = || {
            let kept = project("a", filter(positive(), repeated()));
            joined(kept, rows(), JoinType::Inner)
        };
        assert!(of(&mapped()).partial);

        // The side that only filters the other finishes them, and only it.
        for (join_type, filters_right) in [
            (JoinType::LeftSemi, false),
            (JoinType::LeftAnti, false),
            (JoinType::LeftMark, false),
            (JoinType::RightSemi, true),
            (JoinType::RightAnti, true),
            (JoinType::RightMark, true),
        ] {
            for input in [repeated(), mapped()] {
                let on_left = of(&joined(Arc::clone(&input), rows(), join_type));
                let on_right = of(&joined(rows(), input, join_type));
                let (filtering, returned) = match filters_right {
                    true => (on_left, on_right),
                    false => (on_right, on_left),
                };
                assert!(filtering.fingerprint.is_ok(), "{join_type}");
                assert!(!filtering.partial && !filtering.any_valid, "{join_type}");
                assert!(returned.partial, "{join_type}");
            }
        }
        // So does an aggregation of the groups alone, not one of aggregates.
        assert!(!of(&groups(AggregateMode::Single, mapped())).partial);
        assert!(of(&sums(AggregateMode::Single, repeated())).partial);
        assert!(of(&groups(AggregateMode::Partial, repeated())).partial);

        // The states of aggregates do not only repeat, nor does what
        // aggregates or limits rows that repeat.
        let filtered_by = |input: Plan| {
            let plan = joined(rows(), input, JoinType::LeftSemi);
            of(&plan).partial
        };
        assert!(filtered_by(sums(AggregateMode::Partial, rows())));
        assert!(filtered_by(sums(AggregateMode::Partial, repeated())));
        assert!(filtered_by(sums(AggregateMode::Single, repeated())));
        let limited = GlobalLimitExec::new(repeated(), 0, Some(1));
        assert!(filtered_by(Arc::new(limited)));
        // Groups of repeated groups are groups that repeat.
        assert!(!filtered_by(groups(AggregateMode::Partial, repeated())));
    }

    #[test]
    #[expect(deprecated)]
    fn every_parameter_of_an_aggregation_changes_the_fingerprint() {
        let single = |function: Arc<AggregateUDF>, alias, distinct, filter| {
            let input = numbers(DataType::Int64);
            let mode = AggregateMode::Single;
            of(&aggregate_of(
                mode, function, alias, distinct, filter, input,
            ))
            .fingerprint
        };
        let positive = || Some(compare(column("b", 1), Operator::Gt, 0));
        let fingerprints = [
            single(sum_udaf(), "s", false, None),
            single(count_udaf(), "s", false, None),
            single(min_udaf(), "s", false, None),
            single(sum_udaf(), "t", false, None),
            single(sum_udaf(), "s", true, None),
            single(sum_udaf(), "s", false, positive()),
            single(
                sum_udaf(),
                "s",
                false,
                Some(compare(column("b", 1), Operator::Gt, 1)),
            ),
        ];
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
        assert_eq!(fingerprints[0], single(sum_udaf(), "s", false, None));

        // What an aggregate is told beyond its function: its argument, the
        // order of its rows, and how it reads them.
        let built =
            |argument: usize,
             change: &dyn Fn(AggregateExprBuilder) -> AggregateExprBuilder| {
                let input = numbers(DataType::Int64);
                let name = input.schema().field(argument).name().clone();
                let builder = AggregateExprBuilder::new(
                    first_value_udaf(),
                    vec![column(&name, argument)],
                );
                let builder = change(builder.schema(input.schema()).alias("s"));
                let group_by =
                    PhysicalGroupBy::new_single(vec![(column("a", 0), "a".to_string())]);
                let schema = input.schema();
                let aggregate = AggregateExec::try_new(
                    AggregateMode::Single,
                    group_by,
                    vec![Arc::new(builder.build().unwrap())],
                    vec![None],
                    input,
                    schema,
                );
                of(&(Arc::new(aggregate.unwrap()) as Plan)).fingerprint
            };
        let by = |name: &str, index, descending, nulls_first| {
            let options = SortOptions::new(descending, nulls_first);
            vec![PhysicalSortExpr::new(column(name, index), options)]
        };
        let fingerprints = [
            built(1, &|aggregate| aggregate),
            built(0, &|aggregate| aggregate),
            built(1, &|aggregate| aggregate.order_by(by("a", 0, false, false))),
            built(1, &|aggregate| aggregate.order_by(by("b", 1, false, false))),
            built(1, &|aggregate| aggregate.order_by(by("a", 0, true, false))),
            built(1, &|aggregate| aggregate.order_by(by("a", 0, false, true))),
            built(1, &|aggregate| aggregate.ignore_nulls()),
            built(1, &|aggregate| aggregate.reversed()),
        ];
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());

        // The step of an aggregation that returns states.
        let step = |mode| of(&sums(mode, numbers(DataType::Int64))).fingerprint;
        assert_ne!(
            step(AggregateMode::Partial),
            step(AggregateMode::PartialReduce)
        );

        // The sets of columns that rows are grouped by.
        let sets = |groups: &[[bool; 2]], has_grouping_set: bool, null: &str| {
            let input = numbers(DataType::Int64);
            let columns = ["a", "b"].iter().enumerate();
            let expr =
                columns.map(|(index, name)| (column(name, index), name.to_string()));
            let nulls = ["a", null]
                .map(|name| (value(ScalarValue::Int64(None)), name.to_string()));
            let group_by = PhysicalGroupBy::new(
                expr.collect(),
                nulls.to_vec(),
                groups.iter().map(|group| group.to_vec()).collect(),
                has_grouping_set,
            );
            let schema = input.schema();
            let aggregate = AggregateExec::try_new(
                AggregateMode::Single,
                group_by,
                vec![],
                vec![],
                input,
                schema,
            );
            of(&(Arc::new(aggregate.unwrap()) as Plan)).fingerprint
        };
        let fingerprints = [
            sets(&[[false, false]], true, "b"),
            sets(&[[false, false]], false, "b"),
            sets(&[[false, false]], true, "c"),
            sets(&[[false, true]], true, "b"),
            sets(&[[false, true], [true, false]], true, "b"),
            sets(&[[false, false], [true, true]], true, "b"),
        ];
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());

        // The groups, and with a limit how many of them.
        let input_schema = numbers(DataType::Int64).schema();
        let grouped = |group: usize, limit: Option<LimitOptions>| {
            let name = input_schema.field(group).name();
            let group_by =
                PhysicalGroupBy::new_single(vec![(column(name, group), name.clone())]);
            let aggregate = AggregateExec::try_new(
                AggregateMode::Single,
                group_by,
                vec![],
                vec![],
                numbers(DataType::Int64),
                Arc::clone(&input_schema),
            );
            let aggregate = aggregate.unwrap();
            of(&(Arc::new(aggregate.with_new_limit_options(limit)) as Plan))
        };
        let first = |limit| Some(LimitOptions::new(limit));
        assert!(grouped(0, None).fingerprint.is_ok());
        assert!(!grouped(0, None).any_valid);
        assert_ne!(grouped(0, None).fingerprint, grouped(1, None).fingerprint);
        // Which groups a limit keeps is one of several valid results.
        assert!(grouped(0, first(3)).any_valid);
        assert_ne!(
            grouped(0, None).fingerprint,
            grouped(0, first(3)).fingerprint
        );
        assert_ne!(
            grouped(0, first(2)).fingerprint,
            grouped(0, first(3)).fingerprint
        );
        // The first groups in an order, or the last, are not any of them.
        let ordered = |descending| Some(LimitOptions::new_with_order(3, descending));
        let fingerprints = [first(3), ordered(false), ordered(true)]
            .map(|limit| grouped(0, limit).fingerprint);
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
    }

    #[test]
    #[expect(deprecated)]
    fn states_cut_short_by_a_limit_finish_as_one_of_several_valid_results() {
        let input_schema = numbers(DataType::Int64).schema();
        let groups = |mode: AggregateMode, limit: Option<usize>, input: Plan| -> Plan {
            let group_by =
                PhysicalGroupBy::new_single(vec![(column("a", 0), "a".to_string())]);
            let aggregate = AggregateExec::try_new(
                mode,
                group_by,
                vec![],
                vec![],
                input,
                Arc::clone(&input_schema),
            );
            let limit = limit.map(LimitOptions::new);
            Arc::new(aggregate.unwrap().with_new_limit_options(limit))
        };
        let states =
            |limit| groups(AggregateMode::Partial, limit, numbers(DataType::Int64));
        let finished = |states: Plan| of(&groups(AggregateMode::Final, None, states));
        let whole = finished(states(None));
        assert!(whole.fingerprint.is_ok(), "{whole:?}");
        assert!(!whole.any_valid);
        // The node that finishes has no limit, and returns the groups that
        // the states under it happen to hold.
        let some = finished(states(Some(3)));
        assert!(some.fingerprint.is_ok(), "{some:?}");
        assert!(some.any_valid);
        assert!(!some.partial);
        assert_ne!(some.fingerprint, whole.fingerprint);
        // Whatever passes the states on, or merges them, on the way.
        assert!(finished(repartitioned(states(Some(3)))).any_valid);
        let merged = groups(AggregateMode::PartialReduce, None, states(Some(3)));
        assert!(finished(merged).any_valid);
        // Once the aggregation is finished, a node over it that starts
        // another has states that hold all of their groups.
        let again = groups(
            AggregateMode::Partial,
            None,
            groups(AggregateMode::Final, None, states(None)),
        );
        assert!(!finished(again).any_valid);
    }

    #[test]
    fn an_aggregate_that_depends_on_the_order_of_its_rows_returns_one_of_several_valid_results()
     {
        let any_valid = |function: Arc<AggregateUDF>| {
            let input = numbers(DataType::Int64);
            let single = AggregateMode::Single;
            let fingerprint =
                of(&aggregate_of(single, function, "s", false, None, input));
            assert!(fingerprint.fingerprint.is_ok());
            fingerprint.any_valid
        };
        assert!(!any_valid(sum_udaf()));
        assert!(!any_valid(count_udaf()));
        assert!(!any_valid(min_udaf()));
        assert!(!any_valid(max_udaf()));
        assert!(!any_valid(bit_and_udaf()));
        assert!(any_valid(median_udaf()));
        assert!(!any_valid(approx_distinct_udaf()));
        // Any one of the rows, whatever their order, is not the same row
        // each time.
        assert!(any_valid(any_value_udaf()));
        // A function is taken by what it says of itself, and not by its
        // name: one that says nothing depends on the order of its rows.
        for name in ["count", "min", "max"] {
            let signature =
                Signature::exact(vec![DataType::Int64], Volatility::Immutable);
            let function = AggregateUDF::from(Named { name, signature });
            assert!(any_valid(Arc::new(function)), "{name}");
        }
        // The first of rows in no order.
        assert!(any_valid(first_value_udaf()));
        // A sum of floating-point numbers, whose last digits depend on the
        // order they are added in.
        let floats = numbers(DataType::Float64);
        let aggregate = AggregateExprBuilder::new(sum_udaf(), vec![column("b", 1)])
            .schema(floats.schema())
            .alias("s")
            .build()
            .unwrap();
        let sums = |aggregate: AggregateFunctionExpr| {
            let group_by =
                PhysicalGroupBy::new_single(vec![(column("a", 0), "a".to_string())]);
            let single = AggregateMode::Single;
            let (aggregates, input) =
                (vec![Arc::new(aggregate)], numbers(DataType::Float64));
            let schema = input.schema();
            let sums = AggregateExec::try_new(
                single,
                group_by,
                aggregates,
                vec![None],
                input,
                schema,
            );
            of(&(Arc::new(sums.unwrap()) as Plan))
        };
        assert!(sums(aggregate).any_valid);
        // Float MIN retains the execution kernel’s NaN and signed-zero behavior.
        let least = AggregateExprBuilder::new(min_udaf(), vec![column("b", 1)])
            .schema(floats.schema())
            .alias("s")
            .build()
            .unwrap();
        assert!(sums(least).any_valid);
        // In two steps, the node that finishes the aggregation says so.
        let states = aggregate_of(
            AggregateMode::Partial,
            first_value_udaf(),
            "s",
            false,
            None,
            numbers(DataType::Int64),
        );
        assert!(!of(&states).any_valid);
        let finished = aggregate_of(
            AggregateMode::Final,
            first_value_udaf(),
            "s",
            false,
            None,
            states,
        );
        assert!(of(&finished).any_valid);
        assert!(!of(&finished).partial);
    }

    /// A window function that is never evaluated.
    #[derive(Debug)]
    struct NoEvaluator;

    impl PartitionEvaluator for NoEvaluator {}

    /// An aggregate function of another crate, under a name of its choice.
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct Named {
        name: &'static str,
        signature: Signature,
    }

    impl AggregateUDFImpl for Named {
        fn name(&self) -> &str {
            self.name
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _: &[DataType]) -> datafusion_common::Result<DataType> {
            Ok(DataType::Int64)
        }

        fn accumulator(
            &self,
            _: AccumulatorArgs,
        ) -> datafusion_common::Result<Box<dyn Accumulator>> {
            not_impl_err!("no accumulator")
        }
    }

    fn sorted(name: &str, index: usize, descending: bool, input: Plan) -> SortExec {
        let options = SortOptions::new(descending, false);
        let sort = PhysicalSortExpr::new(column(name, index), options);
        SortExec::new(LexOrdering::new(vec![sort]).unwrap(), input)
    }

    #[test]
    fn a_sort_is_told_by_its_order_and_by_the_rows_it_keeps() {
        let rows = || table(&["a", "b"]);
        let of_sort = |sort: SortExec| of(&(Arc::new(sort) as Plan));
        let ascending = of_sort(sorted("a", 0, false, rows()));
        assert!(ascending.fingerprint.is_ok());
        assert!(!ascending.any_valid);
        // The sort puts its rows in an order: it is not the plan of its input.
        assert_ne!(ascending.fingerprint, of(&rows()).fingerprint);
        assert_ne!(
            ascending.fingerprint,
            of_sort(sorted("a", 0, true, rows())).fingerprint
        );
        assert_ne!(
            ascending.fingerprint,
            of_sort(sorted("b", 1, false, rows())).fingerprint
        );
        // Sorting each partition or all of them leaves the same rows.
        let each = sorted("a", 0, false, rows()).with_preserve_partitioning(true);
        assert_eq!(ascending.fingerprint, of_sort(each).fingerprint);

        // The first rows are one of several valid results: of all the rows,
        // or of each partition.
        let first = of_sort(sorted("a", 0, false, rows()).with_fetch(Some(3)));
        assert!(first.fingerprint.is_ok());
        assert!(first.any_valid);
        assert_ne!(first.fingerprint, ascending.fingerprint);
        let more = sorted("a", 0, false, rows()).with_fetch(Some(4));
        assert_ne!(first.fingerprint, of_sort(more).fingerprint);
        let of_each = sorted("a", 0, false, rows())
            .with_preserve_partitioning(true)
            .with_fetch(Some(3));
        assert_ne!(first.fingerprint, of_sort(of_each).fingerprint);

        // A merge of sorted partitions.
        let merge = |descending: bool, fetch: Option<usize>| {
            let each =
                sorted("a", 0, descending, rows()).with_preserve_partitioning(true);
            let merge = SortPreservingMergeExec::new(each.expr().clone(), Arc::new(each));
            of(&(Arc::new(merge.with_fetch(fetch)) as Plan))
        };
        assert!(merge(false, None).fingerprint.is_ok());
        assert!(!merge(false, None).any_valid);
        assert_ne!(merge(false, None).fingerprint, ascending.fingerprint);
        assert_ne!(
            merge(false, None).fingerprint,
            merge(true, None).fingerprint
        );
        assert!(merge(false, Some(3)).any_valid);
        assert_ne!(
            merge(false, Some(3)).fingerprint,
            merge(false, None).fingerprint
        );
        assert_ne!(
            merge(false, Some(3)).fingerprint,
            merge(false, Some(4)).fingerprint
        );
    }

    #[test]
    fn joins_without_keys_are_told_by_their_inputs_and_their_filter() {
        let cross = |left: Plan, right: Plan| {
            of(&(Arc::new(CrossJoinExec::new(left, right)) as Plan))
        };
        let both = cross(table(&["a", "b"]), table(&["c", "d"]));
        assert!(both.fingerprint.is_ok());
        assert!(!both.any_valid);
        assert_eq!(both, cross(table(&["a", "b"]), table(&["c", "d"])));
        assert_ne!(
            both.fingerprint,
            cross(table(&["c", "d"]), table(&["a", "b"])).fingerprint
        );

        let nested = |join_type: JoinType,
                      value: Option<i32>,
                      projection: Option<Vec<usize>>| {
            let filter = value.map(|value| {
                JoinFilter::new(
                    compare(column("a", 0), Operator::Gt, value),
                    vec![ColumnIndex {
                        index: 0,
                        side: JoinSide::Left,
                    }],
                    schema(&["a"]),
                )
            });
            let (left, right) = (table(&["a", "b"]), table(&["c", "d"]));
            let join =
                NestedLoopJoinExec::try_new(left, right, filter, &join_type, projection);
            of(&(Arc::new(join.unwrap()) as Plan)).fingerprint
        };
        let fingerprints = [
            nested(JoinType::Inner, None, None),
            nested(JoinType::Left, None, None),
            nested(JoinType::Inner, Some(1), None),
            nested(JoinType::Inner, Some(2), None),
            nested(JoinType::Inner, Some(1), Some(vec![0, 2])),
            both.fingerprint.clone(),
        ];
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
        assert_eq!(fingerprints[2], nested(JoinType::Inner, Some(1), None));
    }

    #[test]
    fn a_scalar_subquery_is_told_by_its_plan_and_by_where_its_value_is_read() {
        // The rows of a table whose `a` is above the value of the subquery
        // `read`, of the two subqueries `first` and `second`.
        let plan = |read: usize, first: Plan, second: Plan| -> (Plan, Plan) {
            let results = ScalarSubqueryResults::new(2);
            let value = ScalarSubqueryExpr::new(
                DataType::Int32,
                true,
                SubqueryIndex::new(read),
                results.clone(),
            );
            let above = BinaryExpr::new(column("a", 0), Operator::Gt, Arc::new(value));
            let rows = filter(Arc::new(above), table(&["a", "b"]));
            let subqueries = [first, second].into_iter().enumerate();
            let subqueries = subqueries.map(|(index, plan)| ScalarSubqueryLink {
                plan,
                index: SubqueryIndex::new(index),
            });
            let node =
                ScalarSubqueryExec::new(Arc::clone(&rows), subqueries.collect(), results);
            (Arc::new(node), rows)
        };
        let one = || project("x", table(&["a"]));
        let other = || {
            project(
                "x",
                filter(compare(column("a", 0), Operator::Gt, 1), table(&["a"])),
            )
        };

        let (whole, rows) = plan(0, one(), other());
        // What reads the value has no fingerprint without the node that
        // evaluates the subquery.
        let reason = of(&rows).fingerprint.unwrap_err();
        assert!(
            reason.reason().contains("a node above it fills"),
            "{reason}"
        );
        let fingerprint = of(&whole);
        assert!(fingerprint.fingerprint.is_ok(), "{fingerprint:?}");
        assert!(!fingerprint.any_valid);
        // The same plan built again keeps its results elsewhere.
        assert_eq!(
            fingerprint.fingerprint,
            of(&plan(0, one(), other()).0).fingerprint
        );
        // Another subquery read, another subquery at the place that is read,
        // and another one beside it.
        let fingerprints = [
            fingerprint.fingerprint,
            of(&plan(1, one(), other()).0).fingerprint,
            of(&plan(0, other(), one()).0).fingerprint,
            of(&plan(0, one(), one()).0).fingerprint,
            of(&plan(1, one(), one()).0).fingerprint,
        ];
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
        // A subquery that returns one of several valid values.
        let limited: Plan = Arc::new(GlobalLimitExec::new(one(), 0, Some(1)));
        assert!(of(&plan(0, limited, other()).0).any_valid);
    }

    /// The field of the value of a subquery, as its metadata, is the field
    /// of what reads it.
    #[test]
    fn a_scalar_subquery_is_told_by_the_metadata_of_its_value() {
        let projected_value = |metadata: Option<FieldMetadata>| {
            let results = ScalarSubqueryResults::new(1);
            let value = ScalarValue::Int32(Some(1));
            results.set(SubqueryIndex::new(0), value).unwrap();
            let value = ScalarSubqueryExpr::new_with_metadata(
                DataType::Int32,
                true,
                metadata,
                SubqueryIndex::new(0),
                results,
            );
            projected(Arc::new(value)).unwrap()
        };
        let described = FieldMetadata::new(
            std::iter::once(("unit".to_string(), "m".to_string())).collect(),
        );
        assert_eq!(projected_value(None), projected_value(None));
        assert_ne!(projected_value(None), projected_value(Some(described)));
    }

    /// Which groups a top-k aggregation keeps depends on where it places
    /// the groups whose value is NULL.
    #[test]
    fn a_top_k_aggregation_is_told_by_where_its_nulls_go() {
        let fields = ["a", "b"].map(|name| Field::new(name, DataType::Int64, false));
        let input_schema = Arc::new(Schema::new(fields.to_vec()));
        let top = |nulls_first: bool| {
            let input: Plan = Arc::new(EmptyExec::new(Arc::clone(&input_schema)));
            let min = AggregateExprBuilder::new(min_udaf(), vec![column("b", 1)])
                .schema(Arc::clone(&input_schema))
                .alias("m")
                .build()
                .unwrap();
            let group_by =
                PhysicalGroupBy::new_single(vec![(column("a", 0), "a".to_string())]);
            let aggregate = AggregateExec::try_new(
                AggregateMode::Single,
                group_by,
                vec![Arc::new(min)],
                vec![None],
                input,
                Arc::clone(&input_schema),
            )
            .unwrap();
            let options = SortOptions {
                descending: false,
                nulls_first,
            };
            let top = aggregate.try_optimize_topk(3, "m", options).unwrap().data;
            of(&(Arc::new(top) as Plan))
        };
        let (first, last) = (top(true), top(false));
        assert!(first.fingerprint.is_ok(), "{first:?}");
        assert!(first.any_valid);
        assert_ne!(first.fingerprint, last.fingerprint);
    }

    #[test]
    fn a_scalar_subquery_that_has_returned_is_told_by_its_value() {
        // The rows of a table whose `a` is above the value of a subquery
        // that returned `value`, if it has returned.
        let rows = |value: Option<i32>| -> Plan {
            let results = ScalarSubqueryResults::new(1);
            if let Some(value) = value {
                let value = ScalarValue::Int32(Some(value));
                results.set(SubqueryIndex::new(0), value).unwrap();
            }
            let value = ScalarSubqueryExpr::new(
                DataType::Int32,
                true,
                SubqueryIndex::new(0),
                results,
            );
            let above = BinaryExpr::new(column("a", 0), Operator::Gt, Arc::new(value));
            filter(Arc::new(above), table(&["a", "b"]))
        };
        assert!(of(&rows(None)).fingerprint.is_err());
        // With its value, the rows follow from the plan, wherever the node
        // that evaluated the subquery is.
        let one = of(&rows(Some(1)));
        assert!(one.fingerprint.is_ok(), "{one:?}");
        assert_eq!(one, of(&rows(Some(1))));
        assert_ne!(one.fingerprint, of(&rows(Some(2))).fingerprint);
    }

    /// Reads the dynamic filter `id` with its rows if it does not feed it,
    /// as a node that reads what another process filters does; if it feeds
    /// it, passes on its rows and feeds the filter to the node above it.
    #[derive(Debug)]
    struct Sideways {
        rows: Plan,
        feeds: bool,
        id: u64,
    }

    impl crate::DisplayAs for Sideways {
        fn fmt_as(
            &self,
            _t: crate::DisplayFormatType,
            f: &mut fmt::Formatter,
        ) -> fmt::Result {
            write!(f, "Sideways")
        }
    }

    impl ExecutionPlan for Sideways {
        fn name(&self) -> &'static str {
            "Sideways"
        }

        fn properties(&self) -> &Arc<crate::PlanProperties> {
            self.rows.properties()
        }

        fn fingerprint(
            &self,
            state: &mut Fingerprinter,
        ) -> Result<NodeFingerprint, NoFingerprint> {
            if self.feeds {
                state.feed_dynamic(self.id);
                return Ok(NodeFingerprint::Transparent);
            }
            state.write_dynamic(self.id);
            Ok(NodeFingerprint::Deterministic)
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            match self.feeds {
                true => vec![&self.rows],
                false => vec![],
            }
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(
                &Arc<dyn PhysicalExpr>,
            ) -> datafusion_common::Result<
                datafusion_common::tree_node::TreeNodeRecursion,
            >,
        ) -> datafusion_common::Result<datafusion_common::tree_node::TreeNodeRecursion>
        {
            Ok(datafusion_common::tree_node::TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            _children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> datafusion_common::Result<datafusion_execution::SendableRecordBatchStream>
        {
            self.rows.execute(partition, context)
        }
    }

    #[test]
    fn a_filter_that_an_input_feeds_is_filled_by_the_node_that_reads_the_input() {
        let reads = |id: u64| -> Plan {
            Arc::new(Sideways {
                rows: table(&["c", "d"]),
                feeds: false,
                id,
            })
        };
        let feeds = |id: u64| -> Plan {
            Arc::new(Sideways {
                rows: table(&["a", "b"]),
                feeds: true,
                id,
            })
        };
        let joined = |left: Plan, right: Plan| -> Plan { Arc::new(inner(left, right)) };
        // What reads the filter has no fingerprint of its own, nor under a
        // join whose build side feeds no filter, or another.
        for plan in [
            reads(7),
            joined(table(&["a", "b"]), reads(7)),
            joined(feeds(8), reads(7)),
        ] {
            let reason = of(&plan).fingerprint.unwrap_err();
            assert!(
                reason.reason().contains("a node above it fills"),
                "{reason}"
            );
        }
        // The join that reads the rows of the node that feeds the filter
        // fills it, and so has a fingerprint: by where the filter is read,
        // and not by its id.
        let fed = of(&joined(feeds(7), reads(7)));
        assert!(fed.fingerprint.is_ok(), "{fed:?}");
        assert_eq!(fed.fingerprint, of(&joined(feeds(9), reads(9))).fingerprint);
        let plain = of(&joined(table(&["a", "b"]), table(&["c", "d"])));
        assert_ne!(fed.fingerprint, plain.fingerprint);
        // Under the join, what reads the filter still has none.
        assert!(fed.inputs[1].fingerprint.is_err());
        // The filter is fed to the node that reads the rows, and to no node
        // further up.
        let far = joined(project("a", feeds(7)), reads(7));
        assert!(of(&far).fingerprint.is_err());
    }

    /// The node of the window function `function` of the rows of a table,
    /// over frames of rows if `bounded`.
    fn window(
        function: WindowFunctionDefinition,
        partition: usize,
        descending: bool,
        bounded: bool,
    ) -> PlanFingerprint {
        let frame = match bounded {
            true => WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
                WindowFrameBound::CurrentRow,
            ),
            false => WindowFrame::new(Some(false)),
        };
        window_over(function, partition, descending, bounded, frame, false, None)
    }

    /// The node of the window function `function` of the rows of a table
    /// over `frame`, which skips nulls with `ignore_nulls` and reads the
    /// rows that pass `filter`.
    fn window_over(
        function: WindowFunctionDefinition,
        partition: usize,
        descending: bool,
        bounded: bool,
        frame: WindowFrame,
        ignore_nulls: bool,
        filter: Option<Arc<dyn PhysicalExpr>>,
    ) -> PlanFingerprint {
        let input = numbers(DataType::Int64);
        let names = ["a", "b"];
        let order =
            PhysicalSortExpr::new(column("b", 1), SortOptions::new(descending, false));
        let expr = create_window_expr(
            &function,
            "w".to_string(),
            &[column("b", 1)],
            &[column(names[partition], partition)],
            &[order],
            Arc::new(frame),
            input.schema(),
            ignore_nulls,
            false,
            filter,
        )
        .unwrap();
        let node: Plan = match bounded {
            true => Arc::new(
                BoundedWindowAggExec::try_new(
                    vec![expr],
                    input,
                    InputOrderMode::Linear,
                    true,
                )
                .unwrap(),
            ),
            false => Arc::new(WindowAggExec::try_new(vec![expr], input, true).unwrap()),
        };
        of(&node)
    }

    #[test]
    fn every_parameter_of_a_window_changes_the_fingerprint() {
        let sum = || WindowFunctionDefinition::AggregateUDF(sum_udaf());
        let count = || WindowFunctionDefinition::AggregateUDF(count_udaf());
        let fingerprints = [
            window(sum(), 0, false, false),
            window(count(), 0, false, false),
            window(sum(), 1, false, false),
            window(sum(), 0, true, false),
            window(sum(), 0, false, true),
            window(count(), 0, false, true),
        ];
        for fingerprint in &fingerprints {
            assert!(fingerprint.fingerprint.is_ok(), "{fingerprint:?}");
            // Rows that sort alike take one another's place in a frame.
            assert!(fingerprint.any_valid);
        }
        let distinct = distinct(&fingerprints.clone().map(|window| window.fingerprint));
        assert_eq!(distinct.len(), fingerprints.len());
        assert_eq!(fingerprints[0], window(sum(), 0, false, false));

        // A window function of its own kind.
        let numbered = || WindowFunctionDefinition::WindowUDF(row_number_udwf());
        let ranked = || WindowFunctionDefinition::WindowUDF(rank_udwf());
        let number = window(numbered(), 0, false, true);
        assert!(number.fingerprint.is_ok(), "{number:?}");
        assert_ne!(
            number.fingerprint,
            window(ranked(), 0, false, true).fingerprint
        );
        assert_ne!(
            number.fingerprint,
            window(numbered(), 1, false, true).fingerprint
        );
        assert!(!distinct.contains(&number.fingerprint.unwrap()));

        // How a function reads its rows: all of them or those that are not
        // null, and those that pass a filter.
        let read = |function, ignore_nulls, filter| {
            let frame = WindowFrame::new(Some(false));
            window_over(function, 0, false, false, frame, ignore_nulls, filter)
                .fingerprint
        };
        let positive = |value| Some(compare(column("b", 1), Operator::Gt, value));
        let fingerprints = [
            read(sum(), false, None),
            read(sum(), true, None),
            read(sum(), false, positive(0)),
            read(sum(), false, positive(1)),
            read(numbered(), false, None),
            read(numbered(), true, None),
        ];
        let read = fingerprints.iter().cloned().map(Result::unwrap);
        assert_eq!(read.collect::<HashSet<_>>().len(), fingerprints.len());
    }

    #[test]
    fn a_frame_is_told_by_its_units_and_by_its_bounds_with_their_types() {
        use WindowFrameBound::{CurrentRow, Following, Preceding};
        use WindowFrameUnits::{Groups, Range, Rows};
        let rows = |count| ScalarValue::UInt64(Some(count));
        let frames = || {
            [
                (Rows, Preceding(rows(1)), CurrentRow),
                (Rows, Preceding(rows(2)), CurrentRow),
                (Rows, Preceding(rows(1)), Following(rows(1))),
                (Rows, CurrentRow, Following(rows(1))),
                (Groups, Preceding(rows(1)), CurrentRow),
                (Range, Preceding(rows(1)), CurrentRow),
                // The same digits in another type, and in another unit.
                (Range, Preceding(ScalarValue::Int64(Some(1))), CurrentRow),
                (
                    Range,
                    Preceding(ScalarValue::DurationSecond(Some(1))),
                    CurrentRow,
                ),
                (
                    Range,
                    Preceding(ScalarValue::DurationMillisecond(Some(1))),
                    CurrentRow,
                ),
                // From the first row of the partition.
                (Rows, Preceding(ScalarValue::UInt64(None)), CurrentRow),
                (
                    Rows,
                    Preceding(ScalarValue::UInt64(None)),
                    Following(rows(1)),
                ),
                (
                    Range,
                    Preceding(ScalarValue::UInt64(None)),
                    Following(ScalarValue::DurationSecond(Some(1))),
                ),
                (
                    Range,
                    Preceding(ScalarValue::UInt64(None)),
                    Following(ScalarValue::DurationMillisecond(Some(1))),
                ),
            ]
        };
        // An aggregate over frames that slide and over frames that grow, and
        // a window function of its own kind.
        let functions = [
            WindowFunctionDefinition::AggregateUDF(sum_udaf()),
            WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        ];
        for function in functions {
            let fingerprints = frames().map(|(units, start, end)| {
                let frame = WindowFrame::new_bounds(units, start, end);
                window_over(function.clone(), 0, false, true, frame, false, None)
                    .fingerprint
            });
            assert_eq!(
                distinct(&fingerprints).len(),
                fingerprints.len(),
                "{function}"
            );
        }
    }

    #[test]
    fn a_function_made_of_a_closure_has_no_fingerprint() {
        // Two closures are told apart by where they are, and one made once
        // another is gone can be where it was.
        let scalar = create_udf(
            "f",
            vec![DataType::Int32],
            DataType::Int32,
            Volatility::Immutable,
            Arc::new(|args: &[ColumnarValue]| Ok(args[0].clone())),
        );
        let scalar = ScalarFunctionExpr::new(
            "f",
            Arc::new(scalar.with_aliases(["alias"]).with_aliases(["another"])),
            vec![column("a", 0)],
            Arc::new(Field::new("f", DataType::Int32, true)),
            Arc::new(ConfigOptions::default()),
        );
        let reason = projected(Arc::new(scalar)).unwrap_err();
        assert!(reason.reason().contains("closure"), "{reason}");

        let aggregate = create_udaf(
            "f",
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Immutable,
            Arc::new(|_| not_impl_err!("no accumulator")),
            Arc::new(vec![DataType::Int64]),
        );
        let aggregate = aggregate_of(
            AggregateMode::Single,
            Arc::new(aggregate.with_aliases(["alias"])),
            "s",
            false,
            None,
            numbers(DataType::Int64),
        );
        let reason = of(&aggregate).fingerprint.unwrap_err();
        assert!(reason.reason().contains("closure"), "{reason}");

        let window = |volatility| {
            let evaluator: PartitionEvaluatorFactory =
                Arc::new(|| Ok(Box::new(NoEvaluator)));
            let (argument, returns) = (DataType::Int64, Arc::new(DataType::Int64));
            let function = create_udwf("f", argument, returns, volatility, evaluator);
            let function = WindowFunctionDefinition::WindowUDF(Arc::new(
                function.with_aliases(["alias"]),
            ));
            window(function, 0, false, true).fingerprint.unwrap_err()
        };
        let reason = window(Volatility::Immutable);
        assert!(reason.reason().contains("closure"), "{reason}");
        // A window function whose values can change has none either.
        let reason = window(Volatility::Volatile);
        assert!(reason.reason().contains("not an immutable"), "{reason}");
    }

    fn ordered_by(name: &str, index: usize) -> Option<LexOrdering> {
        let options = SortOptions::new(false, false);
        LexOrdering::new(vec![PhysicalSortExpr::new(column(name, index), options)])
    }

    #[test]
    fn a_limit_is_told_by_the_order_of_its_input() {
        // A table that keeps to the order of its rows without writing it, as
        // a scan of files does.
        let rows = |ordering: Option<LexOrdering>| -> Plan {
            let rows = TestMemoryExec::try_new(&[vec![]], schema(&["a", "b"]), None)
                .unwrap()
                .try_with_sort_information(ordering.into_iter().collect())
                .unwrap();
            Arc::new(TestMemoryExec::update_cache(&Arc::new(rows)))
        };
        let of = |plan: Plan| {
            let salt = Fingerprint::from_bytes([1; 16]);
            let rule = |plan: &dyn ExecutionPlan, _: &mut Fingerprinter| {
                plan.is::<TestMemoryExec>()
                    .then_some(Ok(NodeFingerprint::Deterministic))
            };
            fingerprint_plan(plan.as_ref(), &salt, &rule)
        };
        let global = |ordering: Option<LexOrdering>| {
            of(Arc::new(GlobalLimitExec::new(rows(ordering), 0, Some(5))))
        };
        let local = |ordering: Option<LexOrdering>, fetch: usize| {
            of(Arc::new(LocalLimitExec::new(rows(ordering), fetch)))
        };
        // The first rows in an order are not the first rows in no order, nor
        // those in another.
        let limits = [
            global(None),
            global(ordered_by("a", 0)),
            global(ordered_by("b", 1)),
            local(None, 5),
            local(ordered_by("a", 0), 5),
            local(ordered_by("b", 1), 5),
            local(None, 6),
        ];
        for limit in &limits {
            assert!(limit.fingerprint.is_ok(), "{limit:?}");
            // Rows that sort alike stand in for one another.
            assert!(limit.any_valid);
        }
        let fingerprints = limits.clone().map(|limit| limit.fingerprint);
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
        assert_eq!(limits[1], global(ordered_by("a", 0)));
        assert_eq!(limits[4], local(ordered_by("a", 0), 5));
    }

    #[test]
    #[expect(deprecated)]
    fn the_first_rows_of_a_node_are_told_by_the_order_they_come_in() {
        // A table that does not write the order of its rows, as a scan of
        // files does not, and that keeps to the order or does not.
        let rows = |ordering: Option<LexOrdering>| -> Plan {
            let rows = TestMemoryExec::try_new(&[vec![]], schema(&["a", "b"]), None)
                .unwrap()
                .try_with_sort_information(ordering.into_iter().collect())
                .unwrap();
            Arc::new(TestMemoryExec::update_cache(&Arc::new(rows)))
        };
        let of = |plan: Plan, kept: bool| {
            let salt = Fingerprint::from_bytes([1; 16]);
            let rule = |plan: &dyn ExecutionPlan, state: &mut Fingerprinter| {
                plan.is::<TestMemoryExec>().then(|| {
                    if !kept {
                        state.no_order();
                    }
                    Ok(NodeFingerprint::Deterministic)
                })
            };
            fingerprint_plan(plan.as_ref(), &salt, &rule).fingerprint
        };
        let above = || compare(column("a", 0), Operator::Gt, 1);
        let fetching = |plan: Plan| plan.with_fetch(Some(3)).unwrap();
        type Node = (&'static str, fn(Plan) -> Plan);
        let nodes: [Node; 5] = [
            ("filter", |rows| {
                filter(compare(column("a", 0), Operator::Gt, 1), rows)
            }),
            ("batches", |rows| {
                Arc::new(CoalesceBatchesExec::new(rows, 8))
            }),
            ("join", |rows| {
                let (build, key) = (table(&["c", "d"]), ("a", 0));
                let (join_type, nulls) =
                    (JoinType::Inner, NullEquality::NullEqualsNothing);
                let on = vec![(column("c", 0), column(key.0, key.1))];
                let join = HashJoinExec::try_new(
                    build,
                    rows,
                    on,
                    None,
                    &join_type,
                    None,
                    PartitionMode::CollectLeft,
                    nulls,
                    false,
                );
                Arc::new(join.unwrap())
            }),
            ("local limit", |rows| Arc::new(LocalLimitExec::new(rows, 3))),
            ("limit", |rows| {
                Arc::new(GlobalLimitExec::new(rows, 0, Some(3)))
            }),
        ];
        for (name, node) in nodes {
            let first = |ordering: Option<LexOrdering>, kept: bool| {
                let node = node(rows(ordering));
                let node = match node.fetch() {
                    Some(_) => node,
                    None => fetching(node),
                };
                of(node, kept)
            };
            // Which rows come first follows from the order they come in.
            let fingerprints = [
                first(None, true),
                first(ordered_by("a", 0), true),
                first(ordered_by("b", 1), true),
            ];
            assert_eq!(distinct(&fingerprints).len(), 3, "{name}");
            // An order that the table does not keep to is no order.
            assert_eq!(first(ordered_by("a", 0), false), fingerprints[0], "{name}");
            assert_eq!(first(None, false), fingerprints[0], "{name}");
        }
        // A node that returns all of its rows returns the same in any order.
        let all = |ordering: Option<LexOrdering>, kept: bool| {
            of(filter(above(), rows(ordering)), kept)
        };
        assert!(all(None, true).is_ok());
        assert_eq!(all(ordered_by("a", 0), true), all(None, true));
        assert_eq!(all(ordered_by("a", 0), false), all(None, true));
    }

    #[test]
    #[expect(deprecated)]
    fn a_node_that_lays_rows_out_has_the_fingerprint_of_its_input() {
        let rows =
            || filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
        let expected = of(&rows());
        let nodes: Vec<Plan> = vec![
            Arc::new(CoalesceBatchesExec::new(rows(), 8)),
            Arc::new(CoalescePartitionsExec::new(rows())),
            Arc::new(BufferExec::new(rows(), 8)),
            Arc::new(CooperativeExec::new(rows())),
        ];
        for node in &nodes {
            let fingerprint = of(node);
            assert_eq!(
                fingerprint.fingerprint,
                expected.fingerprint,
                "{}",
                node.name()
            );
            assert!(!fingerprint.any_valid, "{}", node.name());
        }
        // A node that stops at some rows returns one of several valid
        // results, which are not the rows of its input.
        let batches = |fetch| -> Plan {
            Arc::new(CoalesceBatchesExec::new(rows(), 8).with_fetch(Some(fetch)))
        };
        let partitions = |fetch| -> Plan {
            Arc::new(CoalescePartitionsExec::new(rows()).with_fetch(Some(fetch)))
        };
        let first = [batches(3), batches(4), partitions(3), partitions(4)];
        let first = first.map(|node| of(&node));
        for fingerprint in &first {
            assert!(fingerprint.fingerprint.is_ok(), "{fingerprint:?}");
            assert!(fingerprint.any_valid);
        }
        let mut fingerprints = first.map(|first| first.fingerprint).to_vec();
        fingerprints.push(expected.fingerprint);
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
    }

    #[test]
    fn rows_made_up_and_rows_put_together_are_told_apart() {
        // One row for each partition.
        let placeholder = |names: &[&str], partitions: usize| {
            let rows = PlaceholderRowExec::new(schema(names)).with_partitions(partitions);
            of(&(Arc::new(rows) as Plan)).fingerprint
        };
        let all = || repartitioned(table(&["a", "b"]));
        let some = || {
            repartitioned(filter(
                compare(column("a", 0), Operator::Gt, 1),
                table(&["a", "b"]),
            ))
        };
        let interleaved = |inputs: Vec<Plan>| {
            of(&(Arc::new(InterleaveExec::try_new(inputs).unwrap()) as Plan)).fingerprint
        };
        let fingerprints = [
            placeholder(&["a"], 1),
            placeholder(&["a"], 2),
            placeholder(&["b"], 1),
            of(&table(&["a"])).fingerprint,
            interleaved(vec![all(), all()]),
            interleaved(vec![all(), some()]),
            interleaved(vec![all(), all(), all()]),
            of(&UnionExec::try_new(vec![all(), all()]).unwrap()).fingerprint,
        ];
        assert_eq!(distinct(&fingerprints).len(), fingerprints.len());
        assert_eq!(fingerprints[4], interleaved(vec![all(), all()]));
    }

    #[tokio::test]
    async fn a_plan_that_has_run_and_is_reset_has_the_fingerprint_it_had() {
        let results = ScalarSubqueryResults::new(1);
        let value = ScalarSubqueryExpr::new(
            DataType::Int32,
            true,
            SubqueryIndex::new(0),
            results.clone(),
        );
        let returning = |expr: Arc<dyn PhysicalExpr>| -> Plan {
            let row = Arc::new(PlaceholderRowExec::new(schema(&["a"])));
            let expr = ProjectionExpr {
                expr,
                alias: "x".to_string(),
            };
            Arc::new(ProjectionExec::try_new(vec![expr], row).unwrap())
        };
        let subquery = ScalarSubqueryLink {
            plan: returning(lit(7)),
            index: SubqueryIndex::new(0),
        };
        let plan: Plan = Arc::new(ScalarSubqueryExec::new(
            returning(Arc::new(value)),
            vec![subquery],
            results,
        ));
        let before = of(&plan);
        assert!(before.fingerprint.is_ok(), "{before:?}");

        let context = Arc::new(TaskContext::default());
        let batches = crate::collect(Arc::clone(&plan), context).await.unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            1
        );
        // What reads the subquery is now told by the value it returned.
        let ran = of(&plan);
        assert!(ran.fingerprint.is_ok(), "{ran:?}");
        assert_ne!(ran.inputs[0].fingerprint, before.inputs[0].fingerprint);

        // A plan reset to run again has no value of the run before.
        let reset = reset_plan_states(plan).unwrap();
        assert_eq!(of(&reset), before);
    }

    #[test]
    #[expect(deprecated)]
    fn a_sort_and_an_aggregation_fill_the_filters_that_their_inputs_read() {
        let dynamic = |name: &str, index: usize| {
            Arc::new(DynamicFilterPhysicalExpr::new(
                vec![column(name, index)],
                lit(true),
            ))
        };
        let reading = |expr: &Arc<DynamicFilterPhysicalExpr>, rows: Plan| {
            filter(Arc::clone(expr) as Arc<dyn PhysicalExpr>, rows)
        };
        let unfilled = |fingerprint: &PlanFingerprint| {
            let reason = fingerprint.fingerprint.clone().unwrap_err();
            assert!(
                reason.reason().contains("a node above it fills"),
                "{reason}"
            );
        };

        // The first rows of a sort, which lets its input drop the rows that
        // come after them: the filter that the input reads, or another.
        let top = |read: bool| {
            let (filled, other) = (dynamic("a", 0), dynamic("a", 0));
            let input = reading(if read { &filled } else { &other }, table(&["a", "b"]));
            let sort = sorted("a", 0, false, input).with_fetch(Some(3));
            of(&(Arc::new(sort.with_dynamic_filter_expr(filled).unwrap()) as Plan))
        };
        let first = top(true);
        assert!(first.fingerprint.is_ok(), "{first:?}");
        unfilled(&first.inputs[0]);
        assert_eq!(first, top(true));
        assert!(top(false).fingerprint.is_err());

        // The least value of a column, which lets its input drop the rows
        // above the least so far.
        let least = |read: bool| {
            let (filled, other) = (dynamic("b", 1), dynamic("b", 1));
            let input = numbers(DataType::Int64);
            let schema = input.schema();
            let aggregate = AggregateExprBuilder::new(min_udaf(), vec![column("b", 1)])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()
                .unwrap();
            let input = reading(if read { &filled } else { &other }, input);
            let aggregate = AggregateExec::try_new(
                AggregateMode::Partial,
                PhysicalGroupBy::new_single(vec![]),
                vec![Arc::new(aggregate)],
                vec![None],
                input,
                schema,
            );
            let aggregate = aggregate.unwrap().with_dynamic_filter_expr(filled);
            of(&(Arc::new(aggregate.unwrap()) as Plan))
        };
        let states = least(true);
        assert!(states.fingerprint.is_ok(), "{states:?}");
        assert!(states.partial);
        unfilled(&states.inputs[0]);
        assert_eq!(states, least(true));
        assert!(least(false).fingerprint.is_err());

        // A sort over a join, whose probe side reads the filters of both:
        // the join has the fingerprint of no rows, and the sort has one.
        let nested = || {
            let (of_sort, of_join) = (dynamic("c", 0), dynamic("c", 0));
            let both = BinaryExpr::new(
                Arc::clone(&of_join) as Arc<dyn PhysicalExpr>,
                Operator::And,
                Arc::clone(&of_sort) as Arc<dyn PhysicalExpr>,
            );
            let probe = filter(Arc::new(both), table(&["c", "d"]));
            let on = vec![(column("a", 0), column("c", 0))];
            let join =
                HashJoinExecBuilder::new(table(&["a", "b"]), probe, on, JoinType::Inner)
                    .with_projection(Some(vec![2, 3]))
                    .build()
                    .unwrap()
                    .with_dynamic_filter_expr(of_join)
                    .unwrap();
            let sort = sorted("c", 0, false, Arc::new(join)).with_fetch(Some(3));
            of(&(Arc::new(sort.with_dynamic_filter_expr(of_sort).unwrap()) as Plan))
        };
        let sort = nested();
        assert!(sort.fingerprint.is_ok(), "{sort:?}");
        unfilled(&sort.inputs[0]);
        unfilled(&sort.inputs[0].inputs[1]);
        assert_eq!(sort, nested());
    }

    #[test]
    fn a_query_walks_each_node_once() {
        let scan =
            || filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
        let join: Plan = Arc::new(inner(scan(), table(&["c", "d"])));
        let plan = project("x", Arc::clone(&join));
        let (fingerprints, walked) = counted();
        // Asked about the build side of the join first, then the join and the
        // plan, as a join that keeps its table and a query that keeps its
        // rows ask.
        let left = Arc::clone(join.children()[0]);
        assert_eq!(fingerprints.of(&left), alone(of(&left)));
        assert_eq!(walked.load(Ordering::Relaxed), 2);
        assert_eq!(fingerprints.of(&join), alone(of(&join)));
        assert_eq!(walked.load(Ordering::Relaxed), 4);
        assert_eq!(fingerprints.plan(&plan), of(&plan));
        assert_eq!(fingerprints.of(&left), alone(of(&left)));
        assert_eq!(walked.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn a_rewritten_node_is_walked_anew_and_what_it_kept_is_not() {
        let (fingerprints, walked) = counted();
        let rows = filter(compare(column("a", 0), Operator::Gt, 1), table(&["a", "b"]));
        let plan = project("x", Arc::clone(&rows));
        let first = fingerprints.plan(&plan);
        assert_eq!(walked.load(Ordering::Relaxed), 3);

        // Another input in the place of the filter: the projection is
        // another node, with the fingerprint of what it now reads.
        let other = filter(compare(column("a", 0), Operator::Gt, 2), table(&["a", "b"]));
        let recompute = || ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let rewritten = Arc::clone(&plan).replace_children(vec![other], recompute());
        let rewritten = rewritten.unwrap();
        let fingerprint = fingerprints.plan(&rewritten);
        assert_eq!(fingerprint, of(&rewritten));
        assert_ne!(fingerprint.fingerprint, first.fingerprint);
        assert_eq!(walked.load(Ordering::Relaxed), 6);

        // The same input under a new node: only the new node is walked.
        let again = Arc::clone(&plan).replace_children(vec![rows], recompute());
        let again = again.unwrap();
        assert_eq!(fingerprints.plan(&again), first);
        assert_eq!(walked.load(Ordering::Relaxed), 7);

        // The plan laid out for a run, under new nodes.
        let layout = Partitioning::RoundRobinBatch(4);
        let spread: Plan = Arc::new(RepartitionExec::try_new(plan, layout).unwrap());
        let placed = Arc::new(CoalescePartitionsExec::new(spread)) as Plan;
        assert_eq!(fingerprints.plan(&placed), of(&placed));
        assert_eq!(fingerprints.of(&placed).fingerprint, first.fingerprint);
        assert_eq!(walked.load(Ordering::Relaxed), 9);
    }

    #[test]
    fn the_fingerprints_of_a_query_keep_no_node_and_take_no_node_for_another() {
        let (fingerprints, _) = counted();
        for bound in 0..100 {
            let plan =
                filter(compare(column("a", 0), Operator::Gt, bound), table(&["a"]));
            let dropped = Arc::downgrade(&plan);
            // A node built where a dropped one was is not taken for it.
            assert_eq!(fingerprints.of(&plan), alone(of(&plan)), "{bound}");
            drop(plan);
            assert!(dropped.upgrade().is_none());
        }
    }

    #[tokio::test]
    async fn what_reads_a_subquery_is_walked_again_until_the_subquery_returns() {
        let results = ScalarSubqueryResults::new(1);
        let value = ScalarSubqueryExpr::new(
            DataType::Int32,
            true,
            SubqueryIndex::new(0),
            results.clone(),
        );
        let returning = |expr: Arc<dyn PhysicalExpr>| -> Plan {
            let row = Arc::new(PlaceholderRowExec::new(schema(&["a"])));
            let expr = ProjectionExpr {
                expr,
                alias: "x".to_string(),
            };
            Arc::new(ProjectionExec::try_new(vec![expr], row).unwrap())
        };
        let reads = returning(Arc::new(value));
        let subquery = ScalarSubqueryLink {
            plan: returning(lit(7)),
            index: SubqueryIndex::new(0),
        };
        let plan: Plan = Arc::new(ScalarSubqueryExec::new(
            Arc::clone(&reads),
            vec![subquery],
            results,
        ));
        let (fingerprints, _) = counted();
        let before = fingerprints.plan(&plan);
        assert_eq!(before, of(&plan));
        assert!(before.inputs[0].fingerprint.is_err());

        let context = Arc::new(TaskContext::default());
        crate::collect(Arc::clone(&plan), context).await.unwrap();
        // The node that reads the value, and the node above it, are told by
        // the value now.
        let ran = fingerprints.plan(&plan);
        assert_eq!(ran, of(&plan));
        assert!(ran.inputs[0].fingerprint.is_ok(), "{ran:?}");
        assert_ne!(ran.fingerprint, before.fingerprint);
        assert_eq!(fingerprints.of(&reads), alone(of(&reads)));

        // A plan reset to run again is new nodes, without the value.
        let reset = reset_plan_states(plan).unwrap();
        assert_eq!(fingerprints.plan(&reset), before);
    }
}
