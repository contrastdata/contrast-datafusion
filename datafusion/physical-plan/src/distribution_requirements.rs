// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Input distribution requirements for physical execution plans.

use std::sync::Arc;

use datafusion_common::{Result, internal_err};
use datafusion_physical_expr::{
    Distribution, EquivalenceProperties, Partitioning, PartitioningSatisfaction,
};

use crate::execution_plan::{ExecutionPlan, ExecutionPlanProperties, InvariantLevel};

/// Distribution requirements for an [`ExecutionPlan`]'s inputs.
///
/// [`InputDistributionRequirements`] describes what distribution an operator
/// requires from each child.
///
/// - [`Self::new`] describes independent per-child requirements.
/// - [`Self::co_partitioned`] additionally requires child partitions with the
///   same index to cover compatible key ranges.
///
/// For a single-input aggregate:
///
/// ```text
/// AggregateExec
///   child 0 requirement: KeyPartitioned(group_exprs)
/// ```
///
/// each input partition can aggregate its own key domain independently.
///
/// For a partitioned join:
///
/// ```text
/// HashJoinExec
///   child 0 requirement: KeyPartitioned(left_keys)
///   child 1 requirement: KeyPartitioned(right_keys)
///
///   partition 0: join(left partition 0, right partition 0)
///   partition 1: join(left partition 1, right partition 1)
///   partition 2: join(left partition 2, right partition 2)
/// ```
///
/// each child must satisfy its own key requirement. In addition, matching
/// partition indexes must be safe to process together.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct InputDistributionRequirements {
    /// Per-child distribution requirements, indexed by child position.
    children: Vec<ChildDistributionRequirement>,
    /// Child indexes that must also have compatible partition layouts.
    co_partitioned: Option<Vec<usize>>,
}

/// Options for checking child distribution satisfaction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChildSatisfactionOptions {
    allow_subset: bool,
}

impl ChildSatisfactionOptions {
    /// Create default satisfaction options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Allow a child partitioning whose key expressions are a subset of the
    /// required key expressions to satisfy the requirement.
    pub fn with_allow_subset(mut self, allow_subset: bool) -> Self {
        self.allow_subset = allow_subset;
        self
    }

    /// Whether subset satisfaction is enabled.
    pub fn allow_subset(&self) -> bool {
        self.allow_subset
    }
}

impl InputDistributionRequirements {
    /// Create independent per-child requirements.
    pub fn new(per_child: Vec<Distribution>) -> Self {
        let children = per_child
            .into_iter()
            .map(|distribution| ChildDistributionRequirement { distribution })
            .collect();

        Self {
            children,
            co_partitioned: None,
        }
    }

    /// Create a requirement that all children are co-partitioned.
    ///
    /// Each child must satisfy its own [`Distribution`]. Matching partition
    /// indexes are processed together:
    ///
    /// ```text
    /// left:  Range(left.a ASC,  split_points=[10, 20])
    /// right: Range(right.x ASC, split_points=[10, 20])
    ///
    /// partition 0 from both sides contains keys before 10
    /// partition 1 from both sides contains keys in [10, 20)
    /// partition 2 from both sides contains keys at/after 20
    /// ```
    ///
    /// If the split points differ, partition `i` from one side no longer covers
    /// the same key range as partition `i` from the other side.
    pub fn co_partitioned(per_child: Vec<Distribution>) -> Self {
        debug_assert!(
            per_child.len() >= 2,
            "co-partitioned distribution requirements need at least two children"
        );
        let co_partitioned = (0..per_child.len()).collect();
        let mut result = Self::new(per_child);
        result.co_partitioned = Some(co_partitioned);
        result
    }

    /// Return the per-child distribution requirements.
    pub fn per_child_distributions(
        &self,
    ) -> impl ExactSizeIterator<Item = &Distribution> + '_ {
        self.children.iter().map(|child| &child.distribution)
    }

    /// Whether these requirements include a co-partitioning relationship between children.
    pub fn is_co_partitioned(&self) -> bool {
        self.co_partitioned.is_some()
    }

    /// Return the distribution requirement for a child.
    pub fn child_distribution(&self, child_idx: usize) -> Option<&Distribution> {
        self.children
            .get(child_idx)
            .map(|child| &child.distribution)
    }

    /// Return the per-child distribution requirements.
    ///
    /// WARNING: This intentionally drops any grouped relationship.
    pub fn into_per_child(self) -> Vec<Distribution> {
        self.children
            .into_iter()
            .map(|child| child.distribution)
            .collect()
    }

    /// Returns how a child satisfies its distribution requirement.
    ///
    /// This preserves the requirement set's satisfaction policy.
    pub fn child_satisfaction(
        &self,
        child_idx: usize,
        child: &dyn ExecutionPlan,
        options: ChildSatisfactionOptions,
    ) -> Result<PartitioningSatisfaction> {
        let Some(requirement) = self.children.get(child_idx) else {
            return internal_err!(
                "missing distribution requirement for child {child_idx}"
            );
        };

        Ok(child.output_partitioning().satisfaction(
            &requirement.distribution,
            child.equivalence_properties(),
            options.allow_subset(),
        ))
    }

    /// Return child indexes whose co-partitioning requirements are
    /// unsatisfied by the provided candidate children.
    ///
    /// Independent per-child requirements are intentionally ignored here, use
    /// [`Self::child_satisfaction`] for those checks. An empty result means all
    /// co-partitioning requirements are satisfied.
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    ///
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn unsatisfied_co_partitioned_children(
        &self,
        plan_name: &str,
        children: &[&dyn ExecutionPlan],
    ) -> Result<Vec<usize>> {
        self.validate_shape(plan_name, children.len())?;

        let Some(co_partitioned) = &self.co_partitioned else {
            return Ok(vec![]);
        };
        if self.co_partitioning_satisfied(co_partitioned, children) {
            return Ok(vec![]);
        }

        Ok(co_partitioned.clone())
    }

    /// Validate the requirements against a plan's children.
    #[inline]
    pub(crate) fn check_invariants(
        &self,
        plan_name: &str,
        children: Vec<&Arc<dyn ExecutionPlan>>,
        check: InvariantLevel,
    ) -> Result<()> {
        let children_len = children.len();
        if self.children.len() != children_len {
            return self.validate_shape(plan_name, children_len);
        }

        if let Some(co_partitioned) = &self.co_partitioned {
            self.validate_shape(plan_name, children_len)?;
            if matches!(check, InvariantLevel::Executable) {
                return self.check_co_partitioning_invariant(
                    plan_name,
                    co_partitioned,
                    children,
                );
            }
        }

        Ok(())
    }

    fn check_co_partitioning_invariant(
        &self,
        plan_name: &str,
        co_partitioned: &[usize],
        children: Vec<&Arc<dyn ExecutionPlan>>,
    ) -> Result<()> {
        let children = children
            .into_iter()
            .map(|child| child.as_ref())
            .collect::<Vec<_>>();
        if !self.co_partitioning_satisfied(co_partitioned, &children) {
            return internal_err!(
                "{} requires children {:?} to be co-partitioned",
                plan_name,
                co_partitioned
            );
        }

        Ok(())
    }

    fn validate_shape(&self, plan_name: &str, children_len: usize) -> Result<()> {
        if self.children.len() != children_len {
            return internal_err!(
                "{plan_name}::input_distribution_requirements returned incorrect child count: {} != {}",
                self.children.len(),
                children_len
            );
        }

        if let Some(co_partitioned) = &self.co_partitioned {
            if co_partitioned.len() < 2 {
                return internal_err!(
                    "{plan_name} has invalid co-partitioning requirement: at least two children are required"
                );
            }
            let mut seen = vec![false; self.children.len()];
            for &child in co_partitioned {
                validate_child_index(plan_name, child, self.children.len(), &mut seen)?;
                if matches!(
                    self.children[child].distribution,
                    Distribution::UnspecifiedDistribution
                ) {
                    return internal_err!(
                        "{plan_name} has invalid co-partitioning requirement: child {child} has unspecified distribution"
                    );
                }
            }
        }

        Ok(())
    }

    fn co_partitioning_satisfied(
        &self,
        co_partitioned: &[usize],
        children: &[&dyn ExecutionPlan],
    ) -> bool {
        let layouts = co_partitioned
            .iter()
            .map(|&child_idx| {
                let child = children[child_idx];
                CoPartitioningLayout::of(
                    &child.properties().partitioning,
                    &self.children[child_idx].distribution,
                    child.equivalence_properties(),
                )
            })
            .collect::<Option<Vec<_>>>();
        let Some(layouts) = layouts else {
            return false;
        };
        layouts
            .iter()
            .skip(1)
            .all(|layout| compatible_co_partitioning_layout(&layouts[0], layout))
    }
}

/// A distribution requirement for a single child.
#[derive(Debug, Clone)]
struct ChildDistributionRequirement {
    distribution: Distribution,
}

fn validate_child_index(
    plan_name: &str,
    child_idx: usize,
    child_count: usize,
    seen: &mut [bool],
) -> Result<()> {
    if child_idx >= child_count {
        return internal_err!(
            "{plan_name} has invalid distribution requirement: child index {child_idx} out of bounds"
        );
    }
    if seen[child_idx] {
        return internal_err!(
            "{plan_name} has invalid distribution requirement: child {child_idx} appears more than once"
        );
    }
    seen[child_idx] = true;
    Ok(())
}

/// A child's partitioning that satisfies its own requirement, with what
/// decides whether its partitions line up with those of another child.
struct CoPartitioningLayout<'a> {
    partitioning: &'a Partitioning,
    /// For a key-grouped partitioning, the position of each of its keys among
    /// the required keys.
    key_positions: Option<Vec<usize>>,
}

impl<'a> CoPartitioningLayout<'a> {
    /// The layout of `partitioning`, or `None` if it does not satisfy
    /// `required` on its own.
    ///
    /// A key-grouped partitioning may satisfy a requirement through a subset of
    /// its keys: equal values of all the required keys imply equal values of the
    /// subset. Hash partitioning must match exactly, as different key
    /// expressions hash to different partitions.
    fn of(
        partitioning: &'a Partitioning,
        required: &Distribution,
        eq_properties: &EquivalenceProperties,
    ) -> Option<Self> {
        let key_grouped = matches!(partitioning, Partitioning::KeyGrouped(_));
        if !partitioning
            .satisfaction(required, eq_properties, key_grouped)
            .is_satisfied()
        {
            return None;
        }
        #[expect(
            deprecated,
            reason = "HashPartitioned is accepted during the KeyPartitioned migration"
        )]
        let key_positions = match (partitioning, required) {
            (
                Partitioning::KeyGrouped(grouped),
                Distribution::KeyPartitioned(required)
                | Distribution::HashPartitioned(required),
            ) if partitioning.partition_count() > 1 => {
                Some(grouped.key_positions(required, eq_properties)?)
            }
            _ => None,
        };
        Some(Self {
            partitioning,
            key_positions,
        })
    }
}

fn compatible_co_partitioning_layout(
    first: &CoPartitioningLayout<'_>,
    other: &CoPartitioningLayout<'_>,
) -> bool {
    let (first_partitioning, other_partitioning) =
        (first.partitioning, other.partitioning);
    if first_partitioning.partition_count() == 1
        && other_partitioning.partition_count() == 1
    {
        return true;
    }

    if first_partitioning.partition_count() != other_partitioning.partition_count() {
        return false;
    }

    match (first_partitioning, other_partitioning) {
        (Partitioning::Hash(_, _), Partitioning::Hash(_, _)) => true,
        // Partition i of both holds the same groups when the keys stand for the
        // same required keys, in the same order, under the same schemes.
        (Partitioning::KeyGrouped(left), Partitioning::KeyGrouped(right)) => {
            first.key_positions.is_some()
                && first.key_positions == other.key_positions
                && left.schemes() == right.schemes()
        }
        (Partitioning::Range(left), Partitioning::Range(right)) => {
            left.split_points() == right.split_points()
                && left.ordering().len() == right.ordering().len()
                && left
                    .ordering()
                    .iter()
                    .zip(right.ordering())
                    .all(|(left, right)| left.options == right.options)
        }
        _ => false,
    }
}
