// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The number of groups earlier runs of an aggregation reached, so that a run
//! of the same aggregation allocates its hash table at that size at once
//! instead of growing it there, as ClickHouse's `HashTablesStatistics` does
//! for its aggregation (`collect_hash_table_stats_during_aggregation`).
//!
//! A table of millions of groups that grows doubles its slots a score of
//! times, moving every group it holds and faulting in fresh memory each time.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use datafusion_common::ScalarValue;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_physical_expr::expressions::Literal;
use datafusion_physical_expr_common::physical_expr::{
    PhysicalExpr, snapshot_physical_expr,
};
use hashbrown::DefaultHashBuilder;

use crate::ExecutionPlan;
use crate::projection::ProjectionExec;

use super::AggregateExec;

/// The most aggregations whose sizes are kept; past it, the sizes kept so far
/// are forgotten. ClickHouse keeps as many (`max_entries_for_hash_table_stats`).
const MAX_ENTRIES: usize = 10_000;

/// The fewest groups a table is allocated for ahead: smaller tables grow in
/// cache, at little cost.
const MIN_GROUPS: usize = 1 << 14;

/// The groups of a partition of each aggregation, by the hash of its plan.
static GROUPS: LazyLock<Mutex<HashMap<u64, usize>>> = LazyLock::new(Default::default);

/// Where the tasks of the last fused run of each partial aggregation ended up, by the
/// hash of its plan: see [`GroupCounts::fused_left`].
static FUSED_LEFT: LazyLock<Mutex<HashMap<u64, FusedLeft>>> =
    LazyLock::new(Default::default);

/// The same by the shape of the plan, which leaves out the literals that choose rows and
/// the data its leaves read: see [`GroupCounts::fused_left_shape`].
static FUSED_LEFT_SHAPE: LazyLock<Mutex<HashMap<u64, bool>>> =
    LazyLock::new(Default::default);

/// Hashes plans, with one seed for the whole process.
static PLAN_HASHER: LazyLock<DefaultHashBuilder> = LazyLock::new(Default::default);

/// Where the tasks of a fused aggregation that began in the partial aggregation of its plan
/// ended up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct FusedLeft {
    /// Whether most of them left it.
    pub(super) left: bool,
    /// The rows that all of them sent on, if they stayed although that was not many fewer
    /// than they read: the next run begins past it, to see whether it sends on about as few.
    pub(super) tries: Option<usize>,
    /// Whether a run did that. Its outcome stands.
    tried: bool,
}

/// Changes what `map` keeps under `key`.
fn update<V: Default>(
    map: &Mutex<HashMap<u64, V>>,
    key: u64,
    change: impl FnOnce(&mut V),
) {
    let mut map = map.lock().unwrap_or_else(|e| e.into_inner());
    if map.len() >= MAX_ENTRIES && !map.contains_key(&key) {
        map.clear();
    }
    change(map.entry(key).or_default());
}

/// The [`GroupCounts`] of one [`AggregateExec`], shared with its streams. A
/// copy of the plan, which may differ from it (in its children, expressions
/// or limit), starts with its own.
#[derive(Debug, Default)]
pub(super) struct PlanGroupCounts(Arc<GroupCounts>);

impl Clone for PlanGroupCounts {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PlanGroupCounts {
    /// The counts, for a stream of the plan to record into.
    pub(super) fn shared(&self) -> Arc<GroupCounts> {
        Arc::clone(&self.0)
    }
}

impl Deref for PlanGroupCounts {
    type Target = GroupCounts;

    fn deref(&self) -> &GroupCounts {
        &self.0
    }
}

/// The groups each partition of an [`AggregateExec`] reached, and the hash of
/// its plan that keys them across runs.
#[derive(Debug, Default)]
pub(super) struct GroupCounts {
    key: OnceLock<u64>,
    shape: OnceLock<u64>,
    /// By partition, for the partitions that aggregated all their input.
    groups: Mutex<Vec<Option<usize>>>,
}

impl GroupCounts {
    /// The plan of `agg` and its input keys its sizes: the same query over
    /// the same files plans the same.
    fn key(&self, agg: &AggregateExec) -> u64 {
        *self.key.get_or_init(|| {
            let mut hasher = PLAN_HASHER.build_hasher();
            hash_plan(agg, &mut hasher);
            hasher.finish()
        })
    }

    /// The plan of `agg` without the literals that choose rows or the data its leaves
    /// read: the same query with other constants in its filters, or over files added
    /// since, has the same shape.
    fn shape_key(&self, agg: &AggregateExec) -> u64 {
        *self.shape.get_or_init(|| {
            let mut hasher = PLAN_HASHER.build_hasher();
            hash_shape(agg, &mut hasher);
            hasher.finish()
        })
    }

    /// Where the tasks of the last fused aggregation over `agg`, a partial aggregation,
    /// that began in it ended up, if one did. If most left it, a fused run of the same plan
    /// begins past it.
    pub(super) fn fused_left(&self, agg: &AggregateExec) -> Option<FusedLeft> {
        let key = self.key(agg);
        let left = FUSED_LEFT.lock().unwrap_or_else(|e| e.into_inner());
        left.get(&key).copied()
    }

    /// Whether most tasks of the last fused aggregation over a partial aggregation of
    /// the shape of `agg` left it, if one did. It says less than [`Self::fused_left`]:
    /// other rows may hold fewer groups. On a first run this is a hint to check
    /// reduction and memory once the partial table outgrows the cache.
    pub(super) fn fused_left_shape(&self, agg: &AggregateExec) -> Option<bool> {
        let key = self.shape_key(agg);
        let left = FUSED_LEFT_SHAPE.lock().unwrap_or_else(|e| e.into_inner());
        left.get(&key).copied()
    }

    /// Records whether most tasks of a fused aggregation over `agg` left it, by its
    /// plan and by its shape.
    pub(super) fn record_fused_left(&self, agg: &AggregateExec, most_left: bool) {
        update(&FUSED_LEFT_SHAPE, self.shape_key(agg), |left| {
            *left = most_left;
        });
        update(&FUSED_LEFT, self.key(agg), |ended| ended.left = most_left);
    }

    /// Records that the tasks of a fused aggregation over `agg` stayed in it although they
    /// sent on `rows` rows, not many fewer than they read. Once a run began past it for that,
    /// this does nothing.
    pub(super) fn record_fused_tries(&self, agg: &AggregateExec, rows: usize) {
        update(&FUSED_LEFT, self.key(agg), |ended| {
            ended.tries = (!ended.tried && !ended.left).then_some(rows);
        });
    }

    /// Records whether a run that began past `agg` to see how many rows it sends on did well.
    pub(super) fn record_fused_tried(&self, agg: &AggregateExec, well: bool) {
        update(&FUSED_LEFT, self.key(agg), |ended| {
            *ended = FusedLeft {
                left: well,
                tries: None,
                tried: true,
            };
        });
    }

    /// The groups an earlier run of `agg` reached in a partition, if enough
    /// to allocate them ahead.
    pub(super) fn expected(&self, agg: &AggregateExec) -> Option<usize> {
        let key = self.key(agg);
        let groups = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        groups
            .get(&key)
            .copied()
            .filter(|&groups| groups >= MIN_GROUPS)
    }

    /// Records that `partition` aggregated all its input into `groups`
    /// groups, once [`Self::expected`] keyed them. The partitions of a later
    /// run expect the median of theirs.
    pub(super) fn record(&self, partition: usize, groups: usize) {
        let Some(&key) = self.key.get() else {
            return;
        };
        let median = {
            let mut counts = self.groups.lock().unwrap_or_else(|e| e.into_inner());
            if counts.len() <= partition {
                counts.resize(partition + 1, None);
            }
            counts[partition] = Some(groups);
            let mut recorded: Vec<usize> = counts.iter().flatten().copied().collect();
            let middle = recorded.len() / 2;
            *recorded.select_nth_unstable(middle).1
        };
        let mut groups = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        if groups.len() >= MAX_ENTRIES && !groups.contains_key(&key) {
            groups.clear();
        }
        groups.insert(key, median);
    }
}

/// Hashes what tells `plan` from other plans without displaying all of it:
/// each node's name, schema, partitions, limit and expressions, with dynamic
/// filters as they stand, and the data each leaf reads, such as a scan's files
/// and their ranges. An aggregation below adds its own key, so a plan hashes
/// each subtree once however many aggregations it stacks.
fn hash_plan(plan: &dyn ExecutionPlan, hasher: &mut impl Hasher) {
    plan.name().hash(hasher);
    plan.schema().hash(hasher);
    plan.properties()
        .output_partitioning()
        .partition_count()
        .hash(hasher);
    plan.fetch().hash(hasher);
    let _ = plan.apply_expressions(&mut |expr| {
        snapshot_physical_expr(Arc::clone(expr))?.hash(hasher);
        Ok(TreeNodeRecursion::Continue)
    });
    let children = plan.children();
    children.len().hash(hasher);
    if children.is_empty() {
        plan.hash_data(hasher);
    }
    for child in children {
        match child.downcast_ref::<AggregateExec>() {
            Some(agg) => agg.group_counts.key(agg).hash(hasher),
            None => hash_plan(child.as_ref(), hasher),
        }
    }
}

/// Hashes `plan` as [`hash_plan`] does, but with no limit, of each leaf only its name and
/// schema, and each literal as a null of its type where it chooses rows: in filters, the
/// predicates of scans and joins. Those of projections and aggregations compute keys and
/// values, and stay: `x % 300` and `x % 3000000` group the same rows apart.
fn hash_shape(plan: &dyn ExecutionPlan, hasher: &mut impl Hasher) {
    let computes = plan.is::<AggregateExec>() || plan.is::<ProjectionExec>();
    plan.name().hash(hasher);
    plan.schema().hash(hasher);
    plan.properties()
        .output_partitioning()
        .partition_count()
        .hash(hasher);
    let _ = plan.apply_expressions(&mut |expr| {
        let expr = snapshot_physical_expr(Arc::clone(expr))?;
        if computes { expr } else { shape_of(expr) }.hash(hasher);
        Ok(TreeNodeRecursion::Continue)
    });
    let children = plan.children();
    children.len().hash(hasher);
    for child in children {
        match child.downcast_ref::<AggregateExec>() {
            Some(agg) => agg.group_counts.shape_key(agg).hash(hasher),
            None => hash_shape(child.as_ref(), hasher),
        }
    }
}

/// `expr` with each literal a null of its type.
fn shape_of(expr: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
    let whole = Arc::clone(&expr);
    expr.transform_up(|expr| {
        let Some(literal) = expr.downcast_ref::<Literal>() else {
            return Ok(Transformed::no(expr));
        };
        let null = ScalarValue::try_from(literal.value().data_type())?;
        Ok(Transformed::yes(Arc::new(Literal::new(null)) as _))
    })
    .map_or(whole, |shape| shape.data)
}

#[cfg(test)]
mod tests {
    use std::fmt;

    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::Result;
    use datafusion_execution::TaskContext;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{binary, col, lit};
    use datafusion_physical_expr::{EquivalenceProperties, PhysicalExpr};

    use super::*;
    use crate::aggregates::{AggregateMode, PhysicalGroupBy};
    use crate::execution_plan::{Boundedness, EmissionType};
    use crate::filter::FilterExec;
    use crate::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Partitioning,
        PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
    };

    /// A scan of files, which its verbose display lists as a file scan does.
    #[derive(Debug)]
    struct FilesExec {
        files: Vec<&'static str>,
        cache: Arc<PlanProperties>,
    }

    impl DisplayAs for FilesExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "FilesExec: files=[{}]", self.files.join(", "))
        }
    }

    impl ExecutionPlan for FilesExec {
        fn name(&self) -> &'static str {
            "FilesExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.cache
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn replace_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
            _: ReplaceChildrenOptions,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            self.replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
        }

        fn execute(
            &self,
            _partition: usize,
            _context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            unimplemented!("FilesExec only plans")
        }
    }

    /// The final aggregation of `SELECT a % modulus FROM files WHERE a = value GROUP BY
    /// 1`, over its partial aggregation.
    fn aggregate(
        files: &[&'static str],
        value: i64,
        modulus: i64,
    ) -> Result<AggregateExec> {
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let scan = Arc::new(FilesExec {
            files: files.to_vec(),
            cache: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(Arc::clone(&schema)),
                Partitioning::UnknownPartitioning(files.len()),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
        });
        let predicate = binary(col("a", &schema)?, Operator::Eq, lit(value), &schema)?;
        let filter = Arc::new(FilterExec::try_new(predicate, scan)?);
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(
                binary(col("a", &schema)?, Operator::Modulo, lit(modulus), &schema)?,
                "a".to_string(),
            )]),
            vec![],
            vec![],
            filter,
            Arc::clone(&schema),
        )?);
        let group_by = PhysicalGroupBy::new_single(vec![(
            col("a", &partial.schema())?,
            "a".to_string(),
        )]);
        AggregateExec::try_new(
            AggregateMode::Final,
            group_by,
            vec![],
            vec![],
            partial,
            schema,
        )
    }

    #[test]
    fn plans_key_their_sizes_by_files_and_literals() -> Result<()> {
        let key = |files: &[&'static str], value| {
            aggregate(files, value, 300).map(|agg| agg.group_counts.key(&agg))
        };
        let planned = key(&["a.parquet", "b.parquet"], 62)?;
        assert_eq!(planned, key(&["a.parquet", "b.parquet"], 62)?);
        assert_ne!(planned, key(&["a.parquet", "c.parquet"], 62)?);
        assert_ne!(planned, key(&["a.parquet", "b.parquet"], 63)?);
        Ok(())
    }

    #[test]
    fn shapes_leave_out_files_and_the_literals_of_filters() -> Result<()> {
        let shape = |files: &[&'static str], value, modulus| {
            aggregate(files, value, modulus).map(|agg| agg.group_counts.shape_key(&agg))
        };
        let shaped = shape(&["a.parquet", "b.parquet"], 62, 300)?;
        assert_eq!(shaped, shape(&["a.parquet", "c.parquet"], 62, 300)?);
        assert_eq!(shaped, shape(&["a.parquet", "b.parquet"], 63, 300)?);
        assert_ne!(shaped, shape(&["a.parquet"], 62, 300)?, "one task fewer");
        // Other keys.
        assert_ne!(shaped, shape(&["a.parquet", "b.parquet"], 62, 3000)?);
        Ok(())
    }
}
