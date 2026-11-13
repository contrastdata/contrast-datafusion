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

//! The number of groups earlier runs of an aggregation reached, so that a run
//! of the same aggregation allocates its hash table at that size at once
//! instead of growing it there, as ClickHouse's `HashTablesStatistics` does
//! for its aggregation (`collect_hash_table_stats_during_aggregation`).
//!
//! A table of millions of groups that grows doubles its slots a score of
//! times, moving every group it holds and faulting in fresh memory each time.

use std::collections::HashMap;
use std::fmt::{self, Write};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_physical_expr_common::physical_expr::snapshot_physical_expr;
use hashbrown::DefaultHashBuilder;

use crate::{DisplayFormatType, ExecutionPlan};

use super::AggregateExec;

/// The most aggregations whose sizes are kept; past it, the sizes kept so far
/// are forgotten. ClickHouse keeps as many (`max_entries_for_hash_table_stats`).
const MAX_ENTRIES: usize = 10_000;

/// The fewest groups a table is allocated for ahead: smaller tables grow in
/// cache, at little cost.
const MIN_GROUPS: usize = 1 << 14;

/// The groups of a partition of each aggregation, by the hash of its plan.
static GROUPS: LazyLock<Mutex<HashMap<u64, usize>>> = LazyLock::new(Default::default);

/// Hashes plans, with one seed for the whole process.
static PLAN_HASHER: LazyLock<DefaultHashBuilder> = LazyLock::new(Default::default);

/// The groups each partition of an [`AggregateExec`] reached, and the hash of
/// its plan that keys them across runs.
#[derive(Debug, Default)]
pub(super) struct GroupCounts {
    key: OnceLock<u64>,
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
/// filters as they stand, and each leaf's verbose display, which names its
/// files and their ranges. An aggregation below adds its own key, so a plan
/// hashes each subtree once however many aggregations it stacks.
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
        let _ = write!(HashWriter(hasher), "{}", VerboseLeaf(plan));
    }
    for child in children {
        match child.downcast_ref::<AggregateExec>() {
            Some(agg) => agg.group_counts.key(agg).hash(hasher),
            None => hash_plan(child.as_ref(), hasher),
        }
    }
}

/// Displays a leaf as its verbose display does.
struct VerboseLeaf<'a>(&'a dyn ExecutionPlan);

impl fmt::Display for VerboseLeaf<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.fmt_as(DisplayFormatType::Verbose, f)
    }
}

/// Feeds what is written to it to a hasher.
struct HashWriter<'a, H>(&'a mut H);

impl<H: Hasher> Write for HashWriter<'_, H> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
        ChildrenPropertiesMode, DisplayAs, Partitioning, PlanProperties,
        ReplaceChildrenOptions, SendableRecordBatchStream,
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

    /// The final aggregation of `SELECT a FROM files WHERE a = value GROUP BY
    /// a`, over its partial aggregation.
    fn aggregate(files: &[&'static str], value: i64) -> Result<AggregateExec> {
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
            PhysicalGroupBy::new_single(vec![(col("a", &schema)?, "a".to_string())]),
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
            aggregate(files, value).map(|agg| agg.group_counts.key(&agg))
        };
        let planned = key(&["a.parquet", "b.parquet"], 62)?;
        assert_eq!(planned, key(&["a.parquet", "b.parquet"], 62)?);
        assert_ne!(planned, key(&["a.parquet", "c.parquet"], 62)?);
        assert_ne!(planned, key(&["a.parquet", "b.parquet"], 63)?);
        Ok(())
    }
}
