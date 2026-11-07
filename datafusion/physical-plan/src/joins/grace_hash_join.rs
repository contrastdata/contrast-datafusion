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

//! [`GraceHashJoinExec`]: a partitioned hash join that spills its inputs to
//! disk in buckets when its build side does not fit in memory.

use std::fmt;
use std::sync::{Arc, Mutex};

use arrow::array::UInt32Array;
use arrow::compute::take_record_batch;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::memory::RecordBatchMemoryCounter;
use datafusion_common::{Result, internal_datafusion_err, internal_err};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryLimit};
use datafusion_execution::spill_file::SpillFile;
use datafusion_physical_expr::{PhysicalExpr, PhysicalExprRef};
use futures::{StreamExt, TryStreamExt};

use crate::joins::{HashJoinExec, PartitionMode, SeededRandomState};
use crate::metrics::{ExecutionPlanMetricsSet, MetricsSet, SpillMetrics};
use crate::spill::SpillManager;
use crate::spill::in_progress_spill_file::InProgressSpillFile;
use crate::stream::RecordBatchStreamAdapter;
use crate::streaming::{PartitionStream, StreamingTableExec};
use crate::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions, SendableRecordBatchStream, validate_child_count,
};

/// The buckets a partition's inputs are split into on disk.
const BUCKETS: usize = 16;

/// The hash that picks a row's bucket. It differs from the hash that
/// partitioned the inputs, which is the same for every row of a partition,
/// and from the join's.
const BUCKET_SEED: SeededRandomState = SeededRandomState::with_seed(0x6a09e667f3bcc908);

/// Memory a hash join takes per build row beyond the rows themselves: its map
/// of hashes to rows, which grows in powers of two.
const TABLE_BYTES_PER_ROW: usize = 40;

/// A partitioned [`HashJoinExec`] that runs as planned while each partition's
/// build side fits in its share of the memory pool, and otherwise joins its
/// inputs in buckets on disk.
///
/// A partition's share is the pool's limit divided by the join's partitions,
/// so that partitions building at once do not take memory from one another;
/// with no limit, a partition's build side must fit what the pool grants. A
/// build side that fits goes to the join as it is. One that does not is
/// hash-partitioned, with the rest of the build side and then all of the
/// probe side, into [`BUCKETS`] files; the join then runs on each pair of
/// files in turn, holding one bucket's build side at a time. Rows with equal
/// keys share a bucket, so every join type whose result depends only on rows
/// with equal keys gives the same rows: not a null-aware anti join, which
/// depends on every build row and is not wrapped.
#[derive(Debug)]
pub struct GraceHashJoinExec {
    /// A partitioned [`HashJoinExec`] that is not a null-aware anti join.
    join: Arc<dyn ExecutionPlan>,
    /// Whether every partition joins in buckets, whatever fits.
    in_buckets: bool,
    metrics: ExecutionPlanMetricsSet,
}

impl GraceHashJoinExec {
    /// `join` read in buckets when its build side does not fit, or `None` if
    /// it is not a partitioned hash join or is a null-aware anti join.
    pub fn try_new(join: Arc<dyn ExecutionPlan>) -> Option<Self> {
        let hash_join = join.downcast_ref::<HashJoinExec>()?;
        (*hash_join.partition_mode() == PartitionMode::Partitioned
            && !hash_join.null_aware)
            .then(|| Self {
                join,
                in_buckets: false,
                metrics: ExecutionPlanMetricsSet::new(),
            })
    }

    /// The join with every partition joining in buckets, whatever fits: for a
    /// query that ran out of memory with joins that fit their share, while its
    /// other operators held the rest. A partition then holds one bucket's
    /// build side at a time.
    pub fn with_buckets_always(mut self, in_buckets: bool) -> Self {
        self.in_buckets = in_buckets;
        self
    }

    /// The join this runs.
    pub fn join(&self) -> &Arc<dyn ExecutionPlan> {
        &self.join
    }

    fn hash_join(&self) -> Result<&HashJoinExec> {
        self.join
            .downcast_ref::<HashJoinExec>()
            .ok_or_else(|| internal_datafusion_err!("GraceHashJoinExec runs a hash join"))
    }
}

impl DisplayAs for GraceHashJoinExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "GraceHashJoinExec: buckets={BUCKETS}, ")?;
        match self.join.downcast_ref::<HashJoinExec>() {
            Some(join) => join.fmt_as(t, f),
            None => Ok(()),
        }
    }
}

impl ExecutionPlan for GraceHashJoinExec {
    fn name(&self) -> &'static str {
        "GraceHashJoinExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.join.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.join.children()
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // Buckets reorder rows.
        vec![false, false]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.join.apply_expressions(f)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        validate_child_count!(self, children);
        let join = Arc::clone(&self.join).replace_children(children, options)?;
        match Self::try_new(join) {
            Some(exec) => Ok(Arc::new(exec.with_buckets_always(self.in_buckets))),
            None => internal_err!("the join is no longer a partitioned hash join"),
        }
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

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            join: Arc::clone(&self.join).reset_state()?,
            in_buckets: self.in_buckets,
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let hash_join = self.hash_join()?;
        let build = hash_join.left().execute(partition, Arc::clone(&context))?;
        let probe = hash_join.right().execute(partition, Arc::clone(&context))?;
        let (build_keys, probe_keys) = hash_join
            .on()
            .iter()
            .map(|(left, right)| (Arc::clone(left), Arc::clone(right)))
            .unzip();
        let run = Run {
            join: Arc::clone(&self.join),
            context,
            partition,
            partitions: self.properties().partitioning.partition_count().max(1),
            build_schema: hash_join.left().schema(),
            probe_schema: hash_join.right().schema(),
            build_keys,
            probe_keys,
            in_buckets: self.in_buckets,
            spill_metrics: SpillMetrics::new(&self.metrics, partition),
        };
        let stream = futures::stream::once(run.run(build, probe)).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// One partition of a [`GraceHashJoinExec`].
struct Run {
    join: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    partition: usize,
    /// The partitions sharing the pool.
    partitions: usize,
    build_schema: SchemaRef,
    probe_schema: SchemaRef,
    build_keys: Vec<PhysicalExprRef>,
    probe_keys: Vec<PhysicalExprRef>,
    in_buckets: bool,
    spill_metrics: SpillMetrics,
}

impl Run {
    async fn run(
        self,
        mut build: SendableRecordBatchStream,
        probe: SendableRecordBatchStream,
    ) -> Result<SendableRecordBatchStream> {
        if self.in_buckets {
            return self.in_buckets(vec![], build, probe).await;
        }
        let pool = self.context.memory_pool();
        let share = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => Some(limit / self.partitions),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        };
        let reservation =
            MemoryConsumer::new(format!("GraceHashJoin[{}]", self.partition))
                .with_can_spill(true)
                .register(pool);
        let (mut batches, mut rows, mut bytes) = (vec![], 0, 0);
        // Batches can be slices of shared buffers, as decoded from an exchange:
        // each buffer counts once, as the join reserves it.
        let mut counter = RecordBatchMemoryCounter::new();
        let fits = loop {
            let Some(batch) = build.next().await.transpose()? else {
                break true;
            };
            rows += batch.num_rows();
            bytes += counter.count_batch(&batch);
            batches.push(batch);
            // The rows, their copy into one batch, and the map of hashes.
            let needed = 2 * bytes + TABLE_BYTES_PER_ROW * rows;
            if share.is_some_and(|share| needed > share)
                || reservation.try_resize(needed).is_err()
            {
                break false;
            }
        };
        // The join reserves its own memory.
        reservation.free();
        if fits {
            // Memory the join could not get after all, as other joins of the
            // query build beside it, sends both sides to buckets: unless it
            // has already given rows, its probe side is still unread.
            let probe = Arc::new(Mutex::new(Some(probe)));
            let build_side = once(
                Arc::clone(&self.build_schema),
                futures::stream::iter(batches.clone().into_iter().map(Ok)),
            )?;
            let probe_side = shared(Arc::clone(&self.probe_schema), Arc::clone(&probe))?;
            let mut joined = self.join_bucket(build_side, probe_side)?;
            match joined.next().await {
                Some(Err(e)) if ran_out_of_memory(&e) => {
                    drop(joined);
                    let unread = probe.lock().unwrap_or_else(|e| e.into_inner()).take();
                    let Some(unread) = unread else {
                        return Err(e);
                    };
                    return self.in_buckets(batches, build, unread).await;
                }
                first => {
                    let schema = joined.schema();
                    let joined = futures::stream::iter(first).chain(joined);
                    return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, joined)));
                }
            }
        }
        self.in_buckets(batches, build, probe).await
    }

    /// The join of `batches` and the rest of `build` with `probe`, in buckets
    /// on disk.
    async fn in_buckets(
        self,
        mut batches: Vec<RecordBatch>,
        mut build: SendableRecordBatchStream,
        mut probe: SendableRecordBatchStream,
    ) -> Result<SendableRecordBatchStream> {
        let mut build_buckets =
            self.buckets(&self.build_schema, &self.build_keys, "build");
        for batch in batches.drain(..) {
            build_buckets.push(&batch)?;
        }
        while let Some(batch) = build.next().await.transpose()? {
            build_buckets.push(&batch)?;
        }
        let build_files = build_buckets.finish()?;
        let mut probe_buckets =
            self.buckets(&self.probe_schema, &self.probe_keys, "probe");
        while let Some(batch) = probe.next().await.transpose()? {
            probe_buckets.push(&batch)?;
        }
        let probe_files = probe_buckets.finish()?;
        let (build_spill, probe_spill) = (build_buckets.manager, probe_buckets.manager);
        let pairs: Vec<_> = build_files
            .into_iter()
            .zip(probe_files)
            .filter(|(build, probe)| build.is_some() || probe.is_some())
            .collect();
        let schema = self.join.schema();
        let joined = futures::stream::iter(pairs)
            .map(move |(build, probe)| {
                let build =
                    once(Arc::clone(build_spill.schema()), read(&build_spill, build)?)?;
                let probe =
                    once(Arc::clone(probe_spill.schema()), read(&probe_spill, probe)?)?;
                self.join_bucket(build, probe)
            })
            .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, joined)))
    }

    /// Writers of the rows of one side into bucket files by `keys`.
    fn buckets(
        &self,
        schema: &SchemaRef,
        keys: &[PhysicalExprRef],
        side: &str,
    ) -> Buckets {
        let manager = SpillManager::new(
            self.context.runtime_env(),
            self.spill_metrics.clone(),
            Arc::clone(schema),
        );
        Buckets {
            manager,
            keys: keys.to_vec(),
            files: (0..BUCKETS).map(|_| None).collect(),
            name: format!("GraceHashJoin[{}] {side}", self.partition),
            hashes: vec![],
        }
    }

    /// The join of `build` and `probe` as a partitioned join of one partition.
    fn join_bucket(
        &self,
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
    ) -> Result<SendableRecordBatchStream> {
        Arc::clone(&self.join)
            .reset_state()?
            .replace_children(
                vec![build, probe],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?
            .execute(0, Arc::clone(&self.context))
    }
}

/// The rows of a bucket file, or none.
fn read(
    manager: &SpillManager,
    file: Option<Arc<dyn SpillFile>>,
) -> Result<SendableRecordBatchStream> {
    match file {
        Some(file) => manager.read_spill_as_stream(file, None),
        None => Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(manager.schema()),
            futures::stream::empty(),
        ))),
    }
}

/// The rows of one side of a partition, written to bucket files by the hash
/// of their join keys.
struct Buckets {
    manager: SpillManager,
    keys: Vec<PhysicalExprRef>,
    files: Vec<Option<InProgressSpillFile>>,
    name: String,
    hashes: Vec<u64>,
}

impl Buckets {
    fn push(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let keys = self
            .keys
            .iter()
            .map(|key| key.evaluate(batch)?.into_array(batch.num_rows()))
            .collect::<Result<Vec<_>>>()?;
        self.hashes.clear();
        self.hashes.resize(batch.num_rows(), 0);
        create_hashes(&keys, BUCKET_SEED.random_state(), &mut self.hashes)?;
        let mut rows: Vec<Vec<u32>> = vec![vec![]; BUCKETS];
        for (row, hash) in self.hashes.iter().enumerate() {
            rows[(hash % BUCKETS as u64) as usize].push(row as u32);
        }
        for (bucket, rows) in rows.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let part = take_record_batch(batch, &UInt32Array::from(rows))?;
            let file = match &mut self.files[bucket] {
                Some(file) => file,
                slot => slot.insert(self.manager.create_in_progress_file(&self.name)?),
            };
            file.append_batch(&part)?;
        }
        Ok(())
    }

    /// The bucket files, `None` for buckets without rows.
    fn finish(&mut self) -> Result<Vec<Option<Arc<dyn SpillFile>>>> {
        self.files
            .iter_mut()
            .map(|file| match file {
                Some(file) => file.finish(),
                None => Ok(None),
            })
            .collect()
    }
}

/// Whether `error` is a want of memory.
fn ran_out_of_memory(error: &datafusion_common::DataFusionError) -> bool {
    matches!(
        error.find_root(),
        datafusion_common::DataFusionError::ResourcesExhausted(_)
    )
}

/// A plan of one partition that reads the stream in `slot` once, taking it
/// when first polled: until then the stream stays in `slot`.
fn shared(
    schema: SchemaRef,
    slot: Arc<Mutex<Option<SendableRecordBatchStream>>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let source = Once {
        schema: Arc::clone(&schema),
        stream: slot,
    };
    let exec = StreamingTableExec::try_new(
        schema,
        vec![Arc::new(source)],
        None,
        vec![],
        false,
        None,
    )?;
    Ok(Arc::new(exec))
}

/// A plan of one partition that reads `stream`, once.
fn once(
    schema: SchemaRef,
    stream: impl futures::Stream<Item = Result<RecordBatch>> + Send + 'static,
) -> Result<Arc<dyn ExecutionPlan>> {
    let stream: SendableRecordBatchStream =
        Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&schema), stream));
    shared(schema, Arc::new(Mutex::new(Some(stream))))
}

struct Once {
    schema: SchemaRef,
    stream: Arc<Mutex<Option<SendableRecordBatchStream>>>,
}

impl fmt::Debug for Once {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("Once").finish()
    }
}

impl PartitionStream for Once {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let slot = Arc::clone(&self.stream);
        let stream = futures::stream::once(async move {
            let taken = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            taken.ok_or_else(|| internal_datafusion_err!("a bucket was read twice"))
        })
        .try_flatten();
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::util::pretty::pretty_format_batches;
    use datafusion_common::{JoinType, NullEquality};
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_expr::expressions::Column;

    use crate::common::collect;
    use crate::test::TestMemoryExec;

    /// Two partitions of `rows` rows: a key from 0 to `keys`, every 97th
    /// row's NULL, and the row's number.
    fn input(names: (&str, &str), rows: i32, keys: i32) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(names.0, DataType::Int32, true),
            Field::new(names.1, DataType::Int32, false),
        ]));
        let partition = |part: i32| {
            let range = (part * rows / 2)..((part + 1) * rows / 2);
            let key = Int32Array::from_iter(
                range
                    .clone()
                    .map(|row| (row % 97 != 0).then_some(row * 7 % keys)),
            );
            let value = Int32Array::from_iter_values(range);
            vec![
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(key), Arc::new(value)],
                )
                .unwrap(),
            ]
        };
        TestMemoryExec::try_new_exec(&[partition(0), partition(1)], schema, None).unwrap()
    }

    fn join(join_type: JoinType) -> Arc<dyn ExecutionPlan> {
        let (left, right) =
            (input(("a", "b"), 6000, 1500), input(("c", "d"), 4000, 2000));
        let on = vec![(
            Arc::new(Column::new("a", 0)) as PhysicalExprRef,
            Arc::new(Column::new("c", 0)) as PhysicalExprRef,
        )];
        Arc::new(
            HashJoinExec::try_new(
                left,
                right,
                on,
                None,
                &join_type,
                None,
                PartitionMode::Partitioned,
                NullEquality::NullEqualsNothing,
                false,
            )
            .unwrap(),
        )
    }

    /// The rows of all partitions of `plan`, sorted, and the rows it spilled.
    async fn rows(
        plan: Arc<dyn ExecutionPlan>,
        memory: Option<usize>,
    ) -> (Vec<String>, usize) {
        let mut runtime = RuntimeEnvBuilder::new();
        if let Some(memory) = memory {
            runtime = runtime.with_memory_limit(memory, 1.0);
        }
        let context =
            Arc::new(TaskContext::default().with_runtime(runtime.build_arc().unwrap()));
        let mut batches = vec![];
        for partition in 0..plan.properties().partitioning.partition_count() {
            batches.extend(
                collect(plan.execute(partition, Arc::clone(&context)).unwrap())
                    .await
                    .unwrap(),
            );
        }
        let text = pretty_format_batches(&batches).unwrap().to_string();
        let mut lines: Vec<String> = text
            .lines()
            .filter(|line| line.starts_with("| "))
            .skip(1)
            .map(str::to_string)
            .collect();
        lines.sort();
        let spilled = plan
            .metrics()
            .and_then(|metrics| metrics.spilled_rows())
            .unwrap_or(0);
        (lines, spilled)
    }

    #[tokio::test]
    async fn spilled_joins_give_the_rows_of_the_join() {
        for join_type in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            JoinType::LeftSemi,
            JoinType::LeftAnti,
            JoinType::RightSemi,
            JoinType::RightAnti,
            JoinType::LeftMark,
        ] {
            let plain = join(join_type);
            let (expected, _) = rows(Arc::clone(&plain), None).await;
            assert!(!expected.is_empty() || join_type == JoinType::RightAnti);
            let grace = || Arc::new(GraceHashJoinExec::try_new(join(join_type)).unwrap());
            // Room for the build side: the join runs as planned.
            let (fits, spilled) = rows(grace(), None).await;
            assert_eq!(fits, expected, "{join_type} in memory");
            assert_eq!(spilled, 0);
            // No room: both sides go to bucket files.
            let (buckets, spilled) = rows(grace(), Some(64 << 10)).await;
            assert_eq!(buckets, expected, "{join_type} in buckets");
            assert_eq!(spilled, 10_000, "{join_type}");
            // Asked to: both sides go to bucket files whatever fits.
            let always = Arc::new(
                GraceHashJoinExec::try_new(join(join_type))
                    .unwrap()
                    .with_buckets_always(true),
            );
            let (buckets, spilled) = rows(always, None).await;
            assert_eq!(buckets, expected, "{join_type} always in buckets");
            assert_eq!(spilled, 10_000, "{join_type}");
        }
    }

    /// A pool that refuses the first growth of a hash join's build side.
    #[derive(Debug, Default)]
    struct RefuseFirstBuild {
        inner: datafusion_execution::memory_pool::UnboundedMemoryPool,
        refused: std::sync::atomic::AtomicBool,
    }

    impl fmt::Display for RefuseFirstBuild {
        fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "refuse-first-build")
        }
    }

    impl datafusion_execution::memory_pool::MemoryPool for RefuseFirstBuild {
        fn name(&self) -> &str {
            "refuse-first-build"
        }

        fn grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) {
            self.inner.grow(reservation, additional)
        }

        fn shrink(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            shrink: usize,
        ) {
            self.inner.shrink(reservation, shrink)
        }

        fn try_grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) -> Result<()> {
            if reservation.consumer().name().starts_with("HashJoinInput")
                && !self
                    .refused
                    .swap(true, std::sync::atomic::Ordering::Relaxed)
            {
                return datafusion_common::resources_err!("no room for the build side");
            }
            self.inner.try_grow(reservation, additional)
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
    }

    #[tokio::test]
    async fn a_join_short_of_memory_after_all_goes_to_buckets() {
        let (expected, _) = rows(join(JoinType::Full), None).await;
        let grace = Arc::new(GraceHashJoinExec::try_new(join(JoinType::Full)).unwrap());
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(RefuseFirstBuild::default()))
            .build_arc()
            .unwrap();
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        let mut batches = vec![];
        for partition in 0..2 {
            batches.extend(
                collect(grace.execute(partition, Arc::clone(&context)).unwrap())
                    .await
                    .unwrap(),
            );
        }
        let text = pretty_format_batches(&batches).unwrap().to_string();
        let mut lines: Vec<String> = text
            .lines()
            .filter(|line| line.starts_with("| "))
            .skip(1)
            .map(str::to_string)
            .collect();
        lines.sort();
        assert_eq!(lines, expected);
        // One partition's sides went to buckets: 3000 build and 2000 probe rows.
        let spilled = grace.metrics().and_then(|m| m.spilled_rows()).unwrap_or(0);
        assert_eq!(spilled, 5000);
    }

    #[tokio::test]
    async fn build_sides_sliced_from_shared_buffers_count_them_once() {
        // One build batch of 20000 rows read as 200 zero-copy slices.
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, false),
        ]));
        let whole = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values(0..20_000)),
                Arc::new(Int32Array::from_iter_values(0..20_000)),
            ],
        )
        .unwrap();
        let slices: Vec<_> = (0..200).map(|i| whole.slice(i * 100, 100)).collect();
        let left =
            TestMemoryExec::try_new_exec(&[slices], Arc::clone(&schema), None).unwrap();
        let right = input(("c", "d"), 2000, 2000);
        let on = vec![(
            Arc::new(Column::new("a", 0)) as PhysicalExprRef,
            Arc::new(Column::new("c", 0)) as PhysicalExprRef,
        )];
        let right = Arc::new(crate::coalesce_partitions::CoalescePartitionsExec::new(
            right,
        )) as Arc<dyn ExecutionPlan>;
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap();
        let grace = Arc::new(GraceHashJoinExec::try_new(Arc::new(join)).unwrap());
        // About 160 KB of rows plus their copy and map fit in 2 MB; counted once
        // per slice, the 160 KB of buffers would be 32 MB.
        let (_, spilled) = rows(grace, Some(2 << 20)).await;
        assert_eq!(spilled, 0);
    }

    #[test]
    fn null_aware_and_collected_joins_are_not_wrapped() {
        let collected = HashJoinExec::try_new(
            input(("a", "b"), 10, 5),
            input(("c", "d"), 10, 5),
            vec![(
                Arc::new(Column::new("a", 0)) as PhysicalExprRef,
                Arc::new(Column::new("c", 0)) as PhysicalExprRef,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap();
        assert!(GraceHashJoinExec::try_new(Arc::new(collected)).is_none());
        assert!(GraceHashJoinExec::try_new(join(JoinType::Inner)).is_some());
    }
}
