// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Reuse of what operators compute between the queries of a process: an
//! operator keeps an artifact, such as the table a hash join builds, by the
//! [fingerprint](crate::fingerprint) of the plan that computed it, and a later
//! query whose plan has the same fingerprint takes the artifact instead of
//! running that plan.

use std::any::Any;
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::BuildHasher;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::row::{RowConverter, SortField};
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::hash_utils::RandomState;
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use parking_lot::Mutex;

use crate::ExecutionPlan;
use crate::fingerprint::{Fingerprint, Fingerprinter, NodeFingerprint};

/// Keeps the artifacts of plans for the queries of a process.
///
/// Scope the store (or the fingerprint salt) to sessions that resolve data
/// through the same object-store bindings and access context. A scan key
/// identifies an object by its store URL and version. Equal URLs in separate
/// runtime registries can resolve to different stores.
pub trait PlanArtifacts: Debug + Send + Sync {
    /// History shared by sessions of this cache which admit recurring hash builds.
    /// The default keeps the existing eager admission policy.
    fn join_build_history(
        &self,
        _options: &ConfigOptions,
    ) -> Option<Arc<crate::joins::JoinBuildHistory>> {
        None
    }

    /// The fingerprint of `plan` for a query of a session with `config`:
    /// plans share one only if they return the same rows. `None` if the
    /// session does not reuse artifacts, or if what `plan` returns can change
    /// from one run to the next, or is one of several valid results.
    fn fingerprint(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        config: &SessionConfig,
    ) -> Option<Fingerprint>;

    /// Whether a session with `options` verifies the artifacts it takes:
    /// their operators then compute them again and fail if they differ.
    fn verify(&self, options: &ConfigOptions) -> bool;

    /// The artifact kept as that of `key`, if any, for an operator that
    /// takes it in place of what it would compute: the artifact is used.
    fn get(&self, key: &Fingerprint) -> Option<Arc<dyn Any + Send + Sync>>;

    /// The artifact kept as that of `key`, if any, for an operator that
    /// computes it all the same, as one of a session that verifies: the
    /// artifact is not counted as used. The default is [`Self::get`].
    fn peek(&self, key: &Fingerprint) -> Option<Arc<dyn Any + Send + Sync>> {
        self.get(key)
    }

    /// Look up an artifact whose consumer must reserve memory before it can
    /// use it. The caller reports the outcome via [`Self::finish_lookup`].
    /// Caches without deferred accounting use their ordinary lookup.
    fn begin_lookup(&self, key: &Fingerprint) -> Option<Arc<dyn Any + Send + Sync>> {
        self.get(key)
    }

    /// Record whether a conditional lookup supplied the execution. On success
    /// the caller still holds the artifact so that it cannot be evicted.
    fn finish_lookup(&self, _key: &Fingerprint, _used: bool) {}

    /// Keeps `artifact` of `bytes` bytes, which took `cost` to compute, as
    /// that of `key`, or declines to. The artifact must be all that the plan
    /// computes: never that of a plan that stopped early. Returns whether it
    /// keeps this artifact: not if it declines it, nor if it holds another of
    /// `key` already.
    fn insert(
        &self,
        key: Fingerprint,
        artifact: Arc<dyn Any + Send + Sync>,
        bytes: usize,
        cost: Duration,
    ) -> bool;

    /// The most bytes of one artifact that a session with `options` keeps:
    /// an operator computes a larger one for itself only, and one that holds
    /// the parts of an artifact until it has them all lets them go once they
    /// are more than that. The default keeps any.
    fn max_bytes(&self, _options: &ConfigOptions) -> usize {
        usize::MAX
    }

    /// The most bytes of one artifact that would be kept now, whatever the
    /// session: an operator that holds the parts of an artifact until it has
    /// them all lets them go once they are more than that, too. The default
    /// is no bound.
    fn room(&self) -> usize {
        usize::MAX
    }
}

/// The [`PlanArtifacts`] of a session, which its operators find among the
/// extensions of its configuration.
#[derive(Debug, Clone)]
pub struct PlanReuse(pub Arc<dyn PlanArtifacts>);

/// The artifacts of the session with the key of what `kind` of
/// artifact `plan` computes with what `write` adds to the key, if the
/// session reuses artifacts and `plan` has a fingerprint.
pub(crate) fn artifact_key(
    config: &SessionConfig,
    plan: &Arc<dyn ExecutionPlan>,
    kind: &str,
    write: impl FnOnce(&mut Fingerprinter) -> Option<()>,
) -> Option<(Arc<dyn PlanArtifacts>, Fingerprint)> {
    let reuse = config.get_extension::<PlanReuse>()?;
    let plan = reuse.0.fingerprint(plan, config)?;
    let mut state = Fingerprinter::part();
    state.write_str(kind);
    state.write_fingerprint(&plan);
    write(&mut state)?;
    Some((Arc::clone(&reuse.0), state.finish()))
}

/// A digest of rows that depends neither on their order nor on the batches
/// they come in, with their count: for telling whether rows that were computed
/// again are those that were kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowsDigest {
    rows: usize,
    sum: u64,
    xor: u64,
}

impl RowsDigest {
    /// Adds the rows of `batch`. Rows without columns are told apart by
    /// their count alone, which is all there is to them; a column of a type
    /// that cannot be hashed is an error that names the type, and adds
    /// nothing.
    pub fn add(&mut self, batch: &RecordBatch) -> Result<()> {
        let rows = batch.num_rows();
        if batch.num_columns() > 0 {
            // Validate row values independently of the join hash implementation.
            // Chunk encoding bounds temporary memory for a whole cached build batch.
            let fields = batch
                .columns()
                .iter()
                .map(|c| SortField::new(c.data_type().clone()));
            let converter = RowConverter::new(fields.collect())?;
            let hasher = RandomState::with_seed(0);
            let mut sum = 0u64;
            let mut xor = 0u64;
            for offset in (0..rows).step_by(1024) {
                let chunk = batch.slice(offset, (rows - offset).min(1024));
                let encoded = converter.convert_columns(chunk.columns())?;
                for row in &encoded {
                    let hash = hasher.hash_one(row.as_ref());
                    sum = sum.wrapping_add(hash);
                    xor ^= hash.rotate_left(17);
                }
            }
            self.sum = self.sum.wrapping_add(sum);
            self.xor ^= xor;
        }
        self.rows += rows;
        Ok(())
    }

    /// Adds the rows of `other`: the digest is then that of the rows of both,
    /// as if all had been added to one.
    pub fn merge(&mut self, other: &RowsDigest) {
        self.rows += other.rows;
        self.sum = self.sum.wrapping_add(other.sum);
        self.xor ^= other.xor;
    }

    /// The count of the rows added.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

/// Tells `plan`, which a consumer does not run since it took all of its
/// `rows` from the artifacts, that its rows were reused, and so the nodes
/// below it that only pass their rows on to it; and tells every node of it
/// that it does not run, which is no failure if it cannot be done.
pub fn output_reused(
    plan: &Arc<dyn ExecutionPlan>,
    rows: &[RecordBatch],
    context: &Arc<TaskContext>,
) -> Result<()> {
    let mut node = plan;
    loop {
        node.output_reused(rows, context)?;
        let transparent = matches!(
            node.fingerprint(&mut Fingerprinter::part()),
            Ok(NodeFingerprint::Transparent)
        );
        match node.children().as_slice() {
            [input] if transparent => node = *input,
            _ => break,
        }
    }
    // A node that could not be told works on until its query ends, which
    // changes no row: the consumer takes the rows all the same.
    if let Err(e) = not_run(plan, context) {
        log::warn!("a part of a plan whose rows were taken could not be told: {e}");
    }
    Ok(())
}

/// Tells every node of `plan` that it does not run in this execution: a
/// consumer took the rows of `plan` from the artifacts. See
/// [`ExecutionPlan::not_run`]. Every node is told, whichever fails, and the
/// first failure is returned. A session that has [`NotRunNodes`] among the
/// extensions of its configuration records the nodes there.
pub fn not_run(plan: &Arc<dyn ExecutionPlan>, context: &Arc<TaskContext>) -> Result<()> {
    if let Some(nodes) = context.session_config().get_extension::<NotRunNodes>() {
        nodes.insert(plan);
    }
    let told = plan.not_run(context);
    let inputs = plan.children().into_iter();
    inputs.fold(told, |told, input| {
        let input = not_run(input, context);
        told.and(input)
    })
}

/// The nodes of a plan that were told that they do not run (see
/// [`not_run`]), for EXPLAIN ANALYZE to tell them from nodes that ran: a
/// session records them that has this among the extensions of its
/// configuration. It holds the nodes, so that no other node takes the place
/// in memory of one of them while it is asked about.
#[derive(Debug, Default)]
pub struct NotRunNodes(Mutex<HashMap<usize, Arc<dyn ExecutionPlan>>>);

impl NotRunNodes {
    fn insert(&self, plan: &Arc<dyn ExecutionPlan>) {
        let mut nodes = self.0.lock();
        nodes.insert(Self::address(plan), Arc::clone(plan));
    }

    /// Whether `plan` itself, and not a node of the same plan elsewhere, was
    /// told that it does not run.
    pub fn contains(&self, plan: &Arc<dyn ExecutionPlan>) -> bool {
        self.0.lock().contains_key(&Self::address(plan))
    }

    fn address(plan: &Arc<dyn ExecutionPlan>) -> usize {
        Arc::as_ptr(plan).cast::<()>() as usize
    }
}

/// What kind of artifact that the operators of this crate keep `artifact`
/// is, by the name users see: the table of a hash join that collects its
/// build side, or the tables of all the partitions of a partitioned one.
/// `None` for an artifact of another crate.
pub fn artifact_kind(artifact: &(dyn Any + Send + Sync)) -> Option<&'static str> {
    crate::joins::artifact_kind(artifact)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use std::collections::HashMap;
    use std::fmt::Formatter;
    use std::sync::Weak;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::common::collect;
    use crate::execution_plan::{ChildrenPropertiesMode, ReplaceChildrenOptions};
    use crate::filter::FilterExec;
    use crate::fingerprint::{NoFingerprint, fingerprint_plan};
    use crate::joins::join_hash_map::JoinHashMapU32;
    use crate::joins::utils::{ColumnIndex, JoinFilter};
    use crate::joins::{HashJoinExec, HashJoinExecBuilder, JoinOn, PartitionMode};
    use crate::repartition::RepartitionExec;
    use crate::stream::RecordBatchStreamAdapter;
    use crate::test::exec::{BlockingExec, MockExec};
    use crate::test::{TestMemoryExec, build_table_i32};
    use crate::{DisplayAs, DisplayFormatType, Partitioning, PlanProperties};

    use arrow::array::{
        ArrayRef, Int32Array, RecordBatchOptions, StringArray, StringViewArray,
    };
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::util::display::{ArrayFormatter, FormatOptions};
    use datafusion_common::instant::Instant;
    use datafusion_common::tree_node::TreeNodeRecursion;
    use datafusion_common::{
        DataFusionError, JoinSide, JoinType, NullEquality, exec_err,
    };
    use datafusion_common_runtime::SpawnedTask;
    use datafusion_execution::SendableRecordBatchStream;
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions::{Column, binary, col, lit};
    use futures::{FutureExt, StreamExt};
    use parking_lot::Mutex;
    use tokio::sync::Semaphore;

    type Plan = Arc<dyn ExecutionPlan>;

    /// Keeps every artifact, by the fingerprint of plans over tables in
    /// memory, which are told apart by their rows.
    #[derive(Debug, Default)]
    pub(crate) struct Kept {
        artifacts: Mutex<HashMap<Fingerprint, Arc<dyn Any + Send + Sync>>>,
        /// The cost of the artifact that was kept last.
        cost: Mutex<Duration>,
        /// The bytes of the artifact that was kept last.
        bytes: Mutex<usize>,
        verify: AtomicBool,
        /// Whether its sessions reuse nothing.
        off: AtomicBool,
        /// Whether tables of different rows share a fingerprint, as they
        /// would if a rule left out what tells them apart.
        tables_alike: AtomicBool,
        /// Whether every artifact is kept and found under one key, as it
        /// would be if the keys left out what tells artifacts apart.
        one_key: AtomicBool,
        /// The bytes of the largest artifact that is kept, if there is a
        /// bound.
        max_bytes: AtomicUsize,
        /// The bytes that it has room for now, if there is a bound.
        room: AtomicUsize,
        /// The times an artifact of it was taken.
        used: AtomicUsize,
        /// Whether it declines to keep what it is given.
        declines: AtomicBool,
        /// The artifact that it declined last.
        declined: Mutex<Option<Weak<dyn Any + Send + Sync>>>,
    }

    impl Kept {
        fn len(&self) -> usize {
            self.artifacts.lock().len()
        }

        fn key(&self, key: &Fingerprint) -> Fingerprint {
            match self.one_key.load(Ordering::Relaxed) {
                true => Fingerprint::from_bytes([0; 16]),
                false => *key,
            }
        }

        /// Whether anything but this holds one of the artifacts.
        fn in_use(&self) -> bool {
            let artifacts = self.artifacts.lock();
            artifacts.values().any(|kept| Arc::strong_count(kept) > 1)
        }
    }

    impl PlanArtifacts for Kept {
        fn fingerprint(
            &self,
            plan: &Arc<dyn ExecutionPlan>,
            _config: &SessionConfig,
        ) -> Option<Fingerprint> {
            if self.off.load(Ordering::Relaxed) {
                return None;
            }
            let salt = Fingerprint::from_bytes([0; 16]);
            let fingerprint = fingerprint_plan(plan.as_ref(), &salt, &|plan, state| {
                if let Some(table) = plan.downcast_ref::<TestMemoryExec>() {
                    if !self.tables_alike.load(Ordering::Relaxed) {
                        state.write_str(&format!("{:?}", table.partitions()));
                    }
                    return Some(Ok(NodeFingerprint::Deterministic));
                }
                (plan.is::<MockExec>() || plan.is::<BlockingExec>())
                    .then_some(Ok(NodeFingerprint::Deterministic))
            });
            (!fingerprint.any_valid && !fingerprint.partial)
                .then(|| fingerprint.fingerprint.ok())
                .flatten()
        }

        fn verify(&self, _options: &ConfigOptions) -> bool {
            self.verify.load(Ordering::Relaxed)
        }

        fn get(&self, key: &Fingerprint) -> Option<Arc<dyn Any + Send + Sync>> {
            let artifact = self.peek(key)?;
            self.used.fetch_add(1, Ordering::Relaxed);
            Some(artifact)
        }

        fn peek(&self, key: &Fingerprint) -> Option<Arc<dyn Any + Send + Sync>> {
            self.artifacts.lock().get(&self.key(key)).cloned()
        }

        fn insert(
            &self,
            key: Fingerprint,
            artifact: Arc<dyn Any + Send + Sync>,
            bytes: usize,
            cost: Duration,
        ) -> bool {
            assert!(bytes > 0);
            if self.declines.load(Ordering::Relaxed) {
                *self.declined.lock() = Some(Arc::downgrade(&artifact));
                return false;
            }
            *self.cost.lock() = cost;
            *self.bytes.lock() = bytes;
            self.artifacts.lock().insert(self.key(&key), artifact);
            true
        }

        fn max_bytes(&self, _options: &ConfigOptions) -> usize {
            match self.max_bytes.load(Ordering::Relaxed) {
                0 => usize::MAX,
                max_bytes => max_bytes,
            }
        }

        fn room(&self) -> usize {
            match self.room.load(Ordering::Relaxed) {
                0 => usize::MAX,
                room => room,
            }
        }
    }

    /// The times the observers of a test ran, the rows they were told of
    /// when they did not, and the times they were told that they do not run.
    #[derive(Debug, Default)]
    struct Counts {
        ran: AtomicUsize,
        told: AtomicUsize,
        skipped: AtomicUsize,
    }

    impl Counts {
        fn get(&self) -> (usize, usize, usize) {
            let count = |count: &AtomicUsize| count.load(Ordering::Relaxed);
            (count(&self.ran), count(&self.told), count(&self.skipped))
        }
    }

    /// Passes on the rows of its input, and counts what it is asked and
    /// told.
    #[derive(Debug)]
    struct Observer {
        input: Plan,
        counts: Arc<Counts>,
        /// Whether its fingerprint tells the rows of each of its partitions.
        names_partitions: bool,
        /// The partition that fails once it has returned its rows, if any.
        fails: Option<usize>,
        /// What each partition takes a permit of before it returns its rows,
        /// if they wait to be let to.
        waits: Option<Arc<Semaphore>>,
        /// Whether it fails when it is told that it does not run.
        refuses: bool,
    }

    impl Observer {
        fn over(input: Plan, counts: &Arc<Counts>) -> Plan {
            Arc::new(Self {
                input,
                counts: Arc::clone(counts),
                names_partitions: false,
                fails: None,
                waits: None,
                refuses: false,
            })
        }
    }

    impl DisplayAs for Observer {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            write!(f, "Observer")
        }
    }

    impl ExecutionPlan for Observer {
        fn name(&self) -> &'static str {
            "Observer"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            self.input.properties()
        }

        fn fingerprint(
            &self,
            _state: &mut Fingerprinter,
        ) -> Result<NodeFingerprint, NoFingerprint> {
            Ok(NodeFingerprint::Transparent)
        }

        fn output_reused(
            &self,
            rows: &[RecordBatch],
            _context: &Arc<TaskContext>,
        ) -> Result<()> {
            let rows = rows.iter().map(RecordBatch::num_rows).sum();
            self.counts.told.fetch_add(rows, Ordering::Relaxed);
            Ok(())
        }

        fn not_run(&self, _context: &Arc<TaskContext>) -> Result<()> {
            if self.refuses {
                return exec_err!("cannot be told");
            }
            self.counts.skipped.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn partitions_by_fingerprint(&self) -> bool {
            self.names_partitions || self.input.partitions_by_fingerprint()
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn replace_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn ExecutionPlan>>,
            _options: ReplaceChildrenOptions,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(Self {
                input: children.swap_remove(0),
                counts: Arc::clone(&self.counts),
                names_partitions: self.names_partitions,
                fails: self.fails,
                waits: self.waits.clone(),
                refuses: self.refuses,
            }))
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
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            self.counts.ran.fetch_add(1, Ordering::Relaxed);
            let rows = self.input.execute(partition, context)?;
            if let Some(waits) = &self.waits {
                let (waits, schema) = (Arc::clone(waits), rows.schema());
                let rows = futures::stream::once(async move {
                    waits.acquire().await.unwrap().forget();
                    rows
                });
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    rows.flatten(),
                )));
            }
            if self.fails != Some(partition) {
                return Ok(rows);
            }
            let failure = futures::stream::once(async { exec_err!("no more") });
            let schema = rows.schema();
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                rows.chain(failure),
            )))
        }
    }

    /// The configuration of a session that reuses the artifacts of `kept`,
    /// if any.
    pub(crate) fn session(kept: Option<&Arc<Kept>>) -> SessionConfig {
        let config = SessionConfig::new();
        match kept {
            Some(kept) => {
                let artifacts = Arc::clone(kept) as Arc<dyn PlanArtifacts>;
                config.with_extension(Arc::new(PlanReuse(artifacts)))
            }
            None => config,
        }
    }

    fn context(kept: Option<&Arc<Kept>>) -> Arc<TaskContext> {
        Arc::new(TaskContext::default().with_session_config(session(kept)))
    }

    /// A session whose queries have `limit` bytes of memory.
    fn limited(kept: Option<&Arc<Kept>>, limit: usize) -> Arc<TaskContext> {
        let runtime = RuntimeEnvBuilder::new().with_memory_limit(limit, 1.0);
        let context = TaskContext::default().with_session_config(session(kept));
        Arc::new(context.with_runtime(runtime.build_arc().unwrap()))
    }

    /// Rows of the columns `a`, `b` and `c` with `prefix`, where `b` is ten
    /// times `a` and `c` a hundred times.
    fn batch(prefix: &str, a: &[i32]) -> RecordBatch {
        let column = |name: &str, times: i32| {
            let values = a.iter().map(|a| a * times).collect::<Vec<_>>();
            (format!("{prefix}{name}"), values)
        };
        let (a, b, c) = (column("a", 1), column("b", 10), column("c", 100));
        build_table_i32((&a.0, &a.1), (&b.0, &b.1), (&c.0, &c.1))
    }

    fn table_of(batch: RecordBatch) -> Plan {
        let schema = batch.schema();
        TestMemoryExec::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    fn table(prefix: &str, a: &[i32]) -> Plan {
        table_of(batch(prefix, a))
    }

    /// The table of `a` whose first column holds strings.
    fn text_table(prefix: &str, a: &[i32]) -> Plan {
        let numbers = batch(prefix, a);
        let text = StringArray::from_iter_values(a.iter().map(|a| format!("k{a}")));
        let mut fields = numbers.schema().fields().to_vec();
        fields[0] = Arc::new(Field::new(format!("{prefix}a"), DataType::Utf8, false));
        let mut columns = numbers.columns().to_vec();
        columns[0] = Arc::new(text);
        table_of(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap())
    }

    /// The rows of `a` with `prefix`, cut from a batch of four times as many:
    /// column `a` holds a string of `a` modulo 10, too long for its view,
    /// and column `b` holds `a`.
    fn cut_table(prefix: &str, a: &[i32]) -> Plan {
        let all = || a.iter().chain(a).chain(a).chain(a);
        let text = all().map(|a| format!("a long key of {:08}", a % 10));
        let fields = vec![
            Field::new(format!("{prefix}a"), DataType::Utf8View, false),
            Field::new(format!("{prefix}b"), DataType::Int32, false),
        ];
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringViewArray::from_iter_values(text)),
            Arc::new(Int32Array::from_iter_values(all().copied())),
        ];
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns);
        table_of(batch.unwrap().slice(0, a.len()))
    }

    /// A table of one column `a` with `prefix` that may hold nulls.
    fn nullable_table(prefix: &str, a: &[Option<i32>]) -> Plan {
        let field = Field::new(format!("{prefix}a"), DataType::Int32, true);
        let values: ArrayRef = Arc::new(Int32Array::from(a.to_vec()));
        let schema = Arc::new(Schema::new(vec![field]));
        table_of(RecordBatch::try_new(schema, vec![values]).unwrap())
    }

    /// The table of `a` in `partitions` partitions by the remainder of `a`,
    /// under a node whose fingerprint tells the rows of each.
    fn laid_out(prefix: &str, a: &[i32], partitions: usize) -> Plan {
        let of_partitions = (0..partitions).map(|partition| {
            let a = a.iter().filter(|a| **a as usize % partitions == partition);
            vec![batch(prefix, &a.copied().collect::<Vec<_>>())]
        });
        let of_partitions = of_partitions.collect::<Vec<_>>();
        let schema = of_partitions[0][0].schema();
        Arc::new(Observer {
            input: TestMemoryExec::try_new_exec(&of_partitions, schema, None).unwrap(),
            counts: Arc::default(),
            names_partitions: true,
            fails: None,
            waits: None,
            refuses: false,
        })
    }

    fn left() -> Plan {
        table("l", &[1, 2, 2, 3, 5])
    }

    fn right() -> Plan {
        table("r", &[2, 3, 3, 4])
    }

    /// How the tables of a test are keyed: on one number, which a join looks
    /// up in an array; on one string or on two numbers, which it hashes.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Keys {
        Number,
        Text,
        Two,
    }

    impl Keys {
        const ALL: [Keys; 3] = [Keys::Number, Keys::Text, Keys::Two];

        fn table(self, prefix: &str, a: &[i32]) -> Plan {
            match self {
                Keys::Text => text_table(prefix, a),
                Keys::Number | Keys::Two => table(prefix, a),
            }
        }

        fn columns(self) -> &'static [usize] {
            match self {
                Keys::Number | Keys::Text => &[0],
                Keys::Two => &[0, 1],
            }
        }
    }

    fn on(left: &Plan, right: &Plan, columns: &[usize]) -> JoinOn {
        let key = |input: &Plan, column: usize| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(input.schema().field(column).name(), column))
        };
        let on = columns.iter().map(|c| (key(left, *c), key(right, *c)));
        on.collect()
    }

    /// The join of `left` and `right` on their `columns`, which collects
    /// `left`, to be built.
    fn joining(
        left: Plan,
        right: Plan,
        join_type: JoinType,
        columns: &[usize],
    ) -> HashJoinExecBuilder {
        let on = on(&left, &right, columns);
        HashJoinExecBuilder::new(left, right, on, join_type)
            .with_partition_mode(PartitionMode::CollectLeft)
    }

    /// The join of `left` and `right` on their first columns, which collects
    /// `left`.
    fn join(left: Plan, right: Plan, join_type: JoinType) -> HashJoinExec {
        joining(left, right, join_type, &[0]).build().unwrap()
    }

    /// The join of `left` and `right` on their `columns`, each hashed on its
    /// column `hashed_on` into `partitions` partitions: the join builds a table
    /// of each partition of `left`.
    fn partitioned_on(
        left: Plan,
        right: Plan,
        join_type: JoinType,
        columns: &[usize],
        hashed_on: usize,
        partitions: usize,
    ) -> HashJoinExec {
        let hashed = |input: Plan| -> Plan {
            let name = input.schema().field(hashed_on).name().clone();
            let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new(&name, hashed_on));
            let partitioning = Partitioning::Hash(vec![key], partitions);
            Arc::new(RepartitionExec::try_new(input, partitioning).unwrap())
        };
        by_partition(hashed(left), hashed(right), join_type, columns)
    }

    fn partitioned(
        left: Plan,
        right: Plan,
        join_type: JoinType,
        partitions: usize,
    ) -> HashJoinExec {
        partitioned_on(left, right, join_type, &[0], 0, partitions)
    }

    /// The join on their `columns` of each partition of `left` with that of
    /// `right`.
    fn by_partition(
        left: Plan,
        right: Plan,
        join_type: JoinType,
        columns: &[usize],
    ) -> HashJoinExec {
        joining(left, right, join_type, columns)
            .with_partition_mode(PartitionMode::Partitioned)
            .build()
            .unwrap()
    }

    fn partitions(join: &dyn ExecutionPlan) -> usize {
        join.properties().partitioning.partition_count()
    }

    /// The rows of `batches`, sorted.
    fn sorted(batches: &[RecordBatch]) -> Result<Vec<String>> {
        let options = FormatOptions::default().with_null("null");
        let mut rows = vec![];
        for batch in batches {
            let columns = batch.columns().iter();
            let columns = columns
                .map(|column| ArrayFormatter::try_new(column, &options))
                .collect::<Result<Vec<_>, _>>()?;
            rows.extend((0..batch.num_rows()).map(|row| {
                let values = columns.iter().map(|column| column.value(row).to_string());
                values.collect::<Vec<_>>().join(" ")
            }));
        }
        rows.sort();
        Ok(rows)
    }

    /// The rows of `join`, sorted: each partition is run to its end before
    /// the next one starts.
    async fn rows(
        join: &dyn ExecutionPlan,
        context: &Arc<TaskContext>,
    ) -> Result<Vec<String>> {
        let mut batches = vec![];
        for partition in 0..partitions(join) {
            let stream = join.execute(partition, Arc::clone(context))?;
            batches.extend(collect(stream).await?);
        }
        sorted(&batches)
    }

    fn metric(join: &dyn ExecutionPlan, name: &str) -> usize {
        let metrics = join.metrics().unwrap();
        metrics
            .sum_by_name(name)
            .map_or(0, |value| value.as_usize())
    }

    /// Runs `join` with the artifacts and returns whether it took what it
    /// builds of its build side from them, once its rows are found to be
    /// those of the join `plain` without artifacts.
    async fn reused(kept: &Arc<Kept>, join: HashJoinExec, plain: HashJoinExec) -> bool {
        let expected = rows(&plain, &context(None)).await.unwrap();
        let session = context(Some(kept));
        assert_eq!(rows(&join, &session).await.unwrap(), expected);
        assert_eq!(metric(&plain, "build_reused"), 0);
        let built = metric(&join, "build_input_rows");
        let reused = match metric(&join, "build_reused") {
            0 => {
                assert_eq!(built, metric(&plain, "build_input_rows"));
                false
            }
            reused => {
                assert_eq!(reused, partitions(&join));
                assert_eq!(built, 0);
                true
            }
        };
        // What the join reserved, it gave back: its tables are the
        // artifacts'.
        drop(join);
        assert_eq!(session.memory_pool().reserved(), 0);
        reused
    }

    const TYPES_WITH_BUILD_ROWS_LEFT: [JoinType; 8] = [
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti,
        JoinType::LeftMark,
    ];

    #[test]
    fn a_digest_tells_rows_apart_whatever_their_order_and_their_batches() {
        let of = |batches: &[RecordBatch]| {
            let mut digest = RowsDigest::default();
            for batch in batches.iter() {
                digest.add(batch).unwrap();
            }
            digest
        };
        let rows = batch("l", &[1, 2, 2, 3, 5]);
        let digest = of(std::slice::from_ref(&rows));
        assert_eq!(digest.rows(), 5);
        assert_eq!(of(&[rows.slice(3, 2), rows.slice(0, 3)]), digest);
        assert_eq!(of(&[batch("l", &[5, 3, 2, 2, 1])]), digest);
        // The digests of parts of the rows, merged in any order.
        let (first, second) = (of(&[rows.slice(0, 2)]), of(&[rows.slice(2, 3)]));
        for (mut merged, other) in [(first, second), (second, first)] {
            merged.merge(&other);
            assert_eq!(merged, digest);
            assert_eq!(merged.rows(), 5);
        }
        // As many rows of the same values, of which another one repeats.
        assert_ne!(of(&[batch("l", &[1, 2, 3, 3, 5])]), digest);
        assert_ne!(of(&[batch("l", &[1, 2, 2, 3])]), digest);
        // Rows without columns are told apart by their count.
        let empty = |rows: usize| {
            let rows = RecordBatchOptions::new().with_row_count(Some(rows));
            let schema = Arc::new(Schema::empty());
            RecordBatch::try_new_with_options(schema, vec![], &rows).unwrap()
        };
        assert_eq!(of(&[empty(2), empty(3)]), of(&[empty(5)]));
        assert_eq!(of(&[empty(5)]).rows(), 5);
        assert_ne!(of(&[empty(4)]), of(&[empty(5)]));
    }

    #[tokio::test]
    async fn joins_of_every_type_and_probe_side_share_one_build_side() {
        for keys in Keys::ALL {
            let kept = Arc::new(Kept::default());
            let join = |probe: &[i32], join_type: JoinType| {
                let left = keys.table("l", &[1, 2, 2, 3, 5]);
                let right = keys.table("r", probe);
                joining(left, right, join_type, keys.columns())
                    .build()
                    .unwrap()
            };
            let inner = || join(&[2, 3, 3, 4], JoinType::Inner);
            let first = inner();
            assert!(!reused(&kept, inner(), first).await, "{keys:?}");
            assert_eq!(kept.len(), 1);
            assert!(reused(&kept, inner(), inner()).await, "{keys:?}");
            // The rows of the build side that no probe row matched are those
            // of each execution.
            for join_type in TYPES_WITH_BUILD_ROWS_LEFT {
                for probe in [&[2, 3, 3, 4][..], &[5, 6], &[]] {
                    let join = || join(probe, join_type);
                    assert!(
                        reused(&kept, join(), join()).await,
                        "{keys:?} {join_type} {probe:?}"
                    );
                }
            }
            assert_eq!(kept.len(), 1);
            // Only a key of one number is looked up in an array.
            let plain = inner();
            rows(&plain, &context(None)).await.unwrap();
            let in_array = metric(&plain, "array_map_created_count");
            assert_eq!(in_array, usize::from(keys == Keys::Number), "{keys:?}");
        }
    }

    #[tokio::test]
    async fn a_join_that_stops_early_has_built_all_of_its_build_side() {
        let kept = Arc::new(Kept::default());
        let inner = || join(left(), right(), JoinType::Inner);
        let limited = ExecutionPlan::with_fetch(&inner(), Some(1)).unwrap();
        let limited = rows(limited.as_ref(), &context(Some(&kept))).await.unwrap();
        assert_eq!(limited.len(), 1);
        assert_eq!(kept.len(), 1);
        assert!(reused(&kept, inner(), inner()).await);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn joins_running_at_once_share_one_build_side() {
        // A probe side whose rows come from another task, twice: the joins
        // yield as they probe, and run side by side.
        fn full(probe: &[i32]) -> HashJoinExec {
            let rows = batch("r", probe);
            let schema = rows.schema();
            let probe = MockExec::new(vec![Ok(rows.clone()), Ok(rows)], schema);
            join(left(), Arc::new(probe), JoinType::Full)
        }
        let kept = Arc::new(Kept::default());
        assert!(!reused(&kept, full(&[1]), full(&[1])).await);
        let joins = (0..16).map(|n| {
            let kept = Arc::clone(&kept);
            let probe = [n % 7, 3];
            SpawnedTask::spawn(
                async move { reused(&kept, full(&probe), full(&probe)).await },
            )
        });
        for join in joins.collect::<Vec<_>>() {
            assert!(join.join().await.unwrap());
        }
        assert_eq!(kept.len(), 1);
    }

    #[tokio::test]
    async fn a_build_side_is_shared_only_for_the_same_rows_keyed_the_same() {
        let kept = Arc::new(Kept::default());
        let inner = || join(left(), right(), JoinType::Inner);
        assert!(!reused(&kept, inner(), inner()).await);
        // Other rows.
        let other = || join(table("l", &[1, 2, 2, 3, 6]), right(), JoinType::Inner);
        assert!(!reused(&kept, other(), other()).await);
        // Another key, and the same key with nulls equal.
        let second = || {
            joining(left(), right(), JoinType::Inner, &[1])
                .build()
                .unwrap()
        };
        assert!(!reused(&kept, second(), second()).await);
        let nulls = || {
            joining(left(), right(), JoinType::Inner, &[0])
                .with_null_equality(NullEquality::NullEqualsNull)
                .build()
                .unwrap()
        };
        assert!(!reused(&kept, nulls(), nulls()).await);
        assert_eq!(kept.len(), 4);
        // Each is taken by the joins that built it.
        assert!(reused(&kept, inner(), inner()).await);
        assert!(reused(&kept, other(), other()).await);
        assert!(reused(&kept, second(), second()).await);
        assert!(reused(&kept, nulls(), nulls()).await);
        assert_eq!(kept.len(), 4);
    }

    #[tokio::test]
    async fn build_sides_of_one_fingerprint_and_other_schemas_are_kept_apart() {
        let kept = Arc::new(Kept::default());
        kept.tables_alike.store(true, Ordering::Relaxed);
        // The same rows, of a column that may hold nulls.
        let nullable = || {
            let rows = batch("l", &[1, 2, 2, 3, 5]);
            let mut fields = rows.schema().fields().to_vec();
            fields[2] = Arc::new(fields[2].as_ref().clone().with_nullable(true));
            let schema = Arc::new(Schema::new(fields));
            let rows = RecordBatch::try_new(schema, rows.columns().to_vec());
            join(table_of(rows.unwrap()), right(), JoinType::Inner)
        };
        let inner = || join(left(), right(), JoinType::Inner);
        assert!(!reused(&kept, inner(), inner()).await);
        assert!(!reused(&kept, nullable(), nullable()).await);
        assert_eq!(kept.len(), 2);
        assert!(reused(&kept, inner(), inner()).await);
        assert!(reused(&kept, nullable(), nullable()).await);
    }

    #[tokio::test]
    async fn an_empty_build_side_is_shared() {
        let kept = Arc::new(Kept::default());
        let full = || join(table("l", &[]), right(), JoinType::Full);
        assert!(!reused(&kept, full(), full()).await);
        assert!(reused(&kept, full(), full()).await);
    }

    #[tokio::test]
    async fn a_null_aware_anti_join_takes_a_kept_build_side() {
        let builds = [[Some(1), Some(2), Some(4)], [Some(1), None, Some(4)]];
        let probes = [&[Some(2), Some(3)][..], &[Some(2), None], &[]];
        for build in builds {
            let kept = Arc::new(Kept::default());
            for (taken, probe) in probes.into_iter().enumerate() {
                let anti = || {
                    let left = nullable_table("l", &build);
                    let right = nullable_table("r", probe);
                    joining(left, right, JoinType::LeftAnti, &[0])
                        .with_null_aware(true)
                        .build()
                        .unwrap()
                };
                assert_eq!(
                    reused(&kept, anti(), anti()).await,
                    taken > 0,
                    "{build:?} {probe:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_kept_table_holds_no_more_than_its_rows_need() {
        // Rows cut from four times as many, with ten distinct strings: as
        // they are, they hold more than four times the bytes they need.
        let a = (0..4000).collect::<Vec<_>>();
        // A view, a string of 22 bytes and a number for each row.
        let needed = a.len() * (16 + 22 + 4);
        let probe = [3, 13, 4001, 7];
        // Keyed on the strings, which a join hashes, on the numbers, which
        // it looks up in an array, and on both.
        for columns in [&[0][..], &[1], &[0, 1]] {
            for partitions in [1, 3] {
                let join = |join_type: JoinType, null_aware: bool| {
                    let (left, right) = (cut_table("l", &a), cut_table("r", &probe));
                    if partitions > 1 {
                        return partitioned_on(
                            left, right, join_type, columns, columns[0], partitions,
                        );
                    }
                    joining(left, right, join_type, columns)
                        .with_null_aware(null_aware)
                        .build()
                        .unwrap()
                };
                let case = format!("on {columns:?} in {partitions}");
                let kept = Arc::new(Kept::default());
                let inner = || join(JoinType::Inner, false);
                assert!(!reused(&kept, inner(), inner()).await, "{case}");
                // The tables: on the strings, a chain of the rows and slots
                // for ten; on the numbers, an array of their range in each
                // partition; on both, slots for every row.
                let table = match columns {
                    [0] => a.len() * size_of::<u32>(),
                    [1] => partitions * a.len() * size_of::<u32>(),
                    _ => JoinHashMapU32::size_for(a.len()),
                };
                let most = needed + table + partitions * 2048;
                let bytes = *kept.bytes.lock();
                assert!(bytes <= most, "{case}: {bytes} bytes, at most {most}");
                for join_type in TYPES_WITH_BUILD_ROWS_LEFT {
                    let join = || join(join_type, false);
                    assert!(reused(&kept, join(), join()).await, "{case} {join_type}");
                }
                if partitions == 1 && columns.len() == 1 {
                    let anti = || join(JoinType::LeftAnti, true);
                    assert!(reused(&kept, anti(), anti()).await, "{case}");
                }
                // A session that verifies finds the table kept to be the one
                // built again.
                kept.verify.store(true, Ordering::Relaxed);
                let expected = rows(&inner(), &context(None)).await.unwrap();
                let verified = rows(&inner(), &context(Some(&kept))).await;
                assert_eq!(verified.unwrap(), expected, "{case}");
            }
        }
    }

    #[tokio::test]
    async fn a_join_with_a_filter_takes_the_table_of_a_join_without_one() {
        let kept = Arc::new(Kept::default());
        let inner = || join(left(), right(), JoinType::Inner);
        assert!(!reused(&kept, inner(), inner()).await);
        // Of the rows of equal keys, those whose right side is past 250
        // match: the others are rows that no row matched.
        let filtered = |join_type: JoinType| {
            let field = Field::new("rc", DataType::Int32, false);
            let schema = Arc::new(Schema::new(vec![field]));
            let past = binary(col("rc", &schema)?, Operator::Gt, lit(250), &schema)?;
            let from = ColumnIndex {
                index: 2,
                side: JoinSide::Right,
            };
            let filter = JoinFilter::new(past, vec![from], schema);
            joining(left(), right(), join_type, &[0])
                .with_filter(Some(filter))
                .build()
        };
        for join_type in [JoinType::Inner, JoinType::Left, JoinType::Full] {
            let join = || filtered(join_type).unwrap();
            assert!(reused(&kept, join(), join()).await, "{join_type}");
        }
        assert_eq!(kept.len(), 1);
    }

    #[tokio::test]
    async fn a_session_that_verifies_computes_the_build_side_again() {
        let kept = Arc::new(Kept::default());
        let inner = || join(left(), right(), JoinType::Inner);
        assert!(!reused(&kept, inner(), inner()).await);
        kept.verify.store(true, Ordering::Relaxed);
        let again = inner();
        let expected = rows(&inner(), &context(None)).await.unwrap();
        assert_eq!(rows(&again, &context(Some(&kept))).await.unwrap(), expected);
        // It took nothing.
        assert_eq!(metric(&again, "build_reused"), 0);
        assert_eq!(metric(&again, "build_input_rows"), 5);
        // A fingerprint that two build sides of different rows share is
        // found out: the join fails instead of returning the rows of the
        // other.
        kept.tables_alike.store(true, Ordering::Relaxed);
        kept.verify.store(false, Ordering::Relaxed);
        assert!(!reused(&kept, inner(), inner()).await);
        kept.verify.store(true, Ordering::Relaxed);
        let fails = |a: &[i32]| {
            let other = join(table("l", a), right(), JoinType::Inner);
            let session = context(Some(&kept));
            async move { rows(&other, &session).await.unwrap_err() }
        };
        let error = fails(&[1, 2, 2, 3, 6]).await;
        // An error of the execution, which says what to do about it.
        assert!(
            matches!(error.find_root(), DataFusionError::Execution(_)),
            "{error}"
        );
        let error = error.to_string();
        assert!(error.contains("hash join on (la)"), "{error}");
        assert!(
            error.contains("differs from the one built again: 5 rows of other values"),
            "{error}"
        );
        assert!(error.contains("lakeserve.reuse.enabled = false"), "{error}");
        let error = fails(&[1, 2, 2, 3]).await.to_string();
        assert!(error.contains("5 rows kept and 4 built"), "{error}");
        // Rows in another order are the same build side.
        let reordered = join(table("l", &[5, 3, 2, 2, 1]), right(), JoinType::Inner);
        assert_eq!(
            rows(&reordered, &context(Some(&kept))).await.unwrap(),
            expected
        );
    }

    #[tokio::test]
    async fn a_session_that_verifies_uses_no_table() {
        let joins: [fn() -> HashJoinExec; 2] = [
            || join(left(), right(), JoinType::Inner),
            || partitioned(left(), right(), JoinType::Inner, 3),
        ];
        for join in joins {
            let kept = Arc::new(Kept::default());
            let used = || kept.used.load(Ordering::Relaxed);
            assert!(!reused(&kept, join(), join()).await);
            assert_eq!(used(), 0);
            assert!(reused(&kept, join(), join()).await);
            assert_eq!(used(), 1);
            // The table that is only compared with the one built again is
            // looked at, and not taken.
            kept.verify.store(true, Ordering::Relaxed);
            rows(&join(), &context(Some(&kept))).await.unwrap();
            assert_eq!(used(), 1);
        }
    }

    #[tokio::test]
    async fn a_session_that_verifies_finds_a_table_of_the_same_rows_keyed_otherwise() {
        let kept = Arc::new(Kept::default());
        kept.one_key.store(true, Ordering::Relaxed);
        let on = |column: usize| {
            joining(left(), right(), JoinType::Inner, &[column])
                .build()
                .unwrap()
        };
        assert!(!reused(&kept, on(0), on(0)).await);
        kept.verify.store(true, Ordering::Relaxed);
        rows(&on(0), &context(Some(&kept))).await.unwrap();
        let error = rows(&on(1), &context(Some(&kept))).await.unwrap_err();
        let error = error.to_string();
        assert!(error.contains("hash join on (lb)"), "{error}");
        assert!(error.contains("5 rows of other values or keys"), "{error}");
    }

    #[tokio::test]
    async fn a_build_side_that_fails_or_stops_early_is_not_kept() {
        let kept = Arc::new(Kept::default());
        let schema = left().schema();
        let failing: Plan = Arc::new(MockExec::new(
            vec![Ok(batch("l", &[1])), exec_err!("no more")],
            Arc::clone(&schema),
        ));
        let failed = join(failing, right(), JoinType::Inner);
        assert!(rows(&failed, &context(Some(&kept))).await.is_err());
        assert_eq!(kept.len(), 0);

        // A query that is cancelled while it builds.
        let waiting: Plan = Arc::new(BlockingExec::new(schema, 1));
        let cancelled = join(waiting, right(), JoinType::Inner);
        let mut stream = cancelled.execute(0, context(Some(&kept))).unwrap();
        assert!(stream.next().now_or_never().is_none());
        drop(stream);
        assert_eq!(kept.len(), 0);
    }

    #[tokio::test]
    async fn nodes_that_only_pass_rows_on_are_told_of_the_rows_taken_instead() {
        let kept = Arc::new(Kept::default());
        let counts = Arc::new(Counts::default());
        let observer = |input: Plan| Observer::over(input, &counts);
        let plain = || join(left(), right(), JoinType::Inner);
        // Two observers, one over the other, share the fingerprint of the
        // table below them: each runs when the join builds.
        let observed = || join(observer(observer(left())), right(), JoinType::Inner);
        assert!(!reused(&kept, observed(), plain()).await);
        assert_eq!(counts.get(), (2, 0, 0));
        assert_eq!(kept.len(), 1);
        // Neither runs when the join takes what it built, and each is told of
        // the five rows.
        assert!(reused(&kept, observed(), plain()).await);
        assert_eq!(counts.get(), (2, 10, 2));
        // The join without them takes the same build side.
        assert!(reused(&kept, plain(), plain()).await);
        assert_eq!(counts.get(), (2, 10, 2));
        // In verify mode they run, and are not told of rows they saw.
        kept.verify.store(true, Ordering::Relaxed);
        let expected = rows(&plain(), &context(None)).await.unwrap();
        assert_eq!(
            rows(&observed(), &context(Some(&kept))).await.unwrap(),
            expected
        );
        assert_eq!(counts.get(), (4, 10, 2));
    }

    #[tokio::test]
    async fn every_node_under_rows_that_were_taken_is_told_that_it_does_not_run() {
        let kept = Arc::new(Kept::default());
        let counts = Arc::new(Counts::default());
        let observer = |input: Plan| Observer::over(input, &counts);
        // A filter does more with its rows than pass them on: the observer
        // under it is told of no rows.
        let filtered = |input: Plan| -> Plan {
            Arc::new(FilterExec::try_new(lit(true), input).unwrap())
        };
        let plain = || join(filtered(left()), right(), JoinType::Inner);
        let observed = || {
            let build = observer(filtered(observer(left())));
            join(build, right(), JoinType::Inner)
        };
        assert!(!reused(&kept, observed(), plain()).await);
        assert_eq!(counts.get(), (2, 0, 0));
        // When the join takes what it built, neither observer runs, and both
        // are told so: the one above the filter with the five rows.
        assert!(reused(&kept, observed(), plain()).await);
        assert_eq!(counts.get(), (2, 5, 2));
        // A plan that is told on its own.
        let build = observer(filtered(observer(left())));
        not_run(&build, &context(None)).unwrap();
        assert_eq!(counts.get(), (2, 5, 4));
    }

    #[tokio::test]
    async fn a_join_counts_the_tables_that_the_artifacts_keep_of_those_it_built() {
        let collected = || join(left(), right(), JoinType::Inner);
        let plain = collected();
        rows(&plain, &context(None)).await.unwrap();
        assert!(plain.metrics().unwrap().sum_by_name("build_kept").is_none());
        let kept = Arc::new(Kept::default());
        let first = collected();
        assert!(first.build_artifact_key(&session(None)).is_none());
        let key = first.build_artifact_key(&session(Some(&kept))).unwrap();
        assert_eq!(kept.len(), 0);
        rows(&first, &context(Some(&kept))).await.unwrap();
        assert!(kept.artifacts.lock().contains_key(&key));
        assert_eq!(metric(&first, "build_kept"), 1);
        let kinds = kept
            .artifacts
            .lock()
            .values()
            .map(|artifact| artifact_kind(artifact.as_ref()))
            .collect::<Vec<_>>();
        assert_eq!(kinds, [Some("join_table")]);
        // The second takes the table that the first kept, and keeps none.
        let second = collected();
        rows(&second, &context(Some(&kept))).await.unwrap();
        assert_eq!(
            (
                metric(&second, "build_reused"),
                metric(&second, "build_kept")
            ),
            (1, 0)
        );
        // A table that the artifacts decline is not counted.
        let declining = Arc::new(Kept::default());
        declining.declines.store(true, Ordering::Relaxed);
        let third = collected();
        rows(&third, &context(Some(&declining))).await.unwrap();
        assert_eq!(metric(&third, "build_kept"), 0);
        // A partitioned join counts the tables of all its partitions once
        // they are kept as one.
        let partitioned = || partitioned(left(), right(), JoinType::Inner, 3);
        let tables = Arc::new(Kept::default());
        let fourth = partitioned();
        let key = fourth.build_artifact_key(&session(Some(&tables))).unwrap();
        rows(&fourth, &context(Some(&tables))).await.unwrap();
        assert!(tables.artifacts.lock().contains_key(&key));
        assert_eq!(metric(&fourth, "build_kept"), 3);
        let kinds = tables
            .artifacts
            .lock()
            .values()
            .map(|artifact| artifact_kind(artifact.as_ref()))
            .collect::<Vec<_>>();
        assert_eq!(kinds, [Some("join_tables")]);
        let fifth = partitioned();
        rows(&fifth, &context(Some(&tables))).await.unwrap();
        assert_eq!(
            (metric(&fifth, "build_reused"), metric(&fifth, "build_kept")),
            (3, 0)
        );
        assert_eq!(artifact_kind(&5u64), None);
    }

    #[tokio::test]
    async fn a_session_records_the_nodes_that_it_tells_that_they_do_not_run() {
        let kept = Arc::new(Kept::default());
        let nodes = Arc::new(NotRunNodes::default());
        let config = session(Some(&kept)).with_extension(Arc::clone(&nodes));
        let recording = Arc::new(TaskContext::default().with_session_config(config));
        let filtered = |input: Plan| -> Plan {
            Arc::new(FilterExec::try_new(lit(true), input).unwrap())
        };
        let build = filtered(left());
        let join = || join(Arc::clone(&build), right(), JoinType::Inner);
        rows(&join(), &recording).await.unwrap();
        assert!(!nodes.contains(&build));
        // The join takes the table: its build side, and what is under it, do
        // not run, and nothing else is recorded.
        let taking = join();
        rows(&taking, &recording).await.unwrap();
        assert_eq!(metric(&taking, "build_reused"), 1);
        let under = Arc::clone(build.children()[0]);
        assert!(nodes.contains(&build) && nodes.contains(&under));
        assert!(!nodes.contains(&right()) && !nodes.contains(&filtered(left())));
        assert_eq!(nodes.0.lock().len(), 2);
    }

    #[tokio::test]
    async fn a_node_that_cannot_be_told_that_it_does_not_run_fails_no_join() {
        let joins: [fn(Plan) -> HashJoinExec; 2] = [
            |left| join(left, right(), JoinType::Inner),
            |left| partitioned(left, right(), JoinType::Inner, 3),
        ];
        for join in joins {
            let kept = Arc::new(Kept::default());
            let counts = Arc::new(Counts::default());
            // An observer that fails when it is told, over one that does
            // not.
            let observed = || {
                join(Arc::new(Observer {
                    input: Observer::over(left(), &counts),
                    counts: Arc::clone(&counts),
                    names_partitions: false,
                    fails: None,
                    waits: None,
                    refuses: true,
                }))
            };
            let plain = || join(left());
            assert!(!reused(&kept, observed(), plain()).await);
            assert_eq!(counts.get(), (2, 0, 0));
            // The join takes its table all the same, and the node under the
            // one that failed is told.
            assert!(reused(&kept, observed(), plain()).await);
            assert_eq!(counts.get(), (2, 10, 1));
        }
    }

    #[tokio::test]
    async fn a_session_that_reuses_nothing_runs_its_build_sides() {
        let off = Arc::new(Kept::default());
        off.off.store(true, Ordering::Relaxed);
        for kept in [None, Some(&off)] {
            let joins = [
                join(left(), right(), JoinType::Inner),
                partitioned(left(), right(), JoinType::Inner, 3),
            ];
            for join in joins {
                assert_eq!(rows(&join, &context(kept)).await.unwrap().len(), 4);
                assert_eq!(metric(&join, "build_input_rows"), 5);
                // The metrics of reuse are those of sessions that reuse.
                let metrics = join.metrics().unwrap();
                assert!(metrics.sum_by_name("build_reused").is_none());
                assert!(metrics.sum_by_name("build_time_saved").is_none());
            }
        }
        assert_eq!(off.len(), 0);
    }

    #[tokio::test]
    async fn a_spilled_build_is_never_published_as_a_complete_table() -> Result<()> {
        let keys = (0..20_000).collect::<Vec<i32>>();
        let make_join = || {
            join(
                table("l", &keys),
                table("r", &[0, 53, 10_000, 19_999]),
                JoinType::Inner,
            )
            .builder()
            .with_spill_level(Some(0))
            .build()
        };
        let kept = Arc::new(Kept::default());
        let expected = rows(&make_join()?, &context(None)).await?;
        let spilled = make_join()?;
        let constrained = limited(Some(&kept), 256 << 10);
        assert_eq!(rows(&spilled, &constrained).await?, expected);
        assert!(spilled.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
        assert_eq!(kept.len(), 0);

        let warm = context(Some(&kept));
        assert_eq!(rows(&make_join()?, &warm).await?, expected);
        let hit = make_join()?;
        assert_eq!(rows(&hit, &warm).await?, expected);
        assert_eq!(metric(&hit, "build_reused"), 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_partitioned_join_keeps_the_tables_of_its_partitions_as_one() {
        for keys in Keys::ALL {
            let kept = Arc::new(Kept::default());
            let join = |probe: &[i32], join_type: JoinType, partitions: usize| {
                let left = keys.table("l", &[1, 2, 2, 3, 5]);
                let right = keys.table("r", probe);
                partitioned_on(left, right, join_type, keys.columns(), 0, partitions)
            };
            let inner = || join(&[2, 3, 3, 4], JoinType::Inner, 3);
            assert!(!reused(&kept, inner(), inner()).await, "{keys:?}");
            assert_eq!(kept.len(), 1);
            assert!(reused(&kept, inner(), inner()).await, "{keys:?}");
            for join_type in TYPES_WITH_BUILD_ROWS_LEFT {
                for probe in [&[2, 3, 3, 4][..], &[5, 6], &[]] {
                    let join = || join(probe, join_type, 3);
                    assert!(
                        reused(&kept, join(), join()).await,
                        "{keys:?} {join_type} {probe:?}"
                    );
                }
            }
            assert_eq!(kept.len(), 1);
            // The rows of a partition are those of a join of as many
            // partitions.
            let four = || join(&[2, 3, 3, 4], JoinType::Inner, 4);
            assert!(!reused(&kept, four(), four()).await, "{keys:?}");
            assert_eq!(kept.len(), 2);
            assert!(reused(&kept, four(), four()).await, "{keys:?}");
            assert!(reused(&kept, inner(), inner()).await, "{keys:?}");
            let plain = inner();
            rows(&plain, &context(None)).await.unwrap();
            let in_arrays = metric(&plain, "array_map_created_count");
            assert_eq!(in_arrays > 0, keys == Keys::Number, "{keys:?}");
        }
    }

    #[tokio::test]
    async fn the_tables_of_a_partitioned_join_are_those_of_its_rows_and_partitions() {
        let kept = Arc::new(Kept::default());
        let inner = || partitioned(left(), right(), JoinType::Inner, 3);
        assert!(!reused(&kept, inner(), inner()).await);
        // A join that collects its build side builds one table of them.
        let collected = || join(left(), right(), JoinType::Inner);
        assert!(!reused(&kept, collected(), collected()).await);
        assert_eq!(kept.len(), 2);
        // Other rows, hashed alike.
        let other = || {
            let left = table("l", &[1, 2, 2, 3, 6]);
            partitioned(left, right(), JoinType::Inner, 3)
        };
        assert!(!reused(&kept, other(), other()).await);
        assert_eq!(kept.len(), 3);
        // The same rows in as many partitions, hashed on another column.
        let on_both = |hashed_on: usize| {
            move || {
                let columns = &[0, 1];
                partitioned_on(left(), right(), JoinType::Inner, columns, hashed_on, 3)
            }
        };
        assert!(!reused(&kept, on_both(0)(), on_both(0)()).await);
        assert!(!reused(&kept, on_both(1)(), on_both(1)()).await);
        assert_eq!(kept.len(), 5);
        assert!(reused(&kept, on_both(0)(), on_both(0)()).await);
        assert!(reused(&kept, on_both(1)(), on_both(1)()).await);
        assert!(reused(&kept, inner(), inner()).await);
    }

    #[tokio::test]
    async fn the_tables_of_a_partitioned_join_are_kept_once_all_are_built() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let a = (0..30).collect::<Vec<_>>();
        let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
        let join = by_partition(left, right, JoinType::Inner, &[0]);
        let run = |partition: usize| {
            let stream = join.execute(partition, Arc::clone(&session)).unwrap();
            async move { collect(stream).await.unwrap() }
        };
        run(0).await;
        run(1).await;
        // The tables of the two partitions are held, with their memory.
        assert_eq!(kept.len(), 0);
        assert!(session.memory_pool().reserved() > 0);
        run(2).await;
        assert_eq!(kept.len(), 1);
        assert_eq!(session.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn collected_joins_that_run_the_partitions_keep_and_take_their_tables() {
        let kept = Arc::new(Kept::default());
        let a = (0..30).collect::<Vec<_>>();
        let of = |partition: usize| {
            let a = a.iter().filter(|a| **a as usize % 3 == partition);
            a.copied().collect::<Vec<_>>()
        };
        let join = || {
            let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
            by_partition(left, right, JoinType::Inner, &[0])
        };
        let expected = rows(&join(), &context(None)).await.unwrap();
        let session = context(Some(&kept));
        // Each partition of the partitioned join runs as a collected join of
        // its rows, which records into the partitioned join's metrics. A
        // later query takes the tables that the first kept, and reads no row
        // of its build side.
        for (query, built, reused) in [(0, a.len(), 0), (1, 0, 3)] {
            let join = join();
            let mut batches = vec![];
            for partition in 0..3 {
                let (left, right) =
                    (table("l", &of(partition)), table("r", &of(partition)));
                let build = join.partition_build(&session, partition).unwrap();
                assert!(build.is_some());
                let collected = joining(left, right, JoinType::Inner, &[0])
                    .with_build_partitions(3)
                    .with_metrics(join.metrics_set().clone())
                    .with_partition_build(build)
                    .build()
                    .unwrap();
                let stream = collected.execute(0, Arc::clone(&session)).unwrap();
                batches.extend(collect(stream).await.unwrap());
            }
            assert_eq!(sorted(&batches).unwrap(), expected, "query {query}");
            assert_eq!(metric(&join, "build_input_rows"), built);
            assert_eq!(metric(&join, "build_reused"), reused);
            assert_eq!(kept.len(), 1);
            drop(join);
            assert_eq!(session.memory_pool().reserved(), 0);
        }
        // So does the partitioned join.
        assert!(reused(&kept, join(), join()).await);
    }

    #[tokio::test]
    async fn a_partition_whose_table_is_not_built_lets_the_others_go() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let a = (0..30).collect::<Vec<_>>();
        let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
        let join = by_partition(left, right, JoinType::Inner, &[0]);
        let run = |partition: usize| {
            let stream = join.execute(partition, Arc::clone(&session)).unwrap();
            async move { collect(stream).await.unwrap() }
        };
        run(0).await;
        run(1).await;
        // As a partition that does not fit: it had memory to give back.
        let last = join.partition_build(&session, 2).unwrap().unwrap();
        assert!(!last.is_kept());
        assert!(last.abandon());
        assert_eq!(session.memory_pool().reserved(), 0);
        assert!(!last.abandon());
        run(2).await;
        assert_eq!(kept.len(), 0);
        assert_eq!(session.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn tables_that_the_artifacts_have_no_room_for_are_let_go() {
        let kept = Arc::new(Kept::default());
        kept.room.store(1, Ordering::Relaxed);
        let session = context(Some(&kept));
        let a = (0..30).collect::<Vec<_>>();
        let join = || {
            let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
            by_partition(left, right, JoinType::Inner, &[0])
        };
        let first = join();
        let run = |partition: usize| {
            let stream = first.execute(partition, Arc::clone(&session)).unwrap();
            async move { collect(stream).await.unwrap() }
        };
        // The table of the first partition is more than they would keep:
        // it is not held for those of the others.
        run(0).await;
        assert_eq!(session.memory_pool().reserved(), 0);
        run(1).await;
        run(2).await;
        assert_eq!(kept.len(), 0);
        // Once there is room, the tables are kept.
        kept.room.store(0, Ordering::Relaxed);
        assert!(!reused(&kept, join(), join()).await);
        assert!(reused(&kept, join(), join()).await);
    }

    #[tokio::test]
    async fn tables_that_are_too_large_together_are_not_kept() {
        let kept = Arc::new(Kept::default());
        // They are let go as soon as they are, and so is the one table of a
        // join that collects its build side.
        kept.max_bytes.store(1, Ordering::Relaxed);
        let inner = || partitioned(left(), right(), JoinType::Inner, 3);
        assert!(!reused(&kept, inner(), inner()).await);
        let collected = || join(left(), right(), JoinType::Inner);
        assert!(!reused(&kept, collected(), collected()).await);
        assert_eq!(kept.len(), 0);
        kept.max_bytes.store(0, Ordering::Relaxed);
        assert!(!reused(&kept, inner(), inner()).await);
        assert!(reused(&kept, inner(), inner()).await);
    }

    #[tokio::test]
    async fn a_partitioned_join_that_stops_early_keeps_no_table() {
        let a = (0..30).collect::<Vec<_>>();
        let join = || {
            let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
            by_partition(left, right, JoinType::Inner, &[0])
        };
        // It has built the tables of the partitions it ran, and not those of
        // the others.
        let kept = Arc::new(Kept::default());
        let limited = ExecutionPlan::with_fetch(&join(), Some(1)).unwrap();
        let stream = limited.execute(0, context(Some(&kept))).unwrap();
        assert_eq!(sorted(&collect(stream).await.unwrap()).unwrap().len(), 1);
        assert_eq!(kept.len(), 0);

        // A query that stops, as under a limit, once it has all the rows of
        // one partition: the others end without their tables, and the one
        // that was held is let go with its memory, while the join is there.
        let session = context(Some(&kept));
        let join = join();
        let streams =
            (0..3).map(|partition| join.execute(partition, Arc::clone(&session)));
        let mut streams = streams.collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(collect(streams.remove(0)).await.unwrap().len(), 1);
        assert!(session.memory_pool().reserved() > 0);
        drop(streams);
        assert_eq!(session.memory_pool().reserved(), 0);
        assert_eq!(kept.len(), 0);
        assert_eq!(partitions(&join), 3);
    }

    #[tokio::test]
    async fn a_partition_that_fails_lets_the_tables_of_the_others_go() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let a = (0..30).collect::<Vec<_>>();
        let failing: Plan = Arc::new(Observer {
            input: laid_out("l", &a, 3),
            counts: Arc::default(),
            names_partitions: false,
            fails: Some(2),
            waits: None,
            refuses: false,
        });
        let join = by_partition(failing, laid_out("r", &a, 3), JoinType::Inner, &[0]);
        let run = |partition: usize| {
            let stream = join.execute(partition, Arc::clone(&session)).unwrap();
            collect(stream)
        };
        run(0).await.unwrap();
        run(1).await.unwrap();
        assert!(session.memory_pool().reserved() > 0);
        assert!(run(2).await.is_err());
        // Nothing waits for the join itself to be dropped.
        assert_eq!(session.memory_pool().reserved(), 0);
        assert_eq!(kept.len(), 0);
        assert_eq!(partitions(&join), 3);
    }

    #[tokio::test]
    async fn a_join_short_of_memory_lets_go_of_the_tables_that_it_holds() {
        let a = (0..3000).collect::<Vec<_>>();
        let passes = |kept: Option<&Arc<Kept>>, limit: usize| {
            let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
            let join = by_partition(left, right, JoinType::Inner, &[0]);
            let session = limited(kept, limit);
            async move { rows(&join, &session).await.is_ok() }
        };
        // The least memory that the join runs in when it keeps nothing, and
        // so holds the table of one partition at a time.
        let mut least = 1024;
        while !passes(None, least).await {
            least *= 2;
        }
        let mut short = least / 2;
        while least - short > 1 {
            let limit = short + (least - short) / 2;
            match passes(None, limit).await {
                true => least = limit,
                false => short = limit,
            }
        }
        // With artifacts it runs in as much, and keeps nothing.
        let kept = Arc::new(Kept::default());
        assert!(passes(Some(&kept), least).await);
        assert_eq!(kept.len(), 0);
        // With memory for the tables of all its partitions, it keeps them.
        assert!(passes(Some(&kept), 8 * least).await);
        assert_eq!(kept.len(), 1);
    }

    #[tokio::test]
    async fn a_partition_that_runs_twice_is_held_once() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let a = (0..30).collect::<Vec<_>>();
        let (left, right) = (laid_out("l", &a, 3), laid_out("r", &a, 3));
        let join = by_partition(left, right, JoinType::Inner, &[0]);
        let run = |partition: usize| {
            let stream = join.execute(partition, Arc::clone(&session)).unwrap();
            async move { collect(stream).await.unwrap() }
        };
        run(0).await;
        let held = session.memory_pool().reserved();
        assert!(held > 0);
        run(0).await;
        assert_eq!(session.memory_pool().reserved(), held);
        run(1).await;
        run(2).await;
        assert_eq!(kept.len(), 1);
        assert_eq!(session.memory_pool().reserved(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn partitions_built_at_once_are_kept_as_one() {
        let kept = Arc::new(Kept::default());
        let a = (0..64).collect::<Vec<_>>();
        // Sides whose rows come from another task: the partitions yield as
        // they build, and end in no order.
        let yielding = |prefix: &str| -> Plan {
            let rows = batch(prefix, &a);
            let schema = rows.schema();
            Arc::new(MockExec::new(vec![Ok(rows)], schema))
        };
        let join = || partitioned(yielding("l"), yielding("r"), JoinType::Inner, 8);
        let plain = partitioned(table("l", &a), table("r", &a), JoinType::Inner, 8);
        let expected = rows(&plain, &context(None)).await.unwrap();
        let session = context(Some(&kept));
        let first = join();
        let tasks = (0..8).map(|partition| {
            let stream = first.execute(partition, Arc::clone(&session)).unwrap();
            SpawnedTask::spawn(collect(stream))
        });
        let mut batches = vec![];
        for task in tasks.collect::<Vec<_>>() {
            batches.extend(task.join().await.unwrap().unwrap());
        }
        assert_eq!(sorted(&batches).unwrap(), expected);
        assert_eq!(kept.len(), 1);
        // Each table is that of its partition: the join that takes them
        // returns the same rows.
        let second = join();
        assert_eq!(rows(&second, &session).await.unwrap(), expected);
        assert_eq!(metric(&second, "build_reused"), 8);
    }

    #[tokio::test]
    async fn the_tables_of_a_partitioned_join_cost_the_time_they_took_together() {
        let kept = Arc::new(Kept::default());
        let inner = || partitioned(left(), right(), JoinType::Inner, 3);
        let started = Instant::now();
        assert!(!reused(&kept, inner(), inner()).await);
        let cost = *kept.cost.lock();
        assert!(cost > Duration::ZERO && cost <= started.elapsed());
        // A join that takes them saves that time once, and not once for
        // each partition.
        let taking = inner();
        rows(&taking, &context(Some(&kept))).await.unwrap();
        let metrics = taking.metrics().unwrap();
        let saved = metrics.iter().map(|metric| metric.value());
        let saved = saved.filter(|value| value.name() == "build_time_saved");
        let saved = saved.map(|value| value.as_usize()).collect::<Vec<_>>();
        assert_eq!(saved, [cost.as_nanos() as usize]);
    }

    #[tokio::test]
    async fn tables_built_side_by_side_cost_no_more_than_the_time_they_took() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let a = (0..30).collect::<Vec<_>>();
        // A build side whose partitions return their rows when they are let
        // to: the three are built over the same time.
        let waits = Arc::new(Semaphore::new(0));
        let left: Plan = Arc::new(Observer {
            input: laid_out("l", &a, 3),
            counts: Arc::default(),
            names_partitions: false,
            fails: None,
            waits: Some(Arc::clone(&waits)),
            refuses: false,
        });
        let join = by_partition(left, laid_out("r", &a, 3), JoinType::Inner, &[0]);
        let started = Instant::now();
        let mut building = (0..3)
            .map(|partition| {
                let stream = join.execute(partition, Arc::clone(&session)).unwrap();
                Box::pin(collect(stream))
            })
            .collect::<Vec<_>>();
        for partition in &mut building {
            assert!(futures::poll!(partition).is_pending());
        }
        // They wait while another query runs, each for as long.
        let b = (0..3000).collect::<Vec<_>>();
        let other = partitioned(table("l", &b), table("r", &b), JoinType::Inner, 3);
        rows(&other, &context(None)).await.unwrap();
        waits.add_permits(3);
        for partition in building {
            partition.await.unwrap();
        }
        assert_eq!(kept.len(), 1);
        // The time of the three together, and not three times that.
        assert!(*kept.cost.lock() <= started.elapsed());
    }

    #[tokio::test]
    async fn tables_that_are_taken_are_in_use_for_as_long_as_they_are_probed() {
        let kept = Arc::new(Kept::default());
        let joins: [fn() -> HashJoinExec; 2] = [
            || join(left(), right(), JoinType::Inner),
            || partitioned(left(), right(), JoinType::Inner, 3),
        ];
        for join in joins {
            assert!(!reused(&kept, join(), join()).await);
            assert!(!kept.in_use());
            // The stream of a partition outlives the join.
            let taking = join();
            let stream = taking.execute(0, context(Some(&kept))).unwrap();
            drop(taking);
            assert!(kept.in_use());
            drop(stream);
            assert!(!kept.in_use());
        }
    }

    #[tokio::test]
    async fn the_join_that_built_the_tables_holds_what_is_kept_of_them() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let built = partitioned(left(), right(), JoinType::Inner, 3);
        rows(&built, &session).await.unwrap();
        assert_eq!(kept.len(), 1);
        // Its streams have ended, and its dynamic filter may still hold
        // parts of the tables: they are in use for as long as the join is
        // there.
        assert!(kept.in_use());
        drop(built);
        assert!(!kept.in_use());
        // Tables that the artifacts decline are held by no one.
        kept.declines.store(true, Ordering::Relaxed);
        let other = table("l", &[1, 2, 2, 3, 6]);
        let declined = partitioned(other, right(), JoinType::Inner, 3);
        rows(&declined, &session).await.unwrap();
        assert_eq!(kept.len(), 1);
        let offered = kept.declined.lock().take().unwrap();
        assert!(offered.upgrade().is_none());
        assert_eq!(partitions(&declined), 3);
    }

    #[tokio::test]
    async fn a_session_that_verifies_builds_the_tables_of_its_partitions_again() {
        let kept = Arc::new(Kept::default());
        let inner = || partitioned(left(), right(), JoinType::Inner, 3);
        assert!(!reused(&kept, inner(), inner()).await);
        kept.verify.store(true, Ordering::Relaxed);
        let again = inner();
        let expected = rows(&inner(), &context(None)).await.unwrap();
        let session = context(Some(&kept));
        assert_eq!(rows(&again, &session).await.unwrap(), expected);
        assert_eq!(metric(&again, "build_reused"), 0);
        assert_eq!(metric(&again, "build_input_rows"), 5);
        assert_eq!(session.memory_pool().reserved(), 0);
        // Tables of other rows under the fingerprint of these are found out.
        kept.tables_alike.store(true, Ordering::Relaxed);
        kept.verify.store(false, Ordering::Relaxed);
        assert!(!reused(&kept, inner(), inner()).await);
        kept.verify.store(true, Ordering::Relaxed);
        let other = table("l", &[1, 2, 2, 3, 6]);
        let other = partitioned(other, right(), JoinType::Inner, 3);
        let error = rows(&other, &context(Some(&kept))).await.unwrap_err();
        assert!(
            error.to_string().contains("differs from the one"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn the_build_side_of_a_partitioned_join_is_told_once_of_the_rows_taken() {
        let kept = Arc::new(Kept::default());
        let counts = Arc::new(Counts::default());
        let plain = || partitioned(left(), right(), JoinType::Inner, 3);
        // Under the node that hashes its rows into the partitions.
        let observed = || {
            let left = Observer::over(left(), &counts);
            partitioned(left, right(), JoinType::Inner, 3)
        };
        assert!(!reused(&kept, observed(), plain()).await);
        assert_eq!(counts.get(), (1, 0, 0));
        // The three partitions take their tables: the observer is told once,
        // of the five rows of them all, and that it does not run.
        assert!(reused(&kept, observed(), plain()).await);
        assert_eq!(counts.get(), (1, 5, 1));
        assert!(reused(&kept, plain(), plain()).await);
    }

    #[tokio::test]
    async fn a_join_whose_partitions_follow_from_nothing_keeps_no_table() {
        let kept = Arc::new(Kept::default());
        // Two partitions that no key tells apart.
        let split = |prefix: &str| -> Plan {
            let of_partitions =
                [vec![batch(prefix, &[1, 2])], vec![batch(prefix, &[2, 3])]];
            let schema = of_partitions[0][0].schema();
            TestMemoryExec::try_new_exec(&of_partitions, schema, None).unwrap()
        };
        let join = || by_partition(split("l"), split("r"), JoinType::Inner, &[0]);
        let expected = rows(&join(), &context(None)).await.unwrap();
        for _ in 0..2 {
            let join = join();
            let session = context(Some(&kept));
            assert_eq!(rows(&join, &session).await.unwrap(), expected);
            assert!(join.partition_build(&session, 0).unwrap().is_none());
        }
        assert_eq!(kept.len(), 0);
    }

    #[tokio::test]
    async fn partitions_that_the_fingerprint_tells_are_kept() {
        let kept = Arc::new(Kept::default());
        let join = |a: &[i32]| {
            let (left, right) = (laid_out("l", a, 3), laid_out("r", &[2, 3, 3, 4], 3));
            by_partition(left, right, JoinType::Inner, &[0])
        };
        let inner = || join(&[1, 2, 2, 3, 5]);
        assert!(!reused(&kept, inner(), inner()).await);
        assert!(reused(&kept, inner(), inner()).await);
        // Other rows are other partitions.
        let other = || join(&[1, 2, 2, 3, 6]);
        assert!(!reused(&kept, other(), other()).await);
        assert_eq!(kept.len(), 2);
        assert!(reused(&kept, other(), other()).await);
        assert!(reused(&kept, inner(), inner()).await);
    }

    #[tokio::test]
    async fn a_join_with_another_build_side_keeps_nothing_of_the_one_it_had() {
        let kept = Arc::new(Kept::default());
        let session = context(Some(&kept));
        let (a, b) = ([1, 2, 2, 3, 5], [1, 2, 2, 3, 8]);
        let join = |a: &[i32]| {
            let (left, right) = (laid_out("l", a, 3), laid_out("r", &[2, 3, 5, 8], 3));
            by_partition(left, right, JoinType::Inner, &[0])
        };
        // One partition of a join is built, and the join is then given
        // another build side.
        let first: Plan = Arc::new(join(&a));
        collect(first.execute(0, Arc::clone(&session)).unwrap())
            .await
            .unwrap();
        let children = vec![laid_out("l", &b, 3), laid_out("r", &[2, 3, 5, 8], 3)];
        let recompute = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let second = Arc::clone(&first).replace_children(children, recompute);
        let second = second.unwrap();
        let expected = rows(&join(&b), &context(None)).await.unwrap();
        assert_eq!(rows(second.as_ref(), &session).await.unwrap(), expected);
        // What it keeps are the tables of its rows, which the join of the
        // first build side does not take.
        assert_eq!(kept.len(), 1);
        assert!(reused(&kept, join(&b), join(&b)).await);
        assert!(!reused(&kept, join(&a), join(&a)).await);
    }
}
