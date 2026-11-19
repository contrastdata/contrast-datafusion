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

//! A hash join that spills what does not fit (a hybrid hash join).
//!
//! The join runs as usual while its build side fits. When a reservation for it is refused, the
//! build rows are split into [`GROUPS`] groups by bits of their join hash, and the largest groups
//! are written to disk until the rest fits: the hash table holds the groups kept in memory. Probe
//! rows that hash to a spilled group are written to that group's probe file instead of probed.
//! Once the probe side is done, each spilled group is joined in turn by a join of its own over its
//! files, which spills again on the next bits of the hash if a group still does not fit. A join
//! a tenth short of memory spills about a tenth of each side.
//!
//! The join gives the same rows as without spilling: every join depends only on rows with equal
//! keys, and equal keys share a group. Its output is not in the probe side's order, so only plans
//! that do not rely on that order spill. Null-aware joins, whose result depends on every build
//! row, do not spill.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::array::{RecordBatch, UInt32Array};
use arrow::compute::take_record_batch;
use arrow::datatypes::SchemaRef;
use datafusion_common::hash_utils::{RandomState, create_hashes};
use datafusion_common::{JoinType, NullEquality, Result, internal_datafusion_err};
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_execution::{SendableRecordBatchStream, SpillFile, TaskContext};
use datafusion_physical_expr::PhysicalExprRef;
use futures::StreamExt;

use crate::ExecutionPlan;
use crate::common::spawn_buffered;
use crate::joins::PartitionMode;
use crate::joins::hash_join::exec::HashJoinExecBuilder;
use crate::joins::utils::JoinFilter;
use crate::spill::get_record_batch_memory_size;
use crate::spill::in_progress_spill_file::InProgressSpillFile;
use crate::spill::spill_manager::SpillManager;
use crate::stream::RecordBatchStreamAdapter;
use crate::streaming::{PartitionStream, StreamingTableExec};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;

/// The groups a spilling join's sides are split into.
pub(super) const GROUPS: usize = 16;
const GROUP_BITS: usize = 4;
/// Joins of spilled groups split again at most this deep: a group that still does not fit then
/// holds one key's rows, which no split separates.
pub(super) const MAX_LEVEL: usize = 3;

/// The group of a row of join hash `hash` at `level`: middle bits of the hash, which neither the
/// hash table's bucket index (the low bits) nor its control tag (the top 7) use, and other bits
/// at each level.
pub(super) fn group_of(hash: u64, level: usize) -> usize {
    ((hash >> (32 + GROUP_BITS * level)) as usize) & (GROUPS - 1)
}

/// How a spilling join writes its sides, and at which level of splitting it runs.
#[derive(Clone)]
pub(super) struct JoinSpill {
    pub(super) level: usize,
    pub(super) build: SpillManager,
    pub(super) probe: SpillManager,
}

/// The rows of `batch` by group, as batches of their own, given the hashes of its join keys.
fn split_by_group(
    batch: &RecordBatch,
    hashes: &[u64],
    level: usize,
) -> Result<Vec<Option<RecordBatch>>> {
    let mut indices: Vec<Vec<u32>> = vec![vec![]; GROUPS];
    for (row, hash) in hashes.iter().enumerate() {
        indices[group_of(*hash, level)].push(row as u32);
    }
    indices
        .into_iter()
        .map(|rows| {
            if rows.is_empty() {
                Ok(None)
            } else if rows.len() == batch.num_rows() {
                Ok(Some(batch.clone()))
            } else {
                Ok(Some(take_record_batch(batch, &UInt32Array::from(rows))?))
            }
        })
        .collect()
}

/// The hashes of the join keys `keys` of `batch`, as the join's hash table computes them.
fn join_hashes(
    keys: &[PhysicalExprRef],
    batch: &RecordBatch,
    random_state: &RandomState,
    hashes: &mut Vec<u64>,
) -> Result<()> {
    let values = evaluate_expressions_to_arrays(keys, batch)?;
    hashes.clear();
    hashes.resize(batch.num_rows(), 0);
    create_hashes(&values, random_state, hashes)?;
    Ok(())
}

/// A build side that is spilling: its rows by group, the kept groups in memory and the others
/// in files.
pub(super) struct SpillingBuild {
    spill: JoinSpill,
    keys: Vec<PhysicalExprRef>,
    random_state: RandomState,
    kept: Vec<Vec<RecordBatch>>,
    kept_bytes: Vec<usize>,
    kept_rows: Vec<usize>,
    files: Vec<Option<InProgressSpillFile>>,
    /// The bytes and rows in memory of what each group wrote to disk.
    spilled_bytes: Vec<usize>,
    spilled_rows: Vec<usize>,
    hashes: Vec<u64>,
}

impl SpillingBuild {
    /// A spilling build side of `batches`, which `reservation` holds: split by group, with the
    /// reservation resized to what the groups hold. Splitting copies the rows it keeps while the
    /// batches are still held, and what freeing them gives back need not come back to this
    /// thread at once, so `reservation` is first asked for the bytes of the copy; if it cannot
    /// grow, every group goes to disk and nothing is copied.
    pub(super) fn split(
        spill: JoinSpill,
        keys: Vec<PhysicalExprRef>,
        random_state: RandomState,
        batches: Vec<RecordBatch>,
        reservation: &mut MemoryReservation,
    ) -> Result<Self> {
        let mut build = Self {
            spill,
            keys,
            random_state,
            kept: vec![vec![]; GROUPS],
            kept_bytes: vec![0; GROUPS],
            kept_rows: vec![0; GROUPS],
            files: (0..GROUPS).map(|_| None).collect(),
            spilled_bytes: vec![0; GROUPS],
            spilled_rows: vec![0; GROUPS],
            hashes: vec![],
        };
        let bytes = batches.iter().map(get_record_batch_memory_size).sum();
        if reservation.try_grow(bytes).is_err() {
            for file in &mut build.files {
                *file = Some(
                    build
                        .spill
                        .build
                        .create_in_progress_file("HashJoin build")?,
                );
            }
        }
        // A batch at a time, each dropped once split.
        for batch in batches {
            build.keep(&batch)?;
        }
        reservation.resize(build.kept_bytes.iter().sum());
        Ok(build)
    }

    /// The rows of `batch` in their groups, in memory or written out; does not reserve.
    fn keep(&mut self, batch: &RecordBatch) -> Result<Vec<usize>> {
        join_hashes(&self.keys, batch, &self.random_state, &mut self.hashes)?;
        let parts = split_by_group(batch, &self.hashes, self.spill.level)?;
        let mut grown = vec![];
        for (group, part) in parts.into_iter().enumerate() {
            let Some(part) = part else {
                continue;
            };
            if let Some(file) = &mut self.files[group] {
                self.spilled_bytes[group] += get_record_batch_memory_size(&part);
                self.spilled_rows[group] += part.num_rows();
                file.append_batch(&part)?;
            } else {
                self.kept_bytes[group] += get_record_batch_memory_size(&part);
                self.kept_rows[group] += part.num_rows();
                self.kept[group].push(part);
                grown.push(group);
            }
        }
        Ok(grown)
    }

    /// Adds `batch`, spilling the largest groups kept in memory while `reservation` cannot hold
    /// its rows.
    pub(super) fn add(
        &mut self,
        batch: &RecordBatch,
        reservation: &mut MemoryReservation,
    ) -> Result<()> {
        let before: usize = self.kept_bytes.iter().sum();
        self.keep(batch)?;
        let after: usize = self.kept_bytes.iter().sum();
        let grown = after.saturating_sub(before);
        while reservation.try_grow(grown).is_err() {
            if !self.spill_largest(reservation)? {
                // Everything is on disk: what this batch kept went with it.
                return Ok(());
            }
        }
        Ok(())
    }

    /// Grows `reservation` by what `needed` says the kept rows and their table take, spilling the
    /// largest groups while it cannot; returns the bytes it grew by, which the join then builds
    /// its table in, so that nothing takes them meanwhile.
    pub(super) fn make_room(
        &mut self,
        reservation: &mut MemoryReservation,
        needed: impl Fn(usize, usize) -> usize,
    ) -> Result<usize> {
        loop {
            let bytes = needed(self.kept_bytes.iter().sum(), self.kept_rows.iter().sum());
            if reservation.try_grow(bytes).is_ok() {
                return Ok(bytes);
            }
            if !self.spill_largest(reservation)? {
                // Everything is on disk, and nothing is left to spill: the empty table's few
                // bytes are reserved regardless.
                let bytes = needed(0, 0);
                reservation.grow(bytes);
                return Ok(bytes);
            }
        }
    }

    /// Writes the largest group in memory to its file; returns whether there was one.
    fn spill_largest(&mut self, reservation: &mut MemoryReservation) -> Result<bool> {
        let Some(group) = (0..GROUPS)
            .filter(|group| self.files[*group].is_none())
            .max_by_key(|group| self.kept_bytes[*group])
        else {
            return Ok(false);
        };
        let mut file = self.spill.build.create_in_progress_file("HashJoin build")?;
        for batch in std::mem::take(&mut self.kept[group]) {
            file.append_batch(&batch)?;
        }
        let bytes = std::mem::take(&mut self.kept_bytes[group]);
        reservation.shrink(bytes.min(reservation.size()));
        self.spilled_bytes[group] += bytes;
        self.spilled_rows[group] += std::mem::take(&mut self.kept_rows[group]);
        self.files[group] = Some(file);
        Ok(true)
    }

    /// The batches kept in memory, and the groups on disk.
    pub(super) fn finish(self) -> Result<(Vec<RecordBatch>, SpilledBuild)> {
        let Self {
            spill,
            kept,
            files,
            spilled_bytes,
            spilled_rows,
            ..
        } = self;
        let mut spilled = vec![false; GROUPS];
        let mut build_files = Vec::with_capacity(GROUPS);
        for (group, file) in files.into_iter().enumerate() {
            match file {
                Some(mut file) => {
                    spilled[group] = true;
                    build_files.push(file.finish()?);
                }
                None => build_files.push(None),
            }
        }
        let batches = kept.into_iter().flatten().collect();
        Ok((
            batches,
            SpilledBuild {
                spill,
                spilled,
                build_files,
                probe_files: Mutex::new(vec![vec![]; GROUPS]),
                streams: AtomicUsize::new(0),
                parallelism: 1,
                sizes: spilled_bytes.into_iter().zip(spilled_rows).collect(),
            },
        ))
    }
}

/// A group the build side spilled: its build file, unless its build rows were none, and the
/// probe files of every stream that probed the build side.
pub(super) struct SpilledGroup {
    build: Option<Arc<dyn SpillFile>>,
    probes: Vec<Arc<dyn SpillFile>>,
}

/// The groups a join's build side wrote to disk, and the probe files its streams wrote for them.
pub(super) struct SpilledBuild {
    pub(super) spill: JoinSpill,
    /// Whether each group is on disk.
    spilled: Vec<bool>,
    build_files: Vec<Option<Arc<dyn SpillFile>>>,
    /// The probe files of each spilled group, from every stream that probed the build side.
    probe_files: Mutex<Vec<Vec<Arc<dyn SpillFile>>>>,
    /// The probe streams that have not handed their files over yet.
    streams: AtomicUsize,
    /// How many spilled groups are joined at once.
    parallelism: usize,
    /// The bytes and rows in memory of each group.
    sizes: Vec<(usize, usize)>,
}

impl SpilledBuild {
    /// A build side that `streams` probe streams probe, the kept groups of which held `room`
    /// bytes with their table; `needed` says what the table of a group's bytes and rows takes.
    /// The groups of a build side many streams probe are joined by the last of them, as many at
    /// once as the largest of them, with its table, fit in that room, up to one per stream, so
    /// that joining them takes no more memory than the kept groups did. A group's size is that of
    /// its rows in memory, not of its file, which is compressed.
    pub(super) fn with_streams(
        mut self,
        streams: usize,
        room: usize,
        needed: impl Fn(usize, usize) -> usize,
    ) -> Self {
        self.streams.store(streams, Ordering::Relaxed);
        let largest = self
            .sizes
            .iter()
            .map(|(bytes, rows)| bytes.saturating_add(needed(*bytes, *rows)))
            .max()
            .unwrap_or(0);
        self.parallelism = match largest {
            0 => streams,
            largest => (room / largest).clamp(1, streams.max(1)),
        };
        self
    }

    pub(super) fn parallelism(&self) -> usize {
        self.parallelism
    }

    pub(super) fn is_spilled(&self, group: usize) -> bool {
        self.spilled[group]
    }

    /// Takes `files`, a probe stream's files by group; returns whether it was the last stream,
    /// which joins the spilled groups.
    pub(super) fn hand_over(&self, files: Vec<Option<Arc<dyn SpillFile>>>) -> bool {
        {
            let mut probe_files =
                self.probe_files.lock().unwrap_or_else(|e| e.into_inner());
            for (group, file) in files.into_iter().enumerate() {
                if let Some(file) = file {
                    probe_files[group].push(file);
                }
            }
        }
        self.streams.fetch_sub(1, Ordering::AcqRel) == 1
    }

    /// The spilled groups, each with its build file and its probe files.
    pub(super) fn take_groups(&self) -> Vec<SpilledGroup> {
        let mut probe_files = self.probe_files.lock().unwrap_or_else(|e| e.into_inner());
        (0..GROUPS)
            .filter(|group| self.spilled[*group])
            .map(|group| SpilledGroup {
                build: self.build_files[group].clone(),
                probes: std::mem::take(&mut probe_files[group]),
            })
            .collect()
    }
}

/// The probe rows of one stream that hash to spilled groups, written to files by group.
pub(super) struct SpillingProbe {
    keys: Vec<PhysicalExprRef>,
    random_state: RandomState,
    files: Vec<Option<InProgressSpillFile>>,
    hashes: Vec<u64>,
}

impl SpillingProbe {
    pub(super) fn new(keys: Vec<PhysicalExprRef>, random_state: RandomState) -> Self {
        Self {
            keys,
            random_state,
            files: (0..GROUPS).map(|_| None).collect(),
            hashes: vec![],
        }
    }

    /// Writes the rows of `batch` in groups `build` spilled to their files; returns the rest.
    pub(super) fn route(
        &mut self,
        batch: &RecordBatch,
        build: &SpilledBuild,
    ) -> Result<Option<RecordBatch>> {
        join_hashes(&self.keys, batch, &self.random_state, &mut self.hashes)?;
        let level = build.spill.level;
        if self
            .hashes
            .iter()
            .all(|hash| !build.is_spilled(group_of(*hash, level)))
        {
            return Ok(Some(batch.clone()));
        }
        let mut kept = vec![];
        let mut spilled: Vec<Vec<u32>> = vec![vec![]; GROUPS];
        for (row, hash) in self.hashes.iter().enumerate() {
            let group = group_of(*hash, level);
            if build.is_spilled(group) {
                spilled[group].push(row as u32);
            } else {
                kept.push(row as u32);
            }
        }
        for (group, rows) in spilled.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let part = take_record_batch(batch, &UInt32Array::from(rows))?;
            if self.files[group].is_none() {
                self.files[group] = Some(
                    build
                        .spill
                        .probe
                        .create_in_progress_file("HashJoin probe")?,
                );
            }
            if let Some(file) = &mut self.files[group] {
                file.append_batch(&part)?;
            }
        }
        if kept.is_empty() {
            return Ok(None);
        }
        Ok(Some(take_record_batch(batch, &UInt32Array::from(kept))?))
    }

    /// The files this stream wrote, by group.
    pub(super) fn finish(self) -> Result<Vec<Option<Arc<dyn SpillFile>>>> {
        self.files
            .into_iter()
            .map(|file| match file {
                Some(mut file) => file.finish(),
                None => Ok(None),
            })
            .collect()
    }
}

/// What a join of spilled groups needs to join each group: the join as planned, but over files.
pub(super) struct GroupJoin {
    pub(super) build_schema: SchemaRef,
    pub(super) probe_schema: SchemaRef,
    pub(super) on: Vec<(PhysicalExprRef, PhysicalExprRef)>,
    pub(super) filter: Option<JoinFilter>,
    pub(super) join_type: JoinType,
    pub(super) projection: Option<Arc<[usize]>>,
    pub(super) null_equality: NullEquality,
    pub(super) context: Arc<TaskContext>,
}

impl GroupJoin {
    /// The joins of `groups`, `parallelism` at once, each on a task of its own when more than
    /// one, as one stream; each may spill again, at `level + 1`.
    pub(super) fn join_groups(
        self: Arc<Self>,
        groups: Vec<SpilledGroup>,
        spill: &JoinSpill,
        parallelism: usize,
        schema: SchemaRef,
    ) -> SendableRecordBatchStream {
        let (build_manager, probe_manager) = (spill.build.clone(), spill.probe.clone());
        let level = spill.level + 1;
        let joins =
            futures::stream::iter(groups).map(move |SpilledGroup { build, probes }| {
                let joined = self.join_group(
                    build.into_iter().collect(),
                    probes,
                    &build_manager,
                    &probe_manager,
                    level,
                );
                match joined {
                    Ok(stream) if parallelism > 1 => spawn_buffered(stream, 2).boxed(),
                    Ok(stream) => stream.boxed(),
                    Err(e) => futures::stream::once(async move { Err(e) }).boxed(),
                }
            });
        let joined = if parallelism > 1 {
            joins.flatten_unordered(parallelism).boxed()
        } else {
            joins.flatten().boxed()
        };
        Box::pin(RecordBatchStreamAdapter::new(schema, joined))
    }

    fn join_group(
        &self,
        build: Vec<Arc<dyn SpillFile>>,
        probes: Vec<Arc<dyn SpillFile>>,
        build_manager: &SpillManager,
        probe_manager: &SpillManager,
        level: usize,
    ) -> Result<SendableRecordBatchStream> {
        let build = files_exec(Arc::clone(&self.build_schema), build, build_manager)?;
        let probe = files_exec(Arc::clone(&self.probe_schema), probes, probe_manager)?;
        let join =
            HashJoinExecBuilder::new(build, probe, self.on.clone(), self.join_type)
                .with_filter(self.filter.clone())
                .with_projection_ref(self.projection.clone())
                .with_partition_mode(PartitionMode::Partitioned)
                .with_null_equality(self.null_equality)
                .with_spill_level((level < MAX_LEVEL).then_some(level))
                .build()?;
        join.execute(0, Arc::clone(&self.context))
    }
}

/// A plan of one partition that reads `files` in turn.
fn files_exec(
    schema: SchemaRef,
    files: Vec<Arc<dyn SpillFile>>,
    manager: &SpillManager,
) -> Result<Arc<dyn ExecutionPlan>> {
    let partition = FilesPartition {
        schema: Arc::clone(&schema),
        files: Mutex::new(Some(files)),
        manager: manager.clone(),
    };
    Ok(Arc::new(StreamingTableExec::try_new(
        schema,
        vec![Arc::new(partition)],
        None,
        [],
        false,
        None,
    )?))
}

/// Spill files read as one partition, once.
struct FilesPartition {
    schema: SchemaRef,
    files: Mutex<Option<Vec<Arc<dyn SpillFile>>>>,
    manager: SpillManager,
}

impl std::fmt::Debug for FilesPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilesPartition").finish_non_exhaustive()
    }
}

impl PartitionStream for FilesPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let files = self.files.lock().unwrap_or_else(|e| e.into_inner()).take();
        let manager = self.manager.clone();
        let stream = match files {
            Some(files) => futures::stream::iter(files)
                .map(move |file| manager.read_spill_as_stream(file, None))
                .flat_map(|read| match read {
                    Ok(stream) => stream.boxed(),
                    Err(e) => futures::stream::once(async move { Err(e) }).boxed(),
                })
                .boxed(),
            None => futures::stream::once(async {
                Err(internal_datafusion_err!("spilled join files read twice"))
            })
            .boxed(),
        };
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int32Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::test_util::batches_to_sort_string;
    use datafusion_common::{JoinType, NullEquality, Result};
    use datafusion_execution::TaskContext;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_expr::PhysicalExprRef;
    use datafusion_physical_expr::expressions::Column;

    use crate::ExecutionPlan;
    use crate::common::collect;
    use crate::joins::PartitionMode;
    use crate::joins::hash_join::exec::HashJoinExecBuilder;
    use crate::metrics::MetricsSet;
    use crate::test::TestMemoryExec;

    fn schema(prefix: &str) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(format!("{prefix}_key"), DataType::Int32, true),
            Field::new(format!("{prefix}_value"), DataType::Int32, false),
        ]))
    }

    /// `batches` batches of 1000 rows of keys from `keys`, with NULL keys now and then.
    fn table(
        prefix: &str,
        batches: i32,
        keys: i32,
        partitions: usize,
    ) -> Arc<dyn ExecutionPlan> {
        let schema = schema(prefix);
        let mut parts = vec![vec![]; partitions];
        for b in 0..batches {
            let rows = (0..1000).map(|r| b * 1000 + r);
            let key: Int32Array = rows
                .clone()
                .map(|row| (row % 97 != 0).then_some((row * 7919) % keys))
                .collect();
            let value: Int32Array = rows.collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(key), Arc::new(value)],
            )
            .unwrap();
            parts[b as usize % partitions].push(batch);
        }
        TestMemoryExec::try_new_exec(&parts, schema, None).unwrap()
    }

    /// The rows of the join, sorted, and the bytes it spilled.
    async fn join(
        join_type: JoinType,
        mode: PartitionMode,
        spill: bool,
        memory: usize,
    ) -> Result<(String, usize)> {
        let (left, right) = match mode {
            PartitionMode::CollectLeft => {
                (table("l", 20, 4000, 1), table("r", 30, 6000, 3))
            }
            _ => (table("l", 20, 4000, 1), table("r", 30, 6000, 1)),
        };
        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = vec![(
            Arc::new(Column::new("l_key", 0)),
            Arc::new(Column::new("r_key", 0)),
        )];
        let join = HashJoinExecBuilder::new(left, right, on, join_type)
            .with_partition_mode(mode)
            .with_null_equality(NullEquality::NullEqualsNothing)
            .with_spill_level(spill.then_some(0))
            .build()?;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(memory, 1.0)
            .build_arc()?;
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        let mut batches = vec![];
        for partition in 0..join.properties().output_partitioning().partition_count() {
            batches
                .extend(collect(join.execute(partition, Arc::clone(&context))?).await?);
        }
        let spilled = join
            .metrics()
            .as_ref()
            .and_then(MetricsSet::spilled_bytes)
            .unwrap_or(0);
        Ok((batches_to_sort_string(&batches), spilled))
    }

    #[tokio::test]
    async fn a_spilling_join_gives_the_rows_of_one_that_fits() -> Result<()> {
        for mode in [PartitionMode::Partitioned, PartitionMode::CollectLeft] {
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
                JoinType::RightMark,
            ] {
                let (expected, _) = join(join_type, mode, false, usize::MAX).await?;
                // 20 000 build rows need about 600 KiB with their table.
                let (actual, spilled) = join(join_type, mode, true, 256 << 10).await?;
                assert!(spilled > 0, "{join_type} {mode:?} did not spill");
                assert_eq!(actual, expected, "{join_type} {mode:?}");
            }
        }
        Ok(())
    }

    /// With too little memory for any group of the first level, the build side spills all of
    /// them, and the empty table it leaves still gets its bytes.
    #[tokio::test]
    async fn a_join_that_spills_every_group_gives_the_rows_of_one_that_fits() -> Result<()>
    {
        for mode in [PartitionMode::Partitioned, PartitionMode::CollectLeft] {
            for join_type in [JoinType::Inner, JoinType::Full, JoinType::LeftAnti] {
                let (expected, _) = join(join_type, mode, false, usize::MAX).await?;
                let (actual, spilled) = join(join_type, mode, true, 16 << 10).await?;
                assert!(spilled > 0, "{join_type} {mode:?} did not spill");
                assert_eq!(actual, expected, "{join_type} {mode:?}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_join_that_fits_does_not_spill() -> Result<()> {
        let (expected, _) = join(
            JoinType::Inner,
            PartitionMode::Partitioned,
            false,
            usize::MAX,
        )
        .await?;
        let (actual, spilled) =
            join(JoinType::Inner, PartitionMode::Partitioned, true, 64 << 20).await?;
        assert_eq!(spilled, 0);
        assert_eq!(actual, expected);
        Ok(())
    }
}
