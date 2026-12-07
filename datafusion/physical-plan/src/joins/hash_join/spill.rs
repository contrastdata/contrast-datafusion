// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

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
use arrow::compute::SortOptions;
use arrow::compute::take_record_batch;
use arrow::datatypes::SchemaRef;
use datafusion_common::hash_utils::{RandomState, create_hashes};
use datafusion_common::{
    DataFusionError, JoinType, NullEquality, Result, internal_datafusion_err,
};
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_execution::{SendableRecordBatchStream, SpillFile, TaskContext};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{LexOrdering, PhysicalExprRef, PhysicalSortExpr};
use futures::StreamExt;

use crate::ExecutionPlan;
use crate::common::spawn_buffered;
use crate::joins::hash_join::exec::HashJoinExecBuilder;
use crate::joins::utils::JoinFilter;
use crate::joins::{PartitionMode, SortMergeJoinExec};
use crate::projection::ProjectionExec;
use crate::sorts::sort::SortExec;
use crate::spill::in_progress_spill_file::InProgressSpillFile;
use crate::spill::spill_manager::SpillManager;
use crate::spill::{gc_view_arrays, get_record_batch_memory_size};
use crate::stream::RecordBatchStreamAdapter;
use crate::streaming::{PartitionStream, StreamingTableExec};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;

/// The bytes a spilled join's table held, kept once the table is gone for the joins of its
/// spilled groups, so that they do not ask the pool again for what it held: under pressure the
/// pool refuses joins that can spill, and each would split again, down to the last level.
#[derive(Debug)]
pub(super) struct Room(Mutex<MemoryReservation>);

impl Room {
    /// An empty room counted as `reservation`'s consumer.
    pub(super) fn new(reservation: MemoryReservation) -> Arc<Self> {
        Arc::new(Self(Mutex::new(reservation)))
    }

    /// Moves what `reservation` holds into the room.
    pub(super) fn keep(&self, reservation: &MemoryReservation) {
        let bytes = reservation.size();
        if bytes > 0 {
            self.lock().grow(bytes);
            reservation.shrink(bytes);
        }
    }

    /// Moves `bytes` of what `reservation` holds into the room.
    pub(super) fn keep_part(&self, reservation: &MemoryReservation, bytes: usize) {
        let bytes = bytes.min(reservation.size());
        if bytes > 0 {
            self.lock().grow(bytes);
            reservation.shrink(bytes);
        }
    }

    /// Grows `reservation` by `bytes` out of the room, and from the pool for what the room does
    /// not hold; returns whether it did.
    pub(super) fn fund(&self, reservation: &MemoryReservation, bytes: usize) -> bool {
        let room = self.lock();
        let held = bytes.min(room.size());
        if bytes > held && reservation.try_grow(bytes - held).is_err() {
            return false;
        }
        reservation.grow(held);
        room.shrink(held);
        true
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, MemoryReservation> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Grows `reservation` by `bytes`, from the pool, ahead of their allocation if `ahead`, or else
/// out of `room`; returns whether it did.
pub(super) fn grow_or_fund(
    reservation: &MemoryReservation,
    room: Option<&Room>,
    bytes: usize,
    ahead: bool,
) -> bool {
    let grown = if ahead {
        reservation.try_grow_ahead(bytes)
    } else {
        reservation.try_grow(bytes)
    };
    grown.is_ok() || room.is_some_and(|room| room.fund(reservation, bytes))
}

/// The groups a spilling join's sides are split into.
pub(super) const GROUPS: usize = 16;
const GROUP_BITS: usize = 4;
/// Joins of spilled groups split again at most this deep: a group that still does not fit then
/// holds few keys' rows, which no split separates, and its groups are joined by sorting both
/// sides on the keys and merging them, which spills a key's rows too.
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
                // A part's view arrays share the batch's data buffers, which each part would
                // count, and which a spilled part could not free while another part kept them:
                // compacted, a part holds its own strings only.
                let part = take_record_batch(batch, &UInt32Array::from(rows))?;
                Ok(Some(gc_view_arrays(&part)?))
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
    /// What the join's build side may take its bytes from besides the pool, if a spilled parent
    /// left it room.
    room: Option<Arc<Room>>,
}

impl SpillingBuild {
    pub(super) fn kept_bytes(&self) -> usize {
        self.kept_bytes.iter().sum()
    }

    /// A spilling build side of `batches`, which `reservation` holds, split by group a batch
    /// at a time. Each batch's bytes go back as it is split, and its rows are kept only as the
    /// pool, or `room`, grants them again; the rest go to disk. So a build side short of a little
    /// memory spills a few groups, and what freed batches give back late is spilled rather than
    /// held twice.
    pub(super) fn split(
        spill: JoinSpill,
        keys: Vec<PhysicalExprRef>,
        random_state: RandomState,
        batches: Vec<RecordBatch>,
        reservation: &mut MemoryReservation,
        room: Option<Arc<Room>>,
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
            room,
        };
        for batch in batches {
            let counted = get_record_batch_memory_size(&batch).min(reservation.size());
            reservation.shrink(counted);
            build.add(&batch, reservation)?;
        }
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
        while !grow_or_fund(reservation, self.room.as_deref(), grown, false) {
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
            if grow_or_fund(reservation, self.room.as_deref(), bytes, true) {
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
    pub(super) fn spill_largest(
        &mut self,
        reservation: &mut MemoryReservation,
    ) -> Result<bool> {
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
        // What the group held goes back where the build side took it from.
        let bytes = std::mem::take(&mut self.kept_bytes[group]);
        match &self.room {
            Some(room) => room.keep_part(reservation, bytes),
            None => reservation.shrink(bytes.min(reservation.size())),
        }
        self.spilled_bytes[group] += bytes;
        self.spilled_rows[group] += std::mem::take(&mut self.kept_rows[group]);
        self.files[group] = Some(file);
        Ok(true)
    }

    /// The batches kept in memory, and the groups on disk, whose joins get the room of
    /// `reservation`'s table once it is gone.
    pub(super) fn finish(
        self,
        reservation: &MemoryReservation,
    ) -> Result<(Vec<RecordBatch>, SpilledBuild)> {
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
                room: Room::new(reservation.new_empty()),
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
    /// What the table of the kept groups held, once it is gone: the joins of the spilled groups
    /// take their bytes from it.
    pub(super) room: Arc<Room>,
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

/// The groups a prepared build spilled, which the joins that probe the build share: each joins
/// them with its own probe rows, by joins of its own over the same build files, which live as
/// long as one of those joins or the build holds them.
pub(super) struct SharedSpill {
    level: usize,
    spilled: Vec<bool>,
    build_files: Vec<Option<Arc<dyn SpillFile>>>,
    sizes: Vec<(usize, usize)>,
}

impl SpilledBuild {
    /// The groups this build side spilled, without what one join's probe streams keep of them:
    /// the room of its table goes back to the pool, as no join takes the table's place.
    pub(super) fn into_shared(self) -> SharedSpill {
        SharedSpill {
            level: self.spill.level,
            spilled: self.spilled,
            build_files: self.build_files,
            sizes: self.sizes,
        }
    }
}

impl SharedSpill {
    /// The build rows on disk.
    pub(super) fn rows(&self) -> usize {
        self.sizes.iter().map(|(_, rows)| rows).sum()
    }

    /// The spilled groups as one join sees them, which writes its probe rows of them with
    /// `spill`'s managers from `streams` probe streams, and whose joins of the groups take their
    /// bytes from `room`. The table that the groups kept in memory stays for the other joins, so
    /// this join leaves no room to join the groups in: it joins them one at a time.
    pub(super) fn probed_by(
        &self,
        spill: JoinSpill,
        streams: usize,
        room: Arc<Room>,
    ) -> SpilledBuild {
        SpilledBuild {
            spill: JoinSpill {
                level: self.level,
                ..spill
            },
            spilled: self.spilled.clone(),
            build_files: self.build_files.clone(),
            probe_files: Mutex::new(vec![vec![]; GROUPS]),
            streams: AtomicUsize::new(streams),
            parallelism: 1,
            sizes: self.sizes.clone(),
            room,
        }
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
    /// one, as one stream; each takes its build side's bytes from `room` before the pool, and
    /// may spill again, at `level + 1`.
    pub(super) fn join_groups(
        self: Arc<Self>,
        groups: Vec<SpilledGroup>,
        spill: &JoinSpill,
        parallelism: usize,
        schema: SchemaRef,
        room: Arc<Room>,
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
                    Arc::clone(&room),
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
        room: Arc<Room>,
    ) -> Result<SendableRecordBatchStream> {
        let build = files_exec(Arc::clone(&self.build_schema), build, build_manager)?;
        let probe = files_exec(Arc::clone(&self.probe_schema), probes, probe_manager)?;
        if level >= MAX_LEVEL {
            return self.merge_group(build, probe);
        }
        let join =
            HashJoinExecBuilder::new(build, probe, self.on.clone(), self.join_type)
                .with_filter(self.filter.clone())
                .with_projection_ref(self.projection.clone())
                .with_partition_mode(PartitionMode::Partitioned)
                .with_null_equality(self.null_equality)
                .with_spill_level(Some(level))
                .with_build_room(room)
                .build()?;
        join.execute(0, Arc::clone(&self.context))
    }

    /// The join of a group's `build` and `probe` sides by sorting both on the keys and merging
    /// them: the sorts spill, and so does the merge's buffer of a key's build rows, however many.
    /// It gives the rows the hash join would, in the hash join's columns.
    fn merge_group(
        &self,
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
    ) -> Result<SendableRecordBatchStream> {
        let sorted = |plan: Arc<dyn ExecutionPlan>, keys: Vec<PhysicalExprRef>| {
            let ordering =
                LexOrdering::new(keys.into_iter().map(PhysicalSortExpr::new_default))
                    .ok_or_else(|| internal_datafusion_err!("a join has keys"))?;
            Ok::<_, DataFusionError>(
                Arc::new(SortExec::new(ordering, plan)) as Arc<dyn ExecutionPlan>
            )
        };
        let (build_keys, probe_keys): (Vec<_>, Vec<_>) = self.on.iter().cloned().unzip();
        let join = Arc::new(SortMergeJoinExec::try_new(
            sorted(build, build_keys)?,
            sorted(probe, probe_keys)?,
            self.on.clone(),
            self.filter.clone(),
            self.join_type,
            vec![SortOptions::default(); self.on.len()],
            self.null_equality,
        )?) as Arc<dyn ExecutionPlan>;
        let join = match &self.projection {
            Some(projection) => {
                let schema = join.schema();
                let columns = projection
                    .iter()
                    .map(|index| {
                        let name = schema.field(*index).name().to_string();
                        (
                            Arc::new(Column::new(&name, *index)) as PhysicalExprRef,
                            name,
                        )
                    })
                    .collect::<Vec<_>>();
                Arc::new(ProjectionExec::try_new(columns, join)?)
                    as Arc<dyn ExecutionPlan>
            }
            None => join,
        };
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
    use std::sync::{Arc, Mutex};

    use arrow::array::{Int32Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::test_util::batches_to_sort_string;
    use datafusion_common::{JoinType, NullEquality, Result};
    use datafusion_execution::TaskContext;
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReclaimer, MemoryReservation,
    };
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_expr::PhysicalExprRef;
    use datafusion_physical_expr::expressions::Column;

    use datafusion_execution::SendableRecordBatchStream;
    use futures::StreamExt;

    use crate::ExecutionPlan;
    use crate::common::collect;
    use crate::joins::PartitionMode;
    use crate::joins::hash_join::exec::HashJoinExecBuilder;
    use crate::metrics::MetricsSet;
    use crate::streaming::StreamingTableExec;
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
        join_in(
            join_type,
            mode,
            spill,
            Arc::new(GreedyMemoryPool::new(memory)),
        )
        .await
    }

    /// The rows of the join in `pool`, sorted, and the bytes it spilled.
    async fn join_in(
        join_type: JoinType,
        mode: PartitionMode,
        spill: bool,
        pool: Arc<dyn MemoryPool>,
    ) -> Result<(String, usize)> {
        let (left, right) = match mode {
            PartitionMode::CollectLeft => {
                (table("l", 20, 4000, 1), table("r", 30, 6000, 3))
            }
            _ => (table("l", 20, 4000, 1), table("r", 30, 6000, 1)),
        };
        join_of(left, right, join_type, mode, spill, pool).await
    }

    /// The rows of the join of `left` and `right` in `pool`, sorted, and the bytes it spilled.
    async fn join_of(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
        mode: PartitionMode,
        spill: bool,
        pool: Arc<dyn MemoryPool>,
    ) -> Result<(String, usize)> {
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
            .with_memory_pool(pool)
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

    /// A join that spilled built its table of the groups it kept in memory: the table is not
    /// kept for later queries, and in a partitioned join neither are the tables of the other
    /// partitions. A join that takes the table an earlier query kept builds nothing, so it
    /// spills nothing, however little memory it has, and gives the same rows.
    #[tokio::test]
    async fn a_spilled_table_is_not_kept_and_a_taken_one_is_not_spilled() -> Result<()> {
        use crate::repartition::RepartitionExec;
        use crate::reuse::tests::{Kept, session};

        for mode in [PartitionMode::CollectLeft, PartitionMode::Partitioned] {
            let kept = Arc::new(Kept::default());
            let run = async |memory: usize| -> Result<(String, usize, MetricsSet)> {
                let (mut left, mut right) =
                    (table("l", 20, 4000, 1), table("r", 30, 6000, 3));
                if mode == PartitionMode::Partitioned {
                    let hashed = |plan, key: &str| -> Result<Arc<dyn ExecutionPlan>> {
                        let key = Arc::new(Column::new(key, 0)) as PhysicalExprRef;
                        let hash = crate::Partitioning::Hash(vec![key], 2);
                        Ok(Arc::new(RepartitionExec::try_new(plan, hash)?))
                    };
                    left = hashed(left, "l_key")?;
                    right = hashed(right, "r_key")?;
                }
                let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = vec![(
                    Arc::new(Column::new("l_key", 0)),
                    Arc::new(Column::new("r_key", 0)),
                )];
                let join = HashJoinExecBuilder::new(left, right, on, JoinType::Inner)
                    .with_partition_mode(mode)
                    .with_null_equality(NullEquality::NullEqualsNothing)
                    .with_spill_level(Some(0))
                    .build()?;
                let runtime = RuntimeEnvBuilder::new()
                    .with_memory_pool(Arc::new(GreedyMemoryPool::new(memory)))
                    .build_arc()?;
                let context = TaskContext::default()
                    .with_session_config(session(Some(&kept)))
                    .with_runtime(runtime);
                let context = Arc::new(context);
                let mut batches = vec![];
                let partitions =
                    join.properties().output_partitioning().partition_count();
                for partition in 0..partitions {
                    let stream = join.execute(partition, Arc::clone(&context))?;
                    batches.extend(collect(stream).await?);
                }
                let metrics = join.metrics().unwrap();
                let spilled = metrics.spilled_bytes().unwrap_or(0);
                Ok((batches_to_sort_string(&batches), spilled, metrics))
            };
            let sum = |metrics: &MetricsSet, name: &str| {
                metrics
                    .sum_by_name(name)
                    .map_or(0, |value| value.as_usize())
            };

            let (spilling, spilled, metrics) = run(256 << 10).await?;
            assert!(spilled > 0, "{mode:?} did not spill");
            assert_eq!(sum(&metrics, "build_kept"), 0, "{mode:?}");

            let (expected, spilled, metrics) = run(usize::MAX).await?;
            assert_eq!(spilled, 0, "{mode:?}");
            assert_eq!(spilling, expected, "{mode:?}");
            assert!(sum(&metrics, "build_kept") > 0, "{mode:?}");

            let (taking, spilled, metrics) = run(16 << 10).await?;
            assert_eq!(spilled, 0, "{mode:?}");
            assert!(sum(&metrics, "build_reused") > 0, "{mode:?}");
            assert_eq!(sum(&metrics, "build_input_rows"), 0, "{mode:?}");
            assert_eq!(taking, expected, "{mode:?}");
        }
        Ok(())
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

    /// A pool that refuses every join build side registered after the first.
    #[derive(Debug)]
    struct FirstConsumerPool {
        inner: GreedyMemoryPool,
        first: std::sync::OnceLock<usize>,
    }

    impl std::fmt::Display for FirstConsumerPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FirstConsumerPool")
        }
    }

    impl MemoryPool for FirstConsumerPool {
        fn name(&self) -> &str {
            "first consumer"
        }

        fn register(&self, consumer: &MemoryConsumer) {
            if consumer.name().starts_with("HashJoinInput") {
                let _ = self.first.set(consumer.id());
            }
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
        }

        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> Result<()> {
            let consumer = reservation.consumer();
            if consumer.name().starts_with("HashJoinInput")
                && self.first.get() != Some(&consumer.id())
            {
                return Err(datafusion_common::DataFusionError::ResourcesExhausted(
                    "refused".to_string(),
                ));
            }
            self.inner.try_grow(reservation, additional)
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
    }

    /// The joins of a join's spilled groups take their build sides' bytes from the room its
    /// table left: they never ask the pool, which here refuses all but the first join.
    #[tokio::test]
    async fn the_joins_of_spilled_groups_take_the_room_of_their_parents_table()
    -> Result<()> {
        for mode in [PartitionMode::Partitioned, PartitionMode::CollectLeft] {
            for join_type in [JoinType::Inner, JoinType::Full, JoinType::RightAnti] {
                let (expected, _) = join(join_type, mode, false, usize::MAX).await?;
                let pool = Arc::new(FirstConsumerPool {
                    inner: GreedyMemoryPool::new(256 << 10),
                    first: std::sync::OnceLock::new(),
                });
                let (actual, spilled) = join_in(join_type, mode, true, pool).await?;
                assert!(spilled > 0, "{join_type} {mode:?} did not spill");
                assert_eq!(actual, expected, "{join_type} {mode:?}");
            }
        }
        Ok(())
    }

    /// The last stream of a broadcast join that spills joins the groups it spilled with every
    /// stream's probe rows, so the join does not keep its probe side's partitioning.
    #[test]
    fn a_broadcast_join_that_spills_does_not_keep_its_partitioning() -> Result<()> {
        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = vec![(
            Arc::new(Column::new("l_key", 0)),
            Arc::new(Column::new("r_key", 0)),
        )];
        let join = |spill: bool| {
            let key = Arc::new(Column::new("r_key", 0)) as PhysicalExprRef;
            let probe = crate::repartition::RepartitionExec::try_new(
                table("r", 3, 10, 3),
                crate::Partitioning::Hash(vec![key], 3),
            )?;
            HashJoinExecBuilder::new(
                table("l", 1, 10, 1),
                Arc::new(probe),
                on.clone(),
                JoinType::Inner,
            )
            .with_partition_mode(PartitionMode::CollectLeft)
            .with_spill_level(spill.then_some(0))
            .build()
        };
        let partitioning =
            |join: &dyn ExecutionPlan| join.properties().output_partitioning().clone();
        assert!(!matches!(
            partitioning(&join(false)?),
            crate::Partitioning::UnknownPartitioning(_)
        ));
        assert!(matches!(
            partitioning(&join(true)?),
            crate::Partitioning::UnknownPartitioning(3)
        ));
        Ok(())
    }

    /// A build side of one key: no split separates its rows, so at the last level its group is
    /// joined by sorting and merging, which spills them.
    #[tokio::test]
    async fn a_group_of_one_key_is_joined_by_merging() -> Result<()> {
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
            let tables = || (table("l", 5, 1, 1), table("r", 30, 6000, 1));
            let (left, right) = tables();
            let unlimited = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let (expected, _) = join_of(
                left,
                right,
                join_type,
                PartitionMode::Partitioned,
                false,
                unlimited,
            )
            .await?;
            let (left, right) = tables();
            let pool = Arc::new(GreedyMemoryPool::new(48 << 10));
            let (actual, spilled) = join_of(
                left,
                right,
                join_type,
                PartitionMode::Partitioned,
                true,
                pool,
            )
            .await?;
            assert!(spilled > 0, "{join_type} did not spill");
            assert_eq!(actual, expected, "{join_type}");
        }
        Ok(())
    }

    /// The groups of a batch of strings count the batch's bytes once between them, not once each.
    #[test]
    fn the_groups_of_a_batch_hold_their_own_strings() -> Result<()> {
        use arrow::array::StringViewArray;

        use crate::spill::get_record_batch_memory_size;

        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        let strings =
            (0..8192).map(|row| format!("a string longer than a view inlines {row}"));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringViewArray::from_iter_values(strings))],
        )?;
        let hashes: Vec<u64> = (0..batch.num_rows() as u64)
            .map(|row| row.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        let parts = super::split_by_group(&batch, &hashes, 0)?;
        assert!(parts.iter().filter(|part| part.is_some()).count() > 1);
        let counted: usize = parts
            .iter()
            .flatten()
            .map(get_record_batch_memory_size)
            .sum();
        let whole = get_record_batch_memory_size(&batch);
        assert!(
            counted < whole * 2,
            "the groups count {counted} bytes of {whole}"
        );
        Ok(())
    }

    /// A pool without a limit that keeps the reclaimers of the consumers registered with it.
    #[derive(Debug, Default)]
    struct ReclaimingPool {
        inner: Option<GreedyMemoryPool>,
        reclaimers: Mutex<Vec<Arc<dyn MemoryReclaimer>>>,
    }

    impl std::fmt::Display for ReclaimingPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ReclaimingPool")
        }
    }

    impl MemoryPool for ReclaimingPool {
        fn name(&self) -> &str {
            "reclaiming"
        }

        fn register(&self, consumer: &MemoryConsumer) {
            if let Some(reclaimer) = consumer.reclaimer() {
                self.reclaimers.lock().unwrap().push(Arc::clone(reclaimer));
            }
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            if let Some(inner) = &self.inner {
                inner.grow(reservation, additional);
            }
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            if let Some(inner) = &self.inner {
                inner.shrink(reservation, shrink);
            }
        }

        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> Result<()> {
            match &self.inner {
                Some(inner) => inner.try_grow(reservation, additional),
                None => Ok(()),
            }
        }

        fn reserved(&self) -> usize {
            self.inner.as_ref().map_or(0, |inner| inner.reserved())
        }
    }

    /// A partition that streams the batches sent to it.
    #[derive(Debug)]
    struct ChannelPartition {
        schema: SchemaRef,
        receiver:
            Mutex<Option<futures::channel::mpsc::UnboundedReceiver<Result<RecordBatch>>>>,
    }

    impl crate::streaming::PartitionStream for ChannelPartition {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
            let receiver = self.receiver.lock().unwrap().take().expect("executed once");
            Box::pin(crate::stream::RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                receiver,
            ))
        }
    }

    /// While its input is pending, a join's build side is the pool's to take: the pool has it
    /// split and its largest groups spilled, and the join gives the rows of one that fits.
    #[tokio::test]
    async fn the_pool_spills_the_build_side_of_a_join_that_waits() -> Result<()> {
        use futures::FutureExt;

        let probe = || table("r", 30, 6000, 1);
        let (expected, _) = join_of(
            table("l", 20, 4000, 1),
            probe(),
            JoinType::Inner,
            PartitionMode::Partitioned,
            false,
            Arc::new(GreedyMemoryPool::new(usize::MAX)),
        )
        .await?;
        // The same build rows, sent a batch at a time.
        let build = table("l", 20, 4000, 1);
        let mut batches = collect(build.execute(0, Arc::new(TaskContext::default()))?)
            .await?
            .into_iter();
        let (sender, receiver) = futures::channel::mpsc::unbounded();
        let left = Arc::new(StreamingTableExec::try_new(
            schema("l"),
            vec![Arc::new(ChannelPartition {
                schema: schema("l"),
                receiver: Mutex::new(Some(receiver)),
            })],
            None,
            [],
            false,
            None,
        )?);
        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = vec![(
            Arc::new(Column::new("l_key", 0)),
            Arc::new(Column::new("r_key", 0)),
        )];
        let join = HashJoinExecBuilder::new(left, probe(), on, JoinType::Inner)
            .with_partition_mode(PartitionMode::Partitioned)
            .with_null_equality(NullEquality::NullEqualsNothing)
            .with_spill_level(Some(0))
            .build()?;
        let pool = Arc::new(ReclaimingPool::default());
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        let mut stream = join.execute(0, context)?;
        let reclaimer = Arc::clone(&pool.reclaimers.lock().unwrap()[0]);
        for (sent, batch) in batches.by_ref().enumerate() {
            sender.unbounded_send(Ok(batch)).unwrap();
            assert!(stream.next().now_or_never().is_none());
            if sent == 10 {
                assert!(reclaimer.reclaimable() > 0);
                assert!(reclaimer.reclaim(usize::MAX) > 0);
                assert_eq!(reclaimer.reclaimable(), 0);
                // The build waits for its side while the pool spills it, which leaves it
                // holding little.
                for _ in 0..100 {
                    tokio::task::yield_now().await;
                    assert!(stream.next().now_or_never().is_none());
                }
            }
        }
        sender.close_channel();
        let output = collect(stream).await?;
        let spilled = join
            .metrics()
            .as_ref()
            .and_then(MetricsSet::spilled_bytes)
            .unwrap_or(0);
        assert!(spilled > 0, "the join did not spill");
        assert_eq!(batches_to_sort_string(&output), expected);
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

    /// A join that may spill reserves ahead for the copy of its build side and for its hash
    /// table. An array map, which may take more than that table, takes the rest from the pool,
    /// or is not built: it does not take what was reserved for the copy, which would then have
    /// to ask the pool, with nothing to spill, for its own bytes.
    #[tokio::test]
    async fn an_array_map_does_not_take_the_room_of_the_copy() -> Result<()> {
        use crate::joins::array_map::ArrayMap;
        use crate::joins::join_hash_map::JoinHashMapU32;
        use datafusion_common::utils::memory::RecordBatchMemoryCounter;
        use datafusion_execution::config::SessionConfig;

        // Keys 8 apart: the array map takes 36 bytes a row, more than the hash map's 30, but
        // less than what is reserved ahead for the hash map and the copy.
        const ROWS: usize = 4000;
        const STRIDE: usize = 8;
        let left_schema = schema("l");
        let batches = (0..4)
            .map(|b| {
                let rows = b * ROWS / 4..(b + 1) * ROWS / 4;
                let key: Int32Array = rows
                    .clone()
                    .map(|row| Some((row * STRIDE) as i32))
                    .collect();
                let value: Int32Array = rows.map(|row| row as i32).collect();
                RecordBatch::try_new(
                    Arc::clone(&left_schema),
                    vec![Arc::new(key), Arc::new(value)],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut counter = RecordBatchMemoryCounter::new();
        let inputs: usize = batches.iter().map(|batch| counter.count_batch(batch)).sum();
        // What the join reserves ahead for the copy, the table and a bitmap of the rows.
        let ahead = inputs + JoinHashMapU32::size_for(ROWS) + ROWS.div_ceil(8);
        let array_map =
            ArrayMap::estimate_memory_size(0, ((ROWS - 1) * STRIDE) as u64, ROWS);
        assert!(
            (ahead - inputs..ahead).contains(&array_map),
            "{array_map} not in {}..{ahead}",
            ahead - inputs
        );
        let left: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[batches], left_schema, None)?;
        let right = table("r", 1, (ROWS * STRIDE) as i32, 1);

        let on: Vec<(PhysicalExprRef, PhysicalExprRef)> = vec![(
            Arc::new(Column::new("l_key", 0)),
            Arc::new(Column::new("r_key", 0)),
        )];
        // Batches of the input size, which the build side keeps apart and copies into one.
        let mut config = SessionConfig::new().with_batch_size(ROWS / 4);
        let execution = &mut config.options_mut().execution;
        execution.perfect_hash_join_small_build_threshold = 819200;
        execution.perfect_hash_join_min_key_density = 0.0;
        let run = async |memory: usize| -> Result<String> {
            let join = HashJoinExecBuilder::new(
                Arc::clone(&left),
                Arc::clone(&right),
                on.clone(),
                JoinType::Inner,
            )
            .with_partition_mode(PartitionMode::CollectLeft)
            .with_null_equality(NullEquality::NullEqualsNothing)
            .with_spill_level(Some(0))
            .build()?;
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::new(GreedyMemoryPool::new(memory)))
                .build_arc()?;
            let context = Arc::new(
                TaskContext::default()
                    .with_session_config(config.clone())
                    .with_runtime(runtime),
            );
            let batches = collect(join.execute(0, context)?).await?;
            Ok(batches_to_sort_string(&batches))
        };
        let expected = run(usize::MAX).await?;
        // The inputs and what is reserved ahead for them fit, with a little to spare.
        let actual = run(inputs + ahead + (4 << 10)).await?;
        assert_eq!(actual, expected);
        Ok(())
    }
}
