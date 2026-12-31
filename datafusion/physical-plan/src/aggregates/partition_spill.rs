// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Final hash aggregation that spills by partition.
//!
//! When the table does not fit, its state rows are split into [`PARTITIONS`] partitions by bits of
//! the hash of their group keys, and the largest partitions go to disk, at least half of the rows;
//! the rest go back into the emptied table. Input rows of a spilled partition are written to its
//! file from then on. Once the input is done, the table's groups are emitted, then each spilled
//! partition is aggregated from its file by an aggregation of its own, which spills again on the
//! next bits if a partition still does not fit, or spills sorted runs if its groups all fall in
//! one partition again. A group's rows all land in one partition, so each group is aggregated
//! once; unlike spilling sorted runs, nothing is sorted or merged, and each spilled row is written
//! and read once per level.
//!
//! Every batch written is a message to encode, read back and decode. A batch of input that
//! routes only a few rows to a partition does not write them as a message of their own: they are
//! copied into the partition's [`BatchCoalescer`] until there is a batch of them, and are part of
//! what the aggregation holds meanwhile.

use std::sync::Arc;

use arrow::array::{RecordBatch, UInt32Array};
use arrow::compute::{BatchCoalescer, take_record_batch};
use datafusion_common::hash_utils::{RandomState, create_hashes};
use datafusion_common::{Result, internal_err};
use datafusion_execution::SpillFile;

use crate::spill::in_progress_spill_file::InProgressSpillFile;
use crate::spill::spill_manager::SpillManager;

/// The partitions a spilling aggregation splits its groups into.
pub(super) const PARTITIONS: usize = 16;
const PARTITION_BITS: usize = 4;
/// Aggregations of spilled partitions split again at most this deep; deeper, they spill sorted
/// runs.
pub(super) const MAX_LEVEL: usize = 3;
/// The rows of a batch of input below which a partition gathers them rather than writing them as
/// a message of their own.
const GATHERED_ROWS: usize = 256;
/// The bytes of rows a partition gathers before it writes them, if fewer than a batch of rows:
/// all partitions together gather at most 4 MiB.
const GATHERED_BYTES: usize = 256 << 10;

/// The partition of a group whose keys hash to `hash`, at `level`: middle bits of the hash, other
/// bits at each level.
fn partition_of(hash: u64, level: usize) -> usize {
    ((hash >> (32 + PARTITION_BITS * level)) as usize) & (PARTITIONS - 1)
}

/// The hash of group keys that partitions spilled groups. It differs from the hash of the
/// repartition before the aggregation, which is the same for every group of a partition.
fn random_state() -> RandomState {
    RandomState::with_seed(0x2d35_8dcc_aa6c_78a5)
}

/// The partitions of a final aggregation, and the files of those it spilled.
pub(super) struct PartitionSpill {
    level: usize,
    /// The leading columns of state rows and of input rows that hold the group keys.
    group_columns: usize,
    manager: SpillManager,
    random_state: RandomState,
    files: Vec<Option<InProgressSpillFile>>,
    hashes: Vec<u64>,
    /// The rows each spilled partition gathered and has not written yet, and their bytes.
    gathered: Vec<Option<(BatchCoalescer, usize)>>,
    /// The bytes of the rows gathered in all partitions.
    gathered_bytes: usize,
    /// The rows a partition writes at once.
    batch_size: usize,
}

impl PartitionSpill {
    pub(super) fn new(
        level: usize,
        group_columns: usize,
        manager: SpillManager,
        batch_size: usize,
    ) -> Self {
        Self {
            level,
            group_columns,
            manager,
            random_state: random_state(),
            files: (0..PARTITIONS).map(|_| None).collect(),
            hashes: vec![],
            gathered: (0..PARTITIONS).map(|_| None).collect(),
            gathered_bytes: 0,
            batch_size: batch_size.max(1),
        }
    }

    /// The bytes of the rows gathered for spilled partitions and not written yet.
    pub(super) fn gathered_bytes(&self) -> usize {
        self.gathered_bytes
    }

    pub(super) fn any_spilled(&self) -> bool {
        self.files.iter().any(Option::is_some)
    }

    /// The partition of each row of `batch`.
    fn partitions(&mut self, batch: &RecordBatch) -> Result<Vec<usize>> {
        let keys = &batch.columns()[..self.group_columns];
        self.hashes.clear();
        self.hashes.resize(batch.num_rows(), 0);
        create_hashes(keys, &self.random_state, &mut self.hashes)?;
        Ok(self
            .hashes
            .iter()
            .map(|hash| partition_of(*hash, self.level))
            .collect())
    }

    /// Whether spilling `state`, the table's state rows, splits its groups. The aggregation of
    /// a spilled partition holds groups whose hashes agree in the bits of every level above; if
    /// they all fall in one partition again, they agree in this level's too and likely collide
    /// in all bits, so the next level would read the same groups back, as a hash join's batch
    /// whose split moves no rows stops splitting. The input's aggregation always splits: few
    /// groups may share a partition by chance, and a table of rows spills only by partition.
    pub(super) fn splits(&mut self, state: &RecordBatch) -> Result<bool> {
        if self.level == 0 || self.any_spilled() {
            return Ok(true);
        }
        let partitions = self.partitions(state)?;
        Ok(partitions
            .first()
            .is_none_or(|first| partitions.iter().any(|partition| partition != first)))
    }

    /// Writes the rows of `batch` in spilled partitions to their files; returns the rest.
    pub(super) fn route(&mut self, batch: &RecordBatch) -> Result<Option<RecordBatch>> {
        let partitions = self.partitions(batch)?;
        self.write(batch, &partitions, |partition, files| {
            files[partition].is_some()
        })
    }

    /// Spills the largest partitions of `state`, the table's state rows, until at least half of
    /// its rows are on disk; returns the rows kept, for the table to take back. The kept rows are
    /// copied while `state` is still held, so `room` is asked for the bytes of the copy; if it
    /// cannot make them, every partition spills and nothing is copied.
    pub(super) fn spill_state(
        &mut self,
        state: &RecordBatch,
        room: impl FnOnce(usize) -> bool,
    ) -> Result<Option<RecordBatch>> {
        let partitions = self.partitions(state)?;
        let mut rows = [0usize; PARTITIONS];
        for partition in &partitions {
            rows[*partition] += 1;
        }
        let mut largest: Vec<usize> = (0..PARTITIONS)
            .filter(|partition| self.files[*partition].is_none() && rows[*partition] > 0)
            .collect();
        largest.sort_by_key(|partition| std::cmp::Reverse(rows[*partition]));
        let mut spilling = [false; PARTITIONS];
        let mut spilled = 0;
        for partition in largest {
            if spilled * 2 >= state.num_rows() {
                break;
            }
            spilling[partition] = true;
            spilled += rows[partition];
        }
        let kept = state.num_rows() - spilled;
        if kept > 0 {
            let bytes = state.get_array_memory_size() as f64 * kept as f64
                / state.num_rows() as f64;
            if !room(bytes as usize) {
                spilling = [true; PARTITIONS];
            }
        }
        self.write(state, &partitions, |partition, files| {
            spilling[partition] || files[partition].is_some()
        })
    }

    /// Writes the rows of `batch` whose partition `spills` says to their files; returns the
    /// rest.
    fn write(
        &mut self,
        batch: &RecordBatch,
        partitions: &[usize],
        spills: impl Fn(usize, &[Option<InProgressSpillFile>]) -> bool,
    ) -> Result<Option<RecordBatch>> {
        let mut kept = vec![];
        let mut spilled: Vec<Vec<u32>> = vec![vec![]; PARTITIONS];
        for (row, partition) in partitions.iter().enumerate() {
            if spills(*partition, &self.files) {
                spilled[*partition].push(row as u32);
            } else {
                kept.push(row as u32);
            }
        }
        if kept.len() == batch.num_rows() {
            return Ok(Some(batch.clone()));
        }
        for (partition, rows) in spilled.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            if self.files[partition].is_none() {
                self.files[partition] = Some(
                    self.manager
                        .create_in_progress_file("Aggregation partition")?,
                );
            }
            let part = take_record_batch(batch, &UInt32Array::from(rows))?;
            self.gather(partition, part)?;
        }
        if kept.is_empty() {
            return Ok(None);
        }
        Ok(Some(take_record_batch(batch, &UInt32Array::from(kept))?))
    }

    /// Writes `part` to the file of `partition`, or, if it has few rows, copies them into the rows
    /// the partition gathered, which are written once they make a batch or their bytes reach
    /// [`GATHERED_BYTES`].
    fn gather(&mut self, partition: usize, part: RecordBatch) -> Result<()> {
        if part.num_rows() >= GATHERED_ROWS {
            return self.append(partition, &part);
        }
        let batch_size = self.batch_size;
        let (coalescer, _) = self.gathered[partition]
            .get_or_insert_with(|| (BatchCoalescer::new(part.schema(), batch_size), 0));
        coalescer.push_batch(part)?;
        let full = coalescer.size() >= GATHERED_BYTES;
        if full {
            coalescer.finish_buffered_batch()?;
        }
        self.write_completed(partition)
    }

    /// Writes the batches the rows `partition` gathered make, and counts the bytes of the rest.
    fn write_completed(&mut self, partition: usize) -> Result<()> {
        let Some((mut coalescer, bytes)) = self.gathered[partition].take() else {
            return Ok(());
        };
        while let Some(batch) = coalescer.next_completed_batch() {
            self.append(partition, &batch)?;
        }
        let size = coalescer.size();
        self.gathered_bytes = self.gathered_bytes - bytes + size;
        self.gathered[partition] = Some((coalescer, size));
        Ok(())
    }

    /// Writes the rows `partition` gathered, and frees what gathered them.
    fn write_gathered(&mut self, partition: usize) -> Result<()> {
        let Some((mut coalescer, bytes)) = self.gathered[partition].take() else {
            return Ok(());
        };
        self.gathered_bytes -= bytes;
        coalescer.finish_buffered_batch()?;
        while let Some(batch) = coalescer.next_completed_batch() {
            self.append(partition, &batch)?;
        }
        Ok(())
    }

    /// Writes the rows every partition gathered: the aggregation holds none of them after.
    pub(super) fn write_all_gathered(&mut self) -> Result<()> {
        for partition in 0..PARTITIONS {
            self.write_gathered(partition)?;
        }
        Ok(())
    }

    fn append(&mut self, partition: usize, batch: &RecordBatch) -> Result<()> {
        match &mut self.files[partition] {
            Some(file) => file.append_batch(batch).map(|_| ()),
            None => internal_err!(
                "Aggregation partition {partition} gathered rows without a file"
            ),
        }
    }

    /// The files of the spilled partitions.
    pub(super) fn finish(&mut self) -> Result<Vec<Arc<dyn SpillFile>>> {
        self.write_all_gathered()?;
        let mut files = vec![];
        for file in self.files.iter_mut().filter_map(Option::take) {
            let mut file = file;
            if let Some(file) = file.finish()? {
                files.push(file);
            }
        }
        Ok(files)
    }
}

#[cfg(test)]
// Some tests need hashes to spread groups, so under forced collisions their helpers go unused.
#[cfg_attr(
    feature = "force_hash_collisions",
    expect(unused, reason = "tests that require distinct hashes are disabled")
)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int64Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::Result;
    use datafusion_common::test_util::batches_to_sort_string;
    use datafusion_execution::TaskContext;
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::memory_pool::FairSpillPool;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};
    use datafusion_functions_aggregate::sum::sum_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;

    use super::{PARTITIONS, PartitionSpill};
    use crate::ExecutionPlan;
    use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use crate::common::collect;
    use crate::metrics::{ExecutionPlanMetricsSet, SpillMetrics};
    use crate::spill::spill_manager::SpillManager;
    use crate::test::TestMemoryExec;

    /// The final aggregation of 60 000 rows into 20 000 groups, sorted, and its spill count.
    async fn aggregate(memory: Option<usize>) -> Result<(String, usize)> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batches = (0..30i64)
            .map(|b| {
                let rows = (0..2000).map(|r| b * 2000 + r);
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(
                            rows.clone()
                                .map(|r| (r * 7919) % 20_000)
                                .collect::<Int64Array>(),
                        ),
                        Arc::new(rows.collect::<Int64Array>()),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let aggregates = [count_udaf(), sum_udaf(), max_udaf(), min_udaf()]
            .into_iter()
            .map(|udaf| {
                let name = udaf.name().to_string();
                AggregateExprBuilder::new(udaf, vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias(name)
                    .build()
                    .map(Arc::new)
            })
            .collect::<Result<Vec<_>>>()?;
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None; aggregates.len()],
            input,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggregates.clone(),
            vec![None; aggregates.len()],
            partial,
            partial_schema,
        )?);
        let mut runtime = RuntimeEnvBuilder::new();
        if let Some(memory) = memory {
            runtime = runtime.with_memory_pool(Arc::new(FairSpillPool::new(memory)));
        }
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_batch_size(1024))
                .with_runtime(runtime.build_arc()?),
        );
        let result = collect(final_agg.execute(0, context)?).await?;
        let spills = final_agg
            .metrics()
            .and_then(|metrics| metrics.spill_count())
            .unwrap_or(0);
        Ok((batches_to_sort_string(&result), spills))
    }

    /// A final aggregation of one group whose state outgrows the pool, a COUNT(DISTINCT) of
    /// 60 000 values: spilling the group would free nothing, so it is counted instead.
    #[tokio::test]
    async fn a_table_of_one_group_is_counted_rather_than_spilled() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batches = (0..30i64)
            .map(|b| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(vec![7; 2000])),
                        Arc::new((b * 2000..(b + 1) * 2000).collect::<Int64Array>()),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let aggregates = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("distinct_v")
                .distinct()
                .build()?,
        )];
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None],
            input,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggregates,
            vec![None],
            partial,
            partial_schema,
        )?);
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(FairSpillPool::new(256 << 10)))
            .build_arc()?;
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_batch_size(1024))
                .with_runtime(runtime),
        );
        let result = collect(final_agg.execute(0, context)?).await?;
        assert_eq!(
            batches_to_sort_string(&result),
            batches_to_sort_string(&[RecordBatch::try_new(
                result[0].schema(),
                vec![
                    Arc::new(Int64Array::from(vec![7])),
                    Arc::new(Int64Array::from(vec![60_000])),
                ],
            )?])
        );
        let spills = final_agg
            .metrics()
            .and_then(|metrics| metrics.spill_count())
            .unwrap_or(0);
        assert_eq!(spills, 0, "the one group was spilled");
        Ok(())
    }

    fn state(rows: i64) -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        Ok(RecordBatch::try_new(
            schema,
            vec![Arc::new((0..rows).collect::<Int64Array>())],
        )?)
    }

    fn partition_spill(schema: SchemaRef) -> Result<PartitionSpill> {
        partition_spill_at(schema, 0)
    }

    fn partition_spill_at(schema: SchemaRef, level: usize) -> Result<PartitionSpill> {
        let metrics = SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let manager =
            SpillManager::new(RuntimeEnvBuilder::new().build_arc()?, metrics, schema);
        Ok(PartitionSpill::new(level, 1, manager, 8192))
    }

    #[test]
    fn a_spilled_partition_whose_groups_share_a_partition_does_not_split() -> Result<()> {
        let one_group = state(1)?;
        assert!(partition_spill_at(one_group.schema(), 0)?.splits(&one_group)?);
        assert!(!partition_spill_at(one_group.schema(), 1)?.splits(&one_group)?);
        // Colliding hashes put every group in one partition.
        let groups = state(10_000)?;
        assert_eq!(
            partition_spill_at(groups.schema(), 1)?.splits(&groups)?,
            !cfg!(feature = "force_hash_collisions")
        );
        Ok(())
    }

    // Groups spread over partitions by their hashes, which colliding hashes do not.
    #[cfg(not(feature = "force_hash_collisions"))]
    #[test]
    fn a_state_spill_asks_room_for_the_rows_it_keeps() -> Result<()> {
        let state = state(10_000)?;
        let mut spill = partition_spill(state.schema())?;
        let mut asked = 0;
        let kept = spill
            .spill_state(&state, |bytes| {
                asked = bytes;
                true
            })?
            .map_or(0, |kept| kept.num_rows());
        assert!(kept > 0 && kept * 2 <= state.num_rows(), "kept {kept} rows");
        let expected = state.get_array_memory_size() * kept / state.num_rows();
        assert!(
            asked.abs_diff(expected) <= 1,
            "asked {asked}, expected {expected}"
        );
        Ok(())
    }

    // Groups spread over partitions by their hashes, which colliding hashes do not.
    #[cfg(not(feature = "force_hash_collisions"))]
    #[test]
    fn a_state_spill_without_room_spills_every_row() -> Result<()> {
        let state = state(10_000)?;
        let mut spill = partition_spill(state.schema())?;
        assert!(spill.spill_state(&state, |_| false)?.is_none());
        let files = spill.finish()?;
        assert_eq!(files.len(), PARTITIONS);
        Ok(())
    }

    // Groups spread over partitions by their hashes, which colliding hashes do not.
    #[cfg(not(feature = "force_hash_collisions"))]
    #[tokio::test]
    async fn rows_routed_a_few_at_a_time_are_written_in_batches() -> Result<()> {
        let schema = state(0)?.schema();
        let mut spill = partition_spill(Arc::clone(&schema))?;
        assert!(spill.spill_state(&state(10_000)?, |_| false)?.is_none());
        // Each batch routes about 4 rows to each partition.
        for _ in 0..100 {
            assert!(spill.route(&state(64)?)?.is_none());
        }
        assert!(spill.gathered_bytes() > 0);
        let files = spill.finish()?;
        assert_eq!(spill.gathered_bytes(), 0);
        assert_eq!(files.len(), PARTITIONS);

        let metrics = SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let manager =
            SpillManager::new(RuntimeEnvBuilder::new().build_arc()?, metrics, schema);
        let mut rows = 0;
        for file in files {
            let batches = collect(manager.read_spill_as_stream(file, None)?).await?;
            // The partition's rows of the state, then the rows routed to it, gathered.
            assert!(batches.len() <= 2, "{} batches", batches.len());
            rows += batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        }
        assert_eq!(rows, 10_000 + 100 * 64);
        Ok(())
    }

    #[tokio::test]
    async fn a_final_aggregation_that_spills_partitions_gives_every_group_once()
    -> Result<()> {
        let (expected, spills) = aggregate(None).await?;
        assert_eq!(spills, 0);
        let (actual, spills) = aggregate(Some(600 << 10)).await?;
        assert!(spills > 0, "the aggregation did not spill");
        assert_eq!(actual, expected);
        Ok(())
    }

    /// Final states of 100 000 groups `(name, id)`, whose names of 300 bytes come from `names`
    /// distinct ones, aggregated in `memory` bytes; returns the groups by id and the spills.
    #[cfg(not(feature = "force_hash_collisions"))]
    async fn aggregate_named(
        names: i64,
        memory: usize,
    ) -> Result<(Vec<(i64, String, i64)>, usize)> {
        use arrow::array::{AsArray, StringViewArray};
        use arrow::datatypes::Int64Type;
        use datafusion_execution::memory_pool::GreedyMemoryPool;

        let schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8View, false),
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let group_by = PhysicalGroupBy::new_single(vec![
            (col("name", &schema)?, "name".to_string()),
            (col("id", &schema)?, "id".to_string()),
        ]);
        let aggregates = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("n")
                .build()?,
        )];
        let states = AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None],
            TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?,
            Arc::clone(&schema),
        )?
        .schema();
        // Every group comes twice.
        let batches = (0..200i64)
            .map(|batch| {
                let ids = (batch % 100 * 1000)..(batch % 100 + 1) * 1000;
                RecordBatch::try_new(
                    Arc::clone(&states),
                    vec![
                        Arc::new(StringViewArray::from_iter_values(
                            ids.clone().map(|id| format!("{:0300}", id * 7919 % names)),
                        )),
                        Arc::new(ids.collect::<Int64Array>()),
                        Arc::new(Int64Array::from(vec![1; 1000])),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggregates,
            vec![None],
            TestMemoryExec::try_new_exec(&[batches], states, None)?,
            schema,
        )?);
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(memory)))
            .build_arc()?;
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_batch_size(1024))
                .with_runtime(runtime),
        );
        let mut groups = vec![];
        for batch in collect(final_agg.execute(0, context)?).await? {
            let names = batch.column(0).as_string_view();
            let ids = batch.column(1).as_primitive::<Int64Type>();
            let counts = batch.column(2).as_primitive::<Int64Type>();
            for row in 0..batch.num_rows() {
                let name = names.value(row).to_string();
                groups.push((ids.value(row), name, counts.value(row)));
            }
        }
        groups.sort();
        let spills = final_agg
            .metrics()
            .and_then(|metrics| metrics.spill_count())
            .unwrap_or(0);
        Ok((groups, spills))
    }

    /// A table that runs out of memory holds each of its repeated strings once and goes on; one
    /// whose strings do not repeat, or that does not fit even so, spills.
    #[cfg(not(feature = "force_hash_collisions"))]
    #[tokio::test]
    async fn a_table_shares_its_repeated_strings_before_it_spills() -> Result<()> {
        for (names, memory, spills) in [
            (1000, usize::MAX, false),
            (1000, 24 << 20, false),
            (1000, 3 << 20, true),
            (100_000, 24 << 20, true),
        ] {
            let (groups, spilled) = aggregate_named(names, memory).await?;
            let expected: Vec<_> = (0..100_000)
                .map(|id| (id, format!("{:0300}", id * 7919 % names), 2))
                .collect();
            assert!(groups == expected, "{names} names in {memory} bytes");
            assert_eq!(spilled > 0, spills, "{names} names in {memory} bytes");
        }
        Ok(())
    }
}
