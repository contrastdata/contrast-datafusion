// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Explicit immutable build reuse for embedding executors.

use super::*;
use crate::joins::hash_join::spill::SharedSpill;
use crate::spill::spill_manager::GetSlicedSize;
use datafusion_common::exec_datafusion_err;
use datafusion_execution::memory_pool::MemoryPool;
use datafusion_execution::runtime_env::RuntimeEnv;

/// An immutable, fully prepared broadcast build, independent of any probe task.
///
/// Created by [`HashJoinExec::prepare_build`]. The embedding executor owns cache
/// identity, admission, single-flight coordination, cancellation and eviction.
/// This object retains its input buffers and memory reservation until its last
/// lease is dropped; it never retains an input stream or task context. Prepared
/// builds support fixed-width and UTF-8 build columns, with direct-column keys
/// and INNER joins. Residual conditions belong to each consuming join;
/// null-aware joins remain unsupported.
///
/// A build prepared by [`HashJoinExec::prepare_spilling_build`] that does not
/// fit writes groups of its rows to disk, which it shares as it shares its
/// table: each join that probes it writes its own probe rows of those groups
/// and joins them itself, so only joins that may spill can probe it.
///
/// Hash-join gathers copy supported build columns into output buffers,
/// including contiguous selections. Output batches can therefore outlive this
/// object without retaining unaccounted cached payload. View, dictionary and
/// nested build columns remain unsupported. UTF-8 and fixed-size binary keys
/// use hash-table membership filters instead of copying range or IN-list values.
pub struct PreparedHashJoinBuild {
    build: Arc<JoinBuildData>,
    /// The groups of rows the build wrote to disk, if it did.
    spill: Option<SharedSpill>,
    keys: Vec<usize>,
    null_equality: NullEquality,
}

impl fmt::Debug for PreparedHashJoinBuild {
    /// Describe immutable metadata without dumping table contents.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedHashJoinBuild")
            .field("schema", &self.build.batch.schema())
            .field("keys", &self.keys)
            .field("rows", &self.num_rows())
            .field("spilled_rows", &self.spilled_rows())
            .field("reserved_bytes", &self.reserved_bytes())
            .finish()
    }
}

impl PreparedHashJoinBuild {
    /// Return the retained build reservation, excluding all per-probe state.
    pub fn reserved_bytes(&self) -> usize {
        self.build.reservation.size()
    }

    /// Return the complete build row count, including duplicate and null keys
    /// and rows written to disk.
    pub fn num_rows(&self) -> usize {
        self.build.batch.num_rows() + self.spilled_rows()
    }

    /// Return the build rows written to disk.
    pub fn spilled_rows(&self) -> usize {
        self.spill.as_ref().map_or(0, SharedSpill::rows)
    }

    /// Return whether the build wrote groups of its rows to disk, which only
    /// joins that may spill can probe (see [`HashJoinExec::prepare_spilling_build`]).
    pub fn is_spilled(&self) -> bool {
        self.spill.is_some()
    }

    /// Create independent mutable state for one consuming join, which writes its
    /// probe rows of the groups the build spilled with `spill`, and joins those
    /// groups with memory from `pool`.
    pub(super) fn probe_data(
        &self,
        probe_threads: usize,
        spill: Option<JoinSpill>,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<JoinLeftData> {
        let spilled = match (&self.spill, spill) {
            (Some(shared), Some(spill)) => {
                let room = Room::new(
                    MemoryConsumer::new("PreparedHashJoinSpilledGroups").register(pool),
                );
                Some(shared.probed_by(spill, probe_threads, room))
            }
            (Some(_), None) => {
                return plan_err!(
                    "A prepared hash-join build that spilled requires a join that may spill"
                );
            }
            (None, _) => None,
        };
        Ok(JoinLeftData {
            bounds: self.build.bounds.clone(),
            spilled,
            build: Arc::clone(&self.build),
            // Prepared builds exclude null-aware joins.
            not_in: None,
            visited_indices_bitmap: Mutex::new(BooleanBufferBuilder::new(0)),
            probe_completion: ProbeCompletion::new(probe_threads),
            final_rows: None,
        })
    }

    /// Validate the build descriptor and current execution restrictions without
    /// consuming input or modifying either plan. Cache identity is caller-owned.
    pub(super) fn validate(&self, join: &HashJoinExec) -> Result<()> {
        let keys = prepared_key_indices(join)?;
        if join.left.schema() != self.build.batch.schema()
            || keys != self.keys
            || join.null_equality != self.null_equality
        {
            return plan_err!(
                "Prepared hash-join build does not match schema, keys or null equality"
            );
        }
        // Only a join that may spill joins the groups the build wrote to disk.
        if self.is_spilled() && !join.may_spill() {
            return plan_err!(
                "A prepared hash-join build that spilled requires a join that may spill"
            );
        }
        if let Some(filter) = &join.dynamic_filter {
            let probe_keys = join.on.iter().map(|(_, right)| right);
            if !filter.filter.children().into_iter().eq(probe_keys) {
                return plan_err!(
                    "Prepared hash-join dynamic filter keys do not match probe keys"
                );
            }
        }
        Ok(())
    }
}

impl HashJoinExec {
    /// Prepare the supplied build snapshot using an embedding executor's durable pool.
    ///
    /// The caller owns snapshot identity: this consumes `input`, never `self.left`.
    /// Schema and key compatibility cannot establish that two inputs contain the
    /// same data. Attaching the wrong snapshot can silently change query results.
    ///
    /// # Caller contract
    ///
    /// * Input buffers must remain valid independently of producer task cleanup.
    ///   Keep producer allocations charged until the stream releases them.
    /// * Supply a pool whose lifetime covers every consumer. It accounts for
    ///   retained input, hash storage, and preparation's copy/scratch buffers.
    /// * Coordinate concurrent preparation, publication, and invalidation in the
    ///   embedding executor. This method does not provide a cache.
    ///
    /// Errors and cancellation release unfinished work. `config` controls
    /// perfect-map and dynamic-filter choices. Byte keys use hash membership
    /// to avoid copying payloads into range bounds and IN-list literals.
    /// Consumer-local dynamic-filter allocations are outside this reservation.
    ///
    /// # Example
    ///
    /// Given two independently planned, compatible joins over different probe
    /// inputs, a service can prepare one dimension snapshot for both consumers.
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use datafusion_common::{Result, config::ConfigOptions};
    /// # use datafusion_execution::memory_pool::MemoryPool;
    /// # use datafusion_physical_plan::SendableRecordBatchStream;
    /// # use datafusion_physical_plan::joins::HashJoinExec;
    /// # async fn example(first_join: HashJoinExec, second_join: HashJoinExec,
    /// #     dimension_snapshot: SendableRecordBatchStream,
    /// #     durable_pool: Arc<dyn MemoryPool>, config: Arc<ConfigOptions>) -> Result<()> {
    /// let prepared = first_join
    ///     .prepare_build(dimension_snapshot, durable_pool, config)
    ///     .await?;
    /// let first = first_join.builder()
    ///     .with_prepared_build(Arc::clone(&prepared))
    ///     .build()?;
    /// let second = second_join.builder()
    ///     .with_prepared_build(prepared)
    ///     .build()?;
    /// # let _ = (first, second);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn prepare_build(
        &self,
        input: SendableRecordBatchStream,
        pool: Arc<dyn MemoryPool>,
        config: Arc<ConfigOptions>,
    ) -> Result<Arc<PreparedHashJoinBuild>> {
        self.prepare(input, pool, config, None).await
    }

    /// Prepare the supplied build snapshot as [`Self::prepare_build`] does, but
    /// write groups of its rows to disk through `runtime`'s disk manager when
    /// `pool` refuses them, as a join that may spill does (see
    /// [`HashJoinExecBuilder::with_spill_level`]), instead of failing.
    ///
    /// A build that spilled can only be probed by joins that may spill: each
    /// writes its own probe rows of the spilled groups and joins those groups by
    /// joins of its own over the shared build files, with its task's memory.
    /// Attaching it to another join fails; [`PreparedHashJoinBuild::is_spilled`]
    /// tells whether it spilled. The files are deleted once the build and every
    /// join that reads them are gone.
    pub async fn prepare_spilling_build(
        &self,
        input: SendableRecordBatchStream,
        pool: Arc<dyn MemoryPool>,
        config: Arc<ConfigOptions>,
        runtime: Arc<RuntimeEnv>,
    ) -> Result<Arc<PreparedHashJoinBuild>> {
        self.prepare(input, pool, config, Some(runtime)).await
    }

    async fn prepare(
        &self,
        input: SendableRecordBatchStream,
        pool: Arc<dyn MemoryPool>,
        config: Arc<ConfigOptions>,
        runtime: Option<Arc<RuntimeEnv>>,
    ) -> Result<Arc<PreparedHashJoinBuild>> {
        let keys = prepared_key_indices(self)?;
        let schema = self.left.schema();
        if input.schema() != schema {
            return plan_err!(
                "Prepared hash-join input schema does not match build schema"
            );
        }
        let byte_keys = keys.iter().any(|&key| {
            matches!(
                schema.field(key).data_type(),
                DataType::Utf8 | DataType::FixedSizeBinary(_)
            )
        });
        // Range accumulation and IN-list publication materialize ScalarValue
        // copies of byte keys. Hash membership borrows the admitted table instead.
        let config = if byte_keys {
            let mut config = config.as_ref().clone();
            config.optimizer.hash_join_inlist_pushdown_max_size = 0;
            Arc::new(config)
        } else {
            config
        };
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = BuildProbeJoinMetrics::new(0, &metrics_set);
        let count = MetricBuilder::new(&metrics_set)
            .counter(ARRAY_MAP_CREATED_COUNT_METRIC_NAME, 0);
        let spill = runtime.map(|runtime| {
            let metrics = SpillMetrics::new(&metrics_set, 0);
            let compression = config.execution.spill_compression;
            JoinSpill {
                level: self.spill_level.unwrap_or(0),
                build: SpillManager::new(
                    Arc::clone(&runtime),
                    metrics.clone(),
                    Arc::clone(&schema),
                )
                .with_compression_type(compression),
                probe: SpillManager::new(runtime, metrics, self.right.schema())
                    .with_compression_type(compression),
            }
        });
        let parking = spill.as_ref().and_then(|_| build_parking());
        let reservation = build_consumer(
            "PreparedHashJoinBuild".to_string(),
            spill.is_some(),
            parking.as_ref(),
        )
        .register(&pool);
        let on_left: Vec<_> = self.on.iter().map(|(left, _)| Arc::clone(left)).collect();
        let summary_shape = key_summary_shape(
            &config,
            &on_left,
            self.key_summaries,
            &self.key_summary_min_gaps,
        );
        let mut data = collect_left_input(
            self.random_state.random_state().clone(),
            input,
            on_left,
            metrics,
            reservation,
            false,
            0,
            !byte_keys,
            config,
            self.null_equality,
            None,
            count,
            BuildMode::Prepared,
            1,
            summary_shape,
            None,
            spill,
            None,
            parking,
        )
        .await?;
        // The spilled groups are the joins' to join: the build keeps their files only.
        let spill = Arc::get_mut(&mut data.build)
            .ok_or_else(|| internal_datafusion_err!("a prepared build is in use"))?
            .spilled
            .take()
            .map(SpilledBuild::into_shared);
        Ok(Arc::new(PreparedHashJoinBuild {
            build: data.build,
            spill,
            keys,
            null_equality: self.null_equality,
        }))
    }
}

/// Bound copy allocations, including validity, offsets and alignment. Aliased
/// columns count separately because concatenation materializes each column.
pub(super) fn prepared_copy_bytes(batches: &[RecordBatch]) -> Result<usize> {
    let overflow = || exec_datafusion_err!("Prepared hash-join copy size overflow");
    let mut bytes = 0usize;
    for batch in batches {
        // Concat can materialize validity for an all-valid input when another input
        // contains nulls. Arrow's slice measurement only counts existing bitmaps.
        let missing_validity = batch
            .columns()
            .iter()
            .filter(|array| array.nulls().is_none())
            .count();
        let validity_bytes = batch
            .num_rows()
            .div_ceil(8)
            .checked_mul(missing_validity)
            .ok_or_else(overflow)?;
        bytes = bytes
            .checked_add(batch.get_sliced_size()?)
            .and_then(|bytes| bytes.checked_add(validity_bytes))
            .ok_or_else(overflow)?;
    }
    // These are flat arrays: allow one alignment unit per output buffer,
    // including potential validity. Concat allocates each buffer only once.
    let buffers = batches[0]
        .columns()
        .iter()
        .try_fold(0usize, |buffers, array| {
            buffers
                .checked_add(array.to_data().buffers().len())
                .and_then(|buffers| buffers.checked_add(1))
                .ok_or_else(overflow)
        })?;
    buffers
        .checked_mul(64)
        .and_then(|padding| bytes.checked_add(padding))
        .ok_or_else(overflow)
}

/// Bound hashes and flat-key null masks for the largest input batch.
pub(super) fn prepared_scratch_bytes(
    max_batch_rows: usize,
    num_keys: usize,
    null_equality: NullEquality,
) -> Result<usize> {
    let overflow = || exec_datafusion_err!("Prepared hash-join scratch size overflow");
    let hash_bytes = max_batch_rows
        .checked_mul(size_of::<u64>())
        .ok_or_else(overflow)?;
    if null_equality == NullEquality::NullEqualsNull {
        return Ok(hash_bytes);
    }
    // Allow one logical null mask per key plus the combined mask.
    let masks = num_keys.checked_add(1).ok_or_else(overflow)?;
    let mask_bytes = max_batch_rows
        .div_ceil(8)
        .checked_add(64)
        .and_then(|bytes| bytes.checked_mul(masks))
        .ok_or_else(overflow)?;
    hash_bytes.checked_add(mask_bytes).ok_or_else(overflow)
}

/// Release the unused copy allowance only after validating the retained size.
pub(super) fn reconcile_prepared_copy_reservation(
    reservation: &MemoryReservation,
    input_bytes: usize,
    copy_bytes: usize,
    retained: usize,
) -> Result<()> {
    let allowance = input_bytes.checked_add(copy_bytes).ok_or_else(|| {
        exec_datafusion_err!("Prepared hash-join copy allowance size overflow")
    })?;
    if retained > allowance {
        return internal_err!(
            "Prepared hash-join concat exceeded its admitted copy bound"
        );
    }
    reservation.shrink(allowance - retained);
    Ok(())
}

impl HashJoinExecBuilder {
    /// Attach a fully prepared build to a fresh, compatible join execution.
    ///
    /// [`Self::build`] checks schema, keys, null equality, and supported join modes.
    /// Attaching resets execution state and replaces the unused left subtree with
    /// an empty schema placeholder. Residual predicates remain consumer-local.
    ///
    /// # Caller contract
    ///
    /// * Choose the correct build snapshot; compatibility checks do not verify
    ///   input identity. See [`HashJoinExec::prepare_build`].
    /// * Supply fresh dynamic-filter expressions and probe plans for independent
    ///   executions. An existing expression handle is preserved for its probe
    ///   consumers, while the build-report accumulator is reset.
    /// * Retain a prepared-build lease if a dynamic-filter expression outlives
    ///   this plan. Its array/map references preserve allocation lifetime, but
    ///   the lease is what preserves the corresponding memory charge.
    /// * Attach after physical optimizations that rewrite the build child.
    ///   Probe-only rewrites must preserve the attached join's `left()`; replacing
    ///   it or making incompatible key, mode, or join-type changes fails.
    pub fn with_prepared_build(mut self, prepared: Arc<PreparedHashJoinBuild>) -> Self {
        // This removes the ignored child's ordering/equivalences and preserves
        // its identity through plan resets.
        self.exec.left = Arc::new(crate::empty::EmptyExec::new(self.exec.left.schema()));
        self.exec.prepared_build = Some(prepared);
        self.preserve_properties = false;
        self
    }
}

/// Validate eligibility and return build-key indices in join-key order.
/// INNER joins need no shared build-match bitmap.
fn prepared_key_indices(join: &HashJoinExec) -> Result<Vec<usize>> {
    if join.join_type != JoinType::Inner
        || join.mode != PartitionMode::CollectLeft
        || join.null_aware
    {
        return plan_err!("Prepared hash-join builds require a CollectLeft INNER join");
    }
    let left = join.left.schema();
    let right = join.right.schema();
    if left.fields().iter().any(|field| {
        let ty = field.data_type();
        ty.primitive_width().is_none()
            && !matches!(
                ty,
                DataType::Null
                    | DataType::Boolean
                    | DataType::FixedSizeBinary(_)
                    | DataType::Utf8
            )
    }) {
        return plan_err!(
            "Prepared hash-join builds require fixed-width or UTF-8 build columns"
        );
    }
    join.on
        .iter()
        .map(|(l, r)| {
            let Some(l) = l.downcast_ref::<Column>() else {
                return plan_err!("Prepared hash-join builds require direct column keys");
            };
            let Some(r) = r.downcast_ref::<Column>() else {
                return plan_err!("Prepared hash-join builds require direct column keys");
            };
            if l.data_type(&left)? != r.data_type(&right)? {
                return plan_err!("Prepared hash-join key types must match");
            }
            Ok(l.index())
        })
        .collect()
}

#[cfg(test)]
mod tests;
