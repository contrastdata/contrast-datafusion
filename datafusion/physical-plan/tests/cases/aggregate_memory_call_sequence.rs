// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Snapshot tests that lock down the exact sequence of memory pool calls made
//! by the grouped aggregate streams, for the memory accounting paths that the
//! other tests do not reach: spill headroom and replay, refusals with
//! temporary files disabled, refused output materialization, and holding
//! completed groups in the clustered streams. The early emit of the
//! unclustered Partial and PartialReduce streams is covered by their own tests.
//!
//! Each test runs one single-partition `AggregateExec` under a
//! [`RecordingPool`] and snapshots every pool call in order, then the query
//! outcome. The merge and replay of a spill reuse the stream's consumer, so
//! every call carries the stream's name. Limits were chosen by experiment so
//! that each test really takes its path, which the test also asserts through
//! metrics or the output batch sizes.
//!
//! The snapshots hide byte counts (see [`hide_byte_counts`]), so a change in
//! accounting shows up as a missing or extra call, a flipped refusal or
//! `can_spill`, or a different outcome. The one byte count that is a rule of
//! its own, the spill headroom, has its own test.
//!
//! Lakeserve's fork accounts differently from upstream, and these snapshots pin
//! the fork's calls: the Final and Single hash streams spill by partition of the
//! group keys (no sorted runs, so no sort indices) and reserve the growth of their
//! next batch ahead within a share of the pool; a Final stream reserves a batch's
//! bytes before merging it; a Single aggregation runs in the Final hash stream
//! with a table of raw rows until the pool refuses it, then with a table of its
//! partial states; and refusals that cannot free memory are counted rather than
//! failing the query.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion_common::{Result, ScalarValue};
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion_execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, Signature, Volatility,
};
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use insta::{Settings, assert_snapshot};

use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::{
    AggregateExec, AggregateInputMode, AggregateMode, GroupClusteringMode,
    PhysicalGroupBy,
};
use datafusion_physical_plan::common::collect;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::test::TestMemoryExec;

/// A [`GreedyMemoryPool`] that records every call in order, as
/// `"<consumer name> <op> <bytes>"`, and the peak of its reserved bytes.
#[derive(Debug)]
struct RecordingPool {
    inner: GreedyMemoryPool,
    calls: Mutex<Vec<String>>,
    peak: AtomicUsize,
}

impl RecordingPool {
    fn new(limit: usize) -> Self {
        Self {
            inner: GreedyMemoryPool::new(limit),
            calls: Mutex::new(vec![]),
            peak: AtomicUsize::new(0),
        }
    }

    fn record(&self, consumer: &MemoryConsumer, call: &str) {
        let line = format!("{} {call}", consumer.name());
        self.calls.lock().unwrap().push(line);
    }
}

impl fmt::Display for RecordingPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordingPool({})", self.inner)
    }
}

impl MemoryPool for RecordingPool {
    fn name(&self) -> &str {
        "RecordingPool"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.inner.register(consumer);
        self.record(
            consumer,
            &format!("register can_spill={}", consumer.can_spill()),
        );
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.inner.unregister(consumer);
        self.record(consumer, "unregister");
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
        self.peak
            .fetch_max(self.inner.reserved(), Ordering::Relaxed);
        self.record(reservation.consumer(), &format!("grow {additional}"));
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
        self.record(reservation.consumer(), &format!("shrink {shrink}"));
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        let result = self.inner.try_grow(reservation, additional);
        self.peak
            .fetch_max(self.inner.reserved(), Ordering::Relaxed);
        let suffix = if result.is_ok() { "" } else { " -> refused" };
        self.record(
            reservation.consumer(),
            &format!("try_grow {additional}{suffix}"),
        );
        result
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

/// The single aggregate of a [`Case`].
#[derive(Clone, Copy)]
enum Agg {
    /// `SUM(v)`, whose output is no larger than its accounted state.
    Sum,
    /// [`PaddedOutputUdaf`], whose output is far larger than its accounted state.
    PaddedOutput,
}

/// One aggregate run: `agg` grouped by `group_by` over raw `(a, b, v)` rows.
struct Case {
    mode: AggregateMode,
    agg: Agg,
    /// Group columns, a prefix of `["a", "b"]`.
    group_by: &'static [&'static str],
    /// Declare the input sorted by `a`, enabling group clustering.
    sorted_by_a: bool,
    /// The `(a, b)` keys of each input batch; every row has `v = 1`.
    batches: Vec<Vec<(i64, i64)>>,
    batch_size: usize,
    memory_limit: usize,
    spill_enabled: bool,
}

/// What a [`Case`] did.
struct Run {
    /// Recorded pool calls followed by the query outcome.
    snapshot: String,
    clustering: GroupClusteringMode,
    metrics: MetricsSet,
    output_batch_rows: Vec<usize>,
    output: Vec<RecordBatch>,
    /// The most bytes the aggregate held at once.
    peak: usize,
}

impl Run {
    fn metric(&self, name: &str) -> usize {
        self.metrics
            .sum_by_name(name)
            .map(|m| m.as_usize())
            .unwrap_or(0)
    }

    fn spill_count(&self) -> usize {
        self.metrics.spill_count().unwrap_or(0)
    }

    fn max_output_rows(&self) -> usize {
        self.output_batch_rows.iter().copied().max().unwrap_or(0)
    }
}

fn raw_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]))
}

/// Distinct keys `(start..start + n, 0)`.
fn distinct_a(start: i64, n: usize) -> Vec<(i64, i64)> {
    (start..start + n as i64).map(|a| (a, 0)).collect()
}

/// Keys `(a, start..start + n)` with one `a` value.
fn one_a(a: i64, start: i64, n: usize) -> Vec<(i64, i64)> {
    (start..start + n as i64).map(|b| (a, b)).collect()
}

impl Case {
    async fn run(self) -> Result<Run> {
        let raw = raw_schema();
        let group_by = PhysicalGroupBy::new_single(
            self.group_by
                .iter()
                .map(|name| Ok((col(name, &raw)?, name.to_string())))
                .collect::<Result<_>>()?,
        );
        let udaf = match self.agg {
            Agg::Sum => sum_udaf(),
            Agg::PaddedOutput => Arc::new(AggregateUDF::from(PaddedOutputUdaf::new())),
        };
        let aggregates = vec![Arc::new(
            AggregateExprBuilder::new(udaf, vec![col("v", &raw)?])
                .schema(Arc::clone(&raw))
                .alias("s")
                .build()?,
        )];

        // Stages after the first read partial states: the group columns followed
        // by the `SUM` state, which for Int64 is the running sum itself.
        let reads_partial_state = self.mode.input_mode() == AggregateInputMode::Partial;
        let input_schema = if reads_partial_state {
            AggregateExec::try_new(
                AggregateMode::Partial,
                group_by.clone(),
                aggregates.clone(),
                vec![None],
                Arc::new(TestMemoryExec::try_new(&[vec![]], Arc::clone(&raw), None)?),
                Arc::clone(&raw),
            )?
            .schema()
        } else {
            Arc::clone(&raw)
        };
        let batches = self
            .batches
            .iter()
            .map(|keys| {
                let a: ArrayRef =
                    Arc::new(keys.iter().map(|k| k.0).collect::<Int64Array>());
                let b: ArrayRef =
                    Arc::new(keys.iter().map(|k| k.1).collect::<Int64Array>());
                let v: ArrayRef = Arc::new(Int64Array::from(vec![1; keys.len()]));
                let columns = if reads_partial_state {
                    let mut columns = vec![a, b];
                    columns.truncate(self.group_by.len());
                    columns.push(match self.agg {
                        Agg::Sum => v,
                        Agg::PaddedOutput => {
                            Arc::new(StringArray::from(vec!["x"; keys.len()]))
                        }
                    });
                    columns
                } else {
                    vec![a, b, v]
                };
                Ok(RecordBatch::try_new(Arc::clone(&input_schema), columns)?)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut input =
            TestMemoryExec::try_new(&[batches], Arc::clone(&input_schema), None)?;
        if self.sorted_by_a {
            input = input.try_with_sort_information(vec![
                LexOrdering::new([PhysicalSortExpr::new_default(col(
                    "a",
                    &input_schema,
                )?)])
                .unwrap(),
            ])?;
        }
        let aggregate = AggregateExec::try_new(
            self.mode,
            group_by,
            aggregates,
            vec![None],
            Arc::new(input),
            raw,
        )?;

        let pool = Arc::new(RecordingPool::new(self.memory_limit));
        let mut runtime =
            RuntimeEnvBuilder::new().with_memory_pool(Arc::clone(&pool) as _);
        if !self.spill_enabled {
            runtime = runtime.with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            );
        }
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(
                    SessionConfig::new()
                        .with_batch_size(self.batch_size)
                        .set_bool(
                            "datafusion.execution.enable_migration_aggregate",
                            true,
                        ),
                )
                .with_runtime(runtime.build_arc()?),
        );

        let result = match aggregate.execute(0, Arc::clone(&context)) {
            Ok(stream) => collect(stream).await,
            Err(e) => Err(e),
        };
        let output_batch_rows: Vec<usize> = result
            .iter()
            .flatten()
            .map(|batch| batch.num_rows())
            .collect();
        let outcome = match &result {
            Ok(batches) => format!(
                "Ok({} rows in {} batches)",
                output_batch_rows.iter().sum::<usize>(),
                batches.len()
            ),
            Err(e) => format!("Err({})", e.strip_backtrace()),
        };
        let output = result.unwrap_or_default();
        drop(context);
        assert_eq!(pool.reserved(), 0, "every reservation is released");

        Ok(Run {
            snapshot: format!("{}\n=> {outcome}", pool.calls.lock().unwrap().join("\n")),
            clustering: aggregate.group_clustering_mode().clone(),
            metrics: aggregate.metrics().unwrap(),
            output_batch_rows,
            output,
            peak: pool.peak.load(Ordering::Relaxed),
        })
    }
}

/// Bytes of every [`PaddedOutputUdaf`] output and state value.
const PAD: usize = 256;

/// An aggregate that accounts almost no memory per group but materializes a
/// `PAD`-byte string per group as its state and its output, so materializing
/// the output can need far more memory than the table held.
#[derive(Debug, PartialEq, Eq, Hash)]
struct PaddedOutputUdaf {
    signature: Signature,
}

impl PaddedOutputUdaf {
    fn new() -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for PaddedOutputUdaf {
    fn name(&self) -> &str {
        "padded_output"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Utf8)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![Arc::new(Field::new(
            format!("{}[pad]", args.name),
            DataType::Utf8,
            true,
        ))])
    }

    fn accumulator(&self, _acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(PaddedOutputAccumulator))
    }
}

#[derive(Debug)]
struct PaddedOutputAccumulator;

impl Accumulator for PaddedOutputAccumulator {
    fn update_batch(&mut self, _values: &[ArrayRef]) -> Result<()> {
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Utf8(Some("x".repeat(PAD))))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Utf8(Some("x".repeat(PAD)))])
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        Ok(())
    }
}

fn case(
    mode: AggregateMode,
    group_by: &'static [&'static str],
    sorted_by_a: bool,
    batches: Vec<Vec<(i64, i64)>>,
) -> Case {
    Case {
        mode,
        agg: Agg::Sum,
        group_by,
        sorted_by_a,
        batches,
        batch_size: 64,
        memory_limit: usize::MAX,
        spill_enabled: true,
    }
}

/// Snapshot settings that replace byte counts with `[bytes]`, in the recorded
/// calls and in the sizes of an error message.
///
/// Byte counts follow the accounting of hash tables and arrays, so they change
/// with dependency upgrades, and they differ between targets: a group hash
/// table includes one control byte per bucket plus hashbrown's SIMD group
/// width, which is 16 with SSE2 (x86_64) and 8 on aarch64.
fn hide_byte_counts() -> Settings {
    let mut settings = Settings::clone_current();
    settings.add_filter(r"(grow|shrink) \d+", "$1 [bytes]");
    settings.add_filter(r"\d+\.\d [KMG]?B\b", "[bytes]");
    settings
}

/// Runs `case` as Final and as Single and returns the Final run.
///
/// The clustered Final and Single streams account in the same way, so this
/// asserts that both make the same pool calls, with the same byte counts, once
/// the stream name is replaced, and the test snapshots only the Final run.
async fn run_final_and_single(case: impl Fn(AggregateMode) -> Case) -> Result<Run> {
    let final_run = case(AggregateMode::Final).run().await?;
    let single_run = case(AggregateMode::Single).run().await?;
    assert_eq!(
        single_run.snapshot.replace("Single", "Final"),
        final_run.snapshot,
        "Final and Single make different pool calls"
    );
    Ok(final_run)
}

/// Runs `case` as Final and as Single, and with no memory limit, and returns
/// the Final and the Single runs, whose output must be the unlimited run's.
///
/// A Single hash aggregation updates a table of raw rows until the pool refuses
/// it, without reserving the bytes of each batch before merging it as a Final
/// one does, so the two make different calls: the test snapshots both.
async fn run_final_and_single_apart(
    case: impl Fn(AggregateMode) -> Case,
) -> Result<(Run, Run)> {
    let final_run = case(AggregateMode::Final).run().await?;
    let single_run = case(AggregateMode::Single).run().await?;
    let unlimited = Case {
        memory_limit: usize::MAX,
        ..case(AggregateMode::Final)
    }
    .run()
    .await?;
    let expected = sorted_rows(&unlimited.output);
    assert_eq!(sorted_rows(&final_run.output), expected, "Final output");
    assert_eq!(sorted_rows(&single_run.output), expected, "Single output");
    Ok((final_run, single_run))
}

/// Whether hashes spread groups over partitions. The traces of the Final and Single streams,
/// which spill by partition of the group keys, are pinned for spread hashes; colliding hashes put
/// every group in one partition, so those streams make other calls (their outputs are still
/// checked).
fn hashes_spread() -> bool {
    !cfg!(feature = "force_hash_collisions")
}

/// The rows of `batches` as strings, sorted: streams that spill by partition
/// emit their groups in another order.
fn sorted_rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = vec![];
    for batch in batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|column| {
                        arrow::util::display::array_value_to_string(column, row).unwrap()
                    })
                    .collect::<Vec<_>>()
                    .join(","),
            );
        }
    }
    rows.sort();
    rows
}

/// Every key appears twice, in different spill runs.
fn hash_input_repeated() -> Vec<Vec<(i64, i64)>> {
    vec![
        distinct_a(0, 256),
        distinct_a(256, 256),
        distinct_a(512, 256),
        distinct_a(0, 256),
        distinct_a(256, 256),
        distinct_a(512, 256),
    ]
}

/// `GROUP BY a, b` input sorted by `a`: one `a` per batch, so each batch
/// completes the groups of the previous one.
fn clustered_partial_input() -> Vec<Vec<(i64, i64)>> {
    (0..4).map(|a| one_a(a, 0, 256)).collect()
}

/// `GROUP BY a, b` input sorted by `a` whose first `a` spans several batches.
fn clustered_partial_input_long_run() -> Vec<Vec<(i64, i64)>> {
    vec![
        one_a(0, 0, 256),
        one_a(0, 256, 256),
        one_a(0, 0, 256),
        one_a(0, 512, 256),
        one_a(1, 0, 64),
    ]
}

// ---------------------------------------------------------------------------
// Final, Single (GroupClusteringMode::None): spill or fail
// ---------------------------------------------------------------------------

/// Final and Single: the pool refuses the table, whose largest partitions
/// spill (the fork spills by partition of the group keys); the spilled
/// partitions are aggregated after the table's groups, each by an aggregation
/// that takes the stream's reservation (same consumer name). The Single
/// aggregation's table of raw rows becomes a table of states at its first
/// refusal; it reserves no batch before merging it, as the Final one does.
#[tokio::test]
async fn spills_twice_then_replays() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let (run, single) = run_final_and_single_apart(|mode| Case {
        batch_size: 256,
        memory_limit: 39_000,
        ..case(mode, &["a"], false, hash_input_repeated())
    })
    .await?;
    assert_eq!(run.clustering, GroupClusteringMode::None);
    assert!(run.spill_count() > 0);
    assert!(single.spill_count() > 0);
    if hashes_spread() {
        assert_snapshot!(run.snapshot, @"
        FinalHashAggregateStream[0] register can_spill=true
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] unregister
        => Ok(768 rows in 13 batches)
        ");
        assert_snapshot!(single.snapshot, @"
        SingleHashAggregateStream[0] register can_spill=true
        SingleHashAggregateStream[0] try_grow [bytes]
        SingleHashAggregateStream[0] grow [bytes]
        SingleHashAggregateStream[0] try_grow [bytes]
        SingleHashAggregateStream[0] grow [bytes]
        SingleHashAggregateStream[0] shrink [bytes]
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] shrink [bytes]
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] shrink [bytes]
        SingleHashAggregateStream[0] unregister
        => Ok(768 rows in 16 batches)
        ");
    }
    Ok(())
}

/// Final and Single with temporary files disabled: the refusal is returned as
/// an error.
#[tokio::test]
async fn without_spilling_returns_refusal() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let run = run_final_and_single(|mode| Case {
        memory_limit: 6_000,
        spill_enabled: false,
        ..case(mode, &["a"], false, hash_input_repeated())
    })
    .await?;
    assert_eq!(run.spill_count(), 0);
    assert!(run.snapshot.contains("temporary files are not enabled"));
    assert_snapshot!(run.snapshot, @r"
    FinalHashAggregateStream[0] register can_spill=false
    FinalHashAggregateStream[0] try_grow [bytes]
    FinalHashAggregateStream[0] try_grow [bytes] -> refused
    FinalHashAggregateStream[0] shrink [bytes]
    FinalHashAggregateStream[0] unregister
    => Err(Final hash aggregate cannot spill because temporary files are not enabled in the DiskManager
    caused by
    Resources exhausted: Failed to allocate additional [bytes] for FinalHashAggregateStream[0] with [bytes] already allocated for this reservation - [bytes] remain available for the total memory pool: greedy(used: [bytes], pool_size: [bytes]))
    ");
    Ok(())
}

/// Upstream: the table fits, but growing the reservation to the materialized
/// output is refused. In the fork the Final stream reserves a batch's bytes
/// before merging it and the growth of its next batch ahead, so the table of
/// 256 padded states does not fit in the first place: it spills by partition
/// and the output comes from the aggregations of the spilled partitions. The
/// Single aggregation, which runs in the Final hash stream, does the same once
/// its table of rows becomes a table of states; without temporary files the
/// refusal is an error. Partial and PartialReduce ignore the refused output
/// (and retry on every batch).
///
/// Built-in aggregates materialize at most a little more than their accounted
/// state (`string_agg` does, see #26701), so this uses [`PaddedOutputUdaf`],
/// whose output is far larger.
#[tokio::test]
async fn output_materialization_refused() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let padded = |mode| Case {
        agg: Agg::PaddedOutput,
        memory_limit: 50_000,
        ..case(mode, &["a"], false, vec![distinct_a(0, 256)])
    };

    let (run, single) = run_final_and_single_apart(padded).await?;
    assert!(run.spill_count() > 0);
    assert!(single.spill_count() > 0);
    if hashes_spread() {
        assert_snapshot!(run.snapshot, @"
        FinalHashAggregateStream[0] register can_spill=true
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes]
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] try_grow [bytes] -> refused
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] shrink [bytes]
        FinalHashAggregateStream[0] unregister
        => Ok(256 rows in 16 batches)
        ");
        assert_snapshot!(single.snapshot, @"
        SingleHashAggregateStream[0] register can_spill=true
        SingleHashAggregateStream[0] try_grow [bytes]
        SingleHashAggregateStream[0] grow [bytes]
        SingleHashAggregateStream[0] try_grow [bytes] -> refused
        SingleHashAggregateStream[0] grow [bytes]
        SingleHashAggregateStream[0] shrink [bytes]
        SingleHashAggregateStream[0] shrink [bytes]
        SingleHashAggregateStream[0] unregister
        => Ok(256 rows in 16 batches)
        ");
    }

    let run = Case {
        spill_enabled: false,
        ..padded(AggregateMode::Final)
    }
    .run()
    .await?;
    assert_eq!(run.spill_count(), 0);
    assert_snapshot!(run.snapshot, @"
    FinalHashAggregateStream[0] register can_spill=false
    FinalHashAggregateStream[0] try_grow [bytes]
    FinalHashAggregateStream[0] try_grow [bytes]
    FinalHashAggregateStream[0] try_grow [bytes] -> refused
    FinalHashAggregateStream[0] grow [bytes]
    FinalHashAggregateStream[0] shrink [bytes]
    FinalHashAggregateStream[0] unregister
    => Ok(256 rows in 4 batches)
    ");

    // The fork's Partial stream reserves the growth of its next batch ahead: refused, it
    // emits its groups early, all at once.
    let run = padded(AggregateMode::Partial).run().await?;
    assert_eq!(run.metric("early_emit_count"), 1);
    assert_eq!(run.output_batch_rows, vec![256]);
    assert_snapshot!(run.snapshot, @"
    PartialHashAggregateStream[0] register can_spill=true
    PartialHashAggregateStream[0] try_grow [bytes]
    PartialHashAggregateStream[0] try_grow [bytes] -> refused
    PartialHashAggregateStream[0] shrink [bytes]
    PartialHashAggregateStream[0] shrink [bytes]
    PartialHashAggregateStream[0] unregister
    => Ok(256 rows in 1 batches)
    ");

    let run = padded(AggregateMode::PartialReduce).run().await?;
    assert_eq!(run.metric("early_emit_count"), 0);
    assert_eq!(run.output_batch_rows, vec![64; 4]);
    assert_snapshot!(run.snapshot, @"
    PartialReduceHashAggregateStream[0] register can_spill=true
    PartialReduceHashAggregateStream[0] try_grow [bytes]
    PartialReduceHashAggregateStream[0] try_grow [bytes]
    PartialReduceHashAggregateStream[0] try_grow [bytes] -> refused
    PartialReduceHashAggregateStream[0] try_grow [bytes] -> refused
    PartialReduceHashAggregateStream[0] try_grow [bytes] -> refused
    PartialReduceHashAggregateStream[0] shrink [bytes]
    PartialReduceHashAggregateStream[0] unregister
    => Ok(256 rows in 4 batches)
    ");
    Ok(())
}

// ---------------------------------------------------------------------------
// Clustered streams: GROUP BY a, b over input sorted by a
// (GroupClusteringMode::Partial), and GROUP BY a (GroupClusteringMode::Full)
// ---------------------------------------------------------------------------

fn clustered(mode: AggregateMode, memory_limit: usize) -> Case {
    Case {
        memory_limit,
        ..case(mode, &["a", "b"], true, clustered_partial_input())
    }
}

/// ClusteredPartial: the table does not fit with the completed groups. The
/// fork's stream emits the table's states on the refusal and, holding them
/// while it slices them, emits them in batches of the batch size (upstream
/// emits the completed groups whole).
#[tokio::test]
async fn clustered_partial_emits_completed_groups_on_refusal() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let run = clustered(AggregateMode::Partial, 32_000).run().await?;
    assert_eq!(run.clustering, GroupClusteringMode::Partial(vec![0]));
    assert_eq!(run.max_output_rows(), 64);
    assert_snapshot!(run.snapshot, @"
    ClusteredPartialAggregateStream[0] register can_spill=true
    ClusteredPartialAggregateStream[0] try_grow [bytes]
    ClusteredPartialAggregateStream[0] try_grow [bytes]
    ClusteredPartialAggregateStream[0] try_grow [bytes] -> refused
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] try_grow [bytes]
    ClusteredPartialAggregateStream[0] try_grow [bytes] -> refused
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] unregister
    => Ok(1024 rows in 16 batches)
    ");
    Ok(())
}

/// ClusteredFinal and ClusteredSingle: completed groups held while sliced. In
/// the fork both limits refuse the table's growth, which spills sorted runs
/// that are merged and replayed (upstream holds the groups under the higher
/// limit and emits them whole under the lower one).
#[tokio::test]
async fn clustered_completed_groups() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let run = run_final_and_single(|mode| clustered(mode, 39_000)).await?;
    assert_eq!(run.clustering, GroupClusteringMode::Partial(vec![0]));
    assert_eq!(run.spill_count(), 2);
    assert_eq!(run.max_output_rows(), 64);
    assert_snapshot!(run.snapshot, @"
    ClusteredFinalAggregateStream[0] register can_spill=true
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] unregister
    => Ok(1024 rows in 17 batches)
    ");

    let run = run_final_and_single(|mode| clustered(mode, 34_000)).await?;
    assert_eq!(run.spill_count(), 2);
    assert_eq!(run.max_output_rows(), 64);
    assert_snapshot!(run.snapshot, @"
    ClusteredFinalAggregateStream[0] register can_spill=true
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] unregister
    => Ok(1024 rows in 17 batches)
    ");
    Ok(())
}

/// ClusteredFinal and ClusteredSingle: one long run of `a = 0` overflows the
/// table, which spills; the spills are then merged and replayed. The fork's
/// streams spill more often, and count what a refusal cannot free.
#[tokio::test]
async fn clustered_spills_then_replays() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let run = run_final_and_single(|mode| Case {
        batch_size: 256,
        memory_limit: 34_000,
        ..case(mode, &["a", "b"], true, clustered_partial_input_long_run())
    })
    .await?;
    assert_eq!(run.clustering, GroupClusteringMode::Partial(vec![0]));
    assert_eq!(run.spill_count(), 7);
    assert_snapshot!(run.snapshot, @"
    ClusteredFinalAggregateStream[0] register can_spill=true
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] unregister
    => Ok(832 rows in 18 batches)
    ");
    Ok(())
}

/// Full clustering: a limit too small for even one group. None of the streams
/// spills under full clustering and the one group never completes. In the
/// fork every clustered stream counts a table of only its open group rather
/// than failing (refusals that cannot free memory are counted, #52), where
/// upstream returns the refusal (#26628).
#[tokio::test]
async fn full_clustering_refusal_of_one_group() -> Result<()> {
    let _bound = hide_byte_counts().bind_to_scope();
    let one_group = |mode| Case {
        memory_limit: 3_600,
        ..case(mode, &["a"], true, vec![vec![(0, 0); 64]])
    };

    let run = one_group(AggregateMode::Partial).run().await?;
    assert_eq!(run.clustering, GroupClusteringMode::Full);
    assert_snapshot!(run.snapshot, @"
    ClusteredPartialAggregateStream[0] register can_spill=false
    ClusteredPartialAggregateStream[0] try_grow [bytes]
    ClusteredPartialAggregateStream[0] try_grow [bytes] -> refused
    ClusteredPartialAggregateStream[0] grow [bytes]
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] shrink [bytes]
    ClusteredPartialAggregateStream[0] unregister
    => Ok(1 rows in 1 batches)
    ");

    let run = one_group(AggregateMode::Final).run().await?;
    assert_eq!(run.clustering, GroupClusteringMode::Full);
    assert_snapshot!(run.snapshot, @"
    ClusteredFinalAggregateStream[0] register can_spill=true
    ClusteredFinalAggregateStream[0] try_grow [bytes]
    ClusteredFinalAggregateStream[0] try_grow [bytes] -> refused
    ClusteredFinalAggregateStream[0] grow [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] shrink [bytes]
    ClusteredFinalAggregateStream[0] unregister
    => Ok(1 rows in 1 batches)
    ");

    let run = one_group(AggregateMode::Single).run().await?;
    assert_eq!(run.clustering, GroupClusteringMode::Full);
    assert_snapshot!(run.snapshot, @"
    ClusteredSingleAggregateStream[0] register can_spill=false
    ClusteredSingleAggregateStream[0] try_grow [bytes]
    ClusteredSingleAggregateStream[0] try_grow [bytes] -> refused
    ClusteredSingleAggregateStream[0] grow [bytes]
    ClusteredSingleAggregateStream[0] shrink [bytes]
    ClusteredSingleAggregateStream[0] shrink [bytes]
    ClusteredSingleAggregateStream[0] unregister
    => Ok(1 rows in 1 batches)
    ");
    Ok(())
}

// ---------------------------------------------------------------------------
// Spill headroom
// ---------------------------------------------------------------------------

/// A clustered stream that can spill reserves one `u32` sort index per group on
/// top of its table. Comparing runs with temporary files enabled and disabled
/// cancels out the table, so this byte count is exact on every target. The
/// fork's hash streams spill by partition, which sorts nothing: they reserve the
/// growth of their next batch ahead instead, only when they can spill.
#[tokio::test]
async fn spill_headroom_is_one_sort_index_per_group() -> Result<()> {
    let hash = |mode, spill_enabled| Case {
        spill_enabled,
        ..case(mode, &["a"], false, vec![distinct_a(0, 256)])
    };
    let clustered = |mode, spill_enabled| Case {
        spill_enabled,
        ..case(mode, &["a", "b"], true, vec![one_a(0, 0, 256)])
    };
    for (mode, clustered_input) in [
        (AggregateMode::Final, false),
        (AggregateMode::Single, false),
        (AggregateMode::Final, true),
        (AggregateMode::Single, true),
    ] {
        let input = |spill_enabled| {
            if clustered_input {
                clustered(mode, spill_enabled)
            } else {
                hash(mode, spill_enabled)
            }
        };
        let spillable = input(true).run().await?;
        let unspillable = input(false).run().await?;
        let expected_clustering = if clustered_input {
            GroupClusteringMode::Partial(vec![0])
        } else {
            GroupClusteringMode::None
        };
        assert_eq!(spillable.clustering, expected_clustering);
        if clustered_input {
            assert_eq!(
                spillable.peak - unspillable.peak,
                256 * size_of::<u32>(),
                "{mode:?}, clustered: {clustered_input}"
            );
        } else {
            // Spilling partitions sorts nothing: the stream reserves the growth of its
            // next batch ahead instead, which it reserves only when it can spill.
            assert!(
                spillable.peak > unspillable.peak,
                "{mode:?}, clustered: {clustered_input}"
            );
        }
    }
    Ok(())
}
