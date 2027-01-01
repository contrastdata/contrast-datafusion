// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Fused aggregation against the plan's own operators: the same plan over the same input
//! must give the same groups in the same output partitions, fused or not.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{
    Array, ArrayRef, Date32Array, Decimal128Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, RecordBatch, StringArray, StringViewArray,
    TimestampMicrosecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::instant::Instant;
use datafusion_common::test_util::batches_to_sort_string;
use datafusion_common::{
    DataFusionError, Result, exec_datafusion_err, internal_datafusion_err,
};
use datafusion_execution::TaskContext;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::memory_pool::FairSpillPool;
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_functions_aggregate::average::avg_udaf;
use datafusion_functions_aggregate::count::count_udaf;
use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
use datafusion_physical_expr::expressions::{Column, cast, col, lit};
use datafusion_physical_expr::{Partitioning, PhysicalExpr};
use futures::FutureExt;
use futures::future::try_join_all;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::{OWN_FIRST_ROWS, Preagg, STRINGS_STAY_FUSED_OUTPUTS, Tuning};
use crate::ExecutionPlan;
use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use crate::common::collect;
use crate::repartition::{REPARTITION_RANDOM_STATE, RepartitionExec};
use crate::test::exec::{BlockingExec, MockExec, assert_strong_count_converges_to_zero};
use crate::test::{TestMemoryExec, assert_is_pending};

const FUSED: &str = "datafusion.execution.fused_aggregation";

/// The value columns of every input, after its key columns.
fn value_fields(nullable: bool) -> Vec<Field> {
    [
        ("v_i8", DataType::Int8),
        ("v_i16", DataType::Int16),
        ("v_i32", DataType::Int32),
        ("v_i64", DataType::Int64),
        ("v_u8", DataType::UInt8),
        ("v_u16", DataType::UInt16),
        ("v_u32", DataType::UInt32),
        ("v_u64", DataType::UInt64),
        ("v_f32", DataType::Float32),
        ("v_f64", DataType::Float64),
        ("v_date", DataType::Date32),
        ("v_ts", DataType::Timestamp(TimeUnit::Microsecond, None)),
    ]
    .into_iter()
    .map(|(name, data_type)| Field::new(name, data_type, nullable))
    .collect()
}

/// How the values of a column are spread.
#[derive(Debug, Clone, Copy)]
enum Spread {
    /// A handful of values.
    Few,
    /// About a thousand.
    Some,
    /// Nearly all different.
    Many,
    /// The same value over a run of rows.
    Runs,
    /// The least and the greatest of each width.
    Edges,
}

const EDGES: [u64; 12] = [
    0,
    1,
    u64::MAX,
    1 << 63,
    (1 << 63) - 1,
    0x7f,
    0x80,
    0x7fff,
    0x8000,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
];

/// `rows` values: each column type makes its own values of their bits.
fn spread(rng: &mut StdRng, spread: Spread, rows: usize) -> Vec<u64> {
    let pool = |rng: &mut StdRng, n: usize| -> Vec<u64> {
        (0..n).map(|_| rng.random()).collect()
    };
    match spread {
        Spread::Few => {
            let n = rng.random_range(1..=6);
            let pool = pool(rng, n);
            (0..rows).map(|_| pool[rng.random_range(0..n)]).collect()
        }
        Spread::Some => {
            let pool = pool(rng, 1000);
            (0..rows).map(|_| pool[rng.random_range(0..1000)]).collect()
        }
        Spread::Many => pool(rng, rows),
        Spread::Runs => {
            let mut value: u64 = rng.random();
            let turn = rng.random_range(2..200);
            (0..rows)
                .map(|_| {
                    if rng.random_range(0..turn) == 0 {
                        value = rng.random();
                    }
                    value
                })
                .collect()
        }
        Spread::Edges => (0..rows)
            .map(|_| EDGES[rng.random_range(0..EDGES.len())])
            .collect(),
    }
}

fn any_spread(rng: &mut StdRng) -> Spread {
    match rng.random_range(0..10) {
        0..=2 => Spread::Few,
        3..=4 => Spread::Some,
        5..=6 => Spread::Many,
        7..=8 => Spread::Runs,
        _ => Spread::Edges,
    }
}

/// The column of `data_type` whose values are made of `bits`.
///
/// Floats are whole and small, so that their sums are the same in any order, or not
/// finite, which a sum is whatever its order.
fn column(data_type: &DataType, bits: &[u64], nulls: &[bool]) -> ArrayRef {
    macro_rules! make {
        ($array:ty, $value:expr) => {
            Arc::new(
                bits.iter()
                    .zip(nulls)
                    .map(|(bits, null)| (!null).then(|| $value(*bits)))
                    .collect::<$array>(),
            ) as ArrayRef
        };
    }
    // Strings a key holds whole, of up to 12 bytes, and longer ones, many of the same
    // length and first bytes.
    let text = |bits: u64| match bits % 10 {
        0 => String::new(),
        1 => format!("\0{:x}", bits % 4096),
        2 => format!("🌲{:x}", bits % 4096),
        3 => format!("{:x}", bits % 4096),
        4 => format!("{:08}", bits % 100_000),
        5 => format!("{:012}", bits % 100_000),
        6 => format!("{:013}", bits % 100_000),
        _ => format!("{bits:020}-{bits:x}"),
    };
    match data_type {
        DataType::Int8 => make!(Int8Array, |v| v as i8),
        DataType::Int16 => make!(Int16Array, |v| v as i16),
        DataType::Int32 => make!(Int32Array, |v| v as i32),
        DataType::Int64 => make!(Int64Array, |v| v as i64),
        DataType::UInt8 => make!(UInt8Array, |v| v as u8),
        DataType::UInt16 => make!(UInt16Array, |v| v as u16),
        DataType::UInt32 => make!(UInt32Array, |v| v as u32),
        DataType::UInt64 => make!(UInt64Array, |v| v),
        DataType::Date32 => make!(Date32Array, |v| v as i32),
        DataType::Timestamp(_, _) => make!(TimestampMicrosecondArray, |v| v as i64),
        DataType::Float32 => {
            make!(Float32Array, |v: u64| ((v >> 8) % 2001) as f32 - 1000.0)
        }
        DataType::Float64 => make!(Float64Array, |v: u64| match v % 211 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            _ => ((v >> 8) % 2_000_001) as f64 - 1e6,
        }),
        DataType::Utf8 => make!(StringArray, text),
        DataType::LargeUtf8 => make!(arrow::array::LargeStringArray, text),
        DataType::Utf8View => make!(StringViewArray, text),
        other => unreachable!("no column of {other}"),
    }
}

fn key_type(rng: &mut StdRng) -> DataType {
    match rng.random_range(0..40) {
        0..=3 => DataType::Int8,
        4..=7 => DataType::Int16,
        8..=13 => DataType::Int32,
        14..=19 => DataType::Int64,
        20..=21 => DataType::UInt8,
        22..=23 => DataType::UInt16,
        24..=26 => DataType::UInt32,
        27..=29 => DataType::UInt64,
        30..=31 => DataType::Date32,
        32..=33 => DataType::Timestamp(TimeUnit::Microsecond, None),
        34..=35 => DataType::Utf8,
        36..=37 => DataType::Utf8View,
        // Not a key of a fused aggregation.
        _ => DataType::Float64,
    }
}

/// One random aggregation and its input.
struct Case {
    schema: SchemaRef,
    keys: usize,
    /// The input partitions.
    partitions: Vec<Vec<RecordBatch>>,
    /// What each aggregate is, to say so when a case fails.
    names: Vec<String>,
    aggregates: Vec<Arc<AggregateFunctionExpr>>,
    /// The key columns the exchange hashes.
    hashed: Vec<usize>,
    outputs: usize,
    batch_size: usize,
    tuning: Tuning,
    /// The bytes of the memory pool of the fused run, if it has a limit.
    memory: Option<usize>,
    rows: usize,
}

impl std::fmt::Debug for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let keys = self.schema.fields()[..self.keys]
            .iter()
            .map(|field| {
                let null = if field.is_nullable() { "?" } else { "" };
                format!("{}{null}", field.data_type())
            })
            .collect::<Vec<_>>();
        f.debug_struct("Case")
            .field("rows", &self.rows)
            .field("keys", &keys)
            .field("aggregates", &self.names)
            .field("hashed", &self.hashed)
            .field(
                "input",
                &self.partitions.iter().map(Vec::len).collect::<Vec<_>>(),
            )
            .field("outputs", &self.outputs)
            .field("batch_size", &self.batch_size)
            .field("tuning", &self.tuning)
            .field("memory", &self.memory)
            .finish()
    }
}

fn aggregate(
    rng: &mut StdRng,
    schema: &SchemaRef,
    keys: usize,
    alias: &str,
) -> Result<(String, Arc<AggregateFunctionExpr>)> {
    let pick = |rng: &mut StdRng, names: &[&str]| -> Result<Arc<dyn PhysicalExpr>> {
        col(names[rng.random_range(0..names.len())], schema)
    };
    let (function, argument) = match rng.random_range(0..17) {
        0 => (count_udaf(), lit(1i64)),
        1 => {
            // Any column, a key too.
            let index = rng.random_range(0..schema.fields().len());
            let column = Column::new(schema.field(index).name(), index);
            (count_udaf(), Arc::new(column) as _)
        }
        2 => (sum_udaf(), pick(rng, &["v_i64"])?),
        3 | 4 => {
            let narrow = pick(rng, &["v_i8", "v_i16", "v_i32"])?;
            (sum_udaf(), cast(narrow, schema, DataType::Int64)?)
        }
        5 => (sum_udaf(), pick(rng, &["v_u64"])?),
        6 => {
            let narrow = pick(rng, &["v_u8", "v_u16", "v_u32"])?;
            (sum_udaf(), cast(narrow, schema, DataType::UInt64)?)
        }
        7 => (sum_udaf(), pick(rng, &["v_f64"])?),
        8 => {
            let narrow = pick(rng, &["v_f32", "v_i16", "v_i32", "v_u32"])?;
            (sum_udaf(), cast(narrow, schema, DataType::Float64)?)
        }
        9 => (avg_udaf(), pick(rng, &["v_f64"])?),
        10 | 11 => {
            let narrow = pick(rng, &["v_f32", "v_i8", "v_i16", "v_i32", "v_u32"])?;
            (avg_udaf(), cast(narrow, schema, DataType::Float64)?)
        }
        12..=15 => {
            let function = if rng.random() { min_udaf() } else { max_udaf() };
            let names = [
                "v_i8", "v_i16", "v_i32", "v_i64", "v_u8", "v_u16", "v_u32", "v_u64",
                "v_date", "v_ts",
            ];
            (function, pick(rng, &names)?)
        }
        _ => {
            // Not an aggregate of a fused aggregation, unless it is of an integer key.
            let function = if rng.random() { min_udaf() } else { max_udaf() };
            if rng.random() {
                (function, pick(rng, &["v_f32", "v_f64"])?)
            } else {
                let index = rng.random_range(0..keys);
                let column = Column::new(schema.field(index).name(), index);
                (function, Arc::new(column) as _)
            }
        }
    };
    let name = format!("{}({argument})", function.name());
    let aggregate = AggregateExprBuilder::new(function, vec![argument])
        .schema(Arc::clone(schema))
        .alias(alias)
        .build()?;
    Ok((name, Arc::new(aggregate)))
}

fn tuning(rng: &mut StdRng, rows: usize) -> Tuning {
    if rng.random_range(0..5) == 0 {
        return Tuning {
            strings: rng.random(),
            ..Default::default()
        };
    }
    let of =
        |rng: &mut StdRng, values: &[usize]| values[rng.random_range(0..values.len())];
    Tuning {
        partition_bits: of(rng, &[0, 2, 5, 8, 8, 11]) as u32,
        local_bytes: of(rng, &[1, 4 << 10, 64 << 10, 64 << 10]),
        own: rng.random_range(0..4) != 0,
        remembers: rng.random(),
        priors: rng.random(),
        preagg: match rng.random_range(0..4) {
            0 => Preagg::Always,
            1 => Preagg::Never,
            _ => Preagg::Auto,
        },
        probe_rows: of(rng, &[1, 64, 1024, 1 << 16]),
        min_hit_inverse: of(rng, &[1, 2, 8, 1000]),
        final_slots: of(rng, &[1, 1 << 12, 1 << 16]),
        strings: rng.random_range(0..4) != 0,
        null_keys: true,
        raw: rng.random_range(0..4) != 0,
        split_rows: of(rng, &[0, 1, 50, 1000, 16 << 10]),
        replay_bytes: of(rng, &[128 << 10, 1 << 20, 64 << 20]),
        compact: rng.random_range(0..4) != 0,
        fallback_after_rows: match rng.random_range(0..5) {
            0 => 0,
            1 => rng.random_range(0..=rows),
            _ => usize::MAX,
        },
        go_on_groups: [0, 16, 256][rows % 3],
        recur_bytes: Tuning::default().recur_bytes,
    }
}

fn case(seed: u64) -> Result<Case> {
    let rng = &mut StdRng::seed_from_u64(seed);
    let rows = match rng.random_range(0..10) {
        0 => rng.random_range(0..10),
        1..=6 => rng.random_range(0..3000),
        _ => rng.random_range(0..40_000),
    };

    let keys = match rng.random_range(0..10) {
        0..=4 => 1,
        5..=7 => 2,
        8 => 3,
        _ => rng.random_range(4..=6),
    };
    let mut fields = vec![];
    for i in 0..keys {
        fields.push(Field::new(format!("k{i}"), key_type(rng), rng.random()));
    }
    fields.extend(value_fields(rng.random_range(0..4) != 0));
    let schema = Arc::new(Schema::new(fields));

    let columns = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            // More keys, fewer values of each, or every row is a group of its own.
            let spread = if i < keys && keys > 2 && rng.random() {
                Spread::Few
            } else {
                any_spread(rng)
            };
            let bits = self::spread(rng, spread, rows);
            let null = match (field.is_nullable(), rng.random_range(0..4)) {
                (false, _) | (true, 0) => 0.0,
                (true, 1) => 0.5,
                (true, _) => 0.05,
            };
            let nulls = (0..rows).map(|_| rng.random_bool(null)).collect::<Vec<_>>();
            column(field.data_type(), &bits, &nulls)
        })
        .collect::<Vec<_>>();
    let all = RecordBatch::try_new(Arc::clone(&schema), columns)?;

    // Batches of any size, some empty, to input partitions of which some may be empty.
    let mut partitions = vec![vec![]; rng.random_range(1..=5)];
    let most = [1, 10, 500, 5000][rng.random_range(0..4)].max(rows / 200);
    let mut from = 0;
    while from < rows {
        let len = rng.random_range(0..=most).min(rows - from);
        let partition = rng.random_range(0..partitions.len());
        partitions[partition].push(all.slice(from, len));
        from += len;
    }

    let (names, aggregates) = (0..rng.random_range(1..=5))
        .map(|i| aggregate(rng, &schema, keys, &format!("a{i}")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();

    // An exchange may hash some of the keys only.
    let mut hashed = (0..keys).collect::<Vec<_>>();
    if keys > 1 && rng.random_range(0..4) == 0 {
        hashed.retain(|_| rng.random());
        if hashed.is_empty() {
            hashed.push(rng.random_range(0..keys));
        }
    }

    let mut case = Case {
        schema,
        keys,
        partitions,
        names,
        aggregates,
        hashed,
        outputs: [1, 2, 3, 4, 7, 8, 16][rng.random_range(0..7)],
        batch_size: [3, 64, 1024, 8192][rng.random_range(0..4)],
        tuning: tuning(rng, rows),
        memory: (rng.random_range(0..6) == 0)
            .then(|| [64 << 10, 1 << 20, 8 << 20][rng.random_range(0..3)]),
        rows,
    };
    // Drawn last, so that the cases of the seeds are what they were before these were.
    case.tuning.null_keys = rng.random_range(0..4) != 0;
    Ok(case)
}

/// partial aggregation, hash exchange, final aggregation: the plan a fused aggregation runs.
fn plan_over(
    input: Arc<dyn ExecutionPlan>,
    keys: usize,
    aggregates: &[Arc<AggregateFunctionExpr>],
    hashed: &[usize],
    outputs: usize,
) -> Result<Arc<AggregateExec>> {
    filtered_plan(
        input,
        keys,
        aggregates,
        hashed,
        outputs,
        vec![None; aggregates.len()],
    )
}

fn filtered_plan(
    input: Arc<dyn ExecutionPlan>,
    keys: usize,
    aggregates: &[Arc<AggregateFunctionExpr>],
    hashed: &[usize],
    outputs: usize,
    filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
) -> Result<Arc<AggregateExec>> {
    let schema = input.schema();
    let group_by = PhysicalGroupBy::new_single(
        (0..keys)
            .map(|i| {
                let name = schema.field(i).name();
                Ok((col(name, &schema)?, name.clone()))
            })
            .collect::<Result<_>>()?,
    );
    let partial = Arc::new(AggregateExec::try_new(
        AggregateMode::Partial,
        group_by.clone(),
        aggregates.to_vec(),
        filters.clone(),
        input,
        Arc::clone(&schema),
    )?);
    let hash = hashed
        .iter()
        .map(|&i| Arc::new(Column::new(schema.field(i).name(), i)) as _)
        .collect();
    let exchange = Arc::new(RepartitionExec::try_new(
        partial,
        Partitioning::Hash(hash, outputs),
    )?);
    Ok(Arc::new(AggregateExec::try_new(
        AggregateMode::FinalPartitioned,
        group_by.as_final(),
        aggregates.to_vec(),
        filters,
        exchange,
        schema,
    )?))
}

impl Case {
    fn plan(&self) -> Result<Arc<AggregateExec>> {
        let input = TestMemoryExec::try_new_exec(
            &self.partitions,
            Arc::clone(&self.schema),
            None,
        )?;
        plan_over(
            input,
            self.keys,
            &self.aggregates,
            &self.hashed,
            self.outputs,
        )
    }
}

/// The final aggregation of `plan` over what its exchange gives, as where the partial
/// aggregations ran in other processes.
async fn elsewhere(
    plan: &AggregateExec,
    batch_size: usize,
) -> Result<Arc<AggregateExec>> {
    let exchange = plan.input();
    let context = context(session(batch_size, None));
    let streams = (0..exchange
        .properties()
        .output_partitioning()
        .partition_count())
        .map(|partition| exchange.execute(partition, Arc::clone(&context)))
        .collect::<Result<Vec<_>>>()?;
    let states = try_join_all(streams.into_iter().map(collect)).await?;
    final_over(plan, &states)
}

/// `plan`, a final aggregation, over the partitions `states`.
fn final_over(
    plan: &AggregateExec,
    states: &[Vec<RecordBatch>],
) -> Result<Arc<AggregateExec>> {
    let input = TestMemoryExec::try_new_exec(states, plan.input().schema(), None)?;
    Ok(Arc::new(AggregateExec::try_new(
        AggregateMode::FinalPartitioned,
        Arc::clone(plan.group_by()),
        plan.aggr_expr().to_vec(),
        plan.filter_expr().to_vec(),
        input,
        plan.input_schema(),
    )?))
}

/// `plan` as if it had not run.
fn again(plan: &Arc<AggregateExec>) -> Result<Arc<AggregateExec>> {
    let plan = crate::execution_plan::reset_plan_states(Arc::clone(plan) as _)?;
    plan.downcast_ref::<AggregateExec>()
        .map(|plan| Arc::new(plan.clone()))
        .ok_or_else(|| internal_datafusion_err!("not an aggregation"))
}

/// Whether a partition of `plan`, a final aggregation, went on as a fused one.
fn went_on(plan: &AggregateExec) -> bool {
    plan.metrics()
        .is_some_and(|metrics| metrics.sum_by_name("fused_fallbacks").is_some())
}

/// A session that runs fused aggregations tuned by `tuning`, or with none the plan's own
/// operators.
fn session(batch_size: usize, tuning: Option<&Tuning>) -> SessionConfig {
    let mut config = SessionConfig::new().with_batch_size(batch_size);
    let Some(tuning) = tuning else {
        return config.set_bool(FUSED, false);
    };
    if tuning.probe_rows != Tuning::default().probe_rows {
        // The partial aggregation in which the tasks begin stops by the thresholds of
        // the session: here as soon as the table of phase 1 decides, so that few rows
        // see the tasks leave it.
        let execution = &mut config.options_mut().execution;
        execution.skip_partial_aggregation_probe_rows_threshold = tuning.probe_rows;
        execution.skip_partial_aggregation_probe_ratio_threshold =
            1.0 / tuning.min_hit_inverse as f64;
    }
    config
        .set_bool(FUSED, true)
        .with_extension(Arc::new(tuning.clone()))
}

fn context(config: SessionConfig) -> Arc<TaskContext> {
    Arc::new(TaskContext::default().with_session_config(config))
}

/// A context whose memory pool holds `memory` bytes.
fn limited(config: SessionConfig, memory: usize) -> Result<Arc<TaskContext>> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(FairSpillPool::new(memory)))
        .build_arc()?;
    Ok(Arc::new(
        TaskContext::default()
            .with_session_config(config)
            .with_runtime(runtime),
    ))
}

/// What a run of a plan gave.
struct Ran {
    /// The rows of each output partition, in order.
    partitions: Vec<String>,
    batches: Vec<Vec<RecordBatch>>,
    /// Whether the aggregation ran fused, and how many of its output partitions read the
    /// states of a fused aggregation that had handed over to the plan's own.
    fused: bool,
    fallbacks: usize,
}

/// Runs all the output partitions of `plan` at once.
async fn run(plan: &Arc<AggregateExec>, context: &Arc<TaskContext>) -> Result<Ran> {
    let outputs = plan.properties().output_partitioning().partition_count();
    let streams = (0..outputs)
        .map(|partition| plan.execute(partition, Arc::clone(context)))
        .collect::<Result<Vec<_>>>()?;
    let batches = try_join_all(streams.into_iter().map(collect)).await?;
    let mut partitions = vec![];
    for batches in &batches {
        for batch in batches {
            assert_eq!(batch.schema(), plan.schema());
            assert!(batch.num_rows() <= context.session_config().batch_size());
        }
        partitions.push(batches_to_sort_string(batches));
    }
    let fallbacks = plan
        .metrics()
        .and_then(|metrics| metrics.sum_by_name("fused_fallbacks"));
    Ok(Ran {
        partitions,
        batches,
        fused: fallbacks.is_some(),
        fallbacks: fallbacks.map_or(0, |fallbacks| fallbacks.as_usize()),
    })
}

/// How many of the cases `seeds` ran fused, how many of those handed over, and how many
/// had too little memory for the plan's own operators too. Each other, fused or not, must
/// give what the plan's own operators give with the option off.
async fn compare(seeds: std::ops::Range<u64>) -> Result<Compared> {
    let mut compared = Compared::default();
    for seed in seeds {
        let case = case(seed)?;
        let expected = run(&case.plan()?, &context(session(case.batch_size, None)))
            .await
            .map_err(|e| e.context(format!("seed {seed}, not fused: {case:?}")))?;
        assert!(!expected.fused, "seed {seed}: {case:?}");
        let config = session(case.batch_size, Some(&case.tuning));
        let fused_context = match case.memory {
            Some(memory) => limited(config, memory)?,
            None => context(config),
        };
        let plan = case.plan()?;
        let ran = match run(&plan, &fused_context).await {
            Ok(ran) => ran,
            Err(error) => {
                // With too little memory the plan's own operators fail too: a fused
                // aggregation may fail only where they do. A plan that did not run
                // fused failed as its own operators do, which with little memory is
                // not every time.
                let fused = plan
                    .metrics()
                    .is_some_and(|m| m.sum_by_name("fused_fallbacks").is_some());
                let own = match case.memory {
                    Some(memory) if fused => {
                        let context = limited(session(case.batch_size, None), memory)?;
                        run(&case.plan()?, &context).await.err()
                    }
                    _ => None,
                };
                assert!(
                    case.memory.is_some() && (!fused || own.is_some()),
                    "seed {seed}, only the fused run failed: {error}: {case:?}"
                );
                compared.out_of_memory += 1;
                continue;
            }
        };
        // Nothing stays reserved once the output has ended, though the plan lives on.
        assert_eq!(
            fused_context.memory_pool().reserved(),
            0,
            "seed {seed}: {case:?}"
        );
        let metrics = plan.metrics().unwrap();
        let rows = |name: &str| metrics.sum_by_name(name).map_or(0, |m| m.as_usize());
        let (own, input) = (rows("fused_own_rows"), rows("fused_input_rows"));
        drop(plan);
        for (partition, (ran, expected)) in
            ran.partitions.iter().zip(&expected.partitions).enumerate()
        {
            assert!(
                ran == expected,
                "seed {seed}, output partition {partition}: {case:?}\n\
                 fused:\n{ran}\nnot fused:\n{expected}"
            );
        }
        compared.fused += ran.fused as usize;
        compared.fallbacks += (ran.fallbacks > 0) as usize;
        compared.began_own += (own > 0) as usize;
        compared.left_own += (own > 0 && own < input) as usize;
    }
    Ok(compared)
}

/// How many of the cases compared went which way.
#[derive(Default)]
struct Compared {
    fused: usize,
    /// Those that handed over to the plan's own final aggregations.
    fallbacks: usize,
    out_of_memory: usize,
    /// Those whose tasks aggregated rows in the partial aggregation of the plan, and
    /// those of them that left it before the end of the input.
    began_own: usize,
    left_own: usize,
}

/// The seeds are split so that the tests run side by side.
macro_rules! fuzz {
    ($($name:ident: $seeds:expr,)*) => {$(
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn $name() -> Result<()> {
            let seeds: std::ops::Range<u64> = $seeds;
            let cases = seeds.clone().count();
            let compared = compare(seeds).await?;
            // The generator is of little use if few of its plans are ones that fuse.
            let fused = compared.fused;
            assert!(fused * 2 > cases, "{fused} of {cases} cases ran fused");
            assert!(compared.fallbacks > 0);
            // Nor if its tasks do not begin in the partial aggregation of the plan and
            // leave it, and do not stay in it either.
            assert!(compared.left_own > 0);
            assert!(compared.began_own > compared.left_own);
            Ok(())
        }
    )*};
}

fuzz! {
    fuzz_0: 0..100,
    fuzz_1: 100..200,
    fuzz_2: 200..300,
    fuzz_3: 300..400,
}

/// A long run over other seeds: `FUSED_FUZZ_SEEDS=10000..20000 cargo test ... -- --ignored`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "runs for as long as it is asked to"]
async fn fuzz_seeds() -> Result<()> {
    let seeds = std::env::var("FUSED_FUZZ_SEEDS").unwrap_or_else(|_| "1000..3000".into());
    let (from, to) = seeds
        .split_once("..")
        .ok_or_else(|| internal_datafusion_err!("FUSED_FUZZ_SEEDS is FROM..TO"))?;
    let parse = |seed: &str| {
        seed.parse::<u64>()
            .map_err(|e| DataFusionError::External(Box::new(e)))
    };
    let compared = compare(parse(from)?..parse(to)?).await?;
    println!(
        "{} cases ran fused, {} handed over, {} ran out of memory; {} began in the \
         partial aggregation, {} of them left it",
        compared.fused,
        compared.fallbacks,
        compared.out_of_memory,
        compared.began_own,
        compared.left_own
    );
    Ok(())
}

/// Final aggregations whose partial ones ran elsewhere, or with `rows` single ones of the rows
/// that were exchanged instead, against those that never go on fused.
async fn compare_final(
    seeds: std::ops::Range<u64>,
    rows: bool,
) -> Result<(usize, usize, usize)> {
    let (mut fused, mut fallbacks, mut out_of_memory) = (0, 0, 0);
    for seed in seeds {
        let mut case = case(seed)?;
        // Without a map of the groups with null keys, none goes on fused.
        case.tuning.null_keys = true;
        let plan = if rows {
            let Some(once) = case.plan()?.over_exchanged_rows()? else {
                panic!("seed {seed} has no exchange of rows: {case:?}");
            };
            Arc::new(once)
        } else {
            elsewhere(case.plan()?.as_ref(), case.batch_size).await?
        };
        let expected = run(&plan, &context(session(case.batch_size, None))).await?;
        if rows {
            let twice =
                run(&case.plan()?, &context(session(case.batch_size, None))).await?;
            assert!(
                expected.partitions == twice.partitions,
                "seed {seed}: {case:?}"
            );
        }
        assert!(!went_on(&plan), "seed {seed}: {case:?}");
        let plan = again(&plan)?;
        let config = session(case.batch_size, Some(&case.tuning));
        let fused_context = match case.memory {
            Some(memory) => limited(config, memory)?,
            None => context(config),
        };
        let ran = match run(&plan, &fused_context).await {
            Ok(ran) => ran,
            Err(error) => {
                let own = match case.memory {
                    Some(memory) => {
                        let context = limited(session(case.batch_size, None), memory)?;
                        run(&again(&plan)?, &context).await.err()
                    }
                    None => None,
                };
                assert!(
                    !went_on(&plan) || own.is_some(),
                    "seed {seed}, only the fused run failed: {error}: {case:?}"
                );
                out_of_memory += 1;
                continue;
            }
        };
        assert_eq!(
            fused_context.memory_pool().reserved(),
            0,
            "seed {seed}: {case:?}"
        );
        for (partition, (ran, expected)) in
            ran.partitions.iter().zip(&expected.partitions).enumerate()
        {
            assert!(
                ran == expected,
                "seed {seed}, output partition {partition}: {case:?}\n\
                 fused:\n{ran}\nnot fused:\n{expected}"
            );
        }
        fused += usize::from(ran.fused);
        fallbacks += usize::from(ran.fallbacks > 0);
    }
    Ok((fused, fallbacks, out_of_memory))
}

macro_rules! fuzz_final {
    ($($name:ident: $seeds:expr, $rows:expr;)*) => {$(
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn $name() -> Result<()> {
            let seeds: std::ops::Range<u64> = $seeds;
            let cases = seeds.clone().count();
            let (fused, fallbacks, out_of_memory) = compare_final(seeds, $rows).await?;
            let went = format!(
                "{fused} of {cases} cases went on fused, {fallbacks} fell back, \
                 {out_of_memory} ran out of memory"
            );
            assert!(fused * 8 > cases && fallbacks > 0, "{went}");
            Ok(())
        }
    )*};
}

fuzz_final! {
    fuzz_final_0: 0..150, false;
    fuzz_final_1: 150..300, false;
    fuzz_exchanged_rows_0: 0..150, true;
    fuzz_exchanged_rows_1: 150..300, true;
}

/// `groups` groups of a key, counted by each of `producers` partial aggregations, each in its
/// own order, as one partition of a final aggregation.
fn counted_by(producers: u64, groups: u64) -> Result<Arc<AggregateExec>> {
    let plan = simple(1, 1)?.plan()?;
    let schema = plan.input().schema();
    let batches = (0..producers)
        .flat_map(|producer| {
            let order =
                (0..groups).map(move |i| (i * 7919 + producer * 104_729) % groups);
            order.collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .chunks(8192)
        .map(|keys| {
            let columns = schema
                .fields()
                .iter()
                .enumerate()
                .map(|(i, field)| {
                    let bits = match i {
                        0 => keys.to_vec(),
                        _ => vec![1; keys.len()],
                    };
                    column(field.data_type(), &bits, &vec![false; keys.len()])
                })
                .collect();
            Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
        })
        .collect::<Result<Vec<_>>>()?;
    final_over(&plan, &[batches])
}

/// A final aggregation goes on fused where its groups are many, and only there. Where the
/// states of a group turn out to be many too, it returns to a table of the groups.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn final_aggregations_go_on_fused_where_groups_are_many() -> Result<()> {
    let tuning = Tuning {
        recur_bytes: 1 << 20,
        ..Default::default()
    };
    for (producers, groups, fused, falls_back) in [
        (8, 20_000, false, false),
        (2, 500_009, true, false),
        (16, 200_003, true, true),
    ] {
        let plan = counted_by(producers, groups)?;
        let expected = run(&plan, &context(session(8192, None))).await?;
        let plan = again(&plan)?;
        let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
        let what = format!("{producers} producers of {groups} groups");
        assert_eq!(
            (ran.fused, ran.fallbacks > 0),
            (fused, falls_back),
            "{what}"
        );
        assert!(ran.partitions == expected.partitions, "{what}");
    }
    Ok(())
}

/// One aggregate of each kind, over the value columns of `schema`.
fn one_of_each(schema: &SchemaRef) -> Result<Vec<Arc<AggregateFunctionExpr>>> {
    let aggregate = |function, argument, alias| {
        AggregateExprBuilder::new(function, vec![argument])
            .schema(Arc::clone(schema))
            .alias(alias)
            .build()
            .map(Arc::new)
    };
    Ok(vec![
        aggregate(count_udaf(), lit(1i64), "rows")?,
        aggregate(count_udaf(), col("v_i32", schema)?, "count")?,
        aggregate(
            sum_udaf(),
            cast(col("v_i32", schema)?, schema, DataType::Int64)?,
            "sum",
        )?,
        aggregate(avg_udaf(), col("v_f64", schema)?, "avg")?,
        aggregate(min_udaf(), col("v_ts", schema)?, "min")?,
        aggregate(max_udaf(), col("v_u16", schema)?, "max")?,
    ])
}

/// Row-aligned filtered arguments must retain groups even if every filter
/// is false or null. The original partial table already applies the filters
/// to its states, so only the raw input may be masked.
#[tokio::test]
async fn fused_filtered_arguments() -> Result<()> {
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::binary;
    let case = simple(32_000, 1 << 40)?;
    let selected = binary(
        col("v_i32", &case.schema)?,
        Operator::Gt,
        lit(0i32),
        &case.schema,
    )?;
    let filters = vec![
        Some(Arc::clone(&selected)),
        Some(lit(false)),
        Some(Arc::clone(&selected)),
        Some(selected),
        None,
        Some(lit(false)),
    ];
    let make = || {
        let input = TestMemoryExec::try_new_exec(
            &case.partitions,
            Arc::clone(&case.schema),
            None,
        )?;
        filtered_plan(
            input,
            case.keys,
            &case.aggregates,
            &case.hashed,
            case.outputs,
            filters.clone(),
        )
    };
    let expected = run(&make()?, &context(session(1024, None))).await?;
    for (preagg, fallback_after_rows, memory) in [
        (Preagg::Auto, usize::MAX, None),
        (Preagg::Never, usize::MAX, None),
        (Preagg::Always, usize::MAX, None),
        (Preagg::Never, 2048, None),
        (Preagg::Never, usize::MAX, Some(1 << 20)),
    ] {
        let tuning = Tuning {
            preagg,
            fallback_after_rows,
            remembers: false,
            priors: false,
            ..Tuning::default()
        };
        let config = session(1024, Some(&tuning));
        let task = match memory {
            Some(bytes) => limited(config, bytes)?,
            None => context(config),
        };
        let plan = make()?;
        let ran = run(&plan, &task).await?;
        assert!(ran.fused);
        assert_eq!(ran.partitions, expected.partitions);
        if fallback_after_rows != usize::MAX {
            assert!(ran.fallbacks > 0);
        }
        if memory.is_some() {
            assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
        }
        assert_eq!(task.memory_pool().reserved(), 0);
    }
    Ok(())
}

/// The argument must never be evaluated on an excluded row. The
/// predicate can be null, in which case the row also contributes nothing.
#[tokio::test]
async fn fused_filter_guards_argument() -> Result<()> {
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::binary;
    let case = simple(8192, 64)?;
    let schema = &case.schema;
    let denominator = binary(col("v_i64", schema)?, Operator::Modulo, lit(2i64), schema)?;
    let predicate = binary(Arc::clone(&denominator), Operator::NotEq, lit(0i64), schema)?;
    let value = binary(lit(1i64), Operator::Divide, denominator, schema)?;
    let sum = AggregateExprBuilder::new(sum_udaf(), vec![value])
        .schema(Arc::clone(schema))
        .alias("sum")
        .build()?;
    let make = || {
        let input =
            TestMemoryExec::try_new_exec(&case.partitions, Arc::clone(schema), None)?;
        filtered_plan(
            input,
            case.keys,
            &[Arc::new(sum.clone())],
            &case.hashed,
            case.outputs,
            vec![Some(Arc::clone(&predicate))],
        )
    };
    let expected = run(&make()?, &context(session(1024, None))).await?;
    let tuning = Tuning {
        preagg: Preagg::Never,
        priors: false,
        ..Tuning::default()
    };
    let ran = run(&make()?, &context(session(1024, Some(&tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(ran.partitions, expected.partitions);
    Ok(())
}

#[test]
fn fused_filters_require_evidence_of_many_groups() -> Result<()> {
    use crate::test::exec::StatisticsExec;
    use datafusion_common::stats::Precision;
    use datafusion_common::{ColumnStatistics, Statistics};
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
            .schema(Arc::clone(&schema))
            .alias("n")
            .build()?,
    );
    let task = context(session(8192, Some(&Tuning::default())));
    for (groups, filtered) in [
        (None, false),
        (Some(10), false),
        (Some(150_000), false),
        (Some(3_000_000), true),
        (Some(6_000_000), true),
    ] {
        let statistics = Statistics {
            num_rows: Precision::Inexact(6_000_000),
            total_byte_size: Precision::Absent,
            column_statistics: vec![ColumnStatistics {
                distinct_count: groups.map_or(Precision::Absent, Precision::Inexact),
                ..ColumnStatistics::new_unknown()
            }],
        };
        let input = Arc::new(StatisticsExec::new(statistics, schema.as_ref().clone()));
        for filter in [None, Some(lit(true))] {
            let expected = filter.is_none() || filtered;
            let plan = filtered_plan(
                Arc::clone(&input) as _,
                1,
                std::slice::from_ref(&count),
                &[0],
                2,
                vec![filter],
            )?;
            let fused = super::try_plan(&plan, &task);
            assert_eq!(fused.is_some(), expected, "{groups:?}");
            if let Some(plan) = fused {
                assert_eq!(plan.tuning.compact, groups != Some(6_000_000), "{groups:?}");
            }
        }
    }
    Ok(())
}

/// Two keys, one of them null at times, and one aggregate of each kind.
fn simple(rows: usize, groups: u64) -> Result<Case> {
    let mut fields = vec![
        Field::new("k0", DataType::Int64, false),
        Field::new("k1", DataType::Int16, true),
    ];
    fields.extend(value_fields(true));
    let schema = Arc::new(Schema::new(fields));
    let rng = &mut StdRng::seed_from_u64(rows as u64 ^ groups);
    let columns = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            let bits = (0..rows)
                .map(|_| match i {
                    0 => rng.random_range(0..groups),
                    1 => rng.random_range(0..2),
                    _ => rng.random(),
                })
                .collect::<Vec<_>>();
            let nulls = (0..rows)
                .map(|_| i > 0 && rng.random_bool(0.01))
                .collect::<Vec<_>>();
            column(field.data_type(), &bits, &nulls)
        })
        .collect::<Vec<_>>();
    let all = RecordBatch::try_new(Arc::clone(&schema), columns)?;
    let mut partitions = vec![vec![]; 4];
    for (i, from) in (0..rows).step_by(1000).enumerate() {
        partitions[i % 4].push(all.slice(from, 1000.min(rows - from)));
    }
    Ok(Case {
        keys: 2,
        partitions,
        names: vec![],
        aggregates: one_of_each(&schema)?,
        schema,
        hashed: vec![0, 1],
        outputs: 4,
        batch_size: 8192,
        tuning: Tuning::default(),
        memory: None,
        rows,
    })
}

/// Keys of `types`, each null in a row out of `one_null_in`, with `values` values each,
/// and the aggregates of [`simple`].
fn null_keys(
    types: &[DataType],
    rows: usize,
    values: u64,
    one_null_in: u32,
) -> Result<Case> {
    let mut case = simple(rows, 1)?;
    let mut fields = types
        .iter()
        .enumerate()
        .map(|(i, data_type)| Field::new(format!("k{i}"), data_type.clone(), true))
        .collect::<Vec<_>>();
    fields.extend(value_fields(true));
    let schema = Arc::new(Schema::new(fields));
    let rng = &mut StdRng::seed_from_u64(rows as u64 ^ values);
    let all =
        arrow::compute::concat_batches(&case.schema, case.partitions.iter().flatten())?;
    let mut columns = types
        .iter()
        .map(|data_type| {
            let bits = (0..rows)
                .map(|_| rng.random_range(0..values))
                .collect::<Vec<_>>();
            let nulls = (0..rows)
                .map(|_| rng.random_ratio(1, one_null_in))
                .collect::<Vec<_>>();
            column(data_type, &bits, &nulls)
        })
        .collect::<Vec<_>>();
    columns.extend_from_slice(&all.columns()[case.keys..]);
    let all = RecordBatch::try_new(Arc::clone(&schema), columns)?;
    for partition in &mut case.partitions {
        partition.clear();
    }
    for (i, from) in (0..rows).step_by(1000).enumerate() {
        case.partitions[i % 4].push(all.slice(from, 1000.min(rows - from)));
    }
    case.aggregates = one_of_each(&schema)?;
    case.keys = types.len();
    case.hashed = (0..types.len()).collect();
    case.schema = schema;
    Ok(case)
}

/// The groups of a case of [`one_of_each`] and their aggregates, one row at a time.
#[allow(clippy::allow_attributes, clippy::mutable_key_type)] // ScalarValue has interior mutability but is intentionally used as hash key
fn one_row_at_a_time(case: &Case) -> Result<String> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{
        Float64Type, Int32Type, TimestampMicrosecondType, UInt16Type,
    };
    use datafusion_common::ScalarValue;
    #[derive(Default)]
    struct Group {
        rows: i64,
        count: i64,
        sum: Option<i64>,
        avg: (f64, u64),
        min: Option<i64>,
        max: Option<u16>,
    }
    let mut groups = std::collections::HashMap::<Vec<ScalarValue>, Group>::new();
    for batch in case.partitions.iter().flatten() {
        let column = |name: &str| batch.column_by_name(name).expect("a value column");
        let v_i32 = column("v_i32").as_primitive::<Int32Type>();
        let v_f64 = column("v_f64").as_primitive::<Float64Type>();
        let v_ts = column("v_ts").as_primitive::<TimestampMicrosecondType>();
        let v_u16 = column("v_u16").as_primitive::<UInt16Type>();
        for row in 0..batch.num_rows() {
            let key = (0..case.keys)
                .map(|key| ScalarValue::try_from_array(batch.column(key), row))
                .collect::<Result<Vec<_>>>()?;
            let group = groups.entry(key).or_default();
            group.rows += 1;
            if v_i32.is_valid(row) {
                group.count += 1;
                let sum = group.sum.unwrap_or(0);
                group.sum = Some(sum.wrapping_add(v_i32.value(row) as i64));
            }
            if v_f64.is_valid(row) {
                group.avg = (group.avg.0 + v_f64.value(row), group.avg.1 + 1);
            }
            if v_ts.is_valid(row) {
                let value = v_ts.value(row);
                group.min = Some(group.min.map_or(value, |min| min.min(value)));
            }
            if v_u16.is_valid(row) {
                let value = v_u16.value(row);
                group.max = Some(group.max.map_or(value, |max| max.max(value)));
            }
        }
    }
    let schema = case.plan()?.schema();
    if groups.is_empty() {
        return Ok(batches_to_sort_string(&[RecordBatch::new_empty(schema)]));
    }
    let mut columns = (0..case.keys)
        .map(|key| ScalarValue::iter_to_array(groups.keys().map(|k| k[key].clone())))
        .collect::<Result<Vec<_>>>()?;
    let of = |value: fn(&Group) -> ScalarValue| {
        ScalarValue::iter_to_array(groups.values().map(value))
    };
    columns.push(of(|group| group.rows.into())?);
    columns.push(of(|group| group.count.into())?);
    columns.push(of(|group| group.sum.into())?);
    columns.push(of(|group| {
        let (sum, count) = group.avg;
        (count > 0).then(|| sum / count as f64).into()
    })?);
    columns.push(of(|group| {
        ScalarValue::TimestampMicrosecond(group.min, None)
    })?);
    columns.push(of(|group| group.max.into())?);
    let batch = RecordBatch::try_new(schema, columns)?;
    Ok(batches_to_sort_string(&[batch]))
}

/// Whether each group is in the output partition that the exchange of `case` sends its
/// key to.
fn in_their_partitions(case: &Case, ran: &Ran) -> Result<bool> {
    let mut hashes = vec![];
    for (partition, batches) in ran.batches.iter().enumerate() {
        for batch in batches {
            hashes.clear();
            hashes.resize(batch.num_rows(), 0);
            create_hashes(
                case.hashed.iter().map(|key| batch.column(*key)),
                REPARTITION_RANDOM_STATE.random_state(),
                &mut hashes,
            )?;
            if hashes
                .iter()
                .any(|hash| (hash % case.outputs as u64) as usize != partition)
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Rows with null keys give the groups that taking the rows one at a time gives, in the
/// output partitions of their keys: as keys with a bit for each null or in one map, with
/// memory and without, whatever the words of the keys.
///
/// The plan's own operators are not what this compares with: over several nullable
/// fixed-width keys they may give other groups.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_groups_null_keys() -> Result<()> {
    use DataType::*;
    let keys: [&[DataType]; 7] = [
        // The bit for the null takes a second word.
        &[Int64],
        // The bits fit the word of the columns.
        &[Int32, Int16],
        &[Int8],
        // Two words, and a third for the bits.
        &[Int64, UInt64],
        &[Date32, Int16, UInt8, Int64],
        // The string pairs follow the hash and fixed words.
        &[Utf8, Int32],
        // A hash, two full words and a word for the null bits.
        &[Int64, Utf8View, Int64],
    ];
    for types in keys {
        for (values, one_null_in) in [(3, 2), (1 << 40, 3), (500, 50)] {
            let case = null_keys(types, 8000, values, one_null_in)?;
            let expected = one_row_at_a_time(&case)?;
            for (null_keys, preagg, memory) in [
                (true, Preagg::Auto, None),
                (true, Preagg::Always, None),
                (true, Preagg::Never, None),
                (true, Preagg::Auto, Some(1 << 20)),
                (false, Preagg::Auto, None),
                (false, Preagg::Never, Some(1 << 20)),
            ] {
                let tuning = Tuning {
                    null_keys,
                    preagg,
                    strings: true,
                    probe_rows: 256,
                    ..Default::default()
                };
                let config = session(8192, Some(&tuning));
                let context = match memory {
                    Some(memory) => limited(config, memory)?,
                    None => context(config),
                };
                let ran = run(&case.plan()?, &context).await?;
                let what = format!(
                    "{types:?}, {values} values, {null_keys}, {preagg:?}, {memory:?}"
                );
                assert!(ran.fused, "{what}");
                let groups = batches_to_sort_string(&ran.batches.concat());
                assert!(groups == expected, "{what}");
                assert!(in_their_partitions(&case, &ran)?, "{what}");
                assert_eq!(context.memory_pool().reserved(), 0, "{what}");
            }
        }
    }
    Ok(())
}

/// The bits of null keys take the room the columns leave before they take another word.
#[test]
fn null_bits_take_the_room_of_the_key_words() {
    use DataType::*;
    let words = |types: &[DataType], string: bool| {
        let (plain, fixed) = super::key_cols(types, string, false).unwrap();
        assert!(plain.iter().all(|col| col.null.is_none()));
        let (keys, with_nulls) = super::key_cols(types, string, true).unwrap();
        // The values are where they are without the bits, and no bit is on another or on
        // a value.
        let mut taken = vec![0u64; with_nulls + string as usize];
        for (col, plain) in keys.iter().zip(&plain) {
            if col.string {
                assert_eq!(col.word, plain.word + with_nulls - fixed);
                assert_eq!(col.word, taken.len());
                taken.extend([0, 0]);
            } else {
                assert_eq!((col.word, col.shift), (plain.word, plain.shift));
            }
            let (word, shift) = col.null.unwrap();
            let value = match col.width {
                0 => 0,
                width => u64::MAX >> (64 - 8 * width) << col.shift,
            };
            for (word, bits) in [(col.word, value), (word, 1 << shift)] {
                assert_eq!(taken[word] & bits, 0, "{types:?}");
                taken[word] |= bits;
            }
        }
        (fixed, with_nulls)
    };
    assert_eq!(words(&[Int64], false), (1, 2));
    assert_eq!(words(&[Int32], false), (1, 1));
    assert_eq!(words(&[Int32, Int16, Int8], false), (1, 1));
    assert_eq!(words(&[Int32, Int64], false), (2, 2));
    assert_eq!(words(&[Int64, Int64], false), (2, 3));
    assert_eq!(words(&[Utf8], true), (0, 1));
    assert_eq!(words(&[Utf8, Int32, LargeUtf8, Utf8View], true), (1, 1));
    assert_eq!(words(&[Int64, Utf8], true), (1, 2));
    assert_eq!(words(&vec![Int8; 16], false), (2, 3));
    assert_eq!(words(&vec![Int8; 9], false), (2, 2));
}

/// Keys that do not recur: the rows are the groups, and the memory of the operator is
/// given back by the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_unique_keys_give_back_their_memory() -> Result<()> {
    let case = null_keys(&[DataType::Int64], 600_000, 1 << 50, u32::MAX)?;
    let plan = case.plan()?;
    let context = context(session(8192, Some(&case.tuning)));
    let streams = (0..case.outputs)
        .map(|partition| plan.execute(partition, Arc::clone(&context)))
        .collect::<Result<Vec<_>>>()?;
    let ran = try_join_all(streams.into_iter().map(collect)).await?;
    let rows = ran
        .iter()
        .flatten()
        .map(RecordBatch::num_rows)
        .sum::<usize>();
    assert_eq!(rows, 600_000);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

/// A pool that accepts all required growth and asks consumers to reclaim
/// memory once it holds `at` bytes. It can decline optional batches.
#[derive(Debug, Default)]
struct ReclaimingPool {
    at: usize,
    refuse_optional: bool,
    block_requests: AtomicUsize,
    optional: AtomicUsize,
    largest_optional: AtomicUsize,
    reserved: AtomicUsize,
    reclaimed: AtomicUsize,
    reclaimers: parking_lot::Mutex<
        Vec<Arc<dyn datafusion_execution::memory_pool::MemoryReclaimer>>,
    >,
}

impl std::fmt::Display for ReclaimingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReclaimingPool")
    }
}

impl datafusion_execution::memory_pool::MemoryPool for ReclaimingPool {
    fn name(&self) -> &str {
        "reclaiming"
    }

    fn register(&self, consumer: &datafusion_execution::memory_pool::MemoryConsumer) {
        if let Some(reclaimer) = consumer.reclaimer() {
            self.reclaimers.lock().push(Arc::clone(reclaimer));
        }
    }

    fn grow(
        &self,
        _reservation: &datafusion_execution::memory_pool::MemoryReservation,
        additional: usize,
    ) {
        let held = self.reserved.fetch_add(additional, Ordering::Relaxed) + additional;
        if held >= self.at {
            let reclaimers = self.reclaimers.lock().clone();
            for reclaimer in reclaimers {
                if reclaimer.reclaimable() > 0 {
                    let bytes = reclaimer.reclaim(usize::MAX);
                    self.reclaimed.fetch_add(bytes, Ordering::Relaxed);
                }
            }
        }
    }

    fn shrink(
        &self,
        _reservation: &datafusion_execution::memory_pool::MemoryReservation,
        shrink: usize,
    ) {
        self.reserved.fetch_sub(shrink, Ordering::Relaxed);
    }

    fn try_grow(
        &self,
        reservation: &datafusion_execution::memory_pool::MemoryReservation,
        additional: usize,
    ) -> Result<()> {
        if reservation.consumer().name() == "FusedAggregate" {
            self.block_requests.fetch_add(1, Ordering::Relaxed);
        }
        self.grow(reservation, additional);
        Ok(())
    }

    fn try_grow_optional(
        &self,
        reservation: &datafusion_execution::memory_pool::MemoryReservation,
        additional: usize,
    ) -> Result<()> {
        if reservation.consumer().name() == "FusedAggregate" && additional > 0 {
            self.optional.fetch_add(1, Ordering::Relaxed);
            self.largest_optional
                .fetch_max(additional, Ordering::Relaxed);
            if self.refuse_optional {
                return Err(exec_datafusion_err!("no optional space"));
            }
        }
        self.try_grow(reservation, additional)
    }

    fn reserved(&self) -> usize {
        self.reserved.load(Ordering::Relaxed)
    }
}

#[test]
fn block_credit_only_charges_the_deficit() {
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1500));
    let reservation = MemoryConsumer::new("blocks").register(&pool);
    let mut credit = super::BlockCredit::new(48, 16 * 1024);
    assert!(credit.reserve(&reservation, 800, true));
    assert_eq!((pool.reserved(), credit.unused), (1024, 224));
    // Another batch would exceed the limit. The required 476 bytes fit.
    assert!(credit.reserve(&reservation, 700, true));
    assert_eq!((pool.reserved(), credit.unused, credit.batch), (1500, 0, 0));
    // The next required growth fails. Finish the batch without asking again.
    assert!(!credit.reserve(&reservation, 8, true));
    assert!(credit.reserve(&reservation, 16, false));
    assert_eq!(pool.reserved(), 1524);
    drop(reservation);
    assert_eq!(pool.reserved(), 0);
}

/// Spread the same batches over many inputs to exercise concurrent
/// reservations, including a second phase-one table for rows with nulls.
fn spread_inputs(case: &mut Case) {
    case.partitions = std::mem::take(&mut case.partitions)
        .into_iter()
        .flatten()
        .map(|batch| vec![batch])
        .collect();
    case.tuning.own = false;
}

/// Batching must reduce trips to the pool. Refusing optional space alone
/// must neither spill nor change the result, and is tried only once per table.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_batches_block_reservations() -> Result<()> {
    use datafusion_execution::memory_pool::MemoryPool as _;

    let mut case = simple(48_000, 1 << 40)?;
    case.tuning.own = false;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let mut batched = 0;
    for (spread, refuse_optional) in [(false, false), (true, false), (true, true)] {
        if spread && !refuse_optional {
            spread_inputs(&mut case);
        }
        let pool = Arc::new(ReclaimingPool {
            at: usize::MAX,
            refuse_optional,
            ..Default::default()
        });
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let task = Arc::new(
            TaskContext::default()
                .with_session_config(session(8192, Some(&case.tuning)))
                .with_runtime(runtime),
        );
        let plan = case.plan()?;
        let ran = run(&plan, &task).await?;
        assert!(ran.fused);
        assert_eq!(ran.fallbacks, 0);
        assert_eq!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0), 0);
        assert_eq!(ran.partitions, expected.partitions);
        assert_eq!(pool.reserved(), 0);
        let optional = pool.optional.load(Ordering::Relaxed);
        let requests = pool.block_requests.load(Ordering::Relaxed);
        println!(
            "inputs={}, refused={refuse_optional}, grants={requests}, optional={optional}",
            case.partitions.len()
        );
        assert_eq!(optional > 0, spread);
        assert!(pool.largest_optional.load(Ordering::Relaxed) <= 64 << 10);
        if refuse_optional {
            assert!(optional <= 2 * case.partitions.len());
            assert!(batched * 2 < requests, "{batched} vs {requests}");
        } else if spread {
            batched = requests;
        }
    }
    Ok(())
}

/// A separate reservation per query, sharing the same finite pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_concurrent_queries_share_a_pool() -> Result<()> {
    let mut case = simple(32_000, 1 << 40)?;
    spread_inputs(&mut case);
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let task = limited(session(8192, Some(&case.tuning)), 64 << 20)?;
    let left = case.plan()?;
    let right = case.plan()?;
    let (a, b) = tokio::try_join!(run(&left, &task), run(&right, &task))?;
    for ran in [a, b] {
        assert!(ran.fused);
        assert_eq!(ran.partitions, expected.partitions);
    }
    assert_eq!(task.memory_pool().reserved(), 0);
    Ok(())
}

/// Reclamation during phase one spills packed rows without switching operators.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_spills_when_the_pool_reclaims() -> Result<()> {
    use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
    use datafusion_execution::memory_pool::MemoryPool as _;
    for (types, at, disk, spread) in [
        (vec![DataType::Int64], 1 << 20, true, false),
        (vec![DataType::Utf8View], 1 << 20, true, false),
        (vec![DataType::Int64], usize::MAX, true, false),
        (vec![DataType::Int64], 1 << 20, false, false),
        (vec![DataType::Int64], 4 << 20, true, true),
        (vec![DataType::Int64], 4 << 20, false, true),
    ] {
        let mut case =
            null_keys(&types, if spread { 64_000 } else { 200_000 }, 1 << 50, 50)?;
        if spread {
            spread_inputs(&mut case);
        }
        let expected = one_row_at_a_time(&case)?;
        let plan = case.plan()?;
        let pool = Arc::new(ReclaimingPool {
            at,
            ..Default::default()
        });
        let mut builder = RuntimeEnvBuilder::new();
        if !disk {
            builder = builder.with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            );
        }
        let runtime = builder
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(session(8192, Some(&case.tuning)))
                .with_runtime(runtime),
        );
        let ran = run(&plan, &context).await?;
        assert!(ran.fused);
        let reclaimed = pool.reclaimed.load(Ordering::Relaxed);
        assert_eq!(ran.fallbacks > 0, !disk && reclaimed > 0);
        assert_eq!(
            plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0,
            disk && reclaimed > 0,
            "{types:?} at {at}"
        );
        assert_eq!(reclaimed > 0, at < usize::MAX, "{types:?} at {at}");
        assert_eq!(pool.optional.load(Ordering::Relaxed) > 0, spread);
        assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_string_keys_give_back_their_memory() -> Result<()> {
    // Without and with the fallback, after which the tasks free their strings as they send
    // their rows on.
    for fallback_after_rows in [usize::MAX, 30_000] {
        let mut case = null_keys(&[DataType::Utf8View], 200_000, 1 << 50, u32::MAX)?;
        case.tuning.fallback_after_rows = fallback_after_rows;
        let expected = one_row_at_a_time(&case)?;
        let plan = case.plan()?;
        let context = context(session(8192, Some(&case.tuning)));
        let ran = run(&plan, &context).await?;
        assert!(ran.fused);
        assert_eq!(ran.fallbacks > 0, fallback_after_rows < usize::MAX);
        assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
        assert_eq!(context.memory_pool().reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn fused_tasks_begin_in_the_partial_aggregation() -> Result<()> {
    // Not where the last run of a plan of the same shape ended up.
    let tuning = Tuning {
        remembers: false,
        ..Default::default()
    };
    // A few groups, a third of them with a null key: the tasks stay to the end, and only
    // the states of their groups go to the partitions.
    let case = null_keys(&[DataType::Int64], 200_000, 300, 3)?;
    let expected = one_row_at_a_time(&case)?;
    let plan = case.plan()?;
    let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    assert_eq!(rows_of(&plan, "fused_own_rows"), 200_000);
    let states = rows_of(&plan, "fused_partitioned_rows");
    assert!(states > 0 && states <= 4 * 301, "{states} states");

    // Nearly unique keys: each task leaves after its first rows.
    let case = null_keys(&[DataType::Int64], 400_000, 1 << 50, u32::MAX)?;
    let expected = one_row_at_a_time(&case)?;
    let plan = case.plan()?;
    let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    let own = rows_of(&plan, "fused_own_rows");
    assert!((4 * OWN_FIRST_ROWS..=4 * (OWN_FIRST_ROWS + 1000)).contains(&own));
    assert_eq!(rows_of(&plan, "fused_partitioned_rows"), 400_000);

    // Asked not to, the tasks begin in the table of phase 1.
    let tuning = Tuning {
        own: false,
        ..tuning
    };
    let plan = case.plan()?;
    let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    assert_eq!(rows_of(&plan, "fused_own_rows"), 0);
    Ok(())
}

#[tokio::test]
async fn reducing_multi_string_partials_avoid_repacking_on_repeat() -> Result<()> {
    let types = [DataType::Utf8View, DataType::Int16, DataType::Utf8];
    let case = null_keys(&types, 20_000, 3, 5)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    for (remembers, fused) in [(true, true), (true, false), (false, true)] {
        let tuning = Tuning {
            remembers,
            ..Default::default()
        };
        let ran = run(&case.plan()?, &context(session(8192, Some(&tuning)))).await?;
        assert_eq!(ran.fused, fused);
        assert_eq!(ran.partitions, expected.partitions);
    }
    Ok(())
}

#[tokio::test]
async fn reducing_multi_string_partials_stay_fused_with_many_outputs() -> Result<()> {
    // Keys of types no other test groups by, so that no other plan is of the same shape.
    let types = [DataType::Utf8View, DataType::UInt16, DataType::Utf8];
    let mut case = null_keys(&types, 20_000, 3, 5)?;
    let ctx = context(session(8192, Some(&Tuning::default())));
    // What the first run leaves is known to the others, as they have the same partial
    // aggregation.
    for (outputs, fused) in [
        (4, true),
        (4, false),
        (STRINGS_STAY_FUSED_OUTPUTS - 1, false),
        (STRINGS_STAY_FUSED_OUTPUTS, true),
        (STRINGS_STAY_FUSED_OUTPUTS, true),
    ] {
        case.outputs = outputs;
        let expected = run(&case.plan()?, &context(session(8192, None))).await?;
        let plan = case.plan()?;
        let ran = run(&plan, &ctx).await?;
        assert_eq!(ran.fused, fused, "{outputs}");
        assert_eq!(ran.partitions, expected.partitions);
        if fused {
            // Its tasks stay in their partial tables.
            assert_eq!(rows_of(&plan, "fused_own_rows"), case.rows);
        }
    }
    Ok(())
}

#[tokio::test]
async fn unique_multi_string_keys_stay_fused_on_repeat() -> Result<()> {
    let types = [DataType::LargeUtf8, DataType::Utf8View];
    let case = null_keys(&types, 160_000, 1 << 30, u32::MAX)?;
    let tuning = Tuning::default();
    let mut own = vec![];
    for _ in 0..2 {
        let plan = case.plan()?;
        let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
        assert!(ran.fused);
        own.push(rows_of(&plan, "fused_own_rows"));
    }
    assert!(own[0] > 0 && own[1] == 0, "{own:?}");
    Ok(())
}

#[tokio::test]
async fn fused_runs_begin_where_the_last_ended_up() -> Result<()> {
    // Keys of types no other test groups by, so that no other plan is of the same shape.
    let types = [DataType::UInt32, DataType::Int16];
    let tuning = Tuning::default();
    // Nearly unique keys: the tasks of the first run leave the partial aggregation, and
    // those of the runs after begin past it.
    let case = null_keys(&types, 300_000, 1 << 30, u32::MAX)?;
    let expected = one_row_at_a_time(&case)?;
    let mut own = vec![];
    for _ in 0..2 {
        let plan = case.plan()?;
        let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
        assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
        own.push(rows_of(&plan, "fused_own_rows"));
    }
    assert!(own[0] > 0 && own[1] == 0, "{own:?}");
    Ok(())
}

/// Four tasks of 50,000 rows stay in the partial aggregation, which takes more to leave, and
/// send on a third to a half of them. The next run begins past it, and the runs after that
/// where it sent on about as few rows.
#[tokio::test]
async fn fused_runs_compare_both_ways_once_where_partial_tables_reduce_little()
-> Result<()> {
    let rows = 200_000;
    let tuning = Tuning::default();
    // The rows of a group come close together, or anywhere.
    for (near, types, expected) in [
        // Keys of types no other test groups by, so that no other plan is of the same shape.
        (true, [DataType::UInt16, DataType::Int64], [rows, 0, 0, 0]),
        (
            false,
            [DataType::UInt16, DataType::UInt64],
            [rows, 0, rows, rows],
        ),
    ] {
        let mut case = null_keys(&types, rows, 2, u32::MAX)?;
        let mut rng = StdRng::seed_from_u64(7);
        let mut made = 0;
        with_keys(&mut case, &types, rows, || {
            // A column of a batch of 1,000 rows, then the other.
            let (column, row) = (made / 1000, made % 1000);
            made += 1;
            let key = match (near, column % 2) {
                (_, 0) => 0,
                (true, _) => column / 2 * 1000 + row / 300 * 100 + row % 100,
                (false, _) => rng.random_range(0..30_000),
            };
            (key, false)
        })?;
        let answer = one_row_at_a_time(&case)?;
        let mut own = vec![];
        for _ in 0..expected.len() {
            let plan = case.plan()?;
            let ran = run(&plan, &context(session(8192, Some(&tuning)))).await?;
            assert!(ran.fused);
            assert_eq!(batches_to_sort_string(&ran.batches.concat()), answer);
            own.push(rows_of(&plan, "fused_own_rows"));
        }
        assert_eq!(own, expected, "near: {near}");
    }
    Ok(())
}

#[tokio::test]
async fn fused_first_runs_leave_at_the_cache_where_their_shape_left() -> Result<()> {
    // Keys of types no other test groups by, so that no other plan is of the same shape.
    let types = [DataType::Int16, DataType::UInt32];
    // About 100,000 groups over 4 tasks of 200,000 rows: alone, each grows its table to
    // twice the cache before it judges it.
    let many = null_keys(&types, 800_000, 317, u32::MAX)?;
    let expected = one_row_at_a_time(&many)?;
    let alone = Tuning {
        remembers: false,
        priors: false,
        ..Default::default()
    };
    let plan = many.plan()?;
    let ran = run(&plan, &context(session(8192, Some(&alone)))).await?;
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    let own_alone = rows_of(&plan, "fused_own_rows");
    assert!(own_alone > 4 * 90_000, "{own_alone}");

    // Nearly unique keys of the same types: the tasks leave.
    let unique = null_keys(&types, 300_000, 1 << 14, u32::MAX)?;
    let plan = unique.plan()?;
    run(&plan, &context(session(8192, Some(&Tuning::default())))).await?;

    // The first run of the other plan of that shape leaves once its table outgrows the
    // cache, at about 39,000 rows a task.
    let plan = many.plan()?;
    let ran = run(&plan, &context(session(8192, Some(&Tuning::default())))).await?;
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    let own = rows_of(&plan, "fused_own_rows");
    assert!((4 * 32_000..4 * 48_000).contains(&own), "{own}");

    // Groups that fit in the cache never get there: the tasks stay to the end.
    let few = null_keys(&types, 200_000, 100, u32::MAX)?;
    let expected = one_row_at_a_time(&few)?;
    let plan = few.plan()?;
    let ran = run(&plan, &context(session(8192, Some(&Tuning::default())))).await?;
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    assert_eq!(rows_of(&plan, "fused_own_rows"), 200_000);
    Ok(())
}

#[tokio::test]
async fn reducing_partials_can_outgrow_the_cache_despite_a_shape_hint() -> Result<()> {
    // A different input of this shape left the partial table.
    let types = [DataType::UInt64];
    let mut unique = null_keys(&types, 160_000, 1 << 50, u32::MAX)?;
    unique.aggregates.clear();
    let ctx = context(session(8192, Some(&Tuning::default())));
    let plan = unique.plan()?;
    assert!(run(&plan, &ctx).await?.fused);
    assert!(rows_of(&plan, "fused_own_rows") < unique.rows);

    // Each task sees more keys than fit in cache, but already eliminates
    // many duplicates by the time it crosses the boundary.
    let mut case = null_keys(&types, 600_000, 50_000, 19)?;
    case.aggregates.clear();
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let fused = super::try_plan(case.plan()?.as_ref(), &ctx).unwrap();
    let partial = fused.partial.downcast_ref::<AggregateExec>().unwrap();
    assert_eq!(partial.group_counts.fused_left_shape(partial), Some(true));
    assert_eq!(partial.group_counts.fused_left(partial), None);
    // The second run begins past the partial table to compare, and sends on far more rows.
    for own in [case.rows, 0, case.rows, case.rows] {
        let plan = case.plan()?;
        let ran = run(&plan, &ctx).await?;
        assert!(ran.fused);
        assert_eq!(ran.partitions, expected.partitions);
        assert_eq!(rows_of(&plan, "fused_own_rows"), own);
        assert_eq!(ctx.memory_pool().reserved(), 0);
        if own == 0 {
            continue;
        }
        let states = rows_of(&plan, "fused_partitioned_rows");
        assert!((4 * super::CACHED_GROUPS..=4 * 50_001).contains(&states));
    }
    Ok(())
}

#[test]
fn partial_probe_budgets_for_growth_and_duplicate_rows() {
    use super::{FALLBACK_BYTES, InputEstimate};

    let estimate = |groups| InputEstimate {
        rows: 24_000_000,
        groups,
        many_groups: true,
    };
    let repeated = estimate(Some(100_000));
    let limit = 192 << 20;
    let probe = repeated.probe_budget(6, 48, limit, true);
    // Staging the whole input would rule out a table that fits even
    // when every task sees all groups and they resize together.
    assert_eq!(probe.staging, 0);
    assert_eq!(probe.reducing, 2 * FALLBACK_BYTES);
    for budget in [
        repeated.probe_budget(6, 48, limit / 2, true),
        repeated.probe_budget(12, 48, limit, true),
        repeated.probe_budget(6, 80, limit, true),
        repeated.probe_budget(6, 48, limit, false),
    ] {
        assert_eq!(budget.reducing, 0);
    }
    for groups in [None, Some(0), Some(usize::MAX)] {
        let budget = estimate(groups).probe_budget(6, 48, usize::MAX, true);
        assert_eq!(budget.reducing, 0);
        assert_eq!(budget.staging, FALLBACK_BYTES);
    }

    // The duplicate bytes must pay for growth.
    let sparse = InputEstimate {
        rows: 1_200_000,
        ..repeated
    };
    let budget = sparse.probe_budget(6, 48, limit, true);
    assert_eq!(budget.reducing, 0);
    assert_eq!(budget.staging, (limit / 2 - 1_200_000 * 48) / 6);
}

#[test]
fn partial_probe_checks_all_tasks_without_holding_their_memory() {
    use super::Phase1Start::{Partial, Partition};
    use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool};
    let budget = super::ProbeBudget {
        staging: 0,
        reducing: 400,
    };
    for refuse_optional in [false, true] {
        let pool = Arc::new(ReclaimingPool {
            at: usize::MAX,
            refuse_optional,
            ..Default::default()
        });
        let reservation = MemoryConsumer::new("FusedAggregate")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        reservation.grow(10);
        assert_eq!(
            budget.admit(4, &reservation),
            if refuse_optional {
                Partition
            } else {
                Partial(Some(400))
            }
        );
        assert_eq!(pool.optional.load(Ordering::Relaxed), 1);
        assert_eq!(pool.largest_optional.load(Ordering::Relaxed), 1600);
        assert_eq!(pool.reserved(), 10);

        // Without a larger probe, zero still means to leave at the cache.
        let ordinary = super::ProbeBudget::default();
        assert_eq!(ordinary.admit(4, &reservation), Partial(Some(0)));
        assert_eq!(pool.optional.load(Ordering::Relaxed), 1);

        // A safe staging allowance survives a refusal.
        let staged = super::ProbeBudget {
            staging: 100,
            ..budget
        };
        assert_eq!(
            staged.admit(4, &reservation),
            Partial(Some(if refuse_optional { 100 } else { 400 }))
        );
        assert_eq!(pool.reserved(), 10);
        drop(reservation);
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn partial_probe_rechecks_reduction_and_projected_memory() -> Result<()> {
    use super::{After, Own};

    let types = [DataType::Int64];
    let mut case = null_keys(&types, 4000, 1, u32::MAX)?;
    case.aggregates.truncate(1);
    // Two rows per key at first, then only new groups. The initial
    // reduction earns more time, until the group rate rises past 60%.
    let mut row = 0;
    with_keys(&mut case, &types, 400_000, || {
        // Each task receives every fourth batch of 1000 rows.
        let i = row / 4000 * 1000 + row % 1000;
        row += 1;
        (if i < 70_000 { i / 2 } else { i - 35_000 }, false)
    })?;
    let config = session(8192, Some(&Tuning::default())).set_str(
        "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
        "0.6",
    );
    let ctx = context(config);
    let plan = super::try_plan(case.plan()?.as_ref(), &ctx).unwrap();
    for (limit, expected) in [(0, 66_000), (super::FALLBACK_BYTES, 88_000)] {
        let mut own = Own::new(&plan, &ctx, 0, Some(limit))?.unwrap();
        for batch in &case.partitions[0] {
            if matches!(own.batch(batch)?, After::Leaves) {
                break;
            }
        }
        assert_eq!(own.rows, expected);
    }
    assert_eq!(ctx.memory_pool().reserved(), 0);
    Ok(())
}

#[test]
fn partition_count_tracks_size_and_memory() {
    use super::sub_partition_bits;
    let bits = |bytes, window| sub_partition_bits(8, 5, bytes, window);
    // Four sub-partitions per output for a small input, two more bits when
    // the same input would otherwise overflow a smaller replay window.
    assert_eq!(bits(24 << 20, 1 << 20), 2);
    assert_eq!(bits(24 << 20, 256 << 10), 4);
    assert_eq!(bits(usize::MAX, 64 << 20), 5);
    assert_eq!(sub_partition_bits(3, 0, 1, 1 << 20), 0);
    assert_eq!(sub_partition_bits(3, 6, 1, 1 << 20), 3);
    assert_eq!(sub_partition_bits(1, 8, 0, 1 << 20), 5);
}

#[test]
fn fused_sizing_keeps_both_key_layouts_aligned() -> Result<()> {
    let mut case = simple(50_000, 1000)?;
    let plan = case.plan()?;
    let config = session(case.batch_size, Some(&case.tuning));
    let large = super::try_plan(&plan, &context(config.clone())).unwrap();
    let ctx = limited(config, 1 << 20)?;
    let small = super::try_plan(&plan, &ctx).unwrap();
    assert!(small.subs() > large.subs());
    // The same input can probe a larger partial only where staging
    // all its rows still leaves room for the table.
    assert_eq!(small.probe.staging, 0);
    assert_eq!(large.probe.staging, super::FALLBACK_BYTES);
    for fused in [large, small] {
        let nulls = fused.nulls.as_ref().unwrap();
        assert_eq!(nulls.subs(), fused.subs());
        assert_eq!(nulls.first_partition(), fused.partitions());
    }
    case.tuning.priors = false;
    let ctx = context(session(case.batch_size, Some(&case.tuning)));
    let fixed = super::try_plan(&plan, &ctx).unwrap();
    assert_eq!(fixed.partitions(), 1 << case.tuning.partition_bits);
    Ok(())
}

/// Packing the exchange hash must agree with the ordinary partitioner for
/// sliced inputs, including signed values sharing a word with another key.
#[test]
fn packed_keys_match_exchange_hashes() {
    let rows = super::CHUNK * 2 + 7;
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(Int8Array::from_iter_values((0..rows).map(|i| i as i8))),
        Arc::new(UInt8Array::from_iter_values((0..rows).map(|i| i as u8))),
        Arc::new(Int16Array::from_iter_values((0..rows).map(|i| -(i as i16)))),
        Arc::new(UInt16Array::from_iter_values(
            (0..rows).map(|i| !(i as u16)),
        )),
        Arc::new(Date32Array::from_iter_values(
            (0..rows).map(|i| -(i as i32)),
        )),
        Arc::new(UInt32Array::from_iter_values(
            (0..rows).map(|i| !(i as u32)),
        )),
        Arc::new(TimestampMicrosecondArray::from_iter_values(
            (0..rows).map(|i| !(i as i64)),
        )),
        Arc::new(UInt64Array::from_iter_values(
            (0..rows).map(|i| !(i as u64)),
        )),
    ];
    for range in [0..5, 4..6, 5..7, 6..8, 7..8] {
        let groups = arrays[range]
            .iter()
            .map(|array| array.slice(3, rows - 3))
            .collect::<Vec<_>>();
        let types = groups
            .iter()
            .map(|a| a.data_type().clone())
            .collect::<Vec<_>>();
        let (cols, _) = super::key_cols(&types, false, false).unwrap();
        let inputs = cols
            .iter()
            .zip(&groups)
            .map(|(col, array)| super::KeyInput::new(col, array))
            .collect::<Vec<_>>();
        let mut expected = vec![0; rows - 3];
        create_hashes(
            &groups,
            REPARTITION_RANDOM_STATE.random_state(),
            &mut expected,
        )
        .unwrap();
        for (chunk, want) in expected.chunks(super::CHUNK).enumerate() {
            let lo = chunk * super::CHUNK;
            let mut hashes = vec![u64::MAX; want.len()];
            let mut packed = vec![[u64::MAX; 2]; want.len()];
            let mut keys = packed.clone();
            super::pack_keys(&mut keys, &inputs, lo, None);
            super::pack_keys(&mut packed, &inputs, lo, Some(&mut hashes));
            assert_eq!(hashes, want);
            assert_eq!(packed, keys);
        }
    }
}

/// Exercise both row formats across the split threshold, including table growth,
/// null keys and a non-power-of-two exchange on a key subset.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_splits_preserve_groups_and_exchange_partitions() -> Result<()> {
    for count in [0, 1, 4] {
        let mut case = simple(24_673, 4500)?;
        if count <= 1 {
            // Dense, fixed keys go straight to their partitions.
            case.keys = 1;
        }
        case.hashed = vec![0];
        case.outputs = 3;
        case.aggregates.truncate(count);
        case.batch_size = 257;
        let expected =
            run(&case.plan()?, &context(session(case.batch_size, None))).await?;
        let expected = batches_to_sort_string(&expected.batches.concat());
        for split_rows in [0, 1024] {
            let tuning = Tuning {
                own: false,
                preagg: Preagg::Never,
                partition_bits: 0,
                split_rows,
                final_slots: 1024,
                ..Default::default()
            };
            let ctx = context(session(case.batch_size, Some(&tuning)));
            let plan = case.plan()?;
            let ran = run(&plan, &ctx).await?;
            assert!(ran.fused);
            assert!(rows_of(&plan, "fused_passed_rows") > 0);
            assert!(in_their_partitions(&case, &ran)?);
            assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
            assert_eq!(ctx.memory_pool().reserved(), 0);
        }
    }
    Ok(())
}

#[test]
fn direct_merge_accounts_for_group_width_and_reduction() {
    let tuning = Tuning::default();
    let mut observed = super::Reduction::default();
    // No history, or not enough of a reduction.
    assert_eq!(observed.direct(100_000, 1, &tuning), None);
    observed.rows = 100_000;
    observed.groups = 90_000;
    assert_eq!(observed.direct(100_000, 1, &tuning), None);
    // The same groups fit for a narrow sum, but not with ten more words
    // of keys and aggregate state.
    observed.groups = 4000;
    assert!(observed.direct(100_000, 2, &tuning).is_some());
    assert_eq!(observed.direct(100_000, 12, &tuning), None);
    observed.groups = 1;
    assert_eq!(observed.direct(65 * tuning.split_rows, 1, &tuning), None);
}

/// No earlier partition can tell us how many groups to expect. At 13/16
/// occupancy, the last row takes the table from 4096 slots to 8192.
#[tokio::test]
async fn fused_direct_merge_fits_the_initial_table() -> Result<()> {
    for rows in [3327, 3328] {
        let mut case = simple(rows, 1 << 40)?;
        case.keys = 1;
        case.hashed = vec![0];
        case.outputs = 1;
        case.aggregates.truncate(4);
        let expected = run(&case.plan()?, &context(session(257, None))).await?;
        for (split_rows, final_slots) in [(1024, 4096), (1024, 2048), (512, 4096)] {
            let tuning = Tuning {
                own: false,
                preagg: Preagg::Never,
                partition_bits: 0,
                split_rows,
                final_slots,
                ..Default::default()
            };
            let ctx = context(session(257, Some(&tuning)));
            let plan = case.plan()?;
            let ran = run(&plan, &ctx).await?;
            assert!(ran.fused);
            assert_eq!(ran.partitions, expected.partitions);
            assert_eq!(ctx.memory_pool().reserved(), 0);
            let fits = rows == 3327 && split_rows == 1024 && final_slots == 4096;
            assert_eq!(
                rows_of(&plan, "fused_direct_merge_rows"),
                if fits { rows } else { 0 }
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn fused_direct_merge_handles_raw_rows_and_strings() -> Result<()> {
    use datafusion_execution::memory_pool::MemoryPool as _;

    for key in [DataType::Int64, DataType::Utf8View] {
        let raw = key == DataType::Int64;
        let mut case = null_keys(&[key], 96_000, 600, 31)?;
        // Keep COUNT, SUM and AVG so the fixed key can use packed arguments.
        case.aggregates.truncate(4);
        case.outputs = 3;
        case.batch_size = 257;
        let expected = run(&case.plan()?, &context(session(257, None))).await?;
        let tuning = Tuning {
            own: false,
            preagg: Preagg::Never,
            partition_bits: 4,
            split_rows: 1024,
            ..Default::default()
        };
        for refuse_optional in [false, true] {
            let pool = Arc::new(ReclaimingPool {
                at: usize::MAX,
                refuse_optional,
                ..Default::default()
            });
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&pool) as _)
                .build_arc()?;
            let task = Arc::new(
                TaskContext::default()
                    .with_session_config(session(257, Some(&tuning)))
                    .with_runtime(runtime),
            );
            let plan = case.plan()?;
            let ran = run(&plan, &task).await?;
            assert!(ran.fused);
            assert_eq!(ran.partitions, expected.partitions);
            assert_eq!(ran.fallbacks, 0);
            assert_eq!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0), 0);
            assert_eq!(pool.reserved(), 0);
            assert!(pool.optional.load(Ordering::Relaxed) > 0);
            assert_eq!(super::try_plan(&plan, &task).unwrap().raw.is_some(), raw);
            let direct = rows_of(&plan, "fused_direct_merge_rows");
            if refuse_optional {
                assert_eq!(direct, 0);
            } else {
                assert!(direct > case.rows / 2, "{direct}");
            }
        }
    }
    Ok(())
}

/// The first hash partition contains a few recurring keys. The second
/// has all unique keys, so a table based on the first must grow repeatedly.
#[tokio::test]
async fn fused_direct_merge_grows_on_unexpected_groups() -> Result<()> {
    let types = [DataType::Int64];
    let mut case = null_keys(&types, 8192, 100, u32::MAX)?;
    case.outputs = 1;
    case.aggregates.truncate(1);
    let mut unique = (1u64..).filter(|k| super::mix(*k) >> 63 == 1);
    let frequent = (0u64..)
        .filter(|k| super::mix(*k) >> 63 == 0)
        .take(16)
        .collect::<Vec<_>>();
    let mut i = 0;
    with_keys(&mut case, &types, 32_000, || {
        i += 1;
        let k = if i <= 16_000 {
            frequent[i % 16]
        } else {
            unique.next().unwrap()
        };
        (k, false)
    })?;
    let expected = run(&case.plan()?, &context(session(257, None))).await?;
    let tuning = Tuning {
        own: false,
        preagg: Preagg::Never,
        partition_bits: 1,
        split_rows: 1024,
        ..Default::default()
    };
    let ctx = context(session(257, Some(&tuning)));
    let plan = case.plan()?;
    let ran = run(&plan, &ctx).await?;
    assert_eq!(rows_of(&plan, "fused_direct_merge_rows"), 16_000);
    assert_eq!(ran.partitions, expected.partitions);
    assert_eq!(ctx.memory_pool().reserved(), 0);
    Ok(())
}

/// Keys that come in runs, each run of a key of its own, as rows sorted by their key do:
/// the runs merge where the rows go straight to their partitions too, so the table of
/// phase 1 adds nothing and the rows bypass it.
#[tokio::test]
async fn runs_of_equal_keys_bypass_the_table() -> Result<()> {
    let types = [DataType::Int64];
    let mut case = null_keys(&types, 8192, 100, u32::MAX)?;
    case.outputs = 2;
    case.aggregates.truncate(2);
    let mut i = 0u64;
    with_keys(&mut case, &types, 64 * 1024, || {
        i += 1;
        (i / 4, false)
    })?;
    let expected = run(&case.plan()?, &context(session(case.batch_size, None))).await?;
    let tuning = Tuning {
        own: false,
        probe_rows: 1024,
        ..Default::default()
    };
    let plan = case.plan()?;
    let ran = run(&plan, &context(session(case.batch_size, Some(&tuning)))).await?;
    assert!(ran.fused);
    assert!(rows_of(&plan, "fused_passed_rows") > 0);
    assert_eq!(
        batches_to_sort_string(&ran.batches.concat()),
        batches_to_sort_string(&expected.batches.concat())
    );
    Ok(())
}

/// Count runs across chunk boundaries with a string and up to two fixed
/// words. Exercise eviction from a small table and direct partitioning.
#[tokio::test]
async fn string_counts_across_chunks() -> Result<()> {
    use DataType::{Int64, LargeUtf8, Utf8, Utf8View};

    for (string, words, nullable) in [
        (Utf8View, 0, false),
        (Utf8, 1, false),
        (LargeUtf8, 2, false),
        (Utf8View, 2, true),
    ] {
        let mut types = vec![string];
        types.resize(words + 1, Int64);
        // The string generator includes empty, inline and long keys with
        // identical prefixes. Each run spans three rows.
        let bits = (0..16_389)
            .map(|row| (row / 3 % 809) as u64)
            .collect::<Vec<_>>();
        // The nullable string needs an additional word for null bits.
        let no_nulls = vec![false; bits.len()];
        let nulls = (0..bits.len())
            .map(|i| nullable && i % 3 == 1)
            .collect::<Vec<_>>();
        let batch =
            RecordBatch::try_from_iter(types.iter().enumerate().map(|(i, ty)| {
                (
                    format!("k{i}"),
                    column(ty, &bits, if i == 0 { &nulls } else { &no_nulls }),
                )
            }))?;
        let schema = batch.schema();
        let batches = vec![
            vec![batch.slice(0, 8192)],
            vec![batch.slice(8192, bits.len() - 8192)],
        ];
        let input: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&batches, Arc::clone(&schema), None)?;
        let count = Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
                .schema(schema)
                .alias("rows")
                .build()?,
        );
        let keys = (0..types.len()).collect::<Vec<_>>();
        let make_plan = || {
            plan_over(
                Arc::clone(&input),
                keys.len(),
                &[Arc::clone(&count)],
                &keys,
                3,
            )
        };
        let expected = run(&make_plan()?, &context(session(8192, None))).await?;
        for preagg in [Preagg::Always, Preagg::Never] {
            let tuning = Tuning {
                own: false,
                local_bytes: 8192,
                preagg,
                ..Default::default()
            };
            let ctx = context(session(8192, Some(&tuning)));
            let plan = make_plan()?;
            let ran = run(&plan, &ctx).await?;
            assert!(ran.fused);
            assert_eq!(ran.partitions, expected.partitions);
            assert_eq!(
                rows_of(&plan, "fused_passed_rows") > 0,
                preagg == Preagg::Never
            );
            assert_eq!(ctx.memory_pool().reserved(), 0);
        }
    }
    Ok(())
}

/// Rows that share the string of their key are merged before they are hashed, whether they go
/// to the table or straight to their partitions, and whether they are counted or only told
/// apart. A batch with nulls is not merged.
#[tokio::test]
async fn string_groups_merge_the_views_of_a_batch() -> Result<()> {
    const ROWS: usize = 8192;
    const STRINGS: usize = 600;
    let strings = StringViewArray::from_iter_values((0..STRINGS).map(|i| match i % 3 {
        0 => format!("{i}"),
        1 => format!("a string of some length that ends in {i}"),
        // The same bytes elsewhere: another view of the string before.
        _ => format!("a string of some length that ends in {}", i - 1),
    }));
    let field = Field::new("k", DataType::Utf8View, true);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = |nulls: bool, seed: usize| {
        let rows = UInt32Array::from_iter((0..ROWS).map(|row| {
            (!nulls || row % 5 != 0).then_some(((row * 7 + seed) % STRINGS) as u32)
        }));
        let keys = arrow::compute::take(&strings, &rows, None)?;
        Ok::<_, DataFusionError>(RecordBatch::try_new(Arc::clone(&schema), vec![keys])?)
    };
    let batches = vec![
        vec![batch(false, 0)?, batch(true, 1)?],
        vec![batch(false, 2)?.slice(100, 5000), batch(false, 3)?],
    ];
    let merged = vec![vec![batch(false, 0)?], vec![batch(false, 2)?]];
    let make_plan = |batches: &[Vec<RecordBatch>], counted: bool| {
        let input: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(batches, Arc::clone(&schema), None)?;
        let count = AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
            .schema(Arc::clone(&schema))
            .alias("rows")
            .build()?;
        let aggs = if counted {
            vec![Arc::new(count)]
        } else {
            vec![]
        };
        plan_over(input, 1, &aggs, &[0], 3)
    };
    for (batches, sent, counted) in [
        (&batches, None, true),
        (&merged, Some(2 * STRINGS), true),
        (&batches, None, false),
        (&merged, Some(2 * STRINGS), false),
    ] {
        let expected =
            run(&make_plan(batches, counted)?, &context(session(ROWS, None))).await?;
        for preagg in [Preagg::Always, Preagg::Never, Preagg::Auto] {
            let tuning = Tuning {
                own: false,
                local_bytes: 8192,
                preagg,
                ..Default::default()
            };
            let ctx = context(session(ROWS, Some(&tuning)));
            let plan = make_plan(batches, counted)?;
            let ran = run(&plan, &ctx).await?;
            assert!(ran.fused);
            assert_eq!(ran.partitions, expected.partitions);
            if let (Preagg::Never, Some(sent)) = (preagg, sent) {
                assert_eq!(rows_of(&plan, "fused_passed_rows"), sent);
            }
            assert_eq!(ctx.memory_pool().reserved(), 0);
        }
    }
    Ok(())
}

/// COUNT(*) and COUNT(v) can both use the run length until a batch has
/// a null in v. The choice is per batch, even within one input partition.
#[tokio::test]
async fn count_runs_across_argument_validity_changes() -> Result<()> {
    let mut case = simple(5000, 1)?;
    case.keys = 1;
    case.hashed = vec![0];
    case.aggregates.truncate(2);
    let index = case.schema.index_of("v_i32")?;
    let first = &mut case.partitions[0][0];
    let mut columns = first.columns().to_vec();
    columns[index] = Arc::new(Int32Array::from_value(1, first.num_rows()));
    *first = RecordBatch::try_new(first.schema(), columns)?;
    assert!(case.partitions[0][1].column(index).null_count() > 0);
    let expected = run(&case.plan()?, &context(session(case.batch_size, None))).await?;
    let tuning = Tuning {
        own: false,
        raw: false,
        preagg: Preagg::Never,
        ..Default::default()
    };
    let plan = case.plan()?;
    let ran = run(&plan, &context(session(case.batch_size, Some(&tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(rows_of(&plan, "fused_passed_rows"), 5);
    assert_eq!(
        batches_to_sort_string(&ran.batches.concat()),
        batches_to_sort_string(&expected.batches.concat())
    );
    Ok(())
}

#[test]
fn statistics_put_groups_past_the_cache() -> Result<()> {
    use datafusion_common::stats::Precision;
    use datafusion_common::{ColumnStatistics, Statistics};
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::binary;

    use crate::test::exec::StatisticsExec;

    let schema = Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]);
    // A partial aggregation by `keys` over two tasks of `rows` rows, `distinct` values of
    // each column.
    let many = |rows: usize, distinct: [Option<usize>; 2], keys: &[&str]| {
        let column = |distinct: Option<usize>| ColumnStatistics {
            distinct_count: distinct.map_or(Precision::Absent, Precision::Inexact),
            ..ColumnStatistics::new_unknown()
        };
        let statistics = Statistics {
            num_rows: Precision::Inexact(rows),
            total_byte_size: Precision::Absent,
            column_statistics: distinct.map(column).to_vec(),
        };
        let input = Arc::new(StatisticsExec::new(statistics, schema.clone()));
        let schema = input.schema();
        let group_by = keys
            .iter()
            .map(|&key| {
                let expr = match key {
                    "a + 1" => {
                        binary(col("a", &schema)?, Operator::Plus, lit(1i64), &schema)?
                    }
                    _ => col(key, &schema)?,
                };
                Ok((expr, key.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let partial = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_by),
            vec![],
            vec![],
            input,
            schema,
        )?;
        let estimate = super::input_estimate(&partial).unwrap();
        assert_eq!(estimate.rows, rows);
        Ok::<_, DataFusionError>(estimate.many_groups)
    };
    assert!(many(10_000_000, [Some(1_000_000), None], &["a"])?);
    // Their product: 400 by 400 values.
    assert!(many(10_000_000, [Some(400), Some(400)], &["a", "b"])?);
    assert!(!many(10_000_000, [Some(400), Some(100)], &["a", "b"])?);
    // No task meets more groups than its rows.
    assert!(!many(100_000, [Some(1_000_000), None], &["a"])?);
    // Nothing is known of a key without a count, or of one that is not a column.
    assert!(!many(10_000_000, [Some(1_000_000), None], &["a", "b"])?);
    assert!(!many(10_000_000, [Some(1_000_000), None], &["a + 1"])?);
    Ok(())
}

/// The rows a metric of `plan` counted.
fn rows_of(plan: &Arc<AggregateExec>, name: &str) -> usize {
    let metrics = plan.metrics().unwrap();
    metrics.sum_by_name(name).map_or(0, |m| m.as_usize())
}

/// `rows` rows of the value columns of `case` with keys of `types` made by `key`, in
/// batches of 8192 rows over four input partitions.
fn with_keys(
    case: &mut Case,
    types: &[DataType],
    rows: usize,
    mut key: impl FnMut() -> (u64, bool),
) -> Result<()> {
    let batch = case.partitions.concat().swap_remove(0);
    for partition in &mut case.partitions {
        partition.clear();
    }
    for i in 0..rows / batch.num_rows() {
        let mut columns = batch.columns().to_vec();
        for (column, data_type) in columns.iter_mut().zip(types) {
            let (bits, nulls): (Vec<_>, Vec<_>) =
                (0..batch.num_rows()).map(|_| key()).unzip();
            *column = self::column(data_type, &bits, &nulls);
        }
        case.partitions[i % 4].push(RecordBatch::try_new(batch.schema(), columns)?);
    }
    Ok(())
}

/// The least seconds of `runs` runs of the plan of `case`, fused with `tuning` or not,
/// and the groups it gives.
async fn seconds(
    case: &Case,
    tuning: Option<&Tuning>,
    runs: usize,
) -> Result<(f64, usize)> {
    let mut best = (f64::MAX, 0);
    for _ in 0..runs {
        let plan = case.plan()?;
        let context = match setting("FUSED_MEMORY", case.memory.unwrap_or_default()) {
            0 => context(session(case.batch_size, tuning)),
            limit => limited(session(case.batch_size, tuning), limit)?,
        };
        let started = Instant::now();
        let streams = (0..case.outputs)
            .map(|partition| plan.execute(partition, Arc::clone(&context)))
            .collect::<Result<Vec<_>>>()?;
        let ran = try_join_all(streams.into_iter().map(collect)).await?;
        let groups = ran.iter().flatten().map(RecordBatch::num_rows).sum();
        best = (best.0.min(started.elapsed().as_secs_f64()), groups);
        if tuning.is_some() && setting("FUSED_METRICS", 0) != 0 {
            let metrics = plan.metrics().unwrap();
            let of = |name: &str| metrics.sum_by_name(name).map_or(0, |m| m.as_usize());
            println!(
                "  own {} partitioned {} passed {}",
                of("fused_own_rows"),
                of("fused_partitioned_rows"),
                of("fused_passed_rows"),
            );
        }
    }
    Ok(best)
}

/// What the measurements below take from the environment.
fn setting<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// How long the plan's own operators and the fused aggregation take over 4M rows of one
/// key column, by the number of its values: next to one another or, with `FUSED_SPARSE`,
/// all over the range of the type; one `count(*)` with `FUSED_NARROW`, or six aggregates.
/// `cargo test --profile release-nonlto ... time_groups -- --ignored --nocapture`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "a measurement"]
async fn time_groups() -> Result<()> {
    let step = match setting("FUSED_SPARSE", 0) {
        0 => 1,
        _ => 0x9e37_79b9_7f4a_7c15u64,
    };
    let runs = setting("FUSED_RUNS", 5);
    let only = setting("FUSED_VALUES", 0u64);
    for values in [300u64, 1000, 10_000, 100_000, 1_000_000, 1 << 40] {
        if only != 0 && only != values {
            continue;
        }
        let types = [DataType::Int64];
        let mut case = null_keys(&types, 8192, values, u32::MAX)?;
        if setting("FUSED_NARROW", 0) != 0 {
            case.aggregates.truncate(1);
        }
        let rng = &mut StdRng::seed_from_u64(values);
        with_keys(&mut case, &types, setting("FUSED_ROWS", 4_000_000), || {
            (rng.random_range(0..values).wrapping_mul(step), false)
        })?;
        let own_runs = if setting("FUSED_ONLY", 0) != 0 {
            1
        } else {
            runs
        };
        let (own, groups) = seconds(&case, None, own_runs).await?;
        let tuning = Tuning {
            local_bytes: setting("FUSED_LOCAL_BYTES", 64 << 10),
            own: setting("FUSED_OWN", 1) != 0,
            ..Default::default()
        };
        let (fused, fused_groups) = seconds(&case, Some(&tuning), runs).await?;
        assert_eq!(groups, fused_groups);
        println!(
            "{groups} groups: own {:.0} ms, fused {:.0} ms",
            own * 1e3,
            fused * 1e3
        );
    }
    Ok(())
}

/// How long the plan's own operators and the fused aggregation take over 4M rows with
/// null keys, in one map and as keys with a bit for each null.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "a measurement"]
async fn time_null_keys() -> Result<()> {
    use DataType::*;
    let shapes: [(&[DataType], u64, u32); 7] = [
        (&[Int64], 1000, 100),
        (&[Int64], 1000, 4),
        (&[Int64, Int32], 30, 4),
        (&[Int64], 1 << 40, 4),
        (&[Int64, Int32], 1 << 40, 100),
        (&[Int64, Int32], 1 << 40, 4),
        (&[Int64, Int32], 1 << 40, 2),
    ];
    let runs = setting("FUSED_RUNS", 5);
    for (types, values, one_null_in) in shapes {
        let mut case = null_keys(types, 8192, values, one_null_in)?;
        let rng = &mut StdRng::seed_from_u64(values);
        with_keys(&mut case, types, 4_000_000, || {
            (
                rng.random_range(0..values),
                rng.random_ratio(1, one_null_in),
            )
        })?;
        let (own, groups) = seconds(&case, None, runs).await?;
        let map = Tuning {
            null_keys: false,
            ..Default::default()
        };
        let (map, map_groups) = seconds(&case, Some(&map), runs).await?;
        let (bits, bits_groups) = seconds(&case, Some(&Tuning::default()), runs).await?;
        assert_eq!((groups, groups), (map_groups, bits_groups));
        println!(
            "{types:?}, {groups} groups, 1 in {one_null_in} null: own {:.0} ms, \
             one map {:.0} ms, bits {:.0} ms",
            own * 1e3,
            map * 1e3,
            bits * 1e3
        );
    }
    Ok(())
}

/// How long a small aggregation takes, fused and not: what a fused aggregation costs
/// before its first row.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "a measurement"]
async fn time_small() -> Result<()> {
    for (rows, inputs, outputs) in [(100, 1, 1), (100, 16, 16), (10_000, 16, 16)] {
        let mut case = null_keys(&[DataType::Int64], rows, 50, u32::MAX)?;
        let all = case.partitions.concat();
        case.partitions = vec![vec![]; inputs];
        for (i, batch) in all.into_iter().enumerate() {
            case.partitions[i % inputs].push(batch);
        }
        case.outputs = outputs;
        let (own, _) = seconds(&case, None, 1000).await?;
        let (fused, _) = seconds(&case, Some(&Tuning::default()), 1000).await?;
        println!(
            "{rows} rows, {inputs} to {outputs} partitions: own {:.0} us, fused {:.0} us",
            own * 1e6,
            fused * 1e6
        );
    }
    Ok(())
}

/// Fused by default, unless the session turns it off.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_unless_turned_off() -> Result<()> {
    let case = simple(50_000, 5000)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    assert!(!expected.fused);
    // Tuned, but turned off.
    let tuned = session(8192, Some(&case.tuning)).set_bool(FUSED, false);
    let ran = run(&case.plan()?, &context(tuned)).await?;
    assert!(!ran.fused);
    assert_eq!(ran.partitions, expected.partitions);

    let ran = run(
        &case.plan()?,
        &context(SessionConfig::new().with_batch_size(8192)),
    )
    .await?;
    assert!(ran.fused);
    assert_eq!(ran.partitions, expected.partitions);

    let ran = run(&case.plan()?, &context(session(8192, Some(&case.tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(ran.fallbacks, 0);
    assert_eq!(ran.partitions, expected.partitions);
    Ok(())
}

/// Phase 1 reads its input only once an output partition is read, as the exchange does:
/// what that input waits for, such as a hash join's dynamic filter, is in place by then.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_reads_its_input_when_its_output_is_read() -> Result<()> {
    let case = simple(50_000, 5000)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let plan = case.plan()?;
    let context = context(session(8192, Some(&case.tuning)));
    let streams = (0..case.outputs)
        .map(|partition| plan.execute(partition, Arc::clone(&context)))
        .collect::<Result<Vec<_>>>()?;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let read = |plan: &Arc<AggregateExec>| {
        plan.metrics()
            .and_then(|metrics| metrics.sum_by_name("fused_input_rows"))
            .map_or(0, |rows| rows.as_usize())
    };
    assert_eq!(read(&plan), 0);
    let ran = try_join_all(streams.into_iter().map(collect)).await?;
    assert_eq!(read(&plan), 50_000);
    let partitions = ran
        .iter()
        .map(|batches| batches_to_sort_string(batches))
        .collect::<Vec<_>>();
    assert_eq!(partitions, expected.partitions);
    Ok(())
}

/// A plan that is run again runs fused again, and gives the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_runs_again() -> Result<()> {
    let case = simple(20_000, 100)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let plan = case.plan()?;
    let context = context(session(8192, Some(&case.tuning)));
    for _ in 0..3 {
        let ran = run(&plan, &context).await?;
        assert!(ran.fused);
        assert_eq!(ran.partitions, expected.partitions);
    }
    Ok(())
}

/// Nearly every row is its own group and the pool holds only a fraction of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_spills_when_memory_runs_out() -> Result<()> {
    let case = simple(400_000, 1 << 40)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    for limit in [1 << 20, 4 << 20, 16 << 20] {
        let context = limited(session(8192, Some(&case.tuning)), limit)?;
        let plan = case.plan()?;
        let ran = run(&plan, &context).await?;
        assert!(ran.fused);
        assert_eq!(ran.fallbacks, 0, "limit {limit}");
        assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
        assert_eq!(context.runtime_env().disk_manager.used_disk_space(), 0);
        assert_eq!(ran.partitions, expected.partitions, "limit {limit}");
        assert_eq!(context.memory_pool().reserved(), 0, "limit {limit}");
    }
    Ok(())
}

/// Slice the arrays across input partitions, so a group may have several partials.
fn decimal_case(keys: Int64Array, values: Decimal128Array) -> Result<Case> {
    let rows = keys.len();
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", values.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(keys), Arc::new(values)],
    )?;
    let mut partitions = vec![vec![]; 4];
    let size = (rows / 4).clamp(1, 1023);
    for (i, start) in (0..rows).step_by(size).enumerate() {
        partitions[i % 4].push(batch.slice(start, size.min(rows - start)));
    }
    let aggregates = [avg_udaf(), sum_udaf(), count_udaf()]
        .into_iter()
        .map(|udaf| {
            let name = udaf.name().to_owned();
            AggregateExprBuilder::new(udaf, vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias(name)
                .build()
                .map(Arc::new)
        })
        .collect::<Result<_>>()?;
    Ok(Case {
        schema,
        keys: 1,
        partitions,
        names: vec![],
        aggregates,
        hashed: vec![0],
        outputs: 4,
        batch_size: 8192,
        tuning: Tuning::default(),
        memory: None,
        rows,
    })
}

#[tokio::test]
async fn fused_decimal_runs() -> Result<()> {
    // Repeated keys crossing slices, including a batch with null values.
    let keys = Int64Array::from_iter_values((0..8192).map(|i| i / 11));
    let values = Decimal128Array::from_iter(
        (0..8192).map(|i| (i != 2000).then_some((1_i128 << 65) - i)),
    )
    .with_precision_and_scale(21, 0)?;
    let mut case = decimal_case(keys, values)?;
    case.tuning.preagg = Preagg::Never;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let ran = run(&case.plan()?, &context(session(8192, Some(&case.tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(ran.partitions, expected.partitions);
    Ok(())
}

/// Positive and negative fractions, carry across words, cancellation, null keys
/// and an all-null group. AVG alone needs no flags word.
#[tokio::test]
async fn fused_decimal_states() -> Result<()> {
    let wide = 10_i128.pow(24);
    let keys = Int64Array::from_iter((0..128).map(|i| match i % 4 {
        3 => None,
        k => Some(k),
    }));
    let values = Decimal128Array::from_iter((0..128).map(|i| match i % 4 {
        0 => Some(i128::from(i == 0)),
        1 => Some(-i128::from(i == 1)),
        2 => None,
        _ => Some(if i < 64 { wide } else { -wide + 1 }),
    }))
    .with_precision_and_scale(25, 6)?;
    let mut case = decimal_case(keys, values)?;
    for n in [3, 1] {
        case.aggregates.truncate(n);
        let expected = run(&case.plan()?, &context(session(8192, None))).await?;
        for (preagg, null_keys, fallback_after_rows) in [
            (Preagg::Auto, true, usize::MAX),
            (Preagg::Always, true, usize::MAX),
            (Preagg::Never, false, usize::MAX),
            (Preagg::Never, true, 16),
        ] {
            let tuning = Tuning {
                preagg,
                null_keys,
                fallback_after_rows,
                remembers: false,
                priors: false,
                ..Tuning::default()
            };
            let ran = run(&case.plan()?, &context(session(8192, Some(&tuning)))).await?;
            assert!(ran.fused);
            assert_eq!(ran.fallbacks > 0, fallback_after_rows != usize::MAX);
            assert_eq!(ran.partitions, expected.partitions, "{tuning:?}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn fused_decimal_sum_wraps_and_wide_avg_declines() -> Result<()> {
    // Two such values overflow i128. A third cancels the carry. The
    // ordinary SUM wraps in both the update and the merge.
    let max = 10_i128.pow(38) - 1;
    let mut case = decimal_case(
        Int64Array::from(vec![0, 0, 0, 1, 1, 1]),
        Decimal128Array::from(vec![max, max, -max, -max, -max, max])
            .with_precision_and_scale(38, 0)?,
    )?;
    case.tuning.priors = false;
    case.aggregates.remove(0);
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let ran = run(&case.plan()?, &context(session(8192, Some(&case.tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(ran.partitions, expected.partitions);

    // Decimal128 result, but a Decimal256 sum in the partial state.
    let case = decimal_case(
        Int64Array::from(vec![0, 0]),
        Decimal128Array::from(vec![1, -2]).with_precision_and_scale(26, 2)?,
    )?;
    let ran = run(&case.plan()?, &context(session(8192, Some(&case.tuning)))).await?;
    assert!(!ran.fused);
    Ok(())
}

#[test]
fn fused_decimal_sizes_the_packed_output() {
    // 32 bytes per group, two outputs, one MiB per output.
    let fits = |groups| {
        super::InputEstimate {
            rows: 1_000_000,
            groups,
            many_groups: false,
        }
        .fuse_decimal(2, 32, 1 << 20)
    };
    assert!(fits(None));
    assert!(!fits(Some(super::CACHED_GROUPS)));
    assert!(fits(Some(65_536)));
    assert!(!fits(Some(65_537)));
    assert!(!fits(Some(usize::MAX)));
}

#[tokio::test]
async fn fused_decimal_remembers_a_reducing_partial_table() -> Result<()> {
    // Disable estimates so only observed group counts affect the choice.
    let mut case = decimal_groups(20_000, 97)?;
    case.tuning.priors = false;
    let ctx = context(session(8192, Some(&case.tuning)));
    let first = run(&case.plan()?, &ctx).await?;
    let second = run(&case.plan()?, &ctx).await?;
    assert!(first.fused);
    assert!(!second.fused);
    assert_eq!(first.partitions, second.partitions);
    // Unlike keys of several strings, with any number of outputs.
    case.outputs = STRINGS_STAY_FUSED_OUTPUTS;
    assert!(!run(&case.plan()?, &ctx).await?.fused);
    Ok(())
}

#[test]
fn fused_decimal_keeps_wide_string_keys_in_the_partial_table() -> Result<()> {
    let tuning = Tuning {
        priors: false,
        ..Tuning::default()
    };
    let ctx = context(session(8192, Some(&tuning)));
    for keys in [1, 2] {
        let mut fields = (0..keys)
            .map(|i| Field::new(format!("k{i}"), DataType::Utf8View, true))
            .collect::<Vec<_>>();
        fields.push(Field::new("v", DataType::Decimal128(15, 2), true));
        let schema = Arc::new(Schema::new(fields));
        let input =
            TestMemoryExec::try_new_exec(&[vec![], vec![]], Arc::clone(&schema), None)?;
        let sum = AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
            .schema(schema)
            .alias("total")
            .build()?;
        let hash = (0..keys).collect::<Vec<_>>();
        let plan = plan_over(input, keys, &[Arc::new(sum)], &hash, 2)?;
        assert_eq!(super::try_plan(&plan, &ctx).is_some(), keys == 1);
    }
    Ok(())
}

/// A name and matching state type do not authorize wrapping addition.
#[test]
fn fused_decimal_requires_sum_contract() -> Result<()> {
    use datafusion_expr::{Volatility, create_udaf};

    let mut case = decimal_groups(100, 10)?;
    let result = DataType::Decimal128(17, 2);
    let custom = create_udaf(
        "sum",
        vec![DataType::Decimal128(7, 2)],
        Arc::new(result.clone()),
        Volatility::Immutable,
        Arc::new(|_| unreachable!("planning only")),
        Arc::new(vec![result]),
    );
    let expr = AggregateExprBuilder::new(Arc::new(custom), vec![col("v", &case.schema)?])
        .schema(Arc::clone(&case.schema))
        .alias("custom")
        .build()?;
    case.tuning.priors = false;
    let ctx = context(session(8192, Some(&case.tuning)));
    case.aggregates = vec![Arc::clone(&case.aggregates[1])];
    assert!(super::try_plan(case.plan()?.as_ref(), &ctx).is_some());
    case.aggregates = vec![Arc::new(expr)];
    assert!(super::try_plan(case.plan()?.as_ref(), &ctx).is_none());
    Ok(())
}

fn decimal_groups(rows: usize, groups: i64) -> Result<Case> {
    let mut rng = StdRng::seed_from_u64(371);
    let keys =
        Int64Array::from_iter_values((0..rows).map(|_| rng.random_range(0..groups)));
    let values = Decimal128Array::from_iter(
        (0..rows).map(|i| (i % 19 != 0).then(|| rng.random_range(-999_999..=999_999))),
    )
    .with_precision_and_scale(7, 2)?;
    decimal_case(keys, values)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_decimal_spill() -> Result<()> {
    let mut case = decimal_groups(100_000, 1 << 40)?;
    case.tuning.remembers = false;
    case.tuning.priors = false;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let plan = case.plan()?;
    let ctx = limited(session(8192, Some(&case.tuning)), 1 << 20)?;
    let ran = run(&plan, &ctx).await?;
    assert!(ran.fused);
    assert_eq!(ran.fallbacks, 0);
    assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
    assert_eq!(ran.partitions, expected.partitions);
    assert_eq!(ctx.memory_pool().reserved(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "a measurement"]
async fn time_decimal_groups() -> Result<()> {
    let runs = setting("FUSED_RUNS", 5);
    for values in [300, 100_000, 1 << 40] {
        let case = decimal_groups(setting("FUSED_ROWS", 4_000_000), values)?;
        let (own, groups) = seconds(&case, None, runs).await?;
        let (fused, fused_groups) = seconds(&case, Some(&case.tuning), runs).await?;
        assert_eq!(groups, fused_groups);
        println!(
            "{groups} groups: own {:.1} ms, fused {:.1} ms",
            own * 1e3,
            fused * 1e3
        );
    }
    Ok(())
}

fn scrambled_sum() -> Result<Case> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]));
    let sum = Arc::new(
        AggregateExprBuilder::new(sum_udaf(), vec![col("value", &schema)?])
            .schema(Arc::clone(&schema))
            .alias("total")
            .build()?,
    );
    let mut batches = vec![];
    for start in (1..=100_000i64).step_by(128) {
        let values = start..(start + 128).min(100_001);
        let keys = values.clone().map(|value| value * 7 % 100_000);
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(keys)),
                Arc::new(Int64Array::from_iter_values(values)),
            ],
        )?);
    }
    Ok(Case {
        schema,
        keys: 1,
        partitions: vec![batches],
        names: vec![],
        aggregates: vec![sum],
        hashed: vec![0],
        outputs: 4,
        batch_size: 128,
        tuning: Tuning::default(),
        memory: Some(1 << 20),
        rows: 100_000,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measurement"]
async fn time_scrambled_sum() -> Result<()> {
    let case = scrambled_sum()?;
    let runs = setting("FUSED_RUNS", 5);
    let (own, groups) = seconds(&case, None, runs).await?;
    let (fused, fused_groups) = seconds(&case, Some(&case.tuning), runs).await?;
    assert_eq!(groups, fused_groups);
    println!(
        "{groups} groups: own {:.1} ms, fused {:.1} ms",
        own * 1e3,
        fused * 1e3
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_spills_scrambled_sum_in_small_batches() -> Result<()> {
    let case = scrambled_sum()?;
    let expected = run(&case.plan()?, &context(session(128, None))).await?;
    let plan = case.plan()?;
    let context = limited(session(128, Some(&case.tuning)), 1 << 20)?;
    let ran = run(&plan, &context).await?;
    assert!(ran.fused);
    assert_eq!(ran.fallbacks, 0);
    assert_eq!(ran.partitions, expected.partitions);
    let metrics = plan.metrics().unwrap();
    assert!(metrics.spilled_bytes().unwrap_or(0) > 0);
    assert!((1..256).contains(&metrics.spill_count().unwrap_or(0)));
    assert_eq!(context.memory_pool().reserved(), 0);
    assert_eq!(context.runtime_env().disk_manager.used_disk_space(), 0);
    Ok(())
}

/// Rows that take many times the memory and groups that fit it stay in memory; groups that do not
/// go to disk.
#[tokio::test]
async fn fused_aggregates_partitions_before_spilling() -> Result<()> {
    // One key column, without and with nulls.
    for null_every in [u32::MAX, 5] {
        for (groups, spills) in [(4_000, false), (1 << 50, true)] {
            let mut case = null_keys(&[DataType::Int64], 160_000, groups, null_every)?;
            // While one reader lags, others can fill the headroom of a compaction
            // round and legitimately spill. Use one reader for the no-spill assertion.
            if !spills {
                case.partitions = vec![case.partitions.concat()];
            }
            case.tuning.own = false;
            case.tuning.preagg = Preagg::Never;
            let expected = run(&case.plan()?, &context(session(8192, None))).await?;
            for compact in [true, false] {
                case.tuning.compact = compact;
                let context = limited(session(8192, Some(&case.tuning)), 3 << 20)?;
                let plan = case.plan()?;
                let ran = run(&plan, &context).await?;
                assert!(ran.fused);
                assert_eq!(ran.fallbacks, 0);
                assert_eq!(ran.partitions, expected.partitions);
                let spilled = plan.metrics().unwrap().spilled_bytes().unwrap_or(0);
                assert_eq!(spilled > 0, spills || !compact, "{groups} groups");
                if compact && !spills {
                    assert!(rows_of(&plan, "fused_compacted_rows") > 80_000);
                }
                assert_eq!(context.memory_pool().reserved(), 0);
                assert_eq!(context.runtime_env().disk_manager.used_disk_space(), 0);
            }
        }
    }
    Ok(())
}

/// Groups that take most of the memory leave little room for new rows. A round frees less then,
/// and still less work than writing the rows that follow to disk and reading them again.
#[tokio::test]
async fn fused_keeps_groups_that_take_most_of_the_memory() -> Result<()> {
    let mut case = null_keys(&[DataType::Int64], 400_000, 55_000, u32::MAX)?;
    case.tuning.own = false;
    case.tuning.preagg = Preagg::Never;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let context = limited(session(8192, Some(&case.tuning)), 8 << 20)?;
    let plan = case.plan()?;
    let ran = run(&plan, &context).await?;
    assert_eq!(ran.fallbacks, 0);
    assert_eq!(ran.partitions, expected.partitions);
    assert_eq!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0), 0);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

/// Rounds keep the groups in memory without a disk too, where the final aggregation would fail.
#[tokio::test]
async fn fused_aggregates_partitions_without_a_disk() -> Result<()> {
    use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};

    let mut case = null_keys(&[DataType::Int64], 160_000, 4_000, u32::MAX)?;
    case.tuning.own = false;
    case.tuning.preagg = Preagg::Never;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(FairSpillPool::new(3 << 20)))
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        )
        .build_arc()?;
    let context = Arc::new(
        TaskContext::default()
            .with_session_config(session(8192, Some(&case.tuning)))
            .with_runtime(runtime),
    );
    let plan = case.plan()?;
    let ran = run(&plan, &context).await?;
    assert!(ran.fused);
    assert_eq!(ran.fallbacks, 0);
    assert_eq!(ran.partitions, expected.partitions);
    assert!(rows_of(&plan, "fused_compacted_rows") > 80_000);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_streams_reducing_partials_before_spilling() -> Result<()> {
    let mut case = null_keys(&[DataType::Int64], 400_000, 10_000, u32::MAX)?;
    // Compaction could keep the groups in memory.
    case.tuning.compact = false;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let context = limited(session(8192, Some(&case.tuning)), 4 << 20)?;
    let plan = case.plan()?;
    let ran = run(&plan, &context).await?;
    assert_eq!(ran.fallbacks, case.outputs);
    assert_eq!(ran.partitions, expected.partitions);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

/// A short reducing prefix is followed by unique keys, with or without
/// one hot key. The hot key keeps the local table active. Only the
/// input that bypasses the table should invalidate the early sample.
#[tokio::test]
async fn fused_spills_after_a_reducing_prefix_stops_reducing() -> Result<()> {
    for hot_key in [false, true] {
        let mut case = null_keys(&[DataType::Int64], 4000, 1, u32::MAX)?;
        case.aggregates.truncate(1); // COUNT(*)
        case.tuning.probe_rows = 1000;
        case.tuning.min_hit_inverse = if hot_key { 8 } else { 2 };
        case.tuning.remembers = false;
        // Compaction could keep the hot key's rows in memory.
        case.tuning.compact = false;
        case.rows = 320_000;
        let mut next_key = 1000_i64;
        for partition in &mut case.partitions {
            let mut columns = partition[0].columns().to_vec();
            partition.clear();
            for batch in 0..80 {
                columns[0] = Arc::new(Int64Array::from_iter_values((0..1000).map(|i| {
                    if batch == 0 {
                        i % 600
                    } else if hot_key && i % 4 == 0 {
                        0
                    } else {
                        next_key += 1;
                        next_key
                    }
                })));
                partition.push(RecordBatch::try_new(
                    Arc::clone(&case.schema),
                    columns.clone(),
                )?);
            }
        }
        let expected = run(&case.plan()?, &context(session(8192, None))).await?;
        // The hot key's rows are merged early, so the rest takes less.
        let memory = if hot_key { 2 << 20 } else { 4 << 20 };
        let task = limited(session(8192, Some(&case.tuning)), memory)?;
        let plan = case.plan()?;
        let ran = run(&plan, &task).await?;
        assert!(ran.fused);
        assert_eq!(rows_of(&plan, "fused_own_rows"), 4000);
        if hot_key {
            assert_eq!(rows_of(&plan, "fused_passed_rows"), 0);
            assert_eq!(ran.fallbacks, case.outputs);
        } else {
            assert!(rows_of(&plan, "fused_passed_rows") > case.rows / 2);
            assert_eq!(ran.fallbacks, 0);
            assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
        }
        assert_eq!(ran.partitions, expected.partitions);
        assert_eq!(task.memory_pool().reserved(), 0);
        assert_eq!(task.runtime_env().disk_manager.used_disk_space(), 0);
    }
    Ok(())
}

#[test]
fn streaming_budget_includes_finished_tasks_and_largest_partial() -> Result<()> {
    let case = null_keys(&[DataType::Utf8View], 4000, 100, 10)?;
    let states = &case.partitions[0][0];
    let bytes = states.get_array_memory_size();
    let context = limited(session(8192, Some(&case.tuning)), 8 * bytes)?;
    let plan = super::try_plan(case.plan()?.as_ref(), &context).unwrap();
    let spill = super::spill::Spill::new(&plan, &context, &Default::default()).unwrap();

    // With no reduction, prefer packed spill. A 50% duplicate rate
    // projects twice the sampled bytes, leaving another two for strings.
    let groups = states.num_rows();
    spill.observe_partial(groups, groups, bytes);
    assert!(!spill.prefers_streaming(0, 4 * bytes));
    spill.observe_partial(2 * groups, groups, bytes);
    assert!(spill.prefers_streaming(2 * bytes, 4 * bytes));
    assert!(!spill.prefers_streaming(2 * bytes + 1, 4 * bytes));

    // A more optimistic sample and a task transferring its strings to
    // the partitions must not increase the remaining budget.
    spill.observe_partial(4 * groups, groups, bytes);
    spill.hand_over_strings(bytes);
    // Under external pressure the releasable blocks can be the tighter limit.
    assert!(spill.prefers_streaming(bytes, 2 * bytes));
    assert!(!spill.prefers_streaming(bytes, 2 * bytes - 1));
    assert!(!spill.prefers_streaming(bytes + 1, 4 * bytes));

    // Another task can finish its reducing partial after the estimate
    // was invalidated. Its sample cannot make streaming look safe again.
    spill.invalidate_partial();
    spill.observe_partial(4 * groups, groups, bytes);
    assert!(!spill.prefers_streaming(0, 4 * bytes));
    Ok(())
}

/// A reducing first batch suggests streaming. Later batches can pin much
/// more memory than that sample, even after the partial table is gone.
#[tokio::test]
async fn fused_spills_when_strings_outgrow_a_reducing_partial() -> Result<()> {
    let mut case = null_keys(&[DataType::Utf8View], 40_000, 1, u32::MAX)?;
    case.aggregates.truncate(1);
    case.tuning.probe_rows = 1000;
    case.tuning.min_hit_inverse = 2;
    case.tuning.remembers = false;
    let prefix = "x".repeat(256);
    for (task, partition) in case.partitions.iter_mut().enumerate() {
        for (batch_index, batch) in partition.iter_mut().enumerate() {
            let mut columns = batch.columns().to_vec();
            columns[0] = Arc::new(StringViewArray::from_iter_values(
                (0..batch.num_rows()).map(|i| {
                    if batch_index == 0 {
                        format!("{}", i % 600)
                    } else {
                        format!("{prefix}-{task}-{batch_index}-{i}")
                    }
                }),
            ));
            *batch = RecordBatch::try_new(batch.schema(), columns)?;
        }
    }
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let context = limited(session(8192, Some(&case.tuning)), 6 << 20)?;
    let plan = case.plan()?;
    let ran = run(&plan, &context).await?;
    assert!(ran.fused);
    assert_eq!(rows_of(&plan, "fused_own_rows"), 4000);
    assert_eq!(ran.fallbacks, 0);
    assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
    assert_eq!(ran.partitions, expected.partitions);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

#[test]
fn fused_topk_passes_tied_runs_and_resumes_pruning() {
    use super::{BUILD_ROWS, TopKBound, TopKHint};
    use datafusion_execution::memory_pool::MemoryConsumer;
    use std::cell::Cell;

    let new_bound = |keep_ties| TopKBound {
        hint: TopKHint {
            index: 0,
            fetch: 2,
            options: Default::default(),
            keep_ties,
        },
        best: Default::default(),
        probe_ties: false,
        skipped: 0,
        pruned: Default::default(),
        _reservation: MemoryConsumer::new("test")
            .register(TaskContext::default().memory_pool()),
    };
    // Use the rank itself as the head. Smaller ranks win.
    let rank = |head: usize| head as u128;
    let mut bound = new_bound(true);
    let mut first = vec![10, 10];
    bound.retain(&mut first, rank);

    // Both a winner and a loser lie between probes. The whole run must
    // reach the sort, including the winner absent from the heap.
    let mut tied = vec![10; BUILD_ROWS];
    tied[1] = 1;
    tied[2] = 20;
    let calls = Cell::new(0);
    bound.retain(&mut tied, |head| {
        calls.set(calls.get() + 1);
        rank(head)
    });
    assert!(calls.get() < BUILD_ROWS);
    assert_eq!(tied.len(), BUILD_ROWS);
    assert_eq!(&tied[1..3], &[1, 20]);
    assert_eq!(bound.skipped, 0);

    let mut next = vec![11; BUILD_ROWS];
    next[1] = 3;
    bound.retain(&mut next, rank);
    assert_eq!(next, [3]);
    assert_eq!(bound.skipped, BUILD_ROWS - 1);
    assert!(!bound.probe_ties);

    // Without secondary keys an equal rank can be discarded.
    let mut bound = new_bound(false);
    bound.retain(&mut first, rank);
    let mut equal = vec![10; BUILD_ROWS];
    bound.retain(&mut equal, rank);
    assert!(equal.is_empty());
}

/// Long strings that differ but have one hash, length and start are told apart, and only the
/// counts of groups that hold one string reach the bound.
#[test]
fn strings_of_one_hash_are_told_apart_where_it_matters() -> Result<()> {
    use super::{BUILD_ROWS, PartBuf, Partition, Phase2, TopKHint};
    use arrow::array::AsArray;
    use arrow::datatypes::Int64Type;
    use datafusion_execution::memory_pool::MemoryConsumer;
    use std::collections::HashMap;

    const FETCH: usize = 5;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "k",
        DataType::Utf8View,
        false,
    )]));
    let input = TestMemoryExec::try_new_exec(&[vec![]], Arc::clone(&schema), None)?;
    let count = AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
        .schema(schema)
        .alias("rows")
        .build()?;
    let mut agg = (*plan_over(input, 1, &[Arc::new(count)], &[0], 1)?).clone();
    agg.set_fused_topk(TopKHint {
        index: 0,
        fetch: FETCH,
        options: arrow::compute::SortOptions::new(true, false),
        keep_ties: false,
    });
    let context = context(session(BUILD_ROWS, Some(&Tuning::default())));
    let plan = Arc::new(super::try_plan(&agg, &context).unwrap());
    let texts = (0..3000)
        .map(|i| match i % 7 {
            0 => format!("{i}"),
            _ => format!("a string of some length that ends in {i:04}"),
        })
        .collect::<Vec<_>>();
    let held = MemoryConsumer::new("test").register(context.memory_pool());

    // The first strings of a part have large counts. With few hashes, many share one.
    for (hashes, agree) in [(u64::MAX, true), (255, false), (1, false)] {
        let rng = &mut StdRng::seed_from_u64(hashes);
        let mut phase2 = Phase2::for_output(Arc::clone(&plan), &held);
        assert!(phase2.alike);
        let (mut batches, mut all) = (vec![], HashMap::new());
        let mut told_apart = false;
        for part in 0..4 {
            let strings = &texts[part * 750..][..750];
            let mut states = vec![];
            for _ in 0..3 {
                let mut buf = PartBuf::default();
                for _ in 0..2 {
                    let mut block = vec![];
                    for _ in 0..1000 {
                        let index = rng.random_range(0..strings.len());
                        let text = &strings[index];
                        let count = if index < 9 {
                            rng.random_range(1..500)
                        } else {
                            rng.random_range(1..4)
                        };
                        *all.entry(text.as_str()).or_insert(0) += count as i64;
                        let view = unsafe { super::make_view(text.as_ptr(), text.len()) };
                        let (first, mut second) = super::view_words(view);
                        if text.len() > super::INLINE_BYTES {
                            second = text.as_ptr() as u64;
                        }
                        let hash = super::mix((part * 750 + index) as u64 & hashes);
                        block.extend([hash, first, second, count]);
                    }
                    buf.rows += 1000;
                    buf.full.push(block);
                }
                states.push(buf);
            }
            assert_eq!(plan.stride(), 4);
            let words = |part: &Partition| {
                let blocks = part.states.iter().flat_map(|buf| &buf.full);
                blocks.flatten().copied().collect::<Vec<_>>()
            };
            let mut states = Partition::new(states, vec![]);
            let before = words(&states);
            // A bound of its own: this must not change the one below.
            let mut trial = Phase2::for_output(Arc::clone(&plan), &held);
            if !trial.aggregate_alike::<1>(&mut states)? {
                told_apart = true;
                assert!(trial.topk.as_ref().unwrap().best.is_empty());
                assert_eq!(trial.topk.as_ref().unwrap().skipped, 0);
            } else {
                trial.take_apart::<1>(&states);
            }
            assert_eq!(words(&states), before);
            phase2.reduce(states, BUILD_ROWS, &mut batches)?;
        }
        assert_eq!(told_apart, !agree);
        phase2.flush(BUILD_ROWS, &mut batches)?;
        let mut counts = vec![];
        for batch in &batches {
            let texts = batch.column(0).as_string_view();
            for (text, count) in texts
                .iter()
                .zip(batch.column(1).as_primitive::<Int64Type>())
            {
                assert_eq!(all[text.unwrap()], count.unwrap(), "{hashes}");
                counts.push(count.unwrap());
            }
        }
        assert!(counts.len() < all.len());
        let mut expected = all.into_values().collect::<Vec<_>>();
        expected.sort_unstable_by(|a, b| b.cmp(a));
        counts.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(counts[..FETCH], expected[..FETCH], "{hashes}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_topk_prunes_only_completed_groups() -> Result<()> {
    use arrow::compute::{
        SortOptions, concat_batches, lexsort_to_indices, take_record_batch,
    };
    use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr};

    // With counts alone, long strings are compared only in the groups that are left.
    for (spill, counts) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut case = if spill || counts {
            null_keys(&[DataType::Utf8View, DataType::Int64], 50_000, 400, 5)?
        } else {
            simple(32_000, 1 << 32)?
        };
        case.aggregates.remove(3);
        if counts {
            case.aggregates.truncate(2);
        }
        case.tuning.own = false;
        case.tuning.preagg = Preagg::Never;
        case.tuning.partition_bits = 0;
        let reference = case.plan()?;
        let schema = reference.schema();
        let expected = run(&reference, &context(session(8192, None))).await?;
        let expected = concat_batches(&schema, expected.batches.iter().flatten())?;
        let mut pruned = 0;
        for (name, descending, nulls_first) in [
            ("rows", true, false),
            ("count", false, true),
            ("sum", true, false),
            ("sum", false, true),
            ("max", true, true),
        ] {
            if schema.index_of(name).is_err() {
                continue;
            }
            let fetch = 17;
            let order = LexOrdering::from([
                PhysicalSortExpr::new(
                    col(name, &schema)?,
                    SortOptions::new(descending, nulls_first),
                ),
                PhysicalSortExpr::new_default(col("k1", &schema)?),
                PhysicalSortExpr::new_default(col("k0", &schema)?),
            ]);
            let winners = |batch: &RecordBatch| -> Result<RecordBatch> {
                let keys = order
                    .iter()
                    .map(|sort| sort.evaluate_to_sort_column(batch))
                    .collect::<Result<Vec<_>>>()?;
                let indices = lexsort_to_indices(&keys, Some(fetch))?;
                Ok(take_record_batch(batch, &indices)?)
            };
            let plan = Arc::new(
                (*case.plan()?)
                    .clone()
                    .try_optimize_fused_topk(fetch, &order)
                    .unwrap(),
            );
            let config = session(257, Some(&case.tuning));
            let context = if spill {
                limited(config, 1 << 20)?
            } else {
                context(config)
            };
            let ran = run(&plan, &context).await?;
            assert!(ran.fused);
            assert_eq!(ran.fallbacks, 0);
            let actual = concat_batches(&schema, ran.batches.iter().flatten())?;
            assert_eq!(
                winners(&actual)?,
                winners(&expected)?,
                "{name}, spill={spill}, counts={counts}"
            );
            let skipped = rows_of(&plan, "fused_topk_pruned");
            assert_eq!(actual.num_rows() + skipped, expected.num_rows());
            pruned += skipped;
            if spill {
                assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
                assert_eq!(context.runtime_env().disk_manager.used_disk_space(), 0);
            } else {
                assert!(rows_of(&plan, "fused_passed_rows") > 0);
                let raw = super::try_plan(&plan, &context).unwrap().raw;
                assert_eq!(raw.is_some(), !counts);
            }
            assert_eq!(context.memory_pool().reserved(), 0);
        }
        assert!(pruned > 0);
    }
    Ok(())
}

/// Where the partial aggregations ran elsewhere, a final one that goes on fused still leaves
/// out the groups that can't be of the first few.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn final_aggregations_that_go_on_fused_prune_for_topk() -> Result<()> {
    use arrow::array::AsArray;
    use arrow::compute::SortOptions;
    use arrow::datatypes::Int64Type;
    use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr};

    const FETCH: usize = 9;
    let mut case = simple(32_000, 1 << 13)?;
    case.tuning.go_on_groups = 0;
    let plan = elsewhere(case.plan()?.as_ref(), 1024).await?;
    let schema = plan.schema();
    let firsts = |ran: &Ran| -> Vec<i64> {
        let index = schema.index_of("rows").unwrap();
        let mut counts = (ran.batches.iter().flatten())
            .flat_map(|batch| batch.column(index).as_primitive::<Int64Type>().values())
            .copied()
            .collect::<Vec<_>>();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts.truncate(FETCH);
        counts
    };
    let expected = run(&plan, &context(session(1024, None))).await?;
    let order = LexOrdering::from([PhysicalSortExpr::new(
        col("rows", &schema)?,
        SortOptions::new(true, false),
    )]);
    let pruning = again(&plan)?
        .as_ref()
        .clone()
        .try_optimize_fused_topk(FETCH, &order)
        .map(Arc::new)
        .unwrap();
    // The ordinary operator ignores the hint.
    let ordinary = run(&pruning, &context(session(1024, None))).await?;
    assert_eq!(ordinary.partitions, expected.partitions);
    let pruning = again(&pruning)?;
    let ran = run(&pruning, &context(session(1024, Some(&case.tuning)))).await?;
    assert!(went_on(&pruning));
    let rows = |ran: &Ran| {
        ran.batches
            .iter()
            .flatten()
            .map(|b| b.num_rows())
            .sum::<usize>()
    };
    let pruned = rows_of(&pruning, "fused_topk_pruned");
    assert!(pruned > 0);
    assert_eq!(rows(&ran) + pruned, rows(&expected));
    assert_eq!(firsts(&ran), firsts(&expected));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_repartitions_large_spills() -> Result<()> {
    for (types, values) in [
        (vec![DataType::Utf8View, DataType::Int64], 1),
        (vec![DataType::Utf8View, DataType::Int64], 1 << 50),
        (vec![DataType::Int64], 10_000),
    ] {
        let mut case = null_keys(&types, 50_000, values, 5)?;
        case.tuning.partition_bits = 0;
        case.tuning.own = false;
        case.tuning.preagg = Preagg::Never;
        // Compaction could keep the groups in memory.
        case.tuning.compact = false;
        let expected = one_row_at_a_time(&case)?;
        let plan = case.plan()?;
        let context = limited(session(257, Some(&case.tuning)), 1 << 20)?;
        for _ in 0..2 {
            let ran = run(&plan, &context).await?;
            assert!(ran.fused);
            assert_eq!(ran.fallbacks, 0);
            assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
            assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
            assert_eq!(context.runtime_env().disk_manager.used_disk_space(), 0);
            assert_eq!(context.memory_pool().reserved(), 0);
        }
    }
    Ok(())
}

/// Partitions larger than a window are read whole where the pool has room, not split into
/// files that hold their rows again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_reads_large_spills_whole_where_they_fit() -> Result<()> {
    const ROWS: usize = 200_000;
    for types in [
        vec![DataType::Int64, DataType::Int64],
        vec![DataType::Utf8View, DataType::Int64],
    ] {
        let mut case = null_keys(&types, ROWS, 1 << 50, 5)?;
        case.tuning.partition_bits = 5;
        case.tuning.own = false;
        case.tuning.preagg = Preagg::Never;
        case.tuning.replay_bytes = 128 << 10;
        let expected = one_row_at_a_time(&case)?;
        let plan = case.plan()?;
        let context = limited(session(257, Some(&case.tuning)), 10 << 20)?;
        let ran = run(&plan, &context).await?;
        assert!(ran.fused);
        assert_eq!(ran.fallbacks, 0);
        assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
        let metrics = plan.metrics().unwrap();
        let rows = metrics.spilled_rows().unwrap_or(0);
        // The pool may be short of room for a few of them.
        assert!(rows > ROWS / 2 && rows < ROWS + ROWS / 4, "{rows}");
        assert_eq!(context.memory_pool().reserved(), 0);
    }
    Ok(())
}

#[test]
fn string_views_share_dense_buffers_but_compact_sparse_ones() -> Result<()> {
    use arrow::array::AsArray;
    use arrow::buffer::Buffer;
    let texts = ["prefix-🌲-0123456789", "prefix-\0-0123456789"];
    for sparse in [false, true] {
        let mut buffers = vec![];
        let pairs = texts.map(|text| {
            let mut bytes =
                Vec::with_capacity(if sparse { 4096 } else { text.len() + 1 });
            bytes.push(0);
            bytes.extend_from_slice(text.as_bytes());
            let buffer = Buffer::from_vec(bytes);
            let address = buffer[1..].as_ptr();
            buffers.push(buffer);
            let first = unsafe { super::make_view(address, text.len()) } as u64;
            [first, address as u64]
        });
        buffers.sort_unstable_by_key(Buffer::as_ptr);
        let rows = pairs.each_ref().map(|pair| pair.as_ptr() as usize);
        let output = unsafe {
            super::build_strings(&DataType::Utf8View, &rows, 0, None, &buffers)?
        };
        drop(buffers);
        let views = output.as_string_view();
        for (index, text) in texts.iter().enumerate() {
            let value = views.value(index);
            assert_eq!(value, *text);
            assert_eq!(value.as_ptr() as u64 == pairs[index][1], !sparse);
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_string_keys_and_extrema() -> Result<()> {
    use DataType::*;
    for keys in [&[Int32][..], &[Utf8View, Int32, LargeUtf8, Utf8]] {
        let mut types = keys.to_vec();
        types.extend([Utf8View, LargeUtf8, Utf8]);
        let values = if keys.len() == 1 { 5000 } else { 11 };
        let mut case = null_keys(&types, 20000, values, 5)?;
        case.keys = keys.len();
        case.hashed.truncate(case.keys);
        for index in case.keys..types.len() {
            let argument = col(&format!("k{index}"), &case.schema)?;
            for function in [min_udaf(), max_udaf()] {
                let alias = format!("{}_k{index}", function.name());
                case.aggregates.push(Arc::new(
                    AggregateExprBuilder::new(function, vec![Arc::clone(&argument)])
                        .schema(Arc::clone(&case.schema))
                        .alias(alias)
                        .build()?,
                ));
            }
        }
        let expected = run(&case.plan()?, &context(session(123, None))).await?;
        let disabled = Tuning {
            strings: false,
            ..Default::default()
        };
        let ran = run(&case.plan()?, &context(session(123, Some(&disabled)))).await?;
        assert!(!ran.fused);
        assert_eq!(ran.partitions, expected.partitions);
        let fallback = Tuning {
            preagg: Preagg::Always,
            fallback_after_rows: 1000,
            ..Default::default()
        };
        let ran = run(&case.plan()?, &context(session(123, Some(&fallback)))).await?;
        assert_eq!(ran.fallbacks, case.outputs);
        assert_eq!(ran.partitions, expected.partitions);
        for (preagg, spill) in [
            (Preagg::Always, false),
            (Preagg::Auto, false),
            (Preagg::Never, false),
            (Preagg::Never, true),
        ] {
            let tuning = Tuning {
                preagg,
                strings: true,
                probe_rows: 256,
                partition_bits: 0,
                ..Default::default()
            };
            let config = session(123, Some(&tuning));
            let context = if spill {
                limited(config, 1 << 20)?
            } else {
                context(config)
            };
            let plan = case.plan()?;
            let ran = run(&plan, &context).await?;
            let what = format!("{keys:?} {preagg:?} spill={spill}");
            assert!(ran.fused, "{what}");
            assert!(ran.partitions == expected.partitions, "{what}");
            assert!(in_their_partitions(&case, &ran)?, "{what}");
            if spill {
                assert!(
                    plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0,
                    "{what}"
                );
                assert_eq!(ran.fallbacks, 0, "{what}");
            }
            assert_eq!(context.memory_pool().reserved(), 0, "{what}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_spill_handles_oversized_strings() -> Result<()> {
    let mut case = null_keys(&[DataType::Utf8View], 32, 1, 5)?;
    case.tuning.partition_bits = 0;
    case.tuning.own = false;
    case.tuning.preagg = Preagg::Never;
    let long = "🌲".repeat(40_000);
    let keys: Vec<_> = (0..8).map(|index| format!("{long}{index}")).collect();
    for batch in case.partitions.iter_mut().flatten() {
        let mut columns = batch.columns().to_vec();
        columns[0] = Arc::new(StringViewArray::from_iter((0..batch.num_rows()).map(
            |index| match index % 4 {
                0 => None,
                1 => Some("short"),
                _ => Some(keys[index / 4].as_str()),
            },
        )));
        *batch = RecordBatch::try_new(batch.schema(), columns)?;
    }
    let expected = one_row_at_a_time(&case)?;
    let plan = case.plan()?;
    let context = limited(session(257, Some(&case.tuning)), 1 << 20)?;
    let ran = run(&plan, &context).await?;
    assert_eq!(ran.fallbacks, 0);
    assert!(plan.metrics().unwrap().spilled_bytes().unwrap_or(0) > 0);
    assert_eq!(batches_to_sort_string(&ran.batches.concat()), expected);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_spill_releases_resources_on_error_or_cancellation() -> Result<()> {
    use futures::StreamExt;

    let mut case = simple(40_000, 1 << 40)?;
    for (cancel, spread) in [(false, false), (true, false), (false, true), (true, true)] {
        if spread && !cancel {
            spread_inputs(&mut case);
        }
        let config = session(257, Some(&case.tuning));
        let pool = Arc::new(ReclaimingPool {
            at: 2 << 20,
            ..Default::default()
        });
        let context = if spread {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&pool) as _)
                .build_arc()?;
            Arc::new(
                TaskContext::default()
                    .with_session_config(config)
                    .with_runtime(runtime),
            )
        } else {
            limited(config, 1 << 20)?
        };
        let disk = &context.runtime_env().disk_manager;
        let plan = case.plan()?;
        if cancel {
            let mut streams = (0..case.outputs)
                .map(|partition| plan.execute(partition, Arc::clone(&context)))
                .collect::<Result<Vec<_>>>()?;
            assert!(streams[0].next().await.transpose()?.is_some());
            assert!(disk.used_disk_space() > 0);
            drop(streams);
        } else {
            disk.set_max_temp_directory_size(1)?;
            let Err(error) = run(&plan, &context).await else {
                panic!("expected spill quota error");
            };
            assert!(error.to_string().contains("allowable limit"), "{error}");
        }
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while context.memory_pool().reserved() != 0
                || disk.spilling_progress().active_files_count != 0
                || disk.used_disk_space() != 0
            {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("release spill files and reservations with the plan still alive");
        assert_eq!(pool.optional.load(Ordering::Relaxed) > 0, spread);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_side_map_keeps_the_conventional_spill_path() -> Result<()> {
    let mut case = simple(100_000, 1 << 40)?;
    case.tuning.null_keys = false;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    let context = limited(session(8192, Some(&case.tuning)), 4 << 20)?;
    let ran = run(&case.plan()?, &context).await?;
    assert_eq!(ran.fallbacks, case.outputs);
    assert_eq!(ran.partitions, expected.partitions);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

/// The fused aggregation gives back what it reserved when its output ends, not when its
/// plan is dropped: the plan lives for as long as the query does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_frees_its_memory() -> Result<()> {
    let case = simple(100_000, 1 << 40)?;
    let context = context(session(8192, Some(&case.tuning)));
    let plan = case.plan()?;
    let ran = run(&plan, &context).await?;
    assert!(ran.fused);
    assert_eq!(context.memory_pool().reserved(), 0);
    Ok(())
}

/// Each reader has taken its only partition from the shared state, but still
/// holds most of the blocks while the consumer is paused on the first batch.
#[tokio::test]
async fn fused_cancellation_during_a_split_releases_pending_blocks() -> Result<()> {
    use futures::StreamExt;

    let mut case = simple(40_000, 1 << 40)?;
    case.keys = 1;
    case.hashed = vec![0];
    case.aggregates.truncate(1);
    let tuning = Tuning {
        own: false,
        preagg: Preagg::Never,
        partition_bits: 0,
        split_rows: 1024,
        ..Default::default()
    };
    let ctx = context(session(257, Some(&tuning)));
    let plan = case.plan()?;
    let mut streams = (0..case.outputs)
        .map(|partition| plan.execute(partition, Arc::clone(&ctx)))
        .collect::<Result<Vec<_>>>()?;
    for stream in &mut streams {
        assert!(stream.next().await.transpose()?.is_some());
    }
    assert!(rows_of(&plan, "fused_passed_rows") > 0);
    // At least half the two-word rows are still pending.
    assert!(ctx.memory_pool().reserved() >= case.rows * 8);
    drop(streams);
    assert_eq!(ctx.memory_pool().reserved(), 0);
    Ok(())
}

/// When all its output streams are dropped, the tasks of a fused aggregation stop reading
/// their input, though the plan lives on.
#[tokio::test]
async fn fused_stops_when_its_output_is_dropped() -> Result<()> {
    let case = simple(0, 1)?;
    let input = Arc::new(BlockingExec::new(Arc::clone(&case.schema), 3));
    let refs = input.refs();
    let plan = plan_over(input, case.keys, &case.aggregates, &case.hashed, 4)?;
    let context = context(session(8192, Some(&case.tuning)));
    let mut streams = vec![];
    for partition in 0..4 {
        let stream = plan.execute(partition, Arc::clone(&context))?;
        let mut pending = collect(stream).boxed();
        assert_is_pending(&mut pending);
        streams.push(pending);
    }
    assert!(
        plan.metrics()
            .unwrap()
            .sum_by_name("fused_fallbacks")
            .is_some()
    );
    // The input's streams, once the tasks that the first read started open them, and the
    // input itself.
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while std::sync::Weak::strong_count(&refs) < 4 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the tasks of phase 1 read their input");
    assert_eq!(std::sync::Weak::strong_count(&refs), 4);
    drop(streams);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while std::sync::Weak::strong_count(&refs) > 1 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the tasks of phase 1 stop");
    drop(plan);
    assert_strong_count_converges_to_zero(refs).await;
    Ok(())
}

/// An error of the input is the error of every output partition.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_passes_on_an_error_of_its_input() -> Result<()> {
    let case = simple(3000, 10)?;
    let mut data = case
        .partitions
        .concat()
        .into_iter()
        .map(Ok)
        .collect::<Vec<_>>();
    data.push(Err(exec_datafusion_err!("the input broke")));
    let input = Arc::new(MockExec::new(data, Arc::clone(&case.schema)));
    let plan = plan_over(input, case.keys, &case.aggregates, &case.hashed, 4)?;
    let context = context(session(8192, Some(&case.tuning)));
    for partition in 0..4 {
        let stream = plan.execute(partition, Arc::clone(&context))?;
        let error = collect(stream).await.unwrap_err();
        assert!(error.to_string().contains("the input broke"), "{error}");
    }
    Ok(())
}
