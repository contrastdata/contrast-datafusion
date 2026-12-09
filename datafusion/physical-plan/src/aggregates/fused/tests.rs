// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Fused aggregation against the plan's own operators: the same plan over the same input
//! must give the same groups in the same output partitions, fused or not.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Date32Array, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, RecordBatch, StringArray, StringViewArray, TimestampMicrosecondArray,
    UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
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

use super::{Preagg, Tuning};
use crate::ExecutionPlan;
use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use crate::common::collect;
use crate::repartition::RepartitionExec;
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
    let text = |bits: u64| match bits % 7 {
        0 => String::new(),
        1..=3 => format!("{:x}", bits % 4096),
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
        preagg: match rng.random_range(0..4) {
            0 => Preagg::Always,
            1 => Preagg::Never,
            _ => Preagg::Auto,
        },
        probe_rows: of(rng, &[1, 64, 1024, 1 << 16]),
        min_hit_inverse: of(rng, &[1, 2, 8, 1000]),
        final_slots: of(rng, &[1, 1 << 12, 1 << 16]),
        strings: rng.random_range(0..4) != 0,
        raw: rng.random_range(0..4) != 0,
        split_rows: of(rng, &[0, 1, 50, 1000, 16 << 10]),
        fallback_after_rows: match rng.random_range(0..5) {
            0 => 0,
            1 => rng.random_range(0..=rows),
            _ => usize::MAX,
        },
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

    Ok(Case {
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
    })
}

/// partial aggregation, hash exchange, final aggregation: the plan a fused aggregation runs.
fn plan_over(
    input: Arc<dyn ExecutionPlan>,
    keys: usize,
    aggregates: &[Arc<AggregateFunctionExpr>],
    hashed: &[usize],
    outputs: usize,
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
    let filters = vec![None; aggregates.len()];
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

fn session(batch_size: usize, tuning: Option<&Tuning>) -> SessionConfig {
    let config = SessionConfig::new().with_batch_size(batch_size);
    match tuning {
        Some(tuning) => config
            .set_bool(FUSED, true)
            .with_extension(Arc::new(tuning.clone())),
        None => config,
    }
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
        fused: fallbacks.is_some(),
        fallbacks: fallbacks.map_or(0, |fallbacks| fallbacks.as_usize()),
    })
}

/// How many of the cases `seeds` ran fused, how many of those handed over, and how many
/// had too little memory for the plan's own operators too. Each other must give what the
/// plan's own operators give.
async fn compare(seeds: std::ops::Range<u64>) -> Result<(usize, usize, usize)> {
    let (mut fused, mut fallbacks, mut out_of_memory) = (0, 0, 0);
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
        let ran = match run(&case.plan()?, &fused_context).await {
            Ok(ran) => ran,
            Err(error) => {
                // With too little memory the plan's own operators fail too: a fused
                // aggregation may fail only where they do.
                let own = match case.memory {
                    Some(memory) => {
                        let context = limited(session(case.batch_size, None), memory)?;
                        run(&case.plan()?, &context).await.err()
                    }
                    None => None,
                };
                assert!(
                    own.is_some(),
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
        fused += ran.fused as usize;
        fallbacks += (ran.fallbacks > 0) as usize;
    }
    Ok((fused, fallbacks, out_of_memory))
}

/// The seeds are split so that the tests run side by side.
macro_rules! fuzz {
    ($($name:ident: $seeds:expr,)*) => {$(
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn $name() -> Result<()> {
            let seeds: std::ops::Range<u64> = $seeds;
            let cases = seeds.clone().count();
            let (fused, fallbacks, _) = compare(seeds).await?;
            // The generator is of little use if few of its plans are ones that fuse.
            assert!(fused * 2 > cases, "{fused} of {cases} cases ran fused");
            assert!(fallbacks > 0);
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
    let (fused, fallbacks, out_of_memory) = compare(parse(from)?..parse(to)?).await?;
    println!(
        "{fused} cases ran fused, {fallbacks} handed over, {out_of_memory} ran out of memory"
    );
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
    let aggregate = |function, argument, alias| {
        AggregateExprBuilder::new(function, vec![argument])
            .schema(Arc::clone(&schema))
            .alias(alias)
            .build()
            .map(Arc::new)
    };
    let aggregates = vec![
        aggregate(count_udaf(), lit(1i64), "rows")?,
        aggregate(count_udaf(), col("v_i32", &schema)?, "count")?,
        aggregate(
            sum_udaf(),
            cast(col("v_i32", &schema)?, &schema, DataType::Int64)?,
            "sum",
        )?,
        aggregate(avg_udaf(), col("v_f64", &schema)?, "avg")?,
        aggregate(min_udaf(), col("v_ts", &schema)?, "min")?,
        aggregate(max_udaf(), col("v_u16", &schema)?, "max")?,
    ];
    Ok(Case {
        schema,
        keys: 2,
        partitions,
        names: vec![],
        aggregates,
        hashed: vec![0, 1],
        outputs: 4,
        batch_size: 8192,
        tuning: Tuning::default(),
        memory: None,
        rows,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_only_when_asked() -> Result<()> {
    let case = simple(50_000, 5000)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    assert!(!expected.fused);
    // Tuned, but not asked for.
    let tuned = session(8192, Some(&case.tuning)).set_bool(FUSED, false);
    let ran = run(&case.plan()?, &context(tuned)).await?;
    assert!(!ran.fused);
    assert_eq!(ran.partitions, expected.partitions);

    let ran = run(&case.plan()?, &context(session(8192, Some(&case.tuning)))).await?;
    assert!(ran.fused);
    assert_eq!(ran.fallbacks, 0);
    assert_eq!(ran.partitions, expected.partitions);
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

/// Nearly every row its own group, and a memory pool that holds a fraction of them: the
/// fused aggregation hands over to the plan's own, which spills.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_hands_over_when_memory_runs_out() -> Result<()> {
    let case = simple(400_000, 1 << 40)?;
    let expected = run(&case.plan()?, &context(session(8192, None))).await?;
    for limit in [4 << 20, 16 << 20] {
        let context = limited(session(8192, Some(&case.tuning)), limit)?;
        let ran = run(&case.plan()?, &context).await?;
        assert!(ran.fused);
        assert_eq!(ran.fallbacks, case.outputs, "limit {limit}");
        assert_eq!(ran.partitions, expected.partitions, "limit {limit}");
        assert_eq!(context.memory_pool().reserved(), 0, "limit {limit}");
    }
    Ok(())
}

/// The fused aggregation gives back what it reserved.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_frees_its_memory() -> Result<()> {
    let case = simple(100_000, 1 << 40)?;
    let context = context(session(8192, Some(&case.tuning)));
    let plan = case.plan()?;
    let ran = run(&plan, &context).await?;
    assert!(ran.fused);
    drop(plan);
    assert_eq!(context.memory_pool().reserved(), 0);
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
    // The input's streams, and the input itself.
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
