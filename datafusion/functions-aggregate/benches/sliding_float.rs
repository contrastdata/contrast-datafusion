// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::hint::black_box;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array};
use arrow::datatypes::{DataType, Field, Schema};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use datafusion_expr::AggregateUDF;
use datafusion_expr::function::AccumulatorArgs;
use datafusion_functions_aggregate::average::avg_udaf;
use datafusion_functions_aggregate::correlation::corr_udaf;
use datafusion_functions_aggregate::stddev::stddev_udaf;
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::expressions::col;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const ROWS: usize = 50_000;

/// Moves a frame of `frame` rows one row at a time, as a window does.
fn slide(udaf: &AggregateUDF, values: &[ArrayRef], frame: usize) {
    let fields = (0..values.len())
        .map(|i| Arc::new(Field::new(format!("c{i}"), DataType::Float64, true)))
        .collect::<Vec<_>>();
    let schema = Schema::new(fields.clone());
    let exprs = fields
        .iter()
        .map(|field| col(field.name(), &schema).unwrap())
        .collect::<Vec<_>>();
    let mut accumulator = udaf
        .create_sliding_accumulator(AccumulatorArgs {
            return_field: Arc::new(Field::new("r", DataType::Float64, true)),
            schema: &schema,
            ignore_nulls: false,
            order_bys: &[],
            is_reversed: false,
            name: "r",
            is_distinct: false,
            exprs: &exprs,
            expr_fields: &fields,
        })
        .unwrap();
    let row = |i: usize| values.iter().map(|v| v.slice(i, 1)).collect::<Vec<_>>();
    for i in 0..ROWS {
        accumulator.update_batch(&row(i)).unwrap();
        if i >= frame {
            accumulator.retract_batch(&row(i - frame)).unwrap();
        }
        black_box(accumulator.evaluate().unwrap());
    }
}

fn bench(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(42);
    let mut column = || {
        Arc::new(Float64Array::from_iter_values(
            (0..ROWS).map(|_| rng.random_range(0.0..1e6)),
        )) as ArrayRef
    };
    let (x, y) = (column(), column());
    let mut group = c.benchmark_group("sliding_float");
    group.throughput(Throughput::Elements(ROWS as u64));
    group.sample_size(20);
    for (udaf, values) in [
        (sum_udaf(), vec![Arc::clone(&x)]),
        (avg_udaf(), vec![Arc::clone(&x)]),
        (stddev_udaf(), vec![Arc::clone(&x)]),
        (corr_udaf(), vec![x, y]),
    ] {
        for frame in [10, 1000] {
            group.bench_function(BenchmarkId::new(udaf.name(), frame), |b| {
                b.iter(|| slide(&udaf, &values, frame))
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
