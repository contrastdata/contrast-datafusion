// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The time a hash repartition takes besides its rows: every input has one small batch.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array};
use arrow::record_batch::RecordBatch;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use datafusion_execution::TaskContext;
use datafusion_physical_expr::Partitioning;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::test::TestMemoryExec;

fn bench_fixed_cost(c: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread().build().unwrap();
    let keys: ArrayRef = Arc::new(Int64Array::from_iter_values(0..16));
    let batch = RecordBatch::try_from_iter([("key", keys)]).unwrap();
    let schema = batch.schema();
    let context = Arc::new(TaskContext::default());
    let mut group = c.benchmark_group("repartition_fixed_cost");
    for (inputs, outputs) in [(4, 4), (16, 16), (64, 64), (64, 192), (192, 192)] {
        let input = TestMemoryExec::try_new_exec(
            &vec![vec![batch.clone()]; inputs],
            Arc::clone(&schema),
            None,
        )
        .unwrap();
        let hash = Partitioning::Hash(vec![col("key", &schema).unwrap()], outputs);
        group.bench_function(
            BenchmarkId::from_parameter(format!("{inputs}x{outputs}")),
            |b| {
                b.iter(|| {
                    let exec =
                        RepartitionExec::try_new(Arc::clone(&input) as _, hash.clone())
                            .unwrap();
                    runtime.block_on(async {
                        let mut tasks = tokio::task::JoinSet::new();
                        for output in 0..outputs {
                            let stream =
                                exec.execute(output, Arc::clone(&context)).unwrap();
                            tasks
                                .spawn(datafusion_physical_plan::common::collect(stream));
                        }
                        let mut rows = 0;
                        while let Some(batches) = tasks.join_next().await {
                            rows += batches
                                .unwrap()
                                .unwrap()
                                .iter()
                                .map(|b| b.num_rows())
                                .sum::<usize>();
                        }
                        assert_eq!(rows, 16 * inputs);
                    });
                })
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_fixed_cost);
criterion_main!(benches);
