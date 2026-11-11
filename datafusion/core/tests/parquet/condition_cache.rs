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

//! End-to-end test of the query condition cache: a scan with adaptive row
//! filters records the granules its filter matches no row of, and the next
//! query with the same filter skips them.

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::execution::cache::cache_manager::CacheManagerConfig;
use datafusion::execution::cache::condition_cache::{ConditionCache, GRANULE_ROWS};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use parquet::arrow::ArrowWriter;
use tempfile::TempDir;

/// A file of ten granules in one row group, `a` numbering its rows.
fn write_file(dir: &TempDir) -> String {
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let rows = 10 * GRANULE_ROWS as i64;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..rows))],
    )
    .unwrap();
    let path = dir.path().join("t.parquet");
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), schema, None)
            .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    path.to_str().unwrap().to_string()
}

fn skipped(plan: &Arc<dyn ExecutionPlan>) -> usize {
    plan.metrics()
        .and_then(|metrics| metrics.sum_by_name("condition_cache_rows_skipped"))
        .map_or(0, |value| value.as_usize())
        + plan.children().into_iter().map(skipped).sum::<usize>()
}

/// The rows of `sql`, and those the condition cache left out.
async fn run(ctx: &SessionContext, sql: &str) -> (usize, usize) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    (
        batches.iter().map(|batch| batch.num_rows()).sum(),
        skipped(&plan),
    )
}

#[tokio::test]
async fn condition_cache_skips_granules_the_filter_matched_no_row_of() {
    let dir = TempDir::new().unwrap();
    let path = write_file(&dir);
    let cache = Arc::new(ConditionCache::new(1 << 20));
    let runtime = RuntimeEnvBuilder::new()
        .with_cache_manager(
            CacheManagerConfig::default().with_condition_cache(Some(Arc::clone(&cache))),
        )
        .build_arc()
        .unwrap();
    let mut config = SessionConfig::new();
    config.options_mut().execution.parquet.adaptive_row_filters = true;
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    ctx.register_parquet("t", &path, ParquetReadOptions::default())
        .await
        .unwrap();
    // Rows `0..5` and `8 * GRANULE_ROWS..` the five after, of the first and
    // ninth granules: statistics cannot rule out any granule of a modulus.
    let sql = format!("SELECT a FROM t WHERE a % {} < 5", 8 * GRANULE_ROWS);
    assert_eq!(run(&ctx, &sql).await, (10, 0));
    assert_eq!(cache.len(), 1);
    assert_eq!(run(&ctx, &sql).await, (10, 8 * GRANULE_ROWS));
    // A limit reads only what it needs, and the entry still serves it.
    let (rows, _) = run(&ctx, &format!("{sql} LIMIT 3")).await;
    assert_eq!(rows, 3);
}
