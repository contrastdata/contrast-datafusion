// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! End-to-end tests of the query condition cache: a scan with adaptive row
//! filters records the granules its filter matches no row of, or that no row
//! of passed a TopK's bounds, and the next query with the same filter, or the
//! same TopK, skips them.

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::config::ConfigOptions;
use datafusion::execution::cache::cache_manager::CacheManagerConfig;
use datafusion::execution::cache::condition_cache::{
    ConditionCache, GRANULE_ROWS, PART_ROWS,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;

/// A file of `granules` granules in row groups of ten, `a` numbering its rows
/// and `b` the same numbers in an order statistics tell nothing of.
fn write_file(dir: &TempDir, granules: usize) -> String {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let rows = (granules * GRANULE_ROWS) as i64;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..rows)),
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|row| row * 7919 % rows),
            )),
        ],
    )
    .unwrap();
    let path = dir.path().join("t.parquet");
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(10 * GRANULE_ROWS))
        .build();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), schema, Some(props))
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

/// A session of `partitions` partitions with the table `t` of `granules`
/// granules in `dir`, that keeps its condition cache in `cache`.
async fn context(
    dir: &TempDir,
    granules: usize,
    partitions: usize,
    cache: &Arc<ConditionCache>,
) -> SessionContext {
    context_with(dir, granules, partitions, cache, |_| {}).await
}

/// [`context`], with the options `configure` sets.
async fn context_with(
    dir: &TempDir,
    granules: usize,
    partitions: usize,
    cache: &Arc<ConditionCache>,
    configure: impl FnOnce(&mut ConfigOptions),
) -> SessionContext {
    let path = write_file(dir, granules);
    let runtime = RuntimeEnvBuilder::new()
        .with_cache_manager(
            CacheManagerConfig::default().with_condition_cache(Some(Arc::clone(cache))),
        )
        .build_arc()
        .unwrap();
    let mut config = SessionConfig::new();
    config.options_mut().execution.parquet.adaptive_row_filters = true;
    config.options_mut().execution.target_partitions = partitions;
    configure(config.options_mut());
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    ctx.register_parquet("t", &path, ParquetReadOptions::default())
        .await
        .unwrap();
    ctx
}

#[tokio::test]
async fn condition_cache_skips_granules_the_filter_matched_no_row_of() {
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(ConditionCache::new(1 << 20));
    let ctx = context(&dir, 10, 4, &cache).await;
    // Rows `0..5` and `8 * GRANULE_ROWS..` the five after, of the first and
    // ninth granules: statistics cannot rule out any granule of a modulus.
    let sql = format!("SELECT a FROM t WHERE a % {} < 5", 8 * GRANULE_ROWS);
    assert_eq!(run(&ctx, &sql).await, (10, 0));
    assert_eq!(cache.len(), 1);
    // Only the parts of the granules that hold them are read again.
    let skipped = 10 * GRANULE_ROWS - 2 * PART_ROWS;
    assert_eq!(run(&ctx, &sql).await, (10, skipped));
    // A limit reads only what it needs, and the entry still serves it.
    let (rows, _) = run(&ctx, &format!("{sql} LIMIT 3")).await;
    assert_eq!(rows, 3);
}

#[tokio::test]
async fn condition_cache_skips_whole_granules_where_parts_save_little() {
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(ConditionCache::new(1 << 20));
    let ctx = context(&dir, 10, 4, &cache).await;
    // Half of the rows of the first and ninth granules.
    let half = GRANULE_ROWS / 2;
    let sql = format!("SELECT a FROM t WHERE a % {} < {half}", 8 * GRANULE_ROWS);
    assert_eq!(run(&ctx, &sql).await, (2 * half, 0));
    assert_eq!(run(&ctx, &sql).await, (2 * half, 8 * GRANULE_ROWS));
}

/// The values of the rows of `sql`.
async fn values(ctx: &SessionContext, sql: &str) -> (Vec<i64>, usize) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    let values = batches
        .iter()
        .flat_map(|batch| {
            let column = batch.column(0).as_any().downcast_ref::<Int64Array>();
            column.unwrap().values().to_vec()
        })
        .collect();
    (values, skipped(&plan))
}

#[tokio::test]
async fn condition_cache_skips_granules_no_row_of_which_reached_a_top_k() {
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(ConditionCache::new(1 << 20));
    // Enough granules for the bounds to rule most out.
    let ctx = context(&dir, 100, 16, &cache).await;
    let rows = 100 * GRANULE_ROWS as i64;
    for (sql, expected) in [
        (
            "SELECT b FROM t ORDER BY b DESC LIMIT 3".to_string(),
            vec![rows - 1, rows - 2, rows - 3],
        ),
        (
            "SELECT b FROM t WHERE a % 2 = 1 ORDER BY b LIMIT 2".to_string(),
            vec![1, 3],
        ),
    ] {
        let (first, skipped) = values(&ctx, &sql).await;
        assert_eq!((&first, skipped), (&expected, 0), "{sql}");
        // The next runs read only the granules the ones before kept rows of,
        // and keep fewer.
        let (second, skipped) = values(&ctx, &sql).await;
        assert_eq!(second, expected, "{sql}");
        assert!(skipped > 0, "{sql}");
        let (third, more) = values(&ctx, &sql).await;
        assert_eq!(third, expected, "{sql}");
        assert!(more >= skipped, "{sql}");
    }
    // Row groups the bounds pruned as a run read are recorded too: the runs
    // come to read only the last one, read first by one partition alone.
    let dir = TempDir::new().unwrap();
    let ctx = context(&dir, 100, 1, &cache).await;
    let sql = "SELECT a FROM t ORDER BY a DESC LIMIT 3";
    let expected = vec![rows - 1, rows - 2, rows - 3];
    for _ in 0..3 {
        assert_eq!(values(&ctx, sql).await.0, expected);
    }
    let (last, skipped) = values(&ctx, sql).await;
    assert_eq!(last, expected);
    assert!(skipped >= 90 * GRANULE_ROWS, "{skipped}");
    // Another limit has an entry of its own.
    let (more, skipped) = values(&ctx, "SELECT b FROM t ORDER BY b DESC LIMIT 4").await;
    assert_eq!(
        (more, skipped),
        (vec![rows - 1, rows - 2, rows - 3, rows - 4], 0)
    );
}

#[tokio::test]
async fn condition_cache_settings_turn_its_entries_off() {
    let fixed = format!("SELECT a FROM t WHERE a % {} < 5", 8 * GRANULE_ROWS);
    let top_k = "SELECT a FROM t ORDER BY a DESC LIMIT 3";
    // Off, a scan neither skips nor records.
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(ConditionCache::new(1 << 20));
    let ctx = context_with(&dir, 100, 1, &cache, |options| {
        options.execution.parquet.condition_cache = false;
    })
    .await;
    for _ in 0..2 {
        assert_eq!(run(&ctx, &fixed).await.1, 0);
        assert_eq!(run(&ctx, top_k).await.1, 0);
    }
    assert!(cache.is_empty());
    // Without TopK entries, static filters keep theirs.
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(ConditionCache::new(1 << 20));
    let ctx = context_with(&dir, 100, 1, &cache, |options| {
        options.execution.parquet.condition_cache_top_k = false;
    })
    .await;
    for _ in 0..2 {
        assert_eq!(run(&ctx, top_k).await.1, 0);
    }
    run(&ctx, &fixed).await;
    assert!(run(&ctx, &fixed).await.1 > 0);
}

#[tokio::test]
async fn condition_cache_settings_apply_after_registration() {
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(ConditionCache::new(1 << 20));
    let ctx = context(&dir, 100, 1, &cache).await;
    let fixed = format!("SELECT a FROM t WHERE a % {} < 5", 8 * GRANULE_ROWS);
    let fixed_values: Vec<i64> = (0..13)
        .flat_map(|granule| {
            (0..5).map(move |row| granule * 8 * GRANULE_ROWS as i64 + row)
        })
        .collect();
    let top_k = "SELECT a FROM t ORDER BY a DESC LIMIT 3";
    let rows = 100 * GRANULE_ROWS as i64;
    let top_k_values = vec![rows - 1, rows - 2, rows - 3];
    for (sql, expected) in [(&fixed[..], &fixed_values), (top_k, &top_k_values)] {
        assert_eq!(values(&ctx, sql).await.0, *expected);
        let (actual, skipped) = values(&ctx, sql).await;
        assert_eq!(actual, *expected);
        assert!(skipped > 0, "{sql}");
    }
    for option in ["condition_cache", "condition_cache_top_k"] {
        ctx.sql(&format!(
            "SET datafusion.execution.parquet.{option} = false"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
        let (actual, skipped) = values(&ctx, &fixed).await;
        assert_eq!(actual, fixed_values);
        if option == "condition_cache" {
            assert_eq!(skipped, 0);
        } else {
            assert!(skipped > 0);
        }
        assert_eq!(values(&ctx, top_k).await, (top_k_values.clone(), 0));
        ctx.sql(&format!("SET datafusion.execution.parquet.{option} = true"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        for (sql, expected) in [(&fixed[..], &fixed_values), (top_k, &top_k_values)] {
            let (actual, skipped) = values(&ctx, sql).await;
            assert_eq!(actual, *expected);
            assert!(skipped > 0, "{option}: {sql}");
        }
    }
}

#[tokio::test]
async fn condition_cache_session_settings_preserve_table_disables() {
    for option in ["condition_cache", "condition_cache_top_k"] {
        let dir = TempDir::new().unwrap();
        let cache = Arc::new(ConditionCache::new(1 << 20));
        let ctx = context_with(&dir, 100, 1, &cache, |options| {
            options
                .set(&format!("datafusion.execution.parquet.{option}"), "false")
                .unwrap();
        })
        .await;
        ctx.sql(&format!("SET datafusion.execution.parquet.{option} = true"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let rows = 100 * GRANULE_ROWS as i64;
        for _ in 0..2 {
            assert_eq!(
                values(&ctx, "SELECT a FROM t ORDER BY a DESC LIMIT 3").await,
                (vec![rows - 1, rows - 2, rows - 3], 0)
            );
        }
        assert!(cache.is_empty(), "{option}");
        let fixed = format!("SELECT a FROM t WHERE a % {} < 5", 8 * GRANULE_ROWS);
        let expected: Vec<i64> = (0..13)
            .flat_map(|granule| {
                (0..5).map(move |row| granule * 8 * GRANULE_ROWS as i64 + row)
            })
            .collect();
        assert_eq!(values(&ctx, &fixed).await.0, expected);
        let (actual, skipped) = values(&ctx, &fixed).await;
        assert_eq!(actual, expected);
        if option == "condition_cache" {
            assert_eq!(skipped, 0);
            assert!(cache.is_empty());
        } else {
            assert!(skipped > 0);
        }
    }
}
