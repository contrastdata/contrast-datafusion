// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Scans whose idle partitions take batches of the files their siblings read
//! (`datafusion.execution.enable_file_stream_batch_sharing`) return the rows of those that do not.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::util::pretty::pretty_format_batches;
use arrow_schema::{DataType, Field, Schema};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfigBuilder, ParquetSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_plan::{ExecutionPlan, execute_stream_partitioned};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use datafusion_common::Result;
use datafusion_datasource_parquet::{ParquetAccessPlan, RowGroupAccess};
use datafusion_execution::object_store::ObjectStoreUrl;
use futures::TryStreamExt;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use parquet::file::properties::WriterProperties;

const ROWS: i64 = 200_000;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("key", DataType::Int64, true),
        Field::new("text", DataType::Utf8, false),
    ]))
}

/// Writes rows `first..first + ROWS` in row groups of `row_group` rows, in small pages.
fn write(path: &Path, first: i64, row_group: usize) -> Result<()> {
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group))
        .set_data_page_row_count_limit(4096)
        .set_write_batch_size(1024)
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(path)?, schema(), Some(properties))?;
    let ids = first..first + ROWS;
    writer.write(&RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(ids.clone())),
            Arc::new(Int64Array::from_iter(
                ids.clone()
                    .map(|id| (id % 11 != 0).then_some(id * 7919 % 1000)),
            )),
            Arc::new(StringArray::from_iter_values(
                ids.map(|id| format!("row {}", id * 31 % 5003)),
            )),
        ],
    )?)?;
    writer.close()?;
    Ok(())
}

fn context(shares: bool, partitions: usize, pushdown: bool) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(partitions)
        .with_batch_size(1024);
    let options = config.options_mut();
    options.execution.enable_file_stream_batch_sharing = shares;
    options.execution.parquet.pushdown_filters = pushdown;
    options.execution.parquet.reorder_filters = pushdown;
    SessionContext::new_with_config(config)
}

/// The queries of a session that shares batches have the answers of one that does not: over files
/// of one large row group and of many small ones, with filters that prune pages, filters in the
/// scan, dynamic filters of a join and of a TopK, and a limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answers_do_not_depend_on_sharing_batches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write(&dir.path().join("0.parquet"), 0, 1 << 20)?;
    write(&dir.path().join("1.parquet"), ROWS, 10_000)?;
    write(&dir.path().join("2.parquet"), 2 * ROWS, 90_000)?;
    let queries = [
        "SELECT count(*), sum(id), sum(key), min(text), max(text) FROM t",
        "SELECT key, count(*), sum(id) FROM t GROUP BY key ORDER BY key",
        "SELECT count(*), sum(id) FROM t WHERE id BETWEEN 50000 AND 450000 AND key < 300",
        "SELECT text, count(*) FROM t WHERE key = 7 GROUP BY text ORDER BY text",
        "SELECT id, text FROM t WHERE key > 990 ORDER BY id DESC LIMIT 25",
        "SELECT count(*), sum(t.id) FROM t JOIN (SELECT id * 3 AS id FROM t WHERE key = 5) s \
         ON t.id = s.id",
        "SELECT count(*) FROM (SELECT id FROM t LIMIT 70000)",
        "SELECT count(*) FROM t WHERE id < 0",
    ];
    for pushdown in [false, true] {
        let mut answers = vec![];
        for (shares, partitions) in [(false, 8), (true, 8), (true, 2), (true, 1)] {
            let context = context(shares, partitions, pushdown);
            let path = dir.path().to_str().unwrap();
            context
                .register_parquet("t", path, ParquetReadOptions::default())
                .await?;
            let mut answer = vec![];
            for query in queries {
                let batches = context.sql(query).await?.collect().await?;
                answer.push(pretty_format_batches(&batches)?.to_string());
            }
            answers.push(answer);
        }
        for answer in &answers[1..] {
            assert_eq!(answer, &answers[0]);
        }
    }
    Ok(())
}

/// A file read in one of eight partitions by a plan of whole and selected row groups: its rows
/// are those selected, once each, whichever partitions take them, and more than one does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn partitions_share_the_selected_rows_of_one_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("0.parquet");
    write(&path, 0, 100_000)?;
    let selection = RowSelection::from(vec![
        RowSelector::skip(10_001),
        RowSelector::select(70_003),
        RowSelector::skip(19_996),
    ]);
    let access = ParquetAccessPlan::new(vec![
        RowGroupAccess::Selection(selection),
        RowGroupAccess::Scan,
    ]);
    let expected: Vec<i64> = (10_001..80_004).chain(100_000..200_000).collect();
    for shares in [false, true] {
        let context = context(shares, 8, false);
        let size = std::fs::metadata(&path)?.len();
        let file = PartitionedFile::new(path.to_str().unwrap(), size)
            .with_extension(access.clone());
        let mut groups = vec![FileGroup::default(); 8];
        groups[3] = FileGroup::new(vec![file]);
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(schema())),
        )
        .with_file_groups(groups)
        .with_projection_indices(Some(vec![0]))?
        .build();
        let plan = DataSourceExec::from_data_source(config);
        let streams = execute_stream_partitioned(
            Arc::clone(&plan) as Arc<dyn ExecutionPlan>,
            context.task_ctx(),
        )?;
        let tasks: Vec<_> = streams
            .into_iter()
            .map(|mut stream| {
                tokio::spawn(async move {
                    let mut rows = vec![];
                    while let Some(batch) = stream.try_next().await? {
                        let ids = batch.column(0).as_any().downcast_ref::<Int64Array>();
                        rows.extend(ids.unwrap().values().iter().copied());
                        // Consuming a batch takes longer than reading it.
                        tokio::time::sleep(std::time::Duration::from_micros(200)).await;
                    }
                    Result::<_>::Ok(rows)
                })
            })
            .collect();
        let mut partitions = vec![];
        for task in tasks {
            partitions.push(task.await.unwrap()?);
        }
        let busy = partitions.iter().filter(|rows| !rows.is_empty()).count();
        assert_eq!(busy > 1, shares, "{busy} partitions read rows");
        let mut rows = partitions.concat();
        rows.sort_unstable();
        assert!(rows == expected, "shares batches: {shares}");
        let metrics = plan.metrics().unwrap();
        let count = |name| metrics.sum_by_name(name).unwrap().as_usize();
        assert_eq!(count("files_opened"), 1);
        assert_eq!(count("files_processed"), 1);
        assert_eq!(metrics.output_rows(), Some(expected.len()));
    }
    Ok(())
}
