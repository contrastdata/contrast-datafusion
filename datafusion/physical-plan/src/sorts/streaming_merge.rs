// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Merge that deals with an arbitrary size of streaming inputs.
//! This is an order-preserving merge.

use crate::metrics::BaselineMetrics;
use crate::sorts::multi_level_merge::MultiLevelMergeBuilder;
use crate::sorts::{
    merge::SortPreservingMergeStream,
    stream::{FieldCursorStream, RowCursorStream},
};
use crate::{EmptyRecordBatchStream, SendableRecordBatchStream, SpillManager};
use arrow::array::*;
use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::human_readable_size;
use datafusion_common::{Result, assert_or_internal_err, internal_err};
use datafusion_execution::SpillFile;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryPool, MemoryReservation, MergeMemoryPool, UnboundedMemoryPool,
};
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use std::sync::Arc;

macro_rules! primitive_merge_helper {
    ($t:ty, $($v:ident),+) => {
        merge_helper!(PrimitiveArray<$t>, $($v),+)
    };
}

macro_rules! merge_helper {
    ($t:ty, $sort:ident, $streams:ident, $schema:ident, $tracking_metrics:ident, $batch_size:ident, $max_batch_bytes:ident, $fetch:ident, $reservation:ident, $enable_round_robin_tie_breaker:ident) => {{
        let streams =
            FieldCursorStream::<$t>::new($sort, $streams, $reservation.new_empty());
        return Ok(SortPreservingMergeStream::new(
            Box::new(streams),
            $schema,
            $tracking_metrics,
            $batch_size,
            $fetch,
            $reservation,
            $enable_round_robin_tie_breaker,
        )
        .with_max_batch_bytes($max_batch_bytes)
        .into_stream());
    }};
}

pub struct SortedSpillFile {
    pub file: Arc<dyn SpillFile>,

    /// how much memory the largest memory batch is taking
    pub max_record_batch_memory: usize,
}

impl std::fmt::Debug for SortedSpillFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.file.path() {
            Some(path) => write!(
                f,
                "SortedSpillFile({:?}) takes {}",
                path,
                human_readable_size(self.max_record_batch_memory)
            ),
            None => write!(
                f,
                "SortedSpillFile(<custom_backend>) takes {}",
                human_readable_size(self.max_record_batch_memory)
            ),
        }
    }
}

#[derive(Default)]
pub struct StreamingMergeBuilder<'a> {
    streams: Vec<SendableRecordBatchStream>,
    sorted_spill_files: Vec<SortedSpillFile>,
    spill_read_budget: Option<usize>,
    spill_manager: Option<SpillManager>,
    schema: Option<SchemaRef>,
    expressions: Option<&'a LexOrdering>,
    metrics: Option<BaselineMetrics>,
    batch_size: Option<usize>,
    max_batch_bytes: Option<usize>,
    fetch: Option<usize>,
    reservation: Option<MemoryReservation>,
    merge_pool: Option<Arc<MergeMemoryPool>>,
    /// Leave memory for the aggregate consuming the merged spill rows.
    reserve_replay_headroom: bool,
    min_spill_batch_rows: Option<usize>,
    enable_round_robin_tie_breaker: bool,
}

impl<'a> StreamingMergeBuilder<'a> {
    pub fn new() -> Self {
        Self {
            enable_round_robin_tie_breaker: true,
            ..Default::default()
        }
    }

    pub fn with_streams(mut self, streams: Vec<SendableRecordBatchStream>) -> Self {
        self.streams = streams;
        self
    }

    pub fn with_sorted_spill_files(
        mut self,
        sorted_spill_files: Vec<SortedSpillFile>,
    ) -> Self {
        self.sorted_spill_files = sorted_spill_files;
        self
    }

    pub(crate) fn with_spill_read_budget(mut self, bytes: usize) -> Self {
        self.spill_read_budget = Some(bytes);
        self
    }

    pub fn with_spill_manager(mut self, spill_manager: SpillManager) -> Self {
        self.spill_manager = Some(spill_manager);
        self
    }

    pub fn with_schema(mut self, schema: SchemaRef) -> Self {
        self.schema = Some(schema);
        self
    }

    pub fn with_expressions(mut self, expressions: &'a LexOrdering) -> Self {
        self.expressions = Some(expressions);
        self
    }

    pub fn with_metrics(mut self, metrics: BaselineMetrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// See [`SortPreservingMergeStream::with_max_batch_bytes`]
    pub(crate) fn with_max_batch_bytes(mut self, max_batch_bytes: Option<usize>) -> Self {
        self.max_batch_bytes = max_batch_bytes;
        self
    }

    pub fn with_fetch(mut self, fetch: Option<usize>) -> Self {
        self.fetch = fetch;
        self
    }

    pub fn with_reservation(mut self, reservation: MemoryReservation) -> Self {
        self.reservation = Some(reservation);
        self
    }

    /// Keep spill workspace until the final merge pass selects its buffer budget.
    pub(crate) fn with_merge_pool(mut self, pool: Arc<MergeMemoryPool>) -> Self {
        self.merge_pool = Some(pool);
        self
    }

    /// Leave room for aggregate replay by checking that the pool can admit
    /// merge buffers plus equal headroom. Release the headroom before replay.
    pub(crate) fn with_replay_headroom(mut self) -> Self {
        self.reserve_replay_headroom = true;
        self
    }

    /// Limit intermediate rewrites when the retained buffer reservation can
    /// also admit the final replay pass with its headroom.
    /// `min_spill_batch_rows` is the minimum largest-batch row count across input
    /// runs. A run without a full batch disables sizing for the whole replay,
    /// since merging short batches can increase the intermediate run's budget.
    pub(crate) fn with_intermediate_merge_sizing(
        mut self,
        min_spill_batch_rows: Option<usize>,
    ) -> Self {
        self.min_spill_batch_rows = min_spill_batch_rows;
        self
    }

    /// See [SortPreservingMergeExec::with_round_robin_repartition] for more
    /// information.
    ///
    /// [SortPreservingMergeExec::with_round_robin_repartition]: crate::sorts::sort_preserving_merge::SortPreservingMergeExec::with_round_robin_repartition
    pub fn with_round_robin_tie_breaker(
        mut self,
        enable_round_robin_tie_breaker: bool,
    ) -> Self {
        self.enable_round_robin_tie_breaker = enable_round_robin_tie_breaker;
        self
    }

    /// Bypass the mempool and avoid using the memory reservation.
    ///
    /// This is not marked as `pub` because it is not recommended to use this method
    pub(super) fn with_bypass_mempool(self) -> Self {
        let mem_pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());

        self.with_reservation(
            MemoryConsumer::new("merge stream mock memory").register(&mem_pool),
        )
    }

    pub fn build(self) -> Result<SendableRecordBatchStream> {
        let Self {
            streams,
            sorted_spill_files,
            spill_read_budget,
            spill_manager,
            schema,
            metrics,
            batch_size,
            max_batch_bytes,
            reservation,
            merge_pool,
            reserve_replay_headroom,
            min_spill_batch_rows,
            fetch,
            expressions,
            enable_round_robin_tie_breaker,
        } = self;

        // Early return if expressions are empty:
        let Some(expressions) = expressions else {
            return internal_err!("Sort expressions cannot be empty for streaming merge");
        };
        let schema = schema.expect("Schema cannot be empty for streaming merge");

        if fetch.is_some_and(|fetch| fetch == 0) {
            return Ok(Box::pin(EmptyRecordBatchStream::new(schema)));
        }

        let batch_size =
            batch_size.expect("Batch size cannot be empty for streaming merge");

        if batch_size == 0 {
            return internal_err!("Batch size cannot be zero for streaming merge");
        }

        if !sorted_spill_files.is_empty() {
            // Unwrapping mandatory fields
            let metrics = metrics.expect("Metrics cannot be empty for streaming merge");
            let reservation =
                reservation.expect("Reservation cannot be empty for streaming merge");

            return Ok(MultiLevelMergeBuilder::new(
                spill_manager.expect("spill_manager should exist"),
                schema,
                sorted_spill_files,
                streams,
                expressions.clone(),
                metrics,
                batch_size,
                reservation,
                fetch,
                enable_round_robin_tie_breaker,
                spill_read_budget.unwrap_or(usize::MAX),
            )
            .with_merge_pool(merge_pool)
            .with_replay_headroom(reserve_replay_headroom)
            .with_intermediate_merge_sizing(min_spill_batch_rows)
            .with_max_batch_bytes(max_batch_bytes)
            .create_spillable_merge_stream());
        }

        // Early return if streams are empty:
        assert_or_internal_err!(
            !streams.is_empty(),
            "Streams/sorted spill files cannot be empty for streaming merge"
        );

        // Unwrapping mandatory fields
        let metrics = metrics.expect("Metrics cannot be empty for streaming merge");
        let reservation =
            reservation.expect("Reservation cannot be empty for streaming merge");

        // Special case single column comparisons with optimized cursor implementations
        if expressions.len() == 1 {
            let sort = expressions[0].clone();
            let data_type = sort.expr.data_type(schema.as_ref())?;
            downcast_primitive! {
                data_type => (primitive_merge_helper, sort, streams, schema, metrics, batch_size, max_batch_bytes, fetch, reservation, enable_round_robin_tie_breaker),
                DataType::Utf8 => merge_helper!(StringArray, sort, streams, schema, metrics, batch_size, max_batch_bytes, fetch, reservation, enable_round_robin_tie_breaker)
                DataType::Utf8View => merge_helper!(StringViewArray, sort, streams, schema, metrics, batch_size, max_batch_bytes, fetch, reservation, enable_round_robin_tie_breaker)
                DataType::LargeUtf8 => merge_helper!(LargeStringArray, sort, streams, schema, metrics, batch_size, max_batch_bytes, fetch, reservation, enable_round_robin_tie_breaker)
                DataType::Binary => merge_helper!(BinaryArray, sort, streams, schema, metrics, batch_size, max_batch_bytes, fetch, reservation, enable_round_robin_tie_breaker)
                DataType::LargeBinary => merge_helper!(LargeBinaryArray, sort, streams, schema, metrics, batch_size, max_batch_bytes, fetch, reservation, enable_round_robin_tie_breaker)
                _ => {}
            }
        }

        let streams = RowCursorStream::try_new(
            schema.as_ref(),
            expressions,
            streams,
            reservation.new_empty(),
        )?;
        Ok(SortPreservingMergeStream::new(
            Box::new(streams),
            schema,
            metrics,
            batch_size,
            fetch,
            reservation,
            enable_round_robin_tie_breaker,
        )
        .with_max_batch_bytes(max_batch_bytes)
        .into_stream())
    }
}

#[cfg(test)]
mod tests {
    use crate::{common::collect, stream::RecordBatchStreamAdapter};
    use std::sync::Arc;

    use super::*;
    use crate::sorts::sort::sort_batch;

    use arrow::array::{ArrayRef, Int64Array, RecordBatch};
    use arrow::compute::concat_batches;
    use arrow::datatypes::{Field, Int32Type, Schema};
    use arrow_schema::SortOptions;
    use datafusion_common::Result;
    use datafusion_execution::TaskContext;
    use datafusion_physical_expr::{PhysicalSortExpr, expressions::col};
    use datafusion_physical_expr_common::metrics::{
        ExecutionPlanMetricsSet, SpillMetrics,
    };

    /// Merges a spill file of five 1000 byte rows, one per batch, with a spill
    /// file of 1000 small rows in batches of 100.
    async fn merge_wide_and_narrow_rows(
        max_batch_bytes: Option<usize>,
    ) -> Result<Vec<RecordBatch>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        let batch = |keys: std::ops::Range<i32>, value_len: usize| {
            let values = keys.clone().map(|_| "x".repeat(value_len));
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(keys)),
                    Arc::new(StringArray::from_iter_values(values)),
                ],
            )
            .unwrap()
        };
        let wide: Vec<_> = (0..5).map(|key| batch(key..key + 1, 1000)).collect();
        let narrow: Vec<_> = (0..10)
            .map(|i| batch(10 + i * 100..10 + (i + 1) * 100, 1))
            .collect();

        let sort: LexOrdering =
            [PhysicalSortExpr::new_default(col("key", &schema)?)].into();
        let spill_manager = SpillManager::new(
            Arc::new(TaskContext::default()).runtime_env(),
            SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            Arc::clone(&schema),
        );
        let spill = |batches: &[RecordBatch]| SortedSpillFile {
            file: spill_manager
                .spill_record_batch_and_finish(batches, "test")
                .unwrap()
                .unwrap(),
            max_record_batch_memory: batches
                .iter()
                .map(RecordBatch::get_array_memory_size)
                .max()
                .unwrap(),
        };
        let sorted_spill_files = vec![spill(&wide), spill(&narrow)];
        let merged = StreamingMergeBuilder::new()
            .with_schema(Arc::clone(&schema))
            .with_expressions(&sort)
            .with_metrics(BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0))
            .with_batch_size(100)
            .with_max_batch_bytes(max_batch_bytes)
            .with_bypass_mempool()
            .with_sorted_spill_files(sorted_spill_files)
            .with_spill_manager(spill_manager)
            .build()?;
        let batches = collect(merged).await?;

        let keys: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        let expected: Vec<i32> = (0..5).chain(10..1010).collect();
        assert_eq!(keys, expected);
        Ok(batches)
    }

    #[tokio::test]
    async fn test_max_batch_bytes_limits_merged_batches() -> Result<()> {
        let num_rows = |batches: &[RecordBatch]| -> Vec<usize> {
            batches.iter().map(RecordBatch::num_rows).collect()
        };
        // By rows only, the five large rows end up in the first batch
        let batches = merge_wide_and_narrow_rows(None).await?;
        assert_eq!(num_rows(&batches), [vec![100; 10], vec![5]].concat());

        // Three large rows exceed 3000 bytes, so the first batch holds fewer.
        // Once the large rows are merged, batches of small rows still hold
        // `batch_size` rows.
        let batches = merge_wide_and_narrow_rows(Some(3000)).await?;
        let rows = num_rows(&batches);
        assert!(rows[0] < 5, "{rows:?}");
        let last_wide = batches
            .iter()
            .position(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .contains(&4)
            })
            .unwrap();
        let narrow_only = &rows[last_wide + 1..rows.len() - 1];
        assert!(narrow_only.len() > 5, "{rows:?}");
        assert!(narrow_only.iter().all(|&rows| rows == 100), "{rows:?}");
        Ok(())
    }

    /// Merges sorted inputs with many equal keys and rows, and with keys that are
    /// the same for long, in batches of all sizes.
    #[tokio::test]
    async fn test_merge_by_several_keys() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Int64, false),
            Field::new("input", DataType::Int32, false),
            Field::new("row", DataType::Int32, false),
        ]));
        let mut seed = 42_u64;
        let mut random = move |below: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % below
        };
        for inputs in [1, 2, 3, 7, 16, 33] {
            for options in 0..4 {
                let options = |column: usize| {
                    SortOptions::new((options + column) % 2 == 1, options >= 2)
                };
                let sort = ["a", "b", "c"]
                    .into_iter()
                    .enumerate()
                    .map(|(column, name)| {
                        Ok(PhysicalSortExpr::new(col(name, &schema)?, options(column)))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let sort = LexOrdering::new(sort).unwrap();

                let mut sorted = vec![];
                for input in 0..inputs {
                    // Some inputs have no rows.
                    let rows = random(5) as usize * 60;
                    let a = Int32Array::from_iter(
                        (0..rows).map(|_| Some(random(4) as i32).filter(|a| *a > 0)),
                    );
                    let b = StringArray::from_iter((0..rows).map(|_| {
                        let shared = "shared ".repeat(random(3) as usize * 5);
                        (random(9) > 0).then(|| shared + &random(3).to_string())
                    }));
                    let c = Int64Array::from_iter_values(
                        (0..rows).map(|_| random(3) as i64 - 1),
                    );
                    let batch = RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![
                            Arc::new(a),
                            Arc::new(b),
                            Arc::new(c),
                            Arc::new(Int32Array::from(vec![input; rows])),
                            Arc::new(Int32Array::from(vec![0; rows])),
                        ],
                    )?;
                    let batch = sort_batch(&batch, &sort, None)?;
                    let mut columns = batch.columns().to_vec();
                    columns[4] = Arc::new(Int32Array::from_iter_values(0..rows as i32));
                    sorted.push(RecordBatch::try_new(Arc::clone(&schema), columns)?);
                }
                // The order of the inputs, and then the one in each input, decides
                // between equal keys.
                let all = concat_batches(&schema, &sorted)?;
                let stable = stable_order(&sort, &schema)?;
                let expected = sort_batch(&all, &stable, None)?;

                for round_robin in [false, true] {
                    let streams = sorted
                        .iter()
                        .map(|batch| {
                            let mut batches = vec![];
                            let mut start = 0;
                            while start < batch.num_rows() {
                                let len = (random(20) as usize).pow(2) / 3;
                                let len = len.min(batch.num_rows() - start);
                                batches.push(Ok(batch.slice(start, len)));
                                start += len;
                            }
                            Box::pin(RecordBatchStreamAdapter::new(
                                Arc::clone(&schema),
                                futures::stream::iter(batches),
                            )) as SendableRecordBatchStream
                        })
                        .collect();
                    let merged = StreamingMergeBuilder::new()
                        .with_streams(streams)
                        .with_schema(Arc::clone(&schema))
                        .with_expressions(&sort)
                        .with_metrics(BaselineMetrics::new(
                            &ExecutionPlanMetricsSet::new(),
                            0,
                        ))
                        .with_batch_size(50)
                        .with_round_robin_tie_breaker(round_robin)
                        .with_bypass_mempool()
                        .build()?;
                    let merged = concat_batches(&schema, &collect(merged).await?)?;
                    if round_robin {
                        // Equal keys may come from the inputs in turns.
                        assert_eq!(merged.columns()[..3], expected.columns()[..3]);
                        let merged = sort_batch(&merged, &stable, None)?;
                        assert_eq!(merged, expected);
                    } else {
                        assert_eq!(merged, expected);
                    }
                }
            }
        }
        Ok(())
    }

    /// Merges rows that are the same beyond the last place that a code can tell, equal
    /// rows on both sides of the end of a batch, and inputs that end before others.
    #[tokio::test]
    async fn test_merge_long_and_equal_rows() -> Result<()> {
        use arrow::compute::{SortColumn, lexsort_to_indices, take_record_batch};

        /// The sort keys of one input's rows
        type Input = Vec<(Option<i32>, Option<String>)>;

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("input", DataType::Int32, false),
            Field::new("row", DataType::Int32, false),
        ]));
        // Codes tell places in the first 393 KB of a row.
        let long = "x".repeat(450_000);
        let long = |end: &str| Some(format!("{long}{end}"));
        let short = |value: &str| Some(value.to_string());
        let equal = || vec![(Some(1), short("same")); 5];
        let cases: Vec<Vec<Input>> = vec![
            vec![
                vec![
                    (Some(1), long("")),
                    (Some(1), long("b")),
                    (Some(1), long("d")),
                ],
                vec![
                    (Some(1), long("a")),
                    (Some(1), long("b")),
                    (Some(1), long("b")),
                ],
                vec![
                    (Some(1), long("")),
                    (Some(1), short("y")),
                    (Some(2), long("a")),
                ],
                vec![
                    (None, long("c")),
                    (Some(1), long("c")),
                    (Some(1), long("cc")),
                ],
            ],
            vec![
                equal(),
                vec![],
                [equal(), vec![(Some(1), short("samf")), (Some(2), None)]].concat(),
                vec![(Some(1), short("same"))],
                [vec![(Some(0), short("same"))], equal()].concat(),
            ],
            vec![
                vec![(None, None); 4],
                vec![(None, None); 7],
                vec![(None, None)],
            ],
        ];
        for (case, inputs) in cases.into_iter().enumerate() {
            for descending in [false, true] {
                let options = SortOptions::new(descending, true);
                let sort = LexOrdering::new(vec![
                    PhysicalSortExpr::new(col("a", &schema)?, options),
                    PhysicalSortExpr::new(col("b", &schema)?, options),
                ])
                .unwrap();
                // Arrow's comparison of columns, which has no part in the merge
                let sorted = |batch: &RecordBatch, stable: bool| -> Result<RecordBatch> {
                    let columns = (0..if stable { 4 } else { 2 })
                        .map(|column| SortColumn {
                            values: Arc::clone(batch.column(column)),
                            options: (column < 2).then_some(options),
                        })
                        .collect::<Vec<_>>();
                    Ok(take_record_batch(
                        batch,
                        &lexsort_to_indices(&columns, None)?,
                    )?)
                };
                let mut batches = vec![];
                for (input, rows) in inputs.iter().enumerate() {
                    let input = Int32Array::from(vec![input as i32; rows.len()]);
                    let zeros = Int32Array::from(vec![0; rows.len()]);
                    let batch = RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![
                            Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.0))),
                            Arc::new(StringArray::from_iter(
                                rows.iter().map(|r| r.1.as_deref()),
                            )),
                            Arc::new(input),
                            Arc::new(zeros),
                        ],
                    )?;
                    let mut columns = sorted(&batch, false)?.columns().to_vec();
                    columns[3] =
                        Arc::new(Int32Array::from_iter_values(0..rows.len() as i32));
                    batches.push(RecordBatch::try_new(Arc::clone(&schema), columns)?);
                }
                let expected = sorted(&concat_batches(&schema, &batches)?, true)?;

                for rows_per_batch in [1, 2, 3, 100] {
                    for round_robin in [false, true] {
                        let streams = batches
                            .iter()
                            .map(|batch| {
                                let slices = (0..batch.num_rows())
                                    .step_by(rows_per_batch)
                                    .map(|start| {
                                        let len =
                                            rows_per_batch.min(batch.num_rows() - start);
                                        Ok(batch.slice(start, len))
                                    })
                                    .collect::<Vec<_>>();
                                Box::pin(RecordBatchStreamAdapter::new(
                                    Arc::clone(&schema),
                                    futures::stream::iter(slices),
                                ))
                                    as SendableRecordBatchStream
                            })
                            .collect();
                        let merged = StreamingMergeBuilder::new()
                            .with_streams(streams)
                            .with_schema(Arc::clone(&schema))
                            .with_expressions(&sort)
                            .with_metrics(BaselineMetrics::new(
                                &ExecutionPlanMetricsSet::new(),
                                0,
                            ))
                            .with_batch_size(4)
                            .with_round_robin_tie_breaker(round_robin)
                            .with_bypass_mempool()
                            .build()?;
                        let mut merged =
                            concat_batches(&schema, &collect(merged).await?)?;
                        if round_robin {
                            assert_eq!(merged.columns()[..2], expected.columns()[..2]);
                            // Equal keys may come from the inputs in turns.
                            merged = sorted(&merged, true)?;
                        }
                        // Not assert_eq, which would print the long rows
                        assert!(
                            merged == expected,
                            "case {case}, descending {descending}, {rows_per_batch} rows a batch, round robin {round_robin}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `sort`, and then the input and the place in it.
    fn stable_order(sort: &LexOrdering, schema: &Schema) -> Result<LexOrdering> {
        let mut exprs = sort.to_vec();
        for name in ["input", "row"] {
            exprs.push(PhysicalSortExpr::new_default(col(name, schema)?));
        }
        Ok(LexOrdering::new(exprs).unwrap())
    }

    #[tokio::test]
    async fn test_sort_merge_fetch_zero_with_only_1_stream() {
        test_fetch_0_should_output_0_rows(1, 0).await.unwrap();
    }
    #[tokio::test]
    async fn test_sort_merge_fetch_zero_with_2_streams() {
        test_fetch_0_should_output_0_rows(2, 0).await.unwrap();
    }
    #[tokio::test]
    async fn test_sort_merge_fetch_zero_with_only_1_spill_file() {
        test_fetch_0_should_output_0_rows(0, 1).await.unwrap();
    }
    #[tokio::test]
    async fn test_sort_merge_fetch_zero_with_2_spill_files() {
        test_fetch_0_should_output_0_rows(0, 2).await.unwrap();
    }
    #[tokio::test]
    async fn test_sort_merge_fetch_zero_with_1_stream_and_1_spill_file() {
        test_fetch_0_should_output_0_rows(1, 1).await.unwrap();
    }

    async fn test_fetch_0_should_output_0_rows(
        number_of_streams: usize,
        number_of_spilled_files: usize,
    ) -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let a: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 7, 9, 3]));
        let b: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"]));
        let batch = RecordBatch::try_from_iter(vec![("a", a), ("b", b)]).unwrap();
        let schema = batch.schema();

        let sort: LexOrdering = [PhysicalSortExpr {
            expr: col("b", &schema).unwrap(),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }]
        .into();

        let streams = (0..number_of_streams)
            .map(|_| {
                Box::pin(RecordBatchStreamAdapter::new(
                    Arc::clone(&schema),
                    futures::stream::iter(vec![Ok(batch.clone())]),
                )) as SendableRecordBatchStream
            })
            .collect::<Vec<SendableRecordBatchStream>>();

        let spill_manager = SpillManager::new(
            task_ctx.runtime_env(),
            SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            Arc::clone(&schema),
        );

        let mut sorted_spill_files: Vec<SortedSpillFile> = vec![];

        for _ in 0..number_of_spilled_files {
            let file = spill_manager
                .spill_record_batch_and_finish(std::slice::from_ref(&batch), "spill")
                .unwrap()
                .unwrap();
            sorted_spill_files.push(SortedSpillFile {
                file,
                max_record_batch_memory: batch.get_array_memory_size(),
            });
        }

        let sorted_output_stream = StreamingMergeBuilder::new()
            .with_batch_size(100)
            .with_metrics(BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0))
            // Just to avoid having to provide memory pool
            .with_bypass_mempool()
            .with_schema(schema)
            .with_streams(streams)
            .with_sorted_spill_files(sorted_spill_files)
            .with_spill_manager(spill_manager)
            .with_expressions(&sort)
            // The whole point of the test - fetch is 0
            .with_fetch(Some(0))
            .build()
            .unwrap();

        let collected = collect(sorted_output_stream).await.unwrap();
        let total: usize = collected.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0, "fetch=Some(0) must emit zero rows, got {total}");

        Ok(())
    }
}
