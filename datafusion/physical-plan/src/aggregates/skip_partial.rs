// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::record_batch::RecordBatch;

use crate::metrics;

/// Tracks if the aggregate should skip partial aggregations
///
/// Used by [`crate::aggregates::hash_stream::PartialHashAggregateStream`].
pub(super) struct SkipAggregationProbe {
    // ========================================================================
    // PROPERTIES:
    // These fields are initialized at the start and remain constant throughout
    // the execution.
    // ========================================================================
    /// Aggregation ratio check performed when the number of input rows exceeds
    /// this threshold (from `SessionConfig`)
    probe_rows_threshold: usize,
    /// Maximum ratio of `num_groups` to `input_rows` for continuing aggregation
    /// (from `SessionConfig`). If the ratio exceeds this value, aggregation
    /// is skipped and input rows are directly converted to output
    probe_ratio_threshold: f64,
    /// The rule for a table past the cache: see [`Self::with_uncached`].
    uncached: Option<UncachedSkip>,

    // ========================================================================
    // STATES:
    // Fields changes during execution. Can be buffer, or state flags that
    // influence the execution in the parent aggregate stream
    // ========================================================================
    /// Number of processed input rows (updated during probing)
    input_rows: usize,
    /// Number of groups created for `input_rows` (updated during probing).
    /// A key that returns after an early emit is counted again, so this is the
    /// number of rows the stream outputs for `input_rows`.
    num_groups: usize,

    /// Flag indicating further data aggregation may be skipped (decision made
    /// when probing complete)
    should_skip: bool,
    /// Flag indicating further updates of `SkipAggregationProbe` state won't
    /// make any effect (set either while probing or on probing completion)
    is_locked: bool,

    // ========================================================================
    // METRICS:
    // ========================================================================
    /// Number of rows where state was output without aggregation.
    ///
    /// * If 0, all input rows were aggregated (should_skip was always false)
    ///
    /// * if greater than zero, the number of rows which were output directly
    ///   without aggregation
    skipped_aggregation_rows: metrics::Count,
}

impl SkipAggregationProbe {
    pub(super) fn new(
        probe_rows_threshold: usize,
        probe_ratio_threshold: f64,
        skipped_aggregation_rows: metrics::Count,
    ) -> Self {
        Self {
            input_rows: 0,
            num_groups: 0,
            probe_rows_threshold,
            probe_ratio_threshold,
            uncached: None,
            should_skip: false,
            is_locked: false,
            skipped_aggregation_rows,
        }
    }

    /// Also skips once, after at least `rows` rows, the table holds more than
    /// `cached_groups` groups and the rows have started at least `ratio` groups
    /// each; a `ratio` of 1.0 or more adds nothing.
    ///
    /// A table past the cache misses it on most lookups, and a partial
    /// aggregation's table holds the groups of every partition while each final
    /// aggregation holds those of its own: passing the rows on costs a shuffle
    /// and a lookup in a table a partition count smaller, which more often stays
    /// in the cache. Until the rows average several each per group, that costs
    /// less than aggregating them first. The rows are many more than the
    /// probe's, as the first rows over a few hundred thousand keys start groups
    /// almost as often as those over millions, while only the latter go on to.
    pub(super) fn with_uncached(
        mut self,
        cached_groups: usize,
        ratio: f64,
        rows: usize,
    ) -> Self {
        if ratio < 1.0 {
            self.uncached = Some(UncachedSkip {
                cached_groups,
                ratio,
                rows,
            });
        }
        self
    }

    /// Updates `SkipAggregationProbe` state:
    /// - adds the input rows of a batch and the groups it created
    /// - on `probe_rows_threshold` exceeded calculates
    ///   aggregation ratio and sets `should_skip` flag
    /// - if `should_skip` is set, locks further state updates
    pub(super) fn update_state(&mut self, input_rows: usize, new_groups: usize) {
        self.update_state_with_table(input_rows, new_groups, 0);
    }

    /// [`Self::update_state`], for a table that now holds `table_groups` groups.
    pub(super) fn update_state_with_table(
        &mut self,
        input_rows: usize,
        new_groups: usize,
        table_groups: usize,
    ) {
        if self.is_locked {
            return;
        }
        self.input_rows += input_rows;
        self.num_groups += new_groups;
        if self.input_rows >= self.probe_rows_threshold {
            self.should_skip = self.exceeds_ratio()
                || self.uncached.as_ref().is_some_and(|uncached| {
                    self.input_rows >= uncached.rows
                        && table_groups > uncached.cached_groups
                        && self.ratio() >= uncached.ratio
                });
            // Set is_locked to true only if we have decided to skip, otherwise we can try to skip
            // during processing the next record_batch.
            self.is_locked = self.should_skip;
        }
    }

    fn ratio(&self) -> f64 {
        self.num_groups as f64 / self.input_rows as f64
    }

    /// Whether the observed group rate exceeds the configured threshold,
    /// even if the full probe window has yet to arrive.
    pub(super) fn exceeds_ratio(&self) -> bool {
        self.ratio() > self.probe_ratio_threshold
    }

    pub(super) fn should_skip(&self) -> bool {
        self.should_skip
    }

    /// Record the number of rows that were output directly without aggregation
    pub(super) fn record_skipped(&mut self, batch: &RecordBatch) {
        self.skipped_aggregation_rows.add(batch.num_rows());
    }
}

/// When a table that outgrew the cache stops aggregating: see
/// [`SkipAggregationProbe::with_uncached`].
struct UncachedSkip {
    /// The most groups the table holds in the cache.
    cached_groups: usize,
    /// The fewest groups per row at which it stops once it holds more.
    ratio: f64,
    /// The rows before it decides.
    rows: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregates::grouped_hash_stream::GroupedHashAggregateStream;
    use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use crate::execution_plan::ExecutionPlan;
    use crate::test::TestMemoryExec;

    use std::sync::Arc;

    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::Result;
    use datafusion_execution::TaskContext;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use futures::StreamExt;

    // Migrated to PartialHashAggregateStream coverage in hash_stream.rs;
    // kept here for the legacy GroupedHashAggregateStream implementation.
    #[tokio::test]
    async fn test_skip_aggregation_probe_not_locked_until_skip() -> Result<()> {
        // Test that the probe is not locked until we actually decide to skip.
        // This allows us to continue evaluating the skip condition across multiple batches.
        //
        // Scenario:
        // - Batch 1: Hits rows threshold but NOT ratio threshold (low cardinality) -> don't skip
        // - Batch 2: Now hits ratio threshold (high cardinality) -> skip
        //
        // Without the fix, the probe would be locked after batch 1, preventing the skip
        // decision from being made on batch 2.

        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int32, false),
        ]));

        // Configure thresholds:
        // - probe_rows_threshold: 100 rows
        // - probe_ratio_threshold: 0.8 (80%)
        let probe_rows_threshold = 100;
        let probe_ratio_threshold = 0.8;

        // Batch 1: 100 rows with only 10 unique groups
        // Ratio: 10/100 = 0.1 (10%) < 0.8 -> should NOT skip
        // This will hit the rows threshold but not the ratio threshold
        let batch1_rows = 100;
        let batch1_groups = 10;
        let mut group_ids_batch1 = Vec::new();
        for i in 0..batch1_rows {
            group_ids_batch1.push((i % batch1_groups) as i32);
        }
        let values_batch1: Vec<i32> = vec![1; batch1_rows];

        let batch1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch1)),
                Arc::new(Int32Array::from(values_batch1)),
            ],
        )?;

        // Batch 2: 360 rows with 360 unique NEW groups (starting from group 10)
        // After batch 2, total: 460 rows, 370 groups
        // Ratio: 370/460 is about 0.804 (80.4%) > 0.8 -> SHOULD decide to skip
        let batch2_rows = 360;
        let batch2_groups = 360;
        let group_ids_batch2: Vec<i32> = (batch1_groups..(batch1_groups + batch2_groups))
            .map(|x| x as i32)
            .collect();
        let values_batch2: Vec<i32> = vec![1; batch2_rows];

        let batch2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch2)),
                Arc::new(Int32Array::from(values_batch2)),
            ],
        )?;

        // Batch 3: This batch should be skipped since we decided to skip after batch 2
        // 100 rows with 100 unique groups (continuing from where batch 2 left off)
        let batch3_rows = 100;
        let batch3_groups = 100;
        let batch3_start_group = batch1_groups + batch2_groups;
        let group_ids_batch3: Vec<i32> = (batch3_start_group
            ..(batch3_start_group + batch3_groups))
            .map(|x| x as i32)
            .collect();
        let values_batch3: Vec<i32> = vec![1; batch3_rows];

        let batch3 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch3)),
                Arc::new(Int32Array::from(values_batch3)),
            ],
        )?;

        let input_partitions = vec![vec![batch1, batch2, batch3]];

        let runtime = RuntimeEnvBuilder::default().build_arc()?;
        let mut task_ctx = TaskContext::default().with_runtime(runtime);

        // Configure skip aggregation settings
        let mut session_config = task_ctx.session_config().clone();
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
            &datafusion_common::ScalarValue::UInt64(Some(probe_rows_threshold)),
        );
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
            &datafusion_common::ScalarValue::Float64(Some(probe_ratio_threshold)),
        );
        task_ctx = task_ctx.with_session_config(session_config);
        let task_ctx = Arc::new(task_ctx);

        // Create aggregate: COUNT(*) GROUP BY group_col
        let group_expr = vec![(col("group_col", &schema)?, "group_col".to_string())];
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("count_value")
                .build()?,
        )];

        let exec = TestMemoryExec::try_new(&input_partitions, Arc::clone(&schema), None)?;
        let exec = Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));

        // Use Partial mode
        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_expr),
            aggr_expr,
            vec![None],
            exec,
            Arc::clone(&schema),
        )?;

        // Execute and collect results
        let mut stream =
            GroupedHashAggregateStream::new(&aggregate_exec, &Arc::clone(&task_ctx), 0)?;
        let mut results = Vec::new();

        while let Some(result) = stream.next().await {
            let batch = result?;
            results.push(batch);
        }

        // Check that skip aggregation actually happened.
        // The key metric is skipped_aggregation_rows.
        let metrics = aggregate_exec.metrics().unwrap();
        let skipped_rows = metrics
            .sum_by_name("skipped_aggregation_rows")
            .map(|m| m.as_usize())
            .unwrap_or(0);

        // We expect batch 3's rows to be skipped (100 rows)
        assert_eq!(
            skipped_rows, batch3_rows,
            "Expected batch 3's rows ({batch3_rows}) to be skipped",
        );

        Ok(())
    }

    /// A table past the cache stops at the uncached ratio, after the uncached
    /// rule's rows; one in the cache, or
    /// rows that start fewer groups, keep aggregating to the probe's ratio.
    #[test]
    fn test_skip_aggregation_probe_uncached_table() {
        let probe = || {
            SkipAggregationProbe::new(100, 0.8, metrics::Count::new())
                .with_uncached(1000, 0.2, 1000)
        };

        // Past the cache, one group every two rows: stops.
        let mut past = probe();
        past.update_state_with_table(4000, 2000, 2000);
        assert!(past.should_skip());

        // As many groups per row, all of them in the cache: aggregates on.
        let mut cached = probe();
        cached.update_state_with_table(1600, 800, 800);
        assert!(!cached.should_skip());

        // Past the cache, but one group every ten rows: aggregates on, and
        // stops once the rows start groups more often.
        let mut reducing = probe();
        reducing.update_state_with_table(20_000, 2000, 2000);
        assert!(!reducing.should_skip());
        reducing.update_state_with_table(10_000, 4000, 6000);
        assert!(reducing.should_skip());

        // A ratio of 1.0 adds nothing.
        let mut off = SkipAggregationProbe::new(100, 0.8, metrics::Count::new())
            .with_uncached(1000, 1.0, 1000);
        off.update_state_with_table(4000, 2000, 2000);
        assert!(!off.should_skip());

        // Before the probe's rows, nothing stops; past them, the uncached rule
        // waits for its own.
        let mut early = probe();
        early.update_state_with_table(50, 40, 2000);
        assert!(!early.should_skip());
        early.update_state_with_table(450, 160, 2000);
        assert!(!early.should_skip());
        early.update_state_with_table(500, 200, 2000);
        assert!(early.should_skip());
    }

    #[test]
    fn test_skip_aggregation_probe_equality_does_not_skip() {
        // When num_groups / input_rows == probe_ratio_threshold, the `>` boundary
        // means we must NOT skip: equality is not sufficient to trigger skip.
        let threshold_ratio = 0.5_f64;
        let threshold_rows = 10_usize;
        let mut probe = SkipAggregationProbe::new(
            threshold_rows,
            threshold_ratio,
            metrics::Count::new(),
        );

        // 10 rows, 5 groups: ratio = 5/10 = 0.5 exactly equals threshold
        probe.update_state(10, 5);

        assert!(
            !probe.should_skip(),
            "ratio == threshold should not trigger skip (boundary is exclusive)"
        );
    }
}
