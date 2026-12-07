// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

use crate::aggregates::group_values::{AccumulatorPhase, new_group_values};
use crate::aggregates::order::GroupClustering;
use crate::aggregates::{AggregateExec, evaluate_group_by};
use arrow::array::{ArrayRef, UInt64Array};
use arrow::compute::{partition, take};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, assert_eq_or_internal_err};
use datafusion_expr::EmitTo;

use super::common::{
    AggregateHashTable, AggregateHashTableBuffer, AggregateHashTableState,
    HashAggregateAccumulator, PartialMarker, PartialSkipMarker,
};

/// Implementation specific to partial aggregation, where the table stores
/// partial aggregate states and the input rows are raw rows.
///
/// Example: `AVG(x) GROUP BY k`
///
/// - Aggregate table stores: `k, sum(x), count(x)`
/// - Input rows: `k, x`
impl AggregateHashTable<PartialMarker> {
    pub(in crate::aggregates) fn new(
        agg: &AggregateExec,
        partition: usize,
        output_schema: SchemaRef,
        batch_size: usize,
    ) -> Result<Self> {
        Self::new_with_filters(
            agg,
            partition,
            Arc::clone(&output_schema),
            output_schema,
            batch_size,
            agg.filter_expr().to_vec(),
        )
    }

    /// Emits the next batch of aggregated group keys and aggregate states.
    ///
    /// The output batch size is determined by `self.batch_size`.
    ///
    /// Returns `Some(batch)` for each emitted batch, `None` when output is
    /// exhausted, and an internal error if polled in the `Building` state.
    pub(in crate::aggregates) fn next_output_batch(
        &mut self,
    ) -> Result<Option<RecordBatch>> {
        self.next_output_batch_inner(
            HashAggregateAccumulator::state,
            AccumulatorPhase::State,
        )
    }

    /// In skip-partial-aggregation optimization, when a decision has been made to skip
    /// partial stage, build a typed hash table only for aggregation state conversion
    /// row-by-row.
    pub(in crate::aggregates) fn partial_skip_table(
        &self,
    ) -> Result<AggregateHashTable<PartialSkipMarker>> {
        let state = self.state.building();
        let group_schema = state.group_by.group_schema(&self.input_schema)?;
        let group_values = new_group_values(group_schema, &GroupClustering::None)?;
        let accumulators = state
            .accumulators
            .iter()
            .map(HashAggregateAccumulator::empty_like)
            .collect::<Result<Vec<_>>>()?;

        Ok(AggregateHashTable {
            group_by_metrics: self.group_by_metrics.clone(),
            aggregate_argument_metrics: self.aggregate_argument_metrics.clone(),
            aggregate_accumulator_metrics: Arc::clone(
                &self.aggregate_accumulator_metrics,
            ),
            aggregate_submetrics: self.aggregate_submetrics.clone(),
            input_schema: Arc::clone(&self.input_schema),
            output_schema: Arc::clone(&self.output_schema),
            state_schema: Arc::clone(&self.state_schema),
            batch_size: self.batch_size,
            state: AggregateHashTableState::Building(AggregateHashTableBuffer {
                group_by: Arc::clone(&state.group_by),
                group_values,
                batch_group_indices: Default::default(),
                batch_group_counts: Default::default(),
                count_rows: false,
                accumulators,
            }),
            _mode: PhantomData,
        })
    }

    /// Partial aggregation consumes raw input rows and updates the table's
    /// partial-state accumulators.
    pub(in crate::aggregates) fn aggregate_batch(
        &mut self,
        batch: &RecordBatch,
    ) -> Result<()> {
        self.aggregate_batch_inner::<true>(
            batch,
            HashAggregateAccumulator::update_batch,
            AccumulatorPhase::Update,
        )
    }

    pub(in crate::aggregates) fn start_output(&mut self) -> Result<()> {
        self.init_empty_grouping_sets()?;
        self.start_outputting();
        Ok(())
    }
}

impl AggregateHashTable<PartialSkipMarker> {
    pub(in crate::aggregates) fn convert_batch_to_state(
        &mut self,
        batch: &RecordBatch,
    ) -> Result<RecordBatch> {
        let state = self.state.building_mut();
        let grouping_set_args = self
            .group_by_metrics
            .time_group_key_preparation(|| evaluate_group_by(&state.group_by, batch))?;

        assert_eq_or_internal_err!(
            grouping_set_args.len(),
            1,
            "group_values expected to have single element"
        );
        let mut output = grouping_set_args.into_iter().next().unwrap_or_default();

        let accumulator_metrics = Arc::clone(&self.aggregate_accumulator_metrics);
        if let Some(runs) = runs_of_equal_keys(&output, batch.num_rows()) {
            // Sized up front: collecting a `flat_map` grows the vector as it goes.
            let mut groups = Vec::with_capacity(batch.num_rows());
            for (group, run) in runs.iter().enumerate() {
                groups.resize(groups.len() + run.len(), group);
            }
            let starts = runs
                .iter()
                .map(|run| run.start as u64)
                .collect::<UInt64Array>();
            let mut output = output
                .iter()
                .map(|keys| take(keys.as_ref(), &starts, None))
                .collect::<Result<Vec<_>, _>>()?;
            for (idx, acc) in state.accumulators.iter_mut().enumerate() {
                let values = self.group_by_metrics.time_aggregate_arguments(|| {
                    self.aggregate_argument_metrics
                        .time(idx, || acc.evaluate_compacted_args(batch))
                })?;
                accumulator_metrics.time(idx, AccumulatorPhase::Update, || {
                    acc.update_batch(&values, &groups, runs.len())
                })?;
                output.extend(accumulator_metrics.time(
                    idx,
                    AccumulatorPhase::State,
                    || acc.state(EmitTo::All),
                )?);
            }
            return Ok(RecordBatch::try_new(
                Arc::clone(&self.output_schema),
                output,
            )?);
        }
        for (idx, acc) in state.accumulators.iter_mut().enumerate() {
            let values = self.group_by_metrics.time_aggregate_arguments(|| {
                self.aggregate_argument_metrics
                    .time(idx, || acc.evaluate_row_aligned_args(batch))
            })?;

            output.extend(accumulator_metrics.time(
                idx,
                AccumulatorPhase::ConvertToState,
                || acc.convert_to_state(&values),
            )?);
        }

        Ok(RecordBatch::try_new(
            Arc::clone(&self.output_schema),
            output,
        )?)
    }
}

/// The runs of consecutive rows with equal group keys among `rows` rows, when
/// there are rows and merging each run into one state leaves at most three
/// quarters of them: the rows of a group then come together, as in input
/// clustered by its keys.
fn runs_of_equal_keys(keys: &[ArrayRef], rows: usize) -> Option<Vec<Range<usize>>> {
    if rows == 0 {
        return None;
    }
    let runs = partition(keys).ok()?.ranges();
    (runs.len() * 4 <= rows * 3).then_some(runs)
}
