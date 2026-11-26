// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The state rows of an aggregation's grouping sets, unaggregated.
//!
//! A single aggregation over grouping sets without the empty set hands them to a final hash
//! aggregation, which spills by partition, as Spark's `Expand` and Trino's `GroupId` hand their
//! rows to an aggregation. A single aggregation whose groups do not fit hands over the states of
//! the rest of its input the same way.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::array::{AsArray, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use datafusion_common::Result;
use datafusion_expr::GroupsAccumulator;
use datafusion_physical_expr::PhysicalExpr;
use futures::{Stream, StreamExt, ready};

use super::aggregate_hash_table::create_group_accumulator;
use super::group_values::aggregate_sub_metrics;
use super::{
    AggregateExec, PhysicalGroupBy, aggregate_expressions, aggregate_metric_label,
    evaluate_group_by, evaluate_many, evaluate_optional,
};
use crate::{RecordBatchStream, SendableRecordBatchStream};

/// The state rows that a partial aggregation over grouping sets would aggregate, one for each
/// input row in each set, with the set's grouping ID.
pub(super) struct GroupingSetStates {
    group_by: PhysicalGroupBy,
    arguments: Vec<Vec<Arc<dyn PhysicalExpr>>>,
    filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
    accumulators: Vec<Box<dyn GroupsAccumulator>>,
    schema: SchemaRef,
}

impl GroupingSetStates {
    /// The state rows of `partial`, a partial aggregation of raw input rows.
    pub(super) fn new(partial: &AggregateExec) -> Result<Self> {
        Ok(Self {
            group_by: partial.group_expr().clone(),
            arguments: aggregate_expressions(
                partial.aggr_expr(),
                partial.mode(),
                partial.group_expr().num_group_exprs(),
            )?,
            filters: partial.filter_expr().to_vec(),
            // The conversion's metrics are the partial's own, which no plan shows.
            accumulators: partial
                .aggr_expr()
                .iter()
                .zip(aggregate_sub_metrics(
                    &partial.metrics,
                    0,
                    partial
                        .aggr_expr()
                        .iter()
                        .map(|expr| aggregate_metric_label(expr)),
                ))
                .map(|(expr, metrics)| create_group_accumulator(expr, metrics))
                .collect::<Result<_>>()?,
            schema: Arc::clone(&partial.schema),
        })
    }

    /// The state rows of `batch`.
    pub(super) fn states(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let group_values = evaluate_group_by(&self.group_by, batch)?;
        let input_values = evaluate_many(&self.arguments, batch)?;
        let filter_values = evaluate_optional(&self.filters, batch)?;
        let mut states = vec![];
        for ((accumulator, values), filter) in self
            .accumulators
            .iter()
            .zip(&input_values)
            .zip(&filter_values)
        {
            let filter = filter.as_ref().map(|filter| filter.as_boolean());
            states.extend(accumulator.convert_to_state(values, filter)?);
        }
        let batches = group_values
            .into_iter()
            .map(|mut columns| {
                columns.extend(states.iter().cloned());
                Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
            })
            .collect::<Result<Vec<_>>>()?;
        match batches.as_slice() {
            [batch] => Ok(batch.clone()),
            _ => Ok(concat_batches(&self.schema, &batches)?),
        }
    }

    /// The state rows of `input`, as a stream.
    pub(super) fn into_stream(
        self,
        input: SendableRecordBatchStream,
    ) -> SendableRecordBatchStream {
        Box::pin(GroupingSetStatesStream {
            states: self,
            input,
        })
    }
}

struct GroupingSetStatesStream {
    states: GroupingSetStates,
    input: SendableRecordBatchStream,
}

impl Stream for GroupingSetStatesStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let batch = ready!(self.input.poll_next_unpin(cx));
        Poll::Ready(batch.map(|batch| batch.and_then(|batch| self.states.states(&batch))))
    }
}

impl RecordBatchStream for GroupingSetStatesStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.states.schema)
    }
}
