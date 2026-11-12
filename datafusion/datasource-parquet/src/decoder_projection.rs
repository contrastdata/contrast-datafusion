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

//! Decoder-projection construction for the parquet scan.
//!
//! [`DecoderProjection`] owns the two halves of "project a decoded parquet
//! batch onto the scan's output schema":
//!
//! * the [`ProjectionMask`] installed on the parquet decoder (and on any
//!   rebuild performed via `into_builder` at a row-group boundary), and
//! * the per-batch transform ([`DecoderProjection::map`]) that applies the
//!   projector and, when needed, rebuilds the batch with the user's
//!   `output_schema` to recover metadata / nullability the file schema does
//!   not carry.
//!
//! The transform also drops the rows that the filter the scan evaluates after
//! decoding rejects, before the projection evaluates its expressions, and
//! checks the values of the kept rows of the columns read as bytes (see
//! [`ByteStrings`]) as the strings they are.
//!
//! The opener constructs one [`DecoderProjection`] per file via
//! [`DecoderProjection::try_new`] and hands it to the push-decoder stream,
//! which calls [`map`](DecoderProjection::map) on every decoded batch.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::{AsArray, BooleanArray, RecordBatch, RecordBatchOptions};
use arrow::compute::and;
use arrow::compute::filter_record_batch;
use arrow::datatypes::SchemaRef;

use datafusion_common::cast::as_boolean_array;
use datafusion_common::{DataFusionError, Result, ScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::projection::{ProjectionExprs, Projector};
use datafusion_physical_expr::utils::{collect_columns, reassign_expr_columns};
use datafusion_physical_expr_adapter::replace_columns_with_literals;

use parquet::arrow::ProjectionMask;
use parquet::schema::types::SchemaDescriptor;

use crate::byte_strings::{ByteStrings, validated_strings};
use crate::opener::condition::ConditionRecorder;
use crate::opener::{VirtualColumnsState, append_fields};
use crate::projection_read_plan::build_projection_read_plan;

/// The filters a [`DecoderProjection`] evaluates on each decoded batch.
#[derive(Clone, Copy)]
pub(crate) struct BatchFilters<'a> {
    /// Drops the rows it rejects.
    pub filter: Option<&'a Arc<dyn PhysicalExpr>>,
    /// Drops the rows it rejects of those `filter` keeps.
    pub dynamic_filter: Option<&'a Arc<dyn PhysicalExpr>>,
    /// Notes the rows `filter` keeps, before `dynamic_filter` sees them, or
    /// those both and `observed` keep if it observes the output, by the
    /// virtual column of row numbers it names.
    pub recorder: Option<(&'a Arc<ConditionRecorder>, &'a str)>,
    /// Evaluated for the recorder alone: the operators after the scan apply
    /// it to the rows it does not drop.
    pub observed: Option<&'a Arc<dyn PhysicalExpr>>,
}

/// Per-file decoder projection: the [`ProjectionMask`] installed on the
/// parquet decoder, plus the per-batch transform that maps the decoder's
/// output onto the scan's `output_schema`.
///
/// Built once per file by the opener via [`Self::try_new`]; the
/// push-decoder stream installs [`Self::projection_mask`] on the decoder
/// (and on any rebuild performed via `into_builder` at a row-group
/// boundary) and calls [`Self::map`] on every decoded batch.
pub(crate) struct DecoderProjection {
    projection_mask: ProjectionMask,
    /// The filter evaluated on each decoded batch before it is projected,
    /// over the decoder's stream schema.
    filter: Option<Arc<dyn PhysicalExpr>>,
    /// Evaluated on the rows `filter` keeps, after the recorder notes them.
    dynamic_filter: Option<Arc<dyn PhysicalExpr>>,
    /// Notes the rows `filter` keeps, by the row numbers of the stream
    /// schema's column at the index.
    recorder: Option<(Arc<ConditionRecorder>, usize)>,
    /// Evaluated for the recorder alone, on the rows the filters keep.
    observed: Option<Arc<dyn PhysicalExpr>>,
    /// The columns of the decoder's stream schema that the projection reads.
    projection_inputs: Vec<usize>,
    /// The positions in `projection_inputs` of the columns read as bytes,
    /// which the projection takes as strings.
    byte_strings: Vec<usize>,
    /// The schema of the `projection_inputs`, with those columns as strings.
    input_schema: SchemaRef,
    /// Projects the `projection_inputs` of a batch.
    projector: Projector,
    output_schema: SchemaRef,
    /// `true` when the projector's output schema differs from `output_schema`
    /// in metadata / nullability and [`map`](Self::map) must rebuild the batch
    /// with `output_schema`.
    replace_schema: bool,
}

impl DecoderProjection {
    /// Build the decoder projection for a file.
    ///
    /// `projection` references columns in `physical_file_schema` (i.e. already
    /// adapted by the per-file expr adapter); `parquet_schema` is the
    /// corresponding parquet [`SchemaDescriptor`]. `output_schema` is what
    /// consumers of the scan stream expect.
    ///
    /// `filters`, over `physical_file_schema` too, are evaluated on each
    /// decoded batch, and the rows they reject are dropped from the projected
    /// batch; the decoder reads their columns as well.
    ///
    /// `virtual_state`, when present, describes virtual columns the reader
    /// will append to each decoded batch (e.g. parquet `row_number`). Virtual
    /// columns are stripped from the projection fed into
    /// `build_projection_read_plan` (which only understands file columns) and
    /// appended to the stream schema so the projector can resolve them.
    ///
    /// `byte_strings`, when present, are the columns the decoder produces as
    /// bytes, which `filters` compare as such.
    pub(crate) fn try_new(
        projection: &ProjectionExprs,
        physical_file_schema: &SchemaRef,
        parquet_schema: &SchemaDescriptor,
        output_schema: &SchemaRef,
        virtual_state: Option<&VirtualColumnsState>,
        filters: BatchFilters<'_>,
        byte_strings: Option<&ByteStrings>,
    ) -> Result<Self> {
        let BatchFilters {
            filter,
            dynamic_filter,
            recorder,
            observed,
        } = filters;
        // Virtual columns are produced by the reader separately from the
        // projection mask, so strip them from the expressions we feed into
        // `build_projection_read_plan`. We substitute each virtual column
        // reference with a null literal; that leaves the remaining Column
        // refs (into `physical_file_schema`) intact for
        // `ProjectionMask::roots`, which only understands file columns.
        let projection_for_read_plan = match virtual_state {
            None => projection.clone(),
            Some(state) => projection.clone().try_map_exprs(|expr| {
                replace_columns_with_literals(expr, state.null_replacements())
            })?,
        };
        let filters_for_read_plan = filter
            .into_iter()
            .chain(dynamic_filter)
            .chain(observed)
            .map(|filter| match virtual_state {
                None => Ok(Arc::clone(filter)),
                Some(state) => replace_columns_with_literals(
                    Arc::clone(filter),
                    state.null_replacements(),
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        let read_plan = build_projection_read_plan(
            projection_for_read_plan
                .expr_iter()
                .chain(filters_for_read_plan),
            physical_file_schema,
            parquet_schema,
        );

        // The reader produces projected file columns followed by any virtual
        // columns (`ArrowReaderOptions::with_virtual_columns` appends them to
        // each decoded batch).
        let stream_schema = match virtual_state {
            Some(state) => {
                append_fields(&read_plan.projected_schema, state.virtual_columns())
            }
            None => Arc::clone(&read_plan.projected_schema),
        };

        // Rebase the projection onto the columns it reads of the decoder's
        // stream schema (column indices change because the decoder yields only
        // the masked columns, and the filter's rows are dropped from these
        // columns before the projection evaluates its expressions).
        let projection_inputs = projection
            .expr_iter()
            .flat_map(|expr| collect_columns(&expr))
            .map(|column| stream_schema.index_of(column.name()))
            .collect::<Result<BTreeSet<_>, _>>()?
            .into_iter()
            .collect::<Vec<_>>();
        let input_schema = Arc::new(stream_schema.project(&projection_inputs)?);
        let byte_strings = input_schema
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, field)| {
                byte_strings.is_some_and(|columns| columns.contains(field.name()))
            })
            .map(|(position, _)| position)
            .collect();
        let rebased_projection = projection
            .clone()
            .try_map_exprs(|expr| reassign_expr_columns(expr, &input_schema))?;
        let projector = rebased_projection.make_projector(&input_schema)?;
        let filter = filter
            .map(|filter| reassign_expr_columns(Arc::clone(filter), &stream_schema))
            .transpose()?;
        let dynamic_filter = dynamic_filter
            .map(|filter| reassign_expr_columns(Arc::clone(filter), &stream_schema))
            .transpose()?;
        let observed = observed
            .map(|filter| reassign_expr_columns(Arc::clone(filter), &stream_schema))
            .transpose()?;
        let recorder = recorder
            .map(|(recorder, row_number)| {
                Ok::<_, DataFusionError>((
                    Arc::clone(recorder),
                    stream_schema.index_of(row_number)?,
                ))
            })
            .transpose()?;

        // Compare against the projector's *output* schema rather than the
        // stream schema, so future widening of the mask (e.g. for post-scan
        // filter columns) does not flip this flag.
        let replace_schema = projector.output_schema() != output_schema;

        Ok(Self {
            projection_mask: read_plan.projection_mask,
            filter,
            dynamic_filter,
            recorder,
            observed,
            projection_inputs,
            byte_strings,
            input_schema,
            projector,
            output_schema: Arc::clone(output_schema),
            replace_schema,
        })
    }

    /// The projection mask to install on every parquet decoder in the scan.
    pub(crate) fn projection_mask(&self) -> &ProjectionMask {
        &self.projection_mask
    }

    /// Map a decoded batch onto the scan's output schema.
    ///
    /// Applies the [`Projector`] and, when the projector's output schema
    /// differs from `output_schema` in metadata or nullability, rebuilds the
    /// batch with `output_schema` (some writers emit OPTIONAL fields even when
    /// the data has no nulls; some logical schemas carry field-level metadata
    /// the file schema does not).
    pub(crate) fn map(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let mut inputs = batch.project(&self.projection_inputs)?;
        // Evaluated over the decoded columns, then applied to the ones the
        // projection reads only, before it evaluates its expressions.
        let mut kept = self
            .filter
            .as_ref()
            .map(|filter| kept_rows(filter, batch))
            .transpose()?
            .flatten();
        let observe = |kept: Option<&BooleanArray>| {
            if let Some((recorder, row_numbers)) = &self.recorder {
                recorder.observe(batch.column(*row_numbers).as_primitive(), kept);
            }
        };
        let observes_output = self
            .recorder
            .as_ref()
            .is_some_and(|(recorder, _)| recorder.observes_output());
        if !observes_output {
            observe(kept.as_ref());
        }
        if let Some(dynamic) = self
            .dynamic_filter
            .as_ref()
            .map(|filter| kept_rows(filter, batch))
            .transpose()?
            .flatten()
        {
            kept = Some(match kept {
                Some(kept) => and(&kept, &dynamic)?,
                None => dynamic,
            });
        }
        if observes_output {
            match self
                .observed
                .as_ref()
                .map(|filter| kept_rows(filter, batch))
                .transpose()?
                .flatten()
            {
                Some(observed) => observe(Some(&match &kept {
                    Some(kept) => and(kept, &observed)?,
                    None => observed,
                })),
                None => observe(kept.as_ref()),
            }
        }
        if let Some(kept) = kept {
            inputs = filter_record_batch(&inputs, &kept)?;
        }
        if !self.byte_strings.is_empty() {
            let num_rows = inputs.num_rows();
            let mut columns = inputs.columns().to_vec();
            for &position in &self.byte_strings {
                columns[position] = validated_strings(&columns[position])?;
            }
            let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
            inputs = RecordBatch::try_new_with_options(
                Arc::clone(&self.input_schema),
                columns,
                &options,
            )?;
        }
        let projected = self.projector.project_batch(&inputs)?;
        if !self.replace_schema {
            return Ok(projected);
        }
        let (_stream_schema, arrays, num_rows) = projected.into_parts();
        let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.output_schema),
            arrays,
            &options,
        )?)
    }
}

/// The rows of `batch` that `filter` keeps; `None` if it keeps them all.
fn kept_rows(
    filter: &Arc<dyn PhysicalExpr>,
    batch: &RecordBatch,
) -> Result<Option<BooleanArray>> {
    match filter.evaluate(batch)? {
        ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))) => Ok(None),
        kept => Ok(Some(
            as_boolean_array(&kept.into_array(batch.num_rows())?)?.clone(),
        )),
    }
}
