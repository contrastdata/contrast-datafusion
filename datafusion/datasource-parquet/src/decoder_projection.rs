// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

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

use arrow::array::{
    Array, AsArray, BooleanArray, BooleanBufferBuilder, RecordBatch, RecordBatchOptions,
};
use arrow::compute::{and, filter_record_batch};
use arrow::datatypes::{Schema, SchemaRef};

use datafusion_common::cast::as_boolean_array;
use datafusion_common::{DataFusionError, HashMap, Result, ScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::projection::{ProjectionExprs, Projector};
use datafusion_physical_expr::utils::{
    collect_columns, reassign_expr_columns, visit_columns,
};
use datafusion_physical_expr_adapter::replace_columns_with_literals;

use parquet::arrow::ProjectionMask;
use parquet::schema::types::SchemaDescriptor;

use crate::adaptive_row_filter::checks_every_row;
use crate::byte_strings::{ByteStrings, validated_strings};
use crate::opener::condition::ConditionRecorder;
use crate::opener::{VirtualColumnsState, append_fields};
use crate::projection_read_plan::build_projection_read_plan;

/// The filters a [`DecoderProjection`] evaluates on each decoded batch.
#[derive(Clone, Copy)]
pub(crate) struct BatchFilters<'a> {
    /// Drops the rows it rejects.
    pub filter: Option<&'a Arc<dyn PhysicalExpr>>,
    /// Each drops the rows it rejects of those `filter` and the ones before it
    /// keep.
    pub dynamic_filters: &'a [Arc<dyn PhysicalExpr>],
    /// Notes the rows `filter` keeps, before `dynamic_filters` see them, or
    /// those both and `observed` keep if it observes the output, by the
    /// virtual column of row numbers it names.
    pub recorder: Option<(&'a Arc<ConditionRecorder>, &'a str)>,
    /// Evaluated for the recorder alone: the operators after the scan apply
    /// it to the rows it does not drop.
    pub observed: Option<&'a Arc<dyn PhysicalExpr>>,
}

/// The position of the first field of `schema` with each name: what
/// [`Schema::index_of`] finds, without a scan of the fields for each column of
/// a wide table.
fn positions_by_name(schema: &Schema) -> HashMap<&str, usize> {
    let mut positions = HashMap::with_capacity(schema.fields().len());
    for (position, field) in schema.fields().iter().enumerate() {
        positions.entry(field.name().as_str()).or_insert(position);
    }
    positions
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
    filter: Option<BatchFilter>,
    /// Evaluated in turn, after the recorder notes the rows `filter` keeps,
    /// each on the rows kept so far if few are, or on every row if it checks
    /// every row (see [`checks_every_row`]).
    dynamic_filters: Vec<BatchFilter>,
    /// Notes the rows `filter` keeps, by the row numbers of the stream
    /// schema's column at the index.
    recorder: Option<(Arc<ConditionRecorder>, usize)>,
    /// Evaluated for the recorder alone, on the rows the filters keep.
    observed: Option<BatchFilter>,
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
            dynamic_filters,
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
            .chain(dynamic_filters)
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
        let positions = positions_by_name(&stream_schema);
        let mut projection_inputs = Vec::with_capacity(projection.as_ref().len());
        let mut missing = None;
        for projected in projection.iter() {
            visit_columns(&projected.expr, |column| {
                match positions.get(column.name()) {
                    Some(&position) => projection_inputs.push(position),
                    None => missing = Some(column.name().to_string()),
                }
            });
        }
        if let Some(name) = missing {
            // The error of a lookup by name, with the names there are.
            stream_schema.index_of(&name)?;
        }
        projection_inputs.sort_unstable();
        projection_inputs.dedup();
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
        let positions = positions_by_name(&input_schema);
        let rebased_projection = projection.clone().try_map_exprs(|expr| {
            match expr
                .downcast_ref::<Column>()
                .and_then(|column| Some((column, *positions.get(column.name())?)))
            {
                Some((column, position)) if column.index() == position => {
                    Ok(Arc::clone(&expr))
                }
                Some((column, position)) => {
                    Ok(Arc::new(Column::new(column.name(), position)) as _)
                }
                None => reassign_expr_columns(expr, &input_schema),
            }
        })?;
        drop(positions);
        let projector = rebased_projection.make_projector(&input_schema)?;
        let filter = filter
            .map(|filter| BatchFilter::try_new(filter, &stream_schema))
            .transpose()?;
        let dynamic_filters = dynamic_filters
            .iter()
            .map(|filter| BatchFilter::try_new(filter, &stream_schema))
            .collect::<Result<Vec<_>>>()?;
        let observed = observed
            .map(|filter| BatchFilter::try_new(filter, &stream_schema))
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
            dynamic_filters,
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
            .map(|filter| filter.kept_rows(batch))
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
        // As a conjunction, each dynamic filter checks only the rows kept so
        // far when few are, except one that checks every row: the adaptive row
        // filters measure one still sampled on the rows the decoder would skip
        // by, and one that does not pay keeps them all without checking.
        for filter in &self.dynamic_filters {
            let dynamic = match kept.as_ref().map(selected_rows) {
                Some(selected) if selected.true_count() == 0 => break,
                Some(selected)
                    if selected.true_count() as f64
                        <= batch.num_rows() as f64 * PRE_SELECTION_THRESHOLD
                        && !checks_every_row(&filter.expr) =>
                {
                    filter
                        .kept_rows_of(batch, &selected)?
                        .map(|narrowed| narrow(&selected, &narrowed))
                }
                _ => filter.kept_rows(batch)?,
            };
            if let Some(dynamic) = dynamic {
                kept = Some(match kept {
                    Some(kept) => and(&kept, &dynamic)?,
                    None => dynamic,
                });
            }
        }
        if observes_output {
            // The recorder also checks TopK bounds the adaptive filters
            // may have skipped. Only surviving rows can match. Keep the
            // scan's own mask independent of this extra observation.
            match &self.observed {
                Some(filter) => {
                    observe(filter.observed_rows(batch, kept.as_ref())?.as_ref())
                }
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

/// A filter evaluated on the decoded batches, over the columns of the
/// decoder's stream schema it reads alone: a conjunction compacts the rows of
/// the batch it is evaluated on ahead of a costly conjunct when few are left,
/// which then copies no other columns.
struct BatchFilter {
    /// The columns of the stream schema the filter reads.
    columns: Vec<usize>,
    /// The filter, over those columns.
    expr: Arc<dyn PhysicalExpr>,
}

impl BatchFilter {
    /// `filter` over the columns of `stream_schema`.
    fn try_new(
        filter: &Arc<dyn PhysicalExpr>,
        stream_schema: &SchemaRef,
    ) -> Result<Self> {
        let expr = reassign_expr_columns(Arc::clone(filter), stream_schema)?;
        let columns = collect_columns(&expr)
            .iter()
            .map(|column| column.index())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let schema = stream_schema.project(&columns)?;
        Ok(Self {
            expr: reassign_expr_columns(expr, &schema)?,
            columns,
        })
    }

    /// The rows of `batch`, of the stream schema, that the filter keeps;
    /// `None` if it keeps them all.
    fn kept_rows(&self, batch: &RecordBatch) -> Result<Option<BooleanArray>> {
        kept_rows(&self.expr, &batch.project(&self.columns)?)
    }

    /// Intersect the recorder's bounds with the scan's survivors. Map
    /// sparse results back to the original batch so that they still line
    /// up with the file row numbers.
    fn observed_rows(
        &self,
        batch: &RecordBatch,
        kept: Option<&BooleanArray>,
    ) -> Result<Option<BooleanArray>> {
        let Some(mask) = kept else {
            return self.kept_rows(batch);
        };
        // TopK bounds can be cheap numeric comparisons. Compact more
        // conservatively than for arbitrary dynamic predicates.
        let count = mask.true_count();
        if count == 0 {
            return Ok(Some(mask.clone()));
        }
        if count <= batch.num_rows() / 16 {
            let selected = selected_rows(mask);
            return Ok(Some(match self.kept_rows_of(batch, &selected)? {
                Some(rows) => narrow(&selected, &rows),
                None => mask.clone(),
            }));
        }
        Ok(Some(match self.kept_rows(batch)? {
            Some(rows) => and(mask, &rows)?,
            None => mask.clone(),
        }))
    }

    /// Of the rows of `batch` that `selected` (without NULLs) selects, the
    /// ones the filter keeps, one value for each; `None` if it keeps them all.
    fn kept_rows_of(
        &self,
        batch: &RecordBatch,
        selected: &BooleanArray,
    ) -> Result<Option<BooleanArray>> {
        kept_rows(
            &self.expr,
            &filter_record_batch(&batch.project(&self.columns)?, selected)?,
        )
    }
}

/// The share of a batch's rows at most that the filters kept so far may keep
/// for a dynamic filter to check only those, as DataFusion's conjunctions do
/// (`PRE_SELECTION_THRESHOLD`).
const PRE_SELECTION_THRESHOLD: f64 = 0.2;

/// The rows `kept` keeps, without NULLs.
fn selected_rows(kept: &BooleanArray) -> BooleanArray {
    match kept.nulls() {
        Some(nulls) => BooleanArray::new(kept.values() & nulls.inner(), None),
        None => kept.clone(),
    }
}

/// `selected` (without NULLs) narrowed to the rows it selects that `kept`, one
/// value for each, keeps.
fn narrow(selected: &BooleanArray, kept: &BooleanArray) -> BooleanArray {
    let mut narrowed = BooleanBufferBuilder::new(selected.len());
    narrowed.append_n(selected.len(), false);
    for (row, keep) in selected.values().set_indices().zip(kept.iter()) {
        if keep == Some(true) {
            narrowed.set_bit(row, true);
        }
    }
    BooleanArray::new(narrowed.finish(), None)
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

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_physical_expr::expressions::{Column, lit};

    #[test]
    fn refining_a_sparse_mask_keeps_original_row_numbers() -> Result<()> {
        let values = BooleanArray::from_iter((0..64).map(|i| match i {
            7 => None,
            25 => Some(false),
            _ => Some(true),
        }));
        let batch = RecordBatch::try_from_iter([("b", Arc::new(values) as _)])?;
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("b", 0));
        let filter = BatchFilter::try_new(&column, &batch.schema())?;
        let mask = BooleanArray::from_iter((0..64).map(|i| match i {
            2 => None,
            7 | 9 | 25 | 31 => Some(true),
            _ => Some(false),
        }));
        let rows = filter.observed_rows(&batch, Some(&mask))?.unwrap();
        assert_eq!(rows.values().set_indices().collect::<Vec<_>>(), [9, 31]);
        let dense = BooleanArray::from(vec![true; 64]);
        let all = filter.kept_rows(&batch)?;
        assert_eq!(filter.observed_rows(&batch, Some(&dense))?, all);
        assert_eq!(filter.observed_rows(&batch, None)?, all);
        // A bound may still be pending, in which case it keeps all survivors.
        let pending = BatchFilter::try_new(&lit(true), &batch.schema())?;
        assert_eq!(pending.observed_rows(&batch, Some(&mask))?, Some(mask));
        let empty = BooleanArray::from(vec![false; 64]);
        assert_eq!(filter.observed_rows(&batch, Some(&empty))?, Some(empty));
        Ok(())
    }
}
