// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The value of an aggregate after each row, for
//! [`Accumulator::update_batch_running`]
//!
//! [`Accumulator::update_batch_running`]: datafusion_expr_common::accumulator::Accumulator::update_batch_running

use arrow::array::{Array, ArrowPrimitiveType, BooleanBufferBuilder, PrimitiveArray};
use arrow::buffer::NullBuffer;
use arrow::datatypes::DataType;
use datafusion_common::Result;

/// The results of an aggregate that is null until its first valid input, after each row of
/// `values`.
///
/// `has_value` tells whether the aggregate had a valid input before `values`. `next` is
/// called for each row in order with its value, `None` for a null, and returns the result
/// after that row. What it returns before the first valid input is not used.
pub fn running_values<I: ArrowPrimitiveType, O: ArrowPrimitiveType>(
    values: &PrimitiveArray<I>,
    has_value: bool,
    data_type: &DataType,
    mut next: impl FnMut(Option<I::Native>) -> Result<O::Native>,
) -> Result<PrimitiveArray<O>> {
    let Some(nulls) = values.nulls().filter(|nulls| nulls.null_count() > 0) else {
        let results: Vec<O::Native> = values
            .values()
            .iter()
            .map(|&value| next(Some(value)))
            .collect::<Result<_>>()?;
        return Ok(
            PrimitiveArray::new(results.into(), None).with_data_type(data_type.clone())
        );
    };

    let results: Vec<O::Native> = values
        .values()
        .iter()
        .zip(nulls)
        .map(|(&value, valid)| next(valid.then_some(value)))
        .collect::<Result<_>>()?;
    let nulls = (!has_value).then(|| {
        let leading = nulls.valid_indices().next().unwrap_or(values.len());
        let mut valid = BooleanBufferBuilder::new(values.len());
        valid.append_n(leading, false);
        valid.append_n(values.len() - leading, true);
        NullBuffer::new(valid.finish())
    });
    Ok(PrimitiveArray::new(results.into(), nulls).with_data_type(data_type.clone()))
}
