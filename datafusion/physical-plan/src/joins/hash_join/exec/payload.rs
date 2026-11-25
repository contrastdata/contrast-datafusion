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

//! Lossless narrowing of null-free signed columns in retained builds.
use super::*;
use arrow::array::{Decimal128Array, Int8Array, Int16Array, Int32Array};
use arrow::datatypes::{Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type};

fn narrow<T: Into<i128> + Copy + Ord>(values: &[T]) -> Option<ArrayRef> {
    let min = (*values.iter().min()?).into();
    let max = (*values.iter().max()?).into();
    // The two exact bounds prove every conversion lossless, even if the
    // sample used for selecting the layout missed an outlier.
    if i8::try_from(min).is_ok() && i8::try_from(max).is_ok() {
        Some(Arc::new(Int8Array::from_iter_values(
            values.iter().map(|v| (*v).into() as i8),
        )))
    } else if i16::try_from(min).is_ok() && i16::try_from(max).is_ok() {
        Some(Arc::new(Int16Array::from_iter_values(
            values.iter().map(|v| (*v).into() as i16),
        )))
    } else if size_of::<T>() > 4
        && i32::try_from(min).is_ok()
        && i32::try_from(max).is_ok()
    {
        Some(Arc::new(Int32Array::from_iter_values(
            values.iter().map(|v| (*v).into() as i32),
        )))
    } else {
        None
    }
}

fn encoded(col: &ArrayRef) -> Option<ArrayRef> {
    if col.null_count() != 0 {
        return None;
    }
    match col.data_type() {
        DataType::Int32 => narrow(col.as_primitive::<Int32Type>().values()),
        DataType::Int64 => narrow(col.as_primitive::<Int64Type>().values()),
        DataType::Decimal128(..) => narrow(col.as_primitive::<Decimal128Type>().values()),
        _ => None,
    }
}

fn decimal<T: Into<i128> + Copy>(values: &[T]) -> Decimal128Array {
    Decimal128Array::from_iter_values(values.iter().copied().map(Into::into))
}

fn decoded(col: &ArrayRef, target: &DataType) -> Result<ArrayRef> {
    if col.data_type() == target {
        return Ok(Arc::clone(col));
    }
    if let DataType::Decimal128(precision, scale) = target {
        // Preserve unscaled integers directly; a numeric decimal cast would rescale them.
        let raw = match col.data_type() {
            DataType::Int8 => decimal(col.as_primitive::<Int8Type>().values()),
            DataType::Int16 => decimal(col.as_primitive::<Int16Type>().values()),
            DataType::Int32 => decimal(col.as_primitive::<Int32Type>().values()),
            ty => {
                return datafusion_common::internal_err!(
                    "unexpected packed decimal type {ty}"
                );
            }
        };
        return Ok(Arc::new(raw.with_precision_and_scale(*precision, *scale)?));
    }
    Ok(arrow::compute::cast(col, target)?)
}

// Arrow rounds primitive allocations to an alignment boundary.
fn buffer_bytes(rows: usize, width: usize) -> usize {
    rows.saturating_mul(width).saturating_add(63) & !63
}

impl JoinBuild {
    /// Keep direct join-key references pointing at the replacement column.
    fn with_columns(&self, batch: RecordBatch) -> Self {
        let values = self
            .values
            .iter()
            .map(|key| {
                self.batch
                    .columns()
                    .iter()
                    .position(|c| Arc::ptr_eq(c, key))
                    .map_or_else(|| Arc::clone(key), |i| Arc::clone(batch.column(i)))
            })
            .collect();
        Self {
            batch,
            values,
            ..self.clone()
        }
    }

    pub(super) fn packing_bytes(&self) -> usize {
        self.batch
            .columns()
            .iter()
            .filter(|c| {
                c.null_count() == 0
                    && matches!(
                        c.data_type(),
                        DataType::Int32 | DataType::Int64 | DataType::Decimal128(..)
                    )
            })
            .fold(0usize, |sum, c| {
                sum.saturating_add(buffer_bytes(c.len(), 4))
            })
    }

    pub(super) fn pack_payload(&self) -> Result<Option<(Self, usize)>> {
        let schema = self.batch.schema();
        let mut allocated = 0usize;
        let mut fields = Vec::with_capacity(schema.fields().len());
        let mut columns = Vec::with_capacity(schema.fields().len());
        for (field, col) in schema.fields().iter().zip(self.batch.columns()) {
            if let Some(packed) = encoded(col) {
                allocated = allocated.saturating_add(packed.get_buffer_memory_size());
                fields.push(Arc::new(
                    field
                        .as_ref()
                        .clone()
                        .with_data_type(packed.data_type().clone()),
                ));
                columns.push(packed);
            } else {
                fields.push(Arc::clone(field));
                columns.push(Arc::clone(col));
            }
        }
        if allocated == 0 {
            return Ok(None);
        }
        let physical = Schema::new_with_metadata(fields, schema.metadata().clone());
        let mut packed =
            self.with_columns(RecordBatch::try_new(Arc::new(physical), columns)?);
        packed.payload_schema = Some(schema);
        Ok(Some((packed, allocated)))
    }

    pub(super) fn try_restore(
        self: &Arc<Self>,
        reservation: &MemoryReservation,
    ) -> Result<Option<Arc<Self>>> {
        let Some(schema) = &self.payload_schema else {
            return Ok(Some(Arc::clone(self)));
        };
        let bytes = schema
            .fields()
            .iter()
            .zip(self.batch.columns())
            .filter(|(field, col)| field.data_type() != col.data_type())
            .fold(0usize, |sum, (field, col)| {
                sum.saturating_add(buffer_bytes(
                    col.len(),
                    field.data_type().primitive_width().unwrap_or(16),
                ))
            });
        let charge = reservation.new_empty();
        if charge.try_grow_optional(bytes).is_err() {
            return Ok(None);
        }
        let columns = schema
            .fields()
            .iter()
            .zip(self.batch.columns())
            .map(|(field, col)| decoded(col, field.data_type()))
            .collect::<Result<Vec<_>>>()?;
        let mut build =
            self.with_columns(RecordBatch::try_new(Arc::clone(schema), columns)?);
        build.cache_parent = Some(Arc::clone(self));
        build.decode_memory = Some(Arc::new(charge));
        build.payload_schema = None;
        Ok(Some(Arc::new(build)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;

    #[test]
    fn exact_signed_bounds_and_decimal_scales() -> Result<()> {
        for (min, max, ty) in [
            (-128, 127, DataType::Int8),
            (-129, 128, DataType::Int16),
            (-32768, 32767, DataType::Int16),
            (-32769, 32768, DataType::Int32),
            (i64::from(i32::MIN), i64::from(i32::MAX), DataType::Int32),
        ] {
            let vals = [min, 0, max];
            for scale in [-2, 0, 4] {
                let array: ArrayRef = Arc::new(
                    Decimal128Array::from_iter_values(vals.map(i128::from))
                        .with_precision_and_scale(18, scale)?,
                );
                let small = encoded(&array).unwrap();
                assert_eq!(small.data_type(), &ty);
                assert_eq!(decoded(&small, array.data_type())?.as_ref(), array.as_ref());
            }
            let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(vals));
            let small = encoded(&ints).unwrap();
            assert_eq!(decoded(&small, ints.data_type())?.as_ref(), ints.as_ref());
        }
        for col in [
            Int64Array::from(vec![None, Some(1)]),
            Int64Array::from(Vec::<i64>::new()),
            Int64Array::from(vec![i64::MAX, 0, i64::MIN]),
        ] {
            assert!(encoded(&(Arc::new(col) as ArrayRef)).is_none());
        }
        Ok(())
    }
}
