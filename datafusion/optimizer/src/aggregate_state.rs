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

//! [`AggregateState`] and [`AggregateMerge`]: an aggregate function in two
//! aggregates of a logical plan.
//!
//! `state(f)(x)` is the intermediate state of `f(x)` over its rows, as a
//! struct of the state fields of `f`. `merge(f)(s)` is the value of `f` over
//! all the rows whose states `s` holds. So
//!
//! ```text
//! SELECT a, merge(f)(s) FROM (SELECT a, b, state(f)(x) AS s FROM t GROUP BY a, b) GROUP BY a
//! ```
//!
//! is `SELECT a, f(x) FROM t GROUP BY a` for any `f` that does not depend on
//! the order of its rows: the states are made, merged and evaluated by the
//! accumulators of `f` itself, as between the partial and final stages of
//! one aggregate, so the value, its type and its nullability are those of
//! `f`. [`SingleDistinctToGroupBy`] plans the aggregates beside a distinct
//! aggregate so.
//!
//! [`SingleDistinctToGroupBy`]: crate::single_distinct_to_groupby::SingleDistinctToGroupBy

use std::fmt::Debug;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, StructArray};
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema};
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, GroupsAccumulator, Signature,
    Volatility,
};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::Column;

/// The return field of `function` over arguments of `arg_fields`.
fn value_field(function: &AggregateUDF, arg_fields: &[FieldRef]) -> Result<FieldRef> {
    function.return_field(arg_fields)
}

/// The fields of the state of `function` over arguments of `arg_fields`.
fn state_fields(
    function: &AggregateUDF,
    name: &str,
    arg_fields: &[FieldRef],
) -> Result<Fields> {
    let fields = function.state_fields(StateFieldsArgs {
        name,
        input_fields: arg_fields,
        return_field: value_field(function, arg_fields)?,
        ordering_fields: &[],
        is_distinct: false,
    })?;
    Ok(Fields::from(fields))
}

/// The state arrays of some groups as one array of structs.
fn state_struct(fields: &Fields, state: Vec<ArrayRef>) -> Result<ArrayRef> {
    Ok(Arc::new(StructArray::try_new(fields.clone(), state, None)?))
}

/// The state arrays of an array of structs of states.
fn struct_state(values: &[ArrayRef]) -> Result<&[ArrayRef]> {
    match values {
        [states] => match states.as_struct_opt() {
            Some(states) if states.null_count() == 0 => Ok(states.columns()),
            _ => {
                internal_err!("merge takes structs of states, not {}", states.data_type())
            }
        },
        _ => internal_err!("merge takes one argument"),
    }
}

/// `state(f)`: the intermediate state of the aggregate function `f`, as a
/// struct. See the [module](self).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct AggregateState {
    function: Arc<AggregateUDF>,
    name: String,
    signature: Signature,
}

impl AggregateState {
    pub fn new(function: Arc<AggregateUDF>) -> Self {
        Self {
            name: format!("state({})", function.name()),
            signature: function.signature().clone(),
            function,
        }
    }

    /// The function whose state this is.
    pub fn function(&self) -> &Arc<AggregateUDF> {
        &self.function
    }

    fn return_struct(&self, arg_fields: &[FieldRef]) -> Result<DataType> {
        let fields = state_fields(&self.function, &self.name, arg_fields)?;
        Ok(DataType::Struct(fields))
    }
}

impl AggregateUDFImpl for AggregateState {
    fn name(&self) -> &str {
        &self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.function.coerce_types(arg_types)
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        let arg_fields: Vec<FieldRef> = arg_types
            .iter()
            .map(|data_type| Arc::new(Field::new("argument", data_type.clone(), true)))
            .collect();
        self.return_struct(&arg_fields)
    }

    fn return_field(&self, arg_fields: &[FieldRef]) -> Result<FieldRef> {
        let data_type = self.return_struct(arg_fields)?;
        Ok(Arc::new(Field::new(&self.name, data_type, false)))
    }

    fn is_nullable(&self) -> bool {
        false
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.function.state_fields(StateFieldsArgs {
            return_field: value_field(&self.function, args.input_fields)?,
            ..args
        })
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let fields = state_fields(&self.function, &self.name, args.expr_fields)?;
        let return_field = value_field(&self.function, args.expr_fields)?;
        let inner = self.function.accumulator(AccumulatorArgs {
            return_field,
            ..args
        })?;
        Ok(Box::new(StateAccumulator { inner, fields }))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        match value_field(&self.function, args.expr_fields) {
            Ok(return_field) => {
                self.function.groups_accumulator_supported(AccumulatorArgs {
                    return_field,
                    ..args
                })
            }
            Err(_) => false,
        }
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let fields = state_fields(&self.function, &self.name, args.expr_fields)?;
        let return_field = value_field(&self.function, args.expr_fields)?;
        let inner = self.function.create_groups_accumulator(AccumulatorArgs {
            return_field,
            ..args
        })?;
        Ok(Box::new(StateGroupsAccumulator { inner, fields }))
    }
}

#[derive(Debug)]
struct StateAccumulator {
    inner: Box<dyn Accumulator>,
    fields: Fields,
}

impl Accumulator for StateAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.inner.update_batch(values)
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.inner.merge_batch(states)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.inner.state()
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let state = self
            .inner
            .state()?
            .iter()
            .map(|value| value.to_array())
            .collect::<Result<Vec<_>>>()?;
        ScalarValue::try_from_array(&state_struct(&self.fields, state)?, 0)
    }

    fn size(&self) -> usize {
        self.inner.size()
    }
}

struct StateGroupsAccumulator {
    inner: Box<dyn GroupsAccumulator>,
    fields: Fields,
}

impl GroupsAccumulator for StateGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        self.inner
            .update_batch(values, group_indices, opt_filter, total_num_groups)
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        state_struct(&self.fields, self.inner.state(emit_to)?)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.inner.state(emit_to)
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.inner
            .merge_batch(values, group_indices, total_num_groups)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        self.inner.convert_to_state(values, opt_filter)
    }

    fn size(&self) -> usize {
        self.inner.size()
    }
}

/// `merge(f)`: the value of the aggregate function `f` from structs of its
/// states. See the [module](self).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct AggregateMerge {
    function: Arc<AggregateUDF>,
    /// The fields of the arguments of the function whose states are merged.
    arg_fields: Vec<FieldRef>,
    name: String,
    signature: Signature,
}

impl AggregateMerge {
    /// `merge(function)` for states of `function` over arguments of
    /// `arg_fields`.
    pub fn new(function: Arc<AggregateUDF>, arg_fields: Vec<FieldRef>) -> Self {
        Self {
            name: format!("merge({})", function.name()),
            signature: Signature::any(1, Volatility::Immutable),
            function,
            arg_fields,
        }
    }

    /// The function whose states are merged.
    pub fn function(&self) -> &Arc<AggregateUDF> {
        &self.function
    }

    /// The fields of the arguments of that function.
    pub fn arg_fields(&self) -> &[FieldRef] {
        &self.arg_fields
    }

    /// Calls `call` with the arguments an accumulator of the function is
    /// made from: columns of its argument fields.
    fn with_function_args<R>(
        &self,
        name: &str,
        call: impl FnOnce(AccumulatorArgs) -> R,
    ) -> Result<R> {
        let schema = Schema::new(self.arg_fields.clone());
        let exprs: Vec<Arc<dyn PhysicalExpr>> = self
            .arg_fields
            .iter()
            .enumerate()
            .map(|(index, field)| {
                Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>
            })
            .collect();
        Ok(call(AccumulatorArgs {
            return_field: value_field(&self.function, &self.arg_fields)?,
            schema: &schema,
            ignore_nulls: false,
            order_bys: &[],
            is_reversed: false,
            name,
            is_distinct: false,
            exprs: &exprs,
            expr_fields: &self.arg_fields,
        }))
    }
}

impl AggregateUDFImpl for AggregateMerge {
    fn name(&self) -> &str {
        &self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(value_field(&self.function, &self.arg_fields)?
            .data_type()
            .clone())
    }

    fn return_field(&self, _arg_fields: &[FieldRef]) -> Result<FieldRef> {
        value_field(&self.function, &self.arg_fields)
    }

    fn is_nullable(&self) -> bool {
        self.function.is_nullable()
    }

    fn default_value(&self, data_type: &DataType) -> Result<ScalarValue> {
        self.function.default_value(data_type)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(state_fields(&self.function, args.name, &self.arg_fields)?.to_vec())
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let inner =
            self.with_function_args(args.name, |args| self.function.accumulator(args))??;
        Ok(Box::new(MergeAccumulator { inner }))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        self.with_function_args(args.name, |args| {
            self.function.groups_accumulator_supported(args)
        })
        .unwrap_or(false)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let inner = self.with_function_args(args.name, |args| {
            self.function.create_groups_accumulator(args)
        })??;
        Ok(Box::new(MergeGroupsAccumulator { inner }))
    }
}

#[derive(Debug)]
struct MergeAccumulator {
    inner: Box<dyn Accumulator>,
}

impl Accumulator for MergeAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.inner.merge_batch(struct_state(values)?)
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.inner.merge_batch(states)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.inner.state()
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        self.inner.evaluate()
    }

    fn size(&self) -> usize {
        self.inner.size()
    }
}

struct MergeGroupsAccumulator {
    inner: Box<dyn GroupsAccumulator>,
}

impl GroupsAccumulator for MergeGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        if opt_filter.is_some() {
            return internal_err!("merge takes no filter");
        }
        self.inner
            .merge_batch(struct_state(values)?, group_indices, total_num_groups)
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        self.inner.evaluate(emit_to)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.inner.state(emit_to)
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.inner
            .merge_batch(values, group_indices, total_num_groups)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        if opt_filter.is_some() {
            return internal_err!("merge takes no filter");
        }
        // The state of a row is the state it holds.
        Ok(struct_state(values)?.to_vec())
    }

    fn size(&self) -> usize {
        self.inner.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Decimal128Array, Float64Array, Int64Array};
    use datafusion_functions_aggregate::average::avg_udaf;
    use datafusion_functions_aggregate::stddev::stddev_udaf;

    /// Calls `call` with the arguments of an aggregate over one column of
    /// `field`.
    fn with_args<R>(
        field: &FieldRef,
        return_field: FieldRef,
        call: impl FnOnce(AccumulatorArgs) -> R,
    ) -> R {
        let schema = Schema::new(vec![Arc::clone(field)]);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), 0));
        call(AccumulatorArgs {
            return_field,
            schema: &schema,
            ignore_nulls: false,
            order_bys: &[],
            is_reversed: false,
            name: "aggregate",
            is_distinct: false,
            exprs: &[expr],
            expr_fields: std::slice::from_ref(field),
        })
    }

    /// The values of `function` by group, from the function itself and from
    /// its states by `(group, part)` merged by group; with accumulators for
    /// all groups or for each.
    fn direct_and_merged(
        function: &Arc<AggregateUDF>,
        values: &ArrayRef,
        groups: &[usize],
        num_groups: usize,
        grouped: bool,
    ) -> Result<(ArrayRef, ArrayRef)> {
        let field: FieldRef =
            Arc::new(Field::new("value", values.data_type().clone(), true));
        let fields = std::slice::from_ref(&field);
        let state =
            AggregateUDF::new_from_impl(AggregateState::new(Arc::clone(function)));
        let merge = AggregateUDF::new_from_impl(AggregateMerge::new(
            Arc::clone(function),
            fields.to_vec(),
        ));
        let state_field = state.return_field(fields)?;
        // The merge has the type and nullability of the function.
        assert_eq!(merge.return_field(fields)?, function.return_field(fields)?);
        assert_eq!(merge.is_nullable(), function.is_nullable());
        // The inner groups: each group in three parts, and a part without rows.
        let parts: Vec<usize> = groups
            .iter()
            .enumerate()
            .map(|(row, group)| group * 4 + row % 3)
            .collect();
        let part_groups: Vec<usize> = (0..num_groups * 4).map(|part| part / 4).collect();
        if grouped {
            let args = |field: FieldRef| {
                move |call: &dyn Fn(
                    AccumulatorArgs,
                )
                    -> Result<Box<dyn GroupsAccumulator>>| {
                    with_args(fields.first().unwrap(), field, call)
                }
            };
            let mut direct = args(function.return_field(fields)?)(&|args| {
                function.create_groups_accumulator(args)
            })?;
            direct.update_batch(
                std::slice::from_ref(values),
                groups,
                None,
                num_groups,
            )?;
            let mut states = args(Arc::clone(&state_field))(&|args| {
                assert!(state.groups_accumulator_supported(args.clone()));
                state.create_groups_accumulator(args)
            })?;
            states.update_batch(
                std::slice::from_ref(values),
                &parts,
                None,
                num_groups * 4,
            )?;
            let states = states.evaluate(EmitTo::All)?;
            assert_eq!(states.data_type(), state_field.data_type());
            let mut merged =
                with_args(&state_field, merge.return_field(fields)?, |args| {
                    merge.create_groups_accumulator(args)
                })?;
            merged.update_batch(&[states], &part_groups, None, num_groups)?;
            Ok((direct.evaluate(EmitTo::All)?, merged.evaluate(EmitTo::All)?))
        } else {
            let mut direct = vec![];
            let mut merged = vec![];
            for group in 0..num_groups {
                let rows = |part: Option<usize>| {
                    let keep = BooleanArray::from_iter(groups.iter().enumerate().map(
                        |(row, &row_group)| {
                            Some(
                                row_group == group
                                    && part.is_none_or(|part| row % 3 == part),
                            )
                        },
                    ));
                    arrow::compute::filter(values, &keep)
                };
                let mut accumulator =
                    with_args(&field, function.return_field(fields)?, |args| {
                        function.accumulator(args)
                    })?;
                accumulator.update_batch(&[rows(None)?])?;
                direct.push(accumulator.evaluate()?);
                let mut merging =
                    with_args(&state_field, merge.return_field(fields)?, |args| {
                        merge.accumulator(args)
                    })?;
                for part in 0..4 {
                    let mut states =
                        with_args(&field, Arc::clone(&state_field), |args| {
                            state.accumulator(args)
                        })?;
                    states.update_batch(&[rows(Some(part))?])?;
                    merging.update_batch(&[states.evaluate()?.to_array()?])?;
                }
                merged.push(merging.evaluate()?);
            }
            Ok((
                ScalarValue::iter_to_array(direct)?,
                ScalarValue::iter_to_array(merged)?,
            ))
        }
    }

    #[test]
    fn merged_states_are_the_value_of_the_function() -> Result<()> {
        let groups: Vec<usize> = (0..600).map(|row| (row * 7) % 5).collect();
        // Group 4 has no rows that are not null.
        let null_at = |row: usize| row.is_multiple_of(11) || (row * 7) % 5 == 4;
        // The average of integers is of the doubles they are coerced to.
        let integers: ArrayRef = Arc::new(Int64Array::from_iter(
            (0..600).map(|row| (!null_at(row)).then_some(row as i64 * 37 - 9000)),
        ));
        let integers = arrow::compute::cast(&integers, &DataType::Float64)?;
        let floats: ArrayRef = Arc::new(Float64Array::from_iter(
            (0..600).map(|row| (!null_at(row)).then_some(row as f64 * 0.37 - 90.0)),
        ));
        // Averages that end in a half at the output scale, of both signs.
        let decimals: ArrayRef = Arc::new(
            Decimal128Array::from_iter((0..600).map(|row| {
                (!null_at(row)).then_some((row as i128 % 2) * 2 - 1 + row as i128 * 3)
            }))
            .with_precision_and_scale(20, 2)?,
        );
        for (function, values) in [
            (avg_udaf(), &integers),
            (avg_udaf(), &floats),
            (avg_udaf(), &decimals),
            (stddev_udaf(), &floats),
        ] {
            for grouped in [true, false] {
                let (direct, merged) =
                    direct_and_merged(&function, values, &groups, 6, grouped)?;
                assert_eq!(direct.data_type(), merged.data_type());
                assert_eq!(direct.len(), 6);
                // Groups 4 and 5 have no values: NULL from both.
                assert!(direct.is_null(4) && direct.is_null(5));
                match direct.data_type() {
                    // Sums of floats depend on the order they are added in.
                    DataType::Float64 => {
                        let direct =
                            direct.as_primitive::<arrow::datatypes::Float64Type>();
                        let merged =
                            merged.as_primitive::<arrow::datatypes::Float64Type>();
                        assert_eq!(direct.nulls(), merged.nulls());
                        for (direct, merged) in direct.iter().zip(merged.iter()) {
                            if let (Some(direct), Some(merged)) = (direct, merged) {
                                assert!(
                                    (direct - merged).abs() <= direct.abs() * 1e-12,
                                    "{direct} {merged}"
                                );
                            }
                        }
                    }
                    _ => assert_eq!(&direct, &merged),
                }
            }
        }
        Ok(())
    }
}
