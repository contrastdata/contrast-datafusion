// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::{
    array::{Array, ArrayRef, AsArray, BooleanArray, Int64Array, PrimitiveArray},
    buffer::{BooleanBuffer, NullBuffer},
    compute,
    datatypes::{
        DataType, Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type,
        Decimal256Type, Field, FieldRef, Float16Type, Float32Type, Float64Type,
        Int32Type, Int64Type, Time32MillisecondType, Time32SecondType,
        Time64MicrosecondType, Time64NanosecondType, TimeUnit, TimestampMicrosecondType,
        TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
        UInt32Type, UInt64Type,
    },
};
use datafusion_common::float_semantics::normalize_floats_for_equality;
use datafusion_common::hash_utils::RandomState;
use datafusion_common::utils::memory::estimate_peak_capacity;
use datafusion_common::utils::proxy::VecAllocExt;
use datafusion_common::{
    HashMap, Result, ScalarValue, downcast_value, exec_err, internal_err, not_impl_err,
    stats::Precision, utils::expr::COUNT_STAR_EXPANSION,
};
use datafusion_expr::{
    Accumulator, AggregateUDFImpl, Documentation, EmitTo, Expr, GroupSelection,
    GroupsAccumulator, ReversedUDAF, SetMonotonicity, Signature, StatisticsArgs,
    TypeSignature, Volatility, WindowFunctionDefinition,
    expr::WindowFunction,
    function::{AccumulatorArgs, StateFieldsArgs},
    utils::{AggregateOrderSensitivity, format_state_name},
};
use datafusion_functions_aggregate_common::aggregate::count_distinct::{
    distinct_count_groups_accumulator, distinct_count_groups_supported,
};
use datafusion_functions_aggregate_common::aggregate::{
    count_distinct::Bitmap65536DistinctCountAccumulator,
    count_distinct::Bitmap65536DistinctCountAccumulatorI16,
    count_distinct::BoolArray256DistinctCountAccumulator,
    count_distinct::BoolArray256DistinctCountAccumulatorI8,
    count_distinct::BytesDistinctCountAccumulator,
    count_distinct::BytesViewDistinctCountAccumulator,
    count_distinct::DictionaryCountAccumulator,
    count_distinct::FloatDistinctCountAccumulator,
    count_distinct::PrimitiveDistinctCountAccumulator,
    count_distinct::RowDistinctCountAccumulator,
    groups_accumulator::accumulate::accumulate_indices,
    groups_accumulator::lanes::{LANES, MAX_LANED_GROUPS, count_lanes, lanes_for},
};
use datafusion_functions_aggregate_common::running::runs;
use datafusion_functions_aggregate_common::sliding::slide;
use datafusion_macros::user_doc;
use datafusion_physical_expr::expressions;
use datafusion_physical_expr_common::binary_map::OutputType;
use std::{
    collections::HashSet,
    fmt::Debug,
    mem::{size_of, size_of_val},
    ops::{BitAnd, Range},
    sync::Arc,
};

make_udaf_expr_and_func!(
    Count,
    count,
    expr,
    "Count the number of non-null values in the column",
    count_udaf
);

pub fn count_distinct(expr: Expr) -> Expr {
    Expr::AggregateFunction(datafusion_expr::expr::AggregateFunction::new_udf(
        count_udaf(),
        vec![expr],
        true,
        None,
        vec![],
        None,
    ))
}

/// Creates aggregation to count all rows.
///
/// In SQL this is `SELECT COUNT(*) ... `
///
/// The expression is equivalent to `COUNT(*)`, `COUNT()`, `COUNT(1)`, and is
/// aliased to a column named `"count(*)"` for backward compatibility.
///
/// Example
/// ```
/// # use datafusion_functions_aggregate::count::count_all;
/// # use datafusion_expr::col;
/// // create `count(*)` expression
/// let expr = count_all();
/// assert_eq!(expr.schema_name().to_string(), "count(*)");
/// // if you need to refer to this column, use the `schema_name` function
/// let expr = col(expr.schema_name().to_string());
/// ```
pub fn count_all() -> Expr {
    count(Expr::Literal(COUNT_STAR_EXPANSION, None)).alias("count(*)")
}

/// Creates window aggregation to count all rows.
///
/// In SQL this is `SELECT COUNT(*) OVER (..) ... `
///
/// The expression is equivalent to `COUNT(*)`, `COUNT()`, `COUNT(1)`
///
/// Example
/// ```
/// # use datafusion_functions_aggregate::count::count_all_window;
/// # use datafusion_expr::col;
/// // create `count(*)` OVER ... window function expression
/// let expr = count_all_window();
/// assert_eq!(
///     expr.schema_name().to_string(),
///     "count(Int64(1)) ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING"
/// );
/// // if you need to refer to this column, use the `schema_name` function
/// let expr = col(expr.schema_name().to_string());
/// ```
pub fn count_all_window() -> Expr {
    Expr::from(WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(count_udaf()),
        vec![Expr::Literal(COUNT_STAR_EXPANSION, None)],
    ))
}

#[user_doc(
    doc_section(label = "General Functions"),
    description = "Returns the number of non-null values in the specified column. To include null values in the total count, use `count(*)`.",
    syntax_example = "count(expression)",
    sql_example = r#"```sql
> SELECT count(column_name) FROM table_name;
+-----------------------+
| count(column_name)    |
+-----------------------+
| 100                   |
+-----------------------+

> SELECT count(*) FROM table_name;
+------------------+
| count(*)         |
+------------------+
| 120              |
+------------------+
```"#,
    standard_argument(name = "expression",)
)]
#[derive(PartialEq, Eq, Hash, Debug)]
pub struct Count {
    signature: Signature,
}

impl Default for Count {
    fn default() -> Self {
        Self::new()
    }
}

impl Count {
    pub fn new() -> Self {
        Self {
            signature: Signature::one_of(
                vec![TypeSignature::VariadicAny, TypeSignature::Nullary],
                Volatility::Immutable,
            ),
        }
    }
}
fn get_count_accumulator(data_type: &DataType) -> Box<dyn Accumulator> {
    match data_type {
        // HashSet-based accumulator for larger integer types
        DataType::Int32 => Box::new(PrimitiveDistinctCountAccumulator::<Int32Type>::new(
            data_type,
        )),
        DataType::Int64 => Box::new(PrimitiveDistinctCountAccumulator::<Int64Type>::new(
            data_type,
        )),
        DataType::UInt32 => Box::new(
            PrimitiveDistinctCountAccumulator::<UInt32Type>::new(data_type),
        ),
        DataType::UInt64 => Box::new(
            PrimitiveDistinctCountAccumulator::<UInt64Type>::new(data_type),
        ),
        // Small int types - cold path
        DataType::UInt8 | DataType::Int8 | DataType::UInt16 | DataType::Int16 => {
            get_small_int_accumulator(data_type).unwrap()
        }

        DataType::Decimal32(_, _) => Box::new(PrimitiveDistinctCountAccumulator::<
            Decimal32Type,
        >::new(data_type)),
        DataType::Decimal64(_, _) => Box::new(PrimitiveDistinctCountAccumulator::<
            Decimal64Type,
        >::new(data_type)),
        DataType::Decimal128(_, _) => Box::new(PrimitiveDistinctCountAccumulator::<
            Decimal128Type,
        >::new(data_type)),
        DataType::Decimal256(_, _) => Box::new(PrimitiveDistinctCountAccumulator::<
            Decimal256Type,
        >::new(data_type)),

        DataType::Date32 => Box::new(
            PrimitiveDistinctCountAccumulator::<Date32Type>::new(data_type),
        ),
        DataType::Date64 => Box::new(
            PrimitiveDistinctCountAccumulator::<Date64Type>::new(data_type),
        ),
        DataType::Time32(TimeUnit::Millisecond) => Box::new(
            PrimitiveDistinctCountAccumulator::<Time32MillisecondType>::new(data_type),
        ),
        DataType::Time32(TimeUnit::Second) => Box::new(
            PrimitiveDistinctCountAccumulator::<Time32SecondType>::new(data_type),
        ),
        DataType::Time64(TimeUnit::Microsecond) => Box::new(
            PrimitiveDistinctCountAccumulator::<Time64MicrosecondType>::new(data_type),
        ),
        DataType::Time64(TimeUnit::Nanosecond) => Box::new(
            PrimitiveDistinctCountAccumulator::<Time64NanosecondType>::new(data_type),
        ),
        DataType::Timestamp(TimeUnit::Microsecond, _) => Box::new(
            PrimitiveDistinctCountAccumulator::<TimestampMicrosecondType>::new(data_type),
        ),
        DataType::Timestamp(TimeUnit::Millisecond, _) => Box::new(
            PrimitiveDistinctCountAccumulator::<TimestampMillisecondType>::new(data_type),
        ),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => Box::new(
            PrimitiveDistinctCountAccumulator::<TimestampNanosecondType>::new(data_type),
        ),
        DataType::Timestamp(TimeUnit::Second, _) => Box::new(
            PrimitiveDistinctCountAccumulator::<TimestampSecondType>::new(data_type),
        ),

        DataType::Float16 => {
            Box::new(FloatDistinctCountAccumulator::<Float16Type>::new())
        }
        DataType::Float32 => {
            Box::new(FloatDistinctCountAccumulator::<Float32Type>::new())
        }
        DataType::Float64 => {
            Box::new(FloatDistinctCountAccumulator::<Float64Type>::new())
        }

        DataType::Utf8 => {
            Box::new(BytesDistinctCountAccumulator::<i32>::new(OutputType::Utf8))
        }
        DataType::Utf8View => {
            Box::new(BytesViewDistinctCountAccumulator::new(OutputType::Utf8View))
        }
        DataType::LargeUtf8 => {
            Box::new(BytesDistinctCountAccumulator::<i64>::new(OutputType::Utf8))
        }
        DataType::Binary => Box::new(BytesDistinctCountAccumulator::<i32>::new(
            OutputType::Binary,
        )),
        DataType::BinaryView => Box::new(BytesViewDistinctCountAccumulator::new(
            OutputType::BinaryView,
        )),
        DataType::LargeBinary => Box::new(BytesDistinctCountAccumulator::<i64>::new(
            OutputType::Binary,
        )),

        _ => match data_type
            .is_nested()
            .then(|| RowDistinctCountAccumulator::try_new(data_type))
            .flatten()
        {
            // Nested values (structs, lists) are kept as rows of the row format
            Some(accumulator) => Box::new(accumulator),
            // Use the generic accumulator based on `ScalarValue` for all other types
            None => Box::new(DistinctCountAccumulator {
                values: HashSet::default(),
                state_data_type: data_type.clone(),
            }),
        },
    }
}

/// Uses optimized bitmap accumulators but separated to keep hot path small
#[cold]
fn get_small_int_accumulator(data_type: &DataType) -> Result<Box<dyn Accumulator>> {
    match data_type {
        DataType::UInt8 => Ok(Box::new(BoolArray256DistinctCountAccumulator::new())),
        DataType::Int8 => Ok(Box::new(BoolArray256DistinctCountAccumulatorI8::new())),
        DataType::UInt16 => Ok(Box::new(Bitmap65536DistinctCountAccumulator::new())),
        DataType::Int16 => Ok(Box::new(Bitmap65536DistinctCountAccumulatorI16::new())),
        _ => exec_err!("unsupported accumulator for datatype: {}", data_type),
    }
}

impl AggregateUDFImpl for Count {
    fn name(&self) -> &str {
        "count"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn follows_from_rows(&self) -> bool {
        // Distinct floats are told apart by their bits, whatever order they come in.
        true
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn return_field(&self, _arg_fields: &[FieldRef]) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), DataType::Int64, false)))
    }

    // Keep the deprecated method consistent with `return_field` until it is removed
    fn is_nullable(&self) -> bool {
        false
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        if args.is_distinct {
            let dtype: DataType = match &args.input_fields[0].data_type() {
                DataType::Dictionary(_, values_type) => (**values_type).clone(),
                &dtype => dtype.clone(),
            };

            Ok(vec![
                Field::new_list(
                    format_state_name(args.name, "count distinct"),
                    // See COMMENTS.md to understand why nullable is set to true
                    Field::new_list_field(dtype, true),
                    false,
                )
                .into(),
            ])
        } else {
            Ok(vec![
                Field::new(
                    format_state_name(args.name, "count"),
                    DataType::Int64,
                    false,
                )
                .into(),
            ])
        }
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if !acc_args.is_distinct {
            return Ok(Box::new(CountAccumulator::new()));
        }

        if acc_args.exprs.len() > 1 {
            return not_impl_err!("COUNT DISTINCT with multiple arguments");
        }

        let data_type = acc_args.expr_fields[0].data_type();

        Ok(match data_type {
            DataType::Dictionary(_, values_type) => {
                let inner = get_count_accumulator(values_type);
                Box::new(DictionaryCountAccumulator::new(inner))
            }
            _ => get_count_accumulator(data_type),
        })
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        // The answer depends on nothing but the argument types and `DISTINCT`,
        // so defer to the logical form and keep one list of supported types.
        let arg_types = args
            .expr_fields
            .iter()
            .map(|field| field.data_type().clone())
            .collect::<Vec<_>>();
        self.groups_accumulator_supported_for_types(&arg_types, args.is_distinct)
            .unwrap_or(false)
    }

    fn groups_accumulator_supported_for_types(
        &self,
        arg_types: &[DataType],
        is_distinct: bool,
    ) -> Option<bool> {
        if arg_types.len() != 1 {
            return Some(false);
        }
        if !is_distinct {
            return Some(true);
        }
        Some(distinct_count_groups_supported(&arg_types[0]))
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        if !args.is_distinct {
            return Ok(Box::new(CountGroupsAccumulator::new()));
        }
        create_distinct_count_groups_accumulator(&args)
    }

    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }

    fn default_value(&self, _data_type: &DataType) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(0)))
    }

    fn value_from_stats(&self, statistics_args: &StatisticsArgs) -> Option<ScalarValue> {
        let [expr] = statistics_args.exprs else {
            return None;
        };
        let col_stats = &statistics_args.statistics.column_statistics;

        if statistics_args.is_distinct {
            // Only column references can be resolved from statistics;
            // expressions like casts or literals are not supported.
            let col_expr = expr.downcast_ref::<expressions::Column>()?;
            if let Precision::Exact(dc) = col_stats[col_expr.index()].distinct_count {
                let dc = i64::try_from(dc).ok()?;
                return Some(ScalarValue::Int64(Some(dc)));
            }
            return None;
        }

        let Precision::Exact(num_rows) = statistics_args.statistics.num_rows else {
            return None;
        };

        // TODO optimize with exprs other than Column
        if let Some(col_expr) = expr.downcast_ref::<expressions::Column>() {
            if let Precision::Exact(val) = col_stats[col_expr.index()].null_count {
                let count = i64::try_from(num_rows - val).ok()?;
                return Some(ScalarValue::Int64(Some(count)));
            }
        } else if let Some(lit_expr) = expr.downcast_ref::<expressions::Literal>() {
            // A non-null literal is counted once per row (this covers the common
            // `count(*)` construct). A non-null literal is never counted.
            let count = if lit_expr.value().is_null() {
                0
            } else {
                i64::try_from(num_rows).ok()?
            };
            return Some(ScalarValue::Int64(Some(count)));
        }

        None
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn set_monotonicity(&self, _data_type: &DataType) -> SetMonotonicity {
        // `COUNT` is monotonically increasing as it always increases or stays
        // the same as new values are seen.
        SetMonotonicity::Increasing
    }

    fn create_sliding_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn Accumulator>> {
        if args.is_distinct {
            let acc =
                SlidingDistinctCountAccumulator::try_new(args.return_field.data_type())?;
            Ok(Box::new(acc))
        } else {
            let acc = CountAccumulator::new();
            Ok(Box::new(acc))
        }
    }
}

#[cold]
fn create_distinct_count_groups_accumulator(
    args: &AccumulatorArgs,
) -> Result<Box<dyn GroupsAccumulator>> {
    let data_type = args.expr_fields[0].data_type();
    match distinct_count_groups_accumulator(data_type) {
        Some(accumulator) => Ok(accumulator),
        None => not_impl_err!(
            "GroupsAccumulator not supported for COUNT(DISTINCT) with {}",
            data_type
        ),
    }
}

// DistinctCountAccumulator does not support retract_batch and sliding window
// this is a specialized accumulator for distinct count that supports retract_batch
// and sliding window.
#[derive(Debug)]
pub struct SlidingDistinctCountAccumulator {
    counts: HashMap<ScalarValue, usize, RandomState>,
    data_type: DataType,
}

impl SlidingDistinctCountAccumulator {
    pub fn try_new(data_type: &DataType) -> Result<Self> {
        Ok(Self {
            counts: HashMap::default(),
            data_type: data_type.clone(),
        })
    }
}

impl Accumulator for SlidingDistinctCountAccumulator {
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let keys = self.counts.keys().cloned().collect::<Vec<_>>();
        Ok(vec![ScalarValue::List(ScalarValue::new_list_nullable(
            keys.as_slice(),
            &self.data_type,
        ))])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let arr = &normalize_floats_for_equality(&values[0]);
        for i in 0..arr.len() {
            let v = ScalarValue::try_from_array(arr, i)?;
            if v.is_null() {
                continue;
            }
            match self.counts.get_mut(&v) {
                Some(cnt) => *cnt += 1,
                None => {
                    self.counts.insert(v.compacted(), 1);
                }
            }
        }
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let arr = &normalize_floats_for_equality(&values[0]);
        for i in 0..arr.len() {
            let v = ScalarValue::try_from_array(arr, i)?;
            if !v.is_null()
                && let Some(cnt) = self.counts.get_mut(&v)
            {
                *cnt -= 1;
                if *cnt == 0 {
                    self.counts.remove(&v);
                }
            }
        }
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let list_arr = states[0].as_list::<i32>();
        for inner in list_arr.iter().flatten() {
            let inner = normalize_floats_for_equality(&inner);
            for j in 0..inner.len() {
                let v = ScalarValue::try_from_array(&*inner, j)?;
                match self.counts.get_mut(&v) {
                    Some(cnt) => *cnt += 1,
                    None => {
                        self.counts.insert(v.compacted(), 1);
                    }
                }
            }
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.counts.len() as i64)))
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn size(&self) -> usize {
        // Mirrors `DistinctCountAccumulator::full_size`: self + HashMap
        // bucket array + per-key inner heap + DataType inner heap.
        size_of_val(self)
            + (size_of::<ScalarValue>() + size_of::<usize>()) * self.counts.capacity()
            + self
                .counts
                .keys()
                .map(|k| k.size() - size_of_val(k))
                .sum::<usize>()
            + self.data_type.size()
            - size_of_val(&self.data_type)
    }
}

#[derive(Debug)]
struct CountAccumulator {
    count: i64,
}

impl CountAccumulator {
    /// new count accumulator
    pub fn new() -> Self {
        Self { count: 0 }
    }
}

impl Accumulator for CountAccumulator {
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Int64(Some(self.count))])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let array = &values[0];
        self.count += (array.len() - null_count_for_multiple_cols(values)) as i64;
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let array = &values[0];
        self.count -= (array.len() - null_count_for_multiple_cols(values)) as i64;
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let counts = downcast_value!(states[0], Int64Array);
        let delta = &compute::sum(counts);
        if let Some(d) = delta {
            self.count += *d;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.count)))
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }

    fn supports_running_update(&self) -> bool {
        true
    }

    fn update_running(
        &mut self,
        values: &[ArrayRef],
        starts: &[usize],
    ) -> Result<ArrayRef> {
        let len = values[0].len();
        let nulls = any_null(values).filter(|nulls| nulls.null_count() > 0);
        let mut counts = Vec::with_capacity(len);
        for (anew, run) in runs(len, starts) {
            if anew {
                self.count = 0;
            }
            match &nulls {
                None => {
                    let before = self.count;
                    self.count += run.len() as i64;
                    counts.extend(before + 1..=self.count);
                }
                Some(nulls) => counts.extend(run.map(|row| {
                    self.count += i64::from(nulls.is_valid(row));
                    self.count
                })),
            }
        }
        Ok(Arc::new(Int64Array::from(counts)))
    }

    fn supports_sliding_update(&self) -> bool {
        true
    }

    fn update_sliding(
        &mut self,
        values: &[ArrayRef],
        held: &Range<usize>,
        frames: &[Range<usize>],
    ) -> Result<ArrayRef> {
        let counts = slide::<Int64Type, _>(
            any_null(values).as_ref(),
            held,
            frames,
            &mut self.count,
            |count| *count = 0,
            |count, _| *count += 1,
            |count, _| *count -= 1,
            |count, _| Ok(Some(*count)),
        )?;
        Ok(Arc::new(counts))
    }
}

/// The rows in which any of `values` is NULL, which `COUNT` leaves out.
fn any_null(values: &[ArrayRef]) -> Option<NullBuffer> {
    values.iter().fold(None, |nulls, value| {
        NullBuffer::union(nulls.as_ref(), value.logical_nulls().as_ref())
    })
}

/// An accumulator to compute the counts of [`PrimitiveArray<T>`].
/// Stores values as native types, and does overflow checking
///
/// Unlike most other accumulators, COUNT never produces NULLs. If no
/// non-null values are seen in any group the output is 0. Thus, this
/// accumulator has no additional null or seen filter tracking.
#[derive(Debug)]
struct CountGroupsAccumulator {
    /// Count per group.
    ///
    /// Note this is an i64 and not a u64 (or usize) because the
    /// output type of count is `DataType::Int64`. Thus by using `i64`
    /// for the counts, the output [`Int64Array`] can be created
    /// without copy.
    counts: Vec<i64>,
    /// Partial counts of a batch over few groups, [`LANES`] per group.
    lanes: Vec<i64>,
}

impl CountGroupsAccumulator {
    pub fn new() -> Self {
        Self {
            counts: vec![],
            lanes: vec![],
        }
    }

    /// Counts the rows of a batch over few groups in lanes, so that consecutive rows of
    /// one group do not wait on each other's increment.
    fn count_in_lanes(&mut self, group_indices: &[usize], total_num_groups: usize) {
        self.lanes.clear();
        self.lanes.resize(total_num_groups * LANES, 0);
        count_lanes(group_indices, &mut self.lanes);
        for (count, lanes) in self
            .counts
            .iter_mut()
            .zip(self.lanes.as_chunks::<LANES>().0)
        {
            *count += lanes.iter().sum::<i64>();
        }
    }

    /// Counts the rows of a batch over many groups a run of rows of one group at
    /// a time, so that the rows of a run, as sorted or clustered input has, add
    /// to a register rather than each to the count the one before stored.
    fn count_runs(&mut self, group_indices: &[usize]) {
        let Some((&first, rest)) = group_indices.split_first() else {
            return;
        };
        let (mut group, mut run) = (first, 1);
        for &next in rest {
            if next == group {
                run += 1;
            } else {
                self.counts[group] += run;
                (group, run) = (next, 1);
            }
        }
        self.counts[group] += run;
    }
}

impl GroupsAccumulator for CountGroupsAccumulator {
    fn supports_grouped_row_counts(&self) -> bool {
        true
    }

    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        assert_eq!(values.len(), 1, "single argument to update_batch");
        let values = &values[0];

        // Add one to each group's counter for each non null, non
        // filtered value
        self.counts.resize(total_num_groups, 0);
        // Lanes count every row, so only where no row is null, logically too.
        if opt_filter.is_none() && values.logical_null_count() == 0 {
            if total_num_groups <= MAX_LANED_GROUPS {
                self.count_in_lanes(group_indices, total_num_groups);
            } else {
                self.count_runs(group_indices);
            }
            return Ok(());
        }
        accumulate_indices(
            group_indices,
            values.logical_nulls().as_ref(),
            opt_filter,
            |group_index| {
                // SAFETY: group_index is guaranteed to be in bounds
                let count = unsafe { self.counts.get_unchecked_mut(group_index) };
                *count += 1;
            },
        );

        Ok(())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        assert_eq!(values.len(), 1, "one argument to merge_batch");
        // first batch is counts, second is partial sums
        let partial_counts = values[0].as_primitive::<Int64Type>();

        // intermediate counts are always created as non null
        assert_eq!(partial_counts.null_count(), 0);
        let partial_counts = partial_counts.values();

        // Adds the counts with the partial counts
        self.counts.resize(total_num_groups, 0);
        group_indices.iter().zip(partial_counts.iter()).for_each(
            |(&group_index, partial_count)| {
                self.counts[group_index] += partial_count;
            },
        );

        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let counts = emit_to.take_needed(&mut self.counts);

        // Count is always non null (null inputs just don't contribute to the overall values)
        let nulls = None;
        let array = PrimitiveArray::<Int64Type>::new(counts.into(), nulls);

        Ok(Arc::new(array))
    }

    fn evaluate_preserving(&mut self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        selection.validate_num_groups(self.counts.len())?;
        let counts = selection
            .iter()
            .map(|index| self.counts[index])
            .collect::<Vec<_>>();
        Ok(Arc::new(Int64Array::from(counts)))
    }

    fn supports_evaluate_preserving(&self) -> bool {
        true
    }

    // return arrays for counts
    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let counts = emit_to.take_needed(&mut self.counts);
        let counts: PrimitiveArray<Int64Type> = Int64Array::from(counts); // zero copy, no nulls
        Ok(vec![Arc::new(counts) as ArrayRef])
    }

    fn state_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        self.evaluate_preserving(selection).map(|array| vec![array])
    }

    fn supports_state_preserving(&self) -> bool {
        true
    }

    /// Converts an input batch directly to a state batch
    ///
    /// The state of `COUNT` is always a single Int64Array:
    /// * `1` (for non-null, non filtered values)
    /// * `0` (for null values)
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let values = &values[0];

        let state_array = match (values.logical_nulls(), opt_filter) {
            (None, None) => {
                // In case there is no nulls in input and no filter, returning array of 1
                Arc::new(Int64Array::from_value(1, values.len()))
            }
            (Some(nulls), None) => {
                // If there are any nulls in input values -- casting `nulls` (true for values, false for nulls)
                // of input array to Int64
                let nulls = BooleanArray::new(nulls.into_inner(), None);
                compute::cast(&nulls, &DataType::Int64)?
            }
            (None, Some(filter)) => {
                // If there is only filter
                // - applying filter null mask to filter values by bitand filter values and nulls buffers
                //   (using buffers guarantees absence of nulls in result)
                // - casting result of bitand to Int64 array
                let (filter_values, filter_nulls) = filter.clone().into_parts();

                let state_buf = match filter_nulls {
                    Some(filter_nulls) => &filter_values & filter_nulls.inner(),
                    None => filter_values,
                };

                let boolean_state = BooleanArray::new(state_buf, None);
                compute::cast(&boolean_state, &DataType::Int64)?
            }
            (Some(nulls), Some(filter)) => {
                // For both input nulls and filter
                // - applying filter null mask to filter values by bitand filter values and nulls buffers
                //   (using buffers guarantees absence of nulls in result)
                // - applying values null mask to filter buffer by another bitand on filter result and
                //   nulls from input values
                // - casting result to Int64 array
                let (filter_values, filter_nulls) = filter.clone().into_parts();

                let filter_buf = match filter_nulls {
                    Some(filter_nulls) => &filter_values & filter_nulls.inner(),
                    None => filter_values,
                };
                let state_buf = &filter_buf & nulls.inner();

                let boolean_state = BooleanArray::new(state_buf, None);
                compute::cast(&boolean_state, &DataType::Int64)?
            }
        };

        Ok(vec![state_array])
    }

    fn size(&self) -> usize {
        // Both buffers contain only i64s. Walking the elements on every
        // reservation can make building a high-cardinality table quadratic.
        self.counts.allocated_size() + self.lanes.allocated_size()
    }

    fn size_for_groups(&self, total_num_groups: usize) -> usize {
        let counts = estimate_peak_capacity(self.counts.capacity(), total_num_groups);
        let lanes =
            estimate_peak_capacity(self.lanes.capacity(), lanes_for(total_num_groups));
        (counts + lanes) * size_of::<i64>()
    }

    fn size_for_merge(&self, total_num_groups: usize) -> usize {
        (estimate_peak_capacity(self.counts.capacity(), total_num_groups)
            + self.lanes.capacity())
            * size_of::<i64>()
    }
}

/// count null values for multiple columns
/// for each row if one column value is null, then null_count + 1
fn null_count_for_multiple_cols(values: &[ArrayRef]) -> usize {
    if values.len() > 1 {
        let result_bool_buf: Option<BooleanBuffer> = values
            .iter()
            .map(|a| a.logical_nulls())
            .fold(None, |acc, b| match (acc, b) {
                (Some(acc), Some(b)) => Some(acc.bitand(b.inner())),
                (Some(acc), None) => Some(acc),
                (None, Some(b)) => Some(b.into_inner()),
                _ => None,
            });
        result_bool_buf.map_or(0, |b| values[0].len() - b.count_set_bits())
    } else {
        values[0]
            .logical_nulls()
            .map_or(0, |nulls| nulls.null_count())
    }
}

/// General purpose distinct accumulator that works for any DataType by using
/// [`ScalarValue`].
///
/// It stores intermediate results as a `ListArray`
///
/// Note that many types have specialized accumulators that are (much)
/// more efficient such as [`PrimitiveDistinctCountAccumulator`] and
/// [`BytesDistinctCountAccumulator`]
#[derive(Debug)]
struct DistinctCountAccumulator {
    values: HashSet<ScalarValue, RandomState>,
    state_data_type: DataType,
}

impl DistinctCountAccumulator {
    // calculating the size for fixed length values, taking first batch size *
    // number of batches This method is faster than .full_size(), however it is
    // not suitable for variable length values like strings or complex types
    fn fixed_size(&self) -> usize {
        size_of_val(self)
            + (size_of::<ScalarValue>() * self.values.capacity())
            + self
                .values
                .iter()
                .next()
                .map(|vals| ScalarValue::size(vals) - size_of_val(vals))
                .unwrap_or(0)
            + size_of::<DataType>()
    }

    // calculates the size as accurately as possible. Note that calling this
    // method is expensive
    fn full_size(&self) -> usize {
        size_of_val(self)
            + (size_of::<ScalarValue>() * self.values.capacity())
            + self
                .values
                .iter()
                .map(|vals| ScalarValue::size(vals) - size_of_val(vals))
                .sum::<usize>()
            + size_of::<DataType>()
    }
}

impl Accumulator for DistinctCountAccumulator {
    /// Returns the distinct values seen so far as (one element) ListArray.
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let scalars = self.values.iter().cloned().collect::<Vec<_>>();
        let arr =
            ScalarValue::new_list_nullable(scalars.as_slice(), &self.state_data_type);
        Ok(vec![ScalarValue::List(arr)])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }

        // Floats, also nested, are distinct under SQL equality, as grouping
        // compares them: -0.0 as +0.0 and every NaN as the canonical NaN.
        let arr = &normalize_floats_for_equality(&values[0]);
        if arr.data_type() == &DataType::Null {
            return Ok(());
        }

        (0..arr.len()).try_for_each(|index| {
            let scalar = ScalarValue::try_from_array(arr, index)?;
            if !scalar.is_null() && !self.values.contains(&scalar) {
                self.values.insert(scalar.compacted());
            }
            Ok(())
        })
    }

    /// Merges multiple sets of distinct values into the current set.
    ///
    /// The input to this function is a `ListArray` with **multiple** rows,
    /// where each row contains the values from a partial aggregate's phase (e.g.
    /// the result of calling `Self::state` on multiple accumulators).
    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        if states.is_empty() {
            return Ok(());
        }
        assert_eq!(states.len(), 1, "array_agg states must be singleton!");
        let array = &states[0];
        let list_array = array.as_list::<i32>();
        for inner_array in list_array.iter() {
            let Some(inner_array) = inner_array else {
                return internal_err!(
                    "Intermediate results of COUNT DISTINCT should always be non null"
                );
            };
            self.update_batch(&[inner_array])?;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.values.len() as i64)))
    }

    fn size(&self) -> usize {
        match &self.state_data_type {
            DataType::Boolean | DataType::Null => self.fixed_size(),
            d if d.is_primitive() => self.fixed_size(),
            _ => self.full_size(),
        }
    }
}

#[cfg(test)]
mod distinct_groups_tests;

#[cfg(test)]
mod tests {

    use super::*;
    use arrow::{
        array::{
            DictionaryArray, Int32Array, Int64Array, ListArray, NullArray, StringArray,
            StringViewArray, StructArray,
        },
        buffer::NullBuffer,
        datatypes::{DataType, Field, Fields, Int32Type, Schema},
    };
    use datafusion_expr::function::AccumulatorArgs;
    use datafusion_physical_expr::{PhysicalExpr, expressions::Column};
    use std::sync::Arc;

    /// The counts of `values` by `groups` from one batch, and from the same batch row by row.
    fn counts_in_one_batch_and_by_row(
        values: ArrayRef,
        groups: &[usize],
        total_num_groups: usize,
    ) -> (ArrayRef, ArrayRef) {
        let mut batch = CountGroupsAccumulator::new();
        batch
            .update_batch(&[Arc::clone(&values)], groups, None, total_num_groups)
            .unwrap();
        let mut by_row = CountGroupsAccumulator::new();
        for (row, &group) in groups.iter().enumerate() {
            by_row
                .update_batch(&[values.slice(row, 1)], &[group], None, total_num_groups)
                .unwrap();
        }
        (
            batch.evaluate(EmitTo::All).unwrap(),
            by_row.evaluate(EmitTo::All).unwrap(),
        )
    }

    #[test]
    fn counts_of_few_groups_in_lanes_equal_counts_by_row() {
        let groups: Vec<usize> = (0..1003).map(|row| (row * 7) % 19).collect();
        let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..1003));
        let (batch, by_row) = counts_in_one_batch_and_by_row(values, &groups, 19);
        assert_eq!(batch.to_data(), by_row.to_data());
        // Rows that are null, physically or only logically, are not counted.
        let nulls: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..1003).map(|row| (row % 3 != 0).then_some(row)),
        ));
        let (batch, by_row) = counts_in_one_batch_and_by_row(nulls, &groups, 19);
        assert_eq!(batch.to_data(), by_row.to_data());
        let all_null: ArrayRef = Arc::new(NullArray::new(1003));
        let (batch, _) = counts_in_one_batch_and_by_row(all_null, &groups, 19);
        assert_eq!(
            batch
                .as_primitive::<Int64Type>()
                .values()
                .iter()
                .sum::<i64>(),
            0
        );
        let dictionary: ArrayRef =
            Arc::new(create_dictionary_with_null_values().unwrap());
        let (batch, by_row) =
            counts_in_one_batch_and_by_row(dictionary, &[0, 1, 0, 1, 0], 2);
        assert_eq!(batch.to_data(), by_row.to_data());
        // Too many groups for lanes.
        let many: Vec<usize> = (0..1003).map(|row| row % 300).collect();
        let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..1003));
        let (batch, by_row) = counts_in_one_batch_and_by_row(values, &many, 300);
        assert_eq!(batch.to_data(), by_row.to_data());
        // Too many groups for lanes, in runs of rows of one group, as sorted
        // input has, a group recurring after other runs.
        let runs: Vec<usize> = (0..1003).map(|row| (row / 9) % 300 * 7 % 300).collect();
        let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..1003));
        let (batch, by_row) = counts_in_one_batch_and_by_row(values, &runs, 300);
        assert_eq!(batch.to_data(), by_row.to_data());
    }

    /// Helper function to create a dictionary array with non-null keys but some null values
    /// Returns a dictionary array where:
    /// - keys are [0, 1, 2, 0, 1] (all non-null)
    /// - values are `["a", null, "c"]`
    /// - so the keys reference: "a", null, "c", "a", null
    fn create_dictionary_with_null_values() -> Result<DictionaryArray<Int32Type>> {
        let values = StringArray::from(vec![Some("a"), None, Some("c")]);
        let keys = Int32Array::from(vec![0, 1, 2, 0, 1]); // references "a", null, "c", "a", null
        Ok(DictionaryArray::<Int32Type>::try_new(
            keys,
            Arc::new(values),
        )?)
    }

    #[test]
    fn count_groups_size_includes_vec_capacity() -> Result<()> {
        let mut acc = CountGroupsAccumulator::new();
        assert_eq!(acc.size(), 0);
        let values: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        acc.update_batch(&[values], &[0, 1, 2], None, 3)?;

        let lanes = acc.lanes.capacity() * size_of::<i64>();
        assert!(lanes > 0);
        assert_eq!(acc.size(), acc.counts.capacity() * size_of::<i64>() + lanes);

        // Growing past the lane threshold keeps the scratch allocation.
        let groups = MAX_LANED_GROUPS + 1;
        let partial: ArrayRef = Arc::new(Int64Array::from(vec![7]));
        acc.merge_batch(&[partial], &[groups - 1], groups)?;
        let grown = acc.counts.capacity() * size_of::<i64>() + lanes;
        assert_eq!(acc.size(), grown);

        // Emitting a small prefix keeps the capacity for reuse. Emitting
        // all remaining groups transfers only the counts to the output.
        acc.state(EmitTo::First(1))?;
        assert_eq!(acc.size(), grown);
        acc.evaluate(EmitTo::All)?;
        assert_eq!(acc.size(), lanes);

        Ok(())
    }

    #[test]
    fn count_accumulator_nulls() -> Result<()> {
        let mut accumulator = CountAccumulator::new();
        accumulator.update_batch(&[Arc::new(NullArray::new(10))])?;
        assert_eq!(accumulator.evaluate()?, ScalarValue::Int64(Some(0)));
        Ok(())
    }

    #[test]
    fn count_groups_preserving_reads() -> Result<()> {
        let mut accumulator = CountGroupsAccumulator::new();
        let values = Arc::new(Int32Array::from(vec![Some(1), None, Some(2), Some(3)]));
        accumulator.update_batch(&[values], &[0, 1, 0, 2], None, 4)?;

        let selection = GroupSelection::try_from_indices(&[2, 0, 3, 2], 4)?;
        let expected = Int64Array::from(vec![1, 2, 0, 1]);
        assert_eq!(
            accumulator
                .evaluate_preserving(selection)?
                .as_primitive::<Int64Type>(),
            &expected
        );
        assert_eq!(
            accumulator.state_preserving(selection)?[0].as_primitive::<Int64Type>(),
            &expected
        );

        let values = Arc::new(Int32Array::from(vec![4]));
        accumulator.update_batch(&[values], &[3], None, 4)?;
        let expected = Int64Array::from(vec![2, 0, 1, 1]);
        assert_eq!(
            accumulator
                .evaluate_preserving(
                    GroupSelection::try_from_indices(&[0, 1, 2, 3], 4,)?
                )?
                .as_primitive::<Int64Type>(),
            &expected
        );
        Ok(())
    }

    #[test]
    fn test_nested_dictionary() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "dict_col",
            DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Dictionary(
                    Box::new(DataType::Int32),
                    Box::new(DataType::Utf8),
                )),
            ),
            true,
        )]));

        // Using Count UDAF's accumulator
        let count = Count::new();
        let expr = Arc::new(Column::new("dict_col", 0));
        let expr_field = expr.return_field(&schema)?;
        let args = AccumulatorArgs {
            schema: &schema,
            expr_fields: &[expr_field],
            exprs: &[expr],
            is_distinct: true,
            name: "count",
            ignore_nulls: false,
            is_reversed: false,
            return_field: Arc::new(Field::new_list_field(DataType::Int64, true)),
            order_bys: &[],
        };

        let inner_dict =
            DictionaryArray::<Int32Type>::from_iter(["a", "b", "c", "d", "a", "b"]);

        let keys = Int32Array::from(vec![0, 1, 2, 0, 3, 1]);
        let dict_of_dict =
            DictionaryArray::<Int32Type>::try_new(keys, Arc::new(inner_dict))?;

        let mut acc = count.accumulator(args)?;
        acc.update_batch(&[Arc::new(dict_of_dict)])?;
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(4)));

        Ok(())
    }

    #[test]
    fn count_distinct_accumulator_dictionary_with_null_values() -> Result<()> {
        let dict_array = create_dictionary_with_null_values()?;

        // The expected behavior is that count_distinct should count only non-null values
        // which in this case are "a" and "c" (appearing as 0 and 2 in keys)
        let mut accumulator = DistinctCountAccumulator {
            values: HashSet::default(),
            state_data_type: dict_array.data_type().clone(),
        };

        accumulator.update_batch(&[Arc::new(dict_array)])?;

        // Should have 2 distinct non-null values ("a" and "c")
        assert_eq!(accumulator.evaluate()?, ScalarValue::Int64(Some(2)));
        Ok(())
    }

    #[test]
    fn count_accumulator_dictionary_with_null_values() -> Result<()> {
        let dict_array = create_dictionary_with_null_values()?;

        // The expected behavior is that count should only count non-null values
        let mut accumulator = CountAccumulator::new();

        accumulator.update_batch(&[Arc::new(dict_array)])?;

        // 5 elements in the array, of which 2 reference null values (the two 1s in the keys)
        // So we should count 3 non-null values
        assert_eq!(accumulator.evaluate()?, ScalarValue::Int64(Some(3)));
        Ok(())
    }

    #[test]
    fn count_distinct_accumulator_dictionary_all_null_values() -> Result<()> {
        // Create a dictionary array that only contains null values
        let dict_values = StringArray::from(vec![None, Some("abc")]);
        let dict_indices = Int32Array::from(vec![0; 5]);
        let dict_array =
            DictionaryArray::<Int32Type>::try_new(dict_indices, Arc::new(dict_values))?;

        let mut accumulator = DistinctCountAccumulator {
            values: HashSet::default(),
            state_data_type: dict_array.data_type().clone(),
        };

        accumulator.update_batch(&[Arc::new(dict_array)])?;

        // All referenced values are null so count(distinct) should be 0
        assert_eq!(accumulator.evaluate()?, ScalarValue::Int64(Some(0)));
        Ok(())
    }

    #[test]
    fn sliding_distinct_count_accumulator_basic() -> Result<()> {
        // Basic update_batch + evaluate functionality
        let mut acc = SlidingDistinctCountAccumulator::try_new(&DataType::Int32)?;
        // Create an Int32Array: [1, 2, 2, 3, null]
        let values: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(1),
            Some(2),
            Some(2),
            Some(3),
            None,
        ]));
        acc.update_batch(&[values])?;
        // Expect distinct values {1,2,3} → count = 3
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(3)));
        Ok(())
    }

    #[test]
    fn sliding_distinct_count_accumulator_retract() -> Result<()> {
        // Test that retract_batch properly decrements counts
        let mut acc = SlidingDistinctCountAccumulator::try_new(&DataType::Utf8)?;
        // Initial batch: ["a", "b", "a"]
        let arr1 = Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("a")]))
            as ArrayRef;
        acc.update_batch(&[arr1])?;
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(2))); // {"a","b"}

        // Retract batch: ["a", null, "b"]
        let arr2 =
            Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])) as ArrayRef;
        acc.retract_batch(&[arr2])?;
        // Before: a→2, b→1; after retract a→1, b→0 → b removed; remaining {"a"}
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(1)));
        Ok(())
    }

    #[test]
    fn sliding_distinct_count_accumulator_merge_states() -> Result<()> {
        // Test merging multiple accumulator states with merge_batch
        let mut acc1 = SlidingDistinctCountAccumulator::try_new(&DataType::Int32)?;
        let mut acc2 = SlidingDistinctCountAccumulator::try_new(&DataType::Int32)?;
        // acc1 sees [1, 2]
        acc1.update_batch(&[Arc::new(Int32Array::from(vec![Some(1), Some(2)]))])?;
        // acc2 sees [2, 3]
        acc2.update_batch(&[Arc::new(Int32Array::from(vec![Some(2), Some(3)]))])?;
        // Extract their states as Vec<ScalarValue>
        let state_sv1 = acc1.state()?;
        let state_sv2 = acc2.state()?;
        // Convert ScalarValue states into Vec<ArrayRef>, propagating errors
        // NOTE we pass `1` because each ScalarValue.to_array produces a 1‑row ListArray
        let state_arr1: Vec<ArrayRef> = state_sv1
            .into_iter()
            .map(|sv| sv.to_array())
            .collect::<Result<_>>()?;
        let state_arr2: Vec<ArrayRef> = state_sv2
            .into_iter()
            .map(|sv| sv.to_array())
            .collect::<Result<_>>()?;
        // Merge both states into a fresh accumulator
        let mut merged = SlidingDistinctCountAccumulator::try_new(&DataType::Int32)?;
        merged.merge_batch(&state_arr1)?;
        merged.merge_batch(&state_arr2)?;
        // Expect distinct {1,2,3} → count = 3
        assert_eq!(merged.evaluate()?, ScalarValue::Int64(Some(3)));
        Ok(())
    }

    /// A batch of 10,000 structs holding three distinct values.
    fn structs_with_three_distinct_values() -> ArrayRef {
        let ids: ArrayRef =
            Arc::new(Int32Array::from_iter_values((0..10_000).map(|i| i % 3)));
        let names: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..10_000).map(|i| format!("name-{}", i % 3)),
        ));
        Arc::new(StructArray::from(vec![
            (Arc::new(Field::new("id", DataType::Int32, false)), ids),
            (Arc::new(Field::new("name", DataType::Utf8, false)), names),
        ]))
    }

    #[test]
    fn distinct_count_of_structs_does_not_keep_the_batch() -> Result<()> {
        let batch = structs_with_three_distinct_values();
        let mut acc = DistinctCountAccumulator {
            values: HashSet::default(),
            state_data_type: batch.data_type().clone(),
        };
        acc.update_batch(&[Arc::clone(&batch)])?;
        acc.update_batch(&[Arc::clone(&batch)])?;
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(3)));
        assert!(acc.size() < batch.get_array_memory_size() / 10);

        let mut merged = DistinctCountAccumulator {
            values: HashSet::default(),
            state_data_type: batch.data_type().clone(),
        };
        let state = acc
            .state()?
            .into_iter()
            .map(|sv| sv.to_array())
            .collect::<Result<Vec<_>>>()?;
        merged.merge_batch(&state)?;
        assert_eq!(merged.evaluate()?, ScalarValue::Int64(Some(3)));
        assert!(merged.size() < batch.get_array_memory_size() / 10);
        Ok(())
    }

    #[test]
    fn sliding_distinct_count_of_structs_does_not_keep_the_batch() -> Result<()> {
        let batch = structs_with_three_distinct_values();
        let mut acc = SlidingDistinctCountAccumulator::try_new(batch.data_type())?;
        acc.update_batch(&[Arc::clone(&batch)])?;
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(3)));
        assert!(acc.size() < batch.get_array_memory_size() / 10);
        acc.retract_batch(&[Arc::clone(&batch)])?;
        assert_eq!(acc.evaluate()?, ScalarValue::Int64(Some(0)));
        Ok(())
    }

    /// 4,000 structs of a string view and a list, each value twice, with nulls
    /// in the struct, in its fields and in the list.
    fn nested_values() -> ArrayRef {
        let keys = (0..4_000).map(|i| i % 2_000);
        let names: ArrayRef =
            Arc::new(StringViewArray::from_iter(keys.clone().map(|k| {
                (k % 7 != 0)
                    .then(|| format!("a name longer than a view's prefix {}", k % 300))
            })));
        let tags: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
            keys.clone().map(|k| {
                (k % 11 != 0).then(|| vec![Some(k % 5), (k % 3 != 0).then_some(k)])
            }),
        ));
        let fields = Fields::from(vec![
            Field::new("name", names.data_type().clone(), true),
            Field::new("tags", tags.data_type().clone(), true),
        ]);
        let nulls = NullBuffer::from_iter(keys.map(|k| k % 13 != 0));
        Arc::new(StructArray::new(fields, vec![names, tags], Some(nulls)))
    }

    #[test]
    fn distinct_count_of_nested_values_counts_rows() -> Result<()> {
        let values = nested_values();
        let mut expected = DistinctCountAccumulator {
            values: HashSet::default(),
            state_data_type: values.data_type().clone(),
        };
        expected.update_batch(&[Arc::clone(&values)])?;
        let expected = expected.evaluate()?;

        let mut acc = get_count_accumulator(values.data_type());
        assert!(format!("{acc:?}").starts_with("RowDistinctCountAccumulator"));
        acc.update_batch(&[Arc::clone(&values)])?;
        assert_eq!(acc.evaluate()?, expected);

        // Two partial aggregates of a half each, merged
        let mut merged = get_count_accumulator(values.data_type());
        for half in [values.slice(0, 2_500), values.slice(2_500, 1_500)] {
            let mut partial = get_count_accumulator(values.data_type());
            for start in (0..half.len()).step_by(512) {
                partial
                    .update_batch(&[half.slice(start, 512.min(half.len() - start))])?;
            }
            let state = partial
                .state()?
                .into_iter()
                .map(|sv| sv.to_array())
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(
                state[0].data_type(),
                &DataType::new_list(values.data_type().clone(), true)
            );
            merged.merge_batch(&state)?;
        }
        assert_eq!(merged.evaluate()?, expected);
        Ok(())
    }
}
