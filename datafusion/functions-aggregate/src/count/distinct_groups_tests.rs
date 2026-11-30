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

//! Grouped `COUNT(DISTINCT)` on random batches of every type, against sets
//! of [`ScalarValue`]s and against the accumulators without groups.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BinaryViewArray, BooleanArray,
    FixedSizeBinaryArray, Float16Array, Float32Array, Float64Array, Int32Array,
    Int64Array, IntervalDayTimeArray, IntervalMonthDayNanoArray, LargeBinaryArray,
    LargeStringArray, ListArray, StringArray, StringViewArray, StructArray, UInt32Array,
};
use arrow::compute::{cast, concat, filter, take};
use arrow::datatypes::{
    DataType, Field, Fields, Int32Type, Int64Type, IntervalDayTime, IntervalMonthDayNano,
    IntervalUnit, Schema, TimeUnit,
};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::{Accumulator, AggregateUDFImpl, EmitTo, GroupsAccumulator};
use datafusion_physical_expr::{PhysicalExpr, expressions::Column};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::Count;

/// A `COUNT(DISTINCT value)` over a column of one type.
struct DistinctCount {
    schema: Schema,
}

impl DistinctCount {
    fn new(data_type: &DataType) -> Self {
        Self {
            schema: Schema::new(vec![Field::new("value", data_type.clone(), true)]),
        }
    }

    fn with_args<R>(&self, call: impl FnOnce(AccumulatorArgs) -> R) -> R {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(Column::new("value", 0));
        let expr_field = expr.return_field(&self.schema).unwrap();
        call(AccumulatorArgs {
            schema: &self.schema,
            expr_fields: &[expr_field],
            exprs: &[expr],
            is_distinct: true,
            name: "count",
            ignore_nulls: false,
            is_reversed: false,
            return_field: Arc::new(Field::new("count", DataType::Int64, false)),
            order_bys: &[],
        })
    }

    fn groups(&self) -> Box<dyn GroupsAccumulator> {
        self.with_args(|args| {
            assert!(
                Count::new().groups_accumulator_supported(args.clone()),
                "no groups accumulator for {}",
                self.schema.field(0).data_type()
            );
            Count::new().create_groups_accumulator(args).unwrap()
        })
    }

    fn single(&self) -> Box<dyn Accumulator> {
        self.with_args(|args| Count::new().accumulator(args).unwrap())
    }

    fn state_type(&self) -> DataType {
        let field = Arc::new(self.schema.field(0).clone());
        let fields = Count::new()
            .state_fields(StateFieldsArgs {
                name: "count",
                input_fields: &[field],
                return_field: Arc::new(Field::new("count", DataType::Int64, false)),
                ordering_fields: &[],
                is_distinct: true,
            })
            .unwrap();
        fields[0].data_type().clone()
    }
}

/// A batch: values, the group of each row and a filter.
struct Batch {
    values: ArrayRef,
    groups: Vec<usize>,
    filter: Option<BooleanArray>,
}

impl Batch {
    /// The values the rows of each of `num_groups` groups count.
    fn counted(&self, num_groups: usize) -> Vec<ArrayRef> {
        (0..num_groups)
            .map(|group| {
                let rows = BooleanArray::from_iter(self.groups.iter().enumerate().map(
                    |(row, &row_group)| {
                        Some(
                            row_group == group
                                && self.filter.as_ref().is_none_or(|filter| {
                                    filter.is_valid(row) && filter.value(row)
                                }),
                        )
                    },
                ));
                filter(&self.values, &rows).unwrap()
            })
            .collect()
    }

    /// The batch without the rows of the groups before `first`, the other
    /// groups numbered from zero.
    fn after(&self, first: usize) -> Batch {
        let rows = BooleanArray::from_iter(
            self.groups.iter().map(|&group| Some(group >= first)),
        );
        Batch {
            values: filter(&self.values, &rows).unwrap(),
            groups: self
                .groups
                .iter()
                .filter(|&&group| group >= first)
                .map(|group| group - first)
                .collect(),
            filter: self
                .filter
                .as_ref()
                .map(|by| filter(by, &rows).unwrap().as_boolean().clone()),
        }
    }
}

fn random_batches(
    pool: &ArrayRef,
    num_groups: usize,
    with_filter: bool,
    rng: &mut StdRng,
) -> Vec<Batch> {
    (0..rng.random_range(2..6))
        .map(|_| {
            let rows = rng.random_range(0..400);
            // A batch draws from a part of the pool, so groups and batches
            // share some values and not others.
            let span = rng.random_range(1..=pool.len());
            let start = rng.random_range(0..=pool.len() - span);
            let indices = UInt32Array::from_iter((0..rows).map(|_| {
                (!rng.random_bool(0.1))
                    .then(|| (start + rng.random_range(0..span)) as u32)
            }));
            let values = take(pool, &indices, None).unwrap();
            let groups = (0..rows).map(|_| rng.random_range(0..num_groups)).collect();
            let filter = with_filter.then(|| {
                BooleanArray::from_iter(
                    (0..rows)
                        .map(|_| (!rng.random_bool(0.1)).then(|| rng.random_bool(0.7))),
                )
            });
            Batch {
                values,
                groups,
                filter,
            }
        })
        .collect()
}

fn update(accumulator: &mut dyn GroupsAccumulator, batch: &Batch, num_groups: usize) {
    accumulator
        .update_batch(
            &[Arc::clone(&batch.values)],
            &batch.groups,
            batch.filter.as_ref(),
            num_groups,
        )
        .unwrap();
}

/// The distinct counts of the groups by sets of scalar values.
fn expected(batches: &[&Batch], num_groups: usize) -> Vec<i64> {
    let mut sets = vec![HashSet::new(); num_groups];
    for batch in batches {
        for (set, values) in sets.iter_mut().zip(batch.counted(num_groups)) {
            let values = match values.data_type() {
                DataType::Dictionary(_, value_type) => cast(&values, value_type).unwrap(),
                _ => values,
            };
            // Floats are distinct under SQL equality: -0.0 as +0.0 and every
            // NaN as one value.
            let values = datafusion_common::utils::normalize_float_for_equality(&values);
            for row in 0..values.len() {
                if values.is_valid(row) {
                    set.insert(ScalarValue::try_from_array(&values, row).unwrap());
                }
            }
        }
    }
    sets.iter().map(|set| set.len() as i64).collect()
}

fn counts(array: &ArrayRef) -> Vec<i64> {
    assert_eq!(array.null_count(), 0);
    array.as_primitive::<Int64Type>().values().to_vec()
}

fn check(data_type: &DataType, pool: ArrayRef) -> Result<()> {
    let pool = match pool.data_type() == data_type {
        true => pool,
        false => cast(&pool, data_type)?,
    };
    let count = DistinctCount::new(data_type);
    let state_type = count.state_type();
    let mut rng = StdRng::seed_from_u64(pool.len() as u64);
    for round in 0..12 {
        let num_groups = [1, 3, 40, 500][round % 4];
        let batches = random_batches(&pool, num_groups, round % 3 == 1, &mut rng);
        let all: Vec<&Batch> = batches.iter().collect();
        let expected_counts = expected(&all, num_groups);
        let context = format!("{data_type}, round {round}");

        // One accumulator over all batches.
        let mut direct = count.groups();
        let empty_size = direct.size();
        for batch in &batches {
            update(direct.as_mut(), batch, num_groups);
        }
        assert!(direct.size() >= empty_size);
        assert_eq!(
            counts(&direct.evaluate(EmitTo::All)?),
            expected_counts,
            "{context}"
        );
        // An emptied accumulator counts again from nothing.
        update(direct.as_mut(), &batches[0], num_groups);
        assert_eq!(
            counts(&direct.evaluate(EmitTo::All)?),
            expected(&[&batches[0]], num_groups),
            "{context}"
        );

        // The accumulators without groups, one for each group.
        let mut singles: Vec<_> = (0..num_groups).map(|_| count.single()).collect();
        for batch in &batches {
            for (single, values) in singles.iter_mut().zip(batch.counted(num_groups)) {
                single.update_batch(&[values])?;
            }
        }

        // Two partial accumulators and a final one.
        let mut partials = [count.groups(), count.groups()];
        for (index, batch) in batches.iter().enumerate() {
            update(partials[index % 2].as_mut(), batch, num_groups);
        }
        let mut merged = count.groups();
        let identity: Vec<usize> = (0..num_groups).collect();
        let mut states = vec![];
        for partial in &mut partials {
            let state = partial.state(EmitTo::All)?;
            assert_eq!(state.len(), 1);
            assert_eq!(state[0].data_type(), &state_type, "{context}");
            assert_eq!(state[0].len(), num_groups);
            merged.merge_batch(&state, &identity, num_groups)?;
            states.push(state);
        }
        assert_eq!(
            counts(&merged.evaluate(EmitTo::All)?),
            expected_counts,
            "{context}"
        );

        // The states of the partial accumulators, merged without groups.
        let mut merged_singles: Vec<_> =
            (0..num_groups).map(|_| count.single()).collect();
        for state in &states {
            for (group, single) in merged_singles.iter_mut().enumerate() {
                single.merge_batch(&[state[0].slice(group, 1)])?;
            }
        }
        let merged_singles = merged_singles
            .iter_mut()
            .map(|single| match single.evaluate()? {
                ScalarValue::Int64(Some(count)) => Ok(count),
                other => panic!("a count, not {other:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(merged_singles, expected_counts, "{context}");

        // The states of the accumulators without groups, merged with groups.
        let single_states = singles
            .iter_mut()
            .map(|single| Ok(single.state()?.swap_remove(0)))
            .collect::<Result<Vec<_>>>()?;
        let single_states = ScalarValue::iter_to_array(single_states)?;
        assert_eq!(single_states.data_type(), &state_type, "{context}");
        let mut merged = count.groups();
        merged.merge_batch(&[single_states], &identity, num_groups)?;
        // A second merge of states already seen changes nothing.
        merged.merge_batch(&states[0], &identity, num_groups)?;
        assert_eq!(
            counts(&merged.evaluate(EmitTo::All)?),
            expected_counts,
            "{context}"
        );

        // Each row as a group of its own, then merged.
        let mut converted = count.groups();
        for batch in &batches {
            let state = count
                .groups()
                .convert_to_state(&[Arc::clone(&batch.values)], batch.filter.as_ref())?;
            assert_eq!(state[0].data_type(), &state_type, "{context}");
            assert_eq!(state[0].len(), batch.values.len());
            converted.merge_batch(&state, &batch.groups, num_groups)?;
        }
        assert_eq!(
            counts(&converted.evaluate(EmitTo::All)?),
            expected_counts,
            "{context}"
        );

        // The first groups are emitted after the first batches; the others
        // go on, renumbered.
        let first = rng.random_range(0..=num_groups);
        let split = batches.len() / 2;
        let rest: Vec<Batch> = batches[split..]
            .iter()
            .map(|batch| batch.after(first))
            .collect();
        let before: Vec<&Batch> = batches[..split].iter().collect();
        let expected_first = expected(&before, num_groups)[..first].to_vec();
        let expected_rest = expected(
            &before
                .iter()
                .map(|batch| batch.after(first))
                .collect::<Vec<_>>()
                .iter()
                .chain(&rest)
                .collect::<Vec<_>>(),
            num_groups - first,
        );
        for emit_state in [false, true] {
            let mut streaming = count.groups();
            for batch in &before {
                update(streaming.as_mut(), batch, num_groups);
            }
            let emitted = if emit_state {
                let state = streaming.state(EmitTo::First(first))?;
                assert_eq!(state[0].len(), first);
                let mut merged = count.groups();
                merged.merge_batch(&state, &identity[..first], first)?;
                merged.evaluate(EmitTo::All)?
            } else {
                streaming.evaluate(EmitTo::First(first))?
            };
            assert_eq!(counts(&emitted), expected_first, "{context}");
            for batch in &rest {
                update(streaming.as_mut(), batch, num_groups - first);
            }
            let remaining = if emit_state {
                let state = streaming.state(EmitTo::All)?;
                let mut merged = count.groups();
                merged.merge_batch(
                    &state,
                    &identity[..num_groups - first],
                    num_groups - first,
                )?;
                merged.evaluate(EmitTo::All)?
            } else {
                streaming.evaluate(EmitTo::All)?
            };
            assert_eq!(counts(&remaining), expected_rest, "{context}");
        }
    }
    Ok(())
}

fn strings() -> Vec<String> {
    let mut values = vec![String::new()];
    for i in 0..90 {
        // Short values are held inline by views; long ones share prefixes.
        values.push(format!("{i}"));
        values.push(format!("value-{i:07}"));
        values.push(format!("a-long-value-with-a-shared-prefix-{i}"));
        values.push(format!("{i}-a-long-value-with-a-shared-suffix"));
    }
    values
}

fn integers() -> ArrayRef {
    Arc::new(Int64Array::from_iter_values((-60..60).map(|i| i * 3)))
}

#[test]
fn integers_and_temporal_values() -> Result<()> {
    for data_type in [
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::Date32,
        DataType::Date64,
        DataType::Time64(TimeUnit::Microsecond),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Timestamp(TimeUnit::Second, None),
        DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        DataType::Timestamp(TimeUnit::Nanosecond, Some("+02:00".into())),
        DataType::Duration(TimeUnit::Second),
        DataType::Duration(TimeUnit::Millisecond),
        DataType::Duration(TimeUnit::Microsecond),
        DataType::Duration(TimeUnit::Nanosecond),
        DataType::Decimal32(9, 2),
        DataType::Decimal64(18, 4),
        DataType::Decimal128(38, 10),
        DataType::Decimal256(60, 3),
    ] {
        check(&data_type, integers())?;
    }
    let unsigned: ArrayRef = Arc::new(Int64Array::from_iter_values(0..120));
    for data_type in [
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
    ] {
        check(&data_type, Arc::clone(&unsigned))?;
    }
    let seconds: ArrayRef = Arc::new(Int32Array::from_iter_values(0..120));
    for data_type in [
        DataType::Time32(TimeUnit::Second),
        DataType::Time32(TimeUnit::Millisecond),
    ] {
        check(&data_type, Arc::clone(&seconds))?;
    }
    Ok(())
}

#[test]
fn wide_values_differ_in_any_word() -> Result<()> {
    let wide: Vec<i128> = (0..100)
        .map(|i| match i % 3 {
            0 => i as i128,
            1 => (i as i128) << 64,
            _ => -(i as i128) << 70 | i as i128,
        })
        .collect();
    let decimals = arrow::array::Decimal128Array::from(wide.clone())
        .with_precision_and_scale(38, 0)?;
    check(&DataType::Decimal128(38, 0), Arc::new(decimals))?;
    let decimals =
        arrow::array::Decimal256Array::from_iter_values(wide.iter().map(|&value| {
            arrow::datatypes::i256::from_i128(value)
                .wrapping_mul(arrow::datatypes::i256::from_i128(1 << 100))
                .wrapping_add(arrow::datatypes::i256::from_i128(value % 7))
        }))
        .with_precision_and_scale(76, 0)?;
    check(&DataType::Decimal256(76, 0), Arc::new(decimals))?;
    let intervals = arrow::array::IntervalYearMonthArray::from_iter_values(
        (0..100).map(|i| i * 7 - 300),
    );
    check(
        &DataType::Interval(IntervalUnit::YearMonth),
        Arc::new(intervals),
    )?;
    let intervals = IntervalDayTimeArray::from_iter_values(
        (0..100).map(|i| IntervalDayTime::new(i % 10 - 5, i / 10 - 5)),
    );
    check(
        &DataType::Interval(IntervalUnit::DayTime),
        Arc::new(intervals),
    )?;
    let intervals = IntervalMonthDayNanoArray::from_iter_values((0..125).map(|i| {
        IntervalMonthDayNano::new(i % 5 - 2, (i / 5) % 5 - 2, (i / 25 - 2) as i64)
    }));
    check(
        &DataType::Interval(IntervalUnit::MonthDayNano),
        Arc::new(intervals),
    )
}

/// Floating-point values are distinct under SQL equality, as grouping compares
/// them: zero and negative zero are one value, and so are all NaNs, whatever
/// their sign and payload.
#[test]
fn floats_are_distinct_under_sql_equality() -> Result<()> {
    let mut values = vec![
        0.0,
        -0.0,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(f64::NAN.to_bits() | 1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
    ];
    values.extend((0..60).map(|i| i as f64 * 0.25 - 4.0));
    check(
        &DataType::Float64,
        Arc::new(Float64Array::from(values.clone())),
    )?;
    let mut singles: Vec<f32> = values.iter().map(|&value| value as f32).collect();
    singles.push(f32::from_bits(f32::NAN.to_bits() | 1));
    check(&DataType::Float32, Arc::new(Float32Array::from(singles)))?;
    let mut halves: Vec<half::f16> = values
        .iter()
        .map(|&value| half::f16::from_f64(value))
        .collect();
    halves.push(half::f16::from_bits(half::f16::NAN.to_bits() | 1));
    check(&DataType::Float16, Arc::new(Float16Array::from(halves)))?;

    let count = DistinctCount::new(&DataType::Float64);
    let mut zeros = count.groups();
    let values: ArrayRef = Arc::new(Float64Array::from(vec![
        0.0,
        -0.0,
        f64::NAN,
        f64::NAN,
        -f64::NAN,
    ]));
    zeros.update_batch(&[Arc::clone(&values)], &[0, 0, 0, 0, 0], None, 1)?;
    assert_eq!(counts(&zeros.evaluate(EmitTo::All)?), vec![2]);
    let mut single = count.single();
    single.update_batch(&[values])?;
    assert_eq!(single.evaluate()?, ScalarValue::Int64(Some(2)));
    Ok(())
}

#[test]
fn strings_and_binary_values() -> Result<()> {
    let strings = strings();
    let pool: ArrayRef = Arc::new(StringArray::from_iter_values(&strings));
    check(&DataType::Utf8, Arc::clone(&pool))?;
    check(
        &DataType::LargeUtf8,
        Arc::new(LargeStringArray::from_iter_values(&strings)),
    )?;
    check(
        &DataType::Utf8View,
        Arc::new(StringViewArray::from_iter_values(&strings)),
    )?;
    check(
        &DataType::Binary,
        Arc::new(BinaryArray::from_iter_values(&strings)),
    )?;
    check(
        &DataType::LargeBinary,
        Arc::new(LargeBinaryArray::from_iter_values(&strings)),
    )?;
    check(
        &DataType::BinaryView,
        Arc::new(BinaryViewArray::from_iter_values(&strings)),
    )?;
    for size in [5, 12, 13, 32] {
        let values = (0..150u32).map(|i| {
            let mut value = vec![0u8; size as usize];
            for (at, byte) in value.iter_mut().enumerate() {
                // Values differ in their last bytes, past a shared start.
                *byte = (i >> (8 * (size as usize - 1 - at).min(3))) as u8;
            }
            value
        });
        let pool = FixedSizeBinaryArray::try_from_iter(values)?;
        check(&DataType::FixedSizeBinary(size), Arc::new(pool))?;
    }
    Ok(())
}

#[test]
fn booleans() -> Result<()> {
    check(
        &DataType::Boolean,
        Arc::new(BooleanArray::from(vec![true, false, true])),
    )?;
    check(&DataType::Boolean, Arc::new(BooleanArray::from(vec![true])))
}

#[test]
fn dictionaries() -> Result<()> {
    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(strings()));
    for (key, value) in [
        (DataType::Int32, DataType::Utf8),
        (DataType::UInt16, DataType::Utf8View),
        (DataType::Int64, DataType::LargeUtf8),
        (DataType::UInt32, DataType::Binary),
    ] {
        let data_type = DataType::Dictionary(Box::new(key), Box::new(value));
        check(&data_type, Arc::clone(&strings))?;
    }
    for (key, value) in [
        (DataType::Int8, DataType::Int64),
        (DataType::Int32, DataType::Date32),
        (DataType::UInt8, DataType::Decimal128(20, 2)),
    ] {
        let data_type = DataType::Dictionary(Box::new(key), Box::new(value));
        check(&data_type, integers())?;
    }
    Ok(())
}

/// A dictionary may hold a value twice, hold values no row refers to and
/// hold nulls; rows are counted by their values.
#[test]
fn dictionary_rows_are_counted_by_value() -> Result<()> {
    let values = StringArray::from(vec![
        Some("a"),
        Some("unused"),
        None,
        Some("a"),
        Some("a-value-longer-than-a-view-holds"),
        Some("a-value-longer-than-a-view-holds"),
    ]);
    let keys = Int32Array::from(vec![Some(0), Some(3), Some(2), None, Some(4), Some(5)]);
    let dictionary: ArrayRef = Arc::new(
        arrow::array::DictionaryArray::<Int32Type>::try_new(keys, Arc::new(values))?,
    );
    let count = DistinctCount::new(dictionary.data_type());
    let mut accumulator = count.groups();
    accumulator.update_batch(&[Arc::clone(&dictionary)], &[0, 0, 0, 0, 0, 1], None, 2)?;
    let state = accumulator.state(EmitTo::All)?;
    let lists = state[0].as_list::<i32>();
    assert_eq!(lists.values().data_type(), &DataType::Utf8);
    // The value no row refers to is not in the state.
    assert_eq!(lists.values().len(), 3);
    let mut merged = count.groups();
    merged.merge_batch(&state, &[0, 1], 2)?;
    assert_eq!(counts(&merged.evaluate(EmitTo::All)?), vec![2, 1]);
    Ok(())
}

#[test]
fn nested_values() -> Result<()> {
    let numbers = Int32Array::from_iter((0..80).map(|i| (i % 9 != 0).then_some(i % 20)));
    let names = StringArray::from_iter((0..80).map(|i| {
        (i % 7 != 0).then(|| format!("a-name-longer-than-a-view-holds-{}", i % 4))
    }));
    let fields = Fields::from(vec![
        Field::new("number", DataType::Int32, true),
        Field::new("name", DataType::Utf8, true),
    ]);
    let structs = StructArray::try_new(
        fields.clone(),
        vec![Arc::new(numbers), Arc::new(names)],
        None,
    )?;
    check(&DataType::Struct(fields), Arc::new(structs))?;

    let lists = ListArray::from_iter_primitive::<Int32Type, _, _>((0..60).map(|i| {
        Some(
            (0..i % 4)
                .map(|item| (item != 2).then_some(i % 5 + item))
                .collect::<Vec<_>>(),
        )
    }));
    check(&lists.data_type().clone(), Arc::new(lists))
}

/// Groups the batches never refer to count nothing, in results and states.
#[test]
fn groups_without_rows_count_nothing() -> Result<()> {
    for data_type in [DataType::Int64, DataType::Utf8View, DataType::Boolean] {
        let count = DistinctCount::new(&data_type);
        let values = cast(
            &(Arc::new(Int64Array::from(vec![Some(1), None, Some(1)])) as ArrayRef),
            &data_type,
        )?;
        let mut accumulator = count.groups();
        accumulator.update_batch(&[Arc::clone(&values)], &[1, 1, 3], None, 6)?;
        let state = accumulator.state(EmitTo::All)?;
        assert_eq!(state[0].len(), 6);
        assert_eq!(state[0].null_count(), 0);
        let lengths: Vec<i32> = (0..6)
            .map(|group| state[0].as_list::<i32>().value_length(group))
            .collect();
        assert_eq!(lengths, vec![0, 1, 0, 1, 0, 0]);
        accumulator.update_batch(&[values], &[1, 1, 3], None, 6)?;
        assert_eq!(
            counts(&accumulator.evaluate(EmitTo::All)?),
            vec![0, 1, 0, 1, 0, 0]
        );
        // No batch at all: no groups.
        assert_eq!(accumulator.evaluate(EmitTo::All)?.len(), 0);
        assert_eq!(accumulator.state(EmitTo::All)?[0].len(), 0);
    }
    Ok(())
}

/// Many groups of many values, in batches, through a partial and a final
/// accumulator: far more pairs and values than a table starts with.
#[test]
fn many_values_of_many_groups() -> Result<()> {
    let num_groups = 1_000;
    let rows = 600_000usize;
    for data_type in [DataType::Int64, DataType::Utf8View, DataType::Utf8] {
        let count = DistinctCount::new(&data_type);
        let mut partial = count.groups();
        let mut pieces = vec![];
        for start in (0..rows).step_by(8192) {
            let end = (start + 8192).min(rows);
            // Every value occurs twice, in two groups out of three.
            let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(
                (start..end).map(|row| (row / 2) as i64 * 1_000_003),
            ));
            let values = match &data_type {
                DataType::Int64 => numbers,
                other => {
                    let strings = cast(&numbers, &DataType::Utf8)?;
                    let strings = strings.as_string::<i32>();
                    let padded = StringArray::from_iter_values(
                        strings
                            .iter()
                            .flatten()
                            .map(|s| format!("session-{s:0>24}")),
                    );
                    cast(&(Arc::new(padded) as ArrayRef), other)?
                }
            };
            let groups: Vec<usize> = (start..end)
                .map(|row| (row % 3 / 2 + row / 2) % num_groups)
                .collect();
            partial.update_batch(&[values], &groups, None, num_groups)?;
            if start % (8192 * 16) == 0 {
                pieces.push(partial.state(EmitTo::All)?);
            }
        }
        pieces.push(partial.state(EmitTo::All)?);
        let mut merged = count.groups();
        for piece in &pieces {
            let groups: Vec<usize> = (0..piece[0].len()).collect();
            merged.merge_batch(piece, &groups, num_groups)?;
        }
        let size = merged.size();
        let pairs = rows / 2 + rows / 3;
        assert!(
            size > pairs * 8,
            "{data_type}: {size} bytes for {pairs} pairs"
        );
        let counts = counts(&merged.evaluate(EmitTo::All)?);
        // A value is in one group, or in two when its two rows fall in two.
        assert_eq!(counts.iter().sum::<i64>(), pairs as i64, "{data_type}");
        assert!(merged.size() < size / 100);
        // Pieces of one state, concatenated, are a state.
        let all = concat(
            &pieces
                .iter()
                .map(|piece| piece[0].as_ref())
                .collect::<Vec<_>>(),
        )?;
        let groups: Vec<usize> =
            pieces.iter().flat_map(|piece| 0..piece[0].len()).collect();
        merged.merge_batch(&[all], &groups, num_groups)?;
        assert_eq!(
            merged
                .evaluate(EmitTo::All)?
                .as_primitive::<Int64Type>()
                .values()
                .to_vec(),
            counts
        );
    }
    Ok(())
}

/// Times the grouped accumulator against an accumulator for each group, on
/// session ids of 32 characters: `groups` groups, each value twice in each
/// of two groups. Run with `--release -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn time_grouped_against_an_accumulator_for_each_group() -> Result<()> {
    use datafusion_common::instant::Instant;
    let shapes = match std::env::var("DISTINCT_SHAPE") {
        Ok(shape) => {
            let (groups, rows) = shape.split_once(',').unwrap();
            vec![(groups.parse().unwrap(), rows.parse().unwrap())]
        }
        Err(_) => vec![
            (200, 500_000usize),
            (200, 4_000_000),
            (8, 4_000_000),
            (400_000, 2_000_000),
        ],
    };
    let old = std::env::var("DISTINCT_OLD").is_ok();
    for (num_groups, rows) in shapes {
        let count = DistinctCount::new(&DataType::Utf8View);
        let batches: Vec<(ArrayRef, Vec<usize>)> = (0..rows)
            .step_by(8192)
            .map(|start| {
                let end = (start + 8192).min(rows);
                let values = StringViewArray::from_iter_values((start..end).map(|row| {
                    let session = (row / 2000) * 500 + row % 500;
                    format!(
                        "{:032x}",
                        (session as u128)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)
                    )
                }));
                let groups = (start..end)
                    .map(|row| match num_groups > 1000 {
                        true => ((row / 2000) * 500 + row % 500) % num_groups,
                        false => (row * 31) % num_groups,
                    })
                    .collect();
                (Arc::new(values) as ArrayRef, groups)
            })
            .collect();

        let updates: u32 = std::env::var("DISTINCT_UPDATES")
            .map_or(1, |repeats| repeats.parse().unwrap());
        let mut updated = std::time::Duration::ZERO;
        let mut emitted = std::time::Duration::ZERO;
        let mut size = 0;
        let mut state = vec![];
        for _ in 0..updates {
            let started = Instant::now();
            let mut partial = count.groups();
            for (values, groups) in &batches {
                partial.update_batch(&[Arc::clone(values)], groups, None, num_groups)?;
            }
            updated += started.elapsed();
            size = partial.size();
            let started = Instant::now();
            state = partial.state(EmitTo::All)?;
            emitted += started.elapsed();
        }
        let updated = updated / updates;
        let emitted = emitted / updates;
        let repeats: u32 = std::env::var("DISTINCT_MERGES")
            .map_or(1, |repeats| repeats.parse().unwrap());
        let started = Instant::now();
        let identity: Vec<usize> = (0..num_groups).collect();
        let mut total = 0;
        for _ in 0..repeats {
            let mut merged = count.groups();
            // The final aggregate merges states in batches of rows.
            for start in (0..num_groups).step_by(8192) {
                let len = 8192.min(num_groups - start);
                merged.merge_batch(
                    &[state[0].slice(start, len)],
                    &identity[start..start + len],
                    num_groups,
                )?;
            }
            total = counts(&merged.evaluate(EmitTo::All)?).iter().sum();
        }
        let merged = started.elapsed() / repeats;

        let per_group = if num_groups <= 1000 && old {
            let started = Instant::now();
            let mut singles: Vec<_> = (0..num_groups).map(|_| count.single()).collect();
            for (values, groups) in &batches {
                let mut rows_of: Vec<Vec<u32>> = vec![vec![]; num_groups];
                for (row, &group) in groups.iter().enumerate() {
                    rows_of[group].push(row as u32);
                }
                for (single, rows) in singles.iter_mut().zip(rows_of) {
                    let values = take(values, &UInt32Array::from(rows), None)?;
                    single.update_batch(&[values])?;
                }
            }
            let states = singles
                .iter_mut()
                .map(|single| Ok(single.state()?.swap_remove(0)))
                .collect::<Result<Vec<_>>>()?;
            let states = ScalarValue::iter_to_array(states)?;
            let updated = started.elapsed();
            let started = Instant::now();
            let mut singles: Vec<_> = (0..num_groups).map(|_| count.single()).collect();
            for (group, single) in singles.iter_mut().enumerate() {
                single.merge_batch(&[states.slice(group, 1)])?;
            }
            let mut check = 0;
            for single in &mut singles {
                if let ScalarValue::Int64(Some(count)) = single.evaluate()? {
                    check += count;
                }
            }
            assert_eq!(check, total);
            format!(
                "for each group: update {:.0} ns/row, merge {:.0} ns/value",
                updated.as_nanos() as f64 / rows as f64,
                started.elapsed().as_nanos() as f64 / total as f64
            )
        } else {
            String::new()
        };
        println!(
            "{num_groups} groups, {rows} rows, {total} pairs, {} bytes/pair: update {:.0} ns/row, state {:.0} ns/value, merge {:.0} ns/value; {per_group}",
            size / total as usize,
            updated.as_nanos() as f64 / rows as f64,
            emitted.as_nanos() as f64 / total as f64,
            merged.as_nanos() as f64 / total as f64,
        );
    }
    Ok(())
}
