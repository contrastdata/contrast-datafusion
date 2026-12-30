// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Aggregates over window frames, against the same aggregate computed anew for each frame.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Decimal128Array, Float64Array, Int64Array,
    RecordBatch, UInt64Array,
};
use arrow::compute::{concat_batches, filter_record_batch, take_record_batch};
use arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use arrow::util::pretty::pretty_format_columns;
use datafusion_common::{Result, ScalarValue};
use datafusion_execution::TaskContext;
use datafusion_expr::{
    AggregateUDF, WindowFrame, WindowFrameBound, WindowFrameUnits,
    WindowFunctionDefinition,
};
use datafusion_functions_aggregate::average::avg_udaf;
use datafusion_functions_aggregate::count::count_udaf;
use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};
use datafusion_functions_aggregate::sum::sum_udaf;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr::window::WindowFn;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::common::collect;
use crate::test::TestMemoryExec;
use crate::windows::{BoundedWindowAggExec, WindowAggExec, create_window_expr};
use crate::{ExecutionPlan, InputOrderMode, WindowExpr};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Operator {
    Bounded,
    /// The input has the order of `ts` alone, so that partitions interleave.
    BoundedLinear,
    Whole,
}

/// The bounds of a frame as offsets from the current row or its value of `ts`; `start` is `None`
/// if the frame starts with its partition.
#[derive(Debug, Clone, Copy)]
struct Frame {
    units: WindowFrameUnits,
    start: Option<i64>,
    end: i64,
}

const FRAMES: [Frame; 14] = {
    use WindowFrameUnits::{Range, Rows};
    const fn frame(units: WindowFrameUnits, start: Option<i64>, end: i64) -> Frame {
        Frame { units, start, end }
    }
    [
        frame(Rows, None, 0),
        frame(Range, None, 0),
        frame(Rows, None, -3),
        frame(Rows, None, 2),
        frame(Range, None, 3),
        frame(Rows, Some(-6), 0),
        frame(Rows, Some(0), 0),
        frame(Rows, Some(-1), 2),
        frame(Rows, Some(-4), -2),
        frame(Rows, Some(2), 4),
        frame(Range, Some(-5), 0),
        frame(Range, Some(-2), 3),
        frame(Range, Some(-6), -4),
        frame(Range, Some(3), 5),
    ]
};

impl Frame {
    fn window_frame(&self) -> WindowFrame {
        let value = |offset: Option<i64>| match self.units {
            WindowFrameUnits::Rows => ScalarValue::UInt64(offset.map(|o| o as u64)),
            _ => ScalarValue::Int64(offset),
        };
        let bound = |offset: i64| match offset {
            0 => WindowFrameBound::CurrentRow,
            ..0 => WindowFrameBound::Preceding(value(Some(-offset))),
            _ => WindowFrameBound::Following(value(Some(offset))),
        };
        let start = match self.start {
            Some(start) => bound(start),
            None => WindowFrameBound::Preceding(value(None)),
        };
        WindowFrame::new_bounds(self.units, start, bound(self.end))
    }

    /// Whether the frame of a row holds another row of its partition. `distance` is how many rows
    /// later that one is, and `ts` and `other` are their values, whose NULLs come first.
    fn holds(&self, distance: i64, ts: Option<i64>, other: Option<i64>) -> bool {
        match (self.units, ts, other) {
            (WindowFrameUnits::Rows, _, _) => {
                self.start.is_none_or(|start| start <= distance) && distance <= self.end
            }
            // NULLs are peers of each other alone.
            (_, None, other) => other.is_none(),
            (_, Some(_), None) => self.start.is_none(),
            (_, Some(ts), Some(other)) => {
                self.start.is_none_or(|start| ts + start <= other)
                    && other <= ts + self.end
            }
        }
    }
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("ts", DataType::Int64, true),
        Field::new("i", DataType::Int64, true),
        Field::new("f", DataType::Float64, true),
        Field::new("d", DataType::Decimal128(10, 2), true),
        Field::new("keep", DataType::Boolean, true),
    ]))
}

/// Partitions of 1 to `max_partition` rows, ordered by `k` and `ts` with NULLs first.
/// `ts` repeats, and about one value in `null_in` is NULL, or none if it is 0.
fn rows(rng: &mut StdRng, max_partition: usize, null_in: u32) -> RecordBatch {
    let (mut k, mut ts) = (vec![], vec![]);
    for key in 0..6 {
        let mut times: Vec<Option<i64>> = (0..rng.random_range(1..=max_partition))
            .map(|_| (!rng.random_ratio(1, 12)).then(|| rng.random_range(0..30)))
            .collect();
        times.sort();
        k.extend(times.iter().map(|_| Some(key)));
        ts.extend(times);
    }
    let len = k.len();
    let mut valid = || null_in == 0 || !rng.random_ratio(1, null_in);
    let valid: Vec<[bool; 4]> = (0..len)
        .map(|_| [valid(), valid(), valid(), valid()])
        .collect();
    let mut number = || rng.random_range(-20..20i64);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(k)),
        Arc::new(Int64Array::from(ts)),
        Arc::new(Int64Array::from_iter(
            valid.iter().map(|v| v[0].then(&mut number)),
        )),
        // Halves add up without rounding in any order.
        Arc::new(Float64Array::from_iter(valid.iter().map(|v| {
            v[1].then(|| match number() {
                1 => -0.0,
                number => number as f64 / 2.0,
            })
        }))),
        Arc::new(
            Decimal128Array::from_iter(
                valid.iter().map(|v| v[2].then(|| number() as i128)),
            )
            .with_precision_and_scale(10, 2)
            .unwrap(),
        ),
        Arc::new(BooleanArray::from_iter(
            valid.iter().map(|v| v[3].then(|| number() > -5)),
        )),
    ];
    RecordBatch::try_new(schema(), columns).unwrap()
}

/// The value of `expr` at each row of `batch`: a new accumulator over the rows of its frame.
fn expected(
    expr: &Arc<dyn WindowExpr>,
    batch: &RecordBatch,
    partitioned: bool,
    frame: &Frame,
    filtered: bool,
) -> Result<ArrayRef> {
    let value = |column: usize, row: usize| {
        let column = batch.column(column).as_primitive::<Int64Type>();
        column.is_valid(row).then(|| column.value(row))
    };
    let values = (0..batch.num_rows())
        .map(|row| {
            let partition: Vec<_> = (0..batch.num_rows())
                .filter(|other| !partitioned || value(0, *other) == value(0, row))
                .collect();
            let position = partition.iter().position(|other| *other == row).unwrap();
            let rows = partition.iter().enumerate().filter(|(other, idx)| {
                let distance = *other as i64 - position as i64;
                frame.holds(distance, value(1, row), value(1, **idx))
            });
            let frame = UInt64Array::from_iter_values(rows.map(|(_, idx)| *idx as u64));
            let mut frame = take_record_batch(batch, &frame)?;
            if filtered {
                let keep = frame.column(5).as_boolean().clone();
                frame = filter_record_batch(&frame, &keep)?;
            }
            let WindowFn::Aggregate(mut accumulator) = expr.create_window_fn()? else {
                unreachable!("an aggregate")
            };
            accumulator.update_batch(&expr.evaluate_args(&frame)?)?;
            accumulator.evaluate()
        })
        .collect::<Result<Vec<ScalarValue>>>()?;
    ScalarValue::iter_to_array(values)
}

fn split(rng: &mut StdRng, batch: &RecordBatch, max_batch: usize) -> Vec<RecordBatch> {
    let (mut batches, mut start) = (vec![], 0);
    while start < batch.num_rows() {
        let len = rng
            .random_range(1..=max_batch)
            .min(batch.num_rows() - start);
        batches.push(batch.slice(start, len));
        start += len;
    }
    batches
}

#[tokio::test]
async fn frames_match_frames_computed_anew() -> Result<()> {
    let functions: Vec<(Arc<AggregateUDF>, &str)> = [
        (sum_udaf(), vec!["i", "f", "d"]),
        (avg_udaf(), vec!["f", "d"]),
        (count_udaf(), vec!["i", "f"]),
        (min_udaf(), vec!["i", "f", "d"]),
        (max_udaf(), vec!["i", "f", "d", "ts"]),
    ]
    .into_iter()
    .flat_map(|(function, columns)| {
        columns
            .into_iter()
            .map(move |column| (Arc::clone(&function), column))
    })
    .collect();
    let schema = schema();
    let sort = |name: &str| PhysicalSortExpr::new_default(col(name, &schema).unwrap());

    for seed in 0..6u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let sorted = rows(
            &mut rng,
            [3, 40][seed as usize % 2],
            [0, 2, 8][seed as usize % 3],
        );
        // The same rows in the order of `ts` alone
        let mut by_time: Vec<u64> = (0..sorted.num_rows() as u64).collect();
        let times = sorted.column(1).as_primitive::<Int64Type>();
        by_time.sort_by_key(|row| {
            let row = *row as usize;
            times.is_valid(row).then(|| times.value(row))
        });
        let by_time = take_record_batch(&sorted, &UInt64Array::from(by_time))?;

        for operator in [Operator::Bounded, Operator::BoundedLinear, Operator::Whole] {
            for bounds in FRAMES {
                for (partitioned, filtered) in
                    [(true, false), (true, true), (false, false), (false, true)]
                {
                    // Without partitions the order of `ts` is that of the input.
                    let linear = operator == Operator::BoundedLinear;
                    if linear && !partitioned {
                        continue;
                    }
                    let input = if linear || !partitioned {
                        &by_time
                    } else {
                        &sorted
                    };
                    let frame = Arc::new(bounds.window_frame());
                    let partition_by = if partitioned {
                        vec![col("k", &schema)?]
                    } else {
                        vec![]
                    };
                    let exprs = functions
                        .iter()
                        .enumerate()
                        .map(|(idx, (function, column))| {
                            create_window_expr(
                                &WindowFunctionDefinition::AggregateUDF(Arc::clone(
                                    function,
                                )),
                                format!("{}({column}) {idx}", function.name()),
                                &[col(column, &schema)?],
                                &partition_by,
                                &[sort("ts")],
                                Arc::clone(&frame),
                                Arc::clone(&schema),
                                false,
                                false,
                                filtered.then(|| col("keep", &schema)).transpose()?,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;

                    let max_batch = [1, 7, 64, 500][rng.random_range(0..4)];
                    let batches = split(&mut rng, input, max_batch);
                    let ordering = if linear || !partitioned {
                        LexOrdering::new([sort("ts")])
                    } else {
                        LexOrdering::new([sort("k"), sort("ts")])
                    };
                    let source =
                        TestMemoryExec::try_new(&[batches], Arc::clone(&schema), None)?
                            .try_with_sort_information(ordering.into_iter().collect())?;
                    let source: Arc<dyn ExecutionPlan> =
                        Arc::new(TestMemoryExec::update_cache(&Arc::new(source)));
                    let plan: Arc<dyn ExecutionPlan> = match operator {
                        Operator::Whole => {
                            Arc::new(WindowAggExec::try_new(exprs.clone(), source, true)?)
                        }
                        _ => Arc::new(BoundedWindowAggExec::try_new(
                            exprs.clone(),
                            source,
                            if linear {
                                InputOrderMode::Linear
                            } else {
                                InputOrderMode::Sorted
                            },
                            true,
                        )?),
                    };
                    let output =
                        collect(plan.execute(0, Arc::new(TaskContext::default()))?)
                            .await?;
                    let output = concat_batches(&plan.schema(), &output)?;

                    for (idx, expr) in exprs.iter().enumerate() {
                        let actual = output.column(schema.fields().len() + idx);
                        let expected =
                            expected(expr, input, partitioned, &bounds, filtered)?;
                        assert_eq!(
                            actual.as_ref(),
                            expected.as_ref(),
                            "{} {operator:?} {bounds:?} partitioned {partitioned} \
                             filtered {filtered} seed {seed} batches of {max_batch}\n{}",
                            expr.name(),
                            pretty_format_columns(
                                "actual, expected",
                                &[Arc::clone(actual), Arc::clone(&expected)]
                            )?
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
