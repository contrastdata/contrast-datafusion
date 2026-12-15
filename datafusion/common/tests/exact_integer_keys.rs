// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Recovering bounded sets of distinct values from public key summaries.
use std::sync::Arc;

use arrow::array::{
    ArrayRef, Date32Array, Decimal128Array, Decimal256Array, Int64Array, StringArray,
    UInt64Array,
};
use arrow::datatypes::i256;
use datafusion_common::key_summary::KeySummary;

fn summary(values: ArrayRef, budget: usize) -> KeySummary {
    KeySummary::try_new(&[values], budget).unwrap().unwrap()
}

#[test]
fn integer_keys_are_distinct_sorted_and_complete_or_unavailable() {
    let a = summary(
        Arc::new(Int64Array::from(vec![Some(1), None, Some(-1), Some(-1)])),
        2,
    );
    let b = summary(Arc::new(Int64Array::from(vec![0, -2, 5, 6, 5])), 4);
    let union = KeySummary::union(&[&a, &b], 2).unwrap();
    let round_trip = KeySummary::try_from_bytes(&union.to_bytes()).unwrap();
    for set in [union, round_trip] {
        assert!(set.exact_integer_keys(5).is_none());
        assert_eq!(
            set.exact_integer_keys(6).unwrap().collect::<Vec<_>>(),
            [-2, -1, 0, 1, 5, 6]
        );
    }
    let empty = summary(Arc::new(Int64Array::from(vec![None::<i64>; 8])), 1);
    assert_eq!(empty.exact_integer_keys(0).unwrap().count(), 0);
    // The budget is a bound on values, not on intervals.
    let dense = summary(Arc::new(Int64Array::from_iter_values(-500..500)), 1);
    assert!(dense.exact_integer_keys(999).is_none());
    assert!(dense.exact_integer_keys(1000).unwrap().eq(-500..500));
}

#[test]
fn integer_keys_preserve_physical_values() {
    for (array, expected) in [
        (
            Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN])) as ArrayRef,
            [i128::from(i64::MIN), i128::from(i64::MAX)],
        ),
        (
            Arc::new(UInt64Array::from(vec![0, u64::MAX])),
            [0, i128::from(u64::MAX)],
        ),
        (Arc::new(Date32Array::from(vec![-1, 0])), [-1, 0]),
        (
            Arc::new(
                Decimal128Array::from(vec![-123, 100])
                    .with_precision_and_scale(8, 2)
                    .unwrap(),
            ),
            [-123, 100],
        ),
    ] {
        let set = summary(array, 2);
        assert!(set.exact_integer_keys(2).unwrap().eq(expected));
    }
}

#[test]
fn inexact_or_lossy_ordinals_cannot_supply_keys() {
    let compressed = summary(Arc::new(Int64Array::from(vec![1, 10])), 1);
    assert!(compressed.exact_integer_keys(100).is_none());
    let bytes = summary(Arc::new(StringArray::from(vec!["a", "a\0"])), 2);
    assert!(bytes.exact_integer_keys(2).is_none());
    for value in [i256::MIN, i256::MAX] {
        let decimal = summary(Arc::new(Decimal256Array::from(vec![value])), 1);
        assert!(decimal.exact_integer_keys(1).is_none());
    }
}
