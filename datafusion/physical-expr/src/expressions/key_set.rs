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

//! The keys of a hash join's build side, summarized for statistics pruning.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::array::BooleanArray;
use arrow::compute::and;
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::key_summary::KeySummary;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::ColumnarValue;

use crate::PhysicalExpr;

/// Whether the values of `keys` lie in a set of build-side keys that [`KeySummary`]s cover,
/// one per key.
///
/// Rows are tested by `inner`, the join's own test of its keys (an IN list, a hash table lookup
/// or a Bloom filter), which this expression evaluates as it is and displays as it is. Pruning by
/// statistics tests the summaries instead: a storage unit whose bounds meet no interval of some
/// key's summary holds no row the join can match. Without `inner`, rows are tested against the
/// summaries, which hold every key and, where a summary is not exact, other values too.
///
/// The summaries cover every key `inner` matches, except values that a Bloom filter admits that
/// are not keys, which no join matches either.
#[derive(Debug, Clone)]
pub struct KeySetExpr {
    /// The probe-side key expressions, in the join's order.
    keys: Vec<Arc<dyn PhysicalExpr>>,
    /// The summary of the build's values of each key, if its type has one.
    summaries: Vec<Option<Arc<KeySummary>>>,
    /// The join's own test of a row's keys.
    inner: Option<Arc<dyn PhysicalExpr>>,
}

impl KeySetExpr {
    /// The test of `keys` against the build keys `summaries` cover (one per key, in order),
    /// whose rows `inner` tests if given.
    pub fn try_new(
        keys: Vec<Arc<dyn PhysicalExpr>>,
        summaries: Vec<Option<Arc<KeySummary>>>,
        inner: Option<Arc<dyn PhysicalExpr>>,
    ) -> Result<Self> {
        if keys.len() != summaries.len() {
            return internal_err!(
                "KeySetExpr has {} keys and {} summaries",
                keys.len(),
                summaries.len()
            );
        }
        Ok(Self {
            keys,
            summaries,
            inner,
        })
    }

    /// The probe-side key expressions.
    pub fn keys(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.keys
    }

    /// The summary of each key's build-side values, if it has one.
    pub fn summaries(&self) -> &[Option<Arc<KeySummary>>] {
        &self.summaries
    }

    /// The join's own test of a row's keys, which rows are evaluated by.
    pub fn inner(&self) -> Option<&Arc<dyn PhysicalExpr>> {
        self.inner.as_ref()
    }

    /// One test of the summary of each key that has one, without the join's own test: for
    /// pruning by statistics of one column at a time, as the page index does.
    pub fn split_per_key(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.keys
            .iter()
            .zip(&self.summaries)
            .filter_map(|(key, summary)| {
                Some(Arc::new(Self {
                    keys: vec![Arc::clone(key)],
                    summaries: vec![Some(Arc::clone(summary.as_ref()?))],
                    inner: None,
                }) as Arc<dyn PhysicalExpr>)
            })
            .collect()
    }

    /// The test of each row against the summaries.
    fn evaluate_summaries(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let rows = batch.num_rows();
        let mut result: Option<BooleanArray> = None;
        for (key, summary) in self.keys.iter().zip(&self.summaries) {
            let Some(summary) = summary else {
                continue;
            };
            let values = key.evaluate(batch)?.into_array(rows)?;
            let contained = summary.contains(&values);
            result = Some(match result {
                Some(result) => and(&result, &contained)?,
                None => contained,
            });
        }
        Ok(match result {
            Some(result) => ColumnarValue::Array(Arc::new(result)),
            None => ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))),
        })
    }
}

impl PartialEq for KeySetExpr {
    fn eq(&self, other: &Self) -> bool {
        self.keys == other.keys
            && self.summaries == other.summaries
            && self.inner == other.inner
    }
}

impl Eq for KeySetExpr {}

impl Hash for KeySetExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.keys.hash(state);
        for summary in &self.summaries {
            summary
                .as_ref()
                .map(|summary| summary.num_intervals())
                .hash(state);
        }
        self.inner.hash(state);
    }
}

impl fmt::Display for KeySetExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Displayed as the join's own test, which rows are evaluated by.
        match &self.inner {
            Some(inner) => write!(f, "{inner}"),
            None => {
                write!(f, "key_set(")?;
                for (index, (key, summary)) in
                    self.keys.iter().zip(&self.summaries).enumerate()
                {
                    if index > 0 {
                        write!(f, ", ")?;
                    }
                    match summary {
                        Some(summary) => write!(f, "{key} in {summary}")?,
                        None => write!(f, "{key}")?,
                    }
                }
                write!(f, ")")
            }
        }
    }
}

impl PhysicalExpr for KeySetExpr {
    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        match &self.inner {
            Some(inner) => inner.nullable(input_schema),
            None => Ok(false),
        }
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        match &self.inner {
            Some(inner) => inner.evaluate(batch),
            None => self.evaluate_summaries(batch),
        }
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        let mut children: Vec<&Arc<dyn PhysicalExpr>> = self.keys.iter().collect();
        children.extend(self.inner.as_ref());
        children
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let expected = self.keys.len() + usize::from(self.inner.is_some());
        if children.len() != expected {
            return internal_err!(
                "KeySetExpr expects {expected} children, got {}",
                children.len()
            );
        }
        let inner = self.inner.as_ref().and_then(|_| children.pop());
        Ok(Arc::new(Self {
            keys: children,
            summaries: self.summaries.clone(),
            inner,
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            Some(inner) => inner.fmt_sql(f),
            None => write!(f, "{self}"),
        }
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalExprNode>> {
        // With the join's own test, the summaries are runtime state, as the lookups that test
        // may hold are: the test alone keeps the result correct. Without one, the summaries are
        // the test, which the extension codec encodes (`KeySummary::to_bytes`).
        match &self.inner {
            Some(inner) => Ok(Some(ctx.encode_child(inner)?)),
            None => Ok(None),
        }
    }
}

/// `expr` with every [`KeySetExpr`] that has an inner test replaced by it: the expression rows
/// are evaluated by, without the summaries.
pub fn strip_key_sets(expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
    use datafusion_common::tree_node::{Transformed, TreeNode};
    expr.transform_up(|expr| {
        Ok(match expr.downcast_ref::<KeySetExpr>() {
            Some(key_set) => match key_set.inner() {
                Some(inner) => Transformed::yes(Arc::clone(inner)),
                None => Transformed::no(expr),
            },
            None => Transformed::no(expr),
        })
    })
    .map(|transformed| transformed.data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expressions::{Column, lit};
    use arrow::array::{Array, ArrayRef, Int64Array};
    use arrow::datatypes::Field;

    fn batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from(vec![
                Some(1),
                Some(5),
                None,
                Some(9),
            ]))],
        )
        .unwrap()
    }

    fn summary(values: Vec<i64>) -> Option<Arc<KeySummary>> {
        let array: ArrayRef = Arc::new(Int64Array::from(values));
        Some(Arc::new(
            KeySummary::try_new(&[array], 16).unwrap().unwrap(),
        ))
    }

    #[test]
    fn rows_are_tested_by_the_inner_test_or_the_summaries() {
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let with_inner = Arc::new(
            KeySetExpr::try_new(
                vec![Arc::clone(&a)],
                vec![summary(vec![5])],
                Some(lit(true)),
            )
            .unwrap(),
        );
        assert_eq!(with_inner.to_string(), "true");
        let result = with_inner.evaluate(&batch()).unwrap();
        assert!(matches!(
            result,
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));

        let alone =
            KeySetExpr::try_new(vec![Arc::clone(&a)], vec![summary(vec![1, 9])], None)
                .unwrap();
        let result = alone.evaluate(&batch()).unwrap().into_array(4).unwrap();
        let result = result.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(true), Some(false), Some(false), Some(true)]
        );
    }

    #[test]
    fn children_round_trip_and_split() {
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let b: Arc<dyn PhysicalExpr> = Arc::new(Column::new("b", 1));
        let expr: Arc<dyn PhysicalExpr> = Arc::new(
            KeySetExpr::try_new(
                vec![Arc::clone(&a), Arc::clone(&b)],
                vec![summary(vec![1]), None],
                Some(lit(true)),
            )
            .unwrap(),
        );
        assert_eq!(expr.children().len(), 3);
        let children = expr.children().into_iter().cloned().collect();
        let rebuilt = Arc::clone(&expr).with_new_children(children).unwrap();
        assert_eq!(&rebuilt, &expr);
        let key_set = expr.downcast_ref::<KeySetExpr>().unwrap();
        let split = key_set.split_per_key();
        assert_eq!(split.len(), 1);
        let only = split[0].downcast_ref::<KeySetExpr>().unwrap();
        assert!(only.inner().is_none());
        assert_eq!(only.keys(), &[a]);
        assert_eq!(strip_key_sets(expr).unwrap().to_string(), "true");
    }
}
