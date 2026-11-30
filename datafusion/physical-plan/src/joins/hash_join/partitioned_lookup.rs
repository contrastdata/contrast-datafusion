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

//! Dynamic filter expression of a partitioned hash join that looks up each probe
//! row in the build side of the partition the row is routed to.

// TODO: DataFusion 56 routes each probe row to its partition in one pass
// (apache/datafusion#26249); drop this module on upgrade.

use std::fmt::Display;
use std::hash::Hash;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, BooleanBufferBuilder, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;
use datafusion_common::hash_utils::create_hashes;
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr_common::physical_expr::{
    DynHash, PhysicalExpr, PhysicalExprRef,
};
use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;

use crate::joins::Map;
use crate::joins::hash_join::build_lookup::BuildLookup;
use crate::joins::hash_join::partitioned_hash_eval::SeededRandomState;

/// What one partition of a partitioned hash join's build side holds, for
/// checking the probe rows routed to it.
#[derive(Clone)]
pub(crate) enum PartitionMembership {
    /// The partition's build side is empty: no probe row routed to it matches.
    Empty,
    /// The partition's build side is unknown, its build having been canceled:
    /// any probe row routed to it may match.
    Unknown,
    /// The partition's build-side keys, which the join lets go once its probe side
    /// is done: from then on any probe row routed to the partition may match.
    Map(Arc<BuildLookup<Map>>),
}

impl PartitionMembership {
    /// Sets the bit in `matched` of each `routed` row whose keys may be in the
    /// partition; `hashes` holds every row's lookup hash if some partition has a
    /// hash table.
    fn mark_contained(
        &self,
        routed: &[u32],
        keys: &[ArrayRef],
        hashes: &[u64],
        gathered: &mut Vec<u64>,
        matched: &mut BooleanBufferBuilder,
    ) -> Result<()> {
        let map = match self {
            Self::Empty => return Ok(()),
            Self::Unknown => None,
            Self::Map(map) => map.get(),
        };
        let Some(map) = map else {
            for &row in routed {
                matched.set_bit(row as usize, true);
            }
            return Ok(());
        };
        let found = match map.as_ref() {
            Map::HashMap(map) => {
                gathered.clear();
                gathered.extend(routed.iter().map(|&row| hashes[row as usize]));
                map.contain_hashes(gathered)
            }
            Map::ArrayMap(map) => {
                let indices = UInt32Array::from(routed.to_vec());
                let routed_keys = keys
                    .iter()
                    .map(|key| take(key.as_ref(), &indices, None))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                map.contain_keys(&routed_keys)?
            }
        };
        for (i, &row) in routed.iter().enumerate() {
            if found.is_valid(i) && found.value(i) {
                matched.set_bit(row as usize, true);
            }
        }
        Ok(())
    }
}

/// Physical expression that checks whether each row's join keys are in the
/// build side of the partition that a partitioned hash join routes the row to.
///
/// It checks the rows of each partition together, hashing each row once to
/// route it and once to look it up. A row with a NULL key does not match; as
/// with [`HashTableLookupExpr`], a row whose keys only share a hash with a
/// build-side key may pass.
///
/// [`HashTableLookupExpr`]: super::HashTableLookupExpr
pub(crate) struct PartitionedLookupExpr {
    /// Columns in the ON clause used to compute the join key for lookups
    on_columns: Vec<PhysicalExprRef>,
    /// Random state of the repartitioning that routes probe rows
    routing: SeededRandomState,
    /// Random state of the build-side hash tables
    lookup: SeededRandomState,
    /// One per partition, in routing order
    partitions: Arc<[PartitionMembership]>,
}

impl PartitionedLookupExpr {
    pub(crate) fn new(
        on_columns: Vec<PhysicalExprRef>,
        routing: SeededRandomState,
        lookup: SeededRandomState,
        partitions: Arc<[PartitionMembership]>,
    ) -> Self {
        Self {
            on_columns,
            routing,
            lookup,
            partitions,
        }
    }
}

impl std::fmt::Debug for PartitionedLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let columns = self
            .on_columns
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "{self}({columns}; {} partitions)", self.partitions.len())
    }
}

impl Hash for PartitionedLookupExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.on_columns.dyn_hash(state);
        self.routing.seed().hash(state);
        self.lookup.seed().hash(state);
        // The build-side tables are compared by identity.
        Arc::as_ptr(&self.partitions).cast::<()>().hash(state);
    }
}

impl PartialEq for PartitionedLookupExpr {
    fn eq(&self, other: &Self) -> bool {
        self.on_columns == other.on_columns
            && self.routing.seed() == other.routing.seed()
            && self.lookup.seed() == other.lookup.seed()
            && Arc::ptr_eq(&self.partitions, &other.partitions)
    }
}

impl Eq for PartitionedLookupExpr {}

impl Display for PartitionedLookupExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "partitioned_hash_lookup")
    }
}

impl PhysicalExpr for PartitionedLookupExpr {
    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.on_columns.iter().collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(PartitionedLookupExpr::new(
            children,
            self.routing.clone(),
            self.lookup.clone(),
            Arc::clone(&self.partitions),
        )))
    }

    fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let rows = batch.num_rows();
        let keys = evaluate_expressions_to_arrays(&self.on_columns, batch)?;
        let mut routing = vec![0; rows];
        create_hashes(&keys, self.routing.random_state(), &mut routing)?;
        let (starts, order) = rows_by_partition(&routing, self.partitions.len());

        let hashes = if self.partitions.iter().any(|p| {
            // A map released after this check lets its rows through without their hashes.
            matches!(p, PartitionMembership::Map(map)
                if map.get().is_some_and(|map| matches!(*map, Map::HashMap(_))))
        }) {
            let mut hashes = vec![0; rows];
            create_hashes(&keys, self.lookup.random_state(), &mut hashes)?;
            hashes
        } else {
            vec![]
        };

        let mut matched = BooleanBufferBuilder::new(rows);
        matched.append_n(rows, false);
        let mut gathered = Vec::new();
        for (p, membership) in self.partitions.iter().enumerate() {
            let routed = &order[starts[p]..starts[p + 1]];
            if !routed.is_empty() {
                membership.mark_contained(
                    routed,
                    &keys,
                    &hashes,
                    &mut gathered,
                    &mut matched,
                )?;
            }
        }

        let mut matched = matched.finish();
        for key in &keys {
            if let Some(nulls) = key.logical_nulls() {
                matched = &matched & nulls.inner();
            }
        }
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::new(
            matched, None,
        ))))
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        _ctx: &datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalExprNode>> {
        use datafusion_proto_models::protobuf;
        use datafusion_proto_models::protobuf::physical_expr_node::ExprType;

        // The build-side tables are runtime state that cannot be serialized; as
        // for `HashTableLookupExpr`, `true` keeps the result correct.
        let value = datafusion_proto_common::ScalarValue {
            value: Some(datafusion_proto_common::scalar_value::Value::BoolValue(
                true,
            )),
        };
        Ok(Some(protobuf::PhysicalExprNode {
            expr_id: None,
            expr_type: Some(ExprType::Literal(value)),
        }))
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "partitioned_hash_lookup")
    }
}

/// The rows routed to each of `partitions` partitions by their `hashes`, in
/// order: the rows of partition `p` are `order[starts[p]..starts[p + 1]]`.
fn rows_by_partition(hashes: &[u64], partitions: usize) -> (Vec<usize>, Vec<u32>) {
    let partition_of = |hash: u64| (hash % partitions as u64) as usize;
    let mut starts = vec![0usize; partitions + 1];
    for &hash in hashes {
        starts[partition_of(hash) + 1] += 1;
    }
    for p in 0..partitions {
        starts[p + 1] += starts[p];
    }
    let mut next = starts.clone();
    let mut order = vec![0u32; hashes.len()];
    for (row, &hash) in hashes.iter().enumerate() {
        let p = partition_of(hash);
        order[next[p]] = row as u32;
        next[p] += 1;
    }
    (starts, order)
}
