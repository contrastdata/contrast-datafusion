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

use datafusion_expr::AggregateUDF;
use std::sync::Arc;

pub mod avg;
pub mod collect;
pub mod try_sum;

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((avg, "Returns the average value of a given column", arg1));
    export_functions!((
        try_sum,
        "Returns the sum of values for a column, or NULL if overflow occurs",
        arg1
    ));
    export_functions!((
        collect_list,
        "Returns a list created from the values in a column",
        arg1
    ));
    export_functions!((
        collect_set,
        "Returns a set created from the values in a column",
        arg1
    ));
}

// TODO: try use something like datafusion_functions_aggregate::create_func!()
pub fn avg() -> Arc<AggregateUDF> {
    Arc::new(AggregateUDF::new_from_impl(avg::SparkAvg::new()))
}
pub fn try_sum() -> Arc<AggregateUDF> {
    Arc::new(AggregateUDF::new_from_impl(try_sum::SparkTrySum::new()))
}
pub fn collect_list() -> Arc<AggregateUDF> {
    Arc::new(AggregateUDF::new_from_impl(collect::SparkCollectList::new()))
}
pub fn collect_set() -> Arc<AggregateUDF> {
    Arc::new(AggregateUDF::new_from_impl(collect::SparkCollectSet::new()))
}

pub fn functions() -> Vec<Arc<AggregateUDF>> {
    vec![avg(), try_sum(), collect_list(), collect_set()]
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::HashSet;

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr_common::fingerprint::Fingerprinter;

    #[test]
    fn every_function_is_told_to_follow_from_its_rows_or_not() {
        let columns = [
            ("i", DataType::Int64),
            ("f", DataType::Float64),
            ("d", DataType::Decimal128(10, 2)),
        ];
        let fields = columns
            .iter()
            .map(|(name, data_type)| Field::new(*name, data_type.clone(), true));
        let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        // Each function over the column named, and whether its value
        // follows from the bag of its rows: if not, it is one of several
        // valid results.
        let functions: &[(&str, &str, bool)] = &[
            // An average of floating-point numbers.
            ("avg", "f", false),
            // A sum that is null once it overflows on the way, which it
            // does or not by the order of what it adds: of the greatest
            // integer, one and minus one, say.
            ("try_sum", "i", false),
            ("try_sum", "d", false),
            ("try_sum", "f", false),
            // Values in the order of their rows, with or without repeats.
            ("collect_list", "i", false),
            ("collect_set", "i", false),
        ];
        let all = super::functions();
        for (name, arg, exact) in functions {
            let function = all.iter().find(|function| function.name() == *name);
            let function = function.unwrap_or_else(|| panic!("no function {name}"));
            let arg = Arc::new(Column::new(arg, schema.index_of(arg).unwrap()));
            let aggregate = AggregateExprBuilder::new(Arc::clone(function), vec![arg])
                .schema(Arc::clone(&schema))
                .alias("x")
                .build()
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let follows = aggregate.fingerprint(&mut Fingerprinter::part());
            assert_eq!(follows.as_ref(), Ok(exact), "{name}");
        }
        // No function is left to be told by a default.
        let told = functions
            .iter()
            .map(|(name, ..)| *name)
            .collect::<HashSet<_>>();
        let all = all.iter().map(|function| function.name());
        assert_eq!(told, all.collect::<HashSet<_>>());
    }
}
