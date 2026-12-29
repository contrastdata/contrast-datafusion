// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg_attr(test, allow(clippy::needless_pass_by_value))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/apache/datafusion/19fe44cf2f30cbdd63d4a4f52c74055163c6cc38/docs/logos/standalone_logo/logo_original.svg",
    html_favicon_url = "https://raw.githubusercontent.com/apache/datafusion/19fe44cf2f30cbdd63d4a4f52c74055163c6cc38/docs/logos/standalone_logo/logo_original.svg"
)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// Make sure fast / cheap clones on Arc are explicit:
// https://github.com/apache/datafusion/issues/11143
#![deny(clippy::clone_on_ref_ptr)]

//! Aggregate Function packages for [DataFusion].
//!
//! This crate contains a collection of various aggregate function packages for DataFusion,
//! implemented using the extension API. Users may wish to control which functions
//! are available to control the binary size of their application as well as
//! use dialect specific implementations of functions (e.g. Spark vs Postgres)
//!
//! Each package is implemented as a separate
//! module, activated by a feature flag.
//!
//! [DataFusion]: https://crates.io/crates/datafusion
//!
//! # Available Packages
//! See the list of [modules](#modules) in this crate for available packages.
//!
//! # Using A Package
//! You can register all functions in all packages using the [`register_all`] function.
//!
//! Each package also exports an `expr_fn` submodule to help create [`Expr`]s that invoke
//! functions using a fluent style. For example:
//!
//![`Expr`]: datafusion_expr::Expr
//!
//! # Implementing A New Package
//!
//! To add a new package to this crate, you should follow the model of existing
//! packages. The high level steps are:
//!
//! 1. Create a new module with the appropriate [AggregateUDF] implementations.
//!
//! 2. Use the macros in [`macros`] to create standard entry points.
//!
//! 3. Add a new feature to `Cargo.toml`, with any optional dependencies
//!
//! 4. Use the `make_package!` macro to expose the module when the
//!    feature is enabled.

#[macro_use]
pub mod macros;

pub mod any_value;
pub mod approx_distinct;
pub mod approx_median;
pub mod approx_percentile_cont;
pub mod approx_percentile_cont_with_weight;
pub mod array_agg;
pub mod average;
pub mod bit_and_or_xor;
pub mod bool_and_or;
pub mod correlation;
pub mod count;
pub mod covariance;
pub mod first_last;
pub mod grouping;
pub mod hyperloglog;
pub mod median;
pub mod min_max;
pub mod nth_value;
pub mod percentile_cont;
pub mod regr;
pub mod stddev;
pub mod string_agg;
pub mod sum;
pub mod variance;

pub mod planner;
mod utils;
mod widening_sum;

use crate::approx_percentile_cont::approx_percentile_cont_udaf;
use crate::approx_percentile_cont_with_weight::approx_percentile_cont_with_weight_udaf;
use datafusion_common::Result;
use datafusion_execution::FunctionRegistry;
use datafusion_expr::AggregateUDF;
use log::debug;
use std::sync::Arc;

/// Fluent-style API for creating `Expr`s
pub mod expr_fn {
    pub use super::any_value::any_value;
    pub use super::approx_distinct::approx_distinct;
    pub use super::approx_median::approx_median;
    pub use super::approx_percentile_cont::approx_percentile_cont;
    pub use super::approx_percentile_cont_with_weight::approx_percentile_cont_with_weight;
    pub use super::array_agg::array_agg;
    pub use super::average::avg;
    pub use super::average::avg_distinct;
    pub use super::bit_and_or_xor::bit_and;
    pub use super::bit_and_or_xor::bit_or;
    pub use super::bit_and_or_xor::bit_xor;
    pub use super::bool_and_or::bool_and;
    pub use super::bool_and_or::bool_or;
    pub use super::correlation::corr;
    pub use super::count::count;
    pub use super::count::count_distinct;
    pub use super::covariance::covar_pop;
    pub use super::covariance::covar_samp;
    pub use super::first_last::first_value;
    pub use super::first_last::last_value;
    pub use super::grouping::grouping;
    pub use super::median::median;
    pub use super::min_max::max;
    pub use super::min_max::min;
    pub use super::nth_value::nth_value;
    pub use super::percentile_cont::percentile_cont;
    pub use super::regr::regr_avgx;
    pub use super::regr::regr_avgy;
    pub use super::regr::regr_count;
    pub use super::regr::regr_intercept;
    pub use super::regr::regr_r2;
    pub use super::regr::regr_slope;
    pub use super::regr::regr_sxx;
    pub use super::regr::regr_sxy;
    pub use super::regr::regr_syy;
    pub use super::stddev::stddev;
    pub use super::stddev::stddev_pop;
    pub use super::sum::sum;
    pub use super::sum::sum_distinct;
    pub use super::variance::var_pop;
    pub use super::variance::var_sample;
}

/// Returns all default aggregate functions
pub fn all_default_aggregate_functions() -> Vec<Arc<AggregateUDF>> {
    vec![
        any_value::any_value_udaf(),
        array_agg::array_agg_udaf(),
        first_last::first_value_udaf(),
        first_last::last_value_udaf(),
        covariance::covar_samp_udaf(),
        covariance::covar_pop_udaf(),
        correlation::corr_udaf(),
        sum::sum_udaf(),
        min_max::max_udaf(),
        min_max::min_udaf(),
        median::median_udaf(),
        count::count_udaf(),
        regr::regr_slope_udaf(),
        regr::regr_intercept_udaf(),
        regr::regr_count_udaf(),
        regr::regr_r2_udaf(),
        regr::regr_avgx_udaf(),
        regr::regr_avgy_udaf(),
        regr::regr_sxx_udaf(),
        regr::regr_syy_udaf(),
        regr::regr_sxy_udaf(),
        variance::var_samp_udaf(),
        variance::var_pop_udaf(),
        stddev::stddev_udaf(),
        stddev::stddev_pop_udaf(),
        approx_median::approx_median_udaf(),
        approx_distinct::approx_distinct_udaf(),
        approx_percentile_cont_udaf(),
        approx_percentile_cont_with_weight_udaf(),
        percentile_cont::percentile_cont_udaf(),
        string_agg::string_agg_udaf(),
        bit_and_or_xor::bit_and_udaf(),
        bit_and_or_xor::bit_or_udaf(),
        bit_and_or_xor::bit_xor_udaf(),
        bool_and_or::bool_and_udaf(),
        bool_and_or::bool_or_udaf(),
        average::avg_udaf(),
        grouping::grouping_udaf(),
        nth_value::nth_value_udaf(),
    ]
}

/// Registers all enabled packages with a [`FunctionRegistry`]
pub fn register_all(registry: &mut dyn FunctionRegistry) -> Result<()> {
    let functions: Vec<Arc<AggregateUDF>> = all_default_aggregate_functions();

    functions.into_iter().try_for_each(|udf| {
        let existing_udaf = registry.register_udaf(udf)?;
        if let Some(existing_udaf) = existing_udaf {
            debug!("Overwrite existing UDAF: {}", existing_udaf.name());
        }
        Ok(()) as Result<()>
    })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::all_default_aggregate_functions;
    use crate::approx_distinct::approx_distinct_udaf;
    use crate::count::count_udaf;
    use crate::regr::{regr_count_udaf, regr_slope_udaf};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::Result;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::{Column, lit};
    use datafusion_physical_expr_common::fingerprint::Fingerprinter;
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
    use std::collections::HashSet;
    use std::sync::Arc;

    #[test]
    fn every_function_is_told_to_follow_from_its_rows_or_not() {
        let columns = [
            ("i", DataType::Int64),
            ("f", DataType::Float64),
            ("d", DataType::Decimal128(10, 2)),
            ("s", DataType::Utf8),
            ("b", DataType::Boolean),
        ];
        let fields = columns
            .iter()
            .map(|(name, data_type)| Field::new(*name, data_type.clone(), true));
        let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        let column = |name: &str| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(name, schema.index_of(name).unwrap()))
        };
        // Each function over the columns named, or with `.` a number or
        // with `,` a separator, and whether its value follows from the bag
        // of its rows: if not, it is one of several valid results.
        let functions: &[(&str, &[&str], bool)] = &[
            // The value of whichever row comes first.
            ("any_value", &["i"], false),
            ("first_value", &["i"], false),
            ("last_value", &["i"], false),
            ("nth_value", &["i", "."], false),
            // Values in the order of their rows.
            ("array_agg", &["i"], false),
            ("string_agg", &["s", ","], false),
            // Sums that wrap, in whatever order.
            ("sum", &["i"], true),
            ("sum", &["d"], true),
            ("sum", &["f"], false),
            // A sum of decimals over their count, which says since DataFusion
            // 56 that the order of its rows leaves it indifferent.
            ("avg", &["d"], true),
            // An average of integers is one of floating-point numbers.
            ("avg", &["i"], false),
            ("avg", &["f"], false),
            ("count", &["i"], true),
            ("count", &["f"], true),
            ("grouping", &["i"], true),
            // Preserve the existing float kernels, including NaN and signed-zero behavior.
            ("min", &["i"], true),
            ("min", &["s"], true),
            ("min", &["f"], false),
            ("max", &["i"], true),
            ("max", &["d"], true),
            ("max", &["f"], false),
            ("median", &["i"], false),
            ("median", &["f"], false),
            // A function that keeps the ORDER BY of its call, which tells
            // the direction in which the rank is read.
            ("percentile_cont", &["i", "."], true),
            ("percentile_cont", &["f", "."], true),
            ("bit_and", &["i"], true),
            ("bit_or", &["i"], true),
            ("bit_xor", &["i"], true),
            ("bool_and", &["b"], true),
            ("bool_or", &["b"], true),
            // A sketch whose registers are the greatest of what each value
            // hashes to, under a seed that does not change.
            ("approx_distinct", &["i"], true),
            ("approx_distinct", &["s"], true),
            // Digests that depend on the order their values are added in.
            ("approx_median", &["i"], false),
            ("approx_percentile_cont", &["i", "."], false),
            (
                "approx_percentile_cont_with_weight",
                &["i", "i", "."],
                false,
            ),
            // Statistics in floating-point numbers.
            ("var", &["f"], false),
            ("var_pop", &["f"], false),
            ("stddev", &["f"], false),
            ("stddev_pop", &["f"], false),
            ("covar_samp", &["f", "f"], false),
            ("covar_pop", &["f", "f"], false),
            ("corr", &["f", "f"], false),
            ("regr_slope", &["f", "f"], false),
            ("regr_intercept", &["f", "f"], false),
            ("regr_count", &["f", "f"], false),
            ("regr_r2", &["f", "f"], false),
            ("regr_avgx", &["f", "f"], false),
            ("regr_avgy", &["f", "f"], false),
            ("regr_sxx", &["f", "f"], false),
            ("regr_syy", &["f", "f"], false),
            ("regr_sxy", &["f", "f"], false),
        ];
        let all = all_default_aggregate_functions();
        for (name, over, exact) in functions {
            let function = all.iter().find(|function| function.name() == *name);
            let function = function.unwrap_or_else(|| panic!("no function {name}"));
            let args = over.iter().map(|arg| match *arg {
                "." => lit(0.5),
                "," => lit(","),
                name => column(name),
            });
            let aggregate =
                AggregateExprBuilder::new(Arc::clone(function), args.collect())
                    .schema(Arc::clone(&schema))
                    .alias("x")
                    .build()
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            let follows = aggregate.fingerprint(&mut Fingerprinter::part());
            assert_eq!(follows.as_ref(), Ok(exact), "{name}({over:?})");
        }
        // No function is left to be told by a default.
        let told = functions
            .iter()
            .map(|(name, ..)| *name)
            .collect::<HashSet<_>>();
        let all = all.iter().map(|function| function.name());
        assert_eq!(told, all.collect::<HashSet<_>>());
    }

    #[test]
    fn test_no_duplicate_name() -> Result<()> {
        let mut names = HashSet::new();
        for func in all_default_aggregate_functions() {
            assert!(
                names.insert(func.name().to_string().to_lowercase()),
                "duplicate function name: {}",
                func.name()
            );
            for alias in func.aliases() {
                assert!(
                    names.insert(alias.to_string().to_lowercase()),
                    "duplicate function name: {alias}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[expect(deprecated)]
    fn test_is_nullable_matches_return_field() -> Result<()> {
        let int64 = Arc::new(Field::new("a", DataType::Int64, true));
        let float64 = Arc::new(Field::new("a", DataType::Float64, true));
        let cases = [
            (count_udaf(), vec![Arc::clone(&int64)]),
            (approx_distinct_udaf(), vec![Arc::clone(&int64)]),
            (
                regr_count_udaf(),
                vec![Arc::clone(&float64), Arc::clone(&float64)],
            ),
            (
                regr_slope_udaf(),
                vec![Arc::clone(&float64), Arc::clone(&float64)],
            ),
        ];
        for (udaf, arg_fields) in cases {
            let field = udaf.return_field(&arg_fields)?;
            assert_eq!(
                udaf.is_nullable(),
                field.is_nullable(),
                "is_nullable and return_field disagree for {}",
                udaf.name()
            );
        }
        Ok(())
    }
}
