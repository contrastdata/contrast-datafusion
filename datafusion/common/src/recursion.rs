// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The limits of a recursive query.

use std::fmt::{Display, Formatter};

use crate::Result;
use crate::error::_exec_err;

/// How far a recursive query may go before it fails, so that one whose
/// recursion never ends does not run forever. The default has no limits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RecursionLimits {
    /// The most levels that may return rows. The static term is the first
    /// level and each run of the recursive term is one more, so the recursive
    /// term runs at most this many times, and must return nothing on the last.
    pub levels: Option<usize>,
    /// The number of rows at which the query fails. It does not apply to a
    /// query that is read up to a number of rows (`LIMIT`).
    pub rows: Option<usize>,
}

impl RecursionLimits {
    /// Fails if `level` (0 for the static term) may not return rows.
    pub fn check_level(&self, level: usize) -> Result<()> {
        match self.levels {
            Some(limit) if level >= limit => _exec_err!(
                "[RECURSION_LEVEL_LIMIT_EXCEEDED] Recursion level limit {limit} reached but query has not exhausted, try increasing it like 'WITH RECURSIVE t(col) MAX RECURSION LEVEL 200'."
            ),
            _ => Ok(()),
        }
    }

    /// Fails if a query may not return `rows` rows.
    pub fn check_rows(&self, rows: usize) -> Result<()> {
        match self.rows {
            Some(limit) if rows >= limit => _exec_err!(
                "[RECURSION_ROW_LIMIT_EXCEEDED] Recursion row limit {limit} reached but query has not exhausted, try setting a larger LIMIT value when querying the CTE relation."
            ),
            _ => Ok(()),
        }
    }
}

/// Writes each limit that is set as `, max_levels=100`, to follow the other
/// fields of a plan node.
impl Display for RecursionLimits {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if let Some(levels) = self.levels {
            write!(f, ", max_levels={levels}")?;
        }
        if let Some(rows) = self.rows {
            write!(f, ", max_rows={rows}")?;
        }
        Ok(())
    }
}
