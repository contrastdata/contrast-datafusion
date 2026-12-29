// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Fingerprints of expressions and plans: digests that two of them share only
//! if they compute the same values from the same data, so that what one
//! computed can stand in for what the other would.
//!
//! A fingerprint is built from explicit rules. An expression or a plan node
//! without a rule has none, and neither has anything that contains it: a rule
//! that leaves a parameter out returns the rows of another query, which no
//! test of the query itself would catch.

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::physical_expr::PhysicalExpr;
use crate::sort_expr::PhysicalSortExpr;

use arrow::datatypes::Schema;
use datafusion_common::ScalarValue;

/// The digest of an expression or of a plan with the data it reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Fingerprint([u8; 16]);

impl Fingerprint {
    /// The fingerprint whose bytes these are, as [`Self::as_bytes`] returned
    /// them.
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// The bytes of the fingerprint.
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

impl fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fingerprint({self})")
    }
}

/// Why an expression or a plan has no fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoFingerprint(String);

impl NoFingerprint {
    /// No fingerprint, for `reason`.
    pub fn new(reason: impl Into<String>) -> Self {
        Self(reason.into())
    }

    /// No fingerprint for want of a rule for `T`.
    pub fn no_rule<T: ?Sized>() -> Self {
        Self(format!("no rule for {}", std::any::type_name::<T>()))
    }

    /// The reason.
    pub fn reason(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NoFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a plan node's rule says of its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeFingerprint {
    /// The node's rows follow from its inputs' rows and from what the rule
    /// wrote.
    Deterministic,
    /// The node returns one of several results that are all valid, such as
    /// the rows of a limit over rows in no order: one run's rows can stand in
    /// for another's only where a single copy of them feeds the whole query.
    AnyValid,
    /// The node passes on the rows of its only input and changes only how
    /// they are laid out, in partitions and batches: it has its input's
    /// fingerprint, and what the rule wrote does not count.
    Transparent,
    /// The node returns the states of an aggregation that a node above it
    /// finishes. How the states are split into rows changes from one run to
    /// the next, so that its rows stand in for those of no other run: only
    /// the rows of the node that finishes the aggregation
    /// ([`NodeFingerprint::Finishing`]) follow from the rows that went in.
    Partial,
    /// The node finishes the aggregation whose states its input returns
    /// ([`NodeFingerprint::Partial`]). Its rows follow from the rows that
    /// went into the states, or with `any_valid` are one of several valid
    /// results, as with [`NodeFingerprint::AnyValid`].
    Finishing { any_valid: bool },
}

/// Collects what a fingerprint covers; every value written is delimited, so
/// that two sequences of values give the same fingerprint only if they are the
/// same sequence.
pub struct Fingerprinter {
    hasher: blake3::Hasher,
    /// The dynamic filters written so far, by expression id, in the order
    /// they were first written.
    dynamic: Vec<u64>,
    /// The dynamic filters that what is being written fills, by expression
    /// id.
    produced: Vec<u64>,
    /// The dynamic filters that what is being written fills for the plan
    /// node that reads its rows, by expression id.
    fed: Vec<u64>,
    /// Whether what is being written returns states of which the node that
    /// finishes them makes one of several valid results.
    any_valid_states: bool,
    /// Whether what is being written returns its rows in no order that it
    /// keeps.
    no_order: bool,
    /// Whether what is being written reads a value that is not known yet.
    pending: bool,
    /// Whether what is being written returns states that are groups alone.
    repeated_groups: bool,
    /// Whether what is being written makes its rows of single rows of its
    /// inputs.
    maps_rows: bool,
    /// The inputs of what is being written of which it reads which rows they
    /// hold, not how many times.
    repeats_ignored: Vec<usize>,
}

impl Fingerprinter {
    /// A fingerprinter whose fingerprints differ from those under another
    /// `salt`: the salt stands for what changes results without being part
    /// of a plan, such as the options of the session that planned it.
    pub fn new(salt: &Fingerprint) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(salt.as_bytes());
        Self {
            hasher,
            dynamic: vec![],
            produced: vec![],
            fed: vec![],
            any_valid_states: false,
            no_order: false,
            pending: false,
            repeated_groups: false,
            maps_rows: false,
            repeats_ignored: vec![],
        }
    }

    /// A fingerprinter for a part of what another writes, which the other
    /// writes the fingerprint of: a part has no salt of its own.
    pub fn part() -> Self {
        Self {
            hasher: blake3::Hasher::new(),
            dynamic: vec![],
            produced: vec![],
            fed: vec![],
            any_valid_states: false,
            no_order: false,
            pending: false,
            repeated_groups: false,
            maps_rows: false,
            repeats_ignored: vec![],
        }
    }

    pub fn write_u8(&mut self, value: u8) {
        self.hasher.update(&[value]);
    }

    pub fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    pub fn write_u64(&mut self, value: u64) {
        self.hasher.update(&value.to_le_bytes());
    }

    pub fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_usize(bytes.len());
        self.hasher.update(bytes);
    }

    pub fn write_str(&mut self, value: &str) {
        self.write_bytes(value.as_bytes());
    }

    pub fn write_fingerprint(&mut self, value: &Fingerprint) {
        self.hasher.update(value.as_bytes());
    }

    /// Writes `value` by its [`Hash`]. Only for plain data whose `Hash`
    /// feeds everything its equality compares: an implementation that leaves
    /// a field out, as it may, gives two different values one fingerprint.
    pub fn write_hash<T: Hash + ?Sized>(&mut self, value: &T) {
        struct Bytes(blake3::Hasher);

        impl Hasher for Bytes {
            fn finish(&self) -> u64 {
                0
            }

            fn write(&mut self, bytes: &[u8]) {
                self.0.update(bytes);
            }
        }

        // A digest of its own delimits whatever the value feeds.
        let mut bytes = Bytes(blake3::Hasher::new());
        value.hash(&mut bytes);
        self.hasher.update(bytes.0.finalize().as_bytes());
    }

    /// Writes `value` with its type, if it is not a nested value.
    pub fn write_scalar(&mut self, value: &ScalarValue) -> Result<(), NoFingerprint> {
        let data_type = value.data_type();
        // The hash of a nested value is that of its rows' 64-bit hashes.
        if data_type.is_nested() {
            return Err(NoFingerprint::new(format!(
                "no rule for a value of type {data_type}"
            )));
        }
        // The type tells apart what the value's hash does not, such as the
        // time zones of two timestamps.
        self.write_hash(&data_type);
        self.write_hash(value);
        Ok(())
    }

    /// Writes `schema`: its fields in their order, each with its name, type,
    /// nullability and metadata, and the metadata of the schema.
    pub fn write_schema(&mut self, schema: &Schema) {
        self.write_hash(schema);
    }

    /// Writes `expr` with the expressions it is made of, if each has a rule
    /// and none is volatile.
    pub fn write_expr(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Result<(), NoFingerprint> {
        if expr.is_volatile_node() {
            return Err(NoFingerprint::new(format!("{expr} is volatile")));
        }
        // Two kinds of expression never share a fingerprint, whatever their
        // rules write.
        self.write_hash(&(expr.as_ref() as &dyn Any).type_id());
        expr.fingerprint(self)?;
        let children = expr.children();
        self.write_usize(children.len());
        children
            .into_iter()
            .try_for_each(|child| self.write_expr(child))
    }

    /// Writes `exprs`, each with its options.
    pub fn write_sort_exprs<'a>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a PhysicalSortExpr>,
    ) -> Result<(), NoFingerprint> {
        let mut count = 0;
        for sort in exprs {
            self.write_bool(true);
            self.write_expr(&sort.expr)?;
            self.write_bool(sort.options.descending);
            self.write_bool(sort.options.nulls_first);
            count += 1;
        }
        self.write_bool(false);
        self.write_usize(count);
        Ok(())
    }

    /// Writes the dynamic filter with this expression id, as its position
    /// among the dynamic filters written so far: what the filter holds
    /// changes as the plan runs, and its id from one plan to the next, while
    /// where the plan uses it and which node produces it do not.
    ///
    /// Whatever a node fills while the plan runs for another node to read is
    /// written this way, and the ids of each kind have a range of their own,
    /// so that no two kinds share an id within a plan:
    ///
    /// - a dynamic filter expression has the id it was made with, which
    ///   counts up from zero in the process that made it;
    /// - the result of a scalar subquery has the highest bit set (bit 63)
    ///   over the address of the place that holds it;
    /// - what a user of this crate fills, such as a filter that one process
    ///   builds for another, has bit 62 set and bit 63 clear.
    pub fn write_dynamic(&mut self, expression_id: u64) {
        let position = match self.dynamic.iter().position(|id| *id == expression_id) {
            Some(position) => position,
            None => {
                self.dynamic.push(expression_id);
                self.dynamic.len() - 1
            }
        };
        self.write_usize(position);
    }

    /// The dynamic filters written so far, by expression id, in the order
    /// they were first written.
    pub fn dynamic(&self) -> &[u64] {
        &self.dynamic
    }

    /// Records that the plan node being written fills the dynamic filter with
    /// this expression id. What is written for it is where the plan reads it,
    /// once the inputs of the node are known.
    pub fn produce_dynamic(&mut self, expression_id: u64) {
        if !self.produced.contains(&expression_id) {
            self.produced.push(expression_id);
        }
    }

    /// The dynamic filters that the plan node being written fills, by
    /// expression id.
    pub fn produced(&self) -> &[u64] {
        &self.produced
    }

    /// Records that the plan node being written fills the dynamic filter with
    /// this expression id with the rows it passes on, for the node that reads
    /// them: a node on the build side of a join, say, which collects the keys
    /// that the probe side of the join is read by. The filter counts as one
    /// that the node which reads the rows fills.
    pub fn feed_dynamic(&mut self, expression_id: u64) {
        if !self.fed.contains(&expression_id) {
            self.fed.push(expression_id);
        }
    }

    /// The dynamic filters that the plan node being written fills for the
    /// node that reads its rows, by expression id.
    pub fn fed(&self) -> &[u64] {
        &self.fed
    }

    /// Records that the plan node being written returns the states of an
    /// aggregation of which the node that finishes it makes one of several
    /// valid results, whatever that node says of itself: states cut short by
    /// a limit, say, which hold some of the groups.
    pub fn any_valid_states(&mut self) {
        self.any_valid_states = true;
    }

    /// Whether the plan node being written said that it returns such states.
    pub fn has_any_valid_states(&self) -> bool {
        self.any_valid_states
    }

    /// Records that the plan node being written returns its rows in no order
    /// that it keeps from one run to the next, whatever order it says they
    /// have: a scan that reads its files as it comes to them, say. A node
    /// above it that returns the first of its rows returns them in no order.
    pub fn no_order(&mut self) {
        self.no_order = true;
    }

    /// Whether the plan node being written said that it keeps no order.
    pub fn has_no_order(&self) -> bool {
        self.no_order
    }

    /// Records that what is being written reads a value that is not known
    /// yet, and is written by where it is read in its place: the result of a
    /// scalar subquery that has not returned. Once the value is known, what
    /// reads it is written by the value, and has another fingerprint.
    pub fn pending(&mut self) {
        self.pending = true;
    }

    /// Whether what is being written reads a value that is not known yet.
    pub fn is_pending(&self) -> bool {
        self.pending
    }

    /// Records that the states that the plan node being written returns are
    /// the groups alone, of an aggregation that computes no aggregates: which
    /// groups there are follows from the rows that went in, and only how many
    /// times each is returned changes from one run to the next. A node that
    /// [ignores](Self::ignore_repeats) that finishes them as well.
    pub fn repeated_groups(&mut self) {
        self.repeated_groups = true;
    }

    /// Whether the plan node being written said that its states are groups
    /// alone.
    pub fn has_repeated_groups(&self) -> bool {
        self.repeated_groups
    }

    /// Records that the plan node being written makes each of its rows of one
    /// row of its input, or of one of each, as a filter, a projection and a
    /// join do: if its inputs hold the same rows as in another run, some of
    /// them another number of times, so does its result.
    pub fn maps_rows(&mut self) {
        self.maps_rows = true;
    }

    /// Whether the plan node being written said that it maps single rows.
    pub fn has_maps_rows(&self) -> bool {
        self.maps_rows
    }

    /// Records that the rows of the plan node being written do not depend on
    /// how many times its input at `input` holds a row, only on which rows it
    /// holds: the side of a semi join that filters the other, say.
    pub fn ignore_repeats(&mut self, input: usize) {
        self.repeats_ignored.push(input);
    }

    /// Whether the plan node being written said that it ignores how many
    /// times its input at `input` holds a row.
    pub fn ignores_repeats(&self, input: usize) -> bool {
        self.repeats_ignored.contains(&input)
    }

    /// The fingerprint of everything written.
    pub fn finish(self) -> Fingerprint {
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&self.hasher.finalize().as_bytes()[..16]);
        Fingerprint(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn salt() -> Fingerprint {
        Fingerprint::from_bytes([7; 16])
    }

    fn of(write: impl FnOnce(&mut Fingerprinter)) -> Fingerprint {
        let mut state = Fingerprinter::new(&salt());
        write(&mut state);
        state.finish()
    }

    #[test]
    fn the_same_values_give_the_same_fingerprint() {
        let write = |state: &mut Fingerprinter| {
            state.write_str("a");
            state.write_u64(1);
            state.write_hash(&(1u8, "b"));
        };
        assert_eq!(of(write), of(write));
        assert_eq!(of(write).to_string().len(), 32);
    }

    #[test]
    fn values_are_delimited() {
        let joined = of(|state| state.write_str("ab"));
        let split = of(|state| {
            state.write_str("a");
            state.write_str("b");
        });
        assert_ne!(joined, split);
        let hashed = of(|state| state.write_hash("ab"));
        let hashed_split = of(|state| {
            state.write_hash("a");
            state.write_hash("b");
        });
        assert_ne!(hashed, hashed_split);
    }

    #[test]
    fn the_salt_changes_every_fingerprint() {
        let other = Fingerprinter::new(&Fingerprint::from_bytes([8; 16])).finish();
        assert_ne!(of(|_| {}), other);
    }

    #[test]
    fn dynamic_filters_are_written_by_position() {
        let first = of(|state| {
            state.write_dynamic(40);
            state.write_dynamic(41);
            state.write_dynamic(40);
        });
        let renamed = of(|state| {
            state.write_dynamic(7);
            state.write_dynamic(3);
            state.write_dynamic(7);
        });
        assert_eq!(first, renamed);
        let rewired = of(|state| {
            state.write_dynamic(7);
            state.write_dynamic(3);
            state.write_dynamic(3);
        });
        assert_ne!(first, rewired);
    }
}
