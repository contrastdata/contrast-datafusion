// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_physical_expr_common::fingerprint::{Fingerprinter, NoFingerprint};
use parking_lot::{Mutex, RwLock};
use std::sync::Weak;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{fmt::Display, hash::Hash, sync::Arc};
use tokio::sync::watch;

use crate::PhysicalExpr;
use arrow::datatypes::{DataType, Schema};
#[cfg(feature = "proto")]
use datafusion_common::internal_datafusion_err;
use datafusion_common::{
    Result, internal_err,
    tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
};

use crate::expressions::lit;
use datafusion_expr::ColumnarValue;
use datafusion_expr_common::dyn_eq::DynHash;

mod renewal;
mod tracker;
pub use renewal::FilterRenewal;
pub use tracker::{DynamicFilterTracker, DynamicFilterTracking};

/// Per-generation cache of the remapped current expression for
/// [`DynamicFilterPhysicalExpr::current`]. See the field docs there.
type CurrentExprCache = Arc<RwLock<Option<(u64, Arc<dyn PhysicalExpr>)>>>;

/// The caches of a filter and of the filters derived from it, which
/// [`DynamicFilterPhysicalExpr::update`] clears of the expression it replaces.
type DerivedCaches = Arc<Mutex<Vec<Weak<RwLock<Option<(u64, Arc<dyn PhysicalExpr>)>>>>>>;

/// A new cache, among `caches`.
fn new_cache(caches: &DerivedCaches) -> CurrentExprCache {
    let cache: CurrentExprCache = Arc::new(RwLock::new(None));
    let mut caches = caches.lock();
    // Forget dropped caches only when the list would grow: the partitions of a
    // scan derive a filter for each file they open, at once, and each would
    // otherwise walk every cache derived before it while holding the lock.
    if caches.len() == caches.capacity() {
        caches.retain(|cache| cache.strong_count() > 0);
    }
    caches.push(Arc::downgrade(&cache));
    cache
}

/// State of a dynamic filter, tracking both updates and completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterState {
    /// Filter is in progress and may receive more updates.
    InProgress { generation: u64 },
    /// Filter is complete and will not receive further updates.
    Complete { generation: u64 },
}

impl FilterState {
    fn generation(&self) -> u64 {
        match self {
            FilterState::InProgress { generation }
            | FilterState::Complete { generation } => *generation,
        }
    }
}

/// A dynamic [`PhysicalExpr`] that can be updated by anyone with a reference to it.
///
/// Any `ExecutionPlan` that uses this expression and holds a reference to it internally should probably also
/// implement `ExecutionPlan::reset_state` to remain compatible with recursive queries and other situations where
/// the same `ExecutionPlan` is reused with different data.
///
/// For more background, please also see the [Dynamic Filters: Passing Information Between Operators During Execution for 25x Faster Queries blog]
///
/// [Dynamic Filters: Passing Information Between Operators During Execution for 25x Faster Queries blog]: https://datafusion.apache.org/blog/2025/09/10/dynamic-filters
pub struct DynamicFilterPhysicalExpr {
    /// The original children of this PhysicalExpr, if any.
    /// This is necessary because the dynamic filter may be initialized with a placeholder (e.g. `lit(true)`)
    /// and later remapped to the actual expressions that are being filtered.
    /// But we need to know the children (e.g. columns referenced in the expression) ahead of time to evaluate the expression correctly.
    children: Vec<Arc<dyn PhysicalExpr>>,
    /// If any of the children were remapped / modified (e.g. to adjust for projections) we need to keep track of the new children
    /// so that when we update `current()` in subsequent iterations we can re-apply the replacements.
    remapped_children: Option<Vec<Arc<dyn PhysicalExpr>>>,
    /// Cache of the last (generation, remapped-expression) pair returned by
    /// [`Self::current`]. `current()` is hot on the per-batch RowFilter path;
    /// when the inner generation hasn't changed (common — updates fire once
    /// per HashJoin build or once per TopK threshold refresh, but `evaluate`
    /// is called per batch), the cache serves the remapped expression
    /// without re-running the tree walk in
    /// [`Self::remap_children`]. Invalidated by the generation bump in
    /// `update()` or `update_from()`, and populated with `None` on
    /// `with_new_children` (each derived filter owns its own cache).
    current_cache: CurrentExprCache,
    /// The caches of this filter and of every filter derived from it.
    caches: DerivedCaches,
    /// The source of dynamic filters.
    inner: Arc<RwLock<Inner>>,
    /// The generation of `inner`, written with it, which every scan's batch
    /// reads to tell whether the filter changed: reading it through the lock
    /// had the partitions of a scan contend for the lock's cache line.
    generation: Arc<AtomicU64>,
    /// Broadcasts filter state (updates and completion) to all waiters.
    state_watch: watch::Sender<FilterState>,
    /// For testing purposes track the data type and nullability to make sure they don't change.
    /// If they do, there's a bug in the implementation.
    /// But this can have overhead in production, so it's only included in our tests.
    data_type: Arc<RwLock<Option<DataType>>>,
    nullable: Arc<RwLock<Option<bool>>>,
}

impl std::fmt::Debug for DynamicFilterPhysicalExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Manual impl deliberately omits `current_cache`: it is a pure
        // optimization artifact whose contents depend on whether
        // `current()` has been called, and roundtrip tests (e.g. in
        // `datafusion-proto`) compare `format!("{:?}", ..)` output.
        f.debug_struct("DynamicFilterPhysicalExpr")
            .field("children", &self.children)
            .field("remapped_children", &self.remapped_children)
            .field("inner", &self.inner)
            .field("state_watch", &self.state_watch)
            .field("data_type", &self.data_type)
            .field("nullable", &self.nullable)
            .finish()
    }
}

/// Atomic internal state of a [`DynamicFilterPhysicalExpr`].
///
/// `expression_id` lives here because it identifies the actual filter expression `expr`.
/// Derived `DynamicFilterPhysicalExpr`s (e.g. via [`PhysicalExpr::with_new_children`]) are
/// the same logical filter and must report the same `expression_id`.
#[derive(Clone, Debug)]
struct Inner {
    /// A unique identifier for the expression.
    expression_id: u64,
    /// A counter that gets incremented every time the expression is updated so that we can track changes cheaply.
    /// This is used for [`PhysicalExpr::snapshot_generation`] to have a cheap check for changes.
    generation: u64,
    expr: Arc<dyn PhysicalExpr>,
    /// Flag for quick synchronous check if filter is complete.
    /// This is redundant with the watch channel state, but allows us to return immediately
    /// from `wait_complete()` without subscribing if already complete.
    is_complete: bool,
    /// What the filter's producer computes its bounds from, as
    /// [`DynamicFilterPhysicalExpr::condition_salt`] describes.
    condition_salt: Option<u64>,
    /// How many rows fill the producing TopK, when known.
    topk_fetch: Option<std::num::NonZeroUsize>,
}

impl Inner {
    fn new(expr: Arc<dyn PhysicalExpr>) -> Self {
        Self {
            expression_id: EXPR_ID_SOURCE.next(),
            // Start with generation 1 which gives us a different result for [`PhysicalExpr::generation`] than the default 0.
            // This is not currently used anywhere but it seems useful to have this simple distinction.
            generation: 1,
            expr,
            is_complete: false,
            condition_salt: None,
            topk_fetch: None,
        }
    }

    /// Clone the inner expression.
    fn expr(&self) -> &Arc<dyn PhysicalExpr> {
        &self.expr
    }

    fn state(&self) -> FilterState {
        if self.is_complete {
            FilterState::Complete {
                generation: self.generation,
            }
        } else {
            FilterState::InProgress {
                generation: self.generation,
            }
        }
    }
}

impl Hash for DynamicFilterPhysicalExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Use pointer identity of the inner Arc for stable hashing.
        // This is stable across update() calls and consistent with Eq.
        // See issue #19641 for details on why content-based hashing violates
        // the Hash/Eq contract when the underlying expression can change.
        Arc::as_ptr(&self.inner).hash(state);
        self.children.dyn_hash(state);
        self.remapped_children.dyn_hash(state);
    }
}

impl PartialEq for DynamicFilterPhysicalExpr {
    fn eq(&self, other: &Self) -> bool {
        // Two dynamic filters are equal if they share the same inner source
        // AND have the same children configuration.
        // This is consistent with Hash using Arc::as_ptr.
        // See issue #19641 for details on the Hash/Eq contract violation fix.
        Arc::ptr_eq(&self.inner, &other.inner)
            && self.children == other.children
            && self.remapped_children == other.remapped_children
    }
}

impl Eq for DynamicFilterPhysicalExpr {}

impl Display for DynamicFilterPhysicalExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(f, |expr, f| write!(f, "{expr}"))
    }
}

impl DynamicFilterPhysicalExpr {
    /// Create a new [`DynamicFilterPhysicalExpr`]
    /// from an initial expression and a list of children.
    /// The list of children is provided separately because
    /// the initial expression may not have the same children.
    /// For example, if the initial expression is just `true`
    /// it will not reference any columns, but we may know that
    /// we are going to replace this expression with a real one
    /// that does reference certain columns.
    /// In this case you **must** pass in the columns that will be
    /// used in the final expression as children to this function
    /// since DataFusion is generally not compatible with dynamic
    /// *children* in expressions.
    ///
    /// To determine the children you can:
    ///
    /// - Use [`collect_columns`] to collect the columns from the expression.
    /// - Use existing information, such as the sort columns in a `SortExec`.
    ///
    /// Generally the important bit is that the *leaf children that reference columns
    /// do not change* since those will be used to determine what columns need to read or projected
    /// when evaluating the expression.
    ///
    /// Any `ExecutionPlan` that uses this expression and holds a reference to it internally should probably also
    /// implement `ExecutionPlan::reset_state` to remain compatible with recursive queries and other situations where
    /// the same `ExecutionPlan` is reused with different data.
    ///
    /// [`collect_columns`]: crate::utils::collect_columns
    pub fn new(
        children: Vec<Arc<dyn PhysicalExpr>>,
        inner: Arc<dyn PhysicalExpr>,
    ) -> Self {
        let (state_watch, _) = watch::channel(FilterState::InProgress { generation: 1 });
        let caches = DerivedCaches::default();
        Self {
            children,
            remapped_children: None, // Initially no remapped children
            inner: Arc::new(RwLock::new(Inner::new(inner))),
            generation: Arc::new(AtomicU64::new(1)),
            current_cache: new_cache(&caches),
            caches,
            state_watch,
            data_type: Arc::new(RwLock::new(None)),
            nullable: Arc::new(RwLock::new(None)),
        }
    }

    fn remap_children(
        children: &[Arc<dyn PhysicalExpr>],
        remapped_children: Option<&Vec<Arc<dyn PhysicalExpr>>>,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        if let Some(remapped_children) = remapped_children {
            // Remap the children to the new children
            // of the expression.
            // Visit parents first: one child may contain another (e.g. sort
            // keys `CASE WHEN b ... END` and `b`), and remapping the inner one
            // first would stop the outer one from matching.
            expr.transform_down(|child| {
                // Check if this is any of our original children
                if let Some(pos) =
                    children.iter().position(|c| c.as_ref() == child.as_ref())
                {
                    // If so, remap it to the current children
                    // of the expression. The replacement already refers to
                    // the new input, so do not look for children inside it.
                    let new_child = Arc::clone(&remapped_children[pos]);
                    Ok(Transformed::new(new_child, true, TreeNodeRecursion::Jump))
                } else {
                    // Otherwise, just return the expression
                    Ok(Transformed::no(child))
                }
            })
            .data()
        } else {
            // If we don't have any remapped children, just return the expression
            Ok(Arc::clone(&expr))
        }
    }

    /// Get the current generation of the expression.
    fn current_generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Get the current expression.
    /// This will return the current expression with any children
    /// remapped to match calls to [`PhysicalExpr::with_new_children`].
    ///
    /// Called per batch on the RowFilter path (via
    /// [`PhysicalExpr::evaluate`]). The remap walk is O(tree size) and, for
    /// dynamic filters that carry a large `InListExpr` (join key IN list),
    /// dominated by `InListExpr::with_new_children` cloning the whole list.
    /// The inner generation only changes when [`Self::update`] or
    /// [`Self::update_from`] fires, so we cache the remapped expression per
    /// generation and return it directly on subsequent per-batch calls.
    pub fn current(&self) -> Result<Arc<dyn PhysicalExpr>> {
        // Fast path: cache hit for the current generation, without the lock
        // of the expression that every instance of the filter shares.
        if let Some((cached_gen, cached_expr)) = self.current_cache.read().as_ref()
            && *cached_gen == self.current_generation()
        {
            return Ok(Arc::clone(cached_expr));
        }
        let (expr, generation) = {
            let inner = self.inner.read();
            (Arc::clone(inner.expr()), inner.generation)
        };
        // Slow path: (re)compute the remap and store it under a write lock.
        let remapped =
            Self::remap_children(&self.children, self.remapped_children.as_ref(), expr)?;
        // Only publish our result if it is strictly newer than whatever is
        // currently cached. Without this guard a slow computation that
        // observed an older `inner` could clobber a newer entry that a
        // concurrent caller has already published (see #23532 review), which
        // would force subsequent readers to redo the remap for the newer
        // generation. Same-generation writes are also skipped: the cached
        // and about-to-write remaps are semantically identical (same input
        // expression, same remapped_children), so overwriting is redundant
        // and only wastes a write-lock take.
        {
            let mut cache = self.current_cache.write();
            let should_write = match cache.as_ref() {
                Some((cached_gen, _)) => generation > *cached_gen,
                None => true,
            }
                // An update since `generation` was read clears the caches after replacing
                // the expression: one cached now would stay.
                && self.inner.read().generation == generation;
            if should_write {
                *cache = Some((generation, Arc::clone(&remapped)));
            }
        }
        Ok(remapped)
    }

    /// Update the current expression and notify all waiters.
    /// Any children of this expression must be a subset of the original children
    /// passed to the constructor.
    /// This should be called e.g.:
    /// - When we've computed the probe side's hash table in a HashJoinExec
    /// - After every batch is processed if we update the TopK heap in a SortExec using a TopK approach.
    pub fn update(&self, new_expr: Arc<dyn PhysicalExpr>) -> Result<()> {
        // Remap the children of the new expression to match the original children
        // We still do this again in `current()` but doing it preventively here
        // reduces the work needed in some cases if `current()` is called multiple times
        // and the same externally facing `PhysicalExpr` is used for both `with_new_children` and `update()`.`
        let new_expr = Self::remap_children(
            &self.children,
            self.remapped_children.as_ref(),
            new_expr,
        )?;
        self.store(new_expr);
        Ok(())
    }

    /// The children this filter was created with, as its creator sees them.
    ///
    /// [`PhysicalExpr::children`] returns the children as this instance sees them, which
    /// [`PhysicalExpr::with_new_children`] remapped when the filter was pushed down, for example
    /// into a scan's schema. An expression of these original children, passed to
    /// [`Self::update_original`], reaches every instance of the filter with its own children.
    pub fn original_children(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.children
    }

    /// Updates the expression of every instance of this filter to `new_expr`, an expression of
    /// [`Self::original_children`], and notifies all waiters, whichever instance it is called on.
    ///
    /// [`Self::update`] remaps `new_expr` to this instance's children first, which suits only this
    /// instance and those with the same children: code that fills a filter from an instance it
    /// found in a plan, such as a scan's, whose other instances read other schemas, calls this.
    pub fn update_original(&self, new_expr: Arc<dyn PhysicalExpr>) -> Result<()> {
        self.store(new_expr);
        Ok(())
    }

    /// Stores `new_expr` as the filter's expression and notifies all waiters.
    fn store(&self, new_expr: Arc<dyn PhysicalExpr>) {
        let mut current = self.inner.write();
        current.generation += 1;
        current.expr = new_expr;
        let generation = current.generation;
        self.generation.store(generation, Ordering::Release);

        // Publish while holding the lock so concurrent updates and completion
        // cannot reorder notifications. Retain the state for future subscribers.
        self.state_watch.send_replace(current.state());
        drop(current);
        self.clear_caches_before(generation);
    }

    /// Clears what this filter and those derived from it cached of expressions before
    /// `generation`. Those may hold much, such as a hash join's hash table, until their next
    /// evaluation, which may never come. Called without holding `inner`, which
    /// [`Self::current`] reads while holding a cache.
    fn clear_caches_before(&self, generation: u64) {
        for cache in self.caches.lock().iter().filter_map(Weak::upgrade) {
            let mut cache = cache.write();
            if cache
                .as_ref()
                .is_some_and(|(cached_generation, _)| *cached_generation < generation)
            {
                *cache = None;
            }
        }
    }

    /// Update the current expression from another [`DynamicFilterPhysicalExpr`]
    /// and notify all waiters.
    ///
    /// The source's [`PhysicalExpr::expression_id`] must match this filter's.
    ///
    /// A compatible update is ignored if this filter is already complete.
    pub fn update_from(&self, source: &Self) -> Result<()> {
        if Arc::ptr_eq(&self.inner, &source.inner) {
            return Ok(());
        }

        // Release the source lock before acquiring the target lock via clone().
        let source_state = source.inner.read().clone();

        let mut current = self.inner.write();
        if current.expression_id != source_state.expression_id {
            return internal_err!(
                "Cannot update dynamic filters with different expression IDs: {} and {}",
                current.expression_id,
                source_state.expression_id
            );
        }
        // Consumers may have stopped tracking this filter after completion.
        if current.is_complete {
            return Ok(());
        }

        current.generation += 1;
        current.expr = source_state.expr;
        current.is_complete = source_state.is_complete;
        let generation = current.generation;
        self.generation.store(generation, Ordering::Release);
        self.state_watch.send_replace(current.state());
        drop(current);
        self.clear_caches_before(generation);
        Ok(())
    }

    /// Reset this dynamic filter so its producer can publish a new expression
    /// during a later execution of the same plan.
    pub fn reset(&self) {
        let mut current = self.inner.write();
        current.generation += 1;
        current.expr = lit(true);
        current.is_complete = false;
        let generation = current.generation;
        self.generation.store(generation, Ordering::Release);
        self.state_watch.send_replace(current.state());
        drop(current);
        self.clear_caches_before(generation);
    }

    /// Mark this dynamic filter as complete and broadcast to all waiters.
    ///
    /// This signals that all expected updates have been received.
    /// Waiters using [`Self::wait_complete`] will be notified.
    pub fn mark_complete(&self) {
        let mut current = self.inner.write();
        current.is_complete = true;
        self.state_watch.send_replace(current.state());
    }

    /// Wait asynchronously for any update to this filter.
    ///
    /// This method will return when [`Self::update`] or [`Self::update_from`]
    /// increases the generation. It does not guarantee that the filter is complete.
    ///
    /// Producers (e.g.) HashJoinExec may never update the expression or mark it as completed if there are no consumers.
    /// If you call this method on a dynamic filter created by such a producer and there are no consumers registered this method would wait indefinitely.
    /// This should not happen under normal operation and would indicate a programming error either in your producer or in DataFusion if the producer is a built in node.
    pub async fn wait_update(&self) {
        let mut rx = self.state_watch.subscribe();
        // Get the current generation
        let current_gen = rx.borrow_and_update().generation();

        // Wait until generation increases
        let _ = rx.wait_for(|state| state.generation() > current_gen).await;
    }

    /// Wait asynchronously until this dynamic filter is marked as complete.
    ///
    /// This method returns immediately if the filter is already complete.
    /// Otherwise, it waits until [`Self::mark_complete`] is called or
    /// [`Self::update_from`] receives a complete filter.
    ///
    /// Unlike [`Self::wait_update`], this method guarantees that when it returns,
    /// the filter is fully complete with no more updates expected.
    ///
    /// Producers (e.g.) HashJoinExec may never update the expression or mark it as completed if there are no consumers.
    /// If you call this method on a dynamic filter created by such a producer and there are no consumers registered this method would wait indefinitely.
    /// This should not happen under normal operation and would indicate a programming error either in your producer or in DataFusion if the producer is a built in node.
    pub async fn wait_complete(&self) {
        if self.inner.read().is_complete {
            return;
        }

        let mut rx = self.state_watch.subscribe();
        let _ = rx
            .wait_for(|state| matches!(state, FilterState::Complete { .. }))
            .await;
    }

    /// Returns `true` if this filter has been marked complete via
    /// [`Self::mark_complete`] or [`Self::update_from`] and will therefore never
    /// change again.
    pub fn is_complete(&self) -> bool {
        self.inner.read().is_complete
    }

    /// Notes that the bounds of the filter, at any time, reject only rows
    /// that cannot be in the output of its producer, whose identity `salt`
    /// hashes: everything but the rows of the scans it filters that the
    /// producer computes them from. Two filters with the same salt, over the
    /// same rows, reject the same rows at the end of their producers' runs.
    ///
    /// A scan that knows the salt may remember which of its rows no bound of
    /// the filter kept, and skip them in the next run of the same producer
    /// over the same rows; a filter without one is never remembered.
    pub fn set_condition_salt(&self, salt: u64) {
        self.set_condition_salt_with_fetch(salt, None);
    }

    /// Like [`Self::set_condition_salt`], with the number of rows the TopK
    /// keeps. A scan can use this as a batching hint. It is not a scan limit.
    pub fn set_condition_salt_with_fetch(&self, salt: u64, fetch: Option<usize>) {
        let mut inner = self.inner.write();
        inner.condition_salt = Some(salt);
        inner.topk_fetch = fetch.and_then(std::num::NonZeroUsize::new);
    }

    /// The condition salt and the positive fetch, if supplied by the producer.
    pub fn condition_salt_with_fetch(&self) -> Option<(u64, Option<usize>)> {
        let inner = self.inner.read();
        Some((inner.condition_salt?, inner.topk_fetch.map(|n| n.get())))
    }

    /// The salt [`Self::set_condition_salt`] gave the filter, if any.
    pub fn condition_salt(&self) -> Option<u64> {
        self.inner.read().condition_salt
    }

    /// Subscribe to this filter's updates for cheap, synchronous change
    /// detection.
    ///
    /// The returned [`DynamicFilterSubscription`] lets a consumer poll whether
    /// the filter's expression has advanced since it last looked, without
    /// re-walking a predicate tree or re-deriving a generation on every check.
    /// This is the building block used by [`DynamicFilterTracker`] to watch
    /// every dynamic filter inside a (possibly composite) predicate.
    pub(crate) fn subscribe(&self) -> DynamicFilterSubscription {
        let mut receiver = self.state_watch.subscribe();
        // Mark the current state as already-seen so the first `observe()` only
        // reports updates that happen *after* subscription.
        let last_generation = receiver.borrow_and_update().generation();
        DynamicFilterSubscription {
            receiver,
            last_generation,
        }
    }

    /// Check if this dynamic filter is being actively used by any consumers.
    ///
    /// Returns `true` if there are references beyond the producer (e.g., the HashJoinExec
    /// that created the filter). This is useful to avoid computing expensive filter
    /// expressions when no consumer will actually use them.
    ///
    /// # Implementation Details
    ///
    /// We check both Arc counts to handle two cases:
    /// - Transformed filters (via `with_new_children`) share the inner Arc (inner count > 1)
    /// - Direct clones (via `Arc::clone`) increment the outer count (outer count > 1)
    #[deprecated(
        since = "55.0.0",
        note = "Traverse ExecutionPlan::apply_expressions and compare PhysicalExpr::expression_id instead"
    )]
    pub fn is_used(self: &Arc<Self>) -> bool {
        // Strong count > 1 means at least one consumer is holding a reference beyond the producer.
        Arc::strong_count(self) > 1 || Arc::strong_count(&self.inner) > 1
    }

    fn render(
        &self,
        f: &mut std::fmt::Formatter<'_>,
        render_expr: impl FnOnce(
            Arc<dyn PhysicalExpr>,
            &mut std::fmt::Formatter<'_>,
        ) -> std::fmt::Result,
    ) -> std::fmt::Result {
        let inner = self.current().map_err(|_| std::fmt::Error)?;
        let current_generation = self.current_generation();
        write!(f, "DynamicFilter [ ")?;
        if current_generation == 1 {
            write!(f, "empty")?;
        } else {
            render_expr(inner, f)?;
        }

        write!(f, " ]")
    }

    /// Rebuild a `DynamicFilterPhysicalExpr` from its stored parts. Used by
    /// proto deserialization.
    #[cfg(any(test, feature = "proto"))]
    fn from_parts(
        children: Vec<Arc<dyn PhysicalExpr>>,
        remapped_children: Option<Vec<Arc<dyn PhysicalExpr>>>,
        inner: Inner,
    ) -> Self {
        let (state_watch, _) = watch::channel(inner.state());
        let caches = DerivedCaches::default();

        Self {
            children,
            remapped_children,
            generation: Arc::new(AtomicU64::new(inner.generation)),
            inner: Arc::new(RwLock::new(inner)),
            current_cache: new_cache(&caches),
            caches,
            state_watch,
            data_type: Arc::new(RwLock::new(None)),
            nullable: Arc::new(RwLock::new(None)),
        }
    }
}

impl PhysicalExpr for DynamicFilterPhysicalExpr {
    fn fingerprint(&self, state: &mut Fingerprinter) -> Result<(), NoFingerprint> {
        state.write_dynamic(self.inner.read().expression_id);
        Ok(())
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.remapped_children
            .as_ref()
            .unwrap_or(&self.children)
            .iter()
            .collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(Self {
            children: self.children.clone(),
            remapped_children: Some(children),
            // Note: expression_id is preserved
            inner: Arc::clone(&self.inner),
            generation: Arc::clone(&self.generation),
            // Fresh cache per derived filter — remap depends on this
            // instance's `remapped_children`, which just changed.
            current_cache: new_cache(&self.caches),
            caches: Arc::clone(&self.caches),
            state_watch: self.state_watch.clone(),
            data_type: Arc::clone(&self.data_type),
            nullable: Arc::clone(&self.nullable),
        }))
    }

    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        let res = self.current()?.data_type(input_schema)?;
        #[cfg(test)]
        {
            use datafusion_common::internal_err;
            // Check if the data type has changed.
            let mut data_type_lock = self.data_type.write();

            if let Some(existing) = &*data_type_lock {
                if existing != &res {
                    // If the data type has changed, we have a bug.
                    return internal_err!(
                        "DynamicFilterPhysicalExpr data type has changed unexpectedly. \
                        Expected: {existing:?}, Actual: {res:?}"
                    );
                }
            } else {
                *data_type_lock = Some(res.clone());
            }
        }
        Ok(res)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        let res = self.current()?.nullable(input_schema)?;
        #[cfg(test)]
        {
            use datafusion_common::internal_err;
            // Check if the nullability has changed.
            let mut nullable_lock = self.nullable.write();
            if let Some(existing) = *nullable_lock {
                if existing != res {
                    // If the nullability has changed, we have a bug.
                    return internal_err!(
                        "DynamicFilterPhysicalExpr nullability has changed unexpectedly. \
                        Expected: {existing}, Actual: {res}"
                    );
                }
            } else {
                *nullable_lock = Some(res);
            }
        }
        Ok(res)
    }

    fn evaluate(
        &self,
        batch: &arrow::record_batch::RecordBatch,
    ) -> Result<ColumnarValue> {
        let current = self.current()?;
        #[cfg(test)]
        {
            // Ensure that we are not evaluating after the expression has changed.
            let schema = batch.schema();
            self.nullable(&schema)?;
            self.data_type(&schema)?;
        };
        current.evaluate(batch)
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(f, |expr, f| expr.fmt_sql(f))
    }

    fn snapshot(&self) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        // Return the current expression as a snapshot.
        Ok(Some(self.current()?))
    }

    fn snapshot_generation(&self) -> u64 {
        // Return the current generation of the expression.
        self.current_generation()
    }

    fn expression_id(&self) -> Option<u64> {
        Some(self.inner.read().expression_id)
    }
    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalExprNode>> {
        use datafusion_proto_models::protobuf;
        use datafusion_proto_models::protobuf::physical_expr_node::ExprType;

        let Self {
            children,
            remapped_children,
            current_cache: _, // Runtime cache, repopulated by current().
            caches: _,        // Runtime registry of the caches derived from this filter.
            inner,
            generation: _,  // Mirrors inner's.
            state_watch: _, // Runtime channel, recreated from inner state by from_parts().
            data_type: _,   // Cached test invariant, recomputed from the expression.
            nullable: _,    // Cached test invariant, recomputed from the expression.
        } = self;

        let children = children
            .iter()
            .map(|c| ctx.encode_child(c))
            .collect::<Result<Vec<_>>>()?;

        let remapped_children = match remapped_children {
            Some(remapped) => remapped
                .iter()
                .map(|c| ctx.encode_child(c))
                .collect::<Result<Vec<_>>>()?,
            None => vec![],
        };

        // The condition salt stays in this process, whose scans share its
        // condition cache.
        let Inner {
            expression_id,
            generation,
            expr,
            is_complete,
            condition_salt: _,
            topk_fetch: _,
        } = inner.read().clone();
        let inner_expr = Box::new(ctx.encode_child(&expr)?);

        Ok(Some(protobuf::PhysicalExprNode {
            expr_id: Some(expression_id),
            expr_type: Some(ExprType::DynamicFilter(Box::new(
                protobuf::PhysicalDynamicFilterNode {
                    children,
                    remapped_children,
                    generation,
                    inner_expr: Some(inner_expr),
                    is_complete,
                },
            ))),
        }))
    }
}

#[cfg(feature = "proto")]
impl DynamicFilterPhysicalExpr {
    /// Reconstruct a [`DynamicFilterPhysicalExpr`] from a proto node.
    ///
    /// Called by the `ExprType::DynamicFilter` arm in `datafusion-proto`'s
    /// `parse_physical_expr_with_converter`. Follows the same
    /// `PhysicalExprDecodeCtx`-based pattern used by `Column`, `BinaryExpr`, etc.
    pub fn try_from_proto(
        proto: &datafusion_proto_models::protobuf::PhysicalExprNode,
        ctx: &datafusion_physical_expr_common::physical_expr::proto_decode::PhysicalExprDecodeCtx<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        use datafusion_proto_models::protobuf;
        use datafusion_proto_models::protobuf::physical_expr_node::ExprType;

        let protobuf::PhysicalExprNode { expr_id, expr_type } = proto;
        let ExprType::DynamicFilter(df) = expr_type.as_ref().ok_or_else(|| {
            internal_datafusion_err!("Missing expr_type in PhysicalExprNode")
        })?
        else {
            return Err(internal_datafusion_err!("Expected DynamicFilter expr_type"));
        };
        let protobuf::PhysicalDynamicFilterNode {
            children,
            remapped_children,
            generation,
            inner_expr,
            is_complete,
        } = df.as_ref();

        // Decode original children
        let children = children
            .iter()
            .map(|c| ctx.decode(c))
            .collect::<Result<Vec<_>>>()?;

        // Decode remapped children (empty vec means None)
        let remapped_children = if remapped_children.is_empty() {
            None
        } else {
            Some(
                remapped_children
                    .iter()
                    .map(|c| ctx.decode(c))
                    .collect::<Result<Vec<_>>>()?,
            )
        };

        // Decode the inner expression
        let inner_expr_proto = inner_expr.as_ref().ok_or_else(|| {
            internal_datafusion_err!("Missing inner_expr in PhysicalDynamicFilterNode")
        })?;
        let inner_expr = ctx.decode(inner_expr_proto)?;

        // Restore the expression_id from the outer PhysicalExprNode
        let expression_id = expr_id.ok_or_else(|| {
            internal_datafusion_err!(
                "Missing expr_id in PhysicalExprNode for DynamicFilter"
            )
        })?;

        let inner = Inner {
            expression_id,
            generation: *generation,
            expr: inner_expr,
            is_complete: *is_complete,
            // Another process's scans do not share this one's condition cache.
            condition_salt: None,
            topk_fetch: None,
        };

        Ok(Arc::new(Self::from_parts(
            children,
            remapped_children,
            inner,
        )))
    }
}

/// The result of polling a [`DynamicFilterSubscription`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DynamicFilterChange {
    /// The filter's expression advanced since the previous observation.
    pub(crate) changed: bool,
    /// The filter has been marked complete; it will never change again and the
    /// subscription can be dropped.
    pub(crate) complete: bool,
}

/// A cheap, synchronous handle for observing updates to a single
/// [`DynamicFilterPhysicalExpr`].
///
/// Obtained via [`DynamicFilterPhysicalExpr::subscribe`]. Steady-state polling
/// via [`Self::observe`] is a single atomic load (the underlying
/// [`tokio::sync::watch`] version counter); the lock is only taken when the
/// filter has actually been updated.
#[derive(Debug)]
pub(crate) struct DynamicFilterSubscription {
    receiver: watch::Receiver<FilterState>,
    /// Last generation we reported as "seen". Used to distinguish a real
    /// expression update from a bare [`DynamicFilterPhysicalExpr::mark_complete`]
    /// (which re-broadcasts the current generation without changing the
    /// expression).
    last_generation: u64,
}

impl DynamicFilterSubscription {
    /// Observe the latest state of the filter.
    ///
    /// Reports whether the filter's expression advanced since the previous call
    /// and whether it has since been marked complete. Cheap when nothing has
    /// changed: a single atomic comparison with no lock acquisition.
    pub(crate) fn observe(&mut self) -> DynamicFilterChange {
        match self.receiver.has_changed() {
            Ok(true) => {
                let state = *self.receiver.borrow_and_update();
                let changed = state.generation() > self.last_generation;
                if changed {
                    self.last_generation = state.generation();
                }
                DynamicFilterChange {
                    changed,
                    complete: matches!(state, FilterState::Complete { .. }),
                }
            }
            Ok(false) => DynamicFilterChange {
                changed: false,
                complete: false,
            },
            // The watch sender lives inside the predicate's
            // `DynamicFilterPhysicalExpr`, which the owner of this subscription
            // keeps alive, so observing a dropped sender signals a bug rather
            // than normal completion. Flag it loudly in debug builds; in release
            // degrade to "complete" (no further updates are possible) instead of
            // silently masking it.
            Err(_) => {
                debug_assert!(
                    false,
                    "DynamicFilterSubscription observed a dropped watch sender; \
                     the owning predicate should keep it alive"
                );
                DynamicFilterChange {
                    changed: false,
                    complete: true,
                }
            }
        }
    }
}

/// An atomic counter used to generate monotonic u64 ids.
struct ExpressionIdAtomicCounter {
    inner: AtomicU64,
}

impl ExpressionIdAtomicCounter {
    const fn new() -> Self {
        Self {
            inner: AtomicU64::new(0),
        }
    }

    /// Returns a fresh `expression_id` by incrementing the internal counter.
    fn next(&self) -> u64 {
        self.inner.fetch_add(1, Ordering::Relaxed)
    }
}

/// Process-wide source of deterministic `expression_id`s for [`DynamicFilterPhysicalExpr`].
///
/// The ids count up from zero, the range that [`Fingerprinter::write_dynamic`]
/// keeps for them among what a plan fills as it runs.
///
/// Currently, no other [`PhysicalExpr`]s use this source. If needed, it can be moved out of this
/// file and be made public for other expressions to use.
static EXPR_ID_SOURCE: ExpressionIdAtomicCounter = ExpressionIdAtomicCounter::new();

#[cfg(test)]
impl DynamicFilterPhysicalExpr {
    /// Create an independent copy with the same expression ID and current state.
    fn independent_copy_for_test(&self) -> Self {
        Self::from_parts(
            self.children.clone(),
            self.remapped_children.clone(),
            self.inner.read().clone(),
        )
    }

    /// Test-only clone that produces a fresh outer instance sharing the
    /// same `inner`. Used by the concurrent stress test to obtain a
    /// standalone `Arc<Self>` without going through `with_new_children`
    /// (which would clear `remapped_children`).
    fn clone_with_remapped_children_for_test(&self) -> Self {
        Self {
            children: self.children.clone(),
            remapped_children: self.remapped_children.clone(),
            inner: Arc::clone(&self.inner),
            generation: Arc::clone(&self.generation),
            current_cache: new_cache(&self.caches),
            caches: Arc::clone(&self.caches),
            state_watch: self.state_watch.clone(),
            data_type: Arc::clone(&self.data_type),
            nullable: Arc::clone(&self.nullable),
        }
    }
}

#[cfg(test)]
mod test {
    use crate::{
        expressions::{BinaryExpr, col, lit},
        utils::reassign_expr_columns,
    };
    use arrow::{
        array::RecordBatch,
        datatypes::{DataType, Field, Schema},
    };
    use datafusion_common::ScalarValue;
    use datafusion_expr::Operator;

    use super::*;

    #[test]
    fn test_update_original_from_a_remapped_instance() {
        let table_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let dynamic_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &table_schema).unwrap()],
            lit(true) as Arc<dyn PhysicalExpr>,
        ));
        // Two scans whose schemas order the columns differently each see the filter with their
        // own children.
        let schema_1 = Arc::clone(&table_schema);
        let schema_2 = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));
        let filter_1 =
            reassign_expr_columns(Arc::clone(&dynamic_filter) as _, &schema_1).unwrap();
        let filter_2 =
            reassign_expr_columns(Arc::clone(&dynamic_filter) as _, &schema_2).unwrap();
        let remapped = filter_2
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap();
        // The second instance reads `a` at index 1; the filter was created with `a` at index 0.
        assert_eq!(
            remapped.original_children(),
            dynamic_filter.original_children()
        );
        assert_ne!(
            remapped.children()[0],
            &dynamic_filter.original_children()[0]
        );

        // Filled from the second scan's instance, with the original children: `a > 42`.
        let original = Arc::clone(&remapped.original_children()[0]);
        remapped
            .update_original(Arc::new(BinaryExpr::new(
                original,
                Operator::Gt,
                lit(42) as Arc<dyn PhysicalExpr>,
            )))
            .unwrap();

        // Each scan's rows: `a` 43 is kept, `a` 41 is not, wherever `a` is.
        let a = || ScalarValue::Int32(Some(43)).to_array_of_size(1).unwrap();
        let b = || ScalarValue::Int32(Some(41)).to_array_of_size(1).unwrap();
        let batch_1 =
            RecordBatch::try_new(Arc::clone(&schema_1), vec![a(), b()]).unwrap();
        let batch_2 =
            RecordBatch::try_new(Arc::clone(&schema_2), vec![b(), a()]).unwrap();
        let kept = |filter: &Arc<dyn PhysicalExpr>, batch: &RecordBatch| {
            let ColumnarValue::Array(kept) = filter.evaluate(batch).unwrap() else {
                panic!("expected an array");
            };
            kept
        };
        let expected = ScalarValue::Boolean(Some(true))
            .to_array_of_size(1)
            .unwrap();
        assert!(kept(&filter_1, &batch_1).eq(&expected));
        assert!(kept(&filter_2, &batch_2).eq(&expected));
    }

    #[test]
    fn test_remap_children() {
        let table_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let expr = Arc::new(BinaryExpr::new(
            col("a", &table_schema).unwrap(),
            Operator::Eq,
            lit(42) as Arc<dyn PhysicalExpr>,
        ));
        let dynamic_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &table_schema).unwrap()],
            expr as Arc<dyn PhysicalExpr>,
        ));
        // Simulate two `ParquetSource` files with different filter schemas
        // Both of these should hit the same inner `PhysicalExpr` even after `update()` is called
        // and be able to remap children independently.
        let filter_schema_1 = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let filter_schema_2 = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));
        // Each ParquetExec calls `with_new_children` on the DynamicFilterPhysicalExpr
        // and remaps the children to the file schema.
        let dynamic_filter_1 = reassign_expr_columns(
            Arc::clone(&dynamic_filter) as Arc<dyn PhysicalExpr>,
            &filter_schema_1,
        )
        .unwrap();
        let snap = dynamic_filter_1.snapshot().unwrap().unwrap();
        insta::assert_snapshot!(format!("{snap:?}"), @r#"BinaryExpr { left: Column { name: "a", index: 0 }, op: Eq, right: Literal { value: Int32(42), field: Field { name: "lit", data_type: Int32 } }, fail_on_overflow: false }"#);
        let dynamic_filter_2 = reassign_expr_columns(
            Arc::clone(&dynamic_filter) as Arc<dyn PhysicalExpr>,
            &filter_schema_2,
        )
        .unwrap();
        let snap = dynamic_filter_2.snapshot().unwrap().unwrap();
        insta::assert_snapshot!(format!("{snap:?}"), @r#"BinaryExpr { left: Column { name: "a", index: 1 }, op: Eq, right: Literal { value: Int32(42), field: Field { name: "lit", data_type: Int32 } }, fail_on_overflow: false }"#);
        // Both filters allow evaluating the same expression
        let batch_1 = RecordBatch::try_new(
            Arc::clone(&filter_schema_1),
            vec![
                // a
                ScalarValue::Int32(Some(42)).to_array_of_size(1).unwrap(),
                // b
                ScalarValue::Int32(Some(43)).to_array_of_size(1).unwrap(),
            ],
        )
        .unwrap();
        let batch_2 = RecordBatch::try_new(
            Arc::clone(&filter_schema_2),
            vec![
                // b
                ScalarValue::Int32(Some(43)).to_array_of_size(1).unwrap(),
                // a
                ScalarValue::Int32(Some(42)).to_array_of_size(1).unwrap(),
            ],
        )
        .unwrap();
        // Evaluate the expression on both batches
        let result_1 = dynamic_filter_1.evaluate(&batch_1).unwrap();
        let result_2 = dynamic_filter_2.evaluate(&batch_2).unwrap();
        // Check that the results are the same
        let ColumnarValue::Array(arr_1) = result_1 else {
            panic!("Expected ColumnarValue::Array");
        };
        let ColumnarValue::Array(arr_2) = result_2 else {
            panic!("Expected ColumnarValue::Array");
        };
        assert!(arr_1.eq(&arr_2));
        let expected = ScalarValue::Boolean(Some(true))
            .to_array_of_size(1)
            .unwrap();
        assert!(arr_1.eq(&expected));
        // Now lets update the expression
        // Note that we update the *original* expression and that should be reflected in both the derived expressions
        let new_expr = Arc::new(BinaryExpr::new(
            col("a", &table_schema).unwrap(),
            Operator::Gt,
            lit(43) as Arc<dyn PhysicalExpr>,
        ));
        dynamic_filter
            .update(Arc::clone(&new_expr) as Arc<dyn PhysicalExpr>)
            .expect("Failed to update expression");
        // Now we should be able to evaluate the new expression on both batches
        let result_1 = dynamic_filter_1.evaluate(&batch_1).unwrap();
        let result_2 = dynamic_filter_2.evaluate(&batch_2).unwrap();
        // Check that the results are the same
        let ColumnarValue::Array(arr_1) = result_1 else {
            panic!("Expected ColumnarValue::Array");
        };
        let ColumnarValue::Array(arr_2) = result_2 else {
            panic!("Expected ColumnarValue::Array");
        };
        assert!(arr_1.eq(&arr_2));
        let expected = ScalarValue::Boolean(Some(false))
            .to_array_of_size(1)
            .unwrap();
        assert!(arr_1.eq(&expected));
    }

    #[test]
    fn test_snapshot() {
        let expr = lit(42) as Arc<dyn PhysicalExpr>;
        let dynamic_filter = DynamicFilterPhysicalExpr::new(vec![], Arc::clone(&expr));

        // Take a snapshot of the current expression
        let snapshot = dynamic_filter.snapshot().unwrap();
        assert_eq!(snapshot, Some(expr));

        // Update the current expression
        let new_expr = lit(100) as Arc<dyn PhysicalExpr>;
        dynamic_filter.update(Arc::clone(&new_expr)).unwrap();
        // Take another snapshot
        let snapshot = dynamic_filter.snapshot().unwrap();
        assert_eq!(snapshot, Some(new_expr));
    }

    #[test]
    fn test_update_from_preserves_remapping_and_independence() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
            Field::new("d", DataType::Int32, false),
        ]));
        let a = col("a", &schema)?;
        let b = col("b", &schema)?;
        let c = col("c", &schema)?;
        let d = col("d", &schema)?;
        let source = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&a), Arc::clone(&b)],
            lit(true),
        ));
        let target = Arc::new(source.independent_copy_for_test());

        // The source mapping cannot be inverted, and the target's swapped
        // mapping would give the wrong result if it were applied twice.
        let source_view = Arc::clone(&source)
            .with_new_children(vec![Arc::clone(&c), Arc::clone(&c)])?;
        let source_view = source_view
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap();
        let target_view = Arc::clone(&target)
            .with_new_children(vec![Arc::clone(&b), Arc::clone(&a)])?;
        let target_view = target_view
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .unwrap();
        let sibling = Arc::clone(&target).with_new_children(vec![c, d])?;
        let sibling = sibling.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();

        target.update(lit(false))?;
        for filter in [target.as_ref(), target_view, sibling] {
            // Populate every consumer's cache before transferring the update.
            assert_eq!(filter.current()?.as_ref(), lit(false).as_ref());
        }

        let predicate =
            Arc::new(BinaryExpr::new(a, Operator::Gt, b)) as Arc<dyn PhysicalExpr>;
        source.update(Arc::clone(&predicate))?;
        let generation = target.snapshot_generation();
        // Copying the source generation would leave the target's caches stale.
        assert_eq!(generation, source.snapshot_generation());
        target_view.update_from(source_view)?;
        assert_eq!(target.snapshot_generation(), generation + 1);
        assert_eq!(target.expression_id(), source.expression_id());

        let batch = RecordBatch::try_new(
            schema,
            [20, 10, 40, 30]
                .into_iter()
                .map(|value| ScalarValue::Int32(Some(value)).to_array_of_size(1))
                .collect::<Result<Vec<_>>>()?,
        )?;
        for (filter, expected) in [
            (source_view, false),    // c > c
            (target.as_ref(), true), // a > b
            (target_view, false),    // b > a
            (sibling, true),         // c > d
        ] {
            let actual = filter.evaluate(&batch)?.into_array(1)?;
            let expected = ScalarValue::Boolean(Some(expected)).to_array_of_size(1)?;
            assert_eq!(actual.as_ref(), expected.as_ref());
        }

        source.update(lit(false))?;
        source.mark_complete();
        assert_eq!(target.current()?.as_ref(), predicate.as_ref());
        assert_eq!(target.snapshot_generation(), generation + 1);
        assert!(!target.is_complete());
        Ok(())
    }

    #[test]
    fn test_update_from_notifies_waiters_and_preserves_completion() -> Result<()> {
        use std::future::Future;
        use std::pin::pin;
        use std::task::{Context, Poll, Waker};

        let source = DynamicFilterPhysicalExpr::new(vec![], lit(true));
        let target = source.independent_copy_for_test();
        let stale = source.independent_copy_for_test();
        let mut subscription = target.subscribe();
        let mut context = Context::from_waker(Waker::noop());
        let mut completion = pin!(target.wait_complete());
        assert!(completion.as_mut().poll(&mut context).is_pending());

        for complete in [false, true] {
            let mut update = pin!(target.wait_update());
            assert!(update.as_mut().poll(&mut context).is_pending());
            source.update(lit(false))?;
            if complete {
                source.mark_complete();
            }

            target.update_from(&source)?;

            assert!(update.as_mut().poll(&mut context).is_ready());
            assert_eq!(target.current()?.as_ref(), lit(false).as_ref());
            assert_eq!(target.is_complete(), complete);
            assert_eq!(
                completion.as_mut().poll(&mut context),
                if complete {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                },
            );
            assert_eq!(
                subscription.observe(),
                DynamicFilterChange {
                    changed: true,
                    complete,
                },
            );
        }

        // Late snapshots and duplicate delivery cannot change a completed filter
        // or notify consumers that may have already stopped tracking it.
        let before = target.current()?;
        let generation = target.snapshot_generation();
        let receiver = target.state_watch.subscribe();
        let state = *receiver.borrow();
        let completed_stale = stale.independent_copy_for_test();
        completed_stale.mark_complete();

        for late_source in [&stale, &completed_stale, &source] {
            target.update_from(late_source)?;
            assert!(target.is_complete());
            assert!(Arc::ptr_eq(&target.current()?, &before));
            assert!(Arc::ptr_eq(target.inner.read().expr(), &before));
            assert_eq!(target.snapshot_generation(), generation);
            assert_eq!(*receiver.borrow(), state);
            assert!(!receiver.has_changed().unwrap());
        }
        Ok(())
    }

    #[test]
    fn reset_after_complete_without_receivers() {
        use std::pin::pin;
        use std::task::{Context, Waker};

        let f = DynamicFilterPhysicalExpr::new(vec![], lit(true));
        f.update(lit(false)).unwrap();
        f.mark_complete();
        f.reset();
        let mut cx = Context::from_waker(Waker::noop());
        let mut w = pin!(f.wait_complete());
        assert!(w.as_mut().poll(&mut cx).is_pending());

        f.mark_complete();
        assert!(w.as_mut().poll(&mut cx).is_ready());
    }

    #[test]
    fn test_update_from_rejects_different_expression_ids() -> Result<()> {
        use crate::expressions::Column;
        use datafusion_common::assert_contains;

        let a = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let target = DynamicFilterPhysicalExpr::new(vec![Arc::clone(&a)], lit(true));
        let source = DynamicFilterPhysicalExpr::new(vec![a], lit(false));
        let before = target.current()?;
        let generation = target.snapshot_generation();
        let mut subscription = target.subscribe();

        source.update(lit(false))?;
        source.mark_complete();
        assert_contains!(
            target.update_from(&source).unwrap_err().to_string(),
            "different expression IDs"
        );
        assert!(Arc::ptr_eq(&target.current()?, &before));
        assert_eq!(target.snapshot_generation(), generation);
        assert!(!target.is_complete());
        assert_eq!(
            subscription.observe(),
            DynamicFilterChange {
                changed: false,
                complete: false,
            },
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_filter_physical_expr_misbehaves_data_type_nullable() {
        let dynamic_filter =
            DynamicFilterPhysicalExpr::new(vec![], lit(42) as Arc<dyn PhysicalExpr>);

        // First call to data_type and nullable should set the initial values.
        let initial_data_type = dynamic_filter.data_type(&Schema::empty()).unwrap();
        let initial_nullable = dynamic_filter.nullable(&Schema::empty()).unwrap();

        // Call again and expect no change.
        let second_data_type = dynamic_filter.data_type(&Schema::empty()).unwrap();
        let second_nullable = dynamic_filter.nullable(&Schema::empty()).unwrap();
        assert_eq!(
            initial_data_type, second_data_type,
            "Data type should not change on second call."
        );
        assert_eq!(
            initial_nullable, second_nullable,
            "Nullability should not change on second call."
        );

        // Now change the current expression to something else.
        dynamic_filter
            .update(lit(ScalarValue::Utf8(None)) as Arc<dyn PhysicalExpr>)
            .expect("Failed to update expression");
        // Check that we error if we call data_type, nullable or evaluate after changing the expression.
        assert!(
            dynamic_filter.data_type(&Schema::empty()).is_err(),
            "Expected err when data_type is called after changing the expression."
        );
        assert!(
            dynamic_filter.nullable(&Schema::empty()).is_err(),
            "Expected err when nullable is called after changing the expression."
        );
        let batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
        assert!(
            dynamic_filter.evaluate(&batch).is_err(),
            "Expected err when evaluate is called after changing the expression."
        );
    }

    #[tokio::test]
    async fn test_wait_complete_already_complete() {
        let dynamic_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![],
            lit(42) as Arc<dyn PhysicalExpr>,
        ));

        // Mark as complete immediately
        dynamic_filter.mark_complete();

        // wait_complete should return immediately
        dynamic_filter.wait_complete().await;
    }

    #[test]
    fn test_reset_reopens_completed_filter() {
        let dynamic_filter =
            DynamicFilterPhysicalExpr::new(vec![], lit(false) as Arc<dyn PhysicalExpr>);
        dynamic_filter.mark_complete();
        let generation_before_reset = dynamic_filter.inner.read().generation;

        dynamic_filter.reset();

        let inner = dynamic_filter.inner.read();
        assert!(!inner.is_complete);
        assert!(inner.generation > generation_before_reset);
        assert_eq!(inner.expr.to_string(), "true");
    }

    #[test]
    fn test_with_new_children_independence() {
        // Create a schema with columns a, b, c, d
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
            Field::new("d", DataType::Int32, false),
        ]));

        // Create expression col(a) + col(b)
        let col_a = col("a", &schema).unwrap();
        let col_b = col("b", &schema).unwrap();
        let col_c = col("c", &schema).unwrap();
        let col_d = col("d", &schema).unwrap();

        let expr = Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Plus,
            Arc::clone(&col_b),
        ));

        // Create DynamicFilterPhysicalExpr with children [col_a, col_b]
        let dynamic_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a), Arc::clone(&col_b)],
            expr as Arc<dyn PhysicalExpr>,
        ));

        // Clone the Arc (two references to the same DynamicFilterPhysicalExpr)
        let clone_1 = Arc::clone(&dynamic_filter);
        let clone_2 = Arc::clone(&dynamic_filter);

        // Call with_new_children with different children on each clone
        // clone_1: replace [a, b] with [b, c] -> expression becomes b + c
        let remapped_1 = clone_1
            .with_new_children(vec![Arc::clone(&col_b), Arc::clone(&col_c)])
            .unwrap();

        // clone_2: replace [a, b] with [b, d] -> expression becomes b + d
        let remapped_2 = clone_2
            .with_new_children(vec![Arc::clone(&col_b), Arc::clone(&col_d)])
            .unwrap();

        // Create a RecordBatch with columns a=1,2,3  b=10,20,30  c=100,200,300  d=1000,2000,3000
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow::array::Int32Array::from(vec![1, 2, 3])), // a
                Arc::new(arrow::array::Int32Array::from(vec![10, 20, 30])), // b
                Arc::new(arrow::array::Int32Array::from(vec![100, 200, 300])), // c
                Arc::new(arrow::array::Int32Array::from(vec![1000, 2000, 3000])), // d
            ],
        )
        .unwrap();

        // Evaluate both remapped expressions
        let result_1 = remapped_1.evaluate(&batch).unwrap();
        let result_2 = remapped_2.evaluate(&batch).unwrap();

        // Extract arrays from results
        let ColumnarValue::Array(arr_1) = result_1 else {
            panic!("Expected ColumnarValue::Array for result_1");
        };
        let ColumnarValue::Array(arr_2) = result_2 else {
            panic!("Expected ColumnarValue::Array for result_2");
        };

        // Verify result_1 = b + c = [110, 220, 330]
        let expected_1: Arc<dyn arrow::array::Array> =
            Arc::new(arrow::array::Int32Array::from(vec![110, 220, 330]));
        assert!(
            arr_1.eq(&expected_1),
            "Expected b + c = [110, 220, 330], got {arr_1:?}",
        );

        // Verify result_2 = b + d = [1010, 2020, 3030]
        let expected_2: Arc<dyn arrow::array::Array> =
            Arc::new(arrow::array::Int32Array::from(vec![1010, 2020, 3030]));
        assert!(
            arr_2.eq(&expected_2),
            "Expected b + d = [1010, 2020, 3030], got {arr_2:?}",
        );
    }

    #[test]
    #[expect(
        deprecated,
        reason = "covers the deprecated API during its retention period"
    )]
    fn test_is_used() {
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![],
            lit(true) as Arc<dyn PhysicalExpr>,
        ));

        // Initially, only one reference to the inner Arc exists
        assert!(
            !filter.is_used(),
            "Filter should not be used with only one inner reference"
        );

        // Simulate a consumer created via transformation (what happens during filter pushdown).
        // When filters are pushed down and transformed via reassign_expr_columns/transform_down,
        // with_new_children() is called which creates a new outer Arc but clones the inner Arc.
        let consumer1_expr = Arc::clone(&filter).with_new_children(vec![]).unwrap();
        let _consumer1 = consumer1_expr
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("Should be DynamicFilterPhysicalExpr");

        // Now the inner Arc is shared (inner_count = 2)
        assert!(
            filter.is_used(),
            "Filter should be used when inner Arc is shared with transformed consumer"
        );

        // Create another transformed consumer
        let consumer2_expr = Arc::clone(&filter).with_new_children(vec![]).unwrap();
        let _consumer2 = consumer2_expr
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("Should be DynamicFilterPhysicalExpr");

        assert!(
            filter.is_used(),
            "Filter should still be used with multiple consumers"
        );
    }

    /// Test that verifies the Hash/Eq contract is now satisfied (issue #19641 fix).
    ///
    /// After the fix, Hash uses Arc::as_ptr(&self.inner) which is stable across
    /// update() calls, fixing the HashMap key instability issue.
    #[test]
    fn test_hash_stable_after_update() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        // Create filter with initial value
        let filter =
            DynamicFilterPhysicalExpr::new(vec![], lit(true) as Arc<dyn PhysicalExpr>);

        // Compute hash BEFORE update
        let mut hasher_before = DefaultHasher::new();
        filter.hash(&mut hasher_before);
        let hash_before = hasher_before.finish();

        // Update changes the underlying expression
        filter
            .update(lit(false) as Arc<dyn PhysicalExpr>)
            .expect("Update should succeed");

        // Compute hash AFTER update
        let mut hasher_after = DefaultHasher::new();
        filter.hash(&mut hasher_after);
        let hash_after = hasher_after.finish();

        // FIXED: Hash should now be STABLE after update() because we use
        // Arc::as_ptr for identity-based hashing instead of expression content.
        assert_eq!(
            hash_before, hash_after,
            "Hash should be stable after update() - fix for issue #19641"
        );

        // Self-equality should still hold
        assert!(filter.eq(&filter), "Self-equality should hold");
    }

    /// Test that verifies separate DynamicFilterPhysicalExpr instances
    /// with the same expression are NOT equal (identity-based comparison).
    #[test]
    fn test_identity_based_equality() {
        // Create two separate filters with identical initial expressions
        let filter1 =
            DynamicFilterPhysicalExpr::new(vec![], lit(true) as Arc<dyn PhysicalExpr>);
        let filter2 =
            DynamicFilterPhysicalExpr::new(vec![], lit(true) as Arc<dyn PhysicalExpr>);

        // Different instances should NOT be equal even with same expression
        // because they have independent inner Arcs (different update lifecycles)
        assert!(
            !filter1.eq(&filter2),
            "Different instances should not be equal (identity-based)"
        );

        // Self-equality should hold
        assert!(filter1.eq(&filter1), "Self-equality should hold");
    }

    /// Test that hash is stable for the same filter instance.
    /// After the fix, hash uses Arc::as_ptr which is pointer-based.
    #[test]
    fn test_hash_stable_for_same_instance() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let filter =
            DynamicFilterPhysicalExpr::new(vec![], lit(true) as Arc<dyn PhysicalExpr>);

        // Compute hash twice for the same instance
        let hash1 = {
            let mut h = DefaultHasher::new();
            filter.hash(&mut h);
            h.finish()
        };
        let hash2 = {
            let mut h = DefaultHasher::new();
            filter.hash(&mut h);
            h.finish()
        };

        assert_eq!(hash1, hash2, "Same instance should have stable hash");

        // Update the expression
        filter
            .update(lit(false) as Arc<dyn PhysicalExpr>)
            .expect("Update should succeed");

        // Hash should STILL be the same (identity-based)
        let hash3 = {
            let mut h = DefaultHasher::new();
            filter.hash(&mut h);
            h.finish()
        };

        assert_eq!(
            hash1, hash3,
            "Hash should be stable after update (identity-based)"
        );
    }

    /// Verifies that `from_parts` rebuilds a `DynamicFilterPhysicalExpr`
    /// whose observable state (original children, remapped children,
    /// expression id, inner generation/expr/is_complete) matches the source
    /// filter.
    #[test]
    fn test_from_parts_preserves_state() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let col_a = col("a", &schema).unwrap();

        // Create a dynamic filter with children
        let expr = Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Gt,
            lit(10) as Arc<dyn PhysicalExpr>,
        ));
        let filter = DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            expr as Arc<dyn PhysicalExpr>,
        );

        // Add remapped children.
        let reassigned_schema = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));
        let reassigned = reassign_expr_columns(
            Arc::new(filter) as Arc<dyn PhysicalExpr>,
            &reassigned_schema,
        )
        .expect("reassign_expr_columns should succeed");
        let reassigned = reassigned
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("Expected dynamic filter after reassignment");

        reassigned
            .update(lit(42) as Arc<dyn PhysicalExpr>)
            .expect("Update should succeed");
        reassigned.mark_complete();

        // Capture the parts and reconstruct. `expression_id` rides in `inner`.
        let reconstructed = DynamicFilterPhysicalExpr::from_parts(
            reassigned.children.to_vec(),
            reassigned.remapped_children.as_ref().map(|r| r.to_vec()),
            reassigned.inner.read().clone(),
        );

        assert_eq!(reassigned.children, reconstructed.children);
        assert_eq!(
            reassigned.remapped_children,
            reconstructed.remapped_children,
        );
        assert_eq!(reassigned.expression_id(), reconstructed.expression_id());
        let r = reassigned.inner.read().clone();
        let c = reconstructed.inner.read().clone();
        assert_eq!(r.generation, c.generation);
        assert_eq!(r.is_complete, c.is_complete);
        assert_eq!(format!("{:?}", r.expr), format!("{:?}", c.expr));
    }

    #[tokio::test]
    async fn test_expression_id() {
        let source_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let col_a = col("a", &source_schema).unwrap();

        // Create a source filter
        let source = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            lit(true) as Arc<dyn PhysicalExpr>,
        ));
        let source_clone = Arc::clone(&source);

        // Create a derived filter by reassigning the source filter to a different schema.
        let derived_schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));
        let derived = reassign_expr_columns(
            Arc::clone(&source) as Arc<dyn PhysicalExpr>,
            &derived_schema,
        )
        .expect("reassign_expr_columns should succeed");

        let derived_expression_id = derived
            .expression_id()
            .expect("derived filter should have an expression id");
        let source_expression_id = source
            .expression_id()
            .expect("source filter should have an expression id");
        let source_clone_expression_id = source_clone
            .expression_id()
            .expect("source clone should have an expression id");

        assert_eq!(
            source_clone_expression_id, source_expression_id,
            "cloned filter should preserve its expression id",
        );

        assert_eq!(
            derived_expression_id, source_expression_id,
            "derived filters should carry forward the source expression id",
        );

        // `update()` rewrites the entire `Inner` struct in place; pin down
        // that the rewrite preserves `expression_id`.
        source
            .update(lit(99) as Arc<dyn PhysicalExpr>)
            .expect("update should succeed");
        assert_eq!(
            source.expression_id().unwrap(),
            source_expression_id,
            "update() must not change expression_id",
        );

        // `mark_complete()` also touches `Inner`; same invariant.
        source.mark_complete();
        assert_eq!(
            source.expression_id().unwrap(),
            source_expression_id,
            "mark_complete() must not change expression_id",
        );
    }

    /// Repeated `current()` at the same generation must return the exact same
    /// `Arc` — the cache serves without re-running `remap_children`.
    #[test]
    fn test_current_cache_hits_within_generation() {
        let table_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let col_a = col("a", &table_schema).unwrap();
        let expr = Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Gt,
            lit(10) as Arc<dyn PhysicalExpr>,
        ));
        // Force the remap path to actually run: give the filter a distinct
        // `remapped_children`. Without this, `remap_children` returns the
        // input Arc unchanged and every call is trivially pointer-equal.
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            expr as Arc<dyn PhysicalExpr>,
        ));
        let remapped_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let derived = reassign_expr_columns(
            Arc::clone(&filter) as Arc<dyn PhysicalExpr>,
            &remapped_schema,
        )
        .unwrap();
        let derived = derived
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("derived filter must be a DynamicFilterPhysicalExpr");

        // First call populates the cache. Second and third must return the
        // *same* Arc — proving `remap_children` did not run again.
        let first = derived.current().unwrap();
        let second = derived.current().unwrap();
        let third = derived.current().unwrap();
        assert!(
            Arc::ptr_eq(&first, &second),
            "current() should return the cached Arc within a generation",
        );
        assert!(Arc::ptr_eq(&second, &third));
    }

    /// `update()` bumps the generation; the next `current()` must return a
    /// fresh remapped expression, not the stale cached one.
    #[test]
    fn test_current_cache_invalidates_on_update() {
        let table_schema =
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let col_a = col("a", &table_schema).unwrap();
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            lit(10) as Arc<dyn PhysicalExpr>,
        ));
        // Remap to force the cache path.
        let derived = reassign_expr_columns(
            Arc::clone(&filter) as Arc<dyn PhysicalExpr>,
            &table_schema,
        )
        .unwrap();
        let derived = derived
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("derived filter must be a DynamicFilterPhysicalExpr");

        let before = derived.current().unwrap();
        // Bump the generation with a distinct expression.
        filter
            .update(Arc::new(BinaryExpr::new(
                Arc::clone(&col_a),
                Operator::Gt,
                lit(42) as Arc<dyn PhysicalExpr>,
            )) as Arc<dyn PhysicalExpr>)
            .unwrap();
        let after = derived.current().unwrap();
        assert!(
            !Arc::ptr_eq(&before, &after),
            "current() must return a fresh Arc after update() bumps the generation",
        );
        assert_ne!(format!("{before:?}"), format!("{after:?}"));
    }

    /// `with_new_children` produces a derived filter with its own cache slot;
    /// populating one filter's cache must not leak into the other.
    #[test]
    fn test_current_cache_is_per_derived_filter() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
        ]));
        // Original expression references `a`. Each derived filter remaps `a`
        // to a *different* column so remap_children returns distinct exprs
        // per filter (and thus distinct cached Arcs).
        let col_a = col("a", &schema).unwrap();
        let expr = Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Gt,
            lit(10) as Arc<dyn PhysicalExpr>,
        ));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            expr as Arc<dyn PhysicalExpr>,
        ));

        let d1 = Arc::clone(&filter)
            .with_new_children(vec![col("b", &schema).unwrap()])
            .unwrap();
        let d2 = Arc::clone(&filter)
            .with_new_children(vec![col("c", &schema).unwrap()])
            .unwrap();
        let d1 = d1.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        let d2 = d2.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();

        let d1_first = d1.current().unwrap();
        let d2_first = d2.current().unwrap();
        // Distinct remap_children paths produce distinct cached Arcs.
        assert!(!Arc::ptr_eq(&d1_first, &d2_first));
        assert_ne!(format!("{d1_first:?}"), format!("{d2_first:?}"));
        // Subsequent calls each hit their own cache.
        assert!(Arc::ptr_eq(&d1_first, &d1.current().unwrap()));
        assert!(Arc::ptr_eq(&d2_first, &d2.current().unwrap()));
    }

    #[test]
    fn test_update_clears_what_derived_filters_cached() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let col_a = col("a", &schema).unwrap();
        // What the expression holds, as a hash join's hash table.
        let held = lit(10) as Arc<dyn PhysicalExpr>;
        let expr = Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Gt,
            Arc::clone(&held),
        ));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            expr as Arc<dyn PhysicalExpr>,
        ));
        let derived = Arc::clone(&filter)
            .with_new_children(vec![col("b", &schema).unwrap()])
            .unwrap();
        let derived = derived.downcast_ref::<DynamicFilterPhysicalExpr>().unwrap();
        drop(derived.current().unwrap());
        drop(filter.current().unwrap());
        assert_eq!(Arc::strong_count(&held), 3);
        // An update frees the expression it replaces in every filter's cache, without
        // waiting for the next evaluation.
        filter.update(lit(true) as Arc<dyn PhysicalExpr>).unwrap();
        assert_eq!(Arc::strong_count(&held), 1);
        assert_eq!(derived.current().unwrap().to_string(), "true");
    }

    /// Stress-test the cache under concurrent readers and periodic writes.
    ///
    /// Motivation: prod scans run with tens/hundreds of partitions, each
    /// calling `current()` on the same `Arc<DynamicFilterPhysicalExpr>` per
    /// batch, while the producer (HashJoin build / TopK) fires `update()`
    /// on a separate task. A caching bug that only shows up under
    /// contention (torn read, ABA-style Arc lifetime issue, cache monotonicity
    /// violation) would be invisible in single-threaded tests. This test
    /// hot-loops many readers against a writer and asserts the invariants
    /// that matter:
    ///   1. `current()` never panics and always returns a valid `Arc`.
    ///   2. Cache generation never regresses (monotonic non-decreasing).
    ///   3. After the writer stops, the cache eventually converges to the
    ///      final `inner.generation`.
    #[test]
    fn test_current_cache_concurrent_readers_and_writer() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::thread;

        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let col_a = col("a", &schema).unwrap();
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_a)],
            lit(true) as Arc<dyn PhysicalExpr>,
        ));
        // Force the remap path: give the derived filter distinct
        // remapped_children so `current()` actually runs `remap_children`
        // instead of the short-circuit `Arc::clone(&expr)`.
        let derived =
            reassign_expr_columns(Arc::clone(&filter) as Arc<dyn PhysicalExpr>, &schema)
                .unwrap();
        // Re-wrap in Arc for cross-thread sharing.
        let derived: Arc<DynamicFilterPhysicalExpr> = Arc::new(
            derived
                .downcast_ref::<DynamicFilterPhysicalExpr>()
                .expect("derived is DynamicFilterPhysicalExpr")
                .clone_with_remapped_children_for_test(),
        );

        let stop = Arc::new(AtomicBool::new(false));
        const READERS: usize = 8;
        const READER_ITERS: usize = 5_000;
        const WRITER_ITERS: i32 = 200;

        let mut readers = Vec::with_capacity(READERS);
        for _ in 0..READERS {
            let d = Arc::clone(&derived);
            let stop = Arc::clone(&stop);
            readers.push(thread::spawn(move || {
                let mut last_seen_gen: u64 = 0;
                for _ in 0..READER_ITERS {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let expr = d.current().expect("current must not fail");
                    // Cheap sanity: the returned Arc's Debug must be
                    // formattable — proves it's a valid PhysicalExpr.
                    let _ = format!("{expr:?}");
                    // Cache generation observed by this reader must never
                    // decrease across successive calls on the same filter. An
                    // update empties the cache, which the next call fills.
                    let cached = d.current_cache.read().as_ref().map(|(g, _)| *g);
                    if let Some(cached) = cached {
                        assert!(
                            cached >= last_seen_gen,
                            "cache generation regressed: {cached} < {last_seen_gen}",
                        );
                        last_seen_gen = cached;
                    }
                }
            }));
        }

        let f_writer = Arc::clone(&filter);
        let writer = thread::spawn(move || {
            for i in 0..WRITER_ITERS {
                f_writer
                    .update(lit(i) as Arc<dyn PhysicalExpr>)
                    .expect("update must succeed");
                // Yield to give readers a chance to see intermediate states.
                thread::yield_now();
            }
        });

        writer.join().expect("writer thread panicked");
        stop.store(true, Ordering::Relaxed);
        for h in readers {
            h.join().expect("reader thread panicked");
        }

        // After the writer is done, one final `current()` should sync the
        // cache to the latest generation.
        let _ = derived.current().unwrap();
        let (cache_gen, _) = derived
            .current_cache
            .read()
            .as_ref()
            .expect("cache populated after final current()")
            .clone();
        let inner_gen = derived.inner.read().generation;
        assert_eq!(
            cache_gen, inner_gen,
            "final cache generation must match inner.generation",
        );
        // Writer bumps generation once per update, so final generation is
        // starting-generation + WRITER_ITERS. Starting is 1, so final is
        // WRITER_ITERS + 1.
        assert_eq!(inner_gen, WRITER_ITERS as u64 + 1);
    }
}
