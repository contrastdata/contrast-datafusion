// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Fused hash aggregation, unless `datafusion.execution.fused_aggregation` is turned off.
//!
//! `AggregateExec(FinalPartitioned) <- RepartitionExec(Hash) <- AggregateExec(Partial)` over
//! fixed-width and string group keys, with count / sum / avg and numeric or string min / max,
//! runs as one operator:
//!
//! - Fixed-width columns pack into one or two words. String keys add a hash and a pair of
//!   words per column. The aggregate states sit beside the key in the same row.
//! - Phase 1, one task per input partition, begins in the partial aggregation of the plan,
//!   which aggregates few groups fastest, a column at a time ([`Own`]). It leaves it where
//!   the groups are many: where that would stop aggregating, where nearly every row starts
//!   a group, and where its table outgrows the cache while the table below holds the groups
//!   that recur; and a run begins past it where most tasks of the last run of the plan left
//!   it. The groups it holds go to their partitions as states. From then on rows
//!   aggregate in a table small enough for the cache, where a group that finds no room puts
//!   another out, to the buffer of its partition. That suits keys that recur soon after
//!   they came. Where the table reduces little, rows go to their partitions directly, as
//!   raw rows: the key and the arguments, packed, which is less to write than their states.
//!   Where rows are grouped by one string key, and counted or only told apart, and share
//!   the strings of their batch, each string of a batch is hashed, looked up and sent on
//!   once, with its count.
//! - A group's partition is the output partition the exchange would send it to (so the output
//!   is hash partitioned as the plan says), split again by bits of the hash of its key. The
//!   number of destinations depends on the estimated input size and memory pool.
//! - Phase 2, one stream per output partition, splits large partitions by more hash bits
//!   to keep the final table in cache. It can skip the split when earlier partitions
//!   yielded few groups and the memory pool allows it. A group of one raw row is
//!   emitted from that row.
//! - The rows of the partitions are reserved in the memory pool. When the pool refuses them,
//!   phase 1 aggregates the partitions where they are (see [`compact`]). When that frees
//!   little, it spills packed partitions and phase 2 reads them back one at a time. If a
//!   separate null-key map is needed, disk is disabled, or the partial tables suggest
//!   that the final groups fit alongside retained strings, the plan's final aggregation
//!   streams partial states instead.
//! - A row with a null key column has a key with a bit for each column that is null, which
//!   may take a word more. Such rows are aggregated as the others are, but apart, in a
//!   table and in partitions of their own, so that the keys of the others stay as they are:
//!   most nullable columns hold no null. With this path disabled, a separate map handles
//!   null keys for plans with at most one string key and no string aggregates.
//! - Each string key or min / max state holds its length and first 4 bytes in one word,
//!   then the rest of a string of up to 12 bytes, or the address of a longer one. Phase 1
//!   borrows extrema from the input batch and flushes the winners to its arena before the
//!   batch goes away. Phase 2 borrows from those arenas or from spill replay buffers.
//!   String view results can share dense buffers; sparse results copy only live strings.
//!
//! The ordinary phase 2 path still accounts for its table after allocation. Only the
//! optional shortcut for large partitions needs the pool's approval in advance.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Decimal128Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, RecordBatch, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow::buffer::{Buffer, NullBuffer, OffsetBuffer};
use arrow::compute::{FilterBuilder, SortOptions, can_cast_types, cast, not};
use arrow::datatypes::{
    DataType, Decimal128Type, Float64Type, Int64Type, Schema, SchemaRef, UInt64Type,
};
use datafusion_common::hash_utils::{create_hashes, hash_primitive_value};
use datafusion_common::instant::Instant;
use datafusion_common::utils::memory::estimate_memory_size;
use datafusion_common::{DataFusionError, Result, exec_datafusion_err, exec_err};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryReclaimer, MemoryReservation,
};
use datafusion_execution::{TaskContext, async_try_stream};
use datafusion_expr::EmitTo;
use datafusion_functions_aggregate_common::accumulator::DecimalSumState;
use datafusion_physical_expr::aggregate::AggregateFunctionExpr;
use datafusion_physical_expr::expressions::{CastExpr, Column, Literal, case};
use datafusion_physical_expr::{Partitioning, PhysicalExpr};
use datafusion_physical_expr_common::distinct_views::distinct_view_counts;
use futures::StreamExt;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use tokio::sync::{oneshot, watch};

use super::aggregate_hash_table::{AggregateHashTable, PartialMarker};
use super::group_counts::GroupCounts;
use super::hash_stream::{
    CACHED_GROUPS, CacheFlush, FinalHashAggregateStream, skip_aggregation_probe,
};
use super::pool_share::PoolShare;
use super::skip_partial::SkipAggregationProbe;
use super::{AggregateExec, AggregateMode};
use crate::aggregates::order::GroupClusteringMode;
use crate::coop::TimeSlice;
use crate::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, Time,
};
use crate::repartition::distributor_channels::{
    DistributionReceiver, DistributionSender, channels,
};
use crate::repartition::{REPARTITION_RANDOM_STATE, RepartitionExec};
use crate::statistics::{StatisticsArgs, StatisticsContext};
use crate::stream::RecordBatchStreamAdapter;
use crate::{ExecutionPlan, ExecutionPlanProperties, SendableRecordBatchStream};

/// Whether phase 1 aggregates rows before it partitions them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Preagg {
    /// While its table reduces them.
    Auto,
    #[cfg_attr(not(test), expect(dead_code, reason = "only tests ask for it"))]
    Always,
    Never,
}

/// How a fused aggregation is tuned. The defaults are what measurements chose; tests set
/// others, as an extension of the session's configuration.
#[derive(Debug, Clone)]
pub(crate) struct Tuning {
    /// Upper bound on log2 of all partitions, subject to the required outputs.
    pub(crate) partition_bits: u32,
    /// Bytes of a phase 1 table.
    pub(crate) local_bytes: usize,
    /// Whether a task of phase 1 begins in the partial aggregation of the plan, which it
    /// leaves when that would stop aggregating: see [`Own`].
    pub(crate) own: bool,
    /// Whether a run begins where most tasks of the last run of the same plan ended up:
    /// past the partial aggregation if they left it.
    pub(crate) remembers: bool,
    /// Whether input statistics and the last run of a plan of the same shape
    /// guide a first run's decision to leave the partial aggregation.
    pub(crate) priors: bool,
    pub(crate) preagg: Preagg,
    /// The rows after which phase 1 decides whether its table reduces them. Sixteen times
    /// as many then go straight to their partitions before it tries its table again.
    pub(crate) probe_rows: usize,
    /// Phase 1 keeps its table while more than one row in this many of those that look up
    /// their group in it finds it there. A row with the key of the row before does not look:
    /// a run of equal keys makes one group in the partitions as well.
    pub(crate) min_hit_inverse: usize,
    /// Most slots a phase 2 table starts with.
    pub(crate) final_slots: usize,
    /// Whether string keys and string extrema are handled.
    pub(crate) strings: bool,
    /// Whether rows with a null key column are partitioned and aggregated as the others
    /// are, by keys with a bit for each column that is null. Otherwise, and where such
    /// keys take too many words, they are aggregated in one map.
    pub(crate) null_keys: bool,
    /// Whether rows that go straight to their partitions go as their key and arguments,
    /// to become states in phase 2.
    pub(crate) raw: bool,
    /// Target rows per split in phase 2. A small projected working set can
    /// avoid splitting a larger partition. Zero disables splitting.
    pub(crate) split_rows: usize,
    /// The most bytes of a spilled partition that are read at once if it does not fit whole.
    pub(crate) replay_bytes: usize,
    /// Whether partitions are aggregated in memory before any of them spills.
    pub(crate) compact: bool,
    /// For tests: the rows of input after which a task of phase 1 acts as if the memory pool
    /// had refused it.
    pub(crate) fallback_after_rows: usize,
    /// The groups with which the table of an ordinary final aggregation first hands over: see
    /// `Handover`.
    pub(crate) go_on_groups: usize,
    /// The bytes of states from which on a run that went on with a final aggregation sees
    /// whether their groups recur often.
    pub(crate) recur_bytes: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            partition_bits: 8,
            local_bytes: 64 << 10,
            own: true,
            remembers: true,
            priors: true,
            preagg: Preagg::Auto,
            probe_rows: 1 << 16,
            min_hit_inverse: 16,
            final_slots: 1 << 16,
            strings: true,
            null_keys: true,
            raw: true,
            split_rows: 16 << 10,
            replay_bytes: 64 << 20,
            compact: true,
            fallback_after_rows: usize::MAX,
            go_on_groups: CACHED_GROUPS,
            recur_bytes: 32 << 20,
        }
    }
}

/// A group key column: `width` bytes at `shift` of key word `word`, or a string pair at `word`.
#[derive(Debug, Clone)]
struct KeyCol {
    data_type: DataType,
    natural: DataType,
    width: usize,
    word: usize,
    shift: u32,
    string: bool,
    /// The word and the bit that say the column is null, in the keys of rows with a null
    /// key column. Its value is then zero.
    null: Option<(usize, u32)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    CountStar,
    Count,
    SumI64,
    SumU64,
    SumF64,
    /// Words: count, then the sum as f64.
    Avg,
    MinI64,
    MaxI64,
    MinU64,
    MaxU64,
    MinStr,
    MaxStr,
    /// Two words of unscaled sum, preceded for AVG by its non-null count.
    SumDecimal,
    AvgDecimal,
}

impl Kind {
    fn is_avg(self) -> bool {
        matches!(self, Self::Avg | Self::AvgDecimal)
    }
}

#[derive(Debug, Clone)]
struct Agg {
    kind: Kind,
    /// The argument; none for `count(*)`.
    expr: Option<Arc<dyn PhysicalExpr>>,
    /// The type the argument is cast to before it is aggregated, if not its own.
    cast_to: Option<DataType>,
    /// The first state word.
    off: usize,
    /// The bit of the flags word that says the state saw a value; 0 if it needs none.
    flag: u64,
    /// The type of the result.
    out: DataType,
    /// Only decimal AVG has a sum type different from its output and
    /// needs the registered aggregate to turn a state into a result.
    decimal_avg: Option<Box<DecimalAvg>>,
}

#[derive(Debug, Clone)]
struct DecimalAvg {
    sum_type: DataType,
    expr: Arc<AggregateFunctionExpr>,
}

impl DecimalAvg {
    fn evaluate(
        &self,
        counts: ArrayRef,
        sums: ArrayRef,
        groups: &[usize],
    ) -> Result<ArrayRef> {
        // One partial per group. Engines differ in rounding, scale-up
        // and overflow policy, even for identical input and output types.
        let mut avg = self.expr.create_groups_accumulator()?;
        avg.merge_batch(&[counts, sums], groups, groups.len())?;
        avg.evaluate(EmitTo::All)
    }
}

/// How a raw row keeps the argument of an aggregate: a row that went straight to its
/// partition, of the key words and then the arguments, packed.
#[derive(Debug, Clone)]
struct RawArg {
    /// What gives the values kept: the argument, or where the argument only widens an
    /// integer, that integer.
    expr: Arc<dyn PhysicalExpr>,
    /// The type its values are cast to before they are kept, if not their own.
    cast_to: Option<DataType>,
    /// The bytes of a value kept; 0 where only whether there is one matters.
    width: usize,
    word: usize,
    shift: u32,
    /// The bit that says the row has a value.
    valid_word: usize,
    valid_shift: u32,
    /// How a value kept becomes the 8 bytes the aggregate takes: its sign extended or
    /// not, then made a float or not.
    signed: bool,
    float: bool,
}

impl RawArg {
    /// The 8 bytes the aggregate takes, from the words of a raw row after its key.
    ///
    /// # Safety
    /// `words` is the address of the argument words of a raw row.
    #[inline(always)]
    unsafe fn value(&self, words: *const u64) -> u64 {
        if self.width == 0 {
            return 0;
        }
        // SAFETY: by the contract of this function.
        let bits = unsafe { *words.add(self.word) } >> self.shift;
        let unused = 64 - 8 * self.width as u32;
        let value = if self.signed {
            (((bits << unused) as i64) >> unused) as u64
        } else {
            (bits << unused) >> unused
        };
        match (self.float, self.signed) {
            (false, _) => value,
            (true, true) => (value as i64 as f64).to_bits(),
            (true, false) => (value as f64).to_bits(),
        }
    }
}

/// The layout of raw rows.
#[derive(Debug, Clone)]
struct RawPlan {
    /// The words after the key.
    words: usize,
    /// Per aggregate; none for `count(*)`.
    args: Vec<Option<RawArg>>,
    /// The bit phase 2 sets in a raw row whose group got a state: the row is no longer its
    /// group.
    dead_word: usize,
    dead_shift: u32,
}

impl RawPlan {
    /// Whether the raw row at `row`, of a key of `k` words, is no longer its group.
    ///
    /// # Safety
    /// `row` is the address of a raw row.
    #[inline(always)]
    unsafe fn dead(&self, row: usize, k: usize) -> bool {
        // SAFETY: by the contract of this function.
        unsafe {
            (*(row as *const u64).add(k + self.dead_word) >> self.dead_shift) & 1 != 0
        }
    }
}

#[derive(Clone, Copy, Debug, Hash)]
pub(super) struct TopKHint {
    pub(super) index: usize,
    pub(super) fetch: usize,
    pub(super) options: SortOptions,
    pub(super) keep_ties: bool,
}

/// What the tasks of phase 1 read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// Rows in any partition, which the plan aggregates, exchanges by their groups and
    /// aggregates again. One run makes all the output partitions.
    Exchanged,
    /// The states of partial aggregations that ran elsewhere, all those of a group in one
    /// partition. A run for each partition reads it and makes its groups.
    States,
    /// As [`Source::States`], but the rows themselves.
    Rows,
}

/// What the fused aggregation computes.
#[derive(Debug, Clone)]
pub(super) struct FusedPlan {
    input: Arc<dyn ExecutionPlan>,
    source: Source,
    /// The output partitions of the plan, which share its memory.
    streams: usize,
    /// The partial aggregation of the plan, in which the tasks of phase 1 begin.
    partial: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    /// The schema of the partial aggregation's output: the keys, then the states as the
    /// final aggregation of the plan reads them.
    state_schema: SchemaRef,
    group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    keys: Vec<KeyCol>,
    /// Fixed key words, including the hash when there are string keys.
    k: usize,
    /// String key columns, each two words after the fixed key (see [`view_words`]).
    string_count: usize,
    extrema: Vec<usize>,
    /// The group columns the exchange hashes.
    hash_cols: Vec<usize>,
    aggs: Vec<Agg>,
    topk: Option<(TopKHint, Count)>,
    /// The keys, as bits, of whose values the results need only which are null.
    counted_keys: u32,
    /// State words, the flags word included.
    w: usize,
    /// The state word of the flags, if any aggregate needs one.
    flags_off: Option<usize>,
    /// The output partitions a run makes.
    outputs: usize,
    sub_bits: u32,
    local_slots: usize,
    tuning: Tuning,
    /// How rows go straight to their partitions, where that takes less than their states.
    raw: Option<RawPlan>,
    /// The same aggregation of the rows with a null key column, whose keys have a bit for
    /// each column that is null: such rows have partitions of their own, after those of
    /// the other rows. None where those keys take too many words.
    nulls: Option<Arc<FusedPlan>>,
    /// Whether this is the plan of the rows with a null key column.
    of_nulls: bool,
    /// Whether the tasks of phase 1 begin in the partial aggregation of the plan: see
    /// [`Own`].
    begins_own: bool,
    /// Whether the statistics of the input put the groups of a task well past what the
    /// partial aggregation holds in the cache: see [`input_estimate`].
    many_groups: bool,
    /// Per-task headroom for testing a larger partial table on a first run.
    probe: ProbeBudget,
}

impl FusedPlan {
    /// The tasks of phase 1 of a run.
    fn tasks(&self) -> usize {
        match self.source {
            Source::Exchanged => self.input.output_partitioning().partition_count(),
            Source::States | Source::Rows => 1,
        }
    }
    /// The tasks and streams that share the memory of the plan.
    fn sharers(&self) -> usize {
        match self.source {
            Source::Exchanged => self.tasks(),
            Source::States | Source::Rows => self.streams,
        }
    }
    fn stride(&self) -> usize {
        self.kw() + self.w
    }
    /// The words of a row before its state.
    fn kw(&self) -> usize {
        self.k + 2 * self.string_count
    }
    fn string_offsets(&self) -> impl Iterator<Item = usize> + '_ {
        let kw = self.kw();
        (self.k..kw)
            .step_by(2)
            .chain(self.extrema.iter().map(move |off| kw + off))
    }
    fn subs(&self) -> usize {
        1 << self.sub_bits
    }
    /// The partitions of its rows.
    fn partitions(&self) -> usize {
        self.outputs * self.subs()
    }
    /// The first of them, among those of the run.
    fn first_partition(&self) -> usize {
        self.of_nulls as usize * self.partitions()
    }
    /// The slots of a table of phase 1: the largest power of two whose rows take no more
    /// than `local_bytes`.
    fn table_slots(&self) -> usize {
        let slots = (self.tuning.local_bytes / (self.stride() * 8)).max(1);
        (1usize << (usize::BITS - 1 - slots.leading_zeros())).clamp(1 << 8, 1 << 22)
    }
}

fn is_string(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

/// The key columns of `types` and the words their fixed-width columns take: each whole in
/// one word, in order, after the hash if one of the columns is a `string`. With `nulls`,
/// each column also has a bit that says it is null, in the first word with room.
fn key_cols(
    types: &[DataType],
    string: bool,
    nulls: bool,
) -> Option<(Vec<KeyCol>, usize)> {
    let first = string as usize;
    // The bits taken of each word.
    let mut used: Vec<u32> = vec![];
    let mut keys = vec![];
    for data_type in types {
        if is_string(data_type) {
            keys.push(KeyCol {
                data_type: data_type.clone(),
                natural: data_type.clone(),
                width: 0,
                word: 0,
                shift: 0,
                string: true,
                null: None,
            });
            continue;
        }
        let (width, natural) = key_layout(data_type)?;
        if natural != *data_type && !can_cast_types(&natural, data_type) {
            return None;
        }
        let bits = width as u32 * 8;
        if used.last().is_none_or(|used| used + bits > 64) {
            used.push(0);
        }
        let word = used.len() - 1;
        keys.push(KeyCol {
            data_type: data_type.clone(),
            natural,
            width,
            word: first + word,
            shift: used[word],
            string: false,
            null: None,
        });
        used[word] += bits;
    }
    if nulls {
        for col in &mut keys {
            let word = match used.iter().position(|used| *used < 64) {
                Some(word) => word,
                None => {
                    used.push(0);
                    used.len() - 1
                }
            };
            col.null = Some((first + word, used[word]));
            used[word] += 1;
        }
    }
    for (index, col) in keys.iter_mut().filter(|col| col.string).enumerate() {
        col.word = first + used.len() + 2 * index;
    }
    Some((keys, used.len()))
}

fn key_layout(data_type: &DataType) -> Option<(usize, DataType)> {
    use DataType::*;
    Some(match data_type {
        Int8 => (1, Int8),
        Int16 => (2, Int16),
        Int32 | Date32 | Time32(_) => (4, Int32),
        Int64 | Date64 | Time64(_) | Timestamp(_, _) | Duration(_) => (8, Int64),
        UInt8 => (1, UInt8),
        UInt16 => (2, UInt16),
        UInt32 => (4, UInt32),
        UInt64 => (8, UInt64),
        _ => return None,
    })
}

/// The output partitions from which on an aggregation by several strings stays fused although
/// its tasks stay in their partial tables. Measured with 8 and 28 tasks of 10,000 and 45,000
/// rows: with up to 16 outputs the ordinary operators took up to a quarter less time, with 64
/// as long or up to 1.8 times as long, and with 192 from 1.2 to 2.8 times as long.
const STRINGS_STAY_FUSED_OUTPUTS: usize = 48;

/// The fused plan of `agg`, a final aggregation, if the session asks for fused aggregation
/// and `agg` and what is below it are of the shape and the types it handles.
pub(super) fn try_plan(agg: &AggregateExec, context: &TaskContext) -> Option<FusedPlan> {
    plan_of(agg, context, false)
}

/// The fused plan that goes on with `agg` from where its table grew past the cache, if `agg`
/// reads all the rows of a group from one partition and is of the types that are handled.
pub(super) fn try_go_on(agg: &AggregateExec, context: &TaskContext) -> Option<FusedPlan> {
    plan_of(agg, context, true)
}

fn plan_of(
    agg: &AggregateExec,
    context: &TaskContext,
    goes_on: bool,
) -> Option<FusedPlan> {
    let session = context.session_config();
    // Rows hold addresses in 48 bits of a word, and values as their little-endian bytes.
    if !session.options().execution.fused_aggregation
        || cfg!(not(all(
            target_pointer_width = "64",
            target_endian = "little"
        )))
    {
        return None;
    }
    let cfg = session
        .get_extension::<Tuning>()
        .map(|tuning| (*tuning).clone())
        .unwrap_or_default();
    if agg.group_clustering_mode != GroupClusteringMode::None
        || agg.group_by().has_grouping_set()
        || agg.limit_options().is_some()
    {
        return None;
    }
    let exchange = agg
        .input()
        .downcast_ref::<RepartitionExec>()
        .filter(|_| agg.mode == AggregateMode::FinalPartitioned);
    let exchanged = exchange.and_then(|exchange| {
        exchange
            .input()
            .downcast_ref::<AggregateExec>()
            .filter(|partial| partial.mode == AggregateMode::Partial)
    });
    let source = match agg.mode {
        AggregateMode::FinalPartitioned if exchanged.is_some() => {
            if goes_on {
                return None;
            }
            Source::Exchanged
        }
        AggregateMode::Final | AggregateMode::FinalPartitioned if goes_on => {
            Source::States
        }
        AggregateMode::Single | AggregateMode::SinglePartitioned if goes_on => {
            Source::Rows
        }
        _ => return None,
    };
    // The aggregation whose states phase 1 makes or reads.
    let partial = match source {
        Source::Exchanged => exchanged?,
        Source::States => agg,
        Source::Rows => agg.final_counterpart().ok()?.partial.as_ref(),
    };
    if partial.group_clustering_mode != GroupClusteringMode::None
        || partial.group_by().has_grouping_set()
        || partial.limit_options().is_some()
        || partial.aggr_expr().len() != agg.aggr_expr().len()
    {
        return None;
    }
    let input = Arc::clone(partial.input());
    // The arguments of the aggregates, wherever they were evaluated, are of this schema.
    let input_schema = match source {
        Source::States => Arc::clone(&partial.input_schema),
        Source::Exchanged | Source::Rows => input.schema(),
    };
    let state_schema = match source {
        Source::States => input.schema(),
        Source::Exchanged | Source::Rows => partial.schema(),
    };
    let key_schema = match source {
        Source::States => &state_schema,
        Source::Exchanged | Source::Rows => &input_schema,
    };
    let schema = Arc::clone(&agg.schema);
    let group_exprs = partial.group_by().input_exprs();
    if group_exprs.is_empty() || group_exprs.len() > 32 {
        return None;
    }

    // Keys: each fixed-width column whole in one word, in order, followed by strings.
    let types = group_exprs
        .iter()
        .map(|expr| expr.data_type(key_schema).ok())
        .collect::<Option<Vec<_>>>()?;
    if (types.iter().zip(schema.fields()))
        .any(|(data_type, field)| field.data_type() != data_type)
    {
        return None;
    }
    let strings = types.iter().filter(|t| is_string(t)).count();
    if strings > 0 && !cfg.strings {
        return None;
    }
    // A string beside other keys can recur in many groups. The ordinary table can hold it once
    // for all of them, where phase 1 would copy it for each.
    if source != Source::Exchanged && strings > 0 && group_exprs.len() > 1 {
        return None;
    }
    let string = strings != 0;
    let (keys, fixed) = key_cols(&types, string, false)?;
    if fixed > 2 {
        return None;
    }
    let k = fixed + string as usize;
    let null_keys = (cfg.null_keys)
        .then(|| key_cols(&types, string, true))
        .flatten()
        .map(|(keys, fixed)| (keys, fixed + string as usize))
        .filter(|(_, k)| *k <= 4);

    let (hash_cols, outputs) = match (source, exchange) {
        (Source::Exchanged, Some(exchange)) => {
            let Partitioning::Hash(hash_exprs, outputs) = exchange.partitioning() else {
                return None;
            };
            if exchange.preserve_order() {
                return None;
            }
            let mut hash_cols = vec![];
            for expr in hash_exprs {
                let column = expr.downcast_ref::<Column>()?;
                if column.index() >= group_exprs.len() {
                    return None;
                }
                hash_cols.push(column.index());
            }
            (hash_cols, *outputs)
        }
        _ => ((0..group_exprs.len()).collect(), 1),
    };
    if source == Source::States
        && !group_exprs.iter().enumerate().all(|(i, expr)| {
            expr.downcast_ref::<Column>()
                .is_some_and(|c| c.index() == i)
        })
    {
        return None;
    }
    // The hash of a key with a string is made of the exchange's, which must be of all of it.
    if string && hash_cols != (0..group_exprs.len()).collect::<Vec<_>>() {
        return None;
    }

    // Match the partial states consumed by the ordinary final operator
    // on fallback, in lockstep with their expressions.
    let mut states = state_schema.fields().iter().skip(group_exprs.len());
    let mut aggs = vec![];
    let mut has_decimal = false;
    let mut w = 0usize;
    let mut flags = 0u32;
    for (i, aggr) in partial.aggr_expr().iter().enumerate() {
        if aggr.is_distinct() || !aggr.order_bys().is_empty() {
            return None;
        }
        let [arg]: [_; 1] = aggr.expressions().try_into().ok()?;
        // All supported aggregates ignore null arguments. Keep every group,
        // but let CASE evaluate the argument only for selected rows. This
        // also turns a filtered count(*) into a count of non-null values.
        // The original partial table already filters the states it hands over.
        let arg = if let Some(filter) = partial.filter_expr()[i]
            .as_ref()
            .filter(|_| source != Source::States)
        {
            case(None, vec![(Arc::clone(filter), arg)], None).ok()?
        } else {
            arg
        };
        let arg_type = arg.data_type(&input_schema).ok()?;
        let out = schema.field(group_exprs.len() + i).data_type().clone();
        let mut cast_to = None;
        let (kind, words, flagged) = match aggr.fun().name() {
            "count" => {
                if out != DataType::Int64 {
                    return None;
                }
                let star = arg
                    .downcast_ref::<Literal>()
                    .is_some_and(|literal| !literal.value().is_null());
                if star {
                    (Kind::CountStar, 1, false)
                } else {
                    (Kind::Count, 1, false)
                }
            }
            "sum" => match (&arg_type, &out) {
                (DataType::Decimal128(..), DataType::Decimal128(..)) => {
                    (Kind::SumDecimal, 2, true)
                }
                (DataType::Int64, DataType::Int64) => (Kind::SumI64, 1, true),
                (DataType::UInt64, DataType::UInt64) => (Kind::SumU64, 1, true),
                (DataType::Float64, DataType::Float64) => (Kind::SumF64, 1, true),
                _ => return None,
            },
            "avg" => match (&arg_type, &out) {
                (DataType::Decimal128(..), DataType::Decimal128(..)) => {
                    (Kind::AvgDecimal, 3, false)
                }
                (DataType::Float64, DataType::Float64) => (Kind::Avg, 2, false),
                _ => return None,
            },
            name @ ("min" | "max")
                if cfg.strings && is_string(&arg_type) && out == arg_type =>
            {
                (
                    if name == "min" {
                        Kind::MinStr
                    } else {
                        Kind::MaxStr
                    },
                    2,
                    true,
                )
            }
            name @ ("min" | "max") => {
                if out != arg_type {
                    return None;
                }
                let (_, natural) = key_layout(&arg_type)?;
                let unsigned = matches!(
                    natural,
                    DataType::UInt8
                        | DataType::UInt16
                        | DataType::UInt32
                        | DataType::UInt64
                );
                let wide = if unsigned {
                    DataType::UInt64
                } else {
                    DataType::Int64
                };
                if wide != arg_type {
                    if !can_cast_types(&arg_type, &wide)
                        || !can_cast_types(&wide, &arg_type)
                    {
                        return None;
                    }
                    cast_to = Some(wide);
                }
                let kind = match (name, unsigned) {
                    ("min", false) => Kind::MinI64,
                    ("max", false) => Kind::MaxI64,
                    ("min", true) => Kind::MinU64,
                    _ => Kind::MaxU64,
                };
                (kind, 1, true)
            }
            _ => return None,
        };
        if kind.is_avg() {
            let count = states.next()?;
            if count.data_type() != &DataType::UInt64
                || (kind == Kind::AvgDecimal && !count.is_nullable())
            {
                return None;
            }
        }
        let state = states.next()?;
        if kind != Kind::AvgDecimal && state.data_type() != &out {
            return None;
        }
        let mut decimal_avg = None;
        if matches!(kind, Kind::SumDecimal | Kind::AvgDecimal) {
            has_decimal = true;
            // Keep reducing wide string keys in the ordinary partial table.
            // Each string adds two words and can require an arena copy for
            // every row that bypasses the small phase-one table.
            if strings > 1 {
                return None;
            }
            let final_expr = match source {
                Source::Rows => &agg.final_counterpart().ok()?.aggregate.aggr_expr()[i],
                Source::Exchanged | Source::States => &agg.aggr_expr()[i],
            };
            // AVG can require a Decimal256 sum even with a Decimal128 result.
            let (
                DataType::Decimal128(_, input_scale),
                DataType::Decimal128(_, sum_scale),
            ) = (&arg_type, state.data_type())
            else {
                return None;
            };
            if input_scale != sum_scale
                || !state.is_nullable()
                || final_expr.fun() != aggr.fun()
            {
                return None;
            }
            match (kind, DecimalSumState::from_field(state)?) {
                (Kind::SumDecimal, DecimalSumState::Sum) => {}
                (Kind::AvgDecimal, DecimalSumState::Average)
                    if final_expr.groups_accumulator_supported() =>
                {
                    decimal_avg = Some(Box::new(DecimalAvg {
                        sum_type: state.data_type().clone(),
                        expr: Arc::clone(final_expr),
                    }));
                }
                _ => return None,
            }
        }
        let flag = if flagged {
            if flags >= 64 {
                return None;
            }
            flags += 1;
            1u64 << (flags - 1)
        } else {
            0
        };
        aggs.push(Agg {
            kind,
            expr: (kind != Kind::CountStar).then_some(arg),
            cast_to,
            off: w,
            flag,
            out,
            decimal_avg,
        });
        w += words;
    }
    let flags_off = (flags > 0).then_some(w);
    if flags_off.is_some() {
        w += 1;
    }

    if states.next().is_some()
        || (0..group_exprs.len())
            .any(|i| state_schema.field(i).data_type() != schema.field(i).data_type())
    {
        return None;
    }

    let extrema = aggs
        .iter()
        .filter(|agg| matches!(agg.kind, Kind::MinStr | Kind::MaxStr))
        .map(|agg| agg.off)
        .collect::<Vec<_>>();
    if null_keys.is_none() && (strings > 1 || !extrema.is_empty()) {
        return None;
    }
    // The map of the groups with null keys takes no states, and the least or greatest strings
    // of the groups are copied like keys.
    if source != Source::Exchanged && (null_keys.is_none() || !extrema.is_empty()) {
        return None;
    }
    let raw = (cfg.raw && source != Source::States && !string && extrema.is_empty())
        .then(|| raw_plan(&aggs, &input_schema))
        .flatten()
        .filter(|raw| raw.words < w);

    // The states of groups with a null key column go to partitions of their own.
    let begins_own = source == Source::Exchanged
        && cfg.own
        && cfg.preagg == Preagg::Auto
        && null_keys.is_some();
    let ended = partial.group_counts.fused_left(partial);
    // When the ordinary table kept the groups last time, routing wide
    // states through phase two again saves little work. With many outputs the
    // exchange between the ordinary operators costs more than that: it cuts what
    // each task has into a small batch for each of them.
    if begins_own
        && cfg.remembers
        && (has_decimal || (strings > 1 && outputs < STRINGS_STAY_FUSED_OUTPUTS))
        && extrema.is_empty()
        && ended.is_some_and(|ended| !ended.left && ended.tries.is_none())
    {
        return None;
    }
    let topk = agg
        .fused_topk
        .filter(|hint| {
            // A decimal finalizer can report overflow even in a pruned group.
            !aggs.iter().any(|a| a.kind == Kind::AvgDecimal)
                && session.options().optimizer.enable_topk_aggregation
                && aggs
                    .get(hint.index)
                    .is_some_and(|aggregate| aggregate.out.is_integer())
        })
        .map(|hint| {
            (
                hint,
                MetricBuilder::new(&agg.metrics).global_counter("fused_topk_pruned"),
            )
        });
    let estimate = if begins_own && cfg.priors {
        input_estimate(partial)
    } else {
        None
    };
    // If each task can combine most of its input, the ordinary partial
    // table already evaluates just the selected rows. Avoid repacking its
    // states unless statistics put the groups past the cache and suggest
    // at least as many distinct keys as one task reads rows.
    if source != Source::States
        && cfg.priors
        && partial.filter_expr().iter().any(Option::is_some)
    {
        let estimate = estimate.as_ref()?;
        let tasks = input.output_partitioning().partition_count().max(1);
        if !estimate.many_groups || estimate.groups? < estimate.rows.div_ceil(tasks) {
            return None;
        }
    }
    let streams = agg
        .properties()
        .output_partitioning()
        .partition_count()
        .max(1);
    let sub_bits = cfg
        .partition_bits
        .saturating_sub(streams.next_power_of_two().trailing_zeros())
        .min(12);
    let mut plan = FusedPlan {
        input,
        source,
        streams,
        partial: match (source, exchange) {
            (Source::Exchanged, Some(exchange)) => Arc::clone(exchange.input()),
            _ => Arc::new(partial.clone()),
        },
        schema,
        state_schema,
        group_exprs,
        keys,
        k,
        string_count: strings,
        extrema,
        hash_cols,
        aggs,
        topk,
        counted_keys: agg.counted_keys,
        w,
        flags_off,
        outputs,
        sub_bits,
        local_slots: 0,
        tuning: cfg,
        raw,
        nulls: None,
        of_nulls: false,
        begins_own,
        many_groups: estimate.as_ref().is_some_and(|e| e.many_groups),
        probe: ProbeBudget::default(),
    };
    if let Some(estimate) = estimate {
        let row_bytes = plan.stride() * 8;
        let bytes = estimate.rows.saturating_mul(row_bytes);
        let (limit, window) = spill::limits(context, outputs, plan.tuning.replay_bytes);
        let tasks = plan.input.output_partitioning().partition_count().max(1);
        plan.probe = estimate.probe_budget(
            tasks,
            row_bytes,
            limit,
            plan.string_count == 0 && plan.extrema.is_empty(),
        );
        if has_decimal && !estimate.fuse_decimal(outputs, row_bytes, window) {
            return None;
        }
        // When the key is estimated to be unique, aggregating the partitions
        // again cannot save space and can expand raw rows into wider states.
        // A product of distinct counts can easily overestimate the number of
        // groups for correlated columns. Only use a single column's estimate.
        if plan.group_exprs.len() == 1
            && estimate.rows > 0
            && estimate.groups == Some(estimate.rows)
        {
            plan.tuning.compact = false;
        }
        plan.sub_bits = sub_partition_bits(outputs, sub_bits, bytes, window);
    }
    plan.local_slots = plan.table_slots();
    if let Some((keys, k)) = null_keys {
        let mut nulls = FusedPlan {
            keys,
            k,
            of_nulls: true,
            ..plan.clone()
        };
        nulls.local_slots = nulls.table_slots();
        plan.nulls = Some(Arc::new(nulls));
    }
    Some(plan)
}

/// Limit the number of concurrent writes in phase 1. Keep at least four
/// sub-partitions per output and about 32 partitions in total where possible.
/// Limit the average amount to split at once to 16 MiB of packed rows.
/// With a smaller memory pool, aim for three quarters of a replay window,
/// leaving space for skew and framing as in spill::Layout. Underestimates
/// are fine, since reduction and spill replay can split large partitions.
fn sub_partition_bits(outputs: usize, mut bits: u32, bytes: usize, window: usize) -> u32 {
    let target = (window * 3 / 4).min(16 << 20);
    while bits > 2
        && outputs << bits > 32
        && bytes.div_ceil(outputs << (bits - 1)) <= target
    {
        bits -= 1;
    }
    bits
}

struct InputEstimate {
    rows: usize,
    /// Distinct group keys across all tasks, when column statistics allow it.
    groups: Option<usize>,
    many_groups: bool,
}

/// Per-task limits for a first run. The larger probe is optional, even
/// when the estimates fit, since the pool can be busy at execution time.
#[derive(Clone, Copy, Debug, Default)]
struct ProbeBudget {
    staging: usize,
    reducing: usize,
}

/// How the producers start, decided once for the whole run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase1Start {
    /// Start in the ordinary partial aggregation with an optional probe limit.
    Partial(Option<usize>),
    /// Send rows straight to the fused partitions.
    Partition,
}

impl ProbeBudget {
    fn admit(&self, tasks: usize, reservation: &MemoryReservation) -> Phase1Start {
        if self.reducing <= self.staging {
            return Phase1Start::Partial(Some(self.staging));
        }
        // Release the temporary reservation before individual tables
        // start charging their actual growth.
        if reservation
            .new_empty()
            .try_grow_optional(self.reducing.saturating_mul(tasks))
            .is_ok()
        {
            Phase1Start::Partial(Some(self.reducing))
        } else if self.staging > 0 {
            Phase1Start::Partial(Some(self.staging))
        } else {
            // With no staging allowance, abandoning a small reducing
            // sample can make spill stream into another table just
            // when the pool has refused the memory for it.
            Phase1Start::Partition
        }
    }
}

impl InputEstimate {
    /// A task normally has to leave room for staging every input row in
    /// case it abandons its partial table. This can rule out the very table
    /// that would keep a large, repetitive input from spilling.
    fn probe_budget(
        &self,
        tasks: usize,
        row_bytes: usize,
        limit: usize,
        fixed_width: bool,
    ) -> ProbeBudget {
        let input = self.rows.saturating_mul(row_bytes);
        let mut probe = ProbeBudget {
            staging: FALLBACK_BYTES.min((limit / 2).saturating_sub(input) / tasks),
            reducing: 0,
        };

        // Charge every task for the full set of groups. The packed row
        // width does not include out-of-line strings.
        let Some(groups) = self.groups.filter(|&n| fixed_width && n > 0) else {
            return probe;
        };
        let packed = groups.saturating_mul(row_bytes);
        // Model the index as a group id and hash, as in the primitive
        // grouping table, plus the packed key and state per group.
        let Ok(table) = estimate_memory_size::<(usize, u64)>(groups, packed) else {
            return probe;
        };

        // As in DuckDB, compare growth with the duplicate bytes it saves.
        // Allow a second copy during resize or handoff. The combined peak
        // must still leave half the pool for other operators and replay.
        let budget = FALLBACK_BYTES.min(limit / 4 / tasks);
        let saved = (self.rows / tasks)
            .saturating_sub(groups)
            .saturating_mul(row_bytes);
        if table <= budget && saved >= 2 * table && 2 * table > probe.staging {
            probe.reducing = 2 * budget;
        }
        probe
    }

    /// A small group set stays in the ordinary partial table. At the other
    /// extreme, if even one packed state per group would exceed a replay
    /// window per output, prefer a streaming merge to holding back all the
    /// decimal states until phase two. Unknown cardinality leaves the choice
    /// to the runtime probes. Estimates never determine arithmetic width.
    fn fuse_decimal(&self, outputs: usize, row_bytes: usize, window: usize) -> bool {
        self.groups.is_none_or(|groups| {
            groups > CACHED_GROUPS
                && groups.div_ceil(outputs).saturating_mul(row_bytes) <= window
        })
    }
}

/// Estimate input rows and whether a task sees more than twice as many groups
/// as the partial aggregation holds in cache. Missing distinct counts still
/// allow sizing partitions from the row count.
fn input_estimate(partial: &AggregateExec) -> Option<InputEstimate> {
    let input = partial.input();
    let stats = StatisticsContext::new()
        .compute(input.as_ref(), &StatisticsArgs::new())
        .ok()?;
    let rows = *stats.num_rows.get_value()?;
    let tasks = input.output_partitioning().partition_count().max(1);
    let groups =
        partial
            .group_expr()
            .expr()
            .iter()
            .try_fold(1usize, |groups, (expr, _)| {
                let column = expr.downcast_ref::<Column>()?.index();
                let distinct = stats
                    .column_statistics
                    .get(column)?
                    .distinct_count
                    .get_value()?;
                Some(groups.saturating_mul(*distinct))
            });
    let many = groups.is_some_and(|groups| groups.min(rows / tasks) > 2 * CACHED_GROUPS);
    Some(InputEstimate {
        rows,
        groups: groups.map(|n| n.min(rows)),
        many_groups: many,
    })
}

/// The layout of the raw rows of `aggs`.
fn raw_plan(aggs: &[Agg], input_schema: &Schema) -> Option<RawPlan> {
    let bytes = |data_type: &DataType| match data_type {
        DataType::Int8 | DataType::UInt8 => Some(1),
        DataType::Int16 | DataType::UInt16 => Some(2),
        DataType::Int32 | DataType::UInt32 => Some(4),
        DataType::Int64 | DataType::UInt64 => Some(8),
        _ => None,
    };
    let is_signed = |data_type: &DataType| {
        matches!(
            data_type,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
        )
    };
    // Whether an integer of `from` becomes the same value of `to` by extending it, and then
    // for a float by converting it.
    // Unsigned arguments are kept as the 8 bytes the aggregate takes.
    let widens = |from: &DataType, to: &DataType| {
        bytes(from).is_some()
            && is_signed(from)
            && matches!(to, DataType::Float64 | DataType::Int64)
    };
    let mut args = vec![];
    for agg in aggs {
        let Some(expr) = &agg.expr else {
            args.push(None);
            continue;
        };
        let arg_type = expr.data_type(input_schema).ok()?;
        let mut arg = RawArg {
            expr: Arc::clone(expr),
            cast_to: agg.cast_to.clone(),
            width: 8,
            word: 0,
            shift: 0,
            valid_word: 0,
            valid_shift: 0,
            signed: false,
            float: false,
        };
        // The type the aggregate takes.
        let taken = agg.cast_to.as_ref().unwrap_or(&arg_type);
        if agg.kind == Kind::Count {
            arg.width = 0;
            arg.cast_to = None;
        } else if widens(&arg_type, taken) {
            arg.width = bytes(&arg_type)?;
            arg.signed = is_signed(&arg_type);
            arg.float = taken == &DataType::Float64;
            arg.cast_to = None;
        } else if agg.cast_to.is_none()
            && let Some(cast) = expr.downcast_ref::<CastExpr>()
            && let Ok(inner) = cast.expr().data_type(input_schema)
            && cast.cast_type() == &arg_type
            && widens(&inner, &arg_type)
        {
            arg.expr = Arc::clone(cast.expr());
            arg.width = bytes(&inner)?;
            arg.signed = is_signed(&inner);
            arg.float = arg_type == DataType::Float64;
        } else if !matches!(
            taken,
            DataType::Int64 | DataType::UInt64 | DataType::Float64
        ) {
            return None;
        }
        args.push(Some(arg));
    }
    // The values, then the bits that say there is one, each in the first word with room.
    let mut used: Vec<u32> = vec![];
    let mut place = |bits: u32| {
        let word = match used.iter().position(|used| used + bits <= 64) {
            Some(word) => word,
            None => {
                used.push(0);
                used.len() - 1
            }
        };
        used[word] += bits;
        (word, used[word] - bits)
    };
    for arg in args.iter_mut().flatten() {
        if arg.width > 0 {
            (arg.word, arg.shift) = place(arg.width as u32 * 8);
        }
    }
    for arg in args.iter_mut().flatten() {
        (arg.valid_word, arg.valid_shift) = place(1);
    }
    let (dead_word, dead_shift) = place(1);
    Some(RawPlan {
        words: used.len(),
        args,
        dead_word,
        dead_shift,
    })
}

/// Asks for the cache line at `address`, which need not be valid.
#[inline(always)]
fn prefetch(address: *const u64) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch reads nothing and faults on nothing.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(address.cast::<i8>());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = address;
}

/// How many rows ahead of the one it handles a loop asks for the memory of.
const AHEAD: usize = 16;

#[inline(always)]
fn mix(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^ (k >> 33)
}

/// The hash of a key: of a key with a string, its first word.
#[inline(always)]
fn hash_of<const K: usize>(key: &[u64; K], string: bool) -> u64 {
    if string { key[0] } else { hash_key(key) }
}

/// Whether the `len` bytes at `a` and at `b` are equal.
///
/// # Safety
/// Both are readable for `len` bytes, if it is not 0.
#[inline(always)]
unsafe fn bytes_eq(a: *const u8, b: *const u8, len: usize) -> bool {
    // SAFETY: by the contract of this function.
    len == 0
        || unsafe {
            std::slice::from_raw_parts(a, len) == std::slice::from_raw_parts(b, len)
        }
}

/// The most bytes of a string that its row holds itself.
const INLINE_BYTES: usize = 12;
const MAX_VIEW_BUFFERS: usize = 64;

/// The two words of the string of a key, as the 16 bytes of an Arrow string view: the
/// length and the first 4 bytes, then the rest of a string of up to [`INLINE_BYTES`] bytes,
/// zero beyond its end. The second word of a longer string is the address of a copy.
#[inline(always)]
fn view_words(view: u128) -> (u64, u64) {
    (view as u64, (view >> 64) as u64)
}

/// The view of the `len` bytes at `text`, with the bytes after the first 4 of a string of
/// more than [`INLINE_BYTES`] bytes left to the caller.
///
/// # Safety
/// `text` is readable for `len` bytes, if it is not 0.
#[inline(always)]
unsafe fn make_view(text: *const u8, len: usize) -> u128 {
    let mut bytes = [0u8; 16];
    let take = if len > INLINE_BYTES { 4 } else { len };
    // SAFETY: `text` has `len` >= `take` bytes, and `bytes` 12 after its first 4.
    unsafe { std::ptr::copy_nonoverlapping(text, bytes.as_mut_ptr().add(4), take) };
    u128::from_le_bytes(bytes) | len as u128
}

/// The length of the string of a key, from its first string word.
#[inline(always)]
fn string_len(word: u64) -> usize {
    word as u32 as usize
}

/// The bytes of the string of the row at `row`, whose string words are words `k - 1` and
/// `k`: in the row where it holds them, or at the address its second word holds.
///
/// # Safety
/// `row` is that of a row of `k + 1` readable words, whose long string is readable.
#[inline(always)]
unsafe fn string_bytes<'a>(row: *const u64, k: usize) -> &'a [u8] {
    // SAFETY: by the contract of this function.
    unsafe {
        let len = string_len(*row.add(k - 1));
        let text = if len <= INLINE_BYTES {
            row.add(k - 1).cast::<u8>().add(4)
        } else {
            *row.add(k) as *const u8
        };
        if len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(text, len)
        }
    }
}

/// Compares the string columns after matching the fixed key words.
///
/// # Safety
/// Each key has `count` readable pairs and readable long strings.
#[inline(always)]
unsafe fn same_strings(left: *const u64, right: *const u64, count: usize) -> bool {
    // SAFETY: by the contract of this function.
    unsafe {
        (0..count).all(|index| {
            let left = left.add(2 * index);
            let right = right.add(2 * index);
            let len = string_len(*left);
            let (lhs, rhs) = (*left.add(1), *right.add(1));
            *left == *right
                && (lhs == rhs
                    || (len > INLINE_BYTES
                        && bytes_eq(
                            (lhs as *const u8).add(4),
                            (rhs as *const u8).add(4),
                            len - 4,
                        )))
        })
    }
}

/// Whether two keys whose fixed words match have strings of the same lengths and first
/// bytes: all that is known of long ones without reading them. Of keys that match so, all
/// match each other.
///
/// # Safety
/// Each key has `count` readable pairs.
#[inline(always)]
unsafe fn alike_strings(left: *const u64, right: *const u64, count: usize) -> bool {
    // SAFETY: by the contract of this function.
    unsafe {
        (0..count).all(|index| {
            let (left, right) = (left.add(2 * index), right.add(2 * index));
            *left == *right
                && (string_len(*left) > INLINE_BYTES || *left.add(1) == *right.add(1))
        })
    }
}

#[inline]
unsafe fn update_extreme(
    kind: Kind,
    flag: u64,
    flags: *mut u64,
    held: *mut u64,
    value: *const u64,
) {
    unsafe {
        if *flags & flag != 0 {
            let prefix = |word: u64| ((word >> 32) as u32).swap_bytes();
            let order = prefix(*value)
                .cmp(&prefix(*held))
                .then_with(|| string_bytes(value, 1).cmp(string_bytes(held, 1)));
            let wins = if kind == Kind::MinStr {
                order.is_lt()
            } else {
                order.is_gt()
            };
            if !wins {
                return;
            }
        }
        *held.cast::<[u64; 2]>() = *value.cast::<[u64; 2]>();
        *flags |= flag;
    }
}

/// The bytes of the strings of groups, in blocks that never move.
#[derive(Default)]
struct Arena {
    full: Vec<Vec<u8>>,
    cur: Vec<u8>,
    /// The bytes of its blocks.
    bytes: usize,
}

impl Arena {
    /// The string words `pair` with the string itself copied here, if it is a long one.
    ///
    /// The words have to come from memory that is in the cache, and not from where they are
    /// written to: where the copy of the next string goes depends on the length of this one, so
    /// that each row would wait for the memory of the row before it.
    ///
    /// # Safety
    /// The string of `pair` is readable.
    #[inline(always)]
    unsafe fn own_string(&mut self, pair: [u64; 2]) -> [u64; 2] {
        let [first, second] = pair;
        let len = string_len(first);
        if len > INLINE_BYTES {
            // SAFETY: by the contract of this function, `second` is the address of `len` bytes.
            [first, unsafe { self.put(second as *const u8, len) } as u64]
        } else {
            pair
        }
    }

    /// Copies `count` pairs of string words, and the strings of the long ones here.
    ///
    /// # Safety
    /// `from` is readable and `to` writable for `count` pairs, and the strings are readable.
    #[inline(always)]
    unsafe fn copy_keys(&mut self, from: *const u64, to: *mut u64, count: usize) {
        for index in 0..count {
            // SAFETY: by the contract of this function.
            unsafe {
                let pair = from.add(2 * index).cast::<[u64; 2]>().read();
                let pair = self.own_string(pair);
                to.add(2 * index).cast::<[u64; 2]>().write(pair);
            }
        }
    }

    /// Copies `len` bytes from `from`, and returns the address of the copy.
    ///
    /// # Safety
    /// `from` is readable for `len` bytes, if it is not 0.
    #[inline(always)]
    unsafe fn put(&mut self, from: *const u8, len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        if self.cur.len() + len > self.cur.capacity() {
            self.next_block(len);
        }
        let at = self.cur.len();
        // SAFETY: the block has room for `len` more bytes.
        unsafe {
            let to = self.cur.as_mut_ptr().add(at);
            std::ptr::copy_nonoverlapping(from, to, len);
            self.cur.set_len(at + len);
            to as usize
        }
    }

    /// Frees the strings, keeping the current block for the next ones.
    fn clear(&mut self) {
        self.full.clear();
        self.cur.clear();
        self.bytes = self.cur.capacity();
    }

    #[cold]
    #[inline(never)]
    fn next_block(&mut self, len: usize) {
        let done = std::mem::replace(&mut self.cur, Vec::with_capacity(len.max(1 << 18)));
        self.bytes += self.cur.capacity();
        if !done.is_empty() {
            self.full.push(done);
        }
    }
}

/// Where the strings of a column of a batch are: their lengths and addresses.
enum Strings<'a> {
    View(&'a arrow::array::StringViewArray),
    Small(&'a arrow::array::StringArray),
    Large(&'a arrow::array::LargeStringArray),
}

impl<'a> Strings<'a> {
    fn new(array: &'a ArrayRef) -> Self {
        match array.data_type() {
            DataType::Utf8View => Self::View(array.as_string_view()),
            DataType::Utf8 => Self::Small(array.as_string::<i32>()),
            _ => Self::Large(array.as_string::<i64>()),
        }
    }

    /// The length and the address of the string of `row`, which holds while the array does.
    #[inline(always)]
    fn get(&self, row: usize) -> (usize, usize) {
        match self {
            Self::View(array) => {
                let view = &array.views()[row];
                let len = *view as u32 as usize;
                if len <= 12 {
                    (len, std::ptr::from_ref::<u128>(view) as usize + 4)
                } else {
                    let buffer = (*view >> 64) as u32 as usize;
                    let offset = (*view >> 96) as u32 as usize;
                    (len, array.data_buffers()[buffer].as_ptr() as usize + offset)
                }
            }
            Self::Small(array) => {
                let offsets = array.value_offsets();
                let (lo, hi) = (offsets[row] as usize, offsets[row + 1] as usize);
                (hi - lo, array.value_data().as_ptr() as usize + lo)
            }
            Self::Large(array) => {
                let offsets = array.value_offsets();
                let (lo, hi) = (offsets[row] as usize, offsets[row + 1] as usize);
                (hi - lo, array.value_data().as_ptr() as usize + lo)
            }
        }
    }

    #[inline(always)]
    fn pair(&self, row: usize) -> [u64; 2] {
        let (view, address) = self.view(row);
        let (first, tail) = view_words(view);
        [
            first,
            if string_len(first) <= INLINE_BYTES {
                tail
            } else {
                address as u64
            },
        ]
    }

    /// The view of the string of `row` (see [`view_words`]), and the address of its bytes.
    #[inline(always)]
    fn view(&self, row: usize) -> (u128, usize) {
        if let Self::View(array) = self {
            let view = array.views()[row];
            let len = view as u32 as usize;
            if len <= INLINE_BYTES {
                // The bytes after the string are not said to be zero.
                let view = if len == 0 {
                    0
                } else {
                    view & (u128::MAX >> (8 * (INLINE_BYTES - len)))
                };
                return (
                    view,
                    std::ptr::from_ref::<u128>(&array.views()[row]) as usize + 4,
                );
            }
            // Its first word is the length and the first 4 bytes.
            return (view, self.get(row).1);
        }
        let (len, address) = self.get(row);
        // SAFETY: the string of `row` is `len` readable bytes at `address`.
        (unsafe { make_view(address as *const u8, len) }, address)
    }
}

#[inline(always)]
fn hash_key<const K: usize>(key: &[u64; K]) -> u64 {
    use datafusion_common::hash_utils::{QualityRandomState, RandomState};
    use std::hash::BuildHasher;

    if K == 1 {
        return mix(key[0]);
    }
    // The partitioner already used the low bits of its own hash. Mix the
    // packed words independently, with a final quality round so even keys
    // differing only in the last word spread across slots within a partition.
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    let state = RandomState::with_seed(SEED);
    let mut hash = 0;
    for word in &key[..K - 1] {
        hash = state.hash_one(hash ^ word);
    }
    QualityRandomState::with_seed(SEED).hash_one(hash ^ key[K - 1])
}

/// The rows of one partition from one task, in blocks that double up to a limit and never move.
#[derive(Default)]
struct PartBuf {
    full: Vec<Vec<u64>>,
    cur: Vec<u64>,
    rows: usize,
    /// The bytes reserved for the blocks.
    bytes: usize,
    /// The strings its rows point to, once a task left it: freed with the last rows that do.
    strings: Option<Arc<HandedStrings>>,
    /// Whether its rows are groups that a round of [`compact`] left.
    compacted: bool,
}

/// The strings of a task's arena, and their reservation, from when the task leaves the rows
/// that point to them: they are freed when the last of those rows is.
struct HandedStrings {
    buffers: Vec<Buffer>,
    _reservation: MemoryReservation,
}

impl PartBuf {
    /// Get a block for a part of a split partition.
    fn start_block(&mut self, spare: &mut Vec<Vec<u64>>, words: usize, most: usize) {
        let next = spare.pop().unwrap_or_else(|| {
            let rows = (BLOCK_BYTES / 8 / words).clamp(1, most);
            Vec::with_capacity(rows * words)
        });
        assert!(next.is_empty() && next.capacity() >= words);
        self.bytes += next.capacity() * 8;
        let full = std::mem::replace(&mut self.cur, next);
        if !full.is_empty() {
            self.full.push(full);
        }
    }

    /// Gives back what the current block holds beyond its rows, once no more come: the
    /// rows then wait for phase 2 at their size. Returns the bytes given back.
    fn trim(&mut self) -> usize {
        let before = self.cur.capacity();
        if before == self.cur.len() {
            return 0;
        }
        self.cur.shrink_to_fit();
        let freed = (before - self.cur.capacity()) * 8;
        self.bytes -= freed;
        freed
    }
}

/// Copies a row of `stride` words.
///
/// # Safety
/// `from` is readable and `to` writable for `stride` words, and they do not overlap.
#[inline(always)]
unsafe fn copy_row(from: *const u64, to: *mut u64, stride: usize) {
    macro_rules! fixed {
        ($n:literal) => {
            *to.cast::<[u64; $n]>() = *from.cast::<[u64; $n]>()
        };
    }
    // SAFETY: by the contract of this function.
    unsafe {
        match stride {
            1 => fixed!(1),
            2 => fixed!(2),
            3 => fixed!(3),
            4 => fixed!(4),
            5 => fixed!(5),
            6 => fixed!(6),
            7 => fixed!(7),
            8 => fixed!(8),
            _ => std::ptr::copy_nonoverlapping(from, to, stride),
        }
    }
}

/// Read an unscaled Decimal128 from Arrow or a packed row. Only the
/// former guarantees i128 alignment. Fused plans require little endian.
///
/// # Safety
/// `words` points to two initialized words.
#[inline(always)]
unsafe fn decimal(words: *const u64) -> i128 {
    // SAFETY: the caller provides both words.
    unsafe { i128::from(*words) | (i128::from(*words.add(1)) << 64) }
}

/// Add an unscaled decimal as the grouped SUM and AVG accumulators do.
///
/// # Safety
/// `sum` points to two initialized, writable words.
#[inline(always)]
unsafe fn add_decimal(sum: *mut u64, value: i128) {
    // SAFETY: the caller provides both words.
    unsafe {
        let value = decimal(sum).wrapping_add(value);
        *sum = value as u64;
        *sum.add(1) = (value >> 64) as u64;
    }
}

/// Adds the values of rows `lo..lo + states.len()` of `array` to the states at `states`.
///
/// # Safety
/// Each of `states` is the address of `plan.w` writable words.
unsafe fn update(
    agg: &Agg,
    flags_off: Option<usize>,
    array: Option<&ArrayRef>,
    states: &[usize],
    lo: usize,
) {
    let off = agg.off;
    let flag = agg.flag;
    let foff = flags_off.unwrap_or(0);
    macro_rules! each {
        ($array:expr, |$state:ident, $flags:ident, $i:ident| $body:block) => {{
            match $array.nulls().filter(|nulls| nulls.null_count() > 0) {
                None => {
                    for ($i, address) in states.iter().enumerate() {
                        let $state = (*address as *mut u64).add(off);
                        let $flags = (*address as *mut u64).add(foff);
                        $body
                    }
                }
                Some(nulls) => {
                    for ($i, address) in states.iter().enumerate() {
                        if nulls.is_valid(lo + $i) {
                            let $state = (*address as *mut u64).add(off);
                            let $flags = (*address as *mut u64).add(foff);
                            $body
                        }
                    }
                }
            }
        }};
    }
    // SAFETY: by the contract of this function.
    unsafe {
        match agg.kind {
            Kind::MinStr | Kind::MaxStr => {
                unreachable!("string extrema use the null-key lane")
            }
            Kind::CountStar => {
                for address in states {
                    *(*address as *mut u64).add(off) += 1;
                }
            }
            Kind::Count => {
                let array = array.expect("count has an argument");
                match array.logical_nulls().filter(|nulls| nulls.null_count() > 0) {
                    None => {
                        for address in states {
                            *(*address as *mut u64).add(off) += 1;
                        }
                    }
                    Some(nulls) => {
                        for (i, address) in states.iter().enumerate() {
                            *(*address as *mut u64).add(off) +=
                                nulls.is_valid(lo + i) as u64;
                        }
                    }
                }
            }
            Kind::SumI64 => {
                let array = array
                    .expect("sum has an argument")
                    .as_primitive::<Int64Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, flags, i| {
                    *state = (*state).wrapping_add(values[i] as u64);
                    *flags |= flag;
                });
            }
            Kind::SumU64 => {
                let array = array
                    .expect("sum has an argument")
                    .as_primitive::<UInt64Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, flags, i| {
                    *state = (*state).wrapping_add(values[i]);
                    *flags |= flag;
                });
            }
            Kind::SumF64 => {
                let array = array
                    .expect("sum has an argument")
                    .as_primitive::<Float64Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, flags, i| {
                    *state = (f64::from_bits(*state) + values[i]).to_bits();
                    *flags |= flag;
                });
            }
            Kind::SumDecimal | Kind::AvgDecimal => {
                let array = array
                    .expect("decimal argument")
                    .as_primitive::<Decimal128Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, flags, i| {
                    if agg.kind == Kind::AvgDecimal {
                        *state += 1;
                        add_decimal(state.add(1), values[i]);
                    } else {
                        add_decimal(state, values[i]);
                        *flags |= flag;
                    }
                });
            }
            Kind::Avg => {
                let array = array
                    .expect("avg has an argument")
                    .as_primitive::<Float64Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, _flags, i| {
                    *state += 1;
                    let sum = state.add(1);
                    *sum = (f64::from_bits(*sum) + values[i]).to_bits();
                });
            }
            Kind::MinI64 | Kind::MaxI64 => {
                let min = agg.kind == Kind::MinI64;
                let array = array
                    .expect("min has an argument")
                    .as_primitive::<Int64Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, flags, i| {
                    let (held, value) = (*state as i64, values[i]);
                    let better = if min { value < held } else { value > held };
                    if *flags & flag == 0 || better {
                        *state = value as u64;
                    }
                    *flags |= flag;
                });
            }
            Kind::MinU64 | Kind::MaxU64 => {
                let min = agg.kind == Kind::MinU64;
                let array = array
                    .expect("min has an argument")
                    .as_primitive::<UInt64Type>();
                let values = &array.values()[lo..lo + states.len()];
                each!(array, |state, flags, i| {
                    let (held, value) = (*state, values[i]);
                    let better = if min { value < held } else { value > held };
                    if *flags & flag == 0 || better {
                        *state = value;
                    }
                    *flags |= flag;
                });
            }
        }
    }
}

/// Merges the states at `from` into the states at `into`, pairwise.
///
/// # Safety
/// Each address is that of `plan.w` words, writable for `into`.
unsafe fn combine(plan: &FusedPlan, into: &[usize], from: &[usize]) {
    let foff = plan.flags_off.unwrap_or(0);
    // SAFETY: by the contract of this function.
    unsafe {
        for agg in &plan.aggs {
            let off = agg.off;
            let flag = agg.flag;
            match agg.kind {
                Kind::CountStar | Kind::Count | Kind::SumI64 | Kind::SumU64 => {
                    for (d, s) in into.iter().zip(from) {
                        let d = (*d as *mut u64).add(off);
                        *d = (*d).wrapping_add(*(*s as *const u64).add(off));
                    }
                }
                Kind::SumF64 => {
                    for (d, s) in into.iter().zip(from) {
                        let d = (*d as *mut u64).add(off);
                        let s = *(*s as *const u64).add(off);
                        *d = (f64::from_bits(*d) + f64::from_bits(s)).to_bits();
                    }
                }
                Kind::SumDecimal | Kind::AvgDecimal => {
                    let avg = agg.kind == Kind::AvgDecimal;
                    for (d, s) in into.iter().zip(from) {
                        let d = (*d as *mut u64).add(off);
                        let s = (*s as *const u64).add(off);
                        if avg {
                            *d += *s;
                        }
                        let sum = decimal(s.add(usize::from(avg)));
                        add_decimal(d.add(usize::from(avg)), sum);
                    }
                }
                Kind::Avg => {
                    for (d, s) in into.iter().zip(from) {
                        let d = (*d as *mut u64).add(off);
                        let s = (*s as *const u64).add(off);
                        *d += *s;
                        let (d, s) = (d.add(1), *s.add(1));
                        *d = (f64::from_bits(*d) + f64::from_bits(s)).to_bits();
                    }
                }
                Kind::MinStr | Kind::MaxStr => {
                    for (dest, source) in into.iter().zip(from) {
                        let (dest, source) = (*dest as *mut u64, *source as *const u64);
                        if *source.add(foff) & flag != 0 {
                            update_extreme(
                                agg.kind,
                                flag,
                                dest.add(foff),
                                dest.add(off),
                                source.add(off),
                            );
                        }
                    }
                }
                Kind::MinI64 | Kind::MaxI64 | Kind::MinU64 | Kind::MaxU64 => {
                    let min = matches!(agg.kind, Kind::MinI64 | Kind::MinU64);
                    let signed = matches!(agg.kind, Kind::MinI64 | Kind::MaxI64);
                    for (d, s) in into.iter().zip(from) {
                        let (d, s) = (*d as *mut u64, *s as *const u64);
                        if *s.add(foff) & flag == 0 {
                            continue;
                        }
                        let (held, value) = (*d.add(off), *s.add(off));
                        let less = if signed {
                            (value as i64) < (held as i64)
                        } else {
                            value < held
                        };
                        let better = if min { less } else { value != held && !less };
                        if *d.add(foff) & flag == 0 || better {
                            *d.add(off) = value;
                        }
                        // Now, not after the pairs: the next may be into the same state.
                        *d.add(foff) |= flag;
                    }
                }
            }
        }
        if plan.flags_off.is_some() {
            for (d, s) in into.iter().zip(from) {
                *(*d as *mut u64).add(foff) |= *(*s as *const u64).add(foff);
            }
        }
    }
}

/// The key of a group with null key columns: the nulls, the words of the fixed-width columns
/// with zeros for them, and the string.
type SideKey = ([u64; 3], Vec<u8>);
/// Its state: the exchange's hash, then the state words.
type SideMap = HashMap<SideKey, Box<[u64]>>;

/// What the tasks of phase 1 leave for phase 2.
struct Shared {
    /// Per partition (output partition x sub-partition), the rows of every task. The
    /// partitions of the rows with a null key column come after the others.
    parts: Vec<Mutex<Vec<PartBuf>>>,
    /// Per partition, the raw rows of every task.
    raw_parts: Vec<Mutex<Vec<PartBuf>>>,
    /// How many times a task left rows in `parts` and `raw_parts`.
    handed: AtomicUsize,
    /// The output streams that were dropped: when all are, no one reads the output, and
    /// the tasks of phase 1 stop.
    dropped: AtomicUsize,
    /// The bytes a task of phase 1 holds, after the fallback, before it sends its rows on:
    /// [`FALLBACK_BYTES`], or less where the pool is small, of which all the tasks then
    /// hold no more than half.
    fallback_bytes: usize,
    side: Mutex<SideMap>,
    error: Mutex<Option<Arc<DataFusionError>>>,
    /// The memory of the tables of phase 1 and of the rows of the partitions.
    reservation: MemoryReservation,
    /// The memory of the arenas that the tasks hold: it cannot spill, as rows point to them.
    /// A task's arena, and its share of this, go with the rows it leaves.
    strings: MemoryReservation,
    spill: Option<spill::Spill>,
    spilling: AtomicBool,
    /// Frees memory before rows spill, where rounds of aggregation can.
    compaction: Option<compact::Compaction>,
    /// The tasks of phase 1 that still read their input.
    reading: AtomicUsize,
    /// Whether the tasks must send states to the original final aggregation.
    fallback: AtomicBool,
    stage: Arc<watch::Sender<Stage>>,
    /// Per output partition, where the states arrive after the fallback.
    receivers: Mutex<Vec<Option<DistributionReceiver<RecordBatch>>>>,
    /// Where the tasks that began in the partial aggregation of the plan record whether
    /// they left it, if the run remembers that: the tasks that ended so far that did,
    /// and that did not.
    remember: Option<Arc<dyn ExecutionPlan>>,
    own_left: AtomicUsize,
    own_stayed: AtomicUsize,
    /// The tasks that sent on all their rows, the rows they read, and those they sent on.
    sent_all: AtomicUsize,
    read: AtomicUsize,
    sent: AtomicUsize,
    /// If this run begins past the partial aggregation to see whether that is as good, the rows
    /// that the last run sent on.
    tries: Option<usize>,
    /// The rows sent on, for each row read, from which on the next run sees that: that of
    /// `skip_partial_aggregation_uncached_ratio_threshold`.
    tries_from: f64,
}

/// A run that begins past the partial aggregation of the plan does as well if it sends on at most
/// this many hundredths of the rows that one that stayed in it sent on. It spares the tables of
/// the partial aggregation, which cost about as much as to send on a third more. Rows with a
/// group that came shortly before cost it nothing more, as they find it in the table of phase 1.
const TRIED_WELL_PERCENT: usize = 130;

impl Shared {
    /// Records that a task that began in the partial aggregation of the plan ended, and
    /// whether it left it: whether most did is what the next run of the plan goes by.
    fn ended_own(&self, left: bool) {
        let Some(partial) = &self.remember else {
            return;
        };
        let Some(agg) = partial.downcast_ref::<AggregateExec>() else {
            return;
        };
        let (count, other) = if left {
            (&self.own_left, &self.own_stayed)
        } else {
            (&self.own_stayed, &self.own_left)
        };
        let mine = count.fetch_add(1, Ordering::AcqRel) + 1;
        let others = other.load(Ordering::Acquire);
        let most_left = if left { mine > others } else { others > mine };
        agg.group_counts.record_fused_left(agg, most_left);
    }

    /// Records the rows that a task of one of the `inputs` partitions read and sent on, all it
    /// was to. The last task sees whether the next run is to begin past the partial aggregation
    /// of the plan although the tasks stayed in it, or if this one did, whether that was as good.
    ///
    /// A task leaves that aggregation once its own rows show that it reduces them little. Of an
    /// input in many partitions none may read enough to tell, and all together aggregate most
    /// rows for nothing.
    fn sent_all(&self, inputs: usize, read: usize, sent: usize) {
        let Some(partial) = &self.remember else {
            return;
        };
        let Some(agg) = partial.downcast_ref::<AggregateExec>() else {
            return;
        };
        let read = self.read.fetch_add(read, Ordering::AcqRel) + read;
        let sent = self.sent.fetch_add(sent, Ordering::AcqRel) + sent;
        if self.sent_all.fetch_add(1, Ordering::AcqRel) + 1 < inputs {
            return;
        }
        // Rows that go to disk, or to the final aggregation of the plan, cost more.
        let held = !self.spilling.load(Ordering::Acquire)
            && !self.fallback.load(Ordering::Acquire);
        if let Some(before) = self.tries {
            let most = before.saturating_mul(TRIED_WELL_PERCENT) / 100;
            agg.group_counts
                .record_fused_tried(agg, held && sent <= most);
        } else if held
            && self.own_stayed.load(Ordering::Acquire)
                > self.own_left.load(Ordering::Acquire)
            && sent > CACHED_GROUPS
            && self.tries_from < 1.0
            && sent as f64 >= self.tries_from * read as f64
        {
            agg.group_counts.record_fused_tries(agg, sent);
        }
    }

    /// Whether the pool, which refused memory during a batch, still would. A round may have
    /// freed much since, or another query may have ended. Without a disk the first refusal
    /// counts: the final aggregation cannot spill either, and needs the memory soon.
    fn is_short(&self) -> bool {
        if self.spill.is_none() {
            return true;
        }
        let short = self.reservation.try_grow_optional(BLOCK_BYTES).is_err();
        if !short {
            self.reservation.shrink(BLOCK_BYTES);
        }
        short
    }

    /// Has the tasks free memory, after the pool refused some. Returns whether that will free
    /// some.
    fn free_memory(&self) -> bool {
        if let Some(compaction) = &self.compaction
            && !self.spilling.load(Ordering::Acquire)
            && !self.fallback.load(Ordering::Acquire)
            && compaction.refused(self.reservation.size()) == compact::Shortage::Compact
        {
            return true;
        }
        self.request_spill()
    }

    /// Has the final aggregation of the plan take the rows instead.
    fn fall_back(&self) {
        self.stage.send_if_modified(|stage| {
            let running = *stage == Stage::Running;
            if running {
                self.fallback.store(true, Ordering::Release);
                *stage = Stage::Fallback;
            }
            running
        });
    }

    fn request_spill(&self) -> bool {
        let mut started = false;
        self.stage.send_if_modified(|stage| {
            if *stage != Stage::Running {
                return false;
            }
            if let Some(spill) = &self.spill {
                if self.spilling.load(Ordering::Acquire) {
                    return false;
                }
                if !spill.prefers_streaming(self.strings.size(), self.reservation.size())
                {
                    self.spilling.store(true, Ordering::Release);
                    started = true;
                    return false;
                }
            }
            started = true;
            self.fallback.store(true, Ordering::Release);
            *stage = Stage::Fallback;
            true
        });
        started
    }
}

/// Requests a spill at the next batch boundary without doing I/O under a pool lock.
#[derive(Debug)]
struct Reclaimer(Weak<Shared>);

impl MemoryReclaimer for Reclaimer {
    fn can_reclaim_ahead(&self) -> bool {
        // The fallback makes batches of the rows before it frees them.
        false
    }

    fn reclaimable(&self) -> usize {
        self.0.upgrade().map_or(0, |shared| {
            if *shared.stage.borrow() == Stage::Running
                && !shared.spilling.load(Ordering::Acquire)
            {
                shared.reservation.size()
            } else {
                0
            }
        })
    }

    fn reclaim(&self, _bytes: usize) -> usize {
        let Some(shared) = self.0.upgrade() else {
            return 0;
        };
        // Only while phase 1 runs: once it is done, phase 2 holds a partition at a time.
        if *shared.stage.borrow() != Stage::Running || !shared.free_memory() {
            return 0;
        }
        shared.reservation.size()
    }
}

/// Where a run is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Stage {
    /// Phase 1 runs, within its memory.
    Running,
    /// Phase 1 is done and phase 2 aggregates its partitions.
    Done,
    /// Memory ran out: the final aggregation of the plan takes over.
    Fallback,
}

struct Run {
    shared: Arc<Shared>,
    stage: watch::Receiver<Stage>,
    /// When the tasks of phase 1 started.
    started: OnceLock<Instant>,
    /// The tasks of phase 1. Dropped, they stop.
    tasks: Mutex<Vec<SpawnedTask<()>>>,
    /// The tasks of phase 1 if there was no runtime to start them in, until an output
    /// partition is first read.
    pending: Mutex<Vec<BoxFuture<'static, ()>>>,
    /// Lets each task of phase 1 read its input, once an output partition is first read. Like
    /// the exchange's own, they execute it at once, which starts what is below where it can,
    /// but read it only then: what it waits for, such as the dynamic filter of a hash join
    /// that reads the output after its other side, is in place by then.
    begin: Mutex<Vec<oneshot::Sender<()>>>,
}

impl Run {
    /// Lets the tasks of phase 1 read their input, unless they do.
    fn start(&self) {
        let begin = std::mem::take(&mut *self.begin.lock());
        if !begin.is_empty() {
            self.started();
            self.spawn();
            for begin in begin {
                begin.send(()).ok();
            }
        }
    }

    fn spawn(&self) {
        let pending = std::mem::take(&mut *self.pending.lock());
        self.tasks
            .lock()
            .extend(pending.into_iter().map(SpawnedTask::spawn));
    }

    fn started(&self) -> Instant {
        *self.started.get_or_init(Instant::now)
    }
}

/// One fused aggregation: its plan and, once a partition executes, its run.
pub(super) struct Fused {
    plan: Arc<FusedPlan>,
    /// The run, and the output partitions that have taken their part of it, until each
    /// has: a partition executed again starts another run. The streams of a run hold it
    /// then, so that what it reserved is free when the last of them ends.
    run: Mutex<Option<(Arc<Run>, Vec<bool>)>>,
}

impl std::fmt::Debug for Fused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fused").field("plan", &self.plan).finish()
    }
}

#[derive(Clone)]
struct Phase1Metrics {
    time: Time,
    rows: Count,
    passed: Count,
    partitioned: Count,
    /// The rows aggregated in the partial aggregation of the plan.
    own: Count,
}

impl Phase1Metrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        let counter = |name| MetricBuilder::new(metrics).global_counter(name);
        Self {
            time: MetricBuilder::new(metrics).subset_time("fused_phase1_time", partition),
            rows: counter("fused_input_rows"),
            passed: counter("fused_passed_rows"),
            partitioned: counter("fused_partitioned_rows"),
            own: counter("fused_own_rows"),
        }
    }
}

/// Counts an output stream that is dropped, done or not, and stops the tasks of phase 1 with
/// the last of them.
struct Reader {
    run: Arc<Run>,
    outputs: usize,
}

impl Drop for Reader {
    fn drop(&mut self) {
        let shared = &self.run.shared;
        if shared.dropped.fetch_add(1, Ordering::AcqRel) + 1 >= self.outputs {
            self.run.pending.lock().clear();
            self.run.tasks.lock().clear();
        }
    }
}

/// Says the task is done when it ends, however it ends.
struct Done {
    remaining: Arc<AtomicUsize>,
    /// Given up before the task says that it is done: what it reserved is then free as
    /// soon as those that read the output let go of it.
    shared: Option<Arc<Shared>>,
    stage: Arc<watch::Sender<Stage>>,
    finished: bool,
    /// Dropped after an error is recorded, so that a reader that sees the channels close
    /// sees the error too.
    /// The tasks share one reference: with hundreds of tasks and outputs, a sender of its own
    /// for each pair takes longer to make and drop than a short query takes otherwise.
    senders: Arc<[DistributionSender<RecordBatch>]>,
}

impl Drop for Done {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take()
            && !self.finished
        {
            shared.error.lock().get_or_insert_with(|| {
                Arc::new(exec_datafusion_err!("a task stopped early"))
            });
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.stage.send_if_modified(|stage| {
                let running = *stage == Stage::Running;
                if running {
                    *stage = Stage::Done;
                }
                running
            });
        }
    }
}

impl Fused {
    pub(super) fn new(plan: FusedPlan) -> Self {
        Self {
            plan: Arc::new(plan),
            run: Mutex::new(None),
        }
    }

    fn run(
        &self,
        agg: &AggregateExec,
        partition: usize,
        context: &Arc<TaskContext>,
    ) -> Result<Arc<Run>> {
        let mut run = self.run.lock();
        if let Some((held, taken)) = &mut *run
            && let Some(mine) = taken.get_mut(partition)
            && !*mine
        {
            *mine = true;
            let held = Arc::clone(held);
            if taken.iter().all(|taken| *taken) {
                // Each partition has its part: the run, and the memory it holds, go
                // with the last of their streams rather than with the plan.
                *run = None;
            }
            return Ok(held);
        }
        let plan = &self.plan;
        let tasks = 0..plan.input.output_partitioning().partition_count();
        let created = self.start(agg, tasks, None, context)?;
        let mut taken = vec![false; plan.outputs];
        if let Some(taken) = taken.get_mut(partition) {
            *taken = true;
        }
        *run = taken
            .iter()
            .any(|taken| !*taken)
            .then(|| (Arc::clone(&created), taken));
        Ok(created)
    }

    /// Starts a run whose tasks read the partitions `tasks` of the input.
    fn start(
        &self,
        agg: &AggregateExec,
        tasks: Range<usize>,
        mut handed: Option<Handed>,
        context: &Arc<TaskContext>,
    ) -> Result<Arc<Run>> {
        let plan = &self.plan;
        let partitions = plan.partitions() * (1 + plan.nulls.is_some() as usize);
        let inputs = tasks.len();
        let (stage_sender, stage) = watch::channel(if inputs == 0 {
            Stage::Done
        } else {
            Stage::Running
        });
        let (senders, receivers) = channels::<RecordBatch>(plan.outputs);
        let senders: Arc<[_]> = senders.into();
        // Where most tasks of the last run of the plan left the partial aggregation, or would
        // have done as well to, the tasks of this one begin past it.
        let remember =
            (plan.begins_own && plan.tuning.remembers).then(|| Arc::clone(&plan.partial));
        let (ended, shape_left) = remember
            .as_ref()
            .and_then(|partial| partial.downcast_ref::<AggregateExec>())
            .map_or((None, None), |agg| {
                (
                    agg.group_counts.fused_left(agg),
                    agg.group_counts.fused_left_shape(agg),
                )
            });
        let shared = Arc::new_cyclic(|weak| Shared {
            parts: (0..partitions).map(|_| Mutex::new(vec![])).collect(),
            raw_parts: (0..partitions).map(|_| Mutex::new(vec![])).collect(),
            handed: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
            fallback_bytes: match context.memory_pool().memory_limit() {
                MemoryLimit::Finite(limit) => {
                    FALLBACK_BYTES.min(limit / 2 / plan.sharers().max(1))
                }
                MemoryLimit::Infinite | MemoryLimit::Unknown => FALLBACK_BYTES,
            },
            side: Mutex::new(HashMap::new()),
            error: Mutex::new(None),
            reservation: MemoryConsumer::new("FusedAggregate")
                .with_can_spill(true)
                .with_reclaimer(Arc::new(Reclaimer(Weak::clone(weak))))
                .register(context.memory_pool()),
            strings: MemoryConsumer::new("FusedAggregateStrings")
                .register(context.memory_pool()),
            spill: spill::Spill::new(plan, context, &agg.metrics),
            spilling: AtomicBool::new(false),
            compaction: compact::Compaction::new(
                plan,
                MetricBuilder::new(&agg.metrics).global_counter("fused_compacted_rows"),
            ),
            reading: AtomicUsize::new(inputs),
            fallback: AtomicBool::new(false),
            stage: Arc::new(stage_sender),
            receivers: Mutex::new(receivers.into_iter().map(Some).collect()),
            remember,
            own_left: AtomicUsize::new(0),
            own_stayed: AtomicUsize::new(0),
            sent_all: AtomicUsize::new(0),
            read: AtomicUsize::new(0),
            sent: AtomicUsize::new(0),
            tries: ended.and_then(|ended| ended.tries),
            tries_from: context
                .session_config()
                .options()
                .execution
                .skip_partial_aggregation_uncached_ratio_threshold,
        });
        // A shape match or a large distinct count can overstate how many
        // groups a task sees. Allow a reducing table to grow within the
        // projected headroom. An exact observation takes precedence.
        let start = match ended {
            Some(ended) if ended.left || ended.tries.is_some() => Phase1Start::Partition,
            None if plan.tuning.priors
                && (shape_left == Some(true) || plan.many_groups) =>
            {
                plan.probe.admit(inputs, &shared.reservation)
            }
            _ => Phase1Start::Partial(None),
        };
        let remaining = Arc::new(AtomicUsize::new(inputs));
        let mut pending: Vec<BoxFuture<'static, ()>> = vec![];
        let mut begin = vec![];
        for partition in tasks {
            let metrics = agg.metrics.clone();
            let mut guard = Done {
                remaining: Arc::clone(&remaining),
                shared: Some(Arc::clone(&shared)),
                stage: Arc::clone(&shared.stage),
                finished: false,
                senders: Arc::clone(&senders),
            };
            let plan = Arc::clone(plan);
            let batch_size = context.session_config().batch_size().max(1);
            let shared = Arc::clone(&shared);
            let context = Arc::clone(context);
            let handed = handed.take();
            let (sender, begun) = oneshot::channel();
            begin.push(sender);
            pending.push(Box::pin(async move {
                let failed = Arc::clone(&shared);
                // Each task executes its input and makes its own table, so that this is done
                // on as many cores as there are tasks.
                let (input, first) = match handed {
                    Some(handed) => {
                        (Ok(handed.input), Some((handed.states, handed.reservation)))
                    }
                    None => (plan.input.execute(partition, Arc::clone(&context)), None),
                };
                let input = input.map(|input| TaskInput { first, input });
                if begun.await.is_err() {
                    return;
                }
                let metrics = Phase1Metrics::new(&metrics, partition);
                let own = match start {
                    Phase1Start::Partition => Ok(None),
                    Phase1Start::Partial(limit) => {
                        Own::new(&plan, &context, partition, limit)
                    }
                };
                drop(context);
                let result = match own.and_then(|own| Ok((own, input?))) {
                    Err(error) => Err(error),
                    Ok((own, input)) => match plan.k {
                        1 => {
                            phase1::<1>(
                                plan,
                                input,
                                own,
                                shared,
                                &guard.senders,
                                batch_size,
                                metrics,
                            )
                            .await
                        }
                        2 => {
                            phase1::<2>(
                                plan,
                                input,
                                own,
                                shared,
                                &guard.senders,
                                batch_size,
                                metrics,
                            )
                            .await
                        }
                        3 => {
                            phase1::<3>(
                                plan,
                                input,
                                own,
                                shared,
                                &guard.senders,
                                batch_size,
                                metrics,
                            )
                            .await
                        }
                        _ => {
                            phase1::<4>(
                                plan,
                                input,
                                own,
                                shared,
                                &guard.senders,
                                batch_size,
                                metrics,
                            )
                            .await
                        }
                    },
                };
                if let Err(error) = result {
                    failed.error.lock().get_or_insert_with(|| Arc::new(error));
                }
                drop(failed);
                guard.finished = true;
                drop(guard);
            }));
        }
        // The tasks hold the senders now: the channels close when the tasks end.
        drop(senders);
        let created = Arc::new(Run {
            shared,
            stage,
            started: OnceLock::new(),
            tasks: Mutex::new(vec![]),
            pending: Mutex::new(pending),
            begin: Mutex::new(begin),
        });
        if tokio::runtime::Handle::try_current().is_ok() {
            created.spawn();
        }
        Ok(created)
    }

    pub(super) fn execute(
        &self,
        agg: &AggregateExec,
        partition: usize,
        context: &Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let run = self.run(agg, partition, context)?;
        self.stream(run, agg, partition, context)
    }

    /// The groups that `run` makes of output partition `partition`.
    fn stream(
        &self,
        run: Arc<Run>,
        agg: &AggregateExec,
        partition: usize,
        context: &Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let plan = Arc::clone(&self.plan);
        let batch_size = context.session_config().batch_size().max(1);
        let baseline = BaselineMetrics::new(&agg.metrics, partition);
        let schema = Arc::clone(&plan.schema);
        let phase1_wall =
            MetricBuilder::new(&agg.metrics).global_gauge("fused_phase1_wall_us");
        let total_wall = MetricBuilder::new(&agg.metrics).global_gauge("fused_wall_us");
        let fallbacks =
            MetricBuilder::new(&agg.metrics).global_counter("fused_fallbacks");
        let direct_rows =
            MetricBuilder::new(&agg.metrics).global_counter("fused_direct_merge_rows");
        let final_agg = match plan.source {
            Source::Rows => agg.final_counterpart()?.aggregate.as_ref().clone(),
            Source::Exchanged | Source::States => agg.clone(),
        };
        // The output partition among those of the run.
        let output = match plan.source {
            Source::Exchanged => partition,
            Source::States | Source::Rows => 0,
        };
        let context = Arc::clone(context);
        let reader = Reader {
            run: Arc::clone(&run),
            outputs: plan.outputs,
        };
        let stream = async_try_stream(move |mut emitter| async move {
            // Dropped with the stream, polled or not.
            let _reader = reader;
            run.start();
            let mut stage = run.stage.clone();
            let reached = loop {
                let now = *stage.borrow();
                if now != Stage::Running || stage.changed().await.is_err() {
                    break now;
                }
            };
            if reached == Stage::Fallback {
                // Memory ran out. The final aggregation of the plan, which spills, takes
                // the groups of phase 1 as the states of a partial aggregation.
                fallbacks.add(1);
                let input = states_stream(
                    Arc::clone(&run),
                    Arc::clone(&plan),
                    output,
                    batch_size,
                );
                let mut output = FinalHashAggregateStream::new_with_input(
                    &final_agg, &context, partition, input,
                )?
                .into_stream();
                drop(final_agg);
                while let Some(batch) = output.next().await.transpose()? {
                    emitter.emit(batch).await;
                }
                total_wall.set_max(run.started().elapsed().as_micros() as usize);
                return Ok(());
            }
            drop((final_agg, context));
            if let Some(error) = run.shared.error.lock().clone() {
                return Err(DataFusionError::Shared(error).context("fused aggregation"));
            }
            phase1_wall.set_max(run.started().elapsed().as_micros() as usize);
            let elapsed = baseline.elapsed_compute().clone();
            // Reconcile the phase 2 buffers after each reduction, releasing any
            // excess reserved to skip a split before yielding a batch.
            let held = run.shared.reservation.new_empty();
            let subs = plan.subs();
            let mut batches = vec![];
            let mut slice = TimeSlice::begin();
            // The rows without a null key column, then those with.
            for plan in std::iter::once(&plan).chain(&plan.nulls) {
                let mut phase2 = Phase2::for_output(Arc::clone(plan), &held);
                let first = plan.first_partition() + output * subs;
                // The strings of the groups carried from one part to the next.
                let mut strings = vec![];
                for part in first..first + subs {
                    if let Some(spill) = &run.shared.spill
                        && let Some(bucket) = spill.take(part)
                    {
                        let mut output = std::pin::pin!(spill.replay(
                            bucket,
                            Arc::clone(plan),
                            batch_size,
                            held.new_empty(),
                            elapsed.clone()
                        ));
                        while let Some(batch) = output.next().await.transpose()? {
                            baseline.record_output(batch.num_rows());
                            emitter.emit(batch).await;
                        }
                        continue;
                    }
                    let bufs = std::mem::take(&mut *run.shared.parts[part].lock());
                    let raws = std::mem::take(&mut *run.shared.raw_parts[part].lock());
                    if bufs.is_empty() && raws.is_empty() {
                        continue;
                    }
                    let previous = strings.len();
                    strings.extend(
                        bufs.iter()
                            .chain(&raws)
                            .filter_map(|buf| buf.strings.clone()),
                    );
                    strings.sort_unstable_by_key(Arc::as_ptr);
                    strings.dedup_by(|a, b| Arc::ptr_eq(a, b));
                    if strings.len() != previous {
                        phase2.buffers.clear();
                        let count = strings
                            .iter()
                            .map(|owner| owner.buffers.len())
                            .sum::<usize>();
                        if count <= MAX_VIEW_BUFFERS {
                            phase2.buffers.extend(
                                strings
                                    .iter()
                                    .flat_map(|owner| owner.buffers.iter().cloned()),
                            );
                            phase2.buffers.sort_unstable_by_key(Buffer::as_ptr);
                        }
                    }
                    let timer = elapsed.timer();
                    let input = Partition::new(bufs, raws);
                    // The stream now owns these blocks. Keep them charged while
                    // earlier parts are emitted, even if the consumer pauses.
                    let pending = run.shared.reservation.split(input.bytes());
                    let parts = phase2.partition(input, Some((&held, &direct_rows)));
                    pending.resize(parts.iter().map(Partition::bytes).sum());
                    timer.done();
                    for part in parts {
                        let timer = elapsed.timer();
                        let bytes = part.bytes();
                        phase2.reduce(part, batch_size, &mut batches)?;
                        pending.shrink(bytes);
                        held.resize(phase2.bytes());
                        timer.done();
                        for batch in batches.drain(..) {
                            baseline.record_output(batch.num_rows());
                            emitter.emit(batch).await;
                        }
                        // Nothing here waits, and a part takes well under a millisecond.
                        slice.give_way().await;
                    }
                }
                phase2.flush(batch_size, &mut batches)?;
                drop(strings);
            }
            drop(held);
            side_groups(
                &run.shared.side.lock(),
                &plan,
                output,
                batch_size,
                false,
                &mut batches,
            )?;
            total_wall.set_max(run.started().elapsed().as_micros() as usize);
            for batch in batches {
                baseline.record_output(batch.num_rows());
                emitter.emit(batch).await;
            }
            Ok(())
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

/// What a task of phase 1 reads.
struct TaskInput {
    /// States that come first, if any, and their memory.
    first: Option<(Option<RecordBatch>, MemoryReservation)>,
    input: SendableRecordBatchStream,
}

/// What an ordinary aggregation hands over: see `Handover` in `hash_stream`.
pub(super) struct Handed {
    /// The states of the groups its table held.
    pub(super) states: Option<RecordBatch>,
    /// The memory of `states`.
    pub(super) reservation: MemoryReservation,
    /// The rest of its input.
    pub(super) input: SendableRecordBatchStream,
}

/// Goes on with partition `partition` of `agg`, of which `plan` is the fused plan, from where
/// `handed` left it.
pub(super) fn go_on(
    plan: FusedPlan,
    agg: &AggregateExec,
    partition: usize,
    context: &Arc<TaskContext>,
    handed: Handed,
) -> Result<SendableRecordBatchStream> {
    let fused = Fused::new(plan);
    let run = fused.start(agg, partition..partition + 1, Some(handed), context)?;
    fused.stream(run, agg, partition, context)
}

/// The groups with null keys that the exchange would send to `partition`, as batches of results
/// or, with `state`, of states.
fn side_groups(
    groups: &SideMap,
    plan: &FusedPlan,
    partition: usize,
    batch_size: usize,
    state: bool,
    batches: &mut Vec<RecordBatch>,
) -> Result<()> {
    let mut rows = vec![];
    let mut masks = vec![];
    for (key, held) in groups.iter() {
        if (held[0] % plan.outputs as u64) as usize == partition {
            let (words, bytes) = key;
            if plan.string_count != 0 {
                let fixed = plan.k - 1;
                rows.push(1);
                rows.extend_from_slice(&words[1..=fixed]);
                // SAFETY: the bytes are readable while the map holds them.
                let view = unsafe { make_view(bytes.as_ptr(), bytes.len()) };
                let (first, tail) = view_words(view);
                rows.push(first);
                rows.push(if bytes.len() <= INLINE_BYTES {
                    tail
                } else {
                    bytes.as_ptr() as u64
                });
            } else {
                rows.extend_from_slice(&words[1..=plan.k]);
            }
            rows.extend_from_slice(&held[1..]);
            masks.push(words[0] as u32);
        }
    }
    build_rows(plan, &rows, Some(&masks), batch_size, state, batches, &[])
}

/// What phase 1 made for output partition `partition`, as the states of a partial aggregation:
/// the input of the final aggregation after the fallback.
fn states_stream(
    run: Arc<Run>,
    plan: Arc<FusedPlan>,
    partition: usize,
    batch_size: usize,
) -> SendableRecordBatchStream {
    let schema = Arc::clone(&plan.state_schema);
    let stream = async_try_stream(move |mut emitter| async move {
        let shared = &run.shared;
        let subs = plan.subs();
        // The rows the tasks left when they ended or when they saw the fallback, as the
        // final aggregation asks for them, and between them what the tasks send since.
        // While this reads the rows left, the tasks wait to send, with little in hand.
        let mut receiver = shared.receivers.lock()[partition].take();
        let mut seen = usize::MAX;
        loop {
            let handed = shared.handed.load(Ordering::Acquire);
            if handed != seen {
                seen = handed;
                let parts = std::iter::once(&plan).chain(&plan.nulls).flat_map(|plan| {
                    let first = plan.first_partition() + partition * subs;
                    (first..first + subs).map(move |part| (plan, part))
                });
                for (plan, part) in parts {
                    let stride = plan.stride();
                    let bufs = std::mem::take(&mut *shared.parts[part].lock());
                    let raws = std::mem::take(&mut *shared.raw_parts[part].lock());
                    if bufs.is_empty() && raws.is_empty() {
                        continue;
                    }
                    let mut bytes = 0;
                    let mut addresses = vec![];
                    for buf in &bufs {
                        bytes += buf.bytes;
                        for block in buf.full.iter().chain(std::iter::once(&buf.cur)) {
                            addresses.extend(
                                block
                                    .chunks_exact(stride)
                                    .map(|row| row.as_ptr() as usize),
                            );
                        }
                    }
                    bytes += raws.iter().map(|buf| buf.bytes).sum::<usize>();
                    let mut states = vec![];
                    raw_states(plan, &raws.iter().collect::<Vec<_>>(), &mut states);
                    drop(raws);
                    addresses.extend(
                        states.chunks_exact(stride).map(|row| row.as_ptr() as usize),
                    );
                    let mut batches = vec![];
                    for chunk in addresses.chunks(batch_size) {
                        // SAFETY: the addresses are those of rows of `bufs` and `states`.
                        batches.push(unsafe {
                            build(plan, chunk, None, Form::States, &[])?
                        });
                    }
                    drop((bufs, states));
                    shared.reservation.shrink(bytes);
                    for batch in batches {
                        emitter.emit(batch).await;
                    }
                }
                continue;
            }
            let Some(open) = receiver.as_mut() else {
                break;
            };
            match open.recv().await {
                Some(batch) => {
                    shared.reservation.shrink(batch.get_array_memory_size());
                    emitter.emit(batch).await;
                }
                // Every task has ended. What the last of them left is read before this
                // ends.
                None => receiver = None,
            }
        }
        if let Some(error) = shared.error.lock().clone() {
            return Err(DataFusionError::Shared(error).context("fused aggregation"));
        }
        let mut batches = vec![];
        side_groups(
            &shared.side.lock(),
            &plan,
            partition,
            batch_size,
            true,
            &mut batches,
        )?;
        for batch in batches {
            emitter.emit(batch).await;
        }
        Ok(())
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

/// Zeroes a row of `stride` words.
///
/// # Safety
/// `row` is writable for `stride` words.
#[inline(always)]
unsafe fn zero_row(row: *mut u64, stride: usize) {
    macro_rules! fixed {
        ($n:literal) => {
            *row.cast::<[u64; $n]>() = [0u64; $n]
        };
    }
    // SAFETY: by the contract of this function.
    unsafe {
        match stride {
            2 => fixed!(2),
            3 => fixed!(3),
            4 => fixed!(4),
            5 => fixed!(5),
            6 => fixed!(6),
            7 => fixed!(7),
            8 => fixed!(8),
            _ => std::ptr::write_bytes(row, 0, stride),
        }
    }
}

/// An aggregate over the rows of one batch: where its argument's values are.
struct Op<'a> {
    kind: Kind,
    off: usize,
    flag: u64,
    /// The values, 16 bytes each for Decimal128, 8 for other numeric types.
    values: *const u64,
    strings: Option<Strings<'a>>,
    /// The validity of the argument, where some of it is null.
    nulls: Option<NullBuffer>,
}

impl<'a> Op<'a> {
    fn new(agg: &Agg, array: Option<&'a ArrayRef>) -> Self {
        let some = |nulls: Option<&NullBuffer>| {
            nulls.filter(|nulls| nulls.null_count() > 0).cloned()
        };
        let mut strings = None;
        let (values, nulls) = match (agg.kind, array) {
            (Kind::CountStar, _) | (_, None) => (std::ptr::null(), None),
            (Kind::MinStr | Kind::MaxStr, Some(array)) => {
                strings = Some(Strings::new(array));
                (std::ptr::null(), some(array.nulls()))
            }
            (Kind::Count, Some(array)) => {
                (std::ptr::null(), some(array.logical_nulls().as_ref()))
            }
            (Kind::SumI64 | Kind::MinI64 | Kind::MaxI64, Some(array)) => {
                let array = array.as_primitive::<Int64Type>();
                (array.values().as_ptr().cast::<u64>(), some(array.nulls()))
            }
            (Kind::SumU64 | Kind::MinU64 | Kind::MaxU64, Some(array)) => {
                let array = array.as_primitive::<UInt64Type>();
                (array.values().as_ptr(), some(array.nulls()))
            }
            (Kind::SumDecimal | Kind::AvgDecimal, Some(array)) => {
                let array = array.as_primitive::<Decimal128Type>();
                (array.values().as_ptr().cast::<u64>(), some(array.nulls()))
            }
            (Kind::SumF64 | Kind::Avg, Some(array)) => {
                let array = array.as_primitive::<Float64Type>();
                (array.values().as_ptr().cast::<u64>(), some(array.nulls()))
            }
        };
        Self {
            kind: agg.kind,
            off: agg.off,
            flag: agg.flag,
            values,
            strings,
            nulls,
        }
    }
}

/// Fold a run of non-null decimals before touching the group's state.
/// Wrapping addition is associative, including across word boundaries.
///
/// # Safety
/// As for [`apply_run`], with `n` positive and the input a Decimal128.
#[inline(always)]
unsafe fn apply_decimals(
    op: &Op<'_>,
    foff: usize,
    state: *mut u64,
    row: usize,
    n: usize,
) {
    // SAFETY: each value has two words and every row is in the batch.
    unsafe {
        let mut sum = 0i128;
        for i in row..row + n {
            sum = sum.wrapping_add(decimal(op.values.add(2 * i)));
        }
        let s = state.add(op.off);
        if op.kind == Kind::AvgDecimal {
            *s += n as u64;
            add_decimal(s.add(1), sum);
        } else {
            add_decimal(s, sum);
            *state.add(foff) |= op.flag;
        }
    }
}

/// Adds row `row` of the argument of `op` to the state at `state`.
///
/// # Safety
/// `state` is the address of `plan.w` writable words, and `row` is a row of the batch of `op`.
#[inline(always)]
unsafe fn apply_one(op: &Op<'_>, foff: usize, state: *mut u64, row: usize) {
    // SAFETY: by the contract of this function.
    unsafe {
        let s = state.add(op.off);
        if op.kind == Kind::CountStar {
            *s += 1;
            return;
        }
        if let Some(nulls) = &op.nulls
            && !nulls.is_valid(row)
        {
            return;
        }
        match op.kind {
            Kind::MinStr | Kind::MaxStr => {
                let value = op.strings.as_ref().expect("string argument").pair(row);
                update_extreme(op.kind, op.flag, state.add(foff), s, value.as_ptr());
            }
            Kind::CountStar | Kind::Count => *s += 1,
            Kind::SumI64 | Kind::SumU64 => {
                *s = (*s).wrapping_add(*op.values.add(row));
                *state.add(foff) |= op.flag;
            }
            Kind::SumDecimal | Kind::AvgDecimal => {
                apply_decimals(op, foff, state, row, 1);
            }
            Kind::SumF64 => {
                let value = f64::from_bits(*op.values.add(row));
                *s = (f64::from_bits(*s) + value).to_bits();
                *state.add(foff) |= op.flag;
            }
            Kind::Avg => {
                *s += 1;
                let sum = s.add(1);
                let value = f64::from_bits(*op.values.add(row));
                *sum = (f64::from_bits(*sum) + value).to_bits();
            }
            Kind::MinI64 | Kind::MaxI64 | Kind::MinU64 | Kind::MaxU64 => {
                let min = matches!(op.kind, Kind::MinI64 | Kind::MinU64);
                let signed = matches!(op.kind, Kind::MinI64 | Kind::MaxI64);
                let flags = state.add(foff);
                let (held, value) = (*s, *op.values.add(row));
                let less = if signed {
                    (value as i64) < (held as i64)
                } else {
                    value < held
                };
                let better = if min { less } else { value != held && !less };
                if *flags & op.flag == 0 || better {
                    *s = value;
                }
                *flags |= op.flag;
            }
        }
    }
}

/// Adds rows `row..row + n` of the arguments of `ops`, all of one group, to the state at
/// `state`.
///
/// # Safety
/// `state` is the address of `plan.w` writable words, and the rows are of the batch of `ops`.
#[inline(always)]
unsafe fn apply_run(ops: &[Op<'_>], foff: usize, state: *mut u64, row: usize, n: usize) {
    // SAFETY: by the contract of this function.
    unsafe {
        if n == 1 {
            for op in ops {
                apply_one(op, foff, state, row);
            }
            return;
        }
        for op in ops {
            match (op.kind, &op.nulls) {
                (Kind::CountStar, _) | (Kind::Count, None) => {
                    *state.add(op.off) += n as u64
                }
                (Kind::SumDecimal | Kind::AvgDecimal, None) => {
                    apply_decimals(op, foff, state, row, n);
                }
                _ => {
                    for row in row..row + n {
                        apply_one(op, foff, state, row);
                    }
                }
            }
        }
    }
}

/// Adds `value`, the 8 bytes of an argument that is not null, to the state at `state`.
///
/// # Safety
/// `state` is the address of `plan.w` writable words.
#[inline(always)]
unsafe fn apply_value(agg: &Agg, foff: usize, state: *mut u64, value: u64) {
    // SAFETY: by the contract of this function.
    unsafe {
        let s = state.add(agg.off);
        match agg.kind {
            Kind::MinStr | Kind::MaxStr | Kind::SumDecimal | Kind::AvgDecimal => {
                unreachable!("raw arguments fit in one word")
            }
            Kind::CountStar | Kind::Count => *s += 1,
            Kind::SumI64 | Kind::SumU64 => {
                *s = (*s).wrapping_add(value);
                *state.add(foff) |= agg.flag;
            }
            Kind::SumF64 => {
                *s = (f64::from_bits(*s) + f64::from_bits(value)).to_bits();
                *state.add(foff) |= agg.flag;
            }
            Kind::Avg => {
                *s += 1;
                let sum = s.add(1);
                *sum = (f64::from_bits(*sum) + f64::from_bits(value)).to_bits();
            }
            Kind::MinI64 | Kind::MaxI64 | Kind::MinU64 | Kind::MaxU64 => {
                let min = matches!(agg.kind, Kind::MinI64 | Kind::MinU64);
                let signed = matches!(agg.kind, Kind::MinI64 | Kind::MaxI64);
                let flags = state.add(foff);
                let held = *s;
                let less = if signed {
                    (value as i64) < (held as i64)
                } else {
                    value < held
                };
                let better = if min { less } else { value != held && !less };
                if *flags & agg.flag == 0 || better {
                    *s = value;
                }
                *flags |= agg.flag;
            }
        }
    }
}

/// Adds the raw rows whose argument words are at `from` to the states at `into`, pairwise.
///
/// # Safety
/// Each of `into` is the address of `plan.w` writable words, and each of `from` that of the
/// argument words of a raw row.
unsafe fn apply_raw(plan: &FusedPlan, raw: &RawPlan, into: &[usize], from: &[usize]) {
    let foff = plan.flags_off.unwrap_or(0);
    for (agg, arg) in plan.aggs.iter().zip(&raw.args) {
        // SAFETY: by the contract of this function.
        unsafe {
            let Some(arg) = arg else {
                for state in into {
                    *(*state as *mut u64).add(agg.off) += 1;
                }
                continue;
            };
            for (state, words) in into.iter().zip(from) {
                let words = *words as *const u64;
                if (*words.add(arg.valid_word) >> arg.valid_shift) & 1 != 0 {
                    apply_value(agg, foff, *state as *mut u64, arg.value(words));
                }
            }
        }
    }
}

/// Appends to `states` the rows `[key][state]` of the raw rows of `bufs`, one each.
fn raw_states(plan: &FusedPlan, bufs: &[&PartBuf], states: &mut Vec<u64>) {
    let Some(raw) = &plan.raw else {
        return;
    };
    let (k, stride) = (plan.k, plan.stride());
    let width = k + raw.words;
    let blocks = || {
        bufs.iter()
            .flat_map(|buf| buf.full.iter().chain(std::iter::once(&buf.cur)))
    };
    let rows = blocks().map(|block| block.len() / width).sum::<usize>();
    let start = states.len();
    states.resize(start + rows * stride, 0);
    let base = states.as_mut_ptr();
    let (mut into, mut from) = (vec![], vec![]);
    let mut at = start;
    for block in blocks() {
        for row in block.chunks_exact(width) {
            states[at..at + k].copy_from_slice(&row[..k]);
            // SAFETY: the row of `states` at `at` has `stride` = k + w words, and the raw row
            // `width` >= k.
            unsafe {
                into.push(base.add(at + k) as usize);
                from.push(row.as_ptr().add(k) as usize);
            }
            at += stride;
        }
    }
    // SAFETY: the states are those of rows of `states`, which did not move since, and the
    // words those of raw rows.
    unsafe { apply_raw(plan, raw, &into, &from) };
}

/// What the states of a batch of the partial aggregation of the plan add to the states of
/// their groups: `states` holds a column for each state of each aggregate, in order.
fn state_ops<'a>(plan: &FusedPlan, states: &'a [Option<ArrayRef>]) -> Vec<Op<'a>> {
    let mut columns = states.iter().map(|state| state.as_ref());
    let mut next = || columns.next().flatten().expect("a column for each state");
    let mut ops = vec![];
    for agg in &plan.aggs {
        // A count is added to the count held, as a sum that sets no flag is.
        let count = |values: *const u64, off: usize| Op {
            kind: Kind::SumU64,
            off,
            flag: 0,
            values,
            strings: None,
            nulls: None,
        };
        match agg.kind {
            Kind::CountStar | Kind::Count => {
                let counts = next().as_primitive::<Int64Type>();
                ops.push(count(counts.values().as_ptr().cast::<u64>(), agg.off));
            }
            Kind::Avg | Kind::AvgDecimal => {
                let counts = next().as_primitive::<UInt64Type>();
                let mut count_op = count(counts.values().as_ptr(), agg.off);
                count_op.nulls = counts.nulls().filter(|n| n.null_count() > 0).cloned();
                ops.push(count_op);
                let mut sum = Op::new(agg, Some(next()));
                sum.kind = if agg.kind == Kind::AvgDecimal {
                    Kind::SumDecimal
                } else {
                    Kind::SumF64
                };
                sum.off += 1;
                ops.push(sum);
            }
            _ => ops.push(Op::new(agg, Some(next()))),
        }
    }
    ops
}

/// The partial aggregation of the plan, in which a task of phase 1 begins.
///
/// A few groups are aggregated fastest a column at a time in a table that holds them
/// all, as the partial aggregation of the plan does: the task has its table, and leaves
/// it where the groups are many, and the rows that follow go to the table of phase 1 and
/// the partitions, which do better with many groups than what the partial aggregation
/// does instead. So few groups cost what they cost the plan, and many what they cost
/// phase 1. The groups the task holds when it leaves go to their partitions as states.
///
/// The task leaves where the partial aggregation would stop aggregating its input or would
/// empty its table to keep it in the cache, by the rules of the partial aggregation itself,
/// and where the memory pool refuses the table. It leaves sooner where nearly each of the
/// first [`OWN_FIRST_ROWS`] rows starts a group, as rows of nearly unique keys do (keys of
/// fewer groups are seen to recur in more rows than these). Where the partial aggregation
/// lets its table grow on past the cache, as it does for a table whose rows start fewer and
/// fewer groups, such keys may still recur soon after they came, and a table that stays in
/// the cache then holds them as well: the task sends [`OWN_TRY_ROWS`] rows to the table of
/// phase 1 to see, leaves if one in [`OWN_HIT_INVERSE`] found its group there, and
/// otherwise stays.
///
/// Where most tasks of the last run of the same plan left, those of the next begin past it
/// ([`Tuning::remembers`]): what a task aggregates before it leaves costs more than it
/// would in the table of phase 1. Where they stayed, but sent on many of their rows, the next
/// run does so once to compare: see [`Shared::sent_all`]. Where the plan has not run, but the last run of one of its
/// shape left, or the statistics of the input put its groups well past the cache, a task
/// continues past the cache only while the table reduces enough rows and fits
/// its budget ([`Tuning::priors`]).
struct Own {
    table: AggregateHashTable<PartialMarker>,
    skip: Option<SkipAggregationProbe>,
    cache: CacheFlush,
    /// Whether the rows go to the table of phase 1, to see whether they find their
    /// groups there, and whether they went.
    tries: bool,
    tried: bool,
    /// The memory of the table.
    reservation: MemoryReservation,
    share: PoolShare,
    /// Where the groups of a partition that stayed to the end are recorded, as the
    /// partial aggregation records them for the runs that follow.
    counts: Arc<GroupCounts>,
    partition: usize,
    /// The rows aggregated.
    rows: usize,
    /// Peak bytes allowed past the cache when a prior predicts many groups.
    probe_limit: Option<usize>,
}

/// What a task in the partial aggregation of the plan does after a batch.
enum After {
    Stays,
    /// Sends a window of rows to the table of phase 1, to see.
    Tries,
    Leaves,
}

/// A task leaves a partial aggregation whose table grows past the cache if one row in
/// this many of a window finds its group in the table of phase 1.
const OWN_HIT_INVERSE: usize = 2;

/// The rows a task in the partial aggregation of the plan sends to the table of phase 1 to
/// see whether they find their groups there.
const OWN_TRY_ROWS: usize = 1 << 14;

/// One group in this many tells how often the groups of states recur, once it has this many
/// rows and the states take [`Tuning::recur_bytes`]. A run whose groups recur more often than
/// [`MOST_RECUR`] times goes back to the final aggregation of the plan.
const RECUR_SAMPLE: u64 = 1 << 10;
const RECUR_ROWS: usize = 1 << 8;
const MOST_RECUR: usize = 4;

/// The rows after which a task in the partial aggregation of the plan first sees whether
/// they start so many groups that it leaves: [`OWN_FIRST_PERMILLE`] in a thousand.
const OWN_FIRST_ROWS: usize = 1 << 15;
const OWN_FIRST_PERMILLE: usize = 950;

impl Own {
    /// The partial aggregation of partition `partition` of the input, where the tasks
    /// begin in it.
    fn new(
        plan: &FusedPlan,
        context: &Arc<TaskContext>,
        partition: usize,
        probe_limit: Option<usize>,
    ) -> Result<Option<Self>> {
        if !plan.begins_own {
            return Ok(None);
        }
        let Some(agg) = plan.partial.downcast_ref::<AggregateExec>() else {
            return Ok(None);
        };
        let mut table = AggregateHashTable::<PartialMarker>::new(
            agg,
            partition,
            Arc::clone(&agg.schema),
            context.session_config().batch_size(),
        )?;
        let reservation = MemoryConsumer::new(format!("FusedAggregate[{partition}]"))
            .with_can_spill(true)
            .register(context.memory_pool());
        table.reserve_expected_groups(agg, context.memory_pool().as_ref(), &reservation);
        super::reserve_initial_table(&reservation, table.memory_size());
        Ok(Some(Self {
            table,
            skip: skip_aggregation_probe(agg, context, partition),
            cache: CacheFlush::of(agg),
            tries: false,
            tried: false,
            reservation,
            share: PoolShare::new(
                context.memory_pool(),
                agg.cache.output_partitioning().partition_count(),
            ),
            counts: agg.group_counts.shared(),
            partition,
            rows: 0,
            probe_limit,
        }))
    }

    /// Aggregates a batch, and says what the task does next.
    fn batch(&mut self, batch: &RecordBatch) -> Result<After> {
        let rows = batch.num_rows();
        let before = self.table.building_group_count();
        self.table.aggregate_batch(batch)?;
        let groups = self.table.building_group_count();
        let first = self.rows < OWN_FIRST_ROWS;
        self.rows += rows;
        if first
            && self.rows >= OWN_FIRST_ROWS
            && groups * 1000 >= self.rows * OWN_FIRST_PERMILLE
        {
            return Ok(After::Leaves);
        }
        // A prior lets us check the ordinary reduction threshold early.
        // A large table can still discard most of the input as duplicates.
        let limit = self.probe_limit.filter(|_| groups > CACHED_GROUPS);
        if let Some(skip) = &mut self.skip {
            skip.update_state_with_table(rows, groups - before, groups);
            if skip.should_skip() || (limit.is_some() && skip.exceeds_ratio()) {
                return Ok(After::Leaves);
            }
        }
        let grew = self.cache.grows();
        if self.cache.emits_after(rows, groups) {
            return Ok(After::Leaves);
        }
        let size = self.table.memory_size_for_next_batch(rows);
        if limit.is_some_and(|bytes| size > bytes) {
            return Ok(After::Leaves);
        }
        let growth = size.saturating_sub(self.table.memory_size());
        match self
            .share
            .try_reserve_ahead(&self.reservation, size, growth)
        {
            Ok(()) => {}
            Err(DataFusionError::ResourcesExhausted(_)) => return Ok(After::Leaves),
            Err(error) => return Err(error),
        }
        Ok(if !grew && self.cache.grows() && !self.tried {
            self.tried = true;
            After::Tries
        } else {
            After::Stays
        })
    }
}

/// The slots a group may take in the table of phase 1, from the one its hash names.
const WINDOW: usize = 4;
/// The rows phase 1 handles at a time.
const CHUNK: usize = 1024;
/// Per-task budget for a partial table or buffering rows after fallback.
const FALLBACK_BYTES: usize = 8 << 20;
/// The bytes of the largest block of a partition. A task holds a block of each partition
/// open, and blocks double up to this, so it bounds what the open blocks take beyond their
/// rows (a task has hundreds of partitions), whatever the width of the rows.
const BLOCK_BYTES: usize = 16 << 10;
/// The rows that go straight to their partitions, for each row of those after which phase
/// 1 decided that its table does not reduce them.
const BYPASS: usize = 16;

/// The bytes of a table of phase 1 of `cap` slots, of rows of `stride` words.
fn slots_bytes(cap: usize, stride: usize) -> usize {
    (cap + WINDOW + 1) * (stride * 8 + 8)
}

/// A task's share of the common block reservation. Blocks are still
/// allocated and trimmed at their actual size. Only requests to the pool
/// are batched, across destinations and both raw and state rows.
struct BlockCredit {
    batch: usize,
    unused: usize,
}

impl BlockCredit {
    fn new(inputs: usize, fallback_bytes: usize) -> Self {
        // Many inputs contend on one reservation. With few inputs keep exact
        // accounting, especially for concurrent small queries. The main and
        // null-key instances together can hold at most 1/8 of a task's
        // fallback allowance in unused credit (1/16 of a finite pool per run).
        let batch = if inputs > 16 {
            (4 * BLOCK_BYTES).min(fallback_bytes / 16)
        } else {
            0
        };
        Self { batch, unused: 0 }
    }

    /// Return false only when the pool refused the exact deficit. Even then
    /// the current input batch needs its block and the caller spills after it.
    fn reserve(&mut self, pool: &MemoryReservation, bytes: usize, ask: bool) -> bool {
        if bytes <= self.unused {
            self.unused -= bytes;
            return true;
        }
        let needed = bytes - std::mem::take(&mut self.unused);
        if !ask {
            pool.grow(needed);
            return true;
        }
        if self.batch > needed {
            if pool.try_grow_optional(self.batch).is_ok() {
                self.unused = self.batch - needed;
                return true;
            }
            // Don't repeatedly ask a busy pool for optional space.
            self.batch = 0;
        }
        if pool.try_grow(needed).is_err() {
            pool.grow(needed);
            return false;
        }
        true
    }
}

/// One key column and the layout used to pack it in this batch.
struct KeyInput<'a> {
    col: &'a KeyCol,
    data: arrow::array::ArrayData,
    nulls: Option<((usize, u32), NullBuffer)>,
}

impl<'a> KeyInput<'a> {
    fn new(col: &'a KeyCol, array: &ArrayRef) -> Self {
        let nulls = array.logical_nulls().filter(|n| n.null_count() > 0);
        Self {
            col,
            data: array.to_data(),
            nulls: col.null.zip(nulls),
        }
    }
}

/// Pack fixed-width keys for one chunk. For dense keys in exchange order,
/// compute the exchange hash as we read each value. A string, a null or a
/// different exchange key still uses the ordinary batch hasher.
fn pack_keys<const K: usize>(
    keys: &mut [[u64; K]],
    inputs: &[KeyInput<'_>],
    lo: usize,
    mut hashes: Option<&mut [u64]>,
) {
    let n = keys.len();
    debug_assert!(hashes.as_deref().is_none_or(|h| h.len() == n));
    if hashes.is_none() {
        keys.fill([0; K]);
    }
    for (index, KeyInput { col, data, nulls }) in inputs.iter().enumerate() {
        if col.string {
            continue;
        }
        let offset = data.offset() + lo;
        let buffer = &data.buffers()[0];
        macro_rules! pack {
            ($native:ty, $bits:ty) => {{
                let values = &buffer.typed_data::<$native>()[offset..offset + n];
                if let Some(hashes) = hashes.as_deref_mut() {
                    let state = REPARTITION_RANDOM_STATE.random_state();
                    if index == 0 {
                        debug_assert_eq!((col.word, col.shift), (0, 0));
                        for ((key, hash), &value) in
                            keys.iter_mut().zip(hashes).zip(values)
                        {
                            *key = [0; K];
                            key[0] = value as $bits as u64;
                            *hash = hash_primitive_value(value, state, None);
                        }
                    } else {
                        for ((key, hash), &value) in
                            keys.iter_mut().zip(hashes).zip(values)
                        {
                            key[col.word] |= (value as $bits as u64) << col.shift;
                            *hash = hash_primitive_value(value, state, Some(*hash));
                        }
                    }
                } else {
                    for (key, &value) in keys.iter_mut().zip(values) {
                        key[col.word] |= (value as $bits as u64) << col.shift;
                    }
                }
            }};
        }
        // Hash the native value. Only the packed representation is unsigned.
        match col.natural {
            DataType::Int8 => pack!(i8, u8),
            DataType::UInt8 => pack!(u8, u8),
            DataType::Int16 => pack!(i16, u16),
            DataType::UInt16 => pack!(u16, u16),
            DataType::Int32 => pack!(i32, u32),
            DataType::UInt32 => pack!(u32, u32),
            DataType::Int64 => pack!(i64, u64),
            DataType::UInt64 => pack!(u64, u64),
            _ => unreachable!("fixed key layout"),
        }
        if let Some(((word, shift), nulls)) = nulls {
            let value = !(u64::MAX >> (64 - 8 * col.width) << col.shift);
            for (i, key) in keys.iter_mut().enumerate() {
                if nulls.is_null(lo + i) {
                    key[col.word] &= value;
                    key[*word] |= 1 << shift;
                }
            }
        }
    }
}

/// Phase 1 of one input partition.
///
/// Its table is a cache of groups: a group lives in one of a few slots named by its hash.
/// A row whose group is there is added to it. A row whose group is not takes a free slot,
/// or where there is none the place of one of the groups there, which goes to its
/// partition. So the groups that recur stay and those that do not pass through, and what
/// leaves is never more than what came in. A row with the key of the row before it is
/// added to where that one went, without a lookup.
///
/// The table is small enough for the processor's cache. Where rows do not find their
/// groups in it, rows go straight to their partitions for a while.
struct Phase1<const K: usize> {
    plan: Arc<FusedPlan>,
    /// Rows `[key][state]`: `cap + WINDOW` slots, then that of the zero key. An empty slot's
    /// key is zero.
    data: Vec<u64>,
    /// The partition of the group of each slot.
    slot_part: Vec<u32>,
    cap: usize,
    has_zero: bool,
    bufs: Vec<PartBuf>,
    /// Per partition, the addresses of the next row of its current block and of its end.
    cursors: Vec<[usize; 2]>,
    /// The same for the raw rows.
    raw_bufs: Vec<PartBuf>,
    raw_cursors: Vec<[usize; 2]>,
    raw_scratch: Vec<u64>,
    keys: Vec<[u64; K]>,
    /// String key pairs in row order, borrowing long values from the current batch.
    strings: Vec<u64>,
    /// The long strings of the groups that left the batch they came in.
    arena: Arena,
    /// The bytes of the arena reserved.
    arena_reserved: usize,
    exchange_hashes: Vec<u64>,
    /// The rows of a chunk that go straight to their partitions, and those partitions.
    scratch: Vec<u64>,
    scratch_parts: Vec<u32>,
    /// The rows that still go straight to their partitions.
    bypass_left: usize,
    /// The rows seen, and those that found their group, since the last decision.
    window_rows: usize,
    window_hits: usize,
    /// Of those, the rows that looked up their group in the table, and those that found it.
    window_looked: usize,
    window_found: usize,
    /// The rows of the last window decided on, and those of them that found their group.
    judged: Option<(usize, usize)>,
    /// The partial aggregation of the plan, while the task is in it, and whether the
    /// task began in it.
    own: Option<Own>,
    began_own: bool,
    /// How many rows sent straight to the partitions would outweigh
    /// this task's sample of the partial aggregation.
    recheck_after: Option<usize>,
    side: SideMap,
    /// Phase 1 of the rows with a null key column, from the first of them.
    nulls: Option<Box<dyn NullRows>>,
    metrics: Phase1Metrics,
    shared: Arc<Shared>,
    /// The partitions per output partition: those of the plan, and one after the fallback,
    /// when the final aggregation takes the rows as they come.
    subs: usize,
    /// Whether the memory pool refused a block since the last batch. The block was taken
    /// all the same: the rows of the batch need it.
    over: bool,
    /// Whether this task sends its rows on as states rather than keeping them for phase 2.
    fallback: bool,
    spilling: bool,
    /// The rounds of compaction that the task left its rows to the partitions for.
    rounds: usize,
    block_credit: BlockCredit,
    /// The bytes of the blocks of the partitions.
    held: usize,
    /// The bytes reserved for the groups of `side`.
    side_bytes: usize,
    table_bytes: usize,
    /// The rows of input so far.
    seen: usize,
    /// The hashes of a sample of the groups sent as states, and their rows: see
    /// [`Self::recurs`].
    sample: HashSet<u64>,
    sampled: usize,
}

impl<const K: usize> Phase1<K> {
    fn new(plan: Arc<FusedPlan>, shared: Arc<Shared>, metrics: Phase1Metrics) -> Self {
        let partitions = plan.partitions();
        let cap = plan.local_slots;
        let stride = plan.stride();
        let table_bytes = slots_bytes(cap, stride) + partitions * 144;
        shared.reservation.grow(table_bytes);
        let inputs = plan.sharers();
        Self {
            block_credit: BlockCredit::new(inputs, shared.fallback_bytes),
            shared,
            subs: plan.subs(),
            over: false,
            fallback: false,
            spilling: false,
            rounds: 0,
            held: 0,
            side_bytes: 0,
            table_bytes,
            seen: 0,
            data: vec![0; (cap + WINDOW + 1) * stride],
            slot_part: vec![0; cap + WINDOW + 1],
            cap,
            has_zero: false,
            bufs: (0..partitions).map(|_| PartBuf::default()).collect(),
            cursors: vec![[0, 0]; partitions],
            raw_bufs: (0..partitions).map(|_| PartBuf::default()).collect(),
            raw_cursors: vec![[0, 0]; partitions],
            raw_scratch: match &plan.raw {
                Some(raw) => vec![0; CHUNK * raw.words],
                None => vec![],
            },
            keys: vec![],
            strings: vec![],
            arena: Arena::default(),
            arena_reserved: 0,
            exchange_hashes: vec![],
            scratch: vec![0; CHUNK * stride],
            scratch_parts: vec![0; CHUNK],
            bypass_left: if plan.tuning.preagg == Preagg::Never {
                usize::MAX
            } else {
                0
            },
            window_rows: 0,
            window_hits: 0,
            window_looked: 0,
            window_found: 0,
            judged: None,
            own: None,
            began_own: false,
            sample: HashSet::new(),
            sampled: 0,
            recheck_after: None,
            side: HashMap::new(),
            nulls: None,
            metrics,
            plan,
        }
    }

    /// Sets the length of the current block of `part` to what was written.
    fn sync(&mut self, part: usize, raw: bool) {
        let (buf, at) = if raw {
            (&mut self.raw_bufs[part], self.raw_cursors[part][0])
        } else {
            (&mut self.bufs[part], self.cursors[part][0])
        };
        if at != 0 {
            let words = (at - buf.cur.as_ptr() as usize) / 8;
            // SAFETY: the words up to the cursor were written, within the capacity.
            unsafe { buf.cur.set_len(words) };
        }
    }

    #[cold]
    #[inline(never)]
    fn next_block(&mut self, part: usize, stride: usize, raw: bool) {
        self.sync(part, raw);
        let buf = if raw {
            &mut self.raw_bufs[part]
        } else {
            &mut self.bufs[part]
        };
        let most = (BLOCK_BYTES / (stride * 8)).max(16);
        let rows = if buf.cur.capacity() == 0 {
            (self.shared.fallback_bytes / self.plan.partitions() / (stride * 8))
                .clamp(1, 16)
        } else {
            (buf.cur.capacity() / stride * 2).min(most)
        };
        let bytes = rows * stride * 8;
        // After refusal, spill or fallback, finish the batch without
        // asking: a pool with nothing left may make the caller wait.
        let ask = !(self.over || self.fallback || self.spilling);
        if !self
            .block_credit
            .reserve(&self.shared.reservation, bytes, ask)
        {
            self.over = true;
        }
        buf.bytes += bytes;
        self.held += bytes;
        let done = std::mem::replace(&mut buf.cur, Vec::with_capacity(rows * stride));
        if !done.is_empty() {
            buf.full.push(done);
        }
        let base = buf.cur.as_mut_ptr() as usize;
        let cursor = [base, base + rows * stride * 8];
        if raw {
            self.raw_cursors[part] = cursor;
        } else {
            self.cursors[part] = cursor;
        }
    }

    /// Append the key and its packed arguments as a single raw row.
    ///
    /// # Safety
    /// `args` points to `words` readable argument words in scratch, and `part` is a partition.
    #[inline(always)]
    unsafe fn push_raw(
        &mut self,
        part: usize,
        key: [u64; K],
        args: *const u64,
        words: usize,
    ) {
        let width = K + words;
        // SAFETY: by the contract of this function; the cursor is within its block.
        unsafe {
            if self.raw_cursors.get_unchecked(part)[0]
                == self.raw_cursors.get_unchecked(part)[1]
            {
                self.next_block(part, width, true);
            }
            let cursor = self.raw_cursors.get_unchecked_mut(part);
            let dest = cursor[0] as *mut u64;
            dest.cast::<[u64; K]>().write(key);
            copy_row(args, dest.add(K), words);
            cursor[0] += width * 8;
        }
    }

    /// Reserves one state row in `part`.
    ///
    /// # Safety
    /// `part` is a partition. The caller must initialize all `stride` words of the row
    /// before the next append, using the same stride for the whole partition.
    #[inline(always)]
    unsafe fn next_row(&mut self, part: usize, stride: usize) -> *mut u64 {
        debug_assert_eq!(stride, self.plan.stride());
        // SAFETY: by the contract of this function, the cursor is within its block.
        unsafe {
            let cursor = self.cursors.get_unchecked(part);
            if cursor[0] == cursor[1] {
                self.next_block(part, stride, false);
            }
            let cursor = self.cursors.get_unchecked_mut(part);
            let output = cursor[0] as *mut u64;
            cursor[0] += stride * 8;
            output
        }
    }

    /// Appends the row at `row` to partition `part`.
    ///
    /// # Safety
    /// `row` is the address of `stride` words, and `part` is a partition.
    #[inline(always)]
    unsafe fn push(&mut self, part: usize, row: *const u64, stride: usize) {
        // SAFETY: by the contract of this function.
        unsafe {
            let output = self.next_row(part, stride);
            copy_row(row, output, stride);
            for off in &self.plan.extrema {
                let word = self.plan.kw() + off;
                let pair = self
                    .arena
                    .own_string(row.add(word).cast::<[u64; 2]>().read());
                output.add(word).cast::<[u64; 2]>().write(pair);
            }
        }
    }

    fn batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let plan = Arc::clone(&self.plan);
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(());
        }
        self.metrics.rows.add(rows);
        self.seen += rows;
        if self.own_batch(batch)? {
            return Ok(());
        }
        if plan.source == Source::States {
            self.exchange_hashes.clear();
            self.states(batch)?;
            self.recurs();
            return Ok(());
        }
        let groups = plan
            .group_exprs
            .iter()
            .map(|expr| expr.evaluate(batch)?.into_array(rows))
            .collect::<Result<Vec<_>>>()?;
        // Raw rows take the arguments as they are kept, which may be before a cast.
        let raw = plan
            .raw
            .as_ref()
            .filter(|_| !self.fallback && self.bypass_left >= rows);
        let args = plan
            .aggs
            .iter()
            .enumerate()
            .map(|(i, agg)| {
                let (expr, cast_to) = match (raw, &agg.expr) {
                    (_, None) => return Ok(None),
                    (None, Some(expr)) => (expr, &agg.cast_to),
                    (Some(raw), Some(_)) => {
                        let arg = raw.args[i].as_ref().expect("has an argument");
                        (&arg.expr, &arg.cast_to)
                    }
                };
                let array = expr.evaluate(batch)?.into_array(rows)?;
                Ok(Some(match cast_to {
                    Some(data_type) => cast(&array, data_type)?,
                    None => array,
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        self.split(&groups, &args, raw, &batch.schema(), false)?;
        self.tried()
    }

    /// Aggregates or partitions the rows of a batch, those with a null key column apart
    /// from the others: their key columns and the arguments of the aggregates, as raw
    /// rows keep them with `raw`, or with `states` the states of the partial aggregation
    /// of the plan, a column for each, which go to the partitions of their groups.
    fn split(
        &mut self,
        groups: &[ArrayRef],
        args: &[Option<ArrayRef>],
        raw: Option<&RawPlan>,
        schema: &Schema,
        states: bool,
    ) -> Result<()> {
        let plan = Arc::clone(&self.plan);
        let rows = groups[0].len();
        if plan.string_count != 0 || !plan.extrema.is_empty() {
            for array in groups.iter().chain(args.iter().flatten()) {
                if array.data_type() == &DataType::LargeUtf8 {
                    let array = array.as_string::<i64>();
                    if array.value_data().len() > u32::MAX as usize
                        && array
                            .value_offsets()
                            .windows(2)
                            .any(|offsets| offsets[1] - offsets[0] > i64::from(u32::MAX))
                    {
                        return Err(exec_datafusion_err!(
                            "String exceeds fused aggregation's 32-bit length limit"
                        ));
                    }
                }
            }
        }
        // Rows with a null key column are aggregated apart: their keys take more bits.
        let mut nulls: Option<NullBuffer> = None;
        for array in groups {
            if let Some(more) = array.logical_nulls().filter(|n| n.null_count() > 0) {
                nulls = NullBuffer::union(nulls.as_ref(), Some(&more));
            }
        }
        let Some(nulls) = nulls else {
            return self.rows(groups, args, raw, None, states);
        };
        let valid = BooleanArray::new(nulls.inner().clone(), None);
        let pick = |by: &BooleanArray| {
            // Many columns by one filter: what it selects is worked out once.
            let by = FilterBuilder::new(by).optimize().build();
            let groups = groups
                .iter()
                .map(|array| Ok(by.filter(array)?))
                .collect::<Result<Vec<_>>>()?;
            let args = args
                .iter()
                .map(|array| array.as_ref().map(|a| Ok(by.filter(a)?)).transpose())
                .collect::<Result<Vec<_>>>()?;
            Ok::<_, DataFusionError>((groups, args))
        };
        // The fewer of the two kinds of rows are copied out of the batch. The others stay
        // where they are, and what aggregates them skips the rows of the other kind.
        let few_nulls = nulls.null_count() * 2 <= rows;
        if let Some(null_plan) = &plan.nulls {
            let phase = self.nulls.get_or_insert_with(|| {
                null_rows(
                    Arc::clone(null_plan),
                    Arc::clone(&self.shared),
                    self.metrics.clone(),
                )
            });
            if few_nulls {
                let (groups, mut args) = pick(&not(&valid)?)?;
                phase.null_rows(
                    &groups,
                    &mut args,
                    raw.is_some(),
                    schema,
                    None,
                    states,
                )?;
            } else {
                let skip = Some(Skip {
                    valid: &nulls,
                    skips: true,
                });
                let mut args = args.to_vec();
                phase.null_rows(
                    groups,
                    &mut args,
                    raw.is_some(),
                    schema,
                    skip,
                    states,
                )?;
            }
        } else {
            // A task whose rows with a null key column go to the map begins here.
            debug_assert!(!states);
            let (groups, mut args) = pick(&not(&valid)?)?;
            if let Some(raw) = raw {
                // The map takes the arguments as the aggregates do.
                aggregate_args(&plan, raw, &mut args, schema)?;
            }
            let mut hashes = vec![0; groups[0].len()];
            create_hashes(
                plan.hash_cols.iter().map(|col| &groups[*col]),
                REPARTITION_RANDOM_STATE.random_state(),
                &mut hashes,
            )?;
            self.side_rows(&groups, &args, &hashes);
        }
        if nulls.null_count() == rows {
            return Ok(());
        }
        if few_nulls {
            let skip = Some(Skip {
                valid: &nulls,
                skips: false,
            });
            return self.rows(groups, args, raw, skip, states);
        }
        let (groups, args) = pick(&valid)?;
        self.rows(&groups, &args, raw, None, states)
    }

    /// Aggregates a batch in the partial aggregation of the plan, while the task is in
    /// it. Returns whether it did: otherwise the batch is still to aggregate.
    fn own_batch(&mut self, batch: &RecordBatch) -> Result<bool> {
        let Some(own) = &mut self.own else {
            return Ok(false);
        };
        if self.fallback {
            // The final aggregations wait for what the task holds.
            self.leave_own()?;
            return Ok(false);
        }
        if own.tries {
            return Ok(false);
        }
        self.metrics.own.add(batch.num_rows());
        match own.batch(batch)? {
            After::Stays => {}
            After::Tries => {
                own.tries = true;
                self.judged = None;
            }
            After::Leaves => self.leave_own()?,
        }
        Ok(true)
    }

    /// Decides, once a window of rows went to the table to see whether they find their
    /// groups there, between it and the partial aggregation of the plan.
    fn tried(&mut self) -> Result<()> {
        let Some(own) = &mut self.own else {
            return Ok(());
        };
        let Some((seen, hits)) = self.judged.filter(|_| own.tries) else {
            return Ok(());
        };
        own.tries = false;
        if hits * OWN_HIT_INVERSE >= seen {
            return self.leave_own();
        }
        // The partial aggregation goes on. What the table holds waits in the partitions.
        self.flush();
        self.reset();
        self.bypass_left = 0;
        self.window_rows = 0;
        self.window_hits = 0;
        self.window_looked = 0;
        self.window_found = 0;
        Ok(())
    }

    /// Leaves the partial aggregation of the plan, if the task is in it: its groups go to
    /// their partitions as states.
    fn leave_own(&mut self) -> Result<()> {
        let Some(mut own) = self.own.take() else {
            return Ok(());
        };
        let Some(states) = own.table.take_state_batch()? else {
            return Ok(());
        };
        let bytes = states.get_array_memory_size();
        if let Some(spill) = &self.shared.spill
            && spill.observe_partial(own.rows, states.num_rows(), bytes)
            && self.plan.string_offsets().next().is_none()
        {
            // Only fixed-width rows have comparable costs. For strings,
            // keep using the byte budget in prefers_streaming().
            self.recheck_after = Some(own.rows.max(OWN_FIRST_ROWS));
        }
        own.reservation.resize(bytes);
        self.states(&states)
    }

    /// Sees how often the groups of the states sent to the partitions recur, by the groups of
    /// one hash in [`RECUR_SAMPLE`]: where that is often, a table of the groups takes much
    /// less memory than their states do.
    fn recurs(&mut self) {
        if self.plan.source != Source::States || self.fallback || self.spilling {
            return;
        }
        for hash in &self.exchange_hashes {
            // The low bits chose the partition of the input.
            if (hash >> 32) % RECUR_SAMPLE == 0 {
                self.sampled += 1;
                self.sample.insert(*hash);
            }
        }
        if self.held >= self.plan.tuning.recur_bytes
            && self.sampled >= RECUR_ROWS
            && self.sampled > MOST_RECUR * self.sample.len()
        {
            self.shared.fall_back();
        }
    }

    /// Sends a batch of states, as the partial aggregation of the plan makes them, to the
    /// partitions of their groups.
    fn states(&mut self, states: &RecordBatch) -> Result<()> {
        let plan = Arc::clone(&self.plan);
        let keys = plan.group_exprs.len();
        let mut columns = states.columns()[keys..].iter();
        let mut args = vec![];
        for agg in &plan.aggs {
            for _ in 0..=usize::from(agg.kind.is_avg()) {
                let state = columns.next().expect("a column for each state");
                // The least and the greatest are states as wide as the arguments.
                args.push(Some(match &agg.cast_to {
                    Some(wide) => cast(state, wide)?,
                    None => Arc::clone(state),
                }));
            }
        }
        self.split(
            &states.columns()[..keys],
            &args,
            None,
            &states.schema(),
            true,
        )
    }

    /// Ends the input: a task still in the partial aggregation of the plan leaves it.
    fn end(&mut self) -> Result<()> {
        if self.began_own {
            self.shared.ended_own(self.own.is_none());
        }
        if let Some(own) = &self.own
            && !self.fallback
            && !own.tries
        {
            // The table held all the groups of the partition, as the plan's would have.
            own.counts
                .record(own.partition, own.table.building_group_count());
        }
        self.leave_own()
    }

    /// Aggregates or partitions rows, but those to `skip`: their key columns, of which a
    /// null has a bit in the key, and the arguments of the aggregates, as raw rows keep
    /// them with `raw`.
    fn rows(
        &mut self,
        groups: &[ArrayRef],
        args: &[Option<ArrayRef>],
        raw: Option<&RawPlan>,
        skip: Option<Skip>,
        states: bool,
    ) -> Result<()> {
        // A loop of the rows that asks whether to skip each costs one without.
        if skip.is_some() {
            return self
                .rows_skipping::<true, false>(groups, args, raw, skip, states, None);
        }
        let aggs = self.plan.aggs.as_slice();
        let counts_rows = matches!(aggs, [agg] if agg.kind == Kind::CountStar);
        if states || self.plan.string_count != 1 || !(counts_rows || aggs.is_empty()) {
            return self
                .rows_skipping::<false, false>(groups, args, raw, None, states, None);
        }
        // A view that repeats is hashed, looked up and sent on once for the batch.
        let mut counts = vec![];
        let distinct = match groups {
            [group] if group.null_count() == 0 => {
                distinct_view_counts(group, &mut counts)?
            }
            _ => None,
        };
        let (groups, counts) = match &distinct {
            Some(distinct) => {
                // Rows merged here found their group as those that hit the table do, but
                // say nothing of what looking up the others is worth.
                let merged = groups[0].len() - distinct.len();
                if self.bypass_left > 0 {
                    self.bypassed(merged, 0);
                } else {
                    self.window_rows += merged;
                    self.window_hits += merged;
                }
                (std::slice::from_ref(distinct), Some(counts.as_slice()))
            }
            None => (groups, None),
        };
        if counts_rows {
            self.rows_skipping::<false, true>(groups, args, raw, None, states, counts)
        } else {
            // Without aggregates only the groups matter, not how many rows each has.
            self.rows_skipping::<false, false>(groups, args, raw, None, states, None)
        }
    }

    /// [`Self::rows`], with the skip check and the common string count
    /// layout selected once per batch. With `COUNT_ONE_STRING` there is
    /// one string key (possibly alongside fixed keys) and one COUNT(*).
    /// Its two string words and one count have fixed offsets, so table
    /// probes and updates need neither a dynamic stride nor an op loop.
    /// Only then may each row stand for several, as many as `counts` says.
    fn rows_skipping<const SKIPS: bool, const COUNT_ONE_STRING: bool>(
        &mut self,
        groups: &[ArrayRef],
        args: &[Option<ArrayRef>],
        raw: Option<&RawPlan>,
        skip: Option<Skip>,
        states: bool,
        counts: Option<&[i64]>,
    ) -> Result<()> {
        debug_assert!(COUNT_ONE_STRING || counts.is_none());
        let plan = Arc::clone(&self.plan);
        let rows = groups[0].len();
        // The rows of the input that a run of rows stands for.
        let counted = |run: Range<usize>| match counts {
            Some(counts) if COUNT_ONE_STRING => counts[run].iter().sum::<i64>() as u64,
            _ => run.len() as u64,
        };
        let inputs = plan
            .keys
            .iter()
            .zip(groups)
            .map(|(col, array)| KeyInput::new(col, array))
            .collect::<Vec<_>>();
        if let Some(raw) = raw {
            // A raw plan has only fixed-width keys. For other exchange layouts,
            // preserve both the order and the subset chosen by the partitioner.
            let fuse = plan.hash_cols.iter().copied().eq(0..groups.len())
                && groups.iter().all(|group| group.null_count() == 0);
            if fuse {
                self.exchange_hashes.resize(CHUNK, 0);
            } else {
                self.hash(groups)?;
            }
            self.batch_raw::<SKIPS>(raw, &inputs, args, skip, fuse);
            return Ok(());
        }
        let string_count = if COUNT_ONE_STRING {
            1
        } else {
            plan.string_count
        };
        let string = string_count != 0;
        let strings = plan
            .keys
            .iter()
            .zip(groups)
            .filter(|(col, _)| col.string)
            .map(|(col, array)| (Strings::new(array), col.null, array.nulls()))
            .collect::<Vec<_>>();
        let ops = if COUNT_ONE_STRING {
            vec![]
        } else if states {
            state_ops(&plan, args)
        } else {
            plan.aggs
                .iter()
                .zip(args)
                .map(|(agg, array)| Op::new(agg, array.as_ref()))
                .collect::<Vec<_>>()
        };
        // With only counts of non-null values (including no aggregates), the key
        // and run length are the entire row. There is no need to stage it in scratch.
        let counts_only = COUNT_ONE_STRING
            || !SKIPS
                && !states
                && !string
                && ops.iter().all(|op| {
                    op.kind == Kind::CountStar
                        || op.kind == Kind::Count && op.nulls.is_none()
                });
        let foff = plan.flags_off.unwrap_or(0);
        let kw = K + 2 * string_count;
        let stride = if COUNT_ONE_STRING {
            kw + 1
        } else {
            plan.stride()
        };
        debug_assert_eq!(stride, plan.stride());
        let outputs = plan.outputs as u64;
        let outputs_mask = outputs.is_power_of_two().then(|| outputs - 1);
        let (subs, sub_shift) = (self.subs as u32, 64 - plan.sub_bits);
        // The hashes of the exchange choose the partitions of the groups, and that of a
        // key with a string is made of them.
        self.hash(groups)?;

        // The key of the row before and where it went.
        let mut last: Option<([u64; K], *mut u64)> = None;
        let mut used_table = false;
        let mut lo = 0;
        while lo < rows {
            let n = CHUNK.min(rows - lo);

            self.keys.resize(n, [0; K]);
            pack_keys(&mut self.keys, &inputs, lo, None);
            if string {
                self.strings.resize(n * (kw - K), 0);
                for (index, (column, bit, nulls)) in strings.iter().enumerate() {
                    // With one view column its pairs are contiguous. Walk
                    // the views directly when no null bits need setting.
                    if COUNT_ONE_STRING
                        && nulls.is_none()
                        && matches!(column, Strings::View(_))
                    {
                        let (pairs, _) = self.strings.as_chunks_mut::<2>();
                        for (row, pair) in pairs.iter_mut().enumerate() {
                            *pair = column.pair(lo + row);
                        }
                        continue;
                    }
                    for (row, key) in self.keys.iter_mut().enumerate() {
                        let pair = if nulls.is_some_and(|valid| valid.is_null(lo + row)) {
                            if let Some((word, shift)) = bit {
                                key[*word] |= 1 << shift;
                            }
                            [0; 2]
                        } else {
                            column.pair(lo + row)
                        };
                        let start = row * (kw - K) + 2 * index;
                        self.strings[start..start + 2].copy_from_slice(&pair);
                    }
                }
                for (key, exchange) in
                    self.keys.iter_mut().zip(&self.exchange_hashes[lo..])
                {
                    // The exchange's hash chooses the output partition, so the bits that
                    // choose the rest must not be its own.
                    key[0] = mix(*exchange).max(1);
                }
            }

            // States go straight to their partitions: each is a group already.
            let bypass = self.bypass_left > 0 || states;
            used_table |= !bypass;
            let mut hits = 0;
            let mut looked = 0;
            let mut found_there = 0;
            let mut passed = 0;
            let mut evicted = 0;
            let mut skipped = 0;
            let base = self.data.as_mut_ptr();
            let mask = self.cap - 1;
            let zero_slot = self.cap + WINDOW;
            let scratch = self.scratch.as_mut_ptr();
            let mut i = 0;
            let exchange = self.exchange_hashes[lo..lo + n].as_ptr();
            // The partition of row `i` of the chunk, whose key has the hash `hash`.
            let part_of = move |i: usize, hash: u64| -> u32 {
                let sub = if subs == 1 {
                    0
                } else {
                    (hash >> sub_shift) as u32
                };
                // SAFETY: `i` < n, and the hashes are not written while a chunk is handled.
                let exchange = unsafe { *exchange.add(i) };
                let output = match outputs_mask {
                    Some(mask) => exchange & mask,
                    None => exchange % outputs,
                };
                output as u32 * subs + sub
            };
            if bypass && counts_only && last.is_none() {
                while i < n {
                    let key = self.keys[i];
                    let mut end = i + 1;
                    let text = self.strings.as_ptr().wrapping_add(i * (kw - K));
                    while end < n && self.keys[end] == key {
                        // An exchange hash alone cannot establish equality.
                        // SAFETY: both rows have their string pairs in this chunk.
                        if COUNT_ONE_STRING
                            && !unsafe {
                                same_strings(
                                    text,
                                    self.strings.as_ptr().add(end * (kw - K)),
                                    string_count,
                                )
                            }
                        {
                            break;
                        }
                        end += 1;
                    }
                    let part = part_of(i, hash_of(&key, COUNT_ONE_STRING)) as usize;
                    // SAFETY: i < n, so part_of gives a partition. The row has K
                    // fixed words and two words per string, then one per count.
                    // The strings are readable for the duration of this batch.
                    unsafe {
                        let row = self.next_row(part, stride);
                        row.cast::<[u64; K]>().write(key);
                        if COUNT_ONE_STRING {
                            self.arena.copy_keys(text, row.add(K), string_count);
                        }
                        for word in kw..stride {
                            row.add(word).write(counted(lo + i..lo + end));
                        }
                    }
                    passed += 1;
                    i = end;
                }
                self.bypassed(n, passed);
                lo += n;
                continue;
            }
            while i < n {
                // SAFETY: the keys and the strings have `n` elements, the exchange's hashes
                // one for each row of the batch, and the scratch and its partitions CHUNK
                // >= n rows; the slots of the window and the zero slot are within the
                // table, in rows of `stride` >= K words; where the row before went is a
                // row of the table or of the scratch, which holds its group until a row of
                // another key comes, or the table or the scratch changes, and `last` is
                // forgotten.
                unsafe {
                    if SKIPS
                        && let Some(skip) = &skip
                        && skip.skips(lo + i)
                    {
                        skipped += 1;
                        i += 1;
                        continue;
                    }
                    let key = *self.keys.get_unchecked(i);
                    let text = self.strings.as_ptr().add(i * (kw - K));
                    // The rows after this one with its key are of its group too.
                    let mut end = i + 1;
                    while end < n
                        && *self.keys.get_unchecked(end) == key
                        && (!string
                            || same_strings(
                                text,
                                self.strings.as_ptr().add(end * (kw - K)),
                                string_count,
                            ))
                        && !(SKIPS && skip.is_some_and(|skip| skip.skips(lo + end)))
                    {
                        end += 1;
                    }
                    let state = if let Some((last_key, state)) = last
                        && last_key == key
                        && (!string
                            || same_strings(text, state.sub(kw - K), string_count))
                    {
                        hits += 1;
                        state
                    } else if bypass {
                        // The row is made here, in the cache, and moves to its partition
                        // after the chunk: a row made there waits for memory to arrive.
                        let row = scratch.add(passed * stride);
                        zero_row(row, stride);
                        for (word, value) in key.iter().enumerate() {
                            *row.add(word) = *value;
                        }
                        if string {
                            self.arena.copy_keys(text, row.add(K), string_count);
                        }
                        *self.scratch_parts.get_unchecked_mut(passed) =
                            part_of(i, hash_of(&key, string));
                        passed += 1;
                        row.add(kw)
                    } else if key.iter().all(|word| *word == 0) {
                        looked += 1;
                        if self.has_zero {
                            hits += 1;
                            found_there += 1;
                        } else {
                            self.has_zero = true;
                            self.slot_part[zero_slot] = part_of(i, hash_key(&key));
                        }
                        base.add(zero_slot * stride + kw)
                    } else {
                        looked += 1;
                        let hash = hash_of(&key, string);
                        let pos = hash as usize & mask;
                        let mut found = usize::MAX;
                        let mut free = usize::MAX;
                        for slot in pos..pos + WINDOW {
                            let p = base.add(slot * stride);
                            let mut same = true;
                            let mut empty = true;
                            for (word, value) in key.iter().enumerate() {
                                let held = *p.add(word);
                                same &= held == *value;
                                empty &= held == 0;
                            }
                            if same
                                && (!string || same_strings(text, p.add(K), string_count))
                            {
                                found = slot;
                                break;
                            }
                            if empty && free == usize::MAX {
                                free = slot;
                            }
                        }
                        if found != usize::MAX {
                            hits += 1;
                            found_there += 1;
                            base.add(found * stride + kw)
                        } else {
                            let slot = if free != usize::MAX {
                                free
                            } else {
                                // The group there leaves for its partition.
                                let slot = pos + ((hash >> 32) as usize & (WINDOW - 1));
                                let p = base.add(slot * stride);
                                let to = *self.slot_part.get_unchecked(slot) as usize;
                                self.push(to, p, stride);
                                zero_row(p, stride);
                                evicted += 1;
                                slot
                            };
                            let p = base.add(slot * stride);
                            for (word, value) in key.iter().enumerate() {
                                *p.add(word) = *value;
                            }
                            if string {
                                self.arena.copy_keys(text, p.add(K), string_count);
                            }
                            *self.slot_part.get_unchecked_mut(slot) = part_of(i, hash);
                            p.add(kw)
                        }
                    };
                    hits += end - i - 1;
                    if COUNT_ONE_STRING {
                        *state += counted(lo + i..lo + end);
                    } else {
                        apply_run(&ops, foff, state, lo + i, end - i);
                    }
                    last = Some((key, state));
                    i = end;
                }
            }
            if bypass {
                for row in 0..passed {
                    // SAFETY: the scratch holds `passed` rows, and their partitions.
                    unsafe {
                        let part = *self.scratch_parts.get_unchecked(row) as usize;
                        self.push(part, scratch.add(row * stride), stride);
                    }
                }
                last = None;
            }
            if states {
                self.metrics.partitioned.add(passed);
            } else if bypass {
                self.bypassed(n, passed);
            } else {
                self.metrics.partitioned.add(evicted);
                self.window_rows += n - skipped;
                self.window_hits += hits;
                self.window_looked += looked;
                self.window_found += found_there;
                let window = match &self.own {
                    Some(own) if own.tries => OWN_TRY_ROWS.min(plan.tuning.probe_rows),
                    _ => plan.tuning.probe_rows,
                };
                if self.window_rows >= window {
                    let (seen, hits) = (self.window_rows, self.window_hits);
                    self.judged = Some((seen, hits));
                    // A bypass merges a run of equal keys too, so only the rows that found
                    // their group by looking it up show what the table adds. A window of
                    // one run looked up nothing, and the table holds its group.
                    if plan.tuning.preagg == Preagg::Auto
                        && self.window_looked > 0
                        && self.window_found * plan.tuning.min_hit_inverse
                            <= self.window_looked
                    {
                        self.bypass_left = plan.tuning.probe_rows.saturating_mul(BYPASS);
                    }
                    self.window_rows = 0;
                    self.window_hits = 0;
                    self.window_looked = 0;
                    self.window_found = 0;
                }
            }
            lo += n;
        }
        if used_table && !plan.extrema.is_empty() {
            self.flush();
            self.reset();
        }
        if self.arena.bytes > self.arena_reserved {
            self.reserve_arena();
        }
        Ok(())
    }

    /// Reserves the blocks the arena took since the last time. Its strings stay until the
    /// run ends, as the rows that point to them may, and so does the reservation, which is
    /// therefore not of memory that spills.
    #[cold]
    fn reserve_arena(&mut self) {
        let bytes = self.arena.bytes - self.arena_reserved;
        if self.over || self.fallback || self.spilling {
            self.shared.strings.grow(bytes);
        } else if self.shared.strings.try_grow(bytes).is_err() {
            self.shared.strings.grow(bytes);
            self.over = true;
        }
        self.arena_reserved = self.arena.bytes;
    }

    /// Makes the hashes for the exchange of the rows of a batch, of its key columns.
    fn hash(&mut self, groups: &[ArrayRef]) -> Result<()> {
        self.exchange_hashes.clear();
        self.exchange_hashes.resize(groups[0].len(), 0);
        create_hashes(
            self.plan.hash_cols.iter().map(|col| &groups[*col]),
            REPARTITION_RANDOM_STATE.random_state(),
            &mut self.exchange_hashes,
        )?;
        Ok(())
    }

    /// Accounts for a chunk sent straight to its partitions. Skips and runs of
    /// equal keys can make the number of rows written smaller than the input.
    fn bypassed(&mut self, n: usize, passed: usize) {
        self.metrics.partitioned.add(passed);
        self.metrics.passed.add(passed);
        self.bypass_left = self.bypass_left.saturating_sub(n);
        if self.bypass_left == 0 {
            self.window_rows = 0;
            self.window_hits = 0;
            self.window_looked = 0;
            self.window_found = 0;
        }
    }

    /// Empties the table, whose groups are flushed.
    fn reset(&mut self) {
        self.data.fill(0);
        self.has_zero = false;
    }

    /// Sends the rows of a batch straight to their partitions, as raw rows; `SKIPS` is
    /// whether `skip` is some.
    #[inline(never)]
    fn batch_raw<const SKIPS: bool>(
        &mut self,
        raw: &RawPlan,
        inputs: &[KeyInput<'_>],
        args: &[Option<ArrayRef>],
        skip: Option<Skip>,
        fuse: bool,
    ) {
        let rows = inputs[0].data.len();
        let plan = Arc::clone(&self.plan);
        let words = raw.words;
        let outputs = plan.outputs as u64;
        let outputs_mask = outputs.is_power_of_two().then(|| outputs - 1);
        let (subs, sub_shift) = (plan.subs() as u32, 64 - plan.sub_bits);
        // The arguments: their values and which of them are null.
        let arg_data = raw
            .args
            .iter()
            .zip(args)
            .filter_map(|(arg, array)| {
                let (arg, array) = (arg.as_ref()?, array.as_ref()?);
                let nulls = array.logical_nulls().filter(|nulls| nulls.null_count() > 0);
                Some((arg, array.to_data(), nulls))
            })
            .collect::<Vec<_>>();
        // Start each argument row with the validity bits of non-null columns.
        let mut empty = vec![0u64; words];
        for (arg, _, nulls) in &arg_data {
            if nulls.is_none() {
                empty[arg.valid_word] |= 1 << arg.valid_shift;
            }
        }
        let mut lo = 0;
        while lo < rows {
            let n = CHUNK.min(rows - lo);
            let hashes = if fuse {
                &mut self.exchange_hashes[..n]
            } else {
                &mut self.exchange_hashes[lo..lo + n]
            };
            self.keys.resize(n, [0; K]);
            pack_keys(&mut self.keys, inputs, lo, fuse.then_some(&mut *hashes));
            let scratch = &mut self.raw_scratch[..n * words];
            if words == 1 {
                scratch.fill(empty[0]);
            } else {
                for row in scratch.chunks_exact_mut(words) {
                    // SAFETY: both slices contain exactly `words` words.
                    unsafe { copy_row(empty.as_ptr(), row.as_mut_ptr(), words) };
                }
            }
            for (arg, data, nulls) in &arg_data {
                if arg.width > 0 {
                    let offset = data.offset() + lo;
                    let buffer = &data.buffers()[0];
                    macro_rules! go {
                        ($t:ty) => {{
                            let values = &buffer.typed_data::<$t>()[offset..offset + n];
                            if words == 1 {
                                for (row, value) in scratch.iter_mut().zip(values) {
                                    *row |= (*value as u64) << arg.shift;
                                }
                            } else {
                                for (row, value) in
                                    scratch.chunks_exact_mut(words).zip(values)
                                {
                                    row[arg.word] |= (*value as u64) << arg.shift;
                                }
                            }
                        }};
                    }
                    match arg.width {
                        1 => go!(u8),
                        2 => go!(u16),
                        4 => go!(u32),
                        _ => go!(u64),
                    }
                }
                if let Some(nulls) = nulls {
                    for (i, row) in scratch.chunks_exact_mut(words).enumerate() {
                        row[arg.valid_word] |=
                            (nulls.is_valid(lo + i) as u64) << arg.valid_shift;
                    }
                }
            }
            for (i, (key, &exchange)) in self.keys.iter().zip(hashes.iter()).enumerate() {
                let sub = if subs == 1 {
                    0
                } else {
                    (hash_key(key) >> sub_shift) as u32
                };
                let output = match outputs_mask {
                    Some(mask) => exchange & mask,
                    None => exchange % outputs,
                };
                self.scratch_parts[i] = output as u32 * subs + sub;
            }
            let scratch = self.raw_scratch.as_ptr();
            let mut skipped = 0;
            for i in 0..n {
                if SKIPS
                    && let Some(skip) = &skip
                    && skip.skips(lo + i)
                {
                    skipped += 1;
                    continue;
                }
                // SAFETY: the chunk holds `n` keys, argument rows of `words` words, and partitions.
                unsafe {
                    let part = *self.scratch_parts.get_unchecked(i) as usize;
                    self.push_raw(part, self.keys[i], scratch.add(i * words), words);
                }
            }
            self.bypassed(n, n - skipped);
            lo += n;
        }
    }

    /// Moves the groups of the table to their partitions.
    fn flush(&mut self) {
        let stride = self.plan.stride();
        let base = self.data.as_mut_ptr();
        let mut flushed = 0;
        for slot in 0..=self.cap + WINDOW {
            // SAFETY: the slot is within the table.
            unsafe {
                let p = base.add(slot * stride);
                let occupied = if slot == self.cap + WINDOW {
                    self.has_zero
                } else {
                    (0..K).any(|word| *p.add(word) != 0)
                };
                if occupied {
                    self.push(self.slot_part[slot] as usize, p, stride);
                    flushed += 1;
                }
            }
        }
        self.metrics.partitioned.add(flushed);
    }

    /// Aggregates rows that have a null key column, one group at a time.
    fn side_rows(
        &mut self,
        groups: &[ArrayRef],
        args: &[Option<ArrayRef>],
        hashes: &[u64],
    ) {
        let plan = Arc::clone(&self.plan);
        let rows = hashes.len();
        let mut keys = vec![([0u64; 3], Vec::<u8>::new()); rows];
        // With a string, the words of the fixed-width columns come after the hash.
        let first = (plan.string_count != 0) as usize;
        for (i, (col, array)) in plan.keys.iter().zip(groups).enumerate() {
            let nulls = array.logical_nulls();
            if col.string {
                let strings = Strings::new(array);
                for (row, (words, bytes)) in keys.iter_mut().enumerate() {
                    if nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
                        words[0] |= 1 << i;
                        continue;
                    }
                    let (len, address) = strings.get(row);
                    if len > 0 {
                        // SAFETY: the string of a row of the array is readable.
                        bytes.extend_from_slice(unsafe {
                            std::slice::from_raw_parts(address as *const u8, len)
                        });
                    }
                }
                continue;
            }
            let data = array.to_data();
            let offset = data.offset();
            let buffer = &data.buffers()[0];
            for (row, (key, _)) in keys.iter_mut().enumerate() {
                if nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
                    key[0] |= 1 << i;
                    continue;
                }
                let value = match col.width {
                    1 => buffer.typed_data::<u8>()[offset + row] as u64,
                    2 => buffer.typed_data::<u16>()[offset + row] as u64,
                    4 => buffer.typed_data::<u32>()[offset + row] as u64,
                    _ => buffer.typed_data::<u64>()[offset + row],
                };
                key[1 + col.word - first] |= value << col.shift;
            }
        }
        let mut added = 0;
        let states = keys
            .into_iter()
            .zip(hashes)
            .map(|(key, hash)| {
                let state = self.side.entry(key).or_insert_with_key(|key| {
                    // The key, the state and about what the map keeps beside them.
                    added += size_of::<SideKey>() + key.1.len() + (1 + plan.w) * 8 + 32;
                    let mut state = vec![0u64; 1 + plan.w].into_boxed_slice();
                    state[0] = *hash;
                    state
                });
                // SAFETY: the box holds 1 + w words, and does not move while the map grows.
                unsafe { state.as_mut_ptr().add(1) as usize }
            })
            .collect::<Vec<_>>();
        for (agg, array) in plan.aggs.iter().zip(args) {
            // SAFETY: each state is that of a boxed slice of the map, of `plan.w` words.
            unsafe { update(agg, plan.flags_off, array.as_ref(), &states, 0) };
        }
        if added > 0 {
            if self.over || self.fallback {
                self.shared.reservation.grow(added);
            } else if self.shared.reservation.try_grow(added).is_err() {
                self.shared.reservation.grow(added);
                self.over = true;
            }
            self.side_bytes += added;
        }
    }

    /// The groups with null keys as batches of states, per output partition. It frees them.
    fn drain_side(&mut self, batch_size: usize) -> Result<Vec<Vec<RecordBatch>>> {
        let groups = std::mem::take(&mut self.side);
        let mut outputs = vec![];
        for output in 0..self.plan.outputs {
            let mut batches = vec![];
            if !groups.is_empty() {
                side_groups(&groups, &self.plan, output, batch_size, true, &mut batches)?;
            }
            for batch in &batches {
                // The reader gives it back.
                self.shared.reservation.grow(batch.get_array_memory_size());
            }
            outputs.push(batches);
        }
        self.shared.reservation.shrink(self.side_bytes);
        self.side_bytes = 0;
        Ok(outputs)
    }

    /// Whether, after a batch, the task is to send its rows on. It is from when the memory
    /// pool refuses it or another task, whenever it holds enough of them.
    fn sends(&mut self) -> bool {
        // A reducing prefix can be followed by mostly unique keys.
        // Once at least a sample's worth of rows have bypassed the
        // table and make up most of the input, streaming would build
        // new tables on little evidence that the groups fit. Evictions
        // alone don't tell us this: hot keys may still be combining.
        if let Some(rows) = self.recheck_after {
            let passed = self.metrics.passed.value();
            if passed >= rows && passed > self.seen / OWN_HIT_INVERSE {
                self.recheck_after = None;
                if let Some(spill) = &self.shared.spill {
                    spill.invalidate_partial();
                }
            }
        }
        if let Some(nulls) = &mut self.nulls {
            nulls.turn();
        }
        let was_spilling = self.spilling;
        self.turn();
        let mut held = self.held + self.side_bytes + self.arena_reserved;
        if let Some(nulls) = &mut self.nulls {
            if self.fallback || self.spilling {
                // Whichever of the two was refused, both send their rows on.
                nulls.turn();
            }
            held += nulls.held();
        }
        (self.spilling && !was_spilling)
            || ((self.fallback || self.spilling) && held >= self.shared.fallback_bytes)
    }

    /// Sees, after a batch, whether the memory pool refused this task or another, and from
    /// then on has its rows sent on.
    fn turn(&mut self) {
        let was = self.fallback;
        let forced = !was && self.seen >= self.plan.tuning.fallback_after_rows;
        if forced || (self.over && self.shared.is_short()) {
            self.shared.free_memory();
        }
        self.spilling |= self.shared.spilling.load(Ordering::Acquire);
        self.fallback = was || self.shared.fallback.load(Ordering::Acquire);
        self.over = false;
        if self.fallback && !was {
            // The final aggregations take the rows held as they are, when they ask for
            // them, and the groups of the table with them. What comes after goes by
            // output partition alone.
            self.flush();
            self.reset();
            self.hand_over();
            self.subs = 1;
        }
    }

    /// The rows of the partitions of output partition `output` as batches of states. It
    /// frees the rows.
    fn drain(&mut self, output: usize, batch_size: usize) -> Result<Vec<RecordBatch>> {
        let mut batches = self.drain_own(output, batch_size)?;
        if let Some(nulls) = &mut self.nulls {
            batches.append(&mut nulls.drain(output, batch_size)?);
        }
        Ok(batches)
    }

    fn drain_own(
        &mut self,
        output: usize,
        batch_size: usize,
    ) -> Result<Vec<RecordBatch>> {
        let plan = Arc::clone(&self.plan);
        let (subs, stride) = (self.subs, plan.stride());
        let parts = output * subs..(output + 1) * subs;
        let mut addresses = vec![];
        for part in parts.clone() {
            self.sync(part, false);
            self.sync(part, true);
            let buf = &self.bufs[part];
            for block in buf.full.iter().chain(std::iter::once(&buf.cur)) {
                addresses
                    .extend(block.chunks_exact(stride).map(|row| row.as_ptr() as usize));
            }
        }
        let mut states = vec![];
        let raws = self.raw_bufs[parts.clone()].iter().collect::<Vec<_>>();
        raw_states(&plan, &raws, &mut states);
        addresses.extend(states.chunks_exact(stride).map(|row| row.as_ptr() as usize));
        let mut batches = vec![];
        for chunk in addresses.chunks(batch_size) {
            // SAFETY: the addresses are those of rows of the blocks, which are freed below.
            let batch = unsafe { build(&plan, chunk, None, Form::States, &[])? };
            // The reader gives it back.
            self.shared.reservation.grow(batch.get_array_memory_size());
            batches.push(batch);
        }
        let mut freed = 0;
        for part in parts {
            freed += std::mem::take(&mut self.bufs[part]).bytes;
            freed += std::mem::take(&mut self.raw_bufs[part]).bytes;
            self.cursors[part] = [0, 0];
            self.raw_cursors[part] = [0, 0];
        }
        self.shared.reservation.shrink(freed);
        self.held -= freed;
        Ok(batches)
    }

    /// Whether, after a batch, the task is to leave its rows to the partitions for a round of
    /// compaction.
    fn joins_round(&self) -> bool {
        !self.spilling
            && !self.fallback
            && self
                .shared
                .compaction
                .as_ref()
                .is_some_and(|compaction| compaction.rounds() > self.rounds)
    }

    /// Whether, after a batch, the task is to aggregate partitions of a round of compaction.
    fn compacts(&self) -> bool {
        let shared = &self.shared;
        !self.spilling
            && !self.fallback
            && shared.compaction.as_ref().is_some_and(|compaction| {
                let reading = shared.reading.load(Ordering::Acquire);
                compaction.has_work(reading, shared.reservation.size())
            })
    }

    /// Leaves the rows of the partitions to phase 2, or after the fallback to the final
    /// aggregations.
    fn hand_over(&mut self) {
        let shared = Arc::clone(&self.shared);
        if let Some(compaction) = &shared.compaction {
            self.rounds = compaction.rounds();
        }
        let stride = self.plan.stride();
        let width = self.plan.k + self.plan.raw.as_ref().map_or(0, |raw| raw.words);
        let first = self.plan.first_partition();
        let strings = self.hand_over_strings();
        let mut unused = std::mem::take(&mut self.block_credit.unused);
        for part in 0..self.bufs.len() {
            self.sync(part, false);
            self.sync(part, true);
            unused += self.raw_bufs[part].trim() + self.bufs[part].trim();
            debug_assert!(
                [&self.raw_bufs[part], &self.bufs[part]]
                    .iter()
                    .all(|buf| buf.bytes
                        == 8 * buf
                            .full
                            .iter()
                            .chain([&buf.cur])
                            .map(Vec::len)
                            .sum::<usize>()),
                "the rows of a partition are held at their size"
            );
            let mut buf = std::mem::take(&mut self.raw_bufs[part]);
            buf.rows = (buf.full.iter().map(Vec::len).sum::<usize>() + buf.cur.len())
                .checked_div(width)
                .unwrap_or(0);
            buf.strings.clone_from(&strings);
            if buf.rows > 0 {
                shared.raw_parts[first + part].lock().push(buf);
            } else {
                unused += buf.bytes;
            }
            let mut buf = std::mem::take(&mut self.bufs[part]);
            buf.rows =
                (buf.full.iter().map(Vec::len).sum::<usize>() + buf.cur.len()) / stride;
            buf.strings.clone_from(&strings);
            if buf.rows > 0 {
                shared.parts[first + part].lock().push(buf);
            } else {
                unused += buf.bytes;
            }
            self.cursors[part] = [0, 0];
            self.raw_cursors[part] = [0, 0];
        }
        shared.reservation.shrink(unused);
        self.held = 0;
        shared.handed.fetch_add(1, Ordering::AcqRel);
    }

    /// The arena, with its reservation, for the rows the task leaves, which point to it; none
    /// if it holds no string.
    fn hand_over_strings(&mut self) -> Option<Arc<HandedStrings>> {
        if self.arena.bytes == 0 {
            return None;
        }
        if self.arena.bytes > self.arena_reserved {
            self.shared
                .strings
                .grow(self.arena.bytes - self.arena_reserved);
        }
        // The partitions pin a finished task's arena until phase 2. Count
        // it before splitting it out of the shared reservation. A concurrent
        // estimate may briefly include it in both counts.
        if !self.spilling
            && !self.fallback
            && let Some(spill) = &self.shared.spill
        {
            spill.hand_over_strings(self.arena.bytes);
        }
        let reservation = self.shared.strings.split(self.arena.bytes);
        self.arena_reserved = 0;
        Some(Arc::new(HandedStrings {
            buffers: {
                let arena = std::mem::take(&mut self.arena);
                arena
                    .full
                    .into_iter()
                    .chain([arena.cur])
                    .filter(|block| !block.is_empty())
                    .map(Buffer::from_vec)
                    .collect()
            },
            _reservation: reservation,
        }))
    }

    /// After the fallback, once the task sent its rows on, as batches that hold copies of
    /// their strings, and holds no group in its table: frees the strings of its arena.
    fn sent(&mut self) {
        debug_assert!(
            self.bufs
                .iter()
                .chain(&self.raw_bufs)
                .all(|buf| buf.bytes == 0)
        );
        self.arena.clear();
        let kept = self.arena.bytes;
        let reserved = std::mem::replace(&mut self.arena_reserved, kept);
        if reserved > kept {
            self.shared.strings.shrink(reserved - kept);
        } else {
            self.shared.strings.grow(kept - reserved);
        }
        if let Some(nulls) = &mut self.nulls {
            nulls.sent();
        }
    }

    /// Moves the groups of its table and of that of the rows with a null key column to
    /// their partitions, and empties the tables.
    fn flush_all(&mut self) {
        self.flush();
        self.reset();
        if let Some(nulls) = &mut self.nulls {
            nulls.flush();
            nulls.reset();
        }
    }

    fn finish(mut self, shared: &Shared) -> bool {
        if let Some(nulls) = self.nulls.take() {
            self.over |= nulls.finish(shared);
        }
        self.hand_over();
        shared.reservation.shrink(self.table_bytes);
        if !self.side.is_empty() {
            let plan = &self.plan;
            let mut all = shared.side.lock();
            for (key, mut state) in self.side {
                match all.get_mut(&key) {
                    None => {
                        all.insert(key, state);
                    }
                    Some(held) => {
                        // SAFETY: both hold 1 + w words.
                        unsafe {
                            combine(
                                plan,
                                &[held.as_mut_ptr().add(1) as usize],
                                &[state.as_mut_ptr().add(1) as usize],
                            )
                        };
                    }
                }
            }
        }
        self.over
    }
}

/// The rows of a batch that one of the two phases 1 of a task leaves to the other: those
/// with a null key column, or those without.
#[derive(Clone, Copy)]
struct Skip<'a> {
    /// Whether no key column of each row is null.
    valid: &'a NullBuffer,
    /// Which of the two kinds of rows to skip.
    skips: bool,
}

impl Skip<'_> {
    #[inline(always)]
    fn skips(&self, row: usize) -> bool {
        self.valid.is_valid(row) == self.skips
    }
}

/// Phase 1 of the rows of a task that have a null key column, whatever the words of
/// their keys: what the phase of the other rows asks of it.
trait NullRows: Send {
    /// Aggregates or partitions rows, but those to `skip`: their key columns and the
    /// arguments of the aggregates, as raw rows keep them with `raw`.
    fn null_rows(
        &mut self,
        groups: &[ArrayRef],
        args: &mut [Option<ArrayRef>],
        raw: bool,
        schema: &Schema,
        skip: Option<Skip>,
        states: bool,
    ) -> Result<()>;
    fn turn(&mut self);
    /// The bytes of the rows it holds.
    fn held(&self) -> usize;
    fn flush(&mut self);
    fn reset(&mut self);
    fn drain(&mut self, output: usize, batch_size: usize) -> Result<Vec<RecordBatch>>;
    fn sent(&mut self);
    fn hand_over(&mut self);
    fn finish(self: Box<Self>, shared: &Shared) -> bool;
}

impl<const K: usize> NullRows for Phase1<K> {
    fn null_rows(
        &mut self,
        groups: &[ArrayRef],
        args: &mut [Option<ArrayRef>],
        raw: bool,
        schema: &Schema,
        skip: Option<Skip>,
        states: bool,
    ) -> Result<()> {
        let plan = Arc::clone(&self.plan);
        let rows = groups[0].len();
        if states {
            return self.rows(groups, args, None, skip, true);
        }
        self.seen += rows;
        // The arguments are as the phase of the other rows wants them. This one makes raw
        // rows of them if they are as raw rows keep them and it would send them straight
        // to their partitions.
        let kept = plan.raw.as_ref().filter(|_| raw);
        let raw = kept.filter(|_| !self.fallback && self.bypass_left >= rows);
        if let (Some(kept), None) = (kept, raw) {
            aggregate_args(&plan, kept, args, schema)?;
        }
        self.rows(groups, args, raw, skip, false)
    }

    fn turn(&mut self) {
        Phase1::turn(self)
    }

    fn held(&self) -> usize {
        self.held + self.arena_reserved
    }

    fn flush(&mut self) {
        Phase1::flush(self)
    }

    fn reset(&mut self) {
        Phase1::reset(self)
    }

    fn drain(&mut self, output: usize, batch_size: usize) -> Result<Vec<RecordBatch>> {
        self.drain_own(output, batch_size)
    }

    fn sent(&mut self) {
        Phase1::sent(self)
    }

    fn hand_over(&mut self) {
        Phase1::hand_over(self)
    }

    fn finish(self: Box<Self>, shared: &Shared) -> bool {
        Phase1::finish(*self, shared)
    }
}

/// Phase 1 of the rows with a null key column, for one task.
fn null_rows(
    plan: Arc<FusedPlan>,
    shared: Arc<Shared>,
    metrics: Phase1Metrics,
) -> Box<dyn NullRows> {
    match plan.k {
        1 => Box::new(Phase1::<1>::new(plan, shared, metrics)),
        2 => Box::new(Phase1::<2>::new(plan, shared, metrics)),
        3 => Box::new(Phase1::<3>::new(plan, shared, metrics)),
        _ => Box::new(Phase1::<4>::new(plan, shared, metrics)),
    }
}

/// Makes of `args`, the arguments as the raw rows of `raw` keep them, the arguments as the
/// aggregates take them.
fn aggregate_args(
    plan: &FusedPlan,
    raw: &RawPlan,
    args: &mut [Option<ArrayRef>],
    schema: &Schema,
) -> Result<()> {
    for ((agg, arg), array) in plan.aggs.iter().zip(&raw.args).zip(args) {
        let (Some(arg), Some(array)) = (arg, array) else {
            continue;
        };
        let taken = match &agg.expr {
            Some(expr) if !Arc::ptr_eq(expr, &arg.expr) => Some(expr.data_type(schema)?),
            _ => agg.cast_to.clone().filter(|_| arg.cast_to.is_none()),
        };
        if let Some(taken) = taken {
            *array = cast(array, &taken)?;
        }
    }
    Ok(())
}

async fn phase1<const K: usize>(
    plan: Arc<FusedPlan>,
    TaskInput { first, mut input }: TaskInput,
    own: Option<Own>,
    shared: Arc<Shared>,
    senders: &[DistributionSender<RecordBatch>],
    batch_size: usize,
    metrics: Phase1Metrics,
) -> Result<()> {
    let time = metrics.time.clone();
    let (read, sent) = (metrics.rows.clone(), metrics.partitioned.clone());
    let mut phase = Phase1::<K>::new(Arc::clone(&plan), Arc::clone(&shared), metrics);
    phase.began_own = own.is_some();
    phase.own = own;
    if let Some((states, reservation)) = first {
        if let Some(states) = states {
            let _timer = time.timer();
            phase.states(&states)?;
        }
        drop(reservation);
    }
    while let Some(batch) = input.next().await.transpose()? {
        let sends = {
            let _timer = time.timer();
            phase.batch(&batch)?;
            phase.sends()
        };
        drop(batch);
        if sends && phase.spilling {
            let timer = time.timer();
            phase.leave_own()?;
            phase.flush_all();
            phase.hand_over();
            if let Some(nulls) = &mut phase.nulls {
                nulls.hand_over();
            }
            timer.done();
            spill::drain(&shared, &plan).await?;
        } else if sends {
            send_states(&mut phase, senders, batch_size, &time).await?;
        } else {
            if phase.joins_round() {
                // The groups of its table stay: they are few, and recur.
                phase.hand_over();
                if let Some(nulls) = &mut phase.nulls {
                    nulls.hand_over();
                }
                if let Some(compaction) = &shared.compaction {
                    compaction.handed_over();
                }
            }
            if phase.compacts() {
                compact::compact(&shared, &plan, &time).await?;
            }
        }
    }
    shared.reading.fetch_sub(1, Ordering::AcqRel);
    let sends = {
        let _timer = time.timer();
        phase.end()?;
        if shared.spill.is_none() {
            phase.sends();
        }
        phase.flush_all();
        shared.sent_all(plan.tasks(), read.value(), sent.value());
        phase.fallback
    };
    if sends {
        send_states(&mut phase, senders, batch_size, &time).await?;
    }
    let refused_during_flush = phase.finish(&shared);
    if refused_during_flush
        && shared.spill.is_some()
        && shared.reservation.try_grow_optional(0).is_err()
    {
        shared.request_spill();
    }
    if shared.spilling.load(Ordering::Acquire) {
        spill::drain(&shared, &plan).await?;
    }
    Ok::<(), DataFusionError>(())
}

/// Sends the rows a task of phase 1 holds to the final aggregations, as states.
async fn send_states<const K: usize>(
    phase: &mut Phase1<K>,
    senders: &[DistributionSender<RecordBatch>],
    batch_size: usize,
    time: &Time,
) -> Result<()> {
    let mut side = {
        let _timer = time.timer();
        // The groups of the tables go too, so that no row points to the strings of the
        // arenas once the rows are sent.
        phase.flush_all();
        phase.drain_side(batch_size)?
    };
    for (output, sender) in senders.iter().enumerate() {
        let mut batches = {
            let _timer = time.timer();
            phase.drain(output, batch_size)?
        };
        batches.append(&mut side[output]);
        for batch in batches {
            let bytes = batch.get_array_memory_size();
            if sender.send(batch).await.is_err() {
                // No one reads this partition any more.
                phase.shared.reservation.shrink(bytes);
            }
        }
    }
    phase.sent();
    Ok(())
}

/// The values of one output column.
enum Values {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    Decimal(Vec<i128>),
    Strings(usize),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    F64(Vec<f64>),
}

/// What `build` reads and what it makes of it.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// Rows `[key][state]`, to results.
    Results,
    /// Rows `[key][state]`, to the states of a partial aggregation.
    States,
    /// Raw rows, each a group of its own, to results.
    Raw,
}

/// The rows `build` takes the columns of at a time, so that it reads them from the cache.
const BUILD_ROWS: usize = 256;

/// The bytes of the strings of more than `inline` bytes of `rows`, whose string words are
/// words `k - 1` and `k`.
fn string_bytes_of(rows: &[usize], k: usize, inline: usize) -> usize {
    rows.iter()
        .map(|row| {
            // SAFETY: the rows are of `k + 1` readable words, by the contract of `build`.
            let len = string_len(unsafe { *(*row as *const u64).add(k - 1) });
            if len > inline { len } else { 0 }
        })
        .sum()
}

unsafe fn build_strings(
    data_type: &DataType,
    rows: &[usize],
    offset: usize,
    nulls: Option<NullBuffer>,
    buffers: &[Buffer],
) -> Result<ArrayRef> {
    let second = offset + 1;
    if *data_type != DataType::Utf8View {
        let total = string_bytes_of(rows, second, 0);
        if *data_type == DataType::Utf8 && total > i32::MAX as usize {
            return exec_err!(
                "Fused aggregation string output exceeds Utf8 offset range"
            );
        }
        let mut bytes = Vec::with_capacity(total);
        let lengths = rows.iter().map(|row| {
            let text = unsafe { string_bytes(*row as *const u64, second) };
            bytes.extend_from_slice(text);
            text.len()
        });
        if *data_type == DataType::LargeUtf8 {
            let offsets = OffsetBuffer::<i64>::from_lengths(lengths);
            return Ok(Arc::new(unsafe {
                arrow::array::LargeStringArray::new_unchecked(
                    offsets,
                    bytes.into(),
                    nulls,
                )
            }));
        }
        let offsets = OffsetBuffer::<i32>::from_lengths(lengths);
        return Ok(Arc::new(unsafe {
            arrow::array::StringArray::new_unchecked(offsets, bytes.into(), nulls)
        }));
    }
    let long = string_bytes_of(rows, second, INLINE_BYTES);
    let share = long != 0
        && !buffers.is_empty()
        && buffers.len() <= MAX_VIEW_BUFFERS
        && buffers.iter().map(Buffer::capacity).sum::<usize>() <= long.saturating_mul(4);
    let mut views = Vec::with_capacity(rows.len());
    let mut output = if share { buffers.to_vec() } else { vec![] };
    let mut compact = Vec::with_capacity(if share {
        0
    } else {
        long.min(u32::MAX as usize)
    });
    for row in rows {
        let pair = unsafe { (*row as *const u64).add(offset).cast::<[u64; 2]>().read() };
        let [first, tail] = pair;
        let len = string_len(first);
        if len <= INLINE_BYTES {
            views.push(u128::from(first) | (u128::from(tail) << 64));
            continue;
        }
        let (index, position) = if share {
            let index = buffers
                .partition_point(|buffer| buffer.as_ptr() as usize <= tail as usize)
                .checked_sub(1)
                .ok_or_else(|| exec_datafusion_err!("Missing fused string buffer"))?;
            let position = tail as usize - buffers[index].as_ptr() as usize;
            if position > u32::MAX as usize || position + len > buffers[index].len() {
                return exec_err!("Invalid fused string buffer offset");
            }
            (index, position)
        } else {
            if compact.len() + len > u32::MAX as usize {
                output.push(Buffer::from_vec(std::mem::take(&mut compact)));
            }
            let position = compact.len();
            compact.extend_from_slice(unsafe { string_bytes(pair.as_ptr(), 1) });
            (output.len(), position)
        };
        views.push(
            u128::from(first) | ((index as u128) << 64) | ((position as u128) << 96),
        );
    }
    if !compact.is_empty() {
        output.push(Buffer::from_vec(compact));
    }
    Ok(Arc::new(unsafe {
        arrow::array::StringViewArray::new_unchecked(views.into(), output.into(), nulls)
    }))
}

/// `n` empty strings, for a key of which only the nulls are read.
fn empty_strings(data_type: &DataType, n: usize, nulls: Option<NullBuffer>) -> ArrayRef {
    match data_type {
        DataType::Utf8 => Arc::new(arrow::array::StringArray::new(
            OffsetBuffer::new_zeroed(n),
            Buffer::default(),
            nulls,
        )),
        DataType::LargeUtf8 => Arc::new(arrow::array::LargeStringArray::new(
            OffsetBuffer::new_zeroed(n),
            Buffer::default(),
            nulls,
        )),
        _ => Arc::new(arrow::array::StringViewArray::new(
            vec![0u128; n].into(),
            Vec::<Buffer>::new(),
            nulls,
        )),
    }
}

/// A batch of the groups whose rows `[key][state]` are at the addresses `rows`; `masks` says
/// which key columns of each are null.
///
/// # Safety
/// Each address is that of `plan.stride()` readable words.
unsafe fn build(
    plan: &FusedPlan,
    rows: &[usize],
    masks: Option<&[u32]>,
    form: Form,
    buffers: &[Buffer],
) -> Result<RecordBatch> {
    let state = form == Form::States;
    let n = rows.len();
    let k = plan.k;
    let kw = plan.kw();
    let foff = kw + plan.flags_off.unwrap_or(0);
    let mut key_values = plan
        .keys
        .iter()
        .map(|col| match &col.natural {
            _ if col.string => Values::Strings(col.word),
            DataType::Int8 => Values::I8(Vec::with_capacity(n)),
            DataType::Int16 => Values::I16(Vec::with_capacity(n)),
            DataType::Int32 => Values::I32(Vec::with_capacity(n)),
            DataType::Int64 => Values::I64(Vec::with_capacity(n)),
            DataType::UInt8 => Values::U8(Vec::with_capacity(n)),
            DataType::UInt16 => Values::U16(Vec::with_capacity(n)),
            DataType::UInt32 => Values::U32(Vec::with_capacity(n)),
            _ => Values::U64(Vec::with_capacity(n)),
        })
        .collect::<Vec<_>>();
    let mut agg_values = plan
        .aggs
        .iter()
        .map(|agg| match agg.kind {
            Kind::CountStar
            | Kind::Count
            | Kind::SumI64
            | Kind::MinI64
            | Kind::MaxI64 => Values::I64(Vec::with_capacity(n)),
            Kind::SumU64 | Kind::MinU64 | Kind::MaxU64 => {
                Values::U64(Vec::with_capacity(n))
            }
            Kind::SumDecimal | Kind::AvgDecimal => Values::Decimal(Vec::with_capacity(n)),
            Kind::SumF64 | Kind::Avg => Values::F64(Vec::with_capacity(n)),
            Kind::MinStr | Kind::MaxStr => Values::Strings(kw + agg.off),
        })
        .collect::<Vec<_>>();
    // Whether each group has a value, for the aggregates that may have none.
    let mut agg_valid = plan
        .aggs
        .iter()
        .map(|agg| {
            (agg.flag != 0 || agg.kind.is_avg()).then(|| Vec::<bool>::with_capacity(n))
        })
        .collect::<Vec<_>>();
    // The counts of the averages, which with their sums are their states.
    let mut avg_counts = plan
        .aggs
        .iter()
        .map(|agg| {
            (agg.kind == Kind::AvgDecimal || state && agg.kind == Kind::Avg)
                .then(|| Vec::<u64>::with_capacity(n))
        })
        .collect::<Vec<_>>();
    for block in rows.chunks(BUILD_ROWS) {
        // SAFETY: by the contract of this function, for each read below.
        let word = |row: &usize, i: usize| unsafe { *(*row as *const u64).add(i) };
        for (col, values) in plan.keys.iter().zip(&mut key_values) {
            macro_rules! column {
                ($values:ident, $t:ty, $u:ty) => {
                    $values.extend(
                        block
                            .iter()
                            .map(|row| ((word(row, col.word) >> col.shift) as $u) as $t),
                    )
                };
            }
            match values {
                Values::I8(values) => column!(values, i8, u8),
                Values::I16(values) => column!(values, i16, u16),
                Values::I32(values) => column!(values, i32, u32),
                Values::I64(values) => column!(values, i64, u64),
                Values::U8(values) => column!(values, u8, u8),
                Values::U16(values) => column!(values, u16, u16),
                Values::U32(values) => column!(values, u32, u32),
                Values::U64(values) => column!(values, u64, u64),
                Values::Strings(_) => {}
                Values::F64(_) | Values::Decimal(_) => unreachable!("unsupported key"),
            }
        }
        for (i, (((agg, values), valid), counts)) in plan
            .aggs
            .iter()
            .zip(&mut agg_values)
            .zip(&mut agg_valid)
            .zip(&mut avg_counts)
            .enumerate()
        {
            if form == Form::Raw {
                // A group of one row: its aggregates are of that row's arguments.
                let arg = plan.raw.as_ref().and_then(|raw| raw.args[i].as_ref());
                let words = |row: &usize| (*row as *const u64).wrapping_add(k);
                // SAFETY: by the contract of this function, the rows are raw rows.
                let has = |row: &usize| match arg {
                    None => true,
                    Some(arg) => unsafe {
                        (*words(row).add(arg.valid_word) >> arg.valid_shift) & 1 != 0
                    },
                };
                // SAFETY: the same.
                let value = |row: &usize| match arg {
                    None => 0,
                    Some(arg) => unsafe { arg.value(words(row)) },
                };
                match values {
                    Values::I64(values) => match agg.kind {
                        Kind::CountStar => values.extend(block.iter().map(|_| 1i64)),
                        Kind::Count => {
                            values.extend(block.iter().map(|row| has(row) as i64))
                        }
                        _ => values.extend(block.iter().map(|row| value(row) as i64)),
                    },
                    Values::U64(values) => values.extend(block.iter().map(value)),
                    Values::F64(values) => {
                        values.extend(block.iter().map(|row| f64::from_bits(value(row))))
                    }
                    _ => unreachable!("no aggregate is of a narrow type"),
                }
                if let Some(valid) = valid {
                    valid.extend(block.iter().map(has));
                }
                continue;
            }
            let off = kw + agg.off;
            if let Some(counts) = counts {
                counts.extend(block.iter().map(|row| word(row, off)));
            }
            match values {
                Values::Strings(_) => {}
                Values::Decimal(values) => {
                    let sum = off + usize::from(agg.kind.is_avg());
                    // SAFETY: both sum words belong to this row, with u64 alignment.
                    values.extend(
                        block
                            .iter()
                            .map(|row| unsafe { decimal((*row as *const u64).add(sum)) }),
                    );
                }
                Values::F64(values) if counts.is_some() => {
                    values.extend(
                        block.iter().map(|row| f64::from_bits(word(row, off + 1))),
                    );
                }
                Values::I64(values) => {
                    values.extend(block.iter().map(|row| word(row, off) as i64))
                }
                Values::U64(values) => {
                    values.extend(block.iter().map(|row| word(row, off)))
                }
                Values::F64(values) if agg.kind == Kind::Avg => {
                    values.extend(block.iter().map(|row| {
                        f64::from_bits(word(row, off + 1)) / word(row, off) as f64
                    }))
                }
                Values::F64(values) => {
                    values.extend(block.iter().map(|row| f64::from_bits(word(row, off))))
                }
                _ => unreachable!("no aggregate is of a narrow type"),
            }
            if let Some(valid) = valid {
                if agg.kind.is_avg() {
                    valid.extend(block.iter().map(|row| word(row, off) != 0));
                } else {
                    valid.extend(block.iter().map(|row| word(row, foff) & agg.flag != 0));
                }
            }
        }
    }

    let counted = if state { 0 } else { plan.counted_keys };
    let array = |values: Values,
                 nulls: Option<NullBuffer>,
                 data_type: &DataType|
     -> Result<ArrayRef> {
        let result: ArrayRef = match values {
            Values::I8(values) => Arc::new(Int8Array::new(values.into(), nulls)),
            Values::I16(values) => Arc::new(Int16Array::new(values.into(), nulls)),
            Values::I32(values) => Arc::new(Int32Array::new(values.into(), nulls)),
            Values::I64(values) => Arc::new(Int64Array::new(values.into(), nulls)),
            Values::Decimal(values) => Arc::new(
                Decimal128Array::new(values.into(), nulls)
                    .with_data_type(data_type.clone()),
            ),
            Values::Strings(offset) => {
                return unsafe { build_strings(data_type, rows, offset, nulls, buffers) };
            }
            Values::U8(values) => Arc::new(UInt8Array::new(values.into(), nulls)),
            Values::U16(values) => Arc::new(UInt16Array::new(values.into(), nulls)),
            Values::U32(values) => Arc::new(UInt32Array::new(values.into(), nulls)),
            Values::U64(values) => Arc::new(UInt64Array::new(values.into(), nulls)),
            Values::F64(values) => Arc::new(Float64Array::new(values.into(), nulls)),
        };
        Ok(result)
    };
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(plan.schema.fields().len());
    for (i, (col, values)) in plan.keys.iter().zip(key_values).enumerate() {
        let valid = match (masks, col.null) {
            (Some(masks), _) => {
                Some(masks.iter().map(|mask| (mask >> i) & 1 == 0).collect())
            }
            // SAFETY: by the contract of this function, and a raw row starts with the key.
            (None, Some((word, shift))) => Some(
                rows.iter()
                    .map(|row| unsafe { *(*row as *const u64).add(word) >> shift } & 1 == 0)
                    .collect(),
            ),
            (None, None) => None,
        };
        let nulls = valid
            .filter(|valid: &Vec<bool>| valid.iter().any(|valid| !valid))
            .map(NullBuffer::from);
        let array = if col.string && (counted >> i) & 1 != 0 {
            empty_strings(&col.data_type, n, nulls)
        } else {
            array(values, nulls, &col.data_type)?
        };
        columns.push(if col.natural == col.data_type {
            array
        } else {
            cast(&array, &col.data_type)?
        });
    }
    let mut group_indices = None;
    for (((agg, values), valid), counts) in plan
        .aggs
        .iter()
        .zip(agg_values)
        .zip(agg_valid)
        .zip(avg_counts)
    {
        let nulls = valid
            .filter(|valid| valid.iter().any(|valid| !valid))
            .map(NullBuffer::from);
        if let Some(counts) = counts {
            // As the partial aggregation gives them: both null for a group without a value.
            let counts: ArrayRef =
                Arc::new(UInt64Array::new(counts.into(), nulls.clone()));
            let sum_type = agg
                .decimal_avg
                .as_ref()
                .map_or(&agg.out, |avg| &avg.sum_type);
            let sums = array(values, nulls, sum_type)?;
            if state {
                columns.extend([counts, sums]);
            } else {
                let avg = agg.decimal_avg.as_ref().expect("decimal average");
                let groups =
                    group_indices.get_or_insert_with(|| (0..n).collect::<Vec<_>>());
                columns.push(avg.evaluate(counts, sums, groups)?);
            }
            continue;
        }
        let array = array(values, nulls, &agg.out)?;
        columns.push(if array.data_type() == &agg.out {
            array
        } else {
            cast(&array, &agg.out)?
        });
    }
    let schema = if state {
        &plan.state_schema
    } else {
        &plan.schema
    };
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

/// The batches of the groups in `rows`, `stride` words each.
fn build_rows(
    plan: &FusedPlan,
    rows: &[u64],
    masks: Option<&[u32]>,
    batch_size: usize,
    state: bool,
    batches: &mut Vec<RecordBatch>,
    buffers: &[Buffer],
) -> Result<()> {
    let stride = plan.stride();
    let addresses = rows
        .chunks_exact(stride)
        .map(|row| row.as_ptr() as usize)
        .collect::<Vec<_>>();
    for (i, chunk) in addresses.chunks(batch_size).enumerate() {
        let masks =
            masks.map(|masks| &masks[i * batch_size..i * batch_size + chunk.len()]);
        // SAFETY: each address is that of a row of `rows`.
        let form = if state { Form::States } else { Form::Results };
        batches.push(unsafe { build(plan, chunk, masks, form, buffers)? });
    }
    Ok(())
}

/// The bits of a table slot that hold the address of a row; the rest hold bits of its hash.
const ADDRESS_BITS: u32 = 48;

/// A local bound over completed groups. Lower ranks sort first, so the root is
/// the worst of the best K. Two extra ranks put nulls outside the full u64 range.
/// Keep equal ranks when later sort keys could decide which group wins.
struct TopKBound {
    hint: TopKHint,
    best: BinaryHeap<u128>,
    probe_ties: bool,
    /// The groups rejected, for `pruned` once it is dropped.
    skipped: usize,
    pruned: Count,
    _reservation: MemoryReservation,
}

impl Drop for TopKBound {
    fn drop(&mut self) {
        self.pruned.add(self.skipped);
    }
}

impl TopKBound {
    fn try_new(plan: &FusedPlan, held: &MemoryReservation) -> Option<Self> {
        let (hint, pruned) = plan.topk.as_ref()?;
        let reservation = held.new_empty();
        reservation
            // Twice: `prune_if` keeps a copy.
            .try_grow_optional(2 * hint.fetch * size_of::<u128>())
            .ok()?;
        Some(Self {
            hint: *hint,
            best: BinaryHeap::with_capacity(hint.fetch),
            probe_ties: false,
            skipped: 0,
            pruned: pruned.clone(),
            _reservation: reservation,
        })
    }

    #[inline]
    fn keep(&mut self, rank: u128) -> bool {
        if self.best.len() < self.hint.fetch {
            self.best.push(rank);
            return true;
        }
        let worst = *self.best.peek().unwrap();
        if rank >= worst {
            return self.hint.keep_ties && rank == worst;
        }
        *self.best.peek_mut().unwrap() = rank;
        true
    }

    /// When later sort keys decide ties, reading every score can be pure
    /// overhead, e.g. COUNT(*) over unique keys. If the previous run
    /// rejected nothing, probe this one. If all probes tie, pass the entire run
    /// to the sort. A missed winner still reaches the sort, and the heap
    /// still proves every subsequent rejection with K real groups.
    fn retain(&mut self, heads: &mut Vec<usize>, rank: impl Fn(usize) -> u128) {
        const PROBES: usize = 32;
        if heads.is_empty() {
            return;
        }
        if self.probe_ties && heads.len() >= BUILD_ROWS {
            let cutoff = *self.best.peek().unwrap();
            if heads
                .chunks(heads.len().div_ceil(PROBES))
                .all(|chunk| rank(chunk[0]) == cutoff)
            {
                return;
            }
        }
        let before = heads.len();
        heads.retain(|&head| self.keep(rank(head)));
        let skipped = before - heads.len();
        self.probe_ties =
            skipped == 0 && self.hint.keep_ties && self.best.len() == self.hint.fetch;
        self.skipped += skipped;
    }

    /// Whether a group's score never gets better by leaving out some of its rows: a count
    /// of which the largest are asked for.
    fn grows(&self, plan: &FusedPlan) -> bool {
        self.hint.options.descending
            && matches!(
                plan.aggs[self.hint.index].kind,
                Kind::CountStar | Kind::Count
            )
    }

    /// Runs `prune` of `heads`, and forgets it unless `check` accepts what it left.
    ///
    /// # Safety
    /// That of [`Self::prune`].
    unsafe fn prune_if(
        &mut self,
        plan: &FusedPlan,
        heads: &mut Vec<usize>,
        check: impl FnOnce(&[usize]) -> bool,
    ) -> bool {
        let (best, probe_ties) = (self.best.clone(), self.probe_ties);
        let skipped = self.skipped;
        // SAFETY: by the contract of this function.
        unsafe { self.prune(plan, heads, None) };
        let accepted = check(heads);
        if !accepted {
            (self.best, self.probe_ties, self.skipped) = (best, probe_ties, skipped);
        }
        accepted
    }

    /// # Safety
    /// Each head addresses a live, completed group in the plan's state layout,
    /// or its raw row layout when `raw` is set. No address survives this call
    /// in the heap.
    unsafe fn prune(
        &mut self,
        plan: &FusedPlan,
        heads: &mut Vec<usize>,
        raw: Option<&RawPlan>,
    ) {
        let index = self.hint.index;
        let aggregate = &plan.aggs[index];
        let signed = aggregate.out.is_signed_integer();
        let options = self.hint.options;
        let rank = |value: u64, valid: bool| {
            if valid {
                let bits = if signed { value ^ (1 << 63) } else { value };
                let bits = if options.descending { !bits } else { bits };
                u128::from(bits) + 1
            } else if options.nulls_first {
                0
            } else {
                u128::MAX
            }
        };
        if let Some(raw) = raw {
            if let Some(arg) = &raw.args[index] {
                self.retain(heads, |head| unsafe {
                    let words = (head as *const u64).add(plan.k);
                    let valid = (*words.add(arg.valid_word) >> arg.valid_shift) & 1 != 0;
                    if aggregate.kind == Kind::Count {
                        rank(u64::from(valid), true)
                    } else {
                        rank(arg.value(words), valid)
                    }
                });
            } else {
                self.retain(heads, |_| rank(1, true));
            }
        } else {
            let offset = plan.kw() + aggregate.off;
            let flags = plan.kw() + plan.flags_off.unwrap_or_default();
            self.retain(heads, |head| unsafe {
                let row = head as *const u64;
                let valid = aggregate.flag == 0 || *row.add(flags) & aggregate.flag != 0;
                rank(*row.add(offset), valid)
            });
        }
    }
}

/// Blocks of states and packed arguments that must be reduced together.
struct Partition {
    states: Vec<PartBuf>,
    raws: Vec<PartBuf>,
    /// A sizing hint only for a partition whose split was skipped.
    initial_groups: Option<usize>,
}

impl Partition {
    fn new(states: Vec<PartBuf>, raws: Vec<PartBuf>) -> Self {
        Self {
            states,
            raws,
            initial_groups: None,
        }
    }

    fn bytes(&self) -> usize {
        self.states
            .iter()
            .chain(&self.raws)
            .map(|buf| buf.bytes)
            .sum()
    }
}

/// Observations from completed hash partitions of this output. Rows with
/// null keys have their own reducer. No estimate affects group membership.
#[derive(Default)]
struct Reduction {
    rows: usize,
    groups: usize,
}

impl Reduction {
    /// How many groups to size the table for if we can skip a split.
    fn direct(&self, rows: usize, stride: usize, tuning: &Tuning) -> Option<usize> {
        let target = tuning.split_rows;
        // Cap the work between yields even if the first partition had one key.
        if target == 0 || rows > target.saturating_mul(64) {
            return None;
        }
        // Budget a narrow split (one key, address and about two slots per row).
        let budget = target.saturating_mul(4);
        if self.rows >= target && self.groups <= self.rows / 8 {
            // Allow twice the observed group rate for skew. Wider keys and
            // states fit proportionally fewer groups.
            let groups = rows.checked_mul(self.groups)?.div_ceil(self.rows) * 2;
            if groups * (stride + 1) + slots_for(groups) <= budget {
                return Some(groups);
            }
        }
        // Even without a reduction, the rows can stay where phase 1 wrote
        // them if the probe table fits the budget without growing. Reserve
        // the addresses and any promoted states along with the slots below.
        (slots_for(rows) <= budget.min(tuning.final_slots)).then_some(rows)
    }

    /// Even if every row turns out to be distinct, make room for the slot
    /// table and group addresses. A promoted raw group also needs a packed
    /// state and keeps its old address until emission. The caller resizes
    /// this reservation to the actual buffers immediately after reduction.
    fn reservation(rows: usize, raw: usize, stride: usize) -> usize {
        let promoted = if raw == 0 { 0 } else { (raw / 2 + 1) * stride };
        // Address vectors can grow geometrically. At most one address
        // per input row across both lists, including promoted groups.
        (slots_for(rows) + 2 * rows + promoted) * size_of::<u64>()
    }
}

/// The final table fills to 13/16 and probes up to 1024 rows at a time.
fn slots_for(groups: usize) -> usize {
    (groups * 16 / 13 + 1).next_power_of_two().max(1 << 10)
}

/// Phase 2 of one output partition.
///
/// The rows of a sub-partition stay where phase 1 wrote them. The table holds only the
/// address of the first row of each group, so it fits the cache where the rows do not, and
/// the rows of a group that come later are merged into its first.
struct Phase2 {
    plan: Arc<FusedPlan>,
    topk: Option<TopKBound>,
    /// Whether the bound makes comparing most long strings needless.
    alike: bool,
    buffers: Vec<Buffer>,
    /// Open addressing: bits of the hash above the address of a group's row; 0 if empty.
    slots: Vec<u64>,
    /// The addresses of the groups' rows, in the order they were first seen.
    heads: Vec<usize>,
    hashes: Vec<u64>,
    into: Vec<usize>,
    from: Vec<usize>,
    reduction: Reduction,
    /// Groups of sub-partitions too small to make a batch.
    carry: Vec<u64>,
    /// The raw rows that are groups: a group that only raw rows are of is its first until it
    /// has a second, which gives it a row in `made` and marks the first dead.
    raw_heads: Vec<usize>,
    /// Whether any of them is dead.
    any_dead: bool,
    made: Vec<u64>,
    /// Raw rows that are groups, of sub-partitions too small to make a batch.
    raw_carry: Vec<u64>,
}

impl Phase2 {
    fn reduce(
        &mut self,
        mut part: Partition,
        batch_size: usize,
        batches: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        match self.plan.k {
            1 => self.aggregate_groups::<1>(&mut part)?,
            2 => self.aggregate_groups::<2>(&mut part)?,
            3 => self.aggregate_groups::<3>(&mut part)?,
            _ => self.aggregate_groups::<4>(&mut part)?,
        }
        // Group addresses are valid until part drops.
        self.emit(batch_size, batches)
    }

    /// Spill windows are consumed synchronously, including during compaction.
    fn reduce_window(
        &mut self,
        states: Vec<PartBuf>,
        raws: Vec<PartBuf>,
        batch_size: usize,
        batches: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        for part in self.partition(Partition::new(states, raws), None) {
            self.reduce(part, batch_size, batches)?;
        }
        Ok(())
    }

    /// Aggregates a sub-partition, and drops the groups that the bound rejects.
    fn aggregate_groups<const K: usize>(&mut self, part: &mut Partition) -> Result<()> {
        if self.alike {
            let Reduction { rows, groups } = self.reduction;
            if self.aggregate_alike::<K>(part)? {
                return Ok(());
            }
            self.reduction = Reduction { rows, groups };
        }
        self.aggregate::<K, false>(part)?;
        if let Some(topk) = &mut self.topk {
            // SAFETY: the heads are addresses of the states of rows of `part`.
            unsafe { topk.prune(&self.plan, &mut self.heads, None) };
        }
        Ok(())
    }

    /// Aggregates a sub-partition without reading its long strings, and drops the groups
    /// that the bound rejects. Returns false, with the states as they were, if two strings
    /// that differ were taken for the same.
    ///
    /// Rows are of one group here if their keys agree in all but the bytes of long strings,
    /// a hash of which is among the words compared. A group may then hold the rows of
    /// several, of which none counts more than all together. So a group that counts too
    /// little for the bound holds none that is asked for, whatever its strings are, and only
    /// those of the groups that are left are compared: few, once the bound is known.
    fn aggregate_alike<const K: usize>(&mut self, part: &mut Partition) -> Result<bool> {
        self.aggregate::<K, true>(part)?;
        let plan = Arc::clone(&self.plan);
        let mut heads = std::mem::take(&mut self.heads);
        let mut topk = self.topk.take().expect("only with a bound");
        // SAFETY: the heads are addresses of the states of rows of `part`.
        let same = unsafe {
            topk.prune_if(&plan, &mut heads, |left| {
                self.strings_agree::<K>(part, left)
            })
        };
        self.topk = Some(topk);
        self.heads = heads;
        if !same {
            self.take_apart::<K>(part);
        }
        Ok(same)
    }

    /// Whether all rows of the groups `heads` have the strings of their group.
    fn strings_agree<const K: usize>(&self, part: &Partition, heads: &[usize]) -> bool {
        if heads.is_empty() {
            return true;
        }
        // Tells most rows of other groups by a few bits of their hash.
        let mut wanted = [0u64; 64];
        let bit = |hash: u64| ((hash >> 30) as usize % 64, (hash >> 36) % 64);
        for head in heads {
            // SAFETY: a head is the address of a row, whose first word is its hash.
            let (word, shift) = bit(unsafe { *(*head as *const u64) });
            wanted[word] |= 1 << shift;
        }
        self.each_alike::<K>(
            part,
            |hash| {
                let (word, shift) = bit(hash);
                (wanted[word] >> shift) & 1 != 0
            },
            // SAFETY: both are rows of `part` with `K` key words and then their strings.
            |head, row| unsafe {
                let count = self.plan.string_count;
                same_strings(head.add(K), row.add(K), count)
            },
        )
    }

    /// Takes the counts of the rows of `part` from the groups they were added to.
    fn take_apart<const K: usize>(&self, part: &Partition) {
        let states = self.plan.kw();
        self.each_alike::<K>(
            part,
            |_| true,
            // SAFETY: both are rows of `part`, whose words from `states` on are the counts.
            |head, row| unsafe {
                for agg in &self.plan.aggs {
                    let count = *row.add(states + agg.off);
                    let total = head.cast_mut().add(states + agg.off);
                    *total = (*total).wrapping_sub(count);
                }
                true
            },
        );
    }

    /// Calls `each` with the first row of its group and the row, for the rows of `part`
    /// that `aggregate_alike` added to a group and whose hash `wanted` accepts, until it
    /// returns false. Returns whether it never did.
    fn each_alike<const K: usize>(
        &self,
        part: &Partition,
        wanted: impl Fn(u64) -> bool,
        mut each: impl FnMut(*const u64, *const u64) -> bool,
    ) -> bool {
        let stride = self.plan.stride();
        let strings = self.plan.string_count;
        let mask = self.slots.len() - 1;
        let address_mask = (1u64 << ADDRESS_BITS) - 1;
        for buf in &part.states {
            for block in buf.full.iter().chain(std::iter::once(&buf.cur)) {
                for row in 0..block.len() / stride {
                    // By address: `each` may write to the first row of a group.
                    // SAFETY: the row is within the block.
                    let row = unsafe { block.as_ptr().add(row * stride) };
                    // SAFETY: the same.
                    let hash = unsafe { *row };
                    if !wanted(hash) {
                        continue;
                    }
                    let tag = Self::tag(hash);
                    let mut pos = hash as usize & mask;
                    let head = loop {
                        let held = self.slots[pos];
                        assert_ne!(held, 0, "every row has a group");
                        let head = (held & address_mask) as *const u64;
                        // SAFETY: an address in the table is that of a row of `part`.
                        let alike = held & !address_mask == tag
                            && unsafe {
                                (0..K).all(|word| *head.add(word) == *row.add(word))
                                    && alike_strings(head.add(K), row.add(K), strings)
                            };
                        if alike {
                            break head;
                        }
                        pos = (pos + 1) & mask;
                    };
                    if head != row && !each(head, row) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The bytes of its table and its buffers.
    fn bytes(&self) -> usize {
        let words = self.slots.capacity()
            + self.heads.capacity()
            + self.hashes.capacity()
            + self.into.capacity()
            + self.from.capacity()
            + self.carry.capacity()
            + self.raw_heads.capacity()
            + self.made.capacity()
            + self.raw_carry.capacity();
        words * 8
    }

    fn for_output(plan: Arc<FusedPlan>, held: &MemoryReservation) -> Self {
        let topk = TopKBound::try_new(&plan, held);
        // Raw rows, which `take_apart` knows nothing of, are for keys without strings.
        let alike = plan.string_count != 0
            && plan.raw.is_none()
            && topk.as_ref().is_some_and(|topk| topk.grows(&plan))
            && plan
                .aggs
                .iter()
                .all(|agg| matches!(agg.kind, Kind::CountStar | Kind::Count));
        Self {
            topk,
            alike,
            ..Self::new(plan)
        }
    }

    fn new(plan: Arc<FusedPlan>) -> Self {
        Self {
            plan,
            topk: None,
            alike: false,
            reduction: Reduction::default(),
            buffers: vec![],
            slots: vec![],
            heads: vec![],
            hashes: vec![],
            into: vec![],
            from: vec![],
            carry: vec![],
            raw_heads: vec![],
            any_dead: false,
            made: vec![],
            raw_carry: vec![],
        }
    }

    #[inline(always)]
    fn tag(hash: u64) -> u64 {
        // The top bits of the hash chose the sub-partition and the low ones choose the slot.
        (hash >> 24) << ADDRESS_BITS
    }

    fn grow<const K: usize>(&mut self) {
        let cap = self.slots.len() * 2;
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for head in &self.heads {
            let mut key = [0u64; K];
            // SAFETY: a head is the address of a row, which starts with K key words.
            unsafe {
                std::ptr::copy_nonoverlapping(*head as *const u64, key.as_mut_ptr(), K)
            };
            let hash = hash_of(&key, self.plan.string_count != 0);
            let mut pos = hash as usize & mask;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.slots[pos] = *head as u64 | Self::tag(hash);
        }
        let Some(raw) = &self.plan.raw else {
            return;
        };
        for head in &self.raw_heads {
            // SAFETY: a raw head is the address of a raw row, which starts with K key words.
            if unsafe { raw.dead(*head, K) } {
                continue;
            }
            let mut key = [0u64; K];
            // SAFETY: the same.
            unsafe {
                std::ptr::copy_nonoverlapping(*head as *const u64, key.as_mut_ptr(), K)
            };
            let hash = hash_of(&key, false);
            let mut pos = hash as usize & mask;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.slots[pos] = *head as u64 | 1 | Self::tag(hash);
        }
    }

    /// Split large partitions by additional hash bits to keep the final
    /// tables in cache. The caller holds the strings across all parts.
    fn partition(
        &self,
        mut input: Partition,
        in_memory: Option<(&MemoryReservation, &Count)>,
    ) -> Vec<Partition> {
        let rows: usize = input
            .states
            .iter()
            .chain(&input.raws)
            .map(|buf| buf.rows)
            .sum();
        let most = self.plan.tuning.split_rows;
        if most == 0 || rows <= most.saturating_add(most / 2) {
            return vec![input];
        }
        if let Some((held, direct_rows)) = in_memory
            && let Some(groups) =
                self.reduction
                    .direct(rows, self.plan.stride(), &self.plan.tuning)
        {
            let raw_rows: usize = input.raws.iter().map(|buf| buf.rows).sum();
            let bytes = Reduction::reservation(rows, raw_rows, self.plan.stride());
            if held.try_grow_optional(bytes).is_ok() {
                input.initial_groups = Some(groups);
                direct_rows.add(rows);
                return vec![input];
            }
        }
        let ways = rows.div_ceil(most).next_power_of_two().clamp(2, 256);
        match self.plan.k {
            1 => self.split::<1>(input, ways),
            2 => self.split::<2>(input, ways),
            3 => self.split::<3>(input, ways),
            _ => self.split::<4>(input, ways),
        }
    }

    fn split<const K: usize>(&self, input: Partition, ways: usize) -> Vec<Partition> {
        let plan = &self.plan;
        let most = plan.tuning.split_rows;
        let shift = 64 - ways.trailing_zeros();
        let stride = plan.stride();
        let width = K + plan.raw.as_ref().map_or(0, |raw| raw.words);
        // Reuse each block after reading it. Only the open blocks need
        // extra space, even under skew. Keep the two row formats separate
        // so that a spare block always fits at least one row.
        let split = |source: Vec<PartBuf>, words: usize| {
            let mut parts = Vec::<PartBuf>::with_capacity(ways);
            parts.resize_with(ways, PartBuf::default);
            let mut spare = Vec::new();
            for buf in source {
                for mut block in buf.full.into_iter().chain(std::iter::once(buf.cur)) {
                    for row in block.chunks_exact(words) {
                        let mut key = [0u64; K];
                        key.copy_from_slice(&row[..K]);
                        // The bits after those that chose the partition.
                        let hash = hash_of(&key, plan.string_count != 0) << plan.sub_bits;
                        let dest = &mut parts[(hash >> shift) as usize];
                        if dest.cur.capacity() - dest.cur.len() < words {
                            dest.start_block(&mut spare, words, most);
                        }
                        let len = dest.cur.len();
                        // SAFETY: the destination has room for another row and
                        // never uses a source block until it has been read.
                        unsafe {
                            copy_row(row.as_ptr(), dest.cur.as_mut_ptr().add(len), words);
                            dest.cur.set_len(len + words);
                        }
                        dest.rows += 1;
                    }
                    if !block.is_empty() {
                        block.clear();
                        spare.push(block);
                    }
                }
            }
            parts
        };
        let states = split(input.states, stride);
        let raws = split(input.raws, width);
        states
            .into_iter()
            .zip(raws)
            .map(|(state, raw)| Partition::new(vec![state], vec![raw]))
            .collect()
    }

    /// Aggregate in place. Group addresses remain valid while `part` lives.
    /// With `ALIKE`, long strings are not compared: see [`Self::aggregate_alike`].
    fn aggregate<const K: usize, const ALIKE: bool>(
        &mut self,
        part: &mut Partition,
    ) -> Result<()> {
        let (bufs, raws) = (&mut part.states, &mut part.raws);
        self.heads.clear();
        self.raw_heads.clear();
        self.any_dead = false;
        let raw_rows: usize = raws.iter().map(|buf| buf.rows).sum();
        let rows = bufs.iter().map(|buf| buf.rows).sum::<usize>() + raw_rows;
        if rows == 0 {
            return Ok(());
        }
        let plan = Arc::clone(&self.plan);
        let stride = plan.stride();
        let (string, kw) = (plan.string_count != 0, plan.kw());
        // The rows bound the groups from above. Where they are many more than the groups a
        // table sized for them would not fit the cache, so it starts no larger than
        // `final_slots` and grows. It fills to 13/16.
        let cap = slots_for(part.initial_groups.unwrap_or(rows))
            .min(plan.tuning.final_slots.max(1 << 10));
        self.slots.clear();
        self.slots.resize(cap, 0);
        const CHUNK: usize = 1024;
        let address_mask = (1u64 << ADDRESS_BITS) - 1;
        for buf in bufs {
            for block in buf.full.iter_mut().chain(std::iter::once(&mut buf.cur)) {
                let block_rows = block.len() / stride;
                let base = block.as_mut_ptr();
                let mut lo = 0;
                while lo < block_rows {
                    let n = CHUNK.min(block_rows - lo);
                    while (self.heads.len() + n) * 16 > self.slots.len() * 13 {
                        self.grow::<K>();
                    }
                    let mask = self.slots.len() - 1;
                    self.hashes.clear();
                    for row in lo..lo + n {
                        let mut key = [0u64; K];
                        // SAFETY: the row is within the block.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                base.add(row * stride),
                                key.as_mut_ptr(),
                                K,
                            )
                        };
                        self.hashes.push(hash_of(&key, string));
                        if string && !ALIKE {
                            let len = string_len(unsafe { *base.add(row * stride + K) });
                            if len <= INLINE_BYTES {
                                continue;
                            }
                            // Long strings are far apart, where phase 1 left them.
                            // SAFETY: the row is within the block.
                            let text =
                                unsafe { *base.add(row * stride + K + 1) } as *const u64;
                            prefetch(text);
                            if len > 64 {
                                prefetch(text.wrapping_byte_add(64));
                            }
                        }
                    }
                    self.into.clear();
                    self.from.clear();
                    let slots = self.slots.as_mut_ptr();
                    for (i, hash) in self.hashes.iter().enumerate() {
                        if i + AHEAD < n {
                            let ahead = self.hashes[i + AHEAD] as usize & mask;
                            prefetch(slots.wrapping_add(ahead));
                        }
                        // SAFETY: the row is within the block; `pos` is within the table; an
                        // address in the table is that of a row of a block of `bufs`.
                        unsafe {
                            let row = base.add((lo + i) * stride);
                            let tag = Self::tag(*hash);
                            let mut pos = *hash as usize & mask;
                            loop {
                                let held = *slots.add(pos);
                                if held == 0 {
                                    *slots.add(pos) = row as u64 | tag;
                                    self.heads.push(row as usize);
                                    break;
                                }
                                if held & !address_mask == tag {
                                    let first = (held & address_mask) as *mut u64;
                                    let mut same = true;
                                    for word in 0..K {
                                        same &= *first.add(word) == *row.add(word);
                                    }
                                    let strings = plan.string_count;
                                    if same
                                        && (!string
                                            || if ALIKE {
                                                alike_strings(
                                                    first.add(K),
                                                    row.add(K),
                                                    strings,
                                                )
                                            } else {
                                                same_strings(
                                                    first.add(K),
                                                    row.add(K),
                                                    strings,
                                                )
                                            })
                                    {
                                        self.into.push(first.add(kw) as usize);
                                        self.from.push(row.add(kw) as usize);
                                        break;
                                    }
                                }
                                pos = (pos + 1) & mask;
                            }
                        }
                    }
                    if !self.into.is_empty() {
                        // SAFETY: the states are those of rows of blocks of `bufs`, all of
                        // `plan.w` words, and each pair is of two rows.
                        unsafe { combine(&plan, &self.into, &self.from) };
                    }
                    lo += n;
                }
            }
        }
        // Count before top-k pruning. A raw group promoted to a state
        // stays in raw_heads, so count only the states we have now.
        let states = self.heads.len();
        if raw_rows > 0 {
            self.aggregate_raw::<K>(raws, raw_rows)?;
        }
        self.reduction.rows += rows;
        self.reduction.groups += states + self.raw_heads.len();
        Ok(())
    }

    /// Adds the raw rows of a sub-partition to its groups. The first raw row of a group
    /// that has no row is the group, as it is; a second gives the group a row in `made`,
    /// which holds until the next sub-partition.
    fn aggregate_raw<const K: usize>(
        &mut self,
        raws: &mut [PartBuf],
        raw_rows: usize,
    ) -> Result<()> {
        let plan = Arc::clone(&self.plan);
        let Some(raw) = &plan.raw else {
            return Ok(());
        };
        let (stride, kw, width) = (plan.stride(), plan.kw(), K + raw.words);
        // The groups that get a row are no more than half the raw rows, so the rows do not
        // move.
        self.made.clear();
        let words = (raw_rows / 2 + 1) * stride;
        self.made.try_reserve(words).map_err(|e| {
            exec_datafusion_err!("failed to reserve {words} words of groups: {e}")
        })?;
        let made = self.made.as_mut_ptr();
        let mut groups = 0;
        // Promoting a raw group adds it to heads but doesn't occupy another
        // slot. Its original row stays in raw_heads until emit.
        let prior = self.heads.len();
        const CHUNK: usize = 1024;
        let address_mask = (1u64 << ADDRESS_BITS) - 1;
        for buf in raws {
            for block in buf.full.iter_mut().chain(std::iter::once(&mut buf.cur)) {
                let block_rows = block.len() / width;
                let base = block.as_mut_ptr();
                let mut lo = 0;
                while lo < block_rows {
                    let n = CHUNK.min(block_rows - lo);
                    while (prior + self.raw_heads.len() + n) * 16 > self.slots.len() * 13
                    {
                        self.grow::<K>();
                    }
                    let mask = self.slots.len() - 1;
                    self.hashes.clear();
                    for row in lo..lo + n {
                        let mut key = [0u64; K];
                        // SAFETY: the row is within the block.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                base.add(row * width),
                                key.as_mut_ptr(),
                                K,
                            )
                        };
                        self.hashes.push(hash_of(&key, false));
                    }
                    self.into.clear();
                    self.from.clear();
                    let slots = self.slots.as_mut_ptr();
                    for (i, hash) in self.hashes.iter().enumerate() {
                        if i + AHEAD < n {
                            let ahead = self.hashes[i + AHEAD] as usize & mask;
                            prefetch(slots.wrapping_add(ahead));
                        }
                        // SAFETY: the row is within the block; `pos` is within the table; an
                        // address in the table is that of a row of a block or of `made`,
                        // all of which start with K key words; `made` has room for a row
                        // per two raw rows, and a group gets one at its second.
                        unsafe {
                            let row = base.add((lo + i) * width);
                            let tag = Self::tag(*hash);
                            let mut pos = *hash as usize & mask;
                            loop {
                                let held = *slots.add(pos);
                                if held == 0 {
                                    // Rows are aligned to 8 bytes: the low bit says raw.
                                    *slots.add(pos) = row as u64 | 1 | tag;
                                    self.raw_heads.push(row as usize);
                                    break;
                                }
                                if held & !address_mask == tag {
                                    let first = (held & address_mask & !1) as *mut u64;
                                    let mut same = true;
                                    for word in 0..K {
                                        same &= *first.add(word) == *row.add(word);
                                    }
                                    if same {
                                        let state = if held & 1 != 0 {
                                            let state = made.add(groups * stride);
                                            groups += 1;
                                            zero_row(state, stride);
                                            for word in 0..K {
                                                *state.add(word) = *first.add(word);
                                            }
                                            self.into.push(state.add(kw) as usize);
                                            self.from.push(first.add(K) as usize);
                                            *first.add(K + raw.dead_word) |=
                                                1 << raw.dead_shift;
                                            self.any_dead = true;
                                            *slots.add(pos) = state as u64 | tag;
                                            self.heads.push(state as usize);
                                            state
                                        } else {
                                            first
                                        };
                                        self.into.push(state.add(kw) as usize);
                                        self.from.push(row.add(K) as usize);
                                        break;
                                    }
                                }
                                pos = (pos + 1) & mask;
                            }
                        }
                    }
                    if !self.into.is_empty() {
                        // SAFETY: the states are those of rows of blocks or of `made`, and
                        // the words those of raw rows of the sub-partition.
                        unsafe { apply_raw(&plan, raw, &self.into, &self.from) };
                    }
                    lo += n;
                }
            }
        }
        Ok(())
    }

    /// Moves the groups of `heads` to `batches`, or to the carry where they are too few for a
    /// batch.
    fn emit(&mut self, batch_size: usize, batches: &mut Vec<RecordBatch>) -> Result<()> {
        let plan = Arc::clone(&self.plan);
        let stride = plan.stride();
        let whole = self.heads.len() / batch_size * batch_size;
        for chunk in self.heads[..whole].chunks(batch_size) {
            // SAFETY: the heads are addresses of rows.
            batches.push(unsafe {
                build(&plan, chunk, None, Form::Results, &self.buffers)?
            });
        }
        for head in &self.heads[whole..] {
            // SAFETY: a head is the address of a row of `stride` words.
            self.carry.extend_from_slice(unsafe {
                std::slice::from_raw_parts(*head as *const u64, stride)
            });
        }
        self.heads.clear();
        if self.carry.len() >= batch_size * stride {
            build_rows(
                &plan,
                &self.carry,
                None,
                batch_size,
                false,
                batches,
                &self.buffers,
            )?;
            self.carry.clear();
        }
        let Some(raw) = &plan.raw else {
            return Ok(());
        };
        // The raw rows that still are groups.
        let (k, width) = (plan.k, plan.k + raw.words);
        // SAFETY: a raw head is the address of a raw row.
        if self.any_dead {
            self.raw_heads.retain(|head| unsafe { !raw.dead(*head, k) });
        }
        if let Some(topk) = &mut self.topk {
            unsafe { topk.prune(&plan, &mut self.raw_heads, Some(raw)) };
        }
        let whole = self.raw_heads.len() / batch_size * batch_size;
        for chunk in self.raw_heads[..whole].chunks(batch_size) {
            // SAFETY: the raw heads are addresses of raw rows.
            batches.push(unsafe { build(&plan, chunk, None, Form::Raw, &[])? });
        }
        for head in &self.raw_heads[whole..] {
            // SAFETY: a raw head is the address of a raw row of `width` words.
            self.raw_carry.extend_from_slice(unsafe {
                std::slice::from_raw_parts(*head as *const u64, width)
            });
        }
        self.raw_heads.clear();
        if self.raw_carry.len() >= batch_size * width {
            self.flush_raw(batch_size, batches)?;
        }
        Ok(())
    }

    fn flush_raw(
        &mut self,
        batch_size: usize,
        batches: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        let Some(raw) = &self.plan.raw else {
            return Ok(());
        };
        let addresses = self
            .raw_carry
            .chunks_exact(self.plan.k + raw.words)
            .map(|row| row.as_ptr() as usize)
            .collect::<Vec<_>>();
        for chunk in addresses.chunks(batch_size) {
            // SAFETY: each address is that of a raw row of the carry.
            batches.push(unsafe { build(&self.plan, chunk, None, Form::Raw, &[])? });
        }
        self.raw_carry.clear();
        Ok(())
    }

    fn flush(&mut self, batch_size: usize, batches: &mut Vec<RecordBatch>) -> Result<()> {
        build_rows(
            &self.plan,
            &self.carry,
            None,
            batch_size,
            false,
            batches,
            &self.buffers,
        )?;
        self.carry.clear();
        self.flush_raw(batch_size, batches)
    }
}

mod compact;

mod spill {
    //! Spill packed partitions without materializing Arrow states. Each frame contains a
    //! block of either raw rows or states, followed by its long strings in row order.
    //! Addresses never cross the file boundary. Replay keeps the backing strings alive
    //! through emission, including the last incomplete batch.

    use std::hash::{BuildHasher, DefaultHasher, Hasher, RandomState};
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock};

    use arrow::datatypes::ToByteSlice;
    use datafusion_common::{Result, exec_datafusion_err, exec_err};
    use datafusion_common_runtime::SpawnedTask;
    use datafusion_execution::memory_pool::{MemoryLimit, MemoryReservation};
    use datafusion_execution::{
        DiskManager, SpillFile, SpillWriter, TaskContext, async_try_stream,
    };
    use futures::{AsyncReadExt, Stream, TryStreamExt};
    use parking_lot::Mutex;

    use super::{
        FusedPlan, INLINE_BYTES, PartBuf, Partition, Phase2, RecordBatch, Shared,
        string_bytes, string_len,
    };
    use crate::coop::TimeSlice;
    use crate::metrics::{ExecutionPlanMetricsSet, SpillMetrics, Time};
    use crate::statistics::{StatisticsArgs, StatisticsContext};

    /// The pool limit and target size of one output's replay window, in bytes.
    pub(super) fn limits(
        context: &TaskContext,
        outputs: usize,
        most: usize,
    ) -> (usize, usize) {
        let limit = match context.memory_pool().memory_limit() {
            MemoryLimit::Finite(bytes) => bytes,
            _ => usize::MAX,
        };
        (limit, share(limit, outputs).clamp(128 << 10, most))
    }

    /// The most that one of `outputs` holds of a file, with as much again for the tables and
    /// batches of all of them, and for other operators.
    fn share(limit: usize, outputs: usize) -> usize {
        limit / 3 / outputs
    }

    pub(super) struct Spill {
        layout: OnceLock<Layout>,
        storage: Arc<Storage>,
        limit: usize,
        partial_bytes: AtomicUsize,
        handed_strings: AtomicUsize,
    }

    struct Layout {
        span: usize,
        buckets: Vec<Mutex<Option<Bucket>>>,
    }

    impl Layout {
        /// Adjacent subpartitions of one output can share a file and a reduction.
        /// Aim for three quarters of a window, leaving room for framing and skew.
        /// Statistics only affect fan-out: replay splits oversized files as usual.
        fn new(plan: &FusedPlan, target: usize, parts: usize) -> Self {
            let mut span = 1;
            if plan.string_offsets().next().is_none()
                && let Ok(stats) = StatisticsContext::new()
                    .compute(plan.input.as_ref(), &StatisticsArgs::new())
                && let Some(&rows) = stats.num_rows.get_value()
            {
                let bytes = rows.saturating_mul(plan.stride() * 8);
                let files = bytes.div_ceil(target * 3 / 4);
                while span < plan.subs() && plan.partitions() / (span * 2) >= files {
                    span *= 2;
                }
            }
            Self {
                span,
                buckets: (0..parts / span).map(|_| Mutex::new(None)).collect(),
            }
        }
    }

    struct Storage {
        disk: Arc<DiskManager>,
        metrics: SpillMetrics,
        target: usize,
        /// The largest file that is read whole if the pool has room for it: the rows of one that
        /// is split are written again.
        whole: usize,
        capacity: usize,
    }

    impl Spill {
        pub(super) fn new(
            plan: &FusedPlan,
            context: &TaskContext,
            metrics: &ExecutionPlanMetricsSet,
        ) -> Option<Self> {
            let disk = Arc::clone(&context.runtime_env().disk_manager);
            if !disk.tmp_files_enabled()
                || plan.nulls.is_none()
                || plan.tuning.fallback_after_rows != usize::MAX
            {
                return None;
            }
            let outputs = plan.streams;
            let (limit, target) = limits(context, outputs, plan.tuning.replay_bytes);
            Some(Self {
                layout: OnceLock::new(),
                limit,
                partial_bytes: AtomicUsize::new(0),
                handed_strings: AtomicUsize::new(0),
                storage: Arc::new(Storage {
                    disk,
                    metrics: SpillMetrics::new(metrics, 0),
                    target,
                    whole: share(limit, outputs),
                    capacity: (limit / 8 / (2 * plan.subs() * outputs))
                        .clamp(512, 64 << 10),
                }),
            })
        }

        /// Estimate the final states from a reducing partial, allowing for unseen
        /// groups in inverse proportion to the observed duplicate rate. A small
        /// sample from another task must not override a larger estimate.
        /// Returns whether this task supplied a reducing sample.
        pub(super) fn observe_partial(
            &self,
            rows: usize,
            groups: usize,
            bytes: usize,
        ) -> bool {
            let duplicates = rows.saturating_sub(groups);
            if rows > 0 && duplicates >= rows.div_ceil(4) {
                let bytes = (bytes as u128 * rows as u128).div_ceil(duplicates as u128);
                self.partial_bytes.fetch_max(
                    usize::try_from(bytes).unwrap_or(usize::MAX),
                    Ordering::Relaxed,
                );
                return true;
            }
            false
        }

        /// The early duplicate rate no longer bounds the size of the
        /// final tables. A later sample must not restore the estimate.
        pub(super) fn invalidate_partial(&self) {
            self.partial_bytes.store(usize::MAX, Ordering::Relaxed);
        }

        pub(super) fn hand_over_strings(&self, bytes: usize) {
            self.handed_strings.fetch_add(bytes, Ordering::Relaxed);
        }

        /// Streaming releases packed blocks as it goes, but each task's string
        /// arena can remain pinned until its last partition is consumed. Budget
        /// for the overlap at the point of refusal, keeping half the pool for
        /// table growth and batches. Other operators may already be using
        /// much of the pool. Require enough releasable blocks to cover a
        /// copy of the strings even then.
        pub(super) fn prefers_streaming(
            &self,
            active_strings: usize,
            packed: usize,
        ) -> bool {
            let states = self.partial_bytes.load(Ordering::Relaxed);
            let strings = active_strings
                .saturating_add(self.handed_strings.load(Ordering::Relaxed));
            states != 0
                && strings <= packed
                && states.saturating_add(strings) <= self.limit / 2
        }

        pub(super) fn take(&self, part: usize) -> Option<Bucket> {
            let layout = self.layout.get()?;
            if !part.is_multiple_of(layout.span) {
                return None;
            }
            layout.buckets[part / layout.span].lock().take()
        }

        pub(super) fn replay(
            &self,
            bucket: Bucket,
            plan: Arc<FusedPlan>,
            batch_size: usize,
            held: MemoryReservation,
            elapsed: Time,
        ) -> impl Stream<Item = Result<RecordBatch>> + use<> {
            let storage = Arc::clone(&self.storage);
            async_try_stream(move |mut emitter| async move {
                let mut pending = vec![bucket];
                let mut slice = TimeSlice::begin();
                while let Some(mut bucket) = pending.pop() {
                    if bucket.writer.is_some() {
                        bucket = blocking(move || {
                            bucket.finish()?;
                            Ok(bucket)
                        })
                        .await?;
                    }
                    let mut reader = bucket
                        .file
                        .read_stream_with_capacity(storage.target.min(64 << 10))?
                        .map_err(std::io::Error::other)
                        .into_async_read();
                    let mut children = Children::default();
                    let mut target = storage.target;
                    // A frame is held twice while it is read.
                    let room = bucket.bytes.saturating_add(bucket.max_frame);
                    let mut reserved = 0;
                    if room > target
                        && room <= storage.whole
                        && held.try_grow_optional(room).is_ok()
                    {
                        (target, reserved) = (room, room);
                    }
                    while bucket.bytes != 0 {
                        let mut window = Window {
                            reserved,
                            ..Default::default()
                        };
                        while bucket.bytes != 0
                            && (window.bytes < target || window.rows < 2)
                        {
                            window.read(&plan, &mut bucket, &mut reader, &held).await?;
                        }
                        if bucket.bytes != 0 || children.started {
                            let storage = Arc::clone(&storage);
                            let plan = Arc::clone(&plan);
                            let reservation = held.new_empty();
                            let elapsed = elapsed.clone();
                            children = blocking(move || {
                                let _timer = elapsed.timer();
                                children.scatter(
                                    &storage,
                                    &plan,
                                    window,
                                    &reservation,
                                )?;
                                Ok(children)
                            })
                            .await?;
                        } else {
                            let timer = elapsed.timer();
                            let mut reducer =
                                Phase2::for_output(Arc::clone(&plan), &held);
                            let strings: usize =
                                window.strings.iter().map(Vec::capacity).sum();
                            reducer.buffers = window
                                .strings
                                .into_iter()
                                .map(arrow::buffer::Buffer::from_vec)
                                .collect();
                            reducer
                                .buffers
                                .sort_unstable_by_key(arrow::buffer::Buffer::as_ptr);
                            let parts = reducer.partition(
                                Partition::new(window.states, window.raw),
                                None,
                            );
                            let mut left = strings
                                + parts.iter().map(Partition::bytes).sum::<usize>();
                            held.resize(left + reducer.bytes());
                            timer.done();
                            let mut batches = vec![];
                            for part in parts {
                                let timer = elapsed.timer();
                                left -= part.bytes();
                                reducer.reduce(part, batch_size, &mut batches)?;
                                held.resize(left + reducer.bytes());
                                timer.done();
                                for batch in batches.drain(..) {
                                    emitter.emit(batch).await;
                                }
                                slice.give_way().await;
                            }
                            let timer = elapsed.timer();
                            reducer.flush(batch_size, &mut batches)?;
                            drop(reducer);
                            timer.done();
                            for batch in batches {
                                emitter.emit(batch).await;
                            }
                        }
                        held.free();
                    }
                    if reader.read(&mut [0]).await? != 0 {
                        return exec_err!("Trailing data in fused aggregation spill");
                    }
                    if children.started {
                        pending.extend(blocking(move || children.finish()).await?);
                    }
                }
                Ok(())
            })
        }
    }

    async fn blocking<Output: Send + 'static>(
        work: impl FnOnce() -> Result<Output> + Send + 'static,
    ) -> Result<Output> {
        SpawnedTask::spawn_blocking(work)
            .join_unwind()
            .await
            .map_err(|error| exec_datafusion_err!("Fused spill task failed: {error}"))?
    }

    pub(super) async fn drain(shared: &Arc<Shared>, plan: &Arc<FusedPlan>) -> Result<()> {
        let shared = Arc::clone(shared);
        let plan = Arc::clone(plan);
        blocking(move || {
            let spill = shared.spill.as_ref().expect("native spill requested");
            let layout = spill.layout.get_or_init(|| {
                Layout::new(&plan, spill.storage.target, shared.parts.len())
            });
            for plan in std::iter::once(&plan).chain(&plan.nulls) {
                for index in (0..plan.partitions()).step_by(layout.span) {
                    let first = plan.first_partition() + index;
                    let file = first / layout.span;
                    let mut slot = layout.buckets[file].lock();
                    for part in first..first + layout.span {
                        for (raw, source) in
                            [(false, &shared.parts), (true, &shared.raw_parts)]
                        {
                            let buffers = std::mem::take(&mut *source[part].lock());
                            for buffer in buffers {
                                let bucket = spill.storage.bucket(
                                    &mut slot,
                                    &shared.reservation,
                                    layout.span,
                                )?;
                                for block in buffer.full.into_iter().chain([buffer.cur]) {
                                    bucket.write(plan, block, raw, &spill.storage)?;
                                }
                                shared.reservation.shrink(buffer.bytes);
                            }
                        }
                    }
                    if file >= MAX_OPEN_WRITERS
                        && let Some(bucket) = slot.as_mut()
                    {
                        bucket.finish()?;
                    }
                }
            }
            Ok(())
        })
        .await
    }

    pub(super) struct Bucket {
        file: Arc<dyn SpillFile>,
        writer: Option<Box<dyn SpillWriter>>,
        reserved: MemoryReservation,
        capacity: usize,
        bytes: usize,
        max_frame: usize,
        rows: usize,
    }

    impl Storage {
        fn bucket<'slot>(
            &self,
            slot: &'slot mut Option<Bucket>,
            held: &MemoryReservation,
            span: usize,
        ) -> Result<&'slot mut Bucket> {
            if slot.is_none() {
                let file = self.disk.create_tmp_file("fused aggregation")?;
                self.metrics.spill_file_count.add(1);
                *slot = Some(Bucket {
                    file,
                    writer: None,
                    reserved: held.new_empty(),
                    capacity: (self.capacity * span).min(64 << 10),
                    bytes: 0,
                    max_frame: 0,
                    rows: 0,
                });
            }
            Ok(slot.as_mut().expect("created bucket"))
        }
    }

    const MAX_OPEN_WRITERS: usize = 512;
    const HEADER: usize = 24;

    fn width(plan: &FusedPlan, raw: bool) -> usize {
        if raw {
            plan.k + plan.raw.as_ref().expect("raw plan").words
        } else {
            plan.stride()
        }
    }

    impl Bucket {
        fn write(
            &mut self,
            plan: &FusedPlan,
            mut words: Vec<u64>,
            raw: bool,
            storage: &Storage,
        ) -> Result<()> {
            let stride = width(plan, raw);
            let limit = storage.target / 4;
            let mut rest = words.as_mut_slice();
            while !rest.is_empty() {
                let mut count = (limit / (stride * 8)).max(1).min(rest.len() / stride);
                if plan.string_offsets().next().is_some() {
                    let mut bytes = 0;
                    for (index, row) in
                        rest[..count * stride].chunks_exact(stride).enumerate()
                    {
                        bytes += stride * 8;
                        for offset in plan.string_offsets() {
                            let length = string_len(row[offset]);
                            if length > INLINE_BYTES {
                                bytes += length;
                            }
                        }
                        if bytes > limit {
                            count = index.max(1);
                            break;
                        }
                    }
                }
                let (frame, tail) = rest.split_at_mut(count * stride);
                self.write_frame(plan, frame, raw, storage)?;
                rest = tail;
            }
            Ok(())
        }

        fn write_frame(
            &mut self,
            plan: &FusedPlan,
            words: &mut [u64],
            raw: bool,
            storage: &Storage,
        ) -> Result<()> {
            let stride = width(plan, raw);
            let rows = words.len() / stride;
            let mut strings = vec![];
            if plan.string_offsets().next().is_some() {
                for row in words.chunks_exact_mut(stride) {
                    for offset in plan.string_offsets() {
                        if string_len(row[offset]) > INLINE_BYTES {
                            strings.extend_from_slice(unsafe {
                                string_bytes(row.as_ptr(), offset + 1)
                            });
                            row[offset + 1] = 0;
                        }
                    }
                }
            }
            if self.writer.is_none() {
                self.reserved.resize(self.capacity);
                self.writer = Some(self.file.open_writer_with_capacity(self.capacity)?);
            }
            let writer = self.writer.as_mut().expect("opened writer");
            let data = words.to_byte_slice();
            let mut header = [
                ((rows as u64) << 1) | u64::from(raw),
                strings.len() as u64,
                0,
            ];
            header[2] = checksum(&header[..2], data, &strings);
            writer.write_all(header.to_byte_slice())?;
            writer.write_all(data)?;
            writer.write_all(&strings)?;
            let bytes = HEADER + data.len() + strings.len();
            self.max_frame = self.max_frame.max(bytes);
            self.bytes += bytes;
            self.rows += rows;
            storage.metrics.spilled_rows.add(rows);
            storage.metrics.spilled_bytes.add(bytes);
            Ok(())
        }

        fn finish(&mut self) -> Result<()> {
            if let Some(mut writer) = self.writer.take() {
                writer.finish()?;
                self.reserved.free();
            }
            Ok(())
        }
    }

    fn checksum(header: &[u64], data: &[u8], strings: &[u8]) -> u64 {
        let mut hasher = DefaultHasher::new();
        hasher.write(header.to_byte_slice());
        hasher.write(data);
        hasher.write(strings);
        hasher.finish()
    }

    #[derive(Default)]
    struct Window {
        states: Vec<PartBuf>,
        raw: Vec<PartBuf>,
        strings: Vec<Vec<u8>>,
        bytes: usize,
        rows: usize,
        /// The bytes that stay reserved until it is read.
        reserved: usize,
    }

    impl Window {
        async fn read(
            &mut self,
            plan: &FusedPlan,
            bucket: &mut Bucket,
            reader: &mut (impl futures::AsyncRead + Unpin),
            held: &MemoryReservation,
        ) -> Result<()> {
            let invalid =
                || exec_datafusion_err!("Invalid fused aggregation spill frame");
            let mut header = [0; HEADER];
            reader.read_exact(&mut header).await?;
            let [tag, length, digest] = std::array::from_fn(|index| {
                u64::from_ne_bytes(header[8 * index..8 * index + 8].try_into().unwrap())
            });
            let raw = tag & 1 != 0;
            let rows = usize::try_from(tag >> 1).map_err(|_| invalid())?;
            let length = usize::try_from(length).map_err(|_| invalid())?;
            if rows == 0 || rows > bucket.rows || (raw && plan.raw.is_none()) {
                return Err(invalid());
            }
            let stride = width(plan, raw);
            let size = rows.checked_mul(stride * 8).ok_or_else(invalid)?;
            let bytes = size
                .checked_add(length)
                .and_then(|value| value.checked_add(HEADER))
                .ok_or_else(invalid)?;
            if bytes > bucket.max_frame || bytes > bucket.bytes {
                return Err(invalid());
            }
            self.bytes += bytes;
            self.rows += rows;
            held.resize(self.reserved.max(self.bytes + size));
            let mut data = vec![0; size];
            let mut strings = vec![0; length];
            reader.read_exact(&mut data).await?;
            reader.read_exact(&mut strings).await?;
            if checksum(&[tag, length as u64], &data, &strings) != digest {
                return Err(invalid());
            }
            let mut words = data
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(u64::from_ne_bytes)
                .collect::<Vec<_>>();
            let mut remaining = strings.as_slice();
            if plan.string_offsets().next().is_some() {
                for row in words.chunks_exact_mut(stride) {
                    for offset in plan.string_offsets() {
                        let len = string_len(row[offset]);
                        let text = if len > INLINE_BYTES {
                            let (text, rest) =
                                remaining.split_at_checked(len).ok_or_else(invalid)?;
                            remaining = rest;
                            if row[offset + 1] != 0
                                || row[offset].to_ne_bytes()[4..] != text[..4]
                            {
                                return Err(invalid());
                            }
                            row[offset + 1] = text.as_ptr() as u64;
                            text
                        } else {
                            &row[offset..=offset + 1].to_byte_slice()[4..4 + len]
                        };
                        std::str::from_utf8(text).map_err(|_| invalid())?;
                    }
                }
            }
            if !remaining.is_empty() {
                return Err(invalid());
            }
            if !strings.is_empty() {
                self.strings.push(strings);
            }
            let buffers = if raw { &mut self.raw } else { &mut self.states };
            buffers.push(PartBuf {
                bytes: words.capacity() * 8,
                cur: words,
                rows,
                ..Default::default()
            });
            bucket.bytes -= bytes;
            bucket.rows -= rows;
            if (bucket.bytes == 0) != (bucket.rows == 0) {
                return Err(invalid());
            }
            Ok(())
        }
    }

    /// Compact before scattering: even a partition made up of one hot key shrinks.
    /// A fresh hash per level also separates distinct keys with the same original hash.
    #[derive(Default)]
    struct Children {
        hash: RandomState,
        slots: [Option<Bucket>; 8],
        started: bool,
    }

    impl Children {
        fn scatter(
            &mut self,
            storage: &Storage,
            plan: &Arc<FusedPlan>,
            window: Window,
            held: &MemoryReservation,
        ) -> Result<()> {
            self.started = true;
            let mut reducer = Phase2::new(Arc::clone(plan));
            let mut batches = vec![];
            reducer.reduce_window(
                window.states,
                window.raw,
                window.rows + 1,
                &mut batches,
            )?;
            assert!(batches.is_empty());
            held.resize(reducer.bytes());
            for (raw, words) in [(false, reducer.carry), (true, reducer.raw_carry)] {
                if words.is_empty() {
                    continue;
                }
                let mut parts: [Vec<u64>; 8] = Default::default();
                for row in words.chunks_exact(width(plan, raw)) {
                    let mut hash = self.hash.build_hasher();
                    hash.write(row[..plan.k].to_byte_slice());
                    for offset in (plan.k..plan.kw()).step_by(2) {
                        let bytes = unsafe { string_bytes(row.as_ptr(), offset + 1) };
                        hash.write_usize(bytes.len());
                        hash.write(bytes);
                    }
                    parts[hash.finish() as usize % parts.len()].extend_from_slice(row);
                }
                for (slot, block) in self.slots.iter_mut().zip(parts) {
                    if !block.is_empty() {
                        storage
                            .bucket(slot, held, 1)?
                            .write(plan, block, raw, storage)?;
                    }
                }
            }
            drop(window.strings);
            Ok(())
        }

        fn finish(self) -> Result<Vec<Bucket>> {
            self.slots
                .into_iter()
                .flatten()
                .map(|mut bucket| {
                    bucket.finish()?;
                    Ok(bucket)
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests;
