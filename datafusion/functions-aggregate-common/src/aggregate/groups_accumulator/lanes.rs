// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Accumulation of a batch over few groups in lanes, partial states per group that
//! consecutive rows update in turn so that no update waits on the previous one.

use arrow::array::{Array, BooleanArray};
use arrow::datatypes::DataType;

/// Number of partial states kept per group.
pub const LANES: usize = 4;

/// The most groups a batch accumulates in lanes for: their lanes stay in the
/// first-level cache, and are cheap to fold per batch.
pub const MAX_LANED_GROUPS: usize = 256;

/// Returns the most lanes a batch over `total_num_groups` groups accumulates in.
pub fn lanes_for(total_num_groups: usize) -> usize {
    if total_num_groups <= MAX_LANED_GROUPS {
        total_num_groups * LANES
    } else {
        0
    }
}

/// Returns true if a batch of `values` over `total_num_groups` groups can accumulate
/// in lanes. Lanes reorder the updates, which is exact for integers and decimals but
/// not for floating point state.
pub fn can_use_lanes(
    values: &dyn Array,
    opt_filter: Option<&BooleanArray>,
    total_num_groups: usize,
    state_type: &DataType,
) -> bool {
    values.null_count() == 0
        && opt_filter.is_none()
        && total_num_groups <= MAX_LANED_GROUPS
        && !state_type.is_floating()
}

/// Adds one to the lane of each row's group in `lanes`, `group * LANES + row % LANES`.
#[inline]
pub fn count_lanes(group_indices: &[usize], lanes: &mut [i64]) {
    for groups in group_indices.as_chunks::<LANES>().0 {
        for lane in 0..LANES {
            lanes[groups[lane] * LANES + lane] += 1;
        }
    }
    let done = group_indices.len() / LANES * LANES;
    for &group in &group_indices[done..] {
        lanes[group * LANES] += 1;
    }
}

/// Calls `update(slot, value)` for each row, where `slot` is the lane of the
/// row's group that the row updates, `group * LANES + row % LANES`.
#[inline]
pub fn update_lanes<V: Copy>(
    group_indices: &[usize],
    values: &[V],
    mut update: impl FnMut(usize, V),
) {
    let rows = group_indices
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(values.as_chunks::<LANES>().0);
    for (groups, values) in rows {
        for lane in 0..LANES {
            update(groups[lane] * LANES + lane, values[lane]);
        }
    }
    let done = group_indices.len() / LANES * LANES;
    for (&group, &value) in group_indices[done..].iter().zip(&values[done..]) {
        update(group * LANES, value);
    }
}
