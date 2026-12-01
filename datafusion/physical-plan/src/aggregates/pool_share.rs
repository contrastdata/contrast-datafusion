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

//! A spillable aggregate stream's share of the memory pool.

use std::sync::Arc;

use datafusion_common::{Result, resources_err};
use datafusion_execution::memory_pool::{MemoryLimit, MemoryPool, MemoryReservation};

/// One partition's fair share of a bounded memory pool, which limits what a
/// spillable aggregate stream reserves for growth it may not need.
///
/// Within its share, a stream reserves what its table may grow into over the
/// next batch, and a refusal makes it spill or emit first. Beyond it, the
/// stream reserves that growth only while the pool keeps as much free, which
/// leaves room for a stream that cannot spill, such as a spill replay.
#[derive(Debug)]
pub(in crate::aggregates) struct PoolShare {
    pool: Arc<dyn MemoryPool>,
    limit: usize,
    share: usize,
    partitions: usize,
}

impl PoolShare {
    pub(in crate::aggregates) fn new(
        pool: &Arc<dyn MemoryPool>,
        partitions: usize,
    ) -> Self {
        let limit = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => limit,
            MemoryLimit::Infinite | MemoryLimit::Unknown => usize::MAX,
        };
        Self {
            pool: Arc::clone(pool),
            limit,
            share: limit / partitions.max(1),
            partitions: partitions.max(1),
        }
    }

    /// A partition's share of what the pool allows now.
    pub(in crate::aggregates) fn share_now(&self) -> usize {
        match self.pool.memory_limit() {
            MemoryLimit::Finite(limit) => limit / self.partitions,
            MemoryLimit::Infinite | MemoryLimit::Unknown => usize::MAX,
        }
    }

    /// Resizes `reservation` to `size`, `growth` of which the stream may grow
    /// into over its next batch, or fails like a refused reservation if that
    /// leaves the pool less than `growth` free while beyond the share.
    pub(in crate::aggregates) fn try_reserve_ahead(
        &self,
        reservation: &MemoryReservation,
        size: usize,
        growth: usize,
    ) -> Result<()> {
        if growth > 0 && size > self.share {
            let reserved = self
                .pool
                .reserved()
                .saturating_sub(reservation.size())
                .saturating_add(size);
            if reserved.saturating_add(growth) > self.limit {
                return resources_err!(
                    "Not reserving {growth} bytes ahead for {}: the memory pool would keep less",
                    reservation.consumer().name()
                );
            }
        }
        reservation.try_resize(size)
    }
}

#[cfg(test)]
mod tests {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer};

    use super::*;

    #[test]
    fn reserves_ahead_beyond_the_share_only_with_headroom() -> Result<()> {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1000));
        let share = PoolShare::new(&pool, 4);
        let reservation = MemoryConsumer::new("stream").register(&pool);
        let sibling = MemoryConsumer::new("sibling").register(&pool);

        // Within the share, growth takes the pool's last room.
        sibling.grow(750);
        share.try_reserve_ahead(&reservation, 250, 200)?;
        // Beyond it, growth leaves as much free.
        sibling.shrink(750);
        share.try_reserve_ahead(&reservation, 500, 250)?;
        sibling.grow(300);
        assert!(share.try_reserve_ahead(&reservation, 600, 200).is_err());
        assert_eq!(reservation.size(), 500);
        // Memory held without growth is still reserved up to the limit.
        share.try_reserve_ahead(&reservation, 700, 0)?;
        Ok(())
    }
}
