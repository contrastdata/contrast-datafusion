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

//! What a hash join's dynamic filter checks probe rows against.

use std::sync::Arc;

use parking_lot::RwLock;

/// A structure of a hash join's build side, such as its hash table or a bloom filter over its
/// keys, that the join's dynamic filter checks probe rows against.
///
/// The filter, and every copy of it that the probe side's scans derive, share the structure
/// through this handle. The filter outlives the join: plans keep it for their metrics, often
/// until the query ends. Once the join's probe side is done, nothing evaluates the filter for
/// it, and [`Self::release`] frees the structure wherever the filter is still held. A released
/// lookup lets every row through, which a dynamic filter, an optimization only, may always do.
pub(crate) struct BuildLookup<T> {
    /// The address of the structure, which identifies it even once released.
    id: usize,
    value: RwLock<Option<Arc<T>>>,
}

impl<T> BuildLookup<T> {
    pub(crate) fn new(value: Arc<T>) -> Arc<Self> {
        Arc::new(Self {
            id: Arc::as_ptr(&value).addr(),
            value: RwLock::new(Some(value)),
        })
    }

    /// The structure, unless released.
    pub(crate) fn get(&self) -> Option<Arc<T>> {
        self.value.read().clone()
    }

    pub(crate) fn release(&self) {
        self.value.write().take();
    }

    /// What identifies the structure: lookups in the same one are equal.
    pub(crate) fn id(&self) -> usize {
        self.id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_released_lookup_frees_what_it_held() {
        let value = Arc::new(7);
        let lookup = BuildLookup::new(Arc::clone(&value));
        assert_eq!(lookup.get().as_deref(), Some(&7));
        assert_eq!(Arc::strong_count(&value), 2);
        assert_eq!(lookup.id(), BuildLookup::new(Arc::clone(&value)).id());
        lookup.release();
        assert!(lookup.get().is_none());
        assert_eq!(Arc::strong_count(&value), 1);
    }
}
