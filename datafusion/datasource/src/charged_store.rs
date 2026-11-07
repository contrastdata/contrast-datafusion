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

//! An object store whose reads are charged to a query's memory.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion_execution::memory_pool::MemoryReservation;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions, Result,
};
use parking_lot::Mutex;

/// An object store whose reads are charged to a memory reservation for as
/// long as their bytes are held.
///
/// A scan holds what it reads, such as the column chunks of a Parquet row
/// group, until it has decoded it; with many partitions that is much of a
/// query's memory. Charged, it counts against the query's limit, and a read
/// the memory pool cannot admit fails the query rather than the process.
#[derive(Debug)]
pub struct ChargedObjectStore {
    inner: Arc<dyn ObjectStore>,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl ChargedObjectStore {
    /// Reads from `inner`, charged to `reservation`.
    pub fn new(inner: Arc<dyn ObjectStore>, reservation: MemoryReservation) -> Self {
        Self {
            inner,
            reservation: Arc::new(Mutex::new(reservation)),
        }
    }

    /// `bytes`, charged until the last slice of them is dropped.
    #[expect(clippy::result_large_err, reason = "the object store's error type")]
    fn charge(
        reservation: &Arc<Mutex<MemoryReservation>>,
        bytes: Bytes,
    ) -> Result<Bytes> {
        let size = bytes.len();
        if size == 0 {
            return Ok(bytes);
        }
        reservation
            .lock()
            .try_grow(size)
            .map_err(|e| object_store::Error::Generic {
                store: "memory",
                source: Box::new(e),
            })?;
        Ok(Bytes::from_owner(Charged {
            bytes,
            reservation: Arc::clone(reservation),
        }))
    }
}

/// Bytes read, whose charge is released when they are dropped.
struct Charged {
    bytes: Bytes,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl AsRef<[u8]> for Charged {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Charged {
    fn drop(&mut self) {
        self.reservation.lock().shrink(self.bytes.len());
    }
}

impl fmt::Display for ChargedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Charged({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for ChargedObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    #[expect(clippy::result_large_err, reason = "the object store's error type")]
    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        let result = self.inner.get_opts(location, options).await?;
        let GetResult {
            payload,
            meta,
            range,
            attributes,
            extensions,
        } = result;
        let payload = match payload {
            GetResultPayload::Stream(stream) => {
                let reservation = Arc::clone(&self.reservation);
                GetResultPayload::Stream(
                    stream
                        .map(move |chunk| Self::charge(&reservation, chunk?))
                        .boxed(),
                )
            }
            file => file,
        };
        Ok(GetResult {
            payload,
            meta,
            range,
            attributes,
            extensions,
        })
    }

    #[expect(clippy::result_large_err, reason = "the object store's error type")]
    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.inner
            .get_ranges(location, ranges)
            .await?
            .into_iter()
            .map(|bytes| Self::charge(&self.reservation, bytes))
            .collect()
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;

    async fn store(pool: &Arc<dyn MemoryPool>) -> ChargedObjectStore {
        let inner = Arc::new(InMemory::new());
        inner
            .put(&Path::from("f"), Bytes::from(vec![7u8; 1000]).into())
            .await
            .unwrap();
        let reservation = MemoryConsumer::new("scan").register(pool);
        ChargedObjectStore::new(inner, reservation)
    }

    #[tokio::test]
    async fn reads_are_charged_while_their_bytes_are_held() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(500));
        let store = store(&pool).await;
        let path = Path::from("f");
        let ranges = store.get_ranges(&path, &[0..100, 200..300]).await.unwrap();
        assert_eq!(pool.reserved(), 200);
        let slice = ranges[0].slice(10..20);
        drop(ranges);
        // A slice keeps its read charged.
        assert_eq!(pool.reserved(), 100);
        drop(slice);
        assert_eq!(pool.reserved(), 0);
        let range = store.get_range(&path, 0..300).await.unwrap();
        assert_eq!((range.len(), pool.reserved()), (300, 300));
        drop(range);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn a_read_the_pool_cannot_admit_fails() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(500));
        let store = store(&pool).await;
        let error = store
            .get_ranges(&Path::from("f"), std::slice::from_ref(&(0..600)))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Resources exhausted"), "{error}");
        assert_eq!(pool.reserved(), 0);
    }
}
