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

use super::Fingerprint;
use datafusion_common::instant::Instant;
use std::time::Duration;

// Recent second requests of builds in the same logarithmic size class.
// Count third requests even when the second request declined conversion.
#[derive(Default, Debug)]
pub(super) struct Cohort(std::collections::VecDeque<(Fingerprint, bool, Instant)>);

impl Cohort {
    pub(super) fn admit(&mut self, key: Fingerprint, requests: u8, now: Instant) -> bool {
        self.0
            .retain(|x| now.saturating_duration_since(x.2) < Duration::from_secs(300));
        if requests >= 3 {
            if let Some(entry) = self.0.iter_mut().find(|x| x.0 == key) {
                entry.1 = true
            }
            return true;
        }
        let survived = self.0.iter().filter(|x| x.1).count();
        let proven = survived >= 2 && 3 * survived >= self.0.len();
        if self.0.iter().any(|entry| entry.0 == key) {
            return proven;
        }
        if self.0.len() == 32 {
            self.0.pop_front();
        }
        self.0.push_back((key, false, now));
        proven
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: u8) -> Fingerprint {
        Fingerprint::from_bytes([i; 16])
    }
    #[test]
    fn twice_only_stream_never_promotes_early_and_is_bounded() {
        let now = Instant::now();
        let mut cohort = Cohort::default();
        for i in 0..200 {
            assert!(!cohort.admit(key(i), 2, now));
        }
        assert_eq!(cohort.0.len(), 32);
    }

    #[test]
    fn repeated_access_to_one_build_is_one_vote() {
        let now = Instant::now();
        let mut cohort = Cohort::default();
        assert!(!cohort.admit(key(1), 2, now));
        for visits in 3..10 {
            assert!(cohort.admit(key(1), visits, now));
        }
        assert!(!cohort.admit(key(2), 2, now));
        assert!(cohort.admit(key(2), 3, now));
        assert!(cohort.admit(key(3), 2, now));
        assert!(!cohort.admit(key(4), 2, now + Duration::from_secs(301)));
    }

    #[test]
    fn one_use_pairs_displace_old_evidence() {
        let now = Instant::now();
        let mut cohort = Cohort::default();
        for i in 0..3 {
            cohort.admit(key(i), 2, now);
            cohort.admit(key(i), 3, now);
        }
        assert!(cohort.admit(key(4), 2, now));
        for i in 5..40 {
            cohort.admit(key(i), 2, now);
        }
        assert!(!cohort.admit(key(40), 2, now));
    }
}
