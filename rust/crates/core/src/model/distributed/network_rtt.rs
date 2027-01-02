// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host pooling of measured worker-group network RTTs.
//!
//! Each worker group resolves its own network RTT. When several groups run on
//! one host they measure the same network path, so their independent probe
//! means differ only by noise. A group whose RTT came from active probes ships
//! a `ProbeRttSummary` alongside it; the controller pools every summarized
//! group on one host into a single RTT with `pool_network_rtt_by_host`,
//! weighting by probe sample rather than averaging the per-group means.
//!
//! A fixed configured RTT and the test-only RTT override ship no summary and
//! are never pooled.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Longest accepted [`ProbeRttSummary::host`], in bytes (the POSIX host name
/// limit).
pub const MAX_PROBE_HOST_BYTES: usize = 255;

/// The successful probe RTTs behind one worker group's measured network RTT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeRttSummary {
    /// Name of the host that ran the probes. Groups sharing it are pooled. It
    /// is used for pooling and debug logging only and never exported.
    pub host: String,
    /// Sum of every successful probe RTT (ns).
    pub sum_ns: f64,
    /// Number of successful probes.
    pub count: u64,
}

impl ProbeRttSummary {
    /// Whether the summary can be pooled: a non-empty host of at most
    /// [`MAX_PROBE_HOST_BYTES`], a finite positive sum, and a positive count.
    pub fn is_valid(&self) -> bool {
        !self.host.is_empty()
            && self.host.len() <= MAX_PROBE_HOST_BYTES
            && self.sum_ns.is_finite()
            && self.sum_ns > 0.0
            && self.count > 0
    }
}

/// One worker group's shipped network RTT, the input to
/// [`pool_network_rtt_by_host`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkerGroupRttInput<'a> {
    /// The RTT (ns) the worker group resolved for itself.
    pub rtt_ns: f64,
    /// The probe samples behind `rtt_ns`, present only when it was measured.
    pub probe_summary: Option<&'a ProbeRttSummary>,
}

/// The effective RTT of every worker group after host pooling.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PooledNetworkRtt {
    /// Effective RTT (ns) per worker group, for every input group.
    pub rtt_ns_by_worker_group: BTreeMap<u32, f64>,
    /// Worker groups (ascending) sharing one pooled RTT, per host with at
    /// least two summarized groups.
    pub pooled_worker_groups_by_host: BTreeMap<String, Vec<u32>>,
}

/// Pools measured RTTs by host.
///
/// Every host with at least two worker groups carrying a valid
/// [`ProbeRttSummary`] gives each of those groups the host's pooled RTT:
/// `sum(sum_ns) / sum(count)` over its groups. Any other group, including a
/// lone summarized group on its host, keeps its shipped RTT, so pooling never
/// changes a group that has nothing to pool with. Iteration follows the
/// ascending worker-group order of `groups`, so the result is deterministic.
pub fn pool_network_rtt_by_host(
    groups: &BTreeMap<u32, WorkerGroupRttInput<'_>>,
) -> PooledNetworkRtt {
    let mut groups_by_host: BTreeMap<&str, Vec<(u32, &ProbeRttSummary)>> = BTreeMap::new();
    for (worker_group_id, input) in groups {
        if let Some(summary) = input.probe_summary.filter(|summary| summary.is_valid()) {
            groups_by_host
                .entry(summary.host.as_str())
                .or_default()
                .push((*worker_group_id, summary));
        }
    }
    let mut pooled = PooledNetworkRtt {
        rtt_ns_by_worker_group: groups
            .iter()
            .map(|(worker_group_id, input)| (*worker_group_id, input.rtt_ns))
            .collect(),
        pooled_worker_groups_by_host: BTreeMap::new(),
    };
    for (host, members) in groups_by_host {
        if members.len() < 2 {
            continue;
        }
        let (sum_ns, count) = members
            .iter()
            .fold((0.0, 0u64), |(sum, count), (_, summary)| {
                (sum + summary.sum_ns, count.saturating_add(summary.count))
            });
        let rtt_ns = sum_ns / count as f64;
        for (worker_group_id, _) in &members {
            pooled
                .rtt_ns_by_worker_group
                .insert(*worker_group_id, rtt_ns);
        }
        pooled.pooled_worker_groups_by_host.insert(
            host.to_string(),
            members
                .iter()
                .map(|(worker_group_id, _)| *worker_group_id)
                .collect(),
        );
    }
    pooled
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(host: &str, sum_ms: f64, count: u64) -> ProbeRttSummary {
        ProbeRttSummary {
            host: host.to_string(),
            sum_ns: sum_ms * 1.0e6,
            count,
        }
    }

    fn input(rtt_ms: f64, probe_summary: Option<&ProbeRttSummary>) -> WorkerGroupRttInput<'_> {
        WorkerGroupRttInput {
            rtt_ns: rtt_ms * 1.0e6,
            probe_summary,
        }
    }

    #[test]
    fn one_host_pools_by_probe_sample_not_by_group_mean() {
        // Group means are 10 ms and 13.33 ms; the mean of means would be 11.67 ms.
        let a0 = summary("a", 10.0, 1);
        let a1 = summary("a", 40.0, 3);
        let groups = BTreeMap::from([
            (0, input(10.0, Some(&a0))),
            (1, input(40.0 / 3.0, Some(&a1))),
        ]);
        let pooled = pool_network_rtt_by_host(&groups);
        assert_eq!(
            pooled.rtt_ns_by_worker_group,
            BTreeMap::from([(0, 12.5e6), (1, 12.5e6)])
        );
        assert_eq!(
            pooled.pooled_worker_groups_by_host,
            BTreeMap::from([("a".to_string(), vec![0, 1])])
        );
    }

    #[test]
    fn hosts_pool_separately_and_unsummarized_groups_keep_their_rtt() {
        let a0 = summary("a", 2.0, 2);
        let b1 = summary("b", 30.0, 1);
        let a2 = summary("a", 4.0, 2);
        let b3 = summary("b", 50.0, 1);
        let groups = BTreeMap::from([
            (0, input(1.0, Some(&a0))),
            (1, input(30.0, Some(&b1))),
            (2, input(2.0, Some(&a2))),
            (3, input(50.0, Some(&b3))),
            // A fixed or overridden RTT: no summary, never pooled.
            (4, input(7.0, None)),
        ]);
        let pooled = pool_network_rtt_by_host(&groups);
        assert_eq!(
            pooled.rtt_ns_by_worker_group,
            BTreeMap::from([(0, 1.5e6), (1, 40.0e6), (2, 1.5e6), (3, 40.0e6), (4, 7.0e6)])
        );
        assert_eq!(
            pooled.pooled_worker_groups_by_host,
            BTreeMap::from([("a".to_string(), vec![0, 2]), ("b".to_string(), vec![1, 3])])
        );
    }

    #[test]
    fn a_lone_or_invalid_summary_leaves_the_shipped_rtt_unchanged() {
        let lone = summary("a", 30.0, 3);
        let invalid = summary("a", f64::NAN, 3);
        let groups = BTreeMap::from([
            (0, input(10.0, Some(&lone))),
            (1, input(99.0, Some(&invalid))),
        ]);
        let pooled = pool_network_rtt_by_host(&groups);
        assert_eq!(
            pooled.rtt_ns_by_worker_group,
            BTreeMap::from([(0, 10.0e6), (1, 99.0e6)])
        );
        assert!(pooled.pooled_worker_groups_by_host.is_empty());
        assert!(
            pool_network_rtt_by_host(&BTreeMap::new())
                .rtt_ns_by_worker_group
                .is_empty()
        );
    }

    #[test]
    fn summary_validity_bounds_host_sum_and_count() {
        assert!(summary("a", 1.0, 1).is_valid());
        assert!(summary(&"h".repeat(MAX_PROBE_HOST_BYTES), 1.0, 1).is_valid());
        for invalid in [
            summary("", 1.0, 1),
            summary(&"h".repeat(MAX_PROBE_HOST_BYTES + 1), 1.0, 1),
            summary("a", 0.0, 1),
            summary("a", -1.0, 1),
            summary("a", f64::NAN, 1),
            summary("a", f64::INFINITY, 1),
            summary("a", 1.0, 0),
        ] {
            assert!(!invalid.is_valid(), "{invalid:?}");
        }
    }

    #[test]
    fn summary_round_trips_over_messagepack() {
        let original = summary("node-7", 12.0, 4);
        let bytes = rmp_serde::to_vec(&original).expect("encode");
        let restored: ProbeRttSummary = rmp_serde::from_slice(&bytes).expect("decode");
        assert_eq!(restored, original);
    }
}
