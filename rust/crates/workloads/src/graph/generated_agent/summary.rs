// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The plan summary.
//!
//! This is a pure planner function, so it ships with the planner rather than
//! with the CLI. Its serialized form is byte-equal to the oracle's
//! `plan-summary.json`, which fixes every field name and number format.
//!
//! Every type here therefore mirrors the oracle's scenario summary field for
//! field, including the oracle's own percentile rule
//! (`mean`, `p50`, `p90`, `p99`, `max`, nearest rank). The frozen AIPerf names
//! that differ from the oracle's JSON keys are kept on the Rust side and
//! renamed on the wire, so the Rust API stays stable while the artifact stays
//! byte-exact.

use std::collections::HashSet;

use serde::Serialize;

use crate::graph::generated_agent::error::Result;
use crate::graph::generated_agent::plan::TreePlanner;
use crate::graph::generated_agent::profile::{RateUnit, ResolvedLoad};

/// How many trees the summary samples.
pub const SUMMARY_SAMPLE_TREES: usize = 1_000;

/// A five-number summary plus the mean, using the oracle's nearest-rank rule.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Stat {
    /// Arithmetic mean.
    pub mean: f64,
    /// Median.
    pub p50: f64,
    /// 90th percentile.
    pub p90: f64,
    /// 99th percentile.
    pub p99: f64,
    /// Largest sample.
    pub max: f64,
}

impl Stat {
    /// Summarizes `values`, or the zero summary when there are none.
    fn of(mut values: Vec<f64>) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        values.sort_by(f64::total_cmp);
        let rank = |quantile: f64| {
            crate::graph::generated_agent::contracts::nearest_rank(&values, quantile)
        };
        Self {
            mean: values.iter().sum::<f64>() / values.len() as f64,
            p50: rank(0.50),
            p90: rank(0.90),
            p99: rank(0.99),
            // `values` is non-empty, so the last element exists.
            max: values.last().copied().unwrap_or_default(),
        }
    }
}

/// Per-tree statistics from the sampled trees.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TreeStats {
    /// Requests per tree.
    pub requests: Stat,
    /// Protocol sessions per tree.
    #[serde(rename = "protocol_sessions")]
    pub sessions: Stat,
    /// Compaction operations per tree.
    pub compaction_operations: Stat,
    /// Planned tool, think, spawn and join delays in the root session, in
    /// seconds. A session lasts this long plus the model time of its requests.
    pub root_session_client_delay_s: Stat,
}

/// Per-request token statistics.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RequestStats {
    /// Planned input length.
    pub input_tokens: Stat,
    /// Planned output budget.
    pub output_tokens: Stat,
    /// The ideal prefix-cache hit rate under unlimited cache and ideal routing.
    pub ideal_prefix_hit_rate: f64,
}

/// Expected totals across the whole run.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Totals {
    /// Expected requests.
    pub requests: f64,
    /// Expected sessions.
    ///
    /// The oracle's `expected_totals` has no such key, so it is computed for
    /// callers but never serialized.
    #[serde(skip)]
    pub sessions: f64,
    /// Expected input tokens.
    pub input_tokens: f64,
    /// Expected output tokens.
    pub output_tokens: f64,
}

/// One arrival bucket's configured and expected rate.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ArrivalBucket {
    /// The bucket's start offset in minutes.
    pub start_minute: f64,
    /// The configured rate, in the schedule's own unit.
    pub configured_rate: f64,
    /// The session rate after converting request rates.
    pub sessions_per_minute: f64,
    /// How many sampled trees start in this bucket.
    pub sampled_sessions: usize,
    /// Sessions started in the bucket times mean requests per tree.
    pub expected_requests_per_second: f64,
}

/// The arrival schedule's per-bucket rates.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ArrivalSummary {
    /// The length of one bucket.
    pub bucket_minutes: f64,
    /// Mean requests per tree used to turn request rates into session rates.
    pub calibration_requests_per_tree: Option<f64>,
    /// One entry per bucket.
    pub buckets: Vec<ArrivalBucket>,
}

/// The plan summary, byte-equal to the oracle's `plan-summary.json`.
///
/// The fields are declared in the oracle's own order. A derived `Serialize`
/// emits struct fields in declaration order, and serde_json writes each key as
/// it is called, so this order is the artifact's order. `preserve_order` is
/// irrelevant here: it only changes `serde_json::Map`'s backing, and no `Map`
/// is built on this path.
#[derive(Debug, Clone, Serialize)]
pub struct PlanSummary {
    /// The resolved profile's digest.
    pub profile_digest_sha256: String,
    /// The resolved load.
    pub load: ResolvedLoad,
    /// Top-level session trees; absent for streams that run until a duration.
    pub top_level_sessions: Option<usize>,
    /// Arrival schedule or stream duration.
    pub duration_minutes: Option<f64>,
    /// How many trees were sampled.
    pub sampled_trees: usize,
    /// Per-tree statistics.
    #[serde(rename = "per_tree")]
    pub trees: TreeStats,
    /// Per-request token statistics.
    #[serde(rename = "per_request")]
    pub requests: RequestStats,
    /// Totals over every tree, extrapolated from the sample; absent for
    /// streams that run until a duration.
    #[serde(rename = "expected_totals")]
    pub totals: Option<Totals>,
    /// The arrival schedule, when the load is an arrival schedule.
    pub arrivals: Option<ArrivalSummary>,
}

impl Default for PlanSummary {
    /// The empty summary, used as a placeholder before sampling.
    ///
    /// `ResolvedLoad` has no `Default` of its own (an unresolved load is not a
    /// meaningful value), so the default load is the same zero-delay stream set
    /// the resolved-config defaults use.
    fn default() -> Self {
        Self {
            profile_digest_sha256: String::new(),
            load: ResolvedLoad::streams(16, 8),
            top_level_sessions: None,
            duration_minutes: None,
            sampled_trees: 0,
            trees: TreeStats::default(),
            requests: RequestStats::default(),
            totals: None,
            arrivals: None,
        }
    }
}

impl PlanSummary {
    /// Samples the plan and summarizes it.
    pub fn sample(planner: &TreePlanner) -> Result<Self> {
        let config = planner.config();
        let tree_count = planner.tree_count();
        let sampled = tree_count.map_or(SUMMARY_SAMPLE_TREES, |count| {
            count.min(SUMMARY_SAMPLE_TREES)
        });
        let mut requests = Vec::with_capacity(sampled);
        let mut sessions = Vec::with_capacity(sampled);
        let mut compactions = Vec::with_capacity(sampled);
        let mut client_delay = Vec::with_capacity(sampled);
        let mut input_tokens = Vec::new();
        let mut output_tokens = Vec::new();
        let (mut reused, mut total_input) = (0_u64, 0_u64);
        let shared: HashSet<u64> = prefix_chain(planner.shared_prefix()).into_iter().collect();
        for index in 0..sampled {
            let tree = planner.plan_tree(index)?;
            requests.push(tree.nodes.len() as f64);
            sessions.push(tree.sessions.len() as f64);
            compactions.push(tree.compaction_operations.len() as f64);
            client_delay.push(root_client_delay_ms(&tree) as f64 / 1000.0);
            let mut seen = shared.clone();
            for node in &tree.nodes {
                let request = &node.request;
                input_tokens.push(request.input_tokens as f64);
                output_tokens.push(f64::from(request.output_tokens));
                let chain = prefix_chain(&request.input_sequence_hashes);
                let hits = chain.iter().take_while(|hash| seen.contains(*hash)).count();
                seen.extend(chain);
                let hit_tokens = (hits * config.block_size).min(request.input_tokens);
                reused += hit_tokens as u64;
                total_input += request.input_tokens as u64;
            }
        }
        let per_tree = TreeStats {
            requests: Stat::of(requests),
            sessions: Stat::of(sessions),
            compaction_operations: Stat::of(compactions),
            root_session_client_delay_s: Stat::of(client_delay),
        };
        let per_request = RequestStats {
            input_tokens: Stat::of(input_tokens),
            output_tokens: Stat::of(output_tokens),
            ideal_prefix_hit_rate: reused as f64 / total_input.max(1) as f64,
        };
        let totals = tree_count.map(|count| {
            let trees = count as f64;
            Totals {
                requests: per_tree.requests.mean * trees,
                sessions: per_tree.sessions.mean * trees,
                input_tokens: per_request.input_tokens.mean * per_tree.requests.mean * trees,
                output_tokens: per_request.output_tokens.mean * per_tree.requests.mean * trees,
            }
        });
        let arrivals = match (&config.load, planner.arrivals()) {
            (
                ResolvedLoad::Arrivals {
                    bucket_minutes,
                    rate_unit,
                    rates,
                    ..
                },
                Some(plan),
            ) => {
                let bucket_ms = bucket_minutes * 60_000.0;
                let mut counts = vec![0_usize; rates.len()];
                for start in &plan.arrival_ms {
                    let bucket = ((*start as f64 / bucket_ms) as usize).min(rates.len() - 1);
                    counts[bucket] += 1;
                }
                let buckets = rates
                    .iter()
                    .zip(&plan.sessions_per_minute)
                    .zip(counts)
                    .enumerate()
                    .map(
                        |(index, ((configured_rate, sessions_per_minute), count))| ArrivalBucket {
                            start_minute: index as f64 * bucket_minutes,
                            configured_rate: *configured_rate,
                            sessions_per_minute: *sessions_per_minute,
                            sampled_sessions: count,
                            expected_requests_per_second: count as f64 * per_tree.requests.mean
                                / (bucket_ms / 1000.0),
                        },
                    )
                    .collect();
                Some(ArrivalSummary {
                    bucket_minutes: *bucket_minutes,
                    calibration_requests_per_tree: match rate_unit {
                        RateUnit::RequestsPerSecond => plan.calibration_requests_per_tree,
                        RateUnit::SessionsPerMinute => None,
                    },
                    buckets,
                })
            }
            _ => None,
        };
        Ok(Self {
            profile_digest_sha256: planner.profile_digest_sha256().to_string(),
            load: config.load.clone(),
            top_level_sessions: tree_count,
            duration_minutes: config.load.duration_ms().map(|ms| ms as f64 / 60_000.0),
            sampled_trees: sampled,
            trees: per_tree,
            requests: per_request,
            totals,
            arrivals,
        })
    }
}

/// One hash per block that identifies the whole prefix ending at that block.
fn prefix_chain(blocks: &[u64]) -> Vec<u64> {
    let mut hash = 0x9e37_79b9_7f4a_7c15_u64;
    blocks
        .iter()
        .map(|block| {
            hash = (hash.rotate_left(17) ^ block).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash
        })
        .collect()
}

/// The root session's planned tool, think, spawn and join delays.
fn root_client_delay_ms(tree: &crate::graph::generated_agent::model::PlannedTree) -> u64 {
    let Some(root) = tree.sessions.first() else {
        return 0;
    };
    tree.nodes
        .iter()
        .skip(1)
        .filter(|node| {
            node.request
                .agent_context
                .as_ref()
                .is_some_and(|context| context.session_id == root.session_id)
        })
        .map(|node| node.delay_after_dependencies_ms)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::generated_agent::distribution::UIntDistribution;
    use crate::graph::generated_agent::profile::{Interpolation, ResolvedGeneratorConfig};

    fn config() -> ResolvedGeneratorConfig {
        let mut config = ResolvedGeneratorConfig::defaults(42);
        config.load = ResolvedLoad::streams(3, 3);
        config.turns = UIntDistribution::fixed(4);
        config.subagent_turns = UIntDistribution::fixed(2);
        config.system_prefix_tokens = UIntDistribution::fixed(64);
        config.tool_catalog_tokens = UIntDistribution::fixed(64);
        config.repository_tokens = UIntDistribution::fixed(32);
        config.session_tokens = UIntDistribution::fixed(16);
        config.user_tokens = UIntDistribution::fixed(16);
        config.output_tokens = UIntDistribution::fixed(8);
        config.context_window_tokens = 512;
        config.compaction_trigger_fraction = 0.75;
        config.max_nodes = 500;
        config.max_sessions = 100;
        config.max_total_input_tokens = 1_000_000;
        config
    }

    /// The keys of the JSON object that begins at `start`, in serializer order.
    ///
    /// `serde_json::to_value` re-keys every object through a `Map`, so it
    /// cannot show the order the serializer wrote. The order is read from the
    /// serialized text instead.
    fn object_keys(json: &str, start: usize) -> Vec<String> {
        let bytes = json.as_bytes();
        let mut keys = Vec::new();
        let mut depth = 0_usize;
        let mut index = start;
        while index < bytes.len() {
            match bytes[index] {
                b'"' => {
                    let mut end = index + 1;
                    let mut escaped = false;
                    let mut text = String::new();
                    while end < bytes.len() {
                        let byte = bytes[end];
                        if escaped {
                            text.push(byte as char);
                            escaped = false;
                        } else if byte == b'\\' {
                            escaped = true;
                        } else if byte == b'"' {
                            break;
                        } else {
                            text.push(byte as char);
                        }
                        end += 1;
                    }
                    let mut after = end + 1;
                    while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                        after += 1;
                    }
                    if depth == 1 && bytes.get(after) == Some(&b':') {
                        keys.push(text);
                    }
                    index = end + 1;
                }
                b'{' | b'[' => {
                    depth += 1;
                    index += 1;
                }
                b'}' | b']' => {
                    depth -= 1;
                    index += 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => index += 1,
            }
        }
        keys
    }

    #[test]
    fn the_summary_serializes_the_oracle_key_set_in_order() {
        // The oracle writes the struct itself (`serde_json::to_writer_pretty`),
        // so the artifact's key order is the declaration order at every level.
        // `preserve_order` is irrelevant: it only changes `serde_json::Map`'s
        // backing, and a derived struct never builds a `Map`.
        let planner = TreePlanner::new(config()).unwrap();
        let summary = PlanSummary::sample(&planner).unwrap();
        let json = serde_json::to_string(&summary).unwrap();
        assert_eq!(
            object_keys(&json, json.find('{').unwrap()),
            [
                "profile_digest_sha256",
                "load",
                "top_level_sessions",
                "duration_minutes",
                "sampled_trees",
                "per_tree",
                "per_request",
                "expected_totals",
                "arrivals",
            ]
        );
        let nested = |key: &str| {
            let at = json.find(&format!("\"{key}\":")).unwrap();
            object_keys(&json, at + json[at..].find('{').unwrap())
        };
        assert_eq!(
            nested("per_tree"),
            [
                "requests",
                "protocol_sessions",
                "compaction_operations",
                "root_session_client_delay_s",
            ]
        );
        assert_eq!(
            nested("per_request"),
            ["input_tokens", "output_tokens", "ideal_prefix_hit_rate"]
        );
        assert_eq!(nested("input_tokens"), ["mean", "p50", "p90", "p99", "max"]);
        assert_eq!(
            nested("expected_totals"),
            ["requests", "input_tokens", "output_tokens"]
        );
        assert_eq!(
            nested("load"),
            [
                "kind",
                "num_sessions",
                "concurrent_sessions",
                "startup_interval_ms",
                "restart_delay_ms",
                "duration_minutes",
            ]
        );
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["sampled_trees"], 3);
        assert_eq!(value["top_level_sessions"], 3);
        assert_eq!(value["duration_minutes"], serde_json::Value::Null);
        assert_eq!(value["arrivals"], serde_json::Value::Null);
    }

    #[test]
    fn the_summary_reports_the_sampled_statistics() {
        let planner = TreePlanner::new(config()).unwrap();
        let summary = PlanSummary::sample(&planner).unwrap();
        assert_eq!(summary.profile_digest_sha256.len(), 64);
        assert!(
            summary
                .profile_digest_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        );
        assert!(summary.trees.requests.mean > 0.0);
        assert!(summary.trees.requests.max >= summary.trees.requests.p50);
        assert!(summary.requests.input_tokens.mean > 0.0);
        assert!((0.0..=1.0).contains(&summary.requests.ideal_prefix_hit_rate));
        let totals = summary.totals.as_ref().unwrap();
        assert!(totals.requests > 0.0);
        assert!(totals.input_tokens > 0.0);
        assert!(totals.output_tokens > 0.0);
        assert_eq!(summary.load, ResolvedLoad::streams(3, 3));
    }

    #[test]
    fn the_summary_is_deterministic() {
        let first = PlanSummary::sample(&TreePlanner::new(config()).unwrap()).unwrap();
        let second = PlanSummary::sample(&TreePlanner::new(config()).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&first).unwrap(),
            serde_json::to_value(&second).unwrap()
        );
    }

    #[test]
    fn an_arrival_schedule_reports_every_bucket() {
        let mut config = config();
        config.load = ResolvedLoad::Arrivals {
            bucket_minutes: 1.0,
            rate_unit: RateUnit::SessionsPerMinute,
            rates: vec![60.0, 120.0],
            interpolation: Interpolation::Step,
        };
        let planner = TreePlanner::new(config).unwrap();
        let summary = PlanSummary::sample(&planner).unwrap();
        assert_eq!(summary.top_level_sessions, planner.tree_count());
        assert_eq!(summary.duration_minutes, Some(2.0));
        let arrivals = summary.arrivals.as_ref().unwrap();
        assert_eq!(arrivals.bucket_minutes, 1.0);
        assert_eq!(arrivals.calibration_requests_per_tree, None);
        assert_eq!(arrivals.buckets.len(), 2);
        assert_eq!(arrivals.buckets[0].configured_rate, 60.0);
        assert_eq!(arrivals.buckets[1].configured_rate, 120.0);
        assert_eq!(arrivals.buckets[0].start_minute, 0.0);
        assert_eq!(arrivals.buckets[1].start_minute, 1.0);
        assert!(arrivals.buckets[1].sampled_sessions > arrivals.buckets[0].sampled_sessions);
        assert!(
            arrivals
                .buckets
                .iter()
                .all(|bucket| bucket.expected_requests_per_second > 0.0)
        );
    }

    #[test]
    fn request_rate_schedules_report_their_calibration() {
        let mut config = config();
        config.load = ResolvedLoad::Arrivals {
            bucket_minutes: 1.0,
            rate_unit: RateUnit::RequestsPerSecond,
            rates: vec![20.0],
            interpolation: Interpolation::Step,
        };
        let planner = TreePlanner::new(config).unwrap();
        let summary = PlanSummary::sample(&planner).unwrap();
        let arrivals = summary.arrivals.as_ref().unwrap();
        assert_eq!(
            arrivals.calibration_requests_per_tree,
            planner.arrivals().unwrap().calibration_requests_per_tree
        );
        assert!(arrivals.calibration_requests_per_tree.unwrap() >= 1.0);
    }

    #[test]
    fn a_duration_bounded_stream_has_no_expected_totals() {
        let mut config = config();
        config.load = ResolvedLoad::Streams {
            num_sessions: None,
            concurrent_sessions: 2,
            startup_interval_ms: 0,
            restart_delay_ms: UIntDistribution::fixed(0),
            duration_minutes: Some(5.0),
        };
        let planner = TreePlanner::new(config).unwrap();
        let summary = PlanSummary::sample(&planner).unwrap();
        assert_eq!(summary.top_level_sessions, None);
        assert_eq!(summary.duration_minutes, Some(5.0));
        assert!(summary.totals.is_none());
        let value = serde_json::to_value(&summary).unwrap();
        assert_eq!(value["expected_totals"], serde_json::Value::Null);
        assert_eq!(value["top_level_sessions"], serde_json::Value::Null);
    }
}
