// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Extended-warmup handoff payload.
//!
//! Warmup builds one [`GraphWarmupHandoff`] after every credit return lands.
//! Profiling consumes it once and resumes each lane at its recorded frontier.
//!
//! The handoff carries each live instance's replay origin, template identity and
//! executed-node frontier. Profiling retains the full next-turn offset from that
//! origin; warmup return times and elapsed drain time are not timing inputs.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One lane's live-at-drain execution state.
///
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LaneHandoff {
    /// Template trace id the lane was mid-flight on at drain (may differ from
    /// the lane's pass-0 template when pressure warmup recycled the lane).
    pub template_trace_id: String,
    /// Zero-based occurrence of `template_trace_id` in the full pre-split
    /// corpus.
    pub template_occurrence: u64,
    /// The live pressure instance id at drain (e.g. `t-1#0.p2`). The profiling
    /// resume reuses it verbatim as the resumed instance's trace id. Unless
    /// `request_identity` names a continued session, it is also the wire
    /// identity, so the per-instance cache-bust marker is continuous across
    /// the handoff and the KV built during pressure transfers instead of
    /// cold-prefilling behind a fresh `.0` marker.
    pub instance_id: String,
    /// Wire request identity of the session the live instance continued (a
    /// quota lane's post-`t*` remainder continues its primer's session), when
    /// it differs from `instance_id`. The profiling resume carries it as
    /// `GraphTraceProgram::request_identity`, so the marker and correlation id
    /// stay continuous with the primer across the handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_identity: Option<String>,
    /// The instance's t* (lane-salted plan for the pressure pass-0 instance;
    /// `0.0` for recycled full-replay instances). Pre-t* nodes are warmup
    /// history and are dropped by the frontier chop alongside the executed set.
    pub t_star_us: f64,
    /// Node ids of the live instance that dispatched AND returned during
    /// warmup/pressure -- the server holds their KV; profiling must not refire.
    pub executed_node_ids: BTreeSet<String>,
}

/// The full warmup -> profiling handoff, one entry per live lane.
///
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphWarmupHandoff {
    /// Lanes live at drain, keyed by lane index. Lanes absent here (template
    /// completed exactly at drain, or lane index beyond the pressure lane
    /// count) resume the normal pass-0 t* path in profiling.
    pub lanes: BTreeMap<u64, LaneHandoff>,
    /// Next corpus draw index after pressure warmup's last recycle draw.
    /// Profiling's BOUNDED recycle loop continues the wrap from here so freed
    /// lanes don't re-serve templates pressure warmup just replayed. One
    /// sampler is shared across pressure, handoff, and profiling draws. Single-
    /// pass profiling (no stop conditions) deliberately ignores it -- full-corpus
    /// coverage takes precedence over cursor continuity there.
    pub corpus_cursor: u64,
    /// Number of pressure lanes (`0..K-1`) the warmup ran. A lane below this
    /// count with NO entry in `lanes` completed at drain: profiling must
    /// fresh-start it (next cursor template, full `t*=0` replay) instead of
    /// re-running a t* resume pressure warmup already executed.
    pub pressure_lane_count: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> GraphWarmupHandoff {
        let lane0 = LaneHandoff {
            template_trace_id: "t-1".to_string(),
            template_occurrence: 0,
            instance_id: "t-1#0.p2".to_string(),
            request_identity: None,
            t_star_us: 1234.5,
            executed_node_ids: BTreeSet::from(["n0".to_string(), "n1".to_string()]),
        };
        let lane3 = LaneHandoff {
            template_trace_id: "t-7".to_string(),
            template_occurrence: 0,
            instance_id: "t-7#0.p0".to_string(),
            request_identity: None,
            t_star_us: 0.0,
            executed_node_ids: BTreeSet::new(),
        };
        GraphWarmupHandoff {
            lanes: BTreeMap::from([(0u64, lane0), (3u64, lane3)]),
            corpus_cursor: 42,
            pressure_lane_count: 4,
        }
    }

    #[test]
    fn field_values_are_carried() {
        let h = sample();
        assert_eq!(h.lanes.len(), 2);
        assert_eq!(h.corpus_cursor, 42);
        assert_eq!(h.pressure_lane_count, 4);

        let lane0 = &h.lanes[&0];
        assert_eq!(lane0.template_trace_id, "t-1");
        assert_eq!(lane0.instance_id, "t-1#0.p2");
        assert_eq!(lane0.t_star_us, 1234.5);
        assert!(lane0.executed_node_ids.contains("n0"));

        // Lane index is load-bearing: lane 3 exists, lanes 1 and 2 (below
        // pressure_lane_count with no entry) are the "completed at drain" case.
        assert!(!h.lanes.contains_key(&1));
        assert!(h.lanes.contains_key(&3));
    }

    #[test]
    fn serde_round_trips() {
        let h = sample();
        let json = serde_json::to_string(&h).expect("serialize");
        let back: GraphWarmupHandoff = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(h, back);
    }

    #[test]
    fn lane_handoff_requires_the_template_occurrence() {
        let mut json = serde_json::to_value(sample()).expect("serialize");
        json["lanes"]["0"]
            .as_object_mut()
            .expect("lane object")
            .remove("template_occurrence");
        let error = serde_json::from_value::<GraphWarmupHandoff>(json)
            .expect_err("a missing occurrence must not default to the first matching trace id");
        assert!(
            error.to_string().contains("template_occurrence"),
            "the error must name the missing field: {error}"
        );
    }

    #[test]
    fn default_constructs_empty() {
        let h = GraphWarmupHandoff::default();
        assert!(h.lanes.is_empty());
        assert_eq!(h.corpus_cursor, 0);
        assert_eq!(h.pressure_lane_count, 0);
    }
}
