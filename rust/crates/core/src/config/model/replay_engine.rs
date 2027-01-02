// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection of the replay engine (`replay_engine`, CLI `--replay-engine`).
//!
//! Two native engines execute recorded traces:
//!
//! - `trajectory` is trajectory replay: each lane enters a recorded session
//!   tree at a point in time, primes its history, replays and recycles (the
//!   agentic replay engine). It is the AgentX reconstruction lowered by
//!   `lower_legacy_agentic` for `weka_trace`, or the `dag_jsonl` agentic
//!   lowering, and driven by the agentic replay driver.
//! - `graph` is the graph engine: the dataset compiled to one graph plan.
//!
//! The replay engine is not the workload kind: both engines consume graph
//! inputs, and the trajectory engine executes on the `scheduled` workload
//! runtime. This module owns the selector grammar and the single defaulting
//! rule every consumer resolves through, [`ReplayEngine::resolve_for_run`].

/// The two supported replay engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayEngine {
    /// Trajectory replay: each lane enters a recorded session tree at a point
    /// in time, primes its history, replays and recycles (the agentic replay
    /// engine). Default for `weka_trace` and for an agentic `dag_jsonl` run.
    Trajectory,
    /// The graph engine: the dataset compiled to one graph plan. Default for
    /// every other graph input format.
    Graph,
}

impl ReplayEngine {
    /// Parse an explicit selector. Accepts exactly `trajectory` and `graph`,
    /// case-insensitively and ignoring surrounding whitespace. Returns
    /// `Ok(None)` when the selector is unset or blank.
    pub fn parse(flag: Option<&str>) -> Result<Option<Self>, String> {
        match flag
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") => Ok(None),
            Some("trajectory") => Ok(Some(Self::Trajectory)),
            Some("graph") => Ok(Some(Self::Graph)),
            Some(other) => Err(format!(
                "unknown replay engine {other:?}; expected 'trajectory' or 'graph'"
            )),
        }
    }

    /// Resolve the engine for a whole run.
    ///
    /// An explicit selector always wins; unsupported explicit pairings (for
    /// example `trajectory` with an authored profiling `fixed_schedule`) are
    /// refused by the static-admission and lowering guards rather than
    /// silently rerouted. When unset:
    ///
    /// - `weka_trace` resolves to [`Self::Trajectory`], except that an
    ///   authored profiling `fixed_schedule` resolves to [`Self::Graph`]: the
    ///   trajectory engine lowers to agentic lanes and cannot reproduce a
    ///   recorded per-request schedule.
    /// - `dag_jsonl` resolves to [`Self::Trajectory`] when
    ///   `authored_agentic_timing` (a phase carries `timing_mode: agentic_replay`,
    ///   authored or stamped by planning from a scenario lock), and to
    ///   [`Self::Graph`] otherwise.
    ///   This is the single seam for the `dag_jsonl` trajectory lowering
    ///   (agentic replay of the authored session trees).
    /// - Every other format resolves to [`Self::Graph`].
    pub fn resolve_for_run(
        format: Option<&str>,
        flag: Option<&str>,
        has_profiling_fixed_schedule: bool,
        authored_agentic_timing: bool,
    ) -> Result<Self, String> {
        if let Some(explicit) = Self::parse(flag)? {
            return Ok(explicit);
        }
        Ok(match format {
            Some("weka_trace") if !has_profiling_fixed_schedule => Self::Trajectory,
            Some("dag_jsonl") if authored_agentic_timing => Self::Trajectory,
            _ => Self::Graph,
        })
    }

    /// The canonical selector spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trajectory => "trajectory",
            Self::Graph => "graph",
        }
    }

    /// Whether the selected engine is the trajectory replay engine.
    pub fn is_trajectory(self) -> bool {
        matches!(self, Self::Trajectory)
    }
}

#[cfg(test)]
mod tests {
    use super::ReplayEngine;

    #[test]
    fn parse_accepts_exactly_trajectory_and_graph() {
        for flag in [None, Some(""), Some("  ")] {
            assert_eq!(ReplayEngine::parse(flag).unwrap(), None);
        }
        for flag in ["trajectory", "Trajectory", " TRAJECTORY "] {
            assert_eq!(
                ReplayEngine::parse(Some(flag)).unwrap(),
                Some(ReplayEngine::Trajectory)
            );
        }
        for flag in ["graph", "Graph", " graph "] {
            assert_eq!(
                ReplayEngine::parse(Some(flag)).unwrap(),
                Some(ReplayEngine::Graph)
            );
        }
        for unsupported in ["auto", "unknown"] {
            assert!(
                ReplayEngine::parse(Some(unsupported)).is_err(),
                "{unsupported}"
            );
        }
    }

    #[test]
    fn weka_defaults_to_trajectory_and_other_formats_to_graph() {
        for flag in [None, Some(""), Some("  ")] {
            assert_eq!(
                ReplayEngine::resolve_for_run(Some("weka_trace"), flag, false, false).unwrap(),
                ReplayEngine::Trajectory
            );
            for format in [
                None,
                Some("dag_jsonl"),
                Some("agent_recording"),
                Some("dynamo_trace"),
                Some("aiperf_trace"),
            ] {
                assert_eq!(
                    ReplayEngine::resolve_for_run(format, flag, false, false).unwrap(),
                    ReplayEngine::Graph,
                    "{format:?}"
                );
            }
        }
        for format in [None, Some("weka_trace"), Some("dag_jsonl")] {
            assert!(ReplayEngine::resolve_for_run(format, Some("unknown"), false, false).is_err());
        }
    }

    #[test]
    fn an_unset_selector_routes_a_fixed_schedule_weka_run_to_graph() {
        // The trajectory engine cannot honor an authored fixed
        // schedule, so the default for a fixed-schedule WEKA run is graph.
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("weka_trace"), None, true, false).unwrap(),
            ReplayEngine::Graph
        );
        // Explicit trajectory stays trajectory so the fail-closed guard
        // refuses it.
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("weka_trace"), Some("trajectory"), true, false)
                .unwrap(),
            ReplayEngine::Trajectory
        );
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("weka_trace"), Some("graph"), false, false).unwrap(),
            ReplayEngine::Graph
        );
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("dag_jsonl"), None, true, false).unwrap(),
            ReplayEngine::Graph
        );
    }

    #[test]
    fn dag_jsonl_with_agentic_timing_defaults_to_trajectory_and_graph_stays_selectable() {
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("dag_jsonl"), None, false, true).unwrap(),
            ReplayEngine::Trajectory
        );
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("dag_jsonl"), Some("graph"), false, true).unwrap(),
            ReplayEngine::Graph
        );
        // Agentic timing alone does not reroute other graph formats.
        for format in [Some("agent_recording"), Some("dynamo_trace"), None] {
            assert_eq!(
                ReplayEngine::resolve_for_run(format, None, false, true).unwrap(),
                ReplayEngine::Graph
            );
        }
        // Agentic timing does not change the WEKA default.
        assert_eq!(
            ReplayEngine::resolve_for_run(Some("weka_trace"), None, false, true).unwrap(),
            ReplayEngine::Trajectory
        );
    }
}
