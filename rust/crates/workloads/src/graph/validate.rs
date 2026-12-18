// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Engine-owned graph validation composition.
//!
//! Pure structural and finite-timing diagnostics come from graph core. This
//! module maps them to inspection output and appends scheduler readiness.

use aiperf_core::model::graph::model::GraphRecord;
use aiperf_core::model::graph::validate::{
    GraphValidationIssue, ValidationError, validate as validate_core,
    validate_detailed as validate_core_detailed,
};

use crate::graph::inspect::{GraphInspectionIssue, GraphInspectionSeverity};
use crate::graph::scheduler::Scheduler;
use crate::graph::static_readiness::{StaticReadinessAnalysis, analyze_static_readiness};

/// Outcome of the engine readiness pass `validate_detailed` appends.
///
/// Inspection needs the analysis itself to render admission waves. Running the
/// pass a second time to get it is pure duplicated work, so the outcome is
/// returned alongside the diagnostics and one pass serves both callers. The
/// variants exist so inspection can keep reporting the exact reason the waves
/// are unavailable.
pub(crate) enum ReadinessOutcome {
    /// Structural prerequisites failed, so no readiness pass was attempted.
    Skipped,
    /// `Scheduler::new` rejected the graph.
    SchedulerRejected,
    /// The analysis could not evaluate a declared channel count.
    AnalysisFailed,
    /// The analysis ran to completion.
    Analyzed(StaticReadinessAnalysis),
}

/// Validate one graph and append engine scheduler-readiness diagnostics.
pub fn validate_detailed(graph: &GraphRecord) -> Vec<GraphInspectionIssue> {
    validate_detailed_with_readiness(graph).0
}

/// Validate one graph and return the diagnostics together with the readiness
/// outcome they were derived from.
///
/// A caller that also needs the admission waves (inspection) reads them from
/// the returned outcome instead of building a second scheduler and re-running
/// the analysis.
pub(crate) fn validate_detailed_with_readiness(
    graph: &GraphRecord,
) -> (Vec<GraphInspectionIssue>, ReadinessOutcome) {
    let core_issues = validate_core_detailed(graph);
    let prerequisites_hold = core_issues.iter().all(|issue| {
        !matches!(
            issue.code.as_str(),
            "edge-source-unknown"
                | "edge-target-unknown"
                | "channel-write-undeclared"
                | "channel-read-undeclared"
                | "node-unreachable"
                | "node-never-fireable"
        )
    });
    let readiness = if prerequisites_hold {
        match Scheduler::new(graph) {
            Err(_) => ReadinessOutcome::SchedulerRejected,
            Ok(scheduler) => match analyze_static_readiness(graph, &scheduler) {
                Err(_) => ReadinessOutcome::AnalysisFailed,
                Ok(analysis) => ReadinessOutcome::Analyzed(analysis),
            },
        }
    } else {
        ReadinessOutcome::Skipped
    };
    let mut issues = core_issues
        .into_iter()
        .map(inspect_core_issue)
        .collect::<Vec<_>>();
    if let ReadinessOutcome::Analyzed(analysis) = &readiness
        && !analysis.blocked_node_ids.is_empty()
    {
        let blocked_nodes =
            serde_json::to_string(&analysis.blocked_node_ids).unwrap_or_else(|_| "[]".to_string());
        let mut message = format!(
            "graph cannot make static readiness progress; blocked nodes: {}",
            analysis
                .blocked_node_ids
                .iter()
                .map(|node_id| format!("{node_id:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if !analysis.barrier_waits.is_empty() {
            let waits = analysis
                .barrier_waits
                .iter()
                .map(|(node_id, sources)| {
                    format!(
                        "node {node_id:?} waits for every in-edge event, including {}",
                        sources
                            .iter()
                            .map(|source| format!("{source:?}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            message.push_str(&format!("; in-edge event barrier: {waits}"));
        }
        let issue = GraphInspectionIssue {
            code: "static-channel-readiness-deadlock".to_string(),
            severity: GraphInspectionSeverity::Error,
            trace_id: None,
            phase: None,
            location: Some("graph".to_string()),
            message,
            context: [("blocked_nodes".to_string(), blocked_nodes)]
                .into_iter()
                .collect(),
        };
        let insertion = issues
            .iter()
            .position(|issue| {
                matches!(
                    issue.code.as_str(),
                    "start-anchor-non-completion" | "non-finite-timing" | "out-of-range-timing"
                )
            })
            .unwrap_or(issues.len());
        issues.insert(insertion, issue);
    }
    (issues, readiness)
}

/// Validate one graph, returning the core validation errors plus the engine
/// scheduler readiness error.
pub fn validate(graph: &GraphRecord) -> Vec<ValidationError> {
    let mut errors = validate_core(graph);
    let issues = validate_detailed(graph);
    if let Some(readiness) = issues
        .iter()
        .find(|issue| issue.code == "static-channel-readiness-deadlock")
    {
        let insertion = errors
            .iter()
            .position(|error| {
                issues.iter().any(|issue| {
                    matches!(
                        issue.code.as_str(),
                        "start-anchor-non-completion" | "non-finite-timing" | "out-of-range-timing"
                    ) && issue.message == error.0
                })
            })
            .unwrap_or(errors.len());
        errors.insert(insertion, ValidationError(readiness.message.clone()));
    }
    errors
}

fn inspect_core_issue(issue: GraphValidationIssue) -> GraphInspectionIssue {
    GraphInspectionIssue {
        code: issue.code,
        severity: GraphInspectionSeverity::Error,
        trace_id: None,
        phase: None,
        location: issue.location,
        message: issue.message,
        context: issue.context,
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::model::graph::model::GraphRecord;
    use serde_json::json;

    use super::{validate, validate_detailed};

    fn graph(value: serde_json::Value) -> GraphRecord {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn static_channel_readiness_rejects_the_barrier_dependency_cycle() {
        // `a` dispatch-triggers `c`, `b` completion-triggers `c`, and `b` reads
        // `c`'s output. The explicit edge graph is acyclic and every channel
        // has a declared producer, but execution parks `c` on `b`'s completion
        // while `b` waits for `c`'s channel. Readiness must model the barrier's
        // event dependency and report both nodes blocked instead of green.
        let g = graph(json!({
            "state": {"oa": {}, "ob": {}, "oc": {}},
            "nodes": {
                "a": {"output":"oa"},
                "b": {"output":"ob", "inputs":[{"channel":"oc","count":1}]},
                "c": {"output":"oc"}
            },
            "edges": [
                {"source":"START","target":"a"},
                {"source":"START","target":"b"},
                {"source":"a","target":"c","delay_after_predecessor_start_us":5.0},
                {"source":"b","target":"c"}
            ]
        }));

        assert!(
            validate(&g)
                .iter()
                .all(|error| !error.0.contains("can never fire")),
            "each channel has enough declared producers"
        );
        let issues = validate_detailed(&g);
        let deadlock = issues
            .iter()
            .find(|issue| issue.code == "static-channel-readiness-deadlock")
            .expect("the barrier dependency cycle must be refused by name");
        assert_eq!(
            deadlock.context.get("blocked_nodes"),
            Some(&"[\"b\",\"c\"]".to_owned())
        );
    }

    #[test]
    fn static_channel_readiness_rejects_a_dispatch_source_that_needs_the_targets_output() {
        // `b` completion-triggers `c` and schedules it; `a` dispatch-triggers `c`
        // and reads `c`'s output. The scheduling edge is not the dispatch edge, so
        // `c` must still wait for `a`'s dispatch, which waits on `c`.
        let g = graph(json!({
            "state": {"oa": {}, "ob": {}, "oc": {}},
            "nodes": {
                "a": {"output":"oa", "inputs":[{"channel":"oc","count":1}]},
                "b": {"output":"ob"},
                "c": {"output":"oc"}
            },
            "edges": [
                {"source":"START","target":"a"},
                {"source":"START","target":"b"},
                {"source":"b","target":"c"},
                {"source":"a","target":"c","delay_after_predecessor_start_us":5.0}
            ]
        }));

        let issues = validate_detailed(&g);
        let deadlock = issues
            .iter()
            .find(|issue| issue.code == "static-channel-readiness-deadlock")
            .expect("a dispatch source that needs the target's output must be refused");
        assert_eq!(
            deadlock.context.get("blocked_nodes"),
            Some(&"[\"a\",\"c\"]".to_owned())
        );
    }

    #[test]
    fn static_channel_readiness_accepts_a_reachable_first_token_source() {
        // `b` is first-token-triggered by `a`, which starts at once: the
        // executor parks `b` on `a`'s first token, which arrives, so the graph is
        // ready and must validate.
        let g = graph(json!({
            "state": {"oa": {}, "ob": {}},
            "nodes": {"a": {"output":"oa"}, "b": {"output":"ob"}},
            "edges": [
                {"source":"START","target":"a"},
                {"source":"a","target":"b","delay_after_predecessor_first_token_us":0.0}
            ]
        }));
        assert!(
            validate_detailed(&g)
                .iter()
                .all(|issue| issue.code != "static-channel-readiness-deadlock")
        );
    }

    #[test]
    fn static_channel_readiness_refuses_a_blocked_first_token_source_and_explains_it() {
        // `a` requires `b`'s output while `b` is first-token-triggered by `a`:
        // `b` never starts, so `a` never has its input. The refusal names both
        // nodes and, through the shared barrier rule, says what `b` waits for.
        let g = graph(json!({
            "state": {"oa": {}, "ob": {}},
            "nodes": {
                "a": {"output":"oa", "inputs":[{"channel":"ob","count":1}]},
                "b": {"output":"ob"}
            },
            "edges": [
                {"source":"START","target":"a"},
                {"source":"a","target":"b","delay_after_predecessor_first_token_us":0.0}
            ]
        }));
        let issues = validate_detailed(&g);
        let deadlock = issues
            .iter()
            .find(|issue| issue.code == "static-channel-readiness-deadlock")
            .expect("a blocked first-token source must be refused by name");
        assert_eq!(
            deadlock.context.get("blocked_nodes"),
            Some(&"[\"a\",\"b\"]".to_owned())
        );
        assert!(
            deadlock.message.contains(
                "in-edge event barrier: node \"b\" waits for every in-edge event, including \"a\""
            ),
            "the hint names the first-token source: {}",
            deadlock.message
        );
    }

    #[test]
    fn static_channel_readiness_waits_for_every_dispatch_source_of_a_target() {
        // `a` and `b` both dispatch-trigger `c`, and `b` reads `c`'s output. `a`
        // alone schedules `c`, but the executor parks `c` until EVERY dispatch
        // source has dispatched, and `b` cannot dispatch before `c` writes its
        // channel. Readiness must wait for all dispatch sources, not just the
        // one that scheduled the target, and report `b` and `c` blocked.
        let g = graph(json!({
            "state": {"oa": {}, "ob": {}, "oc": {}},
            "nodes": {
                "a": {"output":"oa"},
                "b": {"output":"ob", "inputs":[{"channel":"oc","count":1}]},
                "c": {"output":"oc"}
            },
            "edges": [
                {"source":"START","target":"a"},
                {"source":"START","target":"b"},
                {"source":"a","target":"c","delay_after_predecessor_start_us":5.0},
                {"source":"b","target":"c","delay_after_predecessor_start_us":5.0}
            ]
        }));

        let issues = validate_detailed(&g);
        let deadlock = issues
            .iter()
            .find(|issue| issue.code == "static-channel-readiness-deadlock")
            .expect("a second dispatch source that needs the target's output must be refused");
        assert_eq!(
            deadlock.context.get("blocked_nodes"),
            Some(&"[\"b\",\"c\"]".to_owned())
        );
    }

    #[test]
    fn static_channel_readiness_rejects_mixed_dependency_deadlock() {
        let g = graph(json!({
            "state": {
                "produced": {"type":"messages","reducer":"add_messages"},
                "done": {"type":"messages","reducer":"add_messages"}
            },
            "nodes": {
                "reader": {
                    "output":"done",
                    "inputs":[{"channel":"produced","count":1}]
                },
                "producer": {"output":"produced"}
            },
            "edges": [
                {"source":"START","target":"reader"},
                {"source":"reader","target":"producer"}
            ]
        }));

        assert!(
            validate(&g)
                .iter()
                .all(|error| !error.0.contains("can never fire")),
            "each channel has enough declared producers"
        );
        let issues = validate_detailed(&g);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].code, "static-channel-readiness-deadlock");
        assert_eq!(issues[0].location.as_deref(), Some("graph"));
        assert_eq!(
            issues[0].context.get("blocked_nodes"),
            Some(&"[\"reader\",\"producer\"]".to_owned())
        );
    }

    #[test]
    fn static_channel_readiness_treats_completion_predecessors_as_or_triggers() {
        let g = graph(json!({
            "state": {"a": {}, "b": {}, "done": {}},
            "nodes": {
                "a": {"output":"a"},
                "b": {"output":"b", "inputs":[{"channel":"a","count":1}]},
                "target": {"output":"done"}
            },
            "edges": [
                {"source":"START","target":"a"},
                {"source":"START","target":"b"},
                {"source":"a","target":"target"},
                {"source":"b","target":"target"}
            ]
        }));

        assert!(validate_detailed(&g).is_empty());
    }

    #[test]
    fn static_channel_readiness_admits_dispatch_successor_after_output_completion() {
        let g = graph(json!({
            "state": {"produced": {}, "done": {}},
            "nodes": {
                "producer": {"output":"produced"},
                "reader": {
                    "output":"done",
                    "inputs":[{"channel":"produced","count":1}]
                }
            },
            "edges": [
                {"source":"START","target":"producer"},
                {
                    "source":"producer","target":"reader",
                    "delay_after_predecessor_start_us":0.0
                }
            ]
        }));

        assert!(validate_detailed(&g).is_empty());
    }
}
