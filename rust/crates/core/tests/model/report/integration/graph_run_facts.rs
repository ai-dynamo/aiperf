// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed graph qualification and finalization contract.

use aiperf_core::model::report::report_output::ReportGraphFactsOmission;
use aiperf_core::model::report::report_output::ReportGraphRunInfo;
use aiperf_core::model::report::report_output::ReportPairRunFacts;
use aiperf_core::model::report::report_output::ReportRun;
use aiperf_core::model::report::report_output::ReportRunInfo;
use aiperf_core::model::report::report_output::ReportRunMetadata;

fn metadata() -> ReportRunMetadata {
    ReportRunMetadata::new(
        format!("blake3:{}", "a".repeat(64)),
        "http",
        "graph",
        vec![],
        vec![],
    )
    .unwrap()
}

#[test]
fn omission_is_fixed_sorted_bounded_and_persisted() {
    assert!(ReportGraphFactsOmission::new(vec![], 3).is_err());
    assert!(ReportGraphFactsOmission::new(vec![3], 3).is_err());
    let omission = ReportGraphFactsOmission::new(vec![2, 0, 2], 3).unwrap();
    assert_eq!(omission.missing_worker_group_ids(), &[0, 2]);
    let disclosure = omission.disclosure().to_owned();
    let mut run = ReportRun::unfinalized(ReportRunInfo::default());
    run.finalize(
        metadata(),
        ReportPairRunFacts {
            graph_facts_omission: Some(omission),
            ..Default::default()
        },
    )
    .unwrap();
    let value = serde_json::to_value(&run).unwrap();
    assert!(value.get("graph").is_none());
    assert_eq!(
        value["graph_facts_omission"]["reason"],
        "prepared_worker_allocation_unavailable"
    );
    assert_eq!(
        value["graph_facts_omission"]["missing_worker_group_ids"],
        serde_json::json!([0, 2])
    );
    assert_eq!(value["graph_facts_omission"]["disclosure"], disclosure);
    assert!(run.finalize(metadata(), ReportPairRunFacts::new()).is_err());
    assert_eq!(serde_json::to_value(run).unwrap(), value);
}

#[test]
fn graph_and_omission_are_exclusive_before_finalization() {
    let mut run = ReportRun::unfinalized(ReportRunInfo::default());
    let mut facts = ReportPairRunFacts::new()
        .with_graph(ReportGraphRunInfo::new("dag_jsonl", 2, 4, 3, 2).unwrap());
    facts.graph_facts_omission = Some(ReportGraphFactsOmission::new(vec![1], 2).unwrap());
    assert!(run.finalize(metadata(), facts).is_err());
    assert!(!run.is_finalized());
    run.finalize(metadata(), ReportPairRunFacts::new()).unwrap();
    let value = serde_json::to_value(run).unwrap();
    assert!(value.get("graph").is_none());
    assert!(value.get("graph_facts_omission").is_none());
}

/// A plan-on-demand graph retains no root traces, so it reports zero counts
/// that the eager constructor refuses — and says why.
#[test]
fn a_plan_on_demand_graph_reports_zero_retained_roots() {
    // The eager constructor keeps refusing a zero root count: an eager graph
    // that lowered nothing is a defect, not a plan-on-demand graph.
    assert!(ReportGraphRunInfo::new("dag_jsonl", 0, 0, 1, 1).is_err());
    assert!(ReportGraphRunInfo::new("dag_jsonl", 1, 0, 1, 1).is_err());
    // Placement and phase facts are still required of a plan-on-demand graph.
    assert!(ReportGraphRunInfo::planned_on_demand("dag_jsonl", 0, 1).is_err());
    assert!(ReportGraphRunInfo::planned_on_demand("dag_jsonl", 1, 0).is_err());

    let graph = ReportGraphRunInfo::planned_on_demand("generated_agent", 1, 1).unwrap();
    assert_eq!(graph.root_count, 0);
    assert_eq!(graph.node_count, 0);
    assert!(graph.planned_on_demand);

    let mut run = ReportRun::unfinalized(ReportRunInfo::default());
    run.finalize(
        metadata(),
        ReportPairRunFacts::new().with_graph(graph.clone()),
    )
    .unwrap();
    let value = serde_json::to_value(&run).unwrap();
    assert_eq!(value["graph"]["root_count"], serde_json::json!(0));
    assert_eq!(value["graph"]["node_count"], serde_json::json!(0));
    assert_eq!(value["graph"]["input_format"], "generated_agent");
    assert_eq!(value["graph"]["planned_on_demand"], serde_json::json!(true));

    // An eager graph's serialized facts gain no marker at all, so no existing
    // report changes shape.
    let eager = ReportGraphRunInfo::new("dag_jsonl", 2, 4, 3, 2).unwrap();
    assert!(!eager.planned_on_demand);
    let eager_value = serde_json::to_value(&eager).unwrap();
    assert!(
        eager_value.get("planned_on_demand").is_none(),
        "an eager graph's facts must not carry the plan-on-demand marker: {eager_value}"
    );
}
