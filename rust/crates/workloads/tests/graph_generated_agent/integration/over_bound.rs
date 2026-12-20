// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Positive profile and accounting controls for the shared refusal fixture.

use aiperf_workloads::graph::generated_agent::{Error, GeneratorConfig, TreePlanner, limits};

#[path = "../support/generated_agent_over_bound_profile.rs"]
mod fixture;

#[test]
fn shared_fixture_resolves_without_truncation_then_exceeds_the_eager_budget() {
    let config = GeneratorConfig::parse(&fixture::over_run_wide_bound_profile())
        .expect("the fixture is valid TOML")
        .resolve()
        .expect("profile validation must succeed before the planner refuses the run");
    let trees = fixture::over_run_wide_bound_trees();
    let planner = TreePlanner::new(config).unwrap();
    assert_eq!(planner.tree_count(), Some(trees as usize));
    let first = planner.plan_tree_with_report(0).unwrap();
    assert_eq!(
        first.truncated, None,
        "neither input nor node limits truncate"
    );
    assert_eq!(first.tree.nodes.len(), 2, "both authored turns are planned");
    let per_tree = first.stored_prompt_tokens;
    assert!(per_tree > 0);
    assert_eq!(per_tree, first.tree.total_input_tokens);
    let limits = limits().unwrap();
    assert!(per_tree <= limits.stored_tree_tokens);
    assert!(first.tree.total_input_tokens <= limits.total_input_tokens);
    assert!((trees - 1) * per_tree <= limits.eager_stored_tokens);
    assert!(trees * per_tree > limits.eager_stored_tokens);
    let error = planner.plan_all().unwrap_err();
    assert!(
        matches!(
            error,
            Error::PlanBound { ref bound, limit, ref reached }
                if bound == "stored unique prompt tokens"
                    && limit == limits.eager_stored_tokens
                    && reached.as_str() == format!("tree {}", trees - 1)
        ),
        "unexpected refusal: {error}"
    );
}
