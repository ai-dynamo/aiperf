// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for `endpoint.reset_kv_cache`.

use crate::common;
use common::*;

fn mock_chat_requests(state: &aiperf_mock_server::AppState) -> u64 {
    state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"])
        .get()
}

#[tokio::test]
async fn reset_kv_cache_runs_once_per_sweep_cell() {
    let h = AIPerfHarness::new().await;
    assert_eq!(h.mock.state.prefix_cache_generation(), 0);

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --concurrency 1,2 --request-count 4 --workers-max 1 \
         --reset-kv-cache --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "sweep with reset_kv_cache failed: {}",
        r.stderr
    );
    assert_eq!(
        h.mock.state.prefix_cache_generation(),
        2,
        "each sweep cell must POST reset exactly once"
    );
}

#[tokio::test]
async fn reset_kv_cache_failure_aborts_before_warmup() {
    let h = AIPerfHarness::new().await;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 8 --concurrency 2 --workers-max 1 \
         --warmup-request-count 3 \
         --reset-kv-cache --reset-kv-cache-path /missing_reset \
         --ui simple",
        h.mock.url
    ));
    assert!(!r.success(), "reset failure must abort the profile run");
    assert!(
        r.stderr.contains("reset_kv_cache") || r.stderr.contains("reset"),
        "stderr should mention the failed reset hook: {}",
        r.stderr
    );
    assert_eq!(h.mock.state.prefix_cache_generation(), 0);
    assert_eq!(
        mock_chat_requests(&h.mock.state),
        0,
        "failed reset must not admit warmup or profiling traffic"
    );
}

#[tokio::test]
async fn distributed_reset_kv_cache_runs_once_on_controller() {
    let h = AIPerfHarness::new().await;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 12 --concurrency 3 --worker-groups 3 --workers-max 3 \
         --reset-kv-cache --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "distributed reset run failed: {}", r.stderr);
    assert_eq!(
        h.mock.state.prefix_cache_generation(),
        1,
        "distributed runs must reset once on the controller, not per worker group"
    );
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "distributed path must remain active with reset_kv_cache enabled"
    );
}

/// A `generated_agent` profile that fails to resolve is refused before the
/// endpoint is touched.
///
/// Static graph validation checks the selected source's *identity*, not the
/// generated profile's own schema, so the profile is not parsed until execution
/// preparation. That parse runs before `endpoint.reset_kv_cache`, which
/// means a profile the run cannot execute must leave the endpoint's cache
/// generation untouched: a run that never issues a request must not disturb
/// endpoint state on its way to being refused.
#[tokio::test]
async fn an_invalid_generated_agent_profile_does_not_reset_the_endpoint() {
    let h = AIPerfHarness::new().await;
    let profile = h.artifact_dir.path().join("invalid-profile.toml");
    // Valid TOML that the schema refuses: `tokens.block_size` must be nonzero.
    std::fs::write(&profile, "schema_version = 5\n[tokens]\nblock_size = 0\n")
        .expect("write the invalid profile");

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type generated_agent \
         --request-count 4 --concurrency 1 --workers-max 1 \
         --reset-kv-cache --ui simple",
        h.mock.url,
        profile.display()
    ));

    assert!(
        !r.success(),
        "an unresolvable generated_agent profile must fail the run: {}",
        r.stderr
    );
    assert_eq!(
        h.mock.state.prefix_cache_generation(),
        0,
        "the profile is refused before any endpoint side effect, so no reset is sent"
    );
}
