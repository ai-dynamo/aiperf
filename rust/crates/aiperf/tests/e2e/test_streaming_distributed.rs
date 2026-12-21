// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-binary distributed streaming product coverage.
//!
//! ## Where a distributed streaming run stops today, and why that is the assertion
//!
//! A distributed run stops at static validation of the resolved run:
//! `runtime.worker_groups > 1` combined with `cfg.dataset_streams` is refused
//! with `do not yet support cfg.dataset_streams` before the controller prepares,
//! partitions, or launches a worker group (`aiperf_engine::runtime::registry`). This
//! module intentionally makes no claim about the single-process streaming path;
//! it covers only the distributed refusal contract.
//!
//! The distributed contract is that the run fails closed and neither prepares,
//! releases, or issues anything. A mock server is running and reachable in every
//! row, so a controller that partitioned work
//! and let a worker group issue optimistically before resolving its stream bindings
//! would be caught here.
//!
//! These rows cannot rot. When distributed streaming partitioning lands, the
//! `cfg.dataset_streams` refusal assertion fails and forces this file to be
//! rewritten against whatever the controller then does.

use crate::support;

use support::{LEAK_NEEDLES, StreamingServerCase, StreamingServerHarness, StreamingTransport};

/// The refusal fragment a distributed streaming run reaches before it launches
/// a worker group. The full message also names the remediation ("supply
/// cfg.datasets instead or run with a single worker group"); the stable
/// fragment is asserted so wording refinements elsewhere do not rot the row.
const DISTRIBUTED_REFUSAL: &str = "do not yet support cfg.dataset_streams";

/// A distributed streaming run fails closed before any endpoint issue, and stops
/// at the controller rather than inside a worker group.
#[tokio::test]
async fn distributed_streaming_fails_closed_at_the_controller_without_issuing() {
    let harness = StreamingServerHarness::start(StreamingServerCase::distributed(
        "distributed",
        StreamingTransport::Http,
        2,
    ));
    let outcome = harness.profile();

    outcome.assert_refused_naming("distributed", &[DISTRIBUTED_REFUSAL]);
    assert_eq!(
        harness.endpoint_issues().await,
        0,
        "distributed: no worker group may issue a request before the controller resolves its bindings"
    );
    assert_eq!(
        harness.captured_inference_requests(),
        0,
        "distributed: the mock retained an inference body, so a worker group reached the endpoint"
    );
    assert!(
        outcome.measurement_artifacts().is_empty(),
        "distributed: a refused run must emit no measurement artifact, found {:?}",
        outcome.measurement_artifacts()
    );
    outcome.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
}

/// Widening the worker group count changes nothing a caller can observe.
///
/// If the controller resolved its configuration per-worker-group rather than once, a
/// wider fan-out would be the row that exposed it: more worker groups means more
/// chances for one of them to reach the endpoint before the controller's
/// refusal propagated.
#[tokio::test]
async fn a_wider_worker_group_fan_out_reaches_the_same_decision_without_issuing() {
    let narrow = StreamingServerHarness::start(StreamingServerCase::distributed(
        "distributed_two",
        StreamingTransport::Http,
        2,
    ));
    let narrow_outcome = narrow.profile();

    let wide = StreamingServerHarness::start(StreamingServerCase::distributed(
        "distributed_four",
        StreamingTransport::Http,
        4,
    ));
    let wide_outcome = wide.profile();

    assert_eq!(
        narrow_outcome.stable_refusal(),
        wide_outcome.stable_refusal(),
        "the worker group count must not change the product decision"
    );
    assert_eq!(
        wide.endpoint_issues().await,
        0,
        "no worker group may issue a request before the controller resolves its bindings"
    );
    assert_eq!(
        wide.captured_inference_requests(),
        0,
        "the mock retained an inference body, so a worker group reached the endpoint"
    );
    for outcome in [&narrow_outcome, &wide_outcome] {
        assert!(
            outcome.measurement_artifacts().is_empty(),
            "a refused distributed run must emit no measurement artifact, found {:?}",
            outcome.measurement_artifacts()
        );
        outcome.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
    }
}
