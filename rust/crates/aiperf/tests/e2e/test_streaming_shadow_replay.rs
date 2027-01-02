// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-binary server and distributed product coverage for native streaming
//! shadow replay.
//!
//! Every row drives Cargo's exact `CARGO_BIN_EXE_aiperf` over a committed Config-v2
//! fixture against a live in-repo `aiperf-mock-server`, so unlike the
//! socket-free dry-run suite these rows prove behavior *with a reachable
//! endpoint present*.
//!
//! ## What the product does today, and why that is the assertion
//!
//! `shadow_replay` resolves its selected source, format, session program,
//! checkpoint backend, and endpoint-reaching action sink against the compiled
//! inventory. The composition root is registered, so capability agreement
//! succeeds and the pipeline executes. The transport-invariance rows use opaque
//! partitions under the fixture's zero snapshot-disk budget, so no requests are
//! issued; the token-limit row instead writes a valid two-turn Parquet trace and
//! inspects the exact HTTP bodies. The distributed row still refuses before
//! streaming capability agreement because the controller's partitioner reads an
//! authored `datasets` array that a stream run does not carry.

use crate::common::serial_timing_tier;
use crate::support;

use support::{LEAK_NEEDLES, StreamingServerCase, StreamingServerHarness, StreamingTransport};

/// Write one causally complete two-turn Baseten partition with distinct recorded
/// output lengths, so the raw-wire assertions cannot pass through a fixed cap.
fn write_token_limit_partition(harness: &StreamingServerHarness) {
    use arrow::array::{ArrayRef, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_start_unix_ms", DataType::Int64, false),
        Field::new("prompt", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("provided_session_id", DataType::Utf8, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![1_750_000_000_000, 1_750_000_001_000])),
        Arc::new(StringArray::from(vec!["first prompt", "second prompt"])),
        Arc::new(Int64Array::from(vec![4, 8])),
        Arc::new(Int64Array::from(vec![37, 73])),
        Arc::new(StringArray::from(vec!["token-limits", "token-limits"])),
    ];
    let batch = arrow::record_batch::RecordBatch::try_new(Arc::clone(&schema), columns)
        .expect("Baseten token-limit batch");
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, schema, None).expect("Parquet writer");
    writer.write(&batch).expect("write token-limit batch");
    writer.close().expect("close token-limit partition");
    harness.write_partition("000-token-limits.parquet", &bytes);
}

/// The transport-invariance contract: HTTP and gRPC execute the pipeline and
/// leave the endpoint untouched under the shared zero snapshot-disk budget.
///
/// The two fixtures differ only in their `transport` and `endpoint` blocks. A
/// profile that refused at capability agreement would name "scheduled_request"
/// alongside "available:" in its diagnostic output; neither must appear
/// together. A profile that dispatched optimistically before resolving its
/// session program would leave request bodies on the mock; none may be present.
///
/// This is also the negative control for the gRPC capability gate: the gRPC arm
/// selects the OIP v2 `kserve_v2_infer` dialect, which owns a byte-native gRPC
/// operation, so the gate must not refuse it. Without this the refusal row could
/// pass while the gate over-refused every legitimate gRPC shadow replay. The row
/// cannot assert a zero exit: the execution yields no completed request,
/// so both arms end with `no_requests_completed` — the point is that gRPC is not
/// refused *earlier* than its HTTP twin.
#[tokio::test]
async fn http_and_grpc_rows_execute_and_leave_the_endpoint_untouched() {
    for transport in [StreamingTransport::Http, StreamingTransport::Grpc] {
        let case = StreamingServerCase::single_process("single_process", transport);
        let name = format!("{}/{transport:?}", case.name);
        let harness = StreamingServerHarness::start(case);
        let outcome = harness.profile();

        let output = outcome.combined_output();
        let is_capability_refusal =
            output.contains("scheduled_request") && output.contains("available:");
        assert!(
            !is_capability_refusal,
            "{name}: shadow_replay must not refuse at capability agreement:\n{output}"
        );
        assert!(
            !output.contains("does not own a byte-native gRPC operation"),
            "{name}: a legitimate {transport:?} binding must not be refused by the gRPC \
             capability gate (over-refusal):\n{output}"
        );
        assert_eq!(
            harness.endpoint_issues().await,
            0,
            "{name}: quarantined source must issue no endpoint request"
        );
        outcome.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
    }
}

/// A gRPC shadow replay must run the resolved transport binding's static
/// validation, so a profile selecting an endpoint that owns no byte-native gRPC
/// operation is refused before the run starts rather than starting and failing
/// every dispatch late in protobuf decoding.
///
/// The fixture is the gRPC transport-invariance fixture with
/// `endpoint.type: kserve_v1_predict` — the HTTP/JSON `instances`/`predictions`
/// dialect, which declares no gRPC operation. The row asserts the up-front
/// refusal names the endpoint, that nothing reached the endpoint, and that the
/// run emitted no measurement artifact. Without the gate this row fails: the run
/// starts and every request fails late with a protobuf decode error.
#[tokio::test]
async fn grpc_shadow_replay_refuses_an_endpoint_without_a_grpc_operation() {
    let case = StreamingServerCase::single_process("grpc_v1_predict", StreamingTransport::Grpc);
    let harness =
        StreamingServerHarness::start_with_fixture(case, "grpc_local_conversation_v1_predict.yaml");
    let outcome = harness.profile();

    let output = outcome.combined_output();
    assert!(
        !outcome.success(),
        "a gRPC shadow replay over kserve_v1_predict must be refused:\n{output}"
    );
    assert!(
        output.contains("kserve_v1_predict")
            && output.contains("does not own a byte-native gRPC operation"),
        "the up-front gRPC capability refusal did not reach the user:\n{output}"
    );
    assert_eq!(
        harness.endpoint_issues().await,
        0,
        "a refused run must dispatch no request to the endpoint"
    );
    assert!(
        outcome.measurement_artifacts().is_empty(),
        "a refused run must emit no measurement artifact, found {:?}",
        outcome.measurement_artifacts()
    );
}

/// A distributed topology refuses before any prepare, release, or endpoint issue.
///
/// This is the product evidence the plan places here rather than in the
/// socket-free suite: a controller that partitioned work and launched worker groups
/// before resolving its stream resource would leave prepared state and issued
/// requests behind. Neither may exist, and the checkpoint root must stay empty.
///
/// The distributed refusal is *earlier* than the single-process execution path —
/// the partitioner reads an authored `datasets` array that a stream run does
/// not have, so it refuses before streaming capability agreement is ever
/// reached. The row therefore asserts the invariant (nothing prepared, nothing
/// issued) rather than a specific message, and pins only that the refusal names
/// the resource it could not partition. When distributed stream partitioning lands,
/// this row converges on the same execution outcome as its single-process twin.
#[tokio::test]
async fn distributed_topology_refuses_before_any_prepare_or_endpoint_issue() {
    let case = StreamingServerCase::distributed("distributed", StreamingTransport::Http, 2);
    let harness = StreamingServerHarness::start(case);
    let outcome = harness.profile();

    outcome.assert_refused_naming("distributed", &["datasets"]);
    assert_eq!(
        harness.endpoint_issues().await,
        0,
        "distributed: no worker group may issue a request before the controller resolves its bindings"
    );
    assert_eq!(
        harness.captured_inference_requests(),
        0,
        "distributed: the mock retained a request body, so something reached the endpoint"
    );
    assert!(
        outcome.measurement_artifacts().is_empty(),
        "distributed: a refused run must emit no measurement artifact, found {:?}",
        outcome.measurement_artifacts()
    );
}

/// The registered composition normalizes and resolves natively, against a live
/// endpoint, without Python and without naming an identifier it never authored.
///
/// `config validate` is the streaming surface that is complete today; running
/// it with a reachable server present proves the static registry stage opens no
/// socket of its own.
#[tokio::test]
async fn streaming_validation_is_native_and_opens_no_socket() {
    let case = StreamingServerCase::single_process("validate", StreamingTransport::Http);
    let harness = StreamingServerHarness::start(case);
    let outcome = harness.validate();

    let output = outcome.combined_output();
    assert!(
        !output.contains("Traceback") && !output.contains("ModuleNotFoundError"),
        "streaming validation must be native, not delegated to Python:\n{output}"
    );
    assert_eq!(
        harness.endpoint_issues().await,
        0,
        "validation must not contact the endpoint"
    );
    assert!(
        outcome.measurement_artifacts().is_empty(),
        "validation must emit no measurement artifact, found {:?}",
        outcome.measurement_artifacts()
    );
    outcome.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
}

/// The happy-path shadow replay is wall-clock paced by the recorded
/// relative offsets. The five committed trace records sit at relative offsets
/// 0s/4s/8s/12s/16s (`fixtures/dry_run/streaming/000-trie-duration.jsonl`,
/// shared with the dry-run duration row); replayed over real HTTP against the
/// live mock, the five requests must arrive spaced about four seconds apart —
/// proving the replay honors recorded timing rather than bunching. The
/// request-count assertion runs always; the timing bounds run only under the
/// serial timing tier (the repo's real-clock rule) and reject BOTH bunched
/// (~0s gaps) and doubled (~8s gaps) pacing: per-gap [3s, 6s] and total span
/// [12s, 24s].
#[tokio::test]
async fn relative_time_mode_paces_requests_at_recorded_offsets() {
    let case = StreamingServerCase::single_process("relative_timing", StreamingTransport::Http);
    let harness =
        StreamingServerHarness::start_with_fixture(case, "http_trie_relative_timing.yaml");
    let partition = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/dry_run/streaming/000-trie-duration.jsonl"),
    )
    .expect("read shared trie partition");
    harness.write_partition("000-trie.jsonl", &partition);
    let outcome = harness.profile();

    let output = outcome.combined_output();
    assert!(outcome.success(), "timed replay failed:\n{output}");
    outcome.assert_no_raw_or_secret_leak(LEAK_NEEDLES);

    let gaps = harness.inference_request_gaps();
    assert_eq!(
        gaps.len(),
        4,
        "five recorded requests must each reach the endpoint: {gaps:?}"
    );
    if !serial_timing_tier() {
        // Wall-clock bounds belong to the explicit serial timing tier; the
        // ordinary run keeps the request-count proof above.
        return;
    }
    let span: std::time::Duration = gaps.iter().sum();
    for gap in &gaps {
        assert!(
            *gap >= std::time::Duration::from_secs(3),
            "replay must be paced by the recorded 4s offsets, not bunched: {gaps:?}"
        );
        assert!(
            *gap <= std::time::Duration::from_secs(6),
            "doubled pacing would exceed the nominal 4s offset: {gaps:?}"
        );
    }
    assert!(
        span >= std::time::Duration::from_secs(12) && span <= std::time::Duration::from_secs(24),
        "the recorded schedule spans 16s; bunched or doubled pacing falls outside: {gaps:?}"
    );
}

/// Assert the wire gate itself, not merely whether a value can coerce to u64.
fn assert_min_tokens(body: &serde_json::Value, expected: Option<u64>) {
    match expected {
        Some(expected) => assert_eq!(
            body.get("min_tokens").and_then(serde_json::Value::as_u64),
            Some(expected),
            "min_tokens must be the recorded/capped output length: {body}"
        ),
        None => assert!(
            body.get("min_tokens").is_none(),
            "min_tokens must be omitted from the opt-out body: {body}"
        ),
    }
}

/// Baseten's authored default and opt-out must reach the actual HTTP overrides,
/// and each request must retain its own recorded/capped output length.
#[tokio::test]
async fn baseten_token_limits_reach_the_raw_http_wire() {
    let present_null = serde_json::json!({"min_tokens": null});
    assert!(
        std::panic::catch_unwind(|| assert_min_tokens(&present_null, None)).is_err(),
        "a present null must not satisfy the opt-out omission assertion"
    );

    for (name, authored, expect_min_tokens) in [
        ("omitted", None, true),
        ("explicit_true", Some(true), true),
        ("explicit_false", Some(false), false),
    ] {
        let case =
            StreamingServerCase::single_process("baseten_token_limits", StreamingTransport::Http);
        let harness =
            StreamingServerHarness::start_with_fixture(case, "http_local_conversation.yaml");
        write_token_limit_partition(&harness);
        let outcome = harness.profile_with_baseten_force_min_tokens(authored);
        assert!(
            outcome.success(),
            "{name}: Baseten replay failed:\n{}",
            outcome.combined_output()
        );

        let bodies = harness.captured_inference_bodies();
        assert_eq!(
            bodies.len(),
            2,
            "{name}: both recorded turns must reach the endpoint: {bodies:?}"
        );
        for (index, (body, recorded_output)) in bodies.iter().zip([37_u64, 73]).enumerate() {
            assert_eq!(
                body["max_tokens"], recorded_output,
                "{name} request {index}: recorded max_tokens must replace the fallback: {body}"
            );
            assert_min_tokens(body, expect_min_tokens.then_some(recorded_output));
        }
    }
}
