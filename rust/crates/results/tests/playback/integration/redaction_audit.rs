// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Redaction audit: prove that a value the v1 contract has no field for can
//! never reach the manifest, ledger, JSON `inspect` output, or rendered HTML,
//! while allowed public digest/identity values do survive.
//!
//! The contract has no raw-secret field, so the only way one could reach a
//! surface is a producer misusing a bounded field. The producer-side gate
//! refuses a raw value in a digest field and an over-long identity before any
//! byte is written; the positive bundle proves the allowed public digest is
//! still retained.

use aiperf_results::playback::{
    ArtifactDescriptor, BundleContent, BundleError, EventDetail, ModelCallDetail, PlaybackEventV1,
    PlaybackOutcomeAxes, WriteError, build_view, read_bundle, render_html, write_bundle,
};

const PROHIBITED_SECRET: &str = "sk-super-secret-api-key-must-never-appear-anywhere";
const PROHIBITED_ENDPOINT: &str = "https://internal.example.com/v1/secret-path";
const ALLOWED_DIGEST: &str = "0000000000000000000000000000000000000000000000000000000000000001";

#[test]
fn prohibited_values_never_reach_any_output_surface() {
    let dir = tempfile::tempdir().unwrap();

    // The v1 `PlaybackEventV1`/`ModelCallDetail` contract has no field for a raw
    // secret or endpoint string. The only way one could appear in output is
    // through a bounded identity/digest field a careless producer mistakenly
    // fills with a raw value. Prove that misuse is refused by the
    // producer-side gate before any byte reaches a surface: asserting only
    // that the canaries are absent from a bundle that never carried them
    // passes even when nothing is validated.
    let misuse = |detail: EventDetail| PlaybackEventV1 {
        event_id: "ev-misuse".to_owned(),
        sequence: 0,
        offset_ns: 0,
        parent_event_ids: vec![],
        detail,
    };
    let digest_misuse = misuse(EventDetail::ModelCallTerminal(ModelCallDetail {
        trace_id: "trace-a".to_owned(),
        request_digest: Some(PROHIBITED_SECRET.to_owned()),
        response_digest: None,
        elapsed_ns: Some(10),
        input_tokens: Some(1),
        output_tokens: Some(1),
        retry: None,
        status_class: "completed".to_owned(),
    }));
    let identity_misuse = misuse(EventDetail::ExecutionStarted {
        source_kind: "x".repeat(aiperf_results::playback::bundle::MAX_IDENTIFIER_BYTES + 1),
        axes: PlaybackOutcomeAxes {
            result_state: "running".to_owned(),
            integrity_state: "verified".to_owned(),
            comparability: true,
        },
    });
    // Each misuse must be refused by the producer-side gate, naming the field
    // it rejected, before any byte reaches a surface.
    for misused in [&digest_misuse, &identity_misuse] {
        let misuse_dir = tempfile::tempdir().unwrap();
        let error = write_bundle(
            misuse_dir.path(),
            &BundleContent {
                bundle_id: "bundle-misuse",
                execution_id: "attempt-misuse",
                source_definition_digest: ALLOWED_DIGEST,
                source_kind: "recorded_agent_replay",
                result_state: "succeeded",
                integrity_state: "verified",
                comparability: true,
                redaction_policy: "aiperf.playback.v1",
                events: std::slice::from_ref(misused),
                artifacts: &[],
            },
        )
        .expect_err("a raw value in a bounded field must be refused before publication");
        assert!(
            matches!(
                &error,
                WriteError::Invalid(
                    BundleError::InvalidDigest(_) | BundleError::InvalidIdentity(_)
                )
            ),
            "the refusal must name the bounded field: {error}"
        );
        assert!(
            !misuse_dir.path().join("ledger.jsonl").exists(),
            "the producer-side gate must refuse before writing any surface"
        );
    }

    let events = vec![
        PlaybackEventV1 {
            event_id: "ev-0".to_owned(),
            sequence: 0,
            offset_ns: 0,
            parent_event_ids: vec![],
            detail: EventDetail::ExecutionStarted {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
            },
        },
        PlaybackEventV1 {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            offset_ns: 5,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: EventDetail::ModelCallTerminal(ModelCallDetail {
                trace_id: "trace-a".to_owned(),
                request_digest: Some(ALLOWED_DIGEST.to_owned()),
                response_digest: Some(ALLOWED_DIGEST.to_owned()),
                elapsed_ns: Some(10),
                input_tokens: Some(1),
                output_tokens: Some(1),
                retry: None,
                status_class: "completed".to_owned(),
            }),
        },
        PlaybackEventV1 {
            event_id: "ev-2".to_owned(),
            sequence: 2,
            offset_ns: 10,
            parent_event_ids: vec!["ev-1".to_owned()],
            detail: EventDetail::ExecutionTerminal {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "succeeded".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
                terminal_reason: "completed".to_owned(),
            },
        },
    ];
    let artifacts = vec![ArtifactDescriptor {
        digest: ALLOWED_DIGEST.to_owned(),
        length: 1,
        role: "trace".to_owned(),
    }];

    write_bundle(
        dir.path(),
        &BundleContent {
            bundle_id: "bundle-audit",
            execution_id: "attempt-audit",
            source_definition_digest: ALLOWED_DIGEST,
            source_kind: "recorded_agent_replay",
            result_state: "succeeded",
            integrity_state: "verified",
            comparability: true,
            redaction_policy: "aiperf.playback.v1",
            events: &events,
            artifacts: &artifacts,
        },
    )
    .unwrap();

    // Confirm the prohibited strings were never written to disk in the first
    // place -- the contract simply has no field to carry them.
    for file in ["manifest.json", "ledger.jsonl", "artifacts.json"] {
        let bytes = std::fs::read(dir.path().join(file)).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains(PROHIBITED_SECRET),
            "{file} must never contain the prohibited secret"
        );
        assert!(
            !text.contains(PROHIBITED_ENDPOINT),
            "{file} must never contain the prohibited endpoint"
        );
        assert!(
            text.contains(ALLOWED_DIGEST),
            "{file} must retain the allowed public digest"
        );
    }

    let bundle = read_bundle(dir.path()).unwrap();
    let view = build_view(&bundle);
    let json = serde_json::to_string(&view).unwrap();
    assert!(!json.contains(PROHIBITED_SECRET));
    assert!(!json.contains(PROHIBITED_ENDPOINT));
    assert!(json.contains(ALLOWED_DIGEST));

    let html = render_html(&view);
    let html_text = String::from_utf8(html).unwrap();
    assert!(!html_text.contains(PROHIBITED_SECRET));
    assert!(!html_text.contains(PROHIBITED_ENDPOINT));
    assert!(html_text.contains(ALLOWED_DIGEST));
}

#[test]
fn html_escapes_untrusted_text_as_text_never_as_markup() {
    let dir = tempfile::tempdir().unwrap();
    let events = vec![
        PlaybackEventV1 {
            event_id: "ev-0".to_owned(),
            sequence: 0,
            offset_ns: 0,
            parent_event_ids: vec![],
            detail: EventDetail::ExecutionStarted {
                source_kind: "<script>alert(1)</script>".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
            },
        },
        PlaybackEventV1 {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            offset_ns: 5,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: EventDetail::ExecutionTerminal {
                source_kind: "<script>alert(2)</script>".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "succeeded".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
                terminal_reason: "completed".to_owned(),
            },
        },
    ];
    write_bundle(
        dir.path(),
        &BundleContent {
            bundle_id: "bundle-xss",
            execution_id: "attempt-xss",
            source_definition_digest: ALLOWED_DIGEST,
            source_kind: "<script>alert(3)</script>",
            result_state: "succeeded",
            integrity_state: "verified",
            comparability: true,
            redaction_policy: "aiperf.playback.v1",
            events: &events,
            artifacts: &[],
        },
    )
    .unwrap();

    let bundle = read_bundle(dir.path()).unwrap();
    let view = build_view(&bundle);
    let html = render_html(&view);
    let html_text = String::from_utf8(html).unwrap();
    assert!(
        !html_text.contains("<script>"),
        "an unescaped <script> tag must never appear in rendered output"
    );
    assert!(html_text.contains("&lt;script&gt;"));
}
