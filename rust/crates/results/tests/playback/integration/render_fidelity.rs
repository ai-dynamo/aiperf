// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The HTML Fidelity panel must describe what the page actually renders.
//!
//! Absent timing, token counts, response digests, scores, and source
//! relationships are omitted from the page, never labelled or zero-filled, so
//! the panel must not tell a reader to look for labels that do not exist.

use aiperf_results::playback::{
    BundleContent, EventDetail, ModelCallDetail, PlaybackEventV1, PlaybackOutcomeAxes, build_view,
    read_bundle, render_html, write_bundle,
};

const DIGEST: &str = "0000000000000000000000000000000000000000000000000000000000000001";

fn section<'a>(html: &'a str, id: &str) -> &'a str {
    let open = format!("<section id=\"{id}\">");
    let start = html
        .find(&open)
        .unwrap_or_else(|| panic!("rendered page has no {id} section"));
    let rest = &html[start..];
    let end = rest
        .find("</section>")
        .expect("rendered page has an unclosed section")
        + "</section>".len();
    &rest[..end]
}

fn axes(result_state: &str) -> PlaybackOutcomeAxes {
    PlaybackOutcomeAxes {
        result_state: result_state.to_owned(),
        integrity_state: "verified".to_owned(),
        comparability: true,
    }
}

#[test]
fn fidelity_panel_does_not_promise_labels_the_page_never_emits() {
    let dir = tempfile::tempdir().unwrap();
    let events = vec![
        PlaybackEventV1 {
            event_id: "ev-0".to_owned(),
            sequence: 0,
            offset_ns: 0,
            parent_event_ids: vec![],
            detail: EventDetail::ExecutionStarted {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: axes("running"),
            },
        },
        // A measured model call that recorded no timing, token counts, or
        // digests: exactly the facts the panel must not claim to label.
        PlaybackEventV1 {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            offset_ns: 5,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: EventDetail::ModelCallTerminal(ModelCallDetail {
                trace_id: "trace-a".to_owned(),
                request_digest: None,
                response_digest: None,
                elapsed_ns: None,
                input_tokens: None,
                output_tokens: None,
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
                axes: axes("succeeded"),
                terminal_reason: "completed".to_owned(),
            },
        },
    ];
    write_bundle(
        dir.path(),
        &BundleContent {
            bundle_id: "fidelity-bundle",
            execution_id: "fidelity-attempt",
            source_definition_digest: DIGEST,
            source_kind: "recorded_agent_replay",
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
    let html = String::from_utf8(render_html(&view)).unwrap();
    let fidelity = section(&html, "fidelity");
    assert_eq!(
        fidelity,
        concat!(
            "<section id=\"fidelity\">\n<h2>Fidelity</h2>\n",
            "<p>This page renders a per-event summary; the canonical JSON ",
            "<code>inspect</code> projection carries every recorded event field. A field ",
            "this summary does not display is omitted, never substituted with zero, ",
            "and a fact the producer did not record is never inferred. Digests are ",
            "identity only and never imply semantic equivalence.</p>\n</section>",
        )
    );
    // Pin the claim independently of the wording: every event field, including
    // the sparse model call whose absent optionals `skip_serializing_if` drops,
    // serializes identically inside JSON inspect.
    let inspect = serde_json::to_value(&view).unwrap();
    for (row, event) in inspect["rows"].as_array().unwrap().iter().zip(&events) {
        assert_eq!(row["event"], serde_json::to_value(event).unwrap());
    }
    assert_eq!(inspect["rows"].as_array().unwrap().len(), events.len());
}
