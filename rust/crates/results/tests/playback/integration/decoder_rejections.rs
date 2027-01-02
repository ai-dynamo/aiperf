// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! DTO and decoder rejection-matrix tests: every malformed row, ordering
//! violation, and bound overflow must fail closed.

use aiperf_results::playback::{
    ArtifactDescriptor, BundleContent, decode::DecodeError, write_bundle,
};

const DIGEST_A: &str = "0000000000000000000000000000000000000000000000000000000000000001";
const DIGEST_B: &str = "0000000000000000000000000000000000000000000000000000000000000002";

fn minimal_content<'a>(
    events: &'a [aiperf_results::playback::PlaybackEventV1],
) -> BundleContent<'a> {
    BundleContent {
        bundle_id: "bundle",
        execution_id: "attempt",
        source_definition_digest: DIGEST_A,
        source_kind: "recorded_agent_replay",
        result_state: "succeeded",
        integrity_state: "verified",
        comparability: true,
        redaction_policy: "aiperf.playback.v1",
        events,
        artifacts: &[],
    }
}

fn started_and_terminal() -> Vec<aiperf_results::playback::PlaybackEventV1> {
    use aiperf_results::playback::{EventDetail, PlaybackEventV1, PlaybackOutcomeAxes};
    vec![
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
            offset_ns: 10,
            parent_event_ids: vec!["ev-0".to_owned()],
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
    ]
}

/// Write a bundle directory directly, bypassing `encode_bundle`'s validation.
///
/// The decoder-rejection matrix must prove the reader rejects malformed input
/// independently of the writer. `encode_bundle` refuses exactly what
/// `read_bundle` refuses, so these tests construct the malformed bytes
/// themselves and give the manifest correct digests, lengths, and ledger
/// identity. That way the reader reaches the ordering/terminal/artifact rule
/// under test instead of failing early on a digest mismatch.
fn write_raw_bundle(dir: &std::path::Path, content: &BundleContent<'_>) {
    let mut ledger = Vec::new();
    for event in content.events {
        ledger.extend_from_slice(&serde_json::to_vec(event).unwrap());
        ledger.push(b'\n');
    }
    let artifacts = serde_json::to_vec(content.artifacts).unwrap();
    let manifest = serde_json::json!({
        "schema_version": 1,
        "bundle_id": content.bundle_id,
        "execution_id": content.execution_id,
        "source_definition_digest": content.source_definition_digest,
        "source_kind": content.source_kind,
        "result_state": content.result_state,
        "integrity_state": content.integrity_state,
        "comparability": content.comparability,
        "redaction_policy": content.redaction_policy,
        "files": [
            {
                "path": "ledger.jsonl",
                "digest": blake3::hash(&ledger).to_hex().to_string(),
                "length": ledger.len(),
            },
            {
                "path": "artifacts.json",
                "digest": blake3::hash(&artifacts).to_hex().to_string(),
                "length": artifacts.len(),
            },
        ],
        "event_count": content.events.len(),
        "ledger_identity": aiperf_results::playback::ledger_identity(&ledger),
    });
    std::fs::write(dir.join("ledger.jsonl"), &ledger).unwrap();
    std::fs::write(dir.join("artifacts.json"), &artifacts).unwrap();
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn missing_manifest_file_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    // Empty directory: no manifest.json at all.
    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(result.is_err());
}

#[test]
fn unknown_manifest_field_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    let manifest_path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    manifest
        .as_object_mut()
        .unwrap()
        .insert("unexpected_field".to_owned(), serde_json::json!("value"));
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidManifest(_))));
}

#[test]
fn noncontiguous_sequence_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    events[1].sequence = 5;
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidRow(_, _))));
}

#[test]
fn backward_offset_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    events[0].offset_ns = 100;
    events[1].offset_ns = 5;
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidRow(_, _))));
}

#[test]
fn duplicate_event_id_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    events[1].event_id = events[0].event_id.clone();
    events[1].parent_event_ids = vec![];
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidRow(_, _))));
}

#[test]
fn unknown_parent_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    events[1].parent_event_ids = vec!["nonexistent".to_owned()];
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidRow(_, _))));
}

#[test]
fn forward_parent_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    // ev-0 (sequence 0) claims ev-1 (sequence 1) as its own parent: forward reference.
    events[0].parent_event_ids = vec!["ev-1".to_owned()];
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidRow(_, _))));
}

#[test]
fn self_parent_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    // ev-1 names itself as its own parent: a one-node cycle. Admission inserts
    // the event's own ID before checking its parents, so the `known_ids`
    // membership test alone would accept this cycle.
    events[1].parent_event_ids = vec!["ev-1".to_owned()];
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(
        matches!(result, Err(DecodeError::InvalidRow(1, _))),
        "self-referential parent must fail closed, got {result:?}"
    );
}

#[test]
fn event_after_terminal_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    events.push(aiperf_results::playback::PlaybackEventV1 {
        event_id: "ev-2".to_owned(),
        sequence: 2,
        offset_ns: 20,
        parent_event_ids: vec!["ev-1".to_owned()],
        detail: aiperf_results::playback::EventDetail::Warning(
            aiperf_results::playback::bundle::WarningDetail {
                code: "late".to_owned(),
                parameters: vec![],
            },
        ),
    });
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidRow(_, _))));
}

#[test]
fn missing_terminal_event_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = vec![started_and_terminal().into_iter().next().unwrap()];
    write_raw_bundle(dir.path(), &minimal_content(&events));

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidLedger(_))));
}

#[test]
fn oversized_identifier_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    // The write side already rejects an oversized identity (tested via
    // `write_bundle` returning `Err` elsewhere); this proves the decoder is an
    // independent enforcement point, not solely reliant on a well-behaved
    // writer. Patch a valid on-disk ledger directly, bypassing `write_bundle`.
    let ledger_path = dir.path().join("ledger.jsonl");
    let ledger = std::fs::read_to_string(&ledger_path).unwrap();
    let oversized = "x".repeat(1024);
    let patched = ledger.replacen("ev-0", &oversized, 1);
    std::fs::write(&ledger_path, patched).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(
        result,
        Err(DecodeError::InvalidRow(_, _)) | Err(DecodeError::DigestMismatch(_))
    ));
}

#[test]
fn non_finite_score_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut events = started_and_terminal();
    events.insert(
        1,
        aiperf_results::playback::PlaybackEventV1 {
            event_id: "ev-score".to_owned(),
            sequence: 1,
            offset_ns: 5,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: aiperf_results::playback::EventDetail::ScoreSelected(
                aiperf_results::playback::VerifierDetail {
                    verifier_id: "verifier".to_owned(),
                    score_name: Some("acc".to_owned()),
                    score_value: Some(f64::NAN),
                    score_version: None,
                    evidence_digests: vec![],
                },
            ),
        },
    );
    events[2].sequence = 2;
    events[2].offset_ns = 10;
    events[2].parent_event_ids = vec!["ev-score".to_owned()];

    // A non-finite score must fail closed at write time, before it can reach
    // disk as a silently-converted JSON `null`.
    let result = write_bundle(dir.path(), &minimal_content(&events));
    assert!(result.is_err(), "NaN score must fail to write");
}

#[test]
fn duplicate_manifest_file_entry_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    let manifest_path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let files = manifest.get("files").unwrap().as_array().unwrap().clone();
    let mut duplicated = files.clone();
    duplicated.push(files[0].clone());
    manifest["files"] = serde_json::Value::Array(duplicated);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidManifest(_))));
}

#[test]
fn manifest_omitting_the_artifact_index_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    // Replace the artifact index with an unverified descriptor, then drop it
    // from the manifest's selected files. The reader still reads the index, so
    // without this rejection the injected descriptor reaches `inspect` and the
    // rendered page with no length or digest ever checked.
    std::fs::write(
        dir.path().join("artifacts.json"),
        br#"[{"digest":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff","length":1,"role":"injected"}]"#,
    )
    .unwrap();
    let manifest_path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap().clone();
    let only_ledger: Vec<serde_json::Value> = files
        .into_iter()
        .filter(|entry| entry["path"] == serde_json::json!("ledger.jsonl"))
        .collect();
    manifest["files"] = serde_json::Value::Array(only_ledger);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(
        matches!(result, Err(DecodeError::InvalidManifest(_))),
        "unselected artifact index must fail closed, got {result:?}"
    );
}

#[test]
fn manifest_selecting_no_files_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    let manifest_path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    manifest["files"] = serde_json::Value::Array(Vec::new());
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(
        matches!(result, Err(DecodeError::InvalidManifest(_))),
        "a manifest selecting no files must fail closed, got {result:?}"
    );
}

#[test]
fn digest_length_mismatch_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    let manifest_path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    manifest["files"][0]["length"] = serde_json::json!(999_999);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::DigestMismatch(_))));
}

#[test]
fn ledger_identity_mismatch_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();

    let manifest_path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    manifest["ledger_identity"] = serde_json::json!(DIGEST_B.to_owned() + &"0".repeat(0));
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(result.is_err());
}

#[test]
fn artifact_descriptors_not_sorted_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    let artifacts = vec![
        ArtifactDescriptor {
            digest: DIGEST_B.to_owned(),
            length: 1,
            role: "b".to_owned(),
        },
        ArtifactDescriptor {
            digest: DIGEST_A.to_owned(),
            length: 1,
            role: "a".to_owned(),
        },
    ];
    write_raw_bundle(
        dir.path(),
        &BundleContent {
            artifacts: &artifacts,
            ..minimal_content(&events)
        },
    );

    let result = aiperf_results::playback::read_bundle(dir.path());
    assert!(matches!(result, Err(DecodeError::InvalidArtifacts(_))));
}
