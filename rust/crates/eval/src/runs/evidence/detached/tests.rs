// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the detached evidence plane: the frame codec, the
//! trajectory package's static validation, the bounded store's admission and
//! re-verified resolution, and the package paging semantics. The
//! fixture-backed mint path ([`super::EvidenceScope::mint_package`]) is
//! covered by the `eval_evidence` integration suite's real trajectory
//! fixtures.

use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;

use super::*;

fn trial() -> TrialKey {
    TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "profile-a".to_owned(),
            task_id: "task-one".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    }
}

fn plan_binding() -> String {
    "a".repeat(64)
}

fn reference(target: EvidenceTarget, content: &[u8], sealed: bool) -> EvidenceRef {
    EvidenceRef::from_parts(
        plan_binding(),
        trial(),
        target,
        format!("{:x}", Sha256::digest(content)),
        sealed,
    )
}

fn package(target: EvidenceTarget, content: &[u8], sealed: bool) -> EvidencePackage {
    package_for(&trial(), target, content, sealed)
}

fn package_for(
    trial: &TrialKey,
    target: EvidenceTarget,
    content: &[u8],
    sealed: bool,
) -> EvidencePackage {
    EvidencePackage {
        reference: EvidenceRef::from_parts(
            plan_binding(),
            trial.clone(),
            target,
            format!("{:x}", Sha256::digest(content)),
            sealed,
        ),
        content: content.to_vec(),
    }
}

fn package_row(
    seq: u64,
    role: &str,
    state: PayloadState,
    text: Option<&str>,
) -> TrajectoryPackageRow {
    TrajectoryPackageRow {
        seq,
        offset_ns: seq as i64 * 1_000,
        path: "[]".to_owned(),
        kind: "model_call_planned".to_owned(),
        summary: "call 1 planned".to_owned(),
        payloads: vec![TrajectoryPackagePayload {
            role: role.to_owned(),
            state,
            bytes: text.map_or(42, |text| text.len() as u64),
            text: text.map(str::to_owned),
        }],
    }
}

fn trajectory_package_bytes(sealed: bool, rows: Vec<TrajectoryPackageRow>) -> Vec<u8> {
    serde_json::to_vec(&TrajectoryPackage {
        schema: TRAJECTORY_PACKAGE_SCHEMA.to_owned(),
        header: TrajectoryPackageHeader {
            identity: "profile-a/task-one/rep-0/trial-0".to_owned(),
            sealed,
            sensitivity: "sensitive".to_owned(),
            trajectory_sha256: "b".repeat(64),
            record_count: rows.len() as u64,
            sessions: 1,
            model_calls_completed: 1,
            model_calls_failed: 0,
            format_errors: 0,
            tool_calls_completed: 0,
            uncached_input_tokens: 10,
            cached_input_tokens: 0,
            output_tokens: 5,
            stop: Some("submitted".to_owned()),
            wall_time_ns: Some(1_000_000),
            client_capture: None,
        },
        rows,
    })
    .expect("package serializes")
}

#[test]
fn the_frame_round_trips() {
    let content = b"patch bytes".to_vec();
    let package = package(EvidenceTarget::Patch, &content, false);
    let encoded = encode_package(&package).expect("encode");
    let decoded = decode_package(&encoded).expect("decode");
    assert_eq!(decoded.reference, package.reference);
    assert_eq!(decoded.content, content);
}

#[test]
fn malformed_frames_refuse_closed() {
    let content = b"patch bytes".to_vec();
    let package = package(EvidenceTarget::Patch, &content, false);
    let encoded = encode_package(&package).expect("encode");
    let newline = encoded
        .iter()
        .position(|byte| *byte == b'\n')
        .expect("metadata line");

    // No metadata terminator.
    assert_eq!(
        decode_package(&encoded[..newline]).unwrap_err(),
        PackageRejection::Malformed,
        "a body without a metadata line is malformed"
    );
    // A metadata line over the bound.
    let mut oversized = vec![b'x'; MAX_METADATA_LINE_BYTES + 1];
    oversized.push(b'\n');
    assert_eq!(
        decode_package(&oversized).unwrap_err(),
        PackageRejection::Malformed,
        "an over-bound metadata line is malformed"
    );
    // Bad JSON, wrong schema, unknown field, unknown reference text.
    for line in [
        b"not json".as_slice(),
        br#"{"schema":"other/1","reference":"ev1.x"}"#.as_slice(),
        br#"{"schema":"aiperf.eval.evidence/1","reference":"ev1.x","extra":1}"#.as_slice(),
        br#"{"schema":"aiperf.eval.evidence/1","reference":"ev1.not-a-reference"}"#.as_slice(),
    ] {
        let mut body = line.to_vec();
        body.push(b'\n');
        assert_eq!(
            decode_package(&body).unwrap_err(),
            PackageRejection::Malformed,
            "{} is malformed",
            String::from_utf8_lossy(line)
        );
    }
}

#[test]
fn package_validation_pins_internal_consistency() {
    let good = trajectory_package_bytes(
        true,
        vec![package_row(0, "args", PayloadState::Full, Some("x"))],
    );
    assert!(
        parse_trajectory_package(&good).is_some(),
        "the well-formed package parses"
    );

    let mut value: serde_json::Value = serde_json::from_slice(&good).expect("good parses as json");
    value["schema"] = serde_json::json!("other/1");
    assert!(parse_trajectory_package(&serde_json::to_vec(&value).unwrap()).is_none());

    let mut value: serde_json::Value = serde_json::from_slice(&good).expect("good parses as json");
    value["header"]["record_count"] = serde_json::json!(7);
    assert!(
        parse_trajectory_package(&serde_json::to_vec(&value).unwrap()).is_none(),
        "the header's record count must match the rows"
    );

    // A full payload without text (or an elided one with it) is not the
    // canonical shape.
    let bad = trajectory_package_bytes(
        true,
        vec![{
            let mut row = package_row(0, "args", PayloadState::Full, Some("x"));
            row.payloads[0].text = None;
            row
        }],
    );
    assert!(parse_trajectory_package(&bad).is_none());
    let bad = trajectory_package_bytes(
        true,
        vec![{
            let mut row = package_row(0, "args", PayloadState::Elided, None);
            row.payloads[0].text = Some("leaked".to_owned());
            row
        }],
    );
    assert!(parse_trajectory_package(&bad).is_none());
}

#[test]
fn trajectory_packages_require_dense_rows_and_resolvable_payload_metadata() {
    let good = trajectory_package_bytes(
        true,
        vec![package_row(0, "args", PayloadState::Full, Some("é"))],
    );
    assert!(parse_trajectory_package(&good).is_some());
    for (field, value) in [
        ("seq", serde_json::json!(1)),
        ("bytes", serde_json::json!(1)), // Unicode scalar count is not byte length.
        (
            "role",
            serde_json::json!("é".repeat(super::super::MAX_ROLE_CHARS / 2 + 1)),
        ),
    ] {
        let mut document: serde_json::Value = serde_json::from_slice(&good).unwrap();
        if field == "seq" {
            document["rows"][0][field] = value;
        } else {
            document["rows"][0]["payloads"][0][field] = value;
        }
        let bytes = serde_json::to_vec(&document).unwrap();
        assert!(parse_trajectory_package(&bytes).is_none(), "{field}");
        let dir = tempfile::tempdir().unwrap();
        let mut store = DetachedEvidenceStore::new(dir.path().join("evidence"), 7);
        assert_eq!(
            store.admit(7, package(EvidenceTarget::Trajectory, &bytes, true)),
            Err(PackageRejection::Malformed),
            "{field} fails admission before binding"
        );
        assert!(store.plan.is_none());
    }
}

#[test]
fn held_packages_must_still_exist_with_the_admitted_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let spool = dir.path().join("evidence");
    let mut store = DetachedEvidenceStore::new(spool.clone(), 7);
    let admitted = package(EvidenceTarget::Patch, b"patch bytes", false);
    store.admit(7, admitted.clone()).unwrap();
    let path = spool.join("7").join(admitted.reference.digest());
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        store.admit(7, admitted.clone()),
        Err(PackageRejection::Unavailable)
    );
    std::fs::write(&path, b"wrong bytes").unwrap();
    assert_eq!(
        store.admit(7, admitted.clone()),
        Err(PackageRejection::Unavailable)
    );
    std::fs::write(&path, &admitted.content).unwrap();
    assert_eq!(store.admit(7, admitted), Ok(AdmitOutcome::Held));
}

#[test]
fn the_store_admits_and_resolves_digest_bound_content() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = DetachedEvidenceStore::new(dir.path().join("evidence"), 7);
    let content = b"patch bytes".to_vec();
    let admitted = package(EvidenceTarget::Patch, &content, false);
    assert_eq!(
        store.admit(7, admitted.clone()).expect("admit"),
        AdmitOutcome::Stored
    );

    let resolved = store.resolve(&admitted.reference).expect("resolve");
    assert_eq!(resolved, content, "the stored bytes serve exactly");

    // Idempotent hold on a byte-identical re-push.
    assert_eq!(
        store.admit(7, admitted.clone()).expect("re-admit"),
        AdmitOutcome::Held
    );
}

#[test]
fn the_store_refuses_contradictions_and_foreign_references() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = DetachedEvidenceStore::new(dir.path().join("evidence"), 7);
    let content = b"patch bytes".to_vec();
    let admitted = package(EvidenceTarget::Patch, &content, false);
    store.admit(7, admitted.clone()).expect("admit");

    // A digest contradiction: the content does not hash to the reference.
    let mut lied = package(EvidenceTarget::Patch, b"other bytes", false);
    lied.reference = reference(EvidenceTarget::Patch, &content, false);
    assert_eq!(
        store.admit(7, lied).unwrap_err(),
        PackageRejection::DigestContradiction
    );

    // A same-key push with different (digest-consistent) bytes conflicts.
    let other = package(EvidenceTarget::Patch, b"other bytes", false);
    assert_eq!(
        store.admit(7, other).unwrap_err(),
        PackageRejection::Conflict
    );

    // A foreign plan binding contradicts the run's established binding.
    let mut foreign = package(EvidenceTarget::Records, b"records", false);
    foreign.reference = EvidenceRef::from_parts(
        "c".repeat(64),
        trial(),
        EvidenceTarget::Records,
        format!("{:x}", Sha256::digest(b"records")),
        false,
    );
    assert_eq!(
        store.admit(7, foreign).unwrap_err(),
        PackageRejection::Conflict
    );

    // Resolution: a foreign-plan reference is out of scope; an unknown
    // target is not found; a wrong digest mismatches.
    let wrong_plan = EvidenceRef::from_parts(
        "c".repeat(64),
        trial(),
        EvidenceTarget::Patch,
        admitted.reference.digest().to_owned(),
        false,
    );
    assert_eq!(
        store.resolve(&wrong_plan).unwrap_err(),
        EvidenceError::OutOfScope
    );
    let unknown = reference(EvidenceTarget::Records, b"records", false);
    assert_eq!(
        store.resolve(&unknown).unwrap_err(),
        EvidenceError::NotFound
    );
    let wrong_digest = EvidenceRef::from_parts(
        plan_binding(),
        trial(),
        EvidenceTarget::Patch,
        "d".repeat(64),
        false,
    );
    assert_eq!(
        store.resolve(&wrong_digest).unwrap_err(),
        EvidenceError::DigestMismatch
    );
}

#[test]
fn the_store_enforces_caps_and_epoch_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = DetachedEvidenceStore::with_cap(dir.path().join("evidence"), 7, 64);

    // A package over its per-kind cap refuses before any accounting (the
    // verification record's cap is 1 MiB).
    let big = package(
        EvidenceTarget::Verification { generation: 0 },
        &[b'v'; 2 * 1024 * 1024],
        false,
    );
    assert_eq!(store.admit(7, big).unwrap_err(), PackageRejection::Oversize);

    // The run's byte bound refuses the crossing package and keeps serving
    // what it already holds.
    let first = package(EvidenceTarget::Patch, &[b'p'; 40], false);
    store.admit(7, first).expect("first admits");
    let second = package(EvidenceTarget::Records, &[b'r'; 40], false);
    assert_eq!(
        store.admit(7, second).unwrap_err(),
        PackageRejection::StoreFull
    );

    // A stale-epoch push refuses; a newer epoch rotates the store.
    let stale = package(EvidenceTarget::Records, b"records", false);
    assert_eq!(
        store.admit(6, stale).unwrap_err(),
        PackageRejection::StaleEpoch
    );
    let rotated = package(EvidenceTarget::Records, b"records", false);
    store.admit(8, rotated.clone()).expect("rotation admits");
    assert_eq!(store.epoch(), 8);
    assert_eq!(
        store.resolve(&rotated.reference).expect("resolves"),
        b"records".to_vec()
    );
    // The superseded epoch's entries are unreachable.
    let old = reference(EvidenceTarget::Patch, &[b'p'; 40], false);
    assert_eq!(store.resolve(&old).unwrap_err(), EvidenceError::NotFound);
}

#[test]
fn rotate_to_retires_the_old_epoch_without_a_package() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spool = dir.path().join("evidence");
    let mut store = DetachedEvidenceStore::new(spool.clone(), 7);
    let admitted = package(EvidenceTarget::Patch, b"epoch-7 bytes", false);
    store.admit(7, admitted.clone()).expect("admit");
    assert!(spool.join("7").exists());

    // Equal or older epochs are no-ops; a newer epoch retires the old
    // epoch's entries immediately (the hosted-run epoch transition's
    // no-package rotation).
    assert!(!store.rotate_to(7), "an equal epoch never rotates");
    assert!(!store.rotate_to(6), "an older epoch never rotates");
    assert!(store.rotate_to(8), "a newer epoch rotates");
    assert_eq!(store.epoch(), 8);
    assert!(!spool.join("7").exists(), "the superseded spool is removed");
    assert_eq!(
        store.resolve(&admitted.reference).unwrap_err(),
        EvidenceError::NotFound,
        "an old-epoch reference never resolves after the transition"
    );
}

#[test]
fn a_trajectory_package_serves_rows_payloads_and_the_header() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store = DetachedEvidenceStore::new(dir.path().join("evidence"), 7);
    let content = trajectory_package_bytes(
        true,
        vec![
            package_row(0, "appended[0]", PayloadState::Full, Some("the prompt")),
            package_row(1, "output", PayloadState::Elided, None),
        ],
    );
    let admitted = package(EvidenceTarget::Trajectory, &content, true);
    store.admit(7, admitted.clone()).expect("admit");

    let bytes = store.resolve(&admitted.reference).expect("resolve");
    let parsed = parse_trajectory_package(&bytes).expect("stored package parses");

    let header = trajectory_header(&parsed);
    assert!(header.sealed);
    assert_eq!(header.record_count, 2);

    let page = trajectory_row_page(&parsed, RowPageRequest::default()).expect("rows");
    assert_eq!(page.rows.len(), 2);
    assert_eq!(
        page.rows[0].payloads[0].preview.as_deref(),
        Some("the prompt")
    );
    assert_eq!(page.rows[1].payloads[0].state, PayloadState::Elided);
    assert!(!page.truncated);
    assert_eq!(page.next_offset, None);

    let window = trajectory_payload_page(&parsed, 0, "appended[0]", BytePageRequest::default())
        .expect("payload window");
    assert_eq!(window.content, "the prompt");
    assert_eq!(window.next_offset, None);
    let elided = trajectory_payload_page(&parsed, 1, "output", BytePageRequest::default())
        .expect("elided payload");
    assert_eq!(elided.state, PayloadState::Elided);
    assert_eq!(elided.content, "");

    // A per-payload reference resolves through the trajectory package.
    let payload_ref = EvidenceRef::from_parts(
        plan_binding(),
        trial(),
        EvidenceTarget::TrajectoryPayload {
            seq: 0,
            role: "appended[0]".to_owned(),
        },
        admitted.reference.digest().to_owned(),
        true,
    );
    assert_eq!(store.resolve(&payload_ref).expect("payload ref"), content);

    // A seal downgrade refuses: a reference minted over sealed evidence
    // never serves an unsealed package (a second trial, so the store key
    // is free).
    let trial_one = TrialKey {
        trial_index: 1,
        ..trial()
    };
    let unsealed_content = trajectory_package_bytes(false, vec![]);
    let unsealed = package_for(
        &trial_one,
        EvidenceTarget::Trajectory,
        &unsealed_content,
        false,
    );
    store.admit(7, unsealed.clone()).expect("admit unsealed");
    let downgrade = EvidenceRef::from_parts(
        plan_binding(),
        trial_one.clone(),
        EvidenceTarget::Trajectory,
        unsealed.reference.digest().to_owned(),
        true,
    );
    assert_eq!(
        store.resolve(&downgrade).unwrap_err(),
        EvidenceError::UnsealedEvidence
    );
}

#[test]
fn a_tampered_spool_file_fails_its_digest_at_serve_time() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spool = dir.path().join("evidence");
    let mut store = DetachedEvidenceStore::new(spool.clone(), 7);
    let admitted = package(EvidenceTarget::Patch, b"patch bytes", false);
    store.admit(7, admitted.clone()).expect("admit");

    // Overwrite the content-addressed file: the serve-time re-hash refuses.
    let file = spool.join("7").join(admitted.reference.digest());
    std::fs::write(&file, b"tampered").expect("tamper");
    assert_eq!(
        store.resolve(&admitted.reference).unwrap_err(),
        EvidenceError::DigestMismatch
    );

    // A vanished file is an internal fault, never evidence absence.
    std::fs::remove_file(&file).expect("remove");
    assert_eq!(
        store.resolve(&admitted.reference).unwrap_err(),
        EvidenceError::Unavailable
    );
}

#[cfg(unix)]
#[test]
fn the_mint_refuses_non_push_targets_and_missing_evidence() {
    use crate::runs::evidence::{Disclosure, EvidenceScope};
    let dir = tempfile::tempdir().expect("tempdir");
    let run = dir.path().join("run");
    std::fs::create_dir_all(&run).expect("run dir");
    std::fs::write(run.join("plan.json"), b"{}").expect("plan");
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("scope opens");

    let target = EvidenceTarget::TrajectoryPayload {
        seq: 0,
        role: "args".to_owned(),
    };
    assert_eq!(
        scope.mint_package(&trial(), &target).unwrap_err(),
        EvidenceError::OutOfScope,
        "{target:?} never pushes"
    );
    assert_eq!(
        scope
            .mint_package(&trial(), &EvidenceTarget::Patch)
            .unwrap_err(),
        EvidenceError::NotFound,
        "evidence the trial does not hold refuses at the mint"
    );
}

#[test]
fn refused_first_package_cannot_establish_the_plan_binding() {
    let dir = tempfile::tempdir().unwrap();
    let mut store = DetachedEvidenceStore::with_cap(dir.path().join("evidence"), 7, 64);
    let mut malformed = package(EvidenceTarget::Trajectory, b"not a trajectory", false);
    malformed.reference.plan = "c".repeat(64);
    assert_eq!(store.admit(7, malformed), Err(PackageRejection::Malformed));
    assert!(store.plan.is_none());
    let mut full = package(EvidenceTarget::Patch, &[b'x'; 65], false);
    full.reference.plan = "c".repeat(64);
    assert_eq!(store.admit(7, full), Err(PackageRejection::StoreFull));
    assert!(store.plan.is_none());
    let valid = package(EvidenceTarget::Patch, b"valid", false);
    assert_eq!(store.admit(7, valid), Ok(AdmitOutcome::Stored));
    assert_eq!(store.plan, Some(plan_binding()));
}
