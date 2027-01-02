// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Integration suite for `aiperf-eval-evidence` — the permissioned evidence-paging
//! helper beneath the eval web server's evidence routes.
//!
//! Fixtures are real `aiperf.trajectory/1` trial directories written by the
//! production trajectory writer under a synthetic run directory, so the paged
//! bytes are the real validated format. The suite proves: valid references
//! page rows, payload content, verification records, and artifact members;
//! foreign, malformed, traversal, and kind-mismatched references refuse
//! closed; a replaced or symlink-swapped run root refuses closed; content
//! swaps fail their digest checks; unsealed evidence is served only as
//! explicitly unsealed and a seal downgrade refuses; oversize evidence
//! refuses closed; and row pages stop visibly at the byte budget.

#![cfg(unix)]

use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::evidence::{
    BytePageRequest, Disclosure, EvidenceError, EvidenceRef, EvidenceScope, EvidenceTarget,
    PayloadState, RowPageRequest,
};
use base64::Engine as _;
use bytes::Bytes;

use crate::eval_evidence_fixture::{
    BIG_PAYLOAD_BYTES, CANARY, OTHER_PLAN_JSON, PLAN_JSON, fixture_records, is_hex64, key,
    seal_attempt, started_record, stopped_record, write_attempt, write_capture_artifacts,
    write_run,
};

#[test]
fn sealed_attempt_pages_rows_with_bounded_previews() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    assert!(
        is_hex64(scope.plan_binding()),
        "the binding is a hex digest"
    );

    let reference = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");
    assert!(reference.sealed(), "the fixture is sealed");
    assert!(is_hex64(reference.digest()));

    // The opaque reference round-trips losslessly.
    let encoded = reference.encode().expect("encode");
    assert!(encoded.starts_with("ev1."), "versioned prefix: {encoded}");
    assert_eq!(
        EvidenceRef::decode(&encoded).expect("decode"),
        reference,
        "encode/decode is lossless"
    );

    let header = scope.trajectory_header(&reference).expect("header");
    assert!(header.sealed);
    assert_eq!(header.sensitivity, "sensitive");
    assert_eq!(header.trial, "p/t/rep-0/trial-0");
    assert_eq!(header.record_count, 4);
    assert_eq!(header.model_calls_completed, 1);
    assert_eq!(header.output_tokens, 5);
    assert_eq!(header.stop.as_deref(), Some("submitted"));

    // Rows page at the requested limit and terminate with no next offset.
    let page1 = scope
        .trajectory_rows(
            &reference,
            RowPageRequest {
                offset: 0,
                limit: Some(2),
            },
        )
        .expect("page 1");
    assert_eq!(page1.rows.len(), 2);
    assert_eq!(page1.next_offset, Some(2));
    assert!(!page1.truncated);
    assert_eq!(page1.rows[0].kind, "started");
    let page2 = scope
        .trajectory_rows(
            &reference,
            RowPageRequest {
                offset: 2,
                limit: Some(2),
            },
        )
        .expect("page 2");
    assert_eq!(page2.rows.len(), 2);
    assert_eq!(page2.next_offset, None);
    let past_end = scope
        .trajectory_rows(
            &reference,
            RowPageRequest {
                offset: 99,
                limit: None,
            },
        )
        .expect("past the end is an honest empty page");
    assert!(past_end.rows.is_empty());
    assert_eq!(past_end.next_offset, None);

    // The planned row's previews: the small canary prompt in full, the big
    // payload truncated at the 8 KiB preview bound with its original length.
    let planned = &page1.rows[1];
    assert_eq!(planned.kind, "model_call_planned");
    let roles: Vec<&str> = planned
        .payloads
        .iter()
        .map(|payload| payload.role.as_str())
        .collect();
    assert_eq!(roles, ["appended[0]", "appended[1]", "sampling"]);
    let small = &planned.payloads[0];
    assert_eq!(small.state, PayloadState::Full);
    assert!(!small.truncated);
    assert!(
        small
            .preview
            .as_deref()
            .expect("full payload previews")
            .contains(CANARY),
        "the owner-disclosure scope serves full content"
    );
    let big = &planned.payloads[1];
    assert_eq!(big.state, PayloadState::Full);
    assert_eq!(big.bytes, BIG_PAYLOAD_BYTES as u64);
    assert!(big.truncated, "the preview is visibly truncated");
    assert_eq!(
        big.preview.as_ref().expect("preview").len(),
        8 * 1024,
        "the preview holds exactly the bounded prefix"
    );
}

#[test]
fn payload_references_page_full_content() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    let reference = scope
        .mint(
            &key(),
            &EvidenceTarget::TrajectoryPayload {
                seq: 1,
                role: "appended[1]".to_owned(),
            },
        )
        .expect("mint payload reference");
    let first = scope
        .trajectory_payload(
            &reference,
            BytePageRequest {
                offset: 0,
                limit: Some(100),
            },
        )
        .expect("first window");
    assert_eq!(first.state, PayloadState::Full);
    assert_eq!(first.payload_bytes, BIG_PAYLOAD_BYTES as u64);
    assert_eq!(first.text_bytes, BIG_PAYLOAD_BYTES as u64);
    assert_eq!(first.content.len(), 100);
    assert!(first.content.bytes().all(|byte| byte == b'x'));
    assert_eq!(first.next_offset, Some(100));
    let rest = scope
        .trajectory_payload(
            &reference,
            BytePageRequest {
                offset: 100,
                limit: None,
            },
        )
        .expect("remaining window");
    assert_eq!(rest.content.len(), BIG_PAYLOAD_BYTES - 100);
    assert_eq!(rest.next_offset, None);
    let past_end = scope
        .trajectory_payload(
            &reference,
            BytePageRequest {
                offset: u64::MAX,
                limit: None,
            },
        )
        .expect("past the end is empty, not an error");
    assert!(past_end.content.is_empty());
    assert_eq!(past_end.next_offset, None);

    // A payload the trial does not name refuses at mint, not at serve time.
    for missing in [
        EvidenceTarget::TrajectoryPayload {
            seq: 99,
            role: "appended[0]".to_owned(),
        },
        EvidenceTarget::TrajectoryPayload {
            seq: 1,
            role: "appended[9]".to_owned(),
        },
    ] {
        assert_eq!(
            scope.mint(&key(), &missing).unwrap_err(),
            EvidenceError::NotFound,
            "{missing:?}"
        );
    }
}

#[test]
fn artifact_and_verification_references_page_bytes() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    let patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("mint patch reference");
    assert!(!patch.sealed(), "artifact members carry no seal");
    let first = scope
        .artifact_bytes(
            &patch,
            BytePageRequest {
                offset: 0,
                limit: Some(12),
            },
        )
        .expect("first patch window");
    assert_eq!(first.content, "diff --git a");
    assert_eq!(first.next_offset, Some(12));
    let whole = scope
        .artifact_bytes(&patch, BytePageRequest::default())
        .expect("whole patch");
    assert!(whole.content.starts_with("diff --git"));
    assert!(whole.content.ends_with("+new\n"));
    assert_eq!(whole.next_offset, None);
    assert!(is_hex64(&whole.sha256));

    let verification = scope
        .mint(&key(), &EvidenceTarget::Verification { generation: 0 })
        .expect("mint verification reference");
    let document = scope
        .artifact_bytes(&verification, BytePageRequest::default())
        .expect("verification record");
    assert!(document.content.contains("\"reward\":1.0"));
    let stdout = scope
        .mint(&key(), &EvidenceTarget::VerifyStdout { generation: 0 })
        .expect("mint verify stdout");
    let stdout = scope
        .artifact_bytes(&stdout, BytePageRequest::default())
        .expect("verify stdout");
    assert_eq!(stdout.content, "verifier stdout line\n");

    // Absent members and generations refuse at mint.
    assert_eq!(
        scope
            .mint(&key(), &EvidenceTarget::Verification { generation: 7 })
            .unwrap_err(),
        EvidenceError::NotFound
    );
    assert_eq!(
        scope.mint(&key(), &EvidenceTarget::RawCapture).unwrap_err(),
        EvidenceError::NotFound,
        "the fixture ran without capture.raw"
    );
}

#[test]
fn redacted_scope_elides_payloads_and_pseudonymizes_identity() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Redacted).expect("open scope");
    let reference = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");

    let header = scope.trajectory_header(&reference).expect("header");
    assert_eq!(header.sensitivity, "redacted");
    assert!(
        header.trial.starts_with("p/hmac-sha256:"),
        "the task segment pseudonymizes under the run key: {}",
        header.trial
    );
    let page = scope
        .trajectory_rows(&reference, RowPageRequest::default())
        .expect("rows");
    let serialized = serde_json::to_string(&page).expect("serialize page");
    assert!(
        !serialized.contains(CANARY),
        "no raw canary survives the redacted projection"
    );
    assert!(
        page.rows
            .iter()
            .flat_map(|row| row.payloads.iter())
            .all(|payload| payload.state == PayloadState::Elided && payload.preview.is_none()),
        "every payload elides to its length under the redacted scope"
    );

    let payload = scope
        .mint(
            &key(),
            &EvidenceTarget::TrajectoryPayload {
                seq: 1,
                role: "appended[1]".to_owned(),
            },
        )
        .expect("mint payload reference");
    let content = scope
        .trajectory_payload(&payload, BytePageRequest::default())
        .expect("payload page");
    assert_eq!(content.state, PayloadState::Elided);
    assert_eq!(content.payload_bytes, BIG_PAYLOAD_BYTES as u64);
    assert!(
        content.content.is_empty(),
        "an elided payload's state survives; its content does not"
    );
}

#[test]
fn foreign_malformed_and_traversal_references_refuse_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    // Malformed text never reaches a lookup.
    for bad in ["", "no-prefix", "ev1.not-base64!!!", "ev2.aGk"] {
        assert_eq!(
            EvidenceRef::decode(bad).unwrap_err(),
            EvidenceError::OutOfScope,
            "{bad:?}"
        );
    }

    // A reference minted by another run's scope is foreign to this one.
    let other_root = tempfile::tempdir().expect("tempdir");
    let other_run = write_run(other_root.path(), OTHER_PLAN_JSON, true);
    let other_scope = EvidenceScope::open(&other_run, Disclosure::Full).expect("other scope");
    let foreign = other_scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("foreign mint");
    assert_eq!(
        scope.trajectory_header(&foreign).unwrap_err(),
        EvidenceError::OutOfScope
    );

    // Hand-crafted wires: traversal and absolute segments fail the
    // contracts' safe-segment validation; unknown targets and inconsistent
    // arms refuse; a seal flag on an artifact target is malformed.
    let wire = |target: &str, task: &str, sealed: bool| {
        let body = serde_json::json!({
            "plan": "a".repeat(64),
            "profile": "p",
            "task": task,
            "repetition": 0,
            "trial": 0,
            "target": target,
            "digest": "b".repeat(64),
            "sealed": sealed,
        });
        format!(
            "ev1.{}",
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(serde_json::to_vec(&body).expect("wire"))
        )
    };
    for crafted in [
        wire("trajectory", "..", false),
        wire("trajectory", "a/b", false),
        wire("trajectory", "", false),
        wire("../etc/passwd", "t", false),
        wire("patch", "t", true),
    ] {
        assert_eq!(
            EvidenceRef::decode(&crafted).unwrap_err(),
            EvidenceError::OutOfScope,
            "{crafted:?}"
        );
    }

    // A well-formed reference to a missing trial is not-found, not a
    // scope failure.
    let missing = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        },
        trial_index: 9,
    };
    assert_eq!(
        scope
            .mint(&missing, &EvidenceTarget::Trajectory)
            .unwrap_err(),
        EvidenceError::NotFound
    );
}

#[test]
fn replaced_or_swapped_root_refuses_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    let reference = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");
    let patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("mint patch reference");
    let verification = scope
        .mint(&key(), &EvidenceTarget::Verification { generation: 0 })
        .expect("mint verification reference");
    let records = scope
        .mint(&key(), &EvidenceTarget::Records)
        .expect("mint records reference");

    // Replace the run root with a different directory carrying the SAME plan
    // bytes: the path does not name the admitted directory, so every
    // resolution refuses before any content is compared.
    let moved = root.path().join("moved");
    std::fs::rename(&run, &moved).expect("rename the run aside");
    let impostor = run;
    std::fs::create_dir(&impostor).expect("create the impostor root");
    std::fs::write(impostor.join("plan.json"), PLAN_JSON).expect("same plan bytes");
    assert_eq!(
        scope.trajectory_header(&reference).unwrap_err(),
        EvidenceError::OutOfScope,
        "a replaced root refuses even with identical plan bytes"
    );
    assert_eq!(
        scope
            .artifact_bytes(&patch, BytePageRequest::default())
            .unwrap_err(),
        EvidenceError::OutOfScope
    );

    // Swap the path for a symlink back to the original directory: descriptor
    // custody still names it, but the root revalidation refuses the planted
    // symlink itself (`symlink_metadata`, never a following stat — the link
    // resolves to the original's own device/inode under a following stat).
    // Every resolution — trajectory AND the descriptor-relative artifact
    // reads, which never touch the inspection entry — fails closed.
    std::fs::remove_dir_all(&impostor).expect("remove the impostor");
    std::os::unix::fs::symlink(&moved, &impostor).expect("symlink the root");
    assert_eq!(
        scope.trajectory_header(&reference).unwrap_err(),
        EvidenceError::OutOfScope,
        "a symlink-swapped root refuses"
    );
    for (reference, kind) in [
        (&patch, "patch"),
        (&verification, "verification"),
        (&records, "records"),
    ] {
        assert_eq!(
            scope
                .artifact_bytes(reference, BytePageRequest::default())
                .unwrap_err(),
            EvidenceError::OutOfScope,
            "a symlink-swapped root refuses the {kind} artifact read"
        );
    }

    // A scope opened on a symlinked root refuses at open.
    assert_eq!(
        EvidenceScope::open(&impostor, Disclosure::Full).unwrap_err(),
        EvidenceError::OutOfScope
    );
}

/// The trajectory targets read through the
/// inspection entry, which walks by pathname — so the scope re-validates the
/// admitted root's identity AFTER the read, and a same-path replacement with
/// different (still-valid) trajectory bytes never binds or serves under the
/// admitted identity: the minted references refuse at serve, a fresh mint
/// refuses at the identity check, and a pathname open of the successor binds
/// only the successor's own content.
#[test]
fn a_same_path_replacement_never_binds_foreign_trajectory_evidence() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    let trajectory = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");
    let payload = scope
        .mint(
            &key(),
            &EvidenceTarget::TrajectoryPayload {
                seq: 1,
                role: "appended[1]".to_owned(),
            },
        )
        .expect("mint payload reference");
    let baseline = scope
        .trajectory_header(&trajectory)
        .expect("the admitted trajectory serves before any replacement");

    // The replacement: a different directory carrying the SAME plan bytes
    // and a different (still valid, still sealed) trajectory.
    let moved = root.path().join("moved");
    std::fs::rename(&run, &moved).expect("rename the run aside");
    let impostor = write_run(root.path(), PLAN_JSON, true);
    let impostor_attempt = impostor.join("trials/p/t/rep-0/trial-0");
    // A different still-valid trajectory: rewrite the trial's log from
    // scratch (the store writes create-new) and re-seal over it.
    std::fs::remove_dir_all(&impostor_attempt).expect("drop the impostor's attempt");
    let mut different = fixture_records();
    different.push(started_record());
    write_attempt(&impostor_attempt, different);
    seal_attempt(&impostor_attempt);

    // The minted references refuse at serve: the path does not name the
    // admitted root, so the successor's bytes are never compared or served.
    assert_eq!(
        scope.trajectory_header(&trajectory).unwrap_err(),
        EvidenceError::OutOfScope,
        "a replaced root refuses the trajectory read"
    );
    assert_eq!(
        scope
            .trajectory_payload(&payload, BytePageRequest::default())
            .unwrap_err(),
        EvidenceError::OutOfScope,
        "a replaced root refuses the payload read"
    );
    // And a fresh mint against the admitted custody refuses — the
    // successor's content is never bound under the admitted identity.
    assert_eq!(
        scope.mint(&key(), &EvidenceTarget::Trajectory).unwrap_err(),
        EvidenceError::OutOfScope,
        "a mint after the replacement refuses the successor"
    );

    // The successor itself is a valid run: a pathname open of it binds its
    // own content (never the admitted run's), and its trajectory digest
    // differs from the admitted one.
    let successor = EvidenceScope::open(&impostor, Disclosure::Full).expect("open the successor");
    let successor_ref = successor
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("the successor's own mint succeeds");
    assert_ne!(successor_ref.digest(), baseline.trajectory_sha256);
    let header = successor
        .trajectory_header(&successor_ref)
        .expect("the successor serves its own content");
    assert_ne!(header.trajectory_sha256, baseline.trajectory_sha256);

    // The ABA case: replace then restore — the descriptor-relative read
    // structurally never resolves the path during a read, so the admitted
    // root's content is what serves when the path names it again; the
    // successor's content was never reachable through the admitted custody.
    std::fs::remove_dir_all(&impostor).expect("remove the impostor");
    std::fs::rename(&moved, &run).expect("restore the admitted root");
    let restored = scope
        .trajectory_header(&trajectory)
        .expect("the admitted root serves again after the restore");
    assert_eq!(restored.trajectory_sha256, baseline.trajectory_sha256);
    let page = scope
        .trajectory_payload(&payload, BytePageRequest::default())
        .expect("the admitted payload serves after the restore");
    assert_eq!(page.payload_bytes, BIG_PAYLOAD_BYTES as u64);
}

#[test]
fn content_swaps_fail_digest_checks() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    let attempt = run.join("trials/p/t/rep-0/trial-0");

    // Append one structurally valid record (dense sequence) to the log: the
    // trial seal's digest and count do not match.
    let reference = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");
    let log = attempt.join("trajectory.jsonl");
    let mut contents = std::fs::read_to_string(&log).expect("read log");
    let mut last: serde_json::Value =
        serde_json::from_str(contents.lines().last().expect("a last line")).expect("record");
    last["seq"] = serde_json::json!(4);
    contents.push_str(&serde_json::to_string(&last).expect("serialize"));
    contents.push('\n');
    std::fs::write(&log, contents).expect("append a record");
    assert_eq!(
        scope.trajectory_header(&reference).unwrap_err(),
        EvidenceError::DigestMismatch,
        "a grown log breaks the seal, which is a digest failure"
    );

    // Rewrite an artifact member: the reference's content digest does not
    // match.
    let patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("mint patch reference");
    std::fs::write(
        attempt.join("patch.diff"),
        "diff --git a/x b/x -- tampered\n",
    )
    .expect("tamper patch");
    assert_eq!(
        scope
            .artifact_bytes(&patch, BytePageRequest::default())
            .unwrap_err(),
        EvidenceError::DigestMismatch
    );
}

#[test]
fn unsealed_evidence_is_labeled_and_never_served_as_sealed() {
    // A trial with no trial.json serves, labeled unsealed — never as
    // validated.
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, false);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    let reference = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("an unsealed attempt still mints");
    assert!(!reference.sealed());
    let header = scope.trajectory_header(&reference).expect("header");
    assert!(!header.sealed, "the unsealed state is labeled, not hidden");
    let page = scope
        .trajectory_rows(&reference, RowPageRequest::default())
        .expect("unsealed rows serve, labeled");
    assert!(!page.sealed);
    assert_eq!(page.rows.len(), 4);

    // A reference minted over sealed evidence refuses when the seal
    // disappears — no silent downgrade.
    let sealed_root = tempfile::tempdir().expect("tempdir");
    let sealed_run = write_run(sealed_root.path(), PLAN_JSON, true);
    let sealed_scope = EvidenceScope::open(&sealed_run, Disclosure::Full).expect("open scope");
    let sealed_reference = sealed_scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint sealed reference");
    std::fs::remove_file(sealed_run.join("trials/p/t/rep-0/trial-0/trial.json"))
        .expect("remove the seal document");
    assert_eq!(
        sealed_scope
            .trajectory_header(&sealed_reference)
            .unwrap_err(),
        EvidenceError::UnsealedEvidence
    );

    // A seal that does not match the log refuses at mint.
    let broken_root = tempfile::tempdir().expect("tempdir");
    let broken_run = write_run(broken_root.path(), PLAN_JSON, true);
    std::fs::write(
        broken_run.join("trials/p/t/rep-0/trial-0/trial.json"),
        serde_json::to_string(&serde_json::json!({
            "trajectory": { "sha256": "0".repeat(64), "records": 4 },
        }))
        .expect("seal serializes"),
    )
    .expect("write a broken seal");
    let broken_scope = EvidenceScope::open(&broken_run, Disclosure::Full).expect("open scope");
    assert_eq!(
        broken_scope
            .mint(&key(), &EvidenceTarget::Trajectory)
            .unwrap_err(),
        EvidenceError::DigestMismatch
    );
}

#[test]
fn oversize_evidence_refuses_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let attempt = run.join("trials/p/t/rep-0/trial-0");
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    std::fs::write(attempt.join("patch.diff"), vec![b'x'; 16 * 1024 * 1024 + 1])
        .expect("write an oversize patch");
    assert_eq!(
        scope.mint(&key(), &EvidenceTarget::Patch).unwrap_err(),
        EvidenceError::Oversize,
        "an artifact past the whole-read cap refuses, never truncates silently"
    );

    std::fs::write(
        attempt.join("verify-0/verification.json"),
        vec![b'x'; 1024 * 1024 + 1],
    )
    .expect("write an oversize verification record");
    assert_eq!(
        scope
            .mint(&key(), &EvidenceTarget::Verification { generation: 0 })
            .unwrap_err(),
        EvidenceError::Oversize
    );
}

/// The phase-end capture target with a producer (an external agent's
/// retained transcript): it mints through the same descriptor-relative
/// custody and pages its bytes; artifact members carry no seal; an absent
/// artifact refuses NotFound at mint and an oversize whole-read one refuses
/// Oversize — never a fabricated or truncated reference.
#[test]
fn phase_end_capture_references_mint_and_page_bytes() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let attempt = run.join("trials/p/t/rep-0/trial-0");
    write_capture_artifacts(&attempt);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    let target = EvidenceTarget::ExternalTranscript;
    let reference = scope.mint(&key(), &target).expect("mint the target");
    assert!(!reference.sealed(), "artifact members carry no seal");
    let encoded = reference.encode().expect("encode");
    assert_eq!(
        EvidenceRef::decode(&encoded).expect("decode"),
        reference,
        "the phase-end reference round-trips"
    );
    let page = scope
        .artifact_bytes(&reference, BytePageRequest::default())
        .expect("page the member");
    assert!(
        page.content.contains("external agent transcript line"),
        "{target:?} serves its member bytes: {page:?}"
    );
    assert_eq!(page.next_offset, None);
    assert!(is_hex64(&page.sha256));

    // A whole-read member past the cap refuses oversize, never truncates
    // silently.
    std::fs::write(
        attempt.join("agent/stdout.txt"),
        vec![b'x'; 16 * 1024 * 1024 + 1],
    )
    .expect("write an oversize transcript");
    assert_eq!(
        scope
            .mint(&key(), &EvidenceTarget::ExternalTranscript)
            .unwrap_err(),
        EvidenceError::Oversize,
        "a whole-read member past the cap refuses, never truncates silently"
    );

    // Absent capture evidence refuses at mint: the serving edge omits the
    // target rather than publishing a fabricated reference.
    let bare_root = tempfile::tempdir().expect("tempdir");
    let bare_run = write_run(bare_root.path(), PLAN_JSON, true);
    let bare_scope = EvidenceScope::open(&bare_run, Disclosure::Full).expect("open scope");
    assert_eq!(
        bare_scope
            .mint(&key(), &EvidenceTarget::ExternalTranscript)
            .unwrap_err(),
        EvidenceError::NotFound,
        "the transcript is absent without an external agent"
    );
}

#[test]
fn row_pages_stop_visibly_at_the_byte_budget() {
    // started + 200 planned records (one ~9 KiB payload each) + stopped: a
    // full 500-row page would be ~1.7 MB of previews, over the budget.
    let root = tempfile::tempdir().expect("tempdir");
    let run_dir = root.path().join("run");
    let attempt = run_dir.join("trials/p/t/rep-0/trial-0");
    let big = Bytes::from(vec![b'y'; 9 * 1024]);
    let mut records = vec![started_record()];
    let mut blob_seq = 0_u32;
    for index in 0..200_u32 {
        records.push(TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 2_000 + i64::from(index),
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(index),
                appended: vec![Blob::stored(blob_seq, big.clone())],
                policy_records: Vec::new(),
                tools: None,
                sampling: Blob::stored(blob_seq + 1, Bytes::from_static(b"{}")),
                max_output_tokens: Some(16),
            }),
        });
        blob_seq += 2;
    }
    records.push(stopped_record(400_000));
    write_attempt(&attempt, records);
    seal_attempt(&attempt);
    std::fs::write(run_dir.join("plan.json"), PLAN_JSON).expect("write plan.json");

    let scope = EvidenceScope::open(&run_dir, Disclosure::Full).expect("open scope");
    let reference = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");
    let page = scope
        .trajectory_rows(
            &reference,
            RowPageRequest {
                offset: 0,
                limit: Some(500),
            },
        )
        .expect("budgeted page");
    assert!(
        page.truncated,
        "the page stops at the byte budget, visibly: {} rows",
        page.rows.len()
    );
    assert!(page.rows.len() < 202, "the budget cut the page early");
    assert_eq!(
        page.next_offset,
        Some(page.rows.len() as u64),
        "the next page resumes where the budget stopped"
    );
    let resumed = scope
        .trajectory_rows(
            &reference,
            RowPageRequest {
                offset: page.next_offset.expect("next page"),
                limit: Some(500),
            },
        )
        .expect("resumed page");
    assert!(!resumed.rows.is_empty(), "the remaining rows still serve");
    assert_eq!(
        resumed.offset + resumed.rows.len() as u64,
        202,
        "every record pages exactly once"
    );
}

#[test]
fn kind_mismatched_resolution_refuses_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    let trajectory = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint trajectory reference");
    let payload = scope
        .mint(
            &key(),
            &EvidenceTarget::TrajectoryPayload {
                seq: 1,
                role: "appended[0]".to_owned(),
            },
        )
        .expect("mint payload reference");
    let patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("mint patch reference");

    assert_eq!(
        scope
            .artifact_bytes(&trajectory, BytePageRequest::default())
            .unwrap_err(),
        EvidenceError::OutOfScope,
        "a trajectory reference is not an artifact"
    );
    assert_eq!(
        scope
            .trajectory_rows(&payload, RowPageRequest::default())
            .unwrap_err(),
        EvidenceError::OutOfScope,
        "a payload reference does not page rows"
    );
    assert_eq!(
        scope
            .trajectory_payload(&trajectory, BytePageRequest::default())
            .unwrap_err(),
        EvidenceError::OutOfScope,
        "a row reference does not page payload content"
    );
    assert_eq!(
        scope.trajectory_header(&patch).unwrap_err(),
        EvidenceError::OutOfScope,
        "an artifact reference has no trajectory header"
    );
}

#[test]
fn a_symlinked_attempt_component_refuses_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    // Replace the trial directory with a symlink: the eval writer never
    // creates symlinks, so the inspection walk refuses.
    let attempt = run.join("trials/p/t/rep-0/trial-0");
    let elsewhere = root.path().join("elsewhere");
    std::fs::rename(&attempt, &elsewhere).expect("move the attempt aside");
    std::os::unix::fs::symlink(&elsewhere, &attempt).expect("symlink the attempt");
    assert_eq!(
        scope.mint(&key(), &EvidenceTarget::Trajectory).unwrap_err(),
        EvidenceError::OutOfScope,
        "a symlinked attempt component refuses"
    );
    // The descriptor-relative artifact walk refuses it too.
    assert_eq!(
        scope.mint(&key(), &EvidenceTarget::Patch).unwrap_err(),
        EvidenceError::OutOfScope,
        "the custody walk refuses the symlinked component"
    );
}

/// The detached push model's producer→store→serve parity against the custody
/// edge's own reads: a trajectory package minted under custody pages the same
/// rows, previews, and payload windows the descriptor-custody scope serves,
/// with the raw-log digest carried as attested identity and the package bytes
/// as the reference's binding.
#[test]
fn a_detached_trajectory_package_round_trips_with_serving_parity() {
    use aiperf_eval::runs::evidence::detached::{self, AdmitOutcome, DetachedEvidenceStore};
    use sha2::Digest as _;
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    // The producer mints the package under custody; the reference binds the
    // exact package bytes and carries the seal state.
    let package = scope
        .mint_package(&key(), &EvidenceTarget::Trajectory)
        .expect("the trajectory package mints");
    assert_eq!(
        package.reference.digest(),
        format!("{:x}", sha2::Sha256::digest(&package.content)),
        "the reference binds the exact package bytes"
    );
    assert!(package.reference.sealed(), "the fixture attempt is sealed");

    // The frame codec round-trips losslessly.
    let frame = detached::encode_package(&package).expect("encode");
    let decoded = detached::decode_package(&frame).expect("decode");
    assert_eq!(decoded.reference, package.reference);
    assert_eq!(decoded.content, package.content);

    // The store admits and re-verifies at resolve.
    let mut store = DetachedEvidenceStore::new(root.path().join("evidence"), 7);
    assert_eq!(
        store.admit(7, decoded).expect("admit"),
        AdmitOutcome::Stored
    );
    let bytes = store.resolve(&package.reference).expect("resolve");
    let parsed = detached::parse_trajectory_package(&bytes).expect("parse");

    // Row pages match the custody edge's own validated read exactly, with
    // the raw trajectory digest carried as attested identity.
    let custody_rows = scope
        .trajectory_rows(
            &scope
                .mint(&key(), &EvidenceTarget::Trajectory)
                .expect("custody mint"),
            RowPageRequest::default(),
        )
        .expect("custody rows");
    let detached_rows =
        detached::trajectory_row_page(&parsed, RowPageRequest::default()).expect("detached rows");
    assert_eq!(detached_rows.rows, custody_rows.rows);
    assert_eq!(detached_rows.record_count, custody_rows.record_count);
    assert_eq!(
        detached_rows.trajectory_sha256, custody_rows.trajectory_sha256,
        "the attested raw-log digest survives the package"
    );
    assert!(detached_rows.sealed);
    // The served page marks which edge's verification posture applies.
    assert_eq!(
        custody_rows.attestation,
        aiperf_eval::runs::evidence::EvidenceAttestation::Custody
    );
    assert_eq!(
        detached_rows.attestation,
        aiperf_eval::runs::evidence::EvidenceAttestation::ProducerAttested
    );

    // Payload windows match the custody edge's full-content read.
    let payload_target = EvidenceTarget::TrajectoryPayload {
        seq: 1,
        role: "appended[1]".to_owned(),
    };
    let custody_payload = scope
        .trajectory_payload(
            &scope
                .mint(&key(), &payload_target)
                .expect("custody payload mint"),
            BytePageRequest::default(),
        )
        .expect("custody payload");
    let detached_payload =
        detached::trajectory_payload_page(&parsed, 1, "appended[1]", BytePageRequest::default())
            .expect("detached payload");
    assert_eq!(detached_payload, custody_payload);

    // The published per-payload references come from the package itself
    // (the real journey: an over-preview full payload mints a `seq:role`
    // reference sharing the package's digest and seal) — and the custody
    // edge mints the equivalent through its own validated read.
    let custody_trajectory = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("custody mint");
    let custody_payload_refs = scope
        .mint_payload_references(&key(), &custody_trajectory)
        .expect("the custody payload mint");
    let custody_payload_ref = custody_payload_refs
        .iter()
        .find(|(key, _)| key == "1:appended[1]")
        .map(|(_, reference)| reference.clone())
        .expect("the over-preview payload mints a reference on the custody edge");
    assert_eq!(
        custody_payload_ref.digest(),
        custody_trajectory.digest(),
        "a custody payload reference shares the trajectory's raw-log digest"
    );

    let published = package.payload_references();
    let payload_ref = published
        .iter()
        .find(|(key, _)| key == "1:appended[1]")
        .map(|(_, reference)| reference.clone())
        .expect("the package publishes the over-preview payload's reference");
    assert_eq!(
        payload_ref.digest(),
        package.reference.digest(),
        "a detached payload reference shares the package's digest"
    );
    let bytes = store.resolve(&payload_ref).expect("payload ref resolves");
    let parsed = detached::parse_trajectory_package(&bytes).expect("parse");
    let window = detached::trajectory_payload_page(
        &parsed,
        1,
        "appended[1]",
        BytePageRequest {
            offset: 0,
            limit: Some(16),
        },
    )
    .expect("window");
    assert_eq!(
        window.content.as_bytes(),
        &custody_payload.content.as_bytes()[..16]
    );
    assert_eq!(window.next_offset, Some(16));

    // An artifact target (the patch) mints byte-identically to the custody
    // mint and serves from the store.
    let custody_patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("custody patch mint");
    let patch_package = scope
        .mint_package(&key(), &EvidenceTarget::Patch)
        .expect("detached patch mint");
    assert_eq!(
        patch_package.reference.digest(),
        custody_patch.digest(),
        "the detached artifact binding is the custody binding"
    );
    assert_eq!(
        patch_package.reference.encode().expect("encode"),
        custody_patch.encode().expect("encode"),
        "the artifact reference is identical across edges"
    );
    store.admit(7, patch_package.clone()).expect("admit patch");
    let bytes = store
        .resolve(&patch_package.reference)
        .expect("resolve patch");
    let page = detached::artifact_content_page(
        &bytes,
        patch_package.reference.digest(),
        BytePageRequest::default(),
    );
    assert_eq!(
        page.content,
        String::from_utf8(patch_package.content).expect("utf8")
    );
}
