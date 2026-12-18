// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure envelope bounds and confined projected-token filesystem controls.

use super::*;
use aiperf_eval::model::observe::identity::StreamSequence;

fn token_dir(bytes: &[u8]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("..revision")).unwrap();
    std::fs::write(dir.path().join("..revision/token"), bytes).unwrap();
    std::os::unix::fs::symlink("..revision", dir.path().join("..data")).unwrap();
    std::os::unix::fs::symlink("..data/token", dir.path().join("token")).unwrap();
    dir
}

fn decode_lines(body: &[u8]) -> Vec<ObservationEnvelope> {
    let text = std::str::from_utf8(body).expect("frames are utf-8");
    text.split('\n')
        .map(|line| ObservationEnvelope::decode(line.as_bytes()).expect("each line decodes"))
        .collect()
}

#[test]
fn run_id_reversibly_carries_the_eval_key_and_fails_closed_over_bound() {
    assert_eq!(
        detached_run_id_parts("evals-a", "run-1.example", &"a".repeat(36)).as_deref(),
        Some(format!("kube-evals-a~run-1.example~{}", "a".repeat(36)).as_str())
    );
    // A segment that could corrupt the single-segment encoding refuses.
    for (namespace, name, uid) in [
        ("evals~a", "run", "uid"),
        ("evals", "run/x", "uid"),
        ("", "run", "uid"),
        ("evals", "run", ""),
    ] {
        assert!(detached_run_id_parts(namespace, name, uid).is_none());
    }
    // A composite over the contract's identity bound refuses.
    let long_name = "a".repeat(bounds::MAX_ID_CHARS);
    assert!(detached_run_id_parts("evals-a", &long_name, "uid").is_none());
}

#[test]
fn batches_are_bounded_and_transport_order_is_preserved() {
    fn envelope(sequence: u64, padding: usize) -> ObservationEnvelope {
        EnvelopeDraft {
            run_id: "run-1".to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(sequence),
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "p".repeat(padding),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        }
        .into_envelope(StreamSequence(sequence))
    }

    // Frames of ~8 KiB: enough of them must split into multiple POST bodies,
    // each within the bound, in transport order with no loss.
    let frame = envelope(0, 8 * 1024).encode().unwrap();
    let per_batch = MAX_POST_BYTES / (frame.len() + 1);
    let total = 2 * per_batch + 1;
    let envelopes: Vec<_> = (0..total as u64)
        .map(|sequence| envelope(sequence, 8 * 1024))
        .collect();
    let (batches, unencodable) = pack_batches(envelopes);
    assert_eq!(unencodable, 0);
    assert_eq!(batches.len(), 3);
    for batch in &batches {
        assert!(batch.len() <= MAX_POST_BYTES);
    }
    let reassembled: Vec<ObservationEnvelope> = batches
        .iter()
        .flat_map(|batch| decode_lines(batch))
        .collect();
    assert_eq!(reassembled.len(), total);
    let sequences: Vec<u64> = reassembled.iter().map(|e| e.stream_sequence.0).collect();
    assert_eq!(sequences, (0..total as u64).collect::<Vec<_>>());

    // A frame over the contract's event-frame bound is a counted drop, never
    // a partial write.
    let (batches, unencodable) = pack_batches(vec![envelope(0, 128 * 1024)]);
    assert_eq!(unencodable, 1);
    assert!(batches.is_empty());
}

#[test]
fn projected_token_reads_follow_only_confined_internal_links() {
    // Rotation swaps the link target; the fresh per-request read follows it.
    let tokens = token_dir(b"first.payload.signature");
    let client = ObservationPushClient::new(
        "http://127.0.0.1:1",
        "kube-ns~name~uid".to_owned(),
        1,
        tokens.path().join("token"),
    )
    .unwrap();
    assert_eq!(client.token().unwrap(), "first.payload.signature");
    std::fs::create_dir(tokens.path().join("..rotated")).unwrap();
    std::fs::write(
        tokens.path().join("..rotated/token"),
        b"rotated.payload.signature",
    )
    .unwrap();
    std::fs::remove_file(tokens.path().join("..data")).unwrap();
    std::os::unix::fs::symlink("..rotated", tokens.path().join("..data")).unwrap();
    assert_eq!(client.token().unwrap(), "rotated.payload.signature");
    // Absolute escapes refuse before any read.
    std::fs::remove_file(tokens.path().join("token")).unwrap();
    std::os::unix::fs::symlink("/etc/hostname", tokens.path().join("token")).unwrap();
    assert!(client.token().is_err());
    std::fs::remove_file(tokens.path().join("token")).unwrap();
    std::os::unix::fs::symlink("../outside", tokens.path().join("token")).unwrap();
    assert!(client.token().is_err());
}
