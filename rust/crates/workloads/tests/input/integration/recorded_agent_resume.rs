// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Contract tests for persisted recorded-agent replay progress.

use std::collections::BTreeMap;

use aiperf_core::model::graph::driver::ReplayTaskIdentity;
use aiperf_workloads::graph::replay::{
    CompletedReplayTask, ReplayCheckpoint, ReplayResumeError, ReplayRunIdentity,
    ReplayTopologyFacts,
};

fn task() -> ReplayTaskIdentity {
    ReplayTaskIdentity {
        adapter: "pinchbench".into(),
        family: "pinchbench-openclaw".into(),
        task_id: "task_meeting_council_budget".into(),
        primary_role: None,
    }
}

#[test]
fn resume_requires_same_root_manifest_recordings_profiles_and_namespace() {
    let run = ReplayRunIdentity::for_checkpoint(
        "opaque-run-id",
        "replay-root-digest",
        "manifest-digest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording-a".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile-a".into(),
        )]),
        "secret cache namespace",
    );
    let checkpoint = ReplayCheckpoint::new(run.clone(), "manifest-digest").with_completed(
        task(),
        CompletedReplayTask::successful(0, "recording-a", "profile-a", "env-a", 4),
    );

    checkpoint
        .validate_resume(&run, &ReplayTopologyFacts::default())
        .expect("identical replay identity resumes");
    for changed in [
        ReplayRunIdentity::for_checkpoint(
            "opaque-run-id",
            "other-root",
            "manifest-digest",
            run.recording_digests().clone(),
            run.request_profile_digests().clone(),
            "secret cache namespace",
        ),
        ReplayRunIdentity::for_checkpoint(
            "opaque-run-id",
            "replay-root-digest",
            "other-manifest",
            run.recording_digests().clone(),
            run.request_profile_digests().clone(),
            "secret cache namespace",
        ),
        ReplayRunIdentity::for_checkpoint(
            "opaque-run-id",
            "replay-root-digest",
            "manifest-digest",
            BTreeMap::from([(
                "pinchbench:task_meeting_council_budget".into(),
                "other-recording".into(),
            )]),
            run.request_profile_digests().clone(),
            "secret cache namespace",
        ),
        ReplayRunIdentity::for_checkpoint(
            "opaque-run-id",
            "replay-root-digest",
            "manifest-digest",
            run.recording_digests().clone(),
            BTreeMap::from([(
                "pinchbench:task_meeting_council_budget".into(),
                "other-profile".into(),
            )]),
            "secret cache namespace",
        ),
        ReplayRunIdentity::for_checkpoint(
            "opaque-run-id",
            "replay-root-digest",
            "manifest-digest",
            run.recording_digests().clone(),
            run.request_profile_digests().clone(),
            "other namespace",
        ),
    ] {
        assert!(matches!(
            checkpoint.validate_resume(&changed, &ReplayTopologyFacts::default()),
            Err(ReplayResumeError::IdentityMismatch(_))
        ));
    }
}

#[test]
fn resume_skips_only_verified_successful_exact_tasks() {
    let run = ReplayRunIdentity::for_checkpoint(
        "opaque-run-id",
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        "secret",
    );
    let successful = CompletedReplayTask::successful(0, "recording", "profile", "env", 4);
    let partial = CompletedReplayTask::partial(0, "recording", "profile", "env", 3);
    assert!(successful.is_verified_success_for(&task(), 0, "recording", "profile", 4));
    assert!(!partial.is_verified_success_for(&task(), 0, "recording", "profile", 4));
    let checkpoint = ReplayCheckpoint::new(run, "manifest").with_completed(task(), successful);
    assert!(checkpoint.should_skip(&task(), 0, "recording", "profile", 4));
}

#[test]
fn resume_rejects_successful_low_count_without_submitted_evidence() {
    let completed: CompletedReplayTask = serde_json::from_value(serde_json::json!({
        "manifest_ordinal": 0,
        "source_digest": "recording",
        "request_profile_digest": "profile",
        "environment_digest": "env",
        "successful_call_count": 3,
        "classification": "successful",
        "artifact_offset_start": 0,
        "artifact_offset_end": 3,
    }))
    .expect("a task without a terminal reason reads as exhausted");

    assert!(!completed.is_verified_success_for(&task(), 0, "recording", "profile", 4));
}

#[test]
fn submitted_prefix_evidence_is_eligible_for_resume() {
    let output = tempfile::tempdir().expect("temporary checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let checkpoint = serde_json::json!({
        "version": 1,
        "segment_count": 1,
        "run_id": "opaque-run-id",
        "replay_root_digest": "root",
        "manifest_digest": "manifest",
        "recording_digests": {
            "pinchbench:task_meeting_council_budget": "recording"
        },
        "request_profile_digests": {
            "pinchbench:task_meeting_council_budget": "profile"
        },
        "environment_digests": {},
        "cache_namespace": "persisted namespace",
        "completed": [{
            "identity": task(),
            "completed": {
                "manifest_ordinal": 0,
                "source_digest": "recording",
                "request_profile_digest": "profile",
                "environment_digest": "environment",
                "successful_call_count": 3,
                "classification": "successful",
                "terminal_reason": "submitted",
                "artifact_offset_start": 0,
                "artifact_offset_end": 3
            }
        }]
    });
    std::fs::write(
        &path,
        serde_json::to_vec(&checkpoint).expect("serialize checkpoint fixture"),
    )
    .expect("write checkpoint fixture");
    let run = ReplayCheckpoint::restore_run_identity(
        &path,
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        BTreeMap::new(),
    )
    .expect("checkpoint fixture restores its run identity");
    let restored = ReplayCheckpoint::read_for_resume(&path, &run, &ReplayTopologyFacts::default())
        .expect("checkpoint fixture is readable");

    assert!(
        restored.should_skip(&task(), 0, "recording", "profile", 4),
        "submitted-prefix evidence verifies a low-count successful task"
    );
}

#[test]
fn resume_recovers_the_persisted_namespace_before_validating_an_unseeded_run() {
    let output = tempfile::tempdir().expect("temporary checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let run = ReplayRunIdentity::for_checkpoint(
        "opaque-run-id",
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        "persisted namespace",
    );
    ReplayCheckpoint::new(run, "manifest")
        .with_completed(
            task(),
            CompletedReplayTask::successful(0, "recording", "profile", "environment", 4),
        )
        .write_atomic(&path)
        .expect("checkpoint is durable before warmup");
    let resumed = ReplayCheckpoint::restore_run_identity(
        &path,
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        BTreeMap::new(),
    )
    .expect("resume uses the persisted raw namespace instead of minting another one");
    assert_eq!(
        resumed.label(),
        "opaque-run-id",
        "resume must restore the cleanup-scoping run id persisted before warmup"
    );
    let checkpoint =
        ReplayCheckpoint::read_for_resume(&path, &resumed, &ReplayTopologyFacts::default())
            .expect("unseeded second invocation validates");
    assert_eq!(
        checkpoint.run.cache_namespace_digest(),
        resumed.cache_namespace_digest()
    );
    assert!(checkpoint.should_skip(&task(), 0, "recording", "profile", 4));

    let changed_profile = ReplayCheckpoint::restore_run_identity(
        &path,
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "changed-profile".into(),
        )]),
        BTreeMap::new(),
    )
    .expect("only the namespace is recovered from protected checkpoint state");
    assert!(
        ReplayCheckpoint::read_for_resume(&path, &changed_profile, &ReplayTopologyFacts::default())
            .is_err()
    );
}

#[test]
fn segment_ordinal_persists_across_accepted_resume_segments() {
    // The segment ordinal is the compare-side evidence that a run's
    // top-level artifacts cover only its latest resume segment: a fresh run
    // is segment 1, each accepted resume with skipped verified work opens
    // the next segment.
    let output = tempfile::tempdir().expect("temporary checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let run = ReplayRunIdentity::for_checkpoint(
        "opaque-run-id",
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        "persisted namespace",
    );
    ReplayCheckpoint::new(run, "manifest")
        .write_atomic(&path)
        .expect("checkpoint is durable before warmup");
    let restored = ReplayCheckpoint::restore_run_identity(
        &path,
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        BTreeMap::new(),
    )
    .expect("run identity restores");
    let mut checkpoint =
        ReplayCheckpoint::read_for_resume(&path, &restored, &ReplayTopologyFacts::default())
            .expect("fresh checkpoint validates for resume");
    assert_eq!(checkpoint.segment_count, 1, "the initial run is segment 1");
    checkpoint.begin_resumed_segment();
    checkpoint
        .write_atomic(&path)
        .expect("the accepted segment ordinal persists before resumed work");
    let reloaded =
        ReplayCheckpoint::read_for_resume(&path, &restored, &ReplayTopologyFacts::default())
            .expect("the persisted segment validates for a further resume");
    assert_eq!(reloaded.segment_count, 2);

    let disk: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read checkpoint")).expect("parses");
    assert_eq!(disk["version"], serde_json::json!(1));
    assert_eq!(disk["segment_count"], serde_json::json!(2));
}

#[test]
fn resume_rejects_duplicate_vector_task_identities() {
    let output = tempfile::tempdir().expect("temporary checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let replay_task = task();
    let completed = CompletedReplayTask::successful(0, "recording", "profile", "environment", 4);
    let checkpoint = serde_json::json!({
        "version": 1,
        "segment_count": 1,
        "run_id": "opaque-run-id",
        "replay_root_digest": "root",
        "manifest_digest": "manifest",
        "recording_digests": { "pinchbench:task_meeting_council_budget": "recording" },
        "request_profile_digests": { "pinchbench:task_meeting_council_budget": "profile" },
        "environment_digests": {},
        "cache_namespace": "persisted namespace",
        "completed": [
            { "identity": replay_task, "completed": completed },
            { "identity": replay_task, "completed": completed }
        ],
    });
    std::fs::write(
        &path,
        serde_json::to_vec(&checkpoint).expect("serialize duplicate checkpoint"),
    )
    .expect("write duplicate checkpoint");

    let run = ReplayCheckpoint::restore_run_identity(
        &path,
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        BTreeMap::new(),
    )
    .expect_err("duplicate entries must fail before identity recovery");
    assert!(run.to_string().contains("duplicate task identity"));
}

#[test]
fn resume_rejects_zero_and_future_checkpoint_schema_versions() {
    let output = tempfile::tempdir().expect("temporary checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let run = ReplayRunIdentity::for_checkpoint(
        "opaque-run-id",
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        "persisted namespace",
    );
    ReplayCheckpoint::new(run.clone(), "manifest")
        .write_atomic(&path)
        .expect("write current checkpoint");
    let mut checkpoint: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read checkpoint"))
            .expect("parse checkpoint");

    for version in [0, 2] {
        checkpoint["version"] = serde_json::json!(version);
        std::fs::write(
            &path,
            serde_json::to_vec(&checkpoint).expect("serialize versioned checkpoint"),
        )
        .expect("write versioned checkpoint");
        assert!(
            ReplayCheckpoint::read_for_resume(&path, &run, &ReplayTopologyFacts::default())
                .is_err()
        );
    }
}

#[test]
fn resume_refuses_a_topology_facts_mismatch() {
    let output = tempfile::tempdir().expect("temporary checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let run = ReplayRunIdentity::for_checkpoint(
        "opaque-run-id",
        "root",
        "manifest",
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "recording".into(),
        )]),
        BTreeMap::from([(
            "pinchbench:task_meeting_council_budget".into(),
            "profile".into(),
        )]),
        "persisted namespace",
    );
    let written_facts = ReplayTopologyFacts {
        hardware: Some("8xH100 SXM".into()),
        cache_isolation_mode: Some("first_message_prefix".into()),
        ..ReplayTopologyFacts::default()
    };
    ReplayCheckpoint::new(run.clone(), "manifest")
        .with_topology_facts(written_facts.clone())
        .write_atomic(&path)
        .expect("checkpoint with topology facts is durable");

    let restored = ReplayCheckpoint::read_for_resume(&path, &run, &written_facts)
        .expect("identical topology facts resume the comparability-eligible join");
    assert_eq!(restored.topology_facts, written_facts);

    for changed in [
        ReplayTopologyFacts {
            hardware: Some("4xB200".into()),
            ..written_facts.clone()
        },
        ReplayTopologyFacts {
            cache_isolation_mode: Some("off".into()),
            ..written_facts.clone()
        },
        ReplayTopologyFacts {
            hardware: None,
            ..written_facts.clone()
        },
        ReplayTopologyFacts::default(),
    ] {
        assert!(
            matches!(
                ReplayCheckpoint::read_for_resume(&path, &run, &changed),
                Err(ReplayResumeError::IdentityMismatch(_))
            ),
            "changed topology facts {changed:?} must refuse the join; \
             the resumed run begins a separately attributed segment instead"
        );
    }
}
