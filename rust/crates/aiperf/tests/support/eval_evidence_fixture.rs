// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for the permissioned-evidence suites: a real
//! `aiperf.trajectory/1` trial directory (written by the production
//! trajectory writer under a synthetic run directory) so both the
//! `aiperf-eval-evidence` helper suite and the web server's evidence-route suite
//! page the real validated format. The canary family proves what each
//! disclosure scope serves and never serves.
//!
//! Trajectory fixtures serve Unix-only evidence suites; capture artifacts
//! also serve the cross-platform terminal-run suite.

#[cfg(unix)]
use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;

#[cfg(unix)]
use aiperf_core::model::agent::limits::AgentCounters;
#[cfg(unix)]
use aiperf_core::model::agent::limits::AgentLimits;
#[cfg(unix)]
use aiperf_core::model::agent::limits::AgentTimeLedger;
#[cfg(unix)]
use aiperf_core::model::agent::limits::ChildLimits;
#[cfg(unix)]
use aiperf_core::model::agent::limits::TokenLimits;
#[cfg(unix)]
use aiperf_core::model::agent::spec::TrajectoryMode;
#[cfg(unix)]
use aiperf_core::model::agent::stop::AgentStopReason;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::AgentPath;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::Blob;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::ModelCallIndex;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::StartedEvent;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::StoppedEvent;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
#[cfg(unix)]
use aiperf_core::model::agent::trajectory::Usage;
#[cfg(unix)]
use aiperf_core::model::exchange::measure::FinishReason;
#[cfg(unix)]
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
#[cfg(unix)]
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
#[cfg(unix)]
use aiperf_eval::model::wire::trial::identity::TrialKey;
#[cfg(unix)]
use bytes::Bytes;

/// The canary family: one marker substring seeded across a prompt and a
/// message proves the redacted scope never serves raw content.
#[cfg(unix)]
pub(crate) const CANARY: &str = "CANARYEVIDENCE-9f8e7d6c-never-share";
/// A payload larger than the 8 KiB preview bound.
#[cfg(unix)]
pub(crate) const BIG_PAYLOAD_BYTES: usize = 9 * 1024;
/// The fixture run's Protected report hash key (fixed, so keyed pseudonyms
/// are stable within the test).
#[cfg(unix)]
pub(crate) const PLAN_JSON: &str = "{\"schema\":\"aiperf.eval/1\",\"report_hash_key\":\"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\"}";
/// A second run's plan: identical shape, different key bytes, so its scope
/// binding differs.
#[cfg(unix)]
pub(crate) const OTHER_PLAN_JSON: &str = "{\"schema\":\"aiperf.eval/1\",\"report_hash_key\":\"101112131415161718191a1b1c1d1e1f000102030405060708090a0b0c0d0e0f\"}";

#[cfg(unix)]
pub(crate) fn fixture_limits() -> AgentLimits {
    AgentLimits {
        max_parallel_tool_calls: std::num::NonZeroU8::MIN,
        enable_summarize: false,
        proactive_summarization_threshold: None,
        model_calls: NonZeroU32::new(4).expect("nonzero"),
        tool_calls: None,
        max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
        command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
        tokens: TokenLimits {
            uncached_input: None,
            cached_input: None,
            output: None,
            total: None,
        },
        context_tokens: None,
        wall_time_ns: None,
        working_time_ns: None,
        history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
        max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
        consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
        children: ChildLimits {
            max_live: 0,
            max_total: 0,
            max_depth: 0,
        },
    }
}

#[cfg(unix)]
pub(crate) fn started_record() -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq: 0,
        path: AgentPath::root(),
        at_ns: 1_000,
        event: TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("a".repeat(64)).expect("valid digest"),
            limits: fixture_limits(),
            parent_call: None,
            session_id: "session-1".to_owned(),
        })),
    }
}

#[cfg(unix)]
pub(crate) fn stopped_record(at_ns: i64) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq: 0,
        path: AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger {
                wall_time_ns: 5_000,
                queue_ns: 0,
                provision_ns: 0,
                backoff_ns: 0,
                sink_ns: 0,
            },
            counters: AgentCounters {
                model_calls: 1,
                tool_calls: 0,
                uncached_input_tokens: 6,
                cached_input_tokens: 4,
                output_tokens: 5,
                format_errors: 0,
            },
        })),
    }
}

/// started + planned(appended: [canary prompt, big payload], sampling) +
/// completed(message) + stopped. Blob sequence numbers are dense and unique
/// in allocation order (0..=3).
#[cfg(unix)]
pub(crate) fn fixture_records() -> Vec<TrajectoryRecord> {
    let root = AgentPath::root();
    let big = Bytes::from(vec![b'x'; BIG_PAYLOAD_BYTES]);
    vec![
        started_record(),
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 2_000,
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: vec![
                    Blob::stored(0, Bytes::from(format!("user prompt: {CANARY}"))),
                    Blob::stored(1, big),
                ],
                policy_records: Vec::new(),
                tools: None,
                sampling: Blob::stored(2, Bytes::from_static(b"{\"temperature\":0.7}")),
                max_output_tokens: Some(16),
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 3_000,
            event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: Blob::stored(3, Bytes::from(format!("assistant reply: {CANARY}"))),
                tool_calls: Vec::new(),
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 4,
                    completion_tokens: 5,
                },
                record_uuid: uuid::Uuid::nil(),
            }),
        },
        stopped_record(6_000),
    ]
}

/// Write a trial's trajectory through the production writer (create-new,
/// no-follow, digest-indexed), so the inspected bytes are the real format.
#[cfg(unix)]
pub(crate) fn write_attempt(attempt: &Path, records: Vec<TrajectoryRecord>) {
    std::fs::create_dir_all(attempt).expect("create the fixture attempt directory");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let store = TrajectoryStore::new();
        let sink = store
            .open(attempt, TrajectoryMode::Full, Default::default(), None)
            .await
            .expect("open sink");
        for record in records {
            sink.submit(record).await.expect("submit record");
        }
        sink.close().await.expect("close");
    });
}

/// Seal the trial with the flat writer's `trial.json` shape: the digest
/// and record count computed from the exact log bytes.
#[cfg(unix)]
pub(crate) fn seal_attempt(attempt: &Path) {
    use sha2::{Digest as _, Sha256};
    let log = std::fs::read(attempt.join("trajectory.jsonl")).expect("read log");
    let sha256 = format!("{:x}", Sha256::digest(&log));
    let records = log.iter().filter(|byte| **byte == b'\n').count();
    std::fs::write(
        attempt.join("trial.json"),
        serde_json::to_string(&serde_json::json!({
            "trajectory": { "sha256": sha256, "records": records },
        }))
        .expect("seal serializes"),
    )
    .expect("write trial.json");
}

/// One fixture run directory: `plan.json`, one trial (sealed unless
/// `sealed` is false), and the artifact members the artifact tests page.
#[cfg(unix)]
pub(crate) fn write_run(root: &Path, plan_json: &str, sealed: bool) -> PathBuf {
    let run = root.join("run");
    let attempt = run
        .join("trials")
        .join("p")
        .join("t")
        .join("rep-0")
        .join("trial-0");
    write_attempt(&attempt, fixture_records());
    if sealed {
        seal_attempt(&attempt);
    }
    std::fs::write(run.join("plan.json"), plan_json).expect("write plan.json");
    std::fs::write(
        attempt.join("patch.diff"),
        "diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-old\n+new\n",
    )
    .expect("write patch.diff");
    std::fs::write(
        attempt.join("records.jsonl"),
        "{\"record\":1}\n{\"record\":2}\n",
    )
    .expect("write records.jsonl");
    let verify = attempt.join("verify-0");
    std::fs::create_dir(&verify).expect("create verify-0");
    std::fs::write(
        verify.join("verification.json"),
        "{\"schema\":\"aiperf.eval.verification/1\",\"reward\":1.0}\n",
    )
    .expect("write verification.json");
    std::fs::write(verify.join("stdout.txt"), "verifier stdout line\n").expect("write stdout");
    std::fs::write(verify.join("stderr.txt"), "verifier stderr line\n").expect("write stderr");
    run
}

/// The phase-end capture artifact with a producer: the external agent's
/// retained transcript under `agent/`.
pub(crate) fn write_capture_artifacts(attempt: &Path) {
    let agent = attempt.join("agent");
    std::fs::create_dir(&agent).expect("create agent/");
    std::fs::write(agent.join("stdout.txt"), "external agent transcript line\n")
        .expect("write agent/stdout.txt");
}

/// The fixture trial's key.
#[cfg(unix)]
pub(crate) fn key() -> TrialKey {
    TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    }
}

#[cfg(unix)]
pub(crate) fn is_hex64(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
