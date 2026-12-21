// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Focused boundary tests for the hosted scheduled executor's contracts.

use aiperf_core::clock::{Clock, SimClock};
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_workloads::adaptive::{SlotPool, intervals::Constant};
use aiperf_workloads::hosted::scheduled::*;
use aiperf_workloads::hosted::*;
use aiperf_workloads::scheduled_phase::adaptive::adaptive_runtime_extension;
use std::{cell::RefCell, rc::Rc};

/// A scheduled phase's record labels with a recognizable identity.
fn record_phase(
    phase: aiperf_core::model::metrics::Phase,
    name: &str,
    phase_index: usize,
) -> aiperf_workloads::hosted::executor::ScheduledRecordPhase {
    aiperf_workloads::hosted::executor::ScheduledRecordPhase {
        schedule_clock: None,
        phase,
        identity: Rc::new(aiperf_core::model::metrics::ingest::RecordPhaseIdentity {
            phase_index: Some(phase_index),
            phase_name: Some(name.into()),
            phase_kind: Some(name.to_owned().into()),
            profiling_index: None,
        }),
    }
}

fn extension() -> Rc<aiperf_workloads::scheduled_phase::adaptive::AdaptiveRuntimeExtension> {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "profiling", "duration": 3.0, "concurrency": 2, "exclude_from_results": false,
        "adaptive_scale": {"control_variable": "concurrency", "minimum": 1, "maximum": 2,
          "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
          "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
          "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
          "step_percent": 0.0, "sla_filters": [{"metric_tag": "request_latency", "stat": "p95", "op": "le", "threshold": 100.0}]}
    })).unwrap();
    adaptive_runtime_extension(
        &phase,
        "proof",
        std::path::Path::new("/unused"),
        Some(0),
        Some(0),
        None,
        Rc::new(RefCell::new(Box::new(Constant::new(1.0).unwrap()))),
        Some(Rc::new(SlotPool::new(2))),
        None,
        None,
        None,
        None,
    )
    .unwrap()
    .unwrap()
}

#[test]
fn adaptive_summary_failures_are_labelled_and_never_measured_but_hidden() {
    let temp = tempfile::tempdir().unwrap();
    let dir = aiperf_core::model::metrics::phase_export_dir(temp.path(), "profiling").unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("adaptive_scale_summary.json");
    let check = |label: &str| {
        let outcome = adaptive_outcome(temp.path(), None, Some("profiling"), Some(10)).unwrap();
        assert_eq!(outcome.status, label);
        assert_eq!(outcome.final_control_value, None);
        assert_eq!(outcome.control_variable, "not_measured");
        assert_eq!(outcome.correlation.wall_clock_origin_ns, None);
    };
    check("summary_read_failed");
    std::fs::write(&path, b"not json").unwrap();
    check("summary_invalid");
    std::fs::write(&path, br#"{"status":"completed"}"#).unwrap();
    check("summary_invalid");
    let file = std::fs::File::create(&path).unwrap();
    file.set_len(MAX_ADAPTIVE_SUMMARY_BYTES + 1).unwrap();
    check("summary_too_large");
    std::fs::write(
        &path,
        br#"{"status":"completed","control_variable":"concurrency","control_value":3.0}"#,
    )
    .unwrap();
    let outcome = adaptive_outcome(temp.path(), None, Some("profiling"), Some(10)).unwrap();
    assert_eq!(outcome.final_control_value, Some(3.0));
    assert_eq!(outcome.status, "completed");
}

#[cfg(unix)]
#[test]
fn adaptive_summary_refuses_symlink_leaf_and_phase_directory() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let dir = aiperf_core::model::metrics::phase_export_dir(temp.path(), "profiling").unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let target = temp.path().join("target.json");
    std::fs::write(
        &target,
        br#"{"status":"completed","control_variable":"concurrency","control_value":3.0}"#,
    )
    .unwrap();
    let path = dir.join("adaptive_scale_summary.json");
    symlink(&target, &path).unwrap();
    assert_eq!(
        read_adaptive_summary(temp.path(), None, "profiling").unwrap_err(),
        "summary_read_failed"
    );
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    symlink(temp.path(), &dir).unwrap();
    assert_eq!(
        read_adaptive_summary(temp.path(), None, "profiling").unwrap_err(),
        "summary_symlink_refused"
    );
}

#[test]
fn runtime_mapping_keeps_contract_and_execution_causes_separate() {
    let state = crate::hosted::executor::State::default();
    let fault =
        anyhow::Error::new(crate::hosted::ContractViolation::Poisoned).context("dispatch failed");
    assert!(matches!(
        runtime_error(fault, &state),
        EmbedError::Contract(crate::hosted::ContractViolation::Poisoned)
    ));
    let fault = anyhow::Error::new(EmbedError::Contract(
        crate::hosted::ContractViolation::Poisoned,
    ))
    .context("scheduler failed");
    assert!(matches!(
        runtime_error(fault, &state),
        EmbedError::Contract(crate::hosted::ContractViolation::Poisoned)
    ));
    let error = runtime_error(
        anyhow::anyhow!("failed_request_threshold").context("phase execution"),
        &state,
    );
    assert!(matches!(&error, EmbedError::Execution(_)));
    assert_eq!(error.to_string(), "execution");
    let mut state = crate::hosted::executor::State::default();
    // Simulate the first fault being retained by an already-created executor.
    assert!(
        state
            .error
            .replace(crate::hosted::ContractViolation::NotStarted)
            .is_none()
    );
    assert!(matches!(
        runtime_error(anyhow::anyhow!("secondary scheduler symptom"), &state),
        EmbedError::Contract(crate::hosted::ContractViolation::NotStarted)
    ));
}

#[test]
fn issue_scope_does_not_follow_a_successor_started_before_dispatch_poll() {
    use aiperf_core::model::exchange::dispatch::RequestObserver;
    let state = Rc::new(RefCell::new(crate::hosted::executor::State::default()));
    let warm_phase = record_phase(aiperf_core::model::metrics::Phase::Warmup, "warmup", 0);
    let profile_phase = record_phase(
        aiperf_core::model::metrics::Phase::Profiling,
        "profiling",
        1,
    );
    let warm = PhaseScope {
        state: state.clone(),
        issued: Default::default(),
        in_results: false,
        collect_adaptive: false,
        has_credit_timestamp: true,
        scheduled_phase: warm_phase.clone(),
    };
    let profile = PhaseScope {
        state: state.clone(),
        issued: Default::default(),
        in_results: true,
        collect_adaptive: true,
        has_credit_timestamp: true,
        scheduled_phase: profile_phase.clone(),
    };
    let warm_id = uuid::Uuid::from_u128(1);
    let profile_id = uuid::Uuid::from_u128(2);
    warm.on_arrival(warm_id, 0, 1, 1);
    // The successor arrives before either dispatch future has been polled.
    profile.on_arrival(profile_id, 7, 1, 1);
    let state = state.borrow();
    let warm = state
        .issued_scopes
        .get(&crate::hosted::RequestId::from_uuid_bytes(
            *warm_id.as_bytes(),
        ))
        .unwrap();
    assert_eq!(warm.issued_ns, 0);
    assert!(warm.has_credit_timestamp);
    assert_eq!(warm.worker_drop_ns, None);
    assert!(!warm.in_results);
    assert!(!warm.collect_adaptive);
    assert_eq!(warm.scheduled_phase.as_ref(), Some(&warm_phase));
    let profile = state
        .issued_scopes
        .get(&crate::hosted::RequestId::from_uuid_bytes(
            *profile_id.as_bytes(),
        ))
        .unwrap();
    assert_eq!(profile.issued_ns, 7);
    assert!(profile.has_credit_timestamp);
    assert_eq!(profile.worker_drop_ns, None);
    assert!(profile.in_results);
    assert!(profile.collect_adaptive);
    assert_eq!(profile.scheduled_phase.as_ref(), Some(&profile_phase));
}

#[test]
fn virtual_adaptive_builder_omits_wall_clock_and_is_deterministic() {
    let extension = extension();
    let run = |wall_clock_origin_ns: Option<i64>| {
        let directory = tempfile::tempdir().unwrap();
        let mut config = extension.config.clone();
        config.artifact_dir = directory.path().to_owned();
        config.correlation.runtime_origin_ns = wall_clock_origin_ns.map(|_| 123);
        config.correlation.wall_clock_origin_ns = wall_clock_origin_ns;
        let built = aiperf_workloads::scheduling::adaptive::build_adaptive_with_origins(
            config,
            Rc::new(SimClock::new_at(123)),
            123,
            123,
            Rc::new(PhaseScope {
                state: Default::default(),
                issued: Default::default(),
                in_results: true,
                collect_adaptive: false,
                has_credit_timestamp: true,
                scheduled_phase: record_phase(
                    aiperf_core::model::metrics::Phase::Profiling,
                    "profiling",
                    0,
                ),
            }),
            extension.intervals.clone(),
            extension.session_slots.clone(),
            None,
            None,
        )
        .unwrap();
        built.scale.start().unwrap();
        built.scale.complete_phase().unwrap();
        std::fs::read_to_string(directory.path().join("adaptive_scale_events.jsonl")).unwrap()
    };
    let first = run(None);
    let second = run(None);
    let hosted_diagnostic_origin = run(Some(0));
    for events in [&first, &second, &hosted_diagnostic_origin] {
        let event: serde_json::Value =
            serde_json::from_str(events.lines().next().expect("started event")).unwrap();
        for field in ["timestamp", "timestamp_ns"] {
            assert_eq!(
                event[field].as_i64(),
                Some(123),
                "schema-v2 {field} stays on the deterministic runtime timeline: {event}"
            );
        }
        assert!(
            event["timestamp_utc"].is_null(),
            "a virtual runtime timestamp is not a UTC projection: {event}"
        );
    }
    assert_eq!(
        first, second,
        "identical virtual input must emit identical bytes"
    );
    assert_eq!(
        first, hosted_diagnostic_origin,
        "a hosted placeholder wall origin cannot change virtual artifact bytes"
    );
}

#[test]
fn real_adaptive_builder_projects_wall_clock_through_candidates_and_sustain() {
    const WALL_ORIGIN_NS: i64 = 1_700_000_000_000_000_000;

    // Exercise real-clock projection semantics on an explicitly advanced
    // timeline, without an ambient-clock read or authored real-time wait.
    struct ProjectionClock(Rc<SimClock>);
    impl Clock for ProjectionClock {
        fn now_ns(&self) -> i64 {
            self.0.now_ns()
        }

        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            self.0.clone().sleep(duration_ns)
        }

        fn drive(
            self: Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            self.0.clone().drive(body)
        }
    }

    let extension = extension();
    let directory = tempfile::tempdir().unwrap();
    let mut config = extension.config.clone();
    config.artifact_dir = directory.path().to_owned();
    let timeline = Rc::new(SimClock::new_at(123));
    let clock = Rc::new(ProjectionClock(timeline.clone()));
    let runtime_origin_ns = clock.now_ns();
    config.correlation.runtime_origin_ns = Some(runtime_origin_ns);
    config.correlation.wall_clock_origin_ns = Some(WALL_ORIGIN_NS);
    let built = aiperf_workloads::scheduling::adaptive::build_adaptive_with_origins(
        config,
        clock.clone(),
        runtime_origin_ns,
        runtime_origin_ns,
        Rc::new(PhaseScope {
            state: Default::default(),
            issued: Default::default(),
            in_results: true,
            collect_adaptive: false,
            has_credit_timestamp: true,
            scheduled_phase: record_phase(
                aiperf_core::model::metrics::Phase::Profiling,
                "profiling",
                0,
            ),
        }),
        extension.intervals.clone(),
        extension.session_slots.clone(),
        None,
        None,
    )
    .unwrap();
    built.scale.start().unwrap();

    let observe = |id: uuid::Uuid, latency_ns: i64| {
        let arrival_ns = clock.now_ns();
        let mut sampler = built.scale.sampler().borrow_mut();
        sampler.on_arrival(id, arrival_ns);
        sampler.on_token(id, arrival_ns + latency_ns);
        sampler.on_terminal(
            id,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            arrival_ns + latency_ns,
        );
    };
    observe(uuid::Uuid::nil(), 10_000_000);
    timeline.advance_to(runtime_origin_ns + 1_000_000_000);
    built.scale.assess_once().unwrap();
    observe(uuid::Uuid::from_u128(1), 200_000_000);
    timeline.advance_to(runtime_origin_ns + 2_000_000_000);
    built.scale.assess_once().unwrap();
    built.scale.complete_phase().unwrap();

    let events: Vec<serde_json::Value> =
        std::fs::read_to_string(directory.path().join("adaptive_scale_events.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    assert!(
        events
            .iter()
            .any(|event| { event["event"] == "sustain_started" })
    );
    let mut previous_timestamp_ns = WALL_ORIGIN_NS;
    for event in events {
        let timestamp_ns = event["timestamp_ns"].as_i64().unwrap();
        assert!(timestamp_ns >= previous_timestamp_ns, "{event}");
        assert_eq!(event["timestamp"].as_i64(), Some(timestamp_ns));
        assert!(event["timestamp_utc"].is_string(), "{event}");
        previous_timestamp_ns = timestamp_ns;
    }

    let summary: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join("adaptive_scale_summary.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["schema_version"], 2);
    assert!(summary["sustain_started_at"].as_i64().unwrap() >= WALL_ORIGIN_NS);
    let candidates = summary["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 2, "{summary}");
    for candidate in candidates {
        assert!(candidate["start_ns"].as_i64().unwrap() >= WALL_ORIGIN_NS);
        assert!(candidate["end_ns"].as_i64().unwrap() >= WALL_ORIGIN_NS);
        assert!(candidate["start_ts"].is_string(), "{candidate}");
        assert!(candidate["end_ts"].is_string(), "{candidate}");
    }
}

#[cfg(unix)]
#[test]
fn a_failed_scope_claim_removes_nothing_and_leaves_the_link_target_untouched() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("keep.txt"), b"untouched").unwrap();
    // `a` already exists, so it is not created by this call; `a/b` is a link,
    // so the exclusive leaf claim fails. A rollback that removed by pathname
    // could follow `b` and delete the target.
    std::fs::create_dir(root.path().join("a")).unwrap();
    symlink(outside.path(), root.path().join("a").join("b")).unwrap();
    let error = create_scoped_artifact_dir(root.path(), "a/b").unwrap_err();
    let text = error.to_string();
    assert!(text.contains("link"), "{text}");
    assert_eq!(
        std::fs::read(outside.path().join("keep.txt")).unwrap(),
        b"untouched"
    );
    assert!(root.path().join("a").is_dir());
}

#[test]
fn a_partial_claim_names_the_directories_it_left_behind() {
    let error = note_leftover_scope_dirs(
        crate::hosted::EmbedError::Unsupported {
            what: "adaptive artifact scope".into(),
            why: "boom".into(),
        },
        &[std::path::PathBuf::from("/tmp/root/fork-0")],
    );
    let text = error.to_string();
    assert!(
        text.contains("created by this call and left in place"),
        "{text}"
    );
    assert!(text.contains("/tmp/root/fork-0"), "{text}");
}

#[test]
fn a_refusal_names_the_prefix_that_failed() {
    // `a` exists and `a/b` is a regular file, so the walk stops at `a/b`. The
    // refusal names that prefix, not a reconstructed scope path.
    let blocked = tempfile::tempdir().unwrap();
    std::fs::create_dir(blocked.path().join("a")).unwrap();
    std::fs::write(blocked.path().join("a").join("b"), b"file").unwrap();
    let error = create_scoped_artifact_dir(blocked.path(), "a/b/c").unwrap_err();
    let text = error.to_string();
    let failing = blocked.path().join("a").join("b");
    assert!(text.contains(&failing.display().to_string()), "{text}");
    assert!(
        !text.contains(&failing.join("c").display().to_string()),
        "the refusal must name the prefix that failed, not the whole scope: {text}"
    );
    assert_eq!(std::fs::read(&failing).unwrap(), b"file");
}

#[cfg(unix)]
#[test]
fn a_component_swapped_for_a_link_after_the_claim_is_refused_and_untouched() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("keep.txt"), b"untouched").unwrap();
    create_scoped_artifact_dir(root.path(), "a/b/p0").unwrap();
    // A component is replaced by a link after the first participant claimed it.
    std::fs::remove_dir_all(root.path().join("a").join("b")).unwrap();
    symlink(outside.path(), root.path().join("a").join("b")).unwrap();
    let error = create_scoped_artifact_dir(root.path(), "a/b/p1").unwrap_err();
    let failing = root.path().join("a").join("b");
    assert!(
        error.to_string().contains(&failing.display().to_string()),
        "{error}"
    );
    // Nothing was created through the link and nothing was removed.
    let mut entries: Vec<_> = std::fs::read_dir(outside.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    entries.sort();
    assert_eq!(entries, vec![std::ffi::OsString::from("keep.txt")]);
    assert_eq!(
        std::fs::read(outside.path().join("keep.txt")).unwrap(),
        b"untouched"
    );
    assert!(
        std::fs::symlink_metadata(&failing)
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[cfg(unix)]
#[test]
fn a_claimant_that_fails_never_removes_a_prefix_another_participant_joined() {
    let root = tempfile::tempdir().unwrap();
    // Participant Y owns `f/q`; the shared prefix `f` was created by Y's claim.
    create_scoped_artifact_dir(root.path(), "f/q").unwrap();
    // Participant X creates `f/g`, then fails on an over-long component.
    let too_long = "x".repeat(300);
    let scope = format!("f/g/{too_long}/p0");
    let error = create_scoped_artifact_dir(root.path(), &scope).unwrap_err();
    let text = error.to_string();
    let left = root.path().join("f").join("g");
    assert!(
        text.contains(&format!("inspect before removing): {}", left.display())),
        "{text}"
    );
    // A shared prefix may hold another participant's artifacts by now, so the
    // diagnostic must not claim the directories are empty.
    assert!(!text.contains("left empty"), "{text}");
    // Nothing X created or joined was removed.
    assert!(root.path().join("f").join("q").is_dir());
    assert!(left.is_dir());
}

#[cfg(unix)]
#[test]
fn a_prefix_swapped_for_a_link_inside_a_failing_claim_is_never_removed_through() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    // An empty directory outside the root, at the pathname a rollback that
    // removes `<root>/a/b` by name would resolve to once `a` is a link.
    std::fs::create_dir(outside.path().join("b")).unwrap();
    let too_long = "x".repeat(300);
    let scope = format!("a/b/{too_long}/p0");
    let swapped = root.path().join("a");
    let moved = root.path().join("a-moved");
    let mut steps = Vec::new();
    // The claim creates `a`, then `a/b`; after `a` exists it is replaced by a
    // link to `outside`, and the claim fails later on the over-long component.
    let error = claim_scope(root.path(), &scope, |created| {
        steps.push(created.to_owned());
        if created == swapped {
            std::fs::rename(&swapped, &moved).unwrap();
            symlink(outside.path(), &swapped).unwrap();
        }
    })
    .unwrap_err();
    assert_eq!(
        steps,
        vec![swapped.clone(), swapped.join("b")],
        "the swap must happen inside the claim, between two created prefixes"
    );
    // A pathname `remove_dir` of the recorded prefixes would have removed
    // `outside/b` through the link.
    assert!(
        outside.path().join("b").is_dir(),
        "a failed claim removed a directory through a substituted link: {error}"
    );
    assert!(
        std::fs::symlink_metadata(&swapped)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(
        moved.join("b").is_dir(),
        "the claim's own prefixes stay in place"
    );
    assert!(
        error.to_string().contains("left in place"),
        "the refusal lists what it left: {error}"
    );
}

#[cfg(unix)]
#[test]
fn a_dangling_link_at_the_artifact_root_is_reported_as_the_root() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("artifacts");
    std::os::unix::fs::symlink(parent.path().join("missing"), &root).unwrap();
    let error = create_scoped_artifact_dir(&root, "participant-0").unwrap_err();
    let text = error.to_string();
    assert!(text.contains("artifacts.dir root"), "{text}");
    assert!(text.contains(&root.display().to_string()), "{text}");
    assert!(
        !text.contains("participant position"),
        "the root is not a participant position: {text}"
    );
    assert!(!parent.path().join("missing").exists());
}

// ---------- KNOWN DIVERGENCE: a fork does not re-derive an inferred control.max ----------
//
// Config v2 infers an omitted adaptive `control.max` at preparation: the
// authored concurrency for a `prefill_concurrency` control, otherwise
// `max(concurrency, min) * 8`. The lowered `AdaptiveScaleSpec` keeps no
// "inferred" marker, so a fork that changes concurrency keeps the maximum that
// was inferred from the OLD concurrency, where re-preparing the document at the
// new concurrency infers a new one. The fork's ceiling can therefore be
// refused, higher, or lower than a re-preparation's. A document that AUTHORS
// `control.max` is unaffected and is covered by
// `fork_refuses_an_adaptive_bound_that_repreparation_refuses`. These tests pin
// the CURRENT behaviour so the gap is visible; once the fork re-derives an
// inferred adaptive maximum, update all three tests to assert equality.

fn adaptive_inferred_max_document(
    control: &str,
    concurrency: u32,
    artifacts: &std::path::Path,
) -> String {
    let mut phase = serde_json::json!({
        "type": "concurrency", "name": "profiling", "duration": 2.0,
        "concurrency": concurrency, "exclude_from_results": false,
        "adaptive_scale": {
            "enabled": true, "control_variable": control, "min_concurrency": 1,
            "assessment_period": 1.0, "sustain_duration": 1.0,
            "min_completed_requests": 1,
            "strategy": {"type": "ramp_until_fail", "step_policy": "sla_margin",
                         "base_step": 1, "max_step_multiplier": 1}
        },
        "sla": {"request_latency": {"p95": {"le": 100.0}}}
    });
    if control == "prefill_concurrency" {
        phase["prefill_concurrency"] = 4.into();
    }
    let mut value = serde_json::json!({"schemaVersion":"2.0", "randomSeed":71, "benchmark":{
        "model":"mock-model",
        "endpoint":{"type":"chat", "url":"http://127.0.0.1:9", "streaming": true},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"synthetic", "entries":3, "prompts":{"isl":8,"osl":3}},
        "server_metrics":{"enabled":false}, "phases":[phase]
    }});
    value["benchmark"]["artifacts"] = serde_json::json!({"dir": artifacts});
    value.to_string()
}

fn prepare_text(
    document: &str,
) -> Result<crate::hosted::PreparedWorkload, crate::hosted::EmbedError> {
    crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(document),
            overrides: crate::hosted::RunOverrides::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
}

fn concurrency_overlay(concurrency: usize) -> aiperf_workloads::hosted::LoadOverlay {
    let mut value = aiperf_workloads::hosted::LoadOverlay::default();
    value.concurrency = std::num::NonZeroUsize::new(concurrency);
    value
}

/// KNOWN DIVERGENCE (item 22), case 1: prefill control, `control.max` omitted.
/// Preparation at concurrency 32 infers max = 32; re-preparing at concurrency 8
/// infers 8 and is accepted, but a fork to 8 keeps 32 and is REFUSED.
#[test]
fn known_divergence_fork_refuses_an_inferred_prefill_max_that_reprepare_accepts() {
    let dir = tempfile::tempdir().unwrap();
    let prepared = prepare_text(&adaptive_inferred_max_document(
        "prefill_concurrency",
        32,
        dir.path(),
    ))
    .expect("the base document prepares");
    assert_eq!(prepared.adaptive_maxima(), vec![32.0], "inferred from 32");

    let reprepared = prepare_text(&adaptive_inferred_max_document(
        "prefill_concurrency",
        8,
        dir.path(),
    ))
    .expect("re-preparing at concurrency 8 is accepted");
    assert_eq!(
        reprepared.adaptive_maxima(),
        vec![8.0],
        "re-preparation infers the maximum from the new concurrency"
    );

    let Err(crate::hosted::EmbedError::Unsupported { what, why }) =
        prepared.fork(&concurrency_overlay(8))
    else {
        panic!("current behaviour: the fork keeps the old inferred maximum and is refused");
    };
    assert_eq!(what, "load overlay concurrency");
    assert!(
        why.contains("control.max (32)") && why.contains("concurrency (8)"),
        "the refusal names the stale inferred maximum: {why}"
    );
}

/// KNOWN DIVERGENCE (item 22), case 2 (silent): concurrency control,
/// `control.max` omitted, concurrency 4 -> 2. Preparation at 4 infers
/// max(4, 1) * 8 = 32; re-preparing at 2 infers 16, but the fork keeps 32.
#[test]
fn known_divergence_fork_keeps_an_inferred_concurrency_ceiling_that_reprepare_lowers() {
    let dir = tempfile::tempdir().unwrap();
    let prepared = prepare_text(&adaptive_inferred_max_document(
        "concurrency",
        4,
        dir.path(),
    ))
    .expect("the base document prepares");
    assert_eq!(prepared.adaptive_maxima(), vec![32.0], "inferred from 4");

    let forked = prepared
        .fork(&concurrency_overlay(2))
        .expect("a lower concurrency is accepted by the fork");
    let reprepared = prepare_text(&adaptive_inferred_max_document(
        "concurrency",
        2,
        dir.path(),
    ))
    .expect("re-preparing at concurrency 2 is accepted");

    assert_eq!(reprepared.adaptive_maxima(), vec![16.0]);
    assert_eq!(
        forked.adaptive_maxima(),
        vec![32.0],
        "current behaviour: the fork keeps the ceiling inferred from the old concurrency"
    );
}

/// KNOWN DIVERGENCE (item 22), the upward direction: the fork is ACCEPTED but
/// keeps a LOWER ceiling than a re-preparation would infer, which can sit below
/// the forked concurrency. Concurrency control 4 -> 64: preparation at 4 infers
/// max(4, 1) * 8 = 32, re-preparing at 64 infers 512. Prefill control 8 -> 32:
/// preparation at 8 infers 8, re-preparing at 32 infers 32.
#[test]
fn known_divergence_fork_keeps_a_lower_inferred_ceiling_than_reprepare_after_a_concurrency_increase()
 {
    let dir = tempfile::tempdir().unwrap();
    for (control, from, to, kept, reprepared_max) in [
        ("concurrency", 4_u32, 64_u32, 32.0, 512.0),
        ("prefill_concurrency", 8, 32, 8.0, 32.0),
    ] {
        let prepared = prepare_text(&adaptive_inferred_max_document(control, from, dir.path()))
            .expect("the base document prepares");
        assert_eq!(
            prepared.adaptive_maxima(),
            vec![kept],
            "{control}: inferred from {from}"
        );

        let forked = prepared
            .fork(&concurrency_overlay(to as usize))
            .expect("a higher concurrency is accepted by the fork");
        let reprepared = prepare_text(&adaptive_inferred_max_document(control, to, dir.path()))
            .expect("re-preparing at the higher concurrency is accepted");

        assert_eq!(
            reprepared.adaptive_maxima(),
            vec![reprepared_max],
            "{control}: re-preparation infers the maximum from {to}"
        );
        assert_eq!(
            forked.adaptive_maxima(),
            vec![kept],
            "{control}: current behaviour: the fork keeps the ceiling inferred from {from}"
        );
        assert!(
            kept < reprepared_max,
            "{control}: the fork's ceiling is lower than re-preparation's"
        );
    }
}
