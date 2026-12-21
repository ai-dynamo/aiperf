// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-level coverage for the private `--execute-eval-v2` execution mode.
//!
//! These cases drive the child the way its parent does: a strict
//! `EvalRunRequestV2` on stdin, the private values through the inherited
//! handoff, and the child's stdout read back as bounded protocol frames.
//!
//! What is pinned here is the child's door rather than its engine:
//!
//! - a request that is not a well-formed envelope produces **no** frame at all,
//!   because the terminal's session identity is echoed from the request and a
//!   synthesized one would be a fabricated invocation identity;
//! - a refusal is the typed terminal as the child's **last** frame, carrying
//!   the resolved route exactly when one was established;
//! - a handoff that does not match the request's declared references fails
//!   closed at the boundary rather than resolving values from the environment;
//! - the private values never appear in the request frame;
//! - a retained operation acquires the run owner and reads the recorded plan
//!   through the descriptor it holds before it classifies anything, so the
//!   route it reports is the recorded plan's and never the parent's guess.
//!
//! # Portability
//!
//! Preparing the private handoff needs an inherited descriptor, so every case
//! that drives a child through one is Unix-only and is gated as such. The cases
//! that never prepare a handoff — the pre-session envelope refusal, the
//! wire-encoding proof and the mode's reachability — stay compiled and run on
//! every supported target, because "`--execute-eval-v2` stays reachable
//! everywhere and refuses rather than executing with altered inputs" is the
//! portable claim.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

// The handoff refuses on a target with no inherited-descriptor mechanism, so
// the imports and helpers below are reachable only where one exists.
#[cfg(unix)]
use aiperf::eval::handoff::prepare_eval_private_handoff;
#[cfg(unix)]
use aiperf_eval::capture::execution_projection::EvalRunFieldValue;
use aiperf_eval::capture::execution_projection::{EvalRunPrivateValue, lower};
use aiperf_eval::capture::run_config::EvalRunConfig;
use aiperf_eval::model::wire::eval_run::request::{
    EvalRunAuthoredSourceV2, EvalRunFreshIntentV2, EvalRunIntentV2, EvalRunPresentationV2,
    EvalRunRequestV2, EvalRunUiV2,
};
#[cfg(unix)]
use aiperf_eval::model::wire::eval_run::request::{
    EvalRunPrivateFieldV2, EvalRunPrivateInputRefV2, EvalRunRetainedIntentV2, EvalRunTokenV2,
};
use serde_json::{Value, json};

use crate::native_executable;

/// A Docker-free `instruction` document: it needs no source acquisition and no
/// container, so the child reaches route resolution without any external
/// dependency.
const INSTRUCTION_DOCUMENT: &str = "schema: aiperf.eval/1\n\
     dataset: {kind: instruction, instruction: test}\n\
     endpoint_profiles: {p: {urls: [http://127.0.0.1:9/v1], model: m, streaming: true}}\n\
     agent: {kind: native, preset: echo, limits: {model_calls: 1}, sampling: {temperature: 0.7, max_output_tokens: 128}}\n";

fn instruction_config() -> EvalRunConfig {
    serde_yaml::from_str(INSTRUCTION_DOCUMENT).expect("a strict aiperf.eval/1 document")
}

/// One child session's inputs: the request that crosses the wire and the
/// private values that must not.
struct Session {
    request: EvalRunRequestV2,
    /// Read only where a handoff can carry it: the portable cases build a
    /// session for its request alone.
    #[cfg_attr(not(unix), allow(dead_code))]
    private: Vec<EvalRunPrivateValue>,
}

/// Build a fresh-run session from an authored configuration, through the same
/// pure lowering adapter the parent uses.
fn fresh_session(config: &EvalRunConfig, run_dir: &Path, base: &Path, web: bool) -> Session {
    let projection = lower(config, run_dir, base).expect("the authored config lowers");
    Session {
        request: EvalRunRequestV2 {
            protocol_version: 2,
            session_id: "session-child".to_owned(),
            intent: EvalRunIntentV2::Run(EvalRunFreshIntentV2 {
                source: EvalRunAuthoredSourceV2::Document,
                execution: projection.fields,
                task_environment: projection.task_environment,
                private_inputs: projection.private_inputs,
            }),
            run_dir_ref: Some(projection.run_dir),
            base_ref: Some(projection.base),
            presentation: EvalRunPresentationV2 {
                ui: EvalRunUiV2::None,
                is_explicit: false,
            },
            web,
        },
        private: projection.private,
    }
}

/// A retained operation's session: the run-root reference its intent must
/// declare, and the private value that carries the location.
///
/// A retained intent declares exactly one private input. The authored
/// relative-path base is deliberately not carried: the recorded plan already
/// holds absolute dataset paths, so nothing is resolved against an authored
/// document.
#[cfg(unix)]
fn retained_session(operation: &str, run_dir: &Path) -> Session {
    let run_dir_ref = EvalRunTokenV2::new("run-dir").expect("a valid token");
    let intent = EvalRunRetainedIntentV2 {
        source: EvalRunAuthoredSourceV2::Document,
        task_environment: Vec::new(),
        private_inputs: vec![EvalRunPrivateInputRefV2::Field {
            field: EvalRunPrivateFieldV2::RunDir,
        }],
    };
    Session {
        request: EvalRunRequestV2 {
            protocol_version: 2,
            session_id: "session-retained".to_owned(),
            intent: match operation {
                "resume" => EvalRunIntentV2::Resume(intent),
                "regrade" => EvalRunIntentV2::Regrade(intent),
                other => panic!("unknown retained operation {other}"),
            },
            run_dir_ref: Some(run_dir_ref),
            base_ref: None,
            presentation: EvalRunPresentationV2 {
                ui: EvalRunUiV2::None,
                is_explicit: false,
            },
            web: false,
        },
        private: vec![EvalRunPrivateValue::Field {
            field: EvalRunPrivateFieldV2::RunDir,
            value: EvalRunFieldValue::Path(run_dir.to_owned()),
        }],
    }
}

/// Spawn the child with one request and the given private values, and read back
/// its whole output.
///
/// The request's framing LF is written and stdin then closes, which is the
/// documented final-frame form: the child never has to wait for a byte that
/// will not arrive.
///
/// Unix-only: the handoff this drives the child through refuses on a target
/// with no inherited-descriptor mechanism, so there is no portable form of this
/// case — a non-Unix host would fail at preparation rather than at the boundary
/// under test.
#[cfg(unix)]
fn run_child(request: &EvalRunRequestV2, private: &[EvalRunPrivateValue]) -> Output {
    let encoded = request.encode().expect("the request encodes");
    let mut command = Command::new(native_executable::binary(env!("CARGO_BIN_EXE_aiperf")));
    command
        .arg("--execute-eval-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let _handoff =
        prepare_eval_private_handoff(&mut command, private).expect("the handoff is prepared");
    let mut child = command.spawn().expect("spawn the eval child");
    {
        let mut stdin = child.stdin.take().expect("the child's stdin");
        stdin
            .write_all(encoded.as_bytes())
            .expect("write the request");
        stdin.write_all(b"\n").expect("write the framing LF");
    }
    child.wait_with_output().expect("the child exits")
}

/// Spawn the child with raw stdin bytes and no private handoff.
fn run_child_raw(stdin_bytes: &[u8]) -> Output {
    let mut command = Command::new(native_executable::binary(env!("CARGO_BIN_EXE_aiperf")));
    command
        .arg("--execute-eval-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn the eval child");
    {
        let mut stdin = child.stdin.take().expect("the child's stdin");
        stdin.write_all(stdin_bytes).expect("write the raw request");
    }
    child.wait_with_output().expect("the child exits")
}

/// The child's stdout as protocol frames, one JSON document per frame.
fn frames(output: &Output) -> Vec<Value> {
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| {
            serde_json::from_slice(line).unwrap_or_else(|error| {
                panic!(
                    "a stdout frame is not JSON ({error}): {}",
                    String::from_utf8_lossy(line)
                )
            })
        })
        .collect()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn fixture_dir() -> tempfile::TempDir {
    tempfile::tempdir().expect("a temporary directory")
}

/// A request that is not a well-formed envelope produces no frame at all.
///
/// The terminal echoes the request's own `session_id`; synthesizing one would
/// be a fabricated invocation identity, so the child writes nothing and reports
/// on stderr. The protocol's rule is that a missing terminal is the parent's
/// boundary diagnosis, and that EOF or exit zero alone is not success.
#[test]
fn a_request_that_is_not_an_envelope_produces_no_frame() {
    for raw in [
        b"{\"protocol_version\":3}".as_slice(),
        b"{\"protocol_version\":2}".as_slice(),
        b"not json at all".as_slice(),
        b"".as_slice(),
    ] {
        let output = run_child_raw(raw);
        assert!(
            frames(&output).is_empty(),
            "a pre-session failure must write no frame: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
        assert!(
            stderr(&output).contains("invalid eval run request"),
            "{}",
            stderr(&output)
        );
    }
}

/// A retained operation whose private handoff carries no run-root value fails
/// closed at the boundary, as the child's first and final frame.
///
/// The handoff is the private-input carriage, so a handoff the child cannot
/// read is a fault of the process boundary: the location it needed is
/// unavailable, and adopting another one would silently continue a different
/// run. The route is absent because nothing has been resolved yet, and no frame
/// precedes the terminal because the session has not started.
#[cfg(unix)]
#[test]
fn a_retained_handoff_without_a_run_root_fails_closed() {
    for operation in ["resume", "regrade"] {
        let directory = fixture_dir();
        let mut session = retained_session(operation, &directory.path().join("run"));
        session.private.clear();
        let output = run_child(&session.request, &session.private);
        let frames = frames(&output);
        assert_eq!(
            frames.len(),
            1,
            "{operation}: exactly one terminal: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let terminal = &frames[0];
        assert_eq!(terminal["event"], "failed", "{operation}");
        assert_eq!(terminal["session_id"], "session-retained");
        assert_eq!(terminal["stage"], "boundary", "{operation}");
        assert_eq!(terminal["class"], "internal", "{operation}");
        assert!(
            terminal.get("route").is_none(),
            "{operation}: a failure before route resolution leaves the route absent"
        );
        assert_eq!(output.status.code(), Some(2), "{operation}");
    }
}

/// A retained operation on a directory with no recorded plan refuses under the
/// held owner, with the route still absent.
///
/// Custody precedes the first authoritative retained read, so the refusal comes
/// from acquiring the run owner rather than from a path lookup that guessed a
/// route. The session has started by then, so `session_started` precedes the
/// terminal — preparation frames may precede a refusal.
#[cfg(unix)]
#[test]
fn a_retained_operation_on_a_directory_without_a_plan_refuses_under_custody() {
    for operation in ["resume", "regrade"] {
        let directory = fixture_dir();
        let run_dir = directory.path().join("run");
        std::fs::create_dir(&run_dir).expect("a run directory");
        let session = retained_session(operation, &run_dir);
        let output = run_child(&session.request, &session.private);
        let frames = frames(&output);
        assert_eq!(
            frames[0]["event"], "session_started",
            "{operation}: the session starts before the first retained read"
        );
        assert_eq!(frames[0]["session_ordinal"], 0, "{operation}");
        assert_eq!(frames[0]["operation"], operation, "{operation}");
        let terminal = frames.last().expect("a terminal frame");
        assert_eq!(terminal["event"], "failed", "{operation}");
        assert_eq!(terminal["stage"], "preparation", "{operation}");
        assert_eq!(terminal["class"], "engine", "{operation}");
        assert!(
            terminal.get("route").is_none(),
            "{operation}: no route was resolved, so none is claimed"
        );
        assert_eq!(output.status.code(), Some(1), "{operation}");
        // A refused request creates no run root and no log directory: the
        // durable log is bound only once the recorded plan is valid.
        assert_eq!(
            std::fs::read_dir(&run_dir)
                .expect("the run directory")
                .count(),
            0,
            "{operation}: a refusal leaves the run directory untouched"
        );
    }
}

/// A retained operation on a plan that classifies as a suite resolves the suite
/// route and then refuses the malformed plan under it.
///
/// This is the route resolution the parent must not perform: the parent sends
/// the unacquired retained intent, the child acquires the root, reads the
/// recorded plan through the descriptor it holds and resolves the route from
/// it. The refusal carries the route because resolution occurred, and the
/// terminal is still the session's last frame.
#[cfg(unix)]
#[test]
fn a_retained_operation_resolves_the_suite_route_before_refusing_a_bad_plan() {
    for operation in ["resume", "regrade"] {
        let directory = fixture_dir();
        let run_dir = directory.path().join("run");
        std::fs::create_dir(&run_dir).expect("a run directory");
        std::fs::write(
            run_dir.join("plan.json"),
            br#"{"schema":"aiperf.eval/1","kind":"scheduled"}"#,
        )
        .expect("the recorded plan");
        let session = retained_session(operation, &run_dir);
        let output = run_child(&session.request, &session.private);
        let frames = frames(&output);
        let terminal = frames.last().expect("a terminal frame");
        assert_eq!(terminal["event"], "failed", "{operation}");
        assert_eq!(
            terminal["route"], "scheduled",
            "{operation}: the route is resolved from the recorded plan"
        );
        assert_eq!(terminal["class"], "engine", "{operation}");
        assert_eq!(terminal["stage"], "preparation", "{operation}");
        assert_eq!(output.status.code(), Some(1), "{operation}");
        assert!(
            terminal["message"]
                .as_str()
                .is_some_and(|message| message.contains("plan.json")),
            "{operation}: the refusal names the recorded plan: {terminal}"
        );
        // The malformed plan is refused before the durable log is bound, so the
        // run directory is not given a `logs/` directory by a command that then
        // refused. The suite owner's run-root anchor may be present: it is the
        // pass's own hold, not an artifact of the run.
        assert!(
            !run_dir.join("logs").exists(),
            "{operation}: a refused plan binds no log"
        );
    }
}

/// A retained operation on a directory with no plan creates no run root.
#[cfg(unix)]
#[test]
fn a_retained_refusal_creates_no_run_root() {
    let directory = fixture_dir();
    let run_dir = directory.path().join("absent");
    let session = retained_session("resume", &run_dir);
    let output = run_child(&session.request, &session.private);
    let frames = frames(&output);
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["event"], "failed");
    assert!(!run_dir.exists(), "a refused retained run creates no root");
}

/// The preparation frames a fresh run emits before anything is admitted.
///
/// `session_started` is ordinal 0 and first; the phase entries that follow carry
/// invocation identity only; the ordinals are strictly increasing across the
/// whole session; and the terminal is last. A single-trial route is refused
/// *after* acquisition, so its preparation frames precede the refusal — the
/// parent is entitled to see the preparation that ran.
#[cfg(unix)]
fn assert_preparation_precedes_terminal(frames: &[Value], expected_phases: &[&str]) {
    assert!(
        frames.len() >= 3,
        "session_started, at least one phase entry and the terminal: {frames:?}"
    );
    assert_eq!(frames[0]["event"], "session_started");
    assert_eq!(frames[0]["session_ordinal"], 0);
    assert_eq!(frames[0]["operation"], "run");
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["event"], "failed");
    // Every preparation frame carries invocation identity only: no route, plan
    // digest, journal position or trial membership.
    for frame in &frames[..frames.len() - 1] {
        assert_eq!(frame["session_id"], "session-child");
        for forbidden in ["route", "plan_digest", "eval_run_id", "root_receipt"] {
            assert!(
                frame.get(forbidden).is_none(),
                "a preparation frame must not carry {forbidden}: {frame}"
            );
        }
    }
    let ordinals: Vec<u64> = frames
        .iter()
        .map(|frame| frame["session_ordinal"].as_u64().expect("an ordinal"))
        .collect();
    assert!(
        ordinals.windows(2).all(|pair| pair[0] < pair[1]),
        "session ordinals are strictly increasing across the session: {ordinals:?}"
    );
    let phases: Vec<&str> = frames
        .iter()
        .filter(|frame| frame["event"] == "preparation_phase")
        .map(|frame| frame["phase"].as_str().expect("a phase"))
        .collect();
    assert_eq!(
        phases, expected_phases,
        "the phases this composition actually performs, in order"
    );
}

/// A single-trial route is resolved from acquired metadata and refused with
/// the route present, exactly where the in-process route refuses it.
#[cfg(unix)]
#[test]
fn a_single_attempt_route_is_refused_with_the_route_resolved() {
    let directory = fixture_dir();
    let run_dir = directory.path().join("run");
    let base = directory.path().to_path_buf();
    let session = fresh_session(&instruction_config(), &run_dir, &base, false);
    let output = run_child(&session.request, &session.private);
    let frames = frames(&output);
    // A single-trial route is refused before member binding, so it performs
    // resolution and acquisition and never reaches the image work.
    assert_preparation_precedes_terminal(&frames, &["resolve", "sources"]);
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["class"], "unsupported");
    assert_eq!(terminal["route"], "single_trial");
    assert!(
        terminal["run_dir_ref"].is_string(),
        "the admitted run-root reference travels as an opaque token: {terminal}"
    );
    assert_eq!(output.status.code(), Some(1));
    // The refusal names the missing composition rather than silently running.
    assert!(
        terminal["message"]
            .as_str()
            .is_some_and(|message| message.contains("single-trial")),
        "{terminal}"
    );
    // No root was created: a refused request admits no run.
    assert!(!run_dir.exists(), "a refused request creates no run root");
}

/// `--web` on a single-trial route keeps its existing refusal, after
/// acquisition and never before it.
///
/// The sentence is the in-process route's own (`run::WEB_SINGLE_TRIAL_REFUSAL`),
/// asserted through its distinguishing clause so the two routes cannot drift
/// into two wordings for one condition.
#[cfg(unix)]
#[test]
fn single_attempt_web_keeps_its_existing_refusal_after_acquisition() {
    let directory = fixture_dir();
    let run_dir = directory.path().join("run");
    let base = directory.path().to_path_buf();
    let session = fresh_session(&instruction_config(), &run_dir, &base, true);
    let output = run_child(&session.request, &session.private);
    let frames = frames(&output);
    assert_preparation_precedes_terminal(&frames, &["resolve", "sources"]);
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["class"], "unsupported");
    assert_eq!(terminal["route"], "single_trial");
    assert!(
        terminal["message"].as_str().is_some_and(
            |message| message.contains("single-trial route with no live observation adapter")
        ),
        "{terminal}"
    );
    assert!(!run_dir.exists(), "a refused request creates no run root");
}

/// A handoff that does not match the request's declared references fails closed
/// at the boundary: the child never resolves a missing value from its own
/// environment.
#[cfg(unix)]
#[test]
fn a_handoff_that_does_not_match_the_request_fails_closed() {
    let directory = fixture_dir();
    let run_dir = directory.path().join("run");
    let base = directory.path().to_path_buf();
    let session = fresh_session(&instruction_config(), &run_dir, &base, false);
    assert!(
        session.private.len() > 1,
        "the fixture must declare more than one private value"
    );
    let mut truncated = session.private.clone();
    truncated.pop();
    let output = run_child(&session.request, &truncated);
    let frames = frames(&output);
    assert_eq!(
        frames.len(),
        1,
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let terminal = &frames[0];
    assert_eq!(terminal["event"], "failed");
    assert_eq!(terminal["stage"], "boundary");
    assert_eq!(terminal["class"], "internal");
    assert_eq!(output.status.code(), Some(2));
    assert!(!run_dir.exists(), "a refused request creates no run root");
}

/// The private values never cross on the wire.
///
/// The request frame is the only thing on stdin, and the values the fixture
/// carries are not in it: the wire names each one by an opaque reference.
#[test]
fn the_private_values_never_appear_in_the_request_frame() {
    let directory = fixture_dir();
    let run_dir = directory.path().join("run");
    let base = directory.path().to_path_buf();
    let session = fresh_session(&instruction_config(), &run_dir, &base, false);
    let encoded = session.request.encode().expect("the request encodes");
    assert!(
        !encoded.contains(&run_dir.to_string_lossy().into_owned()),
        "the run location must not cross on the wire: {encoded}"
    );
    assert!(
        !encoded.contains(&base.to_string_lossy().into_owned()),
        "the authored base must not cross on the wire: {encoded}"
    );
    assert!(
        !encoded.contains("127.0.0.1:9"),
        "an endpoint URL is private handoff material: {encoded}"
    );
    // The frame carries only the opaque references the handoff is keyed by.
    let decoded: Value = serde_json::from_str(&encoded).expect("the frame is JSON");
    assert!(decoded["run_dir_ref"].is_string());
    assert!(decoded["base_ref"].is_string());
    assert!(
        decoded.get("run_dir").is_none() && decoded.get("base").is_none(),
        "the request has no literal path field: {encoded}"
    );
    assert_eq!(decoded["protocol_version"], json!(2));
}

/// The mode is reachable on this platform and dispatches before public command
/// parsing: a bare `--execute-eval-v2` is an execution mode, and anything else
/// on the line is not.
#[test]
fn the_eval_execution_mode_is_reachable_and_bare() {
    assert!(aiperf::execute_mode::is_execution_mode(&[
        "--execute-eval-v2".to_owned()
    ]));
    assert!(!aiperf::execute_mode::is_execution_mode(&[
        "--execute-eval-v2".to_owned(),
        "/tmp/run".to_owned()
    ]));
    // A trailing token makes it a public command line, which the public parser
    // rejects rather than treating as an execution mode.
    let output = Command::new(native_executable::binary(env!("CARGO_BIN_EXE_aiperf")))
        .args(["--execute-eval-v2", "/tmp/run"])
        .stdin(Stdio::null())
        .output()
        .expect("run the binary");
    assert_ne!(
        output.status.code(),
        Some(0),
        "a non-mode argv must not execute: {}",
        stderr(&output)
    );
    assert!(
        frames(&output).is_empty(),
        "a non-mode argv writes no protocol frame"
    );
}
