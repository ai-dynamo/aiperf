// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Scripted-fixture tests for the grade/v1 supervisor and pool (the planner
//! seam's test pattern: a `python3 -c` fixture speaking the protocol).

use aiperf_results::accuracy::grader_process::{GraderPool, GraderProcess, GraderProcessError};
use std::time::Duration;

use aiperf_results::accuracy::grade_protocol::{
    self, EXPECTED_PACKAGES, GRADER_IDS, GRADER_SHIM_BUILD_IDENTITY, GradeErrorCode, GradeItem,
    GradeResultItem, GraderIdentity, ORACLE_REVISION, PythonIdentity, REFERENCE_UNICODE_VERSION,
};

fn test_identity() -> GraderIdentity {
    GraderIdentity {
        build_identity: GRADER_SHIM_BUILD_IDENTITY.to_string(),
        oracle_revision: ORACLE_REVISION.to_string(),
        grader_source_sha256: "b".repeat(64),
        python: PythonIdentity {
            implementation: "cpython".to_string(),
            version: "3.13.12".to_string(),
            unicode_version: REFERENCE_UNICODE_VERSION.to_string(),
        },
        packages: EXPECTED_PACKAGES
            .iter()
            .map(|(name, pin)| ((*name).to_string(), (*pin).to_string()))
            .collect(),
        optional_dependency_mode: "full".to_string(),
        graders: GRADER_IDS.map(str::to_string).to_vec(),
        hash_seed: Some("0".to_string()),
        lock_sha256: None,
        reference_environment: true,
    }
}

/// Render a fixture member speaking grade/v1, with per-op behavior overrides.
///
/// The `grade_behavior` fragment is one python expression producing the
/// response object for a `grade` request bound to `request`; the default
/// answers every item `graded` correctly.
fn fixture(grade_behavior: Option<&str>) -> String {
    let identity = serde_json::to_string(&test_identity()).expect("identity json");
    let grade_reply = grade_behavior.unwrap_or(
        r#"{"protocol_version": 1, "op": "grades", "request_id": rid, "items": [{"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False, "confidence": 1.0, "reasoning": "ok", "extracted_answer": "x", "ground_truth": item["ground_truth"], "elapsed_ms": 0.5} for item in request["items"]]}"#,
    );
    format!(
        r#"
import json, sys
IDENTITY = json.loads({identity:?})
while True:
    line = sys.stdin.readline()
    if not line:
        break
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({{"protocol_version": 1, "op": "ready", "request_id": rid, "identity": IDENTITY}}), flush=True)
    elif op == "grade":
        print(json.dumps({grade_reply}), flush=True)
    elif op == "shutdown":
        print(json.dumps({{"protocol_version": 1, "op": "acknowledged", "request_id": rid}}), flush=True)
        break
"#,
    )
}

async fn handshook_member(script: &str) -> (GraderProcess, GraderIdentity) {
    GraderProcess::probe_from_script(script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect("handshake scripted member")
}

fn grade_items(count: u32) -> Vec<GradeItem> {
    (0..count)
        .map(|index| GradeItem {
            index,
            response: format!("response {index}"),
            ground_truth: format!("gold {index}"),
        })
        .collect()
}

#[tokio::test]
async fn handshake_returns_validated_identity() {
    let (_process, identity) = handshook_member(&fixture(None)).await;
    assert_eq!(identity.oracle_revision, ORACLE_REVISION);
    assert!(identity.reference_environment);
}

#[tokio::test]
async fn handshake_maps_pin_mismatch_error_code() {
    let script = r#"
import json, sys
request = json.loads(sys.stdin.readline())
print(json.dumps({"protocol_version": 1, "op": "error", "request_id": request["request_id"], "code": "pin_mismatch", "message": "sympy is not installed"}), flush=True)
"#;
    let error = GraderProcess::probe_from_script(script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect_err("pin_mismatch maps onto the startup taxonomy");
    assert!(matches!(error, GraderProcessError::PinMismatch(_)));
}

#[tokio::test]
async fn handshake_maps_degraded_mode_error_code() {
    let script = r#"
import json, sys
request = json.loads(sys.stdin.readline())
print(json.dumps({"protocol_version": 1, "op": "error", "request_id": request["request_id"], "code": "degraded_mode", "message": "math._HAS_SYMPY is False"}), flush=True)
"#;
    let error = GraderProcess::probe_from_script(script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect_err("degraded_mode maps onto the startup taxonomy");
    assert!(matches!(error, GraderProcessError::DegradedMode(_)));
}

#[tokio::test]
async fn handshake_maps_unsupported_interpreter_error_code() {
    let script = r#"
import json, sys
request = json.loads(sys.stdin.readline())
print(json.dumps({"protocol_version": 1, "op": "error", "request_id": request["request_id"], "code": "unsupported_version", "message": "pypy"}), flush=True)
"#;
    let error = GraderProcess::probe_from_script(script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect_err("unsupported_version maps onto the startup taxonomy");
    assert!(matches!(
        error,
        GraderProcessError::InterpreterUnsupported(_)
    ));
}

#[tokio::test]
async fn handshake_rejects_identity_pin_drift() {
    let mut identity = test_identity();
    identity
        .packages
        .insert("sympy".to_string(), "1.13.0".to_string());
    let identity_json = serde_json::to_string(&identity).expect("identity json");
    let script = format!(
        r#"
import json, sys
IDENTITY = json.loads({identity_json:?})
request = json.loads(sys.stdin.readline())
print(json.dumps({{"protocol_version": 1, "op": "ready", "request_id": request["request_id"], "identity": IDENTITY}}), flush=True)
"#
    );
    let error = GraderProcess::probe_from_script(&script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect_err("Rust re-verifies reported pins against its own table");
    assert!(matches!(error, GraderProcessError::PinMismatch(_)));
}

#[tokio::test]
async fn handshake_rejects_wrong_protocol_version() {
    let identity = serde_json::to_string(&test_identity()).expect("identity json");
    let script = format!(
        r#"
import json, sys
IDENTITY = json.loads({identity:?})
request = json.loads(sys.stdin.readline())
print(json.dumps({{"protocol_version": 2, "op": "ready", "request_id": request["request_id"], "identity": IDENTITY}}), flush=True)
"#
    );
    let error = GraderProcess::probe_from_script(&script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect_err("protocol version 2 must fail");
    assert!(matches!(
        error,
        GraderProcessError::Protocol(grade_protocol::GradeProtocolError::UnsupportedVersion(2))
    ));
}

#[tokio::test]
async fn handshake_eof_is_a_fault() {
    let script = "import sys\nsys.exit(0)\n";
    let error = GraderProcess::probe_from_script(script)
        .probe_handshake("test-hello".to_string())
        .await
        .expect_err("child exit before ready is a fault");
    // Race-tolerant: the write may hit EPIPE before the read reports EOF.
    assert!(
        matches!(
            error,
            GraderProcessError::UnexpectedEof
                | GraderProcessError::Read(_)
                | GraderProcessError::Write(_)
        ),
        "unexpected error: {error:?}"
    );
}

#[tokio::test]
async fn pool_grades_and_reassembles_in_order() {
    let members = vec![
        handshook_member(&fixture(None)).await,
        handshook_member(&fixture(None)).await,
    ];
    let mut pool = GraderPool::probe_from_members(members).expect("pool");
    assert_eq!(pool.size(), 2);
    // 130 items: the count cap forces three sub-batches (64 + 64 + 2), so
    // both members grade across two waves.
    let items = grade_items(130);
    let results = pool.grade("math", &items).await.expect("grade");
    assert_eq!(results.len(), 130);
    for (index, item) in results.iter().enumerate() {
        let GradeResultItem::Graded(graded) = item else {
            panic!("expected graded");
        };
        assert_eq!(graded.index, index as u32);
        assert!(graded.correct);
        assert_eq!(graded.ground_truth, format!("gold {index}"));
    }
    pool.shutdown().await.expect("orderly shutdown");
}

#[tokio::test]
async fn pool_latches_on_correlation_mismatch() {
    let member = handshook_member(&fixture(Some(
        r#"{"protocol_version": 1, "op": "grades", "request_id": "forged", "items": []}"#,
    )))
    .await;
    let mut pool = GraderPool::probe_from_members(vec![member]).expect("pool");
    let error = pool
        .grade("math", &grade_items(1))
        .await
        .expect_err("a forged request_id must latch the pool");
    assert!(matches!(error, GraderProcessError::Correlation));
    let latched = pool
        .grade("math", &grade_items(1))
        .await
        .expect_err("latched pool refuses further requests");
    assert!(matches!(latched, GraderProcessError::Latched));
}

#[tokio::test]
async fn pool_latches_on_wrong_item_set() {
    let member = handshook_member(&fixture(Some(
        // Wrong: report only the first item, whatever was requested.
        r#"{"protocol_version": 1, "op": "grades", "request_id": rid, "items": [{"index": request["items"][0]["index"], "outcome": "graded", "correct": True, "unparsed": False, "confidence": 1.0, "reasoning": "ok", "extracted_answer": "x", "ground_truth": "g", "elapsed_ms": 0.1}]}"#,
    )))
    .await;
    let mut pool = GraderPool::probe_from_members(vec![member]).expect("pool");
    let error = pool
        .grade("math", &grade_items(2))
        .await
        .expect_err("a short item set must latch the pool");
    assert!(matches!(error, GraderProcessError::ItemSet));
}

#[tokio::test]
async fn pool_latches_on_member_death_mid_run() {
    let identity = serde_json::to_string(&test_identity()).expect("identity json");
    let script = format!(
        r#"
import json, sys
IDENTITY = json.loads({identity:?})
while True:
    line = sys.stdin.readline()
    if not line:
        break
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({{"protocol_version": 1, "op": "ready", "request_id": rid, "identity": IDENTITY}}), flush=True)
    elif op == "grade":
        sys.exit(1)
"#
    );
    let member = handshook_member(&script).await;
    let mut pool = GraderPool::probe_from_members(vec![member]).expect("pool");
    let error = pool
        .grade("math", &grade_items(1))
        .await
        .expect_err("member death mid-run fails the evaluation");
    assert!(
        matches!(
            error,
            GraderProcessError::UnexpectedEof | GraderProcessError::Read(_)
        ),
        "unexpected error: {error:?}"
    );
    let latched = pool
        .grade("math", &grade_items(1))
        .await
        .expect_err("latched after member death");
    assert!(matches!(latched, GraderProcessError::Latched));
}

#[tokio::test]
async fn grade_deadline_is_a_pool_fault() {
    let identity = serde_json::to_string(&test_identity()).expect("identity json");
    let script = format!(
        r#"
import json, sys, time
IDENTITY = json.loads({identity:?})
while True:
    line = sys.stdin.readline()
    if not line:
        break
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({{"protocol_version": 1, "op": "ready", "request_id": rid, "identity": IDENTITY}}), flush=True)
    elif op == "grade":
        time.sleep(30)
"#
    );
    let (mut process, _identity) = handshook_member(&script).await;
    let error = process
        .probe_grade_roundtrip_within(
            "deadline-test".to_string(),
            "math",
            grade_items(1),
            Duration::from_millis(200),
        )
        .await
        .expect_err("a sleeping member hits the request deadline");
    assert!(matches!(error, GraderProcessError::Timeout("response")));
    process
        .probe_teardown()
        .await
        .expect("teardown after timeout");
}

#[tokio::test]
async fn error_response_to_grade_latches() {
    let member = handshook_member(&fixture(Some(
        r#"{"protocol_version": 1, "op": "error", "request_id": rid, "code": "unencodable_result", "message": "cannot encode"}"#,
    )))
    .await;
    let mut pool = GraderPool::probe_from_members(vec![member]).expect("pool");
    let error = pool
        .grade("math", &grade_items(1))
        .await
        .expect_err("an error frame to grade is a pool fault");
    assert!(matches!(
        error,
        GraderProcessError::Helper {
            code: GradeErrorCode::UnencodableResult,
            ..
        }
    ));
}

/// A fresh pid-marker path for the group-reap fixtures.
#[cfg(unix)]
fn group_test_marker() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "aiperf-grader-group-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_nanos())
            .unwrap_or(0)
    ))
}

/// Poll the marker until its content parses as a pid (the fixture writes it
/// after spawning the grandchild, so a parseable marker proves the
/// grandchild exists).
#[cfg(unix)]
async fn read_grandchild_pid(marker: &std::path::Path) -> i32 {
    for _ in 0..300 {
        if let Ok(content) = std::fs::read_to_string(marker)
            && let Ok(pid) = content.trim().parse::<i32>()
        {
            return pid;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("grandchild pid marker never became parseable")
}

/// Probe a pid's liveness until it is gone; returns its liveness at timeout.
/// On timeout, kills the stray so a failing test leaves nothing behind.
#[cfg(unix)]
async fn stray_survives(pid: i32) -> bool {
    for _ in 0..200 {
        // SAFETY: signal 0 probes liveness; no signal is delivered.
        if unsafe { libc::kill(pid, 0) } != 0 {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // SAFETY: the probe timed out; kill the stray rather than leak it.
    unsafe {
        libc::kill(pid, libc::SIGKILL);
    }
    true
}

#[cfg(unix)]
#[tokio::test]
async fn drop_kills_the_whole_process_group() {
    // The member spawns a same-group grandchild sleeper; dropping the member
    // without a shutdown exchange must kill the group, not just the leader
    // (kill_on_drop alone kills only the process).
    let marker = group_test_marker();
    let script = format!(
        r#"
import subprocess, sys
sleeper = subprocess.Popen(["sleep", "120"])
with open({marker:?}, "w") as handle:
    handle.write(str(sleeper.pid))
while sys.stdin.readline():
    pass
"#,
        marker = marker.display().to_string()
    );
    let process = GraderProcess::probe_from_script(&script);
    let grandchild = read_grandchild_pid(&marker).await;
    drop(process);
    let leaked = stray_survives(grandchild).await;
    let _ = std::fs::remove_file(&marker);
    assert!(!leaked, "grandchild survived the group reap");
}

#[cfg(unix)]
#[tokio::test]
async fn teardown_kills_the_group_when_the_leader_already_exited() {
    // The leader spawns a same-group grandchild and exits immediately. The
    // teardown ladder keys nothing on the leader's liveness: with the leader
    // already reaped, the group sweep must still kill the grandchild.
    let marker = group_test_marker();
    let script = format!(
        r#"
import subprocess, sys
sleeper = subprocess.Popen(["sleep", "120"])
with open({marker:?}, "w") as handle:
    handle.write(str(sleeper.pid))
sys.exit(0)
"#,
        marker = marker.display().to_string()
    );
    let mut process = GraderProcess::probe_from_script(&script);
    let grandchild = read_grandchild_pid(&marker).await;
    // Reap the leader before teardown — the state the fixture proves.
    process
        .probe_reap_leader()
        .await
        .expect("leader exits on its own");
    process
        .probe_teardown()
        .await
        .expect("teardown after leader exit");
    let leaked = stray_survives(grandchild).await;
    let _ = std::fs::remove_file(&marker);
    assert!(
        !leaked,
        "grandchild survived teardown after the leader exited"
    );
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn fault_path_teardown_closes_stdin_so_a_healthy_member_exits_promptly() {
    // The fault path runs teardown with no shutdown exchange; a healthy
    // member parked in its read loop must see the closed request pipe (EOF)
    // and exit on its own well inside the first grace window, not burn the
    // full 5 s grace per member (measured 15 s for three members).
    let script = r#"
import sys
while sys.stdin.readline():
    pass
"#;
    let mut process = GraderProcess::probe_from_script(script);
    let start = std::time::Instant::now();
    process
        .probe_teardown()
        .await
        .expect("teardown a healthy member");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "healthy member teardown took {:?}: the member did not exit on stdin EOF",
        start.elapsed()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn drop_kills_the_group_when_the_leader_already_exited() {
    // Same leader-exit state through the Drop path.
    let marker = group_test_marker();
    let script = format!(
        r#"
import subprocess, sys
sleeper = subprocess.Popen(["sleep", "120"])
with open({marker:?}, "w") as handle:
    handle.write(str(sleeper.pid))
sys.exit(0)
"#,
        marker = marker.display().to_string()
    );
    let mut process = GraderProcess::probe_from_script(&script);
    let grandchild = read_grandchild_pid(&marker).await;
    process
        .probe_reap_leader()
        .await
        .expect("leader exits on its own");
    drop(process);
    let leaked = stray_survives(grandchild).await;
    let _ = std::fs::remove_file(&marker);
    assert!(!leaked, "grandchild survived Drop after the leader exited");
}

#[tokio::test]
async fn frame_with_embedded_newline_is_rejected_before_write() {
    let mut process = GraderProcess::probe_from_script("import time\ntime.sleep(30)\n");
    let result = process.probe_send_frame(b"{\"a\":1\n\"b\":2}").await;
    assert!(result.is_err());
    process.probe_teardown().await.expect("teardown");
}
