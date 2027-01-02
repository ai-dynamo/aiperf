// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native evaluator protocol and process-custody proof.

use aiperf_results::accuracy::protocol::{
    EvaluatorGradeItem, EvaluatorLoadConfig, EvaluatorPreparedArchive, ProblemId,
};
use aiperf_results::accuracy::worker::{
    AccuracyEvaluator, EvaluatorLogSink, EvaluatorWorkerError, PythonEvaluator, WorkerProcessConfig,
};
use parking_lot::Mutex as SyncMutex;
#[cfg(unix)]
use std::ffi::OsStr;
use std::{ffi::OsString, sync::Arc, time::Duration};
#[cfg(unix)]
use tempfile::tempdir;

const MAX_PROTOCOL_LINE_BYTES: usize = PythonEvaluator::PROBE_MAX_PROTOCOL_LINE_BYTES;
const MAX_STDERR_LINE_BYTES: usize = PythonEvaluator::PROBE_MAX_STDERR_LINE_BYTES;

const FAKE_WORKER: &str = r#"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    op = request['op']
    if op == 'hello':
        result = {'protocol': 1, 'worker_version': 'fixture', 'python_version': '3', 'python_executable': sys.executable, 'packages': {'lighteval': 'fixture'}, 'worker_source_sha256': 'a' * 64, 'dependency_lock_sha256': 'b' * 64, 'container_digest': None, 'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown']}
    elif op == 'load':
        result = {'benchmark': request['benchmark'], 'problem_count': 1, 'dataset': {'provider': 'fixture', 'revision': 'rev', 'evaluation_splits': ['test']}, 'grader': 'fixture'}
    elif op == 'next_problems':
        result = {'items': [{'problem_id': 'opaque-1', 'task': 'fixture', 'prompt': 'Question?', 'messages': [{'role': 'user', 'content': 'Question?'}], 'generation': {'max_tokens': 8, 'temperature': 0.0, 'top_p': 1.0, 'stop': []}}], 'next_offset': 1, 'done': True}
    elif op == 'grade_batch':
        result = {'items': [{'problem_id': item['problem_id'], 'task': 'fixture', 'correct': item['response'] == 'A', 'unparsed': False, 'confidence': 1.0 if item['response'] == 'A' else 0.0, 'reasoning': 'fixture', 'extracted_answer': item['response']} for item in request['items']]}
    elif op == 'shutdown':
        result = {'shutdown': True}
    else:
        raise RuntimeError(op)
    print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)
    if op == 'shutdown':
        break
"#;

fn fixture_config(script: &str) -> WorkerProcessConfig {
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| {
        if cfg!(windows) {
            OsString::from("python")
        } else {
            OsString::from("python3")
        }
    });
    WorkerProcessConfig::new(python)
        .arg("-u")
        .arg("-c")
        .arg(script)
}

#[cfg(unix)]
fn fixture_config_with_arg(script: &str, arg: &OsStr) -> WorkerProcessConfig {
    fixture_config(script).arg(arg.to_os_string())
}

#[derive(Default)]
struct RecordingLogSink(SyncMutex<Vec<String>>);

impl EvaluatorLogSink for RecordingLogSink {
    fn log_line(&self, line: &str) {
        self.0.lock().push(line.to_owned());
    }
}

#[tokio::test]
async fn child_stderr_relay_keeps_diagnostics_and_redirected_ambient_stdout() {
    let script = format!(
            r#"
import os, sys
protocol_stdout = sys.stdout
sys.stdout = sys.stderr
print('ambient stdout', flush=True)
sys.stderr.buffer.write(b'before\n\xff\nafter\r\n')
sys.stderr.buffer.write(b'\xe2')
sys.stderr.buffer.flush()
sys.stderr.buffer.write(b'\x82\xac\n')
sys.stderr.buffer.write(b'x' * {} + b'\nafter oversized\nlast')
sys.stderr.buffer.flush()
os.close(2)
{}
"#,
            MAX_STDERR_LINE_BYTES * 3,
            FAKE_WORKER.replace(
                "print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)",
                "print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), file=protocol_stdout, flush=True)"
            )
        );
    let sink = Arc::new(RecordingLogSink::default());
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script).log_sink(sink.clone()))
        .await
        .unwrap();
    let task = evaluator.probe_take_stderr_task().unwrap();
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("child closed stderr; relay must terminate")
        .unwrap();
    let lines = sink.0.lock().clone();
    assert_eq!(
        &lines[..5],
        ["ambient stdout", "before", "\u{fffd}", "after", "€"]
    );
    assert!(lines[5].contains("truncated"));
    assert_eq!(&lines[6..], ["after oversized", "last"]);
    // Ambient output stays out of the private JSON protocol stream.
    assert_eq!(evaluator.identity().worker_version, "fixture");
    evaluator.shutdown().await.unwrap();
}

#[tokio::test]
async fn evaluator_stdout_still_rejects_invalid_utf8() {
    // Consume hello before exiting so a failed stdin write cannot mask the
    // strict stdout reader's UTF-8 validation failure.
    let script = "import os, sys; sys.stdin.readline(); os.write(1, b'\\xff\\n')";
    let error = match PythonEvaluator::spawn(fixture_config(script)).await {
        Ok(_) => panic!("malformed protocol stdout was accepted"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        EvaluatorWorkerError::Io(ref message) if message.contains("valid UTF-8")
    ));
}

#[tokio::test]
async fn evaluator_stdout_accepts_exact_limit_chunked_frame() {
    let script = FAKE_WORKER
        .replace(
            "print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)",
            r#"frame = json.dumps({'id': request['id'], 'ok': True, 'result': result}).encode()
    if op == 'hello':
        frame += b' ' * (__MAX_PROTOCOL_LINE_BYTES__ - len(frame) - 1)
    frame += b'\n'
    for offset in range(0, len(frame), 65536):
        sys.stdout.buffer.write(frame[offset:offset + 65536])
        sys.stdout.buffer.flush()"#,
        )
        .replace(
            "__MAX_PROTOCOL_LINE_BYTES__",
            &MAX_PROTOCOL_LINE_BYTES.to_string(),
        );
    let mut evaluator = tokio::time::timeout(
        Duration::from_secs(30),
        PythonEvaluator::spawn(fixture_config(&script)),
    )
    .await
    .expect("an exact-limit response must be accepted without waiting for another byte")
    .unwrap();
    assert_eq!(evaluator.identity().worker_version, "fixture");
    evaluator.shutdown().await.unwrap();
}

#[tokio::test]
async fn evaluator_stdout_rejects_unterminated_over_limit_frame() {
    let script = FAKE_WORKER
        .replace("import json, sys", "import json, sys, time")
        .replace(
            "elif op == 'grade_batch':",
            r#"elif op == 'grade_batch':
        remaining = __MAX_PROTOCOL_LINE_BYTES__ + 1
        chunk = b'x' * 65536
        while remaining:
            count = min(remaining, len(chunk))
            sys.stdout.buffer.write(chunk[:count])
            sys.stdout.buffer.flush()
            remaining -= count
        time.sleep(3600)
    elif False:"#,
        )
        .replace(
            "__MAX_PROTOCOL_LINE_BYTES__",
            &MAX_PROTOCOL_LINE_BYTES.to_string(),
        );
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    let error = tokio::time::timeout(
        Duration::from_secs(30),
        evaluator.grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            response: "A".to_string(),
        }]),
    )
    .await
    .expect("the byte after the limit must fault the request without LF or EOF")
    .unwrap_err();
    assert_eq!(
        error,
        EvaluatorWorkerError::Protocol(format!(
            "evaluator response exceeded {MAX_PROTOCOL_LINE_BYTES} bytes"
        ))
    );
    drop(evaluator);
}

#[tokio::test]
async fn supervises_versioned_problem_and_grade_protocol() {
    let mut evaluator = PythonEvaluator::spawn(fixture_config(FAKE_WORKER))
        .await
        .unwrap();
    assert_eq!(evaluator.identity().worker_version, "fixture");
    let loaded = evaluator
        .load("fixture", &EvaluatorLoadConfig::default())
        .await
        .unwrap();
    assert_eq!(loaded.problem_count, 1);
    let page = evaluator.next_problems(0, 100).await.unwrap();
    assert!(page.done);
    assert_eq!(page.items[0].problem_id.as_str(), "opaque-1");
    let grades = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            response: "A".to_string(),
        }])
        .await
        .unwrap();
    assert!(grades.items[0].correct);
    evaluator.shutdown().await.unwrap();
}

#[tokio::test]
async fn prepared_import_rejects_identity_drift_before_private_transfer() {
    // This protocol double proves the Rust supervisor's archive gate, not
    // the real worker's dependency availability or grading semantics.
    let script = FAKE_WORKER
            .replace(
                "'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown']",
                "'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown', 'import_prepared_begin', 'import_prepared_page', 'import_prepared_finish']",
            )
            .replace(
                "    elif op == 'next_problems':",
                "    elif op == 'import_prepared_begin':\n        result = {'ready': True}\n    elif op == 'import_prepared_page':\n        result = {'imported': len(request['items'])}\n    elif op == 'import_prepared_finish':\n        result = {'benchmark': 'fixture', 'problem_count': 1, 'dataset': {'provider': 'fixture', 'revision': 'rev', 'evaluation_splits': ['test']}, 'grader': 'fixture'}\n    elif op == 'next_problems':",
            );
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    let loaded = evaluator
        .load("fixture", &EvaluatorLoadConfig::default())
        .await
        .unwrap();
    let problem = evaluator.next_problems(0, 1).await.unwrap().items.remove(0);
    let archive = EvaluatorPreparedArchive {
        identity: evaluator.identity().clone(),
        loaded,
        config: EvaluatorLoadConfig::default(),
        grader_override: None,
        items: vec![
            aiperf_results::accuracy::protocol::EvaluatorPreparedProblem {
                problem,
                ground_truth: "private fixture answer".into(),
            },
        ],
    };
    evaluator.shutdown().await.unwrap();
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    let next_id = evaluator.probe_next_request_id();
    for field in [
        "version",
        "source",
        "missing source",
        "lock",
        "container",
        "packages",
        "missing packages",
    ] {
        let mut changed = archive.clone();
        match field {
            "version" => changed.identity.worker_version.push_str("-changed"),
            "source" => changed.identity.worker_source_sha256 = "c".repeat(64),
            "missing source" => changed.identity.worker_source_sha256.clear(),
            "missing packages" => changed.identity.packages.clear(),
            "lock" => changed.identity.dependency_lock_sha256 = Some("c".repeat(64)),
            "container" => changed.identity.container_digest = Some("c".repeat(64)),
            "packages" => {
                changed
                    .identity
                    .packages
                    .insert("lighteval".into(), Some("changed".into()));
            }
            _ => unreachable!(),
        }
        let error = evaluator.import_prepared(&changed).await.unwrap_err();
        assert_eq!(
            error,
            EvaluatorWorkerError::Protocol(
                "restored accuracy grader environment differs from archive producer".into()
            ),
            "{field} drift must fail at the Rust identity gate"
        );
        assert_eq!(
            evaluator.probe_next_request_id(),
            next_id,
            "{field} drift must not send any import request or private page"
        );
    }
    assert_eq!(
        evaluator.import_prepared(&archive).await.unwrap(),
        archive.loaded,
        "the matching producer must still restore through the full protocol"
    );
    assert_eq!(evaluator.probe_next_request_id(), next_id + 3);
    evaluator.shutdown().await.unwrap();
}

#[tokio::test]
async fn worker_exit_is_infrastructure_error() {
    let script = FAKE_WORKER.replace(
        "elif op == 'grade_batch':",
        "elif op == 'grade_batch':\n        raise SystemExit(7)\n    elif False:",
    );
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    let error = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            response: "A".to_string(),
        }])
        .await
        .unwrap_err();
    assert!(matches!(error, EvaluatorWorkerError::Crashed { .. }));
}

#[tokio::test]
async fn unknown_response_id_faults_pending_request_and_reaps_session() {
    let script = FAKE_WORKER
        .replace("import json, sys", "import json, sys, time")
        .replace(
            "elif op == 'grade_batch':",
            "elif op == 'grade_batch':\n        print(json.dumps({'id': request['id'] + 1, 'ok': True, 'result': {'items': []}}), flush=True)\n        time.sleep(3600)\n    elif False:",
        );
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();

    let error = tokio::time::timeout(
        Duration::from_secs(5),
        evaluator.grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            response: "A".to_string(),
        }]),
    )
    .await
    .expect("unknown response id must not leave the actual request pending")
    .unwrap_err();

    assert!(matches!(
        error,
        EvaluatorWorkerError::Protocol(ref message)
            if message.contains("did not match a pending request")
    ));
    assert!(!evaluator.probe_has_session());
}

#[tokio::test]
async fn reader_fault_before_request_rejects_the_next_request() {
    let script = r#"
import json, sys, time
for line in sys.stdin:
    request = json.loads(line)
    if request['op'] == 'hello':
        result = {'protocol': 1, 'worker_version': 'fixture', 'python_version': '3', 'python_executable': sys.executable, 'packages': {'lighteval': 'fixture'}, 'worker_source_sha256': 'a' * 64, 'dependency_lock_sha256': 'b' * 64, 'container_digest': None, 'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown']}
        print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)
        print('not-json', flush=True)
        time.sleep(3600)
"#;
    let mut evaluator = PythonEvaluator::spawn(fixture_config(script))
        .await
        .unwrap();
    tokio::task::yield_now().await;

    let error = tokio::time::timeout(
        Duration::from_millis(200),
        evaluator.grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            response: "A".to_string(),
        }]),
    )
    .await
    .expect("reader failure must not leave the next request pending")
    .unwrap_err();

    assert!(matches!(error, EvaluatorWorkerError::Json(_)));
}

#[tokio::test]
async fn grade_batch_demuxes_out_of_order_responses() {
    let script = r#"
import json, sys
pending = []
for line in sys.stdin:
    request = json.loads(line)
    op = request['op']
    if op == 'hello':
        result = {'protocol': 1, 'worker_version': 'fixture', 'python_version': '3', 'python_executable': sys.executable, 'packages': {'lighteval': 'fixture'}, 'worker_source_sha256': 'a' * 64, 'dependency_lock_sha256': 'b' * 64, 'container_digest': None, 'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown']}
        print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)
    elif op == 'grade_batch':
        pending.append(request)
        if len(pending) == 2:
            for queued in reversed(pending):
                item = queued['items'][0]
                result = {'items': [{'problem_id': item['problem_id'], 'task': 'fixture', 'correct': True, 'unparsed': False, 'confidence': float(queued['id']), 'reasoning': 'fixture', 'extracted_answer': item['response']}]}
                print(json.dumps({'id': queued['id'], 'ok': True, 'result': result}), flush=True)
            pending = []
    elif op == 'shutdown':
        print(json.dumps({'id': request['id'], 'ok': True, 'result': {'shutdown': True}}), flush=True)
        break
"#;
    let mut evaluator = PythonEvaluator::spawn(fixture_config(script))
        .await
        .unwrap();
    let first_id = evaluator.probe_take_request_id().unwrap();
    let second_id = evaluator.probe_take_request_id().unwrap();
    let dispatcher = evaluator.probe_grade_dispatcher().unwrap();
    let first_items = vec![EvaluatorGradeItem {
        problem_id: ProblemId::new("opaque-1").unwrap(),
        response: "first".to_string(),
    }];
    let second_items = vec![EvaluatorGradeItem {
        problem_id: ProblemId::new("opaque-2").unwrap(),
        response: "second".to_string(),
    }];

    let (first, second) = tokio::join!(
        dispatcher.dispatch_grade(first_id, &first_items),
        dispatcher.dispatch_grade(second_id, &second_items),
    );
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(first.items[0].problem_id.as_str(), "opaque-1");
    assert_eq!(second.items[0].problem_id.as_str(), "opaque-2");
    assert_eq!(first.items[0].confidence, first_id as f64);
    assert_eq!(second.items[0].confidence, second_id as f64);
    evaluator.shutdown().await.unwrap();
}

#[cfg(unix)]
fn is_process_alive(pid: i32) -> Result<bool, std::io::Error> {
    let result = unsafe { libc::kill(pid, 0) };
    if result == 0 {
        return Ok(true);
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => Ok(false),
        Some(libc::EPERM) => Ok(true),
        _ => Err(std::io::Error::last_os_error()),
    }
}

#[cfg(unix)]
async fn wait_for_text_file(path: &std::path::Path) -> String {
    for _ in 0..100 {
        if let Ok(text) = std::fs::read_to_string(path) {
            return text;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out waiting for {}", path.display());
}

#[cfg(unix)]
#[tokio::test]
async fn shutdown_reaps_worker_process_group_descendants() {
    let tempdir = tempdir().unwrap();
    let pid_file = tempdir.path().join("descendant.pid");
    let script = r#"
import json, pathlib, subprocess, sys
pid_file = pathlib.Path(sys.argv[1])
for line in sys.stdin:
    request = json.loads(line)
    op = request['op']
    if op == 'hello':
        sleeper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3600)'])
        pid_file.write_text(str(sleeper.pid))
        result = {'protocol': 1, 'worker_version': 'fixture', 'python_version': '3', 'python_executable': sys.executable, 'packages': {'lighteval': 'fixture'}, 'worker_source_sha256': 'a' * 64, 'dependency_lock_sha256': 'b' * 64, 'container_digest': None, 'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown']}
        print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)
    elif op == 'shutdown':
        print(json.dumps({'id': request['id'], 'ok': True, 'result': {'shutdown': True}}), flush=True)
        break
"#;
    let mut evaluator =
        PythonEvaluator::spawn(fixture_config_with_arg(script, pid_file.as_os_str()))
            .await
            .unwrap();
    let descendant_pid = wait_for_text_file(&pid_file)
        .await
        .trim()
        .parse::<i32>()
        .unwrap();
    assert!(is_process_alive(descendant_pid).unwrap());
    evaluator.shutdown().await.unwrap();
    assert!(!is_process_alive(descendant_pid).unwrap());
}

#[cfg(unix)]
#[tokio::test]
async fn drop_signals_worker_process_group_descendants() {
    let tempdir = tempdir().unwrap();
    let pid_file = tempdir.path().join("descendant.pid");
    let script = r#"
import json, pathlib, subprocess, sys
pid_file = pathlib.Path(sys.argv[1])
for line in sys.stdin:
    request = json.loads(line)
    if request['op'] == 'hello':
        sleeper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3600)'])
        pid_file.write_text(str(sleeper.pid))
        result = {'protocol': 1, 'worker_version': 'fixture', 'python_version': '3', 'python_executable': sys.executable, 'packages': {'lighteval': 'fixture'}, 'worker_source_sha256': 'a' * 64, 'dependency_lock_sha256': 'b' * 64, 'container_digest': None, 'capabilities': ['load', 'next_problems', 'grade_batch', 'shutdown']}
        print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)
"#;
    let evaluator = PythonEvaluator::spawn(fixture_config_with_arg(script, pid_file.as_os_str()))
        .await
        .unwrap();
    let descendant_pid = wait_for_text_file(&pid_file)
        .await
        .trim()
        .parse::<i32>()
        .unwrap();

    drop(evaluator);
    let mut is_reaped = false;
    for _ in 0..100 {
        if !is_process_alive(descendant_pid).unwrap() {
            is_reaped = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    if !is_reaped {
        unsafe {
            libc::kill(descendant_pid, libc::SIGKILL);
        }
    }
    assert!(is_reaped, "drop must kill evaluator-owned descendants");
}

#[tokio::test]
async fn rejected_shutdown_faults_the_session() {
    let script = FAKE_WORKER.replace("{'shutdown': True}", "{'shutdown': False}");
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();

    let error = evaluator.shutdown().await.unwrap_err();

    assert!(matches!(error, EvaluatorWorkerError::Protocol(_)));
    assert!(!evaluator.probe_has_session());
}

#[tokio::test]
async fn handshake_rejects_missing_required_capability() {
    let script = FAKE_WORKER.replace(
        "'load', 'next_problems', 'grade_batch', 'shutdown'",
        "'load', 'next_problems', 'shutdown'",
    );
    let error = match PythonEvaluator::spawn(fixture_config(&script)).await {
        Ok(_) => panic!("worker without grade_batch capability was accepted"),
        Err(error) => error,
    };
    assert!(matches!(error, EvaluatorWorkerError::Protocol(_)));
    assert!(error.to_string().contains("grade_batch"));
}

#[tokio::test]
async fn handshake_requires_locked_dependencies_or_container() {
    let script = FAKE_WORKER.replace("'dependency_lock_sha256': 'b' * 64, ", "");
    let error = match PythonEvaluator::spawn(fixture_config(&script)).await {
        Ok(_) => panic!("worker without dependency identity was accepted"),
        Err(error) => error,
    };
    assert!(matches!(error, EvaluatorWorkerError::Protocol(_)));
    assert!(error.to_string().contains("dependency lock or container"));
}

#[tokio::test]
async fn grade_rejects_ground_truth_outside_protocol() {
    let script = FAKE_WORKER.replace(
        "'extracted_answer': item['response']",
        "'extracted_answer': item['response'], 'ground_truth': 'private'",
    );
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    let error = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            response: "A".to_string(),
        }])
        .await
        .unwrap_err();
    assert!(matches!(error, EvaluatorWorkerError::Json(_)));
    assert!(error.to_string().contains("unknown field `ground_truth`"));
}

#[tokio::test]
async fn problem_rejects_private_fields_inside_prompt_messages() {
    let script = FAKE_WORKER.replace(
        "{'role': 'user', 'content': 'Question?'}",
        "{'role': 'user', 'content': 'Question?', 'private_tests': ['secret']}",
    );
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    evaluator
        .load("fixture", &EvaluatorLoadConfig::default())
        .await
        .unwrap();
    let error = evaluator.next_problems(0, 1).await.unwrap_err();
    assert!(matches!(error, EvaluatorWorkerError::Json(_)));
    assert!(error.to_string().contains("unknown field `private_tests`"));
}

#[tokio::test]
async fn problem_rejects_empty_wire_id() {
    let script = FAKE_WORKER.replace("'problem_id': 'opaque-1'", "'problem_id': ' '");
    let mut evaluator = PythonEvaluator::spawn(fixture_config(&script))
        .await
        .unwrap();
    evaluator
        .load("fixture", &EvaluatorLoadConfig::default())
        .await
        .unwrap();
    let error = evaluator.next_problems(0, 1).await.unwrap_err();
    assert!(matches!(error, EvaluatorWorkerError::Json(_)));
    assert!(error.to_string().contains("problem_id must not be empty"));
}
