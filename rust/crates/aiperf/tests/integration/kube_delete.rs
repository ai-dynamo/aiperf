// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Destructive delete witnesses against a loopback Kubernetes API.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Scenario {
    jobs: bool,
    sweeps: bool,
    metadata: bool,
    conflict: bool,
    answer: Option<&'static str>,
    record: Option<serde_json::Value>,
    unusable_record: Option<&'static str>,
    selected_config: bool,
    selected_config_equals: bool,
    context_namespace: Option<&'static str>,
}

fn run_delete(
    jobs: bool,
    sweeps: bool,
    metadata: bool,
    conflict: bool,
    args: &[&str],
) -> (std::process::Output, Vec<(String, serde_json::Value)>) {
    let (output, calls, _) = run_delete_with(
        Scenario {
            jobs,
            sweeps,
            metadata,
            conflict,
            ..Default::default()
        },
        args,
    );
    (output, calls)
}

fn run_delete_with(
    scenario: Scenario,
    args: &[&str],
) -> (std::process::Output, Vec<(String, serde_json::Value)>, bool) {
    let Scenario {
        jobs,
        sweeps,
        metadata,
        conflict,
        answer,
        record,
        unusable_record,
        selected_config,
        selected_config_equals,
        context_namespace,
    } = scenario;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let worker_calls = Arc::clone(&calls);
    let thread = std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let mut bytes = Vec::new();
            let header_end = loop {
                let mut buf = [0; 4096];
                let n = stream.read(&mut buf).unwrap();
                assert_ne!(n, 0);
                bytes.extend_from_slice(&buf[..n]);
                if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
                    break end + 4;
                }
            };
            let headers = String::from_utf8_lossy(&bytes[..header_end]).to_string();
            if headers.starts_with("STOP") {
                break;
            }
            let length = headers
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                })
                .unwrap_or(0);
            while bytes.len() < header_end + length {
                let mut buf = [0; 4096];
                let n = stream.read(&mut buf).unwrap();
                assert_ne!(n, 0);
                bytes.extend_from_slice(&buf[..n]);
            }
            let request = headers.lines().next().unwrap().to_owned();
            let body = if length == 0 {
                serde_json::Value::Null
            } else {
                serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap()
            };
            worker_calls.lock().unwrap().push((request.clone(), body));
            let present = (jobs && request.contains("/aiperfjobs/"))
                || (sweeps && request.contains("/aiperfsweeps/"));
            let (status, body) = if request.starts_with("DELETE") && conflict {
                (
                    "409 Conflict",
                    serde_json::json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":409,"message":"precondition failed"}),
                )
            } else if request.starts_with("DELETE") {
                (
                    "200 OK",
                    serde_json::json!({"kind":"Status","apiVersion":"v1","status":"Success"}),
                )
            } else if present {
                let kind = if request.contains("/aiperfjobs/") {
                    "AIPerfJob"
                } else {
                    "AIPerfSweep"
                };
                let name = request
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .split('?')
                    .next()
                    .unwrap()
                    .rsplit('/')
                    .next()
                    .unwrap();
                let mut meta = serde_json::json!({"name":name,"namespace":"bench"});
                if metadata {
                    meta["uid"] = "original-uid".into();
                    meta["resourceVersion"] = "17".into();
                }
                (
                    "200 OK",
                    serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":kind,"metadata":meta}),
                )
            } else {
                (
                    "404 Not Found",
                    serde_json::json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":404}),
                )
            };
            let body = body.to_string();
            write!(stream, "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config");
    let namespace = serde_json::to_string(context_namespace.unwrap_or("bench")).unwrap();
    std::fs::write(&config, format!("apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://{address}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: {namespace}\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n")).unwrap();
    let state = dir.path().join("last.json");
    if let Some(record) = record {
        std::fs::write(&state, record.to_string()).unwrap();
    }
    match unusable_record {
        Some("malformed") => std::fs::write(&state, "{\"job_id\":").unwrap(),
        Some("unknown-field") => std::fs::write(
            &state,
            r#"{"job_id":"target","namespace":"bench","unexpected":true}"#,
        )
        .unwrap(),
        #[cfg(unix)]
        Some("symlink") => {
            let destination = dir.path().join("protected.json");
            std::fs::write(&destination, "protected record").unwrap();
            std::os::unix::fs::symlink(&destination, &state).unwrap();
        }
        Some("directory") => std::fs::create_dir(&state).unwrap(),
        Some("no-home") | None => {}
        Some(other) => panic!("unknown record scenario: {other}"),
    }
    let original_record = unusable_record
        .filter(|kind| !matches!(*kind, "no-home" | "directory"))
        .map(|_| std::fs::read(&state).unwrap());
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let mut command = if answer.is_some() {
        let mut command = Command::new("/usr/bin/script");
        let quoted_args = args
            .iter()
            .map(|arg| format!("'{arg}'"))
            .collect::<Vec<_>>()
            .join(" ");
        command.args([
            "-qec",
            &format!("'{binary}' kube delete {quoted_args}"),
            "/dev/null",
        ]);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    } else {
        let mut command = Command::new(binary);
        command
            .args(["kube", "delete"])
            .args(args)
            .stdin(Stdio::null());
        command
    };
    if selected_config || selected_config_equals {
        if selected_config_equals {
            command.args([
                format!("--kubeconfig={}", config.display()),
                "--kube-context=stub".to_owned(),
            ]);
        } else {
            command.args([
                "--kubeconfig",
                config.to_str().unwrap(),
                "--kube-context",
                "stub",
            ]);
        }
        command.env("KUBECONFIG", dir.path().join("unreadable"));
    } else {
        command.env("KUBECONFIG", &config);
    }
    if unusable_record == Some("no-home") {
        command
            .env_remove("HOME")
            .env_remove("AIPERF_LAST_KUBE_BENCHMARK_PATH");
    } else {
        command.env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &state);
    }
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ] {
        command.env_remove(key);
    }
    let output = if let Some(answer) = answer {
        let mut child = command.spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(answer.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    } else {
        command.output().unwrap()
    };
    let mut stop = std::net::TcpStream::connect(address).unwrap();
    stop.write_all(b"STOP / HTTP/1.1\r\n\r\n").unwrap();
    thread.join().unwrap();
    let observed = calls.lock().unwrap().clone();
    if let Some(original) = original_record {
        assert_eq!(std::fs::read(&state).unwrap(), original);
        if unusable_record == Some("symlink") {
            assert!(std::fs::symlink_metadata(&state).unwrap().is_symlink());
        }
    }
    (output, observed, state.exists())
}

#[test]
fn delete_tty_confirmation_accepts_only_yes() {
    for (answer, accepted) in [
        ("y\n", true),
        (" YES \n", true),
        ("n\n", false),
        ("\n", false),
        ("\u{0004}", false),
    ] {
        let (output, calls, _) = run_delete_with(
            Scenario {
                jobs: true,
                metadata: true,
                answer: Some(answer),
                ..Default::default()
            },
            &["target"],
        );
        assert!(output.status.success(), "{output:?}");
        let transcript = String::from_utf8_lossy(&output.stdout);
        assert!(transcript.contains("Delete AIPerfJob target in namespace bench? [y/N]"));
        assert_eq!(
            calls
                .iter()
                .any(|(request, _)| request.starts_with("DELETE")),
            accepted,
            "{transcript}"
        );
    }
}

#[test]
fn delete_last_record_selects_kind_and_clears_only_exact_match() {
    for kind in ["AIPerfJob", "AIPerfSweep"] {
        let (output, calls, remains) = run_delete_with(
            Scenario {
                jobs: true,
                sweeps: true,
                metadata: true,
                record: Some(
                    serde_json::json!({"job_id":"target","namespace":"bench","kind":kind}),
                ),
                ..Default::default()
            },
            &["--force"],
        );
        assert!(output.status.success(), "{output:?}");
        assert_eq!(calls.len(), 3);
        assert!(!remains);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let notice = stdout
            .find("Using last benchmark: target in bench")
            .unwrap();
        assert!(notice < stdout.find("Deleted").unwrap());
    }
    for record in [
        serde_json::json!({"job_id":"other","namespace":"bench","kind":"AIPerfJob"}),
        serde_json::json!({"job_id":"target","namespace":"other","kind":"AIPerfJob"}),
        serde_json::json!({"job_id":"target","namespace":"bench","kind":"AIPerfSweep"}),
    ] {
        let (output, _, remains) = run_delete_with(
            Scenario {
                jobs: true,
                metadata: true,
                record: Some(record),
                ..Default::default()
            },
            &["target", "--force"],
        );
        assert!(output.status.success(), "{output:?}");
        assert!(remains);
    }
    for (force, conflict) in [(false, false), (true, true)] {
        let args = if force { vec!["--force"] } else { vec![] };
        let (_, calls, remains) = run_delete_with(
            Scenario {
                jobs: true,
                metadata: true,
                conflict,
                record: Some(
                    serde_json::json!({"job_id":"target","namespace":"bench","kind":"AIPerfJob"}),
                ),
                ..Default::default()
            },
            &args,
        );
        assert!(remains);
        assert_eq!(
            calls
                .iter()
                .any(|(request, _)| request.starts_with("DELETE")),
            force
        );
    }
}

#[test]
fn delete_success_survives_unusable_saved_record() {
    for kind in [
        "malformed",
        "unknown-field",
        "symlink",
        "directory",
        "no-home",
    ]
    .into_iter()
    // The symlink scenario's setup is unix-only (see run_delete_with).
    .filter(|kind| cfg!(unix) || *kind != "symlink")
    {
        let (output, calls, remains) = run_delete_with(
            Scenario {
                jobs: true,
                metadata: true,
                unusable_record: Some(kind),
                ..Default::default()
            },
            &["target", "--force"],
        );
        assert!(output.status.success(), "{kind}: {output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("Deleted AIPerfJob target"));
        assert!(String::from_utf8_lossy(&output.stderr).contains("Warning:"));
        let deletes = calls
            .iter()
            .filter(|(request, _)| request.starts_with("DELETE"))
            .collect::<Vec<_>>();
        assert_eq!(deletes.len(), 1);
        assert_eq!(
            deletes[0].1["preconditions"],
            serde_json::json!({"uid":"original-uid","resourceVersion":"17"})
        );
        assert_eq!(remains, kind != "no-home");

        let (output, calls, _) = run_delete_with(
            Scenario {
                jobs: true,
                metadata: true,
                unusable_record: Some(kind),
                ..Default::default()
            },
            &["--force"],
        );
        assert!(
            !output.status.success(),
            "default selection must fail closed"
        );
        assert!(calls.is_empty());
    }
}

#[test]
fn delete_explicit_configuration_overrides_ambient_config() {
    let (output, calls, _) = run_delete_with(
        Scenario {
            jobs: true,
            metadata: true,
            selected_config: true,
            ..Default::default()
        },
        &["target", "--force"],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(calls.len(), 4);
}

#[test]
fn delete_parser_accepts_equals_forms_for_value_selectors() {
    for kind in ["job", "sweep"] {
        let selector = format!("--kind={kind}");
        for name in ["target", "--job-id=target"] {
            let (output, calls) = run_delete(
                true,
                true,
                true,
                false,
                &[
                    name,
                    &selector,
                    if kind == "job" {
                        "--namespace=bench"
                    } else {
                        "-n=bench"
                    },
                    "--force",
                ],
            );
            assert!(output.status.success(), "{output:?}");
            assert_eq!(calls.len(), 3);
        }
    }
}

#[test]
fn delete_parser_accepts_equals_forms_for_configuration() {
    let (output, calls, _) = run_delete_with(
        Scenario {
            jobs: true,
            metadata: true,
            selected_config_equals: true,
            ..Default::default()
        },
        &["target", "--kind=job", "--force"],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(calls.len(), 3);
}

#[test]
fn delete_parser_rejects_repeated_selectors_before_configuration_or_api() {
    for args in [
        vec!["target", "--kind", "job", "--kind", "sweep", "--force"],
        vec!["target", "--kind=job", "--kind", "sweep", "--force"],
        vec!["target", "--kind", "job", "--kind=job", "--force"],
        vec!["target", "-n", "bench", "--namespace", "other", "--force"],
        vec!["target", "--namespace=bench", "-n", "other", "--force"],
        vec![
            "target",
            "--kubeconfig",
            "missing-a",
            "--kubeconfig",
            "missing-b",
            "--force",
        ],
        vec![
            "target",
            "--kube-context",
            "stub",
            "--kube-context",
            "other",
            "--force",
        ],
        vec![
            "target",
            "--kubeconfig=missing-a",
            "--kubeconfig",
            "missing-b",
            "--force",
        ],
        vec![
            "target",
            "--kube-context=stub",
            "--kube-context",
            "other",
            "--force",
        ],
        vec!["--job-id", "target", "--name", "other", "--force"],
        vec!["--job-id=target", "--name=other", "--force"],
        vec!["target", "--job-id=other", "--force"],
    ] {
        let (output, calls) = run_delete(true, true, true, false, &args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        assert!(calls.is_empty(), "{args:?}: {calls:?}");
    }
}

#[test]
fn delete_end_of_options_preserves_positionals_defaults_and_consent() {
    for (args, forced) in [
        (vec!["--force", "--", "target"], true),
        (vec!["target", "--"], false),
        (vec!["--force=false", "--", "target"], false),
    ] {
        let (output, calls) = run_delete(true, false, true, false, &args);
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert_eq!(
            calls
                .iter()
                .any(|(request, _)| request.starts_with("DELETE")),
            forced
        );
    }
    let (output, calls, remains) = run_delete_with(
        Scenario {
            jobs: true,
            sweeps: true,
            metadata: true,
            record: Some(
                serde_json::json!({"job_id":"target","namespace":"bench","kind":"AIPerfJob"}),
            ),
            ..Default::default()
        },
        &["--"],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(calls.len(), 1);
    assert!(calls[0].0.contains("aiperfjobs"));
    assert!(remains);
    for args in [
        vec!["--", "target", "--force"],
        vec!["target", "--", "--force"],
        vec!["--force", "--", "target", "--help"],
        vec!["--force", "--", "target", "-h"],
    ] {
        let (output, calls) = run_delete(true, false, true, false, &args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        assert!(calls.is_empty());
    }
}

#[test]
fn delete_force_grammar_preserves_explicit_false_and_negative_consent() {
    for (flag, forced) in [
        ("--force=true", true),
        ("--force=false", false),
        ("--no-force", false),
        ("-f=false", false),
        ("--no-force=true", false),
        ("--no-force=false", true),
        ("--force=YES", true),
        ("--force=0", false),
    ] {
        let (output, calls) = run_delete(true, false, true, false, &["target", flag]);
        assert!(output.status.success(), "{flag}: {output:?}");
        assert_eq!(
            calls
                .iter()
                .any(|(request, _)| request.starts_with("DELETE")),
            forced,
            "{flag}: {calls:?}"
        );
        if !forced {
            assert!(String::from_utf8_lossy(&output.stderr).contains("refusing to delete"));
        }
    }
}

#[test]
fn delete_force_grammar_rejects_repetition_and_invalid_values_before_api() {
    for args in [
        vec!["target", "--force", "--force"],
        vec!["target", "-f", "--force"],
        vec!["target", "--force", "--no-force"],
        vec!["target", "--force=true", "--force=false"],
        vec!["target", "--force=maybe"],
        vec!["target", "--force=on"],
        vec!["target", "--force=off"],
        vec!["target", "--force="],
        vec!["target", "--force= true "],
        vec!["target", "--force", "false"],
    ] {
        let (output, calls) = run_delete(true, false, true, false, &args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        assert!(calls.is_empty(), "{args:?}: {calls:?}");
    }
}

#[test]
fn delete_rejects_target_path_and_query_injection_before_any_api_call() {
    for value in [
        "../target",
        "target/child",
        ".",
        "..",
        "target?x=1",
        "target#fragment",
        "target%2fchild",
        "target\\child",
        "target\nchild",
    ] {
        for args in [
            vec![value, "--force"],
            vec!["target", "--namespace", value, "--force"],
        ] {
            let (output, calls) = run_delete(true, false, true, false, &args);
            assert!(!output.status.success(), "{args:?}: {output:?}");
            assert!(calls.is_empty(), "{args:?}: {calls:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("safe Kubernetes resource path segment")
            );
            assert!(!String::from_utf8_lossy(&output.stderr).contains(value));
        }
    }
    for name in ["dotted.authored", &"a".repeat(120)] {
        let (output, calls) = run_delete(true, false, true, false, &[name, "--force"]);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(calls.len(), 4);
    }
}

#[test]
fn delete_refuses_option_tokens_as_separate_values_and_name_alias() {
    for flag in [
        "--job-id",
        "--kind",
        "-n",
        "--namespace",
        "--kubeconfig",
        "--kube-context",
    ] {
        for value in ["--", "--force"] {
            let (output, calls) = run_delete(
                true,
                false,
                true,
                false,
                &[flag, value, "--force", "target"],
            );
            assert_eq!(output.status.code(), Some(2), "{flag}: {output:?}");
            assert!(calls.is_empty());
        }
    }
    for args in [
        vec!["--name", "target", "--force"],
        vec!["--name=target", "--force"],
    ] {
        let (output, calls) = run_delete(true, false, true, false, &args);
        assert_eq!(output.status.code(), Some(2));
        assert!(calls.is_empty());
    }
}

#[test]
fn delete_validates_saved_and_context_path_segments_without_echoing_input() {
    for scenario in [
        Scenario {
            record: Some(
                serde_json::json!({"job_id":"../saved-secret","namespace":"bench","kind":"AIPerfJob"}),
            ),
            ..Default::default()
        },
        Scenario {
            record: Some(
                serde_json::json!({"job_id":"target","namespace":"bench/../saved-secret","kind":"AIPerfJob"}),
            ),
            ..Default::default()
        },
    ] {
        let (output, calls, remains) = run_delete_with(scenario, &["--force"]);
        assert_eq!(output.status.code(), Some(2));
        assert!(calls.is_empty());
        assert!(remains);
        assert!(!String::from_utf8_lossy(&output.stderr).contains("saved-secret"));
        assert!(output.stdout.is_empty());
    }
    let (output, calls, _) = run_delete_with(
        Scenario {
            context_namespace: Some("bench/../context-secret"),
            ..Default::default()
        },
        &["target", "--force"],
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(calls.is_empty());
    assert!(!String::from_utf8_lossy(&output.stderr).contains("context-secret"));
}

#[test]
fn delete_missing_target_is_not_success() {
    let (output, calls) = run_delete(false, false, true, false, &["target", "--force"]);
    assert!(!output.status.success());
    assert!(calls.iter().all(|(request, _)| request.starts_with("GET")));
}

#[test]
fn delete_refuses_off_tty_without_force() {
    let (output, calls) = run_delete(true, false, true, false, &["target"]);
    assert!(output.status.success(), "{:?}", output);
    assert!(String::from_utf8_lossy(&output.stderr).contains("refusing to delete"));
    assert!(calls.iter().all(|(request, _)| request.starts_with("GET")));
}

#[test]
fn delete_positional_resolves_both_kinds_and_sends_preconditions() {
    for (jobs, sweeps, plural) in [(true, false, "aiperfjobs"), (false, true, "aiperfsweeps")] {
        let (output, calls) = run_delete(jobs, sweeps, true, false, &["target", "--force"]);
        assert!(output.status.success(), "{:?}", output);
        assert_eq!(calls.len(), 4);
        assert!(calls[3].0.contains(plural));
        assert_eq!(
            calls[3].1["preconditions"],
            serde_json::json!({"uid":"original-uid","resourceVersion":"17"})
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("Deleted"));
    }
}

#[test]
fn delete_ambiguity_requires_short_kind() {
    let (output, calls) = run_delete(true, true, true, false, &["target", "--force"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--kind job or --kind sweep"));
    assert_eq!(calls.len(), 2);
    for kind in ["job", "sweep"] {
        let (output, calls) = run_delete(
            true,
            true,
            true,
            false,
            &["--job-id", "target", "--kind", kind, "-f"],
        );
        assert!(output.status.success(), "{:?}", output);
        assert_eq!(calls.len(), 3);
    }
}

#[test]
fn delete_missing_identity_and_precondition_conflict_never_report_success() {
    let (output, calls) = run_delete(true, false, false, false, &["target", "--force"]);
    assert!(!String::from_utf8_lossy(&output.stdout).contains("Deleted"));
    assert!(calls.iter().all(|(request, _)| request.starts_with("GET")));
    let (output, calls) = run_delete(true, false, true, true, &["target", "--force"]);
    assert!(!output.status.success());
    assert!(!String::from_utf8_lossy(&output.stdout).contains("Deleted"));
    assert_eq!(calls.len(), 5);
}
