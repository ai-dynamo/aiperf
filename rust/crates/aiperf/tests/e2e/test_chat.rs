// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

#[tokio::test]
async fn empty_api_key_chat_uses_truthy_environment_fallback() {
    for (authored, environment, expected) in [
        (Some(""), None, None),
        (Some(""), Some(""), None),
        (Some(""), Some("fixture-env"), Some("Bearer fixture-env")),
        (None, Some("fixture-env"), Some("Bearer fixture-env")),
        (Some(" "), Some("fixture-env"), Some("Bearer")),
        (Some(""), Some(" "), Some("Bearer")),
        (
            Some("fixture-cli"),
            Some("fixture-env"),
            Some("Bearer fixture-cli"),
        ),
    ] {
        let config = MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..MockServerConfig::default()
        };
        let h = AIPerfHarness::new_with(config).await;
        let mut cmd = std::process::Command::new(exec_binary());
        cmd.args([
            "chat",
            "--model",
            "mock-model",
            "--url",
            &h.mock.url,
            "--tokenizer",
            "builtin",
            "--quick",
            "hello",
        ]);
        cmd.env_remove("OPENAI_API_KEY");
        if let Some(value) = environment {
            cmd.env("OPENAI_API_KEY", value);
        }
        if let Some(value) = authored {
            cmd.args(["--api-key", value]);
        }
        let output = cmd.output().expect("run chat credential fixture");
        assert!(
            output.status.success(),
            "chat cell authored={authored:?} environment={environment:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let captures = h.mock.state.request_captures();
        let inference: Vec<_> = captures
            .iter()
            .filter(|c| c.route == "/v1/chat/completions")
            .collect();
        assert_eq!(
            inference.len(),
            1,
            "chat cell authored={authored:?} environment={environment:?}"
        );
        assert_eq!(
            inference[0].header("authorization"),
            expected.map(str::as_bytes),
            "chat cell authored={authored:?} environment={environment:?}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn chat_environment_key_preserves_non_utf8_bytes_or_rejects_invalid_headers() {
    use std::os::unix::ffi::OsStringExt;

    for (key, is_valid) in [
        (b"fixture-\xff".as_slice(), true),
        (b"fixture-\xff\n".as_slice(), false),
    ] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..MockServerConfig::default()
        })
        .await;
        let output = std::process::Command::new(exec_binary())
            .args([
                "chat",
                "--model",
                "mock-model",
                "--url",
                &h.mock.url,
                "--tokenizer",
                "builtin",
                "--quick",
                "hello",
                "--api-key",
                "",
            ])
            .env("OPENAI_API_KEY", std::ffi::OsString::from_vec(key.to_vec()))
            .output()
            .expect("run non-UTF-8 credential fixture");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let captures = h.mock.state.request_captures();
        let inference: Vec<_> = captures
            .iter()
            .filter(|c| c.route == "/v1/chat/completions")
            .collect();
        if is_valid {
            assert!(
                output.status.success(),
                "valid byte-key cell failed: {stderr}"
            );
            assert_eq!(inference.len(), 1);
            let mut expected = b"Bearer ".to_vec();
            expected.extend_from_slice(key);
            assert_eq!(
                inference[0].header("authorization"),
                Some(expected.as_slice())
            );
        } else {
            assert!(!output.status.success(), "invalid header cell was accepted");
            assert!(inference.is_empty(), "invalid credential reached inference");
            assert!(stderr.contains("OPENAI_API_KEY cannot form a valid Authorization header"));
            // The boundary must leave this diagnostic byte-for-byte intact: its
            // prose merely names the header, it does not assign one.
            assert!(
                !stderr.contains("<redacted>"),
                "the validation diagnostic was mangled by redaction: {stderr}"
            );
        }
        assert!(
            !stderr.contains("fixture-"),
            "credential diagnostic exposed fixture material"
        );
    }
}

#[tokio::test]
async fn chat_cli_key_rejects_cr_lf_without_network_or_value_diagnostics() {
    for key in ["fixture-cli-\r", "fixture-cli-\n", "fixture-cli-\r\n"] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..MockServerConfig::default()
        })
        .await;
        let output = std::process::Command::new(exec_binary())
            .args([
                "chat",
                "--model",
                "mock-model",
                "--url",
                &h.mock.url,
                "--tokenizer",
                "builtin",
                "--quick",
                "hello",
                "--api-key",
                key,
            ])
            .output()
            .expect("run invalid CLI-key fixture");
        assert!(
            !output.status.success(),
            "HTTP-invalid CLI key was accepted"
        );
        assert!(
            h.mock
                .state
                .request_captures()
                .iter()
                .all(|c| c.route != "/v1/chat/completions"),
            "invalid CLI credential reached inference"
        );
        let diagnostics = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            diagnostics.contains("--api-key cannot form a valid Authorization header"),
            "invalid CLI-key diagnostic did not name the flag"
        );
        assert!(
            !diagnostics.contains("<redacted>"),
            "the validation diagnostic was mangled by redaction: {diagnostics}"
        );
        assert!(
            !diagnostics.contains("fixture-cli-"),
            "credential diagnostic exposed fixture material"
        );
    }
}

/// A foreign-scheme `--url` must be refused at the CLI boundary —
/// visible exit code and diagnostic, and no request to the endpoint — not
/// silently rewritten to `http://…` and dialed. Two refusal paths:
///
/// - A bare `scheme:opaque` form (`ws:8000`) is left intact by the shared
///   `normalize_http_url` and is not a parseable absolute URI at all:
///   `Scheme2::parse` returns `None` for a colon not followed by `//`, so
///   `http::Uri`'s `parse_full` takes the `scheme.is_none()` branch and
///   rejects the non-empty remainder, and the transport's own parse fails
///   first.
/// - A foreign scheme carrying an authority (`ws://host`) parses and reaches
///   the scheme gate, which refuses it before any socket is dialed.
#[tokio::test]
async fn chat_refuses_foreign_scheme_urls_before_any_dial() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;

    for url in ["ws:8000", "data:8000"] {
        let output = std::process::Command::new(exec_binary())
            .args([
                "chat",
                "--model",
                "mock-model",
                "--url",
                url,
                "--tokenizer",
                "builtin",
                "--quick",
                "hello",
            ])
            .output()
            .expect("run chat foreign-scheme fixture");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{url}: {stderr}");
        assert!(stderr.contains("bad url"), "{url}: {stderr}");
        assert!(
            stderr.contains(&format!("{url}/v1/chat/completions")),
            "{url}: the refusal must show the un-rewritten URL: {stderr}"
        );
        assert!(
            !stderr.contains(&format!("http://{url}")),
            "{url}: the URL was silently rewritten to http: {stderr}"
        );
        assert!(
            !stderr.contains("connect "),
            "{url}: a dial was attempted: {stderr}"
        );
    }

    // The authority form targets the mock's own port, so a silent rewrite or
    // a refusal that happened after connecting would show up as a captured
    // request.
    let authority_url = h.mock.url.replacen("http://", "ws://", 1);
    let output = std::process::Command::new(exec_binary())
        .args([
            "chat",
            "--model",
            "mock-model",
            "--url",
            &authority_url,
            "--tokenizer",
            "builtin",
            "--quick",
            "hello",
        ])
        .output()
        .expect("run chat authority-scheme fixture");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("chat url must be http/https"),
        "the scheme gate must name the refusal: {stderr}"
    );
    assert!(
        h.mock
            .state
            .request_captures()
            .iter()
            .all(|capture| capture.route != "/v1/chat/completions"),
        "a foreign-scheme URL reached inference"
    );
}

fn prompt_token_counts(stdout: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for (idx, _) in stdout.match_indices("prompt tokens cached") {
        let prefix = &stdout[..idx];
        let prefix = prefix.trim_end();
        if let Some(slash) = prefix.rfind('/') {
            let digits: String = prefix[slash + 1..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(n) = digits.parse::<u32>() {
                out.push(n);
            }
        }
    }
    out
}

#[test]
fn test_chat_warns_once_only_when_tls_verification_is_disabled() {
    const WARNING: &str = "SSL certificate verification is DISABLED - this is insecure. \
        This should only be used for testing in a trusted environment.";
    for mode in [None, Some("true"), Some("false")] {
        let mut command = std::process::Command::new(exec_binary());
        command
            .args(["chat", "--model", "mock-model", "--tokenizer", "builtin"])
            .env_remove("OPENAI_API_KEY")
            .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
            .env_remove("AIPERF_CHAT_READ_TIMEOUT")
            .env_remove("AIPERF_HTTP_SSL_VERIFY")
            .stdin(std::process::Stdio::null());
        if let Some(mode) = mode {
            command.env("AIPERF_HTTP_SSL_VERIFY", mode);
        }
        let output = command.output().expect("run interactive chat with EOF");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{stderr}");
        assert_eq!(
            stderr.matches(WARNING).count(),
            usize::from(mode == Some("false")),
            "mode={mode:?}: {stderr}"
        );
    }
}

#[test]
fn test_chat_invalid_ssl_verify_is_refused_before_an_interactive_turn() {
    let output = std::process::Command::new(exec_binary())
        .args([
            "chat",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "https://127.0.0.1:1",
        ])
        .env_remove("OPENAI_API_KEY")
        .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
        .env_remove("AIPERF_CHAT_READ_TIMEOUT")
        .env("AIPERF_HTTP_SSL_VERIFY", "bogus")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run interactive chat with immediate EOF");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("AIPERF_HTTP_SSL_VERIFY"), "{stderr}");
    assert!(stderr.contains("bogus"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn test_chat_timeout_overflow_reports_env_variable() {
    for var in ["AIPERF_CHAT_CONNECT_TIMEOUT", "AIPERF_CHAT_READ_TIMEOUT"] {
        let output = std::process::Command::new(exec_binary())
            .args([
                "chat",
                "--model",
                "mock-model",
                "--tokenizer",
                "builtin",
                "--url",
                "http://127.0.0.1:1",
                "--quick",
                "hello",
            ])
            .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
            .env_remove("AIPERF_CHAT_READ_TIMEOUT")
            .env(var, "1e300")
            .output()
            .expect("run native chat command");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{var}: {stderr}");
        assert!(stderr.contains(var), "{stderr}");
        assert!(stderr.contains("duration range"), "{stderr}");
        assert!(
            stderr.contains("9223372036.854775807"),
            "{var}: the refusal must state the bound: {stderr}"
        );
        assert!(
            stderr.contains("\"1e300\""),
            "{var}: the refusal must show the offending value: {stderr}"
        );
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
}

#[test]
fn test_chat_timeout_nanosecond_range_and_interactive_cause_chain() {
    use std::process::{Command, Stdio};
    for var in ["AIPERF_CHAT_CONNECT_TIMEOUT", "AIPERF_CHAT_READ_TIMEOUT"] {
        for value in ["1e300", "1e10"] {
            // Interactive mode refuses an invalid timeout knob at startup,
            // before any turn; an immediate stdin EOF must not mask the
            // rejection, and the printed error keeps the complete cause chain.
            let child = Command::new(exec_binary())
                .args([
                    "chat",
                    "--model",
                    "mock-model",
                    "--tokenizer",
                    "builtin",
                    "--url",
                    "http://127.0.0.1:1",
                ])
                .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
                .env_remove("AIPERF_CHAT_READ_TIMEOUT")
                .env(var, value)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("run interactive chat");
            let output = child.wait_with_output().expect("finish chat");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(1), "{stderr}");
            assert!(stderr.contains(var), "{stderr}");
            assert!(stderr.contains("duration range"), "{stderr}");
            assert!(!stderr.contains("panicked"), "{stderr}");
            assert!(
                stderr.contains("9223372036.854775807"),
                "{var}={value}: the refusal must state the bound: {stderr}"
            );
            assert!(
                stderr.contains(&format!("{value:?}")),
                "{var}={value}: the refusal must show the offending value: {stderr}"
            );
            if value == "1e300" {
                assert!(
                    stderr.contains("cannot convert float seconds"),
                    "{var}: the cause chain must retain the conversion error: {stderr}"
                );
            }
        }
    }
}

#[test]
fn test_chat_interactive_turn_error_keeps_cause_chain() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    // A per-turn transport failure prints the full cause chain (like --quick)
    // and the interactive session still ends cleanly at stdin EOF.
    let mut child = Command::new(exec_binary())
        .args([
            "chat",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "http://127.0.0.1:1",
        ])
        .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
        .env_remove("AIPERF_CHAT_READ_TIMEOUT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run interactive chat");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"hello\n")
        .expect("write turn");
    let output = child.wait_with_output().expect("finish chat at EOF");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    assert!(stderr.contains("request failed:"), "{stderr}");
    assert!(stderr.contains("connect 127.0.0.1:1"), "{stderr}");
    assert!(
        stderr.to_lowercase().contains("refused"),
        "the cause chain must retain the transport error: {stderr}"
    );
}

#[tokio::test]
async fn test_quick_prints_stats() {
    let h = AIPerfHarness::new().await;
    let r = h.run_no_server(&format!(
        "chat --model mock-model --url {} --tokenizer builtin --quick \"hello there, who are you?\"",
        h.mock.url
    ));
    assert_eq!(r.exit_code, 0, "{}", r.stderr);
    assert!(r.stdout.contains("TTFT:"));
    assert!(r.stdout.contains("TPS:"));
    assert!(r.stdout.contains("Cache:"));
}

#[tokio::test]
async fn quick_reads_a_mislabeled_sse_answer_past_the_json_cap() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mislabeled SSE fixture");
    let address = listener.local_addr().expect("fixture address");
    let server = tokio::time::timeout(std::time::Duration::from_secs(30), async move {
        let (mut stream, _) = listener.accept().await.expect("accept chat request");
        let mut request = Vec::new();
        let mut buffer = [0u8; 4096];
        let head_end = loop {
            let count = stream.read(&mut buffer).await.expect("read request head");
            assert_ne!(count, 0, "client closed before sending its request");
            request.extend_from_slice(&buffer[..count]);
            if let Some(end) = request.windows(4).position(|part| part == b"\r\n\r\n") {
                break end + 4;
            }
            assert!(
                request.len() < 64 * 1024,
                "fixture request head is too large"
            );
        };
        let head = String::from_utf8_lossy(&request[..head_end]);
        let content_length: usize = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().expect("request content length"))
            })
            .expect("chat sends a content length");
        while request.len() < head_end + content_length {
            let count = stream.read(&mut buffer).await.expect("read request body");
            assert_ne!(count, 0, "client closed before completing its request");
            request.extend_from_slice(&buffer[..count]);
        }

        // Every comment is a small complete frame. Only the total exceeds the
        // envelope cap; the sole answer lies beyond it in the unread remainder.
        let comments = ": keepalive\n\n".repeat(6000);
        assert!(comments.len() > 64 * 1024);
        let answer = "data: {\"choices\":[{\"delta\":{\"content\":\"late-answer\"}}]}\n\n\
                      data: [DONE]\n\n";
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            comments.len() + answer.len()
        );
        stream.write_all(head.as_bytes()).await.expect("write head");
        stream
            .write_all(comments.as_bytes())
            .await
            .expect("write comment frames");
        stream.flush().await.expect("flush initial frames");
        stream
            .write_all(answer.as_bytes())
            .await
            .expect("write late answer");
        stream.flush().await.expect("flush response");
    });
    let client = tokio::task::spawn_blocking(move || {
        let artifacts = tempfile::tempdir().expect("fixture artifacts");
        let args = [
            "chat".to_owned(),
            "--model".to_owned(),
            "mock-model".to_owned(),
            "--url".to_owned(),
            format!("http://{address}"),
            "--tokenizer".to_owned(),
            "builtin".to_owned(),
            "--quick".to_owned(),
            "hello".to_owned(),
        ];
        spawn_child_with_binary(
            std::path::Path::new(&exec_binary()),
            args.to_vec(),
            &[
                ("AIPERF_CHAT_CONNECT_TIMEOUT", "10"),
                ("AIPERF_CHAT_READ_TIMEOUT", "10"),
            ],
            &["OPENAI_API_KEY"],
            30,
            artifacts.path(),
            None,
        )
        .finish()
    });
    let (server, result) = tokio::join!(server, client);
    server.expect("fixture server must complete");
    let result = result.expect("chat child task");
    assert_eq!(result.exit_code, 0, "{}", result.stderr);
    assert!(result.stdout.contains("late-answer"), "{}", result.stdout);
    assert!(!result.stdout.contains("(no tokens received)"));
    assert!(result.stdout.contains("TTFT:"), "{}", result.stdout);
}

#[tokio::test]
async fn test_placeholder_model_name_warns_and_falls_back_to_builtin() {
    // With no --tokenizer, a placeholder-looking model
    // name must not trial an offline HuggingFace lookup — the chat arm
    // warns on stderr (the oracle's verbatim wording, shared with profile)
    // and falls back to the builtin tokenizer.
    let h = AIPerfHarness::new().await;
    let r = h.run_no_server(&format!(
        "chat --model mock-model --url {} --quick \"hello there\"",
        h.mock.url
    ));
    assert_eq!(r.exit_code, 0, "{}", r.stderr);
    // Compare whitespace-normalized: the emitted warning is one line, while
    // the Rust literal folds its continuation indentation.
    let expected = "WARNING: Model name 'mock-model' looks like a placeholder; \
        defaulting tokenizer to 'builtin' (tiktoken o200k_base). \
        Pass --tokenizer <name> to override."
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let normalized = r.stderr.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(normalized.contains(&expected), "stderr: {}", r.stderr);
    assert!(r.stdout.contains("TTFT:"), "stdout: {}", r.stdout);
}

/// A mock slow enough that every reply reports an inter-token latency line:
/// with the default near-zero decode time the `ITL:` row is omitted.
async fn timed_mock_harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        ttft: 20.0,
        itl: 10.0,
        ..MockServerConfig::default()
    })
    .await
}

/// Two turns fed over piped stdin by [`run_chat_over_stdin`].
#[tokio::test]
async fn test_multi_turn_resends_history() {
    let h = timed_mock_harness().await;
    let stdout = run_chat_over_stdin(
        &h.mock.url,
        "tell me a short story\ncontinue the story\n",
        &[],
    );
    assert_eq!(stdout.matches("TTFT:").count(), 2);
    for label in ["TPS:", "ITL:", "Cache:"] {
        assert!(stdout.contains(label), "missing {label}: {stdout}");
    }
    let prompts = prompt_token_counts(&stdout);
    assert_eq!(prompts.len(), 2);
    assert!(prompts[1] > prompts[0]);
}

/// Two identical turns fed over piped stdin by [`run_chat_over_stdin`].
#[tokio::test]
async fn test_no_history_is_stateless() {
    let h = timed_mock_harness().await;
    let stdout = run_chat_over_stdin(
        &h.mock.url,
        "repeat this exactly\nrepeat this exactly\n",
        &["--no-history"],
    );
    assert_eq!(stdout.matches("TTFT:").count(), 2, "{stdout}");
    assert!(stdout.contains("ITL:"), "{stdout}");
    let prompts = prompt_token_counts(&stdout);
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[0], prompts[1]);
}

/// Bypasses the shared harness because it wires stdin to `/dev/null`.
fn run_chat_over_stdin(url: &str, stdin_text: &str, extra_args: &[&str]) -> String {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    let mut cmd = Command::new(exec_binary());
    cmd.arg("chat")
        .arg("--model")
        .arg("mock-model")
        .arg("--url")
        .arg(url)
        .arg("--tokenizer")
        .arg("builtin");
    for a in extra_args {
        cmd.arg(a);
    }
    cmd.env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().expect("spawn aiperf chat");
    child
        .stdin
        .take()
        .expect("child stdin")
        .write_all(stdin_text.as_bytes())
        .expect("write stdin");

    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("child stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("child stderr")
        .read_to_string(&mut stderr)
        .expect("read stderr");

    let status = child.wait().expect("wait aiperf chat");
    assert_eq!(status.code().unwrap_or(-1), 0, "{stderr}");
    stdout
}

/// The oracle composes the system message only for a truthy `--system-prompt`
/// (`[{"role": "system", ...}] if system_prompt else []`), so an empty value
/// means "no system message" rather than an empty one. This is command-specific
/// oracle parity: the oracle's `profile` validator rejects an empty prompt
/// outright (`config/dataset/system_prompt.py`), so the two commands
/// legitimately differ here and neither is being reconciled to the other.
#[tokio::test]
async fn chat_empty_system_prompt_sends_no_system_message() {
    for (prompt, expect_system) in [("", false), ("be terse", true)] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..MockServerConfig::default()
        })
        .await;
        let output = std::process::Command::new(exec_binary())
            .args([
                "chat",
                "--model",
                "mock-model",
                "--url",
                &h.mock.url,
                "--tokenizer",
                "builtin",
                "--system-prompt",
                prompt,
                "--quick",
                "hi",
            ])
            .env_remove("OPENAI_API_KEY")
            .output()
            .expect("run chat system-prompt fixture");
        assert!(
            output.status.success(),
            "prompt={prompt:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let captures = h.mock.state.request_captures();
        let inference: Vec<_> = captures
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .collect();
        assert_eq!(inference.len(), 1, "prompt={prompt:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&inference[0].body).expect("request body json");
        let messages = body["messages"].as_array().expect("messages array");
        if expect_system {
            assert_eq!(messages.len(), 2, "prompt={prompt:?}: {body}");
            assert_eq!(messages[0]["role"], "system", "prompt={prompt:?}: {body}");
            assert_eq!(messages[0]["content"], prompt, "prompt={prompt:?}: {body}");
        } else {
            assert_eq!(
                messages.len(),
                1,
                "prompt={prompt:?}: an empty --system-prompt must not add a system message: {body}"
            );
            assert_eq!(messages[0]["role"], "user", "prompt={prompt:?}: {body}");
        }
    }
}

/// A credential-bearing `--url` that cannot be parsed must not print
/// its userinfo. The CLI's top-level error boundary redacts the URL, so the
/// password never reaches stdout or stderr.
#[tokio::test]
async fn test_invalid_credential_url_is_redacted() {
    let mut cmd = std::process::Command::new(exec_binary());
    cmd.args([
        "chat",
        "--model",
        "mock-model",
        "--url",
        "http://user:pa55word@ho st",
        "--tokenizer",
        "builtin",
        "--quick",
        "hello",
    ]);
    cmd.env_remove("OPENAI_API_KEY");
    let output = cmd.output().expect("run chat credential-url fixture");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "an unparseable url must fail the turn; stderr:\n{stderr}"
    );
    for (name, stream) in [("stdout", &stdout), ("stderr", &stderr)] {
        assert!(
            !stream.contains("pa55word"),
            "the credential leaked on {name}:\n{stream}"
        );
        assert!(
            !stream.contains("user:pa55word"),
            "the userinfo leaked on {name}:\n{stream}"
        );
    }
    // The diagnostic must still name the failure, with the URL kept legible
    // and only the userinfo removed.
    assert!(
        stderr.contains("bad url http://<redacted>@ho st/v1/chat/completions"),
        "the redacted diagnostic must survive; stderr:\n{stderr}"
    );
}

/// The interactive loop's per-turn error arm renders the raw `anyhow`
/// chain itself, bypassing both top-level renderers, and the loop continues
/// after a failed turn. The same credential-bearing `--url` must therefore stay
/// redacted in the command's default (interactive) mode too, once per turn.
#[test]
fn test_invalid_credential_url_is_redacted_interactively() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(exec_binary())
        .args([
            "chat",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "http://user:pa55word@ho st",
        ])
        .env_remove("OPENAI_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run interactive chat credential-url fixture");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"hello\n")
        .expect("write turn");
    let output = child.wait_with_output().expect("finish chat at EOF");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    for (name, stream) in [("stdout", &stdout), ("stderr", &stderr)] {
        assert!(
            !stream.contains("pa55word"),
            "the credential leaked on {name} in interactive mode:\n{stream}"
        );
        assert!(
            !stream.contains("user:pa55word"),
            "the userinfo leaked on {name} in interactive mode:\n{stream}"
        );
    }
    // The per-turn diagnostic must survive redaction, not be destroyed.
    assert!(
        stderr.contains("bad url http://<redacted>@ho st/v1/chat/completions"),
        "the redacted per-turn diagnostic must survive; stderr:\n{stderr}"
    );
    // The loop keeps going after a failed turn, so a total failure still exits
    // 0 at EOF. That is a separate pre-existing quirk (the scope here is the
    // leak, not the exit code) and is asserted here only so a future change to
    // it is a deliberate one.
    assert_eq!(output.status.code(), Some(0), "{stderr}");
}
