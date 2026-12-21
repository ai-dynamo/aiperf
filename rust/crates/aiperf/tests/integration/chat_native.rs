// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay the pinned-oracle `aiperf chat` golden.
//!
//! `tests/goldens/chat_command_oracle.json` is captured by the oracle's golden
//! generator driving its pure chat-command seams at `62510dc2b`
//! (`_chat_completions_url`/`_build_turn_messages`,
//! `split_delta`/`make_response_data`/`build_record`/`compute_record_metrics`/
//! `format_stats`, and the `_ChatSettings` env parse) with scripted inputs.
//!
//! Two replay sections:
//! - *Production turn path*: each stats case runs the real `run_turn`
//!   against a one-shot scripted SSE server with a scripted clock; the
//!   returned assistant text and the request body the server received are
//!   compared against the golden (the wire request is inspected, not
//!   reconstructed). The oracle's client-side token counts are real o200k
//!   builtin counts; the native builtin is the same encoding, so production
//!   counting is compared through the shared vectors.
//! - *Supplementary helpers*: the same cases run the real `stream_turn`
//!   (production SSE parse, usage capture, chunk timing) and the production
//!   `combine_osl`/`format_stats` on its outputs, comparing the rendered
//!   block and the derived metric map tag-for-tag.
//!
//! Cases whose native outcome deliberately differs carry a `native` block
//! marked `"declared": true` (a declared disposition, never an oracle echo)
//! and are listed in `DIVERGENCES`; each is named in the
//! disposition record.
//! Declared cases compare every non-overridden shared field against the
//! oracle; undeclared cases must match the oracle exactly.

// Each current-thread test owns its runtime; process isolation also scopes env changes.
#![allow(clippy::await_holding_lock)]

use crate::isolation;
use aiperf::chat::integration_support::{
    CHAT_CONNECT_TIMEOUT_ENV, CHAT_READ_TIMEOUT_ENV, StreamedChunksForProbe as ChunkStream,
    build_messages, cache_read_tokens, chat_completions_url, chat_timeout, combine_osl,
    count_generated_side, prompt_tokens, run_turn, split_delta, stream_turn,
    turn_stats_and_assistant_text,
};
use serde_json::{Value, json};
#[path = "../support/chat_env.rs"]
mod chat_env;
use chat_env::{CHAT_ENV_GUARD, ChatEnvRestore};
#[path = "../support/chat_oracle_fixture.rs"]
mod oracle_fixture;
use oracle_fixture::*;

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::io::{Read as _, Write as _};
use std::rc::Rc;

use std::future::Future;

use aiperf_core::clock::Clock;

/// A nonvirtual clock returning scripted timestamps in call order. Its
/// far-future native sleeps retain reactor wake capability without winning
/// against a healthy scripted stream.
struct ScriptedClock {
    values: RefCell<VecDeque<i64>>,
    tail: Cell<i64>,
}

impl ScriptedClock {
    fn new(values: Vec<i64>) -> Rc<Self> {
        let tail = *values.last().unwrap_or(&0);
        Rc::new(Self {
            values: RefCell::new(values.into()),
            tail: Cell::new(tail),
        })
    }
}

impl Clock for ScriptedClock {
    fn now_ns(&self) -> i64 {
        let mut values = self.values.borrow_mut();
        values.pop_front().unwrap_or_else(|| self.tail.get())
    }

    fn sleep(self: Rc<Self>, _duration_ns: i64) -> std::pin::Pin<Box<dyn Future<Output = ()>>> {
        // Wake-capable by construction: a real timer far in the future
        // registers with the runtime (a never-resolving future can park the
        // task with no waker registered — observed as a futex deadlock).
        Box::pin(tokio::time::sleep(std::time::Duration::from_secs(3600)))
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

/// Frames and clock script for one stats case: one SSE data frame per event,
/// then the usage frame and [DONE] at the record end offset.
fn case_frames(case: &Value) -> (Vec<String>, Vec<i64>) {
    let mut frames = Vec::new();
    let mut arrivals = vec![0i64]; // stream_turn's start read
    for event in case["events"].as_array().unwrap() {
        frames.push(format!(
            "data: {}\n\n",
            json!({"choices": [{"delta": &event["delta"]}]})
        ));
        arrivals.push(event["perf_ns"].as_i64().unwrap());
    }
    let end = case["end_offset_ns"].as_i64().unwrap();
    if !case["usage"].is_null() {
        frames.push(format!(
            "data: {}\n\n",
            json!({"choices": [], "usage": &case["usage"]})
        ));
        arrivals.push(end);
    }
    frames.push("data: [DONE]\n\n".to_string());
    arrivals.push(end);
    (frames, arrivals)
}

/// Serve one scripted SSE stream on a one-shot listener; the returned handle
/// yields the captured request body.
fn serve_sse(frames: Vec<String>) -> (String, std::thread::JoinHandle<Vec<u8>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    // Bound the wait: if the client never connects (e.g. an ambient timeout
    // knob failing validation before connect), the case must fail, not hang.
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut stream = loop {
            match listener.accept() {
                Ok(pair) => break pair.0,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "server: client never connected"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(error) => panic!("accept: {error}"),
            }
        };
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .expect("read timeout");
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let head_end = loop {
            let n = stream.read(&mut tmp).expect("read head");
            if n == 0 {
                panic!("client closed before headers");
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
        let content_length: usize = head
            .lines()
            .find_map(|line| {
                line.strip_prefix("content-length:")
                    .or_else(|| line.strip_prefix("Content-Length:"))
                    .map(|value| value.trim().parse().unwrap())
            })
            .unwrap_or(0);
        while buf.len() < head_end + content_length {
            let n = stream.read(&mut tmp).expect("read body");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let request_body = buf[head_end..head_end + content_length].to_vec();
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
            )
            .expect("write head");
        for frame in &frames {
            let chunk = format!("{:x}\r\n{}\r\n", frame.len(), frame);
            stream.write_all(chunk.as_bytes()).expect("write frame");
            stream.flush().expect("flush");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        stream.write_all(b"0\r\n\r\n").expect("write terminator");
        stream.flush().expect("flush");
        request_body
    });
    (format!("http://127.0.0.1:{port}"), handle)
}

#[cfg(unix)]
fn output_probe_command(url: &str) -> std::process::Command {
    let mut command = std::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([
            "chat",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            url,
        ])
        .env_remove(CHAT_CONNECT_TIMEOUT_ENV)
        .env_remove(CHAT_READ_TIMEOUT_ENV)
        .env_remove("OPENAI_API_KEY")
        .stderr(std::process::Stdio::piped());
    command
}

#[cfg(target_os = "linux")]
fn output_probe_frames() -> Vec<String> {
    vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n".into(),
        "data: [DONE]\n\n".into(),
    ]
}

#[cfg(unix)]
fn wait_output_probe(mut child: std::process::Child) -> std::process::Output {
    use wait_timeout::ChildExt;

    if child
        .wait_timeout(std::time::Duration::from_secs(30))
        .unwrap()
        .is_none()
    {
        let _ = child.kill();
        let _ = child.wait();
        panic!("chat output probe exceeded its watchdog");
    }
    child.wait_with_output().expect("chat output probe")
}

#[cfg(unix)]
#[test]
fn a_lost_reader_does_not_end_live_stdin_but_eof_still_exits_quietly() {
    use std::process::Stdio;
    use wait_timeout::ChildExt;

    let mut child = output_probe_command("http://127.0.0.1:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut stdout = std::io::BufReader::new(stdout);
        let mut banner = String::new();
        std::io::BufRead::read_line(&mut stdout, &mut banner).unwrap();
        assert!(banner.contains("Please enter a message"));
        drop(stdout);
        sender.send(()).unwrap();
    });
    if receiver
        .recv_timeout(std::time::Duration::from_secs(30))
        .is_err()
    {
        let _ = child.kill();
        let _ = child.wait();
        panic!("chat did not emit its banner");
    }
    reader.join().unwrap();
    // `wait_timeout` drops `Child::stdin` before it waits
    // (`wait-timeout-0.2.1/src/lib.rs:65-69`), so the writer must be taken out
    // of the child first: otherwise the liveness observation would close the
    // input itself and the REPL could observe EOF and exit normally.
    let mut stdin = child.stdin.take().expect("probe stdin is piped");
    let early = child
        .wait_timeout(std::time::Duration::from_millis(50))
        .unwrap();
    // Liveness alone cannot tell a REPL that keeps serving from one blocked in
    // `read_line` (or one that would exit on BrokenPipe and still exit 0 at EOF).
    // Feed two turns after the reader is gone: each must be accepted and fail
    // against the dead endpoint with its own `request failed:` diagnostic.
    std::io::Write::write_all(&mut stdin, b"first\nsecond\n").unwrap();
    drop(stdin);
    let output = wait_output_probe(child);
    assert!(
        early.is_none(),
        "quiet emission alone must not promise termination"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    assert!(
        !stderr.contains("Broken pipe") && !stderr.contains("panicked"),
        "{stderr}"
    );
    assert_eq!(
        stderr.matches("request failed:").count(),
        2,
        "both turns sent after the reader was lost must be accepted: {stderr}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn quick_turn_stats_classify_real_stdout_failures_and_epipe() {
    use std::process::Stdio;

    for closed in [false, true] {
        let (url, server) = serve_sse(output_probe_frames());
        let stdout = if closed {
            let (read, write) = nix::unistd::pipe().unwrap();
            drop(read);
            Stdio::from(write)
        } else {
            Stdio::from(std::fs::File::create("/dev/full").unwrap())
        };
        let child = output_probe_command(&url)
            .args(["--quick", "hello"])
            .stdin(Stdio::null())
            .stdout(stdout)
            .spawn()
            .unwrap();
        let output = wait_output_probe(child);
        let request = server.join().expect("SSE server");
        assert!(String::from_utf8_lossy(&request).contains("hello"));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(if closed { 0 } else { 1 }),
            "{stderr}"
        );
        assert!(!stderr.contains("panicked"), "{stderr}");
        if closed {
            assert!(!stderr.contains("Broken pipe"), "{stderr}");
        } else {
            assert!(stderr.contains("No space left on device"), "{stderr}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn repl_turn_output_failure_is_not_reported_as_a_request_failure() {
    use std::os::fd::AsRawFd;
    use std::process::Stdio;

    let (url, server) = serve_sse(output_probe_frames());
    let (read, write) = nix::unistd::pipe().unwrap();
    let mut fill = std::fs::File::from(write);
    // SAFETY: this test owns the descriptor before publishing it to the child.
    unsafe {
        let flags = libc::fcntl(fill.as_raw_fd(), libc::F_GETFL);
        assert_ne!(flags, -1);
        assert_ne!(
            libc::fcntl(fill.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK),
            -1
        );
    }
    let mut child = output_probe_command(&url)
        .stdin(Stdio::piped())
        .stdout(Stdio::from(fill.try_clone().unwrap()))
        .spawn()
        .unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut read = std::fs::File::from(read);
        let mut seen = Vec::new();
        while !seen.ends_with(b"> ") {
            let mut byte = [0];
            read.read_exact(&mut byte).expect("banner and first prompt");
            seen.push(byte[0]);
        }
        sender.send(read).unwrap();
    });
    let _read = match receiver.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(read) => read,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("chat did not emit its first prompt: {error}");
        }
    };
    reader.join().unwrap();
    loop {
        match fill.write(&[b'x'; 4096]) {
            Ok(count) => assert!(count > 0),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("fill stdout: {error}"),
        }
    }
    child.stdin.take().unwrap().write_all(b"hello\n").unwrap();
    let output = wait_output_probe(child);
    server.join().expect("SSE server");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(!stderr.contains("request failed:"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

/// Production turn path: real `run_turn` against a one-shot scripted SSE
/// server with a scripted clock; the returned assistant text and the actual
/// wire request body are compared.
#[tokio::test(flavor = "current_thread")]
async fn chat_command_production_turn_path_matches_oracle() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_command_production_turn_path_matches_oracle)
        ),
        &[],
    ) {
        return;
    }
    // Serialize with the env-mutating tests and force valid timeout knobs so
    // production validation can never fail before connecting (which would
    // leave the scripted server waiting; bounded regardless, see serve_sse).
    let _guard = CHAT_ENV_GUARD.lock().unwrap();
    let _knobs = [
        ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
        ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
    ];
    let golden = golden();
    let mut failures: Vec<String> = Vec::new();
    for case in golden["stats_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (frames, arrivals) = case_frames(case);
        let (url, server) = serve_sse(frames);
        let clock: Rc<dyn Clock> = ScriptedClock::new(arrivals);
        assert!(
            !clock.is_virtual(),
            "native replay keeps live transport classification"
        );
        let messages = build_messages(&[], &[], "turn");
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            run_turn(
                &url,
                &[],
                "fixture-model",
                &messages,
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
                &clock,
            ),
        )
        .await
        .map_err(|_| anyhow::anyhow!("run_turn timed out"))
        .and_then(|result| result);
        let request_body = server.join().expect("server");
        let body: Value = serde_json::from_slice(&request_body).expect("request json");
        let expected_body = json!({
            "messages": [{"role": "user", "content": "turn"}],
            "model": "fixture-model",
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if body != expected_body {
            failures.push(format!("{name}: wire body {body} != {expected_body}"));
        }
        let expect = &case["expect"];
        let expected_text = match case.get("native") {
            Some(native) => {
                check_native_block(name, native);
                native["expect"]["assistant_text"]
                    .as_str()
                    .unwrap_or_else(|| expect["assistant_text"].as_str().unwrap())
            }
            None => expect["assistant_text"].as_str().unwrap(),
        };
        match result {
            Ok(text) => {
                if text != expected_text {
                    failures.push(format!(
                        "{name}: run_turn returned {text:?} != expected {expected_text:?}"
                    ));
                }
            }
            Err(error) => failures.push(format!("{name}: run_turn failed: {error}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} production-path mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn chat_command_matches_pinned_oracle_golden() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_command_matches_pinned_oracle_golden)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD.lock().unwrap();
    let _knobs = [
        ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
        ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
    ];
    let golden = golden();

    let mut failures: Vec<String> = Vec::new();
    let mut seen_divergences: Vec<&str> = Vec::new();

    check_pure_cases(&golden, &mut failures, &mut seen_divergences);
    assert_stats_inventory(&golden);
    for case in golden["stats_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (frames, arrivals) = case_frames(case);
        let (url, server) = serve_sse(frames);
        let clock: Rc<dyn Clock> = ScriptedClock::new(arrivals);
        assert!(
            !clock.is_virtual(),
            "native replay keeps live transport classification"
        );
        let messages = build_messages(&[], &[], "turn");
        let body = serde_json::to_vec(&json!({
            "messages": messages,
            "model": "fixture-model",
            "stream": true,
            "stream_options": {"include_usage": true},
        }))
        .unwrap();
        // Bound the whole case INCLUDING the server join: the join is a
        // synchronous park that would otherwise stall the current-thread
        // runtime's timer (the case timeout could never fire behind it).
        let streamed = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            stream_turn(&url, &[], body, &clock),
        )
        .await
        .map_err(|_| anyhow::anyhow!("stream_turn timed out"))
        .and_then(|result| result.map_err(|error| anyhow::anyhow!("{error}")));
        // The server thread is bounded (accept deadline + read timeouts), so
        // the join always returns: the server either captured and replied or
        // panicked on its bounded waits.
        server.join().expect("server join");
        let (chunks, last_usage) = match streamed {
            Ok(pair) => pair,
            Err(error) => {
                failures.push(format!("{name}: stream_turn failed: {error}"));
                continue;
            }
        };
        check_stats_case(
            case,
            observe_chunks(&chunks, last_usage.as_ref()),
            &mut failures,
            &mut seen_divergences,
        );
    }
    finish_assertions(seen_divergences, failures);
}

fn observe_chunks(chunks: &ChunkStream, last_usage: Option<&Value>) -> StatsObservation {
    let first_perf = chunks.first().map(|chunk| chunk.perf_ns);
    let last_perf = chunks.last().map(|chunk| chunk.perf_ns);
    let isl = last_usage.and_then(prompt_tokens);
    let cache_read = last_usage.and_then(cache_read_tokens);
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let output: String = chunks.iter().map(|chunk| chunk.content).collect();
    let reasoning: String = chunks.iter().map(|chunk| chunk.reasoning).collect();
    // The production turn-result computation, shared with `run_turn`.
    let (block, assistant_text) = turn_stats_and_assistant_text(chunks, last_usage, &tokenizer);
    let osl = combine_osl(
        count_generated_side(&tokenizer, &output),
        count_generated_side(&tokenizer, &reasoning),
    )
    .0;
    let actual_metrics = derive_metrics(first_perf, last_perf, osl, isl, cache_read);
    // Production counting must agree with the oracle's real o200k counts.
    let actual_counts = json!({
        "output_tokens": count_generated_side(&tokenizer, &output).flatten(),
        "reasoning_tokens": count_generated_side(&tokenizer, &reasoning).flatten(),
    });
    StatsObservation {
        actual_metrics,
        actual_counts,
        block,
        assistant_text,
        isl,
        cache_read,
    }
}

/// Accept and hold every connection open without speaking HTTP; the
/// client-side deadlines must fire.
async fn hold_silent(listener: tokio::net::TcpListener) {
    loop {
        let Ok((socket, _)) = listener.accept().await else {
            return;
        };
        tokio::spawn(async move {
            let _hold = socket;
            std::future::pending::<()>().await;
        });
    }
}

async fn bind_listener() -> (u16, tokio::net::TcpListener) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test listener");
    let port = listener.local_addr().expect("listener address").port();
    (port, listener)
}

fn real_clock() -> std::rc::Rc<dyn aiperf_core::clock::Clock> {
    aiperf_core::clock::RealClock::new()
}

/// A server that accepts TCP but never answers the TLS
/// handshake trips the connect deadline (the oracle's 10s fail-fast).
/// The stall must sit inside connection establishment: an accepted plain
/// HTTP exchange completes the hyper handshake instantly, so only the
/// TLS leg can hold the connect phase deterministically.
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn chat_connect_deadline_fires_when_the_tls_handshake_stalls() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_connect_deadline_fires_when_the_tls_handshake_stalls)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // The test process does not run main(), so install the crypto
    // provider here the way the binary does at startup (idempotent;
    // an already-installed provider stays).
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let _env = ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "0.2");
    let (port, listener) = bind_listener().await;
    tokio::spawn(hold_silent(listener));
    let clock = real_clock();
    let error = stream_turn(
        &format!("https://127.0.0.1:{port}/v1/chat/completions"),
        &[],
        b"{}".to_vec(),
        &clock,
    )
    .await
    .map(|_| ())
    .expect_err("a silent TLS handshake must trip the connect deadline");
    let message = format!("{error:#}");
    assert!(message.contains("timed out"), "{message}");
    assert!(message.contains(CHAT_CONNECT_TIMEOUT_ENV), "{message}");
}

/// A server that answers the response head then goes silent
/// trips the per-chunk read deadline (the oracle's 300s sock_read).
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn chat_read_deadline_fires_when_the_stream_stalls() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_read_deadline_fires_when_the_stream_stalls)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _env = ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "0.2");
    let (port, listener) = bind_listener().await;
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                let mut buffer = [0u8; 4096];
                let _ = socket.read(&mut buffer).await;
                let _ = socket
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n")
                    .await;
                std::future::pending::<()>().await;
            });
        }
    });
    let clock = real_clock();
    let error = stream_turn(
        &format!("http://127.0.0.1:{port}/v1/chat/completions"),
        &[],
        b"{}".to_vec(),
        &clock,
    )
    .await
    .map(|_| ())
    .expect_err("a stalled stream must trip the read deadline");
    let message = format!("{error:#}");
    assert!(message.contains("timed out"), "{message}");
    assert!(message.contains(CHAT_READ_TIMEOUT_ENV), "{message}");
}

/// A server that never answers the response head trips the
/// read deadline while awaiting it (the oracle's sock_read covers the
/// response wait too).
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn chat_read_deadline_fires_awaiting_the_response_head() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_read_deadline_fires_awaiting_the_response_head)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _env = ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "0.2");
    let (port, listener) = bind_listener().await;
    tokio::spawn(hold_silent(listener));
    let clock = real_clock();
    let error = stream_turn(
        &format!("http://127.0.0.1:{port}/v1/chat/completions"),
        &[],
        b"{}".to_vec(),
        &clock,
    )
    .await
    .map(|_| ())
    .expect_err("a head-less response must trip the read deadline");
    let message = format!("{error:#}");
    assert!(message.contains("timed out"), "{message}");
    assert!(message.contains(CHAT_READ_TIMEOUT_ENV), "{message}");
}

/// Serve one hand-written SSE frame list on a one-shot listener and run the
/// production `stream_turn` against it, returning the captured usage record.
async fn usage_from_frames(frames: Vec<String>) -> Option<Value> {
    let (url, server) = serve_sse(frames);
    let clock = real_clock();
    let streamed = tokio::time::timeout(
        std::time::Duration::from_secs(60),
        stream_turn(
            &url,
            &[],
            serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "turn"}],
                "model": "fixture-model",
                "stream": true,
                "stream_options": {"include_usage": true},
            }))
            .unwrap(),
            &clock,
        ),
    )
    .await
    .map_err(|_| anyhow::anyhow!("stream_turn timed out"))
    .and_then(|result| result);
    server.join().expect("server join");
    streamed.expect("stream_turn").1
}

fn content_frame(text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({"choices": [{"delta": {"content": text}}]})
    )
}

fn usage_frame(prompt: u64, cached: u64) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "choices": [],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": 3,
                "total_tokens": prompt + 3,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        })
    )
}

/// The oracle's `_consume_stream` reads every frame the SSE reader delivers
/// and does not stop at the `[DONE]` sentinel, so a usage chunk emitted after
/// `[DONE]` still supplies ISL and the prompt-cache line. The content latch
/// must not swallow it: dropping it silently removes the `Cache:` line from
/// the turn's stats block.
#[tokio::test(flavor = "current_thread")]
async fn chat_usage_after_done_still_reports_prompt_cache() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_usage_after_done_still_reports_prompt_cache)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let usage = usage_from_frames(vec![
        content_frame("Hello"),
        "data: [DONE]\n\n".to_string(),
        usage_frame(11, 4),
    ])
    .await
    .expect("a post-[DONE] usage frame must be captured");
    assert_eq!(prompt_tokens(&usage), Some(11), "{usage}");
    assert_eq!(cache_read_tokens(&usage), Some(4), "{usage}");
}

/// The oracle latches usage with a truthiness test (`if chunk.get("usage")`),
/// so an empty `{}` never replaces a real usage record. A server that pads
/// chunks with `"usage": {}` must not erase the prompt-cache line.
#[tokio::test(flavor = "current_thread")]
async fn chat_empty_usage_frame_does_not_erase_the_real_one() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_empty_usage_frame_does_not_erase_the_real_one)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let usage = usage_from_frames(vec![
        content_frame("Hello"),
        usage_frame(11, 4),
        format!("data: {}\n\n", json!({"choices": [], "usage": {}})),
        "data: [DONE]\n\n".to_string(),
    ])
    .await
    .expect("the real usage frame must survive a later empty one");
    assert_eq!(prompt_tokens(&usage), Some(11), "{usage}");
    assert_eq!(cache_read_tokens(&usage), Some(4), "{usage}");
}
