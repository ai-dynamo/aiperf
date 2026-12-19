// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared probes for the eval web observation surface from a spawned CLI: the
//! `--web`/`eval view` viewer URL scrape, the loopback read API, and the
//! minimal WebSocket subscription — plus the retained-view evidence
//! correspondence proof (the admission-minted publication bridges to a fresh
//! client at its snapshot boundary and every published reference serves the
//! exact on-disk bytes). Used by the fake-runtime suite journeys
//! (`test_eval_suite_fake/provider_web.rs`) and the Docker-gated captured
//! journeys (`test_eval_run_external_agent.rs`).

use std::fs;
use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

/// The viewer URL logged by `eval run --web` / `eval view`
/// (`eval web viewer: http://127.0.0.1:<port>/eval/<run_id> (...)`) — a
/// console log line, so it carries the console's `HH:MM:SS.mmm LEVEL` prefix
/// and the trailing guidance and `(file:line)` suffix. Scraped from a spawned
/// child's stderr, which stays open until the child exits. The buffered reader
/// is returned so the caller keeps draining the pipe (a chatty child must never
/// block on a full one). Early EOF (the child died before attach) is reported
/// as `None` so the caller can print the child's real output.
pub(crate) fn scrape_viewer_url(
    stderr: std::process::ChildStderr,
    who: &str,
) -> Option<(u16, String, std::io::BufReader<std::process::ChildStderr>)> {
    let mut lines = std::io::BufReader::new(stderr);
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let mut line = String::new();
        let read = std::io::BufRead::read_line(&mut lines, &mut line).expect("read stderr");
        if read == 0 {
            eprintln!("{who}: stderr ended before the viewer URL printed");
            return None;
        }
        if let Some((_, rest)) = line.split_once("eval web viewer: ") {
            // The URL ends at the first whitespace; the guidance follows it.
            let url = rest.split_whitespace().next().expect("the viewer URL");
            let authority = url
                .strip_prefix("http://127.0.0.1:")
                .expect("the viewer URL is loopback");
            let (port, tail) = authority.split_once('/').expect("the URL carries a path");
            let run_id = tail
                .strip_prefix("eval/")
                .expect("the URL names the run page");
            return Some((port.parse().expect("a port"), run_id.to_owned(), lines));
        }
        eprintln!("{who} stderr: {line}");
        assert!(
            Instant::now() < deadline,
            "{who}: the viewer URL never printed (last line: {line:?})"
        );
    }
}

/// Drains the rest of a scraped child's stderr on its own thread.
pub(crate) fn drain_stderr(
    rest: std::io::BufReader<std::process::ChildStderr>,
) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut drained = String::new();
        let mut reader = rest;
        std::io::Read::read_to_string(&mut reader, &mut drained).ok();
        drained
    })
}

/// One loopback GET against the served read API; returns the parsed JSON body.
pub(crate) fn api_get(port: u16, path: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let attempt = (|| {
            let mut stream = TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))?;
            stream.set_read_timeout(Some(Duration::from_secs(10)))?;
            stream.write_all(
                format!(
                    "GET {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
                )
                .as_bytes(),
            )?;
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw)?;
            Ok::<Vec<u8>, std::io::Error>(raw)
        })();
        match attempt {
            Ok(raw) => {
                let text = String::from_utf8_lossy(&raw);
                let Some(head) = text.find("\r\n") else {
                    panic!("a malformed response: {text}");
                };
                assert!(
                    text[..head].contains(" 200 "),
                    "GET {path} failed: {}",
                    &text[..head]
                );
                let body = text
                    .split("\r\n\r\n")
                    .nth(1)
                    .expect("a response body separator");
                return serde_json::from_str(body).expect("the read API serves JSON");
            }
            Err(error) => {
                assert!(
                    Instant::now() < deadline,
                    "GET {path} never succeeded: {error}"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

/// The minimal server→client WebSocket frame read (unmasked, unfragmented as
/// tungstenite sends); pings surface to the caller. Returns (opcode, payload).
fn ws_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut header = [0_u8; 2];
    stream
        .read_exact(&mut header)
        .expect("read the frame header");
    let length = match header[1] & 0x7f {
        126 => {
            let mut wide = [0_u8; 2];
            stream.read_exact(&mut wide).expect("read the length");
            u16::from_be_bytes(wide) as usize
        }
        127 => {
            let mut wide = [0_u8; 8];
            stream.read_exact(&mut wide).expect("read the length");
            u64::from_be_bytes(wide) as usize
        }
        length => length as usize,
    };
    let mut payload = vec![0_u8; length];
    stream.read_exact(&mut payload).expect("read the payload");
    (header[0] & 0x0f, payload)
}

/// Connect the WS subscription and collect event frames until `marker`
/// appears in one (or the deadline passes).
pub(crate) fn ws_collect_until(port: u16, run_id: &str, revision: u64, marker: &str) -> Vec<Value> {
    let mut stream = TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
        .expect("connect to the loopback server");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("set read timeout");
    stream
        .write_all(
            format!(
                "GET /api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision} HTTP/1.1\r\n\
                 host: 127.0.0.1:{port}\r\n\
                 origin: http://127.0.0.1:{port}\r\n\
                 connection: Upgrade\r\n\
                 upgrade: websocket\r\n\
                 sec-websocket-version: 13\r\n\
                 sec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
            )
            .as_bytes(),
        )
        .expect("write the handshake");
    let mut raw = Vec::new();
    let mut byte = [0_u8; 1];
    while !raw.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => raw.push(byte[0]),
            Err(err) => panic!("handshake read failed: {err}"),
        }
    }
    let handshake = String::from_utf8_lossy(&raw).into_owned();
    assert!(
        handshake.contains(" 101"),
        "the WS upgrade succeeds: {handshake}"
    );
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut frames = Vec::new();
    loop {
        let (opcode, payload) = ws_frame(&mut stream);
        if opcode == 0x8 {
            break;
        }
        if opcode == 0x9 {
            // Ping: answer with a masked empty pong.
            let mask = [0x11_u8, 0x22, 0x33, 0x44];
            let mut frame = vec![0x8A, 0x80];
            frame.extend_from_slice(&mask);
            stream.write_all(&frame).expect("answer the ping");
            continue;
        }
        let text = String::from_utf8_lossy(&payload).into_owned();
        let found = text.contains(marker);
        frames.push(serde_json::from_str::<Value>(&text).expect("a JSON frame"));
        if found {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the {marker} frame never arrived: {frames:?}"
        );
    }
    frames
}

/// The retained-view half of a composition journey: `eval view` the completed
/// run, assert the finished presentation, then collect the admission-minted
/// evidence publication through a FRESH client's snapshot boundary and check each published phase-end/agent reference serves the
/// exact on-disk bytes — with publication/presence correspondence checked in
/// both directions (nothing fabricated, nothing withheld).
pub(crate) fn assert_retained_view_serves_minted_evidence(run: &Path, trial_dir: &Path) {
    let mut viewer = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "view"])
    .arg(run)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn aiperf eval view");
    let Some((port, run_id, viewer_stderr)) =
        scrape_viewer_url(viewer.stderr.take().unwrap(), "eval view")
    else {
        let output = viewer.wait_with_output().expect("join the failed viewer");
        panic!(
            "eval view never served: exit={:?}\nstdout={}\nstderr={}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    };
    drop(viewer_stderr);
    let snapshot = api_get(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/snapshot"),
    );
    assert_eq!(snapshot["execution"]["status"], "finished");
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    // The suite route publishes a real report generation, so the retained
    // view's report axis resolves available.
    assert_eq!(snapshot["final_report"]["status"], "available");
    // The retained view claims no live telemetry: settled calls are
    // unavailable (no live producer is attached to a replay).
    assert_eq!(
        snapshot["capabilities"]["settled_model_calls"]["status"],
        "unavailable"
    );
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let frames = ws_collect_until(port, &run_id, revision, "trial_evidence_published");
    let publication = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "trial_evidence_published")
        .expect("the admission-minted phase-end publication bridges to a fresh client");
    assert_eq!(publication["authority"], "validated_artifact");
    let refs = &publication["evidence_refs"];
    for (key, file) in [
        ("external_transcript", "agent/stdout.txt"),
        ("patch", "patch.diff"),
        ("records", "records.jsonl"),
    ] {
        match refs.get(key) {
            Some(reference) => {
                let reference = reference.as_str().expect("a reference string");
                assert!(reference.starts_with("ev1."), "{key}: {reference}");
                let page = api_get(
                    port,
                    &format!("/api/v1/eval-observe/runs/{run_id}/evidence/{reference}"),
                );
                let on_disk = fs::read(trial_dir.join(file)).expect("read the on-disk artifact");
                assert_eq!(
                    page["content"].as_str().expect("paged content"),
                    String::from_utf8_lossy(&on_disk),
                    "{key} serves the attempt's real bytes"
                );
            }
            None => assert!(
                !trial_dir.join(file).exists(),
                "{key}: unpublished but present on disk"
            ),
        }
    }
    viewer.kill().expect("stop the viewer");
    let _ = viewer.wait();
}

/// The live-run half: scrape the attached viewer's URL and read the snapshot
/// while the suite runs (the capability map is fixed at attach, so the first
/// good read carries it). Returns the snapshot and the stderr drain handle.
pub(crate) fn live_snapshot(
    child: &mut std::process::Child,
    who: &str,
) -> (Value, std::thread::JoinHandle<String>) {
    let Some((port, run_id, stderr_rest)) = scrape_viewer_url(child.stderr.take().unwrap(), who)
    else {
        let status = child.wait().expect("join the failed run");
        let mut stdout = String::new();
        if let Some(mut out) = child.stdout.take() {
            std::io::Read::read_to_string(&mut out, &mut stdout).ok();
        }
        panic!(
            "{who} never attached the viewer: exit={status:?}\nstdout={stdout}\n(the scrape printed each stderr line above)"
        );
    };
    let snapshot = api_get(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/snapshot"),
    );
    (snapshot, drain_stderr(stderr_rest))
}
