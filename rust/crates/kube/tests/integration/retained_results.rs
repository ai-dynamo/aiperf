// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Epoch-pinned retained result reads against a scripted operator socket.
//!
//! Each test runs in its own child process with the result retry and deadline
//! policy pinned, so an ambient override cannot change the request counts.

use aiperf_kube::client::results_policy::{
    DOWNLOAD_RETRIES_ENV, DOWNLOAD_TIMEOUT_ENV, REQUEST_TIMEOUT_ENV,
};
use aiperf_kube::client::retained_results::{RetainedResultsError, Session};
use std::io::{Read, Write};
use std::time::Duration;

/// Run `test` in a child process with two retries and the default deadlines.
/// Returns true in the parent, which must then return.
fn isolated(test: &str) -> bool {
    aiperf_test_support::isolation::ran_in_child(
        test,
        &[
            (DOWNLOAD_RETRIES_ENV, Some("2")),
            (REQUEST_TIMEOUT_ENV, None),
            (DOWNLOAD_TIMEOUT_ENV, None),
        ],
    )
}

/// Close the connection after reading the request, before any response head.
const CLOSE_BEFORE_HEADERS: &str = "";

struct ServerTask {
    task: std::thread::JoinHandle<Vec<String>>,
    captured: std::sync::mpsc::Receiver<()>,
    expected: usize,
}

impl ServerTask {
    fn join(self) -> std::thread::Result<Vec<String>> {
        // A missing retry must fail the assertion, not block in accept/join.
        assert_eq!(self.captured.try_iter().count(), self.expected);
        self.task.join()
    }
}

fn server(responses: Vec<String>) -> (String, ServerTask) {
    let expected = responses.len();
    let (captured, received) = std::sync::mpsc::channel();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/prefix", listener.local_addr().unwrap());
    let task = std::thread::spawn(move || {
        responses
            .into_iter()
            .map(|response| {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut request = Vec::new();
                loop {
                    let mut byte = [0];
                    stream.read_exact(&mut byte).unwrap();
                    request.push(byte[0]);
                    if request.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
                captured.send(()).unwrap();
                if response.is_empty() {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                } else {
                    stream.write_all(response.as_bytes()).unwrap();
                }
                String::from_utf8(request).unwrap()
            })
            .collect()
    });
    (
        endpoint,
        ServerTask {
            task,
            captured: received,
            expected,
        },
    )
}

fn response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn status(code: u16, reason: &str) -> String {
    format!("HTTP/1.1 {code} {reason}\r\nContent-Length: 6\r\nConnection: close\r\n\r\nsecret")
}

fn listing(ready: bool, epoch: &str) -> String {
    serde_json::json!({"namespace":"bench", "job_id":"child", "epoch":epoch,
        "ready":ready, "additive_field":true,
        "files":[{"name":"summary.json", "size_bytes":3, "compressed":true}]})
    .to_string()
}

fn session(base: &str) -> Session {
    Session::new(base, "bench", "child", "42").unwrap()
}

#[test]
fn pinned_ready_results_survive_absent_pods_and_compressed_size_expansion() {
    if isolated(concat!(
        module_path!(),
        "::pinned_ready_results_survive_absent_pods_and_compressed_size_expansion"
    )) {
        return;
    }
    let (base, task) = server(vec![
        response(&listing(true, "42")),
        response("expanded summary"),
    ]);
    let session = session(&base);
    let files = session.files().unwrap();
    assert_eq!(files[0].name, "summary.json");
    assert_eq!(files[0].identity_size, None);
    assert_eq!(
        session.download("summary.json", 1024).unwrap(),
        b"expanded summary"
    );
    let requests = task.join().unwrap();
    assert!(requests[0].starts_with("GET /prefix/api/v1/results/bench/child/runs/42 "));
    assert!(
        requests[1].starts_with("GET /prefix/api/v1/results/bench/child/runs/42/summary.json ")
    );
    assert!(
        requests
            .iter()
            .all(|request| !request.contains("latest") && !request.contains("pods"))
    );
}

#[test]
fn mismatched_epoch_redirects_and_chunked_overflow_are_refused() {
    if isolated(concat!(
        module_path!(),
        "::mismatched_epoch_redirects_and_chunked_overflow_are_refused"
    )) {
        return;
    }
    for raw in [
        response(&listing(true, "43")),
        "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_owned(),
    ] {
        let (base, task) = server(vec![raw]);
        let error = session(&base).files().unwrap_err();
        assert!(
        matches!(error, RetainedResultsError::Refused(_)),
        "{error}"
    );
        assert_eq!(task.join().unwrap().len(), 1);
    }
    let (base, task) = server(vec!["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\n12345\r\n0\r\n\r\n".to_owned()]);
    let error = session(&base).download("records.jsonl", 4).unwrap_err();
    assert!(
        matches!(error, RetainedResultsError::BodyLimitExceeded),
        "{error}"
    );
    assert!(
        !matches!(error, RetainedResultsError::Unavailable(_)),
        "{error}"
    );
    task.join().unwrap();
}

#[test]
fn transient_get_retries_are_bounded_and_terminal_refusals_stay_redacted() {
    if isolated(concat!(
        module_path!(),
        "::transient_get_retries_are_bounded_and_terminal_refusals_stay_redacted"
    )) {
        return;
    }
    let unavailable = status(503, "Unavailable");
    for (responses, success, expected_status) in [
        (vec![unavailable.clone(), response("recovered")], true, 503),
        (
            vec![unavailable.clone(), unavailable.clone(), unavailable],
            false,
            503,
        ),
        (vec![status(404, "Missing")], false, 404),
    ] {
        let count = responses.len();
        let (base, task) = server(responses);
        let result = session(&base).download("records.jsonl", 1024);
        assert_eq!(result.is_ok(), success);
        if let Err(error) = result {
            let text = format!("{error:#}");
            assert!(!text.contains("secret") && !text.contains("127.0.0.1"));
            assert!(text.contains(&format!("HTTP {expected_status}")), "{text}");
            assert!(
                matches!(error, RetainedResultsError::Unavailable(_)),
                "a missing or exhausted read is unavailable evidence: {text}"
            );
        }
        assert_eq!(task.join().unwrap().len(), count);
    }
}

#[test]
fn a_listing_route_that_is_not_found_is_unavailable_evidence() {
    if isolated(concat!(
        module_path!(),
        "::a_listing_route_that_is_not_found_is_unavailable_evidence"
    )) {
        return;
    }
    let (base, task) = server(vec![status(404, "Missing")]);
    let error = session(&base).files().unwrap_err();
    assert!(
        matches!(error, RetainedResultsError::Unavailable(_)),
        "{error}"
    );
    assert_eq!(task.join().unwrap().len(), 1);
}

#[test]
fn a_connection_closed_before_response_headers_is_retried() {
    if isolated(concat!(
        module_path!(),
        "::a_connection_closed_before_response_headers_is_retried"
    )) {
        return;
    }
    let (base, task) = server(vec![CLOSE_BEFORE_HEADERS.to_owned(), response("complete")]);
    assert_eq!(
        session(&base).download("records.jsonl", 1024).unwrap(),
        b"complete"
    );
    let requests = task.join().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].lines().next(), requests[1].lines().next());
}

#[test]
fn truncated_body_retries_without_reusing_partial_bytes() {
    if isolated(concat!(
        module_path!(),
        "::truncated_body_retries_without_reusing_partial_bytes"
    )) {
        return;
    }
    let short = "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nshort".to_owned();
    let (base, task) = server(vec![short, response("complete")]);
    assert_eq!(
        session(&base).download("records.jsonl", 1024).unwrap(),
        b"complete"
    );
    let requests = task.join().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].lines().next(), requests[1].lines().next());

    let (base, task) = server(vec![response("{invalid-json")]);
    let error = session(&base).files().unwrap_err();
    assert!(error.to_string().contains("decode retained result listing"));
    assert!(matches!(error, RetainedResultsError::Refused(_)), "{error}");
    assert_eq!(
        task.join().unwrap().len(),
        1,
        "a fully transferred invalid payload is not retried"
    );
}

#[test]
fn only_explicit_uncompressed_sizes_can_skip_oversize_downloads() {
    if isolated(concat!(
        module_path!(),
        "::only_explicit_uncompressed_sizes_can_skip_oversize_downloads"
    )) {
        return;
    }
    let body =
        serde_json::json!({"namespace":"bench", "job_id":"child", "epoch":"42", "ready":true,
        "files":[{"name":"plain.jsonl", "size_bytes":100, "compressed":false},
            {"name":"compressed.jsonl", "size_bytes":3, "compressed":true},
            {"name":"unknown.jsonl", "size_bytes":100}]})
        .to_string();
    let (base, task) = server(vec![response(&body)]);
    let files = session(&base).files().unwrap();
    assert_eq!(files[0].identity_size, Some(100));
    assert_eq!(files[1].identity_size, None);
    assert_eq!(files[2].identity_size, None);
    task.join().unwrap();
}

#[test]
fn space_unicode_and_unrelated_safe_names_keep_http_addressing() {
    if isolated(concat!(
        module_path!(),
        "::space_unicode_and_unrelated_safe_names_keep_http_addressing"
    )) {
        return;
    }
    for (filename, encoded) in [
        ("my bench \u{3bb}.json", "my%20bench%20%CE%BB.json"),
        ("summary.json", "summary.json"),
    ] {
        let body = serde_json::json!({"namespace":"bench", "job_id":"child", "epoch":"42",
            "ready":true, "files":[{"name":filename}, {"name":"unrelated note \u{3bb}.txt"}]})
        .to_string();
        let (base, task) = server(vec![response(&body), response("native summary")]);
        let session = session(&base);
        let files = session.files().unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, filename);
        assert_eq!(session.download(filename, 64).unwrap(), b"native summary");
        let requests = task.join().unwrap();
        assert!(
            requests[1].starts_with(&format!(
                "GET /prefix/api/v1/results/bench/child/runs/42/{encoded} "
            )),
            "{}",
            requests[1]
        );
    }
    // Traversal, markers and controls are refused before any request.
    let session = Session::new("http://127.0.0.1:1", "bench", "child", "42").unwrap();
    for name in [
        "../secret",
        ".aiperf_results_ready.json",
        "a/.aiperf_results_processing.json",
        "line\nbreak",
    ] {
        let error = session.download(name, 64).unwrap_err();
        assert!(
            matches!(error, RetainedResultsError::Refused(_)),
            "{name:?}: {error}"
        );
        assert!(
            error
                .to_string()
                .contains("not an addressable relative path"),
            "{error}"
        );
    }
}
