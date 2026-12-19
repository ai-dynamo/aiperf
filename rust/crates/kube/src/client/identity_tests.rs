// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic API interleavings for incarnation and snapshot writes.

use super::*;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

type Requests = Arc<Mutex<Vec<(String, Value)>>>;

struct ScriptedApi {
    api: Api<DynamicObject>,
    requests: Requests,
    address: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl ScriptedApi {
    fn new(responses: Vec<(u16, Value)>) -> Self {
        let mut responses: VecDeque<_> = responses.into();
        Self::serving(move |_, _| responses.pop_front().unwrap_or((500, json_status(500))))
    }

    fn serving(mut respond: impl FnMut(&str, &Value) -> (u16, Value) + Send + 'static) -> Self {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let requests: Requests = Arc::default();
        let captured = Arc::clone(&requests);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let worker = std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                if stopped.load(Ordering::SeqCst) {
                    break;
                }
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                    .unwrap();
                let mut bytes = Vec::new();
                let mut chunk = [0; 4096];
                let end = loop {
                    let count = stream.read(&mut chunk).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&chunk[..count]);
                    assert!(bytes.len() <= 16 * 1024, "bounded fixture header");
                    if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&bytes[..end]).into_owned();
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                assert!(length <= 64 * 1024, "bounded fixture body");
                while bytes.len() < end + length {
                    let count = stream.read(&mut chunk).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&chunk[..count]);
                }
                let body = if length == 0 {
                    Value::Null
                } else {
                    serde_json::from_slice(&bytes[end..end + length]).unwrap()
                };
                let request = headers.lines().next().unwrap().to_owned();
                let (code, response) = respond(&request, &body);
                captured.lock().unwrap().push((request, body));
                let body = response;
                let body = body.to_string();
                stream
                    .set_write_timeout(Some(std::time::Duration::from_secs(3)))
                    .unwrap();
                write!(stream, "HTTP/1.1 {code} Response\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let config = kube::Config::new(format!("http://{address}").parse().unwrap());
        let client = kube::Client::try_from(config).unwrap();
        let api = Api::namespaced_with(client, "bench", &resource("AIPerfSweep"));
        Self {
            api,
            requests,
            address,
            stop,
            worker: Some(worker),
        }
    }
}

impl Drop for ScriptedApi {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.address, std::time::Duration::from_secs(3));
        self.worker.take().unwrap().join().unwrap();
    }
}

fn object(uid: &str, version: &str) -> Value {
    serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfSweep",
        "metadata":{"name":"probe", "namespace":"bench", "uid":uid,"resourceVersion":version},
        "status":{"phase":"Running"}})
}

fn json_status(code: u16) -> Value {
    serde_json::json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":code,"reason":"Conflict","message":"scripted conflict"})
}

#[tokio::test]
async fn cancel_rechecks_identity_and_version_after_conflict() {
    let fixture = ScriptedApi::new(vec![
        (409, json_status(409)),
        (200, object("u", "11")),
        (200, object("u", "12")),
    ]);
    let result = cancel_async(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "bench",
        "u",
        serde_json::from_value(object("u", "10")).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(result["metadata"]["resourceVersion"], "12");
    let requests = fixture.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert!(requests[1].0.starts_with("GET "));
    assert_eq!(
        requests[0].1,
        serde_json::json!({"metadata":{"resourceVersion":"10"},"spec":{"cancel":true}})
    );
    assert_eq!(requests[2].1["metadata"]["resourceVersion"], "11");
}

#[tokio::test]
async fn cancel_never_retries_onto_a_replacement_including_terminal() {
    for phase in ["Running", "Completed"] {
        let mut replacement = object("v", "11");
        replacement["status"]["phase"] = phase.into();
        let fixture = ScriptedApi::new(vec![(409, json_status(409)), (200, replacement)]);
        let error = cancel_async(
            &fixture.api,
            "AIPerfSweep",
            "probe",
            "bench",
            "u",
            serde_json::from_value(object("u", "10")).unwrap(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("UID u") && error.to_string().contains("UID v"));
        assert_eq!(fixture.requests.lock().unwrap().len(), 2);
    }
}

#[tokio::test]
async fn cancel_conflicts_exhaust_without_a_sixth_write() {
    let mut responses = Vec::new();
    for version in 10..15 {
        responses.push((409, json_status(409)));
        if version < 14 {
            responses.push((200, object("u", &(version + 1).to_string())));
        }
    }
    let fixture = ScriptedApi::new(responses);
    let error = cancel_async(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "bench",
        "u",
        serde_json::from_value(object("u", "10")).unwrap(),
    )
    .await
    .unwrap_err();
    assert!(error.downcast_ref::<kube::Error>().is_some());
    let requests = fixture.requests.lock().unwrap();
    assert_eq!(requests.len(), 9);
    assert_eq!(
        requests
            .iter()
            .filter(|r| r.0.starts_with("PATCH "))
            .count(),
        5
    );
}

#[tokio::test]
async fn cancellation_missing_identity_or_version_fails_without_write() {
    for field in ["uid", "resourceVersion"] {
        let fixture = ScriptedApi::new(vec![]);
        let mut observation = object("u", "10");
        observation["metadata"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(
            cancel_async(
                &fixture.api,
                "AIPerfSweep",
                "probe",
                "bench",
                "u",
                serde_json::from_value(observation).unwrap()
            )
            .await
            .is_err()
        );
        assert!(fixture.requests.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn status_initial_read_gap_never_blesses_a_stale_computation() {
    let fixture = ScriptedApi::new(vec![(200, object("u", "11"))]);
    let error = replace_status_with_api(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "u",
        "10",
        serde_json::json!({"runs":[]}),
    )
    .await
    .unwrap_err();
    assert!(error.is::<StatusWriteConflict>());
    assert_eq!(fixture.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn status_mid_patch_conflict_is_returned_without_stale_resend() {
    let fixture = ScriptedApi::new(vec![(200, object("u", "10")), (409, json_status(409))]);
    let error = replace_status_with_api(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "u",
        "10",
        serde_json::json!({"runs":[]}),
    )
    .await
    .unwrap_err();
    assert!(
        error
            .context("adaptive persistence")
            .is::<StatusWriteConflict>()
    );
    let requests = fixture.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1].1["metadata"],
        serde_json::json!({"uid":"u","resourceVersion":"10"})
    );
}

#[tokio::test]
async fn status_sequential_writes_advance_only_the_successful_response_cursor() {
    let fixture = ScriptedApi::new(vec![
        (200, object("u", "10")),
        (200, object("u", "11")),
        (200, object("u", "11")),
        (200, object("u", "12")),
    ]);
    let version = replace_status_with_api(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "u",
        "10",
        serde_json::json!({"adaptivePlanner":{"historyDigest":"h"}}),
    )
    .await
    .unwrap();
    assert_eq!(version, "11");
    let version = replace_status_with_api(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "u",
        &version,
        serde_json::json!({"adaptiveTrials":[{"phase":"PendingSubmit"}]}),
    )
    .await
    .unwrap();
    assert_eq!(version, "12");
    let requests = fixture.requests.lock().unwrap();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[3].1["metadata"]["resourceVersion"], "11");
}

#[tokio::test]
async fn aggregate_json_test_422_revalidates_only_its_tested_identity() {
    for mutation in [
        "version",
        "uid",
        "missing_uid",
        "missing_version",
        "invalid",
        "absent",
    ] {
        let state = Arc::new(Mutex::new(Some(object("u", "10"))));
        let serving = Arc::clone(&state);
        let fixture = ScriptedApi::serving(move |request, body| {
            let mut state = serving.lock().unwrap();
            if request.starts_with("GET ") {
                return state
                    .clone()
                    .map_or((404, json_status(404)), |value| (200, value));
            }
            assert!(request.starts_with("PATCH "));
            match mutation {
                "version" => {
                    let live = state.as_mut().unwrap();
                    live["metadata"]["resourceVersion"] = serde_json::json!("11");
                    live["status"]["runs"] = serde_json::json!([{"childName":"retained","metrics":{"request_throughput":{"avg":30}}}]);
                }
                "uid" => {
                    state.as_mut().unwrap()["metadata"]["uid"] = serde_json::json!("replacement")
                }
                "missing_uid" => {
                    state.as_mut().unwrap()["metadata"]
                        .as_object_mut()
                        .unwrap()
                        .remove("uid");
                }
                "missing_version" => {
                    state.as_mut().unwrap()["metadata"]
                        .as_object_mut()
                        .unwrap()
                        .remove("resourceVersion");
                }
                "absent" => {
                    *state = None;
                    return (404, json_status(404));
                }
                "invalid" => {}
                _ => panic!("unexpected test scenario"),
            }
            // Execute the actual JSON Patch implementation, atomically against
            // a clone, just as a failed apiserver test must leave status intact.
            let mut candidate = state.as_ref().unwrap().clone();
            let patch: json_patch::Patch = serde_json::from_value(body.clone()).unwrap();
            if let Err(error) = json_patch::patch(&mut candidate, &patch) {
                return (
                    422,
                    serde_json::json!({"apiVersion":"v1","kind":"Status","code":422,"reason":"Invalid","message":error.to_string()}),
                );
            }
            assert_eq!(
                mutation, "invalid",
                "a racing identity test must really fail"
            );
            assert_eq!(
                candidate
                    .pointer("/status/runEpoch")
                    .and_then(Value::as_str),
                Some("bad"),
                "the validation-negative request must actually violate the int64 field"
            );
            (
                422,
                serde_json::json!({"apiVersion":"v1","kind":"Status","code":422,"reason":"Invalid","message":"runEpoch must be an integer"}),
            )
        });
        let error = publish_sweep_aggregate_status_with_api(
            &fixture.api,
            "probe",
            "u",
            "10",
            if mutation == "invalid" {
                serde_json::json!({"phase":"Succeeded","runs":[],"runEpoch":"bad"})
            } else {
                serde_json::json!({"phase":"Succeeded","runs":[]})
            },
        )
        .await
        .unwrap_err();
        assert_eq!(
            error.is::<StatusWriteConflict>(),
            mutation == "version",
            "{mutation}: {error:#}"
        );
        if mutation == "invalid" {
            assert!(
                matches!(error.downcast_ref::<kube::Error>(),Some(kube::Error::Api(status)) if status.code==422)
            );
        }
        let calls = fixture.requests.lock().unwrap();
        assert_eq!(
            calls
                .iter()
                .filter(|call| call.0.starts_with("PATCH "))
                .count(),
            1,
            "never resend rejected status"
        );
        assert_eq!(calls.len(), if mutation == "absent" { 2 } else { 3 });
        if let Some(live) = state.lock().unwrap().as_ref() {
            assert_eq!(
                live["status"]["phase"], "Running",
                "no fabricated terminal outcome"
            );
            if mutation == "version" {
                assert_eq!(
                    live["status"]["runs"][0]["metrics"]["request_throughput"]["avg"],
                    30
                );
            }
        }
    }
}

#[tokio::test]
async fn merge_status_422_is_not_a_json_test_conflict() {
    let fixture = ScriptedApi::new(vec![
        (200, object("u", "10")),
        (
            422,
            serde_json::json!({"apiVersion":"v1","kind":"Status","code":422,"reason":"Invalid","message":"bad status"}),
        ),
    ]);
    let error = replace_status_with_api(
        &fixture.api,
        "AIPerfSweep",
        "probe",
        "u",
        "10",
        serde_json::json!({"runEpoch":"bad"}),
    )
    .await
    .unwrap_err();
    assert!(!error.is::<StatusWriteConflict>());
    assert!(
        matches!(error.downcast_ref::<kube::Error>(),Some(kube::Error::Api(status)) if status.code==422)
    );
    assert_eq!(fixture.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn aggregate_unchanged_snapshot_and_harvest_guard_keep_their_authority() {
    let mut live = object("u", "10");
    live["status"]["resultsAvailable"] = serde_json::json!(true);
    live["status"]["aggregateRef"] = serde_json::json!({"url":"/durable"});
    let fixture = ScriptedApi::new(vec![(200, live)]);
    assert_eq!(
        publish_sweep_aggregate_status_with_api(
            &fixture.api,
            "probe",
            "u",
            "9",
            serde_json::json!({"phase":"Succeeded"})
        )
        .await
        .unwrap(),
        None
    );
    assert_eq!(fixture.requests.lock().unwrap().len(), 1);
}
