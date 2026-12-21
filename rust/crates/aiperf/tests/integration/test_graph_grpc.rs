// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end graph dispatch over KServe gRPC.

use std::convert::Infallible;
use std::io::Write;
use std::path::Path;
use std::pin::Pin;
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use aiperf_core::grpc_protocols::kserve::model_infer_response::InferOutputTensor;
use aiperf_core::grpc_protocols::kserve::{
    InferTensorContents, ModelInferRequest, ModelInferResponse, ModelStreamInferResponse,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::{Buf, BufMut, Bytes};
use prost::Message;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::{Stream, wrappers::TcpListenerStream};
use tonic::body::Body;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{Body as HttpBody, BoxFuture, Service, StdError};
use tonic::server::{NamedService, ServerStreamingService, UnaryService};
use tonic::{Code, Request, Response, Status};

use crate::common;

const SERVER_REPLY: &str = "captured graph reply";

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

fn capabilities() -> Value {
    serde_json::to_value(
        aiperf::execute_mode::capabilities_catalog().expect("capabilities catalog"),
    )
    .expect("catalog to Value")
}

fn run_child(request: &Value) -> Output {
    let request = common::direct_request(request.clone());
    let mut child = Command::new(binary())
        .arg("--execute-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Frame the request with its terminating newline, then keep stdin open
    // until the child exits: the control reader latches a graceful
    // cancellation on frontend EOF, so dropping the pipe right after the
    // request cancels the run mid-execution.
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(serde_json::to_string(&request).unwrap().as_bytes())
        .unwrap();
    stdin.write_all(b"\n").unwrap();
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    output
}

/// stdout is the duplex event stream: `run_started` first, then the terminal
/// envelope. Select the `run_terminal` line rather than parsing the whole
/// stream as one JSON value.
fn terminal_json_line(output: &Output) -> Value {
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .unwrap_or_else(|| {
            panic!(
                "stdout carries no run_terminal event: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        })
}

fn graph_request(artifact_dir: &Path, url: &str) -> Value {
    json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "graph-grpc-v2",
            "artifact_dir": artifact_dir,
            "random_seed": 7,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "graph-model"}]},
                "endpoint": {
                    "type": "kserve_v2_infer",
                    "urls": [url],
                    "streaming": true,
                    "use_server_token_count": false,
                    "timeout_seconds": 10.0,
                    "connection_reuse": "pooled",
                    "http2": false,
                    "wait_for_model_timeout": 0.0
                },
                "datasets": [{"options": {},
                    "type": "file",
                    "format": "dag_jsonl",
                    "sampling": "sequential",
                    "records": [
                        {
                            "session_id": "root",
                            "turns": [{
                                "messages": [{"role": "user", "content": "root prompt"}],
                                "max_tokens": 4,
                                "forks": ["child_a", "child_b"]
                            }]
                        },
                        {
                            "session_id": "child_a",
                            "turns": [{
                                "messages": [{"role": "user", "content": "child a prompt"}],
                                "max_tokens": 4
                            }]
                        },
                        {
                            "session_id": "child_b",
                            "turns": [{
                                "messages": [{"role": "user", "content": "child b prompt"}],
                                "max_tokens": 4
                            }]
                        }
                    ]
                }],
                "tokenizer": {
                    "name": "cl100k_base",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "phases": [{
                    "type": "concurrency",
                    "name": "profiling",
                    "exclude_from_results": false,
                    "sessions": 1,
                    "concurrency": 1
                }],
                "transport": {"type": "grpc"},
                "artifacts": {"trace":false,"inputs_path":"inputs.json",
                    "records_path":"profile_export.jsonl",
                    "raw_path":"profile_export_raw.jsonl"},
                "runtime": {"workers": 1}
            }
        }
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct RawCodec;

#[derive(Clone, Copy, Debug, Default)]
struct RawEncoder;

#[derive(Clone, Copy, Debug, Default)]
struct RawDecoder;

impl Codec for RawCodec {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = RawEncoder;
    type Decoder = RawDecoder;

    fn encoder(&mut self) -> Self::Encoder {
        RawEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        RawDecoder
    }
}

impl Encoder for RawEncoder {
    type Item = Bytes;
    type Error = Status;

    fn encode(&mut self, item: Bytes, destination: &mut EncodeBuf<'_>) -> Result<(), Status> {
        destination.put(item);
        Ok(())
    }
}

impl Decoder for RawDecoder {
    type Item = Bytes;
    type Error = Status;

    fn decode(&mut self, source: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        let remaining = source.remaining();
        Ok(Some(source.copy_to_bytes(remaining)))
    }
}

#[derive(Clone, Debug)]
struct OipService {
    requests: Arc<Mutex<Vec<ModelInferRequest>>>,
}

impl<B> Service<http::Request<B>> for OipService
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        match request.uri().path() {
            "/inference.GRPCInferenceService/ModelInfer" => {
                let method = ModelInferSvc(self.requests.clone());
                return Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .unary(method, request)
                        .await)
                });
            }
            "/inference.GRPCInferenceService/ModelStreamInfer" => {
                let method = ModelStreamInferSvc(self.requests.clone());
                return Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .server_streaming(method, request)
                        .await)
                });
            }
            _ => {}
        }
        Box::pin(async move {
            let mut response = http::Response::new(Body::default());
            response
                .headers_mut()
                .insert(Status::GRPC_STATUS, (Code::Unimplemented as i32).into());
            response.headers_mut().insert(
                http::header::CONTENT_TYPE,
                tonic::metadata::GRPC_CONTENT_TYPE,
            );
            Ok(response)
        })
    }
}

impl NamedService for OipService {
    const NAME: &'static str = "inference.GRPCInferenceService";
}

struct ModelInferSvc(Arc<Mutex<Vec<ModelInferRequest>>>);

impl UnaryService<Bytes> for ModelInferSvc {
    type Response = Bytes;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let captured = self.0.clone();
        Box::pin(async move {
            let request = ModelInferRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            captured.lock().unwrap().push(request.clone());
            let response = infer_response(SERVER_REPLY, &request);
            Ok(Response::new(Bytes::from(response.encode_to_vec())))
        })
    }
}

struct ModelStreamInferSvc(Arc<Mutex<Vec<ModelInferRequest>>>);

impl ServerStreamingService<Bytes> for ModelStreamInferSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let captured = self.0.clone();
        Box::pin(async move {
            let request = ModelInferRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            captured.lock().unwrap().push(request.clone());
            let messages = [SERVER_REPLY].map(|text| {
                Ok(Bytes::from(
                    ModelStreamInferResponse {
                        error_message: String::new(),
                        infer_response: Some(infer_response(text, &request)),
                    }
                    .encode_to_vec(),
                ))
            });
            Ok(Response::new(
                Box::pin(tokio_stream::iter(messages)) as Self::ResponseStream
            ))
        })
    }
}

fn infer_response(text: &str, request: &ModelInferRequest) -> ModelInferResponse {
    ModelInferResponse {
        model_name: request.model_name.clone(),
        id: request.id.clone(),
        outputs: vec![InferOutputTensor {
            name: "text_output".to_owned(),
            datatype: "BYTES".to_owned(),
            shape: vec![1],
            contents: Some(InferTensorContents {
                bytes_contents: vec![text.as_bytes().to_vec()],
                ..InferTensorContents::default()
            }),
            ..InferOutputTensor::default()
        }],
        ..ModelInferResponse::default()
    }
}

async fn start_server() -> (
    String,
    Arc<Mutex<Vec<ModelInferRequest>>>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(Vec::new()));
    let service = OipService {
        requests: captured.clone(),
    };
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    (format!("grpc://{address}"), captured, shutdown_tx, server)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_dag_dispatches_over_native_grpc() {
    let (url, captured, shutdown, server) = start_server().await;

    let catalog = capabilities();
    assert!(
        catalog["transport"].get("grpc").is_some(),
        "catalog must expose the gRPC transport: {catalog}"
    );
    assert!(
        catalog["endpoint"].get("kserve_v2_infer").is_some(),
        "catalog must expose the KServe v2 endpoint: {catalog}"
    );
    assert!(
        catalog.get("supported_pairs").is_none(),
        "capabilities must not expose supported_pairs: {catalog}"
    );

    let temporary = tempfile::tempdir().unwrap();
    let artifact_dir = temporary.path().join("graph-grpc-run");
    let request = graph_request(&artifact_dir, &url);
    let output = tokio::task::spawn_blocking(move || run_child(&request))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    assert!(
        output.status.success(),
        "terminal={terminal} stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["protocol_version"], 2);
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["transport"], "grpc");
    assert_eq!(terminal["run_metadata"]["workload"], "graph");

    let requests = captured.lock().unwrap().clone();
    assert_eq!(
        requests.len(),
        3,
        "root + two forked children must each produce one gRPC dispatch, got {}",
        requests.len()
    );
    assert!(
        requests
            .iter()
            .all(|request| request.model_name == "graph-model"),
        "all graph nodes dispatch the configured model over gRPC"
    );
    assert!(
        requests.iter().all(|request| !request.id.is_empty()),
        "each gRPC dispatch carries a request id"
    );
    assert!(
        requests
            .iter()
            .all(|request| request.inputs[0].name == "text_input"
                && request.inputs[0].datatype == "BYTES"),
        "graph node bodies materialize into the KServe text_input tensor"
    );

    // Wire oracle: the text_input tensor must carry the exact authored
    // typed text — string `content` and `type: "text"` parts in message order,
    // space-joined into one logical prompt per node (the documented graph
    // typed-text bridge).
    let texts: Vec<String> = requests
        .iter()
        .map(|request| {
            let contents = request.inputs[0]
                .contents
                .as_ref()
                .expect("text_input tensor carries contents");
            assert_eq!(
                contents.bytes_contents.len(),
                1,
                "text_input tensor carries exactly one bytes element"
            );
            String::from_utf8(contents.bytes_contents[0].clone())
                .expect("authored typed text is UTF-8")
        })
        .collect();
    assert!(
        texts.iter().all(|text| !text.is_empty()),
        "every graph node tensor carries nonempty authored typed text, got {texts:?}"
    );
    assert!(
        texts.iter().any(|text| text == "root prompt"),
        "the root node has no inherited history, so its tensor is exactly its \
         authored text, got {texts:?}"
    );
    for delta in ["child a prompt", "child b prompt"] {
        let child = texts
            .iter()
            .find(|text| text.ends_with(delta))
            .unwrap_or_else(|| {
                panic!(
                    "a forked child tensor ends with its authored delta {delta:?}, got {texts:?}"
                )
            });
        assert!(
            child.contains("root prompt"),
            "forked child continues the chain: the inherited parent text crosses \
             into the typed tensor ahead of the child's own delta, got {child:?}"
        );
        assert_eq!(
            child,
            &format!("root prompt {SERVER_REPLY} {delta}"),
            "each child carries the parent prompt and exactly one captured reply before its own delta"
        );
    }
    let mut actual = texts.clone();
    actual.sort();
    let mut expected = vec![
        "root prompt".to_owned(),
        format!("root prompt {SERVER_REPLY} child a prompt"),
        format!("root prompt {SERVER_REPLY} child b prompt"),
    ];
    expected.sort();
    assert_eq!(
        actual, expected,
        "the complete prompt multiset has no missing reply, duplicate history or sibling contamination"
    );
    // Changed-reply/no-stale-publication coverage remains at the unit layer;
    // this native fixture proves one captured parent reply on a real fork.

    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(report["run"]["transport"], "grpc");
    assert_eq!(report["run"]["workload"], "graph");
    assert_eq!(report["run"]["mode"], "graph");
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"], 3.0,
        "graph-over-gRPC report must carry one record per dispatched node"
    );

    let _ = shutdown.send(());
    server.await.unwrap();
}

fn assert_vlm_media_wire(request: &ModelInferRequest, images: &[String]) {
    assert_eq!(request.model_name, "graph-model");
    assert!(!request.id.is_empty());
    let text = request
        .inputs
        .iter()
        .find(|input| input.name == "text_input")
        .expect("text tensor");
    assert_eq!(text.datatype, "BYTES");
    assert_eq!(text.shape, [1]);
    assert_eq!(
        text.contents.as_ref().unwrap().bytes_contents,
        [b"current alpha current beta".to_vec()]
    );
    let image = request
        .inputs
        .iter()
        .find(|input| input.name == "image")
        .expect("all current images reach the actual protobuf request");
    assert_eq!(image.datatype, "BYTES");
    assert_eq!(image.shape, [2]);
    assert_eq!(
        image.contents.as_ref().unwrap().bytes_contents,
        images
            .iter()
            .map(|image| image.as_bytes().to_vec())
            .collect::<Vec<_>>()
    );
    let cap = request
        .inputs
        .iter()
        .find(|input| input.name == "max_tokens")
        .expect("generation cap tensor");
    assert_eq!(cap.datatype, "INT32");
    assert_eq!(cap.contents.as_ref().unwrap().int_contents, [4]);
    assert_eq!(request.inputs.len(), 3);
}

fn assert_vlm_record_image_counts(
    artifact_dir: &Path,
    requests: &[ModelInferRequest],
    expected: &[f64],
) {
    let read_rows = |name: &str| -> Vec<Value> {
        std::fs::read_to_string(artifact_dir.join(name))
            .unwrap()
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let records = read_rows("profile_export.jsonl");
    let raw = read_rows("profile_export_raw.jsonl");
    eprintln!(
        "broader-media VLM record witness {}",
        json!({"records":records,"raw":raw})
    );
    assert_eq!(records.len(), requests.len());
    assert_eq!(raw.len(), requests.len());
    assert_eq!(requests.len(), expected.len());
    for (request, count) in requests.iter().zip(expected) {
        let record = records
            .iter()
            .find(|row| row["metadata"]["x_request_id"] == request.id)
            .unwrap();
        let wire = raw
            .iter()
            .find(|row| row["metadata"]["x_request_id"] == request.id)
            .unwrap();
        assert_eq!(wire["status"], 200);
        assert_eq!(
            record["metrics"]["num_images"]["value"].as_f64(),
            Some(*count),
            "same protobuf request, raw record and per-request current image count"
        );
    }
}

fn held_vlm_images() -> Vec<String> {
    // The held 1x1 PNG used by the current-media oracles. A valid ancillary
    // text chunk distinguishes the second reference without acquisition or a codec.
    let png: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, 0x49, 0x48, 0x44, 0x52, 0,
        0, 0, 1, 0, 0, 0, 1, 8, 4, 0, 0, 0, 0xb5, 0x1c, 0x0c, 2, 0, 0, 0, 0x0b, 0x49, 0x44, 0x41,
        0x54, 0x78, 0xda, 0x63, 0x64, 0xf8, 0x0f, 0, 1, 5, 1, 1, 0x27, 0x18, 0xe3, 0x66, 0, 0, 0,
        0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    let chunk = b"tEXtcase\0B";
    let mut crc = u32::MAX;
    for byte in chunk {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(crc & 1));
        }
    }
    let mut second = png[..png.len() - 12].to_vec();
    second.extend_from_slice(&((chunk.len() - 4) as u32).to_be_bytes());
    second.extend_from_slice(chunk);
    second.extend_from_slice(&(!crc).to_be_bytes());
    second.extend_from_slice(&png[png.len() - 12..]);
    let images: Vec<String> = [png, second.as_slice()]
        .into_iter()
        .map(|png| format!("data:image/png;base64,{}", STANDARD.encode(png)))
        .collect();
    assert_ne!(images[0], images[1]);
    images
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broader_current_pngs_reach_kserve_vlm_native_grpc() {
    let images = held_vlm_images();
    let (url, captured, shutdown, server) = start_server().await;
    let temporary = tempfile::tempdir().unwrap();
    let mut control = graph_request(&temporary.path().join("vlm-scheduled-control"), &url);
    control["run"]["cfg"]["endpoint"]["type"] = json!("kserve_v2_vlm");
    control["run"]["cfg"]["endpoint"]["streaming"] = json!(false);
    control["run"]["cfg"]["tokenizer"]["name"] = json!("builtin");
    control["run"]["cfg"]["datasets"] = json!([{
        "type":"file","format":"single_turn","sampling":"sequential","options":{},
        "records":[{"texts":["current alpha","current beta"],"images":images,"output_length":4}]
    }]);
    let control_fixture = control.clone();
    let output = tokio::task::spawn_blocking(move || run_child(&control))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    let requests = captured.lock().unwrap().clone();
    eprintln!(
        "broader-media VLM scheduled witness {}",
        json!({
            "fixture":control_fixture,"terminal":terminal,"exit":output.status.code(),
            "stderr":String::from_utf8_lossy(&output.stderr),
            "requests_protobuf_base64":requests.iter().map(|request| STANDARD.encode(request.encode_to_vec())).collect::<Vec<_>>()
        })
    );
    assert!(
        output.status.success(),
        "same endpoint/held-media control must succeed: {terminal}"
    );
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["workload"], "scheduled");
    assert_eq!(requests.len(), 1);
    assert_vlm_media_wire(&requests[0], &images);
    assert_vlm_record_image_counts(
        &temporary.path().join("vlm-scheduled-control"),
        &requests,
        &[2.0],
    );

    let mut graph = control_fixture;
    let graph_target = temporary.path().join("vlm-current-graph");
    graph["run"]["artifact_dir"] = json!(graph_target);
    graph["run"]["cfg"]["datasets"] = json!([{
        "type":"file","format":"dag_jsonl","sampling":"sequential","options":{},
        "records":[{"session_id":"vlm-current","turns":[{
            "streaming":false,"max_tokens":4,"messages":[{"role":"user","content":[
                {"type":"text","text":"current alpha"},{"type":"text","text":"current beta"},
                {"type":"image_url","image_url":{"url":images[0]}},
                {"type":"image_url","image_url":{"url":images[1]}}
            ]}]
        }]}]
    }]);
    let graph_fixture = graph.clone();
    captured.lock().unwrap().clear();
    let output = tokio::task::spawn_blocking(move || run_child(&graph))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    let requests = captured.lock().unwrap().clone();
    eprintln!(
        "broader-media VLM graph witness {}",
        json!({
            "fixture":graph_fixture,"terminal":terminal,"exit":output.status.code(),
            "stderr":String::from_utf8_lossy(&output.stderr),
            "requests_protobuf_base64":requests.iter().map(|request| STANDARD.encode(request.encode_to_vec())).collect::<Vec<_>>()
        })
    );
    let _ = shutdown.send(());
    server.await.unwrap();
    assert!(
        output.status.success(),
        "graph media must reach the supported local operation: {terminal}"
    );
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["workload"], "graph");
    assert_eq!(requests.len(), 1);
    assert_vlm_media_wire(&requests[0], &images);
    assert_vlm_record_image_counts(&graph_target, &requests, &[2.0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broader_kserve_vlm_history_keeps_logical_text_and_current_image_order() {
    let images = held_vlm_images();
    let (url, captured, shutdown, server) = start_server().await;
    let temporary = tempfile::tempdir().unwrap();
    let mut graph = graph_request(&temporary.path().join("vlm-history"), &url);
    graph["run"]["cfg"]["endpoint"]["type"] = json!("kserve_v2_vlm");
    graph["run"]["cfg"]["endpoint"]["streaming"] = json!(false);
    graph["run"]["cfg"]["tokenizer"]["name"] = json!("builtin");
    graph["run"]["cfg"]["datasets"] = json!([{
        "type":"file","format":"dag_jsonl","sampling":"sequential","options":{},
        "records":[{"session_id":"vlm-history","turns":[
            {"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":[
                {"type":"text","text":"history"}, {"type":"image_url","image_url":{"url":images[0]}}
            ]}]},
            {"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":[
                {"type":"text","text":"current"}, {"type":"image_url","image_url":{"url":images[1]}},
                {"type":"image_url","image_url":{"url":images[0]}}, {"type":"image_url","image_url":{"url":images[1]}}
            ]}]}
        ]}]
    }]);
    let fixture = graph.clone();
    let output = tokio::task::spawn_blocking(move || run_child(&graph))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    let requests = captured.lock().unwrap().clone();
    eprintln!(
        "broader-media VLM history witness {}",
        json!({
            "fixture":fixture,"terminal":terminal,"exit":output.status.code(),
            "stderr":String::from_utf8_lossy(&output.stderr),
            "requests_protobuf_base64":requests.iter().map(|request| STANDARD.encode(request.encode_to_vec())).collect::<Vec<_>>()
        })
    );
    let _ = shutdown.send(());
    server.await.unwrap();
    assert!(output.status.success(), "{terminal}");
    assert_eq!(terminal["success"], true);
    assert_eq!(requests.len(), 2);
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(request.model_name, "graph-model");
        assert!(!request.id.is_empty());
        let text = request
            .inputs
            .iter()
            .find(|input| input.name == "text_input")
            .unwrap();
        let expected_text = if index == 0 {
            "history".to_owned()
        } else {
            format!("history {SERVER_REPLY} current")
        };
        assert_eq!(
            text.contents.as_ref().unwrap().bytes_contents,
            [expected_text.into_bytes()]
        );
        let image = request
            .inputs
            .iter()
            .find(|input| input.name == "image")
            .unwrap();
        let expected_images = if index == 0 {
            vec![&images[0]]
        } else {
            vec![&images[1], &images[0], &images[1]]
        };
        assert_eq!(image.datatype, "BYTES");
        assert_eq!(image.shape, [expected_images.len() as i64]);
        assert_eq!(
            image.contents.as_ref().unwrap().bytes_contents,
            expected_images
                .iter()
                .map(|image| image.as_bytes().to_vec())
                .collect::<Vec<_>>()
        );
    }
    assert_ne!(requests[0].id, requests[1].id);
    assert_vlm_record_image_counts(
        &temporary.path().join("vlm-history"),
        &requests,
        &[1.0, 3.0],
    );
}
