// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-v2 Riva ASR process coverage over native unary and bidirectional gRPC.

use std::convert::Infallible;
use std::io::Write;
use std::pin::Pin;
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use aiperf_core::grpc_protocols::riva::riva_proto::streaming_recognize_request::StreamingRequest;
use aiperf_core::grpc_protocols::riva::riva_proto::{
    RecognizeRequest, RecognizeResponse, SpeechRecognitionAlternative, SpeechRecognitionResult,
    StreamingRecognitionResult, StreamingRecognizeRequest, StreamingRecognizeResponse,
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
use tonic::server::{NamedService, StreamingService, UnaryService};
use tonic::{Code, Request, Response, Status, Streaming};

use crate::common;

const RIVA_ENDPOINTS: [&str; 9] = [
    "riva_analyze_entities",
    "riva_analyze_intent",
    "riva_asr",
    "riva_natural_query",
    "riva_punctuate_text",
    "riva_text_classify",
    "riva_token_classify",
    "riva_transform_text",
    "riva_tts",
];

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

fn one_json_line(output: &Output) -> Value {
    let lines = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(
        lines.len(),
        1,
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(lines[0]).unwrap()
}

/// Execute stdout is the duplex event stream: `run_started` first, then the
/// terminal envelope. Select the `run_terminal` line rather than parsing the
/// whole stream as one JSON value.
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

fn capabilities() -> Value {
    serde_json::to_value(
        aiperf::execute_mode::capabilities_catalog().expect("capabilities catalog"),
    )
    .expect("catalog to Value")
}

fn benchmark_run(source: Value) -> Value {
    let mut endpoint = source["resources"]["endpoints"]["profiles"][0].clone();
    endpoint.as_object_mut().unwrap().remove("id");
    json!({
        "benchmark_id": source["identity"]["benchmark_id"],
        "artifact_dir": source["artifact_target"],
        "random_seed": source["identity"]["random_seed"],
        "cfg": {
            "models": source["resources"]["models"],
            "endpoint": endpoint,
            "datasets": [source["workload"]["config"]["dataset"]],
            "phases": source["workload"]["config"]["phases"],
            "tokenizer": source["workload"]["config"]["tokenizer"],
            "transport": {"type": source["transport"]["type"]},
            "artifacts": {"trace":false,"inputs_path":"inputs.json",
                "records_path":"profile_export.jsonl",
                "raw_path":"profile_export_raw.jsonl"},
            "runtime": {"workers": source["workload"]["config"]["worker_count"], "workers_min": null, "worker_groups": 1, "ui": "none"}
        }
    })
}

fn run_child(request: &Value) -> Output {
    let flag = match request["operation"].as_str() {
        Some("validate") => "--validate-v2",
        _ => "--execute-v2",
    };
    let mut request = request.clone();
    let run = benchmark_run(request["run"].take());
    request["run"] = run;
    let request = common::direct_request(request);
    let mut child = Command::new(binary())
        .arg(flag)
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

fn operation(operation: &str, target: &std::path::Path, url: &str) -> Value {
    // Valid mono 16-bit PCM WAV containing four silent 16 kHz samples.
    let wav = STANDARD.encode(
        b"RIFF,\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80>\0\0\0}\0\0\x02\0\x10\0data\x08\0\0\0\0\0\0\0\0\0\0\0",
    );
    json!({
        "protocol_version": 2,
        "operation": operation,
        "run": {
            "identity": {"benchmark_id": "native-riva-asr-v2", "random_seed": 11},
            "artifact_target": target,
            "transport": {"type": "grpc", "config": {}},
            "workload": {"type": "scheduled", "config": {
                "worker_count": 1,
                "dataset": {
                    "type": "file",
                    "format": "single_turn",
                    "sampling": "sequential",
                    "options": {},
                    "records": [{"audio": format!("wav,{wav}"), "output_length": 1}]
                },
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
                    "requests": 1,
                    "concurrency": 1
                }]
            }},
            "resources": {
                "models": {
                    "strategy": "round_robin",
                    "items": [{"name": "fixture-riva-asr"}]
                },
                "endpoints": {"profiles": [{
                    "id": "default",
                    "type": "riva_asr",
                    "urls": [url],
                    "streaming": true,
                    "use_server_token_count": false,
                    "timeout_seconds": 10.0,
                    "connection_reuse": "pooled",
                    "headers": {"authorization": "Bearer fixture"},
                    "extra": {
                        "language_code": "en-US",
                        "sample_rate_hertz": 16000,
                        "encoding": "LINEAR_PCM",
                        "chunk_size": 16
                    },
                    "http2": false,
                    "wait_for_model_timeout": 0.0
                }]},
                "metrics": {},
                "artifacts": {},
                "sidecars": {}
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
struct RivaAsrService {
    requests: Arc<Mutex<Vec<Vec<StreamingRecognizeRequest>>>>,
    unary_requests: Arc<Mutex<Vec<RecognizeRequest>>>,
}

impl<B> Service<http::Request<B>> for RivaAsrService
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
            "/nvidia.riva.asr.RivaSpeechRecognition/Recognize" => {
                let method = RecognizeSvc(self.unary_requests.clone());
                Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .unary(method, request)
                        .await)
                })
            }
            "/nvidia.riva.asr.RivaSpeechRecognition/StreamingRecognize" => {
                let method = StreamingRecognizeSvc(self.requests.clone());
                Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .streaming(method, request)
                        .await)
                })
            }
            _ => Box::pin(async move {
                let mut response = http::Response::new(Body::default());
                response
                    .headers_mut()
                    .insert(Status::GRPC_STATUS, (Code::Unimplemented as i32).into());
                response.headers_mut().insert(
                    http::header::CONTENT_TYPE,
                    tonic::metadata::GRPC_CONTENT_TYPE,
                );
                Ok(response)
            }),
        }
    }
}

impl NamedService for RivaAsrService {
    const NAME: &'static str = "nvidia.riva.asr.RivaSpeechRecognition";
}

struct RecognizeSvc(Arc<Mutex<Vec<RecognizeRequest>>>);

impl UnaryService<Bytes> for RecognizeSvc {
    type Response = Bytes;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let captured = self.0.clone();
        Box::pin(async move {
            assert_eq!(
                request
                    .metadata()
                    .get("authorization")
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "Bearer fixture"
            );
            let request = RecognizeRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            captured.lock().unwrap().push(request);
            let response = RecognizeResponse {
                results: vec![SpeechRecognitionResult {
                    alternatives: vec![SpeechRecognitionAlternative {
                        transcript: "native riva transcript".into(),
                        confidence: 1.0,
                    }],
                }],
                id: None,
            };
            Ok(Response::new(Bytes::from(response.encode_to_vec())))
        })
    }
}

struct StreamingRecognizeSvc(Arc<Mutex<Vec<Vec<StreamingRecognizeRequest>>>>);

impl StreamingService<Bytes> for StreamingRecognizeSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<Streaming<Bytes>>) -> Self::Future {
        let captured = self.0.clone();
        Box::pin(async move {
            assert_eq!(
                request
                    .metadata()
                    .get("authorization")
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "Bearer fixture"
            );
            let mut inbound = request.into_inner();
            let mut messages = Vec::new();
            while let Some(message) = inbound.message().await? {
                messages.push(
                    StreamingRecognizeRequest::decode(message)
                        .map_err(|error| Status::invalid_argument(error.to_string()))?,
                );
            }
            captured.lock().unwrap().push(messages);
            let response = StreamingRecognizeResponse {
                results: vec![StreamingRecognitionResult {
                    alternatives: vec![SpeechRecognitionAlternative {
                        transcript: "native riva transcript".to_string(),
                        confidence: 1.0,
                    }],
                    is_final: true,
                    stability: 1.0,
                }],
                id: None,
            };
            Ok(Response::new(Box::pin(tokio_stream::iter([Ok(Bytes::from(
                response.encode_to_vec(),
            ))])) as Self::ResponseStream))
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runner_capabilities_validate_and_execute_native_riva_asr_bidi() {
    let (url, captured, _unary, shutdown, server) = start_server().await;
    let capabilities = capabilities();
    for endpoint in RIVA_ENDPOINTS {
        assert!(
            capabilities["endpoint"].get(endpoint).is_some(),
            "missing {endpoint} from {capabilities}"
        );
    }
    assert!(
        capabilities["transport"].get("grpc").is_some(),
        "{capabilities}"
    );

    let temporary = tempfile::tempdir().unwrap();
    let target = temporary.path().join("riva-run");
    let validation = operation("validate", &target, &url);
    let validation_output = tokio::task::spawn_blocking(move || run_child(&validation))
        .await
        .unwrap();
    let validation_response = one_json_line(&validation_output);
    assert!(
        validation_output.status.success(),
        "validation={validation_response} stderr={}",
        String::from_utf8_lossy(&validation_output.stderr)
    );
    assert_eq!(validation_response["event"], "run_validation");
    assert_eq!(validation_response["success"], true);
    assert!(!target.exists(), "validation created artifacts");

    let execution = operation("execute", &target, &url);
    let output = tokio::task::spawn_blocking(move || run_child(&execution))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    assert!(
        output.status.success(),
        "terminal={terminal} stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["transport"], "grpc");
    assert_eq!(terminal["run_metadata"]["workload"], "scheduled");

    {
        let requests = captured.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].len() > 2, "expected config plus audio chunks");
        let Some(StreamingRequest::StreamingConfig(streaming)) = &requests[0][0].streaming_request
        else {
            panic!("runner did not send Riva ASR config first")
        };
        let config = streaming.config.as_ref().unwrap();
        assert_eq!(config.model, "fixture-riva-asr");
        assert_eq!(config.language_code, "en-US");
        assert_eq!(config.sample_rate_hertz, 16000);
        assert!(streaming.interim_results);
        assert!(requests[0][0].id.is_some());
        let audio = requests[0][1..]
            .iter()
            .flat_map(
                |message| match message.streaming_request.as_ref().unwrap() {
                    StreamingRequest::AudioContent(audio) => audio.as_slice(),
                    StreamingRequest::StreamingConfig(_) => {
                        panic!("duplicate ASR stream config")
                    }
                },
            )
            .copied()
            .collect::<Vec<_>>();
        assert!(
            audio.starts_with(b"RIFF") && audio.get(8..12) == Some(b"WAVE"),
            "inline audio fixture was not a WAV file"
        );
    }

    let report: Value =
        serde_json::from_slice(&std::fs::read(target.join("aiperf-v2.json")).unwrap()).unwrap();
    assert_eq!(report["run"]["transport"], "grpc");
    assert_eq!(
        report["run"]["endpoint_profiles"],
        json!([{"profile_id": "default", "endpoint_id": "riva_asr"}])
    );
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"],
        1.0
    );

    let _ = shutdown.send(());
    server.await.unwrap();
}

fn assert_first_asr_audio_wire(requests: &[Vec<StreamingRecognizeRequest>], expected: &[u8]) {
    assert_eq!(requests.len(), 1, "exactly one real Riva operation");
    let messages = &requests[0];
    let Some(StreamingRequest::StreamingConfig(streaming)) = &messages[0].streaming_request else {
        panic!("ASR config must precede held audio")
    };
    let config = streaming.config.as_ref().unwrap();
    assert_eq!(config.model, "fixture-riva-asr");
    assert_eq!(config.language_code, "en-US");
    assert_eq!(config.sample_rate_hertz, 16_000);
    assert!(messages[0].id.is_some());
    let audio: Vec<u8> = messages[1..]
        .iter()
        .flat_map(
            |message| match message.streaming_request.as_ref().unwrap() {
                StreamingRequest::AudioContent(audio) => audio.iter().copied(),
                StreamingRequest::StreamingConfig(_) => panic!("duplicate ASR config"),
            },
        )
        .collect();
    assert_eq!(
        audio, expected,
        "first current WAV exactly; never concatenate the second clip"
    );
}

fn assert_asr_mode_wire(
    bidi: &[Vec<StreamingRecognizeRequest>],
    unary: &[RecognizeRequest],
    streaming: bool,
    expected: &[u8],
) -> String {
    if streaming {
        assert!(unary.is_empty());
        assert_first_asr_audio_wire(bidi, expected);
        bidi[0][0].id.as_ref().unwrap().value.clone()
    } else {
        assert!(bidi.is_empty());
        assert_eq!(unary.len(), 1);
        let request = &unary[0];
        let config = request.config.as_ref().unwrap();
        assert_eq!(config.model, "fixture-riva-asr");
        assert_eq!(config.language_code, "en-US");
        assert_eq!(config.sample_rate_hertz, 16_000);
        assert!(request.id.is_some());
        assert_eq!(
            request.audio, expected,
            "unary sends exactly the first current whole WAV"
        );
        request.id.as_ref().unwrap().value.clone()
    }
}

fn assert_riva_asr_unobserved_metrics(target: &std::path::Path, request_id: &str) {
    let rows = |name: &str| -> Vec<Value> {
        std::fs::read_to_string(target.join(name))
            .unwrap()
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let records = rows("profile_export.jsonl");
    let raw = rows("profile_export_raw.jsonl");
    assert_eq!(records.len(), 1);
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0]["status"], 200);
    assert!(!request_id.is_empty());
    assert_eq!(raw[0]["metadata"]["x_request_id"], request_id);
    assert_eq!(records[0]["metadata"]["x_request_id"], request_id);
    let metrics = records[0]["metrics"]
        .as_object()
        .expect("actual per-request metric record");
    let report: Value =
        serde_json::from_slice(&std::fs::read(target.join("aiperf-v2.json")).unwrap()).unwrap();
    eprintln!(
        "broader-media Riva raw/metric absence witness {}",
        json!({"raw":raw,"records":records,
        "summary_num_images":report["metrics"]["num_images"],
        "summary_audio_duration":report["metrics"]["audio_duration"],"summary_rtfx":report["metrics"]["rtfx"]})
    );
    // The ASR operation has no image input. Its prepared Some(0) evidence
    // applies to scheduled and graph requests, but zero is not exported as an
    // image observation. Join this absence to the actual unary/bidi RPC ID.
    assert!(
        metrics.get("num_images").is_none_or(Value::is_null),
        "ASR's exact zero image count stays absent, never an observed zero or stale input count"
    );
    assert!(
        report["metrics"]
            .get("num_images")
            .is_none_or(Value::is_null)
    );
    for name in ["audio_duration", "rtfx"] {
        assert!(
            metrics.get(name).is_none_or(Value::is_null),
            "Riva does not opt into {name}"
        );
        assert!(report["metrics"].get(name).is_none_or(Value::is_null));
    }
}

async fn riva_current_audio_baseline(streaming: bool) {
    let (url, captured, unary, shutdown, server) = start_server().await;
    let temporary = tempfile::tempdir().unwrap();
    let mut control = operation(
        "execute",
        &temporary.path().join("riva-media-control"),
        &url,
    );
    control["run"]["resources"]["endpoints"]["profiles"][0]["streaming"] = json!(streaming);
    let dataset = &mut control["run"]["workload"]["config"]["dataset"];
    let encoded = dataset["records"][0]["audio"]
        .as_str()
        .unwrap()
        .split_once(',')
        .unwrap()
        .1
        .to_string();
    let first = STANDARD.decode(&encoded).unwrap();
    let mut second = first.clone();
    second[44] = 0x7f;
    assert_ne!(first, second);
    let second_encoded = STANDARD.encode(second);
    dataset["records"] = json!([{
        "audios":[format!("wav,{encoded}"),format!("wav,{second_encoded}")],"output_length":1
    }]);
    control["run"]["workload"]["config"]["tokenizer"]["name"] = json!("builtin");
    let control_fixture = control.clone();
    let output = tokio::task::spawn_blocking(move || run_child(&control))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    let requests = captured.lock().unwrap().clone();
    eprintln!(
        "broader-media Riva scheduled witness {}",
        json!({
            "fixture":control_fixture,"terminal":terminal,"exit":output.status.code(),
            "stderr":String::from_utf8_lossy(&output.stderr),
            "requests_protobuf_base64":requests.iter().map(|messages| messages.iter().map(|message| STANDARD.encode(message.encode_to_vec())).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "unary_requests_protobuf_base64":unary.lock().unwrap().iter().map(|request| STANDARD.encode(request.encode_to_vec())).collect::<Vec<_>>()
        })
    );
    assert!(
        output.status.success(),
        "same endpoint/held-audio control must succeed: {terminal}"
    );
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["workload"], "scheduled");
    let request_id = assert_asr_mode_wire(&requests, &unary.lock().unwrap(), streaming, &first);
    assert_riva_asr_unobserved_metrics(&temporary.path().join("riva-media-control"), &request_id);

    let mut graph = control_fixture;
    graph["run"]["artifact_target"] = json!(temporary.path().join("riva-current-graph"));
    graph["run"]["workload"]["config"]["dataset"] = json!({
        "type":"file","format":"dag_jsonl","sampling":"sequential","options":{},
        "records":[{"session_id":"riva-current","turns":[{
            "streaming":streaming,"max_tokens":1,"messages":[{"role":"user","content":[
                {"type":"input_audio","input_audio":{"format":"wav","data":encoded}},
                {"type":"input_audio","input_audio":{"format":"wav","data":second_encoded}}
            ]}]
        }]}]
    });
    graph["run"]["workload"]["config"]["phases"] = json!([{
        "type":"concurrency","name":"profiling","exclude_from_results":false,
        "sessions":1,"concurrency":1
    }]);
    let graph_fixture = graph.clone();
    captured.lock().unwrap().clear();
    unary.lock().unwrap().clear();
    let output = tokio::task::spawn_blocking(move || run_child(&graph))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    let requests = captured.lock().unwrap().clone();
    eprintln!(
        "broader-media Riva graph witness {}",
        json!({
            "fixture":graph_fixture,"terminal":terminal,"exit":output.status.code(),
            "stderr":String::from_utf8_lossy(&output.stderr),
            "requests_protobuf_base64":requests.iter().map(|messages| messages.iter().map(|message| STANDARD.encode(message.encode_to_vec())).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "unary_requests_protobuf_base64":unary.lock().unwrap().iter().map(|request| STANDARD.encode(request.encode_to_vec())).collect::<Vec<_>>()
        })
    );
    let _ = shutdown.send(());
    server.await.unwrap();
    assert!(
        output.status.success(),
        "graph audio must reach the supported local operation: {terminal}"
    );
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["workload"], "graph");
    let request_id = assert_asr_mode_wire(&requests, &unary.lock().unwrap(), streaming, &first);
    assert_riva_asr_unobserved_metrics(&temporary.path().join("riva-current-graph"), &request_id);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broader_first_current_wav_reaches_riva_asr_native_grpc() {
    riva_current_audio_baseline(true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broader_first_current_wav_reaches_riva_asr_unary_without_audio_metrics() {
    riva_current_audio_baseline(false).await;
}

async fn start_server() -> (
    String,
    Arc<Mutex<Vec<Vec<StreamingRecognizeRequest>>>>,
    Arc<Mutex<Vec<RecognizeRequest>>>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(Vec::new()));
    let unary = Arc::new(Mutex::new(Vec::new()));
    let service = RivaAsrService {
        requests: captured.clone(),
        unary_requests: unary.clone(),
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
    (
        format!("grpc://{address}"),
        captured,
        unary,
        shutdown_tx,
        server,
    )
}
