// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KServe gRPC wire tests using the provider-owned protobuf DTOs over h2.

use std::net::SocketAddr;

use aiperf_core::grpc_protocols::kserve::model_infer_request::InferInputTensor;
use aiperf_core::grpc_protocols::kserve::{
    InferTensorContents, MODEL_INFER_METHOD, MODEL_READY_METHOD, MODEL_STREAM_INFER_METHOD,
    ModelInferRequest, ModelInferResponse, ModelReadyRequest, ModelReadyResponse,
    ModelStreamInferResponse,
};
use aiperf_mock_server::config::MockServerConfig;
use aiperf_mock_server::grpc::serve_grpc;
use bytes::{Buf, Bytes};
use futures::StreamExt;
use http::uri::PathAndQuery;
use prost::Message;
use tonic::client::Grpc;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::transport::Channel;
use tonic::{Request, Status};

/// Identity codec matching the product client's `RawBytesCodec`: the request is
/// pre-encoded protobuf bytes and the response is raw protobuf bytes.
#[derive(Clone, Copy, Default)]
struct RawBytesCodec;

impl Codec for RawBytesCodec {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = RawEnc;
    type Decoder = RawDec;
    fn encoder(&mut self) -> RawEnc {
        RawEnc
    }
    fn decoder(&mut self) -> RawDec {
        RawDec
    }
}

#[derive(Clone, Copy)]
struct RawEnc;
impl Encoder for RawEnc {
    type Item = Bytes;
    type Error = Status;
    fn encode(&mut self, item: Bytes, dst: &mut EncodeBuf<'_>) -> Result<(), Status> {
        use bytes::BufMut;
        dst.put(item);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct RawDec;
impl Decoder for RawDec {
    type Item = Bytes;
    type Error = Status;
    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        Ok(Some(src.copy_to_bytes(src.remaining())))
    }
}

async fn spawn_grpc() -> SocketAddr {
    // The bound listener is handed to the server rather than released and
    // rebound, so a concurrently starting test cannot take its port.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral");
    let addr = listener.local_addr().expect("local addr");
    let config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        grpc_port: Some(addr.port()),
        ..MockServerConfig::default()
    }
    .apply_flags();
    let state = aiperf_mock_server::app::build_state(config).expect("mock-server state builds");
    tokio::spawn(async move {
        let _ = serve_grpc(listener, state).await;
    });
    addr
}

async fn spawn_grpc_embedding(dim: usize) -> SocketAddr {
    // The bound listener is handed to the server rather than released and
    // rebound, so a concurrently starting test cannot take its port.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral");
    let addr = listener.local_addr().expect("local addr");
    let config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        grpc_port: Some(addr.port()),
        grpc_embedding_dim: Some(dim),
        ..MockServerConfig::default()
    }
    .apply_flags();
    let state = aiperf_mock_server::app::build_state(config).expect("mock-server state builds");
    tokio::spawn(async move {
        let _ = serve_grpc(listener, state).await;
    });
    addr
}

async fn connect(addr: SocketAddr) -> Channel {
    Channel::from_shared(format!("http://{addr}"))
        .expect("valid uri")
        .connect()
        .await
        .expect("connect to mock grpc")
}

fn infer_request(prompt: &str, model_name: &str, request_id: &str) -> Bytes {
    Bytes::from(
        ModelInferRequest {
            model_name: model_name.to_string(),
            model_version: String::new(),
            id: request_id.to_string(),
            parameters: Default::default(),
            inputs: vec![InferInputTensor {
                name: "text_input".to_string(),
                datatype: "BYTES".to_string(),
                shape: vec![1],
                parameters: Default::default(),
                contents: Some(InferTensorContents {
                    bytes_contents: vec![prompt.as_bytes().to_vec()],
                    ..Default::default()
                }),
            }],
            outputs: Vec::new(),
            raw_input_contents: Vec::new(),
        }
        .encode_to_vec(),
    )
}

fn output_text(response: &ModelInferResponse, name: &str) -> String {
    let tensor = response
        .outputs
        .iter()
        .find(|output| output.name == name)
        .expect("text_output tensor");
    String::from_utf8(
        tensor
            .contents
            .as_ref()
            .expect("typed output contents")
            .bytes_contents
            .first()
            .expect("string data")
            .clone(),
    )
    .expect("UTF-8 string data")
}

#[tokio::test]
async fn model_infer_round_trip() {
    let addr = spawn_grpc().await;
    let channel = connect(addr).await;
    let mut grpc = Grpc::new(channel);
    grpc.ready().await.expect("channel ready");

    let body = infer_request("generate a native gRPC reply here", "test-model", "req-42");
    let path = PathAndQuery::from_static(MODEL_INFER_METHOD.path());
    let response = grpc
        .unary(Request::new(body), path, RawBytesCodec)
        .await
        .expect("unary ok");
    let decoded = ModelInferResponse::decode(response.into_inner()).expect("decode response");

    assert_eq!(decoded.id, "req-42");
    assert_eq!(decoded.model_name, "test-model");
    assert!(!output_text(&decoded, "text_output").is_empty());
}

#[tokio::test]
async fn model_stream_infer_round_trip() {
    let addr = spawn_grpc().await;
    let channel = connect(addr).await;
    let mut grpc = Grpc::new(channel);
    grpc.ready().await.expect("channel ready");

    let body = infer_request(
        "stream me one token at a time please",
        "test-model",
        "req-stream",
    );
    let path = PathAndQuery::from_static(MODEL_STREAM_INFER_METHOD.path());
    let response = grpc
        .server_streaming(Request::new(body), path, RawBytesCodec)
        .await
        .expect("streaming ok");
    let mut stream = response.into_inner();

    let mut chunks = 0usize;
    let mut assembled = String::new();
    while let Some(item) = stream.next().await {
        let bytes = item.expect("stream item ok");
        let envelope = ModelStreamInferResponse::decode(bytes).expect("decode chunk");
        assert!(
            envelope.error_message.is_empty(),
            "unexpected in-band error: {}",
            envelope.error_message
        );
        let value = envelope.infer_response.expect("infer_response present");
        assembled.push_str(&output_text(&value, "text_output"));
        chunks += 1;
    }
    assert!(chunks > 0, "expected at least one streamed chunk");
    assert!(!assembled.is_empty());
}

fn output_fp32(response: &ModelInferResponse, name: &str) -> Vec<f32> {
    let tensor = response
        .outputs
        .iter()
        .find(|output| output.name == name)
        .expect("named output tensor");
    assert_eq!(tensor.datatype, "FP32", "embedding output must be FP32");
    tensor
        .contents
        .as_ref()
        .expect("typed output contents")
        .fp32_contents
        .clone()
}

#[tokio::test]
async fn model_infer_embedding_round_trip() {
    const DIM: usize = 768;
    let addr = spawn_grpc_embedding(DIM).await;
    let channel = connect(addr).await;
    let mut grpc = Grpc::new(channel);
    grpc.ready().await.expect("channel ready");

    let body = infer_request("a photo of a cat", "clip-l14", "emb-1");
    let path = PathAndQuery::from_static(MODEL_INFER_METHOD.path());
    let response = grpc
        .unary(Request::new(body.clone()), path.clone(), RawBytesCodec)
        .await
        .expect("unary ok");
    let decoded = ModelInferResponse::decode(response.into_inner()).expect("decode");

    assert_eq!(decoded.id, "emb-1");
    assert_eq!(decoded.model_name, "clip-l14");
    let embedding = output_fp32(&decoded, "text_output");
    assert_eq!(
        embedding.len(),
        DIM,
        "embedding width matches configured dim"
    );
    assert!(
        embedding.iter().all(|v| v.is_finite()),
        "all embedding values finite"
    );

    grpc.ready().await.expect("channel ready again");
    let response2 = grpc
        .unary(Request::new(body), path, RawBytesCodec)
        .await
        .expect("unary ok");
    let decoded2 = ModelInferResponse::decode(response2.into_inner()).expect("decode");
    assert_eq!(
        embedding,
        output_fp32(&decoded2, "text_output"),
        "identical input produces identical embedding"
    );
}

#[tokio::test]
async fn model_ready_round_trip() {
    let addr = spawn_grpc().await;
    let channel = connect(addr).await;
    let mut grpc = Grpc::new(channel);
    grpc.ready().await.expect("channel ready");

    let body = Bytes::from(
        ModelReadyRequest {
            name: "test-model".to_string(),
            version: String::new(),
        }
        .encode_to_vec(),
    );
    let path = PathAndQuery::from_static(MODEL_READY_METHOD.path());
    let response = grpc
        .unary(Request::new(body), path, RawBytesCodec)
        .await
        .expect("unary ok");
    let ready = ModelReadyResponse::decode(response.into_inner()).expect("decode ready");
    assert!(ready.ready);
}
