// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runner-protocol-v2-only KServe endpoint factories.
//!
//! These factories deliberately omit the protocol-v1 [`crate::endpoints::Endpoint`]
//! compatibility hook. They are therefore selectable only through the open
//! endpoint registry and prepared-profile path used by runner protocol v2.

#[cfg(feature = "grpc-kserve")]
use crate::cpython_compat::repr::float_str;
use crate::cpython_compat::repr::value_str;
use crate::model::exchange::headers::HeaderList;
use std::fmt;
use std::sync::Arc;

#[cfg(feature = "grpc-kserve")]
use bytes::Bytes;
#[cfg(feature = "grpc-kserve")]
use prost::Message;
use serde_json::{Map, Number, Value, json};

use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedEndpointBehavior, PreparedReadinessRequest,
    PreparedRequest, ReadinessMethod, ReadinessPolicy, ReadinessSuccess,
};
#[cfg(feature = "grpc-kserve")]
use crate::endpoints::registry::{
    GrpcFrameDecode, GrpcFrameOutcome, GrpcResponseSequence, GrpcSequenceCommit,
    PreparedGrpcOperation, RawCapturePolicy,
};
#[cfg(feature = "grpc-kserve")]
use crate::grpc_protocols::kserve::model_infer_response::InferOutputTensor;
#[cfg(feature = "grpc-kserve")]
use crate::grpc_protocols::kserve::{
    InferTensorContents, MODEL_INFER_METHOD, MODEL_STREAM_INFER_METHOD, ModelInferResponse,
    ModelStreamInferResponse,
};
#[cfg(feature = "grpc-kserve")]
use crate::grpc_protocols::{GrpcApplicationRequest, GrpcResponseFrame, GrpcTransportEnd};

use crate::endpoints::config::{EffectiveEndpointConfig, EndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::bearer_headers;
#[cfg(feature = "grpc-kserve")]
use crate::endpoints::contract::effective_model;
use crate::endpoints::metadata::EndpointType;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ImageDataItem, ImageResponseData,
    ParsedResponse, RequestRecord, ResponseData, ServerResponse, Turn,
};
use crate::endpoints::openai::{
    ChatEndpoint, CompletionsEndpoint, EmbeddingsEndpoint, joined_text, turn_texts,
};

#[cfg(feature = "grpc-kserve")]
use crate::model::exchange::endpoint::Overrides;
use crate::segment_store::body_plan::BodyPlan;
#[cfg(feature = "grpc-kserve")]
use crate::segment_store::body_plan::JsonBodyMaterializer;
#[cfg(feature = "grpc-kserve")]
use crate::segment_store::segment::SegmentStore;

#[cfg(feature = "grpc-kserve")]
mod grpc_codec;

mod chat;
pub use chat::*;
mod completions;
pub use completions::*;
mod embeddings;
pub use embeddings::*;
mod v1_predict;
pub use v1_predict::*;
mod v2_infer;
pub use v2_infer::*;
mod v2_embeddings;
pub use v2_embeddings::*;
mod v2_rankings;
pub use v2_rankings::*;
mod v2_vlm;
pub use v2_vlm::*;
mod v2_images;
pub use v2_images::*;

fn prepare_alias<E>(
    endpoint: E,
    endpoint_type: EndpointType,
    readiness_path: &'static str,
    config: EffectiveEndpointConfig,
) -> EndpointResult<Box<dyn PreparedEndpoint>>
where
    E: PreparedEndpointBehavior + 'static,
{
    let endpoint = Arc::new(endpoint);
    let legacy_config = EndpointConfig::from_raw(endpoint_type, config.to_raw());
    let headers = endpoint.format_headers(&legacy_config)?;
    Ok(Box::new(PreparedAliasEndpoint {
        endpoint,
        config,
        legacy_config,
        headers,
        readiness_path,
    }))
}

#[derive(Debug)]
struct PreparedAliasEndpoint<E> {
    endpoint: Arc<E>,
    config: EffectiveEndpointConfig,
    legacy_config: EndpointConfig,
    headers: HeaderList,
    readiness_path: &'static str,
}

impl<E> PreparedEndpoint for PreparedAliasEndpoint<E>
where
    E: PreparedEndpointBehavior + 'static,
{
    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        self.endpoint
            .format_prepared_payload(request, self.config.as_raw())
    }

    fn prepared_image_count(&self, request: &PreparedRequest<'_>) -> Option<u32> {
        self.endpoint
            .prepared_image_count(request, self.config.as_raw())
    }

    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        self.endpoint.graph_input_consumption()
    }

    fn needs_graph_logical_text(&self) -> bool {
        self.endpoint.needs_graph_logical_text()
    }

    fn output_token_field(&self) -> Option<&'static str> {
        self.endpoint.output_token_field(self.config.as_raw())
    }

    fn default_output_token_limit(&self) -> Option<u32> {
        self.endpoint.default_output_token_limit()
    }

    fn message_program_policy(&self) -> Option<crate::endpoints::registry::MessageProgramPolicy> {
        self.endpoint.message_program_policy()
    }

    fn format_program_envelope(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<BodyPlan>> {
        self.endpoint
            .format_program_envelope(request, self.config.as_raw())
            .map(|envelope| {
                envelope.filter(crate::endpoints::registry::has_message_prompt_reservation)
            })
    }

    fn format_program_wires(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<crate::endpoints::registry::ProgramWires>> {
        self.endpoint
            .format_program_wires(request, self.config.as_raw())
    }

    fn renders_all_turns(&self) -> bool {
        self.endpoint.renders_all_turns()
    }

    fn splices_lowered_wires(&self) -> bool {
        self.endpoint.splices_lowered_wires()
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(readiness_request(
            self.readiness_path.to_string(),
            self.headers.clone(),
        ))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        self.endpoint
            .parse_response_with_config(response, &self.legacy_config)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        self.endpoint.extract_payload_inputs(body)
    }

    fn part_types(&self) -> crate::endpoints::extraction::PartTypes {
        self.endpoint.part_types()
    }

    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        self.endpoint
            .extract_response_data_with_config(record, &self.legacy_config)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        self.endpoint.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        self.endpoint.captures_assistant_turn()
    }
}

trait KServePreparedBehavior: fmt::Debug + Send + Sync {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        None
    }

    fn needs_graph_logical_text(&self) -> bool {
        false
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value>;
    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>>;
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload;
    fn readiness_path(&self, model: &str) -> String;

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_kind(&self) -> Option<KServeGrpcResponseKind> {
        None
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_output_name(&self) -> Option<&str> {
        None
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_extracted(
        &self,
        _inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    ) -> ExtractedPayload {
        ExtractedPayload::default()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg(feature = "grpc-kserve")]
enum KServeGrpcResponseKind {
    Text,
    Embeddings,
    Rankings,
    Images,
}

#[cfg(feature = "grpc-kserve")]
fn kserve_grpc_extracted(
    inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    text_names: &[&str],
    image_name: Option<&str>,
) -> ExtractedPayload {
    let mut extracted = ExtractedPayload {
        owns_image_count: image_name.is_some(),
        ..ExtractedPayload::default()
    };
    for input in inputs {
        let Some(contents) = input.contents.as_ref() else {
            continue;
        };
        if text_names.contains(&input.name.as_str()) {
            extracted.texts.extend(
                contents
                    .bytes_contents
                    .iter()
                    .map(|value| String::from_utf8_lossy(value).into_owned()),
            );
        } else if image_name == Some(input.name.as_str()) {
            extracted.image_count = extracted
                .image_count
                .saturating_add(u32::try_from(contents.bytes_contents.len()).unwrap_or(u32::MAX));
        }
    }
    extracted
}

#[derive(Debug)]
#[cfg(feature = "grpc-kserve")]
pub(crate) struct KServeGrpcResponseSequence {
    behavior: Arc<dyn KServePreparedBehavior>,
    capture_raw: bool,
    streaming: bool,
}

#[cfg(feature = "grpc-kserve")]
impl KServeGrpcResponseSequence {
    fn new(behavior: Arc<dyn KServePreparedBehavior>, capture_raw: bool, streaming: bool) -> Self {
        Self {
            behavior,
            capture_raw,
            streaming,
        }
    }

    fn decode_payload(&mut self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        let response = if self.streaming {
            let envelope =
                ModelStreamInferResponse::decode(payload).map_err(kserve_decode_error)?;
            if !envelope.error_message.is_empty() {
                return Ok(GrpcFrameDecode {
                    projection: None,
                    outcome: GrpcFrameOutcome::InBandError {
                        message: envelope.error_message,
                    },
                });
            }
            envelope.infer_response.unwrap_or_default()
        } else {
            ModelInferResponse::decode(payload).map_err(kserve_decode_error)?
        };
        let decoded = KServeDecodedResponse::try_from(response)?;
        let outcome = decode_kserve_semantics(
            self.behavior.grpc_response_kind().ok_or_else(|| {
                EndpointError::InvalidConfig(
                    "KServe endpoint does not support gRPC response decoding".to_string(),
                )
            })?,
            self.behavior.grpc_output_name(),
            &decoded,
        )?
        .map(|response| GrpcFrameOutcome::Semantic(Box::new(response)))
        .unwrap_or(GrpcFrameOutcome::Control);
        let projection = self
            .capture_raw
            .then(|| capture_kserve_response_projection(&decoded))
            .transpose()?;
        Ok(GrpcFrameDecode {
            projection,
            outcome,
        })
    }
}

#[cfg(feature = "grpc-kserve")]
impl GrpcResponseSequence for KServeGrpcResponseSequence {
    fn decode(&mut self, frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        self.decode_payload(frame.payload())
    }

    fn finish(self: Box<Self>, end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        if (200..300).contains(&end.status.http_status) {
            Ok(GrpcSequenceCommit::default())
        } else {
            Err(EndpointError::InvalidResponse(format!(
                "KServe gRPC sequence ended with HTTP-equivalent status {}",
                end.status.http_status
            )))
        }
    }
}

#[cfg(feature = "grpc-kserve")]
fn kserve_decode_error(error: prost::DecodeError) -> EndpointError {
    EndpointError::InvalidResponse(format!("decode KServe protobuf: {error}"))
}

#[derive(Debug)]
#[cfg(feature = "grpc-kserve")]
struct KServeDecodedResponse {
    model_name: String,
    model_version: String,
    id: String,
    outputs: Vec<KServeDecodedOutput>,
}

#[cfg(feature = "grpc-kserve")]
impl TryFrom<ModelInferResponse> for KServeDecodedResponse {
    type Error = EndpointError;

    fn try_from(response: ModelInferResponse) -> Result<Self, Self::Error> {
        let outputs = response
            .outputs
            .into_iter()
            .enumerate()
            .map(|(index, output)| {
                KServeDecodedOutput::new(output, response.raw_output_contents.get(index))
            })
            .collect::<EndpointResult<Vec<_>>>()?;
        Ok(Self {
            model_name: response.model_name,
            model_version: response.model_version,
            id: response.id,
            outputs,
        })
    }
}

#[derive(Debug)]
#[cfg(feature = "grpc-kserve")]
struct KServeDecodedOutput {
    name: String,
    datatype: String,
    shape: Vec<i64>,
    data: Vec<KServeTensorValue>,
}

#[cfg(feature = "grpc-kserve")]
impl KServeDecodedOutput {
    fn new(output: InferOutputTensor, raw: Option<&Vec<u8>>) -> EndpointResult<Self> {
        let datatype = output.datatype.to_ascii_uppercase();
        let mut data = output
            .contents
            .as_ref()
            .map(|contents| typed_kserve_tensor_data(contents, &datatype))
            .transpose()?
            .unwrap_or_default();
        if data.is_empty()
            && let Some(raw) = raw
        {
            data = raw_kserve_tensor_data(raw, &datatype, &output.shape)?;
        }
        Ok(Self {
            name: output.name,
            datatype: output.datatype,
            shape: output.shape,
            data,
        })
    }
}

#[derive(Clone, Debug)]
#[cfg(feature = "grpc-kserve")]
enum KServeTensorValue {
    Bool(bool),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Text(String),
}

#[cfg(feature = "grpc-kserve")]
impl KServeTensorValue {
    fn numeric(&self) -> Option<f64> {
        match self {
            Self::Signed(value) => Some(*value as f64),
            Self::Unsigned(value) => Some(*value as f64),
            Self::Float(value) => Some(*value),
            Self::Text(value) => value.parse().ok(),
            Self::Bool(_) => None,
        }
    }

    fn python_string(&self) -> String {
        match self {
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Signed(value) => value.to_string(),
            Self::Unsigned(value) => value.to_string(),
            Self::Float(value) => float_str(*value),
            Self::Text(value) => value.clone(),
        }
    }

    fn capture_value(&self) -> EndpointResult<Value> {
        Ok(match self {
            Self::Bool(value) => Value::Bool(*value),
            Self::Signed(value) => Value::Number(Number::from(*value)),
            Self::Unsigned(value) => Value::Number(Number::from(*value)),
            Self::Float(value) => Value::Number(Number::from_f64(*value).ok_or_else(|| {
                EndpointError::InvalidResponse("KServe tensor contains a non-finite float".into())
            })?),
            Self::Text(value) => Value::String(value.clone()),
        })
    }
}

#[cfg(feature = "grpc-kserve")]
fn decode_kserve_semantics(
    kind: KServeGrpcResponseKind,
    output_name: Option<&str>,
    response: &KServeDecodedResponse,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(output) =
        selected_kserve_output(response, output_name).and_then(|index| response.outputs.get(index))
    else {
        return Ok(None);
    };
    match kind {
        KServeGrpcResponseKind::Text => Ok(output
            .data
            .first()
            .map(KServeTensorValue::python_string)
            .map(|text| parsed(0, text_data(&text)))),
        KServeGrpcResponseKind::Embeddings => {
            if output.data.is_empty() {
                return Ok(None);
            }
            let flat = output
                .data
                .iter()
                .map(|value| {
                    value.numeric().ok_or_else(|| {
                        EndpointError::InvalidResponse(format!(
                            "KServe embedding output contains non-numeric value {}",
                            value.python_string()
                        ))
                    })
                })
                .collect::<EndpointResult<Vec<_>>>()?;
            let embeddings: Vec<Vec<f64>> = if output.shape.len() == 2 {
                let n = usize::try_from(output.shape[0]).unwrap_or(0);
                let width = usize::try_from(output.shape[1]).unwrap_or(0);
                (0..n)
                    .map(|index| {
                        flat.get(index.saturating_mul(width)..(index + 1).saturating_mul(width))
                            .unwrap_or_default()
                            .to_vec()
                    })
                    .collect()
            } else {
                vec![flat]
            };
            Ok(Some(parsed(
                0,
                ResponseData::Embeddings {
                    embeddings: embeddings.into_iter().map(Into::into).collect(),
                },
            )))
        }
        KServeGrpcResponseKind::Rankings => {
            let rankings = output
                .data
                .iter()
                .enumerate()
                .filter_map(|(index, value)| {
                    value
                        .numeric()
                        .map(|score| json!({"index": index, "score": score}))
                })
                .collect::<Vec<_>>();
            Ok((!rankings.is_empty()).then(|| parsed(0, ResponseData::Rankings { rankings })))
        }
        KServeGrpcResponseKind::Images => {
            let images = output
                .data
                .iter()
                .map(|value| ImageDataItem {
                    b64_json: Some(value.python_string()),
                    ..ImageDataItem::default()
                })
                .collect::<Vec<_>>();
            Ok((!images.is_empty()).then(|| {
                parsed(
                    0,
                    ResponseData::Images(ImageResponseData {
                        images,
                        ..ImageResponseData::default()
                    }),
                )
            }))
        }
    }
}

#[cfg(feature = "grpc-kserve")]
fn selected_kserve_output(
    response: &KServeDecodedResponse,
    output_name: Option<&str>,
) -> Option<usize> {
    output_name
        .and_then(|name| {
            response
                .outputs
                .iter()
                .position(|output| output.name == name)
        })
        .or_else(|| (!response.outputs.is_empty()).then_some(0))
}

#[cfg(feature = "grpc-kserve")]
fn capture_kserve_response_projection(response: &KServeDecodedResponse) -> EndpointResult<Bytes> {
    let outputs = response
        .outputs
        .iter()
        .map(|output| {
            let mut object = Map::new();
            object.insert("name".to_string(), Value::String(output.name.clone()));
            object.insert(
                "datatype".to_string(),
                Value::String(output.datatype.clone()),
            );
            object.insert(
                "shape".to_string(),
                Value::Array(
                    output
                        .shape
                        .iter()
                        .copied()
                        .map(Number::from)
                        .map(Value::Number)
                        .collect(),
                ),
            );
            object.insert(
                "data".to_string(),
                Value::Array(
                    output
                        .data
                        .iter()
                        .map(KServeTensorValue::capture_value)
                        .collect::<EndpointResult<Vec<_>>>()?,
                ),
            );
            Ok(Value::Object(object))
        })
        .collect::<EndpointResult<Vec<_>>>()?;
    let mut object = Map::new();
    object.insert("outputs".to_string(), Value::Array(outputs));
    if !response.model_name.is_empty() {
        object.insert(
            "model_name".to_string(),
            Value::String(response.model_name.clone()),
        );
    }
    if !response.model_version.is_empty() {
        object.insert(
            "model_version".to_string(),
            Value::String(response.model_version.clone()),
        );
    }
    if !response.id.is_empty() {
        object.insert("id".to_string(), Value::String(response.id.clone()));
    }
    serde_json::to_vec(&Value::Object(object))
        .map(Bytes::from)
        .map_err(EndpointError::from)
}

#[cfg(feature = "grpc-kserve")]
fn typed_kserve_tensor_data(
    contents: &InferTensorContents,
    datatype: &str,
) -> EndpointResult<Vec<KServeTensorValue>> {
    Ok(match datatype {
        "BYTES" => contents
            .bytes_contents
            .iter()
            .map(|value| KServeTensorValue::Text(String::from_utf8_lossy(value).into_owned()))
            .collect(),
        "INT8" | "INT16" | "INT32" => contents
            .int_contents
            .iter()
            .map(|value| KServeTensorValue::Signed(i64::from(*value)))
            .collect(),
        "INT64" => contents
            .int64_contents
            .iter()
            .copied()
            .map(KServeTensorValue::Signed)
            .collect(),
        "UINT8" | "UINT16" | "UINT32" => contents
            .uint_contents
            .iter()
            .map(|value| KServeTensorValue::Unsigned(u64::from(*value)))
            .collect(),
        "UINT64" => contents
            .uint64_contents
            .iter()
            .copied()
            .map(KServeTensorValue::Unsigned)
            .collect(),
        "FP16" | "FP32" => contents
            .fp32_contents
            .iter()
            .map(|value| finite_kserve_float(f64::from(*value)))
            .collect::<EndpointResult<Vec<_>>>()?,
        "FP64" => contents
            .fp64_contents
            .iter()
            .copied()
            .map(finite_kserve_float)
            .collect::<EndpointResult<Vec<_>>>()?,
        "BOOL" => contents
            .bool_contents
            .iter()
            .copied()
            .map(KServeTensorValue::Bool)
            .collect(),
        _ => contents
            .bytes_contents
            .iter()
            .map(|value| KServeTensorValue::Text(String::from_utf8_lossy(value).into_owned()))
            .collect(),
    })
}

#[cfg(feature = "grpc-kserve")]
fn raw_kserve_tensor_data(
    raw: &[u8],
    datatype: &str,
    shape: &[i64],
) -> EndpointResult<Vec<KServeTensorValue>> {
    if datatype == "BYTES" {
        let mut values = Vec::new();
        let mut offset = 0usize;
        while offset < raw.len() {
            let Some(length_bytes) = raw.get(offset..).and_then(<[u8]>::first_chunk::<4>) else {
                break;
            };
            let length = u32::from_le_bytes(*length_bytes) as usize;
            offset += 4;
            let value = &raw[offset..raw.len().min(offset.saturating_add(length))];
            values.push(KServeTensorValue::Text(
                String::from_utf8_lossy(value).into_owned(),
            ));
            offset += length;
        }
        return Ok(values);
    }
    let count = shape
        .iter()
        .try_fold(1i64, |count, dimension| count.checked_mul(*dimension));
    let Some(count) = count.filter(|count| *count > 0) else {
        return Ok(Vec::new());
    };
    let count = usize::try_from(count)
        .map_err(|_| EndpointError::InvalidResponse("KServe tensor shape is too large".into()))?;
    let Some(width) = kserve_datatype_width(datatype) else {
        return Ok(vec![KServeTensorValue::Text(
            String::from_utf8_lossy(raw).into_owned(),
        )]);
    };
    let required = count.checked_mul(width).ok_or_else(|| {
        EndpointError::InvalidResponse("KServe tensor byte length overflows usize".into())
    })?;
    if raw.len() < required {
        return Err(EndpointError::InvalidResponse(format!(
            "raw {datatype} tensor needs {required} bytes for shape {shape:?}, got {}",
            raw.len()
        )));
    }
    (0..count)
        .map(|index| raw_kserve_scalar(&raw[index * width..(index + 1) * width], datatype))
        .collect()
}

#[cfg(feature = "grpc-kserve")]
fn kserve_datatype_width(datatype: &str) -> Option<usize> {
    match datatype {
        "BOOL" | "INT8" | "UINT8" => Some(1),
        "INT16" | "UINT16" | "FP16" => Some(2),
        "INT32" | "UINT32" | "FP32" => Some(4),
        "INT64" | "UINT64" | "FP64" => Some(8),
        _ => None,
    }
}

#[cfg(feature = "grpc-kserve")]
fn raw_kserve_scalar(bytes: &[u8], datatype: &str) -> EndpointResult<KServeTensorValue> {
    Ok(match datatype {
        "BOOL" => KServeTensorValue::Bool(bytes[0] != 0),
        "INT8" => KServeTensorValue::Signed(i64::from(i8::from_le_bytes([bytes[0]]))),
        "UINT8" => KServeTensorValue::Unsigned(u64::from(bytes[0])),
        "INT16" => KServeTensorValue::Signed(i64::from(i16::from_le_bytes(kserve_array(bytes)?))),
        "UINT16" => {
            KServeTensorValue::Unsigned(u64::from(u16::from_le_bytes(kserve_array(bytes)?)))
        }
        "INT32" => KServeTensorValue::Signed(i64::from(i32::from_le_bytes(kserve_array(bytes)?))),
        "UINT32" => {
            KServeTensorValue::Unsigned(u64::from(u32::from_le_bytes(kserve_array(bytes)?)))
        }
        "INT64" => KServeTensorValue::Signed(i64::from_le_bytes(kserve_array(bytes)?)),
        "UINT64" => KServeTensorValue::Unsigned(u64::from_le_bytes(kserve_array(bytes)?)),
        "FP16" => finite_kserve_float(kserve_f16_to_f64(u16::from_le_bytes(kserve_array(bytes)?)))?,
        "FP32" => finite_kserve_float(f64::from(f32::from_le_bytes(kserve_array(bytes)?)))?,
        "FP64" => finite_kserve_float(f64::from_le_bytes(kserve_array(bytes)?))?,
        _ => KServeTensorValue::Text(String::from_utf8_lossy(bytes).into_owned()),
    })
}

#[cfg(feature = "grpc-kserve")]
fn kserve_array<const N: usize>(bytes: &[u8]) -> EndpointResult<[u8; N]> {
    bytes.try_into().map_err(|_| {
        EndpointError::InvalidResponse(format!(
            "expected {N} KServe tensor bytes, got {}",
            bytes.len()
        ))
    })
}

#[cfg(feature = "grpc-kserve")]
fn finite_kserve_float(value: f64) -> EndpointResult<KServeTensorValue> {
    if value.is_finite() {
        Ok(KServeTensorValue::Float(value))
    } else {
        Err(EndpointError::InvalidResponse(
            "KServe tensor contains a non-finite float".into(),
        ))
    }
}

#[cfg(feature = "grpc-kserve")]
fn kserve_f16_to_f64(bits: u16) -> f64 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x03ff);
    let float_bits = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let leading = fraction.leading_zeros() - 22;
            let normalized_fraction = (fraction << (leading + 1)) & 0x03ff;
            let normalized_exponent = 127 - 15 - leading;
            sign | (normalized_exponent << 23) | (normalized_fraction << 13)
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (fraction << 13),
    };
    f64::from(f32::from_bits(float_bits))
}

#[derive(Debug)]
struct PreparedKServeEndpoint {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    behavior: Arc<dyn KServePreparedBehavior>,
}

impl PreparedKServeEndpoint {
    fn new(
        config: EffectiveEndpointConfig,
        behavior: Box<dyn KServePreparedBehavior>,
    ) -> EndpointResult<Self> {
        let headers = bearer_headers(config.as_raw())?;
        Ok(Self {
            config,
            headers,
            behavior: Arc::from(behavior),
        })
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_sequence(
        &self,
        capture_raw: bool,
        streaming: bool,
    ) -> KServeGrpcResponseSequence {
        KServeGrpcResponseSequence::new(self.behavior.clone(), capture_raw, streaming)
    }
}

impl PreparedEndpoint for PreparedKServeEndpoint {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        self.behavior.graph_input_consumption()
    }

    fn needs_graph_logical_text(&self) -> bool {
        self.behavior.needs_graph_logical_text()
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    #[cfg(feature = "grpc-kserve")]
    fn supports_grpc_operation(&self) -> bool {
        // Only the OIP v2 dialects own a byte-native gRPC operation: their
        // behavior declares a gRPC response kind. The V1 `instances`/`predictions`
        // dialect is HTTP/JSON only, so it must not claim gRPC dispatch and is
        // instead refused up front by the transport's static validation.
        self.behavior.grpc_response_kind().is_some()
    }

    #[cfg(feature = "grpc-kserve")]
    fn supports_grpc_streaming(&self, _streaming: bool) -> bool {
        self.behavior.grpc_response_kind().is_some()
    }

    #[cfg(feature = "grpc-kserve")]
    fn prepare_grpc_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
        request_id: uuid::Uuid,
        capture: RawCapturePolicy,
    ) -> EndpointResult<PreparedGrpcOperation> {
        // Fail closed before lowering: a dialect that does not own a byte-native
        // gRPC operation (the HTTP/JSON V1 `instances`/`predictions` dialect) must
        // not lower one. Static validation refuses such a profile up front for
        // every engine; this is the dispatch-time backstop so the failure is a
        // clear config error rather than a late protobuf decode error. The
        // capability has one owner — `supports_grpc_operation` — so ask it rather
        // than re-deriving the dialect predicate here.
        if !self.supports_grpc_operation() {
            return Err(EndpointError::InvalidConfig(
                "the selected endpoint dialect does not own a byte-native gRPC operation"
                    .to_string(),
            ));
        }
        // The fully materialized plan is the dispatch contract. In particular,
        // per-dispatch overrides may replace `inputs`, `parameters`, or
        // `outputs`, so generating protobuf directly from the original turn
        // would send a different operation than the body plan declares.
        let materialized = JsonBodyMaterializer::materialize(body, store, overrides)
            .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        let model_name = request.turns().first().map_or_else(
            || request.primary_model_name(),
            |turn| effective_model(turn.model.as_deref(), request.primary_model_name()),
        );
        let streaming = self.config.streaming();
        let method = if streaming {
            MODEL_STREAM_INFER_METHOD
        } else {
            MODEL_INFER_METHOD
        };
        let protobuf = grpc_codec::lower_model_infer_request(
            &materialized,
            model_name,
            &request_id.to_string(),
        )?;
        let extracted = self
            .behavior
            .grpc_extracted(grpc_codec::lowered_inputs(&protobuf));
        let application_request = GrpcApplicationRequest::new(
            &method,
            [grpc_codec::encode_model_infer_request(&protobuf)],
        )
        .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
        // Raw artifacts are optional canonical JSON projections. The bytes above
        // are required for typed lowering either way; retaining them is not.
        let request_projection = capture.is_enabled().then_some(materialized);
        Ok(PreparedGrpcOperation::new(
            application_request,
            extracted,
            request_projection,
            Box::new(self.grpc_response_sequence(capture.is_enabled(), streaming)),
        )
        .with_produces_tokens(self.descriptor().produces_tokens))
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        // KServe behaviors author a complete JSON object (`v2_payload`/`instances`);
        // wrap it once into a plan here so the internal behavior trait stays
        // Value-shaped for the protobuf-wire codec that also reads these bodies.
        let value = self.behavior.format_payload(request)?;
        let object = value.as_object().ok_or_else(|| {
            EndpointError::InvalidRequest("KServe endpoint body must be a JSON object".into())
        })?;
        Ok(BodyPlan::from_object(object)?)
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(readiness_request(
            self.behavior.readiness_path(model),
            self.headers.clone(),
        ))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        self.behavior.parse_response(response)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        self.behavior.extract_payload_inputs(body)
    }

    fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        Ok(None)
    }

    fn captures_assistant_turn(&self) -> bool {
        false
    }
}

#[derive(Debug)]
struct V1PredictBehavior {
    input_field: String,
    output_field: String,
}

impl V1PredictBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Box<dyn KServePreparedBehavior>> {
        let mut extra = endpoint_extra(config);
        Ok(Box::new(Self {
            input_field: take_selector(&mut extra, "v1_input_field", "text")?,
            output_field: take_selector(&mut extra, "v1_output_field", "output")?,
        }))
    }
}

impl KServePreparedBehavior for V1PredictBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "KServe V1 endpoint requires at least one turn.")?;
        Ok(json!({"instances": [{self.input_field.clone(): joined_text(turn)}]}))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(value) = response.json.as_ref() else {
            return Ok(None);
        };
        let Some(object) = value.as_object() else {
            return auto_detect_response(response.perf_ns, value);
        };
        let Some(predictions) = object.get("predictions").and_then(Value::as_array) else {
            return auto_detect_response(response.perf_ns, value);
        };
        let Some(first) = predictions.first() else {
            return auto_detect_response(response.perf_ns, value);
        };
        let data = if let Some(prediction) = first.as_object() {
            match prediction
                .get(&self.output_field)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                Some(text) => Some(text_data(text)),
                None => auto_detect_object_data(prediction)?,
            }
        } else {
            first
                .as_str()
                .filter(|text| !text.is_empty())
                .map(text_data)
        };
        Ok(data.map(|data| parsed(response.perf_ns, data)))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let texts = body
            .get("instances")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .filter_map(|instance| instance.get(&self.input_field))
            .filter_map(Value::as_str)
            .map(ToString::to_string)
            .collect();
        ExtractedPayload {
            texts,
            ..ExtractedPayload::default()
        }
    }

    fn readiness_path(&self, model: &str) -> String {
        format!("/v1/models/{model}")
    }
}

#[derive(Debug)]
struct V2InferBehavior {
    input_name: String,
    output_name: String,
    parameters: Map<String, Value>,
}

impl V2InferBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Box<dyn KServePreparedBehavior>> {
        let mut extra = endpoint_extra(config);
        let input_name = take_selector(&mut extra, "v2_input_name", "text_input")?;
        let output_name = take_selector(&mut extra, "v2_output_name", "text_output")?;
        Ok(Box::new(Self {
            input_name,
            output_name,
            parameters: extra,
        }))
    }
}

impl KServePreparedBehavior for V2InferBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "KServe V2 endpoint requires at least one turn.")?;
        let mut inputs = vec![bytes_tensor(&self.input_name, vec![joined_text(turn)])];
        if let Some(max_tokens) = turn.max_tokens {
            inputs.push(tensor("max_tokens", "INT32", vec![json!(max_tokens)]));
        }
        Ok(v2_payload(inputs, &self.parameters))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_v2_text_response(response, &self.output_name)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_tensor_texts(body, &[&self.input_name], None)
    }

    fn readiness_path(&self, model: &str) -> String {
        v2_readiness_path(model)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_kind(&self) -> Option<KServeGrpcResponseKind> {
        Some(KServeGrpcResponseKind::Text)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_output_name(&self) -> Option<&str> {
        Some(&self.output_name)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_extracted(
        &self,
        inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    ) -> ExtractedPayload {
        kserve_grpc_extracted(inputs, &[&self.input_name], None)
    }
}

#[derive(Debug)]
struct V2EmbeddingsBehavior {
    input_name: String,
    output_name: String,
    parameters: Map<String, Value>,
}

impl V2EmbeddingsBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Box<dyn KServePreparedBehavior>> {
        let mut extra = endpoint_extra(config);
        let input_name = take_selector(&mut extra, "v2_input_name", "text_input")?;
        let output_name = take_selector(&mut extra, "v2_output_name", "embedding_output")?;
        Ok(Box::new(Self {
            input_name,
            output_name,
            parameters: extra,
        }))
    }
}

impl KServePreparedBehavior for V2EmbeddingsBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = exactly_one_turn(request, "Embeddings endpoint only supports one turn.")?;
        let texts = turn_texts(turn);
        Ok(v2_payload(
            vec![bytes_tensor(&self.input_name, texts)],
            &self.parameters,
        ))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(output) = selected_output(response, &self.output_name) else {
            return Ok(None);
        };
        let Some(data) = output.get("data").and_then(Value::as_array) else {
            return Ok(None);
        };
        if data.is_empty() {
            return Ok(None);
        }
        let flat = data
            .iter()
            .map(|value| {
                value.as_f64().ok_or_else(|| {
                    EndpointError::InvalidResponse(format!(
                        "KServe embedding output contains non-numeric value {value}"
                    ))
                })
            })
            .collect::<EndpointResult<Vec<_>>>()?;
        let embeddings: Vec<Vec<f64>> = match output.get("shape").and_then(Value::as_array) {
            Some(shape) if shape.len() == 2 => {
                let n = shape[0].as_u64().unwrap_or(0) as usize;
                let width = shape[1].as_u64().unwrap_or(0) as usize;
                (0..n)
                    .map(|index| {
                        flat.get(index.saturating_mul(width)..(index + 1).saturating_mul(width))
                            .unwrap_or_default()
                            .to_vec()
                    })
                    .collect()
            }
            _ => vec![flat],
        };
        Ok(Some(parsed(
            response.perf_ns,
            ResponseData::Embeddings {
                embeddings: embeddings.into_iter().map(Into::into).collect(),
            },
        )))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_tensor_texts(body, &[&self.input_name], None)
    }

    fn readiness_path(&self, model: &str) -> String {
        v2_readiness_path(model)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_kind(&self) -> Option<KServeGrpcResponseKind> {
        Some(KServeGrpcResponseKind::Embeddings)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_output_name(&self) -> Option<&str> {
        Some(&self.output_name)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_extracted(
        &self,
        inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    ) -> ExtractedPayload {
        kserve_grpc_extracted(inputs, &[&self.input_name], None)
    }
}

#[derive(Debug)]
struct V2RankingsBehavior {
    query_name: String,
    passages_name: String,
    output_name: String,
    parameters: Map<String, Value>,
}

impl V2RankingsBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Box<dyn KServePreparedBehavior>> {
        let mut extra = endpoint_extra(config);
        let query_name = take_selector(&mut extra, "v2_query_name", "query")?;
        let passages_name = take_selector(&mut extra, "v2_passages_name", "passages")?;
        let output_name = take_selector(&mut extra, "v2_output_name", "scores")?;
        Ok(Box::new(Self {
            query_name,
            passages_name,
            output_name,
            parameters: extra,
        }))
    }
}

impl KServePreparedBehavior for V2RankingsBehavior {
    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = exactly_one_turn(request, "Rankings endpoint only supports one turn.")?;
        let (query, passages) = ranking_inputs(turn)?;
        Ok(v2_payload(
            vec![
                bytes_tensor(&self.query_name, vec![query]),
                bytes_tensor(&self.passages_name, passages),
            ],
            &self.parameters,
        ))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(output) = selected_output(response, &self.output_name) else {
            return Ok(None);
        };
        let Some(data) = output.get("data").and_then(Value::as_array) else {
            return Ok(None);
        };
        let rankings = data
            .iter()
            .enumerate()
            .filter_map(|(index, score)| {
                numeric_value(score).map(|score| json!({"index": index, "score": score}))
            })
            .collect::<Vec<_>>();
        Ok((!rankings.is_empty())
            .then(|| parsed(response.perf_ns, ResponseData::Rankings { rankings })))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_tensor_texts(body, &[&self.query_name, &self.passages_name], None)
    }

    fn readiness_path(&self, model: &str) -> String {
        v2_readiness_path(model)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_kind(&self) -> Option<KServeGrpcResponseKind> {
        Some(KServeGrpcResponseKind::Rankings)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_output_name(&self) -> Option<&str> {
        Some(&self.output_name)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_extracted(
        &self,
        inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    ) -> ExtractedPayload {
        kserve_grpc_extracted(inputs, &[&self.query_name, &self.passages_name], None)
    }
}

#[derive(Debug)]
struct V2VlmBehavior {
    text_name: String,
    image_name: String,
    output_name: String,
    parameters: Map<String, Value>,
}

impl V2VlmBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Box<dyn KServePreparedBehavior>> {
        let mut extra = endpoint_extra(config);
        let text_name = take_selector(&mut extra, "v2_text_name", "text_input")?;
        let image_name = take_selector(&mut extra, "v2_image_name", "image")?;
        let output_name = take_selector(&mut extra, "v2_output_name", "text_output")?;
        Ok(Box::new(Self {
            text_name,
            image_name,
            output_name,
            parameters: extra,
        }))
    }
}

impl KServePreparedBehavior for V2VlmBehavior {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::AllImagesLogicalText)
    }

    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(
            request,
            "KServe V2 VLM endpoint requires at least one turn.",
        )?;
        let mut inputs = vec![bytes_tensor(&self.text_name, vec![joined_text(turn)])];
        let images = turn
            .images
            .iter()
            .flat_map(|image| image.contents.iter())
            .filter(|content| !content.is_empty())
            .cloned()
            .collect::<Vec<_>>();
        if !images.is_empty() {
            inputs.push(bytes_tensor(&self.image_name, images));
        }
        if let Some(max_tokens) = turn.max_tokens {
            inputs.push(tensor("max_tokens", "INT32", vec![json!(max_tokens)]));
        }
        Ok(v2_payload(inputs, &self.parameters))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_v2_text_response(response, &self.output_name)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_tensor_texts(body, &[&self.text_name], Some(&self.image_name))
    }

    fn readiness_path(&self, model: &str) -> String {
        v2_readiness_path(model)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_kind(&self) -> Option<KServeGrpcResponseKind> {
        Some(KServeGrpcResponseKind::Text)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_output_name(&self) -> Option<&str> {
        Some(&self.output_name)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_extracted(
        &self,
        inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    ) -> ExtractedPayload {
        kserve_grpc_extracted(inputs, &[&self.text_name], Some(&self.image_name))
    }
}

#[derive(Debug)]
struct V2ImagesBehavior {
    prompt_name: String,
    output_name: String,
    parameters: Map<String, Value>,
    typed_inputs: Vec<Value>,
}

impl V2ImagesBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Box<dyn KServePreparedBehavior>> {
        let mut extra = endpoint_extra(config);
        let prompt_name = take_selector(&mut extra, "v2_prompt_name", "prompt")?;
        let output_name = take_selector(&mut extra, "v2_output_name", "generated_image")?;
        let mut typed_inputs = Vec::new();
        if let Some(value) = extra.remove("negative_prompt") {
            typed_inputs.push(tensor(
                "negative_prompt",
                "BYTES",
                vec![Value::String(value_str(&value))],
            ));
        }
        if let Some(value) = extra.remove("num_inference_steps") {
            typed_inputs.push(tensor(
                "num_inference_steps",
                "INT32",
                vec![Value::Number(Number::from(value_to_i64(
                    &value,
                    "num_inference_steps",
                )?))],
            ));
        }
        if let Some(value) = extra.remove("guidance_scale") {
            typed_inputs.push(tensor(
                "guidance_scale",
                "FP32",
                vec![number_value(value_to_f64(&value, "guidance_scale")?)?],
            ));
        }
        if let Some(value) = extra.remove("seed") {
            typed_inputs.push(tensor(
                "seed",
                "INT64",
                vec![Value::Number(Number::from(value_to_i64(&value, "seed")?))],
            ));
        }
        Ok(Box::new(Self {
            prompt_name,
            output_name,
            parameters: extra,
            typed_inputs,
        }))
    }
}

impl KServePreparedBehavior for V2ImagesBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(
            request,
            "KServe V2 images endpoint requires at least one turn.",
        )?;
        let mut inputs = vec![bytes_tensor(&self.prompt_name, vec![joined_text(turn)])];
        inputs.extend(self.typed_inputs.iter().cloned());
        Ok(v2_payload(inputs, &self.parameters))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(output) = selected_output(response, &self.output_name) else {
            return Ok(None);
        };
        let Some(data) = output.get("data").and_then(Value::as_array) else {
            return Ok(None);
        };
        let images = data
            .iter()
            .filter(|item| !item.is_null())
            .map(|item| ImageDataItem {
                b64_json: Some(value_str(item)),
                ..ImageDataItem::default()
            })
            .collect::<Vec<_>>();
        Ok((!images.is_empty()).then(|| {
            parsed(
                response.perf_ns,
                ResponseData::Images(ImageResponseData {
                    images,
                    ..ImageResponseData::default()
                }),
            )
        }))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_tensor_texts(body, &[&self.prompt_name], None)
    }

    fn readiness_path(&self, model: &str) -> String {
        v2_readiness_path(model)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_response_kind(&self) -> Option<KServeGrpcResponseKind> {
        Some(KServeGrpcResponseKind::Images)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_output_name(&self) -> Option<&str> {
        Some(&self.output_name)
    }

    #[cfg(feature = "grpc-kserve")]
    fn grpc_extracted(
        &self,
        inputs: &[crate::grpc_protocols::kserve::model_infer_request::InferInputTensor],
    ) -> ExtractedPayload {
        kserve_grpc_extracted(inputs, &[&self.prompt_name], None)
    }
}

fn validate_selector_values(config: &mut RawEndpointConfig) -> EndpointResult<()> {
    let Some(extra) = config.extra.as_ref() else {
        return Ok(());
    };
    for (name, value) in extra {
        if (name.starts_with("v1_") || name.starts_with("v2_")) && !value.is_string() {
            return Err(EndpointError::InvalidConfig(format!(
                "KServe selector {name:?} must be a string"
            )));
        }
    }
    Ok(())
}

fn endpoint_extra(config: &RawEndpointConfig) -> Map<String, Value> {
    config.extra.clone().unwrap_or_default()
}

fn take_selector(
    extra: &mut Map<String, Value>,
    name: &str,
    default: &str,
) -> EndpointResult<String> {
    match extra.remove(name) {
        None => Ok(default.to_string()),
        Some(Value::String(value)) => Ok(value),
        Some(value) => Err(EndpointError::InvalidConfig(format!(
            "KServe selector {name:?} must be a string, got {value}"
        ))),
    }
}

fn readiness_request(path: String, headers: HeaderList) -> ReadinessPolicy {
    ReadinessPolicy::Request(PreparedReadinessRequest {
        method: ReadinessMethod::Get,
        path,
        headers,
        body: None,
        success: ReadinessSuccess::SuccessfulStatus,
    })
}

fn first_turn<'a>(request: &'a PreparedRequest<'_>, message: &str) -> EndpointResult<&'a Turn> {
    request
        .turns()
        .first()
        .ok_or_else(|| EndpointError::InvalidRequest(message.to_string()))
}

fn exactly_one_turn<'a>(
    request: &'a PreparedRequest<'_>,
    message: &str,
) -> EndpointResult<&'a Turn> {
    if request.turns().len() != 1 {
        return Err(EndpointError::InvalidRequest(message.to_string()));
    }
    Ok(&request.turns()[0])
}

fn tensor(name: &str, datatype: &str, data: Vec<Value>) -> Value {
    json!({
        "name": name,
        "shape": [data.len()],
        "datatype": datatype,
        "data": data,
    })
}

fn bytes_tensor(name: &str, data: Vec<String>) -> Value {
    tensor(name, "BYTES", data.into_iter().map(Value::String).collect())
}

fn v2_payload(inputs: Vec<Value>, parameters: &Map<String, Value>) -> Value {
    let mut body = Map::new();
    body.insert("inputs".to_string(), Value::Array(inputs));
    if !parameters.is_empty() {
        body.insert("parameters".to_string(), Value::Object(parameters.clone()));
    }
    Value::Object(body)
}

fn selected_output<'a>(
    response: &'a ServerResponse,
    output_name: &str,
) -> Option<&'a Map<String, Value>> {
    let outputs = response
        .json
        .as_ref()?
        .as_object()?
        .get("outputs")?
        .as_array()?;
    outputs
        .iter()
        .filter_map(Value::as_object)
        .find(|output| output.get("name").and_then(Value::as_str) == Some(output_name))
        .or_else(|| outputs.iter().find_map(Value::as_object))
}

fn parse_v2_text_response(
    response: &ServerResponse,
    output_name: &str,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(outputs) = response
        .json
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|object| object.get("outputs"))
        .and_then(Value::as_array)
    else {
        return Ok(None);
    };
    let extract = |output: &Value| {
        output
            .as_object()
            .and_then(|output| output.get("data"))
            .and_then(Value::as_array)
            .and_then(|data| data.first())
            .filter(|value| !value.is_null())
            .map(value_str)
    };
    let text = outputs
        .iter()
        .find(|output| {
            output
                .as_object()
                .and_then(|output| output.get("name"))
                .and_then(Value::as_str)
                == Some(output_name)
        })
        .and_then(extract)
        .or_else(|| outputs.iter().find_map(extract));
    Ok(text.map(|text| parsed(response.perf_ns, text_data(&text))))
}

fn ranking_inputs(turn: &Turn) -> EndpointResult<(String, Vec<String>)> {
    let mut queries = Vec::new();
    let mut passages = Vec::new();
    for text in &turn.texts {
        match text.name.as_str() {
            "query" | "queries" => queries.extend(text.contents.iter().cloned()),
            "passages" => passages.extend(text.contents.iter().cloned()),
            _ => {}
        }
    }
    let Some(query) = queries.into_iter().next() else {
        return Err(EndpointError::InvalidRequest(
            "Rankings request requires a text with name 'query' or 'queries'. Provide a Text object with name='query' or name='queries' containing the search query."
                .to_string(),
        ));
    };
    Ok((query, passages))
}

fn extract_tensor_texts(
    body: &Value,
    text_names: &[&str],
    image_name: Option<&str>,
) -> ExtractedPayload {
    let mut extracted = ExtractedPayload::default();
    let Some(inputs) = body.get("inputs").and_then(Value::as_array) else {
        return extracted;
    };
    // Knowing the image tensor's name is what makes a zero here exact: the
    // formatter omits the tensor entirely when every image content is empty.
    // Claimed only once the input array is in hand — a body carrying no `inputs`
    // was never walked, so it establishes no count to own.
    extracted.owns_image_count = image_name.is_some();
    for input in inputs.iter().filter_map(Value::as_object) {
        let Some(name) = input.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(data) = input.get("data").and_then(Value::as_array) else {
            continue;
        };
        if text_names.contains(&name) {
            extracted.texts.extend(
                data.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string),
            );
        } else if image_name == Some(name) {
            extracted.image_count = extracted
                .image_count
                .saturating_add(u32::try_from(data.len()).unwrap_or(u32::MAX));
        }
    }
    extracted
}

fn v2_readiness_path(model: &str) -> String {
    format!("/v2/models/{model}/ready")
}

fn parsed(perf_ns: u64, data: ResponseData) -> ParsedResponse {
    ParsedResponse {
        perf_ns,
        data: Some(data),
        usage: None,
        sources: None,
        ..Default::default()
    }
}

fn text_data(text: &str) -> ResponseData {
    ResponseData::Text {
        text: text.to_string(),
    }
}

fn auto_detect_response(perf_ns: u64, value: &Value) -> EndpointResult<Option<ParsedResponse>> {
    Ok(auto_detect_data(value)?.map(|data| parsed(perf_ns, data)))
}

fn auto_detect_data(value: &Value) -> EndpointResult<Option<ResponseData>> {
    let Some(object) = value.as_object() else {
        let Some(values) = value.as_array() else {
            return Ok(None);
        };
        let values = values.as_slice();
        if values.iter().all(Value::is_object) {
            return Ok((!values.is_empty()).then(|| ResponseData::Rankings {
                rankings: values.to_vec(),
            }));
        }
        if let Some(embedding) = numeric_array(value) {
            return Ok(Some(ResponseData::Embeddings {
                embeddings: vec![embedding.into()],
            }));
        }
        if !values.is_empty() && values.iter().all(|item| numeric_array(item).is_some()) {
            return Ok(Some(ResponseData::Embeddings {
                embeddings: values
                    .iter()
                    .filter_map(numeric_array)
                    .map(Into::into)
                    .collect(),
            }));
        }
        return Ok(None);
    };
    auto_detect_object_data(object)
}

fn auto_detect_object_data(object: &Map<String, Value>) -> EndpointResult<Option<ResponseData>> {
    if let Some(embeddings) = auto_detect_embeddings(object)? {
        return Ok(Some(ResponseData::Embeddings {
            embeddings: embeddings.into_iter().map(Into::into).collect(),
        }));
    }
    for field in ["rankings", "results"] {
        if let Some(rankings) = object.get(field).and_then(Value::as_array) {
            return Ok(Some(ResponseData::Rankings {
                rankings: rankings.clone(),
            }));
        }
    }
    for field in ["text", "content", "response", "output", "result"] {
        match object.get(field) {
            Some(Value::String(text)) if !text.is_empty() => {
                return Ok(Some(text_data(text)));
            }
            Some(Value::Array(parts))
                if !parts.is_empty() && parts.iter().all(Value::is_string) =>
            {
                let text = parts.iter().filter_map(Value::as_str).collect::<String>();
                if !text.is_empty() {
                    return Ok(Some(text_data(&text)));
                }
            }
            _ => {}
        }
    }
    let Some(choice) = object
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(Value::as_object)
    else {
        return Ok(None);
    };
    Ok(choice
        .get("text")
        .and_then(Value::as_str)
        .or_else(|| {
            choice
                .get("message")
                .and_then(Value::as_object)
                .and_then(|message| message.get("content"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            choice
                .get("delta")
                .and_then(Value::as_object)
                .and_then(|delta| delta.get("content"))
                .and_then(Value::as_str)
        })
        .filter(|text| !text.is_empty())
        .map(text_data))
}

/// Extract embeddings from an auto-detected KServe body.
///
/// `Ok(None)` means the body carries no embeddings shape. `Err` means the body
/// is batch-shaped and a member that carries an embedding value is not a
/// non-empty numeric vector.
///
/// A member that carries an `embedding` value but is malformed refuses the
/// response instead of silently changing the batch: reporting the surviving
/// members would describe a batch the server never sent. This follows the
/// explicit-rejection policy for embedding vectors.
/// A member with no `embedding` key at all is skipped, mirroring
/// the pinned embeddings contract (the core `endpoints::openai` module,
/// `strict_embeddings_still_skips_null_and_missing_vectors`); the KServe
/// auto-detect surface has no pinned oracle of its own.
///
/// "Batch-shaped" here means the first member of a bare `embeddings`/
/// `embedding` array is itself an array. A value with any other first member is
/// not a batch and falls through untouched to the other auto-detected shapes.
fn auto_detect_embeddings(object: &Map<String, Value>) -> EndpointResult<Option<Vec<Vec<f64>>>> {
    if let Some(data) = object.get("data").and_then(Value::as_array)
        && data
            .first()
            .and_then(Value::as_object)
            .and_then(|item| item.get("object"))
            == Some(&Value::String("embedding".to_string()))
    {
        let mut embeddings = Vec::with_capacity(data.len());
        for (index, item) in data.iter().enumerate() {
            let Some(item) = item.as_object() else {
                return Err(EndpointError::InvalidResponse(format!(
                    "embedding response contains a non-object item at data[{index}]"
                )));
            };
            let Some(value) = item.get("embedding") else {
                continue;
            };
            let Some(vector) = numeric_array(value) else {
                return Err(EndpointError::InvalidResponse(format!(
                    "embedding response contains an invalid vector representation at data[{index}].embedding"
                )));
            };
            embeddings.push(vector);
        }
        if !embeddings.is_empty() {
            return Ok(Some(embeddings));
        }
    }
    for field in ["embeddings", "embedding"] {
        let Some(value) = object.get(field) else {
            continue;
        };
        if let Some(values) = numeric_array(value) {
            return Ok(Some(vec![values]));
        }
        if let Some(values) = value.as_array() {
            if !values.first().is_some_and(Value::is_array) {
                continue;
            }
            let mut embeddings = Vec::with_capacity(values.len());
            for (index, member) in values.iter().enumerate() {
                let Some(vector) = numeric_array(member) else {
                    return Err(EndpointError::InvalidResponse(format!(
                        "embedding response contains an invalid vector representation at {field}[{index}]"
                    )));
                };
                embeddings.push(vector);
            }
            return Ok(Some(embeddings));
        }
    }
    Ok(None)
}

fn numeric_array(value: &Value) -> Option<Vec<f64>> {
    let values = value.as_array()?;
    if values.is_empty() {
        return None;
    }
    values.iter().map(numeric_value).collect()
}

fn numeric_value(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|value| value.parse().ok()))
}

fn value_to_i64(value: &Value, name: &str) -> EndpointResult<i64> {
    value
        .as_i64()
        .or_else(|| value.as_bool().map(i64::from))
        .or_else(|| value.as_str().and_then(|value| value.parse().ok()))
        .ok_or_else(|| {
            EndpointError::InvalidConfig(format!(
                "KServe image parameter {name:?} cannot be converted to an integer"
            ))
        })
}

fn value_to_f64(value: &Value, name: &str) -> EndpointResult<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|value| value.parse().ok()))
        .ok_or_else(|| {
            EndpointError::InvalidConfig(format!(
                "KServe image parameter {name:?} cannot be converted to a float"
            ))
        })
}

fn number_value(value: f64) -> EndpointResult<Value> {
    Number::from_f64(value).map(Value::Number).ok_or_else(|| {
        EndpointError::InvalidConfig("KServe image parameters must be finite".to_string())
    })
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "grpc-kserve")]
    use super::{
        KServeGrpcResponseSequence, KServeTensorValue, V2EmbeddingsBehavior, V2InferBehavior,
    };
    use super::{ResponseData, auto_detect_data};
    use crate::endpoints::models::EndpointError;
    #[cfg(feature = "grpc-kserve")]
    use crate::endpoints::registry::{GrpcFrameOutcome, GrpcResponseSequence};
    #[cfg(feature = "grpc-kserve")]
    use crate::grpc_protocols::kserve::model_infer_response::InferOutputTensor;
    #[cfg(feature = "grpc-kserve")]
    use crate::grpc_protocols::kserve::{
        InferTensorContents, ModelInferResponse, ModelStreamInferResponse,
    };
    #[cfg(feature = "grpc-kserve")]
    use crate::grpc_protocols::{GrpcResponseFrame, GrpcTransportEnd};
    #[cfg(feature = "grpc-kserve")]
    use prost::Message;
    use serde_json::json;
    #[cfg(feature = "grpc-kserve")]
    use std::collections::BTreeMap;
    #[cfg(feature = "grpc-kserve")]
    use std::sync::Arc;

    #[test]
    #[cfg(feature = "grpc-kserve")]
    fn tensor_python_string_keeps_cpython_float_and_bool_spelling() {
        // Wire-visible: CPython spells `1.0` as `"1.0"`, not Rust's `"1"`.
        // Non-finite floats are unreachable; KServe rejects them earlier.
        assert_eq!(KServeTensorValue::Float(1.0).python_string(), "1.0");
        assert_eq!(KServeTensorValue::Float(-0.5).python_string(), "-0.5");
        assert_eq!(KServeTensorValue::Float(1e21).python_string(), "1e+21");
        assert_eq!(KServeTensorValue::Bool(true).python_string(), "True");
        assert_eq!(KServeTensorValue::Bool(false).python_string(), "False");
    }

    #[test]
    fn alias_adapter_forwards_current_media_enrollment() {
        use crate::endpoints::{Endpoint, NimEmbeddingsEndpoint};
        let endpoint = NimEmbeddingsEndpoint;
        let config = crate::endpoints::config::EffectiveEndpointConfig::from_validated(
            crate::endpoints::config::RawEndpointConfig::default(),
            endpoint.descriptor(),
        );
        let prepared = super::prepare_alias(
            endpoint,
            crate::endpoints::metadata::EndpointType::NimEmbeddings,
            "/ready",
            config,
        )
        .unwrap();
        assert_eq!(
            prepared.graph_input_consumption(),
            Some(crate::endpoints::registry::GraphInputConsumption::AllImagesCurrentTexts)
        );
        assert!(prepared.needs_graph_logical_text());
    }

    #[test]
    fn alias_adapter_forwards_typed_image_evidence_and_readiness() {
        use crate::endpoints::{Endpoint, NimEmbeddingsEndpoint};
        for count in [0, 2] {
            for (endpoint_override, turn_override) in [(false, false), (true, false), (false, true)]
            {
                let replacement = serde_json::Map::from_iter([("input".into(), json!([]))]);
                let endpoint = NimEmbeddingsEndpoint;
                let config = crate::endpoints::config::EffectiveEndpointConfig::from_validated(
                    crate::endpoints::config::RawEndpointConfig {
                        extra: endpoint_override.then(|| replacement.clone()),
                        ..Default::default()
                    },
                    endpoint.descriptor(),
                );
                let prepared = super::prepare_alias(
                    endpoint,
                    crate::endpoints::metadata::EndpointType::NimEmbeddings,
                    "/ready",
                    config,
                )
                .unwrap();
                let turns = [crate::endpoints::models::Turn {
                    images: if count == 0 {
                        vec![]
                    } else {
                        vec![crate::endpoints::models::Media::new(vec![
                            "one".into(),
                            "".into(),
                            "two".into(),
                        ])]
                    },
                    extra_body: turn_override.then_some(replacement),
                    ..Default::default()
                }];
                let request = crate::endpoints::registry::PreparedRequest::new(
                    "m",
                    &turns,
                    None,
                    None,
                    crate::model::exchange::credit::CreditPhase::Profiling,
                    None,
                    None,
                    None,
                );
                prepared.format_payload(&request).unwrap();
                assert_eq!(
                    prepared.prepared_image_count(&request),
                    if endpoint_override || turn_override {
                        None
                    } else {
                        Some(count)
                    }
                );
                let crate::endpoints::registry::ReadinessPolicy::Request(readiness) =
                    prepared.readiness_policy("m").unwrap()
                else {
                    panic!("alias readiness request")
                };
                assert_eq!(readiness.path, "/ready");
                assert_eq!(&readiness.headers, prepared.headers());
            }
        }
    }

    #[test]
    fn auto_detects_top_level_ranking_array() {
        let data = auto_detect_data(&json!([{ "index": 0, "score": 0.98 }]))
            .expect("ranking array should parse")
            .expect("ranking array should be detected");
        assert_eq!(
            data,
            ResponseData::Rankings {
                rankings: vec![json!({ "index": 0, "score": 0.98 })],
            }
        );
    }

    #[test]
    fn auto_detects_top_level_embedding_arrays() {
        assert_eq!(
            auto_detect_data(&json!([0.1, 0.2, 0.3])),
            Ok(Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.1, 0.2, 0.3].into()],
            }))
        );
        assert_eq!(
            auto_detect_data(&json!([[0.1, 0.2], [0.3, 0.4]])),
            Ok(Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.1, 0.2].into(), vec![0.3, 0.4].into()],
            }))
        );
    }

    /// KServe V1 predict auto-detection refuses a bare root
    /// `embeddings`/`embedding` batch with a malformed member instead of
    /// reporting the surviving members as if they were the whole batch.
    #[test]
    fn auto_detect_refuses_a_bare_batch_with_a_malformed_member() {
        for body in [
            json!({"embeddings": [[0.1], "oops"]}),
            json!({"embeddings": [[], [1]]}),
            json!({"embedding": [[0.1], null]}),
        ] {
            assert!(
                matches!(
                    auto_detect_data(&body),
                    Err(EndpointError::InvalidResponse(_))
                ),
                "{body} must be refused"
            );
        }
        assert_eq!(
            auto_detect_data(&json!({"embeddings": [[0.1], [0.2]]})),
            Ok(Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.1].into(), vec![0.2].into()],
            }))
        );
    }

    /// The refusal is gated on the batch signal (first member is an array). A
    /// garbage array whose first member is not a list is not a batch, so it
    /// keeps falling through to the other auto-detected shapes.
    #[test]
    fn auto_detect_leaves_a_non_batch_root_array_alone() {
        for value in [
            json!(["a", "b"]),
            json!([null]),
            json!([{"a": 1}]),
            json!([0.1, "a"]),
        ] {
            assert_eq!(
                auto_detect_data(&json!({"embeddings": value})),
                Ok(None),
                "{value} is not batch-shaped and must fall through"
            );
        }
        assert_eq!(
            auto_detect_data(&json!({"embeddings": ["a", "b"], "text": "hi"})),
            Ok(Some(ResponseData::Text { text: "hi".into() }))
        );
    }

    /// P169: the `data`-wrapped embedding envelope is the same batch shape and
    /// must not drop a malformed member either.
    #[test]
    fn auto_detect_refuses_a_data_envelope_with_a_malformed_member() {
        for body in [
            json!({"data": [
                {"object": "embedding", "embedding": [0.1]},
                {"object": "embedding", "embedding": "oops"},
            ]}),
            json!({"data": [
                {"object": "embedding", "embedding": [0.1]},
                "oops",
            ]}),
        ] {
            assert!(
                matches!(
                    auto_detect_data(&body),
                    Err(EndpointError::InvalidResponse(_))
                ),
                "{body} must be refused"
            );
        }
        assert_eq!(
            auto_detect_data(&json!({"data": [
                {"object": "embedding", "embedding": [0.1]},
                {"object": "embedding", "embedding": [0.2]},
            ]})),
            Ok(Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.1].into(), vec![0.2].into()],
            }))
        );
    }

    /// A member with no `embedding` key is skipped, not refused: this mirrors
    /// the pinned embeddings contract
    /// (`openai.rs::strict_embeddings_still_skips_null_and_missing_vectors`).
    /// Only a member that carries a malformed embedding value refuses.
    #[test]
    fn auto_detect_skips_a_data_member_with_no_embedding_key() {
        assert_eq!(
            auto_detect_data(&json!({"data": [
                {"object": "embedding", "embedding": [0.1]},
                {"object": "embedding"},
            ]})),
            Ok(Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.1].into()],
            }))
        );
    }

    #[test]
    #[cfg(feature = "grpc-kserve")]
    fn grpc_decoder_selects_configured_output_without_json_interchange() {
        let response = ModelInferResponse {
            outputs: vec![
                output(
                    "ignored",
                    "BYTES",
                    vec![1],
                    InferTensorContents {
                        bytes_contents: vec![b"wrong".to_vec()],
                        ..Default::default()
                    },
                ),
                output(
                    "chosen",
                    "BYTES",
                    vec![1],
                    InferTensorContents {
                        bytes_contents: vec![b"right".to_vec()],
                        ..Default::default()
                    },
                ),
            ],
            ..Default::default()
        };
        let mut decoder = KServeGrpcResponseSequence::new(
            Arc::new(V2InferBehavior {
                input_name: "input".to_string(),
                output_name: "chosen".to_string(),
                parameters: Default::default(),
            }),
            false,
            false,
        );
        let frame = GrpcResponseFrame::new(1, response.encode_to_vec().into());

        let decoded = decoder
            .decode(&frame)
            .expect("typed KServe response should decode");

        assert_eq!(decoded.projection, None);
        assert_eq!(
            decoded.outcome,
            GrpcFrameOutcome::Semantic(Box::new(super::parsed(
                0,
                ResponseData::Text {
                    text: "right".to_string(),
                },
            ))),
        );
    }

    #[test]
    #[cfg(feature = "grpc-kserve")]
    fn grpc_codec_lowers_typed_tensors_without_a_value_round_trip() {
        let request = super::grpc_codec::lower_model_infer_request(
            br#"{"parameters":{"temperature":0.25},"inputs":[{"name":"prompt","datatype":"BYTES","shape":[1],"data":["hello"]},{"name":"max_tokens","datatype":"INT32","shape":[1],"data":[7]}]}"#,
            "model",
            "request",
        )
        .expect("typed KServe request");

        assert_eq!(request.inputs.len(), 2);
        assert_eq!(request.inputs[0].name, "prompt");
        assert_eq!(
            request.inputs[0]
                .contents
                .as_ref()
                .expect("typed prompt contents")
                .bytes_contents,
            vec![b"hello".to_vec()],
        );
        assert_eq!(request.inputs[1].name, "max_tokens");
        assert_eq!(
            request.inputs[1]
                .contents
                .as_ref()
                .expect("typed max token contents")
                .int_contents,
            vec![7],
        );
        assert_eq!(request.parameters.len(), 1);
    }

    #[test]
    #[cfg(feature = "grpc-kserve")]
    fn grpc_decoder_reads_typed_and_raw_embedding_tensors() {
        let response = ModelInferResponse {
            outputs: vec![
                output(
                    "typed",
                    "FP32",
                    vec![1, 2],
                    InferTensorContents {
                        fp32_contents: vec![1.5, 2.5],
                        ..Default::default()
                    },
                ),
                InferOutputTensor {
                    name: "raw".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![1, 2],
                    parameters: BTreeMap::new(),
                    contents: None,
                },
            ],
            raw_output_contents: vec![
                Vec::new(),
                [3.5_f32.to_le_bytes(), 4.5_f32.to_le_bytes()].concat(),
            ],
            ..Default::default()
        };
        for (name, expected) in [
            ("typed", vec![vec![1.5, 2.5]]),
            ("raw", vec![vec![3.5, 4.5]]),
        ] {
            let mut decoder = KServeGrpcResponseSequence::new(
                Arc::new(V2EmbeddingsBehavior {
                    input_name: "input".to_string(),
                    output_name: name.to_string(),
                    parameters: Default::default(),
                }),
                false,
                false,
            );
            let frame = GrpcResponseFrame::new(1, response.encode_to_vec().into());
            let decoded = decoder
                .decode(&frame)
                .expect("embedding response should decode");
            assert_eq!(
                decoded.outcome,
                GrpcFrameOutcome::Semantic(Box::new(super::parsed(
                    0,
                    ResponseData::Embeddings {
                        embeddings: expected.into_iter().map(Into::into).collect()
                    },
                ))),
            );
        }
    }

    #[test]
    #[cfg(feature = "grpc-kserve")]
    fn grpc_sequence_capture_is_lazy_and_preserves_canonical_projection() {
        let response = ModelInferResponse {
            model_name: "model".to_string(),
            model_version: "1".to_string(),
            id: "request".to_string(),
            outputs: vec![output(
                "chosen",
                "BYTES",
                vec![1],
                InferTensorContents {
                    bytes_contents: vec![b"hello".to_vec()],
                    ..Default::default()
                },
            )],
            ..Default::default()
        };
        let payload = response.encode_to_vec();
        let frame = GrpcResponseFrame::new(99, payload.into());
        let behavior = || {
            Arc::new(V2InferBehavior {
                input_name: "input".to_string(),
                output_name: "chosen".to_string(),
                parameters: Default::default(),
            })
        };

        let mut disabled = KServeGrpcResponseSequence::new(behavior(), false, false);
        assert_eq!(
            disabled
                .decode(&frame)
                .expect("decode without capture")
                .projection,
            None,
        );

        let mut enabled = KServeGrpcResponseSequence::new(behavior(), true, false);
        let decoded = enabled.decode(&frame).expect("decode with capture");
        assert_eq!(
              decoded.projection.as_deref(),
              Some(br#"{"outputs":[{"name":"chosen","datatype":"BYTES","shape":[1],"data":["hello"]}],"model_name":"model","model_version":"1","id":"request"}"#.as_slice()),
          );
        assert!(matches!(decoded.outcome, GrpcFrameOutcome::Semantic(_)));
    }

    #[test]
    #[cfg(feature = "grpc-kserve")]
    fn grpc_sequence_keeps_stream_errors_distinct_from_decode_errors() {
        let payload = ModelStreamInferResponse {
            error_message: "server rejected frame".to_string(),
            infer_response: None,
        }
        .encode_to_vec();
        let frame = GrpcResponseFrame::new(7, payload.into());
        let mut sequence = KServeGrpcResponseSequence::new(
            Arc::new(V2InferBehavior {
                input_name: "input".to_string(),
                output_name: "output".to_string(),
                parameters: Default::default(),
            }),
            true,
            true,
        );

        let decoded = sequence.decode(&frame).expect("valid stream envelope");
        assert_eq!(decoded.projection, None);
        assert_eq!(
            decoded.outcome,
            GrpcFrameOutcome::InBandError {
                message: "server rejected frame".to_string(),
            },
        );
        Box::new(sequence)
            .finish(GrpcTransportEnd {
                status: crate::grpc_protocols::GrpcStatusFacts {
                    code: 0,
                    message: String::new(),
                    details: Default::default(),
                    http_status: 200,
                },
                response_metadata: BTreeMap::new(),
                trailers: BTreeMap::new(),
            })
            .expect("successful stream EOF commits KServe responses");
    }

    #[cfg(feature = "grpc-kserve")]
    fn output(
        name: &str,
        datatype: &str,
        shape: Vec<i64>,
        contents: InferTensorContents,
    ) -> InferOutputTensor {
        InferOutputTensor {
            name: name.to_string(),
            datatype: datatype.to_string(),
            shape,
            parameters: BTreeMap::new(),
            contents: Some(contents),
        }
    }
}
