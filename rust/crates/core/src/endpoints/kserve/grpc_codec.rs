// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use bytes::Bytes;

use prost::Message;
use serde::de::{Error as _, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;

use crate::grpc_protocols::kserve::infer_parameter::ParameterChoice;
use crate::grpc_protocols::kserve::model_infer_request::{
    InferInputTensor, InferRequestedOutputTensor,
};
use crate::grpc_protocols::kserve::{InferParameter, InferTensorContents, ModelInferRequest};

use crate::endpoints::models::{EndpointError, EndpointResult};

pub(super) fn encode_model_infer_request(request: &ModelInferRequest) -> Bytes {
    Bytes::from(request.encode_to_vec())
}

/// Lower a fully materialized KServe JSON body directly into its protobuf DTO.
///
/// This is deliberately a byte-to-protobuf conversion. It never builds a
/// `serde_json::Value`, which would make the protobuf operation depend on a
/// second, lossy JSON representation after dispatch overrides have already
/// been resolved into `body`.
pub(super) fn lower_model_infer_request(
    body: &[u8],
    model_name: &str,
    request_id: &str,
) -> EndpointResult<ModelInferRequest> {
    let body: KServeBody = serde_json::from_slice(body).map_err(|error| {
        EndpointError::InvalidRequest(format!("decode materialized KServe request: {error}"))
    })?;
    Ok(ModelInferRequest {
        model_name: model_name.to_string(),
        model_version: String::new(),
        id: request_id.to_string(),
        parameters: body
            .parameters
            .into_iter()
            .map(|(name, value)| Ok((name, lower_parameter(&value)?)))
            .collect::<EndpointResult<_>>()?,
        inputs: body
            .inputs
            .into_iter()
            .map(lower_input)
            .collect::<EndpointResult<_>>()?,
        outputs: body
            .outputs
            .into_iter()
            .map(lower_output)
            .collect::<EndpointResult<_>>()?,
        raw_input_contents: Vec::new(),
    })
}

pub(super) fn lowered_inputs(request: &ModelInferRequest) -> &[InferInputTensor] {
    &request.inputs
}

struct KServeBody {
    parameters: std::collections::BTreeMap<String, Box<RawValue>>,
    inputs: Vec<KServeInput>,
    outputs: Vec<KServeOutput>,
}

// `JsonBodyMaterializer` appends dispatch overrides as an object tail. A later
// key therefore replaces the authored one, matching `BodyPlan::merge_overrides`
// and the existing JSON dispatch semantics. Deriving `Deserialize` would reject
// that legal materialized representation as a duplicate field before it could
// apply the final override.
impl<'de> Deserialize<'de> for KServeBody {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BodyVisitor;

        impl<'de> Visitor<'de> for BodyVisitor {
            type Value = KServeBody;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a KServe inference request object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut body = KServeBody {
                    parameters: Default::default(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                };
                while let Some(field) = map.next_key::<String>()? {
                    match field.as_str() {
                        "parameters" => body.parameters = map.next_value()?,
                        "inputs" => body.inputs = map.next_value()?,
                        "outputs" => body.outputs = map.next_value()?,
                        _ => return Err(A::Error::unknown_field(&field, BODY_FIELDS)),
                    }
                }
                Ok(body)
            }
        }

        deserializer.deserialize_map(BodyVisitor)
    }
}

const BODY_FIELDS: &[&str] = &["parameters", "inputs", "outputs"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KServeInput {
    name: String,
    datatype: String,
    shape: Vec<i64>,
    #[serde(default)]
    parameters: std::collections::BTreeMap<String, Box<RawValue>>,
    #[serde(default)]
    data: InputData,
}

#[derive(Default)]
enum InputData {
    #[default]
    Missing,
    Present(Box<RawValue>),
}

impl<'de> Deserialize<'de> for InputData {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Box::<RawValue>::deserialize(deserializer).map(Self::Present)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KServeOutput {
    name: String,
    #[serde(default)]
    parameters: std::collections::BTreeMap<String, Box<RawValue>>,
}

fn lower_input(input: KServeInput) -> EndpointResult<InferInputTensor> {
    let datatype = input.datatype.to_ascii_uppercase();
    let contents = match input.data {
        InputData::Missing => None,
        InputData::Present(data) => Some(
            serde_json::from_str::<Vec<Box<RawValue>>>(data.get())
                .map_err(|error| {
                    EndpointError::InvalidRequest(format!(
                        "KServe tensor data for {:?} must be an array: {error}",
                        input.name
                    ))
                })
                .and_then(|data| lower_contents(&datatype, &data, &input.name))?,
        ),
    };
    Ok(InferInputTensor {
        name: input.name,
        datatype,
        shape: input.shape,
        parameters: input
            .parameters
            .into_iter()
            .map(|(name, value)| Ok((name, lower_parameter(&value)?)))
            .collect::<EndpointResult<_>>()?,
        contents,
    })
}

fn lower_output(output: KServeOutput) -> EndpointResult<InferRequestedOutputTensor> {
    Ok(InferRequestedOutputTensor {
        name: output.name,
        parameters: output
            .parameters
            .into_iter()
            .map(|(name, value)| Ok((name, lower_parameter(&value)?)))
            .collect::<EndpointResult<_>>()?,
    })
}

fn lower_parameter(value: &RawValue) -> EndpointResult<InferParameter> {
    let raw = value.get();
    let choice = if raw == "true" {
        ParameterChoice::BoolParam(true)
    } else if raw == "false" {
        ParameterChoice::BoolParam(false)
    } else if let Ok(value) = raw.parse::<i64>() {
        ParameterChoice::Int64Param(value)
    } else if let Ok(value) = raw.parse::<u64>() {
        ParameterChoice::Int64Param(i64::try_from(value).map_err(|_| {
            EndpointError::InvalidRequest("KServe integer parameter exceeds int64".to_string())
        })?)
    } else if let Ok(value) = raw.parse::<f64>()
        && value.is_finite()
    {
        ParameterChoice::DoubleParam(value)
    } else if let Some(value) = json_string(raw) {
        ParameterChoice::StringParam(value)
    } else {
        return Err(EndpointError::InvalidRequest(
            "KServe parameters must be bool, integer, finite number, or string".to_string(),
        ));
    };
    Ok(InferParameter {
        parameter_choice: Some(choice),
    })
}

fn lower_contents(
    datatype: &str,
    data: &[Box<RawValue>],
    name: &str,
) -> EndpointResult<InferTensorContents> {
    let invalid =
        || EndpointError::InvalidRequest(format!("invalid {datatype} tensor value for {name:?}"));
    let mut contents = InferTensorContents::default();
    match datatype {
        "BYTES" => {
            contents.bytes_contents = data
                .iter()
                .map(|value| strict_json_string(value.get()).map(String::into_bytes))
                .collect::<EndpointResult<_>>()?
        }
        "INT8" => {
            contents.int_contents = data
                .iter()
                .map(|value| {
                    json_i64(value.get())
                        .and_then(|value| i8::try_from(value).ok())
                        .map(i32::from)
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "INT16" => {
            contents.int_contents = data
                .iter()
                .map(|value| {
                    json_i64(value.get())
                        .and_then(|value| i16::try_from(value).ok())
                        .map(i32::from)
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "INT32" => {
            contents.int_contents = data
                .iter()
                .map(|value| {
                    json_i64(value.get())
                        .and_then(|value| i32::try_from(value).ok())
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "INT64" => {
            contents.int64_contents = data
                .iter()
                .map(|value| json_i64(value.get()).ok_or_else(invalid))
                .collect::<EndpointResult<_>>()?
        }
        "UINT8" => {
            contents.uint_contents = data
                .iter()
                .map(|value| {
                    json_u64(value.get())
                        .and_then(|value| u8::try_from(value).ok())
                        .map(u32::from)
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "UINT16" => {
            contents.uint_contents = data
                .iter()
                .map(|value| {
                    json_u64(value.get())
                        .and_then(|value| u16::try_from(value).ok())
                        .map(u32::from)
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "UINT32" => {
            contents.uint_contents = data
                .iter()
                .map(|value| {
                    json_u64(value.get())
                        .and_then(|value| u32::try_from(value).ok())
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "UINT64" => {
            contents.uint64_contents = data
                .iter()
                .map(|value| json_u64(value.get()).ok_or_else(invalid))
                .collect::<EndpointResult<_>>()?
        }
        "FP16" | "FP32" => {
            contents.fp32_contents = data
                .iter()
                .map(|value| {
                    json_f64(value.get())
                        .map(|value| value as f32)
                        .filter(|value| value.is_finite())
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "FP64" => {
            contents.fp64_contents = data
                .iter()
                .map(|value| {
                    json_f64(value.get())
                        .filter(|value| value.is_finite())
                        .ok_or_else(invalid)
                })
                .collect::<EndpointResult<_>>()?
        }
        "BOOL" => {
            contents.bool_contents = data
                .iter()
                .map(|value| json_bool(value.get()).ok_or_else(invalid))
                .collect::<EndpointResult<_>>()?
        }
        _ => {
            return Err(EndpointError::InvalidRequest(format!(
                "unsupported KServe tensor datatype {datatype:?}"
            )));
        }
    }
    Ok(contents)
}

fn json_i64(raw: &str) -> Option<i64> {
    raw.parse().ok()
}

fn json_u64(raw: &str) -> Option<u64> {
    raw.parse().ok()
}

fn json_f64(raw: &str) -> Option<f64> {
    raw.parse().ok()
}

fn json_bool(raw: &str) -> Option<bool> {
    match raw {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn json_string(raw: &str) -> Option<String> {
    raw.starts_with('"')
        .then(|| serde_json::from_str(raw).ok())
        .flatten()
}

fn strict_json_string(raw: &str) -> EndpointResult<String> {
    json_string(raw).ok_or_else(|| {
        EndpointError::InvalidRequest("KServe BYTES tensor values must be strings".to_string())
    })
}
