// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The request-plane blob serializers: the single owner of the `tools` and
//! `sampling` blob bytes that the trajectory's write-ahead records carry.
//!
//! Typed fields serialize in fixed declaration order (sorted-key order) on
//! every serde_json feature set, and each tool's `parameters` schema is
//! spliced from the spec's verbatim text through a raw-value borrow without
//! re-parsing, so the bytes never depend on serde_json's `preserve_order`
//! feature unification. The runner records these blobs, and the request
//! builder and the byte-level reconstruction reuse this exact serializer —
//! there is no second implementation.

use crate::model::agent::spec::{SamplingSpec, ToolCatalog};
use bytes::Bytes;
use serde::Serialize;
use serde_json::value::RawValue;

/// One `tools` blob entry. Field order is sorted-key order, matching the
/// pinned trajectory golden.
#[derive(Serialize)]
struct ToolWireEntry<'a> {
    function: FunctionWire<'a>,
    r#type: &'static str,
}

/// The `function` member of a tools blob entry, fields in sorted-key order.
#[derive(Serialize)]
struct FunctionWire<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    name: &'a str,
    parameters: &'a RawValue,
}

/// The `sampling` blob, fields in sorted-key order (`max_tokens` names the
/// spec's `max_output_tokens`).
#[derive(Serialize)]
struct SamplingWire {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
}

/// Serialize the tool catalog as the request-plane `tools` blob. The verbatim
/// schema text is borrowed and validated (well-formed JSON) but never
/// re-parsed into a `Value`, so key order inside `parameters` is byte-exact.
pub fn tools_wire(tools: &ToolCatalog) -> Result<Bytes, serde_json::Error> {
    let entries = tools
        .entries()
        .iter()
        .map(|tool| {
            let parameters: &RawValue = serde_json::from_slice(&tool.parameters)?;
            Ok(ToolWireEntry {
                function: FunctionWire {
                    description: tool.description.as_deref(),
                    name: &tool.name,
                    parameters,
                },
                r#type: "function",
            })
        })
        .collect::<Result<Vec<_>, serde_json::Error>>()?;
    serde_json::to_vec(&entries).map(Bytes::from)
}

/// Serialize the sampling spec as the request-plane `sampling` blob.
pub fn sampling_wire(sampling: &SamplingSpec) -> Result<Bytes, serde_json::Error> {
    serde_json::to_vec(&SamplingWire {
        max_tokens: sampling.max_output_tokens,
        temperature: sampling.temperature,
    })
    .map(Bytes::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::agent::spec::{ToolConcurrency, ToolSpec};

    #[test]
    fn tools_blob_splices_parameters_verbatim() {
        let tools = ToolCatalog::new(vec![ToolSpec {
            name: "bash".into(),
            description: Some("run".into()),
            // Genuinely unsorted keys with interior whitespace: a Value re-parse
            // would reorder (or at best reserialize without the spaces), so
            // only a byte-verbatim splice satisfies this assertion.
            parameters: Bytes::from_static(br#"{"type": "object", "required": ["command"]}"#),
            concurrency: ToolConcurrency::Shared,
        }])
        .unwrap();
        let blob = tools_wire(&tools).unwrap();
        assert_eq!(
            blob.as_ref(),
            br#"[{"function":{"description":"run","name":"bash","parameters":{"type": "object", "required": ["command"]}},"type":"function"}]"#
        );
    }

    #[test]
    fn sampling_blob_has_fixed_key_order() {
        let blob = sampling_wire(&SamplingSpec {
            temperature: Some(0.0),
            max_output_tokens: Some(4096),
        })
        .unwrap();
        assert_eq!(blob.as_ref(), br#"{"max_tokens":4096,"temperature":0.0}"#);
    }

    #[test]
    fn sampling_blob_omits_server_defaults() {
        for (temperature, max_output_tokens, expected) in [
            (None, None, "{}"),
            (Some(0.0), None, r#"{"temperature":0.0}"#),
            (None, Some(128), r#"{"max_tokens":128}"#),
        ] {
            let blob = sampling_wire(&SamplingSpec {
                temperature,
                max_output_tokens,
            })
            .unwrap();
            assert_eq!(blob.as_ref(), expected.as_bytes());
        }
    }

    #[test]
    fn tools_blob_rejects_non_json_schema_text() {
        let tools = ToolCatalog::new(vec![ToolSpec {
            name: "bash".into(),
            description: None,
            parameters: Bytes::from_static(b"{not json"),
            concurrency: ToolConcurrency::Shared,
        }])
        .unwrap();
        assert!(tools_wire(&tools).is_err());
    }
}
