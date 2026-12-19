// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static live-result validation and verified JSON replacement boundaries.

use std::collections::HashSet;
use std::io::{self, Write};
use std::ops::Range;

use serde_json::{Map, Value};

use super::{LiveToolCall, invalid_tool_result_id_field, is_tool_result_item};

#[derive(Debug, Clone)]
pub(crate) struct LiveResultSpec {
    invalid: Option<&'static str>,
    // Absent, present non-string, and present string have distinct semantics.
    pub(crate) name: Option<Option<String>>,
}

pub(crate) fn historical_ids_valid(messages: &[Value]) -> bool {
    messages
        .iter()
        .filter_map(Value::as_object)
        .all(|message| invalid_tool_result_id_field(message).is_none())
}

pub(crate) fn compile_specs(messages: &[Value]) -> Vec<LiveResultSpec> {
    let mut seen = HashSet::new();
    messages
        .iter()
        .filter_map(Value::as_object)
        .filter(|message| is_tool_result_item(message))
        .map(|message| {
            let invalid = if message.get("role").and_then(Value::as_str) != Some("tool")
                || invalid_tool_result_id_field(message).is_some()
            {
                Some("live Chat result requires a nonempty tool_call_id and role=tool")
            } else if let Some(id) = message["tool_call_id"].as_str() {
                if seen.insert(id) {
                    None
                } else {
                    Some("authored result IDs are duplicated")
                }
            } else {
                Some("live Chat result has an invalid tool_call_id")
            };
            LiveResultSpec {
                invalid,
                name: message
                    .get("name")
                    .map(|name| name.as_str().map(str::to_owned)),
            }
        })
        .collect()
}

pub(super) fn validate_specs(
    specs: &[LiveResultSpec],
    calls: &[LiveToolCall],
) -> std::result::Result<(), &'static str> {
    for (spec, call) in specs.iter().zip(calls) {
        if let Some(reason) = spec.invalid {
            return Err(reason);
        }
        if let Some(name) = &spec.name
            && name.as_deref() != call.name.as_deref()
        {
            return Err("authored result name differs from captured call name");
        }
    }
    Ok(())
}

/// Verify the entire formatter wire while locating only the top-level ID value.
/// A mismatch declines compilation; content text can never masquerade as a hole.
pub(crate) fn id_span(wire: &[u8], message: &Map<String, Value>) -> Option<Option<Range<usize>>> {
    let mut output = Verifier { wire, offset: 0 };
    output.write_all(b"{").ok()?;
    let mut span = None;
    for (index, (key, value)) in message.iter().enumerate() {
        if index != 0 {
            output.write_all(b",").ok()?;
        }
        serde_json::to_writer(&mut output, key).ok()?;
        output.write_all(b":").ok()?;
        let start = output.offset;
        serde_json::to_writer(&mut output, value).ok()?;
        if key == "tool_call_id" {
            span = Some(start..output.offset);
        }
    }
    output.write_all(b"}").ok()?;
    (output.offset == wire.len()).then_some(span)
}

struct Verifier<'a> {
    wire: &'a [u8],
    offset: usize,
}

impl Write for Verifier<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self.offset.checked_add(bytes.len());
        if end.and_then(|end| self.wire.get(self.offset..end)) != Some(bytes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "JSON wire mismatch",
            ));
        }
        self.offset += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holes_cover_quoted_ids_without_matching_content_or_nested_fields() {
        for id in ["old", "quote\"slash\\\n雪", ""] {
            let message = serde_json::json!({
                "role": "tool", "tool_call_id": id,
                "content": "fake tool_call_id: old", "nested": {"tool_call_id": id}
            });
            let wire = serde_json::to_vec(&message).unwrap();
            let span = id_span(&wire, message.as_object().unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(&wire[span.clone()], serde_json::to_vec(id).unwrap());
            let replacement = "longer\"replacement\\\n雪";
            let mut patched = wire[..span.start].to_vec();
            patched.extend(serde_json::to_vec(replacement).unwrap());
            patched.extend(&wire[span.end..]);
            let mut expected = message.clone();
            expected["tool_call_id"] = replacement.into();
            assert_eq!(patched, serde_json::to_vec(&expected).unwrap());
            let mut wrong = wire.clone();
            wrong.push(b' ');
            assert!(id_span(&wrong, message.as_object().unwrap()).is_none());
        }
    }

    #[test]
    fn validation_preserves_per_ordinal_error_order_and_nullable_names() {
        let messages = serde_json::json!([
            {"role":"tool","tool_call_id":"same","name":"wrong"},
            {"role":"tool","tool_call_id":"same"}
        ]);
        let specs = compile_specs(messages.as_array().unwrap());
        let mut calls = vec![
            LiveToolCall {
                id: "live0".into(),
                name: Some("right".into()),
            },
            LiveToolCall {
                id: "live1".into(),
                name: None,
            },
        ];
        assert_eq!(
            validate_specs(&specs, &calls),
            Err("authored result name differs from captured call name")
        );
        calls[0].name = Some("wrong".into());
        assert_eq!(
            validate_specs(&specs, &calls),
            Err("authored result IDs are duplicated")
        );
        let nullable = serde_json::json!([{"role":"tool","tool_call_id":"id","name":null}]);
        assert!(validate_specs(&compile_specs(nullable.as_array().unwrap()), &calls[1..]).is_ok());
    }
}
