// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider finish-reason vocabulary shared by capture and trajectory records.

use serde::{Deserialize, Serialize};

/// Why a chat completion stopped generating.
///
/// This is the single owner of the finish-reason vocabulary: the typed chat
/// capture parses a streamed chunk's `finish_reason` string into it exactly
/// once, and the `aiperf.trajectory/1` record contract serializes it. No
/// consumer matches on provider finish-reason strings downstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model stopped on its own stop token or sequence.
    Stop,
    /// The provider's length limit (maximum output tokens) was reached.
    Length,
    /// The model finished by requesting tool calls.
    ToolCalls,
    /// A provider content filter ended the generation.
    ContentFilter,
    /// Any other provider-specific finish value.
    Other,
}

impl<'de> Deserialize<'de> for FinishReason {
    /// The canonical string form only: serde's derived externally tagged unit
    /// route would also accept `{"stop": null}`, which the trajectory schema
    /// forbids.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FinishVisitor;
        impl<'de> serde::de::Visitor<'de> for FinishVisitor {
            type Value = FinishReason;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a canonical finish reason string")
            }

            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Self::Value, E> {
                match name {
                    "stop" => Ok(FinishReason::Stop),
                    "length" => Ok(FinishReason::Length),
                    "tool_calls" => Ok(FinishReason::ToolCalls),
                    "content_filter" => Ok(FinishReason::ContentFilter),
                    "other" => Ok(FinishReason::Other),
                    _ => Err(E::custom("unknown finish reason")),
                }
            }

            fn visit_string<E: serde::de::Error>(self, name: String) -> Result<Self::Value, E> {
                self.visit_str(&name)
            }
        }
        deserializer.deserialize_str(FinishVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_are_snake_case() {
        for (variant, wire) in [
            (FinishReason::Stop, "stop"),
            (FinishReason::Length, "length"),
            (FinishReason::ToolCalls, "tool_calls"),
            (FinishReason::ContentFilter, "content_filter"),
            (FinishReason::Other, "other"),
        ] {
            assert_eq!(
                serde_json::to_string(&variant).unwrap(),
                format!("\"{wire}\"")
            );
            assert_eq!(
                serde_json::from_str::<FinishReason>(&format!("\"{wire}\"")).unwrap(),
                variant
            );
        }
    }

    #[test]
    fn unknown_wire_value_is_rejected() {
        assert!(serde_json::from_str::<FinishReason>("\"error\"").is_err());
    }

    #[test]
    fn the_object_null_form_is_rejected() {
        assert!(serde_json::from_str::<FinishReason>("{\"stop\": null}").is_err());
    }

    #[test]
    fn owned_strings_decode_like_borrowed() {
        // `from_value` hands the visitor an owned String (`visit_string`); the
        // canonical matching must hold on that route as on the borrowed one.
        let reason: FinishReason =
            serde_json::from_value(serde_json::Value::String("tool_calls".into())).unwrap();
        assert_eq!(reason, FinishReason::ToolCalls);
        assert!(serde_json::from_value::<FinishReason>(serde_json::json!({"stop": null})).is_err());
    }
}
