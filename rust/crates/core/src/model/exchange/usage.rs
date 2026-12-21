// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider usage-field normalization.
//!
//! Anthropic and Bedrock use disjoint input accounting: their ordinary input
//! count excludes cache reads and writes. The normalization ensures
//! `prompt_tokens` retains one meaning across endpoint dialects.

use serde_json::{Map, Value};

/// Borrowed view over one provider usage object.
#[derive(Debug, Clone, Copy)]
pub struct UsageView<'a> {
    usage: &'a Map<String, Value>,
}

impl<'a> UsageView<'a> {
    /// Wrap a JSON usage object, returning `None` for all other shapes.
    pub fn from_value(value: &'a Value) -> Option<Self> {
        value.as_object().map(|usage| Self { usage })
    }

    /// Whether the wrapped object reported no fields at all.
    ///
    /// Mirrors Python's `Usage({})` truthiness check: an empty usage object
    /// carries no provider fact and must not overwrite an earlier observed
    /// non-empty usage snapshot.
    pub fn is_empty(self) -> bool {
        self.usage.is_empty()
    }

    /// Total prompt tokens, re-totalizing disjoint Anthropic/Bedrock cache fields.
    pub fn prompt_tokens(self) -> Option<u64> {
        for key in [
            "prompt_tokens",
            "input_tokens",
            "promptTokenCount",
            "inputTokens",
            "input_token_count",
        ] {
            let Some(value) = self.value(key) else {
                continue;
            };
            let value = value.as_u64()?;
            if matches!(key, "input_tokens" | "inputTokens")
                && DISJOINT_CACHE_KEYS
                    .iter()
                    .any(|cache_key| self.value(cache_key).is_some())
            {
                let mut total = value;
                for cache_key in DISJOINT_CACHE_KEYS {
                    // An absent or JSON-`null` count (the Anthropic SDK types both
                    // cache fields as `Optional[int] = None`) contributes nothing;
                    // a present non-`u64` count makes the total unknowable.
                    let Some(cache_value) = self.value(cache_key).filter(|value| !value.is_null())
                    else {
                        continue;
                    };
                    total = total.saturating_add(cache_value.as_u64()?);
                }
                return Some(total);
            }
            return Some(value);
        }
        None
    }

    /// Raw uncached input remainder for disjoint-accounting providers.
    pub fn prompt_uncached_tokens(self) -> Option<u64> {
        for key in [
            "prompt_tokens",
            "input_tokens",
            "promptTokenCount",
            "inputTokens",
            "input_token_count",
        ] {
            if self.value(key).is_none() {
                continue;
            }
            if matches!(key, "input_tokens" | "inputTokens")
                && DISJOINT_CACHE_KEYS
                    .iter()
                    .any(|cache_key| self.value(cache_key).is_some())
            {
                return self.value(key).and_then(Value::as_u64);
            }
            return None;
        }
        None
    }

    /// Completion/output token count.
    pub fn completion_tokens(self) -> Option<u64> {
        self.first_u64(&[
            "completion_tokens",
            "output_tokens",
            "candidatesTokenCount",
            "outputTokens",
            "generated_token_count",
        ])
    }

    /// Provider-reported total token count, when explicitly present.
    pub fn total_tokens(self) -> Option<u64> {
        self.first_u64(&["total_tokens", "totalTokenCount", "totalTokens"])
    }

    /// Cached prompt tokens read from a prior prefix.
    pub fn prompt_cache_read_tokens(self) -> Option<u64> {
        self.first_nested_u64(
            &["prompt_tokens_details", "input_tokens_details"],
            "cached_tokens",
        )
        .or_else(|| {
            self.first_u64(&[
                "cache_read_input_tokens",
                "prompt_cache_hit_tokens",
                "cachedContentTokenCount",
                "cacheReadInputTokens",
                "cached_tokens",
            ])
        })
    }

    /// Provider-reported prompt cache writes, preferring nested detail aliases.
    ///
    /// A present nested write field is authoritative, including zero or an
    /// unavailable null/malformed value; it must not fall back to another alias.
    pub fn prompt_cache_write_tokens(self) -> Option<u64> {
        for details_key in ["prompt_tokens_details", "input_tokens_details"] {
            let Some(details) = self.value(details_key).and_then(Value::as_object) else {
                continue;
            };
            for key in ["cache_write_tokens", "created_cache_tokens"] {
                if let Some(value) = details.get(key) {
                    return value.as_u64();
                }
            }
        }
        self.first_u64(&["cache_creation_input_tokens", "cacheWriteInputTokens"])
    }

    /// Explicit prompt cache-miss count.
    pub fn prompt_cache_miss_tokens(self) -> Option<u64> {
        self.first_u64(&["prompt_cache_miss_tokens"])
    }

    /// Provider-reported reasoning token count.
    pub fn reasoning_tokens(self) -> Option<u64> {
        self.first_nested_u64(
            &["completion_tokens_details", "output_tokens_details"],
            "reasoning_tokens",
        )
        .or_else(|| self.first_u64(&["thoughtsTokenCount"]))
    }

    /// Audio-token count attributed to the prompt.
    pub fn prompt_audio_tokens(self) -> Option<u64> {
        self.first_nested_u64(
            &["prompt_tokens_details", "input_tokens_details"],
            "audio_tokens",
        )
    }

    /// Audio-token count attributed to model output.
    pub fn completion_audio_tokens(self) -> Option<u64> {
        self.first_nested_u64(
            &["completion_tokens_details", "output_tokens_details"],
            "audio_tokens",
        )
    }

    /// Accepted predicted-output tokens reported by OpenAI-compatible APIs.
    pub fn accepted_prediction_tokens(self) -> Option<u64> {
        self.first_nested_u64(
            &["completion_tokens_details", "output_tokens_details"],
            "accepted_prediction_tokens",
        )
    }

    /// Rejected predicted-output tokens reported by OpenAI-compatible APIs.
    pub fn rejected_prediction_tokens(self) -> Option<u64> {
        self.first_nested_u64(
            &["completion_tokens_details", "output_tokens_details"],
            "rejected_prediction_tokens",
        )
    }

    /// Gemini tool-definition tokens reported separately from prompt content.
    pub fn tool_use_prompt_tokens(self) -> Option<u64> {
        self.first_u64(&["toolUsePromptTokenCount"])
    }

    /// Mistral prompt-audio duration in seconds, distinct from audio tokens.
    pub fn prompt_audio_seconds(self) -> Option<f64> {
        self.first_value(&["prompt_audio_seconds"])
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
    }

    fn first_u64(self, keys: &[&str]) -> Option<u64> {
        keys.iter()
            .find_map(|key| self.value(key).map(Value::as_u64))
            .flatten()
    }

    fn first_value(self, keys: &[&str]) -> Option<&'a Value> {
        keys.iter().find_map(|key| self.value(key))
    }

    fn first_nested_u64(self, detail_keys: &[&str], field: &str) -> Option<u64> {
        detail_keys
            .iter()
            .find_map(|key| {
                self.value(key)
                    .and_then(Value::as_object)
                    .and_then(|details| details.get(field).map(Value::as_u64))
            })
            .flatten()
    }

    fn value(self, key: &str) -> Option<&'a Value> {
        self.usage
            .get(key)
            .or_else(|| nested_object(self.usage, "usageMetadata")?.get(key))
            .or_else(|| {
                let meta = nested_object(self.usage, "meta")?;
                nested_object(meta, "tokens")
                    .and_then(|tokens| tokens.get(key))
                    .or_else(|| (key == "cached_tokens").then(|| meta.get(key)).flatten())
            })
            .or_else(|| nested_object(self.usage, "tokens")?.get(key))
    }
}

const DISJOINT_CACHE_KEYS: &[&str] = &[
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "cacheReadInputTokens",
    "cacheWriteInputTokens",
];

fn nested_object<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Map<String, Value>> {
    object.get(key).and_then(Value::as_object)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nested_cache_write_aliases_preserve_zero_without_retotaling_input() {
        for details in ["prompt_tokens_details", "input_tokens_details"] {
            for alias in ["cache_write_tokens", "created_cache_tokens"] {
                for count in [0, 7] {
                    let mut value = json!({"input_tokens": 100});
                    value[details] = json!({});
                    value[details][alias] = json!(count);
                    let usage = UsageView::from_value(&value).unwrap();
                    assert_eq!(usage.prompt_cache_write_tokens(), Some(count), "{value}");
                    assert_eq!(
                        usage.prompt_tokens(),
                        Some(100),
                        "nested writes are a subset: {value}"
                    );
                }
            }
        }
    }

    #[test]
    fn nested_cache_write_aliases_follow_detail_then_field_precedence() {
        let cases = [
            (
                json!({"prompt_tokens_details":{"cache_write_tokens":0,"created_cache_tokens":7},"input_tokens_details":{"cache_write_tokens":11},"cache_creation_input_tokens":13}),
                0,
            ),
            (
                json!({"prompt_tokens_details":{"created_cache_tokens":7},"input_tokens_details":{"cache_write_tokens":11},"cache_creation_input_tokens":13}),
                7,
            ),
            (
                json!({"prompt_tokens_details":{"cached_tokens":3},"input_tokens_details":{"created_cache_tokens":11},"cache_creation_input_tokens":13}),
                11,
            ),
            (
                json!({"prompt_tokens_details":"not an object","cache_creation_input_tokens":13}),
                13,
            ),
        ];
        for (value, expected) in cases {
            assert_eq!(
                UsageView::from_value(&value)
                    .unwrap()
                    .prompt_cache_write_tokens(),
                Some(expected),
                "{value}"
            );
        }
    }

    #[test]
    fn present_invalid_nested_cache_write_does_not_fall_back() {
        for invalid in [
            Value::Null,
            json!(true),
            json!(false),
            json!(-1),
            json!(3.0),
            json!("3"),
            json!([]),
            json!({}),
        ] {
            let value = json!({
                "prompt_tokens_details":{"cache_write_tokens":invalid,"created_cache_tokens":7},
                "input_tokens_details":{"cache_write_tokens":11},
                "cache_creation_input_tokens":13,
                "cacheWriteInputTokens":17
            });
            assert_eq!(
                UsageView::from_value(&value)
                    .unwrap()
                    .prompt_cache_write_tokens(),
                None,
                "{value}"
            );
        }
    }

    #[test]
    fn anthropic_cache_accounting_is_disjoint() {
        let value = json!({
            "input_tokens": 25,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 3,
            "output_tokens": 15
        });
        let usage = UsageView::from_value(&value).unwrap();
        assert_eq!(usage.prompt_tokens(), Some(35));
        assert_eq!(usage.prompt_uncached_tokens(), Some(25));
        assert_eq!(usage.prompt_cache_read_tokens(), Some(7));
        assert_eq!(usage.prompt_cache_write_tokens(), Some(3));
        assert_eq!(usage.completion_tokens(), Some(15));
    }

    #[test]
    fn malformed_disjoint_cache_count_withholds_prompt_total() {
        let value = json!({
            "input_tokens": 25,
            "cache_read_input_tokens": "7",
            "output_tokens": 15
        });
        let usage = UsageView::from_value(&value).unwrap();
        assert_eq!(usage.prompt_tokens(), None);
        assert_eq!(usage.prompt_uncached_tokens(), Some(25));
        assert_eq!(usage.prompt_cache_read_tokens(), None);
    }

    #[test]
    fn malformed_cache_write_count_withholds_total_beside_a_valid_read_count() {
        let anthropic = json!({
            "input_tokens": 25,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 3.5
        });
        let bedrock = json!({
            "inputTokens": 25,
            "cacheReadInputTokens": 7,
            "cacheWriteInputTokens": "3"
        });
        for value in [&anthropic, &bedrock] {
            let usage = UsageView::from_value(value).unwrap();
            assert_eq!(usage.prompt_tokens(), None, "{value}");
            assert_eq!(usage.prompt_uncached_tokens(), Some(25), "{value}");
            assert_eq!(usage.prompt_cache_read_tokens(), Some(7), "{value}");
        }
    }

    #[test]
    fn null_disjoint_cache_count_is_absent_not_malformed() {
        let only_null = json!({
            "input_tokens": 25,
            "cache_creation_input_tokens": null
        });
        let usage = UsageView::from_value(&only_null).unwrap();
        assert_eq!(usage.prompt_tokens(), Some(25));

        let valid_read_null_write = json!({
            "input_tokens": 25,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": null
        });
        let usage = UsageView::from_value(&valid_read_null_write).unwrap();
        assert_eq!(usage.prompt_tokens(), Some(32));
        assert_eq!(usage.prompt_cache_read_tokens(), Some(7));

        let bedrock = json!({
            "inputTokens": 25,
            "cacheReadInputTokens": 7,
            "cacheWriteInputTokens": null
        });
        let usage = UsageView::from_value(&bedrock).unwrap();
        assert_eq!(usage.prompt_tokens(), Some(32));
    }

    #[test]
    fn subset_cache_accounting_is_not_double_counted() {
        let value = json!({
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 40}
        });
        let usage = UsageView::from_value(&value).unwrap();
        assert_eq!(usage.prompt_tokens(), Some(100));
        assert_eq!(usage.prompt_uncached_tokens(), None);
        assert_eq!(usage.prompt_cache_read_tokens(), Some(40));
    }

    #[test]
    fn synonym_lookup_stops_at_the_first_present_key() {
        let value = json!({
            "completion_tokens": null,
            "output_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": null},
            "input_tokens_details": {"cached_tokens": 7}
        });
        let usage = UsageView::from_value(&value).unwrap();
        assert_eq!(usage.completion_tokens(), None);
        assert_eq!(usage.prompt_cache_read_tokens(), None);
    }

    #[test]
    fn extended_usage_fields_preserve_zero_and_detail_precedence() {
        let value = json!({
            "prompt_tokens_details": {"audio_tokens": 0},
            "input_tokens_details": {"audio_tokens": 99},
            "completion_tokens_details": {
                "audio_tokens": 20,
                "accepted_prediction_tokens": 0,
                "rejected_prediction_tokens": 5
            },
            "toolUsePromptTokenCount": 30,
            "prompt_audio_seconds": 12
        });
        let usage = UsageView::from_value(&value).unwrap();
        assert_eq!(usage.prompt_audio_tokens(), Some(0));
        assert_eq!(usage.completion_audio_tokens(), Some(20));
        assert_eq!(usage.accepted_prediction_tokens(), Some(0));
        assert_eq!(usage.rejected_prediction_tokens(), Some(5));
        assert_eq!(usage.tool_use_prompt_tokens(), Some(30));
        assert_eq!(usage.prompt_audio_seconds(), Some(12.0));
    }

    #[test]
    fn gemini_and_cohere_envelopes_are_read_without_materializing_a_copy() {
        let value = json!({
            "usageMetadata": {
                "promptTokenCount": 10,
                "toolUsePromptTokenCount": 30
            },
            "meta": {
                "tokens": {"output_tokens": 52},
                "cached_tokens": 25
            }
        });
        let usage = UsageView::from_value(&value).unwrap();
        assert_eq!(usage.prompt_tokens(), Some(10));
        assert_eq!(usage.completion_tokens(), Some(52));
        assert_eq!(usage.prompt_cache_read_tokens(), Some(25));
        assert_eq!(usage.tool_use_prompt_tokens(), Some(30));

        let top_level_wins = json!({
            "promptTokenCount": 999,
            "usageMetadata": {"promptTokenCount": 10}
        });
        assert_eq!(
            UsageView::from_value(&top_level_wins)
                .unwrap()
                .prompt_tokens(),
            Some(999)
        );
    }

    #[test]
    fn prompt_audio_seconds_rejects_non_numeric_sentinels() {
        for value in [json!({}), json!([]), json!("12.5"), Value::Null] {
            let usage_value = json!({"prompt_audio_seconds": value});
            let usage = UsageView::from_value(&usage_value).unwrap();
            assert_eq!(usage.prompt_audio_seconds(), None);
        }
    }
}
