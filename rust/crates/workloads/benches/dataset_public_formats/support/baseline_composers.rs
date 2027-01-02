// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation-heavy reference composers for same-process interleaved A/B.
//!
//! The reference covers `accuracy`, `sharegpt`, `mt_bench`, `mmvu` and their
//! private helpers. Every measured iteration checks that reference and
//! production output have the same checksum, so a divergent reference
//! fails instead of reporting a misleading allocation delta.
//!
//! `media_content` supports only the string references used by the fixtures;
//! encoded bytes and audio arrays are asserted unreachable. Pairing rules
//! match production on both legs: member filtering, case-sensitive `from`,
//! case-insensitive `role` and the HF empty-ShareGPT fallback are shared
//! correctness requirements, not measured allocation differences.

use aiperf_core::endpoints::extract_payload;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};
use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::loader::RawRow;
use aiperf_workloads::dataset::loaders::compose::{
    ComposeConfig, SessionIdGenerator, TurnFinalizer,
};
use aiperf_workloads::dataset::model::{
    AccuracyAssociation, ContentGroup, Conversation, CorrelationId, SessionId, Turn,
};
use bytes::Bytes;
use serde_json::{Map, Value};
use smallvec::{SmallVec, smallvec};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// `support.rs` helpers, retaining the baseline allocation strategy.
// ---------------------------------------------------------------------------

fn require_object<'a>(
    value: &'a Value,
    origin: &impl std::fmt::Display,
) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| DatasetError::Validation(format!("{origin}: dataset row must be an object")))
}

fn required_string<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    origin: &impl std::fmt::Display,
) -> Result<&'a str> {
    object
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: {field} must be a non-empty string"))
        })
}

fn string_option(config: &ComposeConfig, key: &str) -> Option<String> {
    config
        .format_options
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn usize_option(config: &ComposeConfig, key: &str, default: usize) -> Result<usize> {
    config
        .format_options
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    DatasetError::Validation(format!("format option {key} must be usize"))
                })
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn validate_message_values(messages: &[Value], origin: &impl std::fmt::Display) -> Result<()> {
    if messages.is_empty()
        || messages.iter().any(|message| {
            !message.is_object() || !message.get("role").is_some_and(Value::is_string)
        })
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: messages must be non-empty objects with roles"
        )));
    }
    Ok(())
}

fn extracted_token_count(value: &Value, tokenizer: &dyn TextTokenizer) -> Result<u64> {
    let extracted = extract_payload(value);
    extracted
        .texts
        .into_iter()
        .try_fold(extracted.pretokenised_token_count, |count, text| {
            count
                .checked_add(tokenizer.encode(&text)?.len() as u64)
                .ok_or_else(|| DatasetError::Validation("input token overflow".into()))
        })
}

fn trimmed_value_text(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => {
            let trimmed = text.trim();
            Ok(if trimmed.len() == text.len() {
                text.clone()
            } else {
                trimmed.to_owned()
            })
        }
        Value::Null => Ok(String::new()),
        value => {
            let serialized = serde_json::to_string(value)?;
            let trimmed = serialized.trim();
            Ok(if trimmed.len() == serialized.len() {
                serialized
            } else {
                trimmed.to_owned()
            })
        }
    }
}

struct TokenBudget {
    min_length: usize,
    max_prompt: usize,
    max_total: usize,
}

impl TokenBudget {
    fn from_config(config: &ComposeConfig) -> Result<Self> {
        Ok(Self {
            min_length: usize_option(config, "min_sequence_tokens", 4)?,
            max_prompt: usize_option(config, "max_prompt_tokens", 1024)?,
            max_total: usize_option(config, "max_total_tokens", 2048)?,
        })
    }

    fn prompt_ok(&self, prompt_len: usize) -> bool {
        prompt_len >= self.min_length && prompt_len <= self.max_prompt
    }

    fn total_ok(&self, prompt_len: usize, output_len: usize) -> bool {
        prompt_len + output_len <= self.max_total
    }

    fn pair_ok(&self, prompt_len: usize, completion_len: usize, skip_min_output: bool) -> bool {
        self.prompt_ok(prompt_len)
            && (skip_min_output || completion_len >= self.min_length)
            && self.total_ok(prompt_len, completion_len)
    }
}

fn sharegpt_pairs(messages: &[Value]) -> Vec<(String, String)> {
    let messages = messages
        .iter()
        .filter_map(Value::as_object)
        .collect::<Vec<_>>();
    if messages.len() < 2 {
        return Vec::new();
    }
    let uses_roles = messages.iter().any(|message| is_sharegpt_member(message));
    if !uses_roles {
        return match (
            messages[0].get("value").and_then(Value::as_str),
            messages[1].get("value").and_then(Value::as_str),
        ) {
            (Some(prompt), Some(completion)) if !prompt.is_empty() && !completion.is_empty() => {
                vec![(prompt.to_string(), completion.to_string())]
            }
            _ => Vec::new(),
        };
    }
    adjacent_pairs(
        &messages,
        "from",
        "human",
        "gpt",
        |message| raw_message_text(message, "value"),
        is_sharegpt_member,
        |role, expected| role == expected,
    )
}

fn is_sharegpt_member(message: &Map<String, Value>) -> bool {
    matches!(
        message.get("from").and_then(Value::as_str),
        Some("human" | "gpt")
    )
}

fn adjacent_pairs(
    messages: &[&Map<String, Value>],
    role_key: &str,
    prompt_role: &str,
    completion_role: &str,
    text: impl Fn(&Map<String, Value>) -> Option<String>,
    keep: impl Fn(&Map<String, Value>) -> bool,
    role_matches: impl Fn(&str, &str) -> bool,
) -> Vec<(String, String)> {
    let messages = messages
        .iter()
        .copied()
        .filter(|message| keep(message))
        .collect::<Vec<_>>();
    let mut pairs = Vec::new();
    let mut index = 0;
    while index + 1 < messages.len() {
        let first = messages[index];
        let second = messages[index + 1];
        if first
            .get(role_key)
            .and_then(Value::as_str)
            .is_some_and(|role| role_matches(role, prompt_role))
            && second
                .get(role_key)
                .and_then(Value::as_str)
                .is_some_and(|role| role_matches(role, completion_role))
            && let (Some(prompt), Some(completion)) = (text(first), text(second))
        {
            pairs.push((prompt, completion));
            index += 2;
        } else {
            index += 1;
        }
    }
    pairs
}

fn raw_message_text(message: &Map<String, Value>, content_key: &str) -> Option<String> {
    message
        .get(content_key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn message_text(message: &Map<String, Value>, content_key: &str) -> Option<String> {
    let text = message.get(content_key).and_then(Value::as_str)?;
    if !text.contains("<image>") {
        let trimmed = text.trim();
        return (!trimmed.is_empty()).then(|| {
            if trimmed.len() == text.len() {
                text.to_owned()
            } else {
                trimmed.to_owned()
            }
        });
    }
    let replaced = text.replace("<image>", "");
    let trimmed = replaced.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn compose_prompt_lists(
    rows: Vec<RawRow>,
    field: &str,
    multi_turn: bool,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    use rayon::prelude::*;

    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::with_capacity(rows.len());

    let prepared_rows: Vec<Vec<(String, Vec<u32>)>> = rows
        .par_iter()
        .map(|row| -> Result<Vec<(String, Vec<u32>)>> {
            let Some(turns) = row.value.get(field).and_then(Value::as_array) else {
                return Ok(Vec::new());
            };
            let selected = if multi_turn {
                turns.as_slice()
            } else {
                &turns[..turns.len().min(1)]
            };
            let mut prepared = Vec::new();
            for value in selected {
                let text = trimmed_value_text(value)?;
                if text.is_empty() {
                    continue;
                }
                let tokens = tokenizer.encode(&text)?;
                prepared.push((text, tokens));
            }
            Ok(prepared)
        })
        .collect::<Result<Vec<_>>>()?;

    for prepared in prepared_rows {
        if prepared.is_empty() {
            continue;
        }
        let mut conversation = Conversation::new(session_ids.next_id());

        for (text, tokens) in prepared {
            let input_tokens = Some(tokens.len() as u64);
            let handle = segments.intern_text(
                "user",
                Bytes::from(text),
                u32::try_from(tokens.len())
                    .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?,
            )?;

            let mut turn = Turn {
                input_tokens,
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![handle],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            conversation.turns.push(turn);
        }
        if !conversation.turns.is_empty() {
            conversations.push(conversation);
        }
    }
    Ok(conversations)
}

#[derive(Clone)]
struct AuthoredMedia {
    kind: MediaKind,
    name: String,
    contents: Vec<String>,
}

fn compose_media_turn(
    groups: Vec<AuthoredMedia>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    finalizer: &mut TurnFinalizer<'_>,
    max_tokens: Option<u32>,
    precomputed_text_tokens: Option<u32>,
) -> Result<Turn> {
    let mut turn = Turn {
        max_tokens,
        ..Turn::default()
    };
    let mut precomputed_text_tokens = precomputed_text_tokens;

    for group in groups {
        let mut handles = SmallVec::new();
        for content in group.contents {
            let handle = if group.kind == MediaKind::Text {
                let token_count = match precomputed_text_tokens.take() {
                    Some(tokens) => tokens,
                    None => u32::try_from(tokenizer.encode(&content)?.len()).map_err(|_| {
                        DatasetError::Validation("text token count exceeds u32".into())
                    })?,
                };
                turn.input_tokens = Some(
                    turn.input_tokens
                        .unwrap_or(0)
                        .checked_add(u64::from(token_count))
                        .ok_or_else(|| DatasetError::Validation("input token overflow".into()))?,
                );
                segments.intern_text("user", Bytes::from(content), token_count)?
            } else {
                let resolved = config.media_resolver.resolve(group.kind, &content)?;
                segments.intern_media(group.kind, resolved)?
            };

            handles.push(handle);
        }
        if !handles.is_empty() {
            turn.content.push(ContentGroup {
                kind: group.kind,
                name: group.name.into(),
                handles,
                uuids: SmallVec::new(),
                intentional_empty: false,
            });
        }
    }
    finalizer.finalize_turn(&mut turn)?;
    Ok(turn)
}

fn media_from_value(value: Option<&Value>, kind: MediaKind) -> Result<Vec<AuthoredMedia>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .map_or_else(|| vec![value], |values| values.iter().collect());
    let contents = items
        .into_iter()
        .map(|value| media_content(value, kind))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    Ok((!contents.is_empty())
        .then_some(AuthoredMedia {
            kind,
            name: String::new(),
            contents,
        })
        .into_iter()
        .collect())
}

/// String/URL media-content reference. The A/B fixtures contain no
/// encoded media; byte and audio-array branches are asserted unreachable.
fn media_content(value: &Value, _kind: MediaKind) -> Result<Option<String>> {
    match value {
        Value::String(value) if !value.is_empty() => Ok(Some(value.clone())),
        Value::Object(object) => {
            assert!(
                object.get("bytes").is_none() && object.get("array").is_none(),
                "the A/B fixture carries no encoded media; the baseline copy covers only \
                 string/URL references"
            );
            Ok(object
                .get("src")
                .or_else(|| object.get("url"))
                .or_else(|| object.get("path"))
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_string))
        }
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// The four composer bodies, verbatim.
// ---------------------------------------------------------------------------

pub(super) fn compose_accuracy(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    use rayon::prelude::*;

    if rows.is_empty() {
        return Err(DatasetError::Validation(
            "accuracy benchmark returned zero problems".into(),
        ));
    }
    let system_prompt = string_option(config, "accuracy_system_prompt");
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::with_capacity(rows.len());

    struct Prepared {
        message_wire: Bytes,
        prompt_text: String,
        prompt_tokens: Vec<u32>,
        input_tokens: u64,
        generation_size: u32,
    }
    let prepared: Vec<Prepared> = rows
        .par_iter()
        .map(|row| -> Result<Prepared> {
            let object = require_object(&row.value, &row.origin)?;
            let prompt = required_string(object, "prompt", &row.origin)?;
            let mut messages = object
                .get("raw_messages")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([{"role":"user","content":prompt}]));
            let messages_array = messages.as_array_mut().ok_or_else(|| {
                DatasetError::Validation(format!("{}: raw_messages must be an array", row.origin))
            })?;
            if let Some(system) = &system_prompt {
                messages_array.insert(0, serde_json::json!({"role":"system","content":system}));
            }
            validate_message_values(messages_array, &row.origin)?;
            let message_wire = Bytes::from(serde_json::to_vec(&messages)?);
            let prompt_text = system_prompt.as_ref().map_or_else(
                || prompt.to_string(),
                |system| format!("{system}\n\n{prompt}"),
            );
            let prompt_tokens = tokenizer.encode(&prompt_text)?;
            let body = serde_json::json!({"messages": messages});
            let input_tokens = extracted_token_count(&body, tokenizer)?;
            let generation_size = object
                .get("metadata")
                .and_then(Value::as_object)
                .and_then(|metadata| metadata.get("generation_size"))
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .or_else(|| {
                    object
                        .get("generation_size")
                        .and_then(Value::as_u64)
                        .and_then(|value| u32::try_from(value).ok())
                })
                .unwrap_or(100);
            if generation_size == 0 {
                return Err(DatasetError::Validation(format!(
                    "{}: generation_size must be positive",
                    row.origin
                )));
            }
            Ok(Prepared {
                message_wire,
                prompt_text,
                prompt_tokens,
                input_tokens,
                generation_size,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    for (row, prepared) in rows.into_iter().zip(prepared) {
        let object = require_object(&row.value, &row.origin)?;
        let task = required_string(object, "task", &row.origin)?;
        let session_id = object
            .get("session_id")
            .and_then(Value::as_str)
            .map(SessionId::from)
            .unwrap_or_else(|| session_ids.next_id());
        let correlation_id = object
            .get("correlation_id")
            .and_then(Value::as_str)
            .map(CorrelationId::from)
            .unwrap_or_else(|| CorrelationId::from(session_id.as_str()));
        let raw_messages = segments.intern_raw(prepared.message_wire)?;
        let text = segments.intern_text(
            "user",
            Bytes::from(prepared.prompt_text),
            u32::try_from(prepared.prompt_tokens.len())
                .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?,
        )?;
        let extra_body = object
            .get("extra_body")
            .map(|value| {
                if !value.is_object() {
                    return Err(DatasetError::Validation(format!(
                        "{}: extra_body must be an object",
                        row.origin
                    )));
                }
                segments
                    .intern_raw(Bytes::from(serde_json::to_vec(value)?))
                    .map_err(DatasetError::from)
            })
            .transpose()?;
        let input_tokens = Some(prepared.input_tokens);
        let generation_size = prepared.generation_size;
        let mut turn = Turn {
            role: Some("user".into()),
            max_tokens: Some(generation_size),
            input_tokens,
            raw_messages: Some(raw_messages),
            extra_body,
            content: smallvec![ContentGroup {
                kind: MediaKind::Text,
                name: "".into(),
                handles: smallvec![text],
                uuids: smallvec![],
                intentional_empty: false,
            }],
            ..Turn::default()
        };
        finalizer.finalize_turn(&mut turn)?;
        let mut conversation = Conversation::new(session_id);
        conversation.turns.push(turn);
        conversation.accuracy = Some(AccuracyAssociation {
            correlation_id,
            // `Arc::from(&str)` performs one allocation per problem for the
            // shared-handle field, preserving the reference leg's allocation scope.
            task: Arc::from(task),
        });
        conversations.push(conversation);
    }
    Ok(conversations)
}

pub(super) fn compose_sharegpt(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    use aiperf_core::model::exchange::TokenizerError;

    const SHAREGPT_TOKENIZER_BATCH_SIZE: usize = 4096;
    type ExtractedShareGptRows = Vec<Option<Vec<(String, String)>>>;
    type PreparedShareGptPair = (String, Vec<u32>, u32);
    type PreparedShareGptRows = Vec<Option<Vec<PreparedShareGptPair>>>;

    let budget = TokenBudget::from_config(config)?;
    let skip_min_output = config.output_length_distribution.is_some();
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::new();

    let extracted_rows: ExtractedShareGptRows = rows
        .iter()
        .map(|row| {
            let messages = row.value.get("conversations")?.as_array()?;
            let pairs = sharegpt_pairs(messages);
            (!pairs.is_empty()).then_some(pairs)
        })
        .collect();
    let texts = extracted_rows
        .iter()
        .flatten()
        .flat_map(|pairs| pairs.iter())
        .flat_map(|(prompt, completion)| [prompt.as_str(), completion.as_str()])
        .collect::<Vec<_>>();
    let expected = texts.len();
    let mut encoded = Vec::with_capacity(expected);
    for chunk in texts.chunks(SHAREGPT_TOKENIZER_BATCH_SIZE) {
        encoded.extend(tokenizer.encode_batch(chunk)?);
    }
    let actual = encoded.len();
    if actual != expected {
        return Err(TokenizerError::Encode(format!(
            "ShareGPT batch encoding result count mismatch: expected {expected}, actual {actual}"
        ))
        .into());
    }

    let mut encoded = encoded.into_iter();
    let mut prepared_rows: PreparedShareGptRows = Vec::with_capacity(extracted_rows.len());
    for pairs in extracted_rows {
        let Some(pairs) = pairs else {
            prepared_rows.push(None);
            continue;
        };
        let mut prepared = Vec::with_capacity(pairs.len());
        let mut is_valid = true;
        for (prompt, _completion) in pairs {
            let prompt_tokens = encoded.next().ok_or_else(|| {
                DatasetError::Tokenizer(
                    "ShareGPT batch encoding ended during checked reconstruction".into(),
                )
            })?;
            let completion_tokens = encoded.next().ok_or_else(|| {
                DatasetError::Tokenizer(
                    "ShareGPT batch encoding ended during checked reconstruction".into(),
                )
            })?;
            if !is_valid {
                continue;
            }
            if !budget.pair_ok(
                prompt_tokens.len(),
                completion_tokens.len(),
                skip_min_output,
            ) {
                is_valid = false;
                continue;
            }
            let completion_tokens = u32::try_from(completion_tokens.len()).map_err(|_| {
                DatasetError::Validation(
                    "ShareGPT completion length exceeds the u32 request limit".into(),
                )
            })?;
            prepared.push((prompt, prompt_tokens, completion_tokens));
        }
        prepared_rows.push(is_valid.then_some(prepared));
    }

    for prepared in prepared_rows.into_iter().flatten() {
        let mut conversation = Conversation::new(session_ids.next_id());

        for (prompt, tokens, output_tokens) in prepared {
            let input_tokens = Some(tokens.len() as u64);
            let handle = segments.intern_text(
                "user",
                Bytes::from(prompt),
                u32::try_from(tokens.len())
                    .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?,
            )?;

            let mut turn = Turn {
                max_tokens: Some(output_tokens.max(1)),
                input_tokens,
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![handle],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            conversation.turns.push(turn);
        }
        conversations.push(conversation);
    }
    Ok(conversations)
}

pub(super) fn compose_mt_bench(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    if let Some(first) = rows.first() {
        let object = require_object(&first.value, &first.origin)?;
        if !object.contains_key("prompt") {
            return Err(DatasetError::Validation(format!(
                "{}: MT-Bench prompt column is missing; available columns: {}",
                first.origin,
                object.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
    }
    compose_prompt_lists(
        rows,
        "prompt",
        true,
        config,
        tokenizer,
        segments,
        session_ids,
    )
}

pub(super) fn compose_mmvu(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    let video_column = string_option(config, "video_column").unwrap_or_else(|| "video".into());
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::new();
    for row in rows {
        let object = require_object(&row.value, &row.origin)?;
        let question = object
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let mut prompt = String::new();
        prompt.push_str(question);
        if let Some(choices) = object.get("choices").and_then(Value::as_object) {
            for (key, value) in choices {
                let Some(value) = value.as_str().filter(|value| !value.is_empty()) else {
                    continue;
                };
                if !prompt.is_empty() {
                    prompt.push(' ');
                }
                prompt.push_str(key);
                prompt.push('.');
                prompt.push_str(value);
            }
        }
        if prompt.is_empty() {
            continue;
        }
        let videos = media_from_value(object.get(&video_column), MediaKind::Video)?;
        if videos.is_empty() {
            continue;
        }
        let mut groups = vec![AuthoredMedia {
            kind: MediaKind::Text,
            name: String::new(),
            contents: vec![prompt],
        }];
        groups.extend(videos);
        let mut conversation = Conversation::new(session_ids.next_id());
        conversation.turns.push(compose_media_turn(
            groups,
            config,
            tokenizer,
            segments,
            &mut finalizer,
            None,
            None,
        )?);
        conversations.push(conversation);
    }
    Ok(conversations)
}

// Reference bodies for `hf_instruction_response`, `hf_conversation`
// and `spec_bench` in the interleaved same-process A/B. Helpers above
// are shared by both legs; only these composers and their private
// helpers provide the allocation-heavy reference algorithms.

fn bool_option(config: &ComposeConfig, key: &str, default: bool) -> Result<bool> {
    config
        .format_options
        .get(key)
        .map(|value| {
            value.as_bool().ok_or_else(|| {
                DatasetError::Validation(format!("format option {key} must be boolean"))
            })
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn value_text(value: &Value) -> Result<String> {
    match value {
        Value::String(value) => Ok(value.clone()),
        Value::Null => Ok(String::new()),
        value => serde_json::to_string(value).map_err(DatasetError::from),
    }
}

fn format_template(
    template: &str,
    values: &Map<String, Value>,
    origin: &impl std::fmt::Display,
) -> Result<String> {
    let mut output = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        output.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            DatasetError::Validation(format!("{origin}: unmatched '{{' in prompt_template"))
        })?;
        let key = &after[..close];
        if key.is_empty() || key.contains(['{', '}']) {
            return Err(DatasetError::Validation(format!(
                "{origin}: invalid prompt_template field {key:?}"
            )));
        }
        let value = values.get(key).ok_or_else(|| {
            DatasetError::Validation(format!(
                "{origin}: prompt_template references missing column {key:?}"
            ))
        })?;
        output.push_str(&value_text(value)?);
        rest = &after[close + 1..];
    }
    if rest.contains('}') {
        return Err(DatasetError::Validation(format!(
            "{origin}: unmatched '}}' in prompt_template"
        )));
    }
    output.push_str(rest);
    Ok(output)
}

fn normalize_hf_messages(messages: &[Value]) -> Vec<&Map<String, Value>> {
    messages
        .iter()
        .filter_map(|value| {
            let value = value
                .as_array()
                .and_then(|values| values.first())
                .unwrap_or(value);
            value.as_object().filter(|object| !object.is_empty())
        })
        .collect()
}

/// Reference first-user-message selection lowercases each scanned role
/// into a fresh `String`.
fn first_user_message(messages: &[&Map<String, Value>], content_key: &str) -> Option<String> {
    messages
        .iter()
        .find(|message| {
            matches!(
                message
                    .get("role")
                    .or_else(|| message.get("from"))
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("user" | "human")
            )
        })
        .or_else(|| messages.first())
        .and_then(|message| message_text(message, content_key))
}

fn hf_message_pairs(messages: &[&Map<String, Value>], content_key: &str) -> Vec<(String, String)> {
    let pairs = adjacent_pairs(
        messages,
        "from",
        "human",
        "gpt",
        |message| message_text(message, content_key),
        is_sharegpt_member,
        |role, expected| role == expected,
    );
    if !pairs.is_empty() {
        return pairs;
    }
    adjacent_pairs(
        messages,
        "role",
        "user",
        "assistant",
        |message| message_text(message, content_key),
        |message| {
            !message
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|role| role.eq_ignore_ascii_case("system"))
        },
        |role, expected| role.eq_ignore_ascii_case(expected),
    )
}

/// Allocation-heavy HF instruction composer reference.
pub(super) fn compose_hf_instruction(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    let prompt_column = string_option(config, "prompt_column")
        .ok_or_else(|| DatasetError::Validation("prompt_column is required".into()))?;
    let prompt_template = string_option(config, "prompt_template");
    let image_column = string_option(config, "image_column");
    let video_column = string_option(config, "video_column");
    let audio_column = string_option(config, "audio_column");
    if prompt_template.is_none()
        && let Some(first) = rows.first()
    {
        let object = require_object(&first.value, &first.origin)?;
        if !object.contains_key(&prompt_column) {
            return Err(DatasetError::Validation(format!(
                "{}: prompt column {prompt_column:?} is missing; available columns: {}",
                first.origin,
                object.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
    }
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::new();
    for row in rows {
        let object = require_object(&row.value, &row.origin)?;
        let prompt = match &prompt_template {
            Some(template) => format_template(template, object, &row.origin)?,
            None => object
                .get(&prompt_column)
                .filter(|value| !value.is_null())
                .map(value_text)
                .transpose()?
                .unwrap_or_default(),
        };
        if prompt.trim().is_empty() {
            continue;
        }
        let mut groups = vec![AuthoredMedia {
            kind: MediaKind::Text,
            name: String::new(),
            contents: vec![prompt],
        }];
        if let Some(column) = &image_column {
            groups.extend(media_from_value(object.get(column), MediaKind::Image)?);
        }
        if let Some(column) = &video_column {
            groups.extend(media_from_value(object.get(column), MediaKind::Video)?);
        }
        if let Some(column) = &audio_column {
            groups.extend(media_from_value(object.get(column), MediaKind::Audio)?);
        }
        let turn = compose_media_turn(
            groups,
            config,
            tokenizer,
            segments,
            &mut finalizer,
            None,
            None,
        )?;
        let mut conversation = Conversation::new(session_ids.next_id());
        conversation.turns.push(turn);
        conversations.push(conversation);
    }
    Ok(conversations)
}

type PreparedHfConversationPair = (String, Option<u32>);
type PreparedHfConversationRows = Vec<Option<Vec<PreparedHfConversationPair>>>;

/// HF conversation reference: the budget prepass encodes each prompt,
/// and turn composition encodes it again.
pub(super) fn compose_hf_conversation(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    use rayon::prelude::*;

    let column = string_option(config, "conversation_column")
        .ok_or_else(|| DatasetError::Validation("conversation_column is required".into()))?;
    let content_key =
        string_option(config, "message_content_key").unwrap_or_else(|| "content".into());
    let image_column = string_option(config, "image_column");
    let multi_turn = bool_option(config, "multi_turn", false)?;
    let budget = TokenBudget::from_config(config)?;
    let skip_min_output = config.output_length_distribution.is_some();
    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::new();

    let mut multi_turn_prompts: PreparedHfConversationRows = if multi_turn {
        rows.par_iter()
            .map(|row| -> Result<Option<Vec<PreparedHfConversationPair>>> {
                let Some(object) = row.value.as_object() else {
                    return Ok(None);
                };
                let Some(messages) = object.get(&column).and_then(Value::as_array) else {
                    return Ok(None);
                };
                let normalized = normalize_hf_messages(messages);
                let mut prepared = Vec::new();
                for (prompt, completion) in hf_message_pairs(&normalized, &content_key) {
                    let prompt_tokens = tokenizer.encode(&prompt)?.len();
                    let completion_tokens = tokenizer.encode(&completion)?.len();
                    if !budget.pair_ok(prompt_tokens, completion_tokens, skip_min_output) {
                        return Ok(None);
                    }
                    prepared.push((
                        prompt,
                        Some(u32::try_from(completion_tokens).map_err(|_| {
                            DatasetError::Validation(
                                "HF conversation completion length exceeds u32".into(),
                            )
                        })?),
                    ));
                }
                Ok(Some(prepared))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };

    for (row_index, row) in rows.into_iter().enumerate() {
        let object = require_object(&row.value, &row.origin)?;
        let Some(messages) = object.get(&column).and_then(Value::as_array) else {
            continue;
        };
        let prompts = if multi_turn {
            multi_turn_prompts[row_index].take().unwrap_or_default()
        } else {
            let normalized = normalize_hf_messages(messages);
            first_user_message(&normalized, &content_key)
                .into_iter()
                .map(|prompt| (prompt, None))
                .collect()
        };
        if prompts.is_empty() {
            continue;
        }
        let first_images = match &image_column {
            Some(column) => media_from_value(object.get(column), MediaKind::Image)?,
            None => Vec::new(),
        };
        let mut conversation = Conversation::new(session_ids.next_id());
        for (index, (prompt, max_tokens)) in prompts.into_iter().enumerate() {
            let mut groups = vec![AuthoredMedia {
                kind: MediaKind::Text,
                name: String::new(),
                contents: vec![prompt],
            }];
            if index == 0 {
                groups.extend(first_images.clone());
            }
            conversation.turns.push(compose_media_turn(
                groups,
                config,
                tokenizer,
                segments,
                &mut finalizer,
                max_tokens,
                None,
            )?);
        }
        conversations.push(conversation);
    }
    Ok(conversations)
}

/// Spec-Bench prompt-list reference preparation uses an owned `String`
/// per turn and grows its conversation vector by reallocation.
/// One row's prepared `(field, token ids)` pairs stay inline for the
/// common two-field case.
type PreparedRow = SmallVec<[(String, Vec<u32>); 2]>;

fn compose_prompt_lists_baseline(
    rows: Vec<RawRow>,
    field: &str,
    multi_turn: bool,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    use rayon::prelude::*;

    let mut finalizer = config.finalizer()?;
    let mut conversations = Vec::new();

    let prepared_rows: Vec<PreparedRow> = rows
        .par_iter()
        .map(|row| -> Result<PreparedRow> {
            let Some(turns) = row.value.get(field).and_then(Value::as_array) else {
                return Ok(SmallVec::new());
            };
            let selected = if multi_turn {
                turns.as_slice()
            } else {
                &turns[..turns.len().min(1)]
            };
            let mut prepared = SmallVec::new();
            for value in selected {
                let text = trimmed_value_text(value)?;
                if text.is_empty() {
                    continue;
                }
                let tokens = tokenizer.encode(&text)?;
                prepared.push((text, tokens));
            }
            Ok(prepared)
        })
        .collect::<Result<Vec<_>>>()?;

    for prepared in prepared_rows {
        if prepared.is_empty() {
            continue;
        }
        let mut conversation = Conversation::new(session_ids.next_id());
        for (text, tokens) in prepared {
            let input_tokens = Some(tokens.len() as u64);
            let handle = segments.intern_text(
                "user",
                Bytes::from(text),
                u32::try_from(tokens.len())
                    .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?,
            )?;
            let mut turn = Turn {
                input_tokens,
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![handle],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            conversation.turns.push(turn);
        }
        if !conversation.turns.is_empty() {
            conversations.push(conversation);
        }
    }
    Ok(conversations)
}

/// Allocation-heavy Spec-Bench composer reference.
pub(super) fn compose_spec_bench(
    rows: Vec<RawRow>,
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
    session_ids: &mut SessionIdGenerator,
) -> Result<Vec<Conversation>> {
    let multi_turn = bool_option(config, "multi_turn", false)?;
    compose_prompt_lists_baseline(
        rows,
        "turns",
        multi_turn,
        config,
        tokenizer,
        segments,
        session_ids,
    )
}
