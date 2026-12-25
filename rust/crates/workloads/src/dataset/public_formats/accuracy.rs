// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy dataset format implementation.

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::load_public_rows_capped;
use crate::dataset::loader::{DatasetLoader, DatasetProbe, LoadConfig, RawRow};
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::model::{
    AccuracyAssociation, ContentGroup, Conversation, CorrelationId, SessionId, Turn,
};
use crate::dataset::public_formats::support::{
    require_object, required_string, string_option, validate_message_values,
};

use aiperf_core::endpoints::extract_payload;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};
use async_trait::async_trait;
use bytes::Bytes;
use rayon::prelude::*;
use serde_json::Value;
use smallvec::{SmallVec, smallvec};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// Accuracy benchmark problem loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct AccuracyDatasetLoader;
/// Accuracy problem composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct AccuracyComposer;

#[async_trait]
impl DatasetLoader for AccuracyDatasetLoader {
    fn name(&self) -> &str {
        "accuracy"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .is_some_and(|value| value.get("prompt").is_some() && value.get("task").is_some())
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        load_public_rows_capped(config).await
    }
    // `load_public_rows` reads a local Parquet file through
    // `jsonl_or_json_rows`, so this format accepts one even though it is not a
    // Parquet-native loader. It takes a single file, never a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
    fn row_cap_bounds_source_read(&self) -> bool {
        true
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "AccuracyDatasetLoader",
        },
        id: "accuracy",
        registration_order: 4,
        register: |registry| registry.register_declared(
            "accuracy",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(AccuracyDatasetLoader),
                ::std::sync::Arc::new(AccuracyComposer)
            )
        ),
    }
);

/// Token count of `text`, failing when it does not fit a segment's `u32`.
fn text_length(text: &str, tokenizer: &dyn TextTokenizer) -> Result<u32> {
    // Only the count is read, so ask the tokenizer for it directly rather than
    // materializing a token vector this caller would immediately drop.
    u32::try_from(tokenizer.count(text)?)
        .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))
}

/// One row's memoized text token counts.
///
/// A row encodes at most three distinct texts: the prompt, the
/// `"{system}\n\n{prompt}"` composite that becomes the interned text segment,
/// and a configured system prompt. On the documented path the prompt is
/// encoded twice — once for the segment's count and once by the payload walk
/// that prices `input_tokens`, which sees the same `[user(prompt)]` text — and
/// a configured system prompt is encoded again on every row. The count is a
/// pure function of the text, so the memo turns each repeat into one encode per
/// distinct text. A hit returns exactly `encode(text).len()`, so a hit and a
/// miss produce the same count.
#[derive(Default)]
struct TextLengthMemo<'a> {
    entries: SmallVec<[(&'a str, u32); 3]>,
}

impl<'a> TextLengthMemo<'a> {
    /// Record a count already computed for `text`.
    fn seed(&mut self, text: &'a str, length: u32) {
        self.entries.push((text, length));
    }

    /// Token count for `text`, encoding only on a miss.
    fn length(&mut self, text: &'a str, tokenizer: &dyn TextTokenizer) -> Result<u32> {
        if let Some((_, length)) = self.entries.iter().find(|(known, _)| *known == text) {
            return Ok(*length);
        }
        let length = text_length(text, tokenizer)?;
        self.entries.push((text, length));
        Ok(length)
    }
}

impl Composer for AccuracyComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        if rows.is_empty() {
            return Err(DatasetError::Validation(
                "accuracy benchmark returned zero problems".into(),
            ));
        }
        let system_prompt = string_option(config, "accuracy_system_prompt");
        // A configured system prompt is the same text on every row, so count it
        // once here instead of once per row inside the payload walk below.
        let system_prompt_tokens = system_prompt
            .as_deref()
            .map(|system| text_length(system, tokenizer))
            .transpose()?;
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(rows.len());

        // Tokenizing the prompt (and re-tokenizing it inside the composed
        // `messages` body for `input_tokens`) is the dominant per-row cost and
        // touches only `row.value`/`system_prompt`, not the shared, sequentially
        // interned content store or the session-id generator - precompute it in
        // parallel, then do the (necessarily sequential, since ids/segments are
        // shared mutable state) main pass using the precomputed values.
        struct Prepared<'a> {
            /// The composed message array, when the row authored one or a
            /// system prompt prefixes the prompt. `None` on the default
            /// single-message path, where the interned prompt text already
            /// renders the identical body.
            message_wire: Option<Bytes>,
            /// The prompt text to intern, borrowed from the row when no system
            /// prompt prefixes it.
            prompt_text: Cow<'a, str>,
            prompt_token_count: u32,
            input_tokens: u64,
            generation_size: u32,
        }
        let prepared: Vec<Prepared<'_>> = rows
            .par_iter()
            .map(|row| -> Result<Prepared<'_>> {
                let object = require_object(&row.value, &row.origin)?;
                let prompt = required_string(object, "prompt", &row.origin)?;
                let raw_messages = object.get("raw_messages");
                // With no `raw_messages` and no configured system prompt the
                // composed body is exactly `[{"role":"user","content":prompt}]`,
                // so the payload walk yields exactly the prompt text and
                // `input_tokens` is the prompt's own token count. Building the
                // body `Value`, serializing it, and walking it only to
                // re-encode the same prompt is pure waste on that path.
                //
                // That default body also renders byte-identically from the
                // interned prompt text, so this path interns no `raw_messages`
                // wire. A `raw_messages` handle would force every resident
                // lowering pass to parse the wire into a `Value` tree, clone
                // each message, and re-serialize it; the text path splices the
                // rendered message directly. The wire bytes are unchanged
                // (pinned by
                // `accuracy_default_body_interns_text_without_a_raw_messages_wire`
                // and
                // `accuracy_suites_compose_byte_identical_bodies_with_and_without_the_wire`).
                let default_message = raw_messages.is_none() && system_prompt.is_none();
                let (message_wire, prompt_text, prompt_token_count, input_tokens) =
                    if default_message {
                        let prompt_tokens = tokenizer.encode(prompt)?;
                        let count = u32::try_from(prompt_tokens.len()).map_err(|_| {
                            DatasetError::Validation("text token count exceeds u32".into())
                        })?;
                        (None, Cow::Borrowed(prompt), count, u64::from(count))
                    } else {
                        let mut messages = raw_messages.cloned().unwrap_or_else(
                            || serde_json::json!([{"role":"user","content":prompt}]),
                        );
                        let messages_array = messages.as_array_mut().ok_or_else(|| {
                            DatasetError::Validation(format!(
                                "{}: raw_messages must be an array",
                                row.origin
                            ))
                        })?;
                        if let Some(system) = &system_prompt {
                            messages_array
                                .insert(0, serde_json::json!({"role":"system","content":system}));
                        }
                        validate_message_values(messages_array, &row.origin)?;
                        let wire = Bytes::from(serde_json::to_vec(&messages)?);
                        let text = system_prompt.as_ref().map_or_else(
                            || Cow::Borrowed(prompt),
                            |system| Cow::Owned(format!("{system}\n\n{prompt}")),
                        );
                        let body = serde_json::json!({"messages": messages});
                        let extracted = extract_payload(&body);
                        // Scope the memo so it is dropped before `text` moves
                        // into the returned `Prepared`.
                        let (count, input_tokens) = {
                            let mut lengths = TextLengthMemo::default();
                            if let (Some(system), Some(tokens)) =
                                (system_prompt.as_deref(), system_prompt_tokens)
                            {
                                lengths.seed(system, tokens);
                            }
                            let count = lengths.length(&text, tokenizer)?;
                            let input_tokens = extracted.texts.iter().try_fold(
                                extracted.pretokenised_token_count,
                                |count, part| {
                                    let part = u64::from(lengths.length(part, tokenizer)?);
                                    count.checked_add(part).ok_or_else(|| {
                                        DatasetError::Validation("input token overflow".into())
                                    })
                                },
                            )?;
                            (count, input_tokens)
                        };
                        (Some(wire), text, count, input_tokens)
                    };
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
                    prompt_token_count,
                    input_tokens,
                    generation_size,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // A benchmark names only a handful of tasks across its whole problem
        // set. Intern them for this compose pass so the shared label is
        // allocated once per distinct value instead of once per problem.
        let mut task_handles: HashMap<&str, Arc<str>> = HashMap::new();
        for (row, prepared) in rows.iter().zip(prepared) {
            let object = require_object(&row.value, &row.origin)?;
            let task = task_handles
                .entry(required_string(object, "task", &row.origin)?)
                .or_insert_with_key(|task| Arc::from(*task))
                .clone();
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
            let raw_messages = prepared
                .message_wire
                .map(|wire| segments.intern_raw(wire))
                .transpose()?;
            // `prompt_text` is a `Cow<str>` and therefore already valid UTF-8;
            // the byte-taking entry point would re-validate the whole prompt
            // before storing it.
            let text = segments.intern_text_str(
                "user",
                &prepared.prompt_text,
                prepared.prompt_token_count,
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
                raw_messages,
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
                task,
            });
            conversations.push(conversation);
        }
        Ok(conversations)
    }
}
