// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference body of `apply_common_contexts`, kept verbatim so one bench
//! binary can run the baseline and the shipped path in the same process and
//! alternate them per iteration.
//!
//! This is a copy of `aiperf_workloads::dataset::loaders::compose`'s
//! `apply_common_contexts` as it stood before the shared-prompt interning
//! change. A copy is only trustworthy if it reproduces the shipped output
//! exactly, so the bench asserts on every measured iteration that both legs
//! produce the same dataset checksum. A mis-copied baseline therefore fails the
//! run instead of silently reporting a fabricated delta.

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{ContentMetadata, LayeredSegmentBuilder, SegmentStore};
use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::model::Conversation;
use bytes::Bytes;

use aiperf_workloads::dataset::loaders::compose::ComposeConfig;

/// Reference context application: tokenize and intern shared/verbatim
/// system prompts once per conversation, copying each into fresh `Bytes`
/// before interning.
pub fn apply_common_contexts(
    conversations: &mut [Conversation],
    config: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
    segments: &mut LayeredSegmentBuilder,
) -> Result<()> {
    if !config.user_context_prompts.is_empty()
        && config.user_context_prompts.len() != conversations.len()
    {
        return Err(DatasetError::Validation(format!(
            "{} user context prompts were provided for {} conversations",
            config.user_context_prompts.len(),
            conversations.len()
        )));
    }
    let shared_system_tokens = config
        .shared_system_prompt
        .as_deref()
        .map(|prompt| tokenizer.encode(prompt))
        .transpose()?;
    for (index, conversation) in conversations.iter_mut().enumerate() {
        config.check_cancellation()?;
        let old_system = conversation.system;
        if let Some(prompt) = config.verbatim_system_prompt.as_deref() {
            let combined = match old_system {
                Some(handle) => {
                    let ContentMetadata::Text { .. } = segments.required_node(handle)?.metadata
                    else {
                        return Err(DatasetError::Validation(
                            "conversation system prompt must be text before verbatim composition"
                                .into(),
                        ));
                    };
                    let authored = std::str::from_utf8(segments.bytes(segments.view(handle)?)?)
                        .map_err(|error| {
                            DatasetError::Validation(format!(
                                "conversation system prompt is not UTF-8: {error}"
                            ))
                        })?;
                    let mut combined = String::with_capacity(prompt.len() + 2 + authored.len());
                    combined.push_str(prompt);
                    combined.push_str("\n\n");
                    combined.push_str(authored);
                    combined
                }
                None => prompt.to_owned(),
            };
            let tokens = tokenizer.encode(&combined)?;
            conversation.system = Some(segments.intern_text(
                "system",
                Bytes::from(combined),
                u32::try_from(tokens.len()).map_err(|_| {
                    aiperf_workloads::dataset::error::DatasetError::Validation(
                        "text token count exceeds u32".into(),
                    )
                })?,
            )?);
        } else if conversation.system.is_none()
            && let (Some(prompt), Some(tokens)) = (
                config.shared_system_prompt.as_deref(),
                shared_system_tokens.as_ref(),
            )
        {
            conversation.system = Some(segments.intern_text(
                "system",
                Bytes::copy_from_slice(prompt.as_bytes()),
                u32::try_from(tokens.len()).map_err(|_| {
                    aiperf_workloads::dataset::error::DatasetError::Validation(
                        "text token count exceeds u32".into(),
                    )
                })?,
            )?);
        }

        if conversation.user_context.is_none()
            && let Some(prompt) = config.user_context_prompts.get(index)
        {
            conversation.user_context = Some(segments.intern_text(
                "user",
                Bytes::copy_from_slice(prompt.as_bytes()),
                u32::try_from(tokenizer.encode(prompt)?.len()).map_err(|_| {
                    aiperf_workloads::dataset::error::DatasetError::Validation(
                        "text token count exceeds u32".into(),
                    )
                })?,
            )?);
        }
    }
    Ok(())
}
