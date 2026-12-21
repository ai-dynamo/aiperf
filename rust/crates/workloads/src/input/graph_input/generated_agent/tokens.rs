// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token-ID content for the `generated_agent` adapter, selected when the
//! endpoint requires raw token IDs.
//!
//! The prompt such a request carries is not its `messages`: the exact
//! token IDs ride on a typed per-node handle that the endpoint splices, and the
//! messages are the oracle's fixed placeholders.
//! [`TokenContent`] derives the IDs from the planned block labels with the
//! salt-aware codeword dictionary and supplies the placeholder messages in
//! place of block-derived ones.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::json;

use crate::graph::generated_agent::GeneratedNode;
use crate::graph::generated_agent::token_shape::{
    AddedToken, MetadataDocument, SafeTokenAlphabet, TokenDictionary, TokenDictionaryManifest,
    TokenizerMetadata, TokenizerVocabulary,
};
use crate::graph::recorded_trace::content::{OverrideMessage, RecordedContentSynthesizer};
use crate::graph::recorded_trace::{BlockHash, RecordedTraceError};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::{AlphabetMetadataFile, load_token_alphabet_inputs};

/// The oracle's codeword alphabet size limit.
const ALPHABET_LIMIT: usize = 1024;

/// The `tracing` target of the dictionary manifest line: the adapter's own
/// module, which is where the line was logged before the lazy path shared it.
const LOG_TARGET: &str = "crate::input::graph_input::generated_agent";

/// The call identity the oracle's `tool_result` placeholder uses.
const SHAPE_TOOL_CALL_ID: &str = "agent-loadgen-shape-tool";

/// Token-ID content: the dictionary plus the per-node placeholder messages.
///
/// Cloning is how a lazily planned run shares one built dictionary across its
/// phases: the alphabet is derived from the tokenizer once, at load time, and
/// each phase's source shares that dictionary while keeping its own pending
/// placeholder messages.
#[derive(Clone)]
pub(super) struct TokenContent {
    /// Immutable once built, so clones share it rather than copying the
    /// alphabet.
    dictionary: Arc<TokenDictionary>,
    filler: u32,
    messages: HashMap<String, Vec<OverrideMessage>>,
}

fn metadata_document(file: Option<AlphabetMetadataFile>) -> Option<MetadataDocument> {
    file.map(|file| MetadataDocument::new(file.digest_sha256, file.value))
}

impl TokenContent {
    /// Builds the dictionary from the run tokenizer's own model directory.
    ///
    /// Refuses, rather than substituting a different alphabet, when the
    /// tokenizer has no local directory or any of `tokenizer.json` and the four
    /// metadata files is unavailable. No file is fetched here: the tokenizer
    /// owner already resolved the directory.
    pub(super) fn build(
        tokenizer: &dyn TextTokenizer,
        block_size: usize,
        salt: u64,
        unsalted_prefix_blocks: usize,
    ) -> Result<Self> {
        let directory = tokenizer.model_directory().ok_or_else(|| {
            anyhow!(
                "generated_agent token-ID planning (an endpoint that requires raw token IDs) needs the run tokenizer's local model \
                 directory (tokenizer.json and the generation_config.json, config.json, \
                 tokenizer_config.json and special_tokens_map.json metadata files); tokenizer \
                 {:?} has none, so token mode is refused rather than run with a different alphabet",
                tokenizer.name()
            )
        })?;
        let inputs = load_token_alphabet_inputs(directory).map_err(|error| {
            anyhow!("generated_agent token-ID planning cannot read the tokenizer: {error}")
        })?;
        let vocabulary = TokenizerVocabulary::new(
            directory.display().to_string(),
            inputs.tokenizer_digest_sha256,
            inputs.vocab,
            inputs
                .added_tokens
                .into_iter()
                .map(|token| AddedToken {
                    id: token.id,
                    content: token.content,
                    special: token.special,
                })
                .collect(),
        );
        let [
            generation_config,
            config,
            tokenizer_config,
            special_tokens_map,
        ] = inputs.metadata;
        let metadata = TokenizerMetadata {
            generation_config: metadata_document(generation_config),
            config: metadata_document(config),
            tokenizer_config: metadata_document(tokenizer_config),
            special_tokens_map: metadata_document(special_tokens_map),
        };
        let alphabet =
            SafeTokenAlphabet::from_tokenizer(vocabulary, metadata, ALPHABET_LIMIT, &[])?;
        let filler = *alphabet
            .token_ids()
            .first()
            .ok_or_else(|| anyhow!("the token alphabet is empty"))?;
        let dictionary = Arc::new(
            TokenDictionary::new(block_size, alphabet)?.with_salt(salt, unsalted_prefix_blocks),
        );
        Ok(Self {
            dictionary,
            filler,
            messages: HashMap::new(),
        })
    }

    /// The dictionary's provenance record.
    pub(super) fn manifest(&self) -> &TokenDictionaryManifest {
        self.dictionary.manifest()
    }

    /// Log the dictionary's provenance record once, at load time.
    ///
    /// Both the eager and the lazily planned path call this, so a run's log
    /// names the alphabet it sent whichever path planned it. The manifest is
    /// serialized before the log line rather than with a `?` inside the
    /// `tracing` field: a manifest that cannot serialize is a load failure, and
    /// it is reported as one at a named step instead of from inside a logging
    /// macro.
    pub(super) fn log_manifest(&self, salt: u64) -> Result<()> {
        let manifest = serde_json::to_string(self.manifest())
            .context("serializing the generated_agent token dictionary manifest")?;
        tracing::info!(
            target: LOG_TARGET,
            manifest = %manifest,
            salt,
            "generated_agent token dictionary"
        );
        Ok(())
    }

    /// Placeholder messages registered for nodes not yet lowered.
    ///
    /// Lowering takes each node's messages as it interns them, so between
    /// trees this is empty; a non-empty map would be per-node state the
    /// token path accumulates for the life of a stream.
    #[cfg(test)]
    pub(super) fn pending_messages(&self) -> usize {
        self.messages.len()
    }

    /// Derives one node's exact prompt token IDs and registers its placeholder
    /// messages, returning the IDs for `nvext.token_data`.
    pub(super) fn prepare_node(&mut self, node: &GeneratedNode) -> Result<Vec<u32>> {
        let tokens = self.dictionary.synthesize(&node.request)?;
        let trigger = node
            .request
            .agent_context
            .as_ref()
            .and_then(|context| context.input_trigger.as_deref());
        let mut messages = placeholder_messages(trigger)?;
        // The segment store keeps the prompt's authoritative IDs with its first
        // message, so the program's input token count equals the planned count.
        ensure!(
            !messages.is_empty(),
            "token mode produced no placeholder messages"
        );
        messages[0].tokens.clone_from(&tokens);
        self.messages.insert(node.node_id.clone(), messages);
        Ok(tokens)
    }
}

/// The oracle's `messages_for_trigger`: the fixed placeholder messages for a
/// request's input trigger.
fn placeholder_messages(trigger: Option<&str>) -> Result<Vec<OverrideMessage>> {
    let wires = match trigger {
        Some("tool_result") => vec![
            (
                "assistant",
                json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": SHAPE_TOOL_CALL_ID,
                        "type": "function",
                        "function": {"name": "shape_tool", "arguments": "{}"}
                    }]
                }),
            ),
            (
                "tool",
                json!({
                    "role": "tool",
                    "tool_call_id": SHAPE_TOOL_CALL_ID,
                    "content": "shape replay"
                }),
            ),
        ],
        Some("other") => vec![(
            "assistant",
            json!({"role": "assistant", "content": "shape replay"}),
        )],
        _ => vec![("user", json!({"role": "user", "content": "shape replay"}))],
    };
    wires
        .into_iter()
        .map(|(role, wire)| {
            Ok(OverrideMessage {
                role: role.to_owned(),
                wire: serde_json::to_vec(&wire)?,
                tokens: Vec::new(),
            })
        })
        .collect()
}

impl RecordedContentSynthesizer for TokenContent {
    fn block_tokens(
        &mut self,
        _hashes: &[BlockHash],
        _block_size: usize,
        _trace_scope: Option<&str>,
    ) -> Result<Vec<u32>, RecordedTraceError> {
        Err(RecordedTraceError(
            "token mode supplies every node's messages; block content is never decoded".into(),
        ))
    }

    fn tail_tokens(&self, count: usize, _seed: &str) -> Vec<u32> {
        // The never-sent response placeholder of a generated node.
        vec![self.filler; count]
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, RecordedTraceError> {
        Ok(String::new())
    }

    fn message_override(&mut self, node_id: &str) -> Option<Vec<OverrideMessage>> {
        self.messages.remove(node_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholders_follow_the_oracle_triggers() {
        let user = placeholder_messages(None).unwrap();
        assert_eq!(user.len(), 1);
        assert_eq!(user[0].role, "user");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&user[0].wire).unwrap(),
            json!({"role": "user", "content": "shape replay"})
        );
        assert_eq!(
            placeholder_messages(Some("other")).unwrap()[0].role,
            "assistant"
        );
        let tool = placeholder_messages(Some("tool_result")).unwrap();
        assert_eq!(
            tool.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
            ["assistant", "tool"]
        );
        let first: serde_json::Value = serde_json::from_slice(&tool[0].wire).unwrap();
        assert!(first["content"].is_null());
        assert_eq!(first["tool_calls"][0]["id"], SHAPE_TOOL_CALL_ID);
    }
}
