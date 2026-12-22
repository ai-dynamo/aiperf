// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Append-only provider projections; envelope/body assembly belongs to runtime.
//!
//! The history is append-only while a conversation grows; the one mutation is
//! the context-compaction replace (Harbor's summarize-and-continue parity):
//! the unwind drops the newest turns first
//! and the recovery rewrites the history, each recorded on a
//! `context_compaction` trajectory record so replay reconstructs every
//! request window from the records alone.

use aiperf_core::model::exchange::wire::ChatDialect;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_workloads::agent::recovery::ESTIMATED_CHARS_PER_TOKEN;
use bytes::{Bytes, BytesMut};

/// Serialize one message exactly as it enters a request body.
pub(crate) fn message_wire(message: &ChatMessage) -> Bytes {
    let mut wire = BytesMut::new();
    message.write_request_wire(ChatDialect::OpenAi, false, &mut wire);
    wire.freeze()
}

/// A host-selected history replacement. Indices retain native messages verbatim,
/// including interior selections; records are opaque host compaction sidecars.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContextCompaction {
    /// Strictly increasing indices into the policy's input messages.
    pub retained: Vec<usize>,
    /// New native messages appended after the retained selection.
    pub appended: Vec<ChatMessage>,
    /// The complete post-compaction host record sequence, including prior records.
    pub records: Vec<Bytes>,
}

/// The host policy cannot produce a safe replacement within its own budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCompactionRefused;

/// Host-owned deterministic context compaction, without engine model sub-calls.
pub trait ContextCompactionPolicy {
    /// Select native messages and supply the complete post-compaction records.
    /// `history_bytes` charges native content/tool arguments only; hosts with a
    /// different serialized budget must account for it inside this method.
    fn compact(
        &self,
        messages: &[ChatMessage],
        records: &[Bytes],
        context_tokens: u64,
        history_bytes: Option<u64>,
    ) -> Result<ContextCompaction, ContextCompactionRefused>;
}

/// Append-only pre-serialized request messages and endpoint-independent charge.
#[derive(Debug, Default, Clone)]
pub struct ChatHistory {
    messages: Vec<Bytes>,
    /// Per-message charged bytes (content plus tool-argument bytes), parallel
    /// to `messages`: the compaction unwind/replace arithmetic and the
    /// context estimate need the per-message charge.
    charges: Vec<u64>,
    /// Host-owned compaction records, outside native chat-message accounting.
    compaction_records: Vec<Bytes>,
    content_bytes: u64,
    submitted: usize,
    // Monotonic across continuation, compaction and forks: text cannot prove
    // that a previously split private value is safe to persist again.
    persistence_withheld: bool,
}

impl ChatHistory {
    /// Rehydrate an owned request projection with the same byte accounting as
    /// live appends. Call `validate_complete` before treating it as a checkpoint.
    /// Imported bytes have no cut provenance, so nonempty imports are withheld
    /// from persistence; the live model context is unchanged.
    pub fn from_messages(
        messages: &[ChatMessage],
        limit: Option<u64>,
    ) -> Result<Self, HistoryFull> {
        let mut history = Self::default();
        for message in messages {
            history.append(message, limit)?;
        }
        history.persistence_withheld = !messages.is_empty();
        Ok(history)
    }

    /// Validate a complete conversation prefix against its host-owned system
    /// instruction. A tool declaration must be answered exactly once before
    /// another user/assistant turn. Historical tool IDs are group-scoped.
    pub fn validate_complete(&self, system: &str) -> Result<(), HistoryInputError> {
        use std::collections::HashSet;
        let first = self.message(0).ok_or(HistoryInputError::InvalidPrefix)?;
        if first.role != ChatRole::System
            || first.content.as_deref() != Some(system)
            || !first.tool_calls.is_empty()
            || first.tool_call_id.is_some()
        {
            return Err(HistoryInputError::InvalidPrefix);
        }
        let mut pending = HashSet::new();
        for index in 1..self.len() {
            let message = self
                .message(index)
                .ok_or(HistoryInputError::InvalidPrefix)?;
            match message.role {
                ChatRole::System | ChatRole::Developer => {
                    return Err(HistoryInputError::InvalidPrefix);
                }
                ChatRole::User | ChatRole::Assistant => {
                    if !pending.is_empty()
                        || message.tool_call_id.is_some()
                        || (message.role == ChatRole::User && !message.tool_calls.is_empty())
                    {
                        return Err(HistoryInputError::InvalidPrefix);
                    }
                    for call in message.tool_calls {
                        if !pending.insert(call.id) {
                            return Err(HistoryInputError::InvalidPrefix);
                        }
                    }
                }
                ChatRole::Tool => {
                    if !message.tool_calls.is_empty()
                        || !message.tool_call_id.is_some_and(|id| pending.remove(&id))
                    {
                        return Err(HistoryInputError::InvalidPrefix);
                    }
                }
            }
        }
        if !pending.is_empty() {
            return Err(HistoryInputError::InvalidPrefix);
        }
        Ok(())
    }

    /// Start a fresh execution turn while preserving a completed conversation.
    /// A new trajectory must record the whole seed, so the append cursor resets.
    /// Failure leaves the original projection unchanged.
    pub fn begin_turn(
        &mut self,
        system: &str,
        task: &str,
        limit: Option<u64>,
    ) -> Result<(), HistoryInputError> {
        if !self.is_empty() {
            self.validate_complete(system)?;
        }
        let mut next = Self {
            messages: self.messages.clone(),
            charges: self.charges.clone(),
            compaction_records: self.compaction_records.clone(),
            content_bytes: self.content_bytes,
            submitted: 0,
            persistence_withheld: self.persistence_withheld,
        };
        if next.is_empty() {
            next.append(
                &ChatMessage {
                    role: ChatRole::System,
                    content: Some(system.to_owned()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    reasoning: None,
                },
                limit,
            )
            .map_err(|_| HistoryInputError::Full)?;
        }
        next.append(
            &ChatMessage {
                role: ChatRole::User,
                content: Some(task.to_owned()),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning: None,
            },
            limit,
        )
        .map_err(|_| HistoryInputError::Full)?;
        *self = next;
        Ok(())
    }

    /// Append atomically, rejecting an over-budget message without truncation.
    /// IDs, names, JSON framing and non-replayed reasoning never charge history.
    pub fn append(&mut self, message: &ChatMessage, limit: Option<u64>) -> Result<(), HistoryFull> {
        let charge = message_charge(message);
        let next = self.content_bytes.checked_add(charge).ok_or(HistoryFull)?;
        if limit.is_some_and(|limit| next > limit) {
            return Err(HistoryFull);
        }
        self.messages.push(message_wire(message));
        self.charges.push(charge);
        self.content_bytes = next;
        Ok(())
    }

    /// Request-wire messages, never assembled into a body here.
    pub fn messages(&self) -> &[Bytes] {
        &self.messages
    }
    /// Host compaction records associated with the current native projection.
    /// A policy-aware model client can use these to reproduce the host's view.
    pub fn compaction_records(&self) -> &[Bytes] {
        &self.compaction_records
    }
    /// Cumulative content plus tool-argument bytes.
    pub fn content_bytes(&self) -> u64 {
        self.content_bytes
    }
    pub(crate) fn persistence_withheld(&self) -> bool {
        self.persistence_withheld
    }

    pub(crate) fn withhold_persistence(&mut self) {
        self.persistence_withheld = true;
    }

    /// Newly appended messages since the previous model intent.
    pub(crate) fn take_appended(&mut self) -> Vec<Bytes> {
        let appended = self.messages[self.submitted..].to_vec();
        self.submitted = self.messages.len();
        appended
    }

    /// The estimated current context cost in tokens
    /// (`ESTIMATED_CHARS_PER_TOKEN`; see its docs for the estimator class).
    pub fn estimated_tokens(&self) -> u64 {
        self.charges
            .iter()
            .map(|charge| charge.div_ceil(ESTIMATED_CHARS_PER_TOKEN))
            .fold(0u64, u64::saturating_add)
    }

    /// The message count.
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Whether the history holds no messages (possible only after an unwind
    /// emptied the two-message edge).
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// One message decoded back from its request wire. Reasoning never
    /// survives the OpenAI request projection (it is not replayed), so the
    /// decoded message carries none; everything the provider would receive
    /// round-trips exactly.
    pub fn message(&self, index: usize) -> Option<ChatMessage> {
        serde_json::from_slice(self.messages.get(index)?).ok()
    }

    /// The newest tool-observation content — the non-interactive shell's
    /// equivalent of the oracle's current terminal screen
    /// (`session.capture_pane`): the last command's
    /// output is the visible state.
    pub fn last_tool_content(&self) -> Option<String> {
        (0..self.messages.len()).rev().find_map(|index| {
            let message = self.message(index)?;
            (message.role == ChatRole::Tool)
                .then_some(message.content)
                .flatten()
        })
    }

    /// A scratch copy for a summarization sub-call: same request bytes, with
    /// nothing pending (the copy is never recorded; the compaction record
    /// carries the recovery's model-visible outcome).
    pub fn fork(&self) -> ChatHistory {
        ChatHistory {
            messages: self.messages.clone(),
            charges: self.charges.clone(),
            compaction_records: self.compaction_records.clone(),
            content_bytes: self.content_bytes,
            submitted: self.messages.len(),
            persistence_withheld: self.persistence_withheld,
        }
    }

    /// Drop the newest conversation turns until the estimated free context
    /// reaches `target_free` (`_unwind_messages_to_free_tokens`, default
    /// target 4000). The oracle's
    /// user/assistant history drops the newest pair each step; this history's
    /// turn is an assistant message plus the tool-result messages answering
    /// its calls, so the drop is group-wise: trailing tool messages drop
    /// together with the assistant message that declared them, and a
    /// trailing non-tool message (an observation or a text-only reply) drops
    /// alone. An assistant message never outlives its dropped tool results —
    /// an unanswered tool call is an invalid request the provider rejects.
    /// Returns the number of dropped messages.
    pub fn unwind_to_free(&mut self, context_tokens: u64, target_free: u64) -> u64 {
        let mut dropped = 0_u64;
        while self.messages.len() > 1
            && context_tokens.saturating_sub(self.estimated_tokens()) < target_free
        {
            let mut start = self.messages.len() - 1;
            if self
                .message(start)
                .is_some_and(|m| m.role == ChatRole::Tool)
            {
                while start > 1
                    && self
                        .message(start - 1)
                        .is_some_and(|m| m.role == ChatRole::Tool)
                {
                    start -= 1;
                }
                // Include the assistant message that declared these calls —
                // except at the boundary: index 0 (the system message) never
                // drops, and a corrupt tail simply stops the unwind there.
                if self
                    .message(start - 1)
                    .is_some_and(|m| m.role == ChatRole::Assistant)
                {
                    start -= 1;
                }
            }
            let drop = (self.messages.len() - start).min(self.messages.len() - 1);
            if drop == 0 {
                break;
            }
            for _ in 0..drop {
                self.messages.pop();
                if let Some(charge) = self.charges.pop() {
                    self.content_bytes = self.content_bytes.saturating_sub(charge);
                }
            }
            dropped += drop as u64;
        }
        self.submitted = self.submitted.min(self.messages.len());
        dropped
    }

    /// Replace the history with the retained prefix plus the recovery's new
    /// messages (the `context_compaction` record carries the complete
    /// result, so every message lands recorded). The byte budget applies to
    /// the replacement exactly as to growth: an over-budget replacement is
    /// rejected whole and the history is unchanged.
    pub fn replace(
        &mut self,
        retained: usize,
        appended: &[ChatMessage],
        limit: Option<u64>,
    ) -> Result<(), HistoryFull> {
        // The producer computes `retained` from this history's own length; a
        // longer prefix is a bug, not a budget failure — clamp rather than
        // slice-panic, and let the debug build say so.
        debug_assert!(retained <= self.messages.len());
        let retained = retained.min(self.messages.len());
        let retained_charges: u64 = self.charges[..retained].iter().sum();
        let mut content_bytes = retained_charges;
        let mut charges = Vec::with_capacity(appended.len());
        for message in appended {
            let charge = message_charge(message);
            content_bytes = content_bytes.checked_add(charge).ok_or(HistoryFull)?;
            if limit.is_some_and(|limit| content_bytes > limit) {
                return Err(HistoryFull);
            }
            charges.push(charge);
        }
        self.messages.truncate(retained);
        self.charges.truncate(retained);
        for message in appended {
            self.messages.push(message_wire(message));
        }
        self.charges.extend(charges);
        self.content_bytes = content_bytes;
        self.submitted = self.messages.len();
        Ok(())
    }

    /// Atomically install a host policy's native selection and record sidecars.
    /// Retained request bytes, per-message charges and persistence provenance
    /// stay engine-owned; no decode/re-encode or checkpoint import is involved.
    pub fn replace_selected(
        &mut self,
        retained: &[usize],
        appended: &[ChatMessage],
        records: &[Bytes],
        limit: Option<u64>,
    ) -> Result<(), HistoryReplacementError> {
        let mut previous = None;
        let mut messages = Vec::with_capacity(retained.len() + appended.len());
        let mut charges = Vec::with_capacity(retained.len() + appended.len());
        let mut content_bytes = 0_u64;
        for &index in retained {
            if index >= self.messages.len() || previous.is_some_and(|prior| index <= prior) {
                return Err(HistoryReplacementError::InvalidRetention);
            }
            previous = Some(index);
            let charge = self.charges[index];
            content_bytes = content_bytes
                .checked_add(charge)
                .ok_or(HistoryReplacementError::Full)?;
            if limit.is_some_and(|limit| content_bytes > limit) {
                return Err(HistoryReplacementError::Full);
            }
            messages.push(self.messages[index].clone());
            charges.push(charge);
        }
        for message in appended {
            let charge = message_charge(message);
            content_bytes = content_bytes
                .checked_add(charge)
                .ok_or(HistoryReplacementError::Full)?;
            if limit.is_some_and(|limit| content_bytes > limit) {
                return Err(HistoryReplacementError::Full);
            }
            messages.push(message_wire(message));
            charges.push(charge);
        }
        self.messages = messages;
        self.charges = charges;
        self.compaction_records = records.to_vec();
        self.content_bytes = content_bytes;
        self.submitted = self.messages.len();
        Ok(())
    }
}

/// The per-message history charge: content plus tool-argument bytes.
fn message_charge(message: &ChatMessage) -> u64 {
    message.content.as_ref().map_or(0, |s| s.len() as u64)
        + message
            .tool_calls
            .iter()
            .map(|call| call.function.arguments.len() as u64)
            .sum::<u64>()
}

/// A message would exceed the content-byte budget; nothing was appended.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("history-content byte budget exceeded")]
pub struct HistoryFull;

/// A host-selected replacement was invalid or exceeded the native byte budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HistoryReplacementError {
    /// Retained indices were out of bounds, duplicated, or not increasing.
    #[error("history replacement retention is not a strictly increasing selection")]
    InvalidRetention,
    /// The native content/tool-argument charge exceeded its budget.
    #[error("history-content byte budget exceeded")]
    Full,
}

/// A conversational checkpoint cannot seed another execution turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HistoryInputError {
    /// System authority or tool-call/result grouping does not match the contract.
    #[error("conversation prefix is incomplete or does not match the host system instruction")]
    InvalidPrefix,
    /// The next user message would exceed the native history-content limit.
    #[error("conversation history-content byte budget exceeded")]
    Full,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn message(value: serde_json::Value) -> ChatMessage {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn beginning_a_followup_preserves_roles_and_records_the_entire_seed() {
        let mut history = ChatHistory::default();
        history.begin_turn("system", "first", Some(100)).unwrap();
        history
            .append(
                &message(json!({"role":"assistant","content":"answer"})),
                Some(100),
            )
            .unwrap();
        history.take_appended();
        history.begin_turn("system", "followup", Some(100)).unwrap();
        assert_eq!(history.len(), 4);
        assert_eq!(
            history.message(3).unwrap().content.as_deref(),
            Some("followup")
        );
        assert_eq!(history.take_appended().len(), 4);
    }

    #[test]
    fn malformed_tool_prefix_or_changed_system_cannot_resume() {
        let messages = vec![
            message(json!({"role":"system","content":"system"})),
            message(
                json!({"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]}),
            ),
        ];
        let mut history = ChatHistory::from_messages(&messages, Some(100)).unwrap();
        assert_eq!(
            history.begin_turn("system", "next", Some(100)),
            Err(HistoryInputError::InvalidPrefix)
        );
        history
            .append(
                &message(json!({"role":"tool","tool_call_id":"c1","content":"done"})),
                Some(100),
            )
            .unwrap();
        assert!(history.validate_complete("system").is_ok());
        assert_eq!(
            history.begin_turn("different", "next", Some(100)),
            Err(HistoryInputError::InvalidPrefix)
        );
    }

    #[test]
    fn selected_replacement_preserves_native_accounting_and_provenance() {
        let messages = vec![
            message(json!({"role":"system","content":"system"})),
            message(json!({"role":"assistant","content":"old"})),
            message(json!({"role":"user","content":"latest"})),
        ];
        let mut history = ChatHistory::from_messages(&messages, Some(100)).unwrap();
        history.take_appended();
        let expected_wire = vec![history.messages[0].clone(), history.messages[2].clone()];
        let expected_charge = history.charges[0] + history.charges[2];
        let record = Bytes::from_static(b"elision:1");
        history
            .replace_selected(&[0, 2], &[], std::slice::from_ref(&record), Some(100))
            .unwrap();
        assert_eq!(history.messages, expected_wire);
        assert_eq!(history.content_bytes, expected_charge);
        assert_eq!(history.compaction_records, vec![record]);
        assert!(history.persistence_withheld);
        assert!(history.take_appended().is_empty());

        let before = history.clone();
        assert_eq!(
            history.replace_selected(&[1, 1], &[], &[], None),
            Err(HistoryReplacementError::InvalidRetention)
        );
        assert_eq!(history.messages, before.messages);
        assert_eq!(history.charges, before.charges);
        assert_eq!(history.compaction_records, before.compaction_records);
        assert_eq!(history.content_bytes, before.content_bytes);
        assert_eq!(history.submitted, before.submitted);
        assert_eq!(history.persistence_withheld, before.persistence_withheld);
    }

    #[test]
    fn oversized_followup_leaves_checkpoint_unchanged() {
        let mut history = ChatHistory::default();
        history.begin_turn("s", "first", Some(10)).unwrap();
        let before = history.messages().to_vec();
        assert_eq!(
            history.begin_turn("s", "too long", Some(10)),
            Err(HistoryInputError::Full)
        );
        assert_eq!(history.messages(), before);
    }
}
