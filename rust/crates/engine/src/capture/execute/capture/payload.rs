// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation-free logical payload estimates for cross-thread capture custody.
//!
//! Counts owned strings, bodies, token vectors and record gaps, not allocator
//! slack, shared policy/worker identities or fixed-size trace measurements.

use super::*;

fn text(value: &Option<String>) -> usize {
    value.as_ref().map_or(0, String::len)
}

fn metadata(context: &MeasuredContext) -> usize {
    let value = &context.metadata;
    text(&value.dimensions.endpoint_url)
        .saturating_add(text(&value.dimensions.model))
        .saturating_add(text(&value.conversation_id))
        .saturating_add(text(&value.correlation_id))
        .saturating_add(text(&value.source_kind))
        .saturating_add(text(&value.parent_correlation_id))
        .saturating_add(text(&value.root_correlation_id))
}

fn json(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::String(value) => value.len(),
        serde_json::Value::Array(values) => values
            .iter()
            .fold(std::mem::size_of_val(values.as_slice()), |sum, value| {
                sum.saturating_add(json(value))
            }),
        serde_json::Value::Object(values) => values.iter().fold(0usize, |sum, (key, value)| {
            sum.saturating_add(key.len()).saturating_add(json(value))
        }),
        _ => 0,
    }
}

impl CaptureIssue {
    pub fn retained_payload_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>().saturating_add(metadata(&self.context));
        if let Some(retained) = &self.retained {
            bytes = bytes
                .saturating_add(retained.x_correlation_id.len())
                .saturating_add(metadata(&retained.context));
        }
        if let Some(assigned) = &self.assigned {
            bytes = bytes
                .saturating_add(assigned.conversation_id.len())
                .saturating_add(assigned.x_correlation_id.len())
                .saturating_add(assigned.request_correlation_id.len())
                .saturating_add(assigned.identity.phase_name.len());
        }
        bytes.saturating_add(
            self.pending_request
                .as_ref()
                .map_or(0, CapturedHttpExchange::retained_payload_bytes),
        )
    }
}

impl RecordDisposition {
    pub fn retained_payload_bytes(&self) -> usize {
        let credit = &self.credit;
        let outcome = &self.outcome;
        let model = &outcome.model_response;
        let mut bytes = std::mem::size_of::<Self>()
            .saturating_add(credit.conversation_id.len())
            .saturating_add(credit.x_correlation_id.len())
            .saturating_add(credit.request_correlation_id.len())
            .saturating_add(text(&credit.parent_correlation_id))
            .saturating_add(text(&credit.root_correlation_id))
            .saturating_add(text(&credit.cache_bust_marker))
            .saturating_add(text(&credit.cache_bust_target))
            .saturating_add(self.identity.phase_name.len())
            .saturating_add(outcome.response_text.len());
        for value in [
            &model.content,
            &model.reasoning,
            &model.response_id,
            &model.finish_reason,
            &model.error_kind,
            &model.error_message,
        ] {
            bytes = bytes.saturating_add(text(value));
        }
        for ids in [&model.output_token_ids, &model.prompt_token_ids]
            .into_iter()
            .flatten()
        {
            bytes = bytes.saturating_add(std::mem::size_of_val(ids.as_slice()));
        }
        bytes = bytes.saturating_add(model.assistant_message.as_ref().map_or(0, json));
        bytes = bytes.saturating_add(model.assistant_raw_messages.as_ref().map_or(0, |messages| {
            messages.iter().fold(
                std::mem::size_of_val(messages.as_slice()),
                |sum, message| sum.saturating_add(json(message)),
            )
        }));
        if let Some(chat) = &outcome.chat_capture {
            bytes = bytes
                .saturating_add(std::mem::size_of_val(chat.as_ref()))
                .saturating_add(usize::try_from(chat.history_content_bytes).unwrap_or(usize::MAX))
                .saturating_add(text(&chat.retry_after));
        }
        bytes
    }
}
