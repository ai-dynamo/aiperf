// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure reply-completion policy shared by native and embedding drivers.

use aiperf_core::model::{
    agent::spec::CompletionPolicy,
    exchange::{measure::FinishReason, wire::ChatMessage},
};

/// Whether the settled reply completes an ordinary conversational user turn.
/// Text accompanying tools never skips tool execution. Refusal, truncation,
/// empty output and reasoning-only output do not become successful answers.
pub fn is_final_reply(
    policy: CompletionPolicy,
    finish: FinishReason,
    message: &ChatMessage,
) -> bool {
    policy == CompletionPolicy::AssistantText
        && finish == FinishReason::Stop
        && message.tool_calls.is_empty()
        && message
            .content
            .as_ref()
            .is_some_and(|text| !text.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plain_answer_is_opt_in_and_never_overrides_tools_or_truncation() {
        let answer: ChatMessage =
            serde_json::from_value(json!({"role":"assistant","content":"done"})).unwrap();
        assert!(is_final_reply(
            CompletionPolicy::AssistantText,
            FinishReason::Stop,
            &answer
        ));
        assert!(!is_final_reply(
            CompletionPolicy::SubmitTool,
            FinishReason::Stop,
            &answer
        ));
        assert!(!is_final_reply(
            CompletionPolicy::AssistantText,
            FinishReason::Length,
            &answer
        ));
        let tools: ChatMessage = serde_json::from_value(json!({"role":"assistant","content":"working","tool_calls":[{"id":"one","type":"function","function":{"name":"read","arguments":"{}"}}]})).unwrap();
        assert!(!is_final_reply(
            CompletionPolicy::AssistantText,
            FinishReason::Stop,
            &tools
        ));
        let empty: ChatMessage =
            serde_json::from_value(json!({"role":"assistant","content":"  "})).unwrap();
        assert!(!is_final_reply(
            CompletionPolicy::AssistantText,
            FinishReason::Stop,
            &empty
        ));
    }
}
