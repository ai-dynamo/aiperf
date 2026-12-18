// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The aiperf-shell presets' Harbor bfc6c005-compatible context-overflow recovery
//! vocabulary: the verbatim prompt templates for the three-tier fallback
//! chain and the
//! substitution/tail helpers that instantiate them.
//!
//! Every template is a model-visible protocol input and feeds the preset
//! definition digest (`presets::aiperf_shell_spec`): a deliberate wording
//! change is a new comparability identity under `AIPERF_SHELL_PROTOCOL`.
//! The oracle's literal strings are reproduced byte-exactly — including the
//! continuation-line indentation its f-strings carry — so the prompts the
//! model reads match the oracle's.

use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;

/// Chars-per-token for the context estimate used by proactive compaction and
/// the unwind target. Server-reported usage remains authoritative pre-issue.
pub const ESTIMATED_CHARS_PER_TOKEN: u64 = 4;

/// The unwind's free-token target (Harbor's
/// `target_free_tokens=4000`): the reactive/projected triggers drop the
/// newest turns until this much estimated context is free.
pub const UNWIND_TARGET_FREE_TOKENS: u64 = 4_000;

/// The full tier's summary-request prompt from Harbor,
/// verbatim; `{original_instruction}` is the one substitution.
pub const SUMMARY_PROMPT_TEMPLATE: &str = "You are about to hand off your work to another AI agent.\n            Please provide a comprehensive summary of what you have\n            accomplished so far on this task:\n\nOriginal Task: {original_instruction}\n\nBased on the conversation history, please provide a detailed summary covering:\n1. **Major Actions Completed** - List each significant command you executed\n            and what you learned from it.\n2. **Important Information Learned** - A summary of crucial findings, file\n            locations, configurations, error messages, or system state discovered.\n3. **Challenging Problems Addressed** - Any significant issues you\n            encountered and how you resolved them.\n4. **Current Status** - Exactly where you are in the task completion process.\n\n\nBe comprehensive and detailed. The next agent needs to understand everything\n            that has happened so far in order to continue.";

/// The full tier's question-asking prompt from Harbor,
/// verbatim; substitutions are `{original_instruction}`, `{summary}` and
/// `{screen}`.
pub const QUESTION_PROMPT_TEMPLATE: &str = "You are picking up work from a previous AI agent on this task:\n\n**Original Task:** {original_instruction}\n\n**Summary from Previous Agent:**\n{summary}\n\n**Current Terminal Screen:**\n{screen}\n\nPlease begin by asking several questions (at least five, more if necessary)\nabout the current state of the solution that are not answered in the summary\nfrom the prior agent. After you ask these questions you will be on your own,\nso ask everything you need to know.";

/// The full tier's answer-request prefix from Harbor:
/// the model's questions follow verbatim.
pub const ANSWER_REQUEST_PREFIX: &str = "The next agent has a few questions for you, please answer each of them one by one in detail:\n\n";

/// The handoff's opening line from Harbor: the answers
/// follow, then [`HANDOFF_SUFFIX`].
pub const HANDOFF_PREFIX: &str = "Here are the answers the other agent provided.\n\n";

/// The handoff's closing instruction from Harbor.
pub const HANDOFF_SUFFIX: &str = "\n\nContinue working on this task from where the previous agent left off. You can no longer ask questions. Please follow the spec to interact with the terminal.";

/// The short-summary fallback's prompt from Harbor,
/// verbatim; `{screen}` receives the last 1000 characters of the current
/// screen.
pub const SHORT_PROMPT_TEMPLATE: &str = "Briefly continue this task: {original_instruction}\n\nCurrent state: {screen}\n\nNext steps (2-3 sentences):";

/// The no-model fallback's handoff from Harbor;
/// `{screen}` receives the last 1000 characters of the current screen.
pub const SCREEN_ONLY_TEMPLATE: &str = "{original_instruction}\n\nCurrent state: {screen}";

/// Instantiate a recovery template. Like the oracle's f-strings, the
/// template is scanned once and substituted values are never rescanned, so
/// a value containing a placeholder's text is inserted verbatim.
pub fn substitute(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(at) = rest.find('{') {
        let (head, from_brace) = rest.split_at(at);
        out.push_str(head);
        let Some(end) = from_brace.find('}') else {
            out.push_str(from_brace);
            return out;
        };
        let placeholder = &from_brace[..=end];
        match values.iter().find(|(key, _)| *key == placeholder) {
            Some((_, value)) => out.push_str(value),
            None => out.push_str(placeholder),
        }
        rest = &from_brace[end + 1..];
    }
    out.push_str(rest);
    out
}

/// The last `count` characters (Python slicing semantics, as the oracle's
/// `current_screen[-1000:]`): counted in
/// codepoints, never splitting one.
pub fn tail_chars(text: &str, count: usize) -> &str {
    let total = text.chars().count();
    if total <= count {
        return text;
    }
    let skip = total - count;
    text.char_indices()
        .nth(skip)
        .map_or(text, |(index, _)| &text[index..])
}

/// A user-role history message carrying `content`.
pub fn user_message(content: String) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: Some(content),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    }
}

/// An assistant-role history message carrying `content` (the full tier's
/// recorded question exchange).
pub fn assistant_message(content: String) -> ChatMessage {
    ChatMessage {
        role: ChatRole::Assistant,
        content: Some(content),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn substitution_is_single_pass_and_never_rescans_values() {
        let out = substitute(
            "a {original_instruction} b {screen} c",
            &[
                ("{original_instruction}", "task with {screen} inside"),
                ("{screen}", "SCR"),
            ],
        );
        assert_eq!(out, "a task with {screen} inside b SCR c");
        // Unknown placeholders survive verbatim.
        assert_eq!(substitute("x {unknown}", &[]), "x {unknown}");
        // An unterminated brace is literal text.
        assert_eq!(substitute("x {open", &[("{open}", "v")]), "x {open");
    }

    #[test]
    fn tail_chars_counts_codepoints() {
        assert_eq!(tail_chars("hello world", 5), "world");
        assert_eq!(tail_chars("short", 1000), "short");
        assert_eq!(tail_chars("", 1000), "");
        // A multibyte codepoint is never split: "héllo" is 5 chars, 6 bytes.
        assert_eq!(tail_chars("xxhéllo", 5), "héllo");
    }

    #[test]
    fn templates_match_the_oracle_verbatim() {
        // The literal Harbor prompt (bfc6c005) preserves the 12-space continuation indents.
        assert!(SUMMARY_PROMPT_TEMPLATE.starts_with(
            "You are about to hand off your work to another AI agent.\n            Please provide"
        ));
        assert!(
            SUMMARY_PROMPT_TEMPLATE.ends_with("that has happened so far in order to continue.")
        );
        assert!(SUMMARY_PROMPT_TEMPLATE.contains("\n\n\nBe comprehensive"));
        assert_eq!(
            QUESTION_PROMPT_TEMPLATE,
            "You are picking up work from a previous AI agent on this task:\n\n**Original Task:** {original_instruction}\n\n**Summary from Previous Agent:**\n{summary}\n\n**Current Terminal Screen:**\n{screen}\n\nPlease begin by asking several questions (at least five, more if necessary)\nabout the current state of the solution that are not answered in the summary\nfrom the prior agent. After you ask these questions you will be on your own,\nso ask everything you need to know."
        );
        assert_eq!(
            ANSWER_REQUEST_PREFIX,
            "The next agent has a few questions for you, please answer each of them one by one in detail:\n\n"
        );
        assert_eq!(
            HANDOFF_PREFIX,
            "Here are the answers the other agent provided.\n\n"
        );
        assert_eq!(
            HANDOFF_SUFFIX,
            "\n\nContinue working on this task from where the previous agent left off. You can no longer ask questions. Please follow the spec to interact with the terminal."
        );
        assert_eq!(
            SHORT_PROMPT_TEMPLATE,
            "Briefly continue this task: {original_instruction}\n\nCurrent state: {screen}\n\nNext steps (2-3 sentences):"
        );
        assert_eq!(
            SCREEN_ONLY_TEMPLATE,
            "{original_instruction}\n\nCurrent state: {screen}"
        );
    }
}
