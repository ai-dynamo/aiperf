// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Coding-agent harness header dialects.
//!
//! Headers label requests the way Claude Code or Codex would, so Dynamo sees
//! real session, subagent and compaction identity. They never change which
//! requests are sent or when: the dialect is a run-time wire choice and never
//! changes the plan or its digests.
//!
//! Rendering is a pure function of each tree's lineage, compaction metadata,
//! input triggers and tool events. It is a faithful port of the oracle's
//! replay header renderer; the one deliberate difference is the
//! [`HeaderDialect::None`] variant, which sends nothing.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::graph::generated_agent::contracts::AgentContext;
use crate::graph::generated_agent::error::{Error, Result};

/// One request's rendered headers, as ordered name/value pairs.
pub type Headers = Vec<(String, String)>;

/// Header names this source renders; user `-H` headers cannot override them.
///
/// The list is the oracle's, and it also covers the Dynamo session headers,
/// because a dialect combined with Dynamo's correlation-derived session header
/// would contradict the harness mapping.
const MANAGED_HEADERS: &[&str] = &[
    "x-request-id",
    "x-dynamo-session-id",
    "x-dynamo-parent-session-id",
    "x-dynamo-session-final",
    "x-claude-code-session-id",
    "x-claude-code-agent-id",
    "x-claude-code-parent-agent-id",
    "x-claude-code-request-class",
    "x-claude-code-agent-type",
    "x-claude-code-compaction",
    "x-claude-code-context-compacted",
    "x-claude-code-prev-tool-durations",
    "x-claude-code-prompt-id",
    "originator",
    "session-id",
    "thread-id",
    "x-client-request-id",
    "x-codex-window-id",
    "x-codex-turn-metadata",
    "x-codex-parent-thread-id",
    "x-openai-subagent",
];

/// Whether `name` is a header this source owns.
///
/// Comparison is case-insensitive, matching HTTP header semantics.
#[must_use]
pub fn is_managed_header(name: &str) -> bool {
    MANAGED_HEADERS
        .iter()
        .any(|header| name.eq_ignore_ascii_case(header))
}

/// The harness dialect a run emulates.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum HeaderDialect {
    /// Send no harness headers.
    #[default]
    None,
    /// Emulate Claude Code.
    ClaudeCode,
    /// Emulate Codex.
    Codex,
}

impl HeaderDialect {
    /// The dialect's wire token.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
        }
    }
}

impl fmt::Display for HeaderDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One request as the header renderer sees it. Requests are in causal order.
pub struct HeaderInput<'a> {
    /// The request's agent identity.
    pub context: &'a AgentContext,
    /// Earlier requests in the same slice that this request waits for.
    pub dependencies: &'a [usize],
    /// Tool calls launched by this request's response as `(name, milliseconds)`.
    /// Empty when per-call durations are unknown.
    pub launched_tools: Vec<(&'a str, u64)>,
}

/// Renders every request's harness headers from session lineage, compaction
/// metadata, input triggers and tool timings.
///
/// The returned vector is positionally aligned with `requests`.
///
/// # Errors
///
/// Fails when the requests' session lineage is contradictory (a session with
/// two different parents), or, for [`HeaderDialect::ClaudeCode`], when a tree
/// root cannot be resolved because an ancestor is missing from the slice or the
/// lineage is cyclic.
pub fn render(dialect: HeaderDialect, requests: &[HeaderInput<'_>]) -> Result<Vec<Headers>> {
    if dialect == HeaderDialect::None {
        return Ok(requests.iter().map(|_| Vec::new()).collect());
    }
    let lineage = Lineage::new(requests)?;
    let mut sessions: HashMap<&str, SessionState> = HashMap::new();
    let mut facts = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let context = request.context;
        let compaction = context.compaction.is_some();
        let user_turn = context.input_trigger.as_deref() == Some("user_message");
        let first = !sessions.contains_key(context.session_id.as_str());
        let inherited_prompt = if first && context.parent_session_id.is_some() {
            spawning_prompt(requests, index, &facts, &sessions)
        } else {
            None
        };
        let state = sessions.entry(context.session_id.as_str()).or_default();
        if first || (user_turn && !compaction) {
            state.turns += 1;
            state.turn_id = stable_uuid(&[&context.session_id, "turn", &state.turns.to_string()]);
            if first || context.parent_session_id.is_none() {
                state.prompt_id = inherited_prompt.unwrap_or_else(|| state.turn_id.clone());
            }
        }
        let mut context_compacted = None;
        if compaction {
            state.compacting = Some(compaction_trigger(context));
            state.pending_tools.clear();
        } else if let Some(trigger) = state.compacting.take() {
            state.window += 1;
            if context.parent_session_id.is_none() {
                context_compacted = trigger;
            }
        }
        let tools = if !compaction && context.input_trigger.as_deref() == Some("tool_result") {
            std::mem::take(&mut state.pending_tools)
        } else {
            Vec::new()
        };
        state.pending_tools = request
            .launched_tools
            .iter()
            .map(|(name, ms)| ((*name).to_string(), *ms))
            .collect();
        facts.push(RequestFacts {
            turn_id: state.turn_id.clone(),
            prompt_id: state.prompt_id.clone(),
            window: state.window,
            context_compacted,
            tools,
        });
    }

    requests
        .iter()
        .zip(&facts)
        .map(|(request, facts)| match dialect {
            HeaderDialect::ClaudeCode => claude(request.context, facts, &lineage),
            HeaderDialect::Codex => Ok(codex(request.context, facts, &lineage)),
            HeaderDialect::None => Ok(Vec::new()),
        })
        .collect()
}

/// The oracle's length-prefixed SHA-256 identity, rendered as a random-format UUID.
///
/// This is the oracle's `agent-loadgen/harness-id/v1` derivation. It is an
/// external contract: changing it changes every wire session ID.
#[must_use]
pub fn stable_uuid(parts: &[&str]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"agent-loadgen/harness-id/v1");
    for part in parts {
        digest.update((part.len() as u64).to_le_bytes());
        digest.update(part.as_bytes());
    }
    let digest = digest.finalize();
    let mut bytes = [0_u8; 16];
    for (slot, byte) in bytes.iter_mut().zip(digest.iter()) {
        *slot = *byte;
    }
    // The oracle's `Uuid::Builder::from_random_bytes` sets version 4 and the
    // RFC 4122 variant before formatting.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    hyphenated_uuid(&bytes)
}

/// Lowercase `8-4-4-4-12` hex, matching the `uuid` crate's `Display`.
fn hyphenated_uuid(bytes: &[u8; 16]) -> String {
    let mut rendered = String::with_capacity(36);
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            rendered.push('-');
        }
        rendered.push(lower_hex_digit(byte >> 4));
        rendered.push(lower_hex_digit(byte & 0x0f));
    }
    rendered
}

/// One lowercase hexadecimal digit for a nibble in `0..=15`.
fn lower_hex_digit(nibble: u8) -> char {
    if nibble < 10 {
        char::from(b'0' + nibble)
    } else {
        char::from(b'a' + (nibble - 10))
    }
}

#[derive(Default)]
struct SessionState {
    turns: usize,
    turn_id: String,
    prompt_id: String,
    window: usize,
    /// Set while a compaction run is in progress, holding its known trigger.
    compacting: Option<Option<&'static str>>,
    pending_tools: Vec<(String, u64)>,
}

struct RequestFacts {
    turn_id: String,
    prompt_id: String,
    window: usize,
    context_compacted: Option<&'static str>,
    tools: Vec<(String, u64)>,
}

/// A child's first request serves the prompt of the parent request that spawned it.
fn spawning_prompt(
    requests: &[HeaderInput<'_>],
    index: usize,
    facts: &[RequestFacts],
    sessions: &HashMap<&str, SessionState>,
) -> Option<String> {
    let parent = requests[index].context.parent_session_id.as_deref()?;
    requests[index]
        .dependencies
        .iter()
        .rev()
        .find(|dependency| requests[**dependency].context.session_id == parent)
        .map(|dependency| facts[*dependency].prompt_id.clone())
        .or_else(|| sessions.get(parent).map(|state| state.prompt_id.clone()))
}

/// The trigger vocabulary Claude Code and Codex share: `auto`, `manual`, `reactive`.
fn compaction_trigger(context: &AgentContext) -> Option<&'static str> {
    match context.compaction.as_ref()?.get("trigger")?.as_str()? {
        "auto" => Some("auto"),
        "manual" => Some("manual"),
        "reactive" => Some("reactive"),
        _ => None,
    }
}

fn claude(context: &AgentContext, facts: &RequestFacts, lineage: &Lineage<'_>) -> Result<Headers> {
    let root = lineage.root(&context.session_id)?;
    let mut headers = vec![header("x-claude-code-session-id", root)];
    let parent = context.parent_session_id.as_deref();
    if let Some(parent) = parent {
        headers.push(header("x-claude-code-agent-id", &context.session_id));
        if parent != root {
            headers.push(header("x-claude-code-parent-agent-id", parent));
        }
    }
    let compaction = context.compaction.is_some();
    let class = match (compaction, parent) {
        (true, _) => "compaction",
        (false, Some(_)) => "subagent",
        (false, None) => "main",
    };
    headers.push(header("x-claude-code-request-class", class));
    if class == "subagent" {
        // The Task tool's default agent; generated children have no roles.
        headers.push(header("x-claude-code-agent-type", "general-purpose"));
    }
    if compaction && let Some(trigger) = compaction_trigger(context) {
        headers.push(header("x-claude-code-compaction", trigger));
    }
    if let Some(trigger) = facts.context_compacted {
        headers.push(header("x-claude-code-context-compacted", trigger));
    }
    if let Some(value) = tool_durations(&facts.tools) {
        headers.push(header("x-claude-code-prev-tool-durations", &value));
    }
    headers.push(header("x-claude-code-prompt-id", &facts.prompt_id));
    Ok(headers)
}

fn codex(context: &AgentContext, facts: &RequestFacts, lineage: &Lineage<'_>) -> Headers {
    let thread = context.session_id.as_str();
    let session = lineage.known_root(thread);
    let window_id = format!("{thread}:{}", facts.window);
    // The oracle's `serde_json` is built without `preserve_order`, so its maps
    // serialize in sorted key order. This workspace unifies `serde_json` with
    // `preserve_order`, so the order is imposed explicitly here: a `BTreeMap`
    // sorts the keys, and collecting it into `Map` keeps that order.
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    metadata.insert("session_id".to_string(), json!(session));
    metadata.insert("thread_id".to_string(), json!(thread));
    metadata.insert("turn_id".to_string(), json!(facts.turn_id));
    metadata.insert("window_id".to_string(), json!(window_id));
    metadata.insert("window_number".to_string(), json!(facts.window));
    let mut headers = vec![
        header("originator", "codex_cli_rs"),
        header("session-id", session),
        header("thread-id", thread),
        header("x-client-request-id", thread),
        header("x-codex-window-id", &window_id),
    ];
    if let Some(parent) = &context.parent_session_id {
        headers.push(header("x-codex-parent-thread-id", parent));
        headers.push(header("x-openai-subagent", "collab_spawn"));
        metadata.insert("parent_thread_id".to_string(), json!(parent));
        metadata.insert("subagent_kind".to_string(), json!("thread_spawn"));
    }
    if let Some(compaction) = &context.compaction {
        metadata.insert("request_kind".to_string(), json!("compaction"));
        metadata.insert("compaction".to_string(), codex_compaction(compaction));
    } else {
        metadata.insert("request_kind".to_string(), json!("turn"));
    }
    let metadata: Map<String, Value> = metadata.into_iter().collect();
    headers.push(header(
        "x-codex-turn-metadata",
        &Value::Object(metadata).to_string(),
    ));
    headers
}

/// Keep only Codex's compaction vocabulary, in sorted key order.
fn codex_compaction(compaction: &Value) -> Value {
    let mut fields: BTreeMap<String, Value> = BTreeMap::new();
    for key in ["trigger", "reason", "implementation", "phase", "strategy"] {
        if let Some(value) = compaction.get(key) {
            fields.insert(key.to_string(), value.clone());
        }
    }
    let fields: Map<String, Value> = fields.into_iter().collect();
    Value::Object(fields)
}

fn header(name: &str, value: &str) -> (String, String) {
    (name.to_string(), value.to_string())
}

/// Claude Code's names for the generic profile tool classes.
fn claude_tool_name(class: &str) -> &str {
    match class {
        "read" => "Read",
        "search" => "Grep",
        "shell" => "Bash",
        "patch" => "Edit",
        "network" => "WebFetch",
        "orchestration" => "TodoWrite",
        other => other,
    }
}

/// `<name>=<ms>;...` with percent-encoded names, at most 32 entries and 4096 bytes.
fn tool_durations(tools: &[(String, u64)]) -> Option<String> {
    let mut value = String::new();
    for (name, duration_ms) in tools.iter().take(32) {
        let mut entry = percent_encode_name(claude_tool_name(name));
        entry.push('=');
        entry.push_str(&duration_ms.to_string());
        let separator = usize::from(!value.is_empty());
        if value.len() + separator + entry.len() > 4096 {
            break;
        }
        if separator != 0 {
            value.push(';');
        }
        value.push_str(&entry);
    }
    (!value.is_empty()).then_some(value)
}

/// Percent-encodes a tool name the way the oracle does.
///
/// Visible ASCII (`!` through `~`) survives except `%`, `;`, `=` and `,`; every other byte
/// becomes `%XX` in uppercase hex.
fn percent_encode_name(name: &str) -> String {
    let mut encoded = String::with_capacity(name.len());
    for byte in name.bytes() {
        if (b'!'..=b'~').contains(&byte) && !matches!(byte, b'%' | b';' | b'=' | b',') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(upper_hex_digit(byte >> 4));
            encoded.push(upper_hex_digit(byte & 0x0f));
        }
    }
    encoded
}

/// One uppercase hexadecimal digit for a nibble in `0..=15`.
fn upper_hex_digit(nibble: u8) -> char {
    if nibble < 10 {
        char::from(b'0' + nibble)
    } else {
        char::from(b'A' + (nibble - 10))
    }
}

/// Session parents for one workload, used to find each tree's root session.
struct Lineage<'a> {
    parents: HashMap<&'a str, Option<&'a str>>,
}

impl<'a> Lineage<'a> {
    fn new(requests: &[HeaderInput<'a>]) -> Result<Self> {
        let mut parents = HashMap::new();
        for request in requests {
            let session = request.context.session_id.as_str();
            let parent = request.context.parent_session_id.as_deref();
            if parents
                .insert(session, parent)
                .is_some_and(|previous| previous != parent)
            {
                return Err(Error::HarnessLineage {
                    message: format!("session {session} has conflicting parents"),
                });
            }
        }
        Ok(Self { parents })
    }

    /// The root of `session`'s tree. A missing ancestor is ambiguous, because
    /// it might itself be a subagent.
    fn root(&self, session: &'a str) -> Result<&'a str> {
        let mut current = session;
        for _ in 0..=self.parents.len() {
            match self.parents.get(current) {
                Some(Some(parent)) => current = parent,
                Some(None) => return Ok(current),
                None => {
                    return Err(Error::HarnessLineage {
                        message: format!(
                            "cannot resolve the Claude Code session root of {session}: ancestor {current} is not in the workload; include the complete session tree or use --agent-harness-headers codex"
                        ),
                    });
                }
            }
        }
        Err(Error::HarnessLineage {
            message: format!("session lineage contains a cycle at {session}"),
        })
    }

    /// The topmost ancestor present in this workload.
    fn known_root(&self, session: &'a str) -> &'a str {
        let mut current = session;
        for _ in 0..=self.parents.len() {
            match self.parents.get(current) {
                Some(Some(parent)) if self.parents.contains_key(parent) => current = parent,
                _ => break,
            }
        }
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(session: &str, parent: Option<&str>, trigger: &str) -> AgentContext {
        AgentContext {
            session_id: session.to_string(),
            parent_session_id: parent.map(str::to_string),
            compaction: None,
            input_trigger: Some(trigger.to_string()),
        }
    }

    fn value<'a>(headers: &'a Headers, name: &str) -> Option<&'a str> {
        headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn inputs<'a>(
        contexts: &'a [AgentContext],
        dependencies: &'a [Vec<usize>],
    ) -> Vec<HeaderInput<'a>> {
        contexts
            .iter()
            .zip(dependencies)
            .map(|(context, dependencies)| HeaderInput {
                context,
                dependencies,
                launched_tools: Vec::new(),
            })
            .collect()
    }

    #[test]
    fn none_dialect_renders_one_empty_header_list_per_request() {
        let contexts = [
            context("root", None, "user_message"),
            context("child", Some("root"), "user_message"),
        ];
        let dependencies = [vec![], vec![0]];
        // Even an incomplete lineage renders nothing rather than failing.
        let headers = render(HeaderDialect::None, &inputs(&contexts, &dependencies)).unwrap();
        assert_eq!(headers, vec![Vec::new(), Vec::new()]);
        assert!(render(HeaderDialect::None, &[]).unwrap().is_empty());
    }

    #[test]
    fn claude_lineage_uses_the_root_session_and_nested_parents_only() {
        let contexts = [
            context("root", None, "user_message"),
            context("child", Some("root"), "user_message"),
            context("nested", Some("child"), "user_message"),
            context("root", None, "tool_result"),
            context("other", None, "user_message"),
        ];
        let dependencies = [vec![], vec![0], vec![1], vec![0], vec![]];
        let headers = render(HeaderDialect::ClaudeCode, &inputs(&contexts, &dependencies)).unwrap();
        let expected = [
            ("root", None, None, "main"),
            ("root", Some("child"), None, "subagent"),
            ("root", Some("nested"), Some("child"), "subagent"),
            ("root", None, None, "main"),
            ("other", None, None, "main"),
        ];
        for (headers, (session, agent, parent, class)) in headers.iter().zip(expected) {
            assert_eq!(value(headers, "x-claude-code-session-id"), Some(session));
            assert_eq!(value(headers, "x-claude-code-agent-id"), agent);
            assert_eq!(value(headers, "x-claude-code-parent-agent-id"), parent);
            assert_eq!(value(headers, "x-claude-code-request-class"), Some(class));
            assert_eq!(
                value(headers, "x-claude-code-agent-type"),
                agent.map(|_| "general-purpose")
            );
            assert!(
                headers
                    .iter()
                    .all(|(name, _)| !name.starts_with("x-dynamo-"))
            );
        }
        // Children serve the prompt that spawned them; another root has its own.
        let prompt = value(&headers[0], "x-claude-code-prompt-id").unwrap();
        assert!(is_uuid(prompt));
        for headers in &headers[1..4] {
            assert_eq!(value(headers, "x-claude-code-prompt-id"), Some(prompt));
        }
        assert_ne!(value(&headers[4], "x-claude-code-prompt-id"), Some(prompt));
    }

    #[test]
    fn claude_rejects_ambiguous_lineage_but_codex_uses_the_known_root() {
        let contexts = [context("child", Some("root"), "user_message")];
        let dependencies = [vec![]];
        let requests = inputs(&contexts, &dependencies);
        let error = render(HeaderDialect::ClaudeCode, &requests).unwrap_err();
        assert!(error.to_string().contains("ancestor root"));
        let headers = render(HeaderDialect::Codex, &requests).unwrap();
        assert_eq!(value(&headers[0], "session-id"), Some("child"));
        assert_eq!(value(&headers[0], "x-codex-parent-thread-id"), Some("root"));

        let conflicting = [
            context("child", Some("root"), "user_message"),
            context("child", None, "tool_result"),
        ];
        let dependencies = [vec![], vec![0]];
        assert!(
            render(HeaderDialect::Codex, &inputs(&conflicting, &dependencies))
                .unwrap_err()
                .to_string()
                .contains("conflicting parents")
        );
    }

    #[test]
    fn compaction_marks_the_attempts_and_the_next_main_turn_once() {
        let mut attempt = context("root", None, "other");
        attempt.compaction =
            Some(json!({"trigger": "auto", "phase": "pre_turn", "operation_id": "op"}));
        let contexts = [
            context("root", None, "user_message"),
            attempt.clone(),
            attempt,
            context("root", None, "other"),
            context("root", None, "user_message"),
        ];
        let dependencies = [vec![], vec![0], vec![1], vec![2], vec![3]];
        let requests = inputs(&contexts, &dependencies);
        let claude = render(HeaderDialect::ClaudeCode, &requests).unwrap();
        for index in [1, 2] {
            assert_eq!(
                value(&claude[index], "x-claude-code-request-class"),
                Some("compaction")
            );
            assert_eq!(
                value(&claude[index], "x-claude-code-compaction"),
                Some("auto")
            );
        }
        let compacted = claude
            .iter()
            .map(|headers| value(headers, "x-claude-code-context-compacted"))
            .collect::<Vec<_>>();
        assert_eq!(compacted, [None, None, None, Some("auto"), None]);

        let codex = render(HeaderDialect::Codex, &requests).unwrap();
        let windows = codex
            .iter()
            .map(|headers| value(headers, "x-codex-window-id").unwrap())
            .collect::<Vec<_>>();
        assert_eq!(windows, ["root:0", "root:0", "root:0", "root:1", "root:1"]);
        let metadata: Value =
            serde_json::from_str(value(&codex[1], "x-codex-turn-metadata").unwrap()).unwrap();
        assert_eq!(metadata["request_kind"], "compaction");
        assert_eq!(
            metadata["compaction"],
            json!({"trigger": "auto", "phase": "pre_turn"})
        );
        let turn: Value =
            serde_json::from_str(value(&codex[3], "x-codex-turn-metadata").unwrap()).unwrap();
        assert_eq!(turn["request_kind"], "turn");
        assert_eq!(turn["window_id"], "root:1");
        // A compaction continues the current turn; a user message starts the next.
        assert_eq!(metadata["turn_id"], turn["turn_id"]);
        let next: Value =
            serde_json::from_str(value(&codex[4], "x-codex-turn-metadata").unwrap()).unwrap();
        assert_ne!(next["turn_id"], turn["turn_id"]);
    }

    #[test]
    fn context_compacted_is_root_session_only() {
        let mut child_attempt = context("child", Some("root"), "other");
        child_attempt.compaction = Some(json!({"trigger": "reactive"}));
        let mut root_attempt = context("root", None, "other");
        root_attempt.compaction = Some(json!({"trigger": "manual"}));
        let contexts = [
            context("root", None, "user_message"),
            context("child", Some("root"), "user_message"),
            child_attempt,
            context("child", Some("root"), "other"),
            root_attempt,
            context("root", None, "other"),
        ];
        let dependencies = [vec![], vec![0], vec![1], vec![2], vec![3], vec![4]];
        let headers = render(HeaderDialect::ClaudeCode, &inputs(&contexts, &dependencies)).unwrap();
        let compacted = headers
            .iter()
            .map(|headers| value(headers, "x-claude-code-context-compacted"))
            .collect::<Vec<_>>();
        // The child's compaction closes on the child's next request, which must
        // not carry the marker; only the root's does.
        assert_eq!(compacted, [None, None, None, None, None, Some("manual")]);
    }

    #[test]
    fn tool_durations_follow_the_consuming_request_only() {
        let contexts = [
            context("root", None, "user_message"),
            context("root", None, "tool_result"),
            context("root", None, "user_message"),
        ];
        let dependencies = [vec![], vec![0], vec![1]];
        let mut requests = inputs(&contexts, &dependencies);
        requests[0].launched_tools = vec![("shell", 742), ("read", 9)];
        requests[1].launched_tools = vec![("search", 30)];
        let headers = render(HeaderDialect::ClaudeCode, &requests).unwrap();
        assert_eq!(
            value(&headers[0], "x-claude-code-prev-tool-durations"),
            None
        );
        assert_eq!(
            value(&headers[1], "x-claude-code-prev-tool-durations"),
            Some("Bash=742;Read=9")
        );
        // A new user prompt never carries the previous batch.
        assert_eq!(
            value(&headers[2], "x-claude-code-prev-tool-durations"),
            None
        );
        assert_ne!(
            value(&headers[1], "x-claude-code-prompt-id"),
            value(&headers[2], "x-claude-code-prompt-id")
        );
    }

    #[test]
    fn tool_durations_are_omitted_on_compaction_joins_retries_and_new_prompts() {
        let mut attempt = context("root", None, "other");
        attempt.compaction = Some(json!({"trigger": "auto"}));
        let contexts = [
            context("root", None, "user_message"),
            context("child", Some("root"), "user_message"),
            attempt,
            context("root", None, "retry"),
            context("root", None, "user_message"),
        ];
        let dependencies = [vec![], vec![0], vec![1], vec![2], vec![3]];
        let mut requests = inputs(&contexts, &dependencies);
        requests[0].launched_tools = vec![("shell", 742)];
        let headers = render(HeaderDialect::ClaudeCode, &requests).unwrap();
        // The subagent join, the compaction attempt, the retried batch and the
        // new prompt all drop the parent's pending durations.
        assert_eq!(
            headers
                .iter()
                .map(|headers| value(headers, "x-claude-code-prev-tool-durations"))
                .collect::<Vec<_>>(),
            [None, None, None, None, None]
        );
        // The same batch is present on a consuming `tool_result` request.
        let contexts = [
            context("root", None, "user_message"),
            context("root", None, "tool_result"),
        ];
        let dependencies = [vec![], vec![0]];
        let mut requests = inputs(&contexts, &dependencies);
        requests[0].launched_tools = vec![("shell", 742)];
        let headers = render(HeaderDialect::ClaudeCode, &requests).unwrap();
        assert_eq!(
            value(&headers[1], "x-claude-code-prev-tool-durations"),
            Some("Bash=742")
        );
        // A retried batch reaches the renderer as an empty `launched_tools`, so
        // the consuming request carries nothing. The oracle drops the batch in
        // its generated-replay caller, not in `render`.
        let mut requests = inputs(&contexts, &dependencies);
        requests[0].launched_tools = Vec::new();
        let headers = render(HeaderDialect::ClaudeCode, &requests).unwrap();
        assert_eq!(
            value(&headers[1], "x-claude-code-prev-tool-durations"),
            None
        );
    }

    #[test]
    fn tool_durations_encode_names_and_cap_whole_entries() {
        let tools = vec![("custom tool".to_string(), 1), ("% ;=,é\n".to_string(), 10)];
        assert_eq!(
            tool_durations(&tools).unwrap(),
            "custom%20tool=1;%25%20%3B%3D%2C%C3%A9%0A=10"
        );
        let many = vec![("shell".to_string(), 1); 40];
        assert_eq!(tool_durations(&many).unwrap().split(';').count(), 32);
        let exact = ("x".repeat(4094), 1);
        assert_eq!(
            tool_durations(&[exact, many[0].clone()]).unwrap().len(),
            4096
        );
        assert!(tool_durations(&[("x".repeat(4095), 1)]).is_none());
        assert!(tool_durations(&[]).is_none());
    }

    #[test]
    fn claude_tool_class_names_map_to_the_harness_tools() {
        for (class, harness) in [
            ("read", "Read"),
            ("search", "Grep"),
            ("shell", "Bash"),
            ("patch", "Edit"),
            ("network", "WebFetch"),
            ("orchestration", "TodoWrite"),
            ("custom", "custom"),
        ] {
            assert_eq!(claude_tool_name(class), harness);
        }
    }

    #[test]
    fn codex_children_carry_spawn_lineage() {
        let contexts = [
            context("root", None, "user_message"),
            context("child", Some("root"), "user_message"),
        ];
        let dependencies = [vec![], vec![0]];
        let headers = render(HeaderDialect::Codex, &inputs(&contexts, &dependencies)).unwrap();
        assert_eq!(value(&headers[0], "originator"), Some("codex_cli_rs"));
        assert_eq!(value(&headers[0], "x-openai-subagent"), None);
        let child = &headers[1];
        assert_eq!(value(child, "session-id"), Some("root"));
        assert_eq!(value(child, "thread-id"), Some("child"));
        assert_eq!(value(child, "x-client-request-id"), Some("child"));
        assert_eq!(value(child, "x-codex-parent-thread-id"), Some("root"));
        assert_eq!(value(child, "x-openai-subagent"), Some("collab_spawn"));
        let metadata: Value =
            serde_json::from_str(value(child, "x-codex-turn-metadata").unwrap()).unwrap();
        assert_eq!(metadata["session_id"], "root");
        assert_eq!(metadata["parent_thread_id"], "root");
        assert_eq!(metadata["subagent_kind"], "thread_spawn");
    }

    #[test]
    fn codex_turn_metadata_serializes_sorted_keys() {
        let mut attempt = context("root", None, "other");
        attempt.compaction = Some(json!({
            "trigger": "auto",
            "reason": "context_full",
            "implementation": "native",
            "phase": "pre_turn",
            "strategy": "summarize",
            "operation_id": "dropped",
        }));
        let contexts = [context("root", None, "user_message"), attempt];
        let dependencies = [vec![], vec![0]];
        let headers = render(HeaderDialect::Codex, &inputs(&contexts, &dependencies)).unwrap();
        assert_eq!(
            value(&headers[1], "x-codex-turn-metadata"),
            Some(concat!(
                r#"{"compaction":{"implementation":"native","phase":"pre_turn","#,
                r#""reason":"context_full","strategy":"summarize","trigger":"auto"},"#,
                r#""request_kind":"compaction","session_id":"root","thread_id":"root","#,
                r#""turn_id":"9c31489f-cead-48ad-b7d9-5c7a6498b2ec","window_id":"root:0","#,
                r#""window_number":0}"#,
            ))
        );
    }

    #[test]
    fn stable_uuid_is_deterministic_and_random_format() {
        let first = stable_uuid(&["run", "session"]);
        assert_eq!(first, "2646e6ae-3c33-4bc5-9749-fcff20cedbb2");
        assert_eq!(first, stable_uuid(&["run", "session"]));
        assert_ne!(first, stable_uuid(&["session", "run"]));
        assert_ne!(first, stable_uuid(&["run", "session", ""]));
        assert!(is_uuid(&first));
        assert_eq!(
            stable_uuid(&["nonce:profiling", "tree-0000"]),
            "c72b5495-0a48-4fe2-828a-01d849ced8b5"
        );
    }

    #[test]
    fn managed_header_names_are_case_insensitive() {
        assert!(is_managed_header("X-Request-ID"));
        assert!(is_managed_header("X-Claude-Code-Prompt-ID"));
        assert!(is_managed_header("thread-id"));
        assert!(!is_managed_header("x-claude-code-future-hint"));
        assert!(!is_managed_header("authorization"));
    }

    /// A random-format UUID: 36 characters of lowercase hex with hyphens at 8/13/18/23,
    /// version 4 and the RFC 4122 variant.
    fn is_uuid(value: &str) -> bool {
        let bytes = value.as_bytes();
        if bytes.len() != 36 {
            return false;
        }
        for (index, byte) in bytes.iter().enumerate() {
            let expected = if matches!(index, 8 | 13 | 18 | 23) {
                *byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(byte)
            };
            if !expected {
                return false;
            }
        }
        bytes[14] == b'4' && matches!(bytes[19], b'8' | b'9' | b'a' | b'b')
    }
}
