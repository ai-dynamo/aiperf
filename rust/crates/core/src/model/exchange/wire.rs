// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire message types for graph execution.
//!
//! These types are shared between the exchange vocabulary's consumers and
//! the graph execution layer.

use bytes::{BufMut, BytesMut};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// One unit of conversation content in a dialect's request. Content-addressed in
/// the segment store (via its `Serialize` form) and round-tripped through graph
/// channels (via `Serialize`/`Deserialize`).
pub trait WireMessage:
    Clone + Serialize + DeserializeOwned + std::fmt::Debug + PartialEq + 'static
{
    /// Conversation role (`"user"`/`"assistant"`/`"system"`), used for segment
    /// framing and history merging. Role-less dialects may return `""`.
    fn role(&self) -> &str;

    /// Build an assistant message carrying `text` (for splicing a reply into
    /// successor prompts). Structured-only dialects can wrap `text` as they see fit.
    fn assistant(text: String) -> Self;
}

/// The OpenAI chat-completions message: `{ "role", "content" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChatMessage {
    pub role: String,
    pub content: String,
}

impl OpenAiChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        OpenAiChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Builds a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// Builds a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
}

impl WireMessage for OpenAiChatMessage {
    fn role(&self) -> &str {
        &self.role
    }
    fn assistant(text: String) -> Self {
        OpenAiChatMessage {
            role: "assistant".to_string(),
            content: text,
        }
    }
}

/// Maximum UTF-8 byte length of a tool-call identifier, matching Chat capture.
pub const MAX_CHAT_IDENTIFIER_BYTES: usize = 256;

/// A closed conversation role for tool-calling chat messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// An instruction at system priority.
    System,
    /// An instruction at developer priority.
    Developer,
    /// User-authored input.
    User,
    /// A model-authored reply or tool invocation.
    Assistant,
    /// The result of a tool invocation.
    Tool,
}

/// A free-form text-message role was not one of the closed chat roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("unknown chat message role")]
pub struct ChatRoleError;

impl TryFrom<&str> for ChatRole {
    type Error = ChatRoleError;

    fn try_from(role: &str) -> Result<Self, Self::Error> {
        match role {
            "system" => Ok(Self::System),
            "developer" => Ok(Self::Developer),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            _ => Err(ChatRoleError),
        }
    }
}

/// Provider-authored or minted tool-call identity, validated on construction and decode.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ToolCallId(String);

/// A tool-call identifier was outside the inclusive 1..=256 UTF-8 byte bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("tool-call identifier must contain 1..=256 UTF-8 bytes")]
pub struct ToolCallIdError;

impl ToolCallId {
    /// Validate a provider identifier or a minted `c{turn}.{idx}` identifier.
    pub fn new(id: impl Into<String>) -> Result<Self, ToolCallIdError> {
        let id = id.into();
        if id.is_empty() || id.len() > MAX_CHAT_IDENTIFIER_BYTES {
            return Err(ToolCallIdError);
        }
        Ok(Self(id))
    }

    /// Borrow the validated identifier without allocation.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ToolCallId {
    type Error = ToolCallIdError;

    fn try_from(id: String) -> Result<Self, Self::Error> {
        Self::new(id)
    }
}

/// Supported OpenAI tool-call discriminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolCallKind {
    /// A named function invocation.
    Function,
}

/// Function name and provider JSON argument text; arguments are not re-encoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallFunction {
    /// The named tool selected by the provider.
    pub name: String,
    /// The provider's JSON text, retained verbatim rather than parsed into a value.
    pub arguments: String,
}

/// One complete tool invocation in the OpenAI message shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallWire {
    /// Identity used by the corresponding tool-result message.
    pub id: ToolCallId,
    /// The wire `type` discriminator; only `function` is supported.
    #[serde(rename = "type")]
    pub kind: ToolCallKind,
    /// The selected function and its argument text.
    pub function: ToolCallFunction,
}

/// Tool-calling chat message for capture, history, and trajectory storage.
///
/// This is deliberately separate from the content-addressed [`OpenAiChatMessage`].
/// Derived serde is the artifact form; providers receive [`Self::write_request_wire`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    /// Conversation role, lowercase on the wire.
    pub role: ChatRole,
    /// Optional text content, always a JSON string rather than a byte array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Complete tool invocations carried by an assistant reply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallWire>,
    /// Identity of the invocation answered by a tool-result message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<ToolCallId>,
    /// Captured reasoning, retained in artifacts independently of request replay policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

/// Provider request projection dialect; v1 supports only OpenAI Chat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDialect {
    /// OpenAI Chat accepts no replayed reasoning field in v1.
    OpenAi,
}

impl ChatDialect {
    /// Whether this dialect accepts a reasoning field in request messages.
    pub fn accepts_reasoning(self) -> bool {
        match self {
            Self::OpenAi => false,
        }
    }
}

impl ChatMessage {
    /// Append one provider request message without mutating the artifact message.
    ///
    /// Reasoning requires both explicit replay opt-in and dialect support. OpenAI
    /// accepts none in v1, even when `replay_reasoning` is true.
    #[expect(
        clippy::expect_used,
        reason = "invariant: BytesMut's writer cannot fail and this closed projection has only derived string/enum serializers, so JSON encoding cannot fail"
    )]
    pub fn write_request_wire(
        &self,
        dialect: ChatDialect,
        replay_reasoning: bool,
        out: &mut BytesMut,
    ) {
        #[derive(Serialize)]
        struct RequestMessage<'a> {
            role: ChatRole,
            #[serde(skip_serializing_if = "Option::is_none")]
            content: Option<&'a str>,
            #[serde(skip_serializing_if = "<[ToolCallWire]>::is_empty")]
            tool_calls: &'a [ToolCallWire],
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_call_id: Option<&'a ToolCallId>,
            #[serde(skip_serializing_if = "Option::is_none")]
            reasoning: Option<&'a str>,
        }
        let request = RequestMessage {
            role: self.role,
            content: self.content.as_deref(),
            tool_calls: &self.tool_calls,
            tool_call_id: self.tool_call_id.as_ref(),
            reasoning: self
                .reasoning
                .as_deref()
                .filter(|_| replay_reasoning && dialect.accepts_reasoning()),
        };
        // BytesMut's growable writer cannot return an I/O error. This closed
        // projection contains only derived string/enum serializers, no fallible
        // custom serializer, floats, or map keys, so JSON encoding cannot fail.
        serde_json::to_writer(out.writer(), &request)
            .expect("closed chat request serialization into BytesMut is infallible");
    }
}

impl TryFrom<&OpenAiChatMessage> for ChatMessage {
    type Error = ChatRoleError;

    fn try_from(message: &OpenAiChatMessage) -> Result<Self, Self::Error> {
        Ok(Self {
            role: ChatRole::try_from(message.role.as_str())?,
            content: Some(message.content.clone()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_message() -> ChatMessage {
        ChatMessage {
            role: ChatRole::Assistant,
            content: Some("quote\" slash\\ newline\n unicode λ".into()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("c0.0").unwrap(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "bash".into(),
                    arguments: "{ \"command\": \"printf λ\" }".into(),
                },
            }],
            tool_call_id: None,
            reasoning: Some("captured reasoning".into()),
        }
    }

    #[test]
    fn chat_message_artifact_golden_and_round_trip() {
        let message = tool_message();
        let golden = r#"{"role":"assistant","content":"quote\" slash\\ newline\n unicode λ","tool_calls":[{"id":"c0.0","type":"function","function":{"name":"bash","arguments":"{ \"command\": \"printf λ\" }"}}],"reasoning":"captured reasoning"}"#;
        assert_eq!(serde_json::to_string(&message).unwrap(), golden);
        assert_eq!(
            serde_json::from_str::<ChatMessage>(golden).unwrap(),
            message
        );
        let value = serde_json::to_value(&message).unwrap();
        assert!(value["content"].is_string());
        assert!(value["tool_calls"][0]["function"]["arguments"].is_string());
    }

    #[test]
    fn all_roles_round_trip_and_text_conversion_is_lossless() {
        for role in ["system", "developer", "user", "assistant", "tool"] {
            let text = OpenAiChatMessage::new(role, "λ\n\"\\");
            let message = ChatMessage::try_from(&text).unwrap();
            let golden = serde_json::to_string(&text).unwrap();
            assert_eq!(serde_json::to_string(&message).unwrap(), golden);
            assert_eq!(
                serde_json::from_str::<ChatMessage>(&golden).unwrap(),
                message
            );
            assert_eq!(message.content.as_deref(), Some(text.content.as_str()));
            assert_eq!(
                serde_json::to_string(&message.role).unwrap(),
                format!("\"{role}\"")
            );
        }
        for role in ["", "USER", "unknown", " user"] {
            assert!(ChatMessage::try_from(&OpenAiChatMessage::new(role, "text")).is_err());
        }
    }

    #[test]
    fn optional_fields_are_absent_and_unknown_or_wrong_shapes_refused() {
        let minimal = r#"{"role":"developer"}"#;
        let message: ChatMessage = serde_json::from_str(minimal).unwrap();
        assert_eq!(serde_json::to_string(&message).unwrap(), minimal);
        for invalid in [
            r#"{"role":"user","extra":1}"#,
            r#"{"role":"user","content":[104,105]}"#,
            r#"{"role":"unknown"}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c0.0","type":"custom","function":{"name":"bash","arguments":"{}"}}]}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c0.0","type":"function","function":{"name":"bash","arguments":{}}}]}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c0.0","type":"function","extra":1,"function":{"name":"bash","arguments":"{}"}}]}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c0.0","type":"function","function":{"name":"bash","arguments":"{}","extra":1}}]}"#,
        ] {
            assert!(
                serde_json::from_str::<ChatMessage>(invalid).is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn tool_call_id_bounds_apply_to_construction_and_deserialize() {
        for valid in ["x".into(), "x".repeat(256), "λ".repeat(128)] {
            let id = ToolCallId::new(valid.clone()).unwrap();
            assert_eq!(id.as_str(), valid);
            let encoded = serde_json::to_string(&valid).unwrap();
            assert_eq!(serde_json::to_string(&id).unwrap(), encoded);
            assert_eq!(serde_json::from_str::<ToolCallId>(&encoded).unwrap(), id);
        }
        for invalid in [String::new(), "x".repeat(257), "λ".repeat(129)] {
            assert!(ToolCallId::new(invalid.clone()).is_err());
            assert!(ToolCallId::try_from(invalid.clone()).is_err());
            let encoded = serde_json::to_string(&invalid).unwrap();
            assert!(serde_json::from_str::<ToolCallId>(&encoded).is_err());
            let result_message = format!(r#"{{"role":"tool","tool_call_id":{encoded}}}"#);
            assert!(serde_json::from_str::<ChatMessage>(&result_message).is_err());
        }
    }

    #[test]
    fn request_golden_omits_reasoning_even_when_replay_is_enabled() {
        let message = tool_message();
        let golden = r#"{"role":"assistant","content":"quote\" slash\\ newline\n unicode λ","tool_calls":[{"id":"c0.0","type":"function","function":{"name":"bash","arguments":"{ \"command\": \"printf λ\" }"}}]}"#;
        assert!(!ChatDialect::OpenAi.accepts_reasoning());
        for replay_reasoning in [false, true] {
            let mut out = BytesMut::from(&b"prefix"[..]);
            message.write_request_wire(ChatDialect::OpenAi, replay_reasoning, &mut out);
            assert_eq!(&out[..6], b"prefix");
            assert_eq!(&out[6..], golden.as_bytes());
            let decoded: ChatMessage = serde_json::from_slice(&out[6..]).unwrap();
            assert_eq!(decoded.tool_calls, message.tool_calls);
            assert_eq!(decoded.content, message.content);
            assert_eq!(decoded.reasoning, None);
            assert_eq!(message.reasoning.as_deref(), Some("captured reasoning"));
        }
    }

    #[test]
    fn request_tool_result_and_minimal_message_goldens() {
        for golden in [
            r#"{"role":"tool","content":"done","tool_call_id":"c0.0"}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c0.0","type":"function","function":{"name":"bash","arguments":"{}"}}]}"#,
            r#"{"role":"developer"}"#,
            r#"{"role":"user","content":""}"#,
        ] {
            let message: ChatMessage = serde_json::from_str(golden).unwrap();
            let mut out = BytesMut::new();
            message.write_request_wire(ChatDialect::OpenAi, false, &mut out);
            assert_eq!(out.as_ref(), golden.as_bytes());
        }
    }

    #[test]
    fn text_segment_wire_golden_stays_unchanged() {
        let message = OpenAiChatMessage::new("user", "λ\n\"\\");
        let golden = r#"{"role":"user","content":"λ\n\"\\"}"#;
        assert_eq!(serde_json::to_string(&message).unwrap(), golden);
        assert_eq!(
            serde_json::from_str::<OpenAiChatMessage>(golden).unwrap(),
            message
        );
        assert_eq!(message.role(), "user");
        assert_eq!(
            OpenAiChatMessage::assistant("text".into()),
            OpenAiChatMessage::new("assistant", "text")
        );
    }

    #[test]
    fn system_and_user_constructors_match_explicit_roles() {
        assert_eq!(
            OpenAiChatMessage::system("rules"),
            OpenAiChatMessage::new("system", "rules")
        );
        assert_eq!(
            OpenAiChatMessage::user("hi"),
            OpenAiChatMessage::new("user", "hi")
        );
        assert_eq!(
            serde_json::to_string(&OpenAiChatMessage::user("hi")).unwrap(),
            r#"{"role":"user","content":"hi"}"#
        );
    }
}
