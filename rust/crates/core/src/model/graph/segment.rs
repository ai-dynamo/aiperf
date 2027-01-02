// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph-facing exports for the universal dataset segment store.
//!
//! Graph prompts and ordinary dataset turns share parentless compiled content.
//! Prompt programs, not content nodes, retain ordered history. This
//! module contains only the graph message convenience function; storage lives in
//! `crate::segment_store` so a second graph-only implementation cannot drift.

use bytes::Bytes;

use crate::model::exchange::wire::WireMessage;
use crate::model::exchange::{TextTokenizer, TokenizerError};
use crate::segment_store::error::SegmentError;

use crate::model::exchange::endpoint::Handle;
use crate::segment_store::LayeredSegmentBuilder;
use crate::segment_store::segment::{ContentKind, SegmentStore};

/// Why a prompt message could not be compiled or interned. The dataset crate
/// maps each variant onto its matching `DatasetError` variant; the `Display`
/// and `source` implementations reproduce that variant's rendering exactly, so
/// consumers that format this error directly emit byte-identical text to the
/// matching `DatasetError` rendering.
#[derive(Debug)]
pub enum SegmentPromptError {
    /// A handle named a node of the wrong payload kind.
    PayloadKind {
        /// The offending handle.
        handle: Handle,
        /// The payload kind the caller required.
        expected: &'static str,
        /// The payload kind the handle holds.
        actual: &'static str,
    },
    /// Pre-serialized wire JSON was malformed.
    InvalidWire(String),
    /// JSON encode or decode failure.
    Json(serde_json::Error),
    /// The segment store rejected the content.
    Segment(SegmentError),
    /// The tokenizer failed.
    Tokenizer(TokenizerError),
}

impl SegmentPromptError {
    /// Render a segment-store rejection the way the dataset taxonomy does:
    /// `UnsealedChunk`, `CatalogPoisoned` and `Archive` render through the
    /// validation prefix, everything else already matches `DatasetError`'s
    /// rendering.
    fn segment_text(error: &SegmentError) -> String {
        match error {
            error @ SegmentError::UnsealedChunk(_) => format!("invalid dataset: {error}"),
            error @ SegmentError::CatalogPoisoned => format!("invalid dataset: {error}"),
            SegmentError::Archive(message) => format!("invalid dataset: {message}"),
            other => other.to_string(),
        }
    }

    /// Render a tokenizer failure the way `From<TokenizerError> for
    /// DatasetError` does: encode/decode/load failures carry the tokenizer
    /// prefix, I/O and JSON failures convert to those dataset variants.
    fn tokenizer_text(error: &TokenizerError) -> String {
        match error {
            TokenizerError::Encode(message)
            | TokenizerError::Decode(message)
            | TokenizerError::Load(message) => {
                format!("tokenizer error: {message}")
            }
            TokenizerError::Io(error) => format!("dataset I/O error: {error}"),
            TokenizerError::Json(error) => format!("dataset JSON error: {error}"),
        }
    }
}

impl std::fmt::Display for SegmentPromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PayloadKind {
                handle,
                expected,
                actual,
            } => write!(
                f,
                "segment handle {handle} contains {actual}, expected {expected}"
            ),
            Self::InvalidWire(message) => {
                write!(f, "invalid pre-serialized wire JSON: {message}")
            }
            Self::Json(error) => write!(f, "dataset JSON error: {error}"),
            Self::Segment(error) => f.write_str(&Self::segment_text(error)),
            Self::Tokenizer(error) => f.write_str(&Self::tokenizer_text(error)),
        }
    }
}

// The source chain matches the dataset taxonomy's: a variant exposes the
// inner error as `source()` only where the matching `DatasetError` target
// carries a non-transparent `#[from]` field. The `Environment` target is
// `#[error(transparent)]`, which forwards to the inner error's own source
// (`None` for `EnvError`) rather than exposing it, so an anyhow `{:#}` render
// cannot double-print the embedded message.
impl std::error::Error for SegmentPromptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::PayloadKind { .. } | Self::InvalidWire(_) => None,
            Self::Json(error) => Some(error),
            Self::Segment(SegmentError::Environment(error)) => std::error::Error::source(error),
            Self::Segment(_) => None,
            Self::Tokenizer(TokenizerError::Io(error)) => Some(error),
            Self::Tokenizer(TokenizerError::Json(error)) => Some(error),
            Self::Tokenizer(_) => None,
        }
    }
}

impl From<serde_json::Error> for SegmentPromptError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<SegmentError> for SegmentPromptError {
    fn from(error: SegmentError) -> Self {
        Self::Segment(error)
    }
}

impl From<TokenizerError> for SegmentPromptError {
    fn from(error: TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

type Result<T> = std::result::Result<T, SegmentPromptError>;

/// Compile exact object slices from one authored array before freezing the store.
/// Graph input-token accounting remains in the source-owned node metadata; this
/// wire-only projection does not invent token IDs for the compiled messages.
pub fn compile_message_array(
    store: &mut LayeredSegmentBuilder,
    source: Handle,
) -> Result<Vec<Handle>> {
    let node = store.required_node(source)?;
    let wire = match node.kind() {
        ContentKind::Raw => Bytes::copy_from_slice(store.bytes(store.view(source)?)?),
        _ => {
            return Err(SegmentPromptError::PayloadKind {
                handle: source,
                expected: "raw message array",
                actual: node.kind_name(),
            });
        }
    };
    let messages: Vec<&serde_json::value::RawValue> = serde_json::from_slice(&wire)?;
    if messages.is_empty() {
        return Err(SegmentPromptError::InvalidWire(format!(
            "raw message-array handle {source} is empty"
        )));
    }
    messages
        .into_iter()
        .enumerate()
        .map(|(index, message)| {
            // Read only the `role` member; the previous read built a complete
            // `serde_json::Value` tree for every message and then discarded it.
            let role = match message_role(message.get()) {
                Ok(Some(role)) => role,
                Ok(None) => std::borrow::Cow::Borrowed("user"),
                Err(MessageRoleError::NotAnObject) => {
                    return Err(SegmentPromptError::InvalidWire(format!(
                        "raw message-array handle {source} entry {index} is not an object"
                    )));
                }
                Err(MessageRoleError::Json(error)) => return Err(error.into()),
            };
            store
                .intern_message(
                    role.as_ref(),
                    wire.slice_ref(message.get().as_bytes()),
                    Vec::<u32>::new(),
                )
                .map_err(SegmentPromptError::from)
        })
        .collect()
}

/// Why a message's authored role could not be read.
#[derive(Debug)]
pub enum MessageRoleError {
    /// The wire is valid JSON but not an object.
    NotAnObject,
    /// The wire is not valid JSON.
    Json(serde_json::Error),
}

/// The authored `role` of one message object, borrowed when the wire is a
/// plain object with an unescaped string role.
///
/// Unknown members are skipped without building a JSON tree, and the last
/// `role` wins, matching a `serde_json::Value` map read. Any shape the
/// borrowed fast path rejects falls back to that exact read, so the answer and
/// its diagnostics cannot change.
pub fn message_role(
    wire: &str,
) -> std::result::Result<Option<std::borrow::Cow<'_, str>>, MessageRoleError> {
    match serde_json::from_str::<MessageRole>(wire) {
        Ok(MessageRole(role)) => Ok(role.map(std::borrow::Cow::Borrowed)),
        Err(_) => {
            let value: serde_json::Value =
                serde_json::from_str(wire).map_err(MessageRoleError::Json)?;
            if !value.is_object() {
                return Err(MessageRoleError::NotAnObject);
            }
            // The tree is local, so this rare fallback owns its answer.
            Ok(value
                .get("role")
                .and_then(serde_json::Value::as_str)
                .map(|role| std::borrow::Cow::Owned(role.to_owned())))
        }
    }
}

/// The authored `role` of one message object, read without materializing the
/// whole JSON tree. Unknown members are skipped, and the last `role` wins, so
/// the result matches a `serde_json::Value` map read.
struct MessageRole<'a>(Option<&'a str>);

impl<'de> serde::Deserialize<'de> for MessageRole<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RoleVisitor;

        impl<'de> serde::de::Visitor<'de> for RoleVisitor {
            type Value = MessageRole<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a message object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut role = None;
                while let Some(key) = map.next_key::<&str>()? {
                    if key == "role" {
                        role = map.next_value::<Option<&str>>()?;
                    } else {
                        map.next_value::<ValidatedSkip>()?;
                    }
                }
                Ok(MessageRole(role))
            }
        }

        deserializer.deserialize_map(RoleVisitor)
    }
}

/// Discard a JSON value using Value-equivalent scalar and container decoding.
/// Unlike a lexical skip, this validates numbers, Unicode strings and keys, and
/// nesting depth without retaining children or allocating a document tree.
struct ValidatedSkip;

impl<'de> serde::Deserialize<'de> for ValidatedSkip {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> serde::de::Visitor<'de> for ValidatedSkip {
    type Value = Self;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self, E> {
        Ok(Self)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(Self)
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self, A::Error> {
        while map.next_key::<Self>()?.is_some() {
            map.next_value::<Self>()?;
        }
        Ok(Self)
    }
}

/// Serialize and tokenize one dialect message once into parentless content.
pub fn intern_message<M: WireMessage>(
    store: &mut LayeredSegmentBuilder,
    message: &M,
    tokenizer: &dyn TextTokenizer,
) -> Result<Handle> {
    let text = serde_json::to_string(message)?;
    let tokens = tokenizer.encode(&text)?;
    store
        .intern_message(
            message.role(),
            Bytes::from(text.into_bytes()),
            tokens.into_boxed_slice(),
        )
        .map_err(SegmentPromptError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::wire::OpenAiChatMessage as Msg;

    /// Deterministic byte tokenizer: segment identity does not depend on which
    /// tokenizer produced the token ids, only on their determinism.
    struct ByteTokenizer;

    impl crate::model::exchange::TextTokenizer for ByteTokenizer {
        fn encode(&self, text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
            Ok(text.bytes().map(u32::from).collect())
        }
        fn decode(&self, token_ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
            Ok(token_ids
                .iter()
                .filter_map(|id| char::from_u32(*id))
                .collect())
        }
        fn bos_token_id(&self) -> Option<u32> {
            None
        }
        fn eos_token_id(&self) -> Option<u32> {
            None
        }
        fn name(&self) -> &str {
            "byte"
        }
    }

    #[test]
    fn graph_messages_share_parentless_exact_content() {
        let tokenizer = ByteTokenizer;
        let mut store = LayeredSegmentBuilder::new();
        let system = intern_message(&mut store, &Msg::new("system", "S"), &tokenizer).unwrap();
        let child = intern_message(&mut store, &Msg::new("user", "hi"), &tokenizer).unwrap();
        let duplicate = intern_message(&mut store, &Msg::new("user", "hi"), &tokenizer).unwrap();
        let root = intern_message(&mut store, &Msg::new("user", "hi"), &tokenizer).unwrap();
        assert_eq!(system.local(), 0);
        assert_eq!(child, duplicate);
        assert_eq!(child, root);
    }

    #[test]
    fn compile_message_array_rejects_invalid_skipped_values() {
        let deep = format!("{}0{}", "[".repeat(128), "]".repeat(128));
        for message in [
            r#"{"role":"user","extra":1e400}"#.to_owned(),
            r#"{"role":"user","content":"\uD800"}"#.to_owned(),
            r#"{"role":"user","extra":{"\uDC00":0}}"#.to_owned(),
            format!(r#"{{"role":"user","extra":{deep}}}"#),
        ] {
            let expected = serde_json::from_str::<serde_json::Value>(&message).unwrap_err();
            let mut store = LayeredSegmentBuilder::new();
            let source = store
                .intern_raw(Bytes::from(format!("[{message}]")))
                .unwrap();
            let error = compile_message_array(&mut store, source).unwrap_err();
            match error {
                SegmentPromptError::Json(actual) => {
                    assert_eq!(actual.to_string(), expected.to_string(), "{message}");
                }
                other => panic!("unexpected rejection for {message}: {other}"),
            }
        }
    }

    #[test]
    fn message_role_validates_without_materializing_unused_values() {
        let message = r#"{"role":"user","extra":{"key":[null,true,false,-1,18446744073709551615,1e300,"😀"],"123":0}}"#;
        assert!(serde_json::from_str::<serde_json::Value>(message).is_ok());
        assert!(matches!(
            message_role(message).unwrap(),
            Some(std::borrow::Cow::Borrowed("user"))
        ));
    }

    /// Consumers that render `SegmentPromptError` directly (conditional
    /// folding, graph input, recorded-agent import) must emit the same text
    /// and source chains as the matching `DatasetError`.
    /// The dataset side pins its own `From<SegmentPromptError>` conversion.
    #[test]
    fn segment_prompt_error_renders_match_the_dataset_taxonomy() {
        let payload = SegmentPromptError::PayloadKind {
            handle: Handle::new(7),
            expected: "raw message array",
            actual: "text",
        };
        assert_eq!(
            payload.to_string(),
            "segment handle 0:7 contains text, expected raw message array"
        );
        assert!(std::error::Error::source(&payload).is_none());

        let wire =
            SegmentPromptError::InvalidWire("raw message-array handle 0:7 is empty".to_owned());
        assert_eq!(
            wire.to_string(),
            "invalid pre-serialized wire JSON: raw message-array handle 0:7 is empty"
        );
        assert!(std::error::Error::source(&wire).is_none());

        let json =
            SegmentPromptError::from(serde_json::from_str::<serde_json::Value>("{").unwrap_err());
        let rendered = json.to_string();
        assert!(
            rendered.starts_with("dataset JSON error: "),
            "unexpected JSON render: {rendered}"
        );
        assert!(std::error::Error::source(&json).is_some());

        let encode = SegmentPromptError::from(TokenizerError::Encode("boom".to_owned()));
        assert_eq!(encode.to_string(), "tokenizer error: boom");
        // `DatasetError::Tokenizer(String)` carries no source; a source here
        // would double-print the message in an anyhow `{:#}` chain render.
        assert!(std::error::Error::source(&encode).is_none());

        let io = SegmentPromptError::from(TokenizerError::Io(std::io::Error::other("disk gone")));
        assert_eq!(io.to_string(), "dataset I/O error: disk gone");
        assert!(std::error::Error::source(&io).is_some());

        let unsealed = SegmentPromptError::from(SegmentError::UnsealedChunk(3));
        assert_eq!(
            unsealed.to_string(),
            "invalid dataset: chunk 3 is not sealed; publish it before retaining shared bytes"
        );
        let archive = SegmentPromptError::from(SegmentError::Archive("bad header".to_owned()));
        assert_eq!(archive.to_string(), "invalid dataset: bad header");
        let unknown = SegmentPromptError::from(SegmentError::UnknownHandle(Handle::new(9)));
        assert_eq!(unknown.to_string(), "unknown segment handle 0:9");
        assert!(std::error::Error::source(&unknown).is_none());

        let env = SegmentPromptError::from(SegmentError::Environment(crate::env::EnvError::new(
            "AIPERF_X", "bad",
        )));
        assert_eq!(env.to_string(), "AIPERF_X rejected: bad");
        // The dataset target is `#[error(transparent)]`: it forwards to the
        // inner error's own source (`None` for `EnvError`), never to the
        // inner error itself, so a `{:#}` chain render prints the message
        // once. Not reachable from the helpers today; pinned anyway.
        assert!(std::error::Error::source(&env).is_none());
    }

    /// The realistic trigger: a tokenizer encode failure through
    /// `intern_message` renders with the dataset taxonomy's tokenizer prefix.
    #[test]
    fn intern_message_encode_failure_renders_with_the_tokenizer_prefix() {
        struct FailingTokenizer;

        impl crate::model::exchange::TextTokenizer for FailingTokenizer {
            fn encode(&self, _text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
                Err(TokenizerError::Encode("boom".to_owned()))
            }
            fn decode(
                &self,
                _token_ids: &[u32],
            ) -> crate::model::exchange::TokenizerResult<String> {
                Err(TokenizerError::Decode("unused".to_owned()))
            }
            fn bos_token_id(&self) -> Option<u32> {
                None
            }
            fn eos_token_id(&self) -> Option<u32> {
                None
            }
            fn name(&self) -> &str {
                "failing"
            }
        }

        let mut store = LayeredSegmentBuilder::new();
        let error =
            intern_message(&mut store, &Msg::new("user", "hi"), &FailingTokenizer).unwrap_err();
        assert_eq!(error.to_string(), "tokenizer error: boom");
        assert!(std::error::Error::source(&error).is_none());
    }
}
