// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verbatim raw-payload JSONL and AIPerf `inputs.json` loaders.
//!
//! Raw JSONL rows retain the exact trimmed line bytes. `inputs.json` uses
//! `serde_json::value::RawValue`, retaining each nested payload object's exact
//! source slice rather than decoding and reserializing it.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, JsonlFraming, LoadConfig, RawPayloadRow, RawRow,
    RowOrigin, TypedRowPayload, jsonl_rows_lf, jsonl_rows_lf_typed,
};
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::model::{Conversation, ConversationContextMode, ModelId, SessionId, Turn};
#[allow(unused_imports)]
use aiperf_core::model::exchange::{TextTokenizer, TokenizerError, TokenizerResult};
use aiperf_core::segment_store::LayeredSegmentBuilder;

/// Loader for exact JSON request objects, one row per request.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawPayloadDatasetLoader;

/// Loader for `{"data":[{"session_id", "payloads":[...]}]}` files.
#[derive(Debug, Clone, Copy, Default)]
pub struct InputsJsonPayloadLoader;

/// Shared composer for both exact-payload formats.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawPayloadComposer;

#[async_trait]
impl DatasetLoader for RawPayloadDatasetLoader {
    fn name(&self) -> &str {
        "raw_payload"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        if let Some(value) = &probe.value {
            return is_raw_payload(value);
        }
        probe.path.as_deref().is_some_and(directory_has_raw_payload)
    }

    fn accepts_directory(&self) -> bool {
        true
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        match &config.source {
            DatasetSource::Path(path) if path.is_dir() => {
                load_raw_directory(path, !config.requires_raw_token_ids)
            }
            source => {
                // The oracle reads raw-payload files in binary mode, so this
                // path keeps LF-only framing: a lone-CR file stays one
                // malformed record and rejects exactly as the oracle's
                // `orjson` read does. This is a plain-only reader:
                // it reads the file exactly as authored and never magic-sniffs
                // gzip or consults AIPERF_DATASET_MAX_DECODED_BYTES, and one
                // whole-file buffer is shared by every row's retained wire.
                let mut rows = if config.requires_raw_token_ids {
                    jsonl_rows_lf(source)?
                } else {
                    jsonl_rows_lf_typed(source)?
                };
                for (index, row) in rows.iter_mut().enumerate() {
                    validate_raw_payload_row(row)?;
                    row.group_key = Some(format!("row:{index}"));
                }
                Ok(rows)
            }
        }
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }

    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        Some(ConversationContextMode::MessageArrayWithResponses)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "RawPayloadDatasetLoader",
        },
        id: "raw_payload",
        registration_order: 21,
        register: |registry| registry.register_declared(
            "raw_payload",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(RawPayloadDatasetLoader),
                ::std::sync::Arc::new(RawPayloadComposer),
            )
        ),
    }
);

#[async_trait]
impl DatasetLoader for InputsJsonPayloadLoader {
    fn name(&self) -> &str {
        "inputs_json"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe.value.as_ref().is_some_and(is_inputs_json)
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let (bytes, path) = source_bytes(&config.source)?;
        parse_inputs_json(&bytes, path.as_deref(), !config.requires_raw_token_ids)
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }

    fn default_context_mode(&self) -> Option<ConversationContextMode> {
        Some(ConversationContextMode::MessageArrayWithResponses)
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "InputsJsonPayloadLoader",
        },
        id: "inputs_json",
        registration_order: 20,
        register: |registry| registry.register_declared(
            "inputs_json",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(InputsJsonPayloadLoader),
                ::std::sync::Arc::new(RawPayloadComposer),
            )
        ),
    }
);

impl Composer for RawPayloadComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let mut state = config.state(tokenizer, segments)?;
        let mut conversations = Vec::<Conversation>::new();
        // Session ids and loader group keys are separate namespaces: a row with
        // an authored session id is grouped by that id, otherwise by the
        // loader's group key, otherwise it stands alone.
        //
        // Two maps rather than base's one prefixed map. Base keyed a single map
        // by `session:<id>`, the bare group key, or `row:<n>`. Those key
        // spaces cannot actually collide here: this composer's callers either
        // always set a session id (`inputs_json`) or always stamp a group key
        // of `row:<n>`/`file:<n>` (`raw_payload`), so no group key can equal
        // `session:<id>` and the no-key fallback is unreachable. The split is
        // therefore behaviour-preserving for every reachable input; it lets the
        // common lookup borrow the row's key instead of allocating a fresh
        // `String` per row.
        let mut session_positions = HashMap::<SessionId, usize>::new();
        let mut group_positions = HashMap::<String, usize>::new();

        for row in rows.into_iter() {
            let typed = match &row.typed {
                Some(TypedRowPayload::RawPayload(typed)) => Some(typed.as_ref()),
                _ => None,
            };
            // Only a typed row in the token-native path needs a materialized
            // object: its loader kept no decoded `Value`. Every other row
            // already carries one, so borrow it rather than clone the tree.
            // Avoids building a `Result` for every row.
            let owned_value: Option<Value> = if config.requires_raw_token_ids && typed.is_some() {
                Some(materialize_row_value(&row)?)
            } else {
                None
            };
            let value = owned_value.as_ref().unwrap_or(&row.value);
            if let Some(typed) = typed {
                validate_payload_scalars(typed, &row.origin)?;
            } else {
                validate_payload_object(value, &row.origin)?;
            }
            let position = if let Some(session_id) = &row.session_id {
                match session_positions.get(session_id).copied() {
                    Some(position) => position,
                    None => {
                        let position = push_message_array_conversation(
                            &mut conversations,
                            session_id.clone(),
                            config,
                        );
                        session_positions.insert(session_id.clone(), position);
                        position
                    }
                }
            } else if let Some(group_key) = row.group_key.as_deref() {
                match group_positions.get(group_key).copied() {
                    Some(position) => position,
                    None => {
                        let position = push_message_array_conversation(
                            &mut conversations,
                            session_ids.next_id(),
                            config,
                        );
                        group_positions.insert(group_key.to_string(), position);
                        position
                    }
                }
            } else {
                // Without a session key, each row is its own conversation and needs
                // no grouping lookup.
                push_message_array_conversation(&mut conversations, session_ids.next_id(), config)
            };
            let (raw_payload, raw_token_handle, extra_body, input_tokens) =
                if config.requires_raw_token_ids {
                    validate_token_native_fields(value, &row.origin)?;
                    let token_ids = raw_token_ids(value, &row.origin)?.ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "{}: selected endpoint requires a non-empty token_ids array",
                            row.origin
                        ))
                    })?;
                    let input_tokens = Some(u64::try_from(token_ids.len()).map_err(|_| {
                        DatasetError::Validation("raw token count exceeds u64".into())
                    })?);
                    let token_handle = state.segments.intern_token_ids(token_ids)?;
                    let extra = token_native_extra_body(value)?;
                    let extra_handle = (!extra.is_empty())
                        .then(|| {
                            serde_json::to_vec(&Value::Object(extra))
                                .map(Bytes::from)
                                .map_err(DatasetError::from)
                                .and_then(|wire| {
                                    state.segments.intern_raw(wire).map_err(DatasetError::from)
                                })
                        })
                        .transpose()?;
                    (None, Some(token_handle), extra_handle, input_tokens)
                } else {
                    let wire = row.wire.ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "{}: raw payload loader did not retain exact wire bytes",
                            row.origin
                        ))
                    })?;
                    let handle = state.segments.intern_raw(wire)?;
                    (Some(handle), None, None, None)
                };
            // The token-native path reads the already-decoded object directly;
            // deriving the typed view there would repeat lookups it never uses.
            let (model, max_tokens, streaming) = if config.requires_raw_token_ids {
                (
                    value
                        .get("model")
                        .and_then(Value::as_str)
                        .map(ModelId::from),
                    token_native_max_tokens(value),
                    value.get("stream").and_then(Value::as_bool),
                )
            } else {
                let fallback = typed.is_none().then(|| RawPayloadRow::from_value(value));
                let scalars = typed.or(fallback.as_ref()).ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "{}: raw payload row has no typed or decoded payload",
                        row.origin
                    ))
                })?;
                (
                    scalars.model.as_deref().map(ModelId::from),
                    scalars.resolved_max_tokens(),
                    scalars.stream,
                )
            };
            let mut turn = Turn {
                role: Some(String::from("user")),
                model,
                max_tokens,
                streaming,
                body: Turn::dispatch_body(raw_payload, raw_token_handle, &[]),
                extra_body,
                input_tokens,
                ..Turn::default()
            };
            state.finalize_turn(&mut turn)?;
            conversations[position].turns.push(turn);
        }
        Ok(conversations)
    }
}

/// Append one self-contained message-array conversation and return its index.
///
/// Both exact-payload formats dispatch complete authored bodies, so every
/// conversation they compose uses [`ConversationContextMode::MessageArrayWithResponses`].
fn push_message_array_conversation(
    conversations: &mut Vec<Conversation>,
    session_id: SessionId,
    config: &ComposeConfig,
) -> usize {
    let mut conversation = Conversation::new(session_id);
    conversation.context_mode =
        config.stamped_context_mode(ConversationContextMode::MessageArrayWithResponses);
    let position = conversations.len();
    conversations.push(conversation);
    position
}

fn is_raw_payload(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    if object.contains_key("conversation_id") || object.get("data").is_some_and(Value::is_array) {
        return false;
    }
    if crate::dataset::loader::is_speed_bench_row(value) {
        return false;
    }
    if object.contains_key("assistant_responses") || object.contains_key("message_mode") {
        // Mooncake response-mode fields must reach Mooncake's validation even
        // when invalid, not be replayed as an API payload with the session
        // semantics discarded. Mooncake claims these rows in its own
        // `can_load`, and detection fails closed on ambiguous loaders.
        return false;
    }
    object.get("messages").is_some_and(Value::is_array) || object.contains_key("token_ids")
}

/// Validate one raw-payload row from either its typed channel or its `Value`.
fn validate_raw_payload_row(row: &RawRow) -> Result<()> {
    let typed = match &row.typed {
        Some(TypedRowPayload::RawPayload(typed)) => typed.as_ref(),
        _ => {
            validate_payload_object(&row.value, &row.origin)?;
            if !row.value.get("messages").is_some_and(Value::is_array)
                && row.value.get("token_ids").is_none()
            {
                return Err(DatasetError::Validation(format!(
                    "{}: raw_payload row requires either messages or token_ids",
                    row.origin
                )));
            }
            return Ok(());
        }
    };
    validate_payload_scalars(typed, &row.origin)?;
    if !typed.has_messages_array && !typed.has_token_ids {
        return Err(DatasetError::Validation(format!(
            "{}: raw_payload row requires either messages or token_ids",
            row.origin
        )));
    }
    Ok(())
}

/// Reject a payload that is not a JSON object, with the `Value` path's text.
fn validate_payload_scalars(typed: &RawPayloadRow, origin: &impl std::fmt::Display) -> Result<()> {
    if !typed.is_object {
        return Err(DatasetError::Validation(format!(
            "{origin}: payload must be a JSON object"
        )));
    }
    Ok(())
}

fn validate_payload_object(value: &Value, origin: &impl std::fmt::Display) -> Result<()> {
    if !value.is_object() {
        return Err(DatasetError::Validation(format!(
            "{origin}: payload must be a JSON object"
        )));
    }
    Ok(())
}

/// The authored object minus the fields the token-native body carries
/// elsewhere.
///
/// Surviving keys keep their authored order. That is intentional: a
/// clone-then-`Map::remove` shape would rely on serde_json's `preserve_order`
/// `Map::remove`, which is `swap_remove` and moves the map's last key into the
/// removed slot, so the surviving keys came out in a permutation of the
/// authored order. The token-native path is a native-only extension with no
/// oracle to match, so the
/// stable authored order is the contract and
/// `token_native_extra_body_keeps_authored_key_order` pins the exact interned
/// bytes. Skipping excluded fields while copying also avoids cloning
/// `token_ids`, the largest value in these rows by far.
fn token_native_extra_body(value: &Value) -> Result<serde_json::Map<String, Value>> {
    const EXCLUDED: [&str; 6] = [
        "token_ids",
        "model",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
    ];
    let object = value.as_object().ok_or_else(|| {
        DatasetError::Validation("token-native raw payload must be a JSON object".into())
    })?;
    let mut extra = serde_json::Map::with_capacity(object.len());
    for (key, value) in object {
        if !EXCLUDED.contains(&key.as_str()) {
            extra.insert(key.clone(), value.clone());
        }
    }
    Ok(extra)
}

fn validate_token_native_fields(value: &Value, origin: &impl std::fmt::Display) -> Result<()> {
    let object = value.as_object().ok_or_else(|| {
        DatasetError::Validation(format!("{origin}: token-native payload must be an object"))
    })?;
    if let Some(model) = object.get("model")
        && !model.is_null()
        && model.as_str().is_none_or(|model| model.trim().is_empty())
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: model must be a non-empty string when configured"
        )));
    }
    if let Some(stream) = object.get("stream")
        && !stream.is_null()
        && stream.as_bool() != Some(false)
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: token-native stream must be false"
        )));
    }
    for field in ["max_tokens", "max_completion_tokens", "max_output_tokens"] {
        let value = object.get(field);
        validate_optional_positive_u32(value, origin, field)?;
    }
    if let Some(sampling_params) = object.get("sampling_params") {
        match sampling_params {
            Value::Null => {}
            Value::Object(sampling_params) => {
                let value = sampling_params.get("max_tokens");
                validate_optional_positive_u32(value, origin, "sampling_params.max_tokens")?;
            }
            _ => {
                return Err(DatasetError::Validation(format!(
                    "{origin}: sampling_params must be an object when configured"
                )));
            }
        }
    }
    Ok(())
}

fn validate_optional_positive_u32(
    value: Option<&Value>,
    origin: &impl std::fmt::Display,
    field: &str,
) -> Result<()> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(());
    };
    if value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .is_none_or(|value| value == 0)
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: {field} must be a positive unsigned 32-bit integer"
        )));
    }
    Ok(())
}

fn raw_token_ids(value: &Value, origin: &impl std::fmt::Display) -> Result<Option<Vec<u32>>> {
    let Some(value) = value.get("token_ids") else {
        return Ok(None);
    };
    let values = value
        .as_array()
        .filter(|values| !values.is_empty())
        .ok_or_else(|| {
            DatasetError::Validation(format!(
                "{origin}: token_ids must be a non-empty list of unsigned 32-bit integers"
            ))
        })?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "{origin}: token_ids[{index}] must be an unsigned 32-bit integer"
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn directory_has_raw_payload(directory: &Path) -> bool {
    sorted_jsonl_files(directory).is_ok_and(|paths| {
        paths.into_iter().any(|path| {
            // Detection reads one record per file; the corpus is never
            // materialized just to shape-check its first line.
            crate::dataset::loaders::first_record_line(&path, JsonlFraming::LfOnly)
                .and_then(|line| serde_json::from_slice::<Value>(&line).ok())
                .as_ref()
                .is_some_and(is_raw_payload)
        })
    })
}

fn load_raw_directory(directory: &Path, typed: bool) -> Result<Vec<RawRow>> {
    let mut rows = Vec::new();
    for (file_index, path) in sorted_jsonl_files(directory)?.into_iter().enumerate() {
        let source = DatasetSource::Path(path.clone());
        let mut file_rows = if typed {
            jsonl_rows_lf_typed(&source)?
        } else {
            jsonl_rows_lf(&source)?
        };
        for row in &mut file_rows {
            validate_raw_payload_row(row)?;
            row.group_key = Some(format!("file:{file_index}"));
        }
        rows.extend(file_rows);
    }
    Ok(rows)
}

fn sorted_jsonl_files(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = std::fs::read_dir(directory)?
        .map(|entry| entry.map_err(DatasetError::from))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("jsonl"))
        .collect::<Vec<_>>();
    paths.sort();
    Ok(paths)
}

fn is_inputs_json(value: &Value) -> bool {
    value
        .get("data")
        .and_then(Value::as_array)
        .and_then(|sessions| sessions.first())
        .and_then(Value::as_object)
        .and_then(|session| session.get("payloads"))
        .is_some_and(Value::is_array)
}

/// Decoded `inputs.json` shape.
///
/// Each payload stays a borrow into the source document: the loader retains the
/// exact authored bytes as `wire` and decodes them in the same pass, so an owned
/// `Box<RawValue>` would copy every payload once more only to be dropped.
/// `#[serde(borrow)]` keeps `'de: 'a` so the slices can point into the parsed
/// buffer.
///
/// Which representation a payload ends up in depends on the load path: a
/// token-native load decodes a `Value`, while a typed opaque load carries the
/// typed row and sets `RawRow::value` to [`serde_json::Value::Null`]. Both keep
/// the authored bytes in `wire`.
#[derive(Deserialize)]
struct InputsFileRaw<'a> {
    #[serde(borrow)]
    data: Vec<InputsSessionRaw<'a>>,
}

#[derive(Deserialize)]
struct InputsSessionRaw<'a> {
    session_id: String,
    #[serde(borrow)]
    payloads: Vec<&'a RawValue>,
}

fn parse_inputs_json(bytes: &Bytes, path: Option<&Path>, typed: bool) -> Result<Vec<RawRow>> {
    // `from_slice` drives `SliceRead`, which validates UTF-8 for every string
    // it borrows; `from_str` drives the same scanner through `StrRead`, which
    // trusts the `&str` guarantee instead. Everything else about the decode —
    // the escape scan, the control-character rejection, the `\u` checks — is
    // identical, so validating the document once here weakens nothing. A
    // document that is not valid UTF-8 falls back to `from_slice` so it is
    // rejected with serde's exact position and wording.
    let parsed: InputsFileRaw<'_> = match std::str::from_utf8(bytes) {
        Ok(text) => serde_json::from_str(text),
        Err(_) => serde_json::from_slice(bytes),
    }
    .map_err(|error| {
        DatasetError::Validation(format!(
            "{}: invalid inputs.json: {error}",
            path.map_or_else(
                || "in-memory input".into(),
                |path| path.display().to_string()
            )
        ))
    })?;
    // One shared handle for the whole file: every payload row clones this
    // `Arc`, so the source path is allocated once per load, not once per row.
    let shared_path: Option<Arc<Path>> = path.map(Arc::from);
    let mut session_ids = HashSet::new();
    let mut rows = Vec::new();
    for (session_index, session) in parsed.data.into_iter().enumerate() {
        if session.session_id.is_empty() {
            return Err(DatasetError::Validation(format!(
                "data[{session_index}] has an empty session_id"
            )));
        }
        if !session_ids.insert(session.session_id.clone()) {
            return Err(DatasetError::DuplicateSession(session.session_id));
        }
        if session.payloads.is_empty() {
            return Err(DatasetError::Validation(format!(
                "data[{session_index}].payloads must not be empty"
            )));
        }
        for (payload_index, payload) in session.payloads.into_iter().enumerate() {
            let origin = RowOrigin::JsonPointer {
                path: shared_path.clone(),
                pointer: format!("/data/{session_index}/payloads/{payload_index}"),
            };
            // The payload is a `&RawValue` borrowing the decoded document, so
            // its bytes are a subslice of `bytes`: retain them with a refcount
            // bump instead of copying every payload out of the source buffer.
            let wire = bytes.slice_ref(payload.get().as_bytes());
            let (value, typed) = if typed {
                let typed: RawPayloadRow =
                    serde_json::from_str(payload.get()).map_err(|error| {
                        DatasetError::Validation(format!("{origin}: invalid payload: {error}"))
                    })?;
                validate_payload_scalars(&typed, &origin)?;
                (
                    Value::Null,
                    Some(TypedRowPayload::RawPayload(Box::new(typed))),
                )
            } else {
                let value: Value = serde_json::from_str(payload.get()).map_err(|error| {
                    DatasetError::Validation(format!("{origin}: invalid payload: {error}"))
                })?;
                validate_payload_object(&value, &origin)?;
                (value, None)
            };
            rows.push(RawRow {
                source_scope: None,
                value,
                wire: Some(wire),
                session_id: Some(SessionId::from(session.session_id.as_str())),
                group_key: None,
                typed,
                origin,
            });
        }
    }
    Ok(rows)
}

fn source_bytes(source: &DatasetSource) -> Result<(Bytes, Option<PathBuf>)> {
    match source {
        DatasetSource::Path(path) => Ok((Bytes::from(read_plain_file(path)?), Some(path.clone()))),
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            Ok((bytes.clone(), None))
        }
        DatasetSource::Inline(value) => Ok((Bytes::from(serde_json::to_vec(value)?), None)),
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => Err(DatasetError::Validation(
            "remote sources must be consumed by a remote-capable loader".into(),
        )),
    }
}

/// Decode the full object for a typed row that the token-native path reads.
///
/// Typed rows carry no `Value`; their exact authored bytes are on `wire`.
fn materialize_row_value(row: &RawRow) -> Result<Value> {
    let wire = row.wire.as_ref().ok_or_else(|| {
        DatasetError::Validation(format!(
            "{}: raw payload loader did not retain exact wire bytes",
            row.origin
        ))
    })?;
    serde_json::from_slice(wire)
        .map_err(|error| DatasetError::Validation(format!("{}: invalid JSON: {error}", row.origin)))
}

fn token_native_max_tokens(value: &Value) -> Option<u32> {
    value
        .get("sampling_params")
        .and_then(Value::as_object)
        .and_then(|sampling| sampling.get("max_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| {
            ["max_tokens", "max_completion_tokens", "max_output_tokens"]
                .into_iter()
                .find_map(|field| value.get(field).and_then(Value::as_u64))
        })
        .and_then(|value| u32::try_from(value).ok())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::rng::RngRoot;
    use serde_json::json;

    use super::*;
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
    use aiperf_core::segment_store::ContentMetadata;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    struct RejectingTokenizer;

    impl TextTokenizer for RejectingTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            panic!("opaque raw payload unexpectedly tokenized {text:?}")
        }

        fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
            panic!("opaque raw payload unexpectedly decoded token IDs")
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "rejecting"
        }
    }

    #[test]
    fn raw_payload_rejects_mooncake_response_mode_keys() {
        // Mooncake claims these rows in its own `can_load`; raw_payload must
        // refuse them so an invalid mode fails Mooncake validation instead of
        // replaying as a verbatim API payload.
        assert!(!is_raw_payload(&json!(
            {"messages": [{"role": "user", "content": "hi"}], "assistant_responses": "live"}
        )));
        assert!(!is_raw_payload(&json!(
            {"messages": [{"role": "user", "content": "hi"}], "assistant_responses": "lives"}
        )));
        assert!(!is_raw_payload(&json!(
            {"messages": [{"role": "user", "content": "hi"}], "message_mode": "live"}
        )));
        // Plain payload rows are unaffected.
        assert!(is_raw_payload(
            &json!({"messages": [{"role": "user", "content": "hi"}]})
        ));
    }

    #[tokio::test]
    async fn raw_jsonl_preserves_authored_bytes_and_one_session_per_line() {
        let input = Bytes::from_static(
            b" { \"messages\": [ {\"role\":\"user\",\"content\":\"a\"} ], \"z\": 1 } \n{\"messages\":[],\"model\":\"m\"}\n",
        );
        let loader = RawPayloadDatasetLoader;
        let rows = loader
            .load(&LoadConfig::new(DatasetSource::Bytes(input)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0].wire.as_deref(),
            Some(&b"{ \"messages\": [ {\"role\":\"user\",\"content\":\"a\"} ], \"z\": 1 }"[..])
        );
        assert_ne!(rows[0].group_key, rows[1].group_key);
    }

    #[tokio::test]
    async fn raw_payload_cr_only_line_endings_reject_like_the_oracle_binary_read() {
        // The oracle reads raw-payload files in BINARY mode
        // (`open(path, "rb")`), whose iteration splits on `\n` alone — a
        // lone-CR file is one malformed blob and the oracle's `orjson` read
        // rejects it. This loader keeps that LF-only framing so rejection
        // converges; CRLF still parses (the trailing `\r` trims on both
        // engines).
        let loader = RawPayloadDatasetLoader;
        let cr_only = loader
            .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from_static(
                b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}\r{\"messages\":[{\"role\":\"user\",\"content\":\"b\"}]}\r",
            ))))
            .await;
        assert!(
            matches!(&cr_only, Err(DatasetError::Validation(message)) if message.contains("invalid JSON")),
            "lone-CR raw payload must reject, got: {cr_only:?}"
        );
        let crlf = loader
            .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from_static(
                b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"b\"}]}\r\n",
            ))))
            .await
            .unwrap();
        assert_eq!(crlf.len(), 2);
    }

    #[tokio::test]
    async fn inputs_json_retains_nested_raw_object_slices() {
        let input = Bytes::from_static(
            br#"{"data":[{"session_id":"s","payloads":[ { "messages" : [], "z" : 1 } ]}]}"#,
        );
        let rows = InputsJsonPayloadLoader
            .load(&LoadConfig::new(DatasetSource::Bytes(input)))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].wire.as_deref(),
            Some(&b"{ \"messages\" : [], \"z\" : 1 }"[..])
        );
        assert_eq!(rows[0].session_id.as_ref().unwrap().as_str(), "s");
    }

    #[tokio::test]
    async fn full_pipeline_freezes_raw_payload_and_returns_it_byte_identically() {
        let input = Bytes::from_static(
            br#"{ "messages":[], "model":"authored", "max_tokens":9, "vendor":{"x":true} }"#,
        );
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RawPayloadDatasetLoader),
                Arc::new(RawPayloadComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("raw_payload"),
                &LoadConfig::new(DatasetSource::Bytes(input.clone())),
                &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.model.as_ref().unwrap().as_str(), "authored");
        assert_eq!(turn.max_tokens, Some(9));
        let handle = *turn.body.first().expect("raw body handle");
        assert!(matches!(
            dataset.segments().required_node(handle).unwrap().metadata,
            ContentMetadata::Raw
        ));
        assert_eq!(
            dataset
                .segments()
                .build_body(
                    &[handle],
                    &aiperf_core::model::exchange::endpoint::Overrides::new()
                )
                .unwrap(),
            input
        );
    }

    /// Byte-exactness receipt for the opaque path.
    ///
    /// Every authored body must be emitted verbatim. Each body below is chosen
    /// so that any decode-and-reserialize step anywhere on the path would change
    /// its bytes: an exponent form a float would print as `100.0`, an integer
    /// wider than f64's exact range, a `\u` escape for ASCII characters, a
    /// surrogate pair, a duplicate key a map would collapse, and an authored key
    /// order a sorted map would reorder. A padded record proves the retained wire
    /// is the trimmed line.
    ///
    /// This is the whole-load receipt for the contract, not a spot check: it
    /// drives the registered loader and composer through
    /// `LoaderRegistry::build_dataset` and compares the bytes the segment store
    /// emits, not a checksum of them.
    #[tokio::test]
    async fn opaque_bodies_are_emitted_byte_identically() {
        let bodies: &[&str] = &[
            r#"{"messages":[],"temperature":1e2}"#,
            r#"{"messages":[],"temperature":1E2}"#,
            r#"{"messages":[],"temperature":1.0}"#,
            r#"{"messages":[],"seed":123456789012345678901234567890}"#,
            r#"{"messages":[],"n":-0.0}"#,
            r#"{"messages":[],"model":"ab"}"#,
            r#"{"messages":[],"note":"😀"}"#,
            r#"{"messages":[],"model":"a","model":"b"}"#,
            r#"{"messages":[],"nested":{"b":1,"a":[true,null,{"z":"\t"}]}}"#,
            r#"{"messages":[],"unicode":"héllo → 世界"}"#,
        ];
        let padded = r#"{"messages":[],"pad":1}"#;
        let mut corpus = String::new();
        for body in bodies {
            corpus.push_str(body);
            corpus.push('\n');
        }
        corpus.push_str(" \t ");
        corpus.push_str(padded);
        corpus.push_str(" \t \n");

        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RawPayloadDatasetLoader),
                Arc::new(RawPayloadComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("raw_payload"),
                &LoadConfig::new(DatasetSource::Bytes(Bytes::from(corpus))),
                &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();

        let expected: Vec<&str> = bodies.iter().copied().chain([padded]).collect();
        assert_eq!(dataset.conversations().len(), expected.len());
        for (conversation, want) in dataset.conversations().iter().zip(expected) {
            let turn = &conversation.turns[0];
            let handle = *turn.body.first().expect("raw body handle");
            assert!(
                matches!(
                    dataset.segments().required_node(handle).unwrap().metadata,
                    ContentMetadata::Raw
                ),
                "authored body must be interned as opaque raw bytes: {want}"
            );
            let emitted = dataset
                .segments()
                .build_body(
                    &[handle],
                    &aiperf_core::model::exchange::endpoint::Overrides::new(),
                )
                .unwrap();
            assert_eq!(
                std::str::from_utf8(&emitted).unwrap(),
                want,
                "authored body was not emitted byte-identically"
            );
        }
    }

    #[tokio::test]
    async fn raw_payload_does_not_tokenize_opaque_body() {
        let input = Bytes::from_static(
            br#"{"messages":[{"role":"user","content":"do not tokenize"}],"token_ids":"opaque"}"#,
        );
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RawPayloadDatasetLoader),
                Arc::new(RawPayloadComposer),
            ))
            .unwrap();

        let dataset = registry
            .build_dataset(
                Some("raw_payload"),
                &LoadConfig::new(DatasetSource::Bytes(input.clone())),
                &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                &RejectingTokenizer,
            )
            .await
            .unwrap();

        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, None);
        assert_eq!(turn.body.len(), 1);
        let handle = turn.body[0];
        assert!(matches!(
            dataset.segments().required_node(handle).unwrap().metadata,
            ContentMetadata::Raw
        ));
        assert_eq!(
            dataset
                .segments()
                .build_body(
                    &[handle],
                    &aiperf_core::model::exchange::endpoint::Overrides::new()
                )
                .unwrap(),
            input
        );
    }

    #[test]
    fn token_native_extra_body_keeps_authored_key_order() {
        // Byte-exact pin: the extra body is interned as these bytes, so its key
        // order is part of the segment identity. Authored order is the
        // intentional contract (see `token_native_extra_body`); a
        // clone-then-`Map::remove` shape would produce
        // `{"foo":1,"top_p":0.9,"temperature":0.5}` through `swap_remove`.
        let value = json!({
            "token_ids": [7, 8, 9],
            "model": "m",
            "temperature": 0.5,
            "top_p": 0.9,
            "stream": true,
            "foo": 1
        });
        let extra = token_native_extra_body(&value).unwrap();
        assert_eq!(
            serde_json::to_vec(&Value::Object(extra)).unwrap(),
            &br#"{"temperature":0.5,"top_p":0.9,"foo":1}"#[..]
        );
    }

    #[tokio::test]
    async fn token_native_composition_frees_raw_bytes_and_retains_typed_fields() {
        let input = Bytes::from_static(
            br#"{"model":"authored","token_ids":[7,8,9],"max_tokens":5,"sampling_params":{"temperature":0,"max_tokens":7},"stream":false,"request_id":"r-1"}"#,
        );
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RawPayloadDatasetLoader),
                Arc::new(RawPayloadComposer),
            ))
            .unwrap();
        let mut compose = ComposeConfig::new("fallback", RngRoot::new(Some(0)));
        compose.requires_raw_token_ids = true;

        let dataset = registry
            .build_dataset(
                Some("raw_payload"),
                &LoadConfig::new(DatasetSource::Bytes(input)),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        // Token-native composition frees the raw body: the only body handle is
        // the token-native segment, never a raw one.
        let token_handle = *turn.body.first().expect("token handle");
        assert!(!matches!(
            dataset
                .segments()
                .required_node(token_handle)
                .unwrap()
                .metadata,
            ContentMetadata::Raw
        ));
        assert_eq!(turn.input_tokens, Some(3));
        assert_eq!(turn.max_tokens, Some(7));
        let ContentMetadata::TokenIds { token_ids, .. } = &dataset
            .segments()
            .required_node(token_handle)
            .unwrap()
            .metadata
        else {
            panic!("raw payload token IDs must be interned in the token domain")
        };

        assert_eq!(&**token_ids, &[7, 8, 9]);
        let ContentMetadata::Raw = &dataset
            .segments()
            .required_node(turn.extra_body.expect("sampling extra"))
            .unwrap()
            .metadata
        else {
            panic!("non-canonical fields must remain available to the endpoint")
        };
        let wire = dataset
            .segments()
            .bytes(
                dataset
                    .segments()
                    .view(turn.extra_body.expect("sampling extra"))
                    .unwrap(),
            )
            .unwrap();
        let extra: Value = serde_json::from_slice(wire).unwrap();
        assert_eq!(extra["sampling_params"]["temperature"], 0);
        assert_eq!(extra["sampling_params"]["max_tokens"], 7);
        assert_eq!(extra["request_id"], "r-1");
        assert!(extra.get("token_ids").is_none());
        assert!(extra.get("model").is_none());
        assert!(extra.get("stream").is_none());
        assert!(extra.get("max_tokens").is_none());

        for invalid in [
            json!({"token_ids": [1], "model": 7}),
            json!({"token_ids": [1], "stream": true}),
            json!({"token_ids": [1], "stream": "false"}),
            json!({"token_ids": [1], "max_tokens": 0}),
            json!({"token_ids": [1], "sampling_params": []}),
            json!({"token_ids": [1], "sampling_params": {"max_tokens": -1}}),
        ] {
            let result = registry
                .build_dataset(
                    Some("raw_payload"),
                    &LoadConfig::new(DatasetSource::Inline(json!([invalid]))),
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await;
            assert!(result.is_err(), "invalid token-native field was accepted");
        }
    }
    /// The classification matrix compares loader vetoes and load
    /// outcomes with the reference contract. Token-native rows are a native
    /// extension; the oracle requires `messages` (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn can_load_classification_matches_the_oracle_matrix() {
        let valid = || json!({"messages": [{"role": "user", "content": "hi"}]});
        assert!(is_raw_payload(&valid()));
        // The speed_bench veto requires the full SpeedBenchRow shape (the
        // oracle's `is_speed_bench_row` validates against that model).
        assert!(!is_raw_payload(&json!({
            "question_id": "x".repeat(32),
            "category": "c",
            "messages": [{"role": "user", "content": "hi"}]
        })));
        assert!(!is_raw_payload(
            &json!({"assistant_responses": [], "messages": []})
        ));
        assert!(!is_raw_payload(
            &json!({"message_mode": "x", "messages": []})
        ));
        assert!(!is_raw_payload(
            &json!({"conversation_id": "x", "messages": []})
        ));
        assert!(!is_raw_payload(&json!({"data": [], "messages": []})));
        assert!(!is_raw_payload(&json!([1, 2])));
        // The recorded native extension: token-native rows carry no
        // `messages` (the oracle's `_validate_payload_shape` rejects them).
        assert!(is_raw_payload(&json!({"token_ids": [1, 2, 3]})));
    }

    /// Load error paths converge with the oracle (both refuse; the
    /// native diagnostics name `messages or token_ids` where the oracle's
    /// `_validate_payload_shape` names `messages` only — an admission-parity,
    /// diagnostic-text divergence).
    #[tokio::test]
    async fn load_error_paths_match_the_oracle() {
        let loader = RawPayloadDatasetLoader;
        let cases: [(&[u8], &str); 4] = [
            (
                b"[1, 2]
",
                "payload must be a JSON object",
            ),
            (
                b"{\"model\": \"x\"}
",
                "requires either messages or token_ids",
            ),
            (
                b"{\"messages\": \"x\"}
",
                "requires either messages or token_ids",
            ),
            (
                b"{bad
",
                "invalid JSON",
            ),
        ];
        for (line, needle) in cases {
            let error = loader
                .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from_static(
                    line,
                ))))
                .await
                .expect_err("must refuse");
            assert!(error.to_string().contains(needle), "{error}");
        }
        // Directory mode: a malformed member propagates (as the oracle's does).
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("good.jsonl"), "{\"messages\": []}\n").unwrap();
        std::fs::write(directory.path().join("bad.jsonl"), "{bad\n").unwrap();
        let error = loader
            .load(&LoadConfig::new(DatasetSource::Path(
                directory.path().to_path_buf(),
            )))
            .await
            .expect_err("malformed member must propagate");
        assert!(error.to_string().contains("invalid JSON"), "{error}");
        // Directory mode: blank-only files contribute no session (both engines).
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("a.jsonl"), "\n").unwrap();
        std::fs::write(directory.path().join("b.jsonl"), "{\"messages\": []}\n").unwrap();
        let rows = loader
            .load(&LoadConfig::new(DatasetSource::Path(
                directory.path().to_path_buf(),
            )))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
    }

    /// The recorded directory-autodetection divergence,
    /// pinned. The oracle's directory probe (`_dir_has_raw_payload_jsonl`)
    /// checks only the object + `messages`-list shape, so a directory of
    /// `conversation_id` rows is ACCEPTED there; native detection applies the
    /// full `is_raw_payload` veto set and refuses (fail-closed for ambiguous
    /// loaders — the trajectory loader owns those rows).
    #[test]
    fn directory_detection_applies_the_vetoes_unlike_the_oracle_probe() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("a.jsonl"),
            "{\"messages\": [], \"conversation_id\": \"x\"}\n",
        )
        .unwrap();
        assert!(!directory_has_raw_payload(directory.path()));
        // A directory whose rows pass the vetoes is still detected.
        std::fs::write(directory.path().join("b.jsonl"), "{\"messages\": []}\n").unwrap();
        assert!(directory_has_raw_payload(directory.path()));
        // A directory with only malformed members is not detected (both
        // engines: the oracle's probe skips unreadable JSON).
        let malformed = tempfile::tempdir().unwrap();
        std::fs::write(malformed.path().join("bad.jsonl"), "{bad\n").unwrap();
        assert!(!directory_has_raw_payload(malformed.path()));
    }

    /// Directory mode composes one session per member file
    /// with turns in line order.
    #[tokio::test]
    async fn directory_mode_groups_sessions_by_file_with_ordered_turns() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("a.jsonl"),
            "{\"messages\":[], \"model\":\"first\"}\n{\"messages\":[], \"model\":\"second\"}\n",
        )
        .unwrap();
        std::fs::write(
            directory.path().join("b.jsonl"),
            "{\"messages\":[], \"model\":\"third\"}\n",
        )
        .unwrap();
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(RawPayloadDatasetLoader),
                Arc::new(RawPayloadComposer),
            ))
            .unwrap();
        let dataset = registry
            .build_dataset(
                Some("raw_payload"),
                &LoadConfig::new(DatasetSource::Path(directory.path().to_path_buf())),
                &ComposeConfig::new("fallback", RngRoot::new(Some(0))),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        // Two sessions (one per file), ordered turns within each.
        assert_eq!(dataset.conversations().len(), 2);
        let models: Vec<Vec<&str>> = dataset
            .conversations()
            .iter()
            .map(|conversation| {
                conversation
                    .turns
                    .iter()
                    .map(|turn| turn.model.as_ref().unwrap().as_str())
                    .collect()
            })
            .collect();
        assert_eq!(models, [vec!["first", "second"], vec!["third"]]);
    }

    /// The typed decoder must accept and reject exactly what the `Value`
    /// reader did, and derive the same scalars. This covers unknown fields,
    /// out-of-range numbers, lone surrogates, invalid escapes, deep nesting,
    /// duplicate keys, non-objects, and every output-length shape.
    #[test]
    fn typed_payload_decode_matches_value_acceptance_and_scalars() {
        let deep = format!("{}0{}", "[".repeat(128), "]".repeat(128));
        let payloads: Vec<String> = vec![
            r#"{"messages":[{"role":"user","content":"hi"}],"model":"m","max_tokens":5,"stream":true}"#.into(),
            r#"{"messages":[],"extra":{"a":[1,2,{"b":null}]},"unknown":"\u00e9"}"#.into(),
            r#"{"token_ids":[1,2,3],"model":7,"stream":"yes","max_tokens":"9"}"#.into(),
            r#"{"messages":[],"max_tokens":-1,"max_completion_tokens":2}"#.into(),
            r#"{"messages":[],"max_tokens":1.0,"max_completion_tokens":2}"#.into(),
            r#"{"messages":[],"max_tokens":4294967296,"max_completion_tokens":2}"#.into(),
            r#"{"messages":[],"sampling_params":{"max_tokens":3,"temperature":0.5}}"#.into(),
            r#"{"messages":[],"sampling_params":[1,2,3]}"#.into(),
            r#"{"messages":[],"sampling_params":"x"}"#.into(),
            r#"{"messages":[],"model":null,"stream":null}"#.into(),
            r#"{"messages":[],"max_tokens":1,"max_tokens":2}"#.into(),
            r#"{"messages":[],"model":"a","model":"b"}"#.into(),
            r#"{"messages":[],"model":"a","model":null,"stream":true,"stream":0}"#.into(),
            r#"{"messages":[],"sampling_params":{"max_tokens":1,"max_tokens":null}}"#.into(),
            r#"{"messages":[],"sampling_params":{"max_tokens":1},"sampling_params":null}"#.into(),
            r#"{"messages":[],"extra":1e400,"other":"\uD800"}"#.into(),
            r#"{"messages":[],"extra":"\uD800","other":1e400}"#.into(),
            r#"{"messages":[],"model":1e400,"model":"valid"}"#.into(),
            r#"{"messages":[],"extra":{"$serde_json::private::RawValue":0}}"#.into(),
            r#"{"messages":[],"extra":{"$serde_json::private::RawValue":"1e400"}}"#.into(),
            r#"{"messages":[],"extra":{"$serde_json::private::RawValue":"0","trailing":1e400}}"#.into(),
            r#"{"messages":[],"extra":{"ordinary":0,"$serde_json::private::RawValue":0}}"#.into(),
            r#"{"$serde_json::private::RawValue":"{\"messages\":[],\"max_tokens\":9}"}"#.into(),
            r#"{"$serde_json::private::RawValue":"[]"}"#.into(),
            r#"{"$serde_json::private::RawValue":"{\"messages\":[]}"}"#.into(),
            r#"{"messages":[],"model":{"$serde_json::private::RawValue":"\"m\""}}"#.into(),
            r#"{"messages":[],"max_tokens":{"$serde_json::private::RawValue":"7"}}"#.into(),
            r#"{"messages":{"$serde_json::private::RawValue":"[]"}}"#.into(),
            r#"{"messages":[],"sampling_params":{"$serde_json::private::RawValue":"{\"max_tokens\":8}"}}"#.into(),
            r#"{"messages":[],"sampling_params":{"$serde_json::private::RawValue":"false"}}"#.into(),
            r#"{"messages":[],"extra":1e400}"#.into(),
            r#"{"messages":[],"extra":"\uD800"}"#.into(),
            r#"{"messages":[],"extra":"\uZZZZ"}"#.into(),
            r#"{"messages":[],"extra":{"\uDC00":0}}"#.into(),
            format!(r#"{{"messages":[],"extra":{deep}}}"#),
            r#"[]"#.into(),
            r#""text""#.into(),
            r#"42"#.into(),
            r#"null"#.into(),
            r#"true"#.into(),
            r#"{"messages":{},"token_ids":null}"#.into(),
            r#"{"messages":[1,2],"max_output_tokens":7}"#.into(),
        ];
        for payload in payloads {
            let value = serde_json::from_str::<Value>(&payload);
            let typed = serde_json::from_str::<RawPayloadRow>(&payload);
            match (value, typed) {
                (Ok(value), Ok(typed)) => {
                    let derived = RawPayloadRow::from_value(&value);
                    assert_eq!(typed.is_object, derived.is_object, "{payload}");
                    assert_eq!(typed.model, derived.model, "{payload}");
                    assert_eq!(
                        typed.resolved_max_tokens(),
                        derived.resolved_max_tokens(),
                        "{payload}"
                    );
                    assert_eq!(typed.stream, derived.stream, "{payload}");
                    assert_eq!(
                        typed.has_messages_array, derived.has_messages_array,
                        "{payload}"
                    );
                    assert_eq!(typed.has_token_ids, derived.has_token_ids, "{payload}");
                }
                (Err(value_error), Err(typed_error)) => {
                    assert_eq!(
                        typed_error.to_string(),
                        value_error.to_string(),
                        "{payload}"
                    );
                }
                (Ok(_), Err(error)) => {
                    panic!("typed rejected a Value-accepted payload {payload}: {error}")
                }
                (Err(error), Ok(_)) => {
                    panic!("typed accepted a Value-rejected payload {payload}: {error}")
                }
            }
        }
    }

    /// Generated differential harness over *combinations* of the
    /// visitor-sensitive features the hand-written battery pins one at a time.
    ///
    /// The battery proves each feature in isolation; this module composes them
    /// and re-checks all three axes on every case: accept/reject, the derived
    /// scalars, and byte-identical error text. Inputs come from a seeded
    /// generator, so a failure reports the seed and case index that reproduce
    /// it without any run-to-run randomness.
    ///
    /// Coverage is measured on what the decoder *reached*, not on what the
    /// recipe intended. The generator still records an intended-class mask for
    /// failure diagnostics, but the coverage assertions read the mask
    /// `decode_reach::decode_observed` returns from the decoder's own visitors
    /// on the final, post-transformation bytes. Truncation that removes a
    /// feature after its flag was set, and an earlier error that stops the
    /// decoder before a later feature, therefore both correctly leave that
    /// class unrecorded. The witness is conservative: classes the visitors do
    /// not inspect — a sentinel key in a non-first position of a nested map
    /// (only the first key is checked; later keys are consumed through
    /// `ValidatedSkip`), and duplicate keys below the top level or outside
    /// `sampling_params` — are never reported.
    mod generated_differential {
        use crate::dataset::loader::RawPayloadRow;
        // The recipe and the decoder share one set of class bits, so an
        // intended class and the class the decoder observed are directly
        // comparable.
        use crate::dataset::loader::decode_reach::{
            self, DEEP_NESTING, DUPLICATE_RECOGNIZED, DUPLICATE_UNRECOGNIZED, MALFORMED_TAIL,
            NON_OBJECT_TOP, NUMBER_EDGE, SENTINEL_FIRST, SENTINEL_NESTED, SENTINEL_NON_FIRST,
        };
        use serde_json::Value;

        /// Fixed seed: the corpus is identical on every run. It is printed in
        /// failure messages and in the success summary.
        const SEED: u64 = 0x5EED_2561_3FAC_03DF;
        /// Small enough for CI (a few thousand cheap parses), large enough to
        /// reach every recipe's interaction class hundreds of times.
        const CASES: usize = 3_000;

        const SENTINEL: &str = "$serde_json::private::RawValue";

        // Interaction-class bits. The generator records the class it *intends*
        // while building a case (for failure diagnostics); the coverage
        // assertions read the classes the decoder *observed* in the final
        // bytes. Both use the same bit values from `decode_reach`.
        const ALL_FEATURES: [(&str, u32); 9] = [
            ("sentinel-first", SENTINEL_FIRST),
            ("sentinel-non-first", SENTINEL_NON_FIRST),
            ("sentinel-nested", SENTINEL_NESTED),
            ("duplicate-recognized", DUPLICATE_RECOGNIZED),
            ("duplicate-unrecognized", DUPLICATE_UNRECOGNIZED),
            ("malformed-tail", MALFORMED_TAIL),
            ("non-object-top", NON_OBJECT_TOP),
            ("deep-nesting", DEEP_NESTING),
            ("number-edge", NUMBER_EDGE),
        ];

        /// Number literals the battery names, plus nearby ordinary values.
        const NUMBER_EDGE_LITERALS: &[&str] = &[
            "1e400",
            "-1e400",
            "-0",
            "4294967296",
            "4294967295",
            "4294967297",
            "9007199254740993",
            "18446744073709551616",
            "1.7976931348623157e308",
            "1e-400",
            "-9223372036854775809",
        ];
        const NUMBERS: &[&str] = &["0", "1", "2", "7", "-1", "0.5", "1.0", "42"];

        /// Documents embedded through the raw-value sentinel. The mix spans
        /// accepted scalars/containers, documents with their own duplicate
        /// keys, and documents the embedded parse must reject.
        const EMBEDDED: &[&str] = &[
            "[]",
            "{}",
            "null",
            "true",
            "false",
            "0",
            "7",
            "4294967296",
            "-0",
            "\"m\"",
            "{\"messages\":[]}",
            "{\"max_tokens\":8}",
            "{\"max_tokens\":8,\"max_tokens\":9}",
            "{\"messages\":[1,2]}",
            "{\"$serde_json::private::RawValue\":\"0\"}",
            "[1,2]",
            "1e400",
            "not json",
            "{\"messages\":[]} trailing",
        ];

        /// Malformed scalar fragments used where a value is expected.
        const BAD_SCALARS: &[&str] = &[
            r#""\uD800""#,
            r#""\uDC00""#,
            r#""\uZZZZ""#,
            r#""\u12""#,
            r#""\x41""#,
            r#""unterminated"#,
        ];
        const BAD_KEYS: &[&str] = &[r#""\uDC00""#, r#""\uZZZZ""#, r#""\x41""#];

        const UNKNOWN_KEYS: &[&str] = &[
            "extra",
            "other",
            "unknown",
            "zzz",
            "Messages",
            "max_token",
            "sampling_param",
            "token_id",
            "model_name",
            "streams",
        ];

        const RECOGNIZED_KEYS: &[&str] = &[
            "messages",
            "model",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "stream",
            "token_ids",
            "sampling_params",
        ];

        /// xorshift64: deterministic, seedable, and dependency-free.
        struct Prng(u64);

        impl Prng {
            fn new(seed: u64) -> Self {
                Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
            }

            fn next_u64(&mut self) -> u64 {
                let mut value = self.0;
                value ^= value << 13;
                value ^= value >> 7;
                value ^= value << 17;
                self.0 = value;
                value
            }

            fn below(&mut self, bound: usize) -> usize {
                (self.next_u64() % bound as u64) as usize
            }

            fn pick<'a, T>(&mut self, values: &'a [T]) -> &'a T {
                &values[self.below(values.len())]
            }

            fn chance(&mut self, percent: u64) -> bool {
                self.next_u64() % 100 < percent
            }
        }

        struct Case {
            input: String,
            features: u32,
        }

        fn quote(text: &str) -> String {
            serde_json::to_string(text).expect("JSON string encoding cannot fail")
        }

        /// Render already-quoted keys and already-rendered values as an object.
        fn render(entries: &[(String, String)]) -> String {
            let body = entries
                .iter()
                .map(|(key, value)| format!("{key}:{value}"))
                .collect::<Vec<_>>()
                .join(",");
            format!("{{{body}}}")
        }

        fn number(rng: &mut Prng, features: &mut u32) -> String {
            if rng.chance(55) {
                *features |= NUMBER_EDGE;
                (*rng.pick(NUMBER_EDGE_LITERALS)).to_owned()
            } else {
                (*rng.pick(NUMBERS)).to_owned()
            }
        }

        /// A sentinel-first map. `trailing` sometimes appends a second key,
        /// which both readers must reject (Value short-circuits the map after
        /// the sentinel and then fails to find the closing brace).
        fn sentinel_map(rng: &mut Prng, features: &mut u32, trailing: bool) -> String {
            let embedded = *rng.pick(EMBEDDED);
            if trailing && rng.chance(60) {
                format!(
                    "{{\"{SENTINEL}\":{},\"trailing\":{}}}",
                    quote(embedded),
                    number(rng, features)
                )
            } else {
                format!("{{\"{SENTINEL}\":{}}}", quote(embedded))
            }
        }

        /// An arbitrary JSON value composed from the battery's fragments.
        /// `depth` bounds recursion; sentinel maps built here are nested.
        fn value(rng: &mut Prng, features: &mut u32, depth: usize) -> String {
            if depth == 0 {
                return match rng.below(5) {
                    0 => "null".to_owned(),
                    1 => {
                        if rng.chance(50) {
                            "true".to_owned()
                        } else {
                            "false".to_owned()
                        }
                    }
                    2 | 3 => number(rng, features),
                    _ => (*rng.pick(BAD_SCALARS)).to_owned(),
                };
            }
            match rng.below(11) {
                0 => "null".to_owned(),
                1 => "true".to_owned(),
                2 => "false".to_owned(),
                3 | 4 => number(rng, features),
                5 => quote("x"),
                6 => {
                    let count = rng.below(3);
                    let items: Vec<String> = (0..count)
                        .map(|_| value(rng, features, depth - 1))
                        .collect();
                    format!("[{}]", items.join(","))
                }
                7 => {
                    let count = 1 + rng.below(3);
                    let mut entries = Vec::new();
                    for _ in 0..count {
                        let key = if rng.chance(10) {
                            (*rng.pick(BAD_KEYS)).to_owned()
                        } else {
                            quote(rng.pick(&["k", "a", "max_tokens", "messages", "zz"]))
                        };
                        entries.push((key, value(rng, features, depth - 1)));
                    }
                    if rng.chance(40) {
                        // Duplicate the first key, adjacent.
                        let (key, _) = entries[0].clone();
                        entries.push((key, value(rng, features, depth - 1)));
                    }
                    render(&entries)
                }
                8 | 9 => {
                    *features |= SENTINEL_FIRST | SENTINEL_NESTED;
                    sentinel_map(rng, features, true)
                }
                _ => {
                    // Sentinel in a non-first position: an ordinary field whose
                    // value happens to be a string.
                    *features |= SENTINEL_NON_FIRST | SENTINEL_NESTED;
                    let embedded = *rng.pick(EMBEDDED);
                    render(&[
                        (quote("x"), number(rng, features)),
                        (quote(SENTINEL), quote(embedded)),
                    ])
                }
            }
        }

        fn recognized_key(rng: &mut Prng) -> &'static str {
            rng.pick(RECOGNIZED_KEYS)
        }

        fn messages_value(rng: &mut Prng, features: &mut u32) -> String {
            match rng.below(7) {
                0 => "[]".to_owned(),
                1 => "[1,2]".to_owned(),
                2 => "{}".to_owned(),
                3 => "null".to_owned(),
                4 => quote("x"),
                5 => {
                    *features |= SENTINEL_FIRST | SENTINEL_NESTED;
                    sentinel_map(rng, features, false)
                }
                _ => value(rng, features, 1),
            }
        }

        fn model_value(rng: &mut Prng, features: &mut u32) -> String {
            match rng.below(6) {
                0 => quote("m"),
                1 => quote(""),
                2 => "null".to_owned(),
                3 => number(rng, features),
                4 => "7".to_owned(),
                _ => value(rng, features, 1),
            }
        }

        fn length_value(rng: &mut Prng, features: &mut u32) -> String {
            match rng.below(6) {
                0 | 1 => number(rng, features),
                2 => quote("9"),
                3 => "null".to_owned(),
                4 => {
                    *features |= NUMBER_EDGE;
                    "4294967296".to_owned()
                }
                _ => value(rng, features, 1),
            }
        }

        fn stream_value(rng: &mut Prng, features: &mut u32) -> String {
            match rng.below(6) {
                0 => "true".to_owned(),
                1 => "false".to_owned(),
                2 => "0".to_owned(),
                3 => quote("yes"),
                4 => "null".to_owned(),
                _ => value(rng, features, 1),
            }
        }

        fn sampling_params_value(rng: &mut Prng, features: &mut u32) -> String {
            match rng.below(7) {
                0 => render(&[(quote("max_tokens"), number(rng, features))]),
                1 => {
                    *features |= DUPLICATE_RECOGNIZED;
                    render(&[
                        (quote("max_tokens"), number(rng, features)),
                        (quote("max_tokens"), number(rng, features)),
                    ])
                }
                2 => render(&[
                    (quote("max_tokens"), number(rng, features)),
                    (quote("temperature"), "0.5".to_owned()),
                ]),
                3 => {
                    *features |= SENTINEL_FIRST | SENTINEL_NESTED;
                    sentinel_map(rng, features, true)
                }
                4 => {
                    *features |= SENTINEL_NON_FIRST | SENTINEL_NESTED;
                    render(&[
                        (quote("temperature"), "0.5".to_owned()),
                        (quote(SENTINEL), quote(rng.pick(EMBEDDED))),
                    ])
                }
                5 => "null".to_owned(),
                _ => value(rng, features, 1),
            }
        }

        fn recognized_entry(rng: &mut Prng, features: &mut u32) -> (String, String) {
            let key = recognized_key(rng);
            (quote(key), recognized_value(rng, key, features))
        }

        fn recognized_value(rng: &mut Prng, key: &str, features: &mut u32) -> String {
            match key {
                "messages" => messages_value(rng, features),
                "model" => model_value(rng, features),
                "max_tokens" | "max_completion_tokens" | "max_output_tokens" => {
                    length_value(rng, features)
                }
                "stream" => stream_value(rng, features),
                "token_ids" => value(rng, features, 2),
                _ => sampling_params_value(rng, features),
            }
        }

        fn extra_entries(
            rng: &mut Prng,
            features: &mut u32,
            count: usize,
        ) -> Vec<(String, String)> {
            (0..count)
                .map(|_| {
                    if rng.chance(50) {
                        recognized_entry(rng, features)
                    } else {
                        (quote(rng.pick(UNKNOWN_KEYS)), value(rng, features, 2))
                    }
                })
                .collect()
        }

        /// Sentinel key in first position, optionally followed by other fields
        /// (which both readers must reject).
        fn sentinel_first_case(rng: &mut Prng) -> Case {
            let mut features = SENTINEL_FIRST;
            let mut entries = vec![(quote(SENTINEL), quote(rng.pick(EMBEDDED)))];
            if rng.chance(50) {
                entries.push((quote("max_tokens"), number(rng, &mut features)));
            }
            let extra_count = rng.below(3);
            entries.extend(extra_entries(rng, &mut features, extra_count));
            Case {
                input: render(&entries),
                features,
            }
        }

        /// Sentinel key after other fields (an ordinary field for both
        /// readers), with a duplicated recognized key around it.
        fn sentinel_non_first_case(rng: &mut Prng) -> Case {
            let mut features = SENTINEL_NON_FIRST | DUPLICATE_RECOGNIZED;
            let key = recognized_key(rng).to_owned();
            let mut entries = vec![
                (quote(&key), recognized_value(rng, &key, &mut features)),
                (quote("pad"), "0".to_owned()),
                (quote(SENTINEL), quote(rng.pick(EMBEDDED))),
                (quote(&key), recognized_value(rng, &key, &mut features)),
            ];
            let extra_count = rng.below(3);
            entries.extend(extra_entries(rng, &mut features, extra_count));
            Case {
                input: render(&entries),
                features,
            }
        }

        /// A recognized key duplicated adjacent or separated.
        fn duplicate_recognized_case(rng: &mut Prng) -> Case {
            let mut features = DUPLICATE_RECOGNIZED;
            let key = recognized_key(rng).to_owned();
            let first = recognized_value(rng, &key, &mut features);
            let second = recognized_value(rng, &key, &mut features);
            let mut entries = Vec::new();
            if rng.chance(50) {
                entries.push((quote(&key), first));
                entries.push((quote(&key), second));
            } else {
                entries.push((quote(&key), first));
                entries.push((quote(rng.pick(UNKNOWN_KEYS)), value(rng, &mut features, 1)));
                entries.push((quote(&key), second));
            }
            let extra_count = rng.below(3);
            entries.extend(extra_entries(rng, &mut features, extra_count));
            Case {
                input: render(&entries),
                features,
            }
        }

        /// An unrecognized key duplicated adjacent.
        fn duplicate_unrecognized_case(rng: &mut Prng) -> Case {
            let mut features = DUPLICATE_UNRECOGNIZED;
            let key = *rng.pick(UNKNOWN_KEYS);
            let mut entries = vec![
                (quote(key), value(rng, &mut features, 2)),
                (quote(key), value(rng, &mut features, 2)),
            ];
            let extra_count = rng.below(3);
            entries.extend(extra_entries(rng, &mut features, extra_count));
            Case {
                input: render(&entries),
                features,
            }
        }

        /// The interaction class the final review named: a nested sentinel map
        /// combined with a duplicate recognized field and a malformed tail.
        fn combined_case(rng: &mut Prng) -> Case {
            let mut features = SENTINEL_NESTED | DUPLICATE_RECOGNIZED | MALFORMED_TAIL;
            let key = recognized_key(rng).to_owned();
            let mut entries = vec![(quote(&key), recognized_value(rng, &key, &mut features))];
            // Duplicate the recognized key with an arbitrary (often
            // sentinel-carrying) value.
            entries.push((quote(&key), value(rng, &mut features, 1)));
            // An unknown field carrying a sentinel-first map with a trailing
            // entry, so the sentinel and the duplicate coexist at depth.
            features |= SENTINEL_FIRST | SENTINEL_NESTED;
            entries.push((
                quote(rng.pick(UNKNOWN_KEYS)),
                sentinel_map(rng, &mut features, true),
            ));
            let (input, applied) = malformed_tail(render(&entries), rng);
            debug_assert!(applied);
            Case { input, features }
        }

        /// A non-object top-level document, including arrays that carry a
        /// nested sentinel map.
        fn non_object_case(rng: &mut Prng) -> Case {
            let mut features = NON_OBJECT_TOP;
            let input = match rng.below(6) {
                0 => number(rng, &mut features),
                1 => quote("text"),
                2 => "null".to_owned(),
                3 => "true".to_owned(),
                4 => {
                    features |= SENTINEL_FIRST | SENTINEL_NESTED;
                    format!(
                        "[{},{}]",
                        sentinel_map(rng, &mut features, true),
                        value(rng, &mut features, 1)
                    )
                }
                _ => (*rng.pick(BAD_SCALARS)).to_owned(),
            };
            Case { input, features }
        }

        /// Nesting at and around serde_json's 128-level recursion limit, either
        /// as the whole document or beside a duplicated recognized field.
        fn deep_case(rng: &mut Prng) -> Case {
            let mut features = DEEP_NESTING;
            let depth = *rng.pick(&[64usize, 126, 127, 128, 129, 130, 131, 200]);
            let deep = if rng.chance(50) {
                format!("{}0{}", "[".repeat(depth), "]".repeat(depth))
            } else {
                format!("{}{}{}", "{\"a\":".repeat(depth), "0", "}".repeat(depth))
            };
            if rng.chance(50) {
                Case {
                    input: deep,
                    features,
                }
            } else {
                let entries = vec![
                    (quote("messages"), "[]".to_owned()),
                    (quote("max_tokens"), number(rng, &mut features)),
                    (quote("max_tokens"), "1".to_owned()),
                    (quote("extra"), deep),
                ];
                features |= DUPLICATE_RECOGNIZED;
                Case {
                    input: render(&entries),
                    features,
                }
            }
        }

        /// A broad mix: random recognized and unknown fields, with the sentinel
        /// sometimes first.
        fn random_object_case(rng: &mut Prng) -> Case {
            let mut features = 0;
            let count = 1 + rng.below(5);
            let mut entries: Vec<(String, String)> = (0..count)
                .map(|_| recognized_entry(rng, &mut features))
                .collect();
            if rng.chance(35) {
                features |= SENTINEL_FIRST;
                entries.insert(0, (quote(SENTINEL), quote(rng.pick(EMBEDDED))));
            }
            let extra_count = rng.below(3);
            entries.extend(extra_entries(rng, &mut features, extra_count));
            Case {
                input: render(&entries),
                features,
            }
        }

        /// Truncated or dangling tails: a cut inside the document, a removed
        /// closer, a dangling separator, or trailing garbage.
        fn malformed_tail(mut input: String, rng: &mut Prng) -> (String, bool) {
            match rng.below(7) {
                0 => {
                    let length = input.len();
                    if length <= 1 {
                        return (input, false);
                    }
                    let start = length / 2;
                    let mut cut = start + rng.below(length - start);
                    while !input.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    input.truncate(cut);
                    (input, true)
                }
                1 => {
                    input.pop();
                    (input, true)
                }
                2 => {
                    input.push(',');
                    (input, true)
                }
                3 => {
                    input.push(':');
                    (input, true)
                }
                4 => {
                    input.push('"');
                    (input, true)
                }
                5 => {
                    if let Some(position) = input.rfind('}') {
                        input.remove(position);
                    } else {
                        input.pop();
                    }
                    (input, true)
                }
                _ => {
                    input.push_str(" x");
                    (input, true)
                }
            }
        }

        fn generate_case(rng: &mut Prng, index: usize) -> Case {
            let mut case = match index % 8 {
                0 => sentinel_first_case(rng),
                1 => sentinel_non_first_case(rng),
                2 => duplicate_recognized_case(rng),
                3 => duplicate_unrecognized_case(rng),
                4 => combined_case(rng),
                5 => non_object_case(rng),
                6 => deep_case(rng),
                _ => random_object_case(rng),
            };
            if rng.chance(30) {
                let (input, applied) = malformed_tail(case.input, rng);
                case.input = input;
                if applied {
                    case.features |= MALFORMED_TAIL;
                }
            }
            case
        }

        /// Compare every axis the hand-written battery compares. Returns the
        /// first difference instead of panicking so the mutation test can reuse
        /// the same contract.
        fn divergence(payload: &str) -> Option<String> {
            match (
                serde_json::from_str::<Value>(payload),
                serde_json::from_str::<RawPayloadRow>(payload),
            ) {
                (Ok(value), Ok(typed)) => {
                    compare_views(&typed, &RawPayloadRow::from_value(&value)).err()
                }
                (Err(value_error), Err(typed_error)) => {
                    let value_text = value_error.to_string();
                    let typed_text = typed_error.to_string();
                    (value_text != typed_text).then(|| {
                        format!("error text differs: value={value_text:?} typed={typed_text:?}")
                    })
                }
                (Ok(_), Err(error)) => {
                    Some(format!("typed rejected a Value-accepted payload: {error}"))
                }
                (Err(error), Ok(_)) => {
                    Some(format!("typed accepted a Value-rejected payload: {error}"))
                }
            }
        }

        fn compare_views(typed: &RawPayloadRow, derived: &RawPayloadRow) -> Result<(), String> {
            let mut differences = Vec::new();
            macro_rules! check {
                ($field:ident) => {
                    if typed.$field != derived.$field {
                        differences.push(format!(
                            concat!(stringify!($field), ": typed={:?} value={:?}"),
                            typed.$field, derived.$field
                        ));
                    }
                };
            }
            check!(is_object);
            check!(model);
            check!(max_tokens);
            check!(max_completion_tokens);
            check!(max_output_tokens);
            check!(sampling_params_max_tokens);
            check!(stream);
            check!(has_messages_array);
            check!(has_token_ids);
            if typed.resolved_max_tokens() != derived.resolved_max_tokens() {
                differences.push(format!(
                    "resolved_max_tokens: typed={:?} value={:?}",
                    typed.resolved_max_tokens(),
                    derived.resolved_max_tokens()
                ));
            }
            if differences.is_empty() {
                Ok(())
            } else {
                Err(differences.join("; "))
            }
        }

        #[test]
        fn generated_combinations_match_value_acceptance_scalars_and_errors() {
            let mut rng = Prng::new(SEED);
            let cases: Vec<Case> = (0..CASES)
                .map(|index| generate_case(&mut rng, index))
                .collect();

            // Coverage proves composition only if the *decoder* reached each
            // interaction class in the final bytes. A flag recorded while
            // building the recipe cannot show that: a later transformation can
            // remove a feature after its flag was set, and an earlier parse
            // error stops the decoder before a later feature. `decode_observed`
            // records classes from the decoder's own visitors on the exact
            // bytes under test, so an unrecorded class here is one the decoder
            // did not reach.
            let mut observations = Vec::with_capacity(cases.len());
            let mut observed_counts = [0usize; ALL_FEATURES.len()];
            for case in &cases {
                let (_, mut observed) = decode_reach::decode_observed(&case.input);
                if serde_json::from_str::<Value>(&case.input).is_err() {
                    // Post-transformation witness the visitors cannot see: the
                    // final document is not valid JSON, so the decoder failed
                    // on it.
                    observed |= MALFORMED_TAIL;
                }
                for (index, (_, bit)) in ALL_FEATURES.iter().enumerate() {
                    if observed & *bit != 0 {
                        observed_counts[index] += 1;
                    }
                }
                observations.push(observed);
            }
            for (index, (name, _)) in ALL_FEATURES.iter().enumerate() {
                assert!(
                    observed_counts[index] > 0,
                    "the decoder never reached the {name} class in the generated corpus"
                );
            }
            let combinations = |bits: u32| {
                observations
                    .iter()
                    .filter(|observed| **observed & bits == bits)
                    .count()
            };
            let sentinel_any = SENTINEL_FIRST | SENTINEL_NON_FIRST;
            assert!(
                combinations(
                    sentinel_any | SENTINEL_NESTED | DUPLICATE_RECOGNIZED | MALFORMED_TAIL
                ) > 0,
                "the decoder never reached sentinel + duplicate + malformed together"
            );
            assert!(
                combinations(SENTINEL_NON_FIRST | DUPLICATE_RECOGNIZED) > 0,
                "the decoder never reached a non-first sentinel beside a duplicate"
            );
            assert!(
                combinations(NON_OBJECT_TOP | SENTINEL_NESTED) > 0,
                "the decoder never reached a non-object top level carrying a nested sentinel"
            );
            assert!(
                combinations(DEEP_NESTING | DUPLICATE_RECOGNIZED) > 0,
                "the decoder never reached deep nesting beside a duplicate"
            );
            assert!(
                combinations(SENTINEL_FIRST | NUMBER_EDGE) > 0,
                "the decoder never reached a first-position sentinel beside a number edge case"
            );

            let mut accepted = 0usize;
            let mut rejected = 0usize;
            for (index, case) in cases.iter().enumerate() {
                if serde_json::from_str::<Value>(&case.input).is_ok() {
                    accepted += 1;
                } else {
                    rejected += 1;
                }
                if let Some(difference) = divergence(&case.input) {
                    panic!(
                        "generated differential divergence at case {index} \
                         (seed={SEED:#018x}, features={:#011b})\n  input: {:?}\n  {difference}",
                        case.features, case.input
                    );
                }
            }
            assert!(
                accepted > 0 && rejected > 0,
                "corpus must exercise both axes: accepted={accepted} rejected={rejected}"
            );
            let observed_classes = observed_counts.iter().filter(|count| **count > 0).count();
            eprintln!(
                "generated differential: {CASES} cases, {accepted} accepted / {rejected} rejected, \
                 {observed_classes}/{} interaction classes observed by the decoder, \
                 seed={SEED:#018x}",
                ALL_FEATURES.len()
            );
        }

        /// Proves the comparison contract is not vacuous: a decoder that
        /// perturbs one scalar by a single bit must be reported as divergent by
        /// the same `compare_views` the harness uses.
        #[test]
        fn harness_flags_a_deliberate_scalar_divergence() {
            let mut rng = Prng::new(SEED ^ 0xA5A5_A5A5);
            let mut mutations = 0usize;
            for index in 0..CASES {
                let case = generate_case(&mut rng, index);
                let Ok(value) = serde_json::from_str::<Value>(&case.input) else {
                    continue;
                };
                let derived = RawPayloadRow::from_value(&value);
                let mut mutant = derived.clone();
                mutant.has_token_ids = !mutant.has_token_ids;
                assert!(
                    compare_views(&mutant, &derived).is_err(),
                    "comparison failed to flag a flipped has_token_ids for {:?}",
                    case.input
                );
                mutations += 1;
                if mutations == 64 {
                    break;
                }
            }
            assert_eq!(
                mutations, 64,
                "not enough Value-accepted generated cases to mutate"
            );
        }

        /// Byte-level malformed UTF-8: the string-based battery cannot reach
        /// this class. Both decoders must reject every sequence, with the same
        /// error text.
        #[test]
        fn malformed_utf8_bytes_reject_identically() {
            let cases: &[(&str, &[u8])] = &[
                (
                    "lone continuation byte",
                    b"{\"messages\":[],\"extra\":\"\x80\"}",
                ),
                (
                    "truncated two-byte sequence",
                    b"{\"messages\":[],\"extra\":\"\xC3\"}",
                ),
                (
                    "truncated three-byte sequence",
                    b"{\"messages\":[],\"extra\":\"\xE2\x82\"}",
                ),
                (
                    "truncated four-byte sequence",
                    b"{\"messages\":[],\"extra\":\"\xF0\x9F\x98\"}",
                ),
                (
                    "overlong two-byte encoding",
                    b"{\"messages\":[],\"extra\":\"\xC0\xAF\"}",
                ),
                (
                    "overlong three-byte encoding",
                    b"{\"messages\":[],\"extra\":\"\xE0\x80\xAF\"}",
                ),
                (
                    "overlong four-byte encoding",
                    b"{\"messages\":[],\"extra\":\"\xF0\x80\x80\xAF\"}",
                ),
                (
                    "utf-8 encoded surrogate d800",
                    b"{\"messages\":[],\"extra\":\"\xED\xA0\x80\"}",
                ),
                (
                    "utf-8 encoded surrogate dfff",
                    b"{\"messages\":[],\"extra\":\"\xED\xBF\xBF\"}",
                ),
                (
                    "code point above u+10ffff",
                    b"{\"messages\":[],\"extra\":\"\xF4\x90\x80\x80\"}",
                ),
                ("invalid byte ff", b"{\"messages\":[],\"extra\":\"\xFF\"}"),
                ("malformed key byte", b"{\"messages\":[],\"\xC3\":0}"),
                (
                    "truncated key sequence",
                    b"{\"messages\":[],\"\xE2\x82\":0}",
                ),
                ("malformed top-level byte", b"\x80"),
                ("truncated top-level sequence", b"\xE2\x82"),
            ];
            for (label, bytes) in cases.iter().copied() {
                let value = serde_json::from_slice::<Value>(bytes);
                let typed = serde_json::from_slice::<RawPayloadRow>(bytes);
                assert!(
                    value.is_err(),
                    "reference Value reader accepted malformed bytes for {label}"
                );
                match (value, typed) {
                    (Err(value_error), Err(typed_error)) => assert_eq!(
                        typed_error.to_string(),
                        value_error.to_string(),
                        "error text differs for {label}: bytes={bytes:?}"
                    ),
                    (_, typed) => {
                        panic!(
                            "typed decoder did not reject malformed bytes for {label}: {typed:?}"
                        )
                    }
                }
            }
        }
    }

    /// Typed rows keep the exact authored bytes and accept unknown fields.
    #[tokio::test]
    async fn typed_rows_retain_exact_wire_and_accept_unknown_fields() {
        let line = b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"unknown\":{\"x\":[1,2]},\"model\":\"m\",\"max_tokens\":7,\"stream\":true}";
        let mut input = line.to_vec();
        input.push(b'\n');
        let rows = RawPayloadDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from(input))))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].value.is_null());
        let Some(TypedRowPayload::RawPayload(typed)) = &rows[0].typed else {
            panic!("expected a typed raw-payload row");
        };
        assert_eq!(typed.model.as_deref(), Some("m"));
        assert_eq!(typed.resolved_max_tokens(), Some(7));
        assert_eq!(typed.stream, Some(true));
        assert!(typed.has_messages_array);
        assert_eq!(rows[0].wire.as_deref(), Some(line.as_slice()));
    }

    /// Load-time rejection matches the `Value` reader for values only a
    /// validated skip can catch.
    #[tokio::test]
    async fn typed_rows_reject_values_the_value_reader_rejected() {
        for payload in [
            b"{\"messages\":[],\"extra\":1e400}".as_slice(),
            b"{\"messages\":[],\"extra\":\"\\uD800\"}".as_slice(),
            b"{\"messages\":[],\"extra\":{\"\\uDC00\":0}}".as_slice(),
        ] {
            let expected = serde_json::from_slice::<Value>(payload)
                .unwrap_err()
                .to_string();
            let error = RawPayloadDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Bytes(
                    Bytes::copy_from_slice(payload),
                )))
                .await
                .unwrap_err();
            let DatasetError::Validation(message) = error else {
                panic!("unexpected error {error:?}");
            };
            assert!(
                message.contains(&expected),
                "expected {expected:?} in {message:?}"
            );
        }
    }

    #[test]
    fn compose_rejects_non_objects_before_missing_wire() {
        for (is_typed, is_token_native) in [(false, false), (true, false), (false, true)] {
            let row = RawRow {
                source_scope: None,
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: is_typed.then(|| TypedRowPayload::RawPayload(Box::default())),
                origin: RowOrigin::Inline { index: 0 },
            };
            let mut config = ComposeConfig::new("fallback", RngRoot::new(Some(0)));
            config.requires_raw_token_ids = is_token_native;
            let error = RawPayloadComposer
                .compose(
                    vec![row],
                    &config,
                    &RejectingTokenizer,
                    &mut LayeredSegmentBuilder::new(),
                    &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                    &mut SessionIdGenerator::new("test"),
                )
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "invalid dataset: inline record 0: payload must be a JSON object"
            );
        }
    }

    #[tokio::test]
    async fn mooncake_rejects_raw_payload_typed_channels() {
        let rows = RawPayloadDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from_static(
                br#"{"messages":[]}"#,
            ))))
            .await
            .unwrap();
        for has_structural_synthesis in [false, true] {
            let mut config = ComposeConfig::new("fallback", RngRoot::new(Some(0)));
            if has_structural_synthesis {
                config.trace_synthesis = Some(crate::dataset::synthesis::TraceSynthesisConfig {
                    speedup_ratio: 2.0,
                    ..Default::default()
                });
            }
            let error = crate::dataset::loaders::trace::MooncakeTraceComposer
                .compose(
                    rows.clone(),
                    &config,
                    &TiktokenTokenizer::builtin(),
                    &mut LayeredSegmentBuilder::new(),
                    &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                    &mut SessionIdGenerator::new("test"),
                )
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("Mooncake composer received a raw-payload typed row")
            );
        }
    }

    /// The token-native path keeps the decoded `Value` row so composition does
    /// not pay a typed decode plus a re-parse.
    #[tokio::test]
    async fn token_native_load_keeps_the_value_row() {
        let mut config = LoadConfig::new(DatasetSource::Bytes(Bytes::from_static(
            br#"{"token_ids":[1,2],"model":"m"}"#,
        )));
        config.requires_raw_token_ids = true;
        let rows = RawPayloadDatasetLoader.load(&config).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].typed.is_none());
        assert_eq!(rows[0].value["model"], "m");
    }

    /// `inputs_json` keeps each payload's exact source slice.
    #[tokio::test]
    async fn inputs_json_typed_rows_keep_exact_payload_bytes() {
        let document = br#"{"data":[{"session_id":"s","payloads":[{"messages":[{"role":"user","content":"hi"}],"extra":{"k":1}}]}]}"#;
        let rows = InputsJsonPayloadLoader
            .load(&LoadConfig::new(DatasetSource::Bytes(Bytes::from_static(
                document,
            ))))
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].value.is_null());
        let Some(TypedRowPayload::RawPayload(typed)) = &rows[0].typed else {
            panic!("expected a typed inputs-json row");
        };
        assert!(typed.is_object && typed.has_messages_array);
        assert_eq!(
            rows[0].wire.as_deref(),
            Some(&br#"{"messages":[{"role":"user","content":"hi"}],"extra":{"k":1}}"#[..])
        );
    }
}
