// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI protocol dialects and shared endpoint behavior.

use crate::cpython_compat::repr::value_is_truthy;
use crate::model::exchange::headers::HeaderList;
use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

use crate::model::exchange::endpoint_models::EmbeddingVector;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::{Map, Value, json};
use smallvec::SmallVec;

use crate::endpoints::Endpoint;
use crate::endpoints::anthropic::apply_messages_auth_headers;
use crate::endpoints::config::{EndpointConfig, RawEndpointConfig, SystemPromptListSeparator};
use crate::endpoints::contract::{apply_bearer_auth_header, number_array, try_extract_embeddings};
use crate::endpoints::extraction::{PartTypes, extract_inputs};
use crate::endpoints::metadata::EndpointType;
use crate::endpoints::models::{
    AudioResponseData, EndpointError, EndpointResult, ExtractedPayload, ImageDataItem,
    ImageResponseData, Media, ParsedResponse, RequestInfo, RequestRecord, ResponseData,
    ServerResponse, Turn, VideoResponseData,
};
use crate::endpoints::registry::{
    PreparedEndpointBehavior, PreparedReadinessRequest, PreparedRequest, ProgramItem,
    ReadinessMethod, ReadinessPolicy, ReadinessSuccess, WebSocketCapabilities,
    WebSocketConnectionModel, WebSocketCorrelation, WebSocketDialect, format_legacy_payload,
};
#[cfg(test)]
use crate::model::exchange::credit::CreditPhase;
use crate::model::exchange::endpoint::CurrentTurnBoundary;
use crate::model::exchange::endpoint::Overrides;
use crate::model::exchange::endpoint::PreparedWsMessage;
use crate::model::exchange::endpoint::PreparedWsMessageRole;
use crate::model::exchange::endpoint::PreparedWsOpcode;
use crate::model::exchange::endpoint::PreparedWsOperation;
use crate::segment_store::body_plan::{BodyPlan, JsonBodyMaterializer};
use crate::segment_store::segment::SegmentStore;

mod audio_transcription;
mod chat;
/// Incremental semantic projection of complete Chat responses.
pub mod chat_json;
mod image_edit;
mod image_generation;
mod video_generation;
pub use audio_transcription::*;
pub use chat::*;
pub use image_edit::*;
pub use image_generation::*;
pub use video_generation::*;

mod responses;
pub use responses::*;

mod realtime;
pub use realtime::*;

mod completions;
pub use completions::*;

mod embeddings;
pub use embeddings::*;

mod chat_embeddings;
pub use chat_embeddings::*;
mod nvext_token_data;
pub use nvext_token_data::*;

/// Select model discovery, the dialect's minimal inference request, or both.
pub(crate) fn openai_readiness_policy(
    config: &EndpointConfig,
    model: &str,
    inference: PreparedReadinessRequest,
) -> EndpointResult<ReadinessPolicy> {
    let models = PreparedReadinessRequest {
        method: ReadinessMethod::Get,
        path: "/v1/models".into(),
        headers: inference.headers.clone(),
        body: None,
        success: ReadinessSuccess::ModelListed(model.into()),
    };
    match config.wait_for_model_mode.as_str() {
        "models" => Ok(ReadinessPolicy::Request(models)),
        "inference" => Ok(ReadinessPolicy::Request(inference)),
        "both" => Ok(ReadinessPolicy::Requests(vec![models, inference])),
        mode => Err(EndpointError::InvalidConfig(format!(
            "unsupported readiness mode {mode:?}"
        ))),
    }
}

/// Emit the weaker-signal fallback warning once per endpoint type per process.
///
/// `readiness_policy` is called once per model and again per URL per model, and
/// a run may validate in both the parent and the `--execute-v2` child, so the
/// same warning would otherwise repeat ten or more times for one run and bury
/// the signal it carries.
fn warn_fallback_probe_once(endpoint_id: &str) {
    static WARNED: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let warned = WARNED.get_or_init(Default::default);
    // A poisoned lock only means another thread panicked while recording a
    // warning; the warning is still worth emitting.
    let mut warned = warned
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if warned.insert(endpoint_id.to_owned()) {
        tracing::warn!(
            endpoint_type = endpoint_id,
            "inference readiness probe has no dedicated request template for this \
             endpoint type; using the chat-compatible fallback. This checks server \
             liveness but may not prove model readiness for that endpoint type."
        );
    }
}

/// The oracle's chat-compatible liveness fallback for dialects with no
/// dedicated readiness template.
///
/// The readiness oracle keys its canned request on the endpoint type and, for a
/// type it has no entry for, warns and probes the chat dialect instead. The
/// probe then proves the server is live without proving that this dialect can
/// serve. Declaring the fallback in the dialect keeps orchestration free of any
/// implicit substitution: the dialect itself owns the request it sends, and the
/// warning names the weaker signal so an operator can tell why a probe passed.
pub(crate) fn chat_fallback_readiness_policy(
    config: &EndpointConfig,
    model: &str,
    headers: HeaderList,
    endpoint_id: &str,
) -> EndpointResult<ReadinessPolicy> {
    // Model discovery reuses this policy for its `GET /v1/models` half and
    // discards the inference request, so the weaker-signal warning belongs only
    // to modes that actually send the fallback probe.
    if config.wait_for_model_mode != "models" {
        warn_fallback_probe_once(endpoint_id);
    }
    openai_readiness_policy(
        config,
        model,
        PreparedReadinessRequest {
            method: ReadinessMethod::Post,
            path: config
                .path
                .as_deref()
                .unwrap_or("/v1/chat/completions")
                .into(),
            headers,
            body: Some(json!({
                "messages": [{"role": "user", "content": "Lo"}],
                "max_tokens": 1,
                "model": model,
            })),
            success: ReadinessSuccess::NonServerError,
        },
    )
}

/// Parse an image generation or edit response. `is_image_generation`
/// selects the generation contract: strict `data`/error-envelope validation
/// and acceptance of a top-level streamed `b64_json` item.
fn parse_image_response(
    response: &ServerResponse,
    is_image_generation: bool,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(object) = response.json.as_ref().and_then(Value::as_object) else {
        if is_image_generation && response.json.is_some() {
            return Err(EndpointError::InvalidResponse(
                "image generation response must be a JSON object".into(),
            ));
        }
        return Ok(None);
    };
    if object.is_empty() {
        return Ok(None);
    }
    if is_image_generation {
        if object.contains_key("error") {
            return Err(EndpointError::InvalidResponse(
                "image generation response contains an error envelope".into(),
            ));
        }
        if let Some(data) = object.get("data") {
            let items = data.as_array().ok_or_else(|| {
                EndpointError::InvalidResponse(
                    "image generation response data must be an array".into(),
                )
            })?;
            for (index, item) in items.iter().enumerate() {
                let item = item.as_object().ok_or_else(|| {
                    EndpointError::InvalidResponse(format!(
                        "image generation data item {index} must be an object"
                    ))
                })?;
                let has_image = ["url", "b64_json"].into_iter().any(|key| {
                    item.get(key)
                        .and_then(Value::as_str)
                        .is_some_and(|value| !value.is_empty())
                });
                if !has_image {
                    return Err(EndpointError::InvalidResponse(format!(
                        "image generation data item {index} has no nonempty url or b64_json"
                    )));
                }
            }
        }
        if object.contains_key("b64_json")
            && object
                .get("b64_json")
                .and_then(Value::as_str)
                .is_none_or(|value| value.is_empty())
        {
            return Err(EndpointError::InvalidResponse(
                "image generation b64_json must be a nonempty string".into(),
            ));
        }
    }
    let mut images = Vec::new();
    if is_image_generation && object.contains_key("b64_json") {
        images.push(ImageDataItem {
            b64_json: optional_string(object, "b64_json"),
            partial_image_index: object.get("partial_image_index").and_then(Value::as_u64),
            ..ImageDataItem::default()
        });
    } else if let Some(data) = object.get("data").and_then(Value::as_array) {
        images.extend(
            data.iter()
                .filter_map(Value::as_object)
                .map(|item| ImageDataItem {
                    url: optional_string(item, "url"),
                    b64_json: optional_string(item, "b64_json"),
                    revised_prompt: optional_string(item, "revised_prompt"),
                    partial_image_index: None,
                }),
        );
    }
    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::Images(ImageResponseData {
            images,
            size: optional_string(object, "size"),
            quality: optional_string(object, "quality"),
            output_format: optional_string(object, "output_format"),
            background: optional_string(object, "background"),
        })),
        usage: non_empty(object.get("usage")),
        sources: None,
        ..Default::default()
    }))
}

const RESERVED_IMAGE_EDIT_KEYS: [&str; 4] = ["prompt", "image", "url", "mask"];

const RESERVED_AUDIO_TRANSCRIPTION_KEYS: [&str; 1] = ["file"];

/// Which authored extra map an image-edit reserved-key diagnostic came from.
///
/// The labels are the oracle's own (`openai_image_edit.py::format_payload`
/// passes `"--extra-inputs"` for endpoint `extra` and `"extra_body"` for the
/// turn's map), and the merge order is the oracle's: endpoint extras first,
/// then the turn body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ImageEditExtraSource {
    ConfigExtraInputs,
    TurnExtraBody,
}

impl ImageEditExtraSource {
    fn label(self) -> &'static str {
        match self {
            Self::ConfigExtraInputs => "--extra-inputs",
            Self::TurnExtraBody => "extra_body",
        }
    }
}

/// Merge authored extras into an image-edit payload, disclosing every reserved
/// key that cannot be honored.
///
/// Reserved keys are endpoint-managed, so a colliding authored value is
/// dropped; the oracle logs one warning per dropped key and the native
/// formatter must not do it silently. `mask` is the exception: it is a native
/// enhancement consumed as a multipart file part, so only a value overridden
/// by the other source is actually ignored.
fn merge_image_edit_extra(
    payload: &mut Map<String, Value>,
    extra: Option<&Map<String, Value>>,
    source: ImageEditExtraSource,
    mask_source: Option<ImageEditExtraSource>,
) {
    let Some(extra) = extra else {
        return;
    };
    for (key, value) in extra {
        if !RESERVED_IMAGE_EDIT_KEYS.contains(&key.as_str()) {
            payload.insert(key.clone(), value.clone());
            continue;
        }
        if key.as_str() == "mask" && mask_source == Some(source) {
            continue;
        }
        let label = source.label();
        // The oracle formats the key with Python's `repr()`, which switches to
        // double quotes (and escapes) for a key containing a single quote.
        let key_repr = crate::cpython_compat::repr::python_repr_str(key);
        tracing::warn!(
            key = %key,
            source = label,
            "{label} {key_repr} is managed by the endpoint and was ignored."
        );
    }
}

/// Merge one authored extra map into an audio-transcription payload, disclosing
/// every reserved key that cannot be honored.
///
/// `file` is endpoint-managed, so a colliding authored value is dropped. The
/// oracle (`openai_audio_transcription.py::format_payload`) logs one warning
/// per dropped key, labeled by its source — `--extra-inputs` for the endpoint's
/// `extra`, `extra_body` for the last turn's map. This function handles a
/// single map; `AudioTranscriptionEndpoint::current_audio_payload` calls it
/// for the endpoint extras first and the turn body second, which is the
/// oracle's order. The native formatter must not drop the key silently, so
/// `source` carries that label into the same `tracing::warn!` event.
///
/// The count is per key per source. The oracle iterates a `(key, value)` list
/// and the native CLI an ordered map, but both are built from a single-valued
/// config map, so a duplicate `file` cannot reach either formatter; the shapes
/// differ without an observable difference.
fn merge_audio_transcription_extra(
    payload: &mut Map<String, Value>,
    extra: Option<&Map<String, Value>>,
    source: &'static str,
) {
    let Some(extra) = extra else {
        return;
    };
    for (key, value) in extra {
        if RESERVED_AUDIO_TRANSCRIPTION_KEYS.contains(&key.as_str()) {
            // CPython `repr()`, matching the oracle's `{key!r}` as in the
            // image-edit warning above.
            let key_repr = crate::cpython_compat::repr::python_repr_str(key);
            tracing::warn!(
                key = %key,
                source,
                "{source} {key_repr} is managed by the endpoint and was ignored."
            );
            continue;
        }
        payload.insert(key.clone(), value.clone());
    }
}

fn build_image_file_field(content: &str) -> EndpointResult<Value> {
    let (explicit_mime, b64) = if let Some(rest) = content.strip_prefix("data:") {
        let (header, b64) = rest.split_once(',').ok_or_else(|| {
            EndpointError::InvalidRequest(
                "malformed data URL for image content (missing comma)".into(),
            )
        })?;
        let mime = header
            .split_once(';')
            .map(|(mime, _)| mime)
            .filter(|mime| mime.starts_with("image/") && !mime.is_empty());
        (mime, b64)
    } else {
        (None, content)
    };
    let mime = explicit_mime.or_else(|| sniff_image_mime(b64)).ok_or_else(|| {
        EndpointError::InvalidRequest(
            "image content is not a recognized image format; expected a data URL or raw base64 image (PNG/JPEG/WebP/GIF/BMP)".into(),
        )
    })?;
    let subtype = mime
        .split_once('/')
        .map_or("png", |(_, subtype)| subtype)
        .split_once('+')
        .map_or_else(
            || mime.split_once('/').map_or("png", |(_, value)| value),
            |(base, _)| base,
        );
    let filename_subtype = if subtype == "jpeg" { "jpg" } else { subtype };
    let content_type = match subtype {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => mime,
    };
    Ok(json!({
        "b64_data": b64,
        "filename": format!("image.{filename_subtype}"),
        "content_type": content_type
    }))
}

/// Build the multipart file descriptor from a `"<fmt>,<b64>"` audio string.
///
/// An entirely empty content and a missing comma are the refused shapes. The
/// oracle's `_build_audio_field` splits on the first comma and tolerates an
/// empty format or payload, so `"wav,"` yields an empty `b64_data` under
/// `audio.wav` and `",<b64>"` yields `filename: "audio."` with
/// `content_type: "audio/"`. Those are the exact field values the oracle puts
/// on the wire, and the shared multipart encoder renders them unchanged (an
/// empty `b64_data` decodes to a zero-length part).
fn build_audio_file_field(content: &str) -> EndpointResult<Value> {
    if content.is_empty() {
        // The oracle's `format_payload` refuses an empty content before the
        // field builder ever runs.
        return Err(EndpointError::InvalidRequest(
            "audio content is empty".into(),
        ));
    }
    let (format, b64) = content.split_once(',').ok_or_else(|| {
        EndpointError::InvalidRequest(
            "audio content must use <fmt>,<b64> encoding (missing comma)".into(),
        )
    })?;

    let format = format.to_ascii_lowercase();
    let content_type = match format.as_str() {
        "mp3" | "mpga" | "mpeg" => "audio/mpeg".to_string(),
        "m4a" | "mp4" => "audio/mp4".to_string(),
        _ => format!("audio/{format}"),
    };
    Ok(json!({
        "b64_data": b64,
        "filename": format!("audio.{format}"),
        "content_type": content_type
    }))
}

fn sniff_image_mime(b64: &str) -> Option<&'static str> {
    [
        ("iVBORw0KGgo", "image/png"),
        ("/9j/", "image/jpeg"),
        ("R0lGODlh", "image/gif"),
        ("R0lGODdh", "image/gif"),
        ("UklGR", "image/webp"),
        ("Qk", "image/bmp"),
    ]
    .into_iter()
    .find_map(|(prefix, mime)| b64.starts_with(prefix).then_some(mime))
}

#[cfg(test)]
mod audio_transcription_tests {
    use super::*;
    use crate::endpoints::registry::PreparedEndpointBehavior;

    fn payload_with_extras(
        config_extra: Option<Map<String, Value>>,
        turn_extra_body: Option<Map<String, Value>>,
    ) -> EndpointResult<Vec<u8>> {
        let turns = [Turn {
            audios: vec![Media::new(vec!["wav,UklGRi4uLg".into()])],
            extra_body: turn_extra_body,
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        Ok(AudioTranscriptionEndpoint
            .format_prepared_payload(
                &request,
                &RawEndpointConfig {
                    extra: config_extra,
                    ..RawEndpointConfig::default()
                },
            )?
            .materialize_standalone()
            .unwrap()
            .to_vec())
    }

    /// `file` is endpoint-managed, so an authored value in either extra source
    /// is dropped. The oracle (`openai_audio_transcription.py::format_payload`)
    /// logs one warning per dropped key, labeled by its source and ordered
    /// endpoint extras first; the native formatter must disclose the same
    /// drops. The wire is unchanged — this is a diagnostic-only contract.
    ///
    /// Runs in a fresh process: `tracing` caches a callsite's interest the
    /// first time it is hit, and
    /// `openai::audio_transcription::tests::current_input_body_returns_final_body_with_first_clip_evidence`
    /// authors the reserved `file` key with no subscriber installed. Whichever
    /// test reaches the callsite first decides the process-wide interest, so
    /// an in-process assertion here would be order-dependent. A child also
    /// covers the quiet case, which is only meaningful once the callsite is
    /// demonstrably live.
    #[test]
    fn audio_transcription_discloses_every_reserved_file_extra_it_ignores() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::audio_transcription_discloses_every_reserved_file_extra_it_ignores"
            ),
            &[],
        ) {
            return;
        }
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            payload_with_extras(
                Some(Map::from_iter([
                    ("language".into(), json!("en")),
                    ("file".into(), json!("reserved-endpoint")),
                ])),
                Some(Map::from_iter([
                    ("temperature".into(), json!(0.5)),
                    ("file".into(), json!("reserved-turn")),
                ])),
            )
        });
        let body: Value = serde_json::from_slice(&result.unwrap()).unwrap();
        assert_eq!(body["file"]["b64_data"], "UklGRi4uLg");
        assert_eq!(body["file"]["filename"], "audio.wav");
        assert_eq!(body["language"], "en");
        assert_eq!(body["temperature"], 0.5);
        for expected in [
            "--extra-inputs 'file' is managed by the endpoint and was ignored.",
            "extra_body 'file' is managed by the endpoint and was ignored.",
        ] {
            assert_eq!(
                logs.matches(expected).count(),
                1,
                "{expected:?} must be disclosed exactly once: {logs}"
            );
        }
        // The oracle merges endpoint extras before the turn body, so its
        // diagnostics keep that order.
        let config_warning = logs.find("--extra-inputs 'file'").expect("config warning");
        let turn_warning = logs.find("extra_body 'file'").expect("turn warning");
        assert!(config_warning < turn_warning, "{logs}");
        // Both lines are WARN, not merely present: the oracle uses
        // `self.warning`, so demoting the event must fail this test.
        assert_eq!(
            logs.matches("WARN").count(),
            2,
            "each dropped key must be disclosed at WARN level: {logs}"
        );

        // A request that never authors the reserved key stays silent:
        // unreserved extras are honored and produce no diagnostic. Asserted
        // here so it runs with the callsite provably live.
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            payload_with_extras(
                Some(Map::from_iter([("language".into(), json!("en"))])),
                Some(Map::from_iter([("temperature".into(), json!(0.5))])),
            )
        });
        let body: Value = serde_json::from_slice(&result.unwrap()).unwrap();
        assert_eq!(body["language"], "en");
        assert_eq!(body["temperature"], 0.5);
        assert!(
            !logs.contains("is managed by the endpoint"),
            "no reserved key was authored, so nothing may be disclosed: {logs}"
        );
    }

    /// A body with no transcript yields no parsed response, exactly as the
    /// pinned oracle does (`if not text: return None`); the record layer then
    /// fails the contentless 2xx. Refusing at the parse stage instead only
    /// moved that same failure earlier.
    #[test]
    fn empty_transcription_responses_produce_no_parse() {
        let endpoint = AudioTranscriptionEndpoint;
        for response in [
            ServerResponse::from_json(1, serde_json::json!({})),
            ServerResponse::from_json(1, serde_json::json!({"other": 1})),
            ServerResponse {
                perf_ns: 1,
                json: None,
                raw: Some(String::new()),
            },
        ] {
            assert!(
                endpoint.parse_response(&response).unwrap().is_none(),
                "{response:?}"
            );
        }
    }

    /// Pinned-oracle parity: an empty format or payload half is accepted and
    /// still produces the oracle's exact field values (`audio.` / `audio/`, or
    /// an empty `b64_data`).
    #[test]
    fn audio_file_field_tolerates_empty_parts_like_the_oracle() {
        assert_eq!(
            build_audio_file_field("wav,").unwrap(),
            serde_json::json!({
                "b64_data": "",
                "filename": "audio.wav",
                "content_type": "audio/wav"
            })
        );
        assert_eq!(
            build_audio_file_field(",UklGRi4uLg").unwrap(),
            serde_json::json!({
                "b64_data": "UklGRi4uLg",
                "filename": "audio.",
                "content_type": "audio/"
            })
        );
        // Both parts empty is still a comma-separated pair.
        assert_eq!(
            build_audio_file_field(",").unwrap(),
            serde_json::json!({
                "b64_data": "",
                "filename": "audio.",
                "content_type": "audio/"
            })
        );
        // A missing comma and an entirely empty content remain the refused
        // shapes (the oracle refuses the latter in `format_payload`).
        assert!(build_audio_file_field("wav-no-comma").is_err());
        assert_eq!(
            build_audio_file_field("").unwrap_err().to_string(),
            "invalid endpoint request: audio content is empty"
        );
    }

    /// The missing-audio errors carry the verbatim fix hint — the
    /// flags that actually generate audio inputs (oracle parity base: pinned
    /// the pinned oracle @ 62510dc2b, which raises a bare `ValueError` with no
    /// hint).
    #[test]
    fn missing_audio_errors_name_the_generating_flags() {
        let no_turns: [Turn; 0] = [];
        let request = PreparedRequest::new(
            "gpt-test",
            &no_turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let error = AudioTranscriptionEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .expect_err("a turn-less request must fail");
        assert_eq!(
            error.to_string(),
            "invalid endpoint request: audio transcription requires an audio turn; scheduled \
             synthetic runs can generate audio inputs with --audio-length-mean and \
             --audio-batch-size; dag_jsonl graph runs require current-authored held WAV \
             input_audio"
        );

        let turns = [Turn::default()];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let error = AudioTranscriptionEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .expect_err("a turn without audio must fail");
        assert_eq!(
            error.to_string(),
            "invalid endpoint request: audio transcription requires audio content; scheduled \
             synthetic runs can generate audio inputs with --audio-length-mean and \
             --audio-batch-size; dag_jsonl graph runs require current-authored held WAV \
             input_audio"
        );
    }
}

pub(crate) fn optional_string(object: &Map<String, Value>, field: &str) -> Option<String> {
    object
        .get(field)
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

pub(crate) fn non_empty(value: Option<&Value>) -> Option<Value> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::Object(object)) if object.is_empty() => None,
        Some(value) => Some(value.clone()),
    }
}

/// Name of the environment variable backing [`capture_endpoint_policy`].
///
/// @env type: bool
/// @env default: const
/// @env description: Forces OpenAI-compatible request bodies to always encode message content as a content-parts array, even for plain-text turns. Applies to every turn the renderer composes, including evaluator-authored default accuracy turns that carry no authored `raw_messages` wire (a single plain-text user turn is otherwise emitted as a bare string). True spellings are `1`, `true`, `t`, `yes`, `y`, or `on`; false spellings are `0`, `false`, `f`, `no`, `n`, or `off`, case-insensitive without whitespace trimming. Unset defaults to false; unknown, empty, whitespace-padded, or non-Unicode values are rejected at runner bootstrap. Captured once by `capture_endpoint_policy`; a second successful call is a silent no-op and the first captured value is retained for the process lifetime.
const FORCE_CONTENT_PARTS_ENV: &str = "AIPERF_ENDPOINT_FORCE_CONTENT_PARTS";
const DEFAULT_FORCE_CONTENT_PARTS: bool = false;
/// @env type: string
/// @env default: null
/// @env description: Native HTTP-only top-level JSON request-body field that also carries the per-request X-Request-ID value, for servers that accept a client request ID only from the body (for example `rid` for SGLang). Server-side request logs can then be joined to the profile export on `x_request_id`. An existing field is overwritten. JSON object bodies are compactly re-serialized with Python AIPerf-compatible numeric and key-order semantics; non-object or invalid JSON bytes pass through unchanged. Multipart bodies are unchanged and each affected worker warns once at construction. Unset or empty disables injection.
const REQUEST_ID_FIELD_ENV: &str = "AIPERF_ENDPOINT_REQUEST_ID_FIELD";

static FORCE_CONTENT_PARTS: OnceLock<bool> = OnceLock::new();
static REQUEST_ID_FIELD: OnceLock<Option<String>> = OnceLock::new();

/// Return the captured request-body field, if request-ID injection is enabled.
pub fn request_id_field() -> Option<&'static str> {
    REQUEST_ID_FIELD.get().and_then(Option::as_deref)
}

/// Capture endpoint wire-format policy once at runner bootstrap.
///
/// Reads `AIPERF_ENDPOINT_FORCE_CONTENT_PARTS` with the oracle's Pydantic boolean
/// spellings, rejecting invalid values without recording their contents. After a
/// successful capture, subsequent calls are no-ops for the process lifetime.
pub fn capture_endpoint_policy() -> Result<(), crate::env::EnvError> {
    if FORCE_CONTENT_PARTS.get().is_none() {
        let value = force_content_parts_from_environment()?;
        let _ = FORCE_CONTENT_PARTS.set(value);
    }
    if REQUEST_ID_FIELD.get().is_none() {
        let value = request_id_field_from_environment()?;
        let _ = REQUEST_ID_FIELD.set(value);
    }
    Ok(())
}

/// Read the optional body field without trimming: Python treats only the empty
/// string as falsy, so a whitespace field name remains an enabled field name.
fn request_id_field_from_environment() -> Result<Option<String>, crate::env::EnvError> {
    let field = crate::env::read_raw(REQUEST_ID_FIELD_ENV).map_err(|_| {
        crate::env::EnvError::new(REQUEST_ID_FIELD_ENV, "expected a Unicode string")
    })?;
    Ok(field.filter(|field| !field.is_empty()))
}

/// The uncached read lets tests exercise the complete accepted set without
/// initializing the process-lifetime policy. Pydantic bool parsing is
/// case-insensitive but does not trim whitespace.
fn force_content_parts_from_environment() -> Result<bool, crate::env::EnvError> {
    let value = crate::env::read_raw(FORCE_CONTENT_PARTS_ENV).map_err(|_| {
        crate::env::EnvError::new(FORCE_CONTENT_PARTS_ENV, "expected a Unicode boolean")
    })?;
    let Some(value) = value else {
        return Ok(DEFAULT_FORCE_CONTENT_PARTS);
    };
    crate::env::parse_python_bool(
        FORCE_CONTENT_PARTS_ENV,
        &value,
        crate::env::BoolValueRedaction::Redact,
    )
}

#[cfg(test)]
mod force_content_parts_tests {
    use super::*;

    /// Serializes the `AIPERF_ENDPOINT_FORCE_CONTENT_PARTS`-mutating tests;
    /// the read itself is exercised through the uncached
    /// `force_content_parts_from_environment` so the production `OnceLock`
    /// is never initialized with test state.
    static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clear_force_content_parts() {
        unsafe { std::env::remove_var(FORCE_CONTENT_PARTS_ENV) };
    }

    #[test]
    fn true_spellings_enable_content_parts() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for value in [
            "1", "true", "TRUE", "TrUe", "yes", "YES", "on", "ON", "y", "Y", "t", "T",
        ] {
            clear_force_content_parts();
            unsafe { std::env::set_var(FORCE_CONTENT_PARTS_ENV, value) };
            assert!(
                force_content_parts_from_environment().unwrap(),
                "{value:?} must enable content-parts encoding"
            );
        }
        clear_force_content_parts();
    }

    #[test]
    fn false_spellings_disable_content_parts() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for value in [
            "0", "false", "FALSE", "off", "OFF", "no", "NO", "n", "N", "f", "F",
        ] {
            clear_force_content_parts();
            unsafe { std::env::set_var(FORCE_CONTENT_PARTS_ENV, value) };
            assert!(
                !force_content_parts_from_environment().unwrap(),
                "{value:?} must not enable content-parts encoding"
            );
        }
        clear_force_content_parts();
    }

    #[test]
    fn invalid_values_are_rejected_without_echoing_them() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for value in [
            "",
            "invalid-secret",
            "2",
            " true ",
            " 1 ",
            " on ",
            " y ",
            "\ttrue\n",
        ] {
            unsafe { std::env::set_var(FORCE_CONTENT_PARTS_ENV, value) };
            let error = force_content_parts_from_environment().unwrap_err();
            assert_eq!(error.var(), FORCE_CONTENT_PARTS_ENV);
            assert_eq!(
                error.message(),
                "expected 1/true/t/yes/y/on or 0/false/f/no/n/off (case-insensitive, no whitespace)"
            );
            assert!(!format!("{error:?}").contains("invalid-secret"));
        }
        clear_force_content_parts();
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_value_is_rejected_without_echoing_it() {
        use std::os::unix::ffi::OsStrExt;
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            std::env::set_var(
                FORCE_CONTENT_PARTS_ENV,
                std::ffi::OsStr::from_bytes(b"secret\xff"),
            );
        }
        let error = force_content_parts_from_environment().unwrap_err();
        assert_eq!(error.var(), FORCE_CONTENT_PARTS_ENV);
        assert!(error.to_string().contains("Unicode boolean"));
        assert!(!error.to_string().contains("secret"));
        clear_force_content_parts();
    }

    #[test]
    fn missing_env_var_leaves_content_parts_disabled() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear_force_content_parts();
        assert!(!force_content_parts_from_environment().unwrap());
    }

    #[test]
    fn request_id_field_env_honors_python_string_truthiness() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::request_id_field_env_honors_python_string_truthiness"
            ),
            &[],
        ) {
            return;
        }
        clear_force_content_parts();
        unsafe { std::env::remove_var(REQUEST_ID_FIELD_ENV) };
        assert_eq!(request_id_field_from_environment().unwrap(), None);
        unsafe { std::env::set_var(REQUEST_ID_FIELD_ENV, "") };
        assert_eq!(request_id_field_from_environment().unwrap(), None);
        for field in ["rid", " request-id "] {
            unsafe { std::env::set_var(REQUEST_ID_FIELD_ENV, field) };
            assert_eq!(
                request_id_field_from_environment().unwrap().as_deref(),
                Some(field)
            );
        }
        unsafe { std::env::remove_var(REQUEST_ID_FIELD_ENV) };
    }

    #[cfg(unix)]
    #[test]
    fn request_id_field_env_rejects_non_unicode_without_leaking_value() {
        use std::os::unix::ffi::OsStringExt;

        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::request_id_field_env_rejects_non_unicode_without_leaking_value"
            ),
            &[],
        ) {
            return;
        }
        unsafe {
            std::env::set_var(
                REQUEST_ID_FIELD_ENV,
                std::ffi::OsString::from_vec(vec![0xff, b'x']),
            )
        };
        let error = request_id_field_from_environment().expect_err("non-Unicode must fail");
        assert_eq!(error.var(), REQUEST_ID_FIELD_ENV);
        assert!(!error.to_string().contains("ff"));
        unsafe { std::env::remove_var(REQUEST_ID_FIELD_ENV) };
    }
}

/// Fill a dialect's reserved envelope with its assembled message wires.
/// Program dispatch keeps the same envelope unfilled and evaluates in place.
/// Filling an absent or unreserved field fails rather than sending no messages.
pub(crate) fn build_reserved_plan(
    mut plan: BodyPlan,
    field: &str,
    wires: SmallVec<[Bytes; 1]>,
    output_token_limit: Option<u32>,
) -> EndpointResult<BodyPlan> {
    let build = || -> crate::segment_store::error::SegmentResult<BodyPlan> {
        // An authored `extra`/`extra_body` override of the message field is a
        // literal (Python's `payload.update(extra)` replaces the synthesized
        // array), so there is no reservation left to fill.
        if !plan.has_field(field) || plan.has_reserved_field(field) {
            plan.fill_reserved(field, wires)?;
        }
        plan.bind_request(&crate::segment_store::body_plan::RequestBindings {
            output_token_limit,
        })?;
        Ok(plan)
    };
    build().map_err(|error| EndpointError::InvalidRequest(error.to_string()))
}

/// Compile message and generation slots while preserving authored extra-field precedence.
///
/// An authored `extra`/`extra_body` entry for `message_field` replaces the
/// synthesized array in place (Python `payload.update(extra)` order: endpoint
/// extra, then turn extra_body), so that field is not reserved.
///
/// Takes the payload by value: the caller builds it for this call only, so its
/// keys and literal values move into the plan instead of being cloned.
pub(crate) fn build_program_envelope(
    payload: Map<String, Value>,
    message_field: &str,
    generation_field: &str,
    turn: &Turn,
    endpoint: &RawEndpointConfig,
) -> EndpointResult<Option<BodyPlan>> {
    let build = || -> crate::segment_store::error::SegmentResult<BodyPlan> {
        let authored_messages = endpoint
            .extra
            .as_ref()
            .is_some_and(|extra| extra.contains_key(message_field))
            || turn
                .extra_body
                .as_ref()
                .is_some_and(|extra| extra.contains_key(message_field));
        let reserved: &[&str] = if authored_messages {
            &[]
        } else {
            &[message_field]
        };
        let mut plan = BodyPlan::from_object_reserving_owned(payload, reserved)?;
        if turn.max_tokens.is_some()
            && !endpoint
                .extra
                .as_ref()
                .is_some_and(|extra| extra.contains_key(generation_field))
            && !turn
                .extra_body
                .as_ref()
                .is_some_and(|extra| extra.contains_key(generation_field))
        {
            plan.reserve_output_token_limit(generation_field)?;
        }
        Ok(plan)
    };
    build()
        .map(Some)
        .map_err(|error| EndpointError::InvalidRequest(error.to_string()))
}

pub(crate) fn require_prepared_turns<'a>(
    request: &'a PreparedRequest<'_>,
    message: &str,
) -> EndpointResult<&'a [Turn]> {
    if request.turns().is_empty() {
        Err(EndpointError::InvalidRequest(message.into()))
    } else {
        Ok(request.turns())
    }
}

/// The request's turns and its last (active) turn, or `message` as an
/// invalid-request error when there are none.
pub(crate) fn require_prepared_last_turn<'a>(
    request: &'a PreparedRequest<'_>,
    message: &str,
) -> EndpointResult<(&'a [Turn], &'a Turn)> {
    let turns = request.turns();
    let last = turns
        .last()
        .ok_or_else(|| EndpointError::InvalidRequest(message.into()))?;
    Ok((turns, last))
}

/// Remove and validate the `sampling_params` field from a dialect's `extra` map.
pub(crate) fn take_sampling_params(
    extra: &mut Map<String, Value>,
    owner: &str,
) -> EndpointResult<Map<String, Value>> {
    match extra.remove("sampling_params") {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(value)) => Ok(value),
        Some(value) => Err(EndpointError::InvalidRequest(format!(
            "{owner}.sampling_params must be an object, got {value}"
        ))),
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PartShape {
    Chat,
    Responses,
    Messages,
}

/// Message-array wire representation a prepared endpoint formats.
///
/// Capture records this for a lowered or otherwise dialect-shaped reply so a
/// dispatch under a different representation can refuse rather than splice
/// incompatible items. Dialect-neutral typed turns carry no representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRepresentation {
    /// OpenAI Chat Completions `messages` items.
    Chat,
    /// OpenAI Responses `input` items.
    Responses,
    /// Anthropic Messages content blocks.
    Messages,
}

impl MessageRepresentation {
    /// Representation for a prepared descriptor id, if it formats message arrays.
    pub fn for_descriptor_id(id: &str) -> Option<Self> {
        match id {
            "chat" | "chat_embeddings" | "nvext_token_data" | "kserve_chat" => Some(Self::Chat),
            "realtime" | "responses" => Some(Self::Responses),
            "messages" => Some(Self::Messages),
            _ => None,
        }
    }

    pub(crate) const fn part_shape(self) -> PartShape {
        match self {
            Self::Chat => PartShape::Chat,
            Self::Responses => PartShape::Responses,
            Self::Messages => PartShape::Messages,
        }
    }
}

/// One assembled message in serialized or value form.
enum RenderedMessage {
    Wire(Bytes),
    Value(Value),
}

/// Assemble message-array wires while preserving load-time bytes.
fn rendered_turn_messages(
    turns: &[Turn],
    shape: PartShape,
) -> EndpointResult<Vec<RenderedMessage>> {
    let mut out = Vec::new();
    for turn in turns {
        if let Some(lowered) = &turn.lowered {
            out.extend(lowered.iter().cloned().map(RenderedMessage::Wire));
            continue;
        }
        match shape {
            PartShape::Responses => {
                if let Some(raw_messages) = &turn.raw_messages {
                    for item in raw_messages {
                        if !item
                            .as_object()
                            .and_then(|obj| obj.get("type"))
                            .and_then(Value::as_str)
                            .is_some_and(is_replay_unsafe_output_item)
                        {
                            out.push(RenderedMessage::Value(item.clone()));
                        }
                    }
                } else {
                    let mut message = render_turn_message(turn, PartShape::Responses)?;
                    if let Value::Object(obj) = &mut message {
                        obj.insert("type".into(), Value::String("message".into()));
                    }
                    out.push(RenderedMessage::Value(message));
                }
            }
            PartShape::Chat | PartShape::Messages => {
                if let Some(raw_messages) = &turn.raw_messages {
                    out.extend(raw_messages.iter().cloned().map(RenderedMessage::Value));
                } else {
                    out.push(RenderedMessage::Value(render_turn_message(turn, shape)?));
                }
            }
        }
    }
    Ok(out)
}

/// Serialize an assembled message list to spliceable wires, cloning lowered wires
/// and serializing rendered values exactly once.
fn serialize_rendered_messages(
    messages: Vec<RenderedMessage>,
) -> EndpointResult<SmallVec<[Bytes; 1]>> {
    messages
        .into_iter()
        .map(|message| serialize_rendered_message(&message))
        .collect()
}

/// Serialize an assembled message list and keep the item each wire encodes.
///
/// The media walk needs the exact items the compiled array carries. A rendered
/// message already holds its `Value`, so it is moved here instead of decoded
/// back out of the bytes; a lowered wire has no value in hand and stays bytes
/// until the media answer actually needs it.
fn serialize_rendered_messages_with_items(
    messages: Vec<RenderedMessage>,
) -> EndpointResult<(SmallVec<[Bytes; 1]>, Vec<ProgramItem>)> {
    let mut wires = SmallVec::with_capacity(messages.len());
    let mut items = Vec::with_capacity(messages.len());
    for message in messages {
        match message {
            RenderedMessage::Wire(wire) => {
                wires.push(wire.clone());
                items.push(ProgramItem::Wire(wire));
            }
            RenderedMessage::Value(value) => {
                wires.push(
                    serde_json::to_vec(&value)
                        .map(Bytes::from)
                        .map_err(EndpointError::from)?,
                );
                items.push(ProgramItem::Value(value));
            }
        }
    }
    Ok((wires, items))
}

/// Serialize one assembled message, cloning a lowered wire and serializing a
/// rendered value exactly once.
fn serialize_rendered_message(message: &RenderedMessage) -> EndpointResult<Bytes> {
    match message {
        RenderedMessage::Wire(wire) => Ok(wire.clone()),
        RenderedMessage::Value(value) => serde_json::to_vec(value)
            .map(Bytes::from)
            .map_err(EndpointError::from),
    }
}

/// Whether Chat assembly's first non-empty message carries a `system` role.
/// Inspect lowered wires without parsing so a conversation prompt pays the
/// mutable-render cost only when it actually has to merge an authored system.
fn turns_first_is_system(turns: &[Turn]) -> bool {
    for turn in turns {
        if turn.raw_messages.is_none()
            && turn.role.as_deref() == Some("system")
            && turn.lowered.as_ref().is_some_and(|wires| !wires.is_empty())
        {
            return true;
        }
        if let Some(lowered) = turn.lowered.as_ref() {
            if let Some(wire) = lowered.first() {
                return wire.starts_with(br#"{"role":"system""#);
            }
            continue;
        }
        if let Some(raw_messages) = turn.raw_messages.as_ref() {
            if let Some(message) = raw_messages.first() {
                return message
                    .as_object()
                    .and_then(|object| object.get("role"))
                    .and_then(Value::as_str)
                    == Some("system");
            }
            continue;
        }
        return turn.role.as_deref() == Some("system");
    }
    false
}

/// Assemble Chat Completions `messages` wires with system and user-context prefixes.
fn format_chat_message_wires(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
    list_separator: SystemPromptListSeparator,
) -> EndpointResult<SmallVec<[Bytes; 1]>> {
    serialize_rendered_messages(assemble_chat_messages(request, turns, list_separator)?)
}

/// [`format_chat_message_wires`] without discarding the item each wire encodes.
///
/// Preparation-time compilation needs the items for the media answer; the
/// dispatch path does not, so the two share one assembly and differ only in
/// what the serializer keeps.
fn format_chat_message_wires_with_items(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
    list_separator: SystemPromptListSeparator,
) -> EndpointResult<(SmallVec<[Bytes; 1]>, Vec<ProgramItem>)> {
    serialize_rendered_messages_with_items(assemble_chat_messages(request, turns, list_separator)?)
}

/// Assemble Chat Completions `messages` with system and user-context prefixes.
fn assemble_chat_messages(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
    list_separator: SystemPromptListSeparator,
) -> EndpointResult<Vec<RenderedMessage>> {
    let system = request.system_message().filter(|value| !value.is_empty());
    let first_is_system = system.is_some() && turns_first_is_system(turns);
    // Lowered wires stay splice-only until an actual merge requires parsing
    // the one leading system wire below.
    let mut rendered = rendered_turn_messages(turns, PartShape::Chat)?;
    let mut out = Vec::new();
    if let Some(system) = system {
        if first_is_system {
            if let Some(first) = rendered.first_mut() {
                prepend_system_into_rendered(first, system, list_separator, PartShape::Chat)?;
            }
            // Oracle ordering (`_format_messages`, every phase): the merged
            // leading system message precedes any user-context message.
            if !rendered.is_empty() {
                out.push(rendered.remove(0));
            }
        } else {
            out.push(RenderedMessage::Value(
                json!({"role":"system","content":system}),
            ));
        }
    }
    if let Some(context) = request
        .user_context_message()
        .filter(|value| !value.is_empty())
    {
        out.push(RenderedMessage::Value(
            json!({"role":"user","content":context}),
        ));
    }
    out.extend(rendered);
    Ok(out)
}

fn prepend_system_into_rendered(
    first: &mut RenderedMessage,
    system: &str,
    list_separator: SystemPromptListSeparator,
    shape: PartShape,
) -> EndpointResult<()> {
    if let RenderedMessage::Wire(wire) = first {
        *first = RenderedMessage::Value(serde_json::from_slice(wire)?);
    }
    let RenderedMessage::Value(Value::Object(first)) = first else {
        return Err(EndpointError::InvalidRequest(
            "leading system message must be a JSON object".into(),
        ));
    };
    prepend_system_into_object(first, system, list_separator, shape);
    Ok(())
}

/// Where the verbatim system prompt travels on a Responses request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponsesSystemCarrier {
    /// Top-level `instructions`, the dialect's own system field.
    Instructions,
    /// Prepended to the authored leading `role: system` input item, with
    /// `instructions` omitted.
    MergedIntoLeadingItem,
}

/// Decide how a Responses request carries `system_message`.
///
/// Mirrors the oracle `ResponsesEndpoint._system_prompt_carrier`. A dataset
/// that authored its own leading `role: system` input item collides with
/// `instructions`: both would ship and the server would see two system
/// prompts, which many OpenAI-compatible servers mishandle. The merge keeps
/// the dataset's explicit wire shape (list-part content and extra fields
/// survive) and matches the Chat dialect's endpoint-wide de-dup invariant.
pub(crate) fn responses_system_carrier(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
) -> Option<ResponsesSystemCarrier> {
    request
        .system_message()
        .filter(|value| !value.is_empty())
        .map(|_| {
            if responses_first_message_is_system(turns) {
                ResponsesSystemCarrier::MergedIntoLeadingItem
            } else {
                ResponsesSystemCarrier::Instructions
            }
        })
}

/// Whether the first item Responses assembly emits carries a `system` role.
///
/// Inspects exactly the items `rendered_turn_messages` emits: lowered wires
/// verbatim, raw messages with replay-unsafe output items skipped, and a
/// synthetic message for any other turn. Unlike the Chat helper this parses a
/// lowered wire whose keys do not lead with `role`, because a Responses item
/// may legally serialize `type` first.
pub(crate) fn responses_first_message_is_system(turns: &[Turn]) -> bool {
    for turn in turns {
        if let Some(lowered) = turn.lowered.as_ref() {
            if let Some(wire) = lowered.first() {
                if wire.starts_with(br#"{"role":"system""#) {
                    return true;
                }
                return serde_json::from_slice::<Value>(wire)
                    .ok()
                    .is_some_and(|value| {
                        value.get("role").and_then(Value::as_str) == Some("system")
                    });
            }
            continue;
        }
        if let Some(raw_messages) = turn.raw_messages.as_ref() {
            for item in raw_messages {
                if item
                    .as_object()
                    .and_then(|object| object.get("type"))
                    .and_then(Value::as_str)
                    .is_some_and(is_replay_unsafe_output_item)
                {
                    continue;
                }
                return item.get("role").and_then(Value::as_str) == Some("system");
            }
            continue;
        }
        return turn.role.as_deref() == Some("system");
    }
    false
}

/// Assemble Responses `input` wires with the user-context prefix.
///
/// Returns the wires and the number of trailing items that belong to the
/// current (last authored) turn. A Responses continuation rewrite keeps exactly
/// that tail: the oracle renders `build_messages([turns[-1]])`, so every
/// authored item of the current row survives, including an assistant item the
/// server's previous live response cannot stand in for. The count has to be
/// recorded here because the flattened array cannot distinguish an authored
/// assistant item inside the current row from a generated one in a prior row.
fn format_responses_input_wires(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
) -> EndpointResult<(SmallVec<[Bytes; 1]>, Option<CurrentTurnBoundary>)> {
    let (messages, boundary) = assemble_responses_input_messages(request, turns)?;
    Ok((serialize_rendered_messages(messages)?, boundary))
}

/// The Responses `input` wires, the items each wire encodes, and the
/// current-turn tail boundary.
type ResponsesInputWiresWithItems = (
    SmallVec<[Bytes; 1]>,
    Vec<ProgramItem>,
    Option<CurrentTurnBoundary>,
);

/// [`format_responses_input_wires`] without discarding the item each wire
/// encodes.
///
/// Preparation-time compilation needs the items for the media answer; the
/// dispatch path does not, so the two share one assembly and differ only in
/// what the serializer keeps.
fn format_responses_input_wires_with_items(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
) -> EndpointResult<ResponsesInputWiresWithItems> {
    let (messages, boundary) = assemble_responses_input_messages(request, turns)?;
    let (wires, items) = serialize_rendered_messages_with_items(messages)?;
    Ok((wires, items, boundary))
}

/// Assemble Responses `input` items with the user-context prefix.
fn assemble_responses_input_messages(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
) -> EndpointResult<(Vec<RenderedMessage>, Option<CurrentTurnBoundary>)> {
    // Render one turn at a time so each turn's start is known without a second
    // pass over the same turns. Each per-turn call emits exactly the bytes the
    // whole-slice call would.
    let mut rendered = Vec::new();
    let mut turn_starts = Vec::with_capacity(turns.len());
    for turn in turns.iter() {
        turn_starts.push(rendered.len());
        rendered.extend(rendered_turn_messages(
            std::slice::from_ref(turn),
            PartShape::Responses,
        )?);
    }
    // The current turn is the last turn, extended backward over the contiguous
    // run of split-snapshot pieces that belong to it. Those pieces are the
    // authored extension added after the last spliced reply, so the tail must
    // cover every item of the extension, not only the last piece. A turn that
    // is not a split piece (a captured reply, or a whole authored turn) ends
    // the run.
    let mut first_current = turns.len() - 1;
    while first_current > 0
        && turns[first_current].split_piece
        && turns[first_current - 1].split_piece
    {
        first_current -= 1;
    }
    let rendered_start = turn_starts[first_current];
    let merged = responses_system_carrier(request, turns)
        == Some(ResponsesSystemCarrier::MergedIntoLeadingItem);
    // Capture the authored leading item before the prompt is merged into it.
    // When the current turn is the whole array, that item belongs to the
    // current turn, and a stored continuation ships this unmerged form: the
    // oracle applies no merge prefix when the chained history already holds the
    // prompt, so keeping the merged item would store the prompt twice.
    let unmerged_leading_item = if merged && rendered_start == 0 {
        rendered
            .first()
            .map(serialize_rendered_message)
            .transpose()?
    } else {
        None
    };
    let mut out = Vec::new();
    if merged {
        // The merged item leads the wire, ahead of the user-context item, so
        // the system prompt stays the leading bytes as it does for Chat.
        let system = request
            .system_message()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "Responses system carrier requires a system message".into(),
                )
            })?;
        let first = rendered.first_mut().ok_or_else(|| {
            EndpointError::InvalidRequest(
                "Responses system carrier requires a leading input item".into(),
            )
        })?;
        prepend_system_into_rendered(
            first,
            system,
            SystemPromptListSeparator::JoinSeparator,
            PartShape::Responses,
        )?;
        out.push(rendered.remove(0));
    }
    let context = request
        .user_context_message()
        .filter(|value| !value.is_empty());
    if let Some(context) = context {
        out.push(RenderedMessage::Value(
            json!({"type": "message", "role": "user", "content": context}),
        ));
    }
    out.extend(rendered);
    // The last turn's items are the tail of `out`. The merged leading item and
    // the user-context item both sit ahead of every turn, so they shift the
    // start only when the last turn is not the first one; a merged first turn
    // starts at zero because its item was moved to the front, and its context
    // item then has to be dropped by the continuation itself.
    //
    // Record the count from the end rather than an absolute start: a compiled
    // body splices every captured reply wire, so an absolute index would drift
    // by the extra items of a multi-item reply. The tail is the current turn's
    // own item count, which is invariant under that accumulation.
    // Both boundary shapes keep the configured prompt: the current turn may
    // have no authored system item even though an earlier turn carried the
    // merged prompt, so switching to an authored chain cannot silently drop it.
    let historical_system_prompt = request.retain_system_message();
    let boundary = if merged && rendered_start == 0 {
        CurrentTurnBoundary {
            tail: out.len(),
            unmerged_leading_item,
            user_context_item: context.is_some(),
            historical_system_prompt,
            verbatim_input: false,
        }
    } else {
        let mut boundary =
            CurrentTurnBoundary::new(out.len() - (rendered_start + usize::from(context.is_some())));
        boundary.historical_system_prompt = historical_system_prompt;
        boundary
    };
    Ok((out, Some(boundary)))
}

/// Assemble Anthropic Messages `messages` wires with the user-context prefix.
pub(crate) fn format_messages_array_wires(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
) -> EndpointResult<SmallVec<[Bytes; 1]>> {
    let mut out = Vec::new();
    if let Some(context) = request
        .user_context_message()
        .filter(|value| !value.is_empty())
    {
        out.push(RenderedMessage::Value(
            json!({"role":"user","content":context}),
        ));
    }
    out.extend(rendered_turn_messages(turns, PartShape::Messages)?);
    serialize_rendered_messages(out)
}

/// Load-time content-to-wire lowering seam.
///
/// Each result must equal the dispatch serializer's bytes, including Responses
/// discriminants and replay filters.
pub trait TurnMessageLowerer: Send + Sync {
    /// Render and serialize one turn's message wire(s) exactly as the dispatch
    /// message-array formatter would emit them for this turn in isolation.
    fn lower_turn(&self, turn: &Turn) -> EndpointResult<SmallVec<[Bytes; 1]>>;
}

/// Whether [`TurnMessageLowerer::lower_turn`] would produce no wire, answered
/// from the turn's shape without rendering or serializing.
///
/// Mirrors `lower_turn`'s `values` construction branch for branch, so the two
/// cannot drift: a turn with no authored message array always renders exactly
/// one message, and the Responses shape drops replay-unsafe output items
/// before serializing.
fn lower_turn_is_empty_fast(shape: PartShape, turn: &Turn) -> bool {
    let Some(raw_messages) = turn.raw_messages.as_ref() else {
        // `lower_turn` renders exactly one message for a turn with no authored
        // array, so the result is never empty.
        return false;
    };
    match shape {
        PartShape::Responses => raw_messages.iter().all(|item| {
            item.as_object()
                .and_then(|object| object.get("type"))
                .and_then(Value::as_str)
                .is_some_and(is_replay_unsafe_output_item)
        }),
        PartShape::Chat | PartShape::Messages => raw_messages.is_empty(),
    }
}

/// The built-in [`TurnMessageLowerer`] over the three message-array part shapes.
#[derive(Debug, Clone, Copy)]
pub struct ShapeLowerer {
    shape: PartShape,
}

impl ShapeLowerer {
    /// Whether [`TurnMessageLowerer::lower_turn`] would produce no wire for
    /// this turn.
    ///
    /// The load-time delta pass asks only this question at a lineage root and
    /// then discards the wires, so rendering and encoding them was pure
    /// overhead there. This answers the same question from the turn's shape;
    /// see [`lower_turn_is_empty_fast`].
    pub fn lower_turn_is_empty(&self, turn: &Turn) -> bool {
        lower_turn_is_empty_fast(self.shape, turn)
    }

    /// Construct the serializer selected by an endpoint-owned message policy.
    pub const fn for_program_policy(
        policy: crate::endpoints::registry::MessageProgramPolicy,
    ) -> Self {
        use crate::endpoints::registry::MessageProgramPolicy;
        Self {
            shape: match policy {
                MessageProgramPolicy::Chat => PartShape::Chat,
                MessageProgramPolicy::Responses => PartShape::Responses,
                MessageProgramPolicy::Messages => PartShape::Messages,
            },
        }
    }

    /// Select the lowerer for a registered endpoint's **canonical** descriptor
    /// id, or `None` for dialects whose body is not a per-turn message array
    /// (embeddings, completions, rankings, media, …) and therefore is never
    /// lowered.
    ///
    /// Registry aliases are not matched: every caller passes `descriptor().id`.
    /// KServe Chat has its own canonical descriptor but shares Chat's serializer;
    /// `chat_completions`, a registry alias of `chat`, needs no separate arm.
    /// The dialects answering `Some` here are exactly those whose
    /// [`PreparedEndpoint::splices_lowered_wires`](crate::endpoints::PreparedEndpoint::splices_lowered_wires)
    /// is `true`; `lowerable_dialects_declare_that_they_splice_lowered_wires`
    /// holds the two in agreement.
    pub fn for_descriptor_id(id: &str) -> Option<Self> {
        let shape = MessageRepresentation::for_descriptor_id(id)?.part_shape();
        Some(Self { shape })
    }
}

impl TurnMessageLowerer for ShapeLowerer {
    fn lower_turn(&self, turn: &Turn) -> EndpointResult<SmallVec<[Bytes; 1]>> {
        // Preformatted items are preserved except for replay-unsafe Responses
        // output; rendered Responses messages receive `type:"message"`.
        let values: Vec<Value> = match self.shape {
            PartShape::Responses => {
                if let Some(raw_messages) = &turn.raw_messages {
                    raw_messages
                        .iter()
                        .filter(|item| {
                            !item
                                .as_object()
                                .and_then(|obj| obj.get("type"))
                                .and_then(Value::as_str)
                                .is_some_and(is_replay_unsafe_output_item)
                        })
                        .cloned()
                        .collect()
                } else {
                    let mut message = render_turn_message(turn, PartShape::Responses)?;
                    if let Value::Object(obj) = &mut message {
                        obj.insert("type".into(), Value::String("message".into()));
                    }
                    vec![message]
                }
            }
            PartShape::Chat | PartShape::Messages => {
                if let Some(raw_messages) = &turn.raw_messages {
                    raw_messages.clone()
                } else {
                    vec![render_turn_message(turn, self.shape)?]
                }
            }
        };
        values
            .iter()
            .map(|value| serde_json::to_vec(value).map(Bytes::from))
            .collect::<std::result::Result<SmallVec<[Bytes; 1]>, _>>()
            .map_err(EndpointError::from)
    }
}

fn render_turn_message(turn: &Turn, shape: PartShape) -> EndpointResult<Value> {
    let role = turn
        .role
        .as_deref()
        .filter(|role| !role.is_empty())
        .unwrap_or("user");
    Ok(json!({"role": role, "content": render_turn_content(turn, shape)?}))
}

fn render_turn_content(turn: &Turn, shape: PartShape) -> EndpointResult<Value> {
    // The flag applies to every turn this renderer composes, including the
    // default accuracy turn that carries no authored `raw_messages` wire, so a
    // single plain-text user turn becomes a content-parts array instead of a
    // bare string. These rows carry no authored wire, so the flag applies to
    // them like any other turn.
    if !FORCE_CONTENT_PARTS.get().copied().unwrap_or(false)
        && turn.texts.len() == 1
        && turn.texts[0].contents.len() == 1
        && turn.images.is_empty()
        && turn.audios.is_empty()
        && turn.videos.is_empty()
    {
        return Ok(Value::String(turn.texts[0].contents[0].clone()));
    }
    let mut parts = Vec::new();
    extend_parts(&mut parts, &turn.texts, |content| {
        render_text_part(content, shape)
    });
    if matches!(shape, PartShape::Chat) {
        extend_chat_image_parts(&mut parts, &turn.images);
    } else {
        extend_parts(&mut parts, &turn.images, |content| {
            render_image_part(content, shape)
        });
    }
    for media in &turn.audios {
        for content in &media.contents {
            if !content.is_empty() {
                parts.push(render_audio_part(content, shape)?);
            }
        }
    }
    for media in &turn.videos {
        for content in &media.contents {
            if !content.is_empty() {
                parts.push(render_video_part(content, shape)?);
            }
        }
    }
    if parts.is_empty() {
        Ok(Value::String(String::new()))
    } else {
        Ok(Value::Array(parts))
    }
}

fn extend_parts<F>(parts: &mut Vec<Value>, media_items: &[Media], mut render: F)
where
    F: FnMut(&str) -> Value,
{
    for media in media_items {
        for content in &media.contents {
            if !content.is_empty() {
                parts.push(render(content));
            }
        }
    }
}

/// Append chat image parts, always passing through authored cache UUIDs.
///
/// A `Media` with `uuids` set always contributes one `image_url` part per
/// content/uuid pair, even when content is empty (a cache-only reference
/// the server resolves by UUID). `Media` without `uuids` keeps the generic
/// skip-empty behavior. Chat-endpoint-only: mirrors Python's
/// `ChatEndpoint._extend_image_parts` override.
fn extend_chat_image_parts(parts: &mut Vec<Value>, media_items: &[Media]) {
    for media in media_items {
        if media.uuids.is_empty() {
            for content in &media.contents {
                if !content.is_empty() {
                    parts.push(render_image_part(content, PartShape::Chat));
                }
            }
            continue;
        }
        for (content, uuid) in media.contents.iter().zip(&media.uuids) {
            parts.push(json!({
                "type": "image_url",
                "image_url": {"url": content},
                "uuid": uuid,
            }));
        }
    }
}

fn render_text_part(text: &str, shape: PartShape) -> Value {
    match shape {
        PartShape::Chat | PartShape::Messages => json!({"type":"text","text":text}),
        PartShape::Responses => json!({"type":"input_text","text":text}),
    }
}
fn render_image_part(url: &str, shape: PartShape) -> Value {
    match shape {
        PartShape::Chat => json!({"type":"image_url","image_url":{"url":url}}),
        PartShape::Responses => json!({"type":"input_image","image_url":url}),
        PartShape::Messages if url.starts_with("data:") => {
            let (header, data) = url.split_once(',').unwrap_or((url, ""));
            let media_type = header
                .strip_prefix("data:")
                .and_then(|value| value.split(';').next())
                .filter(|value| !value.is_empty())
                .unwrap_or("image/png");
            json!({"type":"image","source":{"type":"base64","media_type":media_type,"data":data}})
        }
        PartShape::Messages => json!({"type":"image","source":{"type":"url","url":url}}),
    }
}
fn render_audio_part(format_and_b64: &str, shape: PartShape) -> EndpointResult<Value> {
    if matches!(shape, PartShape::Messages) {
        return Err(EndpointError::InvalidRequest(
            "Anthropic Messages API does not support audio input. Use a different endpoint, or remove audio content from the turn."
                .into(),
        ));
    }
    let Some((left, b64)) = format_and_b64.split_once(',') else {
        return Err(EndpointError::InvalidRequest(
            "audio content must be in the format 'format,b64_audio'".into(),
        ));
    };
    let format = match left.strip_prefix("data:audio/") {
        Some(rest) => match rest.split(';').next().unwrap_or_default() {
            "" => "wav",
            format => format,
        },
        None => left,
    };
    Ok(json!({"type":"input_audio","input_audio":{"data":b64,"format":format}}))
}
fn render_video_part(url: &str, shape: PartShape) -> EndpointResult<Value> {
    match shape {
        PartShape::Chat => Ok(json!({"type":"video_url","video_url":{"url":url}})),
        PartShape::Responses => Err(EndpointError::InvalidRequest(
            "Responses API does not support video input".into(),
        )),
        PartShape::Messages => Err(EndpointError::InvalidRequest(
            "Anthropic Messages API does not support video input. Use a different endpoint, or remove video content from the turn."
                .into(),
        )),
    }
}

/// `SYSTEM_PROMPT_JOIN_SEP` (`aiperf/common/constants.py`): separates a merged
/// verbatim system prompt from the authored leading system content.
pub const SYSTEM_PROMPT_JOIN_SEP: &str = "\n\n";

fn prepend_system_into_object(
    first: &mut Map<String, Value>,
    system: &str,
    list_separator: SystemPromptListSeparator,
    shape: PartShape,
) {
    // The oracle's `_prepend_system_text` renders the merged prompt as its own
    // leading text part, in every phase. A single content-part object is
    // treated as a one-part list.
    //
    // List-shaped content differs by scenario: Python AIPerf appends the
    // separator to the inserted part; the other mode inserts it unchanged.
    // String content joins with `SYSTEM_PROMPT_JOIN_SEP` in both.
    let leading_text = match list_separator {
        SystemPromptListSeparator::JoinSeparator => format!("{system}{SYSTEM_PROMPT_JOIN_SEP}"),
        SystemPromptListSeparator::None => system.to_owned(),
    };
    let leading_part = || render_text_part(&leading_text, shape);
    match first.get_mut("content") {
        Some(slot) => {
            *slot = match std::mem::replace(slot, Value::Null) {
                Value::String(content) if content.is_empty() => Value::String(system.to_string()),
                Value::String(content) => {
                    Value::String(format!("{system}{SYSTEM_PROMPT_JOIN_SEP}{content}"))
                }
                Value::Array(mut parts) => {
                    parts.insert(0, leading_part());
                    Value::Array(parts)
                }
                Value::Object(part) => Value::Array(vec![leading_part(), Value::Object(part)]),
                other => {
                    // Any other shape cannot be preserved, so the prompt
                    // replaces it. The oracle warns rather than silently
                    // rewriting a malformed dataset.
                    if !other.is_null() {
                        let authored_shape = match other {
                            Value::Bool(_) => "bool",
                            Value::Number(_) => "number",
                            _ => "unsupported",
                        };
                        tracing::warn!(
                            authored_shape,
                            "dropping authored system content of an unsupported shape while \
                             merging the verbatim system prompt; expected a string, a \
                             content-part object, or a list of content parts"
                        );
                    }
                    Value::String(system.to_string())
                }
            };
        }
        None => {
            first.insert("content".into(), Value::String(system.to_string()));
        }
    }
}

/// Prepend a conversation-level system prompt into an already-rendered leading
/// Chat message object, preserving that message's content shape.
///
/// This is the Chat dialect's merge used by both the ordinary message-array
/// formatter and the graph program splice: a string gains
/// [`SYSTEM_PROMPT_JOIN_SEP`] between the prompt and its text, a content-part
/// list gains a leading text part carrying it, and any other shape is replaced
/// (the oracle warns and drops content it cannot preserve).
pub fn prepend_system_into_message(
    message: &mut Map<String, Value>,
    system: &str,
    list_separator: SystemPromptListSeparator,
) {
    prepend_system_into_object(message, system, list_separator, PartShape::Chat);
}

pub(crate) fn latest_turn_attr<'a, T, F>(turns: &'a [Turn], get: F) -> Option<&'a T>
where
    F: Fn(&'a Turn) -> Option<&'a T>,
{
    turns.iter().rev().find_map(get)
}

fn ensure_include_usage(payload: &mut Map<String, Value>) {
    match payload.get_mut("stream_options") {
        Some(Value::Object(stream_options)) => {
            stream_options
                .entry("include_usage")
                .or_insert(Value::Bool(true));
        }
        Some(_) | None => {
            payload.insert("stream_options".into(), json!({"include_usage": true}));
        }
    }
}

fn ensure_openai_stream_usage(payload: &mut Map<String, Value>, continuous: bool) {
    // The oracle gates usage negotiation with `if payload.get("stream"):`
    // (`openai_chat.py` `format_payload`, `openai_completions.py`
    // `format_payload`), so `--extra-inputs`/`extra_body` can author any JSON
    // type for `stream` and every truthy value negotiates `stream_options`. A
    // literal `true`-only test would silently skip the usage chunk for `1`,
    // `"yes"`, and other truthy scalars that the oracle accepts.
    if !payload.get("stream").is_some_and(value_is_truthy) {
        return;
    }
    match payload.get_mut("stream_options") {
        Some(Value::Object(stream_options)) => {
            stream_options
                .entry("include_usage")
                .or_insert(Value::Bool(true));
            if continuous {
                stream_options
                    .entry("continuous_usage_stats")
                    .or_insert(Value::Bool(true));
            }
        }
        Some(Value::Null) | None => {
            let mut stream_options =
                Map::from_iter([("include_usage".to_owned(), Value::Bool(true))]);
            if continuous {
                stream_options.insert("continuous_usage_stats".to_owned(), Value::Bool(true));
            }
            payload.insert("stream_options".into(), Value::Object(stream_options));
        }
        Some(_) => {}
    }
}

fn first_choice(obj: &Map<String, Value>) -> Option<&Map<String, Value>> {
    obj.get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(Value::as_object)
}
pub(crate) fn non_empty_field(obj: &Map<String, Value>, field: &str) -> Option<Value> {
    match obj.get(field) {
        Some(Value::Null | Value::Bool(false)) | None => None,
        Some(Value::Number(value)) if value.as_f64() == Some(0.0) => None,
        Some(Value::String(value)) if value.is_empty() => None,
        Some(Value::Array(value)) if value.is_empty() => None,
        Some(Value::Object(value)) if value.is_empty() => None,
        Some(value) => Some(value.clone()),
    }
}

/// Convert an endpoint-supplied `token_ids` value into token IDs.
///
/// Token IDs are diagnostic: any shape that is not an array of in-range `u32`
/// values yields `None` for the field alone. It must never fail the surrounding
/// response, whose text and timing are what the run actually measures.
pub(crate) fn token_ids_from_value(value: Option<&Value>) -> Option<Vec<u32>> {
    value?
        .as_array()?
        .iter()
        .map(|entry| u32::try_from(entry.as_u64()?).ok())
        .collect()
}

/// Delta output token IDs echoed under `return_token_ids`, read off the first
/// choice in both the chat and completions dialects.
pub(crate) fn extract_choice_token_ids(obj: &Map<String, Value>) -> Option<Vec<u32>> {
    token_ids_from_value(first_choice(obj)?.get("token_ids"))
}

/// Prompt token IDs echoed under `return_token_ids`. Chat places them at the
/// top level of the body; completions places them on the choice.
pub(crate) fn extract_prompt_token_ids(obj: &Map<String, Value>) -> Option<Vec<u32>> {
    token_ids_from_value(obj.get("prompt_token_ids"))
        .or_else(|| token_ids_from_value(first_choice(obj)?.get("prompt_token_ids")))
}

/// Visible to `chat_chunk`'s differential test, which asserts the typed
/// streaming fast path yields exactly this function's result.
///
/// `allow_empty_content` mirrors the oracle's opt-in: when set, an explicitly
/// empty `content` or `reasoning` string on a typed `chat.completion.chunk` is
/// retained as a zero-token response. The opt-in never applies to the
/// non-streaming `chat.completion` message shape.
pub(crate) fn extract_chat_response_data(
    obj: &Map<String, Value>,
    allow_empty_content: bool,
) -> Option<ResponseData> {
    let object = obj.get("object").and_then(Value::as_str);
    let key = match object {
        Some("chat.completion") => "message",
        Some("chat.completion.chunk") => "delta",
        _ => return None,
    };
    let opted_in = allow_empty_content && object == Some("chat.completion.chunk");
    let data = first_choice(obj)?.get(key)?.as_object()?;
    let empty_output = opted_in && data.get("content").and_then(Value::as_str) == Some("");
    let empty_reasoning = opted_in
        && (data.get("reasoning_content").and_then(Value::as_str) == Some("")
            || data.get("reasoning").and_then(Value::as_str) == Some(""));
    let content = data
        .get("content")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    if let Some(reasoning) = data
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            data.get("reasoning")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
    {
        return Some(ResponseData::Reasoning {
            content,
            reasoning: reasoning.to_string(),
        });
    }
    let mut parts = Vec::new();
    if let Some(tool_calls) = data.get("tool_calls").and_then(Value::as_array) {
        for tc in tool_calls {
            let Some(function) = tc
                .as_object()
                .and_then(|tc| tc.get("function"))
                .and_then(Value::as_object)
            else {
                continue;
            };
            if let Some(name) = function
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                parts.push(name.to_string());
            }
            if let Some(arguments) = function
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                parts.push(arguments.to_string());
            }
        }
    }
    let tool_call_text = parts.concat();
    if !tool_call_text.is_empty() {
        return Some(ResponseData::ToolCall {
            tool_call_text,
            content: content.filter(|s| !s.is_empty()),
        });
    }
    if let Some(text) = content.filter(|s| !s.is_empty()) {
        return Some(ResponseData::Text { text });
    }
    if empty_reasoning {
        return Some(ResponseData::Reasoning {
            content: empty_output.then(String::new),
            reasoning: String::new(),
        });
    }
    if empty_output {
        return Some(ResponseData::Text {
            text: String::new(),
        });
    }
    None
}

fn absorb_chat_choice(
    object_type: Option<&str>,
    choice: &Map<String, Value>,
    content_parts: &mut Vec<String>,
    tool_calls_by_index: &mut BTreeMap<i64, Map<String, Value>>,
) {
    match object_type {
        Some("chat.completion") => {
            let Some(message) = choice.get("message").and_then(Value::as_object) else {
                return;
            };
            if let Some(content) = message.get("content").and_then(Value::as_str) {
                content_parts.push(content.to_string());
            }
            if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
                for tc in tool_calls {
                    let Some(tc_obj) = tc.as_object() else {
                        continue;
                    };
                    let idx = tc_obj
                        .get("index")
                        .and_then(Value::as_i64)
                        .unwrap_or(tool_calls_by_index.len() as i64);
                    let mut cloned = tc_obj.clone();
                    cloned.remove("index");
                    tool_calls_by_index.insert(idx, cloned);
                }
            }
            absorb_legacy_function_call(message.get("function_call"), tool_calls_by_index);
        }
        Some("chat.completion.chunk") => {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                return;
            };
            if let Some(content) = delta.get("content").and_then(Value::as_str) {
                content_parts.push(content.to_string());
            }
            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tool_calls {
                    if let Some(tc) = tc.as_object() {
                        merge_tool_call_delta(tc, tool_calls_by_index);
                    }
                }
            }
            merge_legacy_function_call_delta(delta.get("function_call"), tool_calls_by_index);
        }
        _ => {}
    }
}

fn absorb_legacy_function_call(
    value: Option<&Value>,
    tool_calls_by_index: &mut BTreeMap<i64, Map<String, Value>>,
) {
    let Some(function_call) = value.and_then(Value::as_object) else {
        return;
    };
    let idx = tool_calls_by_index.len() as i64;
    tool_calls_by_index.insert(idx, legacy_function_call_object(function_call));
}

fn legacy_function_call_object(function_call: &Map<String, Value>) -> Map<String, Value> {
    let name = function_call
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let arguments = function_call
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut function = Map::new();
    function.insert("name".to_string(), Value::String(name.to_string()));
    function.insert(
        "arguments".to_string(),
        Value::String(arguments.to_string()),
    );
    let mut object = Map::new();
    object.insert("type".to_string(), Value::String("function".to_string()));
    object.insert("function".to_string(), Value::Object(function));
    object
}
fn merge_legacy_function_call_delta(
    value: Option<&Value>,
    tool_calls_by_index: &mut BTreeMap<i64, Map<String, Value>>,
) {
    let Some(delta) = value.and_then(Value::as_object) else {
        return;
    };
    let existing = tool_calls_by_index.entry(0).or_insert_with(|| {
        Map::from_iter([
            ("type".to_owned(), Value::String("function".into())),
            ("function".to_owned(), Value::Object(Map::new())),
        ])
    });
    existing
        .entry("type")
        .or_insert_with(|| Value::String("function".into()));
    let function = ensure_object_field(existing, "function");
    if let Some(name) = delta
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        concat_string_field(function, "name", name);
    }
    if let Some(arguments) = delta.get("arguments") {
        concat_string_field(function, "arguments", arguments.as_str().unwrap_or(""));
    }
}
fn merge_tool_call_delta(
    delta: &Map<String, Value>,
    tool_calls_by_index: &mut BTreeMap<i64, Map<String, Value>>,
) {
    let idx = delta
        .get("index")
        .and_then(Value::as_i64)
        .unwrap_or(tool_calls_by_index.len() as i64);
    let existing = tool_calls_by_index.entry(idx).or_default();
    if let Some(id) = delta
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        existing.insert("id".into(), Value::String(id.into()));
    }
    if let Some(ty) = delta
        .get("type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        existing.insert("type".into(), Value::String(ty.into()));
    }
    let Some(fn_delta) = delta.get("function").and_then(Value::as_object) else {
        return;
    };
    let function = ensure_object_field(existing, "function");
    if let Some(name) = fn_delta
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        concat_string_field(function, "name", name);
    }
    if let Some(arguments) = fn_delta.get("arguments") {
        concat_string_field(function, "arguments", arguments.as_str().unwrap_or(""));
    }
}
#[expect(
    clippy::unwrap_used,
    reason = "invariant: the field is set to an object on the line above the lookup"
)]
fn ensure_object_field<'a>(
    map: &'a mut Map<String, Value>,
    field: &str,
) -> &'a mut Map<String, Value> {
    if !matches!(map.get(field), Some(Value::Object(_))) {
        map.insert(field.into(), Value::Object(Map::new()));
    }
    map.get_mut(field).and_then(Value::as_object_mut).unwrap()
}
fn concat_string_field(map: &mut Map<String, Value>, field: &str, suffix: &str) {
    let mut value = map
        .get(field)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    value.push_str(suffix);
    map.insert(field.into(), Value::String(value));
}

fn parse_responses_streaming_event(
    obj: &Map<String, Value>,
    perf_ns: u64,
) -> Option<ParsedResponse> {
    let event_type = obj.get("type").and_then(Value::as_str)?;
    let data = match event_type {
        "response.output_text.delta" => obj
            .get("delta")
            .or_else(|| obj.get("text"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|text| ResponseData::Text { text: text.into() }),
        "response.reasoning_text.delta" => obj
            .get("delta")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|reasoning| ResponseData::Reasoning {
                content: None,
                reasoning: reasoning.into(),
            }),
        "response.output_text.done" => obj
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|text| ResponseData::Text { text: text.into() }),
        "response.function_call_arguments.delta" => obj
            .get("delta")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|tool_call_text| ResponseData::ToolCall {
                tool_call_text: tool_call_text.into(),
                content: None,
            }),
        _ => None,
    };
    if data.is_some() {
        return Some(ParsedResponse {
            perf_ns,
            data,
            usage: None,
            sources: None,
            ..Default::default()
        });
    }
    // A stream capped by max_output_tokens ends in response.incomplete, whose
    // response object carries usage exactly as response.completed does.
    if matches!(event_type, "response.completed" | "response.incomplete") {
        let usage = obj
            .get("response")
            .and_then(Value::as_object)
            .and_then(|response| non_empty_field(response, "usage"));
        if usage.is_some() {
            return Some(ParsedResponse {
                perf_ns,
                data: None,
                usage,
                sources: None,
                ..Default::default()
            });
        }
    }
    None
}

fn extract_responses_full_content(obj: &Map<String, Value>) -> Option<ResponseData> {
    if let Some(output) = obj.get("output").and_then(Value::as_array) {
        let mut text_parts = Vec::new();
        let mut reasoning_parts = Vec::new();
        let mut tool_parts = Vec::new();
        for item in output {
            let Some(item) = item.as_object() else {
                continue;
            };
            match item.get("type").and_then(Value::as_str) {
                Some("reasoning") => collect_reasoning_text(item, &mut reasoning_parts),
                Some("message") => collect_message_content(item, &mut text_parts),
                Some("function_call") => collect_function_call(item, &mut tool_parts),
                _ => {}
            }
        }
        if !reasoning_parts.is_empty() {
            return Some(ResponseData::Reasoning {
                content: (!text_parts.is_empty()).then(|| text_parts.concat()),
                reasoning: reasoning_parts.concat(),
            });
        }
        if !text_parts.is_empty() {
            return Some(ResponseData::Text {
                text: text_parts.concat(),
            });
        }
        if !tool_parts.is_empty() {
            return Some(ResponseData::ToolCall {
                tool_call_text: tool_parts.concat(),
                content: None,
            });
        }
    }
    obj.get("output_text")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|text| ResponseData::Text { text: text.into() })
}
/// Retain full reasoning when present, otherwise its summary, for each item.
fn collect_reasoning_text(item: &Map<String, Value>, out: &mut Vec<String>) {
    let initial_len = out.len();
    if let Some(content) = item.get("content").and_then(Value::as_array) {
        for part in content {
            if let Some(part) = part.as_object()
                && part.get("type").and_then(Value::as_str) == Some("reasoning_text")
                && let Some(text) = part
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                out.push(text.into());
            }
        }
    }
    if out.len() != initial_len {
        return;
    }
    if let Some(summary) = item.get("summary").and_then(Value::as_array) {
        for part in summary {
            if let Some(part) = part.as_object()
                && part.get("type").and_then(Value::as_str) == Some("summary_text")
                && let Some(text) = part
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                out.push(text.into());
            }
        }
    }
}
fn collect_message_content(item: &Map<String, Value>, out: &mut Vec<String>) {
    if let Some(content) = item.get("content").and_then(Value::as_array) {
        for part in content {
            if let Some(part) = part.as_object()
                && part.get("type").and_then(Value::as_str) == Some("output_text")
                && let Some(text) = part
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                out.push(text.into());
            }
        }
    }
}
fn collect_function_call(item: &Map<String, Value>, out: &mut Vec<String>) {
    if let Some(name) = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.push(name.into());
    }
    if let Some(arguments) = item
        .get("arguments")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.push(arguments.into());
    }
}

/// Whether a Responses output item type is invalid as next-request input
/// without its matching tool config or server-side chaining.
///
/// `web_search_call` / `file_search_call` need their `tools` entries on the
/// next request; `image_generation_call` / `code_interpreter_call` /
/// `computer_call` likewise; `reasoning` needs `store=false` with
/// `encrypted_content`, or continuation via `previous_response_id`. A
/// FORK-mode child that inherits history without those configured 400s on an
/// opaque schema error, so replay drops these item types. `message` items
/// (the assistant text) and `function_call` items round-trip cleanly.
pub fn is_replay_unsafe_output_item(ty: &str) -> bool {
    matches!(
        ty,
        "web_search_call"
            | "file_search_call"
            | "image_generation_call"
            | "code_interpreter_call"
            | "computer_call"
            | "reasoning"
    )
}
fn is_responses_failure_event(obj: &Map<String, Value>) -> bool {
    matches!(
        obj.get("type").and_then(Value::as_str),
        Some("response.failed" | "response.incomplete" | "response.error" | "error")
    )
}
fn collect_response_items(
    obj: &Map<String, Value>,
    items_by_key: &mut Map<String, Value>,
    done_items: &mut Vec<Value>,
) {
    if obj.get("object").and_then(Value::as_str) == Some("response") {
        merge_output_list(items_by_key, obj.get("output"));
        return;
    }
    match obj.get("type").and_then(Value::as_str) {
        Some("response.completed") => merge_output_list(
            items_by_key,
            obj.get("response")
                .and_then(Value::as_object)
                .and_then(|response| response.get("output")),
        ),
        Some("response.output_item.done") => {
            if let Some(item) = obj.get("item").filter(|item| item.is_object()) {
                done_items.push(item.clone());
            }
        }
        _ => {}
    }
}
fn merge_output_list(items_by_key: &mut Map<String, Value>, output: Option<&Value>) {
    if let Some(output) = output.and_then(Value::as_array) {
        for item in output {
            if item.is_object() {
                merge_response_item(items_by_key, item);
            }
        }
    }
}
fn merge_response_item(items_by_key: &mut Map<String, Value>, item: &Value) {
    if let Some(obj) = item.as_object() {
        // An item can carry full reasoning or output text; copy it only when the
        // key is new, since the merge keeps the first occurrence either way.
        items_by_key
            .entry(response_item_key(obj))
            .or_insert_with(|| item.clone());
    }
}

/// Owned form of [`merge_response_item`] for a caller that already holds the
/// item by value. The first occurrence still wins, but a new key moves the item
/// in rather than deep-cloning it — the `response.output_item.done` path already
/// cloned it into `done_items`.
fn merge_response_item_owned(items_by_key: &mut Map<String, Value>, item: Value) {
    let Some(key) = item.as_object().map(response_item_key) else {
        return;
    };
    items_by_key.entry(key).or_insert(item);
}

fn response_item_key(obj: &Map<String, Value>) -> String {
    ["id", "call_id", "item_id"]
        .into_iter()
        .filter_map(|key| obj.get(key).and_then(Value::as_str))
        .find(|key| !key.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            format!(
                "{}::{}",
                obj.get("type").and_then(Value::as_str).unwrap_or("?"),
                // Serializing a `String`-keyed JSON value into memory cannot
                // fail; an error would only drop the key's disambiguating tail.
                serde_json::to_string(&SortedKeysObject(obj)).unwrap_or_default()
            )
        })
}

/// Serializes a JSON object with every nested object's keys sorted, without
/// cloning it; the bytes equal `Value::sort_all_objects` then serialization.
struct SortedKeysObject<'a>(&'a Map<String, Value>);

impl serde::Serialize for SortedKeysObject<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut entries: Vec<_> = self.0.iter().collect();
        entries.sort_unstable_by_key(|&(key, _)| key);
        serializer.collect_map(
            entries
                .into_iter()
                .map(|(key, value)| (key, SortedKeysValue(value))),
        )
    }
}

/// [`SortedKeysObject`] for any JSON value.
struct SortedKeysValue<'a>(&'a Value);

impl serde::Serialize for SortedKeysValue<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Object(object) => {
                serde::Serialize::serialize(&SortedKeysObject(object), serializer)
            }
            Value::Array(items) => serializer.collect_seq(items.iter().map(SortedKeysValue)),
            other => serde::Serialize::serialize(other, serializer),
        }
    }
}

fn push_call_id(obj: &Map<String, Value>, field: &str, ids: &mut Vec<String>) {
    if let Some(id) = obj
        .get(field)
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    {
        ids.push(id.to_string());
    }
}

#[cfg(test)]
mod responses_item_merge_tests {
    use super::*;

    fn merged(frames: &[Value]) -> Map<String, Value> {
        let mut items_by_key = Map::new();
        let mut done_items = Vec::new();
        for frame in frames {
            collect_response_items(
                frame.as_object().expect("frame is an object"),
                &mut items_by_key,
                &mut done_items,
            );
        }
        for item in &done_items {
            merge_response_item(&mut items_by_key, item);
        }
        items_by_key
    }

    #[test]
    fn response_items_merge_first_occurrence_wins_per_key() {
        let first = json!({"id":"a","type":"message","content":[{"text":"one"}]});
        let second = json!({"id":"a","type":"message","content":[{"text":"two"}]});
        let merged = merged(&[
            json!({"object":"response","output":[first.clone()]}),
            json!({"type":"response.completed","response":{"output":[second]}}),
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged["a"], first);
    }

    #[test]
    fn response_items_without_an_id_are_keyed_by_type_and_content() {
        let item = json!({"type":"reasoning","summary":[{"text":"s"}]});
        let other = json!({"type":"reasoning","summary":[{"text":"t"}]});
        let merged = merged(&[
            json!({"object":"response","output":[item.clone(), other.clone(), item.clone()]}),
            json!({"type":"response.output_item.done","item":item.clone()}),
        ]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged.values().filter(|value| **value == item).count(), 1);
        assert_eq!(merged.values().filter(|value| **value == other).count(), 1);
    }

    #[test]
    fn response_items_skip_empty_identities_before_falling_back() {
        for empty in [Value::Null, json!(""), json!(false), json!(0)] {
            let first = json!({"id":empty,"call_id":"c1","type":"function_call","arguments":"{}"});
            let second = json!({"id":empty,"call_id":"c2","type":"function_call","arguments":"{}"});
            let repeated =
                json!({"id":empty,"call_id":"c1","type":"function_call","arguments":"different"});
            let merged = merged(&[
                json!({"object":"response","output":[first.clone(),second.clone()]}),
                json!({"type":"response.output_item.done","item":repeated}),
            ]);
            assert_eq!(merged.len(), 2);
            assert_eq!(merged["c1"], first);
            assert_eq!(merged["c2"], second);
        }
        let item = json!({"id":null,"call_id":"","item_id":"item","type":"message"});
        assert_eq!(response_item_key(item.as_object().unwrap()), "item");
    }

    #[test]
    fn response_items_canonicalize_nested_structural_fallback_keys() {
        let first: Value = serde_json::from_str(
            r#"{"type":"message","content":[{"type":"output_text","text":"answer","extra":{"a":1,"b":2}}]}"#,
        ).unwrap();
        let reordered: Value = serde_json::from_str(
            r#"{"content":[{"extra":{"b":2,"a":1},"text":"answer","type":"output_text"}],"type":"message"}"#,
        ).unwrap();
        let merged = merged(&[
            json!({"type":"response.output_item.done","item":reordered}),
            json!({"type":"response.completed","response":{"output":[first.clone()]}}),
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged.values().next(), Some(&first));
    }

    #[test]
    fn sorted_key_view_serializes_like_sort_all_objects() {
        let value = json!({"b":[{"y":1,"x":2.5}],"a":{"d":null,"c":"s"}});
        let mut sorted = value.clone();
        sorted.sort_all_objects();
        assert_eq!(
            serde_json::to_string(&SortedKeysValue(&value)).unwrap(),
            sorted.to_string()
        );
    }

    #[test]
    fn response_items_key_on_call_id_and_item_id() {
        let call = json!({"call_id":"c1","type":"function_call","arguments":"{}"});
        let item = json!({"item_id":"i1","type":"reasoning"});
        let merged = merged(&[json!({"object":"response","output":[call.clone(), item.clone()]})]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged["c1"], call);
        assert_eq!(merged["i1"], item);
    }
}

/// Call identifiers an assistant turn emitted, for later tool-result validation.
///
/// Covers the two shapes the dialects actually produce. Chat puts them on the
/// message as `tool_calls[].id` ([`ChatEndpoint::build_assistant_turn`]);
/// Responses emits type-tagged items carrying `call_id`
/// ([`ResponsesEndpoint::build_assistant_turn`]). The nested
/// `function_call`/`custom_tool_call` object is also read so a hand-authored
/// dataset using it keeps working.
pub fn extract_emitted_call_ids(raw_messages: &[Value]) -> Vec<String> {
    let mut ids = Vec::new();
    for msg in raw_messages {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        if let Some(calls) = obj.get("tool_calls").and_then(Value::as_array) {
            for call in calls.iter().filter_map(Value::as_object) {
                push_call_id(call, "id", &mut ids);
            }
        }
        if matches!(
            obj.get("type").and_then(Value::as_str),
            Some("function_call" | "custom_tool_call")
        ) {
            push_call_id(obj, "call_id", &mut ids);
        }
        for field in ["function_call", "custom_tool_call"] {
            if let Some(call) = obj.get(field).and_then(Value::as_object) {
                push_call_id(call, "call_id", &mut ids);
            }
        }
    }
    ids
}

/// Call identifiers an authored tool-result turn references.
///
/// The mirror of [`extract_emitted_call_ids`]: a chat tool message carries
/// `tool_call_id`, a Responses item is type-tagged with `call_id`, and the
/// nested `function_call_output`/`custom_tool_call_output` object is
/// also read.
pub fn extract_tool_result_call_ids(raw_messages: &[Value]) -> Vec<String> {
    let mut ids = Vec::new();
    for msg in raw_messages {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        push_call_id(obj, "tool_call_id", &mut ids);
        if matches!(
            obj.get("type").and_then(Value::as_str),
            Some("function_call_output" | "custom_tool_call_output")
        ) {
            push_call_id(obj, "call_id", &mut ids);
        }
        for field in ["function_call_output", "custom_tool_call_output"] {
            if let Some(output) = obj.get(field).and_then(Value::as_object) {
                push_call_id(output, "call_id", &mut ids);
            }
        }
    }
    ids
}

pub(crate) fn turn_texts(turn: &Turn) -> Vec<String> {
    turn.texts
        .iter()
        .flat_map(|text| text.contents.iter())
        .filter(|content| !content.is_empty())
        .cloned()
        .collect()
}

pub(crate) fn joined_text(turn: &Turn) -> String {
    // Join borrowed parts: the prompt can be long and this runs once per
    // request, so an owned copy of every part before the join is pure waste.
    turn.texts
        .iter()
        .flat_map(|text| text.contents.iter())
        .filter(|content| !content.is_empty())
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Build the headers an out-of-band request to an endpoint's origin must carry.
///
/// Endpoint-local control-plane hooks POST to the same origin as inference, so
/// an authenticated endpoint rejects them unless they authenticate the same way:
/// the authored custom headers — which can carry proprietary auth, gateway
/// routing, or tracing metadata — plus the dialect's credential rule. Content
/// negotiation is deliberately absent; a bodyless control POST needs none, and
/// the shared HTTP transport supplies its own.
pub fn auth_headers_for_endpoint(endpoint_id: &str, config: &RawEndpointConfig) -> HeaderList {
    let mut headers = config.headers.clone();
    // An empty authored key is no key, matching the Messages dialect's filter;
    // an explicit auth mechanism (SigV4) owns credentialing, suppressing the
    // api_key-derived header on this out-of-band path as on inference.
    let api_key = config
        .api_key
        .as_deref()
        .filter(|key| !key.is_empty())
        .filter(|_| config.auth_type.is_none());
    if matches!(
        EndpointType::from_canonical_id(endpoint_id),
        Some(EndpointType::Messages)
    ) {
        apply_messages_auth_headers(&mut headers, config.api_key.as_deref(), config.auth_type);
    } else if let Some(api_key) = api_key {
        apply_bearer_auth_header(&mut headers, api_key);
    }
    headers
}

pub(crate) fn parse_embeddings_response(
    response: &ServerResponse,
    strict_invalid_data: bool,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(obj) = response.json.as_ref().and_then(Value::as_object) else {
        return Ok(None);
    };
    let chat_usage = || {
        if strict_invalid_data {
            return None;
        }
        obj.get("usage")
            .and_then(Value::as_object)
            .filter(|usage| !usage.is_empty())
            .cloned()
            .map(Value::Object)
    };
    // A root-level bare `embeddings`/`embedding` key is the non-strict fallback
    // whenever `data` is not a usable envelope: absent, null/empty, not an
    // array, an array whose first item is not an `object: "embedding"` envelope,
    // or an envelope that collects no vectors. Strict mode never falls back.
    // A batch-shaped root value with a malformed member is refused rather than
    // partially returned: dropping the member would report a batch the server
    // never sent.
    let root_fallback = || -> EndpointResult<Option<ParsedResponse>> {
        if strict_invalid_data {
            return Ok(None);
        }
        Ok(
            try_extract_embeddings(obj)?.map(|embeddings| ParsedResponse {
                perf_ns: response.perf_ns,
                data: Some(ResponseData::Embeddings {
                    embeddings: embeddings.into_iter().map(Into::into).collect(),
                }),
                usage: chat_usage(),
                sources: None,
                ..Default::default()
            }),
        )
    };
    let Some(data) = obj.get("data") else {
        return root_fallback();
    };
    let data_is_falsy = match data {
        Value::Null => true,
        Value::Bool(value) => !value,
        Value::Number(value) => value.as_f64().is_some_and(|value| value == 0.0),
        Value::String(value) => value.is_empty(),
        Value::Array(value) => value.is_empty(),
        Value::Object(value) => value.is_empty(),
    };
    if data_is_falsy {
        return root_fallback();
    }
    let Some(data_array) = data.as_array() else {
        return if strict_invalid_data {
            Err(EndpointError::InvalidResponse(format!(
                "received invalid list in response: {}",
                Value::Object(obj.clone())
            )))
        } else {
            root_fallback()
        };
    };
    if data_array.is_empty() {
        return Ok(None);
    }
    let is_embedding_item = |item: &Value| {
        item.as_object()
            .and_then(|obj| obj.get("object"))
            .and_then(Value::as_str)
            == Some("embedding")
    };
    let has_embedding_envelope = if strict_invalid_data {
        data_array.iter().all(is_embedding_item)
    } else {
        data_array.first().is_some_and(is_embedding_item)
    };
    if has_embedding_envelope {
        let mut embeddings = Vec::new();
        for item in data_array {
            let Some(item) = item.as_object() else {
                return Err(EndpointError::InvalidResponse(
                    "embedding response contains a non-object item".into(),
                ));
            };
            let Some(value) = item.get("embedding") else {
                continue;
            };
            if strict_invalid_data && value.is_null() {
                continue;
            }
            let vector = match value {
                Value::String(value) => EmbeddingVector::Base64(value.clone()),
                _ => number_array(value)
                    .or_else(|| {
                        value
                            .as_array()
                            .filter(|array| array.is_empty())
                            .map(|_| Vec::new())
                    })
                    .map(EmbeddingVector::Floats)
                    .ok_or_else(|| {
                        EndpointError::InvalidResponse(
                            "embedding response contains an invalid vector representation".into(),
                        )
                    })?,
            };
            embeddings.push(vector);
        }
        if embeddings.is_empty() {
            // The oracle's envelope is only usable once it yields at least one
            // vector; an all-`embedding`-tagged batch with none collected falls
            // through to the root key (non-strict only).
            return root_fallback();
        }
        return Ok(Some(ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(ResponseData::Embeddings { embeddings }),
            usage: chat_usage(),
            sources: None,
            ..Default::default()
        }));
    }
    if strict_invalid_data {
        Err(EndpointError::InvalidResponse(format!(
            "received invalid list in response: {}",
            Value::Object(obj.clone())
        )))
    } else {
        root_fallback()
    }
}

#[cfg(test)]
mod embeddings_parity_tests {
    use super::*;

    #[test]
    fn whole_embedding_strings_are_opaque_in_mixed_batches() {
        for value in ["AACAPwAAAEA=", "not base64!", ""] {
            let response = ServerResponse::from_json(
                13,
                json!({"data": [
                    {"object": "embedding", "embedding": [0.25, -0.5]},
                    {"object": "embedding", "embedding": value},
                ]}),
            );
            for parsed in [
                EmbeddingsEndpoint.parse_response(&response),
                ChatEmbeddingsEndpoint.parse_response(&response),
                crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&response),
            ] {
                let parsed = parsed.unwrap().unwrap();
                assert_eq!(parsed.perf_ns, 13);
                assert_eq!(
                    parsed.data,
                    Some(ResponseData::Embeddings {
                        embeddings: vec![
                            vec![0.25, -0.5].into(),
                            EmbeddingVector::Base64(value.into()),
                        ],
                    })
                );
                assert!(parsed.usage.is_none());
            }
        }
    }

    #[test]
    fn empty_vectors_are_preserved_and_chat_usage_is_retained() {
        let response = ServerResponse::from_json(
            17,
            json!({
                "data": [{"object": "embedding", "embedding": []}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }),
        );
        for parsed in [
            EmbeddingsEndpoint.parse_response(&response),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&response),
        ] {
            let parsed = parsed.unwrap().unwrap();
            assert_eq!(parsed.perf_ns, 17);
            assert_eq!(
                parsed.data,
                Some(ResponseData::Embeddings {
                    embeddings: vec![vec![].into()],
                })
            );
            assert!(parsed.usage.is_none());
        }

        let parsed = ChatEmbeddingsEndpoint
            .parse_response(&response)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.perf_ns, 17);
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: vec![vec![].into()],
            })
        );
        assert_eq!(
            parsed.usage,
            Some(json!({"prompt_tokens": 2, "total_tokens": 2}))
        );
    }

    #[test]
    fn mixed_object_tags_only_apply_to_chat_embeddings() {
        let response = ServerResponse::from_json(
            19,
            json!({"data": [
                {"object": "embedding", "embedding": [1.0]},
                {"object": "other", "embedding": [2.0]},
                {"object": "other"},
            ]}),
        );
        for parsed in [
            EmbeddingsEndpoint.parse_response(&response),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&response),
        ] {
            assert!(matches!(parsed, Err(EndpointError::InvalidResponse(_))));
        }
        let parsed = ChatEmbeddingsEndpoint
            .parse_response(&response)
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: vec![vec![1.0].into(), vec![2.0].into()],
            })
        );
    }

    #[test]
    fn chat_embeddings_requires_a_valid_first_item() {
        let response = ServerResponse::from_json(
            21,
            json!({"data": [
                {"object": "other", "embedding": [1.0]},
                {"object": "embedding", "embedding": [2.0]},
            ]}),
        );
        assert!(
            ChatEmbeddingsEndpoint
                .parse_response(&response)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn chat_embeddings_rejects_present_non_numeric_vectors() {
        let response = ServerResponse::from_json(
            23,
            json!({"data": [
                {"object": "embedding", "embedding": [1.0]},
                {"object": "other", "embedding": ["not a vector"]},
            ]}),
        );
        assert!(matches!(
            ChatEmbeddingsEndpoint.parse_response(&response),
            Err(EndpointError::InvalidResponse(_))
        ));
    }

    #[test]
    fn strict_embeddings_rejects_a_present_malformed_vector_in_a_batch() {
        for invalid in [json!(false), json!([1.0, "bad"]), json!({})] {
            let response = ServerResponse::from_json(
                31,
                json!({"data": [
                    {"object": "embedding", "embedding": [1.0]},
                    {"object": "embedding", "embedding": invalid},
                ]}),
            );
            for parsed in [
                EmbeddingsEndpoint.parse_response(&response),
                crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&response),
            ] {
                assert!(matches!(parsed, Err(EndpointError::InvalidResponse(_))));
            }
        }
    }

    #[test]
    fn strict_embeddings_still_skips_null_and_missing_vectors() {
        let response = ServerResponse::from_json(
            37,
            json!({"data": [
                {"object": "embedding", "embedding": [1.0]},
                {"object": "embedding", "embedding": null},
                {"object": "embedding"},
            ]}),
        );
        for parsed in [
            EmbeddingsEndpoint.parse_response(&response),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&response),
        ] {
            assert_eq!(
                parsed.unwrap().unwrap().data,
                Some(ResponseData::Embeddings {
                    embeddings: vec![vec![1.0].into()],
                })
            );
        }
    }

    #[test]
    fn chat_embeddings_does_not_silently_drop_malformed_items() {
        let response = ServerResponse::from_json(
            29,
            json!({"data": [
                {"object": "embedding", "embedding": [1.0]},
                "not an embedding item",
            ]}),
        );
        assert!(matches!(
            ChatEmbeddingsEndpoint.parse_response(&response),
            Err(EndpointError::InvalidResponse(_))
        ));
    }

    #[test]
    fn chat_embeddings_falls_back_to_root_embeddings_when_data_is_unusable() {
        // `data` present but not a usable envelope (null, empty, or
        // not an array) must fall back to a root-level `embeddings` key in the
        // non-strict (chat) path, matching the Python oracle.
        for unusable in [
            json!(null),
            json!([]),
            json!({}),
            json!(""),
            json!(0),
            json!(false),
            json!({"not": "an array"}),
            json!("not an array"),
            json!(5),
            json!(true),
        ] {
            let response = ServerResponse::from_json(
                41,
                json!({"data": unusable, "embeddings": [[0.25, -0.5]]}),
            );
            let parsed = ChatEmbeddingsEndpoint
                .parse_response(&response)
                .unwrap()
                .unwrap();
            assert_eq!(parsed.perf_ns, 41);
            assert_eq!(
                parsed.data,
                Some(ResponseData::Embeddings {
                    embeddings: vec![vec![0.25, -0.5].into()],
                }),
                "unusable data {unusable} must fall back to root embeddings"
            );
            assert!(parsed.usage.is_none());
        }
    }

    #[test]
    fn strict_embeddings_never_fall_back_to_root_embeddings() {
        // Strict mode keeps its existing behavior: an unusable `data` yields no
        // fallback, and a present non-array is still a hard error.
        let null_data =
            ServerResponse::from_json(43, json!({"data": null, "embeddings": [[0.25]]}));
        for parsed in [
            EmbeddingsEndpoint.parse_response(&null_data),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&null_data),
        ] {
            assert!(parsed.unwrap().is_none());
        }
        let non_array =
            ServerResponse::from_json(43, json!({"data": {"a": 1}, "embeddings": [[0.25]]}));
        for parsed in [
            EmbeddingsEndpoint.parse_response(&non_array),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&non_array),
        ] {
            assert!(matches!(parsed, Err(EndpointError::InvalidResponse(_))));
        }
    }

    #[test]
    fn chat_embeddings_still_parses_a_normal_envelope() {
        let response = ServerResponse::from_json(
            47,
            json!({
                "data": [{"object": "embedding", "embedding": [0.25, -0.5]}],
                "embeddings": [[9.0]],
            }),
        );
        let parsed = ChatEmbeddingsEndpoint
            .parse_response(&response)
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.25, -0.5].into()],
            })
        );
    }

    #[test]
    fn chat_embeddings_retains_nonempty_usage_with_envelope_and_root_vectors() {
        for (body, usage) in [
            (
                json!({
                    "data": [{"object": "embedding", "embedding": [0.25, -0.5]}],
                    "usage": {"prompt_tokens": 0, "total_tokens": 0, "vendor": "preserved"},
                }),
                json!({"prompt_tokens": 0, "total_tokens": 0, "vendor": "preserved"}),
            ),
            (
                json!({
                    "embeddings": [[0.25, -0.5]],
                    "usage": {"prompt_tokens": 8, "total_tokens": 8},
                }),
                json!({"prompt_tokens": 8, "total_tokens": 8}),
            ),
        ] {
            let parsed = ChatEmbeddingsEndpoint
                .parse_response(&ServerResponse::from_json(49, body))
                .unwrap()
                .unwrap();
            assert_eq!(
                parsed.data,
                Some(ResponseData::Embeddings {
                    embeddings: vec![vec![0.25, -0.5].into()],
                })
            );
            assert_eq!(parsed.usage, Some(usage));
        }
    }

    #[test]
    fn chat_embeddings_ignores_empty_or_malformed_usage() {
        for usage in [json!({}), json!("unexpected"), json!(null)] {
            let parsed = ChatEmbeddingsEndpoint
                .parse_response(&ServerResponse::from_json(
                    51,
                    json!({
                        "data": [{"object": "embedding", "embedding": [0.25]}],
                        "usage": usage,
                    }),
                ))
                .unwrap()
                .unwrap();
            assert_eq!(
                parsed.data,
                Some(ResponseData::Embeddings {
                    embeddings: vec![vec![0.25].into()],
                })
            );
            assert!(parsed.usage.is_none());
        }
    }

    #[test]
    fn chat_embeddings_usage_alone_does_not_create_a_response() {
        let response = ServerResponse::from_json(
            52,
            json!({"usage": {"prompt_tokens": 8, "total_tokens": 8}}),
        );
        assert!(
            ChatEmbeddingsEndpoint
                .parse_response(&response)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn chat_embeddings_falls_back_when_data_is_not_a_usable_envelope() {
        // The oracle treats `data` as a usable envelope
        // only when it is a non-empty list whose first element is a dict tagged
        // `object == "embedding"` AND at least one vector is collected
        // (`try_extract_embeddings`); otherwise it falls through to the root
        // `embeddings`/`embedding` key.
        for data in [
            // First item is not an `object: "embedding"` envelope.
            json!([{"object": "other", "embedding": [1.0]}]),
            // Envelope array whose every item lacks `embedding`.
            json!([{"object": "embedding"}]),
        ] {
            let with_root =
                ServerResponse::from_json(53, json!({"data": data, "embeddings": [[0.25, -0.5]]}));
            let parsed = ChatEmbeddingsEndpoint
                .parse_response(&with_root)
                .unwrap()
                .unwrap();
            assert_eq!(
                parsed.data,
                Some(ResponseData::Embeddings {
                    embeddings: vec![vec![0.25, -0.5].into()],
                }),
                "data {data} must fall back to the root embeddings"
            );

            // Without a root key there is nothing to fall back to.
            let without_root = ServerResponse::from_json(53, json!({"data": data}));
            assert!(
                ChatEmbeddingsEndpoint
                    .parse_response(&without_root)
                    .unwrap()
                    .is_none(),
                "data {data} with no root key must stay None"
            );
        }
    }

    #[test]
    fn chat_embeddings_refuses_a_root_batch_with_a_malformed_member() {
        // A bare root `embeddings`/`embedding` batch whose
        // members are not all non-empty numeric vectors is refused. Dropping
        // the malformed member would report a batch the server never sent, and
        // the pinned oracle instead returns the whole list verbatim
        // (`base_endpoint.py::try_extract_embeddings` at 62510dc2b inspects
        // only `value[0]`). Neither is representable, so the response fails.
        for (field, value) in [
            ("embeddings", json!([[0.1], "oops"])),
            ("embeddings", json!([[], [1]])),
            ("embeddings", json!([[0.1], null])),
            ("embeddings", json!([[0.1], {"a": 1}])),
            ("embeddings", json!([[0.1], [0.2], "oops"])),
            ("embedding", json!([[0.1], "oops"])),
        ] {
            let mut object = Map::new();
            object.insert(field.to_string(), value.clone());
            let response = ServerResponse::from_json(57, Value::Object(object));
            assert!(
                matches!(
                    ChatEmbeddingsEndpoint.parse_response(&response),
                    Err(EndpointError::InvalidResponse(_))
                ),
                "{field}={value} must be refused, not partially reported"
            );
        }
    }

    #[test]
    fn chat_embeddings_refuses_a_malformed_root_batch_behind_unusable_data() {
        // The refusal is not bypassed by any `data`-unusable fallback arm: the
        // root key is still the batch the server sent. Covers absent, falsy,
        // non-array, a first item that is not an `object: "embedding"`
        // envelope, and an all-`embedding`-tagged envelope that collects no
        // vectors.
        for data in [
            json!(null),
            json!([]),
            json!(""),
            json!({"not": "an array"}),
            json!([{"object": "other", "embedding": [1.0]}]),
            json!([{"object": "embedding"}]),
        ] {
            let response =
                ServerResponse::from_json(59, json!({"data": data, "embeddings": [[0.1], "oops"]}));
            assert!(
                matches!(
                    ChatEmbeddingsEndpoint.parse_response(&response),
                    Err(EndpointError::InvalidResponse(_))
                ),
                "data={data} must not rescue a malformed root batch"
            );
        }
    }

    #[test]
    fn chat_embeddings_leaves_a_non_batch_root_array_alone() {
        // The oracle decides "batch-shaped" from `value[0]`: only a list first
        // member enters the batch branch, and any other first member skips the
        // field. A garbage array whose first member is not a list must not be
        // validated as a batch (it is not one).
        for value in [
            json!(["a", "b"]),
            json!([null]),
            json!([{"a": 1}]),
            json!([0.1, "a"]),
            // A later list member does not make the value batch-shaped: the
            // oracle sniffs only `value[0]`, so a non-list first member skips
            // the field instead of extracting the later vector.
            json!(["oops", [0.1]]),
            json!([null, [0.1]]),
        ] {
            let response = ServerResponse::from_json(63, json!({"embeddings": value}));
            assert!(
                ChatEmbeddingsEndpoint
                    .parse_response(&response)
                    .unwrap()
                    .is_none(),
                "{value} is not batch-shaped and must fall through"
            );
        }
    }

    #[test]
    fn chat_embeddings_still_accepts_well_formed_root_batches() {
        for (field, value, expected) in [
            (
                "embeddings",
                json!([[0.1], [0.2]]),
                vec![vec![0.1], vec![0.2]],
            ),
            ("embeddings", json!([0.1, 0.2]), vec![vec![0.1, 0.2]]),
            ("embedding", json!([0.25, -0.5]), vec![vec![0.25, -0.5]]),
        ] {
            let mut object = Map::new();
            object.insert(field.to_string(), value.clone());
            let response = ServerResponse::from_json(61, Value::Object(object));
            let parsed = ChatEmbeddingsEndpoint
                .parse_response(&response)
                .unwrap()
                .unwrap();
            assert_eq!(
                parsed.data,
                Some(ResponseData::Embeddings {
                    embeddings: expected.into_iter().map(Into::into).collect(),
                }),
                "{field}={value} must stay accepted"
            );
        }
    }

    #[test]
    fn strict_embeddings_never_fall_back_for_non_envelope_data() {
        // Strict mode keeps its existing behavior for both shapes: a present
        // non-envelope array is a hard error, and an envelope that collects
        // nothing yields None — never the root key.
        let non_envelope = ServerResponse::from_json(
            55,
            json!({"data": [{"object": "other", "embedding": [1.0]}], "embeddings": [[0.25]]}),
        );
        for parsed in [
            EmbeddingsEndpoint.parse_response(&non_envelope),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&non_envelope),
        ] {
            assert!(matches!(parsed, Err(EndpointError::InvalidResponse(_))));
        }

        let empty_envelope = ServerResponse::from_json(
            55,
            json!({"data": [{"object": "embedding"}], "embeddings": [[0.25]]}),
        );
        for parsed in [
            EmbeddingsEndpoint.parse_response(&empty_envelope),
            crate::endpoints::nim::NimEmbeddingsEndpoint.parse_response(&empty_envelope),
        ] {
            assert!(parsed.unwrap().is_none());
        }
    }
}

#[cfg(test)]
mod lowering_tests {
    use super::*;
    use crate::endpoints::registry::PreparedEndpointBehavior;
    use crate::segment_store::layered::LayeredSegmentStore;

    fn text_turn() -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec!["hello".to_string()])],
            ..Turn::default()
        }
    }

    fn multimodal_turn(image: &str) -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec!["look".to_string()])],
            images: vec![Media::new(vec![image.to_string()])],
            ..Turn::default()
        }
    }

    #[test]
    fn joined_text_matches_the_owned_parts_join_for_every_part_shape() {
        let turns = [
            Turn::default(),
            text_turn(),
            Turn {
                texts: vec![
                    Media::new(vec!["a".into(), String::new(), "b".into()]),
                    Media::new(vec![String::new()]),
                    Media::new(vec!["c".into()]),
                ],
                ..Turn::default()
            },
            Turn {
                texts: vec![Media::new(vec![String::new()])],
                ..Turn::default()
            },
            Turn {
                texts: vec![Media::new(vec!["  ".into(), "x".into()])],
                ..Turn::default()
            },
        ];
        for turn in &turns {
            assert_eq!(joined_text(turn), turn_texts(turn).join(" "));
        }
    }

    fn openai_bodies(turn: Turn, endpoint: &RawEndpointConfig) -> [Value; 2] {
        let turns = [turn];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let materialize = |body: BodyPlan| {
            serde_json::from_slice(&body.materialize_standalone().unwrap()).unwrap()
        };
        [
            materialize(
                ChatEndpoint
                    .format_prepared_payload(&request, endpoint)
                    .unwrap(),
            ),
            materialize(
                CompletionsEndpoint
                    .format_prepared_payload(&request, endpoint)
                    .unwrap(),
            ),
        ]
    }

    #[test]
    fn empty_media_presence_changes_chat_content_but_not_required_media() {
        let text = text_turn();
        assert_eq!(
            render_turn_content(&text, PartShape::Chat).unwrap(),
            "hello"
        );

        let mut with_empty_media = text;
        with_empty_media.images.push(Media::new(vec![]));
        assert_eq!(
            render_turn_content(&with_empty_media, PartShape::Chat).unwrap(),
            json!([{"type":"text","text":"hello"}])
        );
        let turns = [with_empty_media];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        assert!(
            super::ImageEditEndpoint
                .format_prepared_payload(&request, &RawEndpointConfig::default())
                .is_err()
        );

        let empty_only = Turn {
            audios: vec![Media::new(vec![])],
            ..Turn::default()
        };
        assert_eq!(
            render_turn_content(&empty_only, PartShape::Chat).unwrap(),
            ""
        );
        let turns = [empty_only];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        assert!(
            super::AudioTranscriptionEndpoint
                .format_prepared_payload(&request, &RawEndpointConfig::default())
                .is_err()
        );
    }

    #[test]
    fn streaming_chat_and_completions_request_usage_without_server_token_counting() {
        let endpoint = RawEndpointConfig {
            streaming: true,
            ..RawEndpointConfig::default()
        };

        for body in openai_bodies(text_turn(), &endpoint) {
            assert_eq!(body["stream_options"]["include_usage"], true);
        }
    }

    #[test]
    fn authored_stream_options_are_preserved_for_chat_and_completions() {
        let endpoint = RawEndpointConfig {
            streaming: true,
            extra: Some(Map::from_iter([(
                "stream_options".to_owned(),
                json!({"include_usage": false, "continuous_usage_stats": true}),
            )])),
            ..RawEndpointConfig::default()
        };

        for body in openai_bodies(text_turn(), &endpoint) {
            assert_eq!(body["stream_options"]["include_usage"], false);
            assert_eq!(body["stream_options"]["continuous_usage_stats"], true);
        }
    }

    /// Oracle `payload.update(extra)` then `payload.update(extra_body)`: an
    /// authored `messages`/`input` replaces the synthesized array in place;
    /// per-turn `extra_body` wins over endpoint `extra`.
    #[test]
    fn authored_messages_and_input_override_the_synthesized_array() {
        let authored = json!([{"role":"user","content":"authored"}]);
        let endpoint = RawEndpointConfig {
            extra: Some(Map::from_iter([
                (
                    "messages".to_owned(),
                    json!([{"role":"user","content":"from-extra"}]),
                ),
                ("input".to_owned(), json!("from-extra")),
            ])),
            ..RawEndpointConfig::default()
        };
        let [chat, _] = openai_bodies(text_turn(), &endpoint);
        assert_eq!(
            chat["messages"],
            json!([{"role":"user","content":"from-extra"}])
        );
        // The key keeps the synthesized position (dict.update keeps insertion order).
        let keys: Vec<_> = chat.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys[0], "messages");

        let mut turn = text_turn();
        turn.extra_body = Some(Map::from_iter([("messages".to_owned(), authored.clone())]));
        let [chat, _] = openai_bodies(turn.clone(), &endpoint);
        assert_eq!(chat["messages"], authored);

        let turns = [turn];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = ResponsesEndpoint
            .format_prepared_payload(&request, &endpoint)
            .unwrap();
        let responses: Value =
            serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap();
        assert_eq!(responses["input"], json!("from-extra"));
    }

    /// Build the chained shape from the oracle: the newest synthesized turn is
    /// replaced wholesale by `extra_body.input` after its boundary is computed.
    fn authored_responses_input_continuation() -> (Value, BodyPlan, PreparedWsOperation) {
        let authored = json!([
            {"role":"user","content":[{"type":"input_text","text":"A"}]},
            {"role":"user","content":[{"type":"input_text","text":"B"}]},
        ]);
        let mut current = text_turn();
        current.extra_body = Some(Map::from_iter([("input".to_owned(), authored.clone())]));
        let turns = [text_turn(), current];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let endpoint = RawEndpointConfig::default();
        let plan = ResponsesEndpoint
            .format_prepared_payload(&request, &endpoint)
            .unwrap();
        let operation = ResponsesEndpoint
            .prepare_ws_operation(
                &request,
                &endpoint,
                &plan,
                &LayeredSegmentStore::default(),
                &Overrides::new(),
            )
            .unwrap();
        (authored, plan, operation)
    }

    #[test]
    fn authored_responses_input_survives_http_continuation() {
        let (authored, plan, _) = authored_responses_input_continuation();
        let body = plan.materialize_standalone().unwrap();
        let continued = crate::transport_http_wire::responses::with_previous_response_id(
            &body,
            "resp_previous",
            false,
            plan.current_turn_boundary(),
        )
        .expect("an authored input array can chain onto the previous response");
        let continued: Value = serde_json::from_slice(&continued.body).unwrap();

        assert_eq!(continued["previous_response_id"], "resp_previous");
        assert_eq!(continued["input"], authored);
    }

    /// The WebSocket dialect lives in `aiperf-engine`, which this crate cannot
    /// depend on; the endpoint half of the contract is that the prepared
    /// operation carries the authored input and a verbatim boundary. The
    /// dialect half (`continuation_keeps_a_verbatim_authored_input`) is pinned
    /// in `aiperf_engine::transport::websocket_wire::dialect`.
    #[test]
    fn authored_responses_input_marks_websocket_operation_verbatim() {
        let (authored, _, operation) = authored_responses_input_continuation();
        let event: Value = serde_json::from_slice(operation.messages()[0].payload()).unwrap();

        assert_eq!(event["type"], "response.create");
        assert_eq!(event["input"], authored);
        assert!(
            operation
                .current_turn_boundary()
                .is_some_and(|boundary| boundary.verbatim_input),
            "an authored input must reach the WebSocket dialect as verbatim"
        );
    }

    #[test]
    fn effective_stream_value_controls_usage_negotiation() {
        let mut turn = text_turn();
        turn.extra_body = Some(Map::from_iter([
            ("stream".to_owned(), Value::Bool(false)),
            ("stream_options".to_owned(), Value::Null),
        ]));
        let endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            ..RawEndpointConfig::default()
        };

        for body in openai_bodies(turn, &endpoint) {
            assert_eq!(body["stream"], false);
            assert!(body["stream_options"].is_null());
        }
    }

    #[test]
    fn truthy_non_boolean_stream_values_still_negotiate_usage() {
        // The oracle gates on `if payload.get("stream"):`, so every truthy JSON
        // value authored through --extra-inputs negotiates `stream_options`, not
        // only the literal `true`.
        let endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            ..RawEndpointConfig::default()
        };

        for authored in [
            json!(1),
            json!(-2),
            json!(0.5),
            json!("yes"),
            json!([0]),
            json!({"any": "object"}),
        ] {
            let mut turn = text_turn();
            turn.extra_body = Some(Map::from_iter([("stream".to_owned(), authored.clone())]));
            for body in openai_bodies(turn, &endpoint) {
                assert_eq!(body["stream"], authored, "authored stream is retained");
                assert_eq!(
                    body["stream_options"],
                    json!({"include_usage": true}),
                    "truthy stream {authored} must negotiate usage"
                );
            }
        }
    }

    #[test]
    fn falsy_non_boolean_stream_values_skip_usage_negotiation() {
        let endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            ..RawEndpointConfig::default()
        };

        for authored in [
            json!(0),
            json!(0.0),
            json!(""),
            json!([]),
            json!({}),
            Value::Null,
        ] {
            let mut turn = text_turn();
            turn.extra_body = Some(Map::from_iter([("stream".to_owned(), authored.clone())]));
            for body in openai_bodies(turn, &endpoint) {
                // `get` rather than indexing so an authored `stream: null`
                // proves the key survived instead of matching a missing key.
                assert_eq!(
                    body.get("stream"),
                    Some(&authored),
                    "authored stream is retained"
                );
                assert!(
                    body.get("stream_options").is_none(),
                    "falsy stream {authored} must not negotiate usage"
                );
            }
        }
    }

    #[test]
    fn null_options_are_initialized_but_truthy_non_objects_are_preserved() {
        let mut endpoint = RawEndpointConfig {
            streaming: true,
            extra: Some(Map::from_iter([("stream_options".to_owned(), Value::Null)])),
            ..RawEndpointConfig::default()
        };

        for body in openai_bodies(text_turn(), &endpoint) {
            assert_eq!(body["stream_options"]["include_usage"], true);
        }

        endpoint.extra = Some(Map::from_iter([(
            "stream_options".to_owned(),
            Value::String("provider-owned".to_owned()),
        )]));
        for body in openai_bodies(text_turn(), &endpoint) {
            assert_eq!(body["stream_options"], "provider-owned");
        }
    }

    fn chat_payload(endpoint: &RawEndpointConfig) -> Value {
        let [chat, _completions] = openai_bodies(text_turn(), endpoint);
        chat
    }

    #[test]
    fn chat_per_chunk_usage_injects_only_when_opted_in() {
        let mut endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: true,
            ..RawEndpointConfig::default()
        };
        let enabled = chat_payload(&endpoint);
        assert_eq!(
            enabled["stream_options"],
            json!({"include_usage": true, "continuous_usage_stats": true})
        );

        endpoint.per_chunk_usage = false;
        let disabled = chat_payload(&endpoint);
        assert_eq!(disabled["stream_options"], json!({"include_usage": true}));
    }

    #[test]
    fn chat_per_chunk_usage_preserves_authored_stream_options() {
        let endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: true,
            extra: Some(Map::from_iter([(
                "stream_options".to_owned(),
                json!({
                    "include_usage": false,
                    "continuous_usage_stats": false,
                    "unrelated": "retained"
                }),
            )])),
            ..RawEndpointConfig::default()
        };
        assert_eq!(
            chat_payload(&endpoint)["stream_options"],
            json!({
                "include_usage": false,
                "continuous_usage_stats": false,
                "unrelated": "retained"
            })
        );
    }

    #[test]
    fn chat_per_chunk_usage_leaves_non_object_stream_options_unchanged() {
        let endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: true,
            extra: Some(Map::from_iter([(
                "stream_options".to_owned(),
                Value::String("authored-invalid-shape".to_owned()),
            )])),
            ..RawEndpointConfig::default()
        };
        assert_eq!(
            chat_payload(&endpoint)["stream_options"],
            "authored-invalid-shape"
        );
    }

    #[test]
    fn responses_continuation_boundaries_share_system_prompt_backing() {
        use std::sync::Arc;

        let endpoint = crate::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &crate::registry::EndpointId::new("responses").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for merged in [false, true] {
            let prompt: Arc<str> = "shared policy ".repeat(1024).into();
            let weak = Arc::downgrade(&prompt);
            let mut turn = text_turn_with("question");
            if merged {
                turn.raw_messages = Some(vec![json!({"role":"system","content":"authored"})]);
            }
            let turns = [turn];
            let plans = [CreditPhase::Profiling, CreditPhase::Warmup].map(|phase| {
                let request = PreparedRequest::new(
                    "gpt-test",
                    &turns,
                    Some(Arc::clone(&prompt)),
                    Some("context"),
                    phase,
                    None,
                    None,
                    None,
                );
                let plan = endpoint.format_payload(&request).unwrap();
                let retained = plan
                    .current_turn_boundary()
                    .unwrap()
                    .historical_system_prompt
                    .as_ref()
                    .unwrap();
                assert_eq!(retained.as_ref(), prompt.as_bytes());
                assert_eq!(retained.as_ptr(), prompt.as_ptr());
                plan
            });
            // Both request views and the upstream owner can disappear while
            // the continuation plans keep the same prompt allocation alive.
            drop(prompt);
            assert!(weak.upgrade().is_some());
            for plan in &plans {
                assert_eq!(
                    plan.current_turn_boundary()
                        .unwrap()
                        .historical_system_prompt
                        .as_deref()
                        .unwrap(),
                    "shared policy ".repeat(1024).as_bytes(),
                );
            }
            drop(plans);
            assert!(weak.upgrade().is_none());
        }
    }

    #[test]
    fn chat_lowered_system_role_hint_merges_nonleading_role_key() {
        let wire = Bytes::from_static(br#"{"content":"trace policy","role":"system"}"#);
        let turns = [Turn {
            role: Some("system".into()),
            lowered: Some(SmallVec::from_vec(vec![wire])),
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            Some("host policy".into()),
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let messages =
            format_chat_message_wires(&request, &turns, SystemPromptListSeparator::JoinSeparator)
                .unwrap();
        assert_eq!(messages.len(), 1);
        let system: Value = serde_json::from_slice(&messages[0]).unwrap();
        assert_eq!(system["role"], "system");
        assert_eq!(system["content"], "host policy\n\ntrace policy");

        let authored = [Turn {
            raw_messages: Some(vec![
                serde_json::from_slice(br#"{"content":"trace policy","role":"system"}"#).unwrap(),
            ]),
            ..Turn::default()
        }];
        let warmup = PreparedRequest::new(
            "gpt-test",
            &authored,
            Some("host policy".into()),
            None,
            CreditPhase::Warmup,
            None,
            None,
            None,
        );
        let messages =
            format_chat_message_wires(&warmup, &authored, SystemPromptListSeparator::JoinSeparator)
                .unwrap();
        assert_eq!(messages.len(), 1);
        let system: Value = serde_json::from_slice(&messages[0]).unwrap();
        // Warmup merges exactly like profiling (`SYSTEM_PROMPT_JOIN_SEP`).
        assert_eq!(system["content"], "host policy\n\ntrace policy");
    }

    /// Assemble Chat messages for the shared
    /// system prefix (P), an authored leading system turn (S), and a user
    /// context message (U) combination matrix, returning role/content pairs.
    fn chat_role_contents(
        phase: CreditPhase,
        system: Option<&str>,
        user_context: Option<&str>,
        leading_system: bool,
    ) -> Vec<(String, String)> {
        let mut turns = Vec::new();
        if leading_system {
            turns.push(Turn {
                raw_messages: Some(vec![json!({"role":"system","content":"authored"})]),
                ..Turn::default()
            });
        }
        turns.push(text_turn_with("question"));
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            system.map(Into::into),
            user_context,
            phase,
            None,
            None,
            None,
        );
        format_chat_message_wires(&request, &turns, SystemPromptListSeparator::JoinSeparator)
            .unwrap()
            .iter()
            .map(|wire| {
                let message: Value = serde_json::from_slice(wire).unwrap();
                (
                    message["role"].as_str().unwrap().to_owned(),
                    message["content"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    }

    fn text_turn_with(text: &str) -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec![text.to_string()])],
            ..Turn::default()
        }
    }

    fn responses_body(turns: &[Turn], system: Option<&str>, context: Option<&str>) -> Value {
        let request = PreparedRequest::new(
            "gpt-test",
            turns,
            system.map(Into::into),
            context,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        serde_json::from_slice(
            &ResponsesEndpoint
                .format_prepared_payload(&request, &RawEndpointConfig::default())
                .unwrap()
                .materialize_standalone()
                .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn responses_merges_the_verbatim_prompt_into_an_authored_leading_system_item() {
        let turns = [
            Turn {
                raw_messages: Some(vec![json!({"role":"system","content":"authored"})]),
                ..Turn::default()
            },
            text_turn_with("question"),
        ];
        let body = responses_body(&turns, Some("prefix"), Some("context"));
        assert_eq!(
            body["input"],
            json!([
                {"role":"system","content":"prefix\n\nauthored"},
                {"type":"message","role":"user","content":"context"},
                {"role":"user","content":"question","type":"message"},
            ]),
            "{body}"
        );
        assert!(body.get("instructions").is_none(), "{body}");
    }

    #[test]
    fn responses_merges_into_list_shaped_authored_system_content_with_input_text_parts() {
        let turns = [Turn {
            raw_messages: Some(vec![json!({
                "role":"system",
                "content":[{"type":"input_text","text":"authored"}]
            })]),
            ..Turn::default()
        }];
        let body = responses_body(&turns, Some("prefix"), None);
        // The leading part carries the join separator so a part-concatenating
        // server reads the same text as the string branch.
        assert_eq!(
            body["input"],
            json!([{"role":"system","content":[
                {"type":"input_text","text":"prefix\n\n"},
                {"type":"input_text","text":"authored"}
            ]}]),
            "{body}"
        );
        assert!(body.get("instructions").is_none(), "{body}");
    }

    #[test]
    fn responses_preserves_dict_shaped_authored_system_content_as_a_leading_part() {
        let turns = [Turn {
            raw_messages: Some(vec![json!({
                "role":"system",
                "content":{"type":"input_text","text":"authored"}
            })]),
            ..Turn::default()
        }];
        let body = responses_body(&turns, Some("prefix"), None);
        assert_eq!(
            body["input"],
            json!([{"role":"system","content":[
                {"type":"input_text","text":"prefix\n\n"},
                {"type":"input_text","text":"authored"}
            ]}]),
            "{body}"
        );
        assert!(body.get("instructions").is_none(), "{body}");
    }

    #[test]
    fn responses_keeps_instructions_without_an_authored_leading_system_item() {
        let turns = [text_turn_with("question")];
        let body = responses_body(&turns, Some("prefix"), None);
        assert_eq!(body["instructions"], "prefix", "{body}");
        assert_eq!(
            body["input"],
            json!([{"role":"user","content":"question","type":"message"}]),
            "{body}"
        );
    }

    #[test]
    fn chat_warmup_merged_system_precedes_user_context() {
        // Oracle `_format_messages` has no phase branch: warmup merges with
        // `SYSTEM_PROMPT_JOIN_SEP` and the merged system message leads.
        assert_eq!(
            chat_role_contents(CreditPhase::Warmup, Some("prefix"), Some("context"), true),
            vec![
                ("system".to_owned(), "prefix\n\nauthored".to_owned()),
                ("user".to_owned(), "context".to_owned()),
                ("user".to_owned(), "question".to_owned()),
            ]
        );
    }

    #[test]
    fn chat_profiling_merged_system_precedes_user_context() {
        // The contract pinned at the oracle @ 62510dc2b stays
        // intact for profiling: the merged leading system message precedes
        // any user-context message.
        assert_eq!(
            chat_role_contents(
                CreditPhase::Profiling,
                Some("prefix"),
                Some("context"),
                true,
            ),
            vec![
                ("system".to_owned(), "prefix\n\nauthored".to_owned()),
                ("user".to_owned(), "context".to_owned()),
                ("user".to_owned(), "question".to_owned()),
            ]
        );
    }

    #[test]
    fn chat_warmup_prefix_conditions_absent_match_oracle() {
        // Each condition independently absent, both phases, which behave
        // identically.
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            // No user context: the merged system leads.
            let merged = "prefix\n\nauthored";
            assert_eq!(
                chat_role_contents(phase, Some("prefix"), None, true),
                vec![
                    ("system".to_owned(), merged.to_owned()),
                    ("user".to_owned(), "question".to_owned()),
                ],
                "{phase:?} P+S"
            );
            // No authored leading system: the standalone prefix leads.
            assert_eq!(
                chat_role_contents(phase, Some("prefix"), Some("context"), false),
                vec![
                    ("system".to_owned(), "prefix".to_owned()),
                    ("user".to_owned(), "context".to_owned()),
                    ("user".to_owned(), "question".to_owned()),
                ],
                "{phase:?} P+U"
            );
            // No shared prefix: user context precedes the authored system.
            assert_eq!(
                chat_role_contents(phase, None, Some("context"), true),
                vec![
                    ("user".to_owned(), "context".to_owned()),
                    ("system".to_owned(), "authored".to_owned()),
                    ("user".to_owned(), "question".to_owned()),
                ],
                "{phase:?} S+U"
            );
        }
    }

    /// Assemble Chat messages for a shared system prefix merged into an authored
    /// leading system message whose `content` has the given shape, returning the
    /// merged message's `content`.
    fn chat_merged_system_content(phase: CreditPhase, content: Value) -> Value {
        chat_merged_system_content_with(phase, content, SystemPromptListSeparator::JoinSeparator)
    }

    fn chat_merged_system_content_with(
        phase: CreditPhase,
        content: Value,
        separator: SystemPromptListSeparator,
    ) -> Value {
        let turns = [Turn {
            raw_messages: Some(vec![json!({"role":"system","content":content})]),
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            Some("prefix".into()),
            None,
            phase,
            None,
            None,
            None,
        );
        let messages = format_chat_message_wires(&request, &turns, separator).unwrap();
        assert_eq!(messages.len(), 1);
        let message: Value = serde_json::from_slice(&messages[0]).unwrap();
        assert_eq!(message["role"], "system");
        message["content"].clone()
    }

    #[test]
    fn chat_list_shaped_system_merge_separator_is_phase_independent() {
        // Upstream `_prepend_system_text` appends `SYSTEM_PROMPT_JOIN_SEP` to
        // the leading part so a server that concatenates content parts reads
        // the same text as the string branch, in every phase.
        let authored = json!([
            {"type":"text","text":"authored"},
            {"type":"image_url","image_url":{"url":"http://example/a.png"}},
        ]);
        for (phase, leading) in [
            (CreditPhase::Profiling, "prefix\n\n"),
            (CreditPhase::Warmup, "prefix\n\n"),
        ] {
            assert_eq!(
                chat_merged_system_content(phase, authored.clone()),
                json!([
                    {"type":"text","text":leading},
                    authored[0].clone(),
                    authored[1].clone(),
                ]),
                "{phase:?}"
            );
        }
    }

    #[test]
    fn chat_list_shaped_system_merge_without_separator_follows_the_aa_fork() {
        // The AA fork's `_prepend_system_text` inserts the prompt as its own
        // part with no separator (AgentPerf v2); string content still joins
        // with `SYSTEM_PROMPT_JOIN_SEP`.
        let authored = json!([{"type":"text","text":"authored"}]);
        for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
            assert_eq!(
                chat_merged_system_content_with(
                    phase,
                    authored.clone(),
                    SystemPromptListSeparator::None
                ),
                json!([
                    {"type":"text","text":"prefix"},
                    {"type":"text","text":"authored"},
                ]),
                "{phase:?}"
            );
            assert_eq!(
                chat_merged_system_content_with(
                    phase,
                    json!("authored"),
                    SystemPromptListSeparator::None
                ),
                json!("prefix\n\nauthored"),
                "{phase:?}"
            );
        }
    }

    #[test]
    fn chat_single_part_object_system_merge_is_a_one_part_list() {
        // The oracle treats a dict `content` as a one-part list rather than
        // dropping the authored part, in every phase.
        for (phase, leading) in [
            (CreditPhase::Profiling, "prefix\n\n"),
            (CreditPhase::Warmup, "prefix\n\n"),
        ] {
            assert_eq!(
                chat_merged_system_content(phase, json!({"type":"text","text":"authored"}),),
                json!([
                    {"type":"text","text":leading},
                    {"type":"text","text":"authored"},
                ]),
                "{phase:?}"
            );
        }
    }

    #[test]
    fn chat_unsupported_system_content_shape_is_replaced_by_the_prompt() {
        // A shape the schema does not allow cannot be preserved; the prompt
        // replaces it, matching the oracle's drop-and-warn branch in both phases.
        for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
            for content in [json!(7), json!(true), Value::Null] {
                assert_eq!(
                    chat_merged_system_content(phase, content.clone()),
                    json!("prefix"),
                    "{phase:?} {content}"
                );
            }
        }
    }

    #[test]
    fn lowered_wire_matches_rendered_dispatch_wire_text_only() {
        let turn = text_turn();
        let lowerer = ShapeLowerer::for_descriptor_id("chat").unwrap();
        let wires = lowerer.lower_turn(&turn).unwrap();
        assert_eq!(wires.len(), 1);
        let expected = Bytes::from(
            serde_json::to_vec(&render_turn_message(&turn, PartShape::Chat).unwrap()).unwrap(),
        );
        assert_eq!(wires[0], expected);
    }

    #[test]
    fn lowered_wire_matches_rendered_dispatch_wire_multimodal() {
        let turn = multimodal_turn("http://example/a.png");
        let lowerer = ShapeLowerer::for_descriptor_id("chat").unwrap();
        let wires = lowerer.lower_turn(&turn).unwrap();
        let expected = Bytes::from(
            serde_json::to_vec(&render_turn_message(&turn, PartShape::Chat).unwrap()).unwrap(),
        );
        assert_eq!(wires[0], expected);
    }

    #[test]
    fn lowered_wire_matches_rendered_dispatch_wire_responses() {
        let turn = text_turn();
        let lowerer = ShapeLowerer::for_descriptor_id("responses").unwrap();
        let wires = lowerer.lower_turn(&turn).unwrap();
        let mut expected_value = render_turn_message(&turn, PartShape::Responses).unwrap();
        if let Value::Object(obj) = &mut expected_value {
            obj.insert("type".into(), Value::String("message".into()));
        }
        assert_eq!(
            wires[0],
            Bytes::from(serde_json::to_vec(&expected_value).unwrap())
        );
        assert!(
            std::str::from_utf8(&wires[0])
                .unwrap()
                .contains(r#""type":"message""#)
        );
    }

    #[test]
    fn lower_turn_is_empty_agrees_with_lower_turn_for_every_shape() {
        // The delta pass asks only whether lowering yields a wire and then
        // discards it. The shape probe must answer exactly what rendering and
        // serializing answers, or a conversation would silently change which
        // pass formats it. `lower_turn_is_empty_fast` is compared directly
        // against `lower_turn`, so the test cannot be made vacuous by a
        // diagnostic selecting a different probe.
        let cases = [
            None,
            Some(Vec::new()),
            Some(vec![json!({"role":"user","content":"hi"})]),
            Some(vec![json!({"type":"reasoning"})]),
            Some(vec![json!({"type":"web_search_call"})]),
            Some(vec![
                json!({"type":"reasoning"}),
                json!({"role":"assistant","content":"hi"}),
            ]),
            Some(vec![
                json!({"role":"assistant","content":"hi"}),
                json!({"type":"reasoning"}),
            ]),
        ];
        for shape in [PartShape::Chat, PartShape::Messages, PartShape::Responses] {
            for (index, raw_messages) in cases.iter().enumerate() {
                let mut turn = text_turn();
                turn.raw_messages = raw_messages.clone();
                let expected = ShapeLowerer { shape }
                    .lower_turn(&turn)
                    .map(|wires| wires.is_empty())
                    .unwrap_or(false);
                assert_eq!(
                    lower_turn_is_empty_fast(shape, &turn),
                    expected,
                    "{shape:?} case {index}"
                );
            }
        }
    }

    #[test]
    fn same_text_different_media_lowers_to_distinct_wires() {
        let lowerer = ShapeLowerer::for_descriptor_id("chat").unwrap();
        let a = lowerer
            .lower_turn(&multimodal_turn("http://example/a.png"))
            .unwrap();
        let b = lowerer
            .lower_turn(&multimodal_turn("http://example/b.png"))
            .unwrap();
        assert_ne!(a[0], b[0]);
    }

    #[test]
    fn non_message_array_dialects_have_no_lowerer() {
        assert!(ShapeLowerer::for_descriptor_id("embeddings").is_none());
        assert!(ShapeLowerer::for_descriptor_id("completions").is_none());
    }

    #[test]
    fn responses_websocket_lowering_emits_one_handle_free_create_event() {
        let turns = [text_turn()];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();

        let body = ResponsesEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();
        let operation = ResponsesEndpoint
            .prepare_ws_operation(
                &request,
                &RawEndpointConfig::default(),
                &body,
                &store,
                &Overrides::new(),
            )
            .unwrap();

        assert_eq!(operation.messages().len(), 1);
        let message = &operation.messages()[0];
        assert_eq!(message.role(), PreparedWsMessageRole::MeasuredInput);
        assert_eq!(message.opcode(), PreparedWsOpcode::Text);
        let event: Value = serde_json::from_slice(message.payload()).unwrap();
        assert_eq!(event["type"], "response.create");
        assert_eq!(event["model"], "gpt-test");
        assert!(event["input"].is_array());
        let fallback: Value = serde_json::from_slice(
            operation
                .http_sse_fallback_body()
                .expect("Responses prepares its equivalent HTTP/SSE body"),
        )
        .unwrap();
        assert!(fallback.get("type").is_none());
        assert_eq!(fallback["model"], "gpt-test");
        assert_eq!(fallback["stream"], true);
    }

    #[test]
    fn responses_websocket_lowering_rejects_a_wire_backed_event_type() {
        let turns = [text_turn()];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();
        let endpoint = RawEndpointConfig {
            extra: Some(Map::from_iter([(
                "type".to_owned(),
                json!([{"value": "authored.type"}]),
            )])),
            ..RawEndpointConfig::default()
        };
        let body = ResponsesEndpoint
            .format_prepared_payload(&request, &endpoint)
            .unwrap();

        let error = ResponsesEndpoint
            .prepare_ws_operation(&request, &endpoint, &body, &store, &Overrides::new())
            .unwrap_err();

        assert!(error.to_string().contains("reserved WebSocket event field"));
    }

    #[test]
    fn realtime_text_lowering_uses_conversation_item_without_empty_audio_commit() {
        let turns = [text_turn()];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();
        let body = RealtimeEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();
        let operation = RealtimeEndpoint
            .prepare_ws_operation(
                &request,
                &RawEndpointConfig::default(),
                &body,
                &store,
                &Overrides::new(),
            )
            .unwrap();
        assert_eq!(operation.messages().len(), 2);
        assert!(!operation.requires_affinity_state());
        let input: Value = serde_json::from_slice(operation.messages()[0].payload()).unwrap();
        assert_eq!(input["type"], "conversation.item.create");
        assert_eq!(input["item"]["type"], "message");
        assert_eq!(input["item"]["role"], "user");
        assert_eq!(input["item"]["content"][0]["type"], "input_text");
        assert_eq!(
            operation.messages()[0].role(),
            PreparedWsMessageRole::MeasuredInput
        );
        let response: Value = serde_json::from_slice(operation.messages()[1].payload()).unwrap();
        assert_eq!(response["type"], "response.create");
        assert_eq!(response["response"]["modalities"], json!(["text", "audio"]));
        assert_eq!(
            operation.messages()[1].role(),
            PreparedWsMessageRole::Control
        );
        assert!(operation.http_sse_fallback_body().is_none());
    }

    #[test]
    fn empty_audio_data_uri_subtype_defaults_to_wav() {
        for shape in [PartShape::Chat, PartShape::Responses] {
            for content in ["data:audio/;base64,AQID", "data:audio/,AQID"] {
                assert_eq!(
                    render_audio_part(content, shape).unwrap(),
                    json!({"type":"input_audio","input_audio":{"data":"AQID","format":"wav"}})
                );
            }
        }
        assert_eq!(
            render_audio_part(",AQID", PartShape::Chat).unwrap(),
            json!({"type":"input_audio","input_audio":{"data":"AQID","format":""}})
        );
    }

    #[test]
    fn realtime_audio_lowering_validates_and_appends_audio_before_commit() {
        let mut turn = text_turn();
        turn.texts.clear();
        turn.audios = vec![Media::new(vec!["data:audio/wav;base64,AAE=".to_owned()])];
        let turns = [turn];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();
        let body = RealtimeEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();
        let operation = RealtimeEndpoint
            .prepare_ws_operation(
                &request,
                &RawEndpointConfig::default(),
                &body,
                &store,
                &Overrides::new(),
            )
            .unwrap();

        assert_eq!(operation.messages().len(), 3);
        let append: Value = serde_json::from_slice(operation.messages()[0].payload()).unwrap();
        assert_eq!(append["type"], "input_audio_buffer.append");
        assert_eq!(append["audio"], "AAE=");
        let commit: Value = serde_json::from_slice(operation.messages()[1].payload()).unwrap();
        assert_eq!(commit["type"], "input_audio_buffer.commit");
        let response: Value = serde_json::from_slice(operation.messages()[2].payload()).unwrap();
        assert_eq!(response["type"], "response.create");
    }

    #[test]
    fn realtime_audio_lowering_rejects_invalid_base64() {
        let mut turn = text_turn();
        turn.texts.clear();
        turn.audios = vec![Media::new(vec!["data:audio/wav;base64,%%%".to_owned()])];
        let turns = [turn];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();
        let body = RealtimeEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();

        let error = RealtimeEndpoint
            .prepare_ws_operation(
                &request,
                &RawEndpointConfig::default(),
                &body,
                &store,
                &Overrides::new(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("valid base64"));
    }

    #[test]
    fn realtime_mixed_text_and_audio_turn_fails_closed() {
        let mut turn = text_turn();
        turn.audios = vec![Media::new(vec!["data:audio/wav;base64,AAE=".to_owned()])];
        let turns = [turn];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();
        let body = RealtimeEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();

        let error = RealtimeEndpoint
            .prepare_ws_operation(
                &request,
                &RawEndpointConfig::default(),
                &body,
                &store,
                &Overrides::new(),
            )
            .expect_err("mixed media ordering must fail closed");

        assert!(error.to_string().contains("mixed text and audio"));
    }

    #[test]
    fn realtime_history_sends_only_current_client_input_and_keeps_its_audio_commit_order() {
        let mut historical_user = text_turn();
        historical_user.texts.clear();
        historical_user.audios = vec![Media::new(vec!["data:audio/wav;base64,AAE=".to_owned()])];
        let assistant = Turn {
            role: Some("assistant".into()),
            texts: vec![Media::new(vec!["prior answer".to_owned()])],
            ..Turn::default()
        };
        let mut current_user = text_turn();
        current_user.texts.clear();
        current_user.audios = vec![Media::new(vec!["data:audio/wav;base64,AgM=".to_owned()])];
        let turns = [historical_user, assistant, current_user];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let store = LayeredSegmentStore::default();
        let body = RealtimeEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();

        let operation = RealtimeEndpoint
            .prepare_ws_operation(
                &request,
                &RawEndpointConfig::default(),
                &body,
                &store,
                &Overrides::new(),
            )
            .unwrap();
        let events = operation
            .messages()
            .iter()
            .map(|message| serde_json::from_slice::<Value>(message.payload()).unwrap())
            .collect::<Vec<_>>();

        assert!(operation.requires_affinity_state());
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "input_audio_buffer.append");
        assert_eq!(events[0]["audio"], "AgM=");
        assert_eq!(events[1]["type"], "input_audio_buffer.commit");
        assert_eq!(events[2]["type"], "response.create");
        assert!(
            events
                .iter()
                .all(|event| event["item"]["role"] != "assistant")
        );
    }

    #[test]
    fn realtime_audio_delta_decodes_to_audio_response_data() {
        let parsed = RealtimeEndpoint
            .parse_response(&ServerResponse::from_json(
                7,
                json!({"type":"response.output_audio.delta","delta":"AAE="}),
            ))
            .unwrap()
            .unwrap();
        let Some(ResponseData::Audio(audio)) = parsed.data else {
            panic!("expected Realtime audio response");
        };
        assert_eq!(audio.audio_bytes, vec![0, 1]);
        assert_eq!(audio.sample_rate_hz, 24_000);
        assert_eq!(audio.encoding, "pcm16");
    }

    #[test]
    fn websocket_dialects_register_closed_transport_capabilities() {
        let responses = ResponsesEndpoint
            .websocket_capabilities()
            .expect("Responses registers websocket capabilities");
        assert_eq!(responses.dialect, WebSocketDialect::Responses);
        assert_eq!(
            responses.connection_model,
            WebSocketConnectionModel::TurnSerialized
        );
        assert!(responses.supports_full_history_replay);
        assert!(responses.supports_http_sse_fallback);
        assert!(responses.has_affinity_state);

        let realtime = RealtimeEndpoint
            .websocket_capabilities()
            .expect("Realtime registers websocket capabilities");
        assert_eq!(realtime.dialect, WebSocketDialect::Realtime);
        assert_eq!(realtime.connection_model, WebSocketConnectionModel::Duplex);
        assert!(realtime.has_affinity_state);
        assert!(!realtime.supports_full_history_replay);
        assert!(!realtime.supports_http_sse_fallback);
    }

    /// The two halves of "this dialect splices lowered wires" must agree for
    /// every registered endpoint: the load-time predicate that *produces* the
    /// wires ([`ShapeLowerer`]) and the dispatch-time capability that consumes
    /// them. A dialect that lowers but does not declare it would re-resolve
    /// content the formatter discards; one that declares it but never lowers
    /// would skip resolving content it still needs.
    ///
    /// This also forces a new dialect to register on both sides: one
    /// that adds itself to one side alone fails here rather than silently
    /// falling out of an enumeration in another module.
    #[test]
    fn lowerable_dialects_declare_that_they_splice_lowered_wires() {
        let registry = crate::endpoints::EndpointRegistry::builtin().unwrap();
        let mut lowerable = Vec::new();
        for id in registry.canonical_ids() {
            // A dialect that cannot bind without authored configuration (the
            // template endpoint needs one) is not a message-array shape and has
            // no lowerer either way.
            let Ok(prepared) = registry.prepare(id, crate::endpoints::RawEndpointConfig::default())
            else {
                continue;
            };
            let descriptor_id = prepared.descriptor().id;
            let lowers = ShapeLowerer::for_descriptor_id(descriptor_id).is_some();
            assert_eq!(
                lowers,
                prepared.splices_lowered_wires(),
                "endpoint {descriptor_id} disagrees with its lowerer"
            );
            if lowers {
                lowerable.push(descriptor_id);
            }
        }
        lowerable.sort_unstable();
        assert_eq!(
            lowerable,
            [
                "chat",
                "chat_embeddings",
                "kserve_chat",
                "messages",
                "nvext_token_data",
                "realtime",
                "responses"
            ]
        );
        // Rendering every turn is a different capability: it composes its own
        // message parts and must never be treated as splicing lowered wires.
        let id = "ollama_chat";
        let prepared = registry
            .prepare(
                &crate::endpoints::registry::EndpointId::new(id).unwrap(),
                crate::endpoints::RawEndpointConfig::default(),
            )
            .unwrap();
        assert!(prepared.renders_all_turns(), "{id} renders all turns");
        assert!(
            !prepared.splices_lowered_wires(),
            "{id} must not splice lowered wires"
        );
    }

    #[test]
    fn reply_constructors_lower_to_value_dispatch_wire_all_shapes() {
        let text_reply = Turn {
            role: Some("assistant".into()),
            texts: vec![Media::new(vec!["live answer".to_string()])],
            ..Turn::default()
        };
        let raw_reply = Turn {
            raw_messages: Some(vec![json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "why", "signature": "sig"},
                    {"type": "text", "text": "answer"},
                    // A replay-unsafe Responses item, to exercise the shared filter.
                    {"type": "reasoning", "id": "r-1"}
                ]
            })]),
            ..Turn::default()
        };
        for (id, shape) in [
            ("chat", PartShape::Chat),
            ("kserve_chat", PartShape::Chat),
            ("realtime", PartShape::Responses),
            ("responses", PartShape::Responses),
            ("messages", PartShape::Messages),
        ] {
            let lowerer = ShapeLowerer::for_descriptor_id(id).unwrap();
            for reply in [&text_reply, &raw_reply] {
                assert!(reply.lowered.is_none());
                let value_path = serialize_rendered_messages(
                    rendered_turn_messages(std::slice::from_ref(reply), shape).unwrap(),
                )
                .unwrap();
                let lowered = lowerer.lower_turn(reply).unwrap();
                assert_eq!(lowered, value_path, "shape {id} reply wire diverged");
            }
        }
    }
}

#[cfg(test)]
mod token_id_tests {
    use super::*;

    fn parse_chat(body: Value) -> Option<ParsedResponse> {
        ChatEndpoint
            .parse_response(&ServerResponse::from_json(1, body))
            .expect("chat parse succeeds")
    }

    fn parse_completions(body: Value) -> Option<ParsedResponse> {
        CompletionsEndpoint
            .parse_response(&ServerResponse::from_json(1, body))
            .expect("completions parse succeeds")
    }

    #[test]
    fn chat_chunk_carries_delta_and_prompt_token_ids() {
        let parsed = parse_chat(json!({
            "object": "chat.completion.chunk",
            "prompt_token_ids": [9, 10],
            "choices": [{"index": 0, "delta": {"content": "hi"}, "token_ids": [1, 2]}],
        }))
        .expect("data-bearing chunk parses");
        assert_eq!(
            parsed.data,
            Some(ResponseData::Text {
                text: "hi".to_string()
            })
        );
        assert_eq!(parsed.output_token_ids, Some(vec![1, 2]));
        assert_eq!(parsed.prompt_token_ids, Some(vec![9, 10]));
    }

    /// vLLM emits control-token chunks whose `delta` is empty but which still
    /// carry `token_ids`. Dropping them loses generated tokens outright.
    #[test]
    fn chat_chunk_with_empty_delta_still_yields_token_ids() {
        let parsed = parse_chat(json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "token_ids": [7]}],
        }))
        .expect("token-id-only chunk is retained");
        assert_eq!(parsed.data, None);
        assert_eq!(parsed.output_token_ids, Some(vec![7]));
    }

    #[test]
    fn malformed_token_ids_are_dropped_without_dropping_the_response() {
        for token_ids in [
            json!([1, "x"]),
            json!([1, -1]),
            json!([1, 4294967296u64]),
            json!("nope"),
        ] {
            let parsed = parse_chat(json!({
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "token_ids": token_ids}],
            }))
            .expect("text survives malformed token ids");
            assert_eq!(
                parsed.data,
                Some(ResponseData::Text {
                    text: "hi".to_string()
                })
            );
            assert_eq!(parsed.output_token_ids, None);
        }
    }

    /// The role-only opener is the only chat frame carrying top-level
    /// `prompt_token_ids`, and it has neither content nor `token_ids`.
    #[test]
    fn chat_role_only_opener_retains_prompt_token_ids() {
        let parsed = parse_chat(json!({
            "object": "chat.completion.chunk",
            "prompt_token_ids": [11, 12],
            "choices": [{"index": 0, "delta": {"role": "assistant"}}],
        }))
        .expect("the opener is retained for its prompt token IDs");
        assert_eq!(parsed.data, None);
        assert_eq!(parsed.output_token_ids, None);
        assert_eq!(parsed.prompt_token_ids, Some(vec![11, 12]));
    }

    #[test]
    fn absent_token_ids_yield_none() {
        let parsed = parse_chat(json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "hi"}}],
        }))
        .expect("chunk parses");
        assert_eq!(parsed.output_token_ids, None);
        assert_eq!(parsed.prompt_token_ids, None);
    }

    /// The completions dialect puts `prompt_token_ids` on the choice, while the
    /// chat dialect puts it at the top level.
    #[test]
    fn completions_reads_both_token_id_lists_off_the_choice() {
        let parsed = parse_completions(json!({
            "object": "text_completion",
            "choices": [{"index": 0, "text": "hi", "token_ids": [1], "prompt_token_ids": [7]}],
        }))
        .expect("completion parses");
        assert_eq!(parsed.output_token_ids, Some(vec![1]));
        assert_eq!(parsed.prompt_token_ids, Some(vec![7]));
    }

    #[test]
    fn completions_choice_with_no_text_still_yields_token_ids() {
        let parsed = parse_completions(json!({
            "object": "text_completion",
            "choices": [{"index": 0, "text": "", "token_ids": [3]}],
        }))
        .expect("token-id-only completion chunk is retained");
        assert_eq!(parsed.data, None);
        assert_eq!(parsed.output_token_ids, Some(vec![3]));
    }
}

#[cfg(test)]
mod auth_header_tests {
    use super::*;
    use crate::model::exchange::endpoint::EndpointAuthType;

    #[test]
    fn out_of_band_headers_suppress_api_key_when_explicit_auth_is_configured() {
        let config = RawEndpointConfig {
            api_key: Some("sk-suppressed".to_string()),
            auth_type: Some(EndpointAuthType::Sigv4),
            headers: crate::model::exchange::headers::HeaderList::from([(
                "x-gateway-route".to_string(),
                "kept".to_string(),
            )]),
            ..RawEndpointConfig::default()
        };

        let headers = auth_headers_for_endpoint("chat", &config);

        assert!(
            !headers.contains_key("Authorization"),
            "control-plane requests sign with the explicit mechanism only: {headers:?}"
        );
        assert_eq!(
            headers.get("x-gateway-route").map(String::as_str),
            Some("kept"),
            "suppression must not drop authored custom headers"
        );
    }

    #[test]
    fn out_of_band_headers_keep_bearer_without_explicit_auth() {
        let config = RawEndpointConfig {
            api_key: Some("sk-applied".to_string()),
            ..RawEndpointConfig::default()
        };

        assert_eq!(
            auth_headers_for_endpoint("chat", &config)
                .get("Authorization")
                .map(String::as_str),
            Some("Bearer sk-applied")
        );
    }
}
