// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral endpoint contract.

use crate::model::exchange::headers::HeaderList;

use serde_json::{Map, Value};

use crate::endpoints::config::{EndpointConfig, RawEndpointConfig};
use crate::endpoints::extraction::{PartTypes, extract_inputs};
use crate::endpoints::metadata::EndpointDescriptor;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, Media, ParsedResponse, RequestInfo,
    RequestRecord, ResponseData, ServerResponse, Turn,
};
use crate::endpoints::registry::{PreparedRequest, ReadinessPolicy};
use crate::segment_store::body_plan::BodyPlan;

pub(crate) fn prepared_single_turn<'a>(
    request: &'a PreparedRequest<'_>,
    message: &str,
) -> EndpointResult<&'a crate::endpoints::Turn> {
    if request.turns().len() == 1 {
        Ok(&request.turns()[0])
    } else {
        Err(EndpointError::InvalidRequest(message.into()))
    }
}

/// The request's last (active) turn, or `message` as an invalid-request error
/// when there is none.
pub(crate) fn prepared_require_last_turn<'a>(
    request: &'a PreparedRequest<'_>,
    message: &str,
) -> EndpointResult<&'a crate::endpoints::Turn> {
    request
        .turns()
        .last()
        .ok_or_else(|| EndpointError::InvalidRequest(message.into()))
}

/// The map of a `json!({ ... })` object literal.
#[expect(
    clippy::unreachable,
    reason = "invariant: callers pass only `json!({ ... })` object literals, which always \
              build a Value::Object"
)]
pub(crate) fn object_literal(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => unreachable!("json! object literal builds an object"),
    }
}

/// The model name a dispatch sends, given an optional turn override.
///
/// A turn model overrides the endpoint's primary model, but only when it is
/// nonempty. The oracle resolves `turn.model or primary_model_name`, so an
/// authored empty-string override is falsy and the primary model is sent
/// instead; the same rule applies to every dialect that honors a turn-model
/// override.
pub(crate) fn effective_model<'a>(
    override_model: Option<&'a str>,
    primary_model_name: &'a str,
) -> &'a str {
    override_model
        .filter(|model| !model.is_empty())
        .unwrap_or(primary_model_name)
}

/// [`effective_model`] for one prepared turn, owned for payload assembly.
pub(crate) fn prepared_effective_model(
    request: &PreparedRequest<'_>,
    turn: &crate::endpoints::Turn,
) -> String {
    effective_model(turn.model.as_deref(), request.primary_model_name()).to_string()
}

pub(crate) fn first_text(turn: &crate::endpoints::Turn) -> Option<&str> {
    turn.texts
        .first()
        .and_then(|text| text.contents.first())
        .map(String::as_str)
}

/// Whether a turn carries a `max_tokens` the embeddings dialects must report.
///
/// Neither embeddings wire format has the field, so the oracle's
/// `EmbeddingsEndpoint._validate_and_get_turn`
/// (`openai_embeddings.py:61-62` at the pinned revision)
/// logs it as unsupported and drops it; `NIMEmbeddingsEndpoint` inherits that
/// check. The oracle's guard is `if turn.max_tokens:` over `int | None`, so
/// Python truthiness makes an absent value and a zero value equally silent.
pub(crate) fn has_unsupported_embeddings_max_tokens(turn: &crate::endpoints::Turn) -> bool {
    turn.max_tokens.is_some_and(|max_tokens| max_tokens != 0)
}

pub(crate) fn merge_prepared_endpoint_and_turn_extra(
    payload: &mut Map<String, Value>,
    request: &PreparedRequest<'_>,
    config: &RawEndpointConfig,
) {
    merge_extra(payload, config.extra.as_ref());
    merge_extra(
        payload,
        request
            .turns()
            .last()
            .and_then(|turn| turn.extra_body.as_ref()),
    );
}

pub(crate) fn append_string(value: Option<&Value>, output: &mut Vec<String>) {
    if let Some(value) = value.and_then(Value::as_str) {
        output.push(value.to_string());
    }
}

pub(crate) fn append_string_list(value: Option<&Value>, output: &mut Vec<String>) {
    if let Some(values) = value.and_then(Value::as_array) {
        output.extend(
            values
                .iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string),
        );
    }
}

pub(crate) fn append_object_texts(value: Option<&Value>, output: &mut Vec<String>) {
    if let Some(values) = value.and_then(Value::as_array) {
        output.extend(values.iter().filter_map(|value| {
            value
                .as_object()
                .and_then(|object| object.get("text"))
                .and_then(Value::as_str)
                .map(ToString::to_string)
        }));
    }
}

pub(crate) fn apply_bearer_auth_header(headers: &mut HeaderList, api_key: &str) {
    headers.insert("Authorization".to_string(), format!("Bearer {api_key}"));
}

/// Whether an `api_key`-derived credential header applies for one config.
///
/// An explicit auth mechanism owns request credentialing: SigV4 signs the
/// `Authorization` header itself and the signer rejects a pre-existing one,
/// so an authored API key must not preempt it on any request path
/// (inference, readiness, or control). Mirrors the upstream rule
/// `key_auth = bool(api_key) and not auth_type`.
pub(crate) fn key_auth_applies(config: &RawEndpointConfig) -> bool {
    config.auth_type.is_none()
}

/// Compose the endpoint's request headers: authored headers plus the
/// credential source. URL userinfo — including the fully empty `:@` marker
/// the url crate's parser discards — is validated here: the userinfo
/// must derive cleanly under the oracle's rules and must not be combined with
/// an authored `Authorization` header or an `api_key`, a fail-closed conflict
/// raised before any request bytes leave the client, exactly the
/// oracle's `ValueError: Cannot combine AUTHORIZATION header with AUTH argument
/// or credentials encoded in URL`. The Basic `Authorization` header itself is
/// derived per request URL by the endpoint binding
/// (`url_authorization` — the oracle's per-request `strip_auth_from_url`
/// semantics), never stored on this shared header set, so credentials on one
/// URL can never leak to another URL of the same endpoint. An explicit auth
/// mechanism (SigV4) owns credentialing itself — including its own userinfo
/// refusal — so URL derivation is skipped there.
pub(crate) fn bearer_headers(config: &RawEndpointConfig) -> EndpointResult<HeaderList> {
    let bearer_applies =
        key_auth_applies(config) && config.api_key.as_ref().is_some_and(|key| !key.is_empty());
    let mut headers = config.headers.clone();
    if key_auth_applies(config) {
        crate::endpoints::url_auth::validate_url_credentials(
            &headers,
            &config.urls,
            bearer_applies,
        )?;
    }
    if let Some(api_key) = config.api_key.as_ref().filter(|_| bearer_applies) {
        apply_bearer_auth_header(&mut headers, api_key);
    }
    Ok(headers)
}

/// Extract embeddings from a bare root-level `embeddings`/`embedding` field.
///
/// `Ok(None)` means neither field carries an embeddings shape. `Err` means the
/// field is batch-shaped and a member is not a non-empty numeric vector.
///
/// "Batch-shaped" is the oracle's own signal: the first member is an array.
/// A value with any other first member falls through untouched, exactly as the
/// oracle skips the field.
///
/// A batch member is never dropped: reporting the surviving members would
/// describe a batch the server never sent, and the pinned oracle instead
/// returns the whole list verbatim, including members the typed
/// [`EmbeddingVector`](crate::model::exchange::endpoint_models::EmbeddingVector)
/// contract cannot represent. Neither outcome is truthful, so the response is
/// refused.
pub(crate) fn try_extract_embeddings(
    obj: &Map<String, Value>,
) -> EndpointResult<Option<Vec<Vec<f64>>>> {
    for field in ["embeddings", "embedding"] {
        let Some(value) = obj.get(field) else {
            continue;
        };
        if let Some(numbers) = number_array(value) {
            return Ok(Some(vec![numbers]));
        }
        if let Some(arrays) = value.as_array() {
            if !arrays.first().is_some_and(Value::is_array) {
                continue;
            }
            let mut embeddings = Vec::with_capacity(arrays.len());
            for (index, member) in arrays.iter().enumerate() {
                let Some(vector) = number_array(member) else {
                    return Err(EndpointError::InvalidResponse(format!(
                        "embedding response contains an invalid vector representation at {field}[{index}]"
                    )));
                };
                embeddings.push(vector);
            }
            return Ok(Some(embeddings));
        }
    }
    Ok(None)
}

pub(crate) fn number_array(value: &Value) -> Option<Vec<f64>> {
    let array = value.as_array()?;
    if array.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(array.len());
    for item in array {
        out.push(item.as_f64()?);
    }
    Some(out)
}

pub(crate) fn build_plain_assistant_turn<E: Endpoint + ?Sized>(
    endpoint: &E,
    record: &RequestRecord,
) -> EndpointResult<Option<Turn>> {
    let mut answer_texts = Vec::new();
    let mut reasoning_texts = Vec::new();
    for parsed in endpoint.extract_response_data(record)? {
        let Some(data) = parsed.data else {
            continue;
        };
        match data {
            ResponseData::Reasoning { content, reasoning } => {
                if let Some(content) = content {
                    answer_texts.push(content);
                }
                if !reasoning.is_empty() {
                    reasoning_texts.push(reasoning);
                }
            }
            other => {
                let text = other.get_text();
                if !text.is_empty() {
                    answer_texts.push(text);
                }
            }
        }
    }
    // The oracle decides once per reply, not per parsed response
    // (`base_endpoint.py::_build_assistant_turn_from_parsed` at a56e9873:
    // `"".join(answer_texts) or "".join(reasoning_texts)`). A streamed reply
    // splits reasoning and answer across chunks, so folding them into one
    // accumulator in arrival order replays the thinking glued to the answer
    // ("THINKANSWER" instead of "ANSWER") into the next turn's history.
    let answer = answer_texts.concat();
    let text = if answer.is_empty() {
        reasoning_texts.concat()
    } else {
        answer
    };
    Ok((!text.is_empty()).then_some(Turn {
        role: Some("assistant".into()),
        texts: vec![Media::new(vec![text])],
        ..Turn::default()
    }))
}

pub(crate) fn merge_extra(payload: &mut Map<String, Value>, extra: Option<&Map<String, Value>>) {
    if let Some(extra) = extra {
        for (key, value) in extra {
            payload.insert(key.clone(), value.clone());
        }
    }
}

pub trait Endpoint: std::fmt::Debug + Send + Sync {
    /// Return the canonical open-ID descriptor registered with the runner.
    fn descriptor(&self) -> &'static EndpointDescriptor;
    /// Build a request-body plan the shared materializer splices into wire bytes.
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan>;
    /// Lower a canonical agent envelope into this provider's request dialect.
    /// Chat keeps its byte-native path; other dialects override this hook.
    fn format_agent_payload(&self, _body: Value) -> EndpointResult<Value> {
        Err(EndpointError::InvalidRequest(
            "endpoint does not support canonical agent requests".into(),
        ))
    }
    /// Build endpoint-owned request headers before per-turn overrides.
    ///
    /// Authentication is a dialect property: OpenAI-compatible endpoints use
    /// bearer auth while Anthropic Messages uses `x-api-key`. Keeping the hook
    /// here lets every workload share the same transport path.
    ///
    /// URL userinfo is validated exactly as in `bearer_headers` (the
    /// oracle's aiohttp rules); the Basic `Authorization`
    /// header itself is derived per request URL by the endpoint binding, not
    /// stored here. An explicit auth mechanism (SigV4) owns credentialing
    /// instead.
    fn format_headers(&self, config: &EndpointConfig) -> EndpointResult<HeaderList> {
        let mut headers = config.headers.clone();
        // EndpointConfig carries the same explicit-auth rule as its raw form.
        if config.auth_type.is_none() {
            let api_key = config.api_key.as_ref().filter(|key| !key.is_empty());
            crate::endpoints::url_auth::validate_url_credentials(
                &headers,
                &config.urls,
                api_key.is_some(),
            )?;
            if let Some(api_key) = api_key {
                apply_bearer_auth_header(&mut headers, api_key);
            }
        }
        Ok(headers)
    }
    /// Build the dialect-owned readiness policy for one effective model.
    ///
    /// Dialects must either return an exact request or explicitly decline
    /// readiness probing; orchestration must never substitute a chat payload.
    fn readiness_policy(
        &self,
        _config: &EndpointConfig,
        _model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Unsupported {
            reason: "this endpoint dialect has not declared a readiness request",
        })
    }
    /// Parse a decoded server response.
    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>>;
    /// Parse with the effective per-request configuration when a dialect needs
    /// streaming or response-selector context. Stateless dialects inherit the
    /// ordinary parser.
    fn parse_response_with_config(
        &self,
        response: &ServerResponse,
        _config: &EndpointConfig,
    ) -> EndpointResult<Option<ParsedResponse>> {
        self.parse_response(response)
    }
    /// Extract tokenizable input and media counts from a built body.
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_inputs(body, &self.part_types())
    }
    /// Build an assistant turn for context replay.
    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        build_plain_assistant_turn(self, record)
    }
    /// Whether successful responses should be reconstructed for later turns.
    fn captures_assistant_turn(&self) -> bool {
        false
    }
    /// Return endpoint content-part names.
    fn part_types(&self) -> PartTypes {
        PartTypes::chat()
    }
    /// Parse every response in a record.
    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        let mut out = Vec::new();
        for response in &record.responses {
            if let Some(parsed) = self.parse_response(response)? {
                out.push(parsed);
            }
        }
        Ok(out)
    }
    /// Parse every response with one effective endpoint configuration.
    fn extract_response_data_with_config(
        &self,
        record: &RequestRecord,
        config: &EndpointConfig,
    ) -> EndpointResult<Vec<ParsedResponse>> {
        let mut out = Vec::new();
        for response in &record.responses {
            if let Some(parsed) = self.parse_response_with_config(response, config)? {
                out.push(parsed);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoints::RawEndpoint;
    use crate::model::exchange::endpoint::EndpointAuthType;

    #[test]
    fn bearer_headers_suppress_api_key_when_explicit_auth_is_configured() {
        let config = RawEndpointConfig {
            api_key: Some("sk-suppressed".to_string()),
            auth_type: Some(EndpointAuthType::Sigv4),
            headers: crate::model::exchange::headers::HeaderList::from([(
                "x-gateway-route".to_string(),
                "kept".to_string(),
            )]),
            ..RawEndpointConfig::default()
        };

        let headers = bearer_headers(&config).unwrap();

        assert!(
            !headers.contains_key("Authorization"),
            "SigV4 owns the Authorization header; the API key must not preempt it: {headers:?}"
        );
        assert_eq!(
            headers.get("x-gateway-route").map(String::as_str),
            Some("kept"),
            "suppression must not drop authored custom headers"
        );
    }

    #[test]
    fn bearer_headers_apply_api_key_without_explicit_auth() {
        let config = RawEndpointConfig {
            api_key: Some("sk-applied".to_string()),
            ..RawEndpointConfig::default()
        };

        assert_eq!(
            bearer_headers(&config)
                .unwrap()
                .get("Authorization")
                .map(String::as_str),
            Some("Bearer sk-applied"),
            "the automatic/unsigned paths keep the existing bearer behavior"
        );
    }

    #[test]
    fn empty_api_key_omits_generated_bearer_headers() {
        let raw = RawEndpointConfig {
            api_key: Some(String::new()),
            headers: HeaderList::from([
                ("x-gateway-route".to_string(), "kept".to_string()),
                ("a-leading".to_string(), "second".to_string()),
            ]),
            ..RawEndpointConfig::default()
        };
        let config = EndpointConfig {
            api_key: raw.api_key.clone(),
            headers: raw.headers.clone(),
            ..EndpointConfig::default()
        };

        for headers in [bearer_headers(&raw), RawEndpoint.format_headers(&config)] {
            let headers = headers.unwrap();
            assert!(!headers.contains_key("Authorization"), "{headers:?}");
            assert_eq!(
                headers.keys().map(String::as_str).collect::<Vec<_>>(),
                ["x-gateway-route", "a-leading"]
            );
            assert_eq!(
                headers.get("x-gateway-route").map(String::as_str),
                Some("kept")
            );
        }
    }

    #[test]
    fn empty_api_key_preserves_authored_authorization() {
        let raw = RawEndpointConfig {
            api_key: Some(String::new()),
            headers: HeaderList::from([(
                "Authorization".to_string(),
                "Custom credential".to_string(),
            )]),
            ..RawEndpointConfig::default()
        };
        let config = EndpointConfig {
            api_key: raw.api_key.clone(),
            headers: raw.headers.clone(),
            ..EndpointConfig::default()
        };

        for headers in [bearer_headers(&raw), RawEndpoint.format_headers(&config)] {
            let headers = headers.unwrap();
            assert_eq!(
                headers.get("Authorization").map(String::as_str),
                Some("Custom credential")
            );
        }
    }

    #[test]
    fn default_format_headers_suppress_api_key_when_explicit_auth_is_configured() {
        let config = EndpointConfig {
            api_key: Some("sk-suppressed".to_string()),
            auth_type: Some(EndpointAuthType::Sigv4),
            ..EndpointConfig::default()
        };

        let headers = RawEndpoint.format_headers(&config).unwrap();

        assert!(
            !headers.contains_key("Authorization"),
            "the default dialect header rule must suppress as well: {headers:?}"
        );
    }

    fn embeddings_object(wire: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(wire)
            .expect("object fixture")
            .as_object()
            .cloned()
            .expect("object fixture")
    }

    /// The oracle decides the shape from the first member only and moves on to
    /// the next key when that member is neither a number nor a list
    /// (`base_endpoint.py:599-606`). A later valid member must not be
    /// extracted, and the next key must win.
    #[test]
    fn root_embeddings_shape_is_decided_by_the_first_member_only() {
        assert_eq!(
            try_extract_embeddings(&embeddings_object(r#"{"embeddings":["x",[1.0]]}"#)),
            Ok(None),
            "a non-number, non-list first member leaves the field unextracted"
        );
        assert_eq!(
            try_extract_embeddings(&embeddings_object(
                r#"{"embeddings":["x",[1.0]],"embedding":[[2.0]]}"#
            )),
            Ok(Some(vec![vec![2.0]])),
            "the oracle moves on to the next key instead of using a later member"
        );
        assert_eq!(
            try_extract_embeddings(&embeddings_object(r#"{"embeddings":[0.25,-0.5]}"#)),
            Ok(Some(vec![vec![0.25, -0.5]])),
            "a numeric first member makes the whole list one embedding"
        );
    }

    #[test]
    fn effective_model_treats_an_empty_override_as_absent() {
        assert_eq!(effective_model(None, "primary"), "primary");
        assert_eq!(effective_model(Some(""), "primary"), "primary");
        assert_eq!(effective_model(Some("override"), "primary"), "override");
    }
}
