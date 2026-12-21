// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw and Jinja-compatible template endpoint implementations.
//!
//! JMESPath compilation is deliberately failure-soft for both dialects — an
//! uncompilable selector falls back to response auto-detection — but a
//! compiled template selector that does not match is a hard parse miss, while
//! the same miss on a raw response falls back to auto-detection.

use crate::cpython_compat::repr::value_is_truthy;
use minijinja::value::ValueKind;
use minijinja::{AutoEscape, Environment, Output};
use serde_json::{Map, Value, json};

use crate::endpoints::config::{EffectiveEndpointConfig, EndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::{
    Endpoint, number_array, prepared_effective_model, try_extract_embeddings,
};
use crate::endpoints::metadata::{EndpointDescriptor, EndpointType};
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, Media, ParsedResponse, RequestInfo,
    RequestRecord, ResponseData, ServerResponse, Turn,
};
use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedEndpointBehavior, PreparedRequest, ReadinessPolicy,
    format_legacy_payload,
};
use crate::model::exchange::endpoint_models::EmbeddingVector;
use crate::segment_store::body_plan::BodyPlan;

#[path = "raw.rs"]
mod raw;
pub use raw::*;
#[path = "template.rs"]
mod template;
pub use template::*;

const NV_EMBEDQA: &str = r#"{"text": {{ texts|tojson }}}"#;
/// Largest template file read from disk; a larger file fails soft to the
/// inline-body interpretation, as the template endpoint contract records.
const TEMPLATE_SOURCE_MAX_BYTES: u64 = 1024 * 1024;

/// Lower a `serde_json::Value` into a `minijinja::Value` without routing numbers
/// through serde.
///
/// This directly maps each JSON number to a native integer or float
/// `minijinja::Value`, so template output stays valid JSON regardless of how
/// serde_json is configured. It also guards against the `arbitrary_precision`
/// feature: under that feature a
/// `serde_json::Number` serializes through a private `$serde_json::private::Number`
/// marker that only serde_json's own deserializer understands, and handing such a
/// value straight to minijinja's serializer (as `template.render` does) would
/// render the marker verbatim — e.g. `{{ max_tokens }}` emitting
/// `{"$serde_json::private::Number":"12"}`.
fn json_to_minijinja(value: &Value) -> minijinja::Value {
    match value {
        Value::Null => minijinja::Value::from(()),
        Value::Bool(flag) => minijinja::Value::from(*flag),
        Value::Number(number) => {
            if let Some(signed) = number.as_i64() {
                minijinja::Value::from(signed)
            } else if let Some(unsigned) = number.as_u64() {
                minijinja::Value::from(unsigned)
            } else if let Some(float) = number.as_f64() {
                minijinja::Value::from(float)
            } else {
                minijinja::Value::from(number.to_string())
            }
        }
        Value::String(text) => minijinja::Value::from(text.clone()),
        Value::Array(items) => items.iter().map(json_to_minijinja).collect(),
        // Collecting pairs into a `Value` builds a sequence of tuples since
        // MiniJinja 3; `from_pairs` builds the map.
        Value::Object(entries) => minijinja::Value::from_pairs(
            entries
                .iter()
                .map(|(key, value)| (key.clone(), json_to_minijinja(value))),
        ),
    }
}

fn render_template_payload(
    environment: &Environment<'_>,
    request: &PreparedRequest<'_>,
    config: &RawEndpointConfig,
    legacy_extra_config: bool,
) -> EndpointResult<BodyPlan> {
    let turn = request.turns().last().ok_or_else(|| {
        EndpointError::InvalidRequest("Template endpoint requires at least one turn".into())
    })?;
    let (texts, texts_by_name) = named_contents(&turn.texts);
    let (images, images_by_name) = named_contents(&turn.images);
    let (audios, audios_by_name) = named_contents(&turn.audios);
    let (videos, videos_by_name) = named_contents(&turn.videos);
    let queries = texts_by_name
        .get("query")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let passages = texts_by_name
        .get("passages")
        .or_else(|| texts_by_name.get("passage"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut variables = Map::new();
    variables.insert("texts".into(), strings_value(&texts));
    variables.insert("images".into(), strings_value(&images));
    variables.insert("audios".into(), strings_value(&audios));
    variables.insert("videos".into(), strings_value(&videos));
    variables.insert("text".into(), first_or_null(&texts));
    variables.insert("image".into(), first_or_null(&images));
    variables.insert("audio".into(), first_or_null(&audios));
    variables.insert("video".into(), first_or_null(&videos));
    variables.insert("queries".into(), Value::Array(queries.clone()));
    variables.insert("passages".into(), Value::Array(passages.clone()));
    variables.insert(
        "query".into(),
        queries.first().cloned().unwrap_or(Value::Null),
    );
    variables.insert(
        "passage".into(),
        passages.first().cloned().unwrap_or(Value::Null),
    );
    variables.insert("texts_by_name".into(), Value::Object(texts_by_name));
    variables.insert("images_by_name".into(), Value::Object(images_by_name));
    variables.insert("audios_by_name".into(), Value::Object(audios_by_name));
    variables.insert("videos_by_name".into(), Value::Object(videos_by_name));
    variables.insert(
        "model".into(),
        Value::String(prepared_effective_model(request, turn)),
    );
    variables.insert(
        "max_tokens".into(),
        turn.max_tokens.map_or(Value::Null, |tokens| json!(tokens)),
    );
    variables.insert(
        "role".into(),
        turn.role.clone().map_or(Value::Null, Value::String),
    );
    variables.insert(
        "turn".into(),
        serde_json::to_value(turn).map_err(|error| {
            EndpointError::InvalidRequest(format!("serialize template turn: {error}"))
        })?,
    );
    variables.insert(
        "turns".into(),
        serde_json::to_value(request.turns()).map_err(|error| {
            EndpointError::InvalidRequest(format!("serialize template turns: {error}"))
        })?,
    );
    variables.insert(
        "request_info".into(),
        prepared_request_value(request, config),
    );
    variables.insert("stream".into(), Value::Bool(config.streaming));

    let rendered = environment
        .get_template("payload")
        .and_then(|template| template.render(json_to_minijinja(&Value::Object(variables))))
        .map_err(|error| {
            EndpointError::InvalidRequest(format!("render payload template: {error}"))
        })?;
    let value = serde_json::from_str::<Value>(&rendered).map_err(|error| {
        EndpointError::InvalidRequest(format!(
            "template did not render valid JSON {error}: {}",
            rendered.chars().take(100).collect::<String>()
        ))
    })?;
    let mut payload = value.as_object().cloned().ok_or_else(|| {
        EndpointError::InvalidRequest("template must render a JSON object".into())
    })?;
    if let Some(extra) = config.extra.as_ref() {
        for (key, value) in extra {
            if legacy_extra_config && matches!(key.as_str(), "payload_template" | "response_field")
            {
                continue;
            }
            payload.insert(key.clone(), value.clone());
        }
    }
    if let Some(extra) = turn.extra_body.as_ref() {
        for (key, value) in extra {
            payload.insert(key.clone(), value.clone());
        }
    }
    Ok(BodyPlan::from_object(&payload)?)
}

fn prepared_request_value(request: &PreparedRequest<'_>, config: &RawEndpointConfig) -> Value {
    json!({
        "model_endpoint": {
            "primary_model_name": request.primary_model_name(),
            "endpoint": config,
        },
        "turns": request.turns(),
        "system_message": request.system_message(),
        "user_context_message": request.user_context_message(),
        "credit_phase": request.credit_phase(),
        "x_request_id": request.x_request_id(),
        "x_correlation_id": request.x_correlation_id(),
        "conversation_id": request.conversation_id(),
    })
}

fn template_source(config: &RawEndpointConfig) -> EndpointResult<(&str, bool)> {
    if let Some(template) = config.template.as_deref() {
        return Ok((template, false));
    }
    config
        .extra
        .as_ref()
        .and_then(|extra| extra.get("payload_template"))
        .and_then(Value::as_str)
        .map(|template| (template, true))
        .ok_or_else(|| {
            EndpointError::InvalidConfig(
                "template endpoint requires endpoint.template or endpoint.extra.payload_template"
                    .into(),
            )
        })
}

fn resolve_template_source(source: &str) -> String {
    if source == "nv-embedqa" {
        return NV_EMBEDQA.to_string();
    }
    // Shared path policy (`crate::fsio::path`): the oracle's
    // `safe_read_template_path` expansion and symlinked-component rejection,
    // fail-soft to the inline body here.
    let path = crate::fsio::path::expand_home_tilde(source);
    if crate::fsio::path::first_symlink_component(&path).is_some() {
        return source.to_string();
    }
    let Ok(resolved) = std::fs::canonicalize(&path) else {
        return source.to_string();
    };
    if !resolved.is_file() {
        return source.to_string();
    }
    crate::fsio::artifact_file::read_no_follow_bounded(&resolved, TEMPLATE_SOURCE_MAX_BYTES)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_else(|| source.to_string())
}

// markupsafe-compatible escaping.
//
// The oracle renders payload templates under Jinja2 `autoescape=True`,
// whose HTML escaping is markupsafe's table:
// `&`→`&amp;`, `<`→`&lt;`, `>`→`&gt;`, `"`→`&#34;`, `'`→`&#39;`, with `/`
// untouched. minijinja's `HtmlEscape` table differs (`"`→`&quot;`,
// `'`→`&#x27;`, and `/`→`&#x2f;`), and the rendered template is parsed as
// JSON, so the entities survive as literal payload values — the tables are
// observable contract, not presentation detail. The environment below keeps
// minijinja's default display semantics but applies the markupsafe table in
// the `AutoEscape::Html` arm, and overrides the `escape`/`e` filters, which
// call the escaper directly and would bypass the formatter.

/// Escape `text` with the markupsafe table (see above). Splitting only at
/// ASCII bytes keeps every slice on a UTF-8 boundary.
fn write_markupsafe_str(out: &mut dyn std::fmt::Write, text: &str) -> std::fmt::Result {
    let mut unescaped = 0;
    for (index, byte) in text.bytes().enumerate() {
        let entity = match byte {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&#34;",
            b'\'' => "&#39;",
            _ => continue,
        };
        out.write_str(&text[unescaped..index])?;
        out.write_str(entity)?;
        unescaped = index + 1;
    }
    out.write_str(&text[unescaped..])
}

/// Display `value` as minijinja's default Html formatter does (utils.rs
/// `write_with_html_escaping`, reached through the pub `write_escaped`), but
/// with the markupsafe escape table. The small-int and ascii-integer fast
/// paths there emit the same bytes as the generic display branch, and safe
/// strings bypass escaping before any of it.
fn write_markupsafe_escaped(
    out: &mut dyn std::fmt::Write,
    value: &minijinja::Value,
) -> Result<(), minijinja::Error> {
    if value.is_safe()
        && let Some(text) = value.as_str()
    {
        return out.write_str(text).map_err(minijinja::Error::from);
    }
    if let Some(text) = value.as_str() {
        write_markupsafe_str(out, text)?;
    } else if matches!(
        value.kind(),
        ValueKind::Undefined | ValueKind::None | ValueKind::Bool | ValueKind::Number
    ) {
        out.write_fmt(format_args!("{value}"))?;
    } else {
        write_markupsafe_str(out, &value.to_string())?;
    }
    Ok(())
}

/// Formatter installed on the payload template environment: markupsafe table
/// for `Html`, minijinja's default formatter (`escape_formatter`, re-exported
/// at the crate root) for every other auto-escape mode.
fn markupsafe_formatter(
    out: &mut Output,
    state: &mut minijinja::State,
    value: &minijinja::Value,
) -> Result<(), minijinja::Error> {
    if matches!(state.auto_escape(), AutoEscape::Html) {
        write_markupsafe_escaped(out, value)
    } else {
        minijinja::escape_formatter(out, state, value)
    }
}

/// Replacement for the builtin `escape`/`e` filters, which bypass the
/// environment formatter (minijinja filters.rs). Same resolution: a disabled
/// auto-escape falls back to the env's initial mode, which is always Html
/// here, and any other mode (reachable only through an explicit
/// `{% autoescape %}` override) keeps minijinja's own Json/Custom behavior.
fn markupsafe_escape_filter(
    state: &minijinja::State,
    value: &minijinja::Value,
) -> Result<minijinja::Value, minijinja::Error> {
    if value.is_safe() {
        return Ok(value.clone());
    }
    let mut rendered = String::new();
    match state.auto_escape() {
        AutoEscape::None | AutoEscape::Html => write_markupsafe_escaped(&mut rendered, value)?,
        AutoEscape::Json => {
            let json = serde_json::to_string(value).map_err(|error| {
                minijinja::Error::new(
                    minijinja::ErrorKind::BadSerialization,
                    "unable to format to JSON",
                )
                .with_source(error)
            })?;
            rendered.push_str(&json);
        }
        AutoEscape::Custom(name) => {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("Default formatter does not know how to format to custom format '{name}'"),
            ));
        }
        // `AutoEscape` is non-exhaustive; a future mode has no defined
        // behavior in the default formatter either, so fail the same way.
        other => {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("Default formatter does not know how to format to '{other:?}'"),
            ));
        }
    }
    Ok(minijinja::Value::from_safe_string(rendered))
}

/// Build the payload template environment — Jinja2 `autoescape=True` semantics
/// with the markupsafe escape table — and compile the resolved template source.
fn payload_template_environment(source: &str) -> EndpointResult<Environment<'static>> {
    let mut environment = Environment::new();
    environment.set_auto_escape_callback(|_| AutoEscape::Html);
    environment.set_formatter(markupsafe_formatter);
    environment.add_filter("escape", markupsafe_escape_filter);
    environment.add_filter("e", markupsafe_escape_filter);
    environment
        .add_template_owned("payload", resolve_template_source(source))
        .map_err(|error| {
            EndpointError::InvalidConfig(format!("compile payload template: {error}"))
        })?;
    Ok(environment)
}

fn named_contents(items: &[Media]) -> (Vec<String>, Map<String, Value>) {
    let mut all = Vec::new();
    let mut named = Map::new();
    for item in items {
        if item.contents.is_empty() {
            continue;
        }
        all.extend(item.contents.iter().cloned());
        if item.name.is_empty() {
            continue;
        }
        // This local map only ever holds arrays.
        if let Value::Array(entry) = named
            .entry(item.name.clone())
            .or_insert_with(|| Value::Array(Vec::new()))
        {
            entry.extend(item.contents.iter().cloned().map(Value::String));
        }
    }
    (all, named)
}

fn strings_value(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}

fn first_or_null(values: &[String]) -> Value {
    values.first().cloned().map_or(Value::Null, Value::String)
}

fn response_field(config: &EndpointConfig) -> Option<&str> {
    config.response_field.as_deref().or_else(|| {
        config
            .extra
            .as_ref()
            .and_then(|extra| extra.get("response_field"))
            .and_then(Value::as_str)
    })
}

fn response_field_raw(config: &RawEndpointConfig) -> Option<&str> {
    config.response_field.as_deref().or_else(|| {
        config
            .extra
            .as_ref()
            .and_then(|extra| extra.get("response_field"))
            .and_then(Value::as_str)
    })
}

#[derive(Debug, Clone, Copy)]
enum MissingSelectorPolicy {
    Fallback,
    Fail,
}

#[derive(Debug)]
enum SelectorResult {
    Invalid,
    RuntimeFailure,
    NoMatch,
    Match(Value),
}

/// Expression references never carry server content: a `Variable::Expref`
/// nested anywhere in the result tree would serialize into a fabricated
/// `<expression: …>` marker string (jmespath 0.4.0 `variable.rs`), admitted as
/// successful response text or inside ranking objects. Refuse the
/// whole selection when one is present; refusal routes through the same
/// semantics as the original top-level guard (raw falls back to the original
/// body, template parse-misses).
fn result_contains_expref(value: &jmespath::Variable) -> bool {
    use jmespath::Variable;
    match value {
        Variable::Expref(_) => true,
        Variable::Array(items) => items.iter().any(|item| result_contains_expref(item)),
        Variable::Object(map) => map.values().any(|item| result_contains_expref(item)),
        _ => false,
    }
}

/// Endpoint selector runtime: the stock jmespath builtin set with `to_string`
/// replaced by the fabricating-reference guard. The stock function
/// stringifies an unevaluated reference into fabricated marker text; the guard
/// instead refuses any argument carrying a live reference anywhere in its
/// value tree, as a runtime error. Enforcement is at the stringification
/// boundary and value-based, so composition (`[&text] | to_string(@)`) and
/// callback-body shapes (`to_string(map(&[&text], items))`) are covered, while
/// reducers that eliminate the reference without serializing it (`length`,
/// `sort_by`, `map` over real fields) are unaffected. `to_string` is the only
/// builtin that stringifies arbitrary values: typed-array signatures
/// (`join`, `sort`, `min`, `max`) validate elements and reject reference
/// members, and pass-through combinators (`not_null`, `to_array`, `merge`)
/// return the reference into the result tree, where
/// [`result_contains_expref`] refuses it.
static SELECTOR_RUNTIME: std::sync::LazyLock<jmespath::Runtime> = std::sync::LazyLock::new(|| {
    let mut runtime = jmespath::Runtime::new();
    runtime.register_builtin_functions();
    runtime.register_function(
        "to_string",
        Box::new(jmespath::functions::CustomFunction::new(
            // The stock to_string contract: one argument of any JSON
            // type (a top-level reference still fails validation).
            jmespath::functions::Signature::new(
                vec![jmespath::functions::ArgumentType::Union(vec![
                    jmespath::functions::ArgumentType::Object,
                    jmespath::functions::ArgumentType::Array,
                    jmespath::functions::ArgumentType::Bool,
                    jmespath::functions::ArgumentType::Number,
                    jmespath::functions::ArgumentType::String,
                    jmespath::functions::ArgumentType::Null,
                ])],
                None,
            ),
            Box::new(
                |args: &[jmespath::Rcvar], ctx: &mut jmespath::Context<'_>| match &*args[0] {
                    jmespath::Variable::String(_) => Ok(args[0].clone()),
                    value if result_contains_expref(value) => {
                        Err(jmespath::JmespathError::from_ctx(
                            ctx,
                            jmespath::ErrorReason::Runtime(jmespath::RuntimeError::InvalidType {
                                expected: "value without expression reference".to_owned(),
                                actual: "expref".to_owned(),
                                position: 0,
                            }),
                        ))
                    }
                    _ => Ok(jmespath::Rcvar::new(jmespath::Variable::String(
                        args[0].to_string(),
                    ))),
                },
            ),
        )),
    );
    runtime
});

/// `to_string` is the one jmespath function whose signature admits arbitrary
/// values without element checks and whose implementation stringifies an
/// unevaluated expression reference into fabricated marker text.
/// Typed-array signatures (`join`, `sort`, `max`, `min`) validate elements and
/// reject expref members; pass-through combinators (`not_null`, `to_array`,
/// `merge`) return the reference into the result tree, where
/// [`result_contains_expref`] refuses it. Legitimate expref consumers —
/// `sort_by`/`max_by`/`min_by` (second argument) and `map` (first argument) —
/// evaluate the reference against real data, so references in those positions
/// do not fabricate and remain supported.
#[derive(Debug)]
enum PreparedSelector {
    Absent,
    Invalid,
    Compiled(jmespath::Expression<'static>),
}

impl PreparedSelector {
    fn compile(selector: Option<&str>) -> Self {
        match selector {
            None => Self::Absent,
            Some(selector) => SELECTOR_RUNTIME
                .compile(selector)
                .map(Self::Compiled)
                .unwrap_or(Self::Invalid),
        }
    }

    fn select(&self, json: &Value) -> SelectorResult {
        match self {
            Self::Absent => SelectorResult::Invalid,
            Self::Invalid => SelectorResult::Invalid,
            Self::Compiled(expression) => {
                let Ok(result) = expression.search(json) else {
                    return SelectorResult::RuntimeFailure;
                };
                if result_contains_expref(result.as_ref()) {
                    return SelectorResult::RuntimeFailure;
                }
                let Ok(value) = serde_json::to_value(result.as_ref()) else {
                    return SelectorResult::RuntimeFailure;
                };
                if value_is_truthy(&value) {
                    SelectorResult::Match(value)
                } else {
                    SelectorResult::NoMatch
                }
            }
        }
    }
}

fn parse_flexible_response(
    response: &ServerResponse,
    selector: Option<&str>,
    missing_policy: MissingSelectorPolicy,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(json) = response.json.as_ref() else {
        return Ok(response
            .raw
            .as_ref()
            .filter(|text| !text.is_empty())
            .map(|text| parsed(response.perf_ns, ResponseData::Text { text: text.clone() })));
    };

    let data = if let Some(selector) = selector {
        response_data_from_selection(json, select_json(selector, json), missing_policy)?
    } else {
        auto_detect(json)?
    };
    Ok(data.map(|data| parsed(response.perf_ns, data)))
}

fn parse_flexible_response_prepared(
    response: &ServerResponse,
    selector: &PreparedSelector,
    missing_policy: MissingSelectorPolicy,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(json) = response.json.as_ref() else {
        return Ok(response
            .raw
            .as_ref()
            .filter(|text| !text.is_empty())
            .map(|text| parsed(response.perf_ns, ResponseData::Text { text: text.clone() })));
    };

    let data = match selector {
        PreparedSelector::Absent => auto_detect(json)?,
        _ => response_data_from_selection(json, selector.select(json), missing_policy)?,
    };
    Ok(data.map(|data| parsed(response.perf_ns, data)))
}

fn response_data_from_selection(
    json: &Value,
    selection: SelectorResult,
    missing_policy: MissingSelectorPolicy,
) -> EndpointResult<Option<ResponseData>> {
    match selection {
        SelectorResult::Match(value) => {
            if let Some(data) = convert_to_response_data(&value) {
                return Ok(Some(data));
            }
            if matches!(missing_policy, MissingSelectorPolicy::Fallback) {
                auto_detect(json)
            } else {
                Ok(None)
            }
        }
        SelectorResult::NoMatch | SelectorResult::RuntimeFailure
            if matches!(missing_policy, MissingSelectorPolicy::Fail) =>
        {
            Ok(None)
        }
        SelectorResult::Invalid | SelectorResult::NoMatch | SelectorResult::RuntimeFailure => {
            auto_detect(json)
        }
    }
}

fn select_json(selector: &str, json: &Value) -> SelectorResult {
    let Ok(expression) = SELECTOR_RUNTIME.compile(selector) else {
        return SelectorResult::Invalid;
    };
    let Ok(result) = expression.search(json) else {
        return SelectorResult::RuntimeFailure;
    };
    if result_contains_expref(result.as_ref()) {
        return SelectorResult::RuntimeFailure;
    }
    let Ok(value) = serde_json::to_value(result.as_ref()) else {
        return SelectorResult::RuntimeFailure;
    };
    if value_is_truthy(&value) {
        SelectorResult::Match(value)
    } else {
        SelectorResult::NoMatch
    }
}

fn auto_detect(value: &Value) -> EndpointResult<Option<ResponseData>> {
    let Some(object) = value.as_object() else {
        return Ok(convert_to_response_data(value));
    };
    if let Some(embeddings) = try_extract_embedding_envelope(object) {
        return Ok(Some(ResponseData::Embeddings { embeddings }));
    }
    if let Some(embeddings) = try_extract_embeddings(object)? {
        return Ok(Some(ResponseData::Embeddings {
            embeddings: embeddings.into_iter().map(Into::into).collect(),
        }));
    }
    for field in ["rankings", "results"] {
        if let Some(rankings) = object
            .get(field)
            .and_then(Value::as_array)
            .filter(|rankings| !rankings.is_empty())
        {
            return Ok(Some(ResponseData::Rankings {
                rankings: rankings.clone(),
            }));
        }
    }
    Ok(try_extract_text(object))
}

fn try_extract_embedding_envelope(object: &Map<String, Value>) -> Option<Vec<EmbeddingVector>> {
    let data = object.get("data")?.as_array()?;
    if data.first()?.get("object")?.as_str()? != "embedding" {
        return None;
    }
    let mut embeddings = Vec::with_capacity(data.len());
    for item in data {
        let item = item.as_object()?;
        let Some(value) = item.get("embedding") else {
            continue;
        };
        let vector = if let Some(value) = value.as_str() {
            EmbeddingVector::Base64(value.to_owned())
        } else {
            let coordinates = value
                .as_array()?
                .iter()
                .map(|coordinate| coordinate.as_f64().filter(|value| value.is_finite()))
                .collect::<Option<Vec<_>>>()?;
            EmbeddingVector::Floats(coordinates)
        };
        embeddings.push(vector);
    }
    (!embeddings.is_empty()).then_some(embeddings)
}

fn try_extract_text(object: &Map<String, Value>) -> Option<ResponseData> {
    for field in ["text", "content", "response", "output", "result"] {
        match object.get(field) {
            Some(Value::String(text)) => {
                return (!text.is_empty()).then(|| ResponseData::Text { text: text.clone() });
            }
            Some(Value::Array(values))
                if !values.is_empty() && values.iter().all(Value::is_string) =>
            {
                let text = values.iter().filter_map(Value::as_str).collect::<String>();
                return (!text.is_empty()).then_some(ResponseData::Text { text });
            }
            _ => {}
        }
    }
    let choice = object
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(Value::as_object)?;
    for field in ["text", "message", "delta"] {
        let Some(value) = choice.get(field).filter(|value| value_is_truthy(value)) else {
            continue;
        };
        let value = if field == "text" {
            value
        } else {
            let Some(content) = value.as_object()?.get("content") else {
                continue;
            };
            content
        };
        if !value_is_truthy(value) {
            continue;
        }
        return value.as_str().map(|text| ResponseData::Text {
            text: text.to_owned(),
        });
    }
    None
}

fn convert_to_response_data(value: &Value) -> Option<ResponseData> {
    if let Some(text) = value.as_str().filter(|text| !text.is_empty()) {
        return Some(ResponseData::Text {
            text: text.to_string(),
        });
    }
    if let Some(numbers) = number_array(value) {
        return Some(ResponseData::Embeddings {
            embeddings: vec![numbers.into()],
        });
    }
    let array = value.as_array()?;
    if array.is_empty() {
        return None;
    }
    if array.iter().all(Value::is_object) {
        return Some(ResponseData::Rankings {
            rankings: array.clone(),
        });
    }
    let embeddings = array.iter().map(number_array).collect::<Option<Vec<_>>>()?;
    (!embeddings.is_empty()).then_some(ResponseData::Embeddings {
        embeddings: embeddings.into_iter().map(Into::into).collect(),
    })
}

fn parsed(perf_ns: u64, data: ResponseData) -> ParsedResponse {
    ParsedResponse {
        perf_ns,
        data: Some(data),
        usage: None,
        sources: None,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::credit::CreditPhase;

    fn render_payload(
        extra: Option<Map<String, Value>>,
        legacy_extra_config: bool,
        turn_extra: Option<Map<String, Value>>,
    ) -> Value {
        let template = r#"{"texts": {{ texts|tojson }}}"#;
        let config = RawEndpointConfig {
            urls: vec!["http://localhost:8000".to_owned()],
            template: Some(template.to_owned()),
            extra,
            ..RawEndpointConfig::default()
        };
        let environment = payload_template_environment(template).expect("environment");
        let turn = Turn {
            texts: vec![Media {
                name: String::new(),
                contents: vec!["hello".to_owned()],
                uuids: Vec::new(),
            }],
            extra_body: turn_extra,
            ..Turn::default()
        };
        let turns = [turn];
        let request = PreparedRequest::new(
            "primary-model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = render_template_payload(&environment, &request, &config, legacy_extra_config)
            .expect("payload renders");
        let body = plan.materialize_standalone().expect("materialize");
        serde_json::from_slice(&body).expect("payload is JSON")
    }

    #[test]
    fn resolve_template_source_returns_named_template() {
        assert_eq!(resolve_template_source("nv-embedqa"), NV_EMBEDQA);
    }

    #[test]
    fn resolve_template_source_loads_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Canonicalize the parent so no path component is a symlink on
        // platforms whose temp root is one.
        let root = std::fs::canonicalize(dir.path()).expect("canonical tempdir");
        let file = root.join("payload-template.j2");
        std::fs::write(&file, "file template body {{ text }}").expect("write template");
        let source = file.to_str().expect("utf-8 path");
        assert_eq!(
            resolve_template_source(source),
            "file template body {{ text }}"
        );
    }

    #[test]
    fn resolve_template_source_oversized_file_fails_soft_to_inline_source() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = std::fs::canonicalize(dir.path()).expect("canonical tempdir");
        let file = root.join("oversized.j2");
        std::fs::write(&file, vec![b'x'; TEMPLATE_SOURCE_MAX_BYTES as usize + 1])
            .expect("write template");
        let source = file.to_str().expect("utf-8 path");
        assert_eq!(resolve_template_source(source), source);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_template_source_rejects_symlink() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = std::fs::canonicalize(dir.path()).expect("canonical tempdir");
        let target = root.join("target.j2");
        std::fs::write(&target, "real body").expect("write target");
        let link = root.join("link.j2");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        let source = link.to_str().expect("utf-8 path");
        // Fail-soft: the symlinked path is treated as an inline template body.
        assert_eq!(resolve_template_source(source), source);
    }

    #[test]
    fn resolve_template_source_missing_file_fails_soft() {
        let source = "/nonexistent/template-dir/definitely-missing-template.j2";
        assert_eq!(resolve_template_source(source), source);
    }

    #[test]
    fn resolve_template_source_inline_body_passthrough() {
        let source = r#"{"text": {{ text|tojson }}}"#;
        assert_eq!(resolve_template_source(source), source);
    }

    #[test]
    fn template_source_prefers_endpoint_template() {
        let mut extra = Map::new();
        extra.insert(
            "payload_template".into(),
            Value::String("extra-body".into()),
        );
        let config = RawEndpointConfig {
            template: Some("field-body".into()),
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        assert_eq!(
            template_source(&config).expect("source"),
            ("field-body", false)
        );
    }

    #[test]
    fn template_source_reads_legacy_extra_payload_template() {
        let mut extra = Map::new();
        extra.insert(
            "payload_template".into(),
            Value::String("extra-body".into()),
        );
        let config = RawEndpointConfig {
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        assert_eq!(
            template_source(&config).expect("source"),
            ("extra-body", true)
        );
    }

    #[test]
    fn template_source_requires_a_source() {
        let config = RawEndpointConfig::default();
        let error = template_source(&config).expect_err("no source");
        assert!(matches!(error, EndpointError::InvalidConfig(_)));
        let message = error.to_string();
        assert!(message.contains("endpoint.template"), "message: {message}");
        assert!(
            message.contains("endpoint.extra.payload_template"),
            "message: {message}"
        );
    }

    #[test]
    fn template_source_rejects_non_string_extra_payload_template() {
        let mut extra = Map::new();
        extra.insert("payload_template".into(), json!({"body": "x"}));
        let config = RawEndpointConfig {
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        assert!(matches!(
            template_source(&config),
            Err(EndpointError::InvalidConfig(_))
        ));
    }

    #[test]
    fn response_field_prefers_typed_field() {
        let mut extra = Map::new();
        extra.insert(
            "response_field".into(),
            Value::String("extra.selector".into()),
        );
        let raw = RawEndpointConfig {
            response_field: Some("typed.selector".into()),
            extra: Some(extra.clone()),
            ..RawEndpointConfig::default()
        };
        assert_eq!(response_field_raw(&raw), Some("typed.selector"));
        let config = EndpointConfig {
            response_field: Some("typed.selector".into()),
            extra: Some(extra),
            ..EndpointConfig::default()
        };
        assert_eq!(response_field(&config), Some("typed.selector"));
    }

    #[test]
    fn response_field_falls_back_to_legacy_extra() {
        let mut extra = Map::new();
        extra.insert(
            "response_field".into(),
            Value::String("extra.selector".into()),
        );
        let raw = RawEndpointConfig {
            extra: Some(extra.clone()),
            ..RawEndpointConfig::default()
        };
        assert_eq!(response_field_raw(&raw), Some("extra.selector"));
        let config = EndpointConfig {
            extra: Some(extra),
            ..EndpointConfig::default()
        };
        assert_eq!(response_field(&config), Some("extra.selector"));
    }

    #[test]
    fn response_field_absent_without_either_source() {
        assert_eq!(response_field_raw(&RawEndpointConfig::default()), None);
        assert_eq!(response_field(&EndpointConfig::default()), None);
    }

    #[test]
    fn markupsafe_table_escapes_five_characters_only() {
        let mut out = String::new();
        write_markupsafe_str(&mut out, "a&b<c>d\"e'f/g héllo&")
            .expect("write to String cannot fail");
        assert_eq!(out, "a&amp;b&lt;c&gt;d&#34;e&#39;f/g héllo&amp;");
    }

    fn markupsafe_render(value: minijinja::Value) -> String {
        let mut out = String::new();
        write_markupsafe_escaped(&mut out, &value).expect("render");
        out
    }

    #[test]
    fn markupsafe_escaped_display_semantics() {
        assert_eq!(markupsafe_render(minijinja::Value::from("a\"b")), "a&#34;b");
        assert_eq!(markupsafe_render(minijinja::Value::from(true)), "True");
        assert_eq!(markupsafe_render(minijinja::Value::from(false)), "False");
        assert_eq!(markupsafe_render(minijinja::Value::from(())), "None");
        assert_eq!(markupsafe_render(minijinja::Value::from(42)), "42");
        assert_eq!(markupsafe_render(minijinja::Value::from(1.5)), "1.5");
        assert_eq!(
            markupsafe_render(minijinja::Value::from_safe_string("a<b".to_owned())),
            "a<b"
        );
    }

    #[test]
    fn payload_environment_applies_markupsafe_table() {
        let environment = payload_template_environment(
            r#"{"a": {{ value }}, "b": {{ value|e }}, "c": {{ value|escape }}, "d": {{ safe_value }}}"#,
        )
        .expect("environment");
        let rendered = environment
            .get_template("payload")
            .expect("template")
            .render(minijinja::context! {
                value => "q\"1",
                safe_value => minijinja::Value::from_safe_string("<b>ok</b>".to_owned()),
            })
            .expect("render");
        assert_eq!(
            rendered,
            r#"{"a": q&#34;1, "b": q&#34;1, "c": q&#34;1, "d": <b>ok</b>}"#
        );
    }

    #[test]
    fn payload_template_environment_reports_compile_errors() {
        let error = payload_template_environment("{% for %}").expect_err("invalid template");
        assert!(matches!(error, EndpointError::InvalidConfig(_)));
        assert!(
            error.to_string().contains("compile payload template"),
            "error: {error}"
        );
    }

    #[test]
    fn legacy_extra_config_skips_source_keys() {
        let mut extra = Map::new();
        extra.insert("payload_template".into(), Value::String("ignored".into()));
        extra.insert("response_field".into(), Value::String("ignored".into()));
        extra.insert("keep".into(), Value::String("yes".into()));
        let payload = render_payload(Some(extra), true, None);
        assert_eq!(payload, json!({"texts": ["hello"], "keep": "yes"}));
    }

    #[test]
    fn nested_extra_config_merges_all_keys() {
        let mut extra = Map::new();
        extra.insert("payload_template".into(), Value::String("merged".into()));
        extra.insert("response_field".into(), Value::String("merged".into()));
        extra.insert("keep".into(), Value::String("yes".into()));
        let payload = render_payload(Some(extra), false, None);
        assert_eq!(
            payload,
            json!({
                "texts": ["hello"],
                "payload_template": "merged",
                "response_field": "merged",
                "keep": "yes",
            })
        );
    }

    #[test]
    fn turn_extra_merges_even_in_legacy_mode() {
        let mut turn_extra = Map::new();
        turn_extra.insert("payload_template".into(), Value::String("turn".into()));
        let mut extra = Map::new();
        extra.insert("payload_template".into(), Value::String("endpoint".into()));
        let payload = render_payload(Some(extra), true, Some(turn_extra));
        // Turn extras apply after endpoint extras and are never skipped.
        assert_eq!(
            payload,
            json!({"texts": ["hello"], "payload_template": "turn"})
        );
    }

    #[test]
    fn prepared_selector_compile_is_fail_soft() {
        assert!(matches!(
            PreparedSelector::compile(None),
            PreparedSelector::Absent
        ));
        assert!(matches!(
            PreparedSelector::compile(Some("results[")),
            PreparedSelector::Invalid
        ));
        assert!(matches!(
            PreparedSelector::compile(Some("text")),
            PreparedSelector::Compiled(_)
        ));
    }

    #[test]
    fn prepared_selector_select_truthiness() {
        let selector = PreparedSelector::compile(Some("text"));
        match selector.select(&json!({"text": "hello"})) {
            SelectorResult::Match(value) => assert_eq!(value, json!("hello")),
            other => panic!("expected match, got {}", selector_result_name(&other)),
        }
        // Falsy selections (empty string, missing key) are NoMatch.
        assert!(matches!(
            selector.select(&json!({"text": ""})),
            SelectorResult::NoMatch
        ));
        assert!(matches!(
            selector.select(&json!({"other": 1})),
            SelectorResult::NoMatch
        ));
        // Absent and Invalid selectors never match.
        assert!(matches!(
            PreparedSelector::Absent.select(&json!({})),
            SelectorResult::Invalid
        ));
        assert!(matches!(
            PreparedSelector::Invalid.select(&json!({})),
            SelectorResult::Invalid
        ));
    }

    #[test]
    fn selector_execution_distinguishes_runtime_and_compile_failure() {
        let response = json!({"text": "fixture answer"});
        for result in [
            select_json("abs(text)", &response),
            PreparedSelector::compile(Some("abs(text)")).select(&response),
        ] {
            assert!(matches!(result, SelectorResult::RuntimeFailure));
        }
        assert!(matches!(
            select_json("results[", &response),
            SelectorResult::Invalid
        ));
    }

    #[test]
    fn expression_reference_stringification_is_refused_on_both_selector_paths() {
        let response = json!({"text": "fixture answer"});
        // These forms must not fabricate `<expression: …>` marker
        // text admitted as a successful response; the guarded `to_string`
        // refuses any argument carrying a live reference at the
        // stringification boundary, regardless of syntax position — including
        // the piped composition where the reference and the call sit in
        // separate subexpressions. Refusal is RuntimeFailure on both the
        // direct and prepared paths, so raw falls back to the original body
        // and template parse-misses — the scalar form's established routing.
        for selector in [
            "to_string(&text)",
            "to_string([&text])",
            "to_string({a: &text})",
            "to_string(to_array(&text))",
            "[&text] | to_string(@)",
        ] {
            assert!(
                matches!(
                    select_json(selector, &response),
                    SelectorResult::RuntimeFailure
                ),
                "{selector} must not fabricate response text"
            );
            assert!(
                matches!(
                    PreparedSelector::compile(Some(selector)).select(&response),
                    SelectorResult::RuntimeFailure
                ),
                "{selector} (prepared) must not fabricate response text"
            );
        }
        // Policy routing of a refused fabrication: template (Fail)
        // parse-misses; raw (Fallback) recovers the original body text.
        let refused = || PreparedSelector::compile(Some("to_string([&text])")).select(&response);
        assert!(
            response_data_from_selection(&response, refused(), MissingSelectorPolicy::Fail)
                .unwrap()
                .is_none(),
            "template must parse-miss a refused fabrication"
        );
        assert!(
            matches!(
                response_data_from_selection(&response, refused(), MissingSelectorPolicy::Fallback)
                    .unwrap(),
                Some(ResponseData::Text { ref text }) if text == "fixture answer"
            ),
            "raw must fall back to the original body on a refused fabrication"
        );
    }

    #[test]
    fn callback_body_references_are_refused_at_the_stringification_boundary() {
        // `map`'s reference argument is consumed per
        // element, but its body can itself yield a live reference; the map
        // result then carries nested references into to_string. The
        // value-based boundary refuses it.
        let response = json!({"items": [{"v": 2}, {"v": 1}]});
        for result in [
            select_json("to_string(map(&[&text], items))", &response),
            PreparedSelector::compile(Some("to_string(map(&[&text], items))")).select(&response),
        ] {
            assert!(
                matches!(result, SelectorResult::RuntimeFailure),
                "references produced inside a callback body must not fabricate"
            );
        }
        // And the bare callback-body form lands the references in the result
        // tree, refused there.
        assert!(
            matches!(
                select_json("map(&[&text], items)", &response),
                SelectorResult::RuntimeFailure
            ),
            "map result carrying references must be refused"
        );
    }

    #[test]
    fn reducers_eliminating_references_without_serializing_still_evaluate() {
        // Reference presence alone is not fabrication —
        // length reduces the array to a number, so to_string stringifies real
        // data.
        let response = json!({"text": "fixture answer"});
        for result in [
            select_json("to_string(length([&text]))", &response),
            PreparedSelector::compile(Some("to_string(length([&text]))")).select(&response),
        ] {
            assert!(
                matches!(result, SelectorResult::Match(Value::String(ref text)) if text == "1"),
                "to_string(length(...)) must not be refused: {result:?}"
            );
        }
    }

    #[test]
    fn nested_expression_references_are_refused_in_result_trees() {
        let response = json!({"text": "fixture answer"});
        // An expref surviving anywhere in the result tree would
        // serialize into a fabricated marker string — including inside an
        // all-object array otherwise admitted as rankings.
        for selector in [
            "&text",
            "[&text]",
            "{a: &text}",
            "[{a: &text}]",
            "not_null(&text, 'x')",
            "to_array(&text)",
        ] {
            assert!(
                matches!(
                    select_json(selector, &response),
                    SelectorResult::RuntimeFailure
                ),
                "{selector} must not admit a fabricated result"
            );
            assert!(
                matches!(
                    PreparedSelector::compile(Some(selector)).select(&response),
                    SelectorResult::RuntimeFailure
                ),
                "{selector} (prepared) must not admit a fabricated result"
            );
        }
    }

    #[test]
    fn legitimate_expression_reference_consumers_still_evaluate() {
        let response = json!({"items": [{"v": 2}, {"v": 1}], "text": "fixture answer"});
        // sort_by/max_by/min_by/map evaluate the reference per element; the
        // outcome is real server data, not fabrication.
        for selector in [
            "sort_by(items, &v)[0].v",
            "max_by(items, &v).v",
            "min_by(items, &v).v",
            "map(&v, items)",
        ] {
            assert!(
                matches!(select_json(selector, &response), SelectorResult::Match(_)),
                "{selector} evaluates a consumed reference"
            );
            assert!(
                matches!(
                    PreparedSelector::compile(Some(selector)).select(&response),
                    SelectorResult::Match(_)
                ),
                "{selector} (prepared) evaluates a consumed reference"
            );
        }
        // A consumed reference inside a to_string argument yields the real
        // evaluated value, so the call is not refused.
        assert!(
            matches!(
                select_json("to_string(sort_by(items, &v)[0].v)", &response),
                SelectorResult::Match(Value::String(ref text)) if text == "1"
            ),
            "to_string over consumed references must survive"
        );
        // The same holds across a pipe: the reference is consumed on the
        // left, the call stringifies real data on the right.
        assert!(
            matches!(
                select_json("sort_by(items, &v) | to_string([0].v)", &response),
                SelectorResult::Match(Value::String(ref text)) if text == "1"
            ),
            "to_string piped from consumed references must survive"
        );
    }

    fn selector_result_name(result: &SelectorResult) -> &'static str {
        match result {
            SelectorResult::Invalid => "invalid",
            SelectorResult::RuntimeFailure => "runtime-failure",
            SelectorResult::NoMatch => "no-match",
            SelectorResult::Match(_) => "match",
        }
    }

    /// Truthy malformed choice/text/message/delta shapes without
    /// later usable text are declined as a parse miss. The oracle's unguarded
    /// `.get` raises AttributeError on non-object choice/message/delta shapes,
    /// and its plain dataclass accepts non-string text/content until the
    /// token-count join raises TypeError; native keeps a structured miss and
    /// the received wire instead .
    #[test]
    fn auto_detect_declines_malformed_choice_shapes_without_later_text() {
        for body in [
            json!({"choices": ["wired"]}),
            json!({"choices": [{"text": 5}]}),
            json!({"choices": [{"text": true}]}),
            json!({"choices": [{"text": ["a", "b"]}]}),
            json!({"choices": [{"message": "oops"}]}),
            json!({"choices": [{"delta": "oops"}]}),
            json!({"choices": [{"message": {"content": 5}}]}),
            json!({"choices": [{"delta": {"content": 5}}]}),
        ] {
            assert_eq!(auto_detect(&body).unwrap(), None, "{body}");
        }
    }

    /// Auto-detection refuses a bare `embeddings`/
    /// `embedding` batch with a malformed member instead of reporting the
    /// surviving members as if they were the whole batch.
    #[test]
    fn auto_detect_refuses_a_bare_batch_with_a_malformed_member() {
        for body in [
            json!({"embeddings": [[0.1], "oops"]}),
            json!({"embeddings": [[], [1]]}),
            json!({"embedding": [[0.1], null]}),
        ] {
            assert!(
                matches!(auto_detect(&body), Err(EndpointError::InvalidResponse(_))),
                "{body} must be refused"
            );
        }
        assert_eq!(
            auto_detect(&json!({"embeddings": [[0.1], [0.2]]})).unwrap(),
            Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.1].into(), vec![0.2].into()],
            })
        );
    }

    /// The refusal is gated on the oracle's batch signal (first member is a
    /// list). A garbage array whose first member is not a list is not a batch,
    /// so it must keep falling through to the other auto-detected shapes.
    #[test]
    fn auto_detect_leaves_a_non_batch_root_array_alone() {
        assert_eq!(
            auto_detect(&json!({"embeddings": ["a", "b"], "text": "hi"})).unwrap(),
            Some(ResponseData::Text { text: "hi".into() })
        );
        assert_eq!(auto_detect(&json!({"embeddings": [null]})).unwrap(), None);
    }
}
