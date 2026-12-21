// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP header composition.

use crate::env::{BoolValueRedaction, EnvError, parse_python_bool};
use crate::model::exchange::measure::ErrorDetails;
use http::HeaderValue;

use crate::transport_http_wire::client::wire_headers::{
    HeaderDict, WireHeaders, WireName, header_value, known,
};
use crate::transport_http_wire::models::{BodyEncoding, RequestConfig};

/// Name of the `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID` env var.
///
/// @env type: bool
/// @env default: const
/// @env description: Opt-in: derives X-Dynamo-Session-ID (and X-Dynamo-Parent-Session-ID) from the request correlation ID. Accepts pydantic's boolean spellings (1/true/t/yes/y/on, case-insensitive, no whitespace); the six false spellings disable it. Unset leaves it disabled; invalid or non-Unicode values reject composed HTTP requests (including downloads and readiness, but not metrics scrapes) without echoing the value. Read once at transport-construction time, not per request.
const DYNAMO_SESSION_ID_FROM_CORRELATION_ID_ENV: &str =
    "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID";
const DEFAULT_DYNAMO_SESSION_ID_FROM_CORRELATION_ID: bool = false;

/// Read the `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID` opt-in
/// toggle. Mirrors Python's `Environment.HTTP` settings, which are likewise
/// plain env-var-gated globals rather than per-endpoint Config v2 surface.
/// Read once into a [`HeaderPolicy`] at transport construction, not per
/// request, so [`HeaderPolicy::compose`] stays a pure function of its
/// arguments and is unit-testable without mutating process env.
pub fn dynamo_session_id_from_correlation_id_enabled() -> Result<bool, EnvError> {
    env_flag(
        DYNAMO_SESSION_ID_FROM_CORRELATION_ID_ENV,
        DEFAULT_DYNAMO_SESSION_ID_FROM_CORRELATION_ID,
    )
}

/// Name of the `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID` env var.
///
/// @env type: bool
/// @env default: const
/// @env description: Opt-in: sends X-Session-ID ADDITIVELY alongside the correlation header (distinct from --session-header, which RENAMES the single correlation header), for routers that require a dedicated X-Session-ID session-affinity header. Accepts pydantic's boolean spellings (1/true/t/yes/y/on, case-insensitive, no whitespace); the six false spellings disable it. Unset leaves it disabled; invalid or non-Unicode values reject composed HTTP requests (including downloads and readiness, but not metrics scrapes) without echoing the value. Read once at transport construction.
const X_SESSION_ID_FROM_CORRELATION_ID_ENV: &str = "AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID";
const DEFAULT_X_SESSION_ID_FROM_CORRELATION_ID: bool = false;

/// Read the `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID` opt-in toggle.
/// When enabled, `X-Session-ID` is sent ADDITIVELY alongside the correlation
/// header (distinct from `--session-header`, which RENAMES the single
/// correlation header). Use this when an external router requires an
/// `X-Session-ID` session-affinity header. Read once at transport construction.
pub fn x_session_id_from_correlation_id_enabled() -> Result<bool, EnvError> {
    env_flag(
        X_SESSION_ID_FROM_CORRELATION_ID_ENV,
        DEFAULT_X_SESSION_ID_FROM_CORRELATION_ID,
    )
}

/// Name of the `AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID` env var.
///
/// @env type: bool
/// @env default: const
/// @env description: Opt-in: sends X-SMG-Routing-Key ADDITIVELY with the stable correlation value, for the SGLang Model Gateway manual routing policy (co-locates a session's requests on one worker). Accepts pydantic's boolean spellings (1/true/t/yes/y/on, case-insensitive, no whitespace); the six false spellings disable it. Unset leaves it disabled; invalid or non-Unicode values reject composed HTTP requests (including downloads and readiness, but not metrics scrapes) without echoing the value. Read once at transport construction.
const X_SMG_ROUTING_KEY_FROM_CORRELATION_ID_ENV: &str =
    "AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID";
const DEFAULT_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID: bool = false;

/// Read the `AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID` opt-in toggle.
/// When enabled, `X-SMG-Routing-Key` is sent ADDITIVELY with the stable
/// correlation value for the SGLang Model Gateway manual routing policy
/// (co-locates a session's requests on one worker). Read once at construction.
pub fn x_smg_routing_key_from_correlation_id_enabled() -> Result<bool, EnvError> {
    env_flag(
        X_SMG_ROUTING_KEY_FROM_CORRELATION_ID_ENV,
        DEFAULT_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID,
    )
}

/// Read a strict Pydantic boolean without treating invalid input as unset.
fn env_flag(name: &'static str, default: bool) -> Result<bool, EnvError> {
    env_flag_override(name).map(|value| value.unwrap_or(default))
}

fn env_flag_override(name: &'static str) -> Result<Option<bool>, EnvError> {
    // Invalid values are omitted from diagnostics rather than treated as
    // unset, even though these toggles are not credentials.
    crate::env::read_raw(name)
        .map_err(|_| EnvError::new(name, "non-Unicode boolean value"))?
        .map(|value| parse_python_bool(name, &value, BoolValueRedaction::Redact))
        .transpose()
}

/// Name of the `AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID` env var.
///
/// @env type: bool
/// @env default: true for generic, graph, and AgentPerf v2 runs; false for other agentic replay
/// @env description: Derives X-Session-Affinity from the request correlation ID. Generic HTTP, graph execution and AgentPerf v2 (scenario agentperf-v2) default on; other agentic replay defaults off to match the v1.0.12 harness for AgentX export identity, unlike AgentX 1.1's derived-affinity default. An explicit pydantic boolean overrides either run default (case-insensitive, no whitespace). False leaves the endpoint-authored value untouched; true derives the authoritative header. Invalid or non-Unicode values reject composed HTTP requests without echoing the value. The explicit override is cached once per process and the effective policy is fixed at transport construction. Metrics scrapes bypass this composer.
const SESSION_AFFINITY_FROM_CORRELATION_ID_ENV: &str =
    "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID";

/// Whether AIPerf derives the router-facing `X-Session-Affinity` header.
///
/// Generic HTTP, graph execution and AgentPerf v2 pass `true`; other agentic
/// replay passes `false`. The workload scenario selects that run default.
/// An explicit environment value overrides either default.
/// Disabled derivation leaves endpoint-authored values untouched.
///
/// Only the explicit override is cached per process, preserving the distinction
/// between an unset variable and explicit `true`. Each transport fixes its
/// effective policy at construction rather than reading the environment per request.
pub fn session_affinity_header_enabled(default: bool) -> Result<bool, EnvError> {
    static OVERRIDE: std::sync::LazyLock<Result<Option<bool>, EnvError>> =
        std::sync::LazyLock::new(|| env_flag_override(SESSION_AFFINITY_FROM_CORRELATION_ID_ENV));
    OVERRIDE
        .as_ref()
        .copied()
        .map(|value| value.unwrap_or(default))
        .map_err(|error| EnvError::new(error.var(), error.message()))
}

/// Validate correlation-header settings at command startup, before any run work.
/// This uncached check does not initialize the process-wide affinity policy.
pub fn validate_correlation_header_env() -> Result<(), EnvError> {
    for (name, default) in [
        (SESSION_AFFINITY_FROM_CORRELATION_ID_ENV, true),
        (
            X_SESSION_ID_FROM_CORRELATION_ID_ENV,
            DEFAULT_X_SESSION_ID_FROM_CORRELATION_ID,
        ),
        (
            X_SMG_ROUTING_KEY_FROM_CORRELATION_ID_ENV,
            DEFAULT_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID,
        ),
        (
            DYNAMO_SESSION_ID_FROM_CORRELATION_ID_ENV,
            DEFAULT_DYNAMO_SESSION_ID_FROM_CORRELATION_ID,
        ),
    ] {
        env_flag(name, default)?;
    }
    Ok(())
}

/// The transport's fixed contribution to every composed HTTP request's headers,
/// resolved once at construction. [`compose`](Self::compose) is the one header
/// composer every request entrypoint uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderPolicy {
    /// Invalid environment input prevents any HTTP header composition.
    pub(crate) env_error: Option<String>,
    /// The `User-Agent` value.
    pub user_agent: String,
    /// `--session-header`: the name that replaces `X-Correlation-ID`.
    pub session_header: Option<String>,
    /// Derive `X-Session-Affinity` (on unless disabled; see
    /// [`session_affinity_header_enabled`]).
    pub session_affinity: bool,
    /// Derive `X-Session-ID` (see [`x_session_id_from_correlation_id_enabled`]).
    pub x_session_id: bool,
    /// Derive `X-SMG-Routing-Key` (see
    /// [`x_smg_routing_key_from_correlation_id_enabled`]).
    pub x_smg_routing_key: bool,
    /// Derive the Dynamo session headers (see
    /// [`dynamo_session_id_from_correlation_id_enabled`]).
    pub dynamo_session_id: bool,
}

impl HeaderPolicy {
    /// The policy the process environment selects, sending `user_agent`.
    pub fn from_env(user_agent: impl Into<String>) -> Self {
        // Constructors remain infallible. Retain the first configuration error
        // and reject all composed HTTP requests before dispatch. Metrics
        // scrapes bypass this composer and remain unaffected.
        let mut env_error = None;
        let mut resolve = |result: Result<bool, EnvError>| match result {
            Ok(value) => value,
            Err(error) => {
                env_error.get_or_insert_with(|| error.to_string());
                false
            }
        };
        let session_affinity = resolve(session_affinity_header_enabled(true));
        let x_session_id = resolve(x_session_id_from_correlation_id_enabled());
        let x_smg_routing_key = resolve(x_smg_routing_key_from_correlation_id_enabled());
        let dynamo_session_id = resolve(dynamo_session_id_from_correlation_id_enabled());
        Self {
            user_agent: user_agent.into(),
            session_header: None,
            session_affinity,
            x_session_id,
            x_smg_routing_key,
            dynamo_session_id,
            env_error,
        }
    }

    /// Resolve a run-scoped default without overriding an explicit environment value.
    pub(crate) fn set_session_affinity_default(&mut self, default: bool) {
        match session_affinity_header_enabled(default) {
            Ok(enabled) => self.session_affinity = enabled,
            Err(error) => {
                self.env_error.get_or_insert_with(|| error.to_string());
                self.session_affinity = false;
            }
        }
    }

    /// Compose one HTTP request's final header set.
    ///
    /// Stage one is the oracle's `BaseTransport.build_headers` dict, keyed by
    /// exact spelling: `User-Agent`, `X-Request-ID`, the correlation header,
    /// the authored headers (endpoint `-H`/auth, then per-turn extras, already
    /// merged in `authored`), the transport headers (`Accept`, and
    /// `Content-Type` from the typed [`BodyEncoding`] — never from an authored
    /// value), then the derived session headers, each stripping every case
    /// variant and appending. Stage two is aiohttp's case-insensitive fold
    /// (first position, last spelling and value), its automatic
    /// `Accept: */*` when no `Accept` is present, and a multipart body's
    /// `Content-Length`/`Content-Type`, which aiohttp derives from the form.
    pub fn compose(
        &self,
        cfg: &RequestConfig,
        authored: &HeaderDict,
        streaming: bool,
        body_len: usize,
    ) -> Result<WireHeaders, ErrorDetails> {
        if let Some(message) = &self.env_error {
            return Err(ErrorDetails {
                kind: crate::model::exchange::measure::ErrorKind::Other,
                code: None,
                message: message.clone(),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            });
        }
        // The oracle guards these with Python truthiness.
        let request_id = cfg.request_id.as_deref().filter(|id| !id.is_empty());
        let correlation_id = cfg.correlation_id.as_deref().filter(|id| !id.is_empty());

        let mut dict = HeaderDict::with_capacity(authored.len() + 8);
        dict.set(
            known::USER_AGENT,
            header_value(&self.user_agent, "User-Agent")?,
        );
        if let Some(request_id) = request_id {
            dict.set(
                known::X_REQUEST_ID,
                header_value(request_id, "X-Request-ID")?,
            );
        }
        // Parse the correlation value once: the same bytes feed the correlation
        // header and every derived session header, and a second parse would
        // allocate an identical value again.
        let mut correlation_value = None;
        if let Some(correlation_id) = correlation_id {
            let name = match self.session_header.as_deref() {
                Some(name) => WireName::parse(name)?,
                None => known::X_CORRELATION_ID,
            };
            let value = header_value(correlation_id, "the correlation header")?;
            dict.set(name, value.clone());
            correlation_value = Some(value);
        }
        dict.update(authored);
        self.transport_headers(&mut dict, cfg, streaming, request_id)?;

        // Derived session headers last, so endpoint, per-turn and transport
        // headers cannot overwrite them; every caller spelling is stripped
        // first because the dict is keyed by exact spelling.
        match correlation_value {
            Some(value) => {
                // `X-Session-ID` is additive (distinct from `--session-header`,
                // which renames the correlation header).
                if self.x_session_id {
                    derive(&mut dict, known::X_SESSION_ID, value.clone());
                }
                if self.session_affinity {
                    derive(&mut dict, known::X_SESSION_AFFINITY, value.clone());
                }
                if self.x_smg_routing_key {
                    derive(&mut dict, known::X_SMG_ROUTING_KEY, value.clone());
                }
                if self.dynamo_session_id {
                    dict.remove_ignore_case(known::X_DYNAMO_PARENT_SESSION_ID.name());
                    derive(&mut dict, known::X_DYNAMO_SESSION_ID, value);
                    if let Some(parent) = cfg
                        .parent_correlation_id
                        .as_deref()
                        .filter(|parent| !parent.is_empty())
                    {
                        dict.set(
                            known::X_DYNAMO_PARENT_SESSION_ID,
                            header_value(parent, "X-Dynamo-Parent-Session-ID")?,
                        );
                    }
                }
            }
            // Without a correlation ID there is nothing to derive affinity
            // from, and a stale authored value must not pin the request.
            None if self.session_affinity => {
                dict.remove_ignore_case(known::X_SESSION_AFFINITY.name());
            }
            None => {}
        }

        let mut wire = dict.collapse();
        wire.insert_if_absent(known::ACCEPT, HeaderValue::from_static("*/*"));
        if let BodyEncoding::Multipart { content_type } = &cfg.body_encoding {
            let value = header_value(content_type, "Content-Type")?;
            // aiohttp derives a form body's headers after every authored
            // one, but keeps an authored `Content-Type` whose boundary cannot
            // match the encoded body; that value is replaced in place so the
            // request stays parseable.
            if !wire.contains(known::CONTENT_TYPE.name()) {
                wire.insert(known::CONTENT_LENGTH, HeaderValue::from(body_len));
            }
            wire.insert(known::CONTENT_TYPE, value);
        }
        Ok(wire)
    }

    /// `AioHttpTransport.get_transport_headers`, or the SageMaker transport's
    /// header set when the endpoint binding selected SageMaker routing.
    fn transport_headers(
        &self,
        dict: &mut HeaderDict,
        cfg: &RequestConfig,
        streaming: bool,
        request_id: Option<&str>,
    ) -> Result<(), ErrorDetails> {
        let Some(routing) = cfg.sagemaker.as_ref() else {
            dict.set(
                known::ACCEPT,
                HeaderValue::from_static(if streaming {
                    "text/event-stream"
                } else {
                    "application/json"
                }),
            );
            if cfg.body_encoding == BodyEncoding::Json {
                dict.set(
                    known::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
            }
            return Ok(());
        };
        // Streaming sends no transport `Accept` of its own — aiohttp fills
        // `*/*` only when the name is absent — and carries
        // `X-Amzn-SageMaker-Accept: application/json`, so a user `-H Accept`
        // survives streaming. Multipart is unreachable under SageMaker: the
        // required SigV4 signing rejects it at validation.
        if streaming {
            dict.set(
                known::X_AMZN_SAGEMAKER_ACCEPT,
                HeaderValue::from_static("application/json"),
            );
        } else {
            dict.set(known::ACCEPT, HeaderValue::from_static("application/json"));
        }
        dict.set(
            known::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        // Python truthiness: an explicitly empty member sends no header.
        let present = |value: &Option<String>| value.clone().filter(|value| !value.is_empty());
        if let Some(component) = present(&routing.inference_component_name) {
            dict.set(
                known::X_AMZN_SAGEMAKER_INFERENCE_COMPONENT,
                header_value(&component, "X-Amzn-SageMaker-Inference-Component")?,
            );
        }
        if let Some(variant) = present(&routing.target_variant) {
            dict.set(
                known::X_AMZN_SAGEMAKER_TARGET_VARIANT,
                header_value(&variant, "X-Amzn-SageMaker-Target-Variant")?,
            );
        }
        // TargetModel exists only on the non-streaming operation's input
        // shape; it is never derived from the model name.
        if !streaming && let Some(target_model) = present(&routing.target_model) {
            dict.set(
                known::X_AMZN_SAGEMAKER_TARGET_MODEL,
                header_value(&target_model, "X-Amzn-SageMaker-Target-Model")?,
            );
        }
        // Always the request id: it correlates an AIPerf record with
        // SageMaker's captured inference data.
        if let Some(request_id) = request_id {
            dict.set(
                known::X_AMZN_SAGEMAKER_INFERENCE_ID,
                header_value(request_id, "X-Amzn-SageMaker-Inference-Id")?,
            );
        }
        Ok(())
    }
}

/// Strip every caller spelling of a derived header, then append it.
fn derive(dict: &mut HeaderDict, name: WireName, value: HeaderValue) {
    dict.remove_ignore_case(name.name());
    dict.set(name, value);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport_http_wire::models::RequestConfig;

    #[test]
    fn env_toggles_accept_the_python_boolean_spellings() {
        for value in ["0", "false", "f", "no", "n", "off"] {
            assert!(!parse_python_bool("BOOL", value, BoolValueRedaction::Redact).unwrap());
        }
        for value in ["1", "true", "t", "yes", "y", "on"] {
            assert!(parse_python_bool("BOOL", value, BoolValueRedaction::Redact).unwrap());
        }
        for value in [" 0 ", " true", "maybe"] {
            assert!(parse_python_bool("BOOL", value, BoolValueRedaction::Redact).is_err());
        }
    }

    /// Serializes the four `AIPERF_HTTP_X_*`-mutating tests below. These
    /// functions are uncached (unlike `session_affinity_header_enabled`,
    /// which memoizes behind a process-wide `LazyLock` and is intentionally
    /// left untested against live env mutation here), so each read reflects
    /// the current process environment.
    static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clear(name: &str) {
        unsafe { std::env::remove_var(name) };
    }

    #[test]
    fn dynamo_session_id_env_toggle_accepts_pydantic_true_spellings() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear(DYNAMO_SESSION_ID_FROM_CORRELATION_ID_ENV);
        assert!(!dynamo_session_id_from_correlation_id_enabled().unwrap());
        for value in ["1", "true", "T", "yes", "Y", "on"] {
            unsafe { std::env::set_var(DYNAMO_SESSION_ID_FROM_CORRELATION_ID_ENV, value) };
            assert!(
                dynamo_session_id_from_correlation_id_enabled().unwrap(),
                "{value:?} must enable the toggle"
            );
        }
        clear(DYNAMO_SESSION_ID_FROM_CORRELATION_ID_ENV);
    }

    #[test]
    fn x_session_id_env_toggle_accepts_pydantic_true_spellings() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear(X_SESSION_ID_FROM_CORRELATION_ID_ENV);
        assert!(!x_session_id_from_correlation_id_enabled().unwrap());
        unsafe { std::env::set_var(X_SESSION_ID_FROM_CORRELATION_ID_ENV, "1") };
        assert!(x_session_id_from_correlation_id_enabled().unwrap());
        clear(X_SESSION_ID_FROM_CORRELATION_ID_ENV);
    }

    #[test]
    fn x_smg_routing_key_env_toggle_accepts_pydantic_true_spellings() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear(X_SMG_ROUTING_KEY_FROM_CORRELATION_ID_ENV);
        assert!(!x_smg_routing_key_from_correlation_id_enabled().unwrap());
        unsafe { std::env::set_var(X_SMG_ROUTING_KEY_FROM_CORRELATION_ID_ENV, "yes") };
        assert!(x_smg_routing_key_from_correlation_id_enabled().unwrap());
        clear(X_SMG_ROUTING_KEY_FROM_CORRELATION_ID_ENV);
    }

    #[test]
    fn env_flag_accepts_strict_boolean_spellings_directly() {
        // Exercises the uncached `env_flag` helper directly, through
        // a variable name distinct from `AIPERF_HTTP_X_SESSION_AFFINITY_FROM_
        // CORRELATION_ID`: that name is also read by
        // `session_affinity_header_enabled`, which memoizes behind a
        // process-wide `LazyLock` shared with the crate's transport tests
        // (via `HeaderPolicy::from_env`) — mutating it here would risk racing that
        // cache's first initialization under parallel test execution.
        const TEST_ONLY_FLAG: &str = "AIPERF_HTTP_X_TEST_ONLY_DISABLE_FLAG";
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear(TEST_ONLY_FLAG);
        assert!(env_flag(TEST_ONLY_FLAG, true).unwrap());
        for value in ["0", "false", "F", "no", "N", "off"] {
            unsafe { std::env::set_var(TEST_ONLY_FLAG, value) };
            assert!(
                !env_flag(TEST_ONLY_FLAG, true).unwrap(),
                "{value:?} must be treated as disabling"
            );
        }
        for value in ["1", "true", "T", "yes", "Y", "on"] {
            unsafe { std::env::set_var(TEST_ONLY_FLAG, value) };
            assert!(env_flag(TEST_ONLY_FLAG, false).unwrap());
        }
        for value in ["maybe", " true", " 0 ", "", "true\n"] {
            unsafe { std::env::set_var(TEST_ONLY_FLAG, value) };
            let error = env_flag(TEST_ONLY_FLAG, true).unwrap_err();
            assert_eq!(error.var(), TEST_ONLY_FLAG);
            assert!(!error.message().contains(&format!("{value:?}")));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            unsafe {
                std::env::set_var(
                    TEST_ONLY_FLAG,
                    std::ffi::OsString::from_vec(b"secret\xff".to_vec()),
                )
            };
            let error = env_flag(TEST_ONLY_FLAG, true).unwrap_err();
            assert_eq!(error.message(), "non-Unicode boolean value");
        }
        clear(TEST_ONLY_FLAG);
    }

    fn policy() -> HeaderPolicy {
        HeaderPolicy {
            env_error: None,
            user_agent: "aiperf/test".to_owned(),
            session_header: None,
            session_affinity: true,
            x_session_id: false,
            x_smg_routing_key: false,
            dynamo_session_id: false,
        }
    }

    fn authored(entries: &[(&str, &str)]) -> HeaderDict {
        HeaderDict::from_header_list(&crate::model::exchange::headers::HeaderList::from_iter(
            entries.iter().copied(),
        ))
        .unwrap()
    }

    /// `Name: value` lines in wire order, with wire spellings.
    fn wire(headers: &WireHeaders) -> Vec<String> {
        headers
            .entries()
            .map(|(name, value)| {
                format!(
                    "{}: {}",
                    String::from_utf8_lossy(name.spelling()),
                    value.to_str().unwrap()
                )
            })
            .collect()
    }

    fn compose(
        policy: &HeaderPolicy,
        cfg: &RequestConfig,
        authored_headers: &[(&str, &str)],
        streaming: bool,
    ) -> Vec<String> {
        wire(
            &policy
                .compose(cfg, &authored(authored_headers), streaming, 2)
                .unwrap(),
        )
    }

    /// The oracle's streaming chat head, pinned on its aiohttp wire.
    #[test]
    fn streaming_chat_head_is_the_oracle_order() {
        let cfg = RequestConfig::new("http://h/x")
            .request_id("req-1")
            .correlation_id("sess-1");
        assert_eq!(
            compose(&policy(), &cfg, &[("X-B", "bee"), ("X-A", "ay")], true),
            [
                "User-Agent: aiperf/test",
                "X-Request-ID: req-1",
                "X-Correlation-ID: sess-1",
                "X-B: bee",
                "X-A: ay",
                "Accept: text/event-stream",
                "Content-Type: application/json",
                "X-Session-Affinity: sess-1",
            ]
        );
    }

    #[test]
    fn non_streaming_accept_is_json() {
        let cfg = RequestConfig::new("http://h/x");
        assert_eq!(
            compose(&policy(), &cfg, &[], false),
            [
                "User-Agent: aiperf/test",
                "Accept: application/json",
                "Content-Type: application/json",
            ]
        );
    }

    /// `-H accept:custom`: the transport's exact `Accept` is a new dict key,
    /// and aiohttp's fold keeps the authored position with the transport's
    /// spelling and value.
    #[test]
    fn transport_accept_wins_in_spelling_and_value() {
        let cfg = RequestConfig::new("http://h/x");
        assert_eq!(
            compose(&policy(), &cfg, &[("accept", "custom"), ("X-A", "1")], true),
            [
                "User-Agent: aiperf/test",
                "Accept: text/event-stream",
                "X-A: 1",
                "Content-Type: application/json",
            ]
        );
    }

    /// Two authored case variants: the transport assigns the exact `Accept`
    /// key in place, so the lowercase variant stays last in dict order and
    /// wins the fold — exactly what the oracle sends.
    #[test]
    fn authored_case_variants_fold_after_the_transport_update() {
        let cfg = RequestConfig::new("http://h/x");
        assert_eq!(
            compose(&policy(), &cfg, &[("Accept", "x"), ("accept", "y")], true),
            [
                "User-Agent: aiperf/test",
                "accept: y",
                "Content-Type: application/json",
            ]
        );
    }

    /// The JSON body's typed encoding decides `Content-Type`; an authored
    /// multipart value cannot switch it.
    #[test]
    fn json_content_type_ignores_an_authored_multipart_value() {
        let cfg = RequestConfig::new("http://h/x");
        assert_eq!(
            compose(
                &policy(),
                &cfg,
                &[("Content-Type", "multipart/form-data; boundary=bogus")],
                false,
            ),
            [
                "User-Agent: aiperf/test",
                "Content-Type: application/json",
                "Accept: application/json",
            ]
        );
        assert_eq!(
            compose(
                &policy(),
                &cfg,
                &[("content-type", "multipart/form-data; boundary=bogus")],
                false,
            ),
            [
                "User-Agent: aiperf/test",
                "Content-Type: application/json",
                "Accept: application/json",
            ]
        );
    }

    /// A multipart body sends no transport `Content-Type`; aiohttp derives
    /// `Content-Length` then `Content-Type` from the form after every other
    /// header.
    #[test]
    fn multipart_body_headers_follow_the_form_encoder() {
        let cfg = RequestConfig::new("http://h/x")
            .correlation_id("sess-1")
            .body_encoding(BodyEncoding::Multipart {
                content_type: "multipart/form-data; boundary=real".to_owned(),
            });
        assert_eq!(
            compose(&policy(), &cfg, &[("X-A", "1")], false),
            [
                "User-Agent: aiperf/test",
                "X-Correlation-ID: sess-1",
                "X-A: 1",
                "Accept: application/json",
                "X-Session-Affinity: sess-1",
                "Content-Length: 2",
                "Content-Type: multipart/form-data; boundary=real",
            ]
        );
        // An authored value keeps its position but carries the encoder's
        // boundary, so the body stays parseable.
        assert_eq!(
            compose(
                &policy(),
                &cfg,
                &[("content-type", "multipart/form-data; boundary=bogus")],
                false,
            ),
            [
                "User-Agent: aiperf/test",
                "X-Correlation-ID: sess-1",
                "Content-Type: multipart/form-data; boundary=real",
                "Accept: application/json",
                "X-Session-Affinity: sess-1",
            ]
        );
    }

    #[test]
    fn session_header_renames_the_correlation_header() {
        let policy = HeaderPolicy {
            session_header: Some("X-Session".to_owned()),
            ..policy()
        };
        let cfg = RequestConfig::new("http://h/x").correlation_id("sess-1");
        assert_eq!(compose(&policy, &cfg, &[], true)[1], "X-Session: sess-1");
    }

    #[test]
    fn endpoint_headers_win_over_base() {
        let cfg = RequestConfig::new("http://h/x");
        assert_eq!(
            compose(&policy(), &cfg, &[("User-Agent", "override")], true)[0],
            "User-Agent: override"
        );
    }

    /// `X-Session-ID` precedes `X-Session-Affinity`, as in the oracle;
    /// both strip caller variants and append.
    #[test]
    fn derived_session_headers_follow_the_oracle_order() {
        let policy = HeaderPolicy {
            x_session_id: true,
            x_smg_routing_key: true,
            dynamo_session_id: true,
            ..policy()
        };
        let cfg = RequestConfig::new("http://h/x")
            .correlation_id("child-1")
            .parent_correlation_id("parent-1");
        assert_eq!(
            compose(
                &policy,
                &cfg,
                &[
                    ("x-session-affinity", "stale"),
                    ("X-SESSION-ID", "stale"),
                    ("x-dynamo-session-id", "stale"),
                    ("X-DYNAMO-PARENT-SESSION-ID", "stale"),
                    ("X-A", "1"),
                ],
                true,
            ),
            [
                "User-Agent: aiperf/test",
                "X-Correlation-ID: child-1",
                "X-A: 1",
                "Accept: text/event-stream",
                "Content-Type: application/json",
                "X-Session-ID: child-1",
                "X-Session-Affinity: child-1",
                "X-SMG-Routing-Key: child-1",
                "X-Dynamo-Session-ID: child-1",
                "X-Dynamo-Parent-Session-ID: parent-1",
            ]
        );
    }

    #[test]
    fn opt_in_session_headers_are_off_by_default() {
        let cfg = RequestConfig::new("http://h/x").correlation_id("sess-1");
        let headers = compose(&policy(), &cfg, &[], true);
        for absent in ["X-Session-ID", "X-SMG-Routing-Key", "X-Dynamo-Session-ID"] {
            assert!(
                headers.iter().all(|line| !line.starts_with(absent)),
                "{absent} in {headers:?}"
            );
        }
    }

    #[test]
    fn session_affinity_removes_authored_variants_without_correlation_id() {
        let cfg = RequestConfig::new("http://h/x");
        let headers = compose(
            &policy(),
            &cfg,
            &[
                ("x-session-affinity", "stale-lowercase"),
                ("X-Session-Affinity", "stale-canonical"),
            ],
            true,
        );
        assert!(
            headers
                .iter()
                .all(|line| !line.to_ascii_lowercase().starts_with("x-session-affinity")),
            "affinity must be absent without a correlation ID: {headers:?}"
        );
    }

    /// The switch turns off AIPerf's derivation; it does not forbid an
    /// endpoint from authoring its own affinity header.
    #[test]
    fn disabled_session_affinity_leaves_authored_headers_untouched() {
        let policy = HeaderPolicy {
            session_affinity: false,
            ..policy()
        };
        let cfg = RequestConfig::new("http://h/x").correlation_id("sess-1");
        assert!(
            compose(&policy, &cfg, &[("x-session-affinity", "authored")], true)
                .contains(&"x-session-affinity: authored".to_owned())
        );
        assert!(
            compose(&policy, &cfg, &[], true)
                .iter()
                .all(|line| !line.starts_with("X-Session-Affinity"))
        );
    }

    #[test]
    fn empty_identifiers_send_nothing_like_python_truthiness() {
        let cfg = RequestConfig::new("http://h/x")
            .request_id("")
            .correlation_id("");
        assert_eq!(
            compose(&policy(), &cfg, &[], true),
            [
                "User-Agent: aiperf/test",
                "Accept: text/event-stream",
                "Content-Type: application/json",
            ]
        );
    }

    #[test]
    fn sagemaker_streaming_lets_aiohttp_fill_accept_last() {
        let cfg = RequestConfig {
            sagemaker: Some(crate::model::exchange::endpoint::SageMakerRouting::default()),
            ..RequestConfig::new("http://h/x").request_id("req-1")
        };
        assert_eq!(
            compose(&policy(), &cfg, &[], true),
            [
                "User-Agent: aiperf/test",
                "X-Request-ID: req-1",
                "X-Amzn-SageMaker-Accept: application/json",
                "Content-Type: application/json",
                "X-Amzn-SageMaker-Inference-Id: req-1",
                "Accept: */*",
            ]
        );
        assert_eq!(
            compose(&policy(), &cfg, &[("Accept", "text/plain")], true)[2],
            "Accept: text/plain"
        );
    }

    #[test]
    fn invalid_session_header_fails_closed() {
        let policy = HeaderPolicy {
            session_header: Some("bad name".to_owned()),
            ..policy()
        };
        let cfg = RequestConfig::new("http://h/x").correlation_id("sess-1");
        let error = policy
            .compose(&cfg, &HeaderDict::new(), true, 0)
            .unwrap_err();
        assert!(
            error.message.contains("invalid request header name"),
            "{error:?}"
        );
    }
}
