// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_workloads::timing::PhaseConfig;

use super::*;

#[test]
fn native_otel_endpoint_normalizes_metrics_path() {
    let root = native_otel_endpoint("http://collector.test?tenant=one").expect("root endpoint");
    assert_eq!(root.as_str(), "http://collector.test/v1/metrics?tenant=one");

    let prefixed = native_otel_endpoint("http://collector.test/otel/").expect("prefix endpoint");
    assert_eq!(prefixed.as_str(), "http://collector.test/otel/v1/metrics");

    assert!(native_otel_endpoint("http://collector.test#fragment").is_err());
}

#[test]
fn root_url_normalizes_to_v1_metrics() {
    assert_eq!(
        native_otel_endpoint("http://collector:4318")
            .unwrap()
            .as_str(),
        "http://collector:4318/v1/metrics"
    );
}

#[test]
fn trailing_slash_normalizes_to_v1_metrics() {
    assert_eq!(
        native_otel_endpoint("http://collector:4318/")
            .unwrap()
            .as_str(),
        "http://collector:4318/v1/metrics"
    );
}

#[test]
fn existing_v1_metrics_path_is_left_unchanged() {
    assert_eq!(
        native_otel_endpoint("http://collector:4318/v1/metrics")
            .unwrap()
            .as_str(),
        "http://collector:4318/v1/metrics"
    );
}

#[test]
fn custom_prefix_appends_v1_metrics_via_path_segments() {
    assert_eq!(
        native_otel_endpoint("http://collector:4318/otel-gateway")
            .unwrap()
            .as_str(),
        "http://collector:4318/otel-gateway/v1/metrics"
    );
}

#[test]
fn custom_prefix_with_trailing_slash_does_not_double_slash() {
    assert_eq!(
        native_otel_endpoint("http://collector:4318/otel-gateway/")
            .unwrap()
            .as_str(),
        "http://collector:4318/otel-gateway/v1/metrics"
    );
}

#[test]
fn percent_encoded_path_segments_survive_normalization() {
    let out = native_otel_endpoint("http://collector:4318/team%2Fa").unwrap();
    assert!(out.as_str().contains("team%2Fa"));
    assert!(out.as_str().ends_with("/v1/metrics"));
}

#[test]
fn query_parameters_are_preserved_and_untouched_by_path_normalization() {
    let out = native_otel_endpoint("http://collector:4318/otel?tenant=acme&key=abc").unwrap();
    assert_eq!(out.query(), Some("tenant=acme&key=abc"));
    assert!(out.path().ends_with("/v1/metrics"));
}

#[test]
fn fragment_is_rejected() {
    assert!(native_otel_endpoint("http://collector:4318/v1/metrics#frag").is_err());
}

#[test]
fn non_http_scheme_is_rejected() {
    assert!(native_otel_endpoint("ftp://collector:4318/v1/metrics").is_err());
}

/// Python parity: a scheme-less `host[:port]` value defaults to `http://`
/// rather than parsing as a URL whose scheme is the hostname.
#[test]
fn bare_host_port_defaults_to_http() {
    assert_eq!(
        native_otel_endpoint("collector:4318").unwrap().as_str(),
        "http://collector:4318/v1/metrics"
    );
    assert_eq!(
        native_otel_endpoint("collector").unwrap().as_str(),
        "http://collector/v1/metrics"
    );
    assert_eq!(
        native_otel_endpoint("collector:4318/otel-gateway")
            .unwrap()
            .as_str(),
        "http://collector:4318/otel-gateway/v1/metrics"
    );
}

/// Python parity: surrounding whitespace is stripped before parsing, so a
/// padded `--otel-url` names the same endpoint as the unpadded value.
#[test]
fn padded_url_is_trimmed() {
    assert_eq!(
        native_otel_endpoint("  http://collector:4318  ")
            .unwrap()
            .as_str(),
        "http://collector:4318/v1/metrics"
    );
    assert_eq!(
        native_otel_endpoint("\tcollector:4318\n").unwrap().as_str(),
        "http://collector:4318/v1/metrics"
    );
}

/// A genuinely invalid value is still refused: an empty (or
/// whitespace-only) endpoint, and a scheme-less value with no host.
#[test]
fn invalid_urls_are_still_rejected() {
    assert!(native_otel_endpoint("").is_err());
    assert!(native_otel_endpoint("   ").is_err());
    assert!(native_otel_endpoint("http://").is_err());
    assert!(native_otel_endpoint("ftp://collector:4318").is_err());
}

/// A URL cannot legitimately carry raw *interior* whitespace or a control
/// character, and WHATWG parsing silently removes ASCII tab, newline, and
/// carriage return before parsing: `collector:4318\n@evil.example` would
/// otherwise resolve to the userinfo `collector:4318` and the host
/// `evil.example` — a host the author never named. The oracle's `urlparse`
/// strips the same characters and reaches the same redirected host, so
/// refusing is a deliberate fail-closed deviation from parity. Surrounding whitespace stays trimmed, not refused.
#[test]
fn interior_whitespace_is_rejected() {
    for value in [
        "collector:4318\n@evil.example",
        "collector:4318\t@evil.example",
        "collector:4318\r@evil.example",
        "http://collector:4318\n@evil.example",
        "collector:4318 /v1/metrics",
    ] {
        let error = native_otel_endpoint(value).expect_err("interior whitespace must be refused");
        assert!(
            error.to_string().contains("whitespace or control"),
            "unexpected error for {value:?}: {error:#}"
        );
    }

    assert_eq!(
        native_otel_endpoint("\tcollector:4318\n").unwrap().as_str(),
        "http://collector:4318/v1/metrics"
    );
}

/// A `//`-leading value is not a bare `host[:port]`: the scheme-less branch
/// would build `http:////host:4318`, which WHATWG collapses to
/// `http://host:4318`, while the oracle's `urlparse` yields an empty netloc
/// and refuses the value outright. Refuse an empty authority so Rust does
/// not newly accept an endpoint the oracle rejects; the same guard covers
/// the explicitly schemed `http:////host:4318`.
#[test]
fn empty_authority_is_rejected() {
    for value in [
        "//host:4318",
        "///host:4318",
        "http:////host:4318",
        "http:///host:4318",
    ] {
        let error = native_otel_endpoint(value).expect_err("empty authority must be refused");
        assert!(
            error.to_string().contains("must name a host"),
            "unexpected error for {value:?}: {error:#}"
        );
    }
}

/// Every refusal that names the authored value redacts its userinfo: the
/// standard shape, the slash-led shape `redact_url` alone cannot span, and
/// the multi-`@` shapes whose delimiter is the *last* `@` (WHATWG URL
/// Standard). A first-`@` split would leave the password tail visible, so
/// the multi-`@` cases fail if the helper regresses to `find`.
#[test]
fn refusal_messages_redact_credential_bearing_urls() {
    for (value, needle, secret) in [
        (
            "http://user:pass@host:99999",
            "parsing native OTLP metrics URL",
            "pass",
        ),
        ("http:////user:pass@host", "must name a host", "pass"),
        (
            "http://john@example.com:secret@collector:99999",
            "parsing native OTLP metrics URL",
            "secret",
        ),
        (
            "http://user:p@ssword@collector:99999",
            "parsing native OTLP metrics URL",
            "ssword",
        ),
    ] {
        let error = native_otel_endpoint(value).expect_err("value must be refused");
        let rendered = format!("{error:#}");
        assert!(
            !rendered.contains(secret),
            "credential {secret:?} leaked for {value:?}: {rendered}"
        );
        assert!(
            rendered.contains(needle),
            "unexpected error for {value:?}: {rendered}"
        );
    }
}

#[test]
#[cfg(feature = "otel")]
fn native_otel_delivery_policy_uses_resolved_overrides() {
    let spec = aiperf_core::protocol::protocol_dto::OTelStreamingSpec {
        metrics_url: Some("http://collector.test/v1/metrics".into()),
        stream_metrics_enabled: true,
        stream_timing_enabled: false,
        custom_resource_attributes: Default::default(),
        gen_ai_provider: None,
        max_batch_records: Some(42),
        flush_interval_seconds: Some(3.5),
        request_timeout_seconds: Some(8.0),
    };

    assert_eq!(
        native_otel_delivery_policy(&spec).unwrap(),
        aiperf_results::export::otel::stream::OtelDeliveryPolicy::new(
            42,
            3_500_000_000,
            8_000_000_000
        )
        .unwrap()
    );
}

#[cfg(feature = "otel")]
static OTEL_ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

#[cfg(feature = "otel")]
use aiperf_test_support::env_guard::EnvVarRestore;

#[test]
#[cfg(feature = "otel")]
fn authored_value_wins_over_environment_and_default_for_flush_interval() {
    let _guard = OTEL_ENV_LOCK.get_or_init(Default::default).lock().unwrap();
    // "not-a-number" would fail to parse if it were ever read; the authored
    // value must short-circuit before the environment variable is touched.
    let _env = EnvVarRestore::set("AIPERF_OTEL_FLUSH_INTERVAL_SECONDS", "not-a-number");

    let mut spec = otel_spec_with_provider(None);
    spec.flush_interval_seconds = Some(5.0);

    let policy = native_otel_delivery_policy(&spec).unwrap();
    assert_eq!(
        policy,
        aiperf_results::export::otel::stream::OtelDeliveryPolicy::new(
            500,
            5_000_000_000,
            10_000_000_000
        )
        .unwrap()
    );
}

#[test]
#[cfg(feature = "otel")]
fn environment_value_wins_over_default_when_not_authored() {
    let _guard = OTEL_ENV_LOCK.get_or_init(Default::default).lock().unwrap();
    let _env = EnvVarRestore::set("AIPERF_OTEL_MAX_BATCH_RECORDS", "250");

    let spec = otel_spec_with_provider(None);

    let policy = native_otel_delivery_policy(&spec).unwrap();
    assert_eq!(
        policy,
        aiperf_results::export::otel::stream::OtelDeliveryPolicy::new(
            250,
            2_000_000_000,
            10_000_000_000
        )
        .unwrap()
    );
}

#[test]
#[cfg(feature = "otel")]
fn invalid_environment_value_is_rejected_when_not_shadowed_by_an_authored_value() {
    let _guard = OTEL_ENV_LOCK.get_or_init(Default::default).lock().unwrap();
    let _env = EnvVarRestore::set("AIPERF_OTEL_REQUEST_TIMEOUT_SECONDS", "not-a-number");

    let spec = otel_spec_with_provider(None);

    let error = native_otel_delivery_policy(&spec).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("AIPERF_OTEL_REQUEST_TIMEOUT_SECONDS"),
        "a parse error sourced from the environment must name the env var, got: {error}"
    );
}

#[test]
#[cfg(feature = "otel")]
fn out_of_range_environment_value_names_the_env_var_not_the_yaml_field() {
    let _guard = OTEL_ENV_LOCK.get_or_init(Default::default).lock().unwrap();
    let _env = EnvVarRestore::set("AIPERF_OTEL_FLUSH_INTERVAL_SECONDS", "9999");

    let spec = otel_spec_with_provider(None);

    let error = native_otel_delivery_policy(&spec).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("AIPERF_OTEL_FLUSH_INTERVAL_SECONDS"),
        "an out-of-range value sourced from the environment must name the env var, got: {message}"
    );
    assert!(
        !message.contains("otel.flush_interval_seconds"),
        "must not name the YAML field when the value came from the environment, got: {message}"
    );
}

#[test]
#[cfg(feature = "otel")]
fn out_of_range_authored_value_names_the_yaml_field_not_the_env_var() {
    let _guard = OTEL_ENV_LOCK.get_or_init(Default::default).lock().unwrap();
    // Set to a value that would also be out of range, to prove the authored
    // value (not this shadowed env value) is what actually gets validated
    // and named in the error.
    let _env = EnvVarRestore::set("AIPERF_OTEL_FLUSH_INTERVAL_SECONDS", "9999");

    let mut spec = otel_spec_with_provider(None);
    spec.flush_interval_seconds = Some(9999.0);

    let error = native_otel_delivery_policy(&spec).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("otel.flush_interval_seconds"),
        "an out-of-range authored value must name the YAML field, got: {message}"
    );
    assert!(
        !message.contains("AIPERF_OTEL_FLUSH_INTERVAL_SECONDS"),
        "must not name the env var when the value was authored, got: {message}"
    );
}

fn otel_spec_with_provider(
    gen_ai_provider: Option<String>,
) -> aiperf_core::protocol::protocol_dto::OTelStreamingSpec {
    aiperf_core::protocol::protocol_dto::OTelStreamingSpec {
        metrics_url: Some("http://collector.test/v1/metrics".into()),
        stream_metrics_enabled: true,
        stream_timing_enabled: false,
        custom_resource_attributes: Default::default(),
        gen_ai_provider,
        max_batch_records: None,
        flush_interval_seconds: None,
        request_timeout_seconds: None,
    }
}

#[test]
fn otel_env_names_match_their_wire_names() {
    assert_eq!(OTEL_MAX_BATCH_RECORDS_ENV, "AIPERF_OTEL_MAX_BATCH_RECORDS");
    assert_eq!(
        OTEL_FLUSH_INTERVAL_SECONDS_ENV,
        "AIPERF_OTEL_FLUSH_INTERVAL_SECONDS"
    );
    assert_eq!(
        OTEL_REQUEST_TIMEOUT_SECONDS_ENV,
        "AIPERF_OTEL_REQUEST_TIMEOUT_SECONDS"
    );
}

#[test]
fn explicit_provider_override_wins_over_hostname_inference() {
    let spec = otel_spec_with_provider(Some("custom_provider".into()));
    let resource_attributes =
        BTreeMap::from([("aiperf.endpoint.type".to_string(), "chat".to_string())]);
    let urls = ["https://api.openai.com/v1/chat/completions".to_string()];

    let attributes = native_otel_metric_attributes(&resource_attributes, &spec, &urls);

    assert_eq!(
        attributes.get("gen_ai.provider.name"),
        Some(&"custom_provider".to_string())
    );
}

#[test]
fn recognized_hostname_infers_provider_when_not_explicit() {
    let spec = otel_spec_with_provider(None);
    let resource_attributes =
        BTreeMap::from([("aiperf.endpoint.type".to_string(), "chat".to_string())]);
    let urls = ["https://api.anthropic.com/v1/messages".to_string()];

    let attributes = native_otel_metric_attributes(&resource_attributes, &spec, &urls);

    assert_eq!(
        attributes.get("gen_ai.provider.name"),
        Some(&"anthropic".to_string())
    );
}

/// Provider host matching anchors at a DNS label boundary, so a lookalike
/// host ending in a provider domain is refused while real provider
/// subdomains are still recognized.
#[test]
fn provider_lookalike_hostname_is_not_attributed_to_the_provider() {
    let spec = otel_spec_with_provider(None);
    let resource_attributes =
        BTreeMap::from([("aiperf.endpoint.type".to_string(), "chat".to_string())]);

    let lookalike = native_otel_metric_attributes(
        &resource_attributes,
        &spec,
        &["https://evilapi.openai.com/v1/chat/completions".to_string()],
    );
    assert_eq!(
        lookalike.get("gen_ai.provider.name"),
        Some(&"_OTHER".to_string())
    );

    let regional = native_otel_metric_attributes(
        &resource_attributes,
        &spec,
        &["https://bedrock-runtime.us-east-1.amazonaws.com/model".to_string()],
    );
    assert_eq!(
        regional.get("gen_ai.provider.name"),
        Some(&"aws.bedrock".to_string())
    );
}

#[test]
fn unrecognized_hostname_falls_back_to_other_sentinel() {
    let spec = otel_spec_with_provider(None);
    let resource_attributes =
        BTreeMap::from([("aiperf.endpoint.type".to_string(), "chat".to_string())]);
    let urls = ["http://localhost:8000/v1/chat/completions".to_string()];

    let attributes = native_otel_metric_attributes(&resource_attributes, &spec, &urls);

    assert_eq!(
        attributes.get("gen_ai.provider.name"),
        Some(&"_OTHER".to_string())
    );
}

fn phase_snapshot() -> PhaseStats {
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        aiperf_workloads::timing::StopConfig::default(),
    );
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let mut lifecycle = aiperf_workloads::timing::PhaseLifecycle::new(clock, &config);
    lifecycle.start().unwrap();
    PhaseStats::snapshot(
        &config,
        &lifecycle,
        &aiperf_workloads::timing::PhaseProgress::new(config.stop),
    )
}

#[test]
fn prepared_endpoint_projects_open_identity_directly() {
    let endpoint = aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("extension_chat")
                    .unwrap(),
                config: aiperf_core::endpoints::RawEndpointConfig {
                    urls: vec!["http://example.test/v1".into()],
                    streaming: false,
                    ..aiperf_core::endpoints::RawEndpointConfig::default()
                },
                connection_reuse:
                    aiperf_core::model::exchange::measure::ConnectionReuseStrategy::default(),
                client: Default::default(),
                session_header: None,
            },
        ]),
    );

    let projected = live_endpoint_config(&endpoint).unwrap();
    assert_eq!(projected.endpoint_id, "extension_chat");
    assert_eq!(projected.urls, ["http://example.test/v1"]);
}

#[test]
fn native_otel_resource_attributes_bind_local_run_identity() {
    let attributes = native_otel_resource_attributes(
        "bench-1",
        "chat",
        ["model-a"],
        None,
        &BTreeMap::from([("deployment.region".to_string(), "us-west".to_string())]),
    );

    assert_eq!(attributes["service.name"], "aiperf");
    assert_eq!(attributes["service.instance.id"], "bench-1/local");
    assert_eq!(attributes["aiperf.benchmark.id"], "bench-1");
    assert_eq!(attributes["aiperf.endpoint.type"], "chat");
    assert_eq!(attributes["aiperf.model.name"], "model-a");
    assert_eq!(attributes["deployment.region"], "us-west");
}

#[test]
fn native_otel_resource_attributes_drops_reserved_key_collision_defensively() {
    // Config resolution rejects this upstream; this exercises the
    // defensive fallback for callers that bypass full config resolution.
    // The authored key collides with the generated `aiperf.model.name` even
    // when the generated identity has no single resolved model, so this proves
    // the reserved_key check is static against the reserved set, not against
    // currently-populated keys. Whatever generated value the run carries, the
    // authored one never wins.
    let attributes = native_otel_resource_attributes(
        "bench-1",
        "chat",
        ["model-a", "model-b"],
        None,
        &BTreeMap::from([("aiperf.model.name".to_string(), "forged".to_string())]),
    );

    assert_ne!(
        attributes.get("aiperf.model.name").map(String::as_str),
        Some("forged")
    );
}

/// The oracle sets resource `aiperf.model.name` to the first configured model
/// (`_build_resource_attributes`), so a multi-model run still names a model
/// instead of omitting the identity.
#[test]
fn native_otel_resource_attributes_name_the_first_model_of_a_multi_model_run() {
    let attributes = native_otel_resource_attributes(
        "bench-1",
        "chat",
        ["model-a", "model-b"],
        None,
        &BTreeMap::new(),
    );

    assert_eq!(
        attributes.get("aiperf.model.name").map(String::as_str),
        Some("model-a"),
        "multi-model resource identity must carry the first model: {attributes:?}"
    );
}

#[test]
fn counter_regression_in_one_worker_is_rejected_not_double_counted() {
    let mut regressions = CounterRegressionTracker::default();
    let mut first = phase_snapshot();
    first.requests_sent = 10;
    let slots = vec![Some((first.clone(), 10))];
    let (merged, _) = merge_phase_snapshots(&slots, &first, 10, &mut regressions);
    assert_eq!(merged.requests_sent, 10);

    let mut regressed = phase_snapshot();
    regressed.requests_sent = 7;
    let slots = vec![Some((regressed.clone(), 20))];
    let (merged, _) = merge_phase_snapshots(&slots, &regressed, 20, &mut regressions);

    assert_eq!(merged.requests_sent, 10);
}

#[test]
fn regression_warning_fires_once_per_worker_series_not_once_per_sample() {
    let mut regressions = CounterRegressionTracker::default();
    let mut first = phase_snapshot();
    first.requests_sent = 10;
    let slots = vec![Some((first.clone(), 10))];
    merge_phase_snapshots(&slots, &first, 10, &mut regressions);

    for observed_at_ns in [20, 30, 40] {
        let mut regressed = phase_snapshot();
        regressed.requests_sent = 5;
        let slots = vec![Some((regressed.clone(), observed_at_ns))];
        merge_phase_snapshots(&slots, &regressed, observed_at_ns, &mut regressions);
    }

    assert_eq!(regressions.warned.len(), 1);
}

#[test]
fn gauge_shaped_series_permit_decreases_and_are_unaffected_by_regression_rejection() {
    let mut regressions = CounterRegressionTracker::default();
    let mut first = phase_snapshot();
    first.in_flight_requests = 10;
    let slots = vec![Some((first.clone(), 10))];
    let (merged, _) = merge_phase_snapshots(&slots, &first, 10, &mut regressions);
    assert_eq!(merged.in_flight_requests, 10);

    let mut second = phase_snapshot();
    second.in_flight_requests = 3;
    let slots = vec![Some((second.clone(), 20))];
    let (merged, _) = merge_phase_snapshots(&slots, &second, 20, &mut regressions);

    assert_eq!(merged.in_flight_requests, 3);
    assert!(regressions.warned.is_empty());
}
