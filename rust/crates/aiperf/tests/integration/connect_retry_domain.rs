// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The connect-retry policy's authored domain, pinned for agreement across the
//! three consumers that must accept and reject exactly the same values:
//!
//! 1. the Config-v2 canonical validator, whose domain is owned by
//!    [`connect_retry_backoff_ns`] in `aiperf_core::config` (the validator is a
//!    one-line wrapper over it);
//! 2. both Helm CRD structural schemas, which the apiserver evaluates at
//!    admission; and
//! 3. the endpoint-profile conversion, which turns authored seconds into
//!    native Clock nanoseconds.
//!
//! The materialization test in `kube_native_surface` proves the policy reaches
//! the run, but it never loads the CRDs, so it cannot see a domain that
//! admission accepts and execution rejects. This suite can: it reads the real
//! CRD templates and evaluates the boundary values against them.

use std::path::{Path, PathBuf};

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::endpoint::{
    CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND, MAX_CONNECT_RETRIES_UPPER_BOUND,
    connect_retry_backoff_ns,
};
use aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2;
use aiperf_core::endpoints::registry::EndpointRegistry;
use serde_json::{Value, json};

/// Both Helm CRDs that admit a `spec.benchmark.endpoint` policy.
const CRD_TEMPLATES: [&str; 2] = [
    "deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml",
    "deploy/helm/aiperf-operator/templates/crd-aiperfsweep.yaml",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/aiperf has a workspace root")
        .to_path_buf()
}

/// The CRD's structural schema for `spec.benchmark.endpoint`, parsed from the
/// Helm template with its Go-template lines stripped (the same projection the
/// admission tests use).
fn crd_endpoint_schema(relative: &str) -> Value {
    let path = repo_root().join(relative);
    let template = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let stripped: String = template
        .lines()
        .filter(|line| !line.contains("{{") && !line.contains("}}"))
        .collect::<Vec<_>>()
        .join("\n");
    let crd: Value = serde_yaml::from_str(&stripped)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
    crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"]["spec"]["properties"]
        ["benchmark"]["properties"]["endpoint"]
        .clone()
}

/// The Config-v2 authoring schema's `$defs.EndpointConfig` property node.
fn config_v2_endpoint_property(name: &str) -> Value {
    let path = repo_root().join("contracts/config/v2/aiperf-config.schema.json");
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display())),
    )
    .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
    schema["$defs"]["EndpointConfig"]["properties"][name].clone()
}

/// A `BenchmarkRun` whose single endpoint carries the given authored policy.
/// Mirrors the fixture the endpoint-profile conversion tests use.
fn endpoint_run(max_connect_retries: u32, connect_retry_backoff_seconds: f64) -> BenchmarkRun {
    serde_json::from_value(json!({
        "benchmark_id": "connect-retry-domain", "artifact_dir": "/tmp/connect-retry-domain",
        "cli_command": null, "label": "connect-retry-domain", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": {
                "type": "chat", "urls": ["https://example.test"],
                "url_strategy": "round_robin", "streaming": true, "per_chunk_usage": false,
                "polling_interval_seconds": 0.1, "proxy_from_env": false,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference",
                "max_connect_retries": max_connect_retries,
                "connect_retry_backoff_seconds": connect_retry_backoff_seconds
            },
            "transport": {"type": "http"},
            "datasets": [{"type": "synthetic", "entries": 1,
                "prompts": {"random_corpus_style": "vllm", "batch_size": 1,
                    "isl": {"mean": 1.0, "stddev": 0.0}},
                "sampling": "sequential", "turn_delay_ratio": 1.0}],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": false, "seamless": false, "requests": 1}]
        }
    }))
    .expect("typed connect-retry run")
}

/// The conversion's verdict for an authored backoff, through the real
/// endpoint-profile conversion.
fn conversion_accepts_backoff(seconds: f64) -> Option<i64> {
    let run = endpoint_run(0, seconds);
    validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap())
        .expect("an in-domain backoff must convert")
        .first()
        .map(|profile| profile.client.connect_retry_backoff_ns)
}

/// The admission schema and the Config-v2 authoring schema must carry the same
/// closed interval the Rust domain owns. A bound that drifts in either
/// direction re-opens the gap this suite exists to close.
#[test]
fn connect_retry_bounds_match_the_shared_domain() {
    for crd in CRD_TEMPLATES {
        let endpoint = crd_endpoint_schema(crd);
        let retries = &endpoint["properties"]["maxConnectRetries"];
        let backoff = &endpoint["properties"]["connectRetryBackoffSeconds"];
        assert_eq!(
            retries["maximum"].as_u64(),
            Some(u64::from(MAX_CONNECT_RETRIES_UPPER_BOUND)),
            "{crd}: maxConnectRetries must stop at the u32 the wire model carries"
        );
        assert_eq!(
            retries["minimum"].as_u64(),
            Some(0),
            "{crd}: maxConnectRetries is non-negative"
        );
        assert_eq!(
            backoff["maximum"].as_f64(),
            Some(CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND),
            "{crd}: connectRetryBackoffSeconds must stop at the native Clock ceiling"
        );
        assert_eq!(
            backoff["minimum"].as_f64(),
            Some(0.0),
            "{crd}: connectRetryBackoffSeconds is non-negative"
        );
    }

    let retries = config_v2_endpoint_property("maxConnectRetries");
    let backoff = config_v2_endpoint_property("connectRetryBackoffSeconds");
    assert_eq!(
        retries["anyOf"][0]["maximum"].as_u64(),
        Some(u64::from(MAX_CONNECT_RETRIES_UPPER_BOUND)),
        "the Config-v2 authoring schema must carry the same count bound as the CRDs"
    );
    assert_eq!(
        backoff["anyOf"][0]["maximum"].as_f64(),
        Some(CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND),
        "the Config-v2 authoring schema must carry the same backoff bound as the CRDs"
    );
}

/// Values at, just below, and just above each backoff limit are accepted or
/// rejected identically by the canonical validator, both CRD schemas, and the
/// endpoint-profile conversion.
#[test]
fn connect_retry_backoff_domain_agrees_across_validator_crd_and_conversion() {
    // (authored seconds, accepted, expected native nanoseconds)
    let cases: [(f64, bool, Option<i64>); 8] = [
        (0.0, true, Some(0)),
        // Below half a nanosecond: not representable, clamped to one tick
        // rather than carved out of the domain (the gate's 1e-12 case).
        (1e-12, true, Some(1)),
        (0.5e-9, true, Some(1)),
        (0.25, true, Some(250_000_000)),
        (
            CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND,
            true,
            Some(9_223_372_036_000_000_000),
        ),
        (CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND + 0.5, false, None),
        // Beyond the native Clock range (the gate's 1e20 case).
        (1e20, false, None),
        (-1e-9, false, None),
    ];

    let mut crd_validators = Vec::new();
    for crd in CRD_TEMPLATES {
        let node = crd_endpoint_schema(crd)["properties"]["connectRetryBackoffSeconds"].clone();
        crd_validators.push((
            crd,
            jsonschema::validator_for(&node).expect("the CRD node is a JSON Schema"),
        ));
    }
    let authoring = config_v2_endpoint_property("connectRetryBackoffSeconds");
    let authoring = jsonschema::validator_for(&authoring["anyOf"][0])
        .expect("the authoring node is a JSON Schema");

    for (seconds, accepted, expected_ns) in cases {
        let value = json!(seconds);
        let canonical = connect_retry_backoff_ns(seconds);
        assert_eq!(
            canonical.is_some(),
            accepted,
            "canonical validator verdict for {seconds}"
        );
        assert_eq!(canonical, expected_ns, "canonical conversion for {seconds}");
        assert_eq!(
            authoring.is_valid(&value),
            accepted,
            "Config-v2 authoring schema verdict for {seconds}"
        );
        for (crd, validator) in &crd_validators {
            assert_eq!(
                validator.is_valid(&value),
                accepted,
                "{crd} admission verdict for {seconds}"
            );
        }
        if accepted {
            assert_eq!(
                conversion_accepts_backoff(seconds),
                expected_ns,
                "endpoint-profile conversion for {seconds}"
            );
        } else {
            let run = endpoint_run(0, seconds);
            assert!(
                validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).is_err(),
                "the endpoint-profile conversion must reject {seconds}"
            );
        }
    }
}

/// The connect-retry count is bounded by the `u32` the resolved model and the
/// wire schema carry; both CRD schemas must stop at the same place so
/// admission never accepts a policy the decode rejects.
#[test]
fn connect_retry_count_domain_agrees_across_decode_crd_and_conversion() {
    let cases: [(u64, bool); 4] = [
        (0, true),
        (3, true),
        (u64::from(MAX_CONNECT_RETRIES_UPPER_BOUND), true),
        (u64::from(MAX_CONNECT_RETRIES_UPPER_BOUND) + 1, false),
    ];

    let mut crd_validators = Vec::new();
    for crd in CRD_TEMPLATES {
        let node = crd_endpoint_schema(crd)["properties"]["maxConnectRetries"].clone();
        crd_validators.push((
            crd,
            jsonschema::validator_for(&node).expect("the CRD node is a JSON Schema"),
        ));
    }
    let authoring = config_v2_endpoint_property("maxConnectRetries");
    let authoring = jsonschema::validator_for(&authoring["anyOf"][0])
        .expect("the authoring node is a JSON Schema");

    for (count, accepted) in cases {
        let value = json!(count);
        // The canonical validator for the count is its `u32` type decode: the
        // declaration accepts every authored value and the decode owns the
        // bound, so the decode is what authoring and execution agree on.
        let decoded = serde_json::from_value::<u32>(value.clone());
        assert_eq!(
            decoded.is_ok(),
            accepted,
            "canonical decode verdict for {count}"
        );
        assert_eq!(
            authoring.is_valid(&value),
            accepted,
            "Config-v2 authoring schema verdict for {count}"
        );
        for (crd, validator) in &crd_validators {
            assert_eq!(
                validator.is_valid(&value),
                accepted,
                "{crd} admission verdict for {count}"
            );
        }
        if let Ok(count) = decoded {
            let run = endpoint_run(count, 0.0);
            let profiles =
                validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap())
                    .expect("an in-domain count must convert");
            assert_eq!(
                profiles[0].client.max_connect_retries, count,
                "the endpoint-profile conversion must carry {count}"
            );
        }
    }
}
