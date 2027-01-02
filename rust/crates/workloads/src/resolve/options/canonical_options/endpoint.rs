// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! endpoint option — the private Clap field, the closed Config-v2 decoder
//! field, the typed `EndpointOverlay` constructor, the descriptor inventory
//! entry, and the common-harness descriptor test cases. The `decode_surface;`
//! header additionally registers the generated YAML fragment into the
//! Config-v2 decode-surface registry, so the option-surface parity gate's
//! decode-tree walk sees the canonical keys through the endpoint's two-stage
//! capture. Defaults, validation
//! bodies, and materialization stay as the handwritten named functions below.

use aiperf_core::canonical_options;
use aiperf_core::config::model::endpoint::{
    CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND, EndpointType, RequestContentType,
    UrlSelectionStrategy, WaitForModelMode, connect_retry_backoff_ns,
};
use aiperf_core::config::model::transport::{DryRunConfig, Transport};
use aiperf_core::model::exchange::endpoint::EndpointAuthType;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;

use aiperf_core::config::authoring::value::AuthoredValue;
use serde::Deserialize;

canonical_options! {
    owner = endpoint;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");
    fallible_overlays;

    // The KV-cache reset hook policy: a `false | true | {…}` untagged union
    // (`true` selects the wire defaults) plus the CLI switch and member
    // flags. Any CLI presence — the switch or a member flag — authors the
    // wire struct; the YAML-only `maxRetrySeconds` member fills `None` on
    // the CLI surface. The union leaves declare `auto = literal`: the
    // untagged decode rejection cannot echo an authored `auto`, so the
    // policy-forbids-auto generated test cannot pin them.
    section(
        key = "resetKvCache",
        union = bool_or,
        cli_switch = "reset-kv-cache",
        cli_switch_heading = "Endpoint",
        cli_switch_help = "Reset the endpoint's KV cache before the run",
        wire = crate::resolve::options::canonical_plan::ResetKvCacheConfig,
    );

    // The server-profiler hook policy: the same `false | true | {…}` union
    // shape as `resetKvCache`, with all five members CLI-surfaced.
    section(
        key = "serverProfiler",
        union = bool_or,
        cli_switch = "server-profiler",
        cli_switch_heading = "Endpoint",
        cli_switch_help = "Run the server-profiler start/stop hooks around the benchmark",
        wire = crate::resolve::options::canonical_plan::ServerProfilerConfig,
    );

    // The request-template section: `apply = manual`, so the generated
    // fragment decodes and validates the section while the hand fold in
    // `crate::resolve::config::normalize` owns the store onto `endpoint.template` /
    // `endpoint.response_field` (the wire carries the body and the response
    // path as separate top-level fields, not a nested struct).
    section(key = "template", apply = manual);

    // The analytic dry-run latency section: `apply = manual`, so the
    // generated fragment decodes the section and validates each authored
    // member (the schema's DryRunSettings bounds, messages verbatim) while
    // the hand transport routing in `profile.rs` owns the cross-owner store
    // — a present section routes the run onto `run.config.transport`'s
    // `dry_run` transport, and the wire carries no `endpoint.dryRun` field.
    section(key = "dryRun", apply = manual);

    // The SageMaker Runtime routing section (the oracle's
    // `endpoint.sagemaker` group): a plain object of
    // four optional strings — no union, no CLI switch. `apply = manual`: the
    // generated fragment decodes the section while the hand fold in
    // `profile.rs` stores it onto the typed endpoint, and the derivation in
    // `aiperf_core::config::sagemaker::apply_sagemaker_derivation` owns everything
    // a set endpoint name implies (transport fill, URL derivation, SigV4
    // default) at materialize.
    section(key = "sagemaker", apply = manual);

    /// Request timeout in seconds; 0 disables the timeout (Python oracle
    /// semantics, contract `EndpointConfig.timeout`). Spelled identically in
    /// snake and camel case, so no alias is needed.
    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "Maximum time in seconds to wait for a single request to complete",
            heading = "Endpoint",
            validate = validate_timeout_seconds_cli
        ),
        yaml(canonical = "timeout"),
        absence = default(default_timeout_seconds),
        validate = validate_timeout_seconds,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
            yaml_valid = ["30", "0"],
            yaml_invalid = ["-1"],
        ),
    )]
    timeout_seconds: f64;

    /// Maximum gap between response bytes, in seconds; 0 disables the
    /// read-idle deadline. This is independent of `timeout`: whichever expires
    /// first wins. Values at or above a positive total timeout are valid but
    /// cannot extend that total budget. Streaming profiles also bound the head
    /// wait; HTTP/1 re-arms on wire progress, while HTTP/2 uses a fixed head
    /// ceiling including upload, even while bytes move. Non-streaming time to
    /// first byte uses only the total timeout. Config-v2 spells it
    /// `readIdleTimeout` and accepts `read_idle_timeout` as an input-only
    /// alias.
    ///
    /// Applies to the HTTP transports only. The gRPC client carries just the
    /// whole-request deadline and has no per-message idle timer, so an
    /// authored value (including 300 or 0) on a gRPC run is refused by name;
    /// an unset default is simply not applied there. WebSocket also refuses
    /// authored values and uses its own live-stream bound
    /// (`benchmark.transport.stream_idle_timeout_seconds`).
    #[option(
        cli(
            long = "read-idle-timeout-seconds",
            help = "HTTP response-body idle limit in seconds; also bounds the streaming response-head wait (HTTP/2: fixed elapsed-time ceiling including upload, even while bytes move). Non-streaming time to first byte uses only the total timeout; the total deadline can always expire first (0 disables this idle/head bound)",
            heading = "Endpoint",
            validate = validate_read_idle_timeout_cli
        ),
        yaml(canonical = "readIdleTimeout"),
        absence = default(default_read_idle_timeout),
        validate = validate_read_idle_timeout,
        auto = forbidden,
        samples(
            cli_valid = ["300", "0"],
            cli_invalid = ["-1"],
            yaml_valid = ["300", "0"],
            yaml_invalid = ["-1"],
        ),
    )]
    read_idle_timeout: f64;

    /// Readiness-probe timeout in seconds (contract
    /// `EndpointConfig.waitForModelTimeout`); 0 disables the readiness probe
    /// entirely (the oracle validator returns early unless positive and the
    /// native readiness planner skips non-positive timeouts). Config-v2
    /// spells it `waitForModelTimeout` and accepts `wait_for_model_timeout`
    /// as an input-only alias.
    #[option(
        env(var = "AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT", type_hint = "f64 (finite, >= 0)", apply = crate::resolve::options::config::env::apply_endpoint_wait_for_model_timeout),
        cli(
            long = "wait-for-model-timeout",
            help = "Maximum time in seconds to wait for the model to become ready (0 disables the readiness probe)",
            heading = "Endpoint",
            validate = validate_wait_for_model_timeout_cli
        ),
        yaml(canonical = "waitForModelTimeout"),
        absence = default(default_wait_for_model_timeout),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["30"],
            cli_invalid = ["abc"],
            yaml_valid = ["10", "0"],
            yaml_invalid = ["bogus"],
        ),
    )]
    wait_for_model_timeout: f64;

    /// Readiness-probe poll interval in seconds (contract
    /// `EndpointConfig.waitForModelInterval`). Config-v2 spells it
    /// `waitForModelInterval` and accepts `wait_for_model_interval` as an
    /// input-only alias.
    #[option(
        cli(
            long = "wait-for-model-interval",
            help = "Interval in seconds between model readiness checks",
            heading = "Endpoint",
            validate = validate_wait_for_model_interval_cli
        ),
        yaml(canonical = "waitForModelInterval"),
        absence = default(default_wait_for_model_interval),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["1"],
            cli_invalid = ["0", "abc"],
            yaml_valid = ["0.25", "5"],
            yaml_invalid = ["bogus"],
        ),
    )]
    wait_for_model_interval: f64;

    /// Maximum concurrent connections to the endpoint (protocol-v2 client
    /// policy, contract `EndpointConfig.connectionLimit`). Config-v2 spells
    /// it `connection_limit` and accepts `connectionLimit` as an input-only
    /// alias.
    #[option(
        yaml(canonical = "connection_limit"),
        absence = default(default_connection_limit),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["2500", "1"],
            yaml_invalid = ["-1", "bogus"],
        ),
    )]
    connection_limit: u32;

    /// Use HTTP/2 (h2/h2c) for endpoint requests.
    #[option(
        yaml(canonical = "http2"),
        absence = default(default_http2),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    http2: bool;

    /// Idle keep-alive timeout in seconds (protocol-v2 client policy,
    /// contract `EndpointConfig.keepaliveTimeout`).
    #[option(
        yaml(canonical = "keepalive_timeout"),
        absence = default(default_keepalive_timeout),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["300", "45.5"],
            yaml_invalid = ["bogus"],
        ),
    )]
    keepalive_timeout: f64;

    /// Extra trials to (re)establish a connection after a connect-phase
    /// failure (DNS/TCP/TLS/handshake), retried only before any request bytes
    /// are sent. `0` (the default) preserves fail-fast behavior.
    #[option(
        yaml(canonical = "max_connect_retries"),
        absence = default(default_max_connect_retries),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["0", "3"],
            yaml_invalid = ["-1", "bogus"],
        ),
    )]
    max_connect_retries: u32;

    /// Base linear backoff, in seconds, slept between connect retries. Trial
    /// `n` (1-based) waits `connect_retry_backoff_seconds * n`; `0` (the
    /// default) retries with no wait.
    ///
    /// Accepted interval is `[0, 9223372036]` seconds. The base is first
    /// rounded to the nearest nanosecond, and a positive result is clamped to
    /// at least one nanosecond, so a positive value below half a nanosecond
    /// waits one tick rather than being rejected.
    #[option(
        yaml(canonical = "connect_retry_backoff_seconds"),
        absence = default(default_connect_retry_backoff_seconds),
        validate = validate_connect_retry_backoff_seconds,
        auto = forbidden,
        samples(
            yaml_valid = ["0", "0.25"],
            yaml_invalid = ["-1", "bogus"],
        ),
    )]
    connect_retry_backoff_seconds: f64;

    /// Polling interval in seconds between async-job status checks
    /// (contract `EndpointConfig.pollingIntervalSeconds`; the camelCase
    /// spelling is the canonical Config-v2 key, with the snake spelling
    /// accepted as an input-only alias).
    #[option(
        yaml(canonical = "pollingIntervalSeconds"),
        absence = default(default_polling_interval_seconds),
        validate = validate_polling_interval_seconds,
        auto = forbidden,
        samples(
            yaml_valid = ["0.1", "2"],
            yaml_invalid = ["0", "-1"],
        ),
    )]
    polling_interval_seconds: f64;

    /// Honor the ambient proxy environment for benchmark traffic (ignored
    /// when `proxy` is set).
    ///
    /// `AIPERF_HTTP_TRUST_ENV` is the oracle's spelling of this opt-in: its
    /// inference session is built with `trust_env=AioHttpDefaults.TRUST_ENV`,
    /// so the variable is mapped onto this field as an ordinary Config-v2 env
    /// overlay (`CLI > env > YAML > defaults`): when set, it overrides an
    /// authored YAML value, and only a CLI value takes precedence. Like
    /// `AIPERF_HTTP_SSL_VERIFY`, it is host-local: a submitter's environment
    /// must not silently reconfigure a Kubernetes run for another tenant (the
    /// CRD carries `proxyFromEnv`).
    #[option(
        env(var = "AIPERF_HTTP_TRUST_ENV", type_hint = "bool (1/0, true/false, yes/no, y/n, t/f, on/off; case-insensitive)", apply = crate::resolve::options::config::env::apply_endpoint_proxy_from_env, host_local),
        yaml(canonical = "proxy_from_env"),
        absence = default(default_proxy_from_env),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    proxy_from_env: bool;

    /// Verify the endpoint's TLS certificates.
    #[option(
        env(var = "AIPERF_HTTP_SSL_VERIFY", type_hint = "bool (1/0, true/false, yes/no, y/n, t/f, on/off; case-insensitive)", apply = crate::resolve::options::config::env::apply_endpoint_ssl_verify, host_local),
        yaml(canonical = "ssl_verify"),
        absence = default(default_ssl_verify),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    ssl_verify: bool;

    /// PEM bundle of TLS trust roots for this endpoint; when authored it
    /// replaces the ambient native roots (never extends them). Resolution is
    /// fail-closed before any connection under the TLS trust contract. YAML-only: host-local
    /// paths stay out of the CLI/env overlay surfaces.
    #[option(
        yaml(canonical = "ssl_ca_bundle_path"),
        absence = default(default_ssl_ca_bundle_path),
        // Resolved-run validation inspects the referenced TLS file on disk
        // (fail-closed per the transport contract), so a standalone sweep
        // coordinate cannot resolve without fixture material on the host.
        generated_tests(sweep = "the resolved-run TLS validation reads the authored path on disk; a standalone coordinate cannot satisfy it without fixture material"),
        validate = validate_ssl_ca_bundle_path,
        auto = forbidden,
        samples(
            yaml_valid = ["/etc/aiperf/tls/ca.pem"],
            yaml_invalid = ["42"],
        ),
    )]
    ssl_ca_bundle_path: Option<String>;

    /// PEM client certificate chain for mutual TLS; must be authored together
    /// with `ssl_client_key_path`. YAML-only (see `ssl_ca_bundle_path`).
    #[option(
        yaml(canonical = "ssl_client_cert_path"),
        absence = default(default_ssl_client_cert_path),
        // The cert/key pair gate requires both members authored together, and
        // the resolved-run validation reads the files on disk, so a
        // standalone sweep coordinate cannot resolve.
        generated_tests(sweep = "the cert/key pair gate and on-disk TLS material inspection reject a standalone coordinate"),
        validate = validate_ssl_client_cert_path,
        auto = forbidden,
        samples(
            yaml_valid = ["/etc/aiperf/tls/client.pem"],
            yaml_invalid = ["42"],
        ),
    )]
    ssl_client_cert_path: Option<String>;

    /// PEM client private key for mutual TLS; must be authored together with
    /// `ssl_client_cert_path`. YAML-only (see `ssl_ca_bundle_path`).
    #[option(
        yaml(canonical = "ssl_client_key_path"),
        absence = default(default_ssl_client_key_path),
        // The cert/key pair gate requires both members authored together, and
        // the resolved-run validation reads the files on disk, so a
        // standalone sweep coordinate cannot resolve.
        generated_tests(sweep = "the cert/key pair gate and on-disk TLS material inspection reject a standalone coordinate"),
        validate = validate_ssl_client_key_path,
        auto = forbidden,
        samples(
            yaml_valid = ["/etc/aiperf/tls/client-key.pem"],
            yaml_invalid = ["42"],
        ),
    )]
    ssl_client_key_path: Option<String>;

    /// Unix-domain socket to dial instead of the URL host (the URL still
    /// supplies the request path and `Host` header). Config-v2 spells it
    /// `uds_path` and accepts `udsPath` as an input-only alias.
    #[option(
        yaml(canonical = "uds_path"),
        absence = default(default_uds_path),
        validate = validate_uds_path,
        auto = forbidden,
        samples(
            yaml_valid = ["/tmp/aiperf.sock", "/run/aiperf/endpoint.sock"],
            yaml_invalid = ["42"],
        ),
    )]
    uds_path: Option<String>;

    /// Forward-proxy URL for benchmark traffic (explicit opt-in;
    /// `proxy_from_env` is ignored when this is set).
    #[option(
        yaml(canonical = "proxy"),
        absence = default(default_proxy),
        validate = validate_proxy,
        auto = forbidden,
        samples(
            yaml_valid = ["http://proxy.local:3128"],
            yaml_invalid = ["42"],
        ),
    )]
    proxy: Option<String>;

    /// Origin-relative readiness path overriding the endpoint dialect's
    /// default probe path. The camelCase spelling is the canonical Config-v2
    /// key, with the snake spelling accepted as an input-only alias.
    #[option(
        yaml(canonical = "readinessPath"),
        absence = default(default_readiness_path),
        validate = validate_readiness_path,
        auto = forbidden,
        samples(
            yaml_valid = ["/readyz", "/health/ready"],
            yaml_invalid = ["42"],
        ),
    )]
    readiness_path: Option<String>;

    /// Maximum decoded HTTP response body size, in bytes. The camelCase
    /// spelling is the canonical Config-v2 key, with the snake spelling
    /// accepted as an input-only alias.
    #[option(
        yaml(canonical = "maxResponseBodyBytes"),
        absence = default(default_max_response_body_bytes),
        validate = validate_max_response_body_bytes,
        auto = forbidden,
        samples(
            yaml_valid = ["4096", "1048576"],
            yaml_invalid = ["0", "bogus"],
        ),
    )]
    max_response_body_bytes: Option<u64>;

    /// Whether to request server-sent-events streaming (contract
    /// `EndpointConfig.streaming`). Spelled identically in snake and camel
    /// case, so no alias is needed. The CLI flag's value is optional: a bare
    /// `--streaming` authors `true`.
    #[option(
        env(var = "AIPERF_ENDPOINT__STREAMING", type_hint = "bool", apply = crate::resolve::options::config::env::apply_endpoint_streaming),
        cli(
            long = "streaming",
            help = "Request server-sent-events streaming; automatically disabled with a warning when the endpoint does not support it",
            heading = "Endpoint",
            shape = "optional_value"
        ),
        yaml(canonical = "streaming"),
        absence = default(default_streaming),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["true", "false"],
            cli_invalid = ["bogus"],
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    streaming: bool;

    /// Retain explicitly empty content or reasoning strings as timed responses
    /// for streaming OpenAI Chat Completions (contract
    /// `EndpointConfig.allowEmptyContent`). The snake spelling is the canonical
    /// Config-v2 key, with the camelCase spelling accepted as an input-only
    /// alias. The CLI surface is a valueless switch: `--allow-empty-content`
    /// authors `true` by its presence.
    #[option(
        cli(
            long = "allow-empty-content",
            help = "Retain explicitly empty content or reasoning strings as timed responses for streaming OpenAI Chat Completions. This changes TTFT and all metrics using the shared response timeline, but TTFO still requires non-empty output and empty strings add no tokens.",
            heading = "Endpoint",
            shape = "switch"
        ),
        yaml(canonical = "allow_empty_content"),
        absence = default(default_allow_empty_content),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    allow_empty_content: bool;

    /// Trust the server's reported token counts over local tokenization
    /// (contract `EndpointConfig.useServerTokenCount`). The snake spelling is
    /// the canonical Config-v2 key, with the camelCase spelling accepted as an
    /// input-only alias. The CLI flag's value is optional: a bare
    /// `--use-server-token-count` authors `true`.
    #[option(
        cli(
            long = "use-server-token-count",
            help = "Trust the server's reported token counts over local tokenization",
            heading = "Endpoint",
            shape = "optional_value"
        ),
        yaml(canonical = "use_server_token_count"),
        absence = default(default_use_server_token_count),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["true", "false"],
            cli_invalid = ["bogus"],
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    use_server_token_count: bool;

    /// Emit `max_tokens` instead of `max_completion_tokens` (contract
    /// `EndpointConfig.useLegacyMaxTokens`). The snake spelling is the
    /// canonical Config-v2 key, with the camelCase spelling accepted as an
    /// input-only alias. The CLI surface is a valueless switch:
    /// `--use-legacy-max-tokens` authors `true` by its presence.
    #[option(
        cli(
            long = "use-legacy-max-tokens",
            help = "Emit max_tokens instead of max_completion_tokens",
            heading = "Endpoint",
            shape = "switch"
        ),
        yaml(canonical = "use_legacy_max_tokens"),
        absence = default(default_use_legacy_max_tokens),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    use_legacy_max_tokens: bool;

    /// Download video content referenced by responses (contract
    /// `EndpointConfig.downloadVideoContent`). The camelCase spelling is the
    /// canonical Config-v2 key, with the snake spelling accepted as an
    /// input-only alias. The CLI surface is a valueless switch:
    /// `--download-video-content` authors `true` by its presence.
    #[option(
        cli(
            long = "download-video-content",
            help = "Download video content referenced by responses",
            heading = "Endpoint",
            shape = "switch"
        ),
        yaml(canonical = "downloadVideoContent"),
        absence = default(default_download_video_content),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    download_video_content: bool;

    /// Session-affinity header name (contract `EndpointConfig.sessionHeader`).
    /// The snake spelling is the canonical Config-v2 key, with the camelCase
    /// spelling accepted as an input-only alias. An authored value must be
    /// non-empty with no surrounding whitespace; that rule is validated at
    /// surface entry on both surfaces (it was a materialize-time ensure on
    /// the merged value before this declaration owned the option).
    #[option(
        cli(
            long = "session-header",
            help = "Session-affinity header name",
            heading = "Endpoint",
            validate = validate_session_header_cli
        ),
        yaml(canonical = "session_header"),
        absence = default(default_session_header),
        validate = validate_session_header,
        auto = forbidden,
        samples(
            cli_valid = ["x-session-id"],
            cli_invalid = ["auto", " padded"],
            yaml_valid = ["x-session-id"],
            yaml_invalid = ["\" padded\"", "''"],
        ),
    )]
    session_header: Option<String>;

    /// Bearer API key (contract `EndpointConfig.apiKey`). The camelCase
    /// spelling is the canonical Config-v2 key, with the snake spelling
    /// accepted as an input-only alias.
    #[option(
        cli(
            long = "api-key",
            help = "Authenticate requests with this bearer API key",
            heading = "Endpoint",
            validate = validate_api_key_cli
        ),
        yaml(canonical = "apiKey"),
        absence = default(default_api_key),
        validate = validate_api_key,
        auto = forbidden,
        samples(
            cli_valid = ["sk-test-key"],
            cli_invalid = ["auto"],
            yaml_valid = ["sk-test-key"],
            yaml_invalid = ["auto"],
        ),
    )]
    api_key: Option<String>;

    /// URL path override (contract `EndpointConfig.path`). The CLI flag is
    /// `--custom-endpoint`, with `--endpoint` and `--endpoint-path` accepted
    /// as visible aliases.
    #[option(
        cli(
            long = "custom-endpoint",
            help = "URL path override applied to every request",
            heading = "Endpoint",
            validate = validate_path_cli,
            visible_aliases = ["endpoint", "endpoint-path"]
        ),
        yaml(canonical = "path"),
        absence = default(default_path),
        validate = validate_path,
        auto = forbidden,
        samples(
            cli_valid = ["/v1/custom"],
            cli_invalid = ["auto"],
            yaml_valid = ["/v1/custom"],
            yaml_invalid = ["auto"],
        ),
    )]
    path: Option<String>;

    /// URL-selection policy across the configured endpoint URLs (contract
    /// `EndpointConfig.urlStrategy`); `round_robin` is the closed native
    /// strategy. The snake spelling is the canonical Config-v2 key, with the
    /// camelCase spelling accepted as an input-only alias.
    #[option(
        cli(
            long = "url-strategy",
            help = "URL-selection policy across the configured endpoint URLs",
            heading = "Endpoint",
        ),
        yaml(
            canonical = "url_strategy",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_lax_enum
        ),
        absence = default(default_url_strategy),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_url_strategy,
        samples(
            cli_valid = ["round_robin"],
            cli_invalid = ["random"],
            yaml_valid = ["round_robin"],
            yaml_invalid = ["random"],
        ),
        // `UrlSelectionStrategy` has exactly one member and it is the resolved
        // default, so no driven sample can distinguish "routed" from
        // "silently dropped" over an unauthored base. The oracle names this
        // same field in `SINGLE_VALUED_FIELDS` for the same reason.
        generated_tests(
            routing = "single-valued enum: its only valid value equals the resolved default, so no observable effect exists above an unauthored base",
        ),
    )]
    url_strategy: UrlSelectionStrategy;

    /// Connection-reuse policy (contract `EndpointConfig.connectionReuse`);
    /// `pooled` is the default. The snake spelling is the canonical Config-v2
    /// key, with the camelCase spelling accepted as an input-only alias. Both
    /// surfaces share the kebab-case grammar (`pooled`, `never`,
    /// `sticky-user-sessions`) — the enum's serde spelling.
    #[option(
        env(var = "AIPERF_ENDPOINT__CONNECTION_REUSE", type_hint = "enum (pooled | never | sticky-user-sessions)", apply = crate::resolve::options::config::env::apply_endpoint_connection_reuse),
        cli(
            long = "connection-reuse-strategy",
            help = "Connection-reuse policy: pooled, never, or sticky-user-sessions",
            heading = "Endpoint",
        ),
        yaml(
            canonical = "connection_reuse",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_lax_enum
        ),
        absence = default(default_connection_reuse),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_connection_reuse,
        samples(
            cli_valid = ["pooled", "sticky-user-sessions"],
            cli_invalid = ["round-robin"],
            yaml_valid = ["never"],
            yaml_invalid = ["round-robin"],
        ),
    )]
    connection_reuse: ConnectionReuseStrategy;

    /// Request body content type (contract `EndpointConfig.requestContentType`);
    /// unset sends the dialect default. The snake spelling is the canonical
    /// Config-v2 key, with the camelCase spelling accepted as an input-only
    /// alias. The CLI surface accepts the MIME spellings (`application/json`,
    /// `multipart/form-data`); the YAML decode accepts those schema-advertised
    /// MIME spellings (the byte-unchanged Config-v2 schema and CRD enum)
    /// alongside the snake_case variant spellings (`application_json`), which
    /// are also the wire serialization — the oracle's serde aliases accepted
    /// both, and the strict protocol-v2 wire keeps the snake spellings only.
    #[option(
        cli(
            long = "request-content-type",
            help = "Request body content type: application/json or multipart/form-data",
            heading = "Endpoint",
        ),
        yaml(canonical = "request_content_type", deserialize_with = decode_request_content_type),
        absence = default(default_request_content_type),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_request_content_type,
        samples(
            cli_valid = ["application/json", "multipart/form-data"],
            cli_invalid = ["text/plain"],
            yaml_valid = ["application_json"],
            yaml_invalid = ["text/plain"],
        ),
    )]
    request_content_type: Option<RequestContentType>;

    /// Readiness-probe mode (contract `EndpointConfig.waitForModelMode`);
    /// `inference` is the default. The camelCase spelling is the canonical
    /// Config-v2 key, with the snake spelling accepted as an input-only
    /// alias.
    #[option(
        cli(
            long = "wait-for-model-mode",
            help = "Readiness-probe mode: models, inference, or both",
            heading = "Endpoint",
        ),
        yaml(canonical = "waitForModelMode"),
        absence = default(default_wait_for_model_mode),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_wait_for_model_mode,
        samples(
            cli_valid = ["models", "both"],
            cli_invalid = ["bogus"],
            yaml_valid = ["inference"],
            yaml_invalid = ["bogus"],
        ),
    )]
    wait_for_model_mode: WaitForModelMode;

    /// Request signing method (contract `EndpointConfig.authType`). `sigv4`
    /// signs every request with AWS credentials resolved from the runtime
    /// environment and replaces bearer auth (`apiKey` is ignored when this is
    /// set); the credential scope is the authored `awsService`. The snake spelling is the
    /// canonical Config-v2 key, with the camelCase spelling accepted as an
    /// input-only alias. The hand-wired parser's bail named the field
    /// (`auth_type must be sigv4`); the canonical value parser names the flag
    /// (`--auth-type must be sigv4`) so the generated message-contains-flag
    /// assertion holds, and the sigv4 companions (`--aws-region`,
    /// `--aws-service`) are the harness's argv-conditional baseline (the wire
    /// validation cross-field gate requires them whenever `sigv4` is set).
    #[option(
        cli(
            long = "auth-type",
            help = "Request signing method: sigv4 signs every request with AWS credentials (credential scope from --aws-service)",
            heading = "Endpoint",
        ),
        yaml(
            canonical = "auth_type",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_lax_enum_optional
        ),
        absence = default(default_auth_type),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_auth_type,
        samples(
            cli_valid = ["sigv4"],
            cli_invalid = ["oauth2"],
            yaml_valid = ["sigv4"],
            yaml_invalid = ["oauth2"],
        ),
    )]
    auth_type: Option<EndpointAuthType>;

    /// Request cumulative server usage on every streamed chat content chunk
    /// (contract `EndpointConfig.per_chunk_usage`). The snake spelling is the
    /// canonical Config-v2 key, with the camelCase spelling accepted as an
    /// input-only alias. The CLI surface is a valueless switch:
    /// `--per-chunk-usage` authors `true` by its presence. The leaf is gated:
    /// plan materialization requires server token counts, the chat endpoint
    /// type, and streaming (`--per-chunk-usage requires
    /// --use-server-token-count` / `requires endpoint type 'chat'` /
    /// `requires --streaming`), so the common harnesses inject those
    /// companions when the leaf is authored (the gate-aware-harness family).
    #[option(
        cli(
            long = "per-chunk-usage",
            help = "Request cumulative server usage on every streamed chat content chunk",
            heading = "Endpoint",
            shape = "switch"
        ),
        yaml(canonical = "per_chunk_usage"),
        absence = default(default_per_chunk_usage),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    per_chunk_usage: bool;

    /// Ask single-turn dataset composition to retain the first image payload
    /// for each UUID in a session and emit UUID-only references thereafter
    /// (contract `EndpointConfig.uuid_and_strip`). The snake spelling is the
    /// canonical Config-v2 key, with the camelCase spelling accepted as an
    /// input-only alias. The CLI surface is a valueless switch:
    /// `--uuid-and-strip` authors `true` by its presence. The leaf is gated:
    /// it requires the chat endpoint type and exactly one `single_turn` file
    /// dataset, so the common harnesses author the committed
    /// `fixtures/single_turn/rows.jsonl` dataset when the leaf is authored
    /// (the gate-aware-harness family). The resolved model skip-serializes
    /// the `false` default, so omission projects to wire absence — the
    /// `wire_omits_default` key's decode-back assertion proves the default
    /// still materializes. For the same reason the valid YAML samples carry
    /// only `true`: an explicit `false` compiles but leaves the wire key
    /// absent, which a value assertion cannot distinguish from omission.
    #[option(
        cli(
            long = "uuid-and-strip",
            help = "Ask single-turn dataset composition to retain the first image payload for each UUID in a session and emit UUID-only references thereafter",
            heading = "Endpoint",
            shape = "switch"
        ),
        yaml(canonical = "uuid_and_strip"),
        absence = default(default_uuid_and_strip),
        validate = accept_any_authored_value,
        auto = forbidden,
        wire_omits_default,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    uuid_and_strip: bool;

    /// AWS region for SigV4-signed requests (contract
    /// `EndpointConfig.awsRegion`). The snake spelling is the canonical
    /// Config-v2 key, with the camelCase spelling accepted as an input-only
    /// alias. The leaf is gated by `validate_sigv4_auth`: an authored value
    /// without `auth_type: sigv4` has no effect and fails validation, so the
    /// common harnesses inject the missing sigv4 companions when any
    /// `aws_*` key is authored. The accepted grammar is any string, so the
    /// literal `auto` spelling is reserved (the fail-closed narrowing the
    /// accuracy owner records).
    #[option(
        cli(
            long = "aws-region",
            help = "AWS region for SigV4-signed requests (e.g. `us-east-1`). Required when `--auth-type sigv4` (the `--auth-type` surface itself is a canonical option declared in `crate::canonical_options::endpoint`).",
            heading = "Endpoint",
            validate = validate_aws_region_cli
        ),
        yaml(canonical = "aws_region"),
        absence = default(default_aws_region),
        validate = validate_aws_region,
        auto = forbidden,
        samples(
            cli_valid = ["us-east-1"],
            cli_invalid = ["auto"],
            yaml_valid = ["us-west-2"],
            yaml_invalid = ["auto"],
        ),
    )]
    aws_region: Option<String>;

    /// Named AWS credentials profile for SigV4-signed requests (contract
    /// `EndpointConfig.awsProfile`); unset uses the AWS SDK's default
    /// credential chain. The snake spelling is the canonical Config-v2 key,
    /// with the camelCase spelling accepted as an input-only alias. The leaf
    /// is gated by `validate_sigv4_auth` like the rest of the `aws_*`
    /// triple, and reserves the literal `auto` spelling for the same reason.
    #[option(
        cli(
            long = "aws-profile",
            help = "Named AWS credentials profile. Unset uses the AWS SDK's default credential chain (environment variables, instance role, `~/.aws` default profile).",
            heading = "Endpoint",
            validate = validate_aws_profile_cli
        ),
        yaml(canonical = "aws_profile"),
        absence = default(default_aws_profile),
        validate = validate_aws_profile,
        auto = forbidden,
        samples(
            cli_valid = ["bench"],
            cli_invalid = ["auto"],
            yaml_valid = ["bench"],
            yaml_invalid = ["auto"],
        ),
    )]
    aws_profile: Option<String>;

    /// SigV4 signing name — the credential scope the signature is bound to,
    /// which is not always the API id (the `sagemaker-runtime` API signs as
    /// `sagemaker`) — required when `auth_type` is `sigv4` (contract
    /// `EndpointConfig.awsService`). The snake spelling is the canonical
    /// Config-v2 key, with the camelCase spelling accepted as an input-only
    /// alias. The leaf is gated by `validate_sigv4_auth` like the rest of
    /// the `aws_*` triple, and reserves the literal `auto` spelling for the
    /// same reason.
    #[option(
        cli(
            long = "aws-service",
            help = "SigV4 signing name — the credential scope the signature is bound to, which is not always the API id (the `sagemaker-runtime` API signs as `sagemaker`). Required when `--auth-type sigv4`.",
            heading = "Endpoint",
            validate = validate_aws_service_cli
        ),
        yaml(canonical = "aws_service"),
        absence = default(default_aws_service),
        validate = validate_aws_service,
        auto = forbidden,
        samples(
            cli_valid = ["sagemaker", "bedrock"],
            cli_invalid = ["auto"],
            yaml_valid = ["sagemaker", "bedrock"],
            yaml_invalid = ["auto"],
        ),
    )]
    aws_service: Option<String>;

    /// Name of the SageMaker endpoint to invoke (contract
    /// `SageMakerConfig.endpointName`): the YAML half of the sagemaker
    /// family, a member of the `sagemaker` manual section. Everything a set
    /// name implies — the SageMaker transport, the derived runtime URL, the
    /// SigV4 default — is the materialize-time derivation's
    /// (`aiperf_core::config::sagemaker::apply_sagemaker_derivation`). Config-v2
    /// spells it `endpointName` and accepts `endpoint_name` as an
    /// input-only alias.
    #[option(
        yaml(canonical = "sagemaker.endpointName"),
        absence = grouped(sagemaker_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["my-endpoint"],
            yaml_invalid = ["1"],
        ),
    )]
    sagemaker_endpoint_name: String;

    /// SageMaker `TargetModel` value for multi-model endpoints (contract
    /// `SageMakerConfig.targetModel`): the YAML half. Config-v2 spells it
    /// `targetModel` and accepts `target_model` as an input-only alias.
    #[option(
        yaml(canonical = "sagemaker.targetModel"),
        absence = grouped(sagemaker_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["model.tar.gz"],
            yaml_invalid = ["1"],
        ),
    )]
    sagemaker_target_model: String;

    /// SageMaker `InferenceComponentName` to target (contract
    /// `SageMakerConfig.inferenceComponentName`): the YAML half. Config-v2
    /// spells it `inferenceComponentName` and accepts
    /// `inference_component_name` as an input-only alias.
    #[option(
        yaml(
            canonical = "sagemaker.inferenceComponentName"
        ),
        absence = grouped(sagemaker_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["my-component"],
            yaml_invalid = ["1"],
        ),
    )]
    sagemaker_inference_component_name: String;

    /// SageMaker production variant to pin every request to (contract
    /// `SageMakerConfig.targetVariant`): the YAML half. Config-v2 spells it
    /// `targetVariant` and accepts `target_variant` as an input-only alias.
    #[option(
        yaml(canonical = "sagemaker.targetVariant"),
        absence = grouped(sagemaker_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["variant-b"],
            yaml_invalid = ["1"],
        ),
    )]
    sagemaker_target_variant: String;

    /// Name of the SageMaker endpoint to invoke: the CLI half
    /// (`--sagemaker-endpoint-name`). Fold-constructor primary of the
    /// sagemaker family: any presence among the four `--sagemaker-*` flags
    /// runs `sagemaker_cli_overlays`, which authors the
    /// `endpoint.sagemaker` section overlay with exactly the flags the user
    /// set (the oracle's `_maybe_build_sagemaker`).
    #[option(
        cli(
            long = "sagemaker-endpoint-name",
            help = "Name of the SageMaker endpoint to invoke. Usually the only AWS flag needed besides `--aws-region`: it selects the SageMaker transport, turns on SigV4 signing, and derives the runtime URL. Note that the endpoint type's usual path (e.g. `/v1/chat/completions`) is NOT used -- SageMaker routes on the request body, so every endpoint type is invoked through `/endpoints/{name}/invocations`.",
            heading = "Endpoint",
            construct = sagemaker_cli_overlays,
        ),
        absence = grouped(sagemaker_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["my-endpoint"], cli_invalid = []),
    )]
    sagemaker_endpoint_name_cli: String;

    /// SageMaker `TargetModel` value: the CLI half (`--sagemaker-target-model`).
    /// Fold-constructor member of `sagemaker_endpoint_name_cli`: the value
    /// reaches the section overlay through `sagemaker_cli_overlays`, not
    /// through a per-option overlay segment.
    #[option(
        cli(
            long = "sagemaker-target-model",
            help = "SageMaker `TargetModel` value, for multi-model endpoints only: SageMaker rejects requests that carry it on a single-model endpoint. Sent only when set, never derived from `-m`, since it is a relative model-artifact path. Not sent on streaming requests -- the streaming operation does not accept it.",
            heading = "Endpoint",
        ),
        cli_fold = sagemaker_endpoint_name_cli,
        absence = grouped(sagemaker_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["model.tar.gz"], cli_invalid = []),
    )]
    sagemaker_target_model_cli: String;

    /// SageMaker `InferenceComponentName` to target: the CLI half
    /// (`--sagemaker-inference-component-name`). Fold-constructor member of
    /// `sagemaker_endpoint_name_cli` (see `sagemaker_target_model_cli`).
    #[option(
        cli(
            long = "sagemaker-inference-component-name",
            help = "SageMaker `InferenceComponentName` to target, for endpoints hosting multiple inference components.",
            heading = "Endpoint",
        ),
        cli_fold = sagemaker_endpoint_name_cli,
        absence = grouped(sagemaker_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["my-component"], cli_invalid = []),
    )]
    sagemaker_inference_component_name_cli: String;

    /// SageMaker production variant to pin every request to: the CLI half
    /// (`--sagemaker-target-variant`). Fold-constructor member of
    /// `sagemaker_endpoint_name_cli` (see `sagemaker_target_model_cli`).
    #[option(
        cli(
            long = "sagemaker-target-variant",
            help = "SageMaker production variant to pin every request to, bypassing the endpoint's traffic split. Use to benchmark one variant of an A/B deployment in isolation.",
            heading = "Endpoint",
        ),
        cli_fold = sagemaker_endpoint_name_cli,
        absence = grouped(sagemaker_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["variant-b"], cli_invalid = []),
    )]
    sagemaker_target_variant_cli: String;

    /// Per-request timeout in seconds for the KV-cache reset hook (contract
    /// `ResetKvCacheConfig.timeout_seconds`). Config-v2 spells it
    /// `timeoutSeconds` and accepts `timeout_seconds` as an input-only
    /// alias. The `cli_invalid` sample is a non-numeric spelling, rejected by
    /// Clap's value parser naming the flag: `0` is accepted at the CLI (the
    /// positivity rejection lives at engine hook prepare) and a non-finite
    /// spelling fails the aggregate finite ensure, whose message names no
    /// flag.
    #[option(
        cli(
            long = "reset-kv-cache-timeout-seconds",
            help = "Timeout in seconds for each KV-cache reset request",
            heading = "Endpoint",
        ),
        yaml(canonical = "resetKvCache.timeoutSeconds"),
        absence = grouped(reset_kv_cache_section_default),
        validate = validate_reset_kv_cache_timeout_seconds,
        auto = literal,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["abc"],
            yaml_valid = ["30"],
            yaml_invalid = ["0"],
        ),
    )]
    reset_kv_cache_timeout_seconds: f64;

    /// Origin-relative path override for the KV-cache reset request
    /// (contract `ResetKvCacheConfig.path`).
    #[option(
        cli(
            long = "reset-kv-cache-path",
            help = "Origin-relative path override for the KV-cache reset request",
            heading = "Endpoint",
        ),
        yaml(canonical = "resetKvCache.path"),
        absence = grouped(reset_kv_cache_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["/reset"],
            yaml_valid = ["/reset"],
            yaml_invalid = ["1"],
        ),
    )]
    reset_kv_cache_path: String;

    /// Total retry budget in seconds across KV-cache reset trials
    /// (contract `ResetKvCacheConfig.max_retry_seconds`); 0 disables
    /// retries. YAML-only: the CLI surface has no spelling. Config-v2 spells
    /// it `maxRetrySeconds` and accepts `max_retry_seconds` as an input-only
    /// alias.
    #[option(
        yaml(canonical = "resetKvCache.maxRetrySeconds"),
        absence = grouped(reset_kv_cache_section_default),
        validate = validate_reset_kv_cache_max_retry_seconds,
        auto = literal,
        samples(
            yaml_valid = ["30", "0"],
            yaml_invalid = ["-1"],
        ),
    )]
    reset_kv_cache_max_retry_seconds: f64;

    /// Separate profiler control targets (contract
    /// `ServerProfilerConfig.urls`). YAML requires absolute HTTP(S) URLs; the
    /// CLI also accepts scheme-less host/port values and normalizes them to
    /// HTTP. Paths and queries are ignored when the hook selects origins.
    #[option(
        cli(
            long = "server-profiler-url",
            help = "Profiler control server URL(s), separate from inference URLs; repeat or use multiple values. Defaults to inference origins",
            heading = "Endpoint",
            value_delimiter = ',',
            num_args = 1..,
            validate = accept_any_authored_value,
        ),
        yaml(canonical = "serverProfiler.urls"),
        absence = grouped(server_profiler_section_default),
        validate = validate_server_profiler_urls,
        enum_values = parse_server_profiler_urls,
        auto = literal,
        samples(
            cli_valid = ["worker:9090", "http://other-worker:9090"],
            cli_invalid = ["http://user:secret@worker:9090"],
            yaml_valid = ["[http://worker:9090]"],
            yaml_invalid = ["[]", "[worker:9090]", "[http://user:secret@worker:9090]"],
        ),
    )]
    server_profiler_urls: Option<Vec<String>>;

    /// JSON object sent with profiler start requests (contract
    /// `ServerProfilerConfig.start_body`). A CLI object replaces the YAML
    /// object verbatim, including an explicit empty object.
    #[option(
        cli(
            long = "server-profiler-start-body",
            help = "JSON object sent with profiler start requests. Defaults to an empty request body",
            heading = "Endpoint",
        ),
        yaml(canonical = "serverProfiler.startBody"),
        absence = grouped(server_profiler_section_default),
        validate = accept_any_authored_value,
        enum_values = parse_server_profiler_start_body,
        auto = literal,
        samples(
            cli_valid = ["{\"num_steps\":20}", "{}"],
            cli_invalid = ["[]", "not-json"],
            yaml_valid = ["{num_steps: 20}", "{}"],
            yaml_invalid = ["[]", "\"text\""],
        ),
    )]
    server_profiler_start_body: serde_json::Map<String, serde_json::Value>;

    /// Per-request timeout in seconds for the server-profiler hooks
    /// (contract `ServerProfilerConfig.timeout_seconds`). Config-v2 spells
    /// it `timeoutSeconds` and accepts `timeout_seconds` as an input-only
    /// alias. The `cli_invalid` sample is a non-numeric spelling, rejected by
    /// Clap's value parser naming the flag: `0` is accepted at the CLI (the
    /// positivity rejection lives at engine hook prepare) and a non-finite
    /// spelling fails the aggregate finite ensure, whose message names no
    /// flag.
    #[option(
        cli(
            long = "server-profiler-timeout-seconds",
            help = "Timeout in seconds for each server-profiler request",
            heading = "Endpoint",
        ),
        yaml(canonical = "serverProfiler.timeoutSeconds"),
        absence = grouped(server_profiler_section_default),
        validate = validate_server_profiler_timeout_seconds,
        auto = literal,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["abc"],
            yaml_valid = ["30"],
            yaml_invalid = ["0"],
        ),
    )]
    server_profiler_timeout_seconds: f64;

    /// Origin-relative path override for the server-profiler start request
    /// (contract `ServerProfilerConfig.start_path`). Config-v2 spells it
    /// `startPath` and accepts `start_path` as an input-only alias.
    #[option(
        cli(
            long = "server-profiler-start-path",
            help = "Origin-relative path override for the server-profiler start request",
            heading = "Endpoint",
        ),
        yaml(canonical = "serverProfiler.startPath"),
        absence = grouped(server_profiler_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["/start"],
            yaml_valid = ["/start"],
            yaml_invalid = ["1"],
        ),
    )]
    server_profiler_start_path: String;

    /// Origin-relative path override for the server-profiler stop request
    /// (contract `ServerProfilerConfig.stop_path`). Config-v2 spells it
    /// `stopPath` and accepts `stop_path` as an input-only alias.
    #[option(
        cli(
            long = "server-profiler-stop-path",
            help = "Origin-relative path override for the server-profiler stop request",
            heading = "Endpoint",
        ),
        yaml(canonical = "serverProfiler.stopPath"),
        absence = grouped(server_profiler_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["/stop"],
            yaml_valid = ["/stop"],
            yaml_invalid = ["1"],
        ),
    )]
    server_profiler_stop_path: String;

    /// Jinja2 request-body template (contract `TemplateConfig.body`);
    /// required once `template` is authored.
    #[option(
        yaml(canonical = "template.body"),
        absence = required,
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["\"hello {{ text }}\""],
            yaml_invalid = ["1"],
        ),
    )]
    template_body: String;

    /// Response extraction path paired with the template (contract
    /// `TemplateConfig.responseField`); the fold default is `"text"`, owned
    /// by [`default_template_response_field`] and read through the
    /// generated `response_field_or_default()` accessor. Config-v2 spells
    /// it `responseField` and accepts `response_field` as an input-only
    /// alias.
    #[option(
        yaml(canonical = "template.responseField"),
        absence = default(default_template_response_field),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["choices"],
            yaml_invalid = ["1"],
        ),
    )]
    template_response_field: String;

    /// Synthetic time-to-first-token floor in milliseconds (contract
    /// `DryRunSettings.ttftMs`); finite and non-negative. The members of the
    /// `dryRun` manual section are declared in the schema's validation order
    /// so the generated validate-only apply arms fail on the same member the
    /// hand-written sweep did.
    #[option(
        yaml(canonical = "dryRun.ttftMs"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_ttft_ms,
        auto = forbidden,
        samples(
            yaml_valid = ["12"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_ttft_ms: f64;

    /// Synthetic inter-token latency floor in milliseconds (contract
    /// `DryRunSettings.itlMs`); finite and non-negative.
    #[option(
        yaml(canonical = "dryRun.itlMs"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_itl_ms,
        auto = forbidden,
        samples(
            yaml_valid = ["3"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_itl_ms: f64;

    /// Per-input-token TTFT growth coefficient in milliseconds (contract
    /// `DryRunSettings.ttftPerIslTokenMs`); finite, unbounded below zero.
    #[option(
        yaml(canonical = "dryRun.ttftPerIslTokenMs"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_ttft_per_isl_token_ms,
        auto = forbidden,
        samples(
            yaml_valid = ["0.5"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_ttft_per_isl_token_ms: f64;

    /// Quadratic concurrency TTFT contention coefficient in milliseconds
    /// (contract `DryRunSettings.ttftConcurrencyQuadMs`); finite, unbounded
    /// below zero.
    #[option(
        yaml(canonical = "dryRun.ttftConcurrencyQuadMs"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_ttft_concurrency_quad_ms,
        auto = forbidden,
        samples(
            yaml_valid = ["0.5"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_ttft_concurrency_quad_ms: f64;

    /// Per-output-token ITL growth coefficient in milliseconds (contract
    /// `DryRunSettings.itlPerOslTokenMs`); finite, unbounded below zero.
    #[option(
        yaml(canonical = "dryRun.itlPerOslTokenMs"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_itl_per_osl_token_ms,
        auto = forbidden,
        samples(
            yaml_valid = ["0.5"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_itl_per_osl_token_ms: f64;

    /// Linear concurrency ITL contention coefficient in milliseconds
    /// (contract `DryRunSettings.itlConcurrencyLinMs`); finite, unbounded
    /// below zero.
    #[option(
        yaml(canonical = "dryRun.itlConcurrencyLinMs"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_itl_concurrency_lin_ms,
        auto = forbidden,
        samples(
            yaml_valid = ["0.5"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_itl_concurrency_lin_ms: f64;

    /// TTFT jitter coefficient of variation (contract
    /// `DryRunSettings.ttftJitterCv`); finite and non-negative.
    #[option(
        yaml(canonical = "dryRun.ttftJitterCv"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_ttft_jitter_cv,
        auto = forbidden,
        samples(
            yaml_valid = ["0.1"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_ttft_jitter_cv: f64;

    /// ITL jitter coefficient of variation (contract
    /// `DryRunSettings.itlJitterCv`); finite and non-negative.
    #[option(
        yaml(canonical = "dryRun.itlJitterCv"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_itl_jitter_cv,
        auto = forbidden,
        samples(
            yaml_valid = ["0.1"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_itl_jitter_cv: f64;

    /// KV-cache utilization fraction driving cache-pressure latency
    /// (contract `DryRunSettings.kvUtilization`); finite and within [0, 1].
    #[option(
        yaml(canonical = "dryRun.kvUtilization"),
        absence = grouped(dry_run_section_default),
        validate = validate_dry_run_kv_utilization,
        auto = forbidden,
        samples(
            yaml_valid = ["0.7"],
            yaml_invalid = ["\"fast\""],
        ),
    )]
    dry_run_kv_utilization: f64;

    /// Seed for the synthetic latency sampler (contract
    /// `DryRunSettings.seed`); unvalidated by the schema.
    #[option(
        yaml(canonical = "dryRun.seed"),
        absence = grouped(dry_run_section_default),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["42"],
            yaml_invalid = ["\"seven\""],
        ),
    )]
    dry_run_seed: u64;

    /// Latency model selector (contract `DryRunSettings.latencyModel`);
    /// unvalidated by the schema.
    #[option(
        yaml(canonical = "dryRun.latencyModel"),
        absence = grouped(dry_run_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["\"linear\""],
            yaml_invalid = ["1"],
        ),
    )]
    dry_run_latency_model: String;

    /// Clock selector for the synthetic transport (contract
    /// `DryRunSettings.clock`); unvalidated by the schema.
    #[option(
        yaml(canonical = "dryRun.clock"),
        absence = grouped(dry_run_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["\"sim\""],
            yaml_invalid = ["1"],
        ),
    )]
    dry_run_clock: String;

    /// Synthetic dry-run transport switch (the CLI half of the
    /// `benchmark.endpoint.dryRun` registry row): `--dry-run` routes the run
    /// onto the analytic `dry_run` transport. Fold-constructor primary: any
    /// presence among the switch and the `--dry-run-*` value flags runs
    /// `dry_run_cli_overlays`, which authors the cross-owner
    /// `run.config.transport` overlay the per-option `EndpointOverlay` enum
    /// cannot name. Value flags without the switch author nothing; the
    /// `profile` CLI warns that they were dropped without claiming liveness:
    /// Config-v2 can independently select the dry-run transport. The warning
    /// is emitted after plan resolution and names the spelling the plan used
    /// (`benchmark.transport` or `benchmark.endpoint.dryRun`), directing the
    /// user to author the value in that existing section rather than adding
    /// the mutually exclusive sibling or replacing the document's entire
    /// transport. The `--transport`/`--dry-run`
    /// mutex ensure stays hand-written in `profile.rs` at its validation
    /// point.
    #[option(
        cli(
            long = "dry-run",
            help = "Exercise the full benchmark pipeline without network I/O to the benchmarked endpoint: synthetic responses from an analytic latency model",
            heading = "Endpoint",
            shape = "switch",
            construct = dry_run_cli_overlays,
        ),
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    dry_run: bool;

    /// Clock selector for `--dry-run` (for example `sim`). Fold-constructor
    /// member of `dry_run`: the value reaches the transport overlay through
    /// `dry_run_cli_overlays`, not through a per-option overlay segment.
    /// `validate_dry_run_clock` rejects invalid values only with `--dry-run`.
    /// The generated invalid-sample harness omits `cli_companion`, so its empty
    /// invalid list below is a harness limitation, not an unrestricted grammar;
    /// binary coverage owns the paired-switch refusal and no-switch ignore case.
    #[option(
        cli(long = "dry-run-clock", help = "Clock driver for --dry-run: `sim` (deterministic virtual time, default) or `real` (wall clock; required for live OTLP and MLflow streaming, which a virtual clock cannot drive)", heading = "Endpoint"),
        cli_fold = dry_run,
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["sim"], cli_invalid = []),
    )]
    dry_run_clock_cli: String;

    /// Synthetic TTFT floor for `--dry-run` in milliseconds.
    /// Fold-constructor member of `dry_run` (see `dry_run_clock_cli`).
    #[option(
        cli(long = "dry-run-ttft-ms", help = "Synthetic time-to-first-token floor for --dry-run, in milliseconds", heading = "Endpoint"),
        cli_fold = dry_run,
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["12"], cli_invalid = ["abc"]),
    )]
    dry_run_ttft_ms_cli: f64;

    /// Synthetic ITL floor for `--dry-run` in milliseconds.
    /// Fold-constructor member of `dry_run` (see `dry_run_clock_cli`).
    #[option(
        cli(long = "dry-run-itl-ms", help = "Synthetic inter-token latency floor for --dry-run, in milliseconds", heading = "Endpoint"),
        cli_fold = dry_run,
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["3"], cli_invalid = ["abc"]),
    )]
    dry_run_itl_ms_cli: f64;

    // The endpoint owner's four remaining registry leaves. `endpoint_type`
    // is a plain `String` whose reserved `auto` spelling is refused on both
    // surfaces (endpoint type is not auto-detectable; see the option's doc).
    // `url` is the fold-constructor primary of the url/urls pair: its hand
    // constructor owns the token mapping and yields to
    // `dry_run_cli_overlays` under `--dry-run`, keeping the dry-run arm's
    // precedence byte-identical. `urls` is the YAML-only sibling whose list
    // elements stay literal. `transport` is the YAML-only validated leaf
    // whose declared validator owns the verbatim `"http"` plugin-id
    // rejection.

    /// Endpoint type (wire `run.cfg.endpoint.type`, authored as
    /// `benchmark.endpoint.type` / `--endpoint-type`). A free `String` on
    /// both surfaces: the schema's closed enum and the typed wire
    /// conversion stay the rejection boundary, so unknown spellings fail
    /// late at endpoint-registry deserialize exactly as at base. The
    /// reserved `auto` spelling is refused on both surfaces: the endpoint
    /// type cannot be inferred from the endpoint URL (`--url` names the API
    /// server, not the API surface), so the token fails closed rather than
    /// silently resolving to `chat`. The pinned oracle has no endpoint-type
    /// auto-detection either — its `--endpoint-type` is a closed enum with
    /// no `auto` member — so there is no counterpart behavior to match.
    #[option(
        cli(
            long = "endpoint-type",
            help = "The API endpoint type to benchmark; determines request/response format and supported features (for example `chat`, `completions`, `embeddings`, `rankings`)",
            heading = "Endpoint",
            pack = pack_endpoint_type,
            variant = Type,
            validate = validate_endpoint_type_cli,
        ),
        yaml(canonical = "type", apply = manual),
        wire = derived,
        absence = default(default_endpoint_type),
        validate = validate_endpoint_type,
        auto = forbidden,
        samples(
            cli_valid = ["chat"],
            cli_invalid = ["auto"],
            yaml_valid = ["chat"],
            yaml_invalid = ["auto", "42"],
        ),
    )]
    endpoint_type: String;

    /// Singular endpoint URL (wire `run.cfg.endpoint.urls[0]`, authored as
    /// `benchmark.endpoint.url` / `--url` with `-u` and the `--endpoint-url`
    /// visible alias). Fold-constructor primary of the url/urls pair: the
    /// constructor maps the exact `auto` token to provenance `Auto`
    /// (`--url auto` means detection; the literal
    /// spelling remains available as `--url http://auto`), normalizes every
    /// other value into the single-element `Urls` overlay, and yields to
    /// `dry_run_cli_overlays` under `--dry-run`. The YAML surface mirrors the
    /// oracle's `url`→`urls` hoist: a
    /// co-authored `urls` wins and the singular drops at the endpoint
    /// capture, while a non-string singular authors `urls` directly; only
    /// the singular string `url: auto` maps to `Auto`.
    #[option(
        cli(
            long = "url",
            help = "Base URL(s) of the API server(s) to benchmark; repeatable, multi-token, and comma-separated for load balancing across multiple instances (`auto` resolves to the default endpoint, http://127.0.0.1:8000)",
            heading = "Endpoint",
            short = 'u',
            visible_aliases = ["endpoint-url"],
            field = Vec<String>,
            value_delimiter = ',',
            num_args = 1..,
            construct = url_cli_overlays,
        ),
        yaml(canonical = "url", apply = manual),
        wire = derived,
        absence = grouped(url_cli_overlays),
        validate = accept_any_authored_value,
        auto = detect("endpoint_urls"),
        samples(
            cli_valid = ["http://localhost:8000"],
            cli_invalid = [],
            yaml_valid = ["localhost:8000"],
            yaml_invalid = ["42"],
        ),
    )]
    url: String;

    /// Endpoint URL list (wire `run.cfg.endpoint.urls`, authored as
    /// `benchmark.endpoint.urls`). The YAML-only sibling of `url`: list
    /// elements are always literal (a `urls: ["auto"]` element normalizes
    /// to `http://auto` exactly as at base); the hand fold owns the
    /// url/urls hoist grammar (urls wins when both are authored, mirroring
    /// the oracle) and the per-element normalization.
    #[option(
        yaml(canonical = "urls", apply = manual),
        wire = derived,
        absence = default(default_endpoint_urls),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["[localhost:8000]"],
            yaml_invalid = ["42"],
        ),
        converter_authors = "endpoint.urls",
    )]
    urls: Vec<String>;

    /// Endpoint-level transport plugin id (the
    /// `benchmark.endpoint.transport` registry row). The schema's
    /// `TransportType` enum ships only `"http"`; native keeps transport
    /// selection at `benchmark.transport`, so the declared validator owns
    /// the consistency rejection verbatim at the canonical apply position.
    /// `auto = literal`: the base rejects the `auto` spelling through the
    /// same message, so the literal policy preserves the acceptance grammar
    /// exactly.
    #[option(
        yaml(
            canonical = "transport",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_normalized_string,
            apply = manual
        ),
        wire = derived,
        absence = default(default_endpoint_transport),
        validate = validate_endpoint_transport,
        auto = literal,
        samples(
            yaml_valid = ["http"],
            yaml_invalid = ["grpc"],
        ),
    )]
    transport: String;

    /// `--header` (wire `run.cfg.endpoint.headers` through the `Headers`
    /// operation). A parsing-contract option: `header_cli_overlays` applies
    /// the oracle tuple-list grammar. Declared after every other endpoint
    /// option so the headers fold after the endpoint overlays.
    #[option(
        cli(
            long = "header",
            short = 'H',
            help = "Custom HTTP headers to include with every request",
            heading = "Endpoint",
            construct = header_cli_overlays,
        ),
        wire = derived,
        absence = default(default_cli_headers),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["X-Trace:abc"], cli_invalid = ["nopair"]),
    )]
    header: Vec<String>;

    /// `--extra-inputs` (wire `run.cfg.endpoint.extra` through the
    /// `CliExtra` operation). A parsing-contract option:
    /// `extra_inputs_cli_overlays` applies the oracle tuple-list grammar, and
    /// endpoint materialization applies the `payload_template` lift against
    /// the resolved endpoint type.
    #[option(
        cli(
            long = "extra-inputs",
            help = "Additional input parameters to include in every API request payload",
            heading = "Endpoint",
            num_args = 1..,
            construct = extra_inputs_cli_overlays,
        ),
        wire = derived,
        absence = default(default_cli_extra_inputs),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["max_tokens:16"], cli_invalid = ["nopair"]),
    )]
    extra_inputs: Vec<String>;
}

/// Descriptor record of the `resetKvCache` section's wire-struct default
/// owner: the union materializes `Default::default()` for `true`, and the
/// grouped absence policy names this function. The descriptor stores the
/// name and compile-checks the function reference without calling it.
pub(crate) fn reset_kv_cache_section_default()
-> crate::resolve::options::canonical_plan::ResetKvCacheConfig {
    crate::resolve::options::canonical_plan::ResetKvCacheConfig::default()
}

/// Descriptor record of the `serverProfiler` section's wire-struct default
/// owner: the union materializes `Default::default()` for `true`, and the
/// grouped absence policy names this function. The descriptor stores the
/// name and compile-checks the function reference without calling it.
pub(crate) fn server_profiler_section_default()
-> crate::resolve::options::canonical_plan::ServerProfilerConfig {
    crate::resolve::options::canonical_plan::ServerProfilerConfig::default()
}

/// Canonical default owner for the template response field: `"text"` (the
/// schema's `TemplateConfig.responseField` default; the engine treats
/// `"text"` as the implicit default in `template.rs`). Hand consumption
/// reads it through the generated `response_field_or_default()` accessor, so
/// the declaration and the fold cannot drift.
pub(crate) fn default_template_response_field() -> String {
    "text".to_owned()
}

/// Descriptor record of the `dryRun` section's default owner: an authored
/// section materializes the wire transport's defaults before filling its
/// authored members, and the grouped absence policy names this function. The
/// descriptor stores the name and compile-checks the function reference without calling it.
pub(crate) fn dry_run_section_default() -> DryRunConfig {
    DryRunConfig::default()
}

/// Fold constructor for the `--dry-run` family: the switch authors the
/// synthetic endpoint URL (the dry-run transport's loopback target) and the
/// cross-owner transport overlay (the endpoint owner's per-option
/// `EndpointOverlay` enum cannot name `run.config.transport`), with the
/// value flags filling the authored payload slots. Value flags without the
/// switch author nothing; the `profile` CLI warns only about that drop, not
/// about liveness, since Config-v2 can independently author a dry-run transport.
/// That warning is emitted after plan resolution and names the authored
/// spelling, so its advice edits the existing section instead of adding the
/// mutually exclusive sibling. Over a non-dry-run base the CLI switch replaces
/// the whole transport; over a dry-run base it merges only the authored members.
/// The
/// `--transport`/`--dry-run` mutex ensure stays hand-written
/// in `profile.rs` at its hand-written position. The URL push reproduces the
/// base dry-run arm's `[Urls, Transport]` overlay order; the `url`
/// constructor yields to this family under `--dry-run`, so the two are
/// mutually exclusive, so the overlay order is invisible.
fn dry_run_cli_overlays(
    args: &CanonicalEndpointArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    if !args.dry_run {
        return Ok(Vec::new());
    }
    // `--dry-run-clock`'s value is decided from argv alone, so an unknown
    // spelling is a usage error (exit 2, `docs/rust/reference/cli-exit-codes.md`),
    // not the runtime transport-decode failure (exit 1) it would otherwise
    // become after the whole plan is prepared. Validating here rather than as
    // a `cli(...)` validator keeps the documented oracle parity that a
    // `--dry-run-*` value flag without the `--dry-run` switch authors nothing
    // and is silently ignored: this arm only runs with the switch set.
    if let Some(clock) = &args.dry_run_clock {
        validate_dry_run_clock(clock)?;
    }
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::Endpoint(
            crate::resolve::options::canonical_plan::EndpointOverlay::Urls(
                AuthoredValue::Explicit(vec!["http://dry-run.invalid".to_owned()]),
            ),
        ),
        crate::resolve::options::canonical_plan::CanonicalOverlay::Transport(
            AuthoredValue::Explicit(Transport::DryRun(Box::new(DryRunConfig {
                ttft_ms: args.dry_run_ttft_ms,
                itl_ms: args.dry_run_itl_ms,
                clock: args.dry_run_clock.clone(),
                ..DryRunConfig::default()
            }))),
        ),
    ])
}

/// Fold constructor for the `--sagemaker-*` family: any presence among the
/// four flags authors the `endpoint.sagemaker` section overlay with exactly
/// the flags the user set (the oracle's `_maybe_build_sagemaker`, which
/// collects the flat CLI flags into the nested config group the same way
/// `reset_kv_cache` splits them). The transport implication, conflict and
/// orphan rejections, URL derivation, and SigV4 default all belong to the
/// materialize-time derivation
/// (`aiperf_core::config::sagemaker::apply_sagemaker_derivation`), which runs on
/// the typed configuration every authoring surface funnels into.
fn sagemaker_cli_overlays(
    args: &CanonicalEndpointArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    let routing = aiperf_core::model::exchange::endpoint::SageMakerRouting {
        endpoint_name: args.sagemaker_endpoint_name.clone(),
        target_model: args.sagemaker_target_model.clone(),
        inference_component_name: args.sagemaker_inference_component_name.clone(),
        target_variant: args.sagemaker_target_variant.clone(),
    };
    if routing.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::Endpoint(
            crate::resolve::options::canonical_plan::EndpointOverlay::SageMaker(routing),
        ),
    ])
}

/// Section default owner for the `sagemaker` manual section (the oracle's
/// all-None `SageMakerConfig`): the YAML members' grouped absence policy
/// names this function. The descriptor stores the name; the macro's
/// existence check references it.
pub(crate) fn sagemaker_section_default() -> aiperf_core::model::exchange::endpoint::SageMakerRouting
{
    aiperf_core::model::exchange::endpoint::SageMakerRouting::default()
}

/// Canonical default owner for the endpoint type: `"chat"` (the schema's
/// default). Production — the profile fold reads it through the declaration
/// so the YAML placeholder and the declared absence default cannot drift.
pub fn default_endpoint_type() -> String {
    "chat".to_owned()
}

/// Canonical default owner for the endpoint URL list: the shared
/// `default_endpoint()` URLs (the value the `endpoint_urls` detector
/// returns). Test-only: generated omission coverage instantiates it.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_endpoint_urls() -> Vec<String> {
    crate::resolve::options::canonical_plan::default_endpoint().urls
}

/// Canonical default owner for the endpoint transport plugin id: absent
/// (native keeps transport selection at `benchmark.transport`). Test-only:
/// generated omission coverage instantiates it.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_endpoint_transport() -> Option<String> {
    None
}

/// Pack for `--endpoint-type`: the wire newtype wraps the authored spelling
/// verbatim; unknown spellings fail late at endpoint-registry deserialize
/// exactly as at base.
fn pack_endpoint_type(value: String) -> EndpointType {
    EndpointType(value)
}

/// Canonical validator for the endpoint transport plugin id: the schema's
/// `TransportType` enum ships `"http"` and `"sagemaker"`, so every other
/// spelling — including the `auto` token under the leaf's literal policy —
/// fails with the base's verbatim message. `sagemaker` routes onto
/// `benchmark.transport` in the profile fold (the oracle keeps transport
/// selection on the endpoint; native keeps it at the benchmark level).
fn validate_endpoint_transport(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value == "http" || value == "sagemaker",
        "endpoint.transport must be \"http\" or \"sagemaker\", the shipped transport plugin ids"
    );
    Ok(())
}

/// The refusal for the reserved `auto` spelling on the endpoint type, shared
/// by both authoring surfaces and the hand-written YAML fold so the wording
/// cannot drift.
///
/// Endpoint type is not auto-detectable: `--url` names the API server, not
/// the API surface, so the base URL carries no endpoint-type signal. The
/// pinned oracle has no endpoint-type auto-detection either — its
/// `--endpoint-type` is a closed enum with no `auto` member — so the token
/// fails closed rather than silently resolving to `chat`. `key` names the
/// surface that rejected it (`endpoint.type` on YAML, `--endpoint-type` on
/// the CLI).
pub fn endpoint_type_auto_refusal(key: &str) -> String {
    format!(
        "{key} does not support automatic detection: `auto` cannot be inferred \
         from the endpoint URL; name the endpoint type explicitly (for example \
         `chat`, `completions`, `embeddings`, `rankings`)"
    )
}

/// Canonical validator for the endpoint type: refuse reserved `auto` and the
/// retired simulation endpoint while preserving plugin endpoint identifiers.
fn validate_endpoint_type(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value != "auto",
        "{}",
        endpoint_type_auto_refusal("endpoint.type")
    );
    Ok(())
}

/// CLI-side validator for the endpoint type: the same rule, naming the flag.
fn validate_endpoint_type_cli(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value != "auto",
        "{}",
        endpoint_type_auto_refusal("--endpoint-type")
    );
    Ok(())
}

/// Fold constructor for the url/urls pair: the singular `--url` maps the
/// exact `auto` token to provenance `Auto` and normalizes
/// every other value into the single-element `Urls` overlay. The constructor
/// yields to `dry_run_cli_overlays` under `--dry-run`, keeping the dry-run
/// arm's precedence byte-identical; the two are mutually exclusive, so the
/// overlay order is invisible.
/// `--header` constructor: the oracle tuple-list contract.
///
/// `--header` carries the same tuple-list contract as
/// `--extra-inputs` (oracle `parse_str_or_dict_as_tuple_list`): `{`-prefixed
/// tokens are JSON objects, otherwise comma-joined pairs split on the
/// first colon with both sides trimmed and values coerced (the `{` JSON branch
/// keeps values verbatim). The oracle's
/// `dict[str, str]` headers model then refuses coerced non-string values
/// (probed: pydantic string_type, exit 1) and accepts an empty name
/// (probed: the run proceeds past parsing). The map keeps CLI order: the
/// oracle's dict sends authored headers in the order they were given.
/// Canonical default owner for `--header`: no headers. Referenced only by the
/// generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_cli_headers() -> Vec<String> {
    Vec::new()
}

/// `--extra-inputs` constructor: the oracle tuple-list contract. An authored
/// empty object arrives as an empty `CliExtra`, which clears the map.
fn extra_inputs_cli_overlays(
    args: &CanonicalEndpointArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    let mut endpoint_extra = serde_json::Map::new();
    for (extra_index, extra) in args.extra_inputs.iter().enumerate() {
        // Oracle contract (`_parse_str_as_tuple_list`): a `{`-prefixed token
        // is STRICT JSON
        // — invalid input refuses; it never falls back to pair parsing.
        // Otherwise the token splits on commas into pairs, each pair splits
        // on the FIRST colon with both sides trimmed, and the value is
        // coerced by the oracle's `coerce_value`.
        // `payload_template` is template source text (inline body, file
        // path, or named template), never coerced — the oracle converter
        // lifts it raw.
        if extra.starts_with('{') {
            let values: serde_json::Map<String, serde_json::Value> =
                serde_json::from_str(extra).map_err(|error| {
                    // A malformed --extra-inputs value is an argv-conversion
                    // failure: the usage-error class (exit 2). The oracle
                    // exits 1 on the same input — cyclopts renders every
                    // validation failure as exit 1.
                    aiperf_core::terminal::output::usage_error(format!(
                        "--extra-inputs input <redacted> is not valid JSON (occurrence {}, line {}, column {})",
                        extra_index + 1, error.line(), error.column()
                    ))
                })?;
            // Oracle `_parse_str_as_tuple_list`: the `{` branch returns the
            // parsed JSON object's items verbatim, with no `coerce_value`.
            // '{"a":"1"}' keeps the string "1"; only the `k:v` shorthand
            // below coerces.
            endpoint_extra.extend(values);
            continue;
        }
        for pair in extra.split(',') {
            let (key, value) = pair.split_once(':').ok_or_else(|| {
                aiperf_core::terminal::output::usage_error(format!(
                    "--extra-inputs requires KEY:VALUE or a JSON object; input <redacted> (occurrence {})",
                    extra_index + 1
                ))
            })?;
            let key = key.trim();
            let value = value.trim();
            let value = if key == "payload_template" {
                serde_json::Value::String(value.to_owned())
            } else {
                crate::resolve::options::config::values::coerce_extra_value(value)
            };
            endpoint_extra.insert(key.to_owned(), value);
        }
    }
    // A malformed template control is refused at compile time, before the
    // materialization lift could erase it; the oracle validates the lifted
    // body even for non-template types, and native also rejects null.
    if let Some(template) = endpoint_extra.get("payload_template") {
        let kind = match template {
            serde_json::Value::Null => "null",
            serde_json::Value::Bool(_) => "boolean",
            serde_json::Value::Number(_) => "number",
            serde_json::Value::String(_) => "string",
            serde_json::Value::Array(_) => "array",
            serde_json::Value::Object(_) => "object",
        };
        anyhow::ensure!(
            template.is_string(),
            "endpoint.extra.payload_template must be a string, got {kind}; \
             use an inline template body, file path, or named template"
        );
    }
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::Endpoint(
            crate::resolve::options::canonical_plan::EndpointOverlay::CliExtra(endpoint_extra),
        ),
    ])
}

/// Canonical default owner for `--extra-inputs`: none. Referenced only by
/// the generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_cli_extra_inputs() -> Vec<String> {
    Vec::new()
}

fn header_cli_overlays(
    args: &CanonicalEndpointArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
    for (header_index, header) in args.header.iter().enumerate() {
        if header.starts_with('{') {
            let values: serde_json::Map<String, serde_json::Value> =
                serde_json::from_str(header).map_err(|error| {
                    aiperf_core::terminal::output::usage_error(format!(
                        "--header input <redacted> is not valid JSON (occurrence {}, line {}, column {})",
                        header_index + 1, error.line(), error.column()
                    ))
                })?;
            // Oracle `_parse_str_as_tuple_list`: the `{` branch keeps JSON
            // values verbatim (no `coerce_value`), so a string stays a string
            // and only a non-string JSON value is refused by `dict[str, str]`.
            for (name, value) in values {
                crate::resolve::options::config::values::insert_coerced_header(
                    &mut headers,
                    &name,
                    value,
                )?;
            }
            continue;
        }
        for pair in header.split(',') {
            let (name, value) = pair.split_once(':').ok_or_else(|| {
                aiperf_core::terminal::output::usage_error(format!(
                    "--header requires NAME:VALUE or a JSON object; input <redacted> (occurrence {})",
                    header_index + 1
                ))
            })?;
            let name = name.trim();
            let value = crate::resolve::options::config::values::coerce_extra_value(value.trim());
            crate::resolve::options::config::values::insert_coerced_header(
                &mut headers,
                name,
                value,
            )?;
        }
    }
    // An empty map here means the user authored only empty objects
    // (`--header '{}'`): the overlay carries the clear intent
    // instead of vanishing at the producer.
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::Endpoint(
            crate::resolve::options::canonical_plan::EndpointOverlay::Headers(headers),
        ),
    ])
}

fn url_cli_overlays(
    args: &CanonicalEndpointArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    if args.dry_run {
        return Ok(Vec::new());
    }
    // The oracle's `--url` is one list-typed flag with
    // `consume_multiple=True` (repeats append, multiple tokens after one
    // flag are consumed, commas split — probed). Only the exact single
    // `auto` token maps to detection; an `auto` element inside a list
    // normalizes literally, matching the YAML `urls:` element rule.
    if args.url.is_empty() {
        return Ok(Vec::new());
    }
    // The exact-token auto check trims first: a space-padded `auto` means
    // detection, not a literal host (the elements trim regardless).
    let authored = if args.url.len() == 1 && args.url[0].trim() == "auto" {
        AuthoredValue::Auto
    } else {
        AuthoredValue::Explicit(
            args.url
                .iter()
                .map(|url| crate::resolve::options::config::values::normalize_http_url(url.trim()))
                .collect(),
        )
    };
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::Endpoint(
            crate::resolve::options::canonical_plan::EndpointOverlay::Urls(authored),
        ),
    ])
}

fn validate_server_profiler_urls(urls: &Option<Vec<String>>) -> anyhow::Result<()> {
    if let Some(urls) = urls {
        aiperf_core::config::model::endpoint::validate_server_profiler_urls(urls)?;
    }
    Ok(())
}

fn parse_server_profiler_urls(raw: &str) -> anyhow::Result<Vec<String>> {
    let normalized = normalize_server_profiler_urls(raw.split(',').map(str::to_owned).collect());
    aiperf_core::config::model::endpoint::validate_server_profiler_urls(&normalized)?;
    Ok(normalized)
}

fn normalize_server_profiler_urls(urls: Vec<String>) -> Vec<String> {
    urls.iter()
        .map(|url| crate::resolve::options::config::values::normalize_http_url(url.trim()))
        .collect()
}

fn parse_server_profiler_start_body(
    raw: &str,
) -> anyhow::Result<serde_json::Map<String, serde_json::Value>> {
    serde_json::from_str(raw)
        .map_err(|_| anyhow::anyhow!("--server-profiler-start-body must be a JSON object"))
}

/// Canonical validator for `endpoint.dryRun.ttftMs`: finite and non-negative
/// (the schema's DryRunSettings bounds).
fn validate_dry_run_ttft_ms(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(value.is_finite(), "endpoint.dryRun.ttftMs must be finite");
    anyhow::ensure!(*value >= 0.0, "endpoint.dryRun.ttftMs must be non-negative");
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.itlMs`: finite and
/// non-negative.
fn validate_dry_run_itl_ms(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(value.is_finite(), "endpoint.dryRun.itlMs must be finite");
    anyhow::ensure!(*value >= 0.0, "endpoint.dryRun.itlMs must be non-negative");
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.ttftPerIslTokenMs`: finite (the
/// per-token growth coefficients are unbounded below zero).
fn validate_dry_run_ttft_per_isl_token_ms(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "endpoint.dryRun.ttftPerIslTokenMs must be finite"
    );
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.ttftConcurrencyQuadMs`: finite.
fn validate_dry_run_ttft_concurrency_quad_ms(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "endpoint.dryRun.ttftConcurrencyQuadMs must be finite"
    );
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.itlPerOslTokenMs`: finite.
fn validate_dry_run_itl_per_osl_token_ms(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "endpoint.dryRun.itlPerOslTokenMs must be finite"
    );
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.itlConcurrencyLinMs`: finite.
fn validate_dry_run_itl_concurrency_lin_ms(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "endpoint.dryRun.itlConcurrencyLinMs must be finite"
    );
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.ttftJitterCv`: finite and
/// non-negative.
fn validate_dry_run_ttft_jitter_cv(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "endpoint.dryRun.ttftJitterCv must be finite"
    );
    anyhow::ensure!(
        *value >= 0.0,
        "endpoint.dryRun.ttftJitterCv must be non-negative"
    );
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.itlJitterCv`: finite and
/// non-negative.
fn validate_dry_run_itl_jitter_cv(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "endpoint.dryRun.itlJitterCv must be finite"
    );
    anyhow::ensure!(
        *value >= 0.0,
        "endpoint.dryRun.itlJitterCv must be non-negative"
    );
    Ok(())
}

/// Canonical validator for `endpoint.dryRun.kvUtilization`: a finite
/// fraction within [0, 1].
fn validate_dry_run_kv_utilization(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && (0.0..=1.0).contains(value),
        "endpoint.dryRun.kvUtilization must be finite and within [0, 1]"
    );
    Ok(())
}

/// Refuse a `--dry-run-clock` spelling the `dry_run` transport cannot decode.
///
/// The runtime decodes the authored clock into
/// `aiperf_core::clock::dry_run::DryRunClock`, whose serde
/// `snake_case` spellings are `sim` and `real`. An unknown spelling otherwise
/// fails only after the whole plan is prepared, as a runtime transport-decode
/// error (exit 1); the value is decided from argv alone, so it belongs to the
/// usage-error class (exit 2, `docs/rust/reference/cli-exit-codes.md`). Decode the
/// owning runtime enum rather than maintaining a second accepted-value set.
/// `dry_run_clock_grammar_mirrors_the_runtime_enum` pins the curated spellings.
fn validate_dry_run_clock(value: &str) -> anyhow::Result<()> {
    use aiperf_core::clock::dry_run::DryRunClock;
    use serde::Deserialize as _;

    let decoder = serde::de::value::StrDeserializer::<serde::de::value::Error>::new(value);
    if DryRunClock::deserialize(decoder).is_ok() {
        return Ok(());
    }
    Err(aiperf_core::terminal::output::usage_error(format!(
        "--dry-run-clock must be `sim` or `real`; got `{value}`"
    )))
}

/// Canonical validator for a YAML-authored KV-cache reset request timeout:
/// finite and positive.
fn validate_reset_kv_cache_timeout_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value > 0.0,
        "endpoint.resetKvCache.timeoutSeconds must be finite and positive"
    );
    Ok(())
}

/// Canonical validator for a YAML-authored KV-cache reset retry budget:
/// finite and non-negative, where 0 disables retries.
fn validate_reset_kv_cache_max_retry_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value >= 0.0,
        "endpoint.resetKvCache.maxRetrySeconds must be finite and non-negative"
    );
    Ok(())
}

/// Canonical validator for a YAML-authored server-profiler request timeout:
/// finite and positive.
fn validate_server_profiler_timeout_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value > 0.0,
        "endpoint.serverProfiler.timeoutSeconds must be finite and positive"
    );
    Ok(())
}

/// Canonical default owner for the endpoint request timeout: six hours. The
/// canonical materializer applies it after CLI/YAML merge; `Absent` is not a
/// default. Must equal the resolved model's serde default
/// (`default_timeout_seconds` in `aiperf_core::config::model::endpoint`): a
/// divergent default here silently rewrites an omitted timeout into
/// non-default client policy — see the `default_connection_limit` comment
/// there for the same hazard pattern.
pub fn default_timeout_seconds() -> f64 {
    21_600.0
}

/// Canonical validator for a YAML-authored endpoint timeout: finite and
/// non-negative, where 0 disables the timeout.
fn validate_timeout_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value >= 0.0,
        "endpoint.timeout must be finite and non-negative (0 = no timeout)"
    );
    Ok(())
}

/// CLI validator for an explicitly authored `--request-timeout-seconds`: the
/// stricter CLI surface requires a positive value.
fn validate_timeout_seconds_cli(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(*value > 0.0, "--request-timeout-seconds must be positive");
    Ok(())
}

/// Canonical default owner for the endpoint read-idle deadline: disabled.
/// The canonical materializer applies it after CLI/YAML merge; `Absent` is not
/// a default. Must equal the resolved model's serde default
/// (`default_read_idle_timeout` in
/// `aiperf_core::config::model::endpoint`) — see
/// [`default_timeout_seconds`] for the divergence hazard.
///
/// The oracle has no per-read deadline. An explicitly authored positive value
/// still enables the native bound; the total request deadline applies either way.
pub fn default_read_idle_timeout() -> f64 {
    0.0
}

/// Canonical validator for a YAML-authored read-idle deadline: finite and
/// non-negative, where 0 disables the deadline.
fn validate_read_idle_timeout(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value >= 0.0,
        "endpoint.readIdleTimeout must be finite and non-negative (0 = no read-idle deadline)"
    );
    Ok(())
}

/// CLI validator for an explicitly authored `--read-idle-timeout-seconds`:
/// finite and non-negative, where 0 disables the deadline — the same spelling
/// the help text, the YAML surface and `docs/cli-options.md` advertise.
fn validate_read_idle_timeout_cli(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value >= 0.0,
        "--read-idle-timeout-seconds must be finite and non-negative (0 disables)"
    );
    Ok(())
}

/// Canonical default owner for the readiness-probe timeout: 0 (probe disabled).
/// Must equal the resolved model's serde default for `wait_for_model_timeout`
/// (the derived `f64` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`) — see [`default_connection_limit`]
/// for the divergence hazard.
pub(crate) fn default_wait_for_model_timeout() -> f64 {
    0.0
}

/// Canonical default owner for the readiness-probe poll interval: 5 seconds.
/// Must equal the resolved model's serde default (`default_wait_interval` in
/// `aiperf_core::config::model::endpoint`) — see [`default_connection_limit`]
/// for the divergence hazard.
pub(crate) fn default_wait_for_model_interval() -> f64 {
    5.0
}

/// CLI validator for an explicitly authored `--wait-for-model-timeout`. The
/// YAML surface accepts any authored `f64` (no authored constraint today).
fn validate_wait_for_model_timeout_cli(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        *value >= 0.0,
        "--wait-for-model-timeout must be non-negative"
    );
    Ok(())
}

/// CLI validator for an explicitly authored `--wait-for-model-interval`. The
/// YAML surface accepts any authored `f64` (no authored constraint today).
fn validate_wait_for_model_interval_cli(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(*value > 0.0, "--wait-for-model-interval must be positive");
    Ok(())
}

/// Canonical default owner for the endpoint connection limit: 2500. Must
/// equal the resolved model's serde default (`default_connection_limit` in
/// `aiperf_core::config::model::endpoint`), which in turn tracks the
/// protocol-v2 endpoint DTO and `ClientConfig::default()
/// .max_connections_per_origin` — see that function's comment for why a
/// divergent default silently rewrites an omitted field into non-default
/// client policy.
pub(crate) fn default_connection_limit() -> u32 {
    2_500
}

/// Canonical default owner for the endpoint HTTP/2 opt-in: off. Must equal
/// the resolved model's serde default for `http2` (the derived `bool`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_http2() -> bool {
    false
}

/// Canonical default owner for the endpoint idle keep-alive timeout: 300
/// seconds. Must equal the resolved model's serde default
/// (`default_keepalive_timeout` in `aiperf_core::config::model::endpoint`),
/// which tracks the protocol-v2 endpoint DTO — see
/// [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_keepalive_timeout() -> f64 {
    300.0
}

/// Canonical default owner for the endpoint connect-retry count: zero (no
/// retry beyond the initial connect attempt, preserving fail-fast behavior).
/// Must equal the resolved model's serde default for `max_connect_retries`
/// (the derived `u32` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`) — see
/// [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_max_connect_retries() -> u32 {
    0
}

/// Canonical default owner for the endpoint connect-retry backoff: zero
/// seconds (retry with no wait). Must equal the resolved model's serde default
/// for `connect_retry_backoff_seconds` (the derived `f64` default,
/// cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`) — see
/// [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_connect_retry_backoff_seconds() -> f64 {
    0.0
}

/// Canonical default owner for the endpoint async-job polling interval: 0.1
/// seconds. Must equal the resolved model's serde default
/// (`default_polling_interval` in `aiperf_core::config::model::endpoint`) —
/// see [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_polling_interval_seconds() -> f64 {
    0.1
}

/// Canonical default owner for the ambient-proxy opt-in: off (benchmark
/// traffic ignores the proxy environment unless explicitly opted in). Must
/// equal the resolved model's serde default for `proxy_from_env` (the
/// derived `bool` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_proxy_from_env() -> bool {
    false
}

/// Canonical default owner for endpoint TLS verification: on. Must equal the
/// resolved model's serde default for `ssl_verify` (`default_true`,
/// cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`) — see
/// [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_ssl_verify() -> bool {
    true
}

/// Canonical default owner for the endpoint custom TLS trust bundle: none
/// (the ambient native roots apply). Must equal the resolved model's serde
/// default for `ssl_ca_bundle_path` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_ssl_ca_bundle_path() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint mTLS client certificate chain:
/// none (no client identity is presented). Must equal the resolved model's
/// serde default for `ssl_client_cert_path` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_ssl_client_cert_path() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint mTLS client private key: none
/// (no client identity is presented). Must equal the resolved model's serde
/// default for `ssl_client_key_path` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_ssl_client_key_path() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint Unix-domain socket path: none
/// (dial the URL host). Must equal the resolved model's serde default for
/// `uds_path` (the derived `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_uds_path() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint forward-proxy URL: none
/// (benchmark traffic dials directly unless a proxy is explicitly authored).
/// Must equal the resolved model's serde default for `proxy` (the derived
/// `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_proxy() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint readiness-probe path: none (the
/// endpoint dialect's default probe path applies). Must equal the resolved
/// model's serde default for `readiness_path` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_readiness_path() -> Option<String> {
    None
}

/// Canonical default owner for the maximum decoded response body size: none
/// (no cap). Must equal the resolved model's serde default for
/// `max_response_body_bytes` (the derived `Option` default, cross-referenced
/// on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_max_response_body_bytes() -> Option<u64> {
    None
}

/// Canonical default owner for endpoint streaming: off. Must equal the
/// resolved model's serde default for `streaming` (the derived `bool`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_streaming() -> bool {
    false
}

/// Canonical default owner for retaining explicit empty streaming chat
/// content: off. Must equal the resolved model's serde default for
/// `allow_empty_content` (the derived `bool` default, cross-referenced on the
/// field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_allow_empty_content() -> bool {
    false
}

/// Canonical default owner for trusting server-reported token counts: off
/// (local tokenization is authoritative). Must equal the resolved model's
/// serde default for `use_server_token_count` (the derived `bool` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_use_server_token_count() -> bool {
    false
}

/// Canonical default owner for the legacy `max_tokens` spelling: off (the
/// modern `max_completion_tokens` spelling is emitted). Must equal the
/// resolved model's serde default for `use_legacy_max_tokens` (the derived
/// `bool` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_use_legacy_max_tokens() -> bool {
    false
}

/// Canonical default owner for response video downloads: off. Must equal the
/// resolved model's serde default for `download_video_content` (the derived
/// `bool` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_download_video_content() -> bool {
    false
}

/// Canonical default owner for the session-affinity header name: none. Must
/// equal the resolved model's serde default for `session_header` (the derived
/// `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_session_header() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint bearer API key: none. Must equal
/// the resolved model's serde default for `api_key` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_api_key() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint URL path override: none. Must
/// equal the resolved model's serde default for `path` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_path() -> Option<String> {
    None
}

/// Canonical default owner for the endpoint URL-selection policy:
/// round-robin. Must equal the resolved model's serde default for
/// `url_strategy` (the derived `UrlSelectionStrategy` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`) —
/// see [`default_connection_limit`] for the divergence hazard.
pub fn default_url_strategy() -> UrlSelectionStrategy {
    UrlSelectionStrategy::RoundRobin
}

/// Canonical default owner for the endpoint connection-reuse policy: pooled.
/// Must equal the resolved model's serde default for `connection_reuse`
/// (`default_connection_reuse` in `aiperf_core::config::model::endpoint`) —
/// see [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_connection_reuse() -> ConnectionReuseStrategy {
    ConnectionReuseStrategy::Pooled
}

/// Canonical default owner for the request body content type: none (the
/// endpoint dialect's default body encoding applies). Must equal the
/// resolved model's serde default for `request_content_type` (the derived
/// `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_request_content_type() -> Option<RequestContentType> {
    None
}

/// Canonical default owner for the readiness-probe mode: inference. Must
/// equal the resolved model's serde default for `wait_for_model_mode`
/// (`default_wait_mode` in `aiperf_core::config::model::endpoint`) — see
/// [`default_connection_limit`] for the divergence hazard.
pub(crate) fn default_wait_for_model_mode() -> WaitForModelMode {
    WaitForModelMode::Inference
}

/// Canonical default owner for the request signing method: none (bearer
/// auth, or no auth). Must equal the resolved model's serde default for
/// `auth_type` (the derived `Option` default, cross-referenced on the field
/// in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_auth_type() -> Option<EndpointAuthType> {
    None
}

/// Canonical default owner for per-chunk server-usage requests: off. Must
/// equal the resolved model's serde default for `per_chunk_usage` (the
/// derived `bool` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_per_chunk_usage() -> bool {
    false
}

/// Canonical default owner for UUID-first-payload retention: off. Must equal
/// the resolved model's serde default for `uuid_and_strip` (the derived
/// `bool` default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_uuid_and_strip() -> bool {
    false
}

/// Canonical default owner for the SigV4 AWS region: none. Must equal the
/// resolved model's serde default for `aws_region` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_aws_region() -> Option<String> {
    None
}

/// Canonical default owner for the SigV4 credentials profile: none (the AWS
/// SDK's default credential chain applies). Must equal the resolved model's
/// serde default for `aws_profile` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::endpoint`).
pub(crate) fn default_aws_profile() -> Option<String> {
    None
}

/// Canonical default owner for the SigV4 signing name: none. Must equal the
/// resolved model's serde default for `aws_service` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::endpoint`).
pub(crate) fn default_aws_service() -> Option<String> {
    None
}

/// Canonical validator for the SigV4 AWS region: any authored value except
/// the reserved `auto` spelling. The region's non-empty requirement stays
/// with the cross-field `validate_sigv4_auth` gate (it fires only under
/// `sigv4`).
fn validate_aws_region(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.aws_region")
}

/// CLI-side validator for the SigV4 AWS region, naming the flag.
fn validate_aws_region_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "--aws-region")
}

/// Canonical validator for the SigV4 credentials profile: any authored value
/// except the reserved `auto` spelling.
fn validate_aws_profile(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.aws_profile")
}

/// CLI-side validator for the SigV4 credentials profile, naming the flag.
fn validate_aws_profile_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "--aws-profile")
}

/// Canonical validator for the SigV4 signing name: any authored value except
/// the reserved `auto` spelling. The non-empty requirement stays with the
/// cross-field `validate_sigv4_auth` gate (it fires only under `sigv4`).
fn validate_aws_service(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.aws_service")
}

/// CLI-side validator for the SigV4 signing name, naming the flag.
fn validate_aws_service_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "--aws-service")
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Canonical validator for the endpoint async-job polling interval: finite
/// and positive.
fn validate_polling_interval_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value > 0.0,
        "endpoint.pollingIntervalSeconds must be finite and positive"
    );
    Ok(())
}

/// Canonical validator for the endpoint connect-retry backoff: the exact
/// domain the endpoint-profile conversion accepts.
///
/// [`connect_retry_backoff_ns`] owns that domain, so authoring cannot admit a
/// value the conversion would reject downstream. The Config-v2 schema
/// projection and both Helm CRDs carry the same closed interval
/// (`0 ..= CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND` seconds).
fn validate_connect_retry_backoff_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        connect_retry_backoff_ns(*value).is_some(),
        "endpoint.connect_retry_backoff_seconds must be finite and between 0 and {} seconds \
         (inclusive)",
        CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND
    );
    Ok(())
}

/// Reject the reserved `auto` spelling on a string-valued option whose
/// declaration forbids automatic detection. The surface type decode cannot
/// reject it on its own — every string is a valid value — so the canonical
/// validator owns the `auto = forbidden` contract here. (Numeric and boolean
/// options reject the spelling in their type decode instead.)
fn reject_auto_spelling(value: &Option<String>, key: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.as_deref() != Some("auto"),
        "{key} does not support automatic detection"
    );
    Ok(())
}

/// Canonical validator for the endpoint Unix-domain socket path: any authored
/// path except the reserved `auto` spelling.
fn validate_uds_path(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.uds_path")
}

/// Canonical validator for the endpoint forward-proxy URL: any authored URL
/// except the reserved `auto` spelling.
fn validate_proxy(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.proxy")
}

/// Canonical validator for the endpoint custom TLS trust bundle path: any
/// authored path except the reserved `auto` spelling.
fn validate_ssl_ca_bundle_path(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.ssl_ca_bundle_path")
}

/// Canonical validator for the endpoint mTLS client certificate chain path:
/// any authored path except the reserved `auto` spelling.
fn validate_ssl_client_cert_path(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.ssl_client_cert_path")
}

/// Canonical validator for the endpoint mTLS client private key path: any
/// authored path except the reserved `auto` spelling.
fn validate_ssl_client_key_path(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.ssl_client_key_path")
}

/// Canonical validator for the endpoint readiness-probe path: any authored
/// path except the reserved `auto` spelling.
fn validate_readiness_path(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.readinessPath")
}

/// Canonical validator for the maximum decoded response body size: positive
/// when authored (the ensure moved verbatim from the hand-wired Config-v2
/// base construction).
fn validate_max_response_body_bytes(value: &Option<u64>) -> anyhow::Result<()> {
    if let Some(bytes) = value {
        anyhow::ensure!(*bytes > 0, "endpoint.maxResponseBodyBytes must be positive");
    }
    Ok(())
}

/// The session-affinity header name rule shared by both surfaces: when a
/// value is authored it must be non-empty and carry no surrounding
/// whitespace. `surface` names the rejecting surface (`endpoint.<key>` on
/// YAML, `--<flag>` on the CLI).
fn validate_session_header_value(value: &Option<String>, surface: &str) -> anyhow::Result<()> {
    if let Some(header) = value {
        anyhow::ensure!(
            !header.trim().is_empty() && header == header.trim(),
            "{surface} must be non-empty and contain no surrounding whitespace"
        );
    }
    Ok(())
}

/// Canonical validator for the session-affinity header name. The whitespace
/// rule moved from the materialize-time merged-value ensure to surface
/// entry — a fail-closed tightening: an invalid authored value is now
/// rejected when the surface is decoded, before any planning or detection
/// runs, instead of at plan materialization.
fn validate_session_header(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.session_header")?;
    validate_session_header_value(value, "endpoint.session_header")
}

/// CLI-side validator for the session-affinity header name: the same rule,
/// naming the flag.
fn validate_session_header_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "--session-header")?;
    validate_session_header_value(value, "--session-header")
}

/// Canonical validator for the endpoint bearer API key: any authored value
/// except the reserved `auto` spelling.
fn validate_api_key(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.apiKey")
}

/// CLI-side validator for the bearer API key, naming the flag.
fn validate_api_key_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "--api-key")
}

/// Canonical validator for the endpoint URL path override: any authored path
/// except the reserved `auto` spelling.
fn validate_path(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "endpoint.path")
}

/// CLI-side validator for the URL path override, naming the flag.
fn validate_path_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value, "--custom-endpoint")
}

/// CLI value parser for `--url-strategy`: the closed `UrlSelectionStrategy`
/// grammar, reproducing the hand-wired merge arm's rejection message
/// verbatim.
fn parse_url_strategy(value: &str) -> anyhow::Result<UrlSelectionStrategy> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`).
    let normalized = aiperf_core::registry::registry_id::normalize_ident(value);
    match normalized.as_str() {
        "round_robin" => Ok(UrlSelectionStrategy::RoundRobin),
        _ => anyhow::bail!("--url-strategy must be round_robin"),
    }
}

/// CLI value parser for `--connection-reuse-strategy`: the kebab-case
/// `ConnectionReuseStrategy` grammar, reproducing the hand-wired merge arm's
/// rejection message verbatim.
fn parse_connection_reuse(value: &str) -> anyhow::Result<ConnectionReuseStrategy> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`),
    // so `sticky-user-sessions` and `STICKY_USER_SESSIONS` both land here.
    let normalized = aiperf_core::registry::registry_id::normalize_ident(value);
    match normalized.as_str() {
        "pooled" => Ok(ConnectionReuseStrategy::Pooled),
        "never" => Ok(ConnectionReuseStrategy::Never),
        "sticky_user_sessions" => Ok(ConnectionReuseStrategy::StickyUserSessions),
        _ => anyhow::bail!(
            "--connection-reuse-strategy must be pooled, never, or sticky-user-sessions"
        ),
    }
}

/// CLI value parser for `--request-content-type`: the MIME-spelled
/// `RequestContentType` grammar, reproducing the hand-wired merge arm's
/// rejection message verbatim.
fn parse_request_content_type(value: &str) -> anyhow::Result<RequestContentType> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`;
    // `/` is preserved), so the MIME spelling `multipart/form-data`
    // normalizes to `multipart/form_data` before the closed-set match. The
    // snake wire spelling `multipart_form_data` is accepted alongside it.
    let normalized = aiperf_core::registry::registry_id::normalize_ident(value);
    match normalized.as_str() {
        "application/json" | "application_json" => Ok(RequestContentType::ApplicationJson),
        "multipart/form_data" | "multipart_form_data" => Ok(RequestContentType::MultipartFormData),
        _ => {
            anyhow::bail!("--request-content-type must be application/json or multipart/form-data")
        }
    }
}

/// `deserialize_with` for the `request_content_type` fragment field: accept
/// the schema-advertised MIME spellings (`application/json`,
/// `multipart/form-data` — the byte-unchanged Config-v2 schema and CRD enum)
/// alongside the snake_case wire spellings, reproducing the oracle's serde
/// aliases (`#[serde(alias = "application/json")]` on the shared wire enum).
/// The strict protocol-v2 `Endpoint` keeps the snake spellings only, so the
/// alias lives here on the authoring surface, not on the wire type. A present
/// `null` decodes to `None` (the `Option`-declared leaf's null-as-omission);
/// an absent key never reaches this function (`serde(default)` fills `None`).
fn decode_request_content_type<'de, D>(
    deserializer: D,
) -> Result<Option<Option<RequestContentType>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let authored = Option::<String>::deserialize(deserializer)?;
    authored
        .map(|value| {
            // The oracle's `RequestContentType` is a `CaseInsensitiveStrEnum`,
            // so the authored token resolves through `_normalize_name`
            // (lowercase, `-` -> `_`; `/` is preserved) before matching — the
            // MIME spelling `multipart/form-data` normalizes to
            // `multipart/form_data`. The snake wire spelling
            // `multipart_form_data` is accepted alongside it.
            let normalized = aiperf_core::registry::registry_id::normalize_ident(&value);
            let decoded = match normalized.as_str() {
                "application/json" | "application_json" => RequestContentType::ApplicationJson,
                "multipart/form_data" | "multipart_form_data" => RequestContentType::MultipartFormData,
                _ => {
                    return Err(serde::de::Error::custom(format!(
                        "request_content_type must be application/json or multipart/form-data (got {value:?})"
                    )));
                }
            };
            Ok(Some(decoded))
        })
        .transpose()
}

/// CLI value parser for `--wait-for-model-mode`: the readiness-probe mode
/// grammar, moved verbatim from the hand-wired `ProfileArgs` merge arm.
fn parse_wait_for_model_mode(value: &str) -> anyhow::Result<WaitForModelMode> {
    match value {
        "models" => Ok(WaitForModelMode::Models),
        "inference" => Ok(WaitForModelMode::Inference),
        "both" => Ok(WaitForModelMode::Both),
        _ => anyhow::bail!("--wait-for-model-mode must be models, inference, or both"),
    }
}

/// CLI value parser for `--auth-type`: the closed signing-method grammar,
/// moved from the hand-wired `ProfileArgs` merge arm with the bail reworded
/// to name the flag (the generated message-contains-flag assertion requires
/// it).
fn parse_auth_type(value: &str) -> anyhow::Result<EndpointAuthType> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`).
    let normalized = aiperf_core::registry::registry_id::normalize_ident(value);
    match normalized.as_str() {
        "sigv4" => Ok(EndpointAuthType::Sigv4),
        _ => anyhow::bail!("--auth-type must be sigv4"),
    }
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the endpoint's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.endpoint` boundary
/// (`ConfigEndpointCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    ENDPOINT_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.endpoint` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(ENDPOINT_CANONICAL_OPTIONS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_types_are_plugin_ids_and_transports_are_the_shipped_ids() {
        // An endpoint type is any plugin identifier; the transport rule admits
        // exactly the shipped transport plugin ids.
        for endpoint in ["chat", "completions", "vendor_endpoint"] {
            validate_endpoint_type(endpoint).unwrap();
            validate_endpoint_type_cli(endpoint).unwrap();
        }
        for transport in ["http", "sagemaker"] {
            validate_endpoint_transport(transport).unwrap();
        }
        for spelling in ["not_a_transport", "NOT_A_TRANSPORT", "Not_A_Transport"] {
            let error = validate_endpoint_transport(spelling)
                .expect_err("an unknown transport id is refused");
            let text = error.to_string();
            assert!(text.contains("must be \"http\" or \"sagemaker\""), "{text}");
        }
    }

    /// The connect-retry backoff validator admits exactly the domain the
    /// endpoint-profile conversion accepts, including its zero exception and
    /// its nanosecond rounding, so authoring never lets through a value that
    /// fails downstream. The bounds are the ones both Helm CRDs carry.
    #[test]
    fn connect_retry_backoff_validator_matches_the_conversion_domain() {
        for value in [0.0, 1e-12, 0.25, CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND] {
            validate_connect_retry_backoff_seconds(&value)
                .unwrap_or_else(|error| panic!("{value} must be accepted: {error:#}"));
        }
        for value in [
            -1e-9,
            CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND + 0.5,
            1e20,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let message = format!(
                "{:#}",
                validate_connect_retry_backoff_seconds(&value)
                    .expect_err("an out-of-domain backoff must be rejected")
            );
            assert!(
                message.contains("endpoint.connect_retry_backoff_seconds"),
                "the failure must name the canonical key: {message}"
            );
        }
    }

    /// The guarded CLI YAML pre-parse rejects non-finite scalars with a
    /// key-less "Config-v2 numbers must be finite" error before the canonical
    /// validator runs, so a non-finite value cannot serve as an end-to-end
    /// `yaml_invalid` sample (the generated test asserts the message names
    /// the canonical key). Pin the validator's `is_finite` arm here instead.
    #[test]
    fn non_finite_timeout_is_rejected_by_the_canonical_validator() {
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let message = format!(
                "{:#}",
                validate_timeout_seconds(&value)
                    .expect_err("a non-finite timeout must be rejected")
            );
            assert!(
                message.contains("finite"),
                "the failure must name the finite constraint: {message}"
            );
        }
    }

    /// The CLI sign validators folded in from the hand-wired argument checks
    /// keep their user-facing messages. A negative sample cannot exercise
    /// them end to end (a hyphen-leading value is flag-shaped to clap), so
    /// pin the messages against the validators directly.
    #[test]
    fn wait_for_model_cli_validators_keep_their_messages() {
        let message = format!(
            "{:#}",
            validate_wait_for_model_timeout_cli(&-1.0)
                .expect_err("a negative readiness-probe timeout must be rejected")
        );
        assert!(
            message.contains("--wait-for-model-timeout must be non-negative"),
            "the failure must keep the folded CLI message: {message}"
        );
        let message = format!(
            "{:#}",
            validate_wait_for_model_interval_cli(&0.0)
                .expect_err("a zero readiness-probe interval must be rejected")
        );
        assert!(
            message.contains("--wait-for-model-interval must be positive"),
            "the failure must keep the folded CLI message: {message}"
        );
    }

    /// The session-header rule runs at surface entry on both surfaces: the
    /// YAML-side validator names the canonical key, the CLI-side validator
    /// names the flag, and both reject surrounding whitespace, empty values,
    /// and the reserved `auto` spelling while accepting an unauthored `None`.
    #[test]
    fn session_header_validators_reject_whitespace_empty_and_auto() {
        let authored = Some("x-session-id".to_owned());
        validate_session_header(&authored).expect("a clean header name is accepted");
        validate_session_header_cli(&authored).expect("a clean header name is accepted");
        validate_session_header(&None).expect("an unauthored value is accepted");
        validate_session_header_cli(&None).expect("an unauthored value is accepted");

        for bad in [" padded", "padded ", "", "   "] {
            let value = Some(bad.to_owned());
            let error = validate_session_header(&value).expect_err("whitespace must fail");
            assert!(
                format!("{error:#}").contains(
                    "endpoint.session_header must be non-empty and contain no surrounding whitespace"
                ),
                "value {bad:?}: {error:#}"
            );
            let error = validate_session_header_cli(&value).expect_err("whitespace must fail");
            assert!(
                format!("{error:#}").contains(
                    "--session-header must be non-empty and contain no surrounding whitespace"
                ),
                "value {bad:?}: {error:#}"
            );
        }

        let reserved = Some("auto".to_owned());
        let error =
            validate_session_header(&reserved).expect_err("the reserved spelling must fail");
        assert!(
            format!("{error:#}")
                .contains("endpoint.session_header does not support automatic detection"),
            "{error:#}"
        );
        let error =
            validate_session_header_cli(&reserved).expect_err("the reserved spelling must fail");
        assert!(
            format!("{error:#}").contains("--session-header does not support automatic detection"),
            "{error:#}"
        );
    }
}
