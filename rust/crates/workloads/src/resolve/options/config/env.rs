// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 environment-variable overlay layer of the profile option surface.
//!
//! [`config_env_fields`] is the registry of scalar Config-v2 leaves that
//! participate in the ordinary Config-v2 `CLI > env > YAML > defaults`
//! overlay precedence. [`apply_config_env_overlays`] applies the registry against one
//! `PartialCanonicalPlan`, and [`render_show_env`] renders the `--show-env`
//! introspection output (`aiperf profile --show-env`, `aiperf config
//! validate --show-env`, `aiperf config expand --show-env`).
//!
//! `AIPERF_API_SERVER_HOST`, `AIPERF_API_SERVER_PORT`, and
//! `AIPERF_UI_REALTIME_METRICS_INTERVAL` are fallbacks rather than overrides:
//! authored runtime values outrank them, though malformed values are still
//! rejected. Null and empty API hosts leave the host fallback eligible; every
//! nonempty host remains authored.
//!
//! `AIPERF_METRICS_SKETCH` is a separate compatibility switch that does
//! *not* participate in this overlay layer: its OR-gate with the plan's
//! `sketch_metrics` flag is preserved exactly rather than converted to standard
//! override precedence, so it is migrated as a singleton [`aiperf_core::env::read_raw`]
//! read (following `aiperf_workloads::graph::flat`'s reference pattern) rather
//! than through a Config-v2 env field.

use std::collections::BTreeSet;

use aiperf_core::config::model::dataset::{Dataset, Distribution};
use aiperf_core::env::{EnvError, parse_oracle_float};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::protocol::runner_v2::RunRequestV2;
use anyhow::{Context, Result};

use aiperf_core::config::authoring::value::AuthoredValue;

use crate::resolve::options::canonical_options::endpoint::EndpointOp;
use crate::resolve::options::canonical_options::metrics::MetricsOp;
use crate::resolve::options::canonical_options::runtime::RuntimeOp;
use crate::resolve::options::canonical_plan::{
    CanonicalOverlay, DatasetOverlay, DatasetSelector, EndpointOverlay, MetricVisibilityOverlay,
    MetricsOverlay, PartialCanonicalPlan, RuntimeOverlay, SelectedDatasetOverlay,
};

/// Tries each alternative RFC 6901 JSON Pointer against the already-parsed
/// Config-v2 YAML JSON document in order, returning the first non-null
/// match. Used to detect YAML-layer presence for `--show-env`: provenance is
/// reconstructed from presence records.
/// `dataset.turns.*` needs two alternatives because Config-v2 authors a
/// finite dataset as exactly one of the singular `benchmark.dataset` object
/// or the plural `benchmark.datasets` list (see
/// `parse_config_v2_resolved_source_at_coordinate`'s `has_finite_dataset`
/// exactly-one check in `profile.rs`), and either spelling must be detected
/// as the YAML layer for `--show-env`.
fn probe_document_any<'a>(
    document: &'a crate::resolve::options::config::yaml_value::ConfigYamlValue,
    alternatives: &[String],
) -> Option<&'a crate::resolve::options::config::yaml_value::ConfigYamlValue> {
    alternatives
        .iter()
        .find_map(|pointer| document.pointer(pointer))
        .filter(|value| !value.is_null())
}

/// One field registered in the Config-v2 `CLI > env > YAML > defaults`
/// overlay layer. Declared options
/// generate their rows from `env(...)` on the declaration (each owner
/// block's `*_ENV_BINDINGS`); [`ENV_ONLY_FIELDS`] holds the knobs with no
/// option of their own. Each row's `apply` parses the variable's declared
/// grammar into typed [`CanonicalOverlay`]s; the caller records them in
/// the plan's environment layer, which replays above YAML and below CLI.
pub struct ConfigEnvField {
    /// Dotted Config-v2 display path, e.g. `dataset.turns.mean`.
    pub path: &'static str,
    /// The declared `OptionPath` the variable authors; `None` for an
    /// env-only knob.
    pub(crate) option_path: Option<&'static str>,
    /// The `AIPERF_*` variable name, `__`-delimited for nested fields.
    pub env_var: &'static str,
    /// A short type description for generated documentation, e.g. `f64`.
    pub(crate) type_hint: &'static str,
    /// Whether this variable configures only the process that resolves the
    /// run from its own environment (local `profile`, `config validate`).
    /// Such rows are skipped inside [`without_host_local_env_overlays`], which
    /// Kubernetes materialization uses: the operator's environment configures
    /// the operator itself, and a client machine's environment must not
    /// silently reconfigure a cluster run for another tenant.
    pub(crate) host_local: bool,
    /// Parse the raw string value into its typed overlays (pushed onto
    /// `ops`) and return the authored value it produced in the parser's own
    /// normalized form. Returns an [`EnvError`]-shaped error naming this
    /// field's `env_var` on a rejected value.
    ///
    /// The parser is the only reader of the raw string, and the returned
    /// [`EnvAuthoredValue`] is what the declaration-owned validator sees, so
    /// a parser that trims, clamps, or saturates its input keeps those
    /// semantics instead of having the raw string re-interpreted by type
    /// alone.
    pub(crate) apply:
        fn(&str, &mut Vec<CanonicalOverlay>) -> std::result::Result<EnvAuthoredValue, EnvError>,
    /// The option's declaration-owned typed validator, adapted for the value
    /// this field's `apply` parser produced: it converts the parser's
    /// normalized [`EnvAuthoredValue`] into the declared authored type and
    /// runs the same `validate = <fn>` the CLI and YAML surfaces run. `None`
    /// for env-only knobs and for options that declare no validator, which is
    /// exactly the set whose other surfaces run none.
    ///
    /// The `apply` parser above stays authoritative for the variable's
    /// lexical grammar and its `env_var`-named errors; this adapter is a
    /// second, declaration-owned gate, so an environment value cannot
    /// bypass a declared constraint such as `auto = forbidden`.
    pub(crate) validate: Option<EnvFieldValidator>,
}

/// The authored value a field's `apply` parser produced, in that parser's
/// normalized form (see [`ConfigEnvField::apply`]).
///
/// The declaration-owned validator consumes this instead of re-reading the
/// raw environment string. A parser owns its variable's grammar and may
/// transform the input before producing the authored value — trim it, clamp
/// it, or saturate it ([`apply_osl_mismatch_max_tokens`] saturates an
/// arbitrarily long positive integer to `u64::MAX`) — so the value validated
/// here is exactly the value the overlay records. Re-decoding the raw string
/// by type alone would substitute a different grammar and could reject a
/// value the parser accepted.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum EnvAuthoredValue {
    /// An unsigned integer the parser already range-checked.
    U64(u64),
    /// A floating-point number the parser already range-checked.
    F64(f64),
    /// A boolean the parser already decoded from the variable's grammar.
    Bool(bool),
    /// A string the parser already trimmed.
    Str(String),
    /// A connection-reuse policy the parser already decoded.
    ConnectionReuse(ConnectionReuseStrategy),
}

/// One declaration-owned typed validator adapted for the value a field's
/// `apply` parser produced (see [`ConfigEnvField::validate`]).
pub(crate) type EnvFieldValidator = fn(&EnvAuthoredValue) -> std::result::Result<(), EnvError>;

/// Declaration-owned conversion of a parser's normalized [`EnvAuthoredValue`]
/// into the authored type an option's `validate = <fn>` expects.
///
/// This exists so the common environment dispatch can run the declared
/// validator without duplicating it into every handwritten `apply` parser.
/// The parser remains the grammar owner and the only reader of the raw
/// string; this trait only re-types the value the parser produced, so it can
/// neither accept a spelling the parser rejected nor reinterpret one the
/// parser normalized. The trait is the compile-time forcing function for new
/// env-declaring options: a declared type without an implementation fails to
/// compile rather than silently skipping validation.
pub(crate) trait EnvAuthoredDecode: Sized {
    /// Convert `value` into the declared authored type, naming `var` on
    /// failure.
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError>;
}

/// Refusal for a parser whose normalized value does not match the authored
/// type its option declares. That is a declaration/parser mismatch rather
/// than an operator error, so it fails closed instead of skipping the
/// declared validator.
fn decode_mismatch(var: &'static str, expected: &str) -> EnvError {
    EnvError::new(
        var,
        format!("must be {expected}; the environment parser produced a different authored type"),
    )
}

impl EnvAuthoredDecode for Option<u64> {
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::U64(integer) => Ok(Some(*integer)),
            _ => Err(decode_mismatch(var, "an unsigned integer")),
        }
    }
}

impl EnvAuthoredDecode for Option<u16> {
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::U64(integer) => u16::try_from(*integer)
                .map(Some)
                .map_err(|_| decode_mismatch(var, "a port from 1 to 65535")),
            _ => Err(decode_mismatch(var, "a port from 1 to 65535")),
        }
    }
}

impl EnvAuthoredDecode for Option<f64> {
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::F64(number) => Ok(Some(*number)),
            _ => Err(decode_mismatch(var, "a number")),
        }
    }
}

impl EnvAuthoredDecode for f64 {
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::F64(number) => Ok(*number),
            _ => Err(decode_mismatch(var, "a number")),
        }
    }
}

impl EnvAuthoredDecode for bool {
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::Bool(flag) => Ok(*flag),
            _ => Err(decode_mismatch(var, "a boolean")),
        }
    }
}

impl EnvAuthoredDecode for Option<String> {
    /// The parser trims surrounding whitespace (`apply_api_host`), so
    /// `AIPERF_API_SERVER_HOST=" auto "` reaches the validator as `auto` —
    /// the same authored value the CLI and YAML surfaces validate.
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::Str(text) => Ok(Some(text.clone())),
            _ => Err(decode_mismatch(var, "a string")),
        }
    }
}

impl EnvAuthoredDecode for ConnectionReuseStrategy {
    fn decode_env(
        var: &'static str,
        value: &EnvAuthoredValue,
    ) -> std::result::Result<Self, EnvError> {
        match value {
            EnvAuthoredValue::ConnectionReuse(strategy) => Ok(*strategy),
            _ => Err(decode_mismatch(var, "a connection-reuse policy")),
        }
    }
}

impl ConfigEnvField {
    /// RFC 6901 pointers into the parsed Config-v2 document at which the
    /// YAML layer authors this field, derived from its declared
    /// `OptionPath` and Config-v2 spellings, for `--show-env` presence
    /// detection. A `datasets[]` segment matches the singular `dataset`
    /// object or the first `datasets` item; the dual-placed `runtime`
    /// section matches under the document root and `benchmark`; each key
    /// accepts its declared spellings and case twin. Empty for env-only
    /// knobs.
    pub(crate) fn yaml_probe(&self) -> Vec<String> {
        let Some(option_path) = self.option_path else {
            return Vec::new();
        };
        let descriptor = crate::resolve::options::canonical_options::canonical_option_inventory()
            .iter()
            .find(|descriptor| descriptor.path == option_path);
        let segments: Vec<&str> = option_path.split('.').collect();
        let Some((leaf, parents)) = segments.split_last() else {
            return Vec::new();
        };
        let mut prefixes = vec![String::new()];
        for (index, segment) in parents.iter().enumerate() {
            let alternatives: Vec<String> = match (index, *segment) {
                (0, "runtime") => vec!["/benchmark/runtime".to_owned(), "/runtime".to_owned()],
                (_, "datasets[]") => vec!["/dataset".to_owned(), "/datasets/0".to_owned()],
                (_, segment) => case_spellings(segment.trim_end_matches("[]"))
                    .into_iter()
                    .map(|spelling| {
                        if segment.ends_with("[]") {
                            format!("/{spelling}/0")
                        } else {
                            format!("/{spelling}")
                        }
                    })
                    .collect(),
            };
            prefixes = prefixes
                .iter()
                .flat_map(|prefix| alternatives.iter().map(move |alt| format!("{prefix}{alt}")))
                .collect();
        }
        let leaves: Vec<String> = match descriptor.and_then(|descriptor| descriptor.yaml) {
            Some(yaml) => std::iter::once(yaml.canonical)
                .chain(yaml.aliases.iter().copied())
                .map(|spelling| spelling.rsplit('.').next().unwrap_or(spelling).to_owned())
                .collect(),
            None => case_spellings(leaf),
        };
        prefixes
            .iter()
            .flat_map(|prefix| leaves.iter().map(move |leaf| format!("{prefix}/{leaf}")))
            .collect()
    }
}

/// A key and its camelCase twin (deduplicated).
fn case_spellings(key: &str) -> Vec<String> {
    let mut camel = String::with_capacity(key.len());
    let mut upper = false;
    for ch in key.chars() {
        if ch == '_' {
            upper = !camel.is_empty();
        } else if upper {
            camel.extend(ch.to_uppercase());
            upper = false;
        } else {
            camel.push(ch);
        }
    }
    if camel == key {
        vec![key.to_owned()]
    } else {
        vec![key.to_owned(), camel]
    }
}

fn parse_json<T: serde::de::DeserializeOwned>(
    var: &'static str,
    value: &str,
) -> std::result::Result<T, EnvError> {
    serde_json::from_str(value).map_err(|error| EnvError::new(var, error.to_string()))
}

/// Parses one Python-named developer visibility toggle with pydantic's boolean
/// spellings and pushes the matching overlay.
fn apply_metric_visibility(
    var: &'static str,
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
    overlay: fn(bool) -> MetricVisibilityOverlay,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    let enabled = aiperf_core::env::parse_python_bool(
        var,
        value,
        aiperf_core::env::BoolValueRedaction::Expose,
    )?;
    ops.push(CanonicalOverlay::MetricVisibility(overlay(enabled)));
    Ok(EnvAuthoredValue::Bool(enabled))
}

fn apply_dev_mode(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    apply_metric_visibility(
        "AIPERF_DEV_MODE",
        value,
        ops,
        MetricVisibilityOverlay::DevMode,
    )
}

fn apply_show_internal_metrics(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    apply_metric_visibility(
        "AIPERF_DEV_SHOW_INTERNAL_METRICS",
        value,
        ops,
        MetricVisibilityOverlay::ShowInternal,
    )
}

fn apply_show_experimental_metrics(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    apply_metric_visibility(
        "AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS",
        value,
        ops,
        MetricVisibilityOverlay::ShowExperimental,
    )
}

pub(crate) fn apply_random_seed(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_RANDOM_SEED";
    // The CLI flag is a clap `u64` argument and the YAML key a `u64` decode, so
    // both accept Rust's integer grammar: an optional leading `+` and leading
    // zeros (`+7`, `007`). JSON's number grammar admits neither, so decoding
    // the raw string as JSON made the environment the one authoring surface
    // that refused lexemes its siblings accept. Parse the trimmed value with
    // the same grammar the sibling integer row uses
    // (`apply_tdigest_compression`); the accepted set only grows, because every
    // lexeme JSON decoded to a `u64` is a run of ASCII digits.
    let trimmed = value.trim();
    let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
    let invalid = || EnvError::new(VAR, "must be an unsigned 64-bit integer");
    if digits.is_empty() || !digits.bytes().all(|digit| digit.is_ascii_digit()) {
        return Err(invalid());
    }
    let seed: u64 = digits.parse().map_err(|_| invalid())?;
    ops.push(CanonicalOverlay::RandomSeed(AuthoredValue::Explicit(Some(
        seed,
    ))));
    Ok(EnvAuthoredValue::U64(seed))
}

pub(crate) fn apply_endpoint_streaming(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    let streaming: bool = parse_json("AIPERF_ENDPOINT__STREAMING", value)?;
    ops.push(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
        EndpointOp::Streaming(AuthoredValue::Explicit(streaming)),
    )));
    Ok(EnvAuthoredValue::Bool(streaming))
}

pub(crate) fn apply_endpoint_wait_for_model_timeout(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT";
    // The CLI flag and YAML key accept Rust's numeric grammar, which admits a
    // leading `.` and a leading `+` (`.5`, `+1`). JSON's number grammar admits
    // neither, so decoding the raw string as JSON refused finite values the
    // other authoring surfaces accept. Parse with the same trimmed Rust grammar
    // the sibling numeric rows use, then apply the same finite/range rule.
    let seconds: f64 = value
        .trim()
        .parse()
        .map_err(|_| EnvError::new(VAR, "must be a finite non-negative number"))?;
    // `0` is the documented "disabled" value and the field's own default, and
    // the CLI flag's validator accepts `>= 0`; only a negative timeout is
    // meaningless. Rejecting `0` here would refuse the default-valued
    // configuration through the one layer a container sets.
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(EnvError::new(
            VAR,
            format!("must be a finite non-negative number, got {seconds}"),
        ));
    }
    ops.push(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
        EndpointOp::WaitForModelTimeout(AuthoredValue::Explicit(seconds)),
    )));
    Ok(EnvAuthoredValue::F64(seconds))
}

pub(crate) fn apply_endpoint_connection_reuse(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_ENDPOINT__CONNECTION_REUSE";
    let quoted = serde_json::to_string(value).unwrap_or_default();
    let strategy: ConnectionReuseStrategy = parse_json(VAR, &quoted)?;
    ops.push(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
        EndpointOp::ConnectionReuse(AuthoredValue::Explicit(strategy)),
    )));
    Ok(EnvAuthoredValue::ConnectionReuse(strategy))
}

/// Name of the environment variable backing `endpoint.ssl_verify`, matching
/// Python's `_HTTPSettings.SSL_VERIFY` (`env_prefix="AIPERF_HTTP_"`).
pub const SSL_VERIFY_ENV: &str = "AIPERF_HTTP_SSL_VERIFY";

/// Resolve the host-local `AIPERF_HTTP_SSL_VERIFY` policy for clients with no
/// Config-v2 endpoint: standalone `aiperf chat`, and the `eval replay`
/// backend-metadata probes, whose replayed run authors no `ssl_verify` leaf.
///
/// Without it, a self-signed development endpoint that `profile` reaches with
/// `AIPERF_HTTP_SSL_VERIFY=false` would be unreachable from those clients, and
/// the failure would be indistinguishable from a real trust problem.
///
/// Unset keeps the secure default (`true`). A set value accepts exactly the
/// pydantic boolean spellings [`aiperf_core::env::parse_python_bool`] accepts, and an
/// unparseable value fails naming the variable instead of silently verifying.
pub fn host_ssl_verify() -> std::result::Result<bool, EnvError> {
    let Some(raw) = aiperf_core::env::read_raw(SSL_VERIFY_ENV)? else {
        return Ok(true);
    };
    aiperf_core::env::parse_python_bool(
        SSL_VERIFY_ENV,
        &raw,
        aiperf_core::env::BoolValueRedaction::Expose,
    )
}

/// Warning emitted once when endpoint TLS certificate verification is disabled,
/// by `profile` for a typed run and by standalone `chat` for its session.
///
/// Worded to match Python's `SystemController`, and owned here beside
/// [`SSL_VERIFY_ENV`] rather than by either consumer, so the two commands
/// cannot drift apart while both are describing the same configured policy.
/// It describes the policy, not the negotiated scheme: a plain-`http` session
/// under `AIPERF_HTTP_SSL_VERIFY=false` warns too.
pub const SSL_VERIFY_DISABLED_WARNING: &str = "SSL certificate verification is DISABLED - this is insecure. This should only be used for testing in a trusted environment.";

pub(crate) fn apply_endpoint_ssl_verify(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    let ssl_verify = aiperf_core::env::parse_python_bool(
        SSL_VERIFY_ENV,
        value,
        aiperf_core::env::BoolValueRedaction::Expose,
    )?;
    ops.push(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
        EndpointOp::SslVerify(AuthoredValue::Explicit(ssl_verify)),
    )));
    Ok(EnvAuthoredValue::Bool(ssl_verify))
}

/// Map the oracle's process-wide `AIPERF_HTTP_TRUST_ENV` onto
/// `endpoint.proxy_from_env`.
///
/// The oracle has no per-endpoint proxy key: its inference session is built
/// with `trust_env=AioHttpDefaults.TRUST_ENV` (`aiohttp_client.py`), which is
/// `Environment.HTTP.TRUST_ENV` (default `False`). This overlay is the native
/// spelling of that opt-in for benchmark traffic; the media and metrics lanes
/// read the same variable through [`aiperf_core::env::http_trust_env`].
pub(crate) fn apply_endpoint_proxy_from_env(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    let proxy_from_env = aiperf_core::env::parse_python_bool(
        aiperf_core::env::HTTP_TRUST_ENV,
        value,
        aiperf_core::env::BoolValueRedaction::Expose,
    )?;
    ops.push(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
        EndpointOp::ProxyFromEnv(AuthoredValue::Explicit(proxy_from_env)),
    )));
    Ok(EnvAuthoredValue::Bool(proxy_from_env))
}

fn selected_dataset_overlay(overlay: DatasetOverlay) -> CanonicalOverlay {
    CanonicalOverlay::Dataset(SelectedDatasetOverlay {
        selector: DatasetSelector::Only,
        overlay,
    })
}

pub(crate) fn apply_dataset_turns_mean(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_DATASET__TURNS__MEAN";
    // Rust's numeric grammar (the CLI's and YAML's) admits `.5` and `+1`;
    // JSON's does not. Parse the trimmed value with the CLI's grammar so the
    // environment layer accepts the same finite domain.
    let mean: f64 = value
        .trim()
        .parse()
        .map_err(|_| EnvError::new(VAR, "must be a finite number"))?;
    if !mean.is_finite() {
        return Err(EnvError::new(
            VAR,
            format!("must be a finite number, got {mean}"),
        ));
    }
    ops.push(selected_dataset_overlay(DatasetOverlay::SyntheticTurns {
        mean: Some(mean),
        stddev: None,
    }));
    Ok(EnvAuthoredValue::F64(mean))
}

pub(crate) fn apply_dataset_turns_stddev(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_DATASET__TURNS__STDDEV";
    // Same grammar reconciliation as `apply_dataset_turns_mean`.
    let stddev: f64 = value
        .trim()
        .parse()
        .map_err(|_| EnvError::new(VAR, "must be a finite number"))?;
    if !stddev.is_finite() {
        return Err(EnvError::new(
            VAR,
            format!("must be a finite number, got {stddev}"),
        ));
    }
    ops.push(selected_dataset_overlay(DatasetOverlay::SyntheticTurns {
        mean: None,
        stddev: Some(stddev),
    }));
    Ok(EnvAuthoredValue::F64(stddev))
}

pub(crate) fn apply_realtime_metrics_interval(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = REALTIME_METRICS_INTERVAL_ENV;
    let seconds: f64 = value
        .trim()
        .parse()
        .map_err(|_| EnvError::new(VAR, "must be a number from 0 to 1000 seconds"))?;
    if !seconds.is_finite() || !(0.0..=1000.0).contains(&seconds) {
        return Err(EnvError::new(
            VAR,
            "must be a finite number from 0 to 1000 seconds",
        ));
    }
    ops.push(CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(
        RuntimeOp::StatsInterval(Some(seconds)),
    )));
    Ok(EnvAuthoredValue::F64(seconds))
}

/// Applies `AIPERF_API_SERVER_PORT` as the runtime API bind port. The value
/// is a decimal port in `1..=65535`; `0` is invalid rather than an
/// ephemeral-port shortcut. A port authored here is effective for the
/// host-requires-port rule enforced on the resolved runtime.
pub(crate) fn apply_api_port(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = API_SERVER_PORT_ENV;
    let port: u16 = value
        .trim()
        .parse()
        .map_err(|_| EnvError::new(VAR, "must be a port from 1 to 65535"))?;
    if port == 0 {
        return Err(EnvError::new(
            VAR,
            "must be a port from 1 to 65535; 0 is not an ephemeral-port shortcut",
        ));
    }
    ops.push(CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(
        RuntimeOp::ApiPort(Some(port)),
    )));
    Ok(EnvAuthoredValue::U64(u64::from(port)))
}

/// Applies `AIPERF_API_SERVER_HOST` as the runtime API bind host. The
/// host-requires-effective-port rule is enforced on the resolved runtime, so
/// this only records the authored host; an empty value fails closed.
///
/// The option's declared `auto = forbidden` / `validate = validate_api_host`
/// rule is enforced by the common environment dispatch through the generated
/// [`ConfigEnvField::validate`] adapter, exactly as the CLI (`--api-host auto`)
/// and authored (`runtime.api_host: auto`) surfaces enforce it. This parser
/// therefore owns only the variable's lexical grammar (a trimmed, non-empty
/// host) and does not duplicate the declared validator.
pub(crate) fn apply_api_host(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = API_SERVER_HOST_ENV;
    let host = value.trim();
    if host.is_empty() {
        return Err(EnvError::new(VAR, "must be a non-empty host"));
    }
    ops.push(CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(
        RuntimeOp::ApiHost(Some(host.to_owned())),
    )));
    Ok(EnvAuthoredValue::Str(host.to_owned()))
}

/// Parse the oracle's post-publication listener hold in seconds.
pub fn parse_api_post_complete_grace(value: &str) -> std::result::Result<f64, EnvError> {
    const VAR: &str = "AIPERF_API_SERVER_POST_COMPLETE_GRACE";
    let seconds = parse_oracle_float(value)
        .ok_or_else(|| EnvError::new(VAR, "must be a finite number from 0 to 300 seconds"))?;
    if !seconds.is_finite() || !(0.0..=300.0).contains(&seconds) {
        return Err(EnvError::new(
            VAR,
            "must be a finite number from 0 to 300 seconds",
        ));
    }
    Ok(seconds)
}

/// Validates the oracle's post-publication listener hold. This env-only
/// setting is consumed by the local results listener, not serialized into a
/// distributed run; the listener reads the same grammar at startup.
pub(crate) fn apply_api_post_complete_grace(
    value: &str,
    _ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    parse_api_post_complete_grace(value).map(EnvAuthoredValue::F64)
}

/// Validates the cross-process completion acknowledgement timeout. Native has
/// no API-service process to acknowledge, so this recognized setting is inert.
pub(crate) fn apply_api_complete_ack_timeout(
    value: &str,
    _ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_API_SERVER_COMPLETE_ACK_TIMEOUT";
    let seconds = parse_oracle_float(value)
        .ok_or_else(|| EnvError::new(VAR, "must be a finite number from 0.1 to 60 seconds"))?;
    if !seconds.is_finite() || !(0.1..=60.0).contains(&seconds) {
        return Err(EnvError::new(
            VAR,
            "must be a finite number from 0.1 to 60 seconds",
        ));
    }
    Ok(EnvAuthoredValue::F64(seconds))
}

pub(crate) fn apply_usage_diff_threshold(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD";
    let percent = parse_threshold_percent(VAR, value)?;
    ops.push(CanonicalOverlay::MetricsField(MetricsOverlay::Field(
        MetricsOp::UsageDiffThresholdPct(Some(percent)),
    )));
    Ok(EnvAuthoredValue::F64(percent))
}

pub(crate) fn apply_osl_mismatch_threshold(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD";
    let percent = parse_threshold_percent(VAR, value)?;
    ops.push(CanonicalOverlay::MetricsField(MetricsOverlay::Field(
        MetricsOp::OslMismatchThresholdPct(Some(percent)),
    )));
    Ok(EnvAuthoredValue::F64(percent))
}

fn parse_threshold_percent(var: &'static str, value: &str) -> std::result::Result<f64, EnvError> {
    let percent: f64 = value
        .trim()
        .parse()
        .map_err(|_| EnvError::new(var, "must be a number from 0 to 100"))?;
    if !percent.is_finite() || !(0.0..=100.0).contains(&percent) {
        return Err(EnvError::new(var, "must be a finite number from 0 to 100"));
    }
    Ok(percent)
}

pub(crate) fn apply_osl_mismatch_max_tokens(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD";
    let tokens = parse_osl_mismatch_max_tokens(VAR, value)?;
    ops.push(CanonicalOverlay::MetricsField(MetricsOverlay::Field(
        MetricsOp::OslMismatchMaxTokens(Some(tokens)),
    )));
    Ok(EnvAuthoredValue::F64(tokens))
}

/// The cap's accepted domain is the one its CLI flag and YAML key accept: any
/// finite number `>= 1`.
///
/// The option is an `f64` and its declaration-owned validator
/// (`canonical_options::metrics::validate_osl_mismatch_max_tokens`) is
/// `finite && >= 1`, so
/// `--osl-mismatch-max-tokens 1.5` is accepted. The environment layer must not
/// be the one authoring surface that refuses a value the others accept, so a
/// fractional cap is accepted here too.
///
/// A decimal-integer lexeme is folded with saturation instead of being decoded
/// as an `f64`, because Python accepts arbitrarily large positive integers: a
/// value beyond `u64::MAX` is recorded as `u64::MAX` rather than overflowing to
/// `+inf`, which the shared validator would refuse as non-finite. Any cap
/// beyond `u64::MAX` is already effectively unlimited relative to a realizable
/// requested output length.
fn parse_osl_mismatch_max_tokens(
    var: &'static str,
    value: &str,
) -> std::result::Result<f64, EnvError> {
    const REFUSAL: &str = "must be a finite number greater than or equal to 1";
    let trimmed = value.trim();
    let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
    if !digits.is_empty() && digits.bytes().all(|digit| digit.is_ascii_digit()) {
        let tokens = digits.bytes().fold(0_u64, |acc, digit| {
            acc.saturating_mul(10)
                .saturating_add(u64::from(digit - b'0'))
        });
        // The saturated integer is the authored value: the declaration-owned
        // validator must see this finite number, not a re-parse of the raw
        // digit string (which would overflow to infinity and be refused as
        // non-finite). `0` and `00` fold to zero and are refused below.
        let tokens = tokens as f64;
        return if tokens >= 1.0 {
            Ok(tokens)
        } else {
            Err(EnvError::new(var, REFUSAL))
        };
    }
    let tokens: f64 = trimmed.parse().map_err(|_| EnvError::new(var, REFUSAL))?;
    if !tokens.is_finite() || tokens < 1.0 {
        return Err(EnvError::new(var, REFUSAL));
    }
    Ok(tokens)
}

/// `AIPERF_METRICS_TDIGEST_COMPRESSION`: the oracle's public
/// metrics-storage knob (at the pinned oracle), an integer in the inclusive
/// range 20..=10000 selecting the
/// t-digest compression used when sketch retention is enabled; absent selects
/// the documented default 500. The native parser is a trimmed ASCII integer:
/// the oracle's pydantic coercion additionally normalizes integer-valued
/// decimal/underscore lexemes (`500.0`, `20.00`, `2_0`), a documented lexical
/// restriction that must fail closed rather than silently default.
fn apply_tdigest_compression(
    value: &str,
    ops: &mut Vec<CanonicalOverlay>,
) -> std::result::Result<EnvAuthoredValue, EnvError> {
    const VAR: &str = "AIPERF_METRICS_TDIGEST_COMPRESSION";
    let digits = value.trim().strip_prefix('+').unwrap_or(value.trim());
    let invalid = || {
        EnvError::new(
            VAR,
            "must be an integer from 20 to 10000 (t-digest compression)",
        )
    };
    if digits.is_empty() || !digits.bytes().all(|digit| digit.is_ascii_digit()) {
        return Err(invalid());
    }
    let compression: u32 = digits.parse().map_err(|_| invalid())?;
    if !(20..=10_000).contains(&compression) {
        return Err(invalid());
    }
    ops.push(CanonicalOverlay::MetricsField(
        MetricsOverlay::TdigestCompression(compression),
    ));
    Ok(EnvAuthoredValue::U64(u64::from(compression)))
}

/// Environment knobs with no canonical option of their own (their registry
/// rows are `env.*` ids): developer metric visibility and the t-digest
/// compression.
static ENV_ONLY_FIELDS: &[ConfigEnvField] = &[
    ConfigEnvField {
        path: "env.api_server_post_complete_grace",
        env_var: "AIPERF_API_SERVER_POST_COMPLETE_GRACE",
        type_hint: "f64 seconds (0..=300; default 5.0; local listener hold)",
        option_path: None,
        host_local: true,
        apply: apply_api_post_complete_grace,
        validate: None,
    },
    ConfigEnvField {
        path: "env.api_server_complete_ack_timeout",
        env_var: "AIPERF_API_SERVER_COMPLETE_ACK_TIMEOUT",
        type_hint: "f64 seconds (0.1..=60; default 5.0; recognized but inert natively)",
        option_path: None,
        host_local: true,
        apply: apply_api_complete_ack_timeout,
        validate: None,
    },
    ConfigEnvField {
        path: "export.visibility.dev_mode",
        env_var: "AIPERF_DEV_MODE",
        type_hint: "bool (developer metric-visibility gate)",
        option_path: None,
        host_local: false,
        apply: apply_dev_mode,
        validate: None,
    },
    ConfigEnvField {
        path: "export.visibility.show_internal_metrics",
        env_var: "AIPERF_DEV_SHOW_INTERNAL_METRICS",
        type_hint: "bool (requires AIPERF_DEV_MODE)",
        option_path: None,
        host_local: false,
        apply: apply_show_internal_metrics,
        validate: None,
    },
    ConfigEnvField {
        path: "export.visibility.show_experimental_metrics",
        env_var: "AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS",
        type_hint: "bool (requires AIPERF_DEV_MODE)",
        option_path: None,
        host_local: false,
        apply: apply_show_experimental_metrics,
        validate: None,
    },
    ConfigEnvField {
        path: "metrics.tdigest_compression",
        env_var: "AIPERF_METRICS_TDIGEST_COMPRESSION",
        type_hint: "integer (20..=10000; default 500)",
        option_path: None,
        host_local: false,
        apply: apply_tdigest_compression,
        validate: None,
    },
];

/// Every Config-v2 `CLI > env > YAML > defaults` overlay field (see the
/// spec's Config-v2 env layer section): the declared options' generated
/// bindings in owner order, then the env-only knobs. Whole-struct-replace
/// overlays (e.g. `dataset.prompts.isl` / `.osl`, whose CLI pairs default an
/// absent `stddev` to `0.0`) must not declare `env(...)`, since doing so
/// would silently zero unrelated YAML-authored sibling fields.
pub fn config_env_fields() -> impl Iterator<Item = &'static ConfigEnvField> {
    use crate::resolve::options::canonical_options::{dataset, endpoint, metrics, root, runtime};
    root::ROOT_ENV_BINDINGS
        .iter()
        .chain(endpoint::ENDPOINT_ENV_BINDINGS)
        .chain(runtime::RUNTIME_ENV_BINDINGS)
        .chain(metrics::METRICS_ENV_BINDINGS)
        .chain(dataset::DATASET_ENV_BINDINGS)
        .chain(ENV_ONLY_FIELDS)
}

/// Records which registered Config-v2 env field paths were sourced from
/// the environment during one [`apply_config_env_overlays`] call, for
/// `--show-env` provenance rendering.
#[derive(Default, Debug, Clone)]
pub struct ConfigEnvPresence {
    paths: BTreeSet<&'static str>,
}

impl ConfigEnvPresence {
    pub fn is_present(&self, path: &str) -> bool {
        self.paths.contains(path)
    }
}

thread_local! {
    /// Set while [`without_host_local_env_overlays`] runs on this thread.
    static HOST_LOCAL_ENV_OVERLAYS_EXCLUDED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Set while [`without_config_v2_env_overlays`] runs on this thread.
    static CONFIG_V2_ENV_OVERLAYS_EXCLUDED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Restores the previous exclusion state even if the wrapped closure panics.
struct HostLocalExclusionGuard(bool);

impl Drop for HostLocalExclusionGuard {
    fn drop(&mut self) {
        HOST_LOCAL_ENV_OVERLAYS_EXCLUDED.with(|cell| cell.set(self.0));
    }
}

/// Restores the previous exclusion state even if the wrapped closure panics.
struct ConfigV2ExclusionGuard(bool);

impl Drop for ConfigV2ExclusionGuard {
    fn drop(&mut self) {
        CONFIG_V2_ENV_OVERLAYS_EXCLUDED.with(|cell| cell.set(self.0));
    }
}

/// Run `materialize` with every `host_local` Config-v2 env field (today
/// only `AIPERF_HTTP_SSL_VERIFY`) ignored on this thread. Every Kubernetes
/// materialization site (the operator's `--kube-materialize-job` and sweep
/// controller roles, and the `aiperf kube` client) wraps its synchronous
/// Config-v2 materialization call in this, so only the authored
/// `endpoint.ssl_verify` (CRD/YAML `sslVerify`) reaches a cluster run. The
/// cluster controller consumes the typed run and never reads the variable,
/// so setting it in an AIPerfJob pod's environment is also ignored and
/// verification stays on.
pub fn without_host_local_env_overlays<T>(materialize: impl FnOnce() -> T) -> T {
    let previous = HOST_LOCAL_ENV_OVERLAYS_EXCLUDED.with(|cell| cell.replace(true));
    let _restore = HostLocalExclusionGuard(previous);
    materialize()
}

/// Run `materialize` with every Config-v2 env overlay ignored on this thread
/// ([`apply_config_env_overlays`] applies none). The CLI's kube request encoder
/// (`kube profile`) uses this for the two compiles that must reflect only the
/// document: the baseline a `--config` document produces on its own, and the
/// reproduction check of the encoded document, which the cluster materializes
/// with no submitter environment at all.
pub fn without_config_v2_env_overlays<T>(materialize: impl FnOnce() -> T) -> T {
    let previous = CONFIG_V2_ENV_OVERLAYS_EXCLUDED.with(|cell| cell.replace(true));
    let _restore = ConfigV2ExclusionGuard(previous);
    materialize()
}

/// Whether an effective overlay needs the Kubernetes encoder rather than the
/// verbatim document producer. Declared fields still use presence: their
/// values have document keys and the encoder owns their baseline comparison.
/// Env-only knobs instead use the same value-based effect check as the job
/// refusal, so a cfg-neutral value such as `AIPERF_DEV_MODE=false` keeps the
/// verbatim producer and cannot relocate or otherwise rewrite unrelated CR
/// sections merely because the variable was present.
pub fn any_config_v2_env_overlay_present() -> bool {
    config_env_fields()
        .filter(|field| field.option_path.is_some())
        .any(|field| !field.host_local && std::env::var_os(field.env_var).is_some())
        || !present_effective_env_only_config_v2_overlays().is_empty()
}

/// The non-host-local Config-v2 overlay fields present in the process
/// environment, as `(env_var, dotted display path)` pairs in registry order.
///
/// The Kubernetes sweep encoder uses these two ways: it refuses an overlay on
/// a field the sweep itself varies (every cell applies its own coordinate
/// value in-cluster, so the overlay could never reach the run), and when the
/// document-only baseline it compares against does not compile on its own it
/// writes only these paths, because they are then the only leaves that can
/// differ from the document.
pub fn present_config_v2_env_overlay_paths() -> Vec<(&'static str, &'static str)> {
    config_env_fields()
        .filter(|field| !field.host_local && std::env::var_os(field.env_var).is_some())
        .map(|field| (field.env_var, field.path))
        .collect()
}

/// The non-host-local env-only knobs (`ENV_ONLY_FIELDS`) present in the
/// environment whose value changes the resolved run, by variable name in
/// registry order. They have no Config-v2 document key a Kubernetes CR can
/// carry — the visibility knobs record no input-config provenance and the
/// AIPerfJob/AIPerfSweep CRDs advertise no t-digest compression — so a
/// Kubernetes surface that encodes the environment overlay into its CR must
/// refuse them rather than let the cluster run without them.
///
/// Presence is not effect. `AIPERF_DEV_MODE=false` is the field's own
/// default, and a visibility opt-in without developer mode is forced off
/// ([`crate::resolve::options::canonical_plan::resolve_metric_visibility`]), so both leave the
/// resolved config byte-identical to what the cluster materializes from the
/// CR. Refusing those would refuse a run that reproduces exactly, so the
/// effect is measured by resolving the visibility policy with and without
/// each present toggle.
pub fn present_effective_env_only_config_v2_overlays() -> Vec<&'static str> {
    let mut visibility = Vec::new();
    let mut effective = BTreeSet::new();
    for field in ENV_ONLY_FIELDS.iter().filter(|field| !field.host_local) {
        let Some(raw) = std::env::var_os(field.env_var) else {
            continue;
        };
        // A value the parser rejects is not inert: resolution fails naming the
        // variable, so the knob stays in the refusal set and the message
        // names it. A non-Unicode value fails resolution the same way.
        let Ok(raw) = raw.into_string() else {
            effective.insert(field.env_var);
            continue;
        };
        let mut ops = Vec::new();
        // A parser that accepts a value but authors no overlay is not inert
        // either: the knob is then unaccounted for, so fail closed and refuse.
        if (field.apply)(&raw, &mut ops).is_err() || ops.is_empty() {
            effective.insert(field.env_var);
            continue;
        }
        for op in ops {
            match op {
                CanonicalOverlay::MetricVisibility(overlay) => {
                    visibility.push((field.env_var, overlay));
                }
                // The only other env-only knob today is
                // `AIPERF_METRICS_TDIGEST_COMPRESSION`, whose overlay turns
                // the absent `metrics.tdigest_compression` into
                // `Some(value)`: the field defaults to `None`, not to the
                // documented 500, so no accepted value is inert.
                _ => {
                    effective.insert(field.env_var);
                }
            }
        }
    }
    let resolve = |overlays: &[(&'static str, MetricVisibilityOverlay)]| {
        crate::resolve::options::canonical_plan::resolve_metric_visibility(
            MetricVisibility::default(),
            overlays.iter().map(|(_, overlay)| overlay.clone()),
        )
        .0
    };
    let resolved = resolve(&visibility);
    for (env_var, _) in &visibility {
        let without = visibility
            .iter()
            .filter(|(other, _)| other != env_var)
            .cloned()
            .collect::<Vec<_>>();
        if resolve(&without) != resolved {
            effective.insert(*env_var);
        }
    }
    ENV_ONLY_FIELDS
        .iter()
        .filter(|field| effective.contains(field.env_var))
        .map(|field| field.env_var)
        .collect()
}

/// Process-wide switch set by operator-owned materialization roles whose
/// process environment belongs to the operator, not to the tenant whose spec
/// is being materialized. See [`isolate_config_v2_environment_references`].
static CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// Set while [`with_isolated_config_v2_environment_references`] runs on
    /// this thread.
    static THREAD_CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Stop Config-v2 `${VAR}` / `${VAR:default}` references from reading the
/// process environment for the rest of this process.
///
/// The operator's private `--kube-materialize-job` role runs inside the
/// operator pod, so its environment carries operator credentials. A tenant
/// AIPerfJob that authored `${OPERATOR_SECRET}` would otherwise receive that
/// value in its materialized run, ConfigMap and artifacts. With isolation on,
/// `${VAR:default}` resolves to its authored default and `${VAR}` without a
/// default fails closed with [`IsolatedConfigV2EnvironmentReference`].
pub fn isolate_config_v2_environment_references() {
    CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Run `materialize` with Config-v2 environment references isolated on this
/// thread (see [`isolate_config_v2_environment_references`]).
pub fn with_isolated_config_v2_environment_references<T>(materialize: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED.with(|cell| cell.set(self.0));
        }
    }
    let previous = THREAD_CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED.with(|cell| cell.replace(true));
    let _restore = Restore(previous);
    materialize()
}

/// Whether Config-v2 `${VAR}` references must not read the process
/// environment on this thread.
pub fn config_v2_environment_references_isolated() -> bool {
    CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED.load(std::sync::atomic::Ordering::SeqCst)
        || THREAD_CONFIG_V2_ENVIRONMENT_REFERENCES_ISOLATED.with(std::cell::Cell::get)
}

/// A Config-v2 `${VAR}` reference without a default was authored where the
/// process environment is not the author's (operator-owned materialization).
/// The variable name is deliberately not carried: it is tenant-authored.
#[derive(Debug, thiserror::Error)]
#[error(
    "Config-v2 environment reference without a default cannot be resolved here: the operator \
     does not substitute ${{VAR}} from its own environment; author a literal or ${{VAR:default}}"
)]
pub struct IsolatedConfigV2EnvironmentReference;

/// Variables that only fill an unauthored runtime API host/port or realtime
/// interval: the oracle consults them after the authored runtime value. Every
/// overlay is parsed and validated when recorded, then the shared plan replay
/// drops a value shadowed by each run's own YAML
/// (`drop_shadowed_environment_fallbacks`). `--show-env` reports the same rule.
pub(crate) const API_SERVER_HOST_ENV: &str = "AIPERF_API_SERVER_HOST";
pub(crate) const API_SERVER_PORT_ENV: &str = "AIPERF_API_SERVER_PORT";
pub(crate) const REALTIME_METRICS_INTERVAL_ENV: &str = "AIPERF_UI_REALTIME_METRICS_INTERVAL";

/// Whether an authored API host suppresses its environment fallback. Python
/// uses the string's truthiness, so null and the empty string fall through but
/// every nonempty string is authored. Do not trim: whitespace is truthy in the
/// oracle even though the environment parser trims its own input.
pub(crate) fn api_host_is_authored(host: Option<&str>) -> bool {
    host.is_some_and(|host| !host.is_empty())
}

/// Apply every registered Config-v2 env field whose environment
/// variable is set in the current process environment, recording the
/// parsed overlays in `plan`'s environment layer (above YAML, below CLI:
/// the `CLI > env > YAML > defaults` precedence). The API host/port
/// and realtime-interval fallbacks are recorded the same way; the plan replay
/// then drops each one that its run's own YAML shadows
/// (`CLI > YAML > env > defaults`).
pub fn apply_config_env_overlays(plan: &mut PartialCanonicalPlan) -> Result<ConfigEnvPresence> {
    let mut presence = ConfigEnvPresence::default();
    if CONFIG_V2_ENV_OVERLAYS_EXCLUDED.with(std::cell::Cell::get) {
        return Ok(presence);
    }
    let skip_host_local = HOST_LOCAL_ENV_OVERLAYS_EXCLUDED.with(std::cell::Cell::get);
    for field in config_env_fields() {
        if field.host_local && skip_host_local {
            continue;
        }
        match aiperf_core::env::read_raw(field.env_var) {
            Ok(Some(value)) => {
                // Name the expected type alongside the
                // field path so a rejected value ("AIPERF_RANDOM_SEED
                // rejected: expected value at line 1 column 1") tells the
                // operator what the variable parses as.
                apply_field(field, &value, plan)?;
                presence.paths.insert(field.path);
            }
            Ok(None) => {}
            Err(error) => {
                return Err(anyhow::Error::new(error))
                    .with_context(|| format!("Config-v2 field `{}`", field.path));
            }
        }
    }
    Ok(presence)
}

/// Applies explicit `(env_var, value)` pairs through the registered field
/// parsers without touching the process environment, recording presence
/// exactly as [`apply_config_env_overlays`] does for a set variable. Pairs
/// apply in the given order rather than registry order, so pass disjoint
/// fields (precedence among distinct paths is order-independent).
#[cfg(any(test, feature = "test-util"))]
pub fn apply_config_env_values(
    plan: &mut PartialCanonicalPlan,
    values: &[(&str, &str)],
) -> Result<ConfigEnvPresence> {
    let mut presence = ConfigEnvPresence::default();
    for (var, value) in values {
        let field = config_env_fields()
            .find(|field| field.env_var == *var)
            .with_context(|| format!("{var} is not a registered Config-v2 env field"))?;
        apply_field(field, value, plan)?;
        presence.paths.insert(field.path);
    }
    Ok(presence)
}

/// Parse one field's value and record its overlays in the environment layer
/// under the field's variable name.
fn apply_field(field: &ConfigEnvField, value: &str, plan: &mut PartialCanonicalPlan) -> Result<()> {
    let mut ops = Vec::new();
    // Name the expected type alongside the field path so
    // a rejected value ("AIPERF_RANDOM_SEED rejected: expected value at line
    // 1 column 1") tells the operator what the variable parses as.
    let authored = (field.apply)(value, &mut ops).with_context(|| {
        format!(
            "Config-v2 field `{}` (expects {})",
            field.path, field.type_hint
        )
    })?;
    // Declaration-owned typed validation: the environment layer runs the same
    // `validate = <fn>` the CLI and authored surfaces run, so an environment
    // value cannot bypass a declared constraint (`auto = forbidden`, a finite
    // range, and so on). The parser above has already accepted the value under
    // the variable's own lexical grammar and returned the authored value it
    // produced, so this only adds the declared semantic gate; a rejection here
    // records no overlay.
    if let Some(validate) = field.validate {
        validate(&authored).with_context(|| {
            format!(
                "Config-v2 field `{}` (expects {})",
                field.path, field.type_hint
            )
        })?;
    }
    for overlay in ops {
        plan.apply(
            aiperf_core::config::authoring::source::OpSource::env(field.env_var),
            overlay,
        );
    }
    Ok(())
}

/// Reads a registered field's final resolved value out of the prepared
/// [`RunRequestV2`]. Returns `None` only when the field's owning node is
/// absent from the resolved run (e.g. `dataset.turns.*` when the selected
/// dataset is not synthetic).
pub fn resolved_field_value(request: &RunRequestV2, path: &str) -> Option<String> {
    let cfg = &request.run.cfg;
    match path {
        "random_seed" => Some(display_option(request.run.random_seed)),
        "endpoint.streaming" => cfg
            .endpoint
            .as_ref()
            .map(|endpoint| endpoint.streaming.to_string()),
        "endpoint.wait_for_model_timeout" => cfg
            .endpoint
            .as_ref()
            .map(|endpoint| endpoint.wait_for_model_timeout.to_string()),
        "endpoint.connection_reuse" => cfg.endpoint.as_ref().map(|endpoint| {
            serde_json::to_value(endpoint.connection_reuse)
                .ok()
                .and_then(|value| value.as_str().map(str::to_owned))
                .unwrap_or_else(|| "?".to_owned())
        }),
        "endpoint.ssl_verify" => cfg
            .endpoint
            .as_ref()
            .map(|endpoint| endpoint.ssl_verify.to_string()),
        "runtime.stats_interval" => cfg.runtime.as_ref().map(|runtime| {
            runtime
                .stats_interval
                .unwrap_or(
                    if runtime.ui == aiperf_core::config::model::runtime::UiType::Dashboard {
                        5.0
                    } else {
                        30.0
                    },
                )
                .to_string()
        }),
        "runtime.api_port" => cfg
            .runtime
            .as_ref()
            .map(|runtime| display_option(runtime.api_port)),
        "runtime.api_host" => cfg
            .runtime
            .as_ref()
            .map(|runtime| display_option(runtime.api_host.clone())),
        "export.visibility.dev_mode" => cfg
            .export
            .as_ref()
            .map(|export| export.visibility.dev_mode.to_string()),
        "export.visibility.show_internal_metrics" => cfg
            .export
            .as_ref()
            .map(|export| export.visibility.show_internal_metrics.to_string()),
        "export.visibility.show_experimental_metrics" => cfg
            .export
            .as_ref()
            .map(|export| export.visibility.show_experimental_metrics.to_string()),
        "metrics.usage_diff_threshold_pct" => cfg.metrics.as_ref().map(|metrics| {
            metrics
                .usage_diff_threshold_pct
                .unwrap_or(
                    aiperf_core::model::metrics::MetricsConfig::default().usage_diff_threshold_pct,
                )
                .to_string()
        }),
        "metrics.osl_mismatch_threshold_pct" => cfg.metrics.as_ref().map(|metrics| {
            metrics
                .osl_mismatch_threshold_pct
                .unwrap_or(
                    aiperf_core::model::metrics::MetricsConfig::default()
                        .osl_mismatch_threshold_pct,
                )
                .to_string()
        }),
        "metrics.osl_mismatch_max_tokens" => cfg.metrics.as_ref().map(|metrics| {
            metrics
                .osl_mismatch_max_tokens
                .unwrap_or(
                    aiperf_core::model::metrics::MetricsConfig::default().osl_mismatch_max_tokens,
                )
                .to_string()
        }),
        "metrics.tdigest_compression" => cfg.metrics.as_ref().map(|metrics| {
            metrics
                .tdigest_compression
                .unwrap_or(aiperf_core::model::report::sketch::DEFAULT_COMPRESSION as u32)
                .to_string()
        }),
        "dataset.turns.mean" => synthetic_turns(cfg.datasets.as_deref())
            .and_then(|distribution| distribution.mean.map(|value| value.to_string())),
        "dataset.turns.stddev" => synthetic_turns(cfg.datasets.as_deref())
            .and_then(|distribution| distribution.stddev.map(|value| value.to_string())),
        _ => None,
    }
}

fn synthetic_turns(datasets: Option<&[Dataset]>) -> Option<&Distribution> {
    match datasets?.first()? {
        Dataset::Synthetic(synthetic) => synthetic.turns.as_ref(),
        _ => None,
    }
}

fn display_option<T: std::fmt::Display>(value: Option<T>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "null".to_owned(),
    }
}

/// Renders the `--show-env` primary section: one line per registered
/// Config-v2 env field naming its final value and the layer that supplied it
/// (`cli`, `env:VAR`, `yaml:<source>`, or `default`).
///
/// `yaml_authored_fallbacks` names the fallback variables whose field the
/// rendered run's own YAML authors
/// ([`PartialCanonicalPlan::yaml_authored_environment_fallbacks`]). Those three
/// fields take their YAML provenance from it rather than from `yaml_document`,
/// which may still hold an unrendered `${VAR}` reference or template, so the
/// reported source matches the value the plan replay selected.
///
/// `secrets` is the credential inventory recorded while the source this
/// request was resolved from was substituted. The overlay prints *resolved*
/// values, so a credential-named environment reference (`${HOST_TOKEN}`)
/// reaches this renderer as its secret. The recording scope closes before
/// rendering, so the caller must carry the snapshot here; every recorded
/// value is replaced by [`aiperf_core::model::exchange::redact::REDACTED_VALUE`]
/// and the field still renders, because the overlay is a precedence
/// diagnostic and dropping the line would hide a real setting.
///
/// The scrub inherits the shared error-scrub policy's
/// `MIN_SCRUBBED_SECRET_CHARS` floor, so a recorded secret shorter than that
/// is not replaced here either. That floor exists to stop a one- or two-
/// character value from shredding unrelated text, and it is the same bound the
/// error path uses; a credential that short is a configuration mistake rather
/// than a secret worth protecting by substring replacement.
// Each provenance input comes from a different owner on the `profile`,
// `config expand` and `config validate` callers; grouping them would only
// rename the same eight values.
#[allow(clippy::too_many_arguments)]
pub fn render_show_env(
    request: &RunRequestV2,
    yaml_document: Option<&crate::resolve::options::config::yaml_value::ConfigYamlValue>,
    yaml_source_label: Option<&str>,
    env_presence: &ConfigEnvPresence,
    cli_paths: &BTreeSet<&'static str>,
    cli_empty_api_host: bool,
    yaml_authored_fallbacks: &BTreeSet<&'static str>,
    secrets: &crate::resolve::options::config::template::SecretSnapshot,
) -> String {
    let mut out = String::new();
    out.push_str("# Config-v2 environment overlay fields (cli > env > yaml > default)\n");
    out.push_str(&format!(
        "# exception: {API_SERVER_HOST_ENV} and {API_SERVER_PORT_ENV} only fill an unauthored runtime.api_host / runtime.api_port (cli > yaml > env > default)\n"
    ));
    out.push_str(&format!(
        "# exception: {REALTIME_METRICS_INTERVAL_ENV} only fills an unauthored runtime.stats_interval (cli > yaml > env > default)\n"
    ));
    for field in config_env_fields() {
        let is_fallback =
            crate::resolve::options::canonical_plan::is_environment_fallback(field.env_var);
        let yaml_authors_field = if is_fallback {
            yaml_authored_fallbacks.contains(field.env_var)
        } else {
            yaml_document
                .is_some_and(|document| probe_document_any(document, &field.yaml_probe()).is_some())
        };
        let yaml_authored =
            yaml_authors_field && !(cli_empty_api_host && field.env_var == API_SERVER_HOST_ENV);
        let cli_authored = cli_paths.contains(field.path)
            && !(cli_empty_api_host && field.env_var == API_SERVER_HOST_ENV);
        let source = if cli_authored {
            "cli".to_owned()
        } else if env_presence.is_present(field.path) && !(is_fallback && yaml_authored) {
            format!("env:{}", field.env_var)
        } else if yaml_authored {
            format!("yaml:{}", yaml_source_label.unwrap_or("file"))
        } else {
            "default".to_owned()
        };
        let value = resolved_field_value(request, field.path).unwrap_or_else(|| "<n/a>".to_owned());
        out.push_str(&format!(
            "{} = {}  (source: {})  [env: {}, type: {}]\n",
            field.path, value, source, field.env_var, field.type_hint
        ));
    }
    secrets.scrub(&out)
}

/// Name of the environment variable backing
/// `metrics_sketch_enabled_from_environment`.
///
/// @env type: bool
/// @env default: false
/// @env description: Documented environment compatibility switch for sketch metrics mode. OR-gated with the plan's sketch-metrics setting (CLI `--sketch-metrics`, Config-v2 `benchmark.metrics.sketch`) rather than overriding it: a falsy or unrecognized value never disables sketch mode if the plan already enabled it, and a truthy value here enables it regardless of the plan. Truthy spellings are `1`, `true`, `t`, `yes`, `y`, `on` (case-insensitive, trimmed); anything else, including unset or a non-Unicode value, is falsy.
pub const METRICS_SKETCH_ENV: &str = "AIPERF_METRICS_SKETCH";

/// `AIPERF_METRICS_SKETCH` is the documented environment compatibility
/// switch. It only enables sketch mode: a falsy or unrecognized value leaves
/// the authored Config-v2 and CLI plan untouched.
pub(crate) fn metrics_sketch_environment_value(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "t" | "yes" | "y" | "on"
    )
}

/// Whether `AIPERF_METRICS_SKETCH` is set to a truthy value in the current
/// process environment. `profile::compile_profile_inner` ORs this with the
/// plan's own `sketch_metrics` flag rather than treating it as a standard
/// override. Not cached: the pre-migration implementation read the
/// variable directly on every call with no `OnceLock`, and this migration
/// preserves that uncached behavior exactly.
pub fn metrics_sketch_enabled_from_environment() -> bool {
    aiperf_core::env::read_raw(METRICS_SKETCH_ENV)
        .ok()
        .flatten()
        .is_some_and(|value| metrics_sketch_environment_value(&value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes the `AIPERF_METRICS_SKETCH`-mutating test against any other
    /// test in this process that also mutates it, per this repo's testing
    /// convention for shared-process environment-variable tests.
    static METRICS_SKETCH_ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn runtime_source(runtime: &str) -> String {
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: synthetic, entries: 1, prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nruntime: {{{runtime}}}\n"
        )
    }

    fn runtime_partial(
        runtime: &str,
    ) -> crate::resolve::options::canonical_plan::PartialCanonicalRun {
        crate::resolve::config::render::parse_config_v2_partial_source(&runtime_source(runtime))
            .expect("the runtime fixture parses")
    }

    fn runtime_plan_with_env(runtime: &str, values: &[(&str, &str)]) -> PartialCanonicalPlan {
        let mut plan = PartialCanonicalPlan::from_config_v2(runtime_partial(runtime));
        apply_config_env_values(&mut plan, values).expect("the environment parses");
        plan
    }

    fn resolve_runtime(plan: PartialCanonicalPlan) -> aiperf_core::config::model::runtime::Runtime {
        plan.into_request()
            .expect("the runtime resolves")
            .run
            .cfg
            .runtime
            .expect("runtime")
    }

    fn resolve_runtime_at_coordinate(
        base: &str,
        coordinate: &str,
        values: &[(&str, &str)],
    ) -> aiperf_core::config::model::runtime::Runtime {
        let mut plan = PartialCanonicalPlan::from_config_v2(runtime_partial(base));
        apply_config_env_values(&mut plan, values).expect("the environment parses");
        resolve_runtime(plan.reapply_cli_overlays_to(runtime_partial(coordinate)))
    }

    fn runtime_show_env(
        runtime: &str,
        values: &[(&str, &str)],
        cli_empty_api_host: bool,
    ) -> String {
        let source = runtime_source(runtime);
        let document = crate::resolve::config::analysis::parse_config_v2_tree(&source)
            .expect("the show-env document parses");
        let mut plan = PartialCanonicalPlan::from_config_v2(runtime_partial(runtime));
        let presence = apply_config_env_values(&mut plan, values).expect("the environment parses");
        if cli_empty_api_host {
            // Record the real `--api-host=` operation so resolution and the
            // rendered provenance consume the same plan, as `profile` does.
            plan.apply_flag(
                "--api-host",
                CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(Some(
                    String::new(),
                )))),
            );
        }
        let empty_cli_api_host = plan.has_empty_cli_api_host();
        assert_eq!(empty_cli_api_host, cli_empty_api_host);
        let yaml_authored_fallbacks = plan.yaml_authored_environment_fallbacks();
        let request = plan.into_request().expect("the show-env request resolves");
        // Like `profile --show-env`, an empty CLI host is never reported as a
        // CLI-sourced path, and no other field is authored on the command line.
        render_show_env(
            &request,
            Some(&document),
            Some("test.yaml"),
            &presence,
            &BTreeSet::new(),
            empty_cli_api_host,
            &yaml_authored_fallbacks,
            &crate::resolve::options::config::template::SecretSnapshot::capture(),
        )
    }

    #[test]
    fn api_host_environment_is_only_a_fallback_for_yaml() {
        const VAR: &str = "AIPERF_API_SERVER_HOST";
        let runtime = resolve_runtime(runtime_plan_with_env(
            "api_port: 9000, api_host: yaml.example",
            &[(VAR, "env.example")],
        ));
        assert_eq!(runtime.api_host.as_deref(), Some("yaml.example"));

        let runtime = resolve_runtime(runtime_plan_with_env(
            "api_port: 9000",
            &[(VAR, "env.example")],
        ));
        assert_eq!(runtime.api_host.as_deref(), Some("env.example"));

        let mut cli_plan = runtime_plan_with_env(
            "api_port: 9000, api_host: yaml.example",
            &[(VAR, "env.example")],
        );
        cli_plan.apply_flag(
            "--api-host",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(Some(
                "cli.example".to_owned(),
            )))),
        );
        assert_eq!(
            resolve_runtime(cli_plan).api_host.as_deref(),
            Some("cli.example")
        );
    }

    /// The oracle uses `api_host or Environment.API_SERVER.HOST`, so an empty
    /// YAML host leaves the environment eligible. A wildcard is nonempty and
    /// remains an explicit bind address rather than being treated as absent.
    #[test]
    fn empty_api_host_preserves_environment_fallback_and_wildcard_authorship() {
        let env = [
            (API_SERVER_HOST_ENV, "127.0.0.1"),
            (API_SERVER_PORT_ENV, "7000"),
        ];
        let runtime = resolve_runtime(runtime_plan_with_env("api_host: '', api_port: 9000", &env));
        assert_eq!(runtime.api_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(runtime.api_port, Some(9000));

        let runtime = resolve_runtime(runtime_plan_with_env("api_host: '', api_port: 9000", &[]));
        assert_eq!(runtime.api_host, None);
        assert_eq!(runtime.api_port, Some(9000));

        let runtime = resolve_runtime(runtime_plan_with_env(
            "api_host: 0.0.0.0, api_port: 9000",
            &env,
        ));
        assert_eq!(runtime.api_host.as_deref(), Some("0.0.0.0"));
        assert_eq!(runtime.api_port, Some(9000));
    }

    /// An empty CLI host masks YAML just as the oracle's converted runtime
    /// does, but remains falsey for the environment/default fallback.
    #[test]
    fn empty_cli_api_host_preserves_environment_fallback_and_masks_yaml() {
        let env = [
            (API_SERVER_HOST_ENV, "127.0.0.1"),
            (API_SERVER_PORT_ENV, "7000"),
        ];
        let mut with_env = runtime_plan_with_env("api_host: yaml.example, api_port: 9000", &env);
        with_env.apply_flag(
            "--api-host",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(Some(
                String::new(),
            )))),
        );
        assert!(with_env.has_empty_cli_api_host());
        let runtime = resolve_runtime(with_env);
        assert_eq!(runtime.api_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(runtime.api_port, Some(9000));

        let mut without_env = runtime_plan_with_env("api_host: yaml.example, api_port: 9000", &[]);
        without_env.apply_flag(
            "--api-host",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(Some(
                String::new(),
            )))),
        );
        let runtime = resolve_runtime(without_env);
        assert_eq!(runtime.api_host, None);
        assert_eq!(runtime.api_port, Some(9000));
    }

    /// Empty authored hosts remain present through validation. Only after the
    /// port requirement succeeds may their falsey value select env/default.
    #[test]
    fn empty_api_host_requires_port_before_environment_or_default_fallback() {
        for (env, empty_cli) in [
            (&[][..], false),
            (&[(API_SERVER_HOST_ENV, "127.0.0.1")][..], false),
            (&[][..], true),
            (&[(API_SERVER_HOST_ENV, "127.0.0.1")][..], true),
        ] {
            let authored = if empty_cli {
                "api_host: yaml.example"
            } else {
                "api_host: ''"
            };
            let mut plan = runtime_plan_with_env(authored, env);
            if empty_cli {
                plan.apply_flag(
                    "--api-host",
                    CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(
                        Some(String::new()),
                    ))),
                );
            }
            let error = plan
                .into_request()
                .expect_err("an empty authored host still requires a port");
            assert!(
                format!("{error:#}").contains("api_host requires api_port"),
                "env={env:?}, empty_cli={empty_cli}: {error:#}"
            );
        }
    }

    /// Empty-host fallback is a property of each replayed coordinate, not a
    /// decision cached from the base document.
    #[test]
    fn empty_api_host_environment_fallback_is_decided_per_coordinate() {
        let env = [
            (API_SERVER_HOST_ENV, "127.0.0.1"),
            (API_SERVER_PORT_ENV, "7000"),
        ];

        let runtime = resolve_runtime_at_coordinate("api_host: '', api_port: 9000", "", &env);
        assert_eq!(runtime.api_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(runtime.api_port, Some(7000));

        let runtime = resolve_runtime_at_coordinate(
            "api_host: base.example, api_port: 9000",
            "api_host: '', api_port: 9100",
            &env,
        );
        assert_eq!(runtime.api_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(runtime.api_port, Some(9100));

        let runtime = resolve_runtime_at_coordinate(
            "api_host: '', api_port: 9000",
            "api_host: 0.0.0.0, api_port: 9100",
            &env,
        );
        assert_eq!(runtime.api_host.as_deref(), Some("0.0.0.0"));
        assert_eq!(runtime.api_port, Some(9100));
    }

    /// `--show-env` uses the same host truthiness rule as replay, rather than
    /// reporting the empty YAML string as the winning layer.
    #[test]
    fn show_env_empty_api_host_uses_environment_source_and_wildcard_yaml() {
        let env = [
            (API_SERVER_HOST_ENV, "127.0.0.1"),
            (API_SERVER_PORT_ENV, "7000"),
        ];
        for (authored_host, resolved_host, source) in [
            ("''", "127.0.0.1", "env:AIPERF_API_SERVER_HOST"),
            ("0.0.0.0", "0.0.0.0", "yaml:test.yaml"),
        ] {
            let output = runtime_show_env(
                &format!("api_host: {authored_host}, api_port: 9000"),
                &env,
                false,
            );
            let host_row = output
                .lines()
                .find(|line| line.starts_with("runtime.api_host = "))
                .expect("the host row renders");
            assert!(
                host_row.contains(&format!(
                    "runtime.api_host = {resolved_host}  (source: {source})"
                )),
                "authored host {authored_host}: {host_row}"
            );
            let port_row = output
                .lines()
                .find(|line| line.starts_with("runtime.api_port = "))
                .expect("the port row renders");
            assert!(
                port_row.contains("runtime.api_port = 9000  (source: yaml:test.yaml)"),
                "authored host {authored_host}: {port_row}"
            );
        }
    }

    /// Empty CLI provenance follows the same masked-YAML fallback as replay;
    /// it never pairs an env/default value with a `cli` or stale YAML source.
    #[test]
    fn show_env_empty_cli_api_host_uses_environment_or_default() {
        let output = runtime_show_env(
            "api_host: yaml.example, api_port: 9000",
            &[(API_SERVER_HOST_ENV, "127.0.0.1")],
            true,
        );
        assert!(
            output.contains("runtime.api_host = 127.0.0.1  (source: env:AIPERF_API_SERVER_HOST)"),
            "{output}"
        );

        let output = runtime_show_env("api_host: yaml.example, api_port: 9000", &[], true);
        assert!(
            output.contains("runtime.api_host = null  (source: default)"),
            "{output}"
        );
    }

    #[test]
    fn api_port_environment_is_only_a_fallback_for_yaml() {
        const VAR: &str = "AIPERF_API_SERVER_PORT";
        let runtime = resolve_runtime(runtime_plan_with_env("api_port: 9000", &[(VAR, "7000")]));
        assert_eq!(runtime.api_port, Some(9000));

        let runtime = resolve_runtime(runtime_plan_with_env("", &[(VAR, "7000")]));
        assert_eq!(runtime.api_port, Some(7000));

        let mut cli_plan = runtime_plan_with_env("api_port: 9000", &[(VAR, "7000")]);
        cli_plan.apply_flag(
            "--api-port",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiPort(Some(9100)))),
        );
        assert_eq!(resolve_runtime(cli_plan).api_port, Some(9100));
    }

    /// A sweep coordinate replays the base plan's environment operations onto
    /// its own YAML, so the fallback is decided against that coordinate's
    /// document rather than the base's, in both directions, for both variables.
    #[test]
    fn api_environment_fallback_is_decided_per_coordinate_yaml() {
        let env = [
            (API_SERVER_HOST_ENV, "env.example"),
            (API_SERVER_PORT_ENV, "7000"),
        ];
        let resolve =
            |base: &str, coordinate: &str| resolve_runtime_at_coordinate(base, coordinate, &env);

        // Base leaves both unset; the coordinate authors them.
        let runtime = resolve("", "api_host: yaml.example, api_port: 9000");
        assert_eq!(runtime.api_host.as_deref(), Some("yaml.example"));
        assert_eq!(runtime.api_port, Some(9000));

        // Base authors both; the coordinate nulls them, so the environment fills in.
        let runtime = resolve(
            "api_host: yaml.example, api_port: 9000",
            "api_host: null, api_port: null",
        );
        assert_eq!(runtime.api_host.as_deref(), Some("env.example"));
        assert_eq!(runtime.api_port, Some(7000));

        // Base authors both; the coordinate omits them, so the environment fills in.
        let runtime = resolve("api_host: yaml.example, api_port: 9000", "");
        assert_eq!(runtime.api_host.as_deref(), Some("env.example"));
        assert_eq!(runtime.api_port, Some(7000));

        // Base authors both; the coordinate authors different values.
        let runtime = resolve(
            "api_host: yaml.example, api_port: 9000",
            "api_host: coordinate.example, api_port: 9100",
        );
        assert_eq!(runtime.api_host.as_deref(), Some("coordinate.example"));
        assert_eq!(runtime.api_port, Some(9100));

        // The two variables are decided independently.
        let runtime = resolve("", "api_port: 9000");
        assert_eq!(runtime.api_host.as_deref(), Some("env.example"));
        assert_eq!(runtime.api_port, Some(9000));
    }

    /// A CLI value replays above a coordinate's fallback decision.
    #[test]
    fn api_environment_fallback_keeps_cli_precedence_per_coordinate() {
        let mut plan = PartialCanonicalPlan::from_config_v2(runtime_partial(
            "api_host: base.example, api_port: 9000",
        ));
        apply_config_env_values(
            &mut plan,
            &[
                (API_SERVER_HOST_ENV, "env.example"),
                (API_SERVER_PORT_ENV, "7000"),
            ],
        )
        .expect("the environment parses");
        plan.apply_flag(
            "--api-host",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(Some(
                "cli.example".to_owned(),
            )))),
        );
        plan.apply_flag(
            "--api-port",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiPort(Some(9100)))),
        );
        let runtime = resolve_runtime(plan.reapply_cli_overlays_to(runtime_partial(
            "api_host: coordinate.example, api_port: 9200",
        )));
        assert_eq!(runtime.api_host.as_deref(), Some("cli.example"));
        assert_eq!(runtime.api_port, Some(9100));
    }

    /// A malformed fallback value is rejected at startup like every other
    /// recognized variable, even when an authored YAML value shadows it: the
    /// shadowed value never changes the selected value, but it is not silently
    /// accepted.
    #[test]
    fn shadowed_api_environment_values_are_still_validated() {
        let authored = "api_host: yaml.example, api_port: 9000";
        for (var, value) in [
            (API_SERVER_PORT_ENV, "not-a-port"),
            (API_SERVER_PORT_ENV, "0"),
            (API_SERVER_PORT_ENV, "65536"),
            (API_SERVER_HOST_ENV, ""),
            (API_SERVER_HOST_ENV, "   "),
            (API_SERVER_HOST_ENV, "auto"),
        ] {
            let mut plan = PartialCanonicalPlan::from_config_v2(runtime_partial(authored));
            let error = apply_config_env_values(&mut plan, &[(var, value)])
                .expect_err("a malformed value is rejected even when shadowed");
            assert!(
                format!("{error:#}").contains(var),
                "{var}={value:?}: {error:#}"
            );
        }
        let mut plan = PartialCanonicalPlan::from_config_v2(runtime_partial(authored));
        apply_config_env_values(
            &mut plan,
            &[
                (API_SERVER_HOST_ENV, "env.example"),
                (API_SERVER_PORT_ENV, "65535"),
            ],
        )
        .expect("in-range values parse");
        let runtime = resolve_runtime(plan);
        assert_eq!(runtime.api_host.as_deref(), Some("yaml.example"));
        assert_eq!(runtime.api_port, Some(9000));
    }

    #[test]
    fn realtime_interval_environment_is_only_a_fallback_for_yaml() {
        const VAR: &str = "AIPERF_UI_REALTIME_METRICS_INTERVAL";
        const SOURCE: &str = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nruntime: {stats_interval: 12}\n";

        let mut yaml_plan = PartialCanonicalPlan::from_config_v2(
            crate::resolve::config::render::parse_config_v2_partial_source(SOURCE)
                .expect("the YAML fixture parses"),
        );
        apply_config_env_values(&mut yaml_plan, &[(VAR, "7")]).expect("the environment parses");
        let request = yaml_plan
            .into_request()
            .expect("the YAML-backed run resolves");
        assert_eq!(
            request.run.cfg.runtime.expect("runtime").stats_interval,
            Some(12.0),
            "Python consults the environment only when the config leaves stats_interval unset"
        );

        let zero_source = SOURCE.replace("stats_interval: 12", "stats_interval: 0");
        let mut zero_plan = PartialCanonicalPlan::from_config_v2(
            crate::resolve::config::render::parse_config_v2_partial_source(&zero_source)
                .expect("the zero-interval YAML fixture parses"),
        );
        apply_config_env_values(&mut zero_plan, &[(VAR, "7")]).expect("the environment parses");
        assert_eq!(
            resolved_interval(zero_plan),
            Some(0.0),
            "an authored zero is still Some and suppresses the environment"
        );

        let mut fallback_plan = PartialCanonicalPlan::cli_only();
        apply_config_env_values(&mut fallback_plan, &[(VAR, "7")]).expect("the environment parses");
        let request = fallback_plan
            .into_request()
            .expect("the fallback run resolves");
        assert_eq!(
            request.run.cfg.runtime.expect("runtime").stats_interval,
            Some(7.0)
        );

        let mut cli_plan = PartialCanonicalPlan::from_config_v2(
            crate::resolve::config::render::parse_config_v2_partial_source(SOURCE)
                .expect("the YAML fixture parses"),
        );
        apply_config_env_values(&mut cli_plan, &[(VAR, "7")]).expect("the environment parses");
        cli_plan.apply_flag(
            "--stats-interval",
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::StatsInterval(Some(
                20.0,
            )))),
        );
        let request = cli_plan
            .into_request()
            .expect("the CLI-backed run resolves");
        assert_eq!(
            request.run.cfg.runtime.expect("runtime").stats_interval,
            Some(20.0),
            "an explicit CLI value still outranks both lower-precedence sources"
        );
    }

    fn realtime_interval_source(runtime: &str) -> String {
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: synthetic, entries: 1, prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n{runtime}"
        )
    }

    fn realtime_interval_plan(runtime: &str) -> PartialCanonicalPlan {
        PartialCanonicalPlan::from_config_v2(
            crate::resolve::config::render::parse_config_v2_partial_source(
                &realtime_interval_source(runtime),
            )
            .expect("the YAML fixture parses"),
        )
    }

    fn resolved_interval(plan: PartialCanonicalPlan) -> Option<f64> {
        plan.into_request()
            .expect("the run resolves")
            .run
            .cfg
            .runtime
            .expect("runtime")
            .stats_interval
    }

    /// A sweep coordinate replays the base plan's environment operations onto
    /// its own YAML, so the fallback is decided against that coordinate's
    /// document rather than the base's.
    #[test]
    fn realtime_interval_fallback_is_decided_per_coordinate_yaml() {
        const VAR: &str = REALTIME_METRICS_INTERVAL_ENV;
        let authored = "runtime: {stats_interval: 12}\n";
        let nulled = "runtime: {stats_interval: null}\n";

        // Base leaves the interval unset; the coordinate authors it.
        let mut base = realtime_interval_plan("");
        apply_config_env_values(&mut base, &[(VAR, "7")]).expect("the environment parses");
        assert_eq!(resolved_interval(base.clone()), Some(7.0));
        let coordinate = crate::resolve::config::render::parse_config_v2_partial_source(
            &realtime_interval_source(authored),
        )
        .expect("the coordinate fixture parses");
        assert_eq!(
            resolved_interval(base.reapply_cli_overlays_to(coordinate)),
            Some(12.0),
            "an interval a coordinate adds shadows the fallback"
        );

        // Base authors the interval; the coordinate sets it to null.
        let mut base = realtime_interval_plan(authored);
        apply_config_env_values(&mut base, &[(VAR, "7")]).expect("the environment parses");
        assert_eq!(resolved_interval(base.clone()), Some(12.0));
        let coordinate = crate::resolve::config::render::parse_config_v2_partial_source(
            &realtime_interval_source(nulled),
        )
        .expect("the coordinate fixture parses");
        assert_eq!(
            resolved_interval(base.reapply_cli_overlays_to(coordinate)),
            Some(7.0),
            "a coordinate that nulls the interval falls back to the environment"
        );
    }

    /// A malformed fallback value is rejected at startup like every other
    /// recognized variable, even when an authored YAML interval shadows it:
    /// the shadowed value never changes the selected interval, but it is not
    /// silently accepted.
    #[test]
    fn shadowed_realtime_interval_environment_value_is_still_validated() {
        const VAR: &str = REALTIME_METRICS_INTERVAL_ENV;
        for value in ["not-a-number", "NaN", "-1", "1001"] {
            let mut plan = realtime_interval_plan("runtime: {stats_interval: 12}\n");
            let error = apply_config_env_values(&mut plan, &[(VAR, value)])
                .expect_err("a malformed value is rejected even when shadowed");
            assert!(format!("{error:#}").contains(VAR), "{error:#}");
        }
        let mut plan = realtime_interval_plan("runtime: {stats_interval: 12}\n");
        apply_config_env_values(&mut plan, &[(VAR, "1000")]).expect("an in-range value parses");
        assert_eq!(resolved_interval(plan), Some(12.0));
    }

    #[test]
    fn listener_environment_settings_accept_oracle_float_spellings() {
        assert_eq!(
            parse_api_post_complete_grace("1_0").expect("oracle float"),
            10.0
        );
        let mut overlays = Vec::new();
        match apply_api_complete_ack_timeout("1_0", &mut overlays) {
            Ok(EnvAuthoredValue::F64(seconds)) => assert_eq!(seconds, 10.0),
            other => panic!("unexpected acknowledgement-timeout result: {other:?}"),
        }
        assert!(parse_api_post_complete_grace(" 1_0 ").is_err());
    }

    #[test]
    fn metrics_sketch_environment_accepts_documented_truthy_spellings() {
        for value in ["1", "true", "t", "yes", "y", "on", " TRUE "] {
            assert!(
                metrics_sketch_environment_value(value),
                "{value:?} must enable sketch metrics"
            );
        }
        for value in ["", "0", "false", "f", "no", "n", "off", "yesplease"] {
            assert!(
                !metrics_sketch_environment_value(value),
                "{value:?} must not enable sketch metrics"
            );
        }
    }

    #[test]
    fn metrics_sketch_enabled_from_environment_reflects_process_state() {
        let _guard = METRICS_SKETCH_ENVIRONMENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Safety: guarded by `METRICS_SKETCH_ENVIRONMENT`, restored before
        // returning, and no other test in this crate mutates this variable
        // outside that same guard.
        unsafe {
            std::env::remove_var(METRICS_SKETCH_ENV);
        }
        assert!(
            !metrics_sketch_enabled_from_environment(),
            "unset AIPERF_METRICS_SKETCH must be falsy"
        );

        unsafe {
            std::env::set_var(METRICS_SKETCH_ENV, "true");
        }
        assert!(
            metrics_sketch_enabled_from_environment(),
            "AIPERF_METRICS_SKETCH=true must enable sketch metrics"
        );

        unsafe {
            std::env::set_var(METRICS_SKETCH_ENV, "nope");
        }
        assert!(
            !metrics_sketch_enabled_from_environment(),
            "an unrecognized AIPERF_METRICS_SKETCH value must be falsy"
        );

        unsafe {
            std::env::remove_var(METRICS_SKETCH_ENV);
        }
    }

    /// The port grammar fails closed through the environment layer: `0` is not
    /// an ephemeral-port shortcut, and out-of-range or non-numeric values are
    /// rejected by name.
    #[test]
    fn api_port_env_rejects_invalid_values_by_name() {
        for value in ["0", "65536", "-1", "bogus", ""] {
            let mut plan = PartialCanonicalPlan::cli_only();
            let error = apply_config_env_values(&mut plan, &[("AIPERF_API_SERVER_PORT", value)])
                .expect_err("an invalid AIPERF_API_SERVER_PORT must fail closed");
            assert!(
                format!("{error:#}").contains("AIPERF_API_SERVER_PORT"),
                "{value:?}: {error:#}"
            );
        }
    }

    #[test]
    fn api_results_lifetime_env_uses_oracle_bounds() {
        for value in ["0", "1", "2.5", "300"] {
            let mut plan = PartialCanonicalPlan::cli_only();
            apply_config_env_values(
                &mut plan,
                &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", value)],
            )
            .expect("valid post-complete grace");
        }
        for value in ["-0.1", "301", "NaN", "inf", "bogus", ""] {
            let mut plan = PartialCanonicalPlan::cli_only();
            let error = apply_config_env_values(
                &mut plan,
                &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", value)],
            )
            .expect_err("invalid post-complete grace must fail closed");
            assert!(format!("{error:#}").contains("AIPERF_API_SERVER_POST_COMPLETE_GRACE"));
        }
        for value in ["0.1", "5", "60"] {
            let mut plan = PartialCanonicalPlan::cli_only();
            apply_config_env_values(
                &mut plan,
                &[("AIPERF_API_SERVER_COMPLETE_ACK_TIMEOUT", value)],
            )
            .expect("valid inert acknowledgement timeout");
        }
        for value in ["0", "0.01", "60.1", "NaN", "bogus"] {
            let mut plan = PartialCanonicalPlan::cli_only();
            assert!(
                apply_config_env_values(
                    &mut plan,
                    &[("AIPERF_API_SERVER_COMPLETE_ACK_TIMEOUT", value)],
                )
                .is_err()
            );
        }
    }

    /// The readiness-probe timeout's documented "disabled" value is `0`
    /// (`--wait-for-model-timeout` help, and the field's own default). The CLI
    /// flag's validator accepts `>= 0` and the YAML surface accepts `0`, so the
    /// environment layer must not be the one surface that refuses the
    /// documented, default-valued configuration. A negative timeout is
    /// meaningless and stays refused by name.
    #[test]
    fn wait_for_model_timeout_env_accepts_the_documented_disabled_zero() {
        let mut plan = PartialCanonicalPlan::cli_only();
        apply_config_env_values(
            &mut plan,
            &[("AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT", "0")],
        )
        .expect("AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT=0 disables the readiness probe");

        let mut plan = PartialCanonicalPlan::cli_only();
        let error = apply_config_env_values(
            &mut plan,
            &[("AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT", "-1")],
        )
        .expect_err("a negative readiness timeout must fail closed");
        assert!(
            format!("{error:#}").contains("AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT"),
            "{error:#}"
        );
    }

    /// The readiness timeout is an `f64` whose CLI flag
    /// (`--wait-for-model-timeout`) and YAML key accept Rust's numeric grammar,
    /// which includes a leading `.` and a leading `+` (`.5`, `+1`). The
    /// environment layer decoded the value as JSON, whose number grammar
    /// requires a leading digit and forbids a leading `+`, so a finite value
    /// the CLI accepts was refused before the range check ran. The layer must
    /// accept the same domain; only a value outside `finite && >= 0` stays
    /// refused.
    #[test]
    fn wait_for_model_timeout_env_accepts_the_cli_flags_rust_numeric_grammar() {
        const VAR: &str = "AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT";
        // Collect every rejected lexeme instead of aborting on the first, so a
        // red run reports the whole grammar gap rather than only its first
        // case.
        let mut refused = Vec::new();
        for (value, expected) in [
            (".5", 0.5_f64),
            ("+1", 1.0),
            ("+0.5", 0.5),
            ("  .25  ", 0.25),
            ("+2.5", 2.5),
        ] {
            let mut ops = Vec::new();
            let authored = match apply_endpoint_wait_for_model_timeout(value, &mut ops) {
                Ok(authored) => authored,
                Err(error) => {
                    refused.push(format!("{value:?}: parser refused: {error}"));
                    continue;
                }
            };
            assert_eq!(authored, EnvAuthoredValue::F64(expected), "{value:?}");
            assert_eq!(ops.len(), 1, "{value:?}");
            match &ops[0] {
                CanonicalOverlay::Endpoint(EndpointOverlay::Field(
                    EndpointOp::WaitForModelTimeout(seconds),
                )) => assert_eq!(*seconds, AuthoredValue::Explicit(expected), "{value:?}"),
                other => panic!("unexpected overlay for {value:?}: {other:?}"),
            }
            // The full environment dispatch accepts it too.
            let mut plan = PartialCanonicalPlan::cli_only();
            if let Err(error) = apply_config_env_values(&mut plan, &[(VAR, value)]) {
                refused.push(format!("{value:?}: dispatch refused: {error:#}"));
            }
        }
        assert!(
            refused.is_empty(),
            "the CLI's numeric grammar must be accepted; refused: {refused:#?}"
        );
        // The reconciled domain is still bounded below by `finite && >= 0`.
        for value in ["-1", "-0.5", "NaN", "inf", "-inf", "abc", ""] {
            let mut plan = PartialCanonicalPlan::cli_only();
            let error = apply_config_env_values(&mut plan, &[(VAR, value)])
                .expect_err("a value outside the declared domain must fail closed");
            assert!(format!("{error:#}").contains(VAR), "{value:?}: {error:#}");
        }
    }

    /// `dataset.turns.mean` and `dataset.turns.stddev` are `f64` fields whose
    /// CLI flags (`--session-turns-mean`/`--session-turns-stddev`) and YAML keys
    /// accept Rust's numeric grammar, which includes a leading `.` and a
    /// leading `+`. The environment layer decoded the value as JSON, whose
    /// number grammar requires a leading digit and forbids a leading `+`, so a
    /// finite value the CLI accepts was refused before the finite check ran.
    /// The layer must accept the same domain; only a non-finite value stays
    /// refused.
    #[test]
    fn dataset_turns_env_accepts_the_cli_flags_rust_numeric_grammar() {
        type Apply =
            fn(&str, &mut Vec<CanonicalOverlay>) -> std::result::Result<EnvAuthoredValue, EnvError>;
        for (var, apply) in [
            (
                "AIPERF_DATASET__TURNS__MEAN",
                apply_dataset_turns_mean as Apply,
            ),
            (
                "AIPERF_DATASET__TURNS__STDDEV",
                apply_dataset_turns_stddev as Apply,
            ),
        ] {
            // Collect every rejected lexeme instead of aborting on the first.
            let mut refused = Vec::new();
            for (value, expected) in [
                (".5", 0.5_f64),
                ("+1", 1.0),
                ("+0.5", 0.5),
                ("  .25  ", 0.25),
                ("+2.5", 2.5),
            ] {
                let mut ops = Vec::new();
                let authored = match apply(value, &mut ops) {
                    Ok(authored) => authored,
                    Err(error) => {
                        refused.push(format!("{var}={value:?}: parser refused: {error}"));
                        continue;
                    }
                };
                assert_eq!(authored, EnvAuthoredValue::F64(expected), "{var}={value:?}");
                assert_eq!(ops.len(), 1, "{var}={value:?}");
                let mut plan = PartialCanonicalPlan::cli_only();
                if let Err(error) = apply_config_env_values(&mut plan, &[(var, value)]) {
                    refused.push(format!("{var}={value:?}: dispatch refused: {error:#}"));
                }
            }
            assert!(
                refused.is_empty(),
                "the CLI's numeric grammar must be accepted; refused: {refused:#?}"
            );
            // The reconciled domain is still bounded by the finite rule.
            for value in ["NaN", "inf", "-inf", "abc", ""] {
                let mut plan = PartialCanonicalPlan::cli_only();
                let error = apply_config_env_values(&mut plan, &[(var, value)])
                    .expect_err("a value outside the declared domain must fail closed");
                assert!(
                    format!("{error:#}").contains(var),
                    "{var}={value:?}: {error:#}"
                );
            }
        }
    }

    /// `random_seed` is a `u64` whose CLI flag (`--random-seed`) and YAML key
    /// accept Rust's integer grammar, which includes an optional leading `+`
    /// and leading zeros (`+7`, `007`). The environment layer decoded the raw
    /// string as JSON, whose number grammar admits neither, so the environment
    /// was the one authoring surface that refused lexemes its siblings accept.
    /// The layer must accept the same domain; only a lexeme that is not an
    /// unsigned 64-bit integer stays refused.
    #[test]
    fn random_seed_env_accepts_the_cli_flags_rust_integer_grammar() {
        const VAR: &str = "AIPERF_RANDOM_SEED";
        // Collect every rejected lexeme instead of aborting on the first, so a
        // red run reports the whole grammar gap rather than only its first case.
        let mut refused = Vec::new();
        for (value, expected) in [
            ("7", 7_u64),
            ("+7", 7),
            ("007", 7),
            ("+0", 0),
            (" 42 ", 42),
            ("18446744073709551615", u64::MAX),
        ] {
            let mut ops = Vec::new();
            let authored = match apply_random_seed(value, &mut ops) {
                Ok(authored) => authored,
                Err(error) => {
                    refused.push(format!("{value:?}: parser refused: {error}"));
                    continue;
                }
            };
            assert_eq!(authored, EnvAuthoredValue::U64(expected), "{value:?}");
            assert_eq!(ops.len(), 1, "{value:?}");
            match &ops[0] {
                CanonicalOverlay::RandomSeed(seed) => {
                    assert_eq!(*seed, AuthoredValue::Explicit(Some(expected)), "{value:?}");
                }
                other => panic!("unexpected overlay for {value:?}: {other:?}"),
            }
            // The full environment dispatch accepts it too.
            let mut plan = PartialCanonicalPlan::cli_only();
            if let Err(error) = apply_config_env_values(&mut plan, &[(VAR, value)]) {
                refused.push(format!("{value:?}: dispatch refused: {error:#}"));
            }
        }
        assert!(
            refused.is_empty(),
            "the CLI's integer grammar must be accepted; refused: {refused:#?}"
        );
        // The reconciled domain is still bounded by the unsigned-integer rule.
        // `-0` is refused by the CLI flag too (`u64::from_str` rejects the
        // sign), and JSON refused it as a float, so nothing narrows.
        for value in [
            "-1",
            "-0",
            "abc",
            "",
            "7.0",
            "1e2",
            "0x10",
            "18446744073709551616",
        ] {
            let mut plan = PartialCanonicalPlan::cli_only();
            let error = apply_config_env_values(&mut plan, &[(VAR, value)])
                .expect_err("a value outside the declared domain must fail closed");
            assert!(format!("{error:#}").contains(VAR), "{value:?}: {error:#}");
        }
    }

    /// Registry-level invariant: every declared env field carries the
    /// declaration-owned typed validator its option declares, so the common
    /// environment dispatch cannot silently skip one. The list dialect records
    /// `clap` in the descriptor for an option that declares no `validate = fn`;
    /// those rows carry `None`, and every other declared row must carry
    /// `Some`. Env-only knobs have no option and therefore no validator.
    #[test]
    fn declared_env_fields_carry_their_declared_validator() {
        let inventory = crate::resolve::options::canonical_options::canonical_option_inventory();
        for field in config_env_fields() {
            let Some(option_path) = field.option_path else {
                assert!(
                    field.validate.is_none(),
                    "env-only field {} must not carry an option validator",
                    field.env_var
                );
                continue;
            };
            let descriptor = inventory
                .iter()
                .find(|descriptor| descriptor.path == option_path)
                .unwrap_or_else(|| {
                    panic!(
                        "declared env field {} names unknown option path {option_path}",
                        field.env_var
                    )
                });
            let declares_validator = descriptor.validate != "clap";
            assert_eq!(
                field.validate.is_some(),
                declares_validator,
                "{} must carry the declared validator of {option_path} (descriptor validate = {:?})",
                field.env_var,
                descriptor.validate
            );
        }
    }

    /// The declared `auto = forbidden` policy is enforced through the common
    /// environment dispatch for every registered field whose option declares
    /// it, not only for the `api_host` row that exposed the gap. Values that
    /// fail the variable's own grammar are refused by the parser; the point of
    /// this registry sweep is that no registered field accepts `auto` at all.
    #[test]
    fn every_forbidden_auto_env_field_refuses_auto() {
        let inventory = crate::resolve::options::canonical_options::canonical_option_inventory();
        let mut checked = 0;
        for field in config_env_fields() {
            let Some(option_path) = field.option_path else {
                continue;
            };
            let descriptor = inventory
                .iter()
                .find(|descriptor| descriptor.path == option_path)
                .expect("declared env field must have a descriptor");
            if descriptor.auto
                != aiperf_core::config::authoring::descriptor::CanonicalAutoPolicy::Forbidden
            {
                continue;
            }
            checked += 1;
            let mut plan = PartialCanonicalPlan::cli_only();
            assert!(
                apply_config_env_values(&mut plan, &[(field.env_var, "auto")]).is_err(),
                "{} declares `auto = forbidden` and must refuse `auto` through the environment",
                field.env_var
            );
        }
        assert!(
            checked > 0,
            "the registry must contain forbidden-auto env fields"
        );
    }

    /// `runtime.api_host` declares `auto = forbidden` through
    /// `validate = validate_api_host`. The environment dispatch runs that
    /// declaration-owned validator, so `AIPERF_API_SERVER_HOST=auto` is refused
    /// with the variable named — including the whitespace-padded spelling the
    /// parser trims to the same authored value.
    #[test]
    fn declared_validator_refuses_the_forbidden_auto_host_through_env() {
        for value in ["auto", " auto ", "\tauto\n"] {
            let mut plan = PartialCanonicalPlan::cli_only();
            let error = apply_config_env_values(&mut plan, &[("AIPERF_API_SERVER_HOST", value)])
                .expect_err("AIPERF_API_SERVER_HOST=auto must be refused");
            let chain = format!("{error:#}");
            assert!(
                chain.contains("AIPERF_API_SERVER_HOST")
                    && chain.contains("does not support `auto`"),
                "{value:?}: {chain}"
            );
        }
        // The same validator must still accept an explicit host.
        let mut plan = PartialCanonicalPlan::cli_only();
        apply_config_env_values(&mut plan, &[("AIPERF_API_SERVER_HOST", "127.0.0.1")])
            .expect("an explicit host passes the declared validator");
    }

    /// `AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD` accepts arbitrarily
    /// long positive decimal integers: `apply_osl_mismatch_max_tokens`
    /// saturates the digit string to `u64::MAX` before producing the finite
    /// `f64` overlay. The declaration-owned validator must therefore see the
    /// parser's *saturated* authored value. Re-decoding the raw string as
    /// `f64` overflows to infinity for a value beyond `f64::MAX`, and
    /// `validate_osl_mismatch_max_tokens` refuses non-finite numbers — which
    /// would fail environment configuration the parser had accepted.
    #[test]
    fn osl_mismatch_max_token_env_keeps_the_parsers_saturated_value() {
        const VAR: &str = "AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD";
        let digits = "9".repeat(400);
        assert!(
            digits
                .parse::<f64>()
                .expect("the raw digits parse")
                .is_infinite(),
            "the fixture must exceed f64::MAX, or it proves nothing"
        );
        let saturated = u64::MAX as f64;
        for value in [
            digits.clone(),
            format!("  {digits}  "),
            format!("+{digits}"),
            format!(" \t+{digits}\n"),
        ] {
            // The parser keeps its saturation semantics and reports them.
            let mut ops = Vec::new();
            apply_osl_mismatch_max_tokens(&value, &mut ops)
                .expect("the saturating integer grammar accepts the value");
            assert_eq!(ops.len(), 1, "{value:?}");
            match &ops[0] {
                CanonicalOverlay::MetricsField(MetricsOverlay::Field(
                    MetricsOp::OslMismatchMaxTokens(tokens),
                )) => assert_eq!(*tokens, Some(saturated), "{value:?}"),
                other => panic!("unexpected overlay for {value:?}: {other:?}"),
            }
            // The declaration-owned validator accepts that authored value.
            let mut plan = PartialCanonicalPlan::cli_only();
            apply_config_env_values(&mut plan, &[(VAR, &value)]).unwrap_or_else(|error| {
                panic!("{value:?} must be accepted through the environment: {error:#}")
            });
        }
    }

    /// The cap is an `f64` whose declaration-owned validator accepts any finite
    /// value `>= 1`, so `--osl-mismatch-max-tokens 1.5` and the YAML key
    /// `oslMismatchMaxTokens: 1.5` are both accepted. The environment layer was
    /// the one authoring surface that refused a fractional cap, which made a
    /// value the CLI accepts unreachable from the layer a container sets. It
    /// must accept the same domain; only a value outside `finite && >= 1` stays
    /// refused.
    #[test]
    fn osl_mismatch_max_token_env_accepts_the_cli_flags_fractional_domain() {
        const VAR: &str = "AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD";
        for (value, expected) in [
            ("1.5", 1.5_f64),
            ("1", 1.0),
            ("2.25", 2.25),
            ("+3.5", 3.5),
            ("1e3", 1000.0),
            (" 4.75 ", 4.75),
        ] {
            let mut ops = Vec::new();
            apply_osl_mismatch_max_tokens(value, &mut ops)
                .unwrap_or_else(|error| panic!("{value:?} must be accepted: {error}"));
            assert_eq!(ops.len(), 1, "{value:?}");
            match &ops[0] {
                CanonicalOverlay::MetricsField(MetricsOverlay::Field(
                    MetricsOp::OslMismatchMaxTokens(tokens),
                )) => assert_eq!(*tokens, Some(expected), "{value:?}"),
                other => panic!("unexpected overlay for {value:?}: {other:?}"),
            }
            // The declaration-owned validator accepts that authored value.
            let mut plan = PartialCanonicalPlan::cli_only();
            apply_config_env_values(&mut plan, &[(VAR, value)]).unwrap_or_else(|error| {
                panic!("{value:?} must be accepted through the environment: {error:#}")
            });
        }
        // The reconciled domain is still bounded below by the declared
        // `finite && >= 1` rule, and a non-numeric lexeme stays refused.
        for value in ["0", "0.0", "0.5", "-1", "-0.5", "NaN", "inf", "abc", ""] {
            let mut plan = PartialCanonicalPlan::cli_only();
            let error = apply_config_env_values(&mut plan, &[(VAR, value)])
                .expect_err("a value outside the declared domain must fail closed");
            assert!(format!("{error:#}").contains(VAR), "{value:?}: {error:#}");
        }
    }

    /// Presence detection for `dataset.turns.*` must recognize both the
    /// singular `benchmark.dataset` spelling used by `SYNTHETIC_DATASET_SOURCE`
    /// and the plural `benchmark.datasets` list, since Config-v2 authors
    /// either XOR (see `has_finite_dataset` in `profile.rs`).
    #[test]
    fn yaml_presence_probe_finds_turns_under_singular_and_plural_dataset_keys() {
        let singular =
            crate::resolve::options::config::yaml_value::ConfigYamlValue::parse_json_exact(
                r#"{"benchmark": {"dataset": {"turns": {"mean": 3.0}}}}"#,
            )
            .expect("parse singular fixture");
        let plural =
            crate::resolve::options::config::yaml_value::ConfigYamlValue::parse_json_exact(
                r#"{"benchmark": {"datasets": [{"turns": {"mean": 3.0}}]}}"#,
            )
            .expect("parse plural fixture");
        let mean_field = config_env_fields()
            .find(|field| field.path == "dataset.turns.mean")
            .expect("dataset.turns.mean is registered");

        assert!(probe_document_any(&singular, &mean_field.yaml_probe()).is_some());
        assert!(probe_document_any(&plural, &mean_field.yaml_probe()).is_some());
    }

    /// The presence probe reads the lossless authoring tree: a document whose
    /// records carry wide integers reports presence/absence identically
    /// (records are not registered show-env fields, and the probe's
    /// presence/non-null semantics are preserved).
    #[test]
    fn yaml_presence_probe_is_exact_over_wide_records_documents() {
        let mean_field = config_env_fields()
            .find(|field| field.path == "dataset.turns.mean")
            .expect("dataset.turns.mean is registered");
        let wide = crate::resolve::options::config::yaml_value::ConfigYamlValue::parse_json_exact(
            r#"{"benchmark": {"dataset": {"turns": {"mean": 3.0}, "records": [{"hash_ids": [18446744073709551616]}]}}}"#,
        )
        .expect("parse wide-records fixture");
        assert!(probe_document_any(&wide, &mean_field.yaml_probe()).is_some());
        for source in [
            r#"{"benchmark": {"dataset": {"records": [{"hash_ids": [18446744073709551616]}]}}}"#,
            r#"{"benchmark": {"dataset": {"turns": null}}}"#,
        ] {
            let document =
                crate::resolve::options::config::yaml_value::ConfigYamlValue::parse_json_exact(
                    source,
                )
                .expect("parse fixture");
            assert!(
                probe_document_any(&document, &mean_field.yaml_probe()).is_none(),
                "absent and explicit-null stay absent: {source}"
            );
        }
    }

    #[test]
    fn trust_env_overlay_maps_onto_endpoint_proxy_from_env() {
        let field = config_env_fields()
            .find(|field| field.env_var == "AIPERF_HTTP_TRUST_ENV")
            .expect("AIPERF_HTTP_TRUST_ENV must be a registered overlay");
        assert_eq!(field.path, "endpoint.proxy_from_env");
        assert!(
            field.host_local,
            "a submitter environment must not reconfigure a cluster run"
        );

        for (value, expected) in [
            ("true", true),
            ("1", true),
            ("on", true),
            ("false", false),
            ("0", false),
            ("off", false),
        ] {
            let mut ops = Vec::new();
            let authored = apply_endpoint_proxy_from_env(value, &mut ops)
                .unwrap_or_else(|error| panic!("{value:?} rejected: {error}"));
            assert_eq!(authored, EnvAuthoredValue::Bool(expected));
            assert_eq!(ops.len(), 1, "{value:?} must author exactly one field");
            assert!(
                matches!(
                    ops.first(),
                    Some(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
                        EndpointOp::ProxyFromEnv(AuthoredValue::Explicit(authored))
                    ))) if *authored == expected
                ),
                "{value:?} must author endpoint.proxy_from_env: {ops:?}"
            );
        }

        for value in ["", "maybe", "2"] {
            let mut ops = Vec::new();
            let error = apply_endpoint_proxy_from_env(value, &mut ops)
                .expect_err("an invalid boolean must be rejected");
            assert_eq!(error.var(), "AIPERF_HTTP_TRUST_ENV");
            assert!(ops.is_empty(), "a rejected value must author nothing");
        }
    }
}
