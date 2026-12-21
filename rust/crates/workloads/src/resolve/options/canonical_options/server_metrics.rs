// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-metrics canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! canonical `benchmark.server_metrics` key — the closed Config-v2 decoder
//! fragment, the generated Clap fragment, the descriptor inventory entry, and
//! the common-harness descriptor test cases. The `decode_surface;` header
//! registers the generated fragment into the Config-v2 decode-surface
//! registry so the option-surface parity gate's decode-tree walk sees the
//! canonical keys. The section also carries hand-owned keys (the
//! `enabled` toggle, hand-owned with its detection arm runtime-ready and
//! no authoring surface, and the `discovery` policy section), so
//! `benchmark.server_metrics` routes
//! through the two-stage `ConfigServerMetricsCapture` decode in
//! `crate::resolve::options::profile`, mirroring the endpoint owner.
//!
//! Both migrated leaves are plain `Vec<String>` declarations: the resolved
//! `ServerMetricsConfig.urls`/`.formats` fields are plain vectors, and the
//! verbatim apply (`yaml_apply_authored: false`) requires the declared type
//! to match the resolved field, so neither can be declared
//! `Option<Vec<String>>`. A plain-`Vec` declaration needs no `omission_body`
//! override here: `run.cfg.server_metrics` always materializes on the wire
//! (unlike the absentable export sections), so the generated omission test's
//! empty body still reads the declared default off the wire. The CLI flags
//! accept any string (there is no URL- or format-name validation), so
//! `auto = literal`: a CLI `auto` element parses as an ordinary string and
//! the rejection test a `forbidden` policy generates would not fail.
//!
//! The hand-owned `--no-server-metrics` switch and the `--server-metrics`
//! enable-implication (`--server-metrics` turns the collector on even when
//! detection would leave it off) stay in `crate::resolve::options::profile`: the switch
//! authors no value token (a valueless flag cannot spell `auto`; its
//! detection arm is runtime-ready with no authoring surface) and the
//! implication is a cross-field policy, neither of which is a mechanical
//! per-leaf projection. The
//! `--no-server-metrics`/`--server-metrics` conflict ensure likewise stays
//! hand-written.

use aiperf_core::canonical_options;
use aiperf_core::config::authoring::value::AuthoredValue;

canonical_options! {
    owner = server_metrics;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

    /// Explicit server-metrics scrape URLs (wire `ServerMetricsConfig.urls`,
    /// authored as `urls`). The CLI surface `--server-metrics` collects one
    /// or more space-separated URLs per occurrence (`num_args = 1..`), the
    /// hand-written surface's exact cardinality. A plain `Vec<String>` on
    /// both surfaces; the hand-written `--server-metrics` enable-implication
    /// (authoring URLs turns the collector on) stays at the merge.
    #[option(
        cli(
            long = "server-metrics",
            help = "Enable server-metrics collection and scrape these URLs",
            heading = "Telemetry",
            num_args = 1..
        ),
        yaml(canonical = "urls"),
        absence = default(default_urls),
        validate = accept_any_authored_value,
        auto = literal,
        // A list-valued sweep coordinate stringifies into the artifact
        // directory label (`server_metrics.urls=["http://localhost:9091"]`),
        // which the static sweep's safe-path-component validation rejects for
        // URL values (the `/` characters split the component): the sweep
        // grammar has no safe spelling for this option today.
        generated_tests(sweep = "a list-valued coordinate's artifact-directory label carries the URL's path separators and fails the sweep's safe-path validation; no safe sweep spelling exists for this option"),
        samples(
            cli_valid = ["http://localhost:9090"],
            cli_invalid = ["--no-server-metrics"],
            yaml_valid = ["[\"http://localhost:9091\"]"],
            yaml_invalid = ["42"],
        ),
        converter_authors = "server_metrics.urls",
    )]
    urls: Vec<String>;

    /// Server-metrics output formats (wire `ServerMetricsConfig.formats`,
    /// authored as `formats`). The CLI surface `--server-metrics-formats`
    /// collects one or more values per occurrence (`num_args = 1..`) and
    /// splits each on a comma delimiter, the hand-written surface's exact
    /// grammar. A plain `Vec<String>` on both surfaces; absence materializes
    /// the resolved default (`["json", "csv"]`; `jsonl` is a native opt-in).
    #[option(
        cli(
            long = "server-metrics-formats",
            help = "Server-metrics output formats (space- or comma-separated)",
            heading = "Telemetry",
            num_args = 1..,
            value_delimiter = ','
        ),
        yaml(canonical = "formats"),
        absence = default(default_formats),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            // `jsonl` is a distinct valid format, so the routing proof has a
            // sample that differs from the resolved default (`json,csv`);
            // without it every sample would equal the base and the proof
            // could not detect a silently dropped flag.
            cli_valid = ["json,csv", "jsonl"],
            cli_invalid = ["--no-server-metrics"],
            yaml_valid = ["[\"json\"]"],
            yaml_invalid = ["42"],
        ),
        converter_authors = "server_metrics.formats",
    )]
    formats: Vec<String>;

    /// Server-metrics disable switch (`--no-server-metrics`, projecting the
    /// `ServerMetricsEnabled` operation). Pack-on-switch like
    /// `--no-gpu-telemetry`: the pack authors `Explicit(false)`. Declared
    /// last so it folds after the URL-driven enablement; its mutex with
    /// `--server-metrics` stays the hand ensure with its verbatim message.
    #[option(
        cli(
            long = "no-server-metrics",
            help = "Disable server metrics collection entirely",
            heading = "Telemetry",
            shape = "switch",
            variant = Enabled,
            pack = pack_no_server_metrics,
        ),
        wire = derived,
        absence = default(default_server_metrics_enabled),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
        converter_authors = "server_metrics.enabled",
    )]
    no_server_metrics: bool;
}

/// Pack for `--no-server-metrics`: the switch authors the explicit disable.
fn pack_no_server_metrics(_: bool) -> AuthoredValue<bool> {
    AuthoredValue::Explicit(false)
}

/// Canonical default owner for the server-metrics collector switch: on (the
/// collector runs unless disabled). Referenced only by the generated
/// omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_server_metrics_enabled() -> bool {
    true
}

/// Canonical default owner for the server-metrics scrape URLs: no explicit
/// URLs. Must equal the resolved model's default for `urls` (the empty list,
/// cross-referenced on the field in
/// `aiperf_core::config::model::telemetry`). Referenced only by the generated
/// omission test — the materialized default owns the value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_urls() -> Vec<String> {
    Vec::new()
}

/// Canonical default owner for the server-metrics output formats. Must equal
/// the resolved model's default for `formats` (`["json", "csv"]` — the native
/// `jsonl` writer is an explicit opt-in, cross-referenced on the field in
/// `aiperf_core::config::model::telemetry`). Referenced only by the generated
/// omission test — the materialized default owns the value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_formats() -> Vec<String> {
    vec!["json".to_string(), "csv".to_string()]
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the server-metrics owner's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.server_metrics`
/// boundary (`ConfigServerMetricsCapture::decode` in `crate::resolve::options::profile`): keyed
/// off the descriptor inventory, so it can never drift from the generated
/// fragment's serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    SERVER_METRICS_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.serverMetrics` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(SERVER_METRICS_CANONICAL_OPTIONS)
}
