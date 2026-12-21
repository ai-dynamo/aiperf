// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! migrated `runtime` option — the private Clap field, the closed Config-v2
//! decoder field, the generated `RuntimeOp` field operation, the
//! descriptor inventory entry, and the common-harness descriptor test cases.
//! The `decode_surface;` header additionally registers the generated YAML
//! fragment into the Config-v2 decode-surface registry, so the
//! option-surface parity gate's decode-tree walk sees the canonical keys.
//!
//! The runtime section is dual-placed: the same
//! `ConfigRuntimeCapture` two-stage split decodes the generated fragment at
//! both the document-root `runtime` envelope and `benchmark.runtime`, and
//! the envelope-first merge keeps one `Runtime`. The canonical spelling of
//! every multi-word key stays snake_case; the camelCase alias is the
//! oracle's own authoring contract. The hand-owned
//! remainder — `workersMax` (accept-only, no canonical option) — stays on
//! the regular side of the split until its surface migrates.
//!
//! The runtime operations carry plain payloads, not `AuthoredValue<T>` —
//! `crate::resolve::options::config::env` constructs `RuntimeOp::StatsInterval` directly for
//! the `AIPERF_UI_REALTIME_METRICS_INTERVAL` env row — so this owner
//! registers `yaml_apply_authored: false` and `cli_overlay_authored: false`
//! in the macro's owner table. Defaults, validation bodies, and
//! materialization stay as the handwritten named functions below.

use aiperf_core::canonical_options;
use aiperf_core::config::model::DispatchMode;
use aiperf_core::config::model::runtime::UiType;

canonical_options! {
    owner = runtime;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

    /// Fixed worker count (contract `Runtime.workers`; `null` lets the
    /// runner auto-select). The CLI spells it `--workers-max` (alias
    /// `--max-workers`), the oracle's flag for this field.
    #[option(
        cli(
            long = "workers-max",
            help = "Maximum number of worker threads sending requests. Unset defaults to max(1, min(int(cpu_count * 0.75) - 1, 32)), where cpu_count is the CPUs the process may use after its affinity mask and cgroup CPU quota (factor and cap overridable via AIPERF_WORKER_CPU_UTILIZATION_FACTOR and AIPERF_WORKER_MAX_WORKERS_CAP); the authored or default count is then capped at the maximum profiling-phase concurrency and floored at --workers-min (or 1)",
            heading = "Advanced",
            visible_aliases = ["max-workers"],
        ),
        yaml(canonical = "workers"),
        absence = default(default_runtime_workers),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["8"],
            cli_invalid = ["bogus"],
            yaml_valid = ["8"],
            yaml_invalid = ["bogus"],
        ),
    )]
    workers: Option<u32>;

    /// Minimum worker count for adaptive worker scaling (contract
    /// `Runtime.workers_min`). YAML-only, camelCase alias `workersMin`.
    #[option(
        yaml(canonical = "workers_min"),
        absence = default(default_runtime_workers_min),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["1"],
            yaml_invalid = ["bogus"],
        ),
    )]
    workers_min: Option<u32>;

    /// Distributed (multi-process) worker group count (contract
    /// `Runtime.worker_groups`); `1` is the single-process path. The clap
    /// `long` is load-bearing: without it clap made this a POSITIONAL
    /// `[WORKER_GROUPS]`, rejecting `--worker-groups N` outright and
    /// silently swallowing a stray bare argument as the count.
    #[option(
        cli(
            long = "worker-groups",
            help = "Distributed (multi-process) worker group count; 1 is the single-process path",
            heading = "Advanced",
            validate = validate_worker_groups_cli,
        ),
        yaml(canonical = "worker_groups"),
        absence = default(default_runtime_worker_groups),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["1", "4", "1024"],
            cli_invalid = ["bogus", "0", "1025", "2048"],
            yaml_valid = ["4"],
            yaml_invalid = ["bogus"],
        ),
    )]
    worker_groups: u32;

    /// Real-time statistics interval in seconds (contract
    /// `Runtime.stats_interval`). Zero disables the per-tick log block; live
    /// snapshots retain the per-UI default cadence. The CLI flag keeps its
    /// `allow_hyphen_values` surface so negative spellings parse
    /// as the value and fail the declared validator, and its finite-range
    /// rule stays CLI-only — the YAML side is validated at the wire level
    /// (`aiperf_core::config::validate`), preserving today's asymmetry.
    /// The variable is a fallback (`CLI > YAML > env > default`), as in the
    /// oracle's `RuntimeConfig.realtime_metrics_interval`; the plan replay
    /// drops it per run when that run's YAML authors an interval.
    #[option(
        env(var = "AIPERF_UI_REALTIME_METRICS_INTERVAL", type_hint = "f64 (finite, 0..=1000 seconds; 0 retains live polling)", apply = crate::resolve::options::config::env::apply_realtime_metrics_interval, fallback),
        cli(
            long = "stats-interval",
            help = "Real-time statistics interval in seconds; 0 disables the per-tick log block",
            heading = "Telemetry",
            validate = validate_stats_interval_cli,
            allow_hyphen_values = true
        ),
        yaml(canonical = "stats_interval"),
        absence = default(default_runtime_stats_interval),
        // The materializer resolves an unauthored interval to the per-UI
        // default cadence, so omission never materializes the declared
        // canonical default (None) on the wire — the omission harness asserts
        // compile-success only.
        generated_tests(omission = "the materializer resolves an unauthored stats interval to the per-UI default cadence, so omission does not materialize the declared canonical default on the wire"),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["2.5"],
            cli_invalid = ["-1"],
            // Two distinct samples so the generated fallback test can tell
            // the authored value from the environment value.
            yaml_valid = ["2.5", "7.5"],
            yaml_invalid = ["bogus"],
        ),
    )]
    stats_interval: Option<f64>;

    /// UI mode selecting the default live-statistics cadence (contract
    /// `Runtime.ui`). The model default is `dashboard`; the CLI host downgrades
    /// an unauthored run to `none` and a CLI `--ui dashboard` to `simple` when
    /// stdout is not a TTY, and `--verbose` / `--extra-verbose` / `--vv` select
    /// `simple` (oracle `_apply_verbosity_and_ui`). The
    /// CLI flag exposes the `--ui-type` visible alias. The canonical YAML
    /// fragment decodes `ui: null` as omission, as does the endpoint subtree. The resolved model emits the effective mode, including `none`,
    /// so authored default choices survive the input-config projection.
    #[option(
        cli(
            long = "ui",
            help = "UI mode: simple (progress rows), none, or dashboard (an interactive \
                    full-screen dashboard on a TTY, falling back to simple otherwise); it also \
                    selects the live-statistics cadence. Defaults to dashboard on an \
                    interactive terminal and none when stdout is not a TTY. `none` disables \
                    live progress only — log verbosity is controlled by --log-level",
            heading = "Output",
            visible_aliases = ["ui-type"]
        ),
        yaml(
            canonical = "ui",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_lax_enum
        ),
        absence = default(default_runtime_ui),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_ui,
        // The CLI sample avoids `dashboard`: the shared CLI harness compiles
        // headless, where an authored `--ui dashboard` resolves to `simple`
        // (the terminal-dependent derivation has dedicated profile tests).
        samples(
            cli_valid = ["simple"],
            cli_invalid = ["bogus"],
            yaml_valid = ["none"],
            yaml_invalid = ["bogus"],
        ),
        converter_authors = "runtime.ui",
    )]
    ui: UiType;

    /// Admission strategy for `workers>1` scheduled execution (contract
    /// `Runtime.dispatch`); unset omits the wire field, which consumers
    /// resolve through `aiperf_core::config::model::resolve_dispatch`
    /// (`centralized` for every run). CLI and YAML both use the shared
    /// no-trim normalizer, accepting case variants of the two wire spellings
    /// and rejecting surrounding whitespace.
    #[option(
        cli(
            long = "dispatch",
            help = "Admission strategy for multi-worker scheduled execution: independent or centralized (default: centralized, one issuer routing each credit to a worker, in single-process and distributed runs)",
            heading = "Advanced",
        ),
        yaml(canonical = "dispatch"),
        absence = default(default_runtime_dispatch),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_dispatch,
        samples(
            cli_valid = ["independent", "CENTRALIZED"],
            cli_invalid = ["bogus", " Centralized "],
            yaml_valid = ["centralized"],
            // The generated YAML harness interpolates a sample as an unquoted
            // plain scalar, and YAML strips surrounding whitespace from those,
            // so a padded sample cannot be authored here. `DispatchMode`'s own
            // deserializer test covers padded rejection directly.
            yaml_invalid = ["bogus"],
        ),
    )]
    dispatch: Option<DispatchMode>;

    /// Read-only live-observation HTTP/WebSocket port (contract
    /// `Runtime.api_port`; the oracle's `--api-port` in its `SERVICE` group).
    /// Unset disables the local web surface; `0` is invalid rather than an
    /// ephemeral-port shortcut. The help text states read-only observation:
    /// the live data plane is the v2-derived projection, not the oracle
    /// runtime field's unrestricted "control" promise. The variable is a
    /// fallback (`CLI > YAML > env > default`): the oracle consults it only
    /// when the authored port is unset.
    #[option(
        env(var = "AIPERF_API_SERVER_PORT", type_hint = "u16 (1..=65535; 0 is invalid)", apply = crate::resolve::options::config::env::apply_api_port, fallback),
        cli(
            long = "api-port",
            help = "Read-only live-observation HTTP/WebSocket port for the local web surface (1-65535); unset disables the web surface",
            heading = "Service",
            validate = validate_api_port_cli,
        ),
        yaml(canonical = "api_port"),
        absence = default(default_runtime_api_port),
        // The range rule stays CLI-only, mirroring `--stats-interval`: the
        // YAML side is validated at the wire level
        // (`aiperf_core::config::validate`).
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["8080", "1", "65535"],
            cli_invalid = ["0", "65536", "bogus"],
            // Two distinct samples so the generated fallback test can tell
            // the authored value from the environment value.
            yaml_valid = ["8080", "9090"],
            yaml_invalid = ["bogus"],
        ),
    )]
    api_port: Option<u16>;

    /// Read-only live-observation bind host (contract `Runtime.api_host`; the
    /// oracle's `--api-host` in its `SERVICE` group). A host requires an
    /// effective port — explicit CLI, authored config, or
    /// `AIPERF_API_SERVER_PORT` — enforced on the resolved runtime; unset
    /// binds loopback. The variable is a fallback (`CLI > YAML > env >
    /// default`) under the oracle's string truthiness: a null or empty
    /// authored host leaves it eligible.
    #[option(
        env(var = "AIPERF_API_SERVER_HOST", type_hint = "string (requires an effective api_port)", apply = crate::resolve::options::config::env::apply_api_host, fallback),
        cli(
            long = "api-host",
            help = "Read-only live-observation bind host for the local web surface; requires an effective --api-port (or AIPERF_API_SERVER_PORT); unset binds loopback",
            heading = "Service",
            validate = validate_api_host,
        ),
        // A bind host is only effective with a port, so the harness cannot
        // author this option alone on any surface: every provenance, sweep and
        // omission test authors one leaf by itself and the resolved runtime
        // correctly refuses a host with no effective port. The CLI and YAML
        // sample surfaces stay covered through `cli_companion` and
        // `yaml_companion` below; these generated families cannot be exercised
        // without changing what they mean, so they are excluded explicitly
        // rather than weakened. The `auto` pair is excluded for a different
        // reason, recorded below.
        generated_tests(
            provenance = "a bind host is refused without an effective port, so the option cannot be authored alone",
            sweep = "a bind host is refused without an effective port, so the option cannot be authored alone",
            omission = "a bind host is refused without an effective port, so the option cannot be authored alone",
        ),
        yaml(canonical = "api_host"),
        absence = default(default_runtime_api_host),
        validate = validate_api_host,
        auto = forbidden,
        samples(
            cli_valid = ["127.0.0.1", "0.0.0.0"],
            // A host is only effective with a port, so every valid sample is
            // authored beside one. The companion is a CLI sample rather than a
            // clap `requires`: the effective port may equally come from
            // authored config or `AIPERF_API_SERVER_PORT`, which clap cannot
            // see, so a `requires` would refuse a legitimate invocation.
            cli_companion = ["--api-port", "8080"],
            cli_invalid = ["auto"],
            yaml_valid = ["127.0.0.1", "example.internal"],
            // The YAML counterpart of `cli_companion`: every authored body
            // carries the port the host needs to be effective.
            yaml_companion = [("api_port", "8080")],
            yaml_invalid = ["42", "auto"],
        ),
    )]
    api_host: Option<String>;

    /// Controller-owned prepared-corpus delivery over plain, unauthenticated
    /// HTTP on the run hub. Outside Kubernetes, omission preserves ordinary
    /// authored-source loading. Kubernetes scheduled/WEKA native-transport jobs
    /// automatically supply the controller URL and bind when this key is unset;
    /// literal YAML null disables that automatic delivery. An authored URL is
    /// preserved; non-loopback/DNS authorities require an explicit compatible
    /// `AIPERF_DISTRIBUTED_HUB_HTTP_BIND`, and IPv6 an explicit IPv6 bind. No
    /// bind is generated for an authored URL. The URL
    /// requires an explicit port and `/dataset` path; the bind must match its port
    /// and address family. Incompatible pairs fail controller admission. Anyone
    /// who can reach the listener can read corpus bytes; no authentication is added.
    #[option(
        yaml(canonical = "prepared_corpus_base_url"),
        absence = default(default_runtime_prepared_corpus_base_url),
        validate = validate_prepared_corpus_base_url,
        auto = forbidden,
        generated_tests(sweep = "the URL's path separators cannot form a safe sweep artifact-directory label"),
        samples(
            yaml_valid = ["http://controller:9700/dataset"],
            yaml_invalid = ["42", "https://controller:9700/dataset", "http://controller/dataset", "http://controller:9700/other"],
        ),
    )]
    prepared_corpus_base_url: Option<String>;
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the runtime owner's canonical option declarations.
///
/// Drives the two-stage decode split at both `runtime` placements
/// (`ConfigRuntimeCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    RUNTIME_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `runtime` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(RUNTIME_CANONICAL_OPTIONS)
}

/// Canonical default owner for the fixed worker count: unset (the runner
/// auto-selects). Must match the resolved model's `Default`
/// (`aiperf_core::config::model::runtime`). Referenced only by the generated
/// omission tests; the descriptor stores the policy name and the generated
/// apply assigns only on `Some`, so the resolved model owns omission.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_workers() -> Option<u32> {
    None
}

/// Canonical default owner for the adaptive-scaling minimum worker count:
/// unset. Must match the resolved model's `Default`. Referenced only by the
/// generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_workers_min() -> Option<u32> {
    None
}

/// Canonical default owner for the worker group count: the single-process
/// path. Must match the resolved model's `Default` (`default_worker_groups`
/// in `aiperf_core::config::model::runtime`). Referenced only by the generated
/// omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_worker_groups() -> u32 {
    1
}

/// Canonical default owner for the real-time statistics interval: unset (the
/// per-UI default cadence applies). Must match the resolved model's
/// `Default`. Referenced only by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_stats_interval() -> Option<f64> {
    None
}

/// Canonical default owner for the UI mode: `dashboard`, the oracle's
/// `ServiceDefaults.UI_TYPE` (`config/runtime.py`). The CLI host applies the
/// converter's TTY downgrade over this default. Must match the resolved
/// model's `Default` (`aiperf_core::config::model::runtime`).
/// Referenced only by the generated omission tests; the generated apply
/// assigns only on `Some`, so the resolved model owns omission.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_ui() -> UiType {
    UiType::Dashboard
}

/// Canonical default owner for the admission strategy: unset (consumers
/// resolve omission through `aiperf_core::config::model::resolve_dispatch`). Must match the resolved model's
/// `Default`. Referenced only by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_dispatch() -> Option<DispatchMode> {
    None
}

/// Canonical default owner for the API bind port: unset (the local web
/// surface is disabled). Must match the resolved model's `Default`
/// (`aiperf_core::config::model::runtime`). Referenced only by the generated
/// omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_api_port() -> Option<u16> {
    None
}

/// Canonical default owner for the API bind host: unset (loopback applies).
/// Must match the resolved model's `Default`. Referenced only by the
/// generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_api_host() -> Option<String> {
    None
}

/// Canonical omission leaves corpus delivery disabled and absent on the wire.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_runtime_prepared_corpus_base_url() -> Option<String> {
    None
}

/// Use the wire owner's authority grammar on the public authoring surface.
fn validate_prepared_corpus_base_url(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(url) = value {
        aiperf_core::config::model::runtime::prepared_corpus_authority(url)?;
    }
    Ok(())
}

/// One `--ui` mode this binary implements.
pub struct UiModeDescriptor {
    /// Canonical `--ui` spelling, also the `aiperf plugins ui` plugin id.
    pub id: &'static str,
    /// The mode the `--ui` value parser resolves this spelling to.
    pub mode: UiType,
    /// What the mode renders.
    pub description: &'static str,
}

/// Every `--ui` mode this binary implements, in the order `--ui`'s rejection
/// message names them. `parse_ui` resolves spellings through this table and
/// `aiperf plugins ui` lists exactly these rows, so a listed mode and an
/// executable mode are the same set by construction.
pub const UI_MODES: &[UiModeDescriptor] = &[
    UiModeDescriptor {
        id: "simple",
        mode: UiType::Simple,
        description: "Progress rows",
    },
    UiModeDescriptor {
        id: "none",
        mode: UiType::None,
        description: "No live progress output",
    },
    UiModeDescriptor {
        id: "dashboard",
        mode: UiType::Dashboard,
        description: "Interactive full-screen dashboard on a TTY, falling back to simple otherwise",
    },
];

/// Canonical value parser for `--ui`: the hand-written `ProfileArgs` ensure
/// verbatim, naming the flag. The YAML side decodes `UiType` through serde
/// directly (snake_case spellings only), so this table lookup reproduces the
/// CLI grammar on both surfaces.
fn parse_ui(value: &str) -> anyhow::Result<UiType> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`).
    let normalized = aiperf_core::registry::registry_id::normalize_ident(value);
    match UI_MODES.iter().find(|mode| mode.id == normalized) {
        Some(mode) => Ok(mode.mode),
        None => anyhow::bail!(
            "--ui must be one of: {}",
            UI_MODES
                .iter()
                .map(|mode| mode.id)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Canonical value parser for `--dispatch`, using the same no-trim normalization
/// as `DispatchMode`'s wire deserializer so both authoring surfaces accept the
/// same case variants and reject padded input. The rejection names the flag.
fn parse_dispatch(value: &str) -> anyhow::Result<DispatchMode> {
    match aiperf_core::registry::registry_id::normalize_ident(value).as_str() {
        "independent" => Ok(DispatchMode::Independent),
        "centralized" => Ok(DispatchMode::Centralized),
        _ => anyhow::bail!("--dispatch must be one of: independent, centralized"),
    }
}

/// Classify an argv-only topology refusal as usage, using the same policy
/// bound as Config-v2 validation and the distributed launchers.
fn validate_worker_groups_cli(value: &u32) -> anyhow::Result<()> {
    let bound = aiperf_core::config::model::MAX_WORKER_GROUPS;
    anyhow::ensure!(
        *value >= 1,
        "--worker-groups must be >= 1 (got {value}); 1 is the single-process path"
    );
    anyhow::ensure!(
        *value <= bound,
        "--worker-groups must be <= {bound} (got {value}); {bound} is the largest \
         worker-group topology AIPerf supports, so a larger count would be clamped to it"
    );
    Ok(())
}

/// CLI-side validator for the real-time statistics interval: the hand-written
/// `ProfileArgs` ensure verbatim, naming the flag. The YAML side declares no
/// canonical validator — wire-level validation owns the range there.
fn validate_stats_interval_cli(value: &Option<f64>) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_none_or(|seconds| seconds.is_finite() && (0.0..=1000.0).contains(&seconds)),
        "--stats-interval must be a finite number from 0 to 1000 seconds"
    );
    Ok(())
}

/// CLI-side validator for the API bind port: clap's `u16` parser already
/// rejects non-numeric and out-of-range spellings, so this only refuses the
/// in-range but meaningless `0` (not an ephemeral-port shortcut).
fn validate_api_port_cli(value: &Option<u16>) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_none_or(|port| port != 0),
        "--api-port must be a port from 1 to 65535; 0 is not an ephemeral-port shortcut"
    );
    Ok(())
}

/// Enforce the declared no-auto policy on a string whose type accepts any token.
fn validate_api_host(value: &Option<String>) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.as_deref() != Some("auto"),
        "--api-host/runtime.api_host does not support `auto`; set an explicit host"
    );
    Ok(())
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{UI_MODES, UiType, parse_ui, validate_worker_groups_cli};

    #[test]
    fn worker_groups_cli_pins_supported_topology_boundaries() {
        let bound = aiperf_core::config::model::MAX_WORKER_GROUPS;
        assert_eq!(bound, 1024, "the shipped topology policy is 1024 groups");
        for value in [1, bound] {
            validate_worker_groups_cli(&value).unwrap();
        }
        for (value, fragment) in [(0, ">= 1"), (bound + 1, "<= 1024"), (2048, "<= 1024")] {
            let error = validate_worker_groups_cli(&value).unwrap_err().to_string();
            assert!(error.contains("--worker-groups"), "{error}");
            assert!(error.contains(fragment), "{error}");
        }
    }

    /// The `aiperf plugins ui` listing projects [`UI_MODES`] and the `--ui`
    /// parser resolves through the same table, so the catalog must name
    /// exactly the spellings `--ui` accepts and cover every `UiType` variant:
    /// a listed mode that the parser rejects would advertise an unimplemented
    /// mode, and an accepted mode missing from the catalog would be
    /// unreachable through the introspection command.
    #[test]
    fn ui_mode_catalog_matches_the_value_parser() {
        for mode in UI_MODES {
            assert_eq!(
                parse_ui(mode.id).ok(),
                Some(mode.mode),
                "{} must parse to its declared mode",
                mode.id
            );
        }

        // Every variant is reachable from the catalog, so no implemented mode
        // is missing from the listing. This array is the closed set of
        // variants: a new one has to be added here (and to `UI_MODES`) by
        // hand, which the test then checks.
        for mode in [UiType::Simple, UiType::None, UiType::Dashboard] {
            assert!(
                UI_MODES.iter().any(|descriptor| descriptor.mode == mode),
                "{mode:?} is implemented but not listed"
            );
        }

        let message = parse_ui("bogus").unwrap_err().to_string();
        let listed = message
            .strip_prefix("--ui must be one of: ")
            .expect("the parser names its accepted modes");
        assert_eq!(
            listed.split(", ").collect::<Vec<_>>(),
            UI_MODES.iter().map(|mode| mode.id).collect::<Vec<_>>()
        );
    }
}
