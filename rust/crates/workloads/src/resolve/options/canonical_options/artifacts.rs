// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Artifacts canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! migratable `benchmark.artifacts` option — the private Clap field, the
//! closed Config-v2 decoder field, the typed `ArtifactsOverlay` constructor,
//! the descriptor inventory entry, and the common-harness descriptor test
//! cases. The `decode_surface;` header additionally registers the generated
//! YAML fragment into the Config-v2 decode-surface registry, so the
//! option-surface parity gate's decode-tree walk sees the canonical keys.
//!
//! Unlike `benchmark.metrics` (every key canonical, a plain nested field on
//! `ConfigBenchmark`), `benchmark.artifacts` still owns hand-written keys —
//! `raw` and `exportOutputsJson` (the deferred options), and
//! `profile_contract` / `profileContract` (the profile artifact contract,
//! whose explicit-`null` rejection the generated fragment's null-as-omission
//! decode cannot express; only its CLI flag is declared below) — so the
//! generated fragment cannot replace `ConfigArtifacts`. The section decodes two-stage
//! through
//! [`crate::resolve::options::profile::ConfigArtifactsCapture`], exactly like
//! `benchmark.endpoint`: the capture admits the section raw, splits the
//! canonical keys off keyed off this module's descriptor inventory
//! ([`is_canonical_yaml_key`]), and decodes the regular side first so a
//! structural authoring error takes precedence over a canonical option error.
//!
//! `exportOutputsJson` is deliberately NOT a canonical option and stays
//! hand-written on both surfaces: the resolved `Artifacts` wire field is the
//! derived `outputs_path: Option<String>` string (computed from the authored
//! bool with an `outputs_explicit` interplay against `exportLevel = raw` and
//! `profileExportPrefix`), not a plain `export_outputs_json: bool`. The
//! macro's `yaml_apply_authored: false` owner path applies the decoded value
//! verbatim (`resolved.field = value.clone()`), and its wire-key projection is
//! the declared field ident — it has no custom-apply or wire-key-override
//! capability — so no honest declaration reproduces the hand-written
//! derivation. The leaf is parked pending a macro custom-apply capability.
//!
//! `raw` is parked under the same structural reason, compounded: the
//! resolved `Artifacts` wire carries no plain `raw` bool — the leaf's
//! projection is the derived `raw_path` plus its `outputs_path` contribution
//! gated on the `outputs_explicit` marker (`outputs_path =
//! export_outputs_json.unwrap_or(raw)` in `config_artifacts`) — and that
//! derivation is entangled with the still-hand `exportOutputsJson` leaf: an
//! authored `raw: true` enables `outputs_path` exactly when
//! `exportOutputsJson` is unauthored on either surface, and an authored
//! `exportOutputsJson` overrides the `raw` contribution. The two migrate as
//! one unit when `exportOutputsJson` migrates.
//!
//! `trace` and `show_trace_timing` migrate as a fold pair: two CLI switches
//! (`--export-http-trace`, `--show-trace-timing`) and two YAML keys
//! (`trace`, `show_trace_timing` / `showTraceTiming`) fold through
//! [`fold_trace_flags`] to the one wire bool `Artifacts.trace`. The
//! secondary keeps its clap field, fragment field, descriptor, and generated
//! tests but emits no overlay or apply segment of its own; the primary's
//! segments run the fold, and neither-authored stores nothing —
//! indistinguishable from the hand-written `trace || show_trace_timing`
//! assignment under the plain-`bool` wire default.
//!
//! `export_level` and `profile_export_prefix` migrate as operation leaves:
//! both declare `apply = manual` + `wire = derived`, so the YAML halves keep
//! their hand-written pushes at the hand-written order's positions (reading the
//! decoded fragment fields, with the verbatim closed-set and prefix-stem
//! ensures), while the CLI halves are generated — `ExportLevel(String)`
//! with the declared closed-set validator, and
//! `ProfileExportPrefix(String, &'static str)` through the `label = true`
//! carriage emitting `"--profile-export-prefix"` so
//! `normalize_profile_export_prefix` errors name the authoring knob.
//!
//! `dir` and `slice_duration` migrate as YAML-only operation leaves whose
//! wire targets live outside the artifacts section: `dir` authors the
//! run-level `run.artifact_dir` provenance field (its CLI sibling
//! `--artifact-dir` is the root owner's separate declaration — the
//! registry's `benchmark.artifacts.dir` row stays two unmerged leaves), and
//! `slice_duration` / `sliceDuration` feeds the metrics section's
//! `slice_duration_seconds` through the hand fold's `ConfigDuration`
//! positivity rule (the "Config-v2 artifacts.sliceDuration" message prefix
//! preserved), which the metrics owner's `--slice-duration` CLI overlay
//! still overrides.
//!
//! The artifacts overlay operations carry plain payloads, not
//! `AuthoredValue<T>`: the generated `ArtifactsOp` assigns each value
//! directly, as do the remaining hand-written `ArtifactsOverlay` arms, so this owner
//! registers `yaml_apply_authored: false` and `cli_overlay_authored: false`
//! in the macro's owner table. The resolved `Artifacts.plot_required` and
//! `Artifacts.auto_plot` are plain `bool` fields written directly by both
//! surfaces. Defaults, validation bodies, and materialization stay as the
//! handwritten named functions below.

use aiperf_core::canonical_options;

canonical_options! {
    owner = artifacts;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

    /// Per-request outputs JSON (wire `Artifacts.outputs_path`). A CLI-only
    /// option whose `OutputsJson` operation also marks the choice explicit
    /// against a later export level; its negation authors `false`.
    #[option(
        cli(
            long = "export-outputs-json",
            help = "Export per-request model outputs to the run's outputs JSON file",
            heading = "Output",
            shape = "switch",
            negation = "no-export-outputs-json",
            variant = OutputsJson,
        ),
        wire = derived,
        absence = default(default_export_outputs_json),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    export_outputs_json: bool;

    /// Make an auto-plot failure determine the profile exit status (wire
    /// `Artifacts.plot_required`). Spelled `plot_required` canonically with
    /// the camelCase alias `plotRequired`; the CLI flag is a valueless
    /// switch. Absent selects the native default (`false`: an auto-plot
    /// failure is logged, not fatal).
    #[option(
        cli(
            long = "plot-required",
            help = "Make an auto-plot failure determine the profile exit status",
            heading = "Output",
            shape = "switch"
        ),
        yaml(canonical = "plot_required"),
        absence = default(default_plot_required),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
        converter_authors = "artifacts.plot_required",
    )]
    plot_required: bool;

    /// Invoke the supported `aiperf plot` utility after a successful profile
    /// (wire `Artifacts.auto_plot`). The CLI affirm flag is `--auto-plot`, an
    /// optional-value bool (`--auto-plot false` survives), with the
    /// `--no-auto-plot` negation; the migration moves the hand-written
    /// affirm/negation pair onto the generated clap surface. Spelled
    /// `auto_plot` canonically with the camelCase alias `autoPlot`. The
    /// canonical fragment decodes the leaf as optional and applies it only
    /// when authored. Omission is behavior-identical to base: the recipe
    /// `auto_plot` fallback rode the CLI `ArtifactsOp::AutoPlot` overlay applied after
    /// the config base in `materialize_artifacts` on both the hand-written
    /// and the canonical merge. The resolved `Artifacts.auto_plot` stays a
    /// plain `bool` written by both surfaces; an explicit YAML `null` now
    /// decodes as omission.
    #[option(
        cli(
            long = "auto-plot",
            help = "Invoke the supported aiperf plot utility after a successful profile",
            heading = "Output",
            shape = "optional_value",
            negation = "no-auto-plot"
        ),
        yaml(canonical = "auto_plot"),
        absence = default(default_artifacts_auto_plot),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["true", "false"],
            cli_invalid = ["bogus"],
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
        converter_authors = "artifacts.auto_plot",
    )]
    auto_plot: bool;

    /// Export the raw HTTP trace (wire `Artifacts.trace`, authored as
    /// `trace`). Folds with `show_trace_timing` through [`fold_trace_flags`]:
    /// either flag or key enables the one trace export. The CLI flag is a
    /// valueless switch. Absent stores nothing, leaving the resolved default
    /// (`false`).
    #[option(
        cli(long = "export-http-trace", help = "Export the raw HTTP request/response trace for the run", heading = "Output", shape = "switch"),
        yaml(canonical = "trace"),
        absence = default(default_trace),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    trace: bool;

    /// Present the computed HTTP timing metrics on the console. This flag also
    /// enables the raw trace export: it folds into `trace` on both surfaces and
    /// `fold_trace_flags` ORs the pair, so the timing presentation implies the
    /// trace export and the secondary emits no overlay or apply segment of its
    /// own. Spelled `show_trace_timing` canonically with the camelCase alias
    /// `showTraceTiming`; the CLI flag is a valueless switch.
    #[option(
        cli(
            long = "show-trace-timing",
            help = "Native summaries always retain computed HTTP timing metrics. This flag requests their console presentation; it also enables the raw trace export, because the timing presentation folds into `trace`.",
            heading = "Output",
            shape = "switch"
        ),
        yaml(canonical = "show_trace_timing"),
        absence = default(default_show_trace_timing),
        validate = accept_any_authored_value,
        auto = forbidden,
        fold_into = (trace, fold_trace_flags),
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    show_trace_timing: bool;

    /// Export depth (which export files to write): `summary`, `records`, or
    /// `raw`. An operation leaf: the YAML half decodes and validates only
    /// (`apply = manual`) and the hand-written consumption pushes the
    /// config-sourced overlay at its hand-written position with the verbatim
    /// closed-set ensure; the CLI half is generated with the declared
    /// closed-set validator (the hand-written `--export-level` message
    /// preserved verbatim). Carries no direct wire field (`wire = derived`):
    /// the level drives the derived export file names.
    #[option(
        cli(
            long = "export-level",
            help = "Which output files to generate: `summary` (aggregate metrics only), `records` (adds per-request metrics), or `raw` (adds raw request/response data)",
            heading = "Output",
            validate = validate_export_level_cli,
            visible_aliases = ["profile-export-level"],
        ),
        yaml(canonical = "export_level", apply = manual),
        wire = derived,
        absence = default(default_export_level),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["records"],
            cli_invalid = ["bogus"],
            yaml_valid = ["\"summary\""],
            yaml_invalid = ["42"],
        ),
    )]
    export_level: String;

    /// Export file-name prefix (canonical YAML key `prefix`): renames the
    /// summary, timeslice, GPU-telemetry, and server-metrics exports. An
    /// operation leaf like `export_level` (`apply = manual` + `wire =
    /// derived`); the CLI overlay carries its authoring flag spelling
    /// (`label = true`, emitting `"--profile-export-prefix"`) so
    /// `normalize_profile_export_prefix` errors name the authoring knob. The
    /// declaration field name (not the YAML key) names the overlay variant.
    #[option(
        cli(
            long = "profile-export-prefix",
            help = "Base filename for all exported files (for example `foo.csv`, `foo.jsonl`); an empty value authors the literal stem `.` (files like `..jsonl`)",
            heading = "Output",
            label = true,
            visible_aliases = ["profile-export-file"],
        ),
        yaml(canonical = "prefix", apply = manual),
        wire = "artifacts.export_stem",
        absence = default(default_profile_export_prefix),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["custom"],
            cli_invalid = [],
            yaml_valid = ["\"custom\""],
            yaml_invalid = ["42"],
        ),
    )]
    profile_export_prefix: String;

    /// Records export selection (contract `ArtifactsConfig.records`):
    /// `false` disables the records export, `true` selects the default JSONL
    /// records, and a format list selects from `jsonl`, `csv`, `parquet`. A
    /// manual operation leaf (`apply = manual` + `wire = derived`)
    /// carrying the external authoring union
    /// [`crate::resolve::options::config::shapes::ConfigRecords`]: the fragment decodes the
    /// bool-or-format-list union and the hand fold in `profile.rs` keeps the
    /// multi-path store (clearing `records_path` first, then the per-format
    /// dispatch) with both verbatim messages. `auto = literal` like every
    /// untagged decode: the union's rejection cannot echo an authored
    /// `auto`, so the policy-forbids-auto generated test cannot pin it.
    #[option(
        yaml(canonical = "records", apply = manual),
        wire = derived,
        absence = default(default_records),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["true", "false", "[jsonl, csv]"],
            yaml_invalid = ["1", "[]", "[bogus]"],
        ),
    )]
    records: crate::resolve::options::config::shapes::ConfigRecords;

    /// aiperf-v1 summary JSON gate (contract `ArtifactsConfig.summary`):
    /// accepts only `[json]` or `false`; the CSV summary is emitted
    /// regardless. A manual operation leaf like `records`, carrying
    /// [`crate::resolve::options::config::shapes::ConfigSummary`]: the `summary: true` rejection
    /// and the empty-list and non-json messages stay hand-written in the
    /// fold (`ConfigSummary::summary_json_enabled`), which the generated
    /// invalid-sample tests reach through the full-profile compile.
    #[option(
        yaml(canonical = "summary", apply = manual),
        wire = derived,
        absence = default(default_summary),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["false", "[json]"],
            yaml_invalid = ["true", "[]", "[csv]"],
        ),
    )]
    summary: crate::resolve::options::config::shapes::ConfigSummary;

    /// Extra user files rendered into the artifact directory (contract
    /// `ArtifactsConfig.userFiles`). A manual operation leaf like
    /// `records`, carrying `Vec<`[`crate::resolve::options::config::shapes::ConfigUserFile`]`>`: the
    /// element struct stays hand-owned (its required `path`, optional
    /// `format`, and the sanctioned Jinja `content` open bag are
    /// undisturbed, and its `ConfigDecodeKeys` derive keeps the per-entry
    /// decode-tree enumeration), and the per-entry validation
    /// (`validate_user_file_path`, `resolve_user_file_format`) stays in the
    /// hand fold.
    #[option(
        yaml(canonical = "user_files", apply = manual),
        wire = derived,
        absence = default(default_user_files),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["[{path: gate.txt, content: hi}]"],
            yaml_invalid = ["1", "[{content: hi}]"],
        ),
    )]
    user_files: Vec<crate::resolve::options::config::shapes::ConfigUserFile>;

    /// Run artifact output root, authored as `dir` under
    /// `benchmark.artifacts` (no alias). An operation leaf (`apply = manual`
    /// + `wire = derived`): the key's wire target is the run-level
    /// `run.artifact_dir` provenance field, not the artifacts section, so the
    /// hand fold in `crate::resolve::options::profile` keeps the
    /// `AuthoredValue::Explicit` store. The `--artifact-dir` CLI flag is a
    /// DIFFERENT leaf (the root owner's `artifact_dir` declaration): the two
    /// surfaces of the registry's `benchmark.artifacts.dir` row deliberately
    /// stay unmerged. `auto = literal` like every untyped path: an authored
    /// `auto` is an ordinary relative directory name.
    #[option(
        yaml(canonical = "dir", apply = manual),
        wire = derived,
        absence = default(default_artifacts_dir),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["\"/tmp/artifacts\""],
            yaml_invalid = ["42"],
        ),
    )]
    dir: std::path::PathBuf;

    /// Metrics time-slicing window, authored as `slice_duration` with the
    /// camelCase alias `sliceDuration`. An operation leaf (`apply = manual`
    /// + `wire = derived`): the value decodes as the hand-owned
    /// [`crate::resolve::options::canonical_options::phase::ConfigDuration`] union (bare seconds or a duration
    /// literal), the positivity rule keeps its verbatim "Config-v2
    /// artifacts.sliceDuration" message prefix in the hand fold, and the
    /// wire target is the metrics section's `slice_duration_seconds` — the
    /// same typed field the metrics owner's `--slice-duration` CLI leaf
    /// feeds — not the artifacts section. `auto = literal` like every
    /// untagged decode: the union's rejection cannot echo an authored
    /// `auto`, so the policy-forbids-auto generated test cannot pin it.
    #[option(
        yaml(canonical = "slice_duration", apply = manual),
        wire = "metrics.slice_duration_seconds",
        absence = default(default_slice_duration),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["30", "\"30s\""],
            yaml_invalid = ["true"],
        ),
    )]
    slice_duration: crate::resolve::options::canonical_options::phase::ConfigDuration;

    /// Explicitly selected profile artifact contract (resolved wire field
    /// `Artifacts.profile_contract`): `native` (the default) or
    /// `agentx-1.0.12`. A CLI-only canonical declaration: the Config-v2 leaf
    /// stays hand-written on `ConfigArtifacts` because the contract rejects
    /// an explicit YAML `null`, which the generated fragment's
    /// null-as-omission decode cannot express. Both surfaces fold into the hand-owned
    /// `ProfileContract` overlay carrying the authoring label (`label =
    /// true`, emitting `"--profile-artifact-contract"`) so the closed-set
    /// rejection names the knob the user set — the `profile_export_prefix`
    /// carriage. `wire = derived` like `export_outputs_json`: the hand
    /// overlay arm assigns the resolved field, and absence stores nothing —
    /// the resolved model's `None` preserves the prior wire bytes (the CLI
    /// never populates a default `native`).
    #[option(
        cli(
            long = "profile-artifact-contract",
            help = "Profile artifact contract: `native` (the default) or `agentx-1.0.12`",
            heading = "Output",
            label = true,
            validate = validate_profile_contract_cli,
        ),
        wire = derived,
        absence = default(default_profile_contract),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["native"],
            cli_invalid = ["bogus"],
        ),
    )]
    profile_contract: String;
}

/// Canonical default owner for the auto-plot failure gate: absent, so an
/// auto-plot failure is logged rather than deciding the profile exit status.
/// Must equal the resolved model's serde default for `plot_required` (the
/// derived `Default` on `Artifacts`, cross-referenced on the field in
/// `aiperf_core::config::model::artifacts`).
pub(crate) fn default_plot_required() -> bool {
    false
}

/// Canonical default owner for auto-plot invocation: absent (`false`; the
/// generated apply assigns only on `Some`, so an omitted CLI/YAML surface
/// leaves the resolved recipe fallback in place). Referenced only by the
/// generated omission tests; in the no-recipe baseline the resolved default
/// comes from the derived `Default` on `Artifacts` (`auto_plot: false`,
/// cross-referenced on the field in `aiperf_core::config::model::artifacts`).
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_artifacts_auto_plot() -> bool {
    false
}

/// Canonical default owner for the HTTP trace export: absent (`false`; the
/// fold stores nothing when neither surface authors either flag, leaving the
/// resolved model's serde default). Must equal the resolved model's serde
/// default for `trace` (the derived `Default` on `Artifacts`,
/// cross-referenced on the field in `aiperf_core::config::model::artifacts`).
/// Referenced only by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_trace() -> bool {
    false
}

/// Canonical default owner for the trace-timing presentation flag: absent
/// (`false`). The fold secondary's omission test targets the primary's wire
/// field, so this must equal the resolved model's serde default for `trace`
/// alongside [`default_trace`]. Referenced only by the generated omission
/// tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_show_trace_timing() -> bool {
    false
}

/// Canonical default owner for the export level: the effective product
/// default (`records`). Informational: a derived-wire leaf has no direct
/// wire field, so the generated omission test asserts compile-success and
/// only exercises this function — the artifact writer owns the materialized
/// default.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_export_level() -> String {
    "records".to_owned()
}

/// Canonical default owner for the export file-name prefix: the resolved
/// model's default stem (`DEFAULT_EXPORT_STEM` in
/// `aiperf_core::config::model::artifacts`). Informational like
/// [`default_export_level`]: the derived-wire omission test only exercises
/// the function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_profile_export_prefix() -> String {
    aiperf_core::config::model::artifacts::DEFAULT_EXPORT_STEM.to_owned()
}

/// Canonical default owner for `--profile-artifact-contract`: the native
/// contract. Informational like [`default_profile_export_prefix`]: the
/// derived-wire omission test only exercises the function; an unauthored
/// leaf stores nothing, leaving the resolved model's `None` (absence
/// resolves to Native without serializing a default field).
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_profile_contract() -> String {
    "native".to_owned()
}

/// Canonical default owner for the records export selection: the effective
/// product default (`true` — the default JSONL records export). The store is
/// the hand fold's derived paths; an unauthored leaf leaves the resolved
/// model's default in place, which `Enabled(true)` reproduces exactly.
/// Informational: the derived-wire omission test only exercises the
/// function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_records() -> crate::resolve::options::config::shapes::ConfigRecords {
    crate::resolve::options::config::shapes::ConfigRecords::Enabled(true)
}

/// Canonical default owner for the summary JSON gate: the effective product
/// default (`[json]` — the aiperf-v1 summary JSON is emitted unless
/// `summary: false` disables it; `default_export()` in
/// `crate::resolve::options::canonical_plan` resolves `genai_perf.json: true`). Informational:
/// the derived-wire omission test only exercises the function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_summary() -> crate::resolve::options::config::shapes::ConfigSummary {
    crate::resolve::options::config::shapes::ConfigSummary::Formats(vec!["json".to_owned()])
}

/// Canonical default owner for the user-files list: empty (no extra files
/// render). Informational: the derived-wire omission test only exercises the
/// function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_user_files() -> Vec<crate::resolve::options::config::shapes::ConfigUserFile> {
    Vec::new()
}

/// Canonical default owner for the artifacts-`dir` leaf: absent (no authored
/// override), so the planner's artifact-directory fallback resolves at
/// materialization. Informational: the derived-wire omission test only
/// exercises the function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_artifacts_dir() -> Option<std::path::PathBuf> {
    None
}

/// Canonical default owner for the artifacts-`slice_duration` leaf: absent,
/// so metrics time slicing stays disabled. Informational: the derived-wire
/// omission test only exercises the function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_slice_duration() -> Option<f64> {
    None
}

/// Fold for the trace pair: either authored flag or key enables the one wire
/// `trace` bool; neither authored stores nothing, leaving the resolved
/// default. An explicit `false` on one surface does not suppress a `true` on
/// the other — exactly the hand-written `trace || show_trace_timing`.
fn fold_trace_flags(trace: Option<bool>, show_trace_timing: Option<bool>) -> Option<bool> {
    match (trace, show_trace_timing) {
        (None, None) => None,
        (trace, timing) => Some(trace.unwrap_or(false) || timing.unwrap_or(false)),
    }
}

/// CLI-side validator for the export depth: the closed set, naming the flag.
/// The hand-written message ("--export-level must be one of: summary,
/// records, raw") is preserved verbatim.
fn validate_export_level_cli(value: &str) -> anyhow::Result<()> {
    match value {
        "summary" | "records" | "raw" => Ok(()),
        _ => anyhow::bail!("--export-level must be one of: summary, records, raw"),
    }
}

/// CLI-side validator for the profile artifact contract: the closed set,
/// naming the flag (the `--export-level` closed-set message idiom).
fn validate_profile_contract_cli(value: &str) -> anyhow::Result<()> {
    match value {
        "native" | "agentx-1.0.12" => Ok(()),
        _ => anyhow::bail!("--profile-artifact-contract must be one of: native, agentx-1.0.12"),
    }
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the artifacts' canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.artifacts` boundary
/// (`ConfigArtifactsCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    ARTIFACTS_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.artifacts` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(ARTIFACTS_CANONICAL_OPTIONS)
}

/// Canonical default owner for `--export-outputs-json`: off. Referenced only
/// by the generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_export_outputs_json() -> bool {
    false
}
