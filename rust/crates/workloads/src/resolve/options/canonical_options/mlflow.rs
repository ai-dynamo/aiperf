// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MLflow canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical YAML surface of
//! each canonical `benchmark.mlflow` key — the closed Config-v2 decoder
//! fragment, the descriptor inventory entry, and the common-harness
//! descriptor test cases. The `decode_surface;` header registers the
//! generated fragment into the Config-v2 decode-surface registry so the
//! option-surface parity gate's decode-tree walk sees the canonical keys.
//! The section also carries one hand-owned key (the open `tags` bag), so
//! `benchmark.mlflow` routes through the two-stage `ConfigMlflowCapture`
//! decode in `crate::resolve::options::profile`, mirroring the endpoint owner. The
//! `artifactGlobs` list is a canonical leaf whose per-entry
//! trim-and-reject-empty validation has no macro hook: the generated apply
//! assigns the raw list, and the hand-owned transform runs after it at the
//! section consumption with the exact `into_export` message.
//!
//! The declaration order preserves the hand-written
//! `ConfigMlflow::into_export` first-error order (`trackingUri`, then
//! `experiment`; the hand-owned `artifactGlobs` validation stays after the
//! canonical apply at the section consumption). The validators keep the
//! exact `into_export` messages, and the trim transformations ride the
//! declarations through the `transform` hook: the tracking URI and
//! experiment store trimmed at every store/pack site, and a trim-empty run
//! name maps to `None` (accepted and dropped rather than rejected — the
//! transform owns the stored form, so that leaf validates with
//! `accept_any_authored_value`). The required-`trackingUri` gate lives at
//! the section consumption so absence and an explicit `null` fail with the
//! same `into_export` message as a present-but-empty value.
//!
//! The `trackingUri`/`experiment`/`runName` CLI halves migrate on the
//! transform hook; `--mlflow-artifact-glob`
//! stays hand-owned (its per-entry trim/reject-empty transform runs at the
//! section consumption). The anchor is declared in-block, so the generated group
//! enforcement is parameterless: `enforce_group_policies()` runs early in
//! argument validation (a member flag without the anchor reports the
//! presence message before any per-leaf validator, matching the
//! hand-written order) and again at its hand-written position in the export
//! builder, and the hand gate shrinks to the two remaining hand members
//! (`--mlflow-tag`, `--mlflow-artifact-glob`) with the identical `--mlflow
//! options require --mlflow-tracking-uri` message, mirroring the otel
//! mixed-group pattern.

use aiperf_core::canonical_options;

canonical_options! {
    owner = mlflow;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");
    fallible_overlays;
    group(anchor = tracking_uri, presence = ("--mlflow options require --mlflow-tracking-uri", "benchmark.mlflow requires a non-empty trackingUri"));

    /// MLflow tracking server URI (wire `MlflowExport.tracking_uri`,
    /// authored as `trackingUri`). Required non-empty when the section is
    /// present: absence fails at the section consumption and a present but
    /// trim-empty value fails in the generated apply, both with the
    /// hand-written `into_export` message. The declared transform owns the
    /// stored form (trimmed) on both surfaces; the CLI validator sees the
    /// raw authored value and rejects trim-empty with the hand-written
    /// `--mlflow-tracking-uri cannot be empty` message.
    #[option(
        cli(
            long = "mlflow-tracking-uri",
            help = "MLflow tracking URI",
            heading = "Telemetry",
            validate = validate_tracking_uri_cli,
        ),
        yaml(canonical = "trackingUri"),
        absence = default(default_tracking_uri),
        validate = validate_tracking_uri,
        transform = transform_trim,
        auto = literal,
        samples(
            cli_valid = ["http://localhost:5001", "  http://localhost:5001  "],
            cli_invalid = ["", "  "],
            yaml_valid = ["\"http://localhost:5000\"", "\"  http://localhost:5000  \""],
            yaml_invalid = ["\"\"", "42"],
        ),
    )]
    tracking_uri: Option<String>;

    /// MLflow experiment name (wire `MlflowExport.experiment`). A present
    /// but trim-empty value is rejected — on the YAML side with the
    /// `into_export` message, on the CLI side with the hand-written
    /// `--mlflow-experiment cannot be empty when --mlflow-tracking-uri is
    /// set`; the declared transform stores the value trimmed.
    #[option(
        cli(
            long = "mlflow-experiment",
            help = "MLflow experiment name",
            heading = "Telemetry",
            validate = validate_experiment_cli,
        ),
        yaml(canonical = "experiment"),
        absence = default(default_experiment),
        validate = validate_experiment,
        transform = transform_trim,
        auto = literal,
        samples(
            cli_valid = ["nightly", "  nightly  "],
            cli_invalid = ["", "  "],
            yaml_valid = ["\"nightly\"", "\"  nightly  \""],
            yaml_invalid = ["\"\""],
        ),
    )]
    experiment: Option<String>;

    /// MLflow run name (wire `MlflowExport.run_name`, authored as
    /// `runName`). The declared transform stores the value trimmed; a
    /// trim-empty value maps to `None` — accepted and dropped rather than
    /// rejected, so this leaf validates with `accept_any_authored_value`.
    #[option(
        cli(
            long = "mlflow-run-name",
            help = "MLflow run name",
            heading = "Telemetry",
        ),
        yaml(canonical = "runName"),
        absence = default(default_run_name),
        validate = accept_any_authored_value,
        transform = transform_run_name,
        auto = literal,
        samples(
            cli_valid = ["run-1", "  "],
            cli_invalid = [],
            yaml_valid = ["\"run-1\"", "\"  \""],
            yaml_invalid = ["42"],
        ),
    )]
    run_name: Option<String>;

    /// MLflow parent run id for nested runs (wire
    /// `MlflowExport.parent_run_id`, authored as `parentRunId`). Stored as
    /// authored (no transform). The group presence gate's anchor
    /// (`--mlflow-tracking-uri`) is in-block, so the generated
    /// `enforce_group_policies` is parameterless.
    #[option(
        cli(
            long = "mlflow-parent-run-id",
            help = "MLflow parent run id for nested runs",
            heading = "Telemetry",
        ),
        yaml(canonical = "parentRunId"),
        absence = default(default_parent_run_id),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["cli-parent"],
            cli_invalid = [],
            yaml_valid = ["parent-1"],
            yaml_invalid = ["42"],
        ),
    )]
    parent_run_id: Option<String>;

    /// MLflow artifact globs to upload (wire `MlflowExport.artifact_globs`,
    /// authored as `artifactGlobs`). A plain `Vec<String>` on the YAML
    /// surface only — the `--mlflow-artifact-glob` CLI flag stays hand-owned
    /// (its per-entry trim/reject-empty has no macro hook and runs at the
    /// section consumption). The resolved field is a plain `Vec<String>` in
    /// an absentable section, so omission of the leaf materializes the
    /// `Vec::new()` default only when the section is present: the
    /// `omission_body` supplies the required `trackingUri` baseline so the
    /// generated omission test compiles a present section (an omitted
    /// section authors no sink and projects wire absence, not `[]`). Every
    /// string list decodes as authored (per-entry validation is the
    /// consumption transform), so `auto = literal`: `auto` is an ordinary glob
    /// on the CLI, and a baked scalar `auto` still fails the YAML sequence
    /// decode.
    #[option(
        cli(
            long = "mlflow-artifact-glob",
            help = "Glob(s) of local files to upload to the MLflow run as artifacts",
            heading = "Telemetry",
            value_delimiter = ',',
            num_args = 1..,
            construct = artifact_globs_cli_overlays,
        ),
        yaml(
            canonical = "artifactGlobs",
            omission_body = "    trackingUri: http://localhost:5000\n",
        ),
        absence = default(default_artifact_globs),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["*.jsonl"],
            cli_invalid = [" "],
            yaml_valid = ["[\"*.jsonl\"]"],
            yaml_invalid = ["42", "auto"],
        ),
    )]
    artifact_globs: Vec<String>;

    /// MLflow run tags (wire `MlflowExport.tags` through the `Tags`
    /// operation). A CLI-only parsing-contract option: `tags_cli_overlays`
    /// applies the oracle tuple-list grammar.
    #[option(
        cli(
            long = "mlflow-tag",
            help = "MLflow run tag (key=value); repeatable",
            heading = "Telemetry",
            construct = tags_cli_overlays,
        ),
        path = "benchmark.mlflow.tags",
        wire = derived,
        absence = default(default_cli_tags),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["team:perf"], cli_invalid = ["nopair"]),
    )]
    tag: Vec<String>;
}

/// `--mlflow-artifact-glob` constructor: each entry trimmed and non-empty.
fn artifact_globs_cli_overlays(
    args: &CanonicalMlflowArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    let artifact_globs = args
        .mlflow_artifact_glob
        .iter()
        .map(|value| {
            let value = value.trim();
            anyhow::ensure!(
                !value.is_empty(),
                "--mlflow-artifact-glob entries cannot be empty"
            );
            Ok(value.to_owned())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::MlflowField(
            crate::resolve::options::canonical_plan::MlflowOverlay::ArtifactGlobs(artifact_globs),
        ),
    ])
}

/// `--mlflow-tag` constructor: the oracle tuple-list grammar.
fn tags_cli_overlays(
    args: &CanonicalMlflowArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::MlflowField(
            crate::resolve::options::canonical_plan::MlflowOverlay::Tags(
                crate::resolve::options::config::values::parse_mlflow_tags(&args.mlflow_tag)?,
            ),
        ),
    ])
}

/// Canonical default owner for `--mlflow-tag`: none. Referenced only by the
/// generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_cli_tags() -> Vec<String> {
    Vec::new()
}

/// Canonical default owner for the MLflow tracking URI: absent. Must equal
/// the resolved model's serde default for `tracking_uri` (the derived
/// `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::export`). The section-level requirement is
/// enforced at the consumption, not by this default.
pub(crate) fn default_tracking_uri() -> Option<String> {
    None
}

/// Canonical default owner for the MLflow experiment name: absent. Must
/// equal the resolved model's serde default for `experiment` (the derived
/// `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::export`).
pub(crate) fn default_experiment() -> Option<String> {
    None
}

/// Canonical default owner for the MLflow run name: absent. Must equal the
/// resolved model's serde default for `run_name` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::export`).
pub(crate) fn default_run_name() -> Option<String> {
    None
}

/// Canonical default owner for the MLflow parent run id: absent. Must equal
/// the resolved model's serde default for `parent_run_id` (the derived
/// `Option` default, cross-referenced on the field in
/// `aiperf_core::config::model::export`).
pub(crate) fn default_parent_run_id() -> Option<String> {
    None
}

/// Canonical default owner for the MLflow artifact globs: no globs. Must
/// equal the resolved model's default for `artifact_globs` (the empty list,
/// cross-referenced on the field in `aiperf_core::config::model::export` and
/// constructed by `mlflow_sink_default`). Referenced only by the generated
/// omission test — the sink default owns the materialized value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_artifact_globs() -> Vec<String> {
    Vec::new()
}

/// Canonical validator for the tracking URI: a present value must trim to
/// non-empty. The message matches the hand-written
/// `ConfigMlflow::into_export` verbatim; absence of the key fails at the
/// section consumption with the same message.
fn validate_tracking_uri(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(uri) = value {
        anyhow::ensure!(
            !uri.trim().is_empty(),
            "benchmark.mlflow requires a non-empty trackingUri"
        );
    }
    Ok(())
}

/// Canonical validator for the experiment name: a present value must trim
/// to non-empty. The message matches the hand-written
/// `ConfigMlflow::into_export` verbatim.
fn validate_experiment(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(experiment) = value {
        anyhow::ensure!(
            !experiment.trim().is_empty(),
            "benchmark.mlflow.experiment cannot be empty"
        );
    }
    Ok(())
}

/// CLI-side validator for the tracking URI: a present value must trim to
/// non-empty. The hand-written message ("--mlflow-tracking-uri cannot be
/// empty") is preserved verbatim; the validator sees the raw authored value
/// (the declared transform owns the stored form).
fn validate_tracking_uri_cli(value: &Option<String>) -> anyhow::Result<()> {
    if value.as_deref().is_some_and(|uri| uri.trim().is_empty()) {
        anyhow::bail!("--mlflow-tracking-uri cannot be empty");
    }
    Ok(())
}

/// CLI-side validator for the experiment name: a present value must trim to
/// non-empty. The hand-written message ("--mlflow-experiment cannot be
/// empty when --mlflow-tracking-uri is set") is preserved verbatim.
fn validate_experiment_cli(value: &Option<String>) -> anyhow::Result<()> {
    if value.as_deref().is_some_and(|uri| uri.trim().is_empty()) {
        anyhow::bail!("--mlflow-experiment cannot be empty when --mlflow-tracking-uri is set");
    }
    Ok(())
}

/// Declared transform for the tracking URI and experiment: store the
/// trimmed value. Runs at every store/pack site after validation, so the
/// wire and the CLI overlay payload both carry the trimmed form.
fn transform_trim(value: &Option<String>) -> Option<String> {
    value.as_ref().map(|uri| uri.trim().to_owned())
}

/// Declared transform for the run name: store the trimmed value, mapping a
/// trim-empty value to `None` — accepted and silently dropped rather than
/// rejected (the hand-written `.filter(|value| !value.is_empty())`
/// semantics).
fn transform_run_name(value: &Option<String>) -> Option<String> {
    value
        .as_ref()
        .and_then(|name| (!name.trim().is_empty()).then(|| name.trim().to_owned()))
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the mlflow owner's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.mlflow` boundary
/// (`ConfigMlflowCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    MLFLOW_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.mlflow` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(MLFLOW_CANONICAL_OPTIONS)
}
