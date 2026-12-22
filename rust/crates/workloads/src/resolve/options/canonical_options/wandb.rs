// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! W&B canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! `benchmark.wandb` key — the per-owner Clap args fragment, the closed
//! Config-v2 decoder fragment, the descriptor inventory entry, and the
//! common-harness descriptor test cases. The `decode_surface;` header
//! registers the generated fragment into the Config-v2 decode-surface
//! registry so the option-surface parity gate's decode-tree walk sees the
//! canonical keys. Every `benchmark.wandb` key is canonical: the section
//! still routes through the two-stage `ConfigWandbCapture` decode in
//! `crate::resolve::options::profile` (the emptied regular side fails closed on unknown
//! keys), and the grouped online/syncUrl/project policy keeps the
//! hand-written `into_export` checks verbatim at the section consumption.
//!
//! The hand-written `ConfigWandb` used `rename_all = "camelCase"` with no
//! aliases, so the declarations carry no aliases either: snake_case
//! spellings of these keys were never accepted and stay rejected.
//!
//! The grouped anchor policy is declared on the block: `--wandb-project`
//! anchors the presence gate, `--wandb-online` carries the conditional
//! nonempty-project constraint and the online/syncUrl mutex. On the CLI
//! path the generated `enforce_group_policies` runs at the export builder's
//! validation point with the hand-written messages verbatim; the YAML
//! path keeps the consumption ensures. The accept-any leaves declare an
//! empty `cli_invalid` (the samples contract relaxes them), and the
//! anchor's second `cli_valid` sample pins the standalone empty string
//! (accepted and stored verbatim).

use aiperf_core::canonical_options;

canonical_options! {
    owner = wandb;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");
    group(
        anchor = project,
        presence = "--wandb options require --wandb-project",
        conditional_nonempty = (
            online,
            "--wandb-online requires a nonempty --wandb-project",
            "benchmark.wandb.online requires a nonempty benchmark.wandb.project",
        ),
        mutex = (
            online,
            sync_url,
            "--wandb-online cannot be combined with --wandb-sync-url",
            "benchmark.wandb.online cannot be combined with benchmark.wandb.syncUrl",
        ),
    );

    /// W&B entity (user or team) owning the run (wire `WandbExport.entity`).
    /// Absent targets the personal default entity.
    #[option(
        cli(
            long = "wandb-entity",
            help = "W&B entity (user or team) owning the run",
            heading = "Telemetry",
        ),
        yaml(canonical = "entity"),
        absence = default(default_entity),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["cli-entity"],
            cli_invalid = [],
            yaml_valid = ["acme"],
            yaml_invalid = ["42"],
        ),
    )]
    entity: Option<String>;

    /// W&B project (wire `WandbExport.project`). Required on the CLI whenever
    /// another `--wandb-*` flag is authored (the group presence gate), and
    /// required trim-nonempty in combination with `online` on both surfaces —
    /// the grouped policy declared on the block.
    #[option(
        cli(
            long = "wandb-project",
            help = "W&B project",
            heading = "Telemetry",
        ),
        yaml(canonical = "project"),
        absence = default(default_project),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["cli-project", ""],
            cli_invalid = [],
            yaml_valid = ["benchmarks"],
            yaml_invalid = ["42"],
        ),
    )]
    project: Option<String>;

    /// W&B run name (wire `WandbExport.run_name`, authored as `runName`).
    /// Absent lets W&B generate the run name.
    #[option(
        cli(
            long = "wandb-run-name",
            help = "W&B run name",
            heading = "Telemetry",
        ),
        yaml(canonical = "runName"),
        absence = default(default_run_name),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["cli-run"],
            cli_invalid = [],
            yaml_valid = ["run-1"],
            yaml_invalid = ["42"],
        ),
    )]
    run_name: Option<String>;

    /// W&B run tags (wire `WandbExport.tags`). `--wandb-tag` is a repeating
    /// vector flag (each occurrence collects into the list), and the
    /// canonical fragment folds the collected set into a
    /// tags operation applied over the YAML layer, so a CLI tag set
    /// overrides a config-authored one. The
    /// YAML grammar has no constraint beyond the list decode: every string
    /// entry is accepted as authored, so `auto` is a literal tag on both
    /// surfaces.
    #[option(
        cli(
            long = "wandb-tag",
            help = "W&B run tag (repeatable)",
            heading = "Telemetry",
        ),
        yaml(canonical = "tags"),
        absence = default(default_tags),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["sweep"],
            cli_invalid = ["--wandb-entity"],
            yaml_valid = ["[\"sweep\", \"v2\"]"],
            yaml_invalid = ["42"],
        ),
    )]
    tags: Option<Vec<String>>;

    /// AIPerf datastore receiver URL for W&B run sync (wire
    /// `WandbExport.sync_url`, authored as `syncUrl`). Mutually exclusive
    /// with `online` under the grouped policy declared on the block. Every
    /// string is accepted as authored, so `auto` is a literal value on both
    /// surfaces.
    #[option(
        cli(
            long = "wandb-sync-url",
            help = "AIPerf datastore receiver URL for W&B run sync",
            heading = "Telemetry",
        ),
        yaml(canonical = "syncUrl"),
        absence = default(default_sync_url),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["http://localhost:9001"],
            cli_invalid = [],
            yaml_valid = ["http://localhost:9000"],
            yaml_invalid = ["42"],
        ),
    )]
    sync_url: Option<String>;

    /// Explicit opt-in to online W&B upload (wire `WandbExport.online`,
    /// authored as `online`); offline export remains the default. The switch
    /// authors `true` only; the resolved field skip-serializes `false`, so
    /// omission projects to wire absence (`wire_omits_default`) and the
    /// omission test compiles a present section (the `project` baseline) to
    /// decode the default back. The grouped policy declared on the block
    /// requires a trim-nonempty `project` under `online` and excludes
    /// `syncUrl`.
    #[option(
        cli(
            long = "wandb-online",
            help = "Upload W&B runs online (requires a nonempty --wandb-project; cannot be combined with --wandb-sync-url)",
            heading = "Telemetry",
            shape = "switch"
        ),
        yaml(
            canonical = "online",
            omission_body = "    project: benchmarks\n",
        ),
        absence = default(default_online),
        validate = accept_any_authored_value,
        auto = forbidden,
        wire_omits_default,
        samples(
            yaml_valid = ["true"],
            // The authoring decode is pydantic-lax (the oracle's
            // config layer runs lax mode), so the bool string set —
            // "yes"/"on"/"1"/… — ACCEPTS here; an unrecognized string keeps
            // the strict rejection this sample pins.
            yaml_invalid = ["\"bogus\""],
        ),
    )]
    online: bool;
}

/// Canonical default owner for the W&B entity: absent, so W&B targets the
/// personal default entity. Must equal the resolved model's serde default
/// for `entity` (the derived `Option` default, cross-referenced on the field
/// in the core crate's config model export module).
pub(crate) fn default_entity() -> Option<String> {
    None
}

/// Canonical default owner for the W&B project: absent. Must equal the
/// resolved model's serde default for `project` (the derived `Option`
/// default, cross-referenced on the field in
/// the core crate's config model export module).
pub(crate) fn default_project() -> Option<String> {
    None
}

/// Canonical default owner for the W&B run name: absent, so W&B generates
/// the run name. Must equal the resolved model's serde default for
/// `run_name` (the derived `Option` default, cross-referenced on the field
/// in the core crate's config model export module).
pub(crate) fn default_run_name() -> Option<String> {
    None
}

/// Canonical default owner for the W&B run tags: absent (no tags). Must
/// equal the resolved model's serde default for `tags` (the derived `Option`
/// default, cross-referenced on the field in
/// the core crate's config model export module).
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_tags() -> Option<Vec<String>> {
    None
}

/// Canonical default owner for the W&B sync receiver URL: absent. Must equal
/// the resolved model's serde default for `sync_url` (the derived `Option`
/// default, cross-referenced on the field in
/// the core crate's config model export module).
pub(crate) fn default_sync_url() -> Option<String> {
    None
}

/// Canonical default owner for the W&B online switch: offline (`false`).
/// Must equal the resolved model's serde default for `online` (the derived
/// `bool` default, cross-referenced on the field in
/// the core crate's config model export module).
pub(crate) fn default_online() -> bool {
    false
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the wandb owner's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.wandb` boundary
/// (`ConfigWandbCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    WANDB_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.wandb` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(WANDB_CANONICAL_OPTIONS)
}
