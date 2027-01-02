// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The block-level `group(...)` declaration: an owner group's anchor policy
//! over the block's CLI surfaces (presence gate, conditional anchor
//! constraint, mutex pair), emitting `any_cli_authored()` and
//! `enforce_group_policies(..)` plus the generated policy test module. The
//! wandb-flavored block exercises the in-block anchor form (no enforce
//! argument); the mlflow-flavored block exercises the hand-owned anchor form
//! (`anchor_authored: bool`). The generated `#[cfg(test)]` descriptor tests
//! cannot compile under trybuild (fixtures build as bins without `--test`);
//! they are exercised through `aiperf`'s own test build instead. The
//! macro expansion refers to the declaring crate's modules through `crate::`
//! paths, so this fixture supplies minimal stand-ins for the modules
//! `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct WandbExport {
        pub(crate) entity: Option<String>,
        pub(crate) project: Option<String>,
        pub(crate) online: bool,
        pub(crate) sync_url: Option<String>,
    }

    pub(crate) enum WandbOverlay {
        /// A plain declared option's generated field operation.
        Field(crate::wandb::WandbOp),
    }

    #[derive(Default)]
    pub(crate) struct MlflowExport {
        pub(crate) tracking_uri: Option<String>,
        pub(crate) parent_run_id: Option<String>,
    }

    pub(crate) enum MlflowOverlay {
        /// A plain declared option's generated field operation.
        Field(crate::mlflow::MlflowOp),
    }

    pub(crate) enum CanonicalOverlay {
        WandbField(WandbOverlay),
        MlflowField(MlflowOverlay),
    }
}

mod wandb {
    use super::canonical_options;

    canonical_options! {
        owner = wandb;

        group(
            anchor = project,
            presence = (
                "--wandb options require --wandb-project",
                "benchmark.wandb requires a project",
            ),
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

        /// Weights & Biases entity.
        #[option(
            cli(long = "wandb-entity", help = "Weights & Biases entity"),
            yaml(canonical = "entity"),
            absence = default(default_entity),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["acme"],
                cli_invalid = [],
                yaml_valid = ["acme"],
                yaml_invalid = ["42"],
            ),
        )]
        entity: Option<String>;

        /// Weights & Biases project (the group anchor).
        #[option(
            cli(long = "wandb-project", help = "Weights & Biases project"),
            yaml(canonical = "project"),
            absence = default(default_project),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["benchmarks", ""],
                cli_invalid = [],
                yaml_valid = ["benchmarks"],
                yaml_invalid = ["42"],
            ),
        )]
        project: Option<String>;

        /// Enable online syncing.
        #[option(
            cli(long = "wandb-online", help = "Enable online syncing", shape = "switch"),
            yaml(canonical = "online"),
            absence = default(default_online),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["true"],
                yaml_invalid = ["\"yes\""],
            ),
        )]
        online: bool;

        /// Sync from a remote URL instead of the live service.
        #[option(
            cli(long = "wandb-sync-url", help = "Sync from a remote URL"),
            yaml(canonical = "syncUrl"),
            absence = default(default_sync_url),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["http://localhost:9000"],
                cli_invalid = [],
                yaml_valid = ["http://localhost:9000"],
                yaml_invalid = ["42"],
            ),
        )]
        sync_url: Option<String>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_entity() -> Option<String> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn default_project() -> Option<String> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn default_online() -> bool {
        false
    }

    #[allow(dead_code)]
    pub(crate) fn default_sync_url() -> Option<String> {
        None
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }
}

mod mlflow {
    use super::canonical_options;

    canonical_options! {
        owner = mlflow;

        group(
            anchor = tracking_uri,
            presence = (
                "--mlflow options require --mlflow-tracking-uri",
                "benchmark.mlflow requires a non-empty trackingUri",
            ),
        );

        /// Tracking server URI (the hand-owned group anchor: no CLI surface
        /// in this block, so the caller passes its authored-ness).
        #[option(
            yaml(canonical = "trackingUri"),
            absence = required,
            validate = validate_tracking_uri,
            auto = literal,
            samples(
                yaml_valid = ["http://localhost:5000"],
                yaml_invalid = ["\"  \""],
            ),
        )]
        tracking_uri: Option<String>;

        /// Parent run identifier.
        #[option(
            cli(long = "mlflow-parent-run-id", help = "MLflow parent run ID"),
            yaml(canonical = "parentRunId"),
            absence = default(default_parent_run_id),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["parent-1"],
                cli_invalid = [],
                yaml_valid = ["parent-1"],
                yaml_invalid = ["42"],
            ),
        )]
        parent_run_id: Option<String>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_parent_run_id() -> Option<String> {
        None
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn validate_tracking_uri(value: &Option<String>) -> anyhow::Result<()> {
        match value {
            Some(uri) if !uri.trim().is_empty() => Ok(()),
            _ => anyhow::bail!("benchmark.mlflow requires a non-empty trackingUri"),
        }
    }
}

fn main() {
    struct FixtureArgs {
        canonical: wandb::CanonicalWandbArgs,
    }

    impl FixtureArgs {
        fn try_parse_from<T: AsRef<str>>(
            argv: impl IntoIterator<Item = T>,
        ) -> Result<Self, String> {
            let argv: Vec<T> = argv.into_iter().skip(1).collect();
            let argv: Vec<&str> = argv.iter().map(AsRef::as_ref).collect();
            aiperf_core::config::authoring::cli::test_args::parse(&argv)
                .map(|canonical| Self { canonical })
        }

        fn parse_from<T: AsRef<str>>(argv: impl IntoIterator<Item = T>) -> Self {
            Self::try_parse_from(argv).expect("bind the fixture fragment")
        }
    }

    let absent = FixtureArgs::parse_from(["fixture"]);
    assert!(!absent.canonical.any_cli_authored());
    absent.canonical.enforce_group_policies().unwrap();

    let anchored = FixtureArgs::parse_from(["fixture", "--wandb-project", "benchmarks"]);
    assert!(anchored.canonical.any_cli_authored());
    anchored.canonical.enforce_group_policies().unwrap();
    assert_eq!(anchored.canonical.overlays().len(), 1);

    let member_only = FixtureArgs::parse_from(["fixture", "--wandb-entity", "acme"]);
    assert!(member_only.canonical.any_cli_authored());
    let error = member_only
        .canonical
        .enforce_group_policies()
        .err()
        .expect("expected rejection");
    assert!(format!("{error:#}").contains("--wandb options require --wandb-project"));

    let blank = FixtureArgs::parse_from(["fixture", "--wandb-project", "  ", "--wandb-online"]);
    let error = blank
        .canonical
        .enforce_group_policies()
        .err()
        .expect("expected rejection");
    assert!(format!("{error:#}").contains("--wandb-online requires a nonempty --wandb-project"));

    let mutex = FixtureArgs::parse_from([
        "fixture",
        "--wandb-project",
        "benchmarks",
        "--wandb-online",
        "--wandb-sync-url",
        "http://localhost:9000",
    ]);
    let error = mutex
        .canonical
        .enforce_group_policies()
        .err()
        .expect("expected rejection");
    assert!(
        format!("{error:#}").contains("--wandb-online cannot be combined with --wandb-sync-url")
    );

    let online =
        FixtureArgs::parse_from(["fixture", "--wandb-project", "benchmarks", "--wandb-online"]);
    online.canonical.enforce_group_policies().unwrap();
    assert_eq!(online.canonical.overlays().len(), 2);

    // The hand-owned anchor form: the caller passes the anchor's
    // authored-ness, computed from the hand flag.
    struct MlflowFixtureArgs {
        canonical: mlflow::CanonicalMlflowArgs,
        mlflow_tracking_uri: Option<String>,
    }

    let member_only = MlflowFixtureArgs {
        canonical: aiperf_core::config::authoring::cli::test_args::parse(&[
            "--mlflow-parent-run-id",
            "parent-1",
        ])
        .expect("bind the fixture fragment"),
        mlflow_tracking_uri: None,
    };
    let error = member_only
        .canonical
        .enforce_group_policies(member_only.mlflow_tracking_uri.is_some())
        .err()
        .expect("expected rejection");
    assert!(format!("{error:#}").contains("--mlflow options require --mlflow-tracking-uri"));

    let anchored = MlflowFixtureArgs {
        canonical: aiperf_core::config::authoring::cli::test_args::parse(&[
            "--mlflow-parent-run-id",
            "parent-1",
        ])
        .expect("bind the fixture fragment"),
        mlflow_tracking_uri: Some("http://localhost:5000".to_owned()),
    };
    anchored
        .canonical
        .enforce_group_policies(anchored.mlflow_tracking_uri.is_some())
        .unwrap();
    assert_eq!(anchored.canonical.overlays().len(), 1);
}
