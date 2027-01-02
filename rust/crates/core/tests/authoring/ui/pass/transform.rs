// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `transform = fn` declarations: the named `fn(&#ty) -> #ty` runs after
//! validation at every store/pack site and owns the stored form (the mlflow
//! trim hooks: the tracking URI stores trimmed, a trim-empty run name drops
//! to `None` rather than rejecting). The generated `#[cfg(test)]` descriptor
//! tests cannot compile under trybuild (fixtures build as bins without
//! `--test`); they are exercised through `aiperf`'s own test build
//! instead. The macro expansion refers to the declaring crate's modules
//! through `crate::` paths, so this fixture supplies minimal stand-ins for
//! the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct MlflowExport {
        pub(crate) tracking_uri: Option<String>,
        pub(crate) run_name: Option<String>,
    }

    /// The owner overlay: generated operations ride its `Field` variant.
    pub(crate) enum MlflowOverlay {
        Field(crate::mlflow::MlflowOp),
    }

    pub(crate) enum CanonicalOverlay {
        MlflowField(MlflowOverlay),
    }
}

mod mlflow {
    use super::canonical_options;

    canonical_options! {
        owner = mlflow;

        /// Tracking URI: validated on the raw authored value, stored trimmed.
        #[option(
            cli(
                long = "mlflow-tracking-uri",
                help = "MLflow tracking URI",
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

        /// Run name: stored trimmed; a trim-empty value drops to `None`
        /// rather than rejecting (a transformation, so the leaf validates
        /// with `accept_any_authored_value`).
        #[option(
            cli(
                long = "mlflow-run-name",
                help = "MLflow run name",
            ),
            yaml(canonical = "runName"),
            absence = default(default_run_name),
            validate = accept_any_authored_value,
            transform = transform_run_name,
            auto = literal,
            samples(
                cli_valid = ["run-1", "  "],
                cli_invalid = [],
                yaml_valid = ["\"yaml-run\"", "\"  \""],
                yaml_invalid = ["42"],
            ),
        )]
        run_name: Option<String>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_tracking_uri() -> Option<String> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn default_run_name() -> Option<String> {
        None
    }

    fn validate_tracking_uri(value: &Option<String>) -> anyhow::Result<()> {
        if value.as_deref().is_some_and(|uri| uri.trim().is_empty()) {
            anyhow::bail!("benchmark.mlflow.trackingUri must not be empty");
        }
        Ok(())
    }

    fn validate_tracking_uri_cli(value: &Option<String>) -> anyhow::Result<()> {
        if value.as_deref().is_some_and(|uri| uri.trim().is_empty()) {
            anyhow::bail!("--mlflow-tracking-uri cannot be empty");
        }
        Ok(())
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn transform_trim(value: &Option<String>) -> Option<String> {
        value.as_ref().map(|uri| uri.trim().to_owned())
    }

    fn transform_run_name(value: &Option<String>) -> Option<String> {
        value
            .as_ref()
            .and_then(|name| (!name.trim().is_empty()).then(|| name.trim().to_owned()))
    }
}

fn main() {
    struct FixtureArgs {
        canonical: mlflow::CanonicalMlflowArgs,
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

    // The CLI operation carries the transformed (trimmed) value, so its
    // apply is a plain store.
    let parsed = FixtureArgs::parse_from(["fixture", "--mlflow-tracking-uri", "  http://x  "]);
    parsed.canonical.validate().unwrap();
    let mut overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    let canonical_plan::CanonicalOverlay::MlflowField(canonical_plan::MlflowOverlay::Field(op)) =
        overlays.remove(0).1;
    assert_eq!(op.wire(), "export.mlflow.tracking_uri");
    let mut export = canonical_plan::MlflowExport::default();
    op.apply(&mut export);
    assert_eq!(export.tracking_uri.as_deref(), Some("http://x"));

    // The CLI validator sees the raw authored value and rejects trim-empty.
    let rejected = FixtureArgs::parse_from(["fixture", "--mlflow-tracking-uri", "  "]);
    assert!(rejected.canonical.validate().is_err());

    // The YAML apply stores the transformed value.
    let yaml: mlflow::CanonicalMlflowYaml =
        serde_json::from_str(r#"{"trackingUri": "  http://y  ", "runName": "  run  "}"#).unwrap();
    let mut export = canonical_plan::MlflowExport::default();
    for (_, operation) in yaml.apply(&mut export).unwrap() {
        let canonical_plan::CanonicalOverlay::MlflowField(canonical_plan::MlflowOverlay::Field(op)) =
            operation;
        op.apply(&mut export);
    }
    assert_eq!(export.tracking_uri.as_deref(), Some("http://y"));
    assert_eq!(export.run_name.as_deref(), Some("run"));

    // A trim-empty run name drops to `None` rather than rejecting.
    let dropped: mlflow::CanonicalMlflowYaml =
        serde_json::from_str(r#"{"runName": "  "}"#).unwrap();
    let mut export = canonical_plan::MlflowExport::default();
    for (_, operation) in dropped.apply(&mut export).unwrap() {
        let canonical_plan::CanonicalOverlay::MlflowField(canonical_plan::MlflowOverlay::Field(op)) =
            operation;
        op.apply(&mut export);
    }
    assert_eq!(export.run_name, None);

    assert_eq!(mlflow::MLFLOW_CANONICAL_OPTIONS.len(), 2);
    assert_eq!(
        mlflow::MLFLOW_CANONICAL_OPTIONS[0].transform,
        Some("transform_trim")
    );
    assert_eq!(
        mlflow::MLFLOW_CANONICAL_OPTIONS[1].transform,
        Some("transform_run_name")
    );
}
