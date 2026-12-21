// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical option declarations: the owner modules and the deterministic
//! descriptor inventory across every declared owner (descriptor types live
//! in `aiperf_core::config::authoring::descriptor`).
//!
//! Each owner module declares its options in `canonical_options!` blocks
//! (one per owner; `agent`/`dataset_stream`/`sweep` declare none: their
//! surfaces are the shared benchmark and phase/dataset ones). The
//! command-surface owners (`kube` and the leaf commands) are
//! declared by the command host next to the commands that parse them. A block generates the private
//! Clap DTO fragment, the closed Config-v2 decoder fragment, the typed owner
//! overlay constructor, a per-owner descriptor static, and the
//! common-harness descriptor test cases. Defaults, validation bodies, `Auto`
//! detection, selectors, and materialization remain handwritten named Rust
//! functions in the owner module.

pub mod accuracy;
pub mod agent;
pub mod artifacts;
pub mod benchmark;
pub mod dataset;
pub mod dataset_stream;
pub mod endpoint;
pub mod frontend;
pub mod generator;
pub mod metrics;
pub mod mlflow;
pub mod multi_run;
pub mod otel;
pub mod phase;
pub mod root;
pub mod runtime;
pub mod server_metrics;
pub mod sweep;
pub mod wandb;

use aiperf_core::config::authoring::descriptor::CanonicalOptionDescriptor;

/// Deterministic descriptor inventory across every declared owner (partial
/// canonical owners and the kube/command surface owners), sorted by
/// `(owner, field)`. The aggregate inventory test consumes this to
/// reject cross-owner spelling collisions, which a single owner block cannot
/// see; runtime consumers are the `kube profile` encoder in the command host
/// (the aiperf crate's `kube::encode` module) and the environment layer's `--show-env`
/// probes (`crate::resolve::options::config::env`).
///
/// The inventory is assembled from the compile-time constant owner tables and
/// sorted once per process, and returned by shared reference; callers are
/// read-only.
pub fn canonical_option_inventory() -> &'static [CanonicalOptionDescriptor] {
    static INVENTORY: std::sync::OnceLock<Vec<CanonicalOptionDescriptor>> =
        std::sync::OnceLock::new();
    INVENTORY.get_or_init(|| {
        let mut inventory = accuracy::ACCURACY_CANONICAL_OPTIONS.to_vec();
        inventory.extend_from_slice(benchmark::BENCHMARK_CANONICAL_OPTIONS);
        inventory.extend_from_slice(benchmark::content_server::CONTENT_SERVER_CANONICAL_OPTIONS);
        inventory.extend_from_slice(dataset::DATASET_CANONICAL_OPTIONS);
        inventory.extend_from_slice(endpoint::ENDPOINT_CANONICAL_OPTIONS);
        inventory.extend_from_slice(frontend::FRONTEND_CANONICAL_OPTIONS);
        inventory.extend_from_slice(generator::GENERATOR_CANONICAL_OPTIONS);
        inventory.extend_from_slice(metrics::METRICS_CANONICAL_OPTIONS);
        inventory.extend_from_slice(mlflow::MLFLOW_CANONICAL_OPTIONS);
        inventory.extend_from_slice(multi_run::MULTI_RUN_CANONICAL_OPTIONS);
        inventory.extend_from_slice(otel::OTEL_CANONICAL_OPTIONS);
        inventory.extend_from_slice(phase::PHASE_CANONICAL_OPTIONS);
        inventory.extend_from_slice(root::ROOT_CANONICAL_OPTIONS);
        inventory.extend_from_slice(runtime::RUNTIME_CANONICAL_OPTIONS);
        inventory.extend_from_slice(server_metrics::SERVER_METRICS_CANONICAL_OPTIONS);
        inventory.extend_from_slice(wandb::WANDB_CANONICAL_OPTIONS);
        inventory.extend_from_slice(artifacts::ARTIFACTS_CANONICAL_OPTIONS);
        inventory.sort_by(|left, right| (left.owner, left.field).cmp(&(right.owner, right.field)));
        inventory
    })
}

/// The section-root key a descriptor spelling is authored under: the
/// segment before the first `.` (`metadata.hardware` -> `metadata`).
fn section_root(spelling: &'static str) -> &'static str {
    spelling.split('.').next().unwrap_or(spelling)
}

/// Accepted Config-v2 spellings of one owner's descriptor table, projected
/// to the keys authored **directly under the section root**, sorted and
/// deduplicated.
///
/// Backs the display-side hint a two-stage section decode appends when the
/// hand-owned side rejects an unknown key: serde's per-side
/// `expected` list names only that side's fields, so the canonical option
/// keys the same section accepts would otherwise never appear in the
/// message — and a section whose hand-owned side is empty renders as
/// "there are no fields", which is false. Keyed off the same descriptor
/// inventory as `is_canonical_yaml_key`, so it cannot drift from the
/// generated fragment's serde surface.
///
/// A descriptor's `canonical` is fully qualified (`metadata.hardware`,
/// `dryRun.ttftMs`) and projects to its section key (`metadata`, `dryRun`).
/// Its `aliases` are **leaf-relative** — `canonical_options!` generates the
/// case counterpart of the leaf segment, so `dryRun.ttftMs` carries the
/// alias `ttft_ms`, not `dryRun.ttft_ms` — and are therefore only
/// section-root spellings themselves when the canonical is undotted. Listing
/// a nested member's alias at the root would advertise a key the decoder
/// rejects (`benchmark.endpoint: {ttft_ms: 10}` is an unknown field), which
/// is exactly the defect this projection exists to avoid.
pub fn canonical_yaml_spellings_of(descriptors: &[CanonicalOptionDescriptor]) -> Vec<&'static str> {
    let mut spellings: Vec<&'static str> = descriptors
        .iter()
        .filter_map(|descriptor| descriptor.yaml)
        .flat_map(|yaml| {
            // A nested member contributes only its section's root spelling;
            // an undotted canonical is authored at the root, so its aliases
            // are root spellings too.
            let aliases: &[&'static str] = if yaml.canonical.contains('.') {
                &[]
            } else {
                yaml.aliases
            };
            std::iter::once(section_root(yaml.canonical))
                .chain(aliases.iter().copied().map(section_root))
        })
        .collect();
    spellings.sort_unstable();
    spellings.dedup();
    spellings
}

/// The wire paths the CLI-only oracle converter always authors: every
/// declared `converter_authors` leaf across the owners. These
/// seed a CLI-only run's `input_config_fields`; the CLI-built phase/dataset
/// items' always-authored fields ride the lowerings instead.
pub fn cli_converter_authored_fields() -> impl Iterator<Item = &'static str> {
    [
        artifacts::ARTIFACTS_CONVERTER_AUTHORED,
        benchmark::BENCHMARK_CONVERTER_AUTHORED,
        endpoint::ENDPOINT_CONVERTER_AUTHORED,
        runtime::RUNTIME_CONVERTER_AUTHORED,
        server_metrics::SERVER_METRICS_CONVERTER_AUTHORED,
    ]
    .into_iter()
    .flatten()
    .copied()
}

#[cfg(test)]
mod tests {
    use aiperf_core::config::authoring::path::PathCatalog;

    use super::canonical_option_inventory;

    /// Every owner's advertised section-root spellings must be exactly the
    /// keys the decoder accepts directly under that section: the section
    /// roots of the declared canonicals, plus the aliases of the undotted
    /// ones (a nested member's alias is leaf-relative and is not a root key).
    ///
    /// Derived from the declarations, not a hand-copied list, so a new
    /// nested section or a new root alias cannot silently desynchronise the
    /// hint from the accept set.
    #[test]
    fn canonical_yaml_spellings_are_exactly_the_accepted_section_root_keys() {
        use aiperf_core::config::authoring::descriptor::CanonicalOptionDescriptor as Descriptor;

        let owners: [(&str, Vec<&'static str>, &[Descriptor]); 10] = [
            (
                "accuracy",
                super::accuracy::canonical_yaml_spellings(),
                super::accuracy::ACCURACY_CANONICAL_OPTIONS,
            ),
            (
                "artifacts",
                super::artifacts::canonical_yaml_spellings(),
                super::artifacts::ARTIFACTS_CANONICAL_OPTIONS,
            ),
            (
                "benchmark",
                super::benchmark::canonical_yaml_spellings(),
                super::benchmark::BENCHMARK_CANONICAL_OPTIONS,
            ),
            (
                "endpoint",
                super::endpoint::canonical_yaml_spellings(),
                super::endpoint::ENDPOINT_CANONICAL_OPTIONS,
            ),
            (
                "mlflow",
                super::mlflow::canonical_yaml_spellings(),
                super::mlflow::MLFLOW_CANONICAL_OPTIONS,
            ),
            (
                "multi_run",
                super::multi_run::canonical_yaml_spellings(),
                super::multi_run::MULTI_RUN_CANONICAL_OPTIONS,
            ),
            (
                "otel",
                super::otel::canonical_yaml_spellings(),
                super::otel::OTEL_CANONICAL_OPTIONS,
            ),
            (
                "runtime",
                super::runtime::canonical_yaml_spellings(),
                super::runtime::RUNTIME_CANONICAL_OPTIONS,
            ),
            (
                "server_metrics",
                super::server_metrics::canonical_yaml_spellings(),
                super::server_metrics::SERVER_METRICS_CANONICAL_OPTIONS,
            ),
            (
                "wandb",
                super::wandb::canonical_yaml_spellings(),
                super::wandb::WANDB_CANONICAL_OPTIONS,
            ),
        ];
        for (owner, spellings, table) in &owners {
            let mut expected: Vec<&'static str> = table
                .iter()
                .filter_map(|descriptor| descriptor.yaml)
                .flat_map(|yaml| {
                    let root = yaml.canonical.split('.').next().unwrap_or(yaml.canonical);
                    let aliases: &[&'static str] = if yaml.canonical.contains('.') {
                        &[]
                    } else {
                        yaml.aliases
                    };
                    std::iter::once(root).chain(aliases.iter().copied())
                })
                .collect();
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(
                *spellings, expected,
                "{owner}: the advertised section-root keys must equal the declaration-derived \
                 accept set (no missing canonical key, no nested member alias)"
            );
        }
    }

    /// Nested members' leaf-relative aliases must
    /// never be advertised as `benchmark.endpoint` root keys, because the
    /// strict decoder rejects them there.
    #[test]
    fn endpoint_spellings_exclude_nested_member_aliases() {
        let spellings = super::endpoint::canonical_yaml_spellings();
        // `dryRun.ttftMs` declares the leaf-relative alias `ttft_ms`;
        // `resetKvCache.timeoutSeconds` / `serverProfiler.timeoutSeconds`
        // declare `timeout_seconds`; `sagemaker.endpointName` declares
        // `endpoint_name`; `template.responseField` declares `response_field`;
        // `serverProfiler.startPath` declares `start_path`.
        for invalid_root in [
            "ttft_ms",
            "itl_ms",
            "timeout_seconds",
            "endpoint_name",
            "response_field",
            "start_path",
        ] {
            assert!(
                !spellings.contains(&invalid_root),
                "`{invalid_root}` is a nested member alias, not a `benchmark.endpoint` root \
                 key; advertising it names an input the decoder rejects: {spellings:?}"
            );
        }
        // Their sections are the root spellings that do belong.
        for section in [
            "dryRun",
            "resetKvCache",
            "serverProfiler",
            "sagemaker",
            "template",
        ] {
            assert!(
                spellings.contains(&section),
                "`{section}` is a `benchmark.endpoint` section key and must be listed: \
                 {spellings:?}"
            );
        }
        // Every endpoint canonical root key is still represented.
        for key in ["url", "urls", "type", "streaming", "timeout", "apiKey"] {
            assert!(
                spellings.contains(&key),
                "`{key}` is a `benchmark.endpoint` root key and must be listed: {spellings:?}"
            );
        }
    }

    /// Bind one owner fragment from `argv` (without a program name).
    fn parse<A: aiperf_core::config::authoring::cli::CanonicalCliArgs>(argv: &[&str]) -> A {
        aiperf_core::config::authoring::cli::test_args::parse(argv).expect("bind the fragment")
    }

    /// The order-sensitive options fold after their owner's other overlays:
    /// headers and the extras after the endpoint flags (the extras' lift reads
    /// the resolved endpoint), the SLOs after the metrics flags, and the
    /// server-metrics disable after the URL-driven enablement. Each is its
    /// owner's last declaration, so moving one fails here.
    #[test]
    fn order_sensitive_options_fold_last() {
        use crate::resolve::options::canonical_plan::{
            CanonicalOverlay, EndpointOverlay, MetricsOverlay,
        };
        let endpoint: super::endpoint::CanonicalEndpointArgs = parse(&[
            "--streaming",
            "--header",
            "X-Trace:abc",
            "--extra-inputs",
            "max_tokens:16",
            "--request-timeout-seconds",
            "5",
        ]);
        let overlays = endpoint.overlays().expect("endpoint overlays");
        assert!(matches!(
            overlays[overlays.len() - 2..],
            [
                (
                    "--header",
                    CanonicalOverlay::Endpoint(EndpointOverlay::Headers(_))
                ),
                (
                    "--extra-inputs",
                    CanonicalOverlay::Endpoint(EndpointOverlay::CliExtra(_))
                ),
            ]
        ));

        let metrics: super::metrics::CanonicalMetricsArgs =
            parse(&["--goodput", "request_latency:100", "--sketch-metrics"]);
        let overlays = metrics.overlays().expect("metrics overlays");
        assert!(matches!(
            overlays.last(),
            Some((
                "--goodput",
                CanonicalOverlay::MetricsField(MetricsOverlay::Slos(_))
            ))
        ));

        let server_metrics: super::server_metrics::CanonicalServerMetricsArgs =
            parse(&["--no-server-metrics", "--server-metrics-formats", "json"]);
        let overlays = server_metrics.overlays();
        assert!(matches!(
            overlays.last(),
            Some((
                "--no-server-metrics",
                CanonicalOverlay::ServerMetricsEnabled(_)
            ))
        ));
    }

    #[test]
    fn every_sweep_axis_addresses_a_declared_option() {
        let inventory = canonical_option_inventory();
        let catalog = PathCatalog::new(inventory.iter().map(|descriptor| descriptor.path));
        for axis in super::sweep::SWEEP_AXES {
            let declared = (1..=axis.path.split('.').count()).rev().any(|depth| {
                let prefix = axis
                    .path
                    .split('.')
                    .take(depth)
                    .collect::<Vec<_>>()
                    .join(".");
                catalog.parse(&prefix).is_ok()
            });
            assert!(
                declared,
                "sweep axis {} addresses no declared option",
                axis.path
            );
        }
    }

    /// Every declared path parses against the catalog of all declared paths
    /// and renders back to itself.
    #[test]
    fn declared_paths_round_trip_through_the_catalog() {
        let inventory = canonical_option_inventory();
        let catalog = PathCatalog::new(inventory.iter().map(|descriptor| descriptor.path));
        for descriptor in inventory {
            let parsed = catalog
                .parse(descriptor.path)
                .unwrap_or_else(|error| panic!("{}: {error}", descriptor.path));
            assert_eq!(parsed.to_string(), descriptor.path);
        }
    }
}
