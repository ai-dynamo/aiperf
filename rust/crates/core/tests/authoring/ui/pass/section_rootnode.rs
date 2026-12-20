// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A non-union `section(...)` on a RootNode-shape owner: the benchmark
//! owner's metadata shape. The section apply assigns through the resolved
//! field's `config` slot (`config.metadata.config.get_or_insert_with(..)`),
//! lifting the bare-dotted-key RootNode rejection for the declared section.
//! The generated `#[cfg(test)]` descriptor tests cannot compile under
//! trybuild (fixtures build as bins without `--test`); they are exercised
//! through `aiperf`'s own test build instead. The macro expansion
//! refers to the declaring crate's modules through `crate::` paths, so this
//! fixture supplies minimal stand-ins for the modules `aiperf` provides
//! in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    /// Stand-in for the config/CLI replacement-root pair: the authored YAML
    /// value lands in `config`, the CLI overlay's apply arm lands in `cli`,
    /// and materialization resolves `cli` over `config`.
    pub(crate) struct RootNode<T> {
        pub(crate) config: Option<T>,
        pub(crate) cli: Option<T>,
    }

    impl<T> Default for RootNode<T> {
        fn default() -> Self {
            Self {
                config: None,
                cli: None,
            }
        }
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct Metadata {
        pub(crate) hardware: Option<String>,
        pub(crate) endpoint_placement: Option<String>,
    }

    #[derive(Default)]
    pub(crate) struct PartialConfig {
        pub(crate) metadata: RootNode<Metadata>,
    }

    pub(crate) enum CanonicalOverlay {
        Document(DocumentSection),
    }

    pub(crate) enum DocumentSection {
        Metadata(Metadata),
    }
}

mod benchmark {
    use super::canonical_options;

    canonical_options! {
        owner = benchmark;

        section(key = "metadata");

        /// Hardware the benchmark ran on (recorded into run metadata).
        #[option(
            yaml(canonical = "metadata.hardware"),
            transform = trim_hardware,
            absence = grouped(metadata_section_default),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["gb200"],
                yaml_invalid = ["1"],
            ),
        )]
        metadata_hardware: Option<String>;

        /// Endpoint placement descriptor (recorded into run metadata).
        #[option(
            yaml(canonical = "metadata.endpointPlacement"),
            absence = grouped(metadata_section_default),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["colocated"],
                yaml_invalid = ["1"],
            ),
        )]
        metadata_endpoint_placement: Option<String>;
    }

    /// Descriptor record of the section's wire-struct default owner.
    #[allow(dead_code)]
    pub(crate) fn metadata_section_default() -> super::canonical_plan::Metadata {
        super::canonical_plan::Metadata::default()
    }

    fn trim_hardware(value: &Option<String>) -> Option<String> {
        value.as_ref().map(|value| value.trim().to_owned())
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }
}

fn main() {
    // The section applies through the resolved RootNode field's `config`
    // slot, leaving the `cli` slot untouched.
    let yaml: benchmark::CanonicalBenchmarkYaml = serde_json::from_str(
        r#"{"metadata": {"hardware": " gb200 ", "endpointPlacement": "colocated"}}"#,
    )
    .unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    let operations = yaml.apply(&mut config).unwrap();
    assert!(
        config.metadata.config.is_none(),
        "YAML decoding must not mutate the base"
    );
    assert_eq!(operations.len(), 1);
    let (
        key,
        canonical_plan::CanonicalOverlay::Document(canonical_plan::DocumentSection::Metadata(
            value,
        )),
    ) = operations.into_iter().next().unwrap();
    assert_eq!(key, "benchmark.metadata");
    config.metadata.config = Some(value);
    let metadata = config.metadata.config.as_ref().expect("config slot set");
    assert_eq!(metadata.hardware.as_deref(), Some("gb200"));
    assert_eq!(metadata.endpoint_placement.as_deref(), Some("colocated"));
    assert!(config.metadata.cli.is_none());

    // A present section with every member omitted still materializes the
    // section default in the `config` slot; the absent section stores
    // nothing.
    let empty_section: benchmark::CanonicalBenchmarkYaml =
        serde_json::from_str(r#"{"metadata": {}}"#).unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    let operations = empty_section.apply(&mut config).unwrap();
    assert!(config.metadata.config.is_none());
    assert_eq!(operations.len(), 1);
    let (
        key,
        canonical_plan::CanonicalOverlay::Document(canonical_plan::DocumentSection::Metadata(
            value,
        )),
    ) = operations.into_iter().next().unwrap();
    assert_eq!(key, "benchmark.metadata");
    config.metadata.config = Some(value);
    let metadata = config
        .metadata
        .config
        .as_ref()
        .expect("a present section authors its default");
    assert_eq!(metadata.hardware, None);
    let absent: benchmark::CanonicalBenchmarkYaml = serde_json::from_str(r"{}").unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    assert!(absent.apply(&mut config).unwrap().is_empty());
    assert!(config.metadata.config.is_none());

    // The closed section fragment denies unknown member keys.
    assert!(
        serde_json::from_str::<benchmark::CanonicalBenchmarkYaml>(r#"{"metadata": {"bogus": 1}}"#)
            .is_err()
    );

    // Inventory: two member descriptors plus the section's own entry; a
    // non-union section's absence is the documentary section-key policy
    // record.
    assert_eq!(benchmark::BENCHMARK_CANONICAL_OPTIONS.len(), 3);
    let section = &benchmark::BENCHMARK_CANONICAL_OPTIONS[2];
    assert_eq!(section.field, "metadata");
    assert_eq!(section.rust_type, "CanonicalBenchmarkMetadataYaml");
    assert!(section.cli.is_none());
    assert!(matches!(
        section.absence,
        aiperf_core::config::authoring::descriptor::CanonicalAbsencePolicy::Grouped("metadata")
    ));
    assert_eq!(
        benchmark::BENCHMARK_CANONICAL_SECTIONS,
        &[("metadata", &[][..])]
    );
}
