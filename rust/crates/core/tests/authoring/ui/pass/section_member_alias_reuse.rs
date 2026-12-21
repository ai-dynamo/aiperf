// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two sections in one owner block may reuse the same member alias: member
//! aliases decode inside their generated section struct, so
//! `resetKvCache.timeout_seconds` and `serverProfiler.timeout_seconds` do not
//! collide even though the alias spelling repeats across sections. The
//! block-level duplicate-spelling gate scopes member aliases by their
//! canonical key's section prefix. Both sections are YAML-only unions (no
//! `wire =` and no CLI surface: the wire struct names the CLI overlay
//! construction's payload, so a CLI-less section must not declare one). The
//! generated `#[cfg(test)]` descriptor tests cannot compile under trybuild
//! (fixtures build as bins without `--test`); they are exercised through
//! `aiperf`'s own test build instead. The macro expansion refers to the
//! declaring crate's modules through `crate::` paths, so this fixture
//! supplies minimal stand-ins for the modules `aiperf` provides in
//! production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Clone, Debug, Default)]
    pub(crate) struct ResetKvCacheConfig {
        pub(crate) timeout_seconds: Option<f64>,
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct ServerProfilerConfig {
        pub(crate) timeout_seconds: Option<f64>,
    }

    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) reset_kv_cache: Option<ResetKvCacheConfig>,
        pub(crate) server_profiler: Option<ServerProfilerConfig>,
    }

    pub(crate) enum EndpointOverlay {
        ResetKvCache(Option<ResetKvCacheConfig>),
        ServerProfiler(Option<ServerProfilerConfig>),
    }

    pub(crate) enum CanonicalOverlay {
        Endpoint(EndpointOverlay),
    }
}

/// Stand-in for `aiperf`'s `ConfigBoolOr` untagged union.
mod config_shapes {
    #[derive(Clone, Debug, serde::Deserialize)]
    #[serde(untagged)]
    pub(crate) enum ConfigBoolOr<T> {
        Flag(bool),
        Config(T),
    }
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        section(
            key = "resetKvCache",
            union = bool_or,
        );

        section(
            key = "serverProfiler",
            union = bool_or,
        );

        /// The reset hook's timeout, aliased `timeout_seconds` inside the
        /// `resetKvCache` section struct.
        #[option(
            yaml(canonical = "resetKvCache.timeoutSeconds", aliases = ["timeout_seconds"]),
            absence = grouped(reset_kv_cache_section_default),
            validate = validate_timeout_seconds,
            auto = literal,
            samples(
                yaml_valid = ["30"],
                yaml_invalid = ["-1"],
            ),
        )]
        reset_kv_cache_timeout_seconds: f64;

        /// The profiler hook's timeout, reusing the `timeout_seconds` alias
        /// inside the `serverProfiler` section struct.
        #[option(
            yaml(canonical = "serverProfiler.timeoutSeconds", aliases = ["timeout_seconds"]),
            absence = grouped(server_profiler_section_default),
            validate = validate_timeout_seconds,
            auto = literal,
            samples(
                yaml_valid = ["30"],
                yaml_invalid = ["-1"],
            ),
        )]
        server_profiler_timeout_seconds: f64;
    }

    #[allow(dead_code)]
    pub(crate) fn reset_kv_cache_section_default() -> super::canonical_plan::ResetKvCacheConfig {
        super::canonical_plan::ResetKvCacheConfig::default()
    }

    #[allow(dead_code)]
    pub(crate) fn server_profiler_section_default() -> super::canonical_plan::ServerProfilerConfig {
        super::canonical_plan::ServerProfilerConfig::default()
    }

    fn validate_timeout_seconds(value: &f64) -> anyhow::Result<()> {
        anyhow::ensure!(
            value.is_finite() && *value > 0.0,
            "timeoutSeconds must be a positive finite number"
        );
        Ok(())
    }
}

fn main() {
    // The shared alias spelling decodes into each section independently.
    let yaml: endpoint::CanonicalEndpointYaml = serde_json::from_str(
        r#"{"resetKvCache": {"timeout_seconds": 5}, "serverProfiler": {"timeoutSeconds": 9}}"#,
    )
    .unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    yaml.apply(&mut endpoint).unwrap();
    assert_eq!(
        endpoint
            .reset_kv_cache
            .expect("reset section")
            .timeout_seconds,
        Some(5.0)
    );
    assert_eq!(
        endpoint
            .server_profiler
            .expect("profiler section")
            .timeout_seconds,
        Some(9.0)
    );

    // Inventory: two member descriptors plus the two section entries; each
    // member descriptor keeps its own section-scoped alias.
    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 4);
}
