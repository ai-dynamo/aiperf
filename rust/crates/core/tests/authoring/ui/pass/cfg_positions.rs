// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `cfg` propagation: an option gated by `#[cfg(any())]` must strip every
//! generated per-option surface — the Clap field, the YAML field, the
//! validate/apply/overlay segments, the descriptor entry, and the generated
//! test module. The gated declaration deliberately names functions that do
//! not exist, so a missing `cfg` on any generated surface fails this fixture.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    pub(crate) use aiperf_core::config::authoring::value::AuthoredValue;

    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) timeout_seconds: f64,
    }

    pub(crate) enum EndpointOverlay {
        TimeoutSeconds(AuthoredValue<f64>),
    }

    pub(crate) enum CanonicalOverlay {
        Endpoint(EndpointOverlay),
    }
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        /// Compile-time gated option; none of its surfaces exist in this build.
        #[cfg(any())]
        #[option(
            cli(
                long = "cfg-gated-option",
                help = "A cfg-gated option",
                validate = nonexistent_cli_validator
            ),
            yaml(canonical = "cfgGatedOption"),
            absence = default(nonexistent_default),
            validate = nonexistent_validate,
            auto = forbidden,
            samples(
                cli_valid = ["1"],
                cli_invalid = ["0"],
                yaml_valid = ["1"],
                yaml_invalid = ["-1"],
            ),
        )]
        cfg_gated_option: f64;
    }
}

fn main() {
    // With the only option gated out, the owner fragments still exist and
    // their validate/apply/overlay paths are inert.
    let args = endpoint::CanonicalEndpointArgs::default();
    args.validate().unwrap();
    assert!(args.overlays().is_empty());

    let yaml = endpoint::CanonicalEndpointYaml::default();
    let mut endpoint = canonical_plan::Endpoint::default();
    yaml.apply(&mut endpoint).unwrap();
    assert_eq!(endpoint.timeout_seconds, 0.0);

    assert!(endpoint::ENDPOINT_CANONICAL_OPTIONS.is_empty());
}
