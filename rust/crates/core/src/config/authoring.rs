// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical authoring vocabulary shared by every option declaration.
//!
//! Declarations (`aiperf-macros`, declared in the owner modules
//! under the `aiperf` binary's canonical-options modules) generate CLI, Config v2,
//! environment bindings, and descriptor inventories. [`value::AuthoredValue`]
//! tracks each field's authored state. [`source::Layer`], [`source::Spelling`],
//! and [`source::OpSource`] name the layer and authored spelling of every
//! operation the plan stack replays. [`path::OptionPath`] and its catalog
//! currently serve declaration checks and tests, not production sweep or
//! provenance routing.

pub mod cli;
pub mod descriptor;
pub mod path;
pub mod source;
pub mod value;

/// Declare canonical options using this crate's authoring vocabulary.
///
/// The invoking crate depends directly on `aiperf-macros`; the
/// procedural expansion receives the hygienic owner path, never a package name.
#[macro_export]
macro_rules! canonical_options {
    ($($body:tt)*) => {
        ::aiperf_macros::canonical_options! {
            owner_path = $crate::config::authoring;
            model_path = $crate::config::model;
            env_error_path = $crate::env::EnvError;
            $($body)*
        }
    };
}

#[cfg(test)]
mod tests {
    crate::canonical_options! {
        owner = compare;
        #[option(cli(long = "verbose", shape = switch, help = "Verbose output"))]
        verbose: bool;
    }

    #[test]
    fn wrapper_resolves_descriptor_paths_through_dollar_crate() {
        let descriptors: &[crate::config::authoring::descriptor::CanonicalOptionDescriptor] =
            COMPARE_CANONICAL_OPTIONS;
        assert_eq!(descriptors.len(), 1);
        assert_eq!(descriptors[0].path, "compare.verbose");
        assert_eq!(descriptors[0].cli.unwrap().long, "verbose");
        assert!(!CanonicalCompareArgs::default().verbose);
    }
}
