// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Build-independent plugin descriptors.
//!
//! Every built-in plugin registers one [`PluginDescriptor`] in
//! [`PLUGIN_DESCRIPTORS`] beside its typed registration. Planning reads a
//! descriptor (name, aliases, canonical options, whether it needs the live
//! engine) without linking the plugin's implementation, so a crate below the
//! plugin's owner can resolve and validate it. [`find`] looks one up by family
//! and authored spelling.
//!
//! Name and alias conflicts fail closed instead of selecting a descriptor by
//! link order. Every native descriptor is compiled into the binary: there is
//! no external plugin-package layer, so the oracle's priority and
//! package-over-builtin conflict resolver has no native subject. On a same-type
//! tie the oracle warns and resolves to the first registration; this port warns
//! and fails closed instead, so a conflicting lookup cannot succeed by link order.

use crate::config::authoring::descriptor::CanonicalOptionDescriptor;
use crate::registry::registry_id::normalize_ident;

/// The registry family a plugin belongs to.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PluginFamily {
    /// Inference endpoint.
    Endpoint,
    /// Dataset input format.
    DatasetFormat,
    /// Dataset sampler.
    Sampler,
    /// Workload.
    Workload,
    /// Result exporter.
    Exporter,
    /// Request transport.
    Transport,
    /// Alternate (non-HTTP) transport.
    AlternateTransport,
    /// Adaptive-scheduling actuator.
    Actuator,
    /// Distributed-execution hooks.
    DistributedHooks,
    /// OpenTelemetry live service.
    OtelLiveService,
    /// Graph input format.
    GraphFormat,
    /// Streaming source.
    StreamingSource,
    /// Streaming format.
    StreamingFormat,
    /// Accuracy benchmark.
    Accuracy,
}

/// What planning knows about one plugin without linking its implementation.
#[derive(Clone, Copy, Debug)]
pub struct PluginDescriptor {
    /// The family the plugin is registered in.
    pub family: PluginFamily,
    /// Canonical name.
    pub name: &'static str,
    /// Further accepted spellings.
    pub aliases: &'static [&'static str],
    /// Canonical options the plugin authors.
    pub options: &'static [CanonicalOptionDescriptor],
    /// Whether the plugin runs only in a build that links the live engine.
    pub live_only: bool,
}

impl PluginDescriptor {
    /// Whether `normalized` (already passed through [`normalize_ident`])
    /// names this descriptor or one of its aliases.
    fn answers_to(&self, normalized: &str) -> bool {
        std::iter::once(self.name)
            .chain(self.aliases.iter().copied())
            .any(|spelling| normalize_ident(spelling) == normalized)
    }
}

/// Every [`register_descriptor!`](crate::register_descriptor) declaration
/// linked into the running binary, in link order.
#[linkme::distributed_slice]
pub static PLUGIN_DESCRIPTORS: [PluginDescriptor];

/// The unique linked descriptor of `family` whose name or alias matches `name`
/// under the registry's normalized-identifier rule (Unicode-lowercased without
/// trimming, `-` folded to `_`). Returns `None` when no descriptor answers to
/// it, or when multiple descriptors conflict; conflicts also emit a warning.
pub fn find(family: PluginFamily, name: &str) -> Option<&'static PluginDescriptor> {
    find_in(&PLUGIN_DESCRIPTORS, family, name)
}

fn find_in<'a>(
    descriptors: &'a [PluginDescriptor],
    family: PluginFamily,
    name: &str,
) -> Option<&'a PluginDescriptor> {
    let normalized = normalize_ident(name);
    if normalized.is_empty() {
        return None;
    }
    let mut matches = descriptors
        .iter()
        .filter(|descriptor| descriptor.family == family && descriptor.answers_to(&normalized));
    let first = matches.next()?;
    if let Some(conflicting) = matches.next() {
        tracing::warn!(
            ?family,
            normalized_name = %normalized,
            first = first.name,
            conflicting = conflicting.name,
            "plugin descriptor name/alias conflict; refusing ambiguous lookup"
        );
        return None;
    }
    Some(first)
}

/// Register a [`PluginDescriptor`] literal in [`PLUGIN_DESCRIPTORS`].
///
/// The invoking crate depends on `linkme` directly (see
/// [`register!`](crate::register)).
///
/// ```
/// aiperf_core::register_descriptor!(aiperf_core::registry::descriptor::PluginDescriptor {
///     family: aiperf_core::registry::descriptor::PluginFamily::Sampler,
///     name: "doc-example",
///     aliases: &[],
///     options: &[],
///     live_only: false,
/// });
/// ```
#[macro_export]
macro_rules! register_descriptor {
    ($value:expr $(,)?) => {
        $crate::register! {
            slice: $crate::registry::descriptor::PLUGIN_DESCRIPTORS,
            ty: $crate::registry::descriptor::PluginDescriptor,
            value: $value
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::register_descriptor!(PluginDescriptor {
        family: PluginFamily::Sampler,
        name: "Unit-Fixture",
        aliases: &["unit-fixture-alias"],
        options: &[],
        live_only: false,
    });

    crate::register_descriptor!(PluginDescriptor {
        family: PluginFamily::Exporter,
        name: "unit_fixture",
        aliases: &[],
        options: &[],
        live_only: true,
    });

    #[test]
    fn find_resolves_alias() {
        let descriptor = find(PluginFamily::Sampler, "UNIT_FIXTURE-Alias").unwrap();
        assert_eq!(descriptor.name, "Unit-Fixture");
        assert_eq!(
            find(PluginFamily::Sampler, "unit_fixture").unwrap().name,
            "Unit-Fixture"
        );
    }

    #[test]
    fn find_rejects_padded_names_and_aliases() {
        assert!(find(PluginFamily::Sampler, " UNIT_FIXTURE-Alias ").is_none());
        assert!(find(PluginFamily::Sampler, " unit_fixture ").is_none());
    }

    #[test]
    fn duplicate_and_aliased_descriptors_fail_closed() {
        fn descriptor(name: &'static str, aliases: &'static [&'static str]) -> PluginDescriptor {
            PluginDescriptor {
                family: PluginFamily::Sampler,
                name,
                aliases,
                options: &[],
                live_only: false,
            }
        }

        let canonical = descriptor("canonical", &["shared"]);
        let aliased = descriptor("shared", &[]);
        for descriptors in [[canonical, aliased], [aliased, canonical]] {
            assert!(
                find_in(&descriptors, PluginFamily::Sampler, "shared").is_none(),
                "an alias onto another canonical name must not depend on link order"
            );
        }

        let duplicate = descriptor("canonical", &[]);
        assert!(find_in(&[canonical, duplicate], PluginFamily::Sampler, "canonical").is_none());
        assert_eq!(
            find_in(&[canonical], PluginFamily::Sampler, "shared")
                .unwrap()
                .name,
            "canonical"
        );
    }

    #[test]
    fn find_selects_by_family() {
        let descriptor = find(PluginFamily::Exporter, "unit-fixture").unwrap();
        assert_eq!(descriptor.family, PluginFamily::Exporter);
        assert!(descriptor.live_only);
    }

    #[test]
    fn find_unknown_is_none() {
        assert!(find(PluginFamily::Sampler, "no-such-plugin").is_none());
        assert!(find(PluginFamily::Endpoint, "unit_fixture").is_none());
        assert!(find(PluginFamily::Sampler, "   ").is_none());
    }
}
