// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 decode registry and accepted-key tree walk.
//!
//! `CONFIG_DECODE_STRUCTS` is a linkme distributed slice the `ConfigDecodeKeys`
//! derive (in `aiperf-macros`) registers each Config-v2 decode type's
//! accepted keys into — including two-stage capture structs, which declare
//! their `split_into` targets so the walk sees through the raw capture to both
//! closed sides.
//!
//! Authoring metadata only: no runtime hot-path reads, deterministic order at
//! comparison time, and no public API surface beyond what its consumers read.

#[cfg(any(test, feature = "test-util"))]
use std::collections::BTreeMap;

use linkme::distributed_slice;

/// One Config-v2 decode type's accepted-key metadata, emitted by
/// `#[derive(ConfigDecodeKeys)]` with an explicit slice owner.
#[doc(hidden)]
#[derive(Debug)]
pub struct ConfigDecodeStruct {
    /// Rust type name; the tree walk recurses when a field's `value_type`
    /// matches a registered `type_name`.
    pub type_name: &'static str,
    /// Accepted named fields (empty for tagged enums and two-stage
    /// captures).
    pub fields: &'static [ConfigDecodeField],
    /// Tagged-enum metadata (`#[serde(tag = ...)]`); `None` for structs.
    pub tag: Option<ConfigDecodeTag>,
    /// Two-stage capture split targets. When non-empty the struct decodes
    /// its section map into each named decode type at the same path (e.g.
    /// `ConfigEndpointCapture` splits into `ConfigEndpoint` plus the
    /// canonical fragment), and the walk enumerates each target's accepted
    /// keys here instead of `fields`.
    pub split_into: &'static [&'static str],
}

/// One accepted field key on a decode struct.
#[doc(hidden)]
#[derive(Debug)]
pub struct ConfigDecodeField {
    /// Canonical accepted key: explicit `rename`, else the container
    /// `rename_all` rule applied to the field name, else the field name.
    pub key: &'static str,
    /// Additional accepted spellings (`#[serde(alias = ...)]`).
    pub aliases: &'static [&'static str],
    /// Innermost field type name after unwrapping
    /// `Option`/`Vec`/`Box`/`OneOrMany`/`ConfigBoolOr` and map levels.
    pub value_type: &'static str,
    /// Key-grammar shape of the field.
    pub shape: ConfigDecodeShape,
    /// True when the field decodes a list (`Vec`/`OneOrMany`).
    pub list: bool,
    /// Dynamic map-key levels (`BTreeMap`/`HashMap`/`serde_json::Map`).
    pub map_depth: u8,
    /// True when a `ConfigBoolOr` wrapper admits a bare `bool` shorthand.
    pub bool_or: bool,
    /// True when the field is required at decode time (no default, not
    /// `Option`).
    pub required: bool,
}

/// How a decoded field participates in the accepted-key tree.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfigDecodeShape {
    /// Scalar or nested closed decode type; the walk recurses when
    /// `value_type` names a registered struct.
    Leaf,
    /// Open bag (`serde_json::Value` payload, or a map with scalar/`Value`
    /// values): arbitrary keys, excluded from key completeness but requiring
    /// an explicit registry exclusion.
    Open,
    /// Dynamic map-key level(s) whose values are a closed decode struct; the
    /// walk recurses into `value_type` at the same path.
    MapOf,
}

/// Tagged-enum accepted-key metadata.
#[doc(hidden)]
#[derive(Debug)]
pub struct ConfigDecodeTag {
    /// The tag key (e.g. `type`).
    pub key: &'static str,
    /// One entry per variant.
    pub variants: &'static [ConfigDecodeVariant],
}

/// One tagged-enum variant.
#[doc(hidden)]
#[derive(Debug)]
pub struct ConfigDecodeVariant {
    /// Accepted tag value after variant `rename`/`rename_all` rules.
    pub tag_value: &'static str,
    /// Newtype payload type name (`""` for unit and struct variants).
    pub payload: &'static str,
    /// Struct-variant fields (empty otherwise).
    pub fields: &'static [ConfigDecodeField],
}

/// Static Config-v2 decode-type key enumerations linked into this crate.
#[doc(hidden)]
#[distributed_slice]
pub static CONFIG_DECODE_STRUCTS: [ConfigDecodeStruct];

/// One enumerated node of the Config-v2 accepted-key tree.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodePathEntry {
    /// Raw decode path: dot-separated canonical keys, `[]` on list segments,
    /// one `*` segment per dynamic map-key level.
    pub path: String,
    /// Accepted-key shape of the field at this path.
    pub shape: ConfigDecodeShape,
    /// Innermost value type name after wrapper and map unwrapping.
    pub value_type: &'static str,
    /// True when the field admits a bare `bool` shorthand.
    pub bool_or: bool,
    /// True when decode requires the key.
    pub required: bool,
    /// True when the walk enumerated children under this path.
    pub interior: bool,
    /// Additional accepted spellings for the final segment.
    pub aliases: Vec<String>,
}

/// Enumerate every accepted-key path under the Config-v2 document root,
/// depth-first in declaration order. The root is the two-stage document
/// capture, whose `split_into` targets enumerate the regular document keys
/// and the document root's canonical options at the same path.
#[doc(hidden)]
pub fn enumerate_decode_paths() -> Vec<DecodePathEntry> {
    walk_decode_paths_from("ConfigV2DocumentCapture")
}

/// Enumerate accepted-key paths under any registered decode type.
#[doc(hidden)]
#[expect(
    clippy::panic,
    reason = "fail closed: an unregistered decode root is a broken declaration"
)]
pub fn walk_decode_paths_from(root_type: &str) -> Vec<DecodePathEntry> {
    let root = find_decode_struct(root_type)
        .unwrap_or_else(|| panic!("{root_type} is not a registered Config-v2 decode type"));
    let mut entries = Vec::new();
    let mut stack = vec![root.type_name];
    walk_decode_type(root, "", &mut stack, &mut entries);
    dedupe_decode_paths(&mut entries);
    entries
}

fn find_decode_struct(type_name: &str) -> Option<&'static ConfigDecodeStruct> {
    CONFIG_DECODE_STRUCTS
        .iter()
        .find(|entry| entry.type_name == type_name)
}

fn join_decode_path(prefix: &str, segment: &str) -> String {
    if prefix.is_empty() {
        segment.to_owned()
    } else {
        format!("{prefix}.{segment}")
    }
}

#[expect(
    clippy::panic,
    reason = "fail closed: a two-stage capture splitting into an unregistered decode type is a broken declaration"
)]
fn walk_decode_type(
    target: &'static ConfigDecodeStruct,
    prefix: &str,
    stack: &mut Vec<&'static str>,
    entries: &mut Vec<DecodePathEntry>,
) {
    if !target.split_into.is_empty() {
        // Two-stage capture: the section map is split and decoded into each
        // named target at this same path, so the walk enumerates every
        // target's accepted keys here. An unregistered target is a broken
        // declaration, not an opaque leaf: fail closed.
        for name in target.split_into {
            let split = find_decode_struct(name).unwrap_or_else(|| {
                panic!(
                    "Config-v2 two-stage capture {} splits into unregistered decode type {name}",
                    target.type_name
                )
            });
            walk_decode_child(split, prefix, stack, entries);
        }
        return;
    }
    if let Some(tag) = &target.tag {
        // Internally tagged enums decode the variant fields at the same
        // level as the tag key, so variant children join the parent's path.
        entries.push(DecodePathEntry {
            path: join_decode_path(prefix, tag.key),
            shape: ConfigDecodeShape::Leaf,
            value_type: target.type_name,
            bool_or: false,
            required: false,
            interior: false,
            aliases: Vec::new(),
        });
        for variant in tag.variants {
            if !variant.payload.is_empty()
                && let Some(payload) = find_decode_struct(variant.payload)
            {
                walk_decode_child(payload, prefix, stack, entries);
            }
            for field in variant.fields {
                walk_decode_field(field, prefix, stack, entries);
            }
        }
        return;
    }
    for field in target.fields {
        walk_decode_field(field, prefix, stack, entries);
    }
}

fn walk_decode_field(
    field: &'static ConfigDecodeField,
    prefix: &str,
    stack: &mut Vec<&'static str>,
    entries: &mut Vec<DecodePathEntry>,
) {
    let segment = if field.list {
        format!("{}[]", field.key)
    } else {
        field.key.to_owned()
    };
    let path = join_decode_path(prefix, &segment);
    let aliases = field
        .aliases
        .iter()
        .map(|alias| (*alias).to_owned())
        .collect();
    match field.shape {
        ConfigDecodeShape::Open => entries.push(DecodePathEntry {
            path,
            shape: ConfigDecodeShape::Open,
            value_type: field.value_type,
            bool_or: field.bool_or,
            required: field.required,
            interior: false,
            aliases,
        }),
        ConfigDecodeShape::MapOf => {
            entries.push(DecodePathEntry {
                path: path.clone(),
                shape: ConfigDecodeShape::MapOf,
                value_type: field.value_type,
                bool_or: false,
                required: field.required,
                interior: true,
                aliases,
            });
            if let Some(target) = find_decode_struct(field.value_type) {
                let mut dynamic = path;
                for _ in 0..field.map_depth {
                    dynamic.push_str(".*");
                }
                walk_decode_child(target, &dynamic, stack, entries);
            }
        }
        ConfigDecodeShape::Leaf => {
            let interior = find_decode_struct(field.value_type);
            if let Some(target) = interior {
                entries.push(DecodePathEntry {
                    path: path.clone(),
                    shape: ConfigDecodeShape::Leaf,
                    value_type: field.value_type,
                    bool_or: field.bool_or,
                    required: field.required,
                    interior: true,
                    aliases,
                });
                walk_decode_child(target, &path, stack, entries);
            } else {
                entries.push(DecodePathEntry {
                    path,
                    shape: ConfigDecodeShape::Leaf,
                    value_type: field.value_type,
                    bool_or: field.bool_or,
                    required: field.required,
                    interior: false,
                    aliases,
                });
            }
        }
    }
}

fn walk_decode_child(
    target: &'static ConfigDecodeStruct,
    prefix: &str,
    stack: &mut Vec<&'static str>,
    entries: &mut Vec<DecodePathEntry>,
) {
    assert!(
        !stack.contains(&target.type_name),
        "recursive Config-v2 decode type {} at `{prefix}`",
        target.type_name
    );
    stack.push(target.type_name);
    walk_decode_type(target, prefix, stack, entries);
    stack.pop();
}

/// Merge entries sharing one raw path (tagged-enum siblings can repeat field
/// spellings): `required` keeps the weakest claim, the rest union.
fn dedupe_decode_paths(entries: &mut Vec<DecodePathEntry>) {
    let mut deduped: Vec<DecodePathEntry> = Vec::with_capacity(entries.len());
    for entry in entries.drain(..) {
        if let Some(existing) = deduped
            .iter_mut()
            .find(|candidate| candidate.path == entry.path)
        {
            existing.required = existing.required && entry.required;
            existing.bool_or = existing.bool_or || entry.bool_or;
            existing.interior = existing.interior || entry.interior;
            for alias in entry.aliases {
                if !existing.aliases.contains(&alias) {
                    existing.aliases.push(alias);
                }
            }
        } else {
            deduped.push(entry);
        }
    }
    *entries = deduped;
}

/// Collapse the accepted dual containers onto their canonical decode paths:
/// `benchmark.datasets[]` authors the same structures as `benchmark.dataset`,
/// and `benchmark.profiling[]` / `benchmark.warmup[]` author
/// `benchmark.phases[]`. The schema also advertises the non-list object forms
/// `benchmark.profiling` / `benchmark.warmup` / `benchmark.phases` for the
/// same structures (`OneOrMany<CanonicalPhaseYaml>` accepts a single phase object);
/// those spellings canonicalize onto `benchmark.phases[]` as well. The `[]`
/// and non-list spellings are disjoint: prefix matching anchors on a trailing
/// dot, which never matches a `[` segment.
#[doc(hidden)]
#[cfg(any(test, feature = "test-util"))]
pub fn canonical_decode_path(path: &str) -> String {
    for (dual, canonical) in [
        ("benchmark.datasets[]", "benchmark.dataset"),
        ("benchmark.profiling[]", "benchmark.phases[]"),
        ("benchmark.warmup[]", "benchmark.phases[]"),
        ("benchmark.profiling", "benchmark.phases[]"),
        ("benchmark.warmup", "benchmark.phases[]"),
        ("benchmark.phases", "benchmark.phases[]"),
    ] {
        if path == dual {
            return canonical.to_owned();
        }
        let prefix = format!("{dual}.");
        if let Some(rest) = path.strip_prefix(&prefix) {
            return format!("{canonical}.{rest}");
        }
    }
    path.to_owned()
}

/// Canonicalize an enumerated decode tree and index it by canonical path.
/// Dual-container collisions merge like [`dedupe_decode_paths`]; the first
/// raw spelling in walk order supplies the value metadata.
#[doc(hidden)]
#[cfg(any(test, feature = "test-util"))]
pub fn canonical_decode_paths(entries: &[DecodePathEntry]) -> BTreeMap<String, DecodePathEntry> {
    let mut merged: BTreeMap<String, DecodePathEntry> = BTreeMap::new();
    for entry in entries {
        let canonical = canonical_decode_path(&entry.path);
        match merged.entry(canonical) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(entry.clone());
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                let existing = slot.get_mut();
                existing.required = existing.required && entry.required;
                existing.bool_or = existing.bool_or || entry.bool_or;
                existing.interior = existing.interior || entry.interior;
                for alias in &entry.aliases {
                    if !existing.aliases.contains(alias) {
                        existing.aliases.push(alias.clone());
                    }
                }
            }
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    //! Fixture coverage for the derive's key enumeration: known renames,
    //! aliases, containers, open bags, and tagged-enum payloads, checked
    //! against the registrations this test build links in.

    use super::*;
    mod wrapper_path {
        use aiperf_core::config as descriptor_owner;

        aiperf_core::canonical_options! {
            owner = compare;
            #[option(cli(long = "verbose", shape = switch, help = "Verbose output"))]
            verbose: bool;
        }

        #[test]
        fn wrapper_resolves_descriptor_paths_through_dollar_crate() {
            let descriptors: &[descriptor_owner::authoring::descriptor::CanonicalOptionDescriptor] = COMPARE_CANONICAL_OPTIONS;
            assert_eq!(descriptors.len(), 1);
            assert_eq!(descriptors[0].path, "compare.verbose");
            assert_eq!(descriptors[0].cli.unwrap().long, "verbose");
            assert!(!CanonicalCompareArgs::default().verbose);
        }
    }

    use crate::resolve::options::option_surface as metadata_owner;
    use aiperf_macros::ConfigDecodeKeys;

    #[derive(ConfigDecodeKeys)]
    #[config_decode_keys(owner = metadata_owner)]
    struct ExplicitOwnerFixture {
        value: Option<String>,
    }

    #[test]
    fn config_decode_keys_owner_path() {
        let fixture = ExplicitOwnerFixture { value: None };
        assert!(fixture.value.is_none());
        let records: Vec<_> = CONFIG_DECODE_STRUCTS
            .iter()
            .filter(|entry| entry.type_name == "ExplicitOwnerFixture")
            .collect();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].fields.len(), 1);
        assert_eq!(records[0].fields[0].key, "value");
        assert!(!records[0].fields[0].required);
    }

    use serde::Deserialize;

    #[derive(Deserialize, ConfigDecodeKeys)]
    #[config_decode_keys(owner = crate::resolve::options::option_surface)]
    #[serde(deny_unknown_fields, rename_all = "camelCase")]
    #[allow(dead_code)]
    struct FixtureOuter {
        #[serde(rename = "explicit")]
        renamed: Option<bool>,
        #[serde(default, alias = "legacyAlias", alias = "olderAlias")]
        with_aliases: Option<String>,
        required_scalar: u64,
        #[serde(default)]
        nested: Option<FixtureInner>,
        #[serde(default)]
        listed: Vec<FixtureInner>,
        #[serde(default)]
        mapped: std::collections::BTreeMap<String, FixtureInner>,
        #[serde(default)]
        bag: std::collections::BTreeMap<String, String>,
        #[serde(default)]
        opaque: Option<serde_json::Value>,
        #[serde(default)]
        toggle: Option<ConfigBoolOr<FixtureInner>>,
        #[serde(default)]
        captured: Option<FixtureCapture>,
        #[serde(skip)]
        skipped: Option<bool>,
    }

    /// Two-stage capture fixture mirroring `ConfigEndpointCapture`: the raw
    /// section map stays opaque and the decode splits into the named closed
    /// targets at the same path. The derive skips field enumeration for a
    /// split struct, so the `flatten` attribute never reaches key analysis.
    #[derive(Deserialize, ConfigDecodeKeys)]
    #[config_decode_keys(owner = crate::resolve::options::option_surface)]
    #[config_decode(split_into(FixtureInner, FixtureTagged))]
    #[allow(dead_code)]
    struct FixtureCapture {
        #[serde(flatten)]
        captured: serde_json::Map<String, serde_json::Value>,
    }

    #[derive(Deserialize, ConfigDecodeKeys)]
    #[config_decode_keys(owner = crate::resolve::options::option_surface)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct FixtureInner {
        #[serde(default)]
        leaf_value: i64,
    }

    /// Stand-in for the real `ConfigBoolOr` wrapper so the fixture does not
    /// depend on profile-internal types.
    #[derive(Deserialize)]
    #[serde(untagged)]
    #[allow(dead_code)]
    enum ConfigBoolOr<T> {
        Flag(bool),
        Config(T),
    }

    #[derive(Deserialize, ConfigDecodeKeys)]
    #[config_decode_keys(owner = crate::resolve::options::option_surface)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    #[allow(dead_code)]
    enum FixtureTagged {
        SimpleNewtype(FixtureInner),
        StructVariant {
            #[serde(default, alias = "oldName")]
            some_field: Option<String>,
        },
        #[serde(rename = "custom_unit")]
        RenamedUnit,
    }

    fn registration(type_name: &str) -> &'static ConfigDecodeStruct {
        CONFIG_DECODE_STRUCTS
            .iter()
            .find(|entry| entry.type_name == type_name)
            .unwrap_or_else(|| panic!("{type_name} must be registered"))
    }

    fn field<'a>(registration: &'a ConfigDecodeStruct, key: &str) -> &'a ConfigDecodeField {
        registration
            .fields
            .iter()
            .find(|field| field.key == key)
            .unwrap_or_else(|| panic!("{registration:?} must accept `{key}`"))
    }

    #[test]
    fn fixture_struct_enumerates_known_renames_aliases_and_shapes() {
        let outer = registration("FixtureOuter");

        let renamed = field(outer, "explicit");
        assert_eq!(renamed.value_type, "bool");
        assert_eq!(renamed.shape, ConfigDecodeShape::Leaf);
        assert!(!renamed.required);

        let with_aliases = field(outer, "withAliases");
        assert_eq!(with_aliases.aliases, &["legacyAlias", "olderAlias"]);
        assert_eq!(with_aliases.value_type, "String");

        let required_scalar = field(outer, "requiredScalar");
        assert!(required_scalar.required);
        assert_eq!(required_scalar.value_type, "u64");

        let nested = field(outer, "nested");
        assert_eq!(nested.value_type, "FixtureInner");
        assert_eq!(nested.shape, ConfigDecodeShape::Leaf);
        assert!(!nested.list);

        let listed = field(outer, "listed");
        assert_eq!(listed.value_type, "FixtureInner");
        assert!(listed.list);

        let mapped = field(outer, "mapped");
        assert_eq!(mapped.value_type, "FixtureInner");
        assert_eq!(mapped.shape, ConfigDecodeShape::MapOf);
        assert_eq!(mapped.map_depth, 1);

        let bag = field(outer, "bag");
        assert_eq!(bag.shape, ConfigDecodeShape::Open);

        let opaque = field(outer, "opaque");
        assert_eq!(opaque.shape, ConfigDecodeShape::Open);

        let toggle = field(outer, "toggle");
        assert_eq!(toggle.value_type, "FixtureInner");
        assert!(toggle.bool_or);

        assert!(
            outer.fields.iter().all(|field| field.key != "skipped"),
            "serde(skip) fields are not accepted keys: {outer:?}"
        );

        let inner = registration("FixtureInner");
        assert_eq!(inner.fields.len(), 1);
        assert_eq!(inner.fields[0].key, "leaf_value");
        assert!(inner.split_into.is_empty());
    }

    #[test]
    fn capture_registration_declares_split_targets_instead_of_fields() {
        let capture = registration("FixtureCapture");
        assert!(capture.fields.is_empty());
        assert!(capture.tag.is_none());
        assert_eq!(capture.split_into, &["FixtureInner", "FixtureTagged"]);
    }

    #[test]
    fn fixture_tagged_enum_enumerates_tag_values_and_payloads() {
        let tagged = registration("FixtureTagged");
        let tag = tagged.tag.as_ref().expect("tagged enum metadata");
        assert_eq!(tag.key, "kind");
        assert_eq!(tag.variants.len(), 3);

        let newtype = &tag.variants[0];
        assert_eq!(newtype.tag_value, "simple_newtype");
        assert_eq!(newtype.payload, "FixtureInner");
        assert!(newtype.fields.is_empty());

        let struct_variant = &tag.variants[1];
        assert_eq!(struct_variant.tag_value, "struct_variant");
        assert_eq!(struct_variant.payload, "");
        assert_eq!(struct_variant.fields.len(), 1);
        assert_eq!(struct_variant.fields[0].key, "some_field");
        assert_eq!(struct_variant.fields[0].aliases, &["oldName"]);

        let unit = &tag.variants[2];
        assert_eq!(unit.tag_value, "custom_unit");
        assert_eq!(unit.payload, "");
        assert!(unit.fields.is_empty());
    }

    fn walked<'a>(entries: &'a [DecodePathEntry], path: &str) -> &'a DecodePathEntry {
        entries
            .iter()
            .find(|entry| entry.path == path)
            .unwrap_or_else(|| panic!("walk must enumerate `{path}`: {entries:?}"))
    }

    #[test]
    fn walk_enumerates_fixture_tree_paths() {
        let entries = walk_decode_paths_from("FixtureOuter");

        let renamed = walked(&entries, "explicit");
        assert_eq!(renamed.value_type, "bool");
        assert!(!renamed.interior);

        let with_aliases = walked(&entries, "withAliases");
        assert_eq!(with_aliases.aliases, ["legacyAlias", "olderAlias"]);

        assert!(walked(&entries, "requiredScalar").required);

        let nested = walked(&entries, "nested");
        assert!(nested.interior);
        assert_eq!(nested.value_type, "FixtureInner");
        walked(&entries, "nested.leaf_value");

        let listed = walked(&entries, "listed[]");
        assert!(listed.interior);
        walked(&entries, "listed[].leaf_value");

        let mapped = walked(&entries, "mapped");
        assert_eq!(mapped.shape, ConfigDecodeShape::MapOf);
        assert!(mapped.interior);
        walked(&entries, "mapped.*.leaf_value");

        assert_eq!(walked(&entries, "bag").shape, ConfigDecodeShape::Open);
        assert!(!walked(&entries, "bag").interior);
        assert_eq!(walked(&entries, "opaque").shape, ConfigDecodeShape::Open);

        let toggle = walked(&entries, "toggle");
        assert!(toggle.bool_or);
        assert!(toggle.interior);
        walked(&entries, "toggle.leaf_value");

        let captured = walked(&entries, "captured");
        assert!(captured.interior);
        assert_eq!(captured.value_type, "FixtureCapture");
        // Both split targets enumerate at the capture's path: the struct
        // target's field and the tagged target's tag and variant children
        // (the tagged payload's `leaf_value` dedupes onto the same path).
        walked(&entries, "captured.leaf_value");
        walked(&entries, "captured.kind");
        walked(&entries, "captured.some_field");

        assert!(
            entries.iter().all(|entry| entry.path != "skipped"),
            "skipped fields are not enumerated: {entries:?}"
        );
    }

    #[test]
    fn walk_enumerates_tagged_enum_tag_and_variant_children() {
        let entries = walk_decode_paths_from("FixtureTagged");

        let tag = walked(&entries, "kind");
        assert_eq!(tag.value_type, "FixtureTagged");
        assert!(!tag.interior);

        walked(&entries, "leaf_value");
        let some_field = walked(&entries, "some_field");
        assert_eq!(some_field.aliases, ["oldName"]);

        assert_eq!(entries.len(), 3, "unit variants add no keys: {entries:?}");
    }

    #[test]
    fn canonical_paths_collapse_dual_containers() {
        assert_eq!(
            canonical_decode_path("benchmark.datasets[]"),
            "benchmark.dataset"
        );
        assert_eq!(
            canonical_decode_path("benchmark.datasets[].prompts.isl"),
            "benchmark.dataset.prompts.isl"
        );
        assert_eq!(
            canonical_decode_path("benchmark.profiling[].users"),
            "benchmark.phases[].users"
        );
        assert_eq!(
            canonical_decode_path("benchmark.warmup[].requests"),
            "benchmark.phases[].requests"
        );
        assert_eq!(
            canonical_decode_path("benchmark.phases[].users"),
            "benchmark.phases[].users"
        );
        assert_eq!(
            canonical_decode_path("benchmark.phases"),
            "benchmark.phases[]"
        );
        assert_eq!(
            canonical_decode_path("benchmark.phases.rateSeries.path"),
            "benchmark.phases[].rateSeries.path"
        );
        assert_eq!(
            canonical_decode_path("endpoint.timeout"),
            "endpoint.timeout"
        );
    }

    #[test]
    fn canonical_decode_paths_merge_dual_container_duplicates() {
        let entries = vec![
            DecodePathEntry {
                path: "benchmark.phases[].users".to_owned(),
                shape: ConfigDecodeShape::Leaf,
                value_type: "u32",
                bool_or: false,
                required: true,
                interior: false,
                aliases: vec![],
            },
            DecodePathEntry {
                path: "benchmark.profiling[].users".to_owned(),
                shape: ConfigDecodeShape::Leaf,
                value_type: "u32",
                bool_or: false,
                required: false,
                interior: false,
                aliases: vec!["concurrency".to_owned()],
            },
        ];
        let merged = canonical_decode_paths(&entries);
        let entry = merged
            .get("benchmark.phases[].users")
            .expect("dual containers merge onto the canonical path");
        assert_eq!(merged.len(), 1);
        assert!(!entry.required, "weakest required claim wins the merge");
        assert_eq!(entry.aliases, ["concurrency"]);
    }
}
