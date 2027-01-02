// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clap value-grammar pin for the declared command surfaces.
//!
//! The option-surface gate proves the declarations and the clap surface
//! agree, but both are generated from the same declarations, so a grammar
//! change (a flipped `require_equals`, a dropped delimiter, a changed
//! `num_args`) moves both together without failing anything. This test pins
//! the parse-relevant clap settings of every mounted surface — spellings,
//! short and visible aliases, `num_args`, action, delimiter,
//! `require_equals`, hyphen and negative values, defaults, value names,
//! conflicts, and possible values — against the committed fixture
//! `fixtures/clap_surface_grammar.json`, byte for byte. A deliberate grammar
//! change re-blesses with `AIPERF_REGENERATE_CLAP_SURFACE_GRAMMAR=1` and
//! reviews the fixture diff (the same golden-file workflow as the
//! config-schema codegen gate). Parity with the oracle's cyclopts capture is
//! covered separately by `oracle_cli_surface_parity.rs`.

use std::collections::BTreeMap;

use aiperf::option_surface::declared_leaf_commands;
use aiperf::profile::{option_surface_gate_kube_command, option_surface_gate_profile_command};
use serde_json::{Map, Value, json};

const REGENERATE_ENV: &str = "AIPERF_REGENERATE_CLAP_SURFACE_GRAMMAR";

fn fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/clap_surface_grammar.json")
}

fn surfaces() -> BTreeMap<String, clap::Command> {
    let mut surfaces = BTreeMap::new();
    surfaces.insert(
        "profile".to_owned(),
        option_surface_gate_profile_command().expect("spawn option-surface gate worker"),
    );
    surfaces.insert(
        "kube profile".to_owned(),
        option_surface_gate_kube_command().expect("spawn option-surface gate worker"),
    );
    // Every declared leaf command's grammar is pinned, not only the
    // benchmark surfaces.
    for (path, command) in declared_leaf_commands() {
        let name = path.strip_prefix("aiperf ").unwrap_or(path).to_owned();
        surfaces.insert(name, command);
    }
    surfaces
}

/// The parse-relevant settings of one clap argument.
fn argument_grammar(command: &clap::Command, argument: &clap::Arg) -> Value {
    let num_args = argument
        .get_num_args()
        .map(|range| json!({"min": range.min_values(), "max": range.max_values()}));
    let possible_values: Vec<Value> = argument
        .get_possible_values()
        .into_iter()
        .filter(|value| !value.is_hide_set())
        .map(|value| json!(value.get_name()))
        .collect();
    let defaults: Vec<Value> = argument
        .get_default_values()
        .iter()
        .map(|value| json!(value.to_string_lossy()))
        .collect();
    let value_names: Vec<Value> = argument
        .get_value_names()
        .map(|names| names.iter().map(|name| json!(name.to_string())).collect())
        .unwrap_or_default();
    let mut conflicts: Vec<String> = command
        .get_arg_conflicts_with(argument)
        .into_iter()
        .map(|other| other.get_id().as_str().to_owned())
        .collect();
    conflicts.sort();
    json!({
        "id": argument.get_id().as_str(),
        "long": argument.get_long(),
        "short": argument.get_short().map(|short| short.to_string()),
        "visible_aliases": argument.get_visible_aliases().unwrap_or_default(),
        "visible_short_aliases": argument
            .get_visible_short_aliases()
            .map(|shorts| shorts.into_iter().map(|short| short.to_string()).collect::<Vec<_>>())
            .unwrap_or_default(),
        "num_args": num_args,
        "action": format!("{:?}", argument.get_action()),
        "require_equals": argument.is_require_equals_set(),
        "value_delimiter": argument.get_value_delimiter().map(|delimiter| delimiter.to_string()),
        "allow_hyphen_values": argument.is_allow_hyphen_values_set(),
        "allow_negative_numbers": argument.is_allow_negative_numbers_set(),
        "defaults": defaults,
        "value_names": value_names,
        "conflicts": conflicts,
        "possible_values": possible_values,
    })
}

/// The grammar of one surface: every argument's settings, keyed by id.
fn surface_grammar(command: &clap::Command) -> Value {
    let mut arguments = Map::new();
    for argument in command.get_arguments() {
        arguments.insert(
            argument.get_id().as_str().to_owned(),
            argument_grammar(command, argument),
        );
    }
    Value::Object(arguments)
}

fn grammar_document() -> Value {
    let mut document = Map::new();
    for (name, command) in surfaces() {
        document.insert(name, surface_grammar(&command));
    }
    Value::Object(document)
}

#[test]
fn clustered_arrival_shape_flags_are_mounted_on_profile_surfaces() {
    let surfaces = surfaces();
    for surface in ["profile", "kube profile"] {
        let command = &surfaces[surface];
        for flag in [
            "arrival-cluster-size",
            "arrival-cluster-span",
            "arrival-intensity-shape",
            "arrival-intensity-interval",
            "warmup-arrival-cluster-size",
            "warmup-arrival-cluster-span",
            "warmup-arrival-intensity-shape",
            "warmup-arrival-intensity-interval",
        ] {
            assert!(
                command
                    .get_arguments()
                    .any(|argument| argument.get_long() == Some(flag)),
                "{surface} must mount --{flag}"
            );
        }
    }
}

#[test]
fn clap_surface_grammar_matches_fixture() {
    let rendered = serde_json::to_string_pretty(&grammar_document())
        .expect("grammar document serializes")
        + "\n";
    if std::env::var_os(REGENERATE_ENV).as_deref() == Some(std::ffi::OsStr::new("1")) {
        std::fs::write(fixture_path(), &rendered).expect("write the grammar fixture");
        return;
    }
    let fixture = std::fs::read_to_string(fixture_path()).expect(
        "read the grammar fixture (generate it with `AIPERF_REGENERATE_CLAP_SURFACE_GRAMMAR=1 \
         cargo test -p aiperf --test integration clap_surface_grammar::`)",
    );
    assert_eq!(
        rendered, fixture,
        "clap surface grammar drifted from the committed fixture; if this is a deliberate \
         surface change, re-bless with \
         `{REGENERATE_ENV}=1 cargo test -p aiperf --test integration clap_surface_grammar::`"
    );
}
