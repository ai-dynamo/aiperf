// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 wire-model <-> canonical-declaration coverage gate.
//!
//! Config v2 has four layers: the wire model (`BenchmarkConfig` in
//! `aiperf_core::config::model::config`, what the engine reads), the
//! canonical option declarations (the Config-v2 decode walk), the generated
//! schema, and the CRDs. The schema codegen gate pins declarations <-> schema
//! and the CRD gates pin schema <-> CRDs; nothing asserted that the wire model
//! and the declarations agree.
//!
//! A wire field the engine honours but no declaration authors is silently
//! unreachable from Config v2 and therefore from an `AIPerfJob` CR.
//! Such a field is absent from the benchmark root, the generated schema, and
//! the CRDs.
//!
//! This gate requires, at the benchmark root:
//!
//! 1. every `BenchmarkConfig` field has a same-named benchmark-root decode
//!    key, unless it is listed in [`WIRE_ONLY_EXEMPTIONS`] with a reason;
//! 2. every benchmark-root decode key names a `BenchmarkConfig` field, unless
//!    it is listed in [`AUTHORING_ONLY_KEYS`] with a reason;
//! 3. every exemption is live (a stale exemption fails), so the lists stay
//!    reviewable instead of accumulating dead entries.
//!
//! Scope: the benchmark root and the flat runtime section at both public
//! placements. Other nested sections need explicit mappings: authoring list
//! items and tagged unions diverge from their wire structs.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use aiperf_workloads::resolve::options::option_surface::enumerate_decode_paths;

/// Benchmark-root wire fields with no Config-v2 authoring key. Each entry is
/// `(field, reason)`; the reason is required and is reviewed with the entry.
const WIRE_ONLY_EXEMPTIONS: &[(&str, &str)] = &[
    (
        "input_config_fields",
        "producer provenance for the exported input-config projection; never authored",
    ),
    (
        "input_config_datasets",
        "producer provenance retained across execution-only lowering; never authored",
    ),
    (
        "export",
        "composed by the materializer from the `otel`/`mlflow`/`wandb` \
         authoring keys; there is no `benchmark.export` key",
    ),
    (
        "endpoint_profiles",
        "materializer/sweep-internal profile map; no Config-v2 key authors it",
    ),
    (
        "system_idle_gap_cap_seconds",
        "derived from the phase agentic knobs; the CLI leaf declares a \
         grouped absence policy and has no Config-v2 key",
    ),
];

/// Benchmark-root authoring keys with no same-named wire field. Each entry is
/// `(key, reason)`.
const AUTHORING_ONLY_KEYS: &[(&str, &str)] = &[
    ("slos", "lowers into the wire `metrics.slos`"),
    ("otel", "lowers into the wire `export.otel`"),
    ("mlflow", "lowers into the wire `export.mlflow`"),
    ("wandb", "lowers into the wire `export.wandb`"),
    ("model", "single-model shorthand for the wire `models`"),
    (
        "dataset",
        "single-dataset shorthand for the wire `datasets`",
    ),
    ("warmup", "lowers into the wire `phases`"),
    ("profiling", "lowers into the wire `phases`"),
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/aiperf has a workspace root")
        .to_path_buf()
}

/// The `BenchmarkConfig` field names, parsed from the wire-model source. The
/// wire model is a plain serde DTO, so its field names are its serialized
/// snake_case keys.
///
/// The source is read as text rather than through an AST: the wire model is
/// not a dependency of this test crate's parser surface, and the struct is
/// machine-formatted (one `pub <name>: <type>,` per field). The field-count
/// assertion below fails closed if that formatting contract changes.
fn wire_benchmark_root_fields() -> BTreeSet<String> {
    wire_struct_fields("config.rs", "BenchmarkConfig", 20)
}

fn wire_struct_fields(file: &str, name: &str, minimum_fields: usize) -> BTreeSet<String> {
    let path = repo_root().join("crates/core/src/config/model").join(file);
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let start = source
        .find(&format!("pub struct {name} {{"))
        .unwrap_or_else(|| panic!("`{name}` struct in {}", path.display()));
    let body = &source[start..];
    let end = body.find("\n}").unwrap_or_else(|| {
        panic!(
            "`BenchmarkConfig` struct body terminates in {}",
            path.display()
        )
    });
    let body = &body[..end];

    let mut fields = BTreeSet::new();
    for line in body.lines() {
        let Some(rest) = line.trim_start().strip_prefix("pub ") else {
            continue;
        };
        let Some((name, _)) = rest.split_once(':') else {
            continue;
        };
        let name = name.trim();
        assert!(
            !name.is_empty()
                && name
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || character == '_'),
            "unexpected `BenchmarkConfig` field spelling `{name}`; the wire-model \
             text parser assumes `pub <name>: <type>,` lines"
        );
        fields.insert(name.to_owned());
    }
    assert!(
        fields.len() >= minimum_fields,
        "parsed only {} `BenchmarkConfig` fields from {}; the wire-model text \
         parser does not match the source",
        fields.len(),
        path.display()
    );
    fields
}

/// The benchmark-root decode keys: the first segment below `benchmark` for
/// every enumerated decode path, with the list spelling folded onto its base
/// key (`benchmark.datasets[]` -> `datasets`), matching the decode trie the
/// schema codegen gate walks.
fn benchmark_root_decode_keys() -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    for entry in enumerate_decode_paths() {
        let mut segments = entry.path.split('.');
        if segments.next() != Some("benchmark") {
            continue;
        }
        let Some(segment) = segments.next() else {
            continue;
        };
        if segments.next().is_some() {
            continue;
        }
        let key = segment.strip_suffix("[]").unwrap_or(segment);
        if key == "*" {
            continue;
        }
        keys.insert(key.to_owned());
    }
    keys
}

/// The coverage contract, as a pure function so fault injection can observe it
/// fail closed. Returns one message per drift.
fn coverage_errors(
    wire: &BTreeSet<String>,
    decode: &BTreeSet<String>,
    wire_only: &[(&str, &str)],
    authoring_only: &[(&str, &str)],
) -> Vec<String> {
    let mut errors = Vec::new();

    let mut wire_exempt: BTreeSet<&str> = BTreeSet::new();
    for (field, reason) in wire_only {
        if !wire_exempt.insert(field) {
            errors.push(format!("duplicate WIRE_ONLY_EXEMPTIONS entry `{field}`"));
        }
        if reason.trim().is_empty() {
            errors.push(format!(
                "WIRE_ONLY_EXEMPTIONS entry `{field}` has no reason; every exemption \
                 must state why the field is not authorable"
            ));
        }
        if !wire.contains(*field) {
            errors.push(format!(
                "WIRE_ONLY_EXEMPTIONS entry `{field}` is not a `BenchmarkConfig` field; \
                 remove the stale exemption"
            ));
        } else if decode.contains(*field) {
            errors.push(format!(
                "WIRE_ONLY_EXEMPTIONS entry `{field}` now has a benchmark-root decode key; \
                 remove the stale exemption"
            ));
        }
    }

    let mut authoring_exempt: BTreeSet<&str> = BTreeSet::new();
    for (key, reason) in authoring_only {
        if !authoring_exempt.insert(key) {
            errors.push(format!("duplicate AUTHORING_ONLY_KEYS entry `{key}`"));
        }
        if reason.trim().is_empty() {
            errors.push(format!(
                "AUTHORING_ONLY_KEYS entry `{key}` has no reason; every exemption must \
                 state where the authoring key lowers"
            ));
        }
        if !decode.contains(*key) {
            errors.push(format!(
                "AUTHORING_ONLY_KEYS entry `{key}` is not a benchmark-root decode key; \
                 remove the stale exemption"
            ));
        } else if wire.contains(*key) {
            errors.push(format!(
                "AUTHORING_ONLY_KEYS entry `{key}` now names a `BenchmarkConfig` field; \
                 remove the stale exemption"
            ));
        }
    }

    for field in wire {
        if !decode.contains(field) && !wire_exempt.contains(field.as_str()) {
            errors.push(format!(
                "wire `BenchmarkConfig.{field}` has no benchmark-root canonical declaration \
                 (`benchmark.{field}`): add the declaration (and re-bless the schema and CRDs), \
                 or add `{field}` to WIRE_ONLY_EXEMPTIONS with a reason"
            ));
        }
    }

    for key in decode {
        if !wire.contains(key) && !authoring_exempt.contains(key.as_str()) {
            errors.push(format!(
                "benchmark-root decode key `{key}` has no wire `BenchmarkConfig.{key}` field: \
                 add the wire field, or add `{key}` to AUTHORING_ONLY_KEYS with a reason"
            ));
        }
    }

    errors
}

#[test]
fn benchmark_root_wire_fields_have_canonical_declarations() {
    let wire = wire_benchmark_root_fields();
    let decode = benchmark_root_decode_keys();
    assert!(
        !wire.is_empty() && !decode.is_empty(),
        "the gate must observe both sides (wire fields: {}, decode keys: {})",
        wire.len(),
        decode.len()
    );
    let errors = coverage_errors(&wire, &decode, WIRE_ONLY_EXEMPTIONS, AUTHORING_ONLY_KEYS);
    assert!(
        errors.is_empty(),
        "wire model <-> canonical declaration coverage failed ({} errors):\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn runtime_wire_fields_have_public_decode_paths_at_both_placements() {
    let wire = wire_struct_fields("runtime.rs", "Runtime", 10);
    for prefix in ["runtime.", "benchmark.runtime."] {
        let decode: BTreeSet<String> = enumerate_decode_paths()
            .into_iter()
            .filter_map(|entry| entry.path.strip_prefix(prefix).map(str::to_owned))
            .collect();
        assert_eq!(decode, wire, "runtime wire/declaration drift at {prefix}");
    }
}

#[test]
fn coverage_check_fails_closed_on_synthetic_drift() {
    let wire: BTreeSet<String> = ["models", "endpoint", "ignore_trace_delays"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let decode: BTreeSet<String> = ["models", "endpoint"]
        .into_iter()
        .map(str::to_owned)
        .collect();

    // A live wire field with no declaration and no exemption is the exact
    // `ignore_trace_delays` shape this gate exists to catch.
    let errors = coverage_errors(&wire, &decode, &[], &[]);
    assert!(
        errors
            .iter()
            .any(|error| error.contains("BenchmarkConfig.ignore_trace_delays")),
        "undeclared wire field must fail: {errors:?}"
    );

    // The same input passes once the field is explicitly exempted with a
    // reason.
    let exempt = [(
        "ignore_trace_delays",
        "synthetic exemption for the fault probe",
    )];
    assert!(coverage_errors(&wire, &decode, &exempt, &[]).is_empty());

    // An exemption without a reason fails.
    assert!(
        coverage_errors(&wire, &decode, &[("ignore_trace_delays", "  ")], &[])
            .iter()
            .any(|error| error.contains("has no reason"))
    );

    // A stale exemption fails in both directions.
    let stale_wire = [("removed_field", "stale")];
    assert!(
        coverage_errors(&wire, &decode, &stale_wire, &[])
            .iter()
            .any(|error| error.contains("stale exemption"))
    );
    let stale_authoring = [("removed_key", "stale")];
    assert!(
        coverage_errors(&wire, &decode, &[], &stale_authoring)
            .iter()
            .any(|error| error.contains("stale exemption"))
    );

    // An authoring key with no wire field fails unless exempted.
    let decode_extra: BTreeSet<String> = ["models", "endpoint", "slos"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert!(
        coverage_errors(&wire, &decode_extra, &exempt, &[])
            .iter()
            .any(|error| error.contains("decode key `slos`"))
    );
    assert!(
        coverage_errors(
            &wire,
            &decode_extra,
            &exempt,
            &[("slos", "lowers into metrics.slos")]
        )
        .is_empty()
    );
}
