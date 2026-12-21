// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Product-level coverage for the `--config` ingress policy: flags the config
//! path cannot act on must fail closed rather than be silently discarded, and
//! the flags it *can* act on must change the resolved run.
//!
//! Every case drives the real `aiperf profile` binary, so the assertions cover
//! the native Config-v2 `--config` ingress end to end (exit status and stderr).
//!
//! The inventory-wide check at the end is the cross-owner half of the same
//! guarantee: the per-option behavioural proof is generated next to each
//! declaration (`cli_flag_takes_effect_over_a_config_base_or_is_refused`), and
//! this suite asserts that every declared option either carries that proof or
//! states, in the declaration, why it cannot.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The returned `TempDir` guard removes the directory when the test ends;
/// binding it (`let (_dir, path) = ...`) is what keeps the file alive.
fn write_config(body: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join("run.yaml");
    std::fs::write(&path, body).expect("write config");
    (dir, path)
}

fn profile(path: &Path, extra: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["profile", "--config", &path.to_string_lossy()])
        .args(extra)
        .arg("--artifact-dir")
        .arg(path.with_file_name("artifacts"));
    command.output().expect("run aiperf profile")
}

/// A complete dry-run profile over a Config-v2 document, so a case can read the
/// resolved `input_config` the run actually used.
fn dry_profile(path: &Path, artifact_dir: &Path, extra: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([
            "profile",
            "--config",
            path.to_str().expect("UTF-8 config path"),
            "--dry-run",
            "--dry-run-clock",
            "sim",
        ])
        .args(extra)
        .arg("--output-artifact-dir")
        .arg(artifact_dir);
    command.output().expect("run aiperf profile")
}

/// A synthetic dataset the document owns, so a selecting flag has something to
/// replace.
const SYNTHETIC_CONFIG: &str = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 tokenizer: {name: builtin}\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:9\", streaming: true}\n\
\x20 dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n";

/// An untyped `sweep:` block authoring `dimensions:` is refused before any
/// promoted comma-list axis can change its interpretation. The native
/// Config-v2 ingress reports the missing discriminator directly.
#[test]
fn untyped_dimensions_block_refuses_a_promoted_axis() {
    let (_dir, path) = write_config(
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:59999\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 dimensions:\n\
\x20   - {path: phases.profiling.concurrency, lo: 1, hi: 16, kind: int}\n",
    );
    let out = profile(&path, &["--concurrency", "1,4"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_ne!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(
        stderr.contains("type"),
        "expected a refusal naming the missing sweep type, got: {stderr}"
    );
}

/// `--custom-dataset-type` is a companion of `--input-file`, not a selector.
///
/// Recorded divergence from the oracle: the oracle accepts the flag alone
/// against a document whose dataset is already `type: file`
/// (`DATASET_SOURCE_IN_TYPE_FIELDS`, `_config_flag_routing.py:198-206`);
/// native refuses it unless `--input-file` is also passed
/// (`dataset.file_format_requires_input_file`). The refusal direction keeps the
/// "never silently ignored" invariant, and this pins it so the divergence
/// cannot drift unnoticed.
#[test]
fn custom_dataset_type_alone_requires_input_file() {
    let fixture = tempfile::tempdir().expect("fixture dir");
    let input = fixture.path().join("rows.jsonl");
    std::fs::write(&input, "{\"text\":\"hello\"}\n").expect("write rows");
    let body = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: mock-model\n\
         \x20 tokenizer: {{name: builtin}}\n\
         \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:9\", streaming: true}}\n\
         \x20 dataset: {{type: file, path: \"{}\"}}\n\
         \x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n",
        input.display()
    );
    let (_dir, path) = write_config(&body);
    let artifacts = tempfile::tempdir().expect("artifact dir");
    let out = dry_profile(
        &path,
        artifacts.path(),
        &["--custom-dataset-type", "single_turn"],
    );
    assert!(
        !out.status.success(),
        "the flag must be refused without --input-file: {out:?}"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("require --input-file"),
        "the refusal must name the companion flag: {stderr}"
    );
}

/// A dataset-selecting flag replaces the dataset the document authored.
///
/// Accepted divergence from the oracle: under `--config` the oracle refuses a
/// dataset *type* switch, because its deep merge cannot replace a dataset
/// safely. The native typed overlay authors a complete replacement item
/// (`DatasetOverlay::Replace`), so the flag does what the user asked instead of
/// being refused. Pinned here at the product level through the real binary; the
/// decision is that dataset-selecting
/// flags replace the authored dataset.
#[test]
fn input_file_replaces_the_config_authored_dataset() {
    let (_dir, path) = write_config(SYNTHETIC_CONFIG);
    let fixture = tempfile::tempdir().expect("fixture dir");
    let input = fixture.path().join("rows.jsonl");
    std::fs::write(&input, "{\"text\":\"hello\"}\n").expect("write rows");
    let artifacts = tempfile::tempdir().expect("artifact dir");
    let out = dry_profile(
        &path,
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().expect("UTF-8 input path"),
            "--custom-dataset-type",
            "single_turn",
        ],
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let raw = std::fs::read_to_string(artifacts.path().join("profile_export_aiperf.json"))
        .expect("read summary export");
    let summary: serde_json::Value =
        serde_json::from_str(&raw).expect("summary export is valid JSON");
    let dataset = &summary["input_config"]["datasets"][0];
    assert_eq!(
        dataset["type"], "file",
        "the CLI-selected file dataset must replace the authored synthetic one: {dataset}"
    );
    // The replacement is a complete item, not just a retyped one: the source
    // path and the format the companion flag authored must both come from the
    // CLI, and none of the authored synthetic item's keys may survive.
    let path = dataset["path"]
        .as_str()
        .unwrap_or_else(|| panic!("the file dataset must carry a path: {dataset}"));
    assert!(
        path.ends_with("rows.jsonl"),
        "the CLI input file must be the replacement source: {dataset}"
    );
    assert_eq!(
        dataset["format"], "single_turn",
        "--custom-dataset-type must author the replacement format: {dataset}"
    );
    assert!(
        dataset.get("prompts").is_none(),
        "the authored synthetic item's keys must be discarded: {dataset}"
    );
}

/// The `--config` routing proof is total across the profile-surface
/// declaration inventory.
///
/// The behavioural half is generated per declaration
/// (`cli_flag_takes_effect_over_a_config_base_or_is_refused`): the flag's
/// declared samples are driven above an unauthored Config-v2 base and must
/// either resolve to the declared value or be refused. This case is the
/// cross-owner half, which a single owner block cannot see: every declared
/// profile-surface option either carries that proof or states why it cannot,
/// so a future declaration cannot quietly join the inventory without one or
/// the other.
///
/// The command-surface owners (`kube`, `config` leaves) are
/// declared by the command host and are not in this inventory at all, so this
/// gate neither sees nor vouches for them.
#[test]
fn every_declared_option_carries_a_config_overlay_routing_proof_or_a_reason() {
    // A floor, not an exact count: the derivation always yields either the
    // proof or a reason, so `unreasoned` alone cannot catch a regression that
    // auto-excludes nearly everything. Eroding the proven set below this
    // floor fails here.
    const MINIMUM_PROVEN: usize = 70;
    let inventory =
        aiperf_workloads::resolve::options::canonical_options::canonical_option_inventory();
    let mut proven = 0usize;
    let mut excluded = 0usize;
    let mut unreasoned = Vec::new();
    for descriptor in inventory {
        match descriptor.routing_test_exclusion {
            None => {
                assert!(
                    descriptor.cli.is_some(),
                    "{} claims a Config-v2 routing proof but authors no CLI surface to drive",
                    descriptor.path
                );
                proven += 1;
            }
            Some(reason) => {
                if reason.trim().is_empty() {
                    unreasoned.push(descriptor.path);
                }
                excluded += 1;
            }
        }
    }
    assert!(
        unreasoned.is_empty(),
        "these declarations exclude the Config-v2 routing proof without a reason: {unreasoned:?}"
    );
    assert!(
        proven >= MINIMUM_PROVEN,
        "only {proven} declarations carry the Config-v2 routing proof ({excluded} excluded); \
         the floor is {MINIMUM_PROVEN}"
    );
}
