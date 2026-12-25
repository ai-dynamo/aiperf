// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Rankings overlay projection guard.
//!
//! The six `--rankings-*` flags are a CLI-only authoring surface: Config v2
//! has no native decode home for `benchmark.dataset.rankings` (the recorded
//! exception in the option-surface gate's `fixtures.rs`). Both
//! journeys build the same sparse rankings overlay from them via
//! `rankings_flag_overlay`
//! (`aiperf_workloads::resolve::options::canonical_options::dataset`), which the dataset
//! owner's CLI lowering applies field-wise (the pinned oracle wires
//! them in flag-only mode via `_attach_subtables`/`_build_rankings`).
//!
//! The field-wise merge contract itself — a lone flag writes only its own
//! field, the flagged sub-distribution's sibling widens or keeps the carried
//! value, and untouched sub-distributions stay exactly as carried — is
//! unit-pinned beside `merge_length_overlay` in
//! `aiperf_workloads::resolve::options::canonical_plan`, and the sparse overlay construction is
//! pinned beside `rankings_flag_overlay` in
//! `aiperf_workloads::resolve::options::canonical_options::dataset`. The positive
//! projections below re-check that contract end to end through execution and
//! export: the rankings endpoints declare the `rankings` input modality, so
//! a rankings-carrying synthetic run passes registry validation, and a lone
//! flag's projected plan must show the flagged field written with the
//! untouched sub-distributions in fixed-form plan defaults (10 passages, 128
//! passage tokens, 32 query tokens — the oracle's `RankingsConfig` defaults).
//! Config v2 cannot carry a
//! rankings block, so the carried-rankings merge arms stay unit-pinned; the
//! reachable end-to-end shape is a lone flag over the plan defaults.
//!
//! The negative guard: without any rankings flag the projected plan must
//! carry no rankings block at all, leaving the engine's own defaults in
//! charge. The template's endpoint becomes `nim_rankings` (the id the
//! rankings e2e suite uses) so this guard also pins that a rankings-capable
//! endpoint alone does not pull rankings into the plan.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// The shipped `minimal` template, retargeted onto the socket-free dry-run
/// transport, a local tokenizer, and the rankings-capable `nim_rankings`
/// endpoint. Only the endpoint/transport/size lines are rewritten; each
/// replacement is asserted to have changed the text, so a template edit that
/// moves one of these lines fails loudly instead of silently running an
/// unpatched config.
fn write_minimal_rankings_config(scratch: &Path, config: &Path, artifact_dir: &Path) {
    let template = scratch.join("template.yaml");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "init",
        "--template",
        "minimal",
        "--output",
        template.to_str().expect("template path utf8"),
    ])
    .output()
    .expect("spawn aiperf config init");
    assert!(
        output.status.success(),
        "config init --template minimal failed:\nstderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    let text = fs::read_to_string(&template).expect("read minimal template");
    let mut text = text;
    for (from, to) in [
        (
            "model: meta-llama/Llama-3.1-8B-Instruct",
            "model: mock-model\n  tokenizer:\n    name: cl100k_base\n  \
             transport:\n    type: dry_run\n    ttft_ms: 1\n    itl_ms: 1",
        ),
        (
            "    url: http://localhost:8000 # Path auto-detected from endpoint type (chat -> /v1/chat/completions)",
            "    type: nim_rankings\n    url: http://127.0.0.1:9",
        ),
        ("entries: 100", "entries: 4"),
        ("requests: 100", "requests: 2"),
    ] {
        assert!(
            text.contains(from),
            "minimal template does not have {from:?}"
        );
        text = text.replace(from, to);
    }
    text.push_str(&format!(
        "  artifacts:\n    dir: {}\n",
        artifact_dir.display()
    ));
    fs::write(config, text).expect("write patched minimal config");
}

/// Run a config-driven dry-run profile with the given extra flags and return
/// the projected rankings block.
fn projected_rankings(extra: &[&str]) -> Value {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("minimal.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_minimal_rankings_config(scratch.path(), &config, &artifact_dir);

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ]);
    command.args(extra);
    let output = command.output().expect("spawn aiperf profile --config");
    assert!(
        output.status.success(),
        "minimal-template rankings dry run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join("profile_export_aiperf.json")).expect("read summary export"),
    )
    .expect("summary export is valid JSON");
    summary["input_config"]["datasets"][0]["rankings"].clone()
}

/// Without rankings flags the plan carries no rankings block at all, even on
/// a rankings-capable endpoint; the engine's own defaults apply.
#[test]
fn rankings_stay_absent_without_rankings_flags() {
    let rankings = projected_rankings(&[]);
    assert!(
        rankings.is_null(),
        "rankings must stay absent without rankings flags: {rankings}"
    );
}

/// A lone flag's projected rankings block must match exactly: the flagged
/// field written, the flagged sub-distribution's sibling widened from its
/// fixed default (`merge_length_overlay` rewrites `value` to `mean`), and
/// the untouched sub-distributions in fixed-form plan defaults. Exact
/// equality also pins that no other key leaks into the export.
fn assert_projection(extra: &[&str], expected: Value) {
    let rankings = projected_rankings(extra);
    assert_eq!(rankings, expected, "projection for flags {extra:?}");
}

#[test]
fn lone_passages_stddev_flag_projects_over_fixed_form_defaults() {
    assert_projection(
        &["--rankings-passages-stddev", "2"],
        serde_json::json!({
            "passages": {"mean": 10.0, "stddev": 2.0},
            "passage_tokens": {"value": 128.0},
            "query_tokens": {"value": 32.0},
        }),
    );
}

#[test]
fn lone_passage_tokens_mean_flag_projects_over_fixed_form_defaults() {
    assert_projection(
        &["--rankings-passages-prompt-token-mean", "200"],
        serde_json::json!({
            "passages": {"value": 10.0},
            "passage_tokens": {"mean": 200.0, "stddev": 0.0},
            "query_tokens": {"value": 32.0},
        }),
    );
}

#[test]
fn lone_query_tokens_stddev_flag_projects_over_fixed_form_defaults() {
    assert_projection(
        &["--rankings-query-prompt-token-stddev", "4"],
        serde_json::json!({
            "passages": {"value": 10.0},
            "passage_tokens": {"value": 128.0},
            "query_tokens": {"mean": 32.0, "stddev": 4.0},
        }),
    );
}
