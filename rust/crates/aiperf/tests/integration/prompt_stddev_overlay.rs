// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A lone `--isl-stddev` / `--osl-stddev` must widen whatever mean the run
//! already carries, and a lone `--isl` / `--osl` must preserve whatever stddev
//! it carries, on both authoring surfaces.
//!
//! The scalar prompt shorthand (`isl: 512`, `isl: {value: 512}`) decodes into a
//! `Distribution` whose `value` field is set, and `FixedDistributionSpec` is
//! `deny_unknown_fields`: writing `stddev` beside `value` makes the synthetic
//! dataset source undecodable, and the `value`→`mean` rewrite must materialize
//! the engine-required `stddev: 0.0` when neither side carries one. The shipped
//! `minimal` template authors exactly that shorthand, so the regression
//! reproduces on the repo's own starting config.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// The shipped `minimal` template, retargeted onto the socket-free dry-run
/// transport and a local tokenizer. Only the endpoint/transport/size lines are
/// rewritten; the `prompts:` shorthand under test is the template's own unless
/// a test passes `extra_replacements` to author a different prompt shape.
fn write_minimal_config(
    scratch: &Path,
    config: &Path,
    artifact_dir: &Path,
    extra_replacements: &[(&str, &str)],
) {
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
    assert!(
        text.contains("isl: 512") && text.contains("osl: 128"),
        "the minimal template does not author the scalar prompt shorthand \
         this test exists to cover:\n{text}"
    );

    // Each replacement is asserted to have changed the text, so a template edit
    // that moves one of these lines fails loudly instead of silently running an
    // unpatched config.
    let mut text = text;
    for (from, to) in [
        (
            "model: meta-llama/Llama-3.1-8B-Instruct",
            "model: mock-model\n  tokenizer:\n    name: cl100k_base\n  \
             transport:\n    type: dry_run\n    ttft_ms: 1\n    itl_ms: 1",
        ),
        ("url: http://localhost:8000", "url: http://127.0.0.1:9"),
        ("entries: 100", "entries: 4"),
        ("requests: 100", "requests: 2"),
    ]
    .into_iter()
    .chain(extra_replacements.iter().copied())
    {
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

/// Run a config-driven profile and return the projected prompt distributions.
fn projected_prompts(extra: &[&str]) -> Value {
    projected_prompts_with(extra, &[])
}

/// `projected_prompts` with per-test template rewrites for the prompt shape
/// under test (e.g. a non-default OSL mean or an explicit distribution).
fn projected_prompts_with(extra: &[&str], extra_replacements: &[(&str, &str)]) -> Value {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("minimal.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_minimal_config(scratch.path(), &config, &artifact_dir, extra_replacements);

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
        "minimal-template dry run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    summary_prompts(&artifact_dir)
}

fn summary_prompts(artifact_dir: &Path) -> Value {
    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join("profile_export_aiperf.json")).expect("read summary export"),
    )
    .expect("summary export is valid JSON");
    summary["input_config"]["datasets"][0]["prompts"].clone()
}

#[test]
fn a_lone_isl_stddev_widens_the_shorthand_mean_of_the_minimal_template() {
    let prompts = projected_prompts(&["--isl-stddev", "25"]);
    assert_eq!(prompts["isl"]["mean"], 512.0, "prompts: {prompts}");
    assert_eq!(prompts["isl"]["stddev"], 25.0, "prompts: {prompts}");
    assert!(
        prompts["isl"]["value"].is_null(),
        "`value` must be rewritten to `mean`, not left beside `stddev`: {prompts}"
    );
}

#[test]
fn a_lone_osl_stddev_widens_the_shorthand_mean_of_the_minimal_template() {
    // The template's `osl: 128` equals the substituted default, so the
    // defect is invisible against it; author a non-default mean instead.
    let prompts = projected_prompts_with(&["--osl-stddev", "7"], &[("osl: 128", "osl: 96")]);
    assert_eq!(prompts["osl"]["mean"], 96.0, "prompts: {prompts}");
    assert_eq!(prompts["osl"]["stddev"], 7.0, "prompts: {prompts}");
    assert!(
        prompts["osl"]["value"].is_null(),
        "`value` must be rewritten to `mean`, not left beside `stddev`: {prompts}"
    );
}

/// A lone mean flag is the same defect class through the other arm: it must
/// not clobber a config-authored stddev.
#[test]
fn a_lone_isl_mean_preserves_an_authored_stddev() {
    let prompts = projected_prompts_with(
        &["--isl", "256"],
        &[("isl: 512", "isl: {mean: 512, stddev: 10}")],
    );
    assert_eq!(prompts["isl"]["mean"], 256.0, "prompts: {prompts}");
    assert_eq!(prompts["isl"]["stddev"], 10.0, "prompts: {prompts}");
}

#[test]
fn a_lone_osl_mean_preserves_an_authored_stddev() {
    let prompts = projected_prompts_with(
        &["--osl", "96"],
        &[("osl: 128", "osl: {mean: 160, stddev: 8}")],
    );
    assert_eq!(prompts["osl"]["mean"], 96.0, "prompts: {prompts}");
    assert_eq!(prompts["osl"]["stddev"], 8.0, "prompts: {prompts}");
}

/// A lone mean flag on the scalar shorthand is the same rewrite, and it owes
/// the engine-required `stddev`: the run must succeed and project a complete
/// normal distribution (`stddev: 0.0`, the materialized default).
#[test]
fn a_lone_isl_mean_over_the_scalar_shorthand_materializes_stddev_zero() {
    let prompts = projected_prompts(&["--isl", "256"]);
    assert_eq!(prompts["isl"]["mean"], 256.0, "prompts: {prompts}");
    assert_eq!(prompts["isl"]["stddev"], 0.0, "prompts: {prompts}");
    assert!(
        prompts["isl"]["value"].is_null(),
        "`value` must be rewritten to `mean`, not left beside `stddev`: {prompts}"
    );
}

#[test]
fn a_lone_osl_mean_over_the_scalar_shorthand_materializes_stddev_zero() {
    let prompts = projected_prompts(&["--osl", "96"]);
    assert_eq!(prompts["osl"]["mean"], 96.0, "prompts: {prompts}");
    assert_eq!(prompts["osl"]["stddev"], 0.0, "prompts: {prompts}");
    assert!(
        prompts["osl"]["value"].is_null(),
        "`value` must be rewritten to `mean`, not left beside `stddev`: {prompts}"
    );
}

/// The flag-only path has no config mean to read. A lone `--isl-stddev` still
/// widens the default ISL: the oracle materializes ISL mean 550 for default
/// synthetic runs. A lone `--osl-stddev` instead selects the oracle's
/// `NormalDistribution`, whose `mean` is required, so it is rejected: there is
/// no default OSL to widen.
fn flag_only_run(extra: &[&str]) -> (std::process::Output, tempfile::TempDir) {
    let scratch = tempfile::tempdir().expect("tempdir");
    let artifact_dir = scratch.path().join("artifacts");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--tokenizer",
        "cl100k_base",
        "--url",
        "http://127.0.0.1:9",
        "--dry-run",
        "--request-count",
        "2",
        "--concurrency",
        "1",
    ]);
    command.args(extra);
    command.args([
        "--artifact-dir",
        artifact_dir.to_str().expect("artifact dir utf8"),
    ]);
    (command.output().expect("spawn aiperf profile"), scratch)
}

fn flag_only_prompts(extra: &[&str]) -> Value {
    let (output, scratch) = flag_only_run(extra);
    assert!(
        output.status.success(),
        "flag-only dry run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    summary_prompts(&scratch.path().join("artifacts"))
}

#[test]
fn a_lone_isl_stddev_widens_the_default_isl_on_the_flag_only_path() {
    let prompts = flag_only_prompts(&["--isl-stddev", "33"]);
    assert_eq!(prompts["isl"]["mean"], 550.0, "prompts: {prompts}");
    assert_eq!(prompts["isl"]["stddev"], 33.0, "prompts: {prompts}");
}

#[test]
fn a_lone_osl_stddev_is_rejected_on_the_flag_only_path() {
    // The oracle emits `{"stddev": 7}` for a lone `--osl-stddev`, which selects
    // `NormalDistribution` whose `mean` is required — a validation error. With
    // no default OSL left to widen, the run must fail rather than
    // invent a mean.
    let (output, _scratch) = flag_only_run(&["--osl-stddev", "7"]);
    assert!(
        !output.status.success(),
        "a lone --osl-stddev must be rejected on the flag-only path"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--osl-stddev requires --osl"),
        "stderr must name the missing mean flag:\n{stderr}"
    );
}
