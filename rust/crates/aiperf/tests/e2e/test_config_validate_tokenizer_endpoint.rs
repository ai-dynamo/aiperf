// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An authored `tokenizer:` block on an endpoint that neither tokenizes input
//! nor reports token counts is refused on every authoring surface.
//!
//! The runtime replaces the authored policy with the built-in placeholder
//! tokenizer on exactly those endpoints (`endpoint_needs_tokenizer`,
//! `aiperf_engine::runtime::online_execution`), so accepting the document
//! would silently measure with a tokenizer the user did not choose. The oracle
//! refuses the same combination
//! (`reject_tokenizer_options_on_non_tokenizing_endpoint`).
//!
//! The rule keys on authored provenance, not on `cfg.tokenizer` presence:
//! every run materializes a tokenizer, so a presence test would refuse every
//! run. These cases therefore also pin the two directions that must stay
//! accepted — a derived tokenizer on the same endpoint, and an authored one on
//! a tokenizing endpoint.

use crate::common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::exec_binary;

/// The smallest otherwise-valid Config-v2 document for `endpoint_type`, with
/// an optional authored `tokenizer:` section.
///
/// The synthetic image leg is always present: `image_retrieval` needs one to
/// reach execution at all ("Image Retrieval request requires at least one
/// image"), and `chat` accepts image input, so keeping it in both documents
/// makes `endpoint.type` the only difference between the refused case and its
/// control. It is irrelevant to the tokenizer rule, which is decided during
/// static validation.
fn write_config(dir: &Path, name: &str, endpoint_type: &str, tokenizer: Option<&str>) -> PathBuf {
    let tokenizer = tokenizer.map_or_else(String::new, |body| format!("  tokenizer:\n{body}"));
    let document = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: gpt-4\n\
         \x20 endpoint:\n\
         \x20   url: http://localhost:8000\n\
         \x20   type: {endpoint_type}\n\
         \x20 dataset:\n\
         \x20   type: synthetic\n\
         \x20   prompts:\n\
         \x20     isl: 8\n\
         \x20     osl: 4\n\
         \x20   images:\n\
         \x20     batch_size: 1\n\
         \x20     format: png\n\
         \x20     height:\n\
         \x20       mean: 16\n\
         \x20     width:\n\
         \x20       mean: 16\n\
         \x20     source: noise\n\
         \x20     source_sampling: random-with-replacement\n\
         \x20 phases:\n\
         \x20   type: concurrency\n\
         \x20   concurrency: 1\n\
         \x20   requests: 1\n\
         {tokenizer}"
    );
    let path = dir.join(name);
    std::fs::write(&path, document).expect("write Config-v2 fixture");
    path
}

fn run(args: &[&str]) -> Output {
    Command::new(exec_binary())
        .args(args)
        .output()
        .expect("spawn aiperf")
}

/// Every surface a user reaches: the preview, the sweep preview, and the run.
fn assert_refused_everywhere(path: &Path, context: &str) {
    let path = path.to_str().expect("utf-8 fixture path");
    for args in [
        vec!["config", "validate", path],
        vec!["config", "expand", path],
        vec!["profile", "--config", path, "--dry-run"],
    ] {
        let output = run(&args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(1),
            "`aiperf {}` must refuse {context}:\nstdout:\n{}\nstderr:\n{stderr}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout),
        );
        assert!(
            stderr.contains("endpoint.tokenizer.v1"),
            "`aiperf {}` must name the rule for {context}: {stderr}",
            args.join(" "),
        );
        assert!(
            stderr.contains("neither tokenizes its input nor reports token counts"),
            "`aiperf {}` must say why the tokenizer is unusable for {context}: {stderr}",
            args.join(" "),
        );
        assert!(
            stderr.contains("tokenizer.name"),
            "`aiperf {}` must name the authored option for {context}: {stderr}",
            args.join(" "),
        );
        assert!(
            stderr.contains("no tokenizer setting can change what this endpoint measures"),
            "`aiperf {}` must scope the reason to the endpoint for {context}: {stderr}",
            args.join(" "),
        );
        assert!(
            stderr.contains("remove tokenizer.name (--tokenizer) to run against this endpoint"),
            "`aiperf {}` must name the authored setting the way the YAML wrote it, with the \
             flag beside it, for {context}: {stderr}",
            args.join(" "),
        );
    }
}

fn assert_accepted_everywhere(path: &Path, context: &str) {
    let path = path.to_str().expect("utf-8 fixture path");
    for args in [
        vec!["config", "validate", path],
        vec!["config", "expand", path],
        vec!["profile", "--config", path, "--dry-run"],
    ] {
        let output = run(&args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` must accept {context}:\nstdout:\n{}\nstderr:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[test]
fn an_authored_tokenizer_on_a_non_tokenizing_endpoint_is_refused_everywhere() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "tokenizer-image-retrieval.yaml",
        "image_retrieval",
        Some("    name: bert-base-uncased\n"),
    );
    assert_refused_everywhere(&path, "an authored tokenizer on image_retrieval");
}

#[test]
fn a_cli_authored_tokenizer_on_a_non_tokenizing_endpoint_is_refused() {
    // The CLI layer records its own provenance (`tokenizer.name`), so the rule
    // must fire for `--tokenizer` exactly as it does for the YAML section.
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "tokenizer-image-retrieval-cli.yaml",
        "image_retrieval",
        None,
    );
    let path = path.to_str().expect("utf-8 fixture path");
    let output = run(&[
        "profile",
        "--config",
        path,
        "--tokenizer",
        "bert-base-uncased",
        "--dry-run",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "`--tokenizer` on image_retrieval must be refused:\n{stderr}"
    );
    assert!(stderr.contains("endpoint.tokenizer.v1"), "{stderr}");
    assert!(stderr.contains("tokenizer.name"), "{stderr}");
    // The remediation names the Config-v2 spelling with the flag beside it, so
    // it is actionable for this CLI author and for a `tokenizer:` block author
    // alike — the provenance projection records the leaf, not the layer.
    assert!(
        stderr.contains("neither tokenizes its input nor reports token counts"),
        "{stderr}"
    );
    assert!(
        stderr.contains("no tokenizer setting can change what this endpoint measures"),
        "{stderr}"
    );
    assert!(
        stderr.contains("remove tokenizer.name (--tokenizer) to run against this endpoint"),
        "{stderr}"
    );
}

/// Bind every diagnostic spelling to the actual CLI parser and provenance
/// producer. A long-name rename, even with regenerated surface fixtures, must
/// not leave the runtime's single spelling table emitting a stale flag.
#[test]
fn every_tokenizer_flag_is_named_exactly_in_the_refusal() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(dir.path(), "tokenizer-flags.yaml", "image_retrieval", None);
    let path = path.to_str().expect("UTF-8 fixture path");
    for (flag, value) in [
        ("--tokenizer", Some("bert-base-uncased")),
        ("--tokenizer-revision", Some("main")),
        ("--tokenizer-trust-remote-code", None),
        ("--apply-chat-template", None),
    ] {
        let mut args = vec!["profile", "--config", path, "--dry-run", flag];
        args.extend(value);
        let output = run(&args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{flag}: {stderr}");
        assert!(
            stderr.contains("endpoint.tokenizer.v1"),
            "{flag} must reach the registry rule, not a parser error: {stderr}"
        );
        assert!(
            stderr.contains(&format!("({flag}) to run against this endpoint")),
            "the remediation must name exactly the accepted flag {flag}: {stderr}"
        );
    }
}

#[test]
fn a_derived_tokenizer_on_a_non_tokenizing_endpoint_is_accepted() {
    // No `tokenizer:` block and no `--tokenizer` flag: the materialized
    // tokenizer is a derived default, not user policy, so nothing is refused.
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "no-tokenizer-image-retrieval.yaml",
        "image_retrieval",
        None,
    );
    assert_accepted_everywhere(&path, "a derived tokenizer on image_retrieval");
}

#[test]
fn an_authored_tokenizer_on_a_tokenizing_endpoint_is_accepted() {
    // Control: chat tokenizes its input, so the authored policy is used.
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "tokenizer-chat.yaml",
        "chat",
        Some("    name: bert-base-uncased\n"),
    );
    assert_accepted_everywhere(&path, "an authored tokenizer on chat");
}

#[test]
fn a_null_authored_tokenizer_member_is_accepted() {
    // An explicitly authored `null` is not authorship: the Config-v2 decoder
    // materializes the same default it would for an omitted member, and the
    // rule accepts the run. That is the documented divergence from the oracle,
    // which keys on `model_fields_set` and refuses an explicitly authored
    // `None`.
    //
    // This pins the product-level acceptance only. The null never reaches the
    // provenance collector here — the decoder pushes a tokenizer yaml
    // operation only for a member that decodes to `Some` — so a collection
    // regression is caught by `a_null_member_records_the_section_but_no_leaf`
    // in `aiperf_workloads::resolve::options::input_config_provenance`, not here.
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "null-tokenizer-image-retrieval.yaml",
        "image_retrieval",
        Some("    name: null\n"),
    );
    assert_accepted_everywhere(&path, "a null-authored tokenizer member on image_retrieval");
}
