// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;

/// Count the verbatim oracle placeholder-tokenizer warnings naming one
/// model in captured stdout. Exact counts pin the oracle's per-model
/// partition: one warning per placeholder name, never zero, never duplicated
/// across the planner and engine layers.
fn placeholder_warning_count(stdout: &str, model: &str) -> usize {
    stdout
        .matches(format!("Model name '{model}' looks like a placeholder").as_str())
        .count()
}

// Native substitutes placeholder names before announcing startup; the oracle's
// weaker order is announce → resolve → services (pinned ai-dynamo/aiperf @ 62510dc2b).
fn assert_placeholder_warning_before_start(output: &str, model: &str) {
    let warning = output
        .find(&format!("Model name '{model}' looks like a placeholder"))
        .expect("placeholder warning present");
    let start = output
        .find("Starting AIPerf System")
        .expect("run announcement present");
    assert!(
        warning < start,
        "the placeholder warning must precede the Starting AIPerf System announcement; output:\n{output}"
    );
}

fn assert_placeholder_stderr_warning(stderr: &str, model: &str) {
    assert_eq!(placeholder_warning_count(stderr, model), 1, "{stderr}");
    assert!(
        stderr.contains(&format!(
            " - aiperf.config.resolution.resolvers - WARNING - Model name '{model}'"
        )),
        "placeholder warning must use the oracle basicConfig stderr record; stderr:\n{stderr}"
    );
    assert_placeholder_warning_before_start(stderr, model);
}

/// Port of the oracle's `test_invalid_model_name_exits_with_error`
/// (pinned ai-dynamo/aiperf @ 62510dc2b), which passes the bogus
/// name as BOTH `--model` and `--tokenizer`. The failure under test is the
/// tokenizer: neither side validates `--model` against the server at startup
/// (the oracle's readiness probe is opt-in via `wait_for_model_timeout`,
/// default 0.0), so with a valid tokenizer the run would succeed against the
/// mock, which accepts any model name. The test must therefore pass
/// `--tokenizer` explicitly: when absent the harness injects its valid
/// default tokenizer (`common.rs` appends `--tokenizer`), which would
/// silently empty the test. The stderr assertion pins the failure to the tokenizer
/// stage so a non-zero exit for the wrong reason (e.g. a timeout kill) still
/// fails the test.
#[tokio::test]
async fn test_invalid_model_name_exits_with_error() {
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model this-model-does-not-exist-and-will-fail \
             --tokenizer this-model-does-not-exist-and-will-fail \
             --url {} \
             --request-count 10 \
             --concurrency 2",
            h.mock.url
        ),
        60,
    );
    assert_ne!(
        r.exit_code, 0,
        "Expected non-zero exit code when model/tokenizer fails to load"
    );
    assert!(
        r.stderr.contains("this-model-does-not-exist-and-will-fail"),
        "Expected the failure to name the unresolvable tokenizer; stderr:\n{}",
        r.stderr
    );
}

/// With no `--tokenizer`, the tokenizer
/// name derives from the required `--model` (the oracle returns
/// `self.name or model_name`), so an unresolvable model FAILS tokenizer
/// loading rather than silently running to exit 0 on a hidden `builtin`
/// fallback. This is
/// the default error path of the case above: same bogus name, no
/// `--tokenizer` flag at all (`run_without_tokenizer` suppresses the
/// harness's default-tokenizer injection).
#[tokio::test]
async fn test_unknown_model_without_tokenizer_fails_naming_the_model() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model this-model-does-not-exist-and-will-fail \
         --url {} \
         --request-count 10 \
         --concurrency 2",
        h.mock.url
    ));
    assert_ne!(
        r.exit_code, 0,
        "an unknown model must fail tokenizer derivation; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("this-model-does-not-exist-and-will-fail"),
        "the failure must name the derived tokenizer (the model); stderr:\n{}",
        r.stderr
    );
}

/// Placeholder branch: a placeholder model
/// name keeps the `builtin` tokenizer WITH the oracle's verbatim warning, so
/// mock-server smoke tests keep working without a network tokenizer lookup.
/// The run itself succeeds.
#[tokio::test]
async fn test_placeholder_model_warns_and_runs_on_builtin() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model mock-llama \
         --url {} \
         --request-count 2 \
         --concurrency 1",
        h.mock.url
    ));
    assert!(
        r.stdout.contains(
            "Model name 'mock-llama' looks like a placeholder; defaulting tokenizer to \
             'builtin' (tiktoken o200k_base). Pass --tokenizer <name> to override."
        ),
        "stdout must carry the verbatim placeholder warning; stdout:\n{}",
        r.stdout
    );
    assert_eq!(
        placeholder_warning_count(&r.stdout, "mock-llama"),
        1,
        "the placeholder warning fires exactly once across planner and engine; stdout:\n{}",
        r.stdout
    );
    assert_placeholder_warning_before_start(&r.stdout, "mock-llama");
    assert_placeholder_stderr_warning(&r.stderr, "mock-llama");
    assert_eq!(
        r.exit_code, 0,
        "a placeholder model still benchmarks on the builtin tokenizer; stdout:\n{}",
        r.stdout
    );
}

/// Nameless-section branch: a Config-v2 `tokenizer:` section
/// WITHOUT a `name` is the oracle's "no tokenizer explicitly set" case
/// (`not (tokenizer_cfg and tokenizer_cfg.name)`), so a placeholder model
/// still swaps to the `builtin` tokenizer WITH the verbatim warning instead
/// of deriving the fake model name as a Hub repository id and failing the
/// lookup.
#[tokio::test]
async fn test_nameless_tokenizer_section_keeps_placeholder_swap() {
    let h = AIPerfHarness::new().await;
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("nameless_tokenizer.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: mock-llama\n\
            \x20 tokenizer:\n\
            \x20   trustRemoteCode: false\n\
            \x20 endpoint:\n\
            \x20   url: {}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20 dataset:\n\
            \x20   type: synthetic\n\
            \x20   entries: 2\n\
            \x20   prompts:\n\
            \x20     isl: 8\n\
            \x20     osl: 4\n\
            \x20 profiling:\n\
            \x20   type: concurrency\n\
            \x20   requests: 2\n\
            \x20   concurrency: 1\n",
            h.mock.url
        ),
    )
    .unwrap();
    let r = h.run_without_tokenizer(&format!("--config {}", config.display()));
    assert!(
        r.stdout.contains(
            "Model name 'mock-llama' looks like a placeholder; defaulting tokenizer to \
             'builtin' (tiktoken o200k_base). Pass --tokenizer <name> to override."
        ),
        "a nameless tokenizer section must keep the placeholder swap and warning; stdout:\n{}",
        r.stdout
    );
    assert_eq!(
        placeholder_warning_count(&r.stdout, "mock-llama"),
        1,
        "the nameless-section warning fires exactly once; stdout:\n{}",
        r.stdout
    );
    assert_placeholder_warning_before_start(&r.stdout, "mock-llama");
    assert_placeholder_stderr_warning(&r.stderr, "mock-llama");
    assert_eq!(
        r.exit_code, 0,
        "the run benchmarks on the builtin tokenizer; stdout:\n{}",
        r.stdout
    );
}

/// Multi-model placeholder warnings: with no `--tokenizer`, the
/// oracle's per-model placeholder partition warns once per placeholder
/// model name — the primary AND the secondaries — while the run benchmarks
/// on the primary's derived tokenizer (`builtin` here, since the primary is
/// a placeholder).
#[tokio::test]
async fn test_multi_model_placeholder_models_each_warn() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model-names mock-primary,mock-secondary \
         --url {} \
         --request-count 2 \
         --concurrency 1",
        h.mock.url
    ));
    assert_eq!(
        placeholder_warning_count(&r.stdout, "mock-primary"),
        1,
        "the primary placeholder model warns exactly once; stdout:\n{}",
        r.stdout
    );
    assert_eq!(
        placeholder_warning_count(&r.stdout, "mock-secondary"),
        1,
        "the secondary placeholder model warns exactly once too (oracle per-model \
         partition); stdout:\n{}",
        r.stdout
    );
    assert_eq!(
        r.stdout.matches("looks like a placeholder").count(),
        2,
        "exactly two placeholder warnings in all — none dropped, none duplicated; stdout:\n{}",
        r.stdout
    );
    // The count assertions above are order-blind; pin the emission order by
    // byte offset — the primary's warning (from tokenizer-name detection)
    // precedes the secondary loop's (canonical_plan.rs model order).
    let primary_offset = r
        .stdout
        .find("Model name 'mock-primary' looks like a placeholder")
        .expect("primary placeholder warning present");
    let secondary_offset = r
        .stdout
        .find("Model name 'mock-secondary' looks like a placeholder")
        .expect("secondary placeholder warning present");
    assert!(
        primary_offset < secondary_offset,
        "the primary placeholder warning must precede the secondary's; stdout:\n{}",
        r.stdout
    );
    for model in ["mock-primary", "mock-secondary"] {
        assert_placeholder_warning_before_start(&r.stdout, model);
        assert_placeholder_stderr_warning(&r.stderr, model);
    }
    assert_eq!(
        r.exit_code, 0,
        "the run benchmarks on the primary's derived builtin tokenizer; stdout:\n{}",
        r.stdout
    );
}

/// Mixed partition: the oracle's `_partition_fake_models` warns
/// ONLY for the placeholder names — the real primary derives its tokenizer
/// from its own name with no warning, while the placeholder secondary warns
/// exactly once. The primary here is the suite's offline tokenizer path:
/// path-like names are never placeholders (the oracle's first placeholder
/// rule) and resolve against the local filesystem, so the derived primary
/// tokenizer loads offline.
#[tokio::test]
async fn test_mixed_models_warn_only_for_the_placeholder() {
    let h = AIPerfHarness::new().await;
    let primary = default_tokenizer();
    let r = h.run_without_tokenizer(&format!(
        "--model-names {primary},mock-secondary \
         --url {} \
         --request-count 2 \
         --concurrency 1",
        h.mock.url
    ));
    assert_eq!(
        placeholder_warning_count(&r.stdout, "mock-secondary"),
        1,
        "the placeholder secondary warns exactly once; stdout:\n{}",
        r.stdout
    );
    assert_eq!(
        r.stdout.matches("looks like a placeholder").count(),
        1,
        "the real primary must not warn — exactly one warning in all; stdout:\n{}",
        r.stdout
    );
    assert_placeholder_warning_before_start(&r.stdout, "mock-secondary");
    assert_placeholder_stderr_warning(&r.stderr, "mock-secondary");
    assert_eq!(
        r.exit_code, 0,
        "the run benchmarks on the primary's derived tokenizer; stdout:\n{}",
        r.stdout
    );
}

/// Explicit-tokenizer branch: with `--tokenizer` set, the oracle
/// never partitions the model list at all — the fallback is gated on
/// `not (tokenizer_cfg and tokenizer_cfg.name)` ("Explicit --tokenizer
/// always wins") — so a placeholder model name runs on the explicit
/// tokenizer with ZERO placeholder warnings.
#[tokio::test]
async fn test_explicit_tokenizer_suppresses_placeholder_warnings() {
    let h = AIPerfHarness::new().await;
    let tokenizer = default_tokenizer();
    let r = h.run_without_tokenizer(&format!(
        "--model mock-llama \
         --tokenizer {tokenizer} \
         --url {} \
         --request-count 2 \
         --concurrency 1",
        h.mock.url
    ));
    assert_eq!(
        r.stdout.matches("looks like a placeholder").count(),
        0,
        "an explicit tokenizer suppresses the placeholder partition entirely; stdout:\n{}",
        r.stdout
    );
    assert_eq!(r.stderr.matches("looks like a placeholder").count(), 0);
    assert_eq!(
        r.exit_code, 0,
        "the run benchmarks on the explicit tokenizer; stdout:\n{}",
        r.stdout
    );
}

#[tokio::test]
async fn test_cli_scoped_log_filter_controls_placeholder_warnings() {
    for (directive, expected) in [("error,aiperf=info", 1), ("error,aiperf=error", 0)] {
        let h = AIPerfHarness::new().await;
        let r = h.run_no_server_env(
            &format!(
                "profile --model-names mock-primary,mock-secondary --url {} \
                 --request-count 2 --concurrency 1 --artifact-dir {}",
                h.mock.url,
                h.artifact_path().display()
            ),
            &[("AIPERF_LOG", directive)],
        );
        for model in ["mock-primary", "mock-secondary"] {
            assert_eq!(
                placeholder_warning_count(&r.stdout, model),
                expected,
                "{}",
                r.stdout
            );
            assert_eq!(
                placeholder_warning_count(&r.stderr, model),
                expected,
                "{}",
                r.stderr
            );
            if expected == 1 {
                assert_placeholder_warning_before_start(&r.stdout, model);
                assert_placeholder_stderr_warning(&r.stderr, model);
            }
        }
        assert_eq!(r.exit_code, 0, "{}\n{}", r.stdout, r.stderr);
    }
}

/// Default error path: an unrecognized `--endpoint-type` fails
/// during planning with every valid type named and the closest one
/// suggested, mirroring the oracle's suggestion-plus-known-list UX. Asking
/// for streaming must not replace that diagnostic: the warn-and-disable
/// streaming fallback leaves unresolved endpoint types to registry admission.
#[tokio::test]
async fn test_unknown_endpoint_type_suggests_the_closest_valid_type() {
    let h = AIPerfHarness::new().await;
    for streaming in ["", " --streaming"] {
        let r = h.run(&format!(
            "--model mock-llama \
             --url {} \
             --endpoint-type chatt{streaming} \
             --request-count 2 \
             --concurrency 1",
            h.mock.url
        ));
        assert_ne!(
            r.exit_code, 0,
            "an unrecognized --endpoint-type must fail planning ({streaming:?}); stderr:\n{}",
            r.stderr
        );
        assert!(
            r.stderr.contains("valid endpoint types:"),
            "the failure must name the valid endpoint types ({streaming:?}); stderr:\n{}",
            r.stderr
        );
        assert!(
            r.stderr.contains("did you mean 'chat'?"),
            "the failure must suggest the closest valid type ({streaming:?}); stderr:\n{}",
            r.stderr
        );
    }
}

/// Default error path: an unrecognized `--custom-dataset-type`
/// names every natively supported type and suggests the closest one instead
/// of the bare "not supported" refusal.
#[tokio::test]
async fn test_unknown_custom_dataset_type_names_valid_types() {
    let h = AIPerfHarness::new().await;
    let fixture = tempfile::tempdir().unwrap();
    let input = write_jsonl(
        fixture.path(),
        "traces.jsonl",
        &[serde_json::json!({"text": "hello"})],
    );
    let r = h.run(&format!(
        "--model mock-llama \
         --url {} \
         --input-file {} \
         --custom-dataset-type mooncake_trac \
         --request-count 2 \
         --concurrency 1",
        h.mock.url,
        input.display()
    ));
    assert_ne!(
        r.exit_code, 0,
        "an unrecognized --custom-dataset-type must fail; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("native profile does not support this --custom-dataset-type 'mooncake_trac'"),
        "the failure must name the rejected value; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("did you mean 'mooncake_trace'?"),
        "the failure must suggest the closest valid type; stderr:\n{}",
        r.stderr
    );
}

/// Default error path: an `audio_transcription` run over a
/// text-only synthetic dataset fails with the deduplicated message and the
/// fix hint — the audit observed the message text twice ("invalid endpoint
/// request: audio transcription requires audio content: invalid endpoint
/// request: ...") with no pointer to the audio-generating flags.
#[tokio::test]
async fn test_audio_transcription_without_audio_fails_with_hint_once() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model mock-llama \
         --url {} \
         --endpoint-type audio_transcription \
         --request-count 1 \
         --concurrency 1",
        h.mock.url
    ));
    assert_ne!(
        r.exit_code, 0,
        "audio_transcription without audio must fail; stdout:\n{}",
        r.stdout
    );
    const NEEDLE: &str = "audio transcription requires audio content; scheduled synthetic runs can generate audio inputs with --audio-length-mean and --audio-batch-size; dag_jsonl graph runs require current-authored held WAV input_audio";
    assert!(
        r.stdout.contains(NEEDLE),
        "stdout must carry the verbatim message with the fix hint; stdout:\n{}",
        r.stdout
    );
    assert_eq!(
        r.stdout.matches(NEEDLE).count(),
        1,
        "the message must not be duplicated; stdout:\n{}",
        r.stdout
    );
}
