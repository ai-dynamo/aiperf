// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native process contracts for frozen-registry plugin introspection.

use std::process::{Command, Output};

fn run(arguments: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(arguments)
    .output()
    .expect("run native aiperf")
}

#[test]
fn workload_listing_renders_compiled_descriptor_metadata() {
    let output = run(&["plugins", "list", "workloads", "--markdown"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains(
            "| workloads | `scheduled` | Clock-paced scheduled request and session workloads |"
        ),
        "{stdout}"
    );
    assert!(
        stdout.contains(
            "| workloads | `graph` | Direct authored DAG lowering and whole-trace graph execution |"
        ),
        "{stdout}"
    );
    assert!(stdout.contains("| workloads | `static_accuracy` | Canonical-evaluator static accuracy over the scheduled HTTP path |"), "{stdout}");
}

/// Every supported dataset format must be listed by the production binary.
///
/// `aiperf-engine`'s `BuiltinLoadersExtension` retains the stock formats by
/// calling `aiperf_workloads::dataset::link()`, whose catalog declares each
/// bundle module and keeps its `linkme` registrations in the binary. A bundle
/// module the catalog omits can be missing from the compiled registry, and
/// `dataset_format.selected.v1` then refuses a `profile` run that selects it.
///
/// **This is a smoke check on the listing, not a guard against that
/// regression.** It runs the `aiperf` binary that `cargo test` builds, which is
/// not the production binary: the test profile resolves the crate's
/// dev-dependency features (for example `aiperf-workloads/test-util`), so this
/// check cannot establish what a plain `cargo build -p aiperf --bin aiperf`
/// binary retains.
///
/// The guard is
/// `every_dataset_format_crate_is_a_direct_runtime_dependency`,
/// which asserts the dependency and link-point invariant and does fail on such
/// a tree. The executable check is the listing of a binary built by
/// `cargo build -p aiperf --bin aiperf` outside `cargo test`.
#[test]
fn dataset_listing_contains_every_supported_format() {
    let output = run(&["plugins", "list", "datasets", "--markdown"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 dataset listing");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for format in [
        "synthetic",
        "synthetic_rankings",
        "single_turn",
        "multi_turn",
        "random_pool",
        "raw_payload",
        "inputs_json",
        "mooncake_trace",
        "bailian_trace",
        "burst_gpt_trace",
        "sagemaker_data_capture",
        "baseten_trace",
        "hf_asr",
        "exgentic",
        "exgentic_v2",
        "accuracy",
        "mt_bench",
        "mmvu",
        "spec_bench",
        "speed_bench",
        "speed_bench_qualitative",
        "speed_bench_throughput_1k",
        "speed_bench_throughput_2k",
        "speed_bench_throughput_8k",
        "speed_bench_throughput_16k",
        "speed_bench_throughput_32k",
        "speed_bench_throughput_100k",
        "h_cua_perf",
        "hf_instruction_response",
        "hf_conversation",
        "hf",
        "mooncake_hf",
        "sharegpt",
    ] {
        assert!(
            stdout.contains(&format!("| datasets | `{format}` |")),
            "dataset format `{format}` is not selectable in the production \
             binary; stdout:\n{stdout}"
        );
    }
}

#[cfg(feature = "streaming")]
#[test]
fn streaming_listings_render_compiled_descriptor_metadata() {
    for (category, expected_id) in [
        ("stream_sources", "local"),
        ("stream_formats", "baseten_trace"),
        ("stream_session_programs", "conversation"),
        ("stream_action_sinks", "scheduled_request"),
    ] {
        let output = run(&["plugins", "list", category, "--markdown"]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{category} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains(&format!("| {category} | `{expected_id}` |")),
            "{category} stdout:\n{stdout}"
        );
    }
}

/// The oracle enumerates its `search_recipe` plugin category, so every recipe
/// name `--search-recipe` accepts is discoverable. The native recipes are
/// compiled, so the same listing projects the compiled catalog.
#[test]
fn search_recipe_listing_renders_the_compiled_catalog() {
    let output = run(&["plugins", "search_recipe"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for name in [
        "concurrency-ramp",
        "decode-itl-curve",
        "max-concurrency-under-sla",
        "max-goodput-under-slo",
        "max-throughput-itl-sla",
        "max-throughput-ttft-sla",
        "pareto-sweep",
        "prefill-ttft-curve",
    ] {
        assert!(stdout.contains(name), "{name} missing from:\n{stdout}");
    }
    assert!(stdout.contains("search_recipes"), "{stdout}");
    assert!(!stdout.contains("workloads"), "{stdout}");
}

#[test]
fn search_recipe_markdown_escapes_pipes_in_descriptions() {
    // `max-concurrency-under-sla`'s description contains literal `|`
    // characters (`--search-style {smooth_isotonic|monotonic|bo|optuna|grid}`);
    // the docs-ready Markdown table must still render three cells per row.
    let output = run(&["plugins", "list", "search_recipes", "--markdown"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let row = stdout
        .lines()
        .find(|line| line.contains("max-concurrency-under-sla"))
        .expect("max-concurrency-under-sla row");
    assert!(
        row.contains("smooth_isotonic\\|monotonic"),
        "pipes must be escaped: {row}"
    );
    assert_eq!(
        row.matches(" | ").count(),
        2,
        "row must keep three cells: {row}"
    );
}

#[test]
fn flat_search_recipe_name_form_shows_one_recipe() {
    let output = run(&["plugins", "search_recipe", "pareto-sweep"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("category: search_recipes\n"), "{stdout}");
    assert!(stdout.contains("id: pareto-sweep\n"), "{stdout}");
}

#[test]
fn flat_search_recipe_name_form_accepts_the_oracle_alias() {
    // `--search-recipe PARETO_SWEEP` resolves, so its details must too.
    let output = run(&["plugins", "search_recipe", "PARETO_SWEEP"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("id: pareto-sweep\n"), "{stdout}");
}

#[test]
fn unknown_category_filter_fails_closed() {
    let output = run(&["plugins", "list", "workloa"]);
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");

    assert_eq!(output.status.code(), Some(2));
    assert!(
        output.stdout.is_empty(),
        "stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(stderr.contains("unknown category \"workloa\""), "{stderr}");
    assert!(stderr.contains("workloads"), "{stderr}");
}

/// The oracle's flat cyclopts shape (`aiperf plugins [category] [name]
/// [--all] [--validate]`) is accepted without the `list` subcommand.
#[test]
fn flat_category_form_lists_one_category() {
    let output = run(&["plugins", "endpoint"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("endpoints"), "{stdout}");
    assert!(stdout.contains("chat"), "{stdout}");
    assert!(!stdout.contains("workloads"), "{stdout}");
}

/// The oracle coerces the category through cyclopts' `get_enum_member` with
/// `default_name_transform` (lowercase, `_`/`-` folded, leading/trailing
/// separators stripped), so `ENDPOINT`, `Endpoint`, and `_endpoint` select the
/// same category as `endpoint`. The native filter must agree.
/// `ENDPOINTS` is the native plural addition, not oracle behaviour.
#[test]
fn flat_category_form_normalizes_case_and_separators() {
    for spelling in ["ENDPOINT", "Endpoint", "_endpoint", "ENDPOINTS"] {
        let output = run(&["plugins", spelling]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{spelling} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("endpoints"), "{spelling} stdout:\n{stdout}");
        assert!(stdout.contains("chat"), "{spelling} stdout:\n{stdout}");
        assert!(
            !stdout.contains("workloads"),
            "{spelling} stdout:\n{stdout}"
        );
    }
}

/// The `-`→`_` fold on the category path. Only the `stream_*` categories carry
/// an underscore, so this rides the streaming gate.
#[cfg(feature = "streaming")]
#[test]
fn flat_category_form_folds_dashes_to_underscores() {
    for spelling in ["stream-sources", "STREAM-SOURCES"] {
        let output = run(&["plugins", spelling]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{spelling} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("stream_sources"),
            "{spelling} stdout:\n{stdout}"
        );
    }
}

/// Normalization must not weaken the unknown-category refusal.
#[test]
fn flat_unknown_category_still_fails_after_normalization() {
    let output = run(&["plugins", "ENDPOIN"]);
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr.contains("unknown category \"ENDPOIN\""), "{stderr}");
    assert!(stderr.contains("endpoints"), "{stderr}");
}

#[test]
fn flat_category_name_form_shows_one_plugin() {
    let output = run(&["plugins", "endpoint", "chat"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("category: endpoints\n"), "{stdout}");
    assert!(stdout.contains("id: chat\n"), "{stdout}");
}

#[test]
fn flat_unknown_plugin_name_fails_closed() {
    let output = run(&["plugins", "endpoint", "nope"]);
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");

    assert_eq!(output.status.code(), Some(2));
    assert!(
        stderr.contains("category `endpoints` has no plugin \"nope\""),
        "{stderr}"
    );
    assert!(stderr.contains("chat"), "{stderr}");
}

/// The oracle's `get_entry` normalizes the requested name with
/// `_normalize_name` (`lower()` + `-`→`_`) before lookup, so `CHAT` selects the
/// `chat` descriptor.
#[test]
fn flat_plugin_name_lookup_normalizes_case() {
    for spelling in ["CHAT", "Chat"] {
        let output = run(&["plugins", "endpoint", spelling]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{spelling} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("id: chat\n"),
            "{spelling} stdout:\n{stdout}"
        );
    }
}

/// The dash half of the same rule: an underscore-bearing plugin id must be
/// reachable through its dashed spelling, which is what `_normalize_name`'s
/// `-`→`_` fold buys upstream.
#[test]
fn flat_plugin_name_lookup_folds_dashes_to_underscores() {
    for spelling in ["static-accuracy", "STATIC-ACCURACY"] {
        let output = run(&["plugins", "workload", spelling]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{spelling} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("id: static_accuracy\n"),
            "{spelling} stdout:\n{stdout}"
        );
    }
}

#[test]
fn flat_all_form_lists_every_category() {
    let output = run(&["plugins", "--all"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("endpoints"), "{stdout}");
    assert!(stdout.contains("workloads"), "{stdout}");
}

/// The oracle's `--validate` reported the health of its registered plugins;
/// the native equivalent validates the compiled registry and reports the same
/// `(OK)`/terminal-line shape.
#[test]
fn validate_reports_the_compiled_registry() {
    for arguments in [
        vec!["plugins", "--validate"],
        vec!["plugins", "-v"],
        vec!["plugins", "list", "--validate"],
        vec!["plugins", "--all", "--validate"],
    ] {
        let output = run(&arguments);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin report");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{arguments:?} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("Validating plugins..."), "{stdout}");
        assert!(stdout.contains("(OK) Plugin registry"), "{stdout}");
        assert!(stdout.contains("All checks passed"), "{stdout}");
    }
}

/// `--validate` must not swallow an unknown option, an unresolvable category,
/// or excess positionals. The category is resolved against the native compiled-registry
/// categories, not the oracle's `PluginType`; this is a known divergence.
#[test]
fn validate_rejects_unknown_options_categories_and_excess_positionals() {
    for arguments in [
        vec!["plugins", "--validate", "--bogus"],
        vec!["plugins", "bogus", "--validate"],
        vec!["plugins", "endpoint", "chat", "extra", "--validate"],
        // `list` takes one category; the flat form takes a category and a name.
        vec!["plugins", "list", "endpoint", "chat", "--validate"],
        vec!["plugins", "--validate", "--markdown"],
    ] {
        let output = run(&arguments);
        let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");

        assert_eq!(output.status.code(), Some(2), "{arguments:?}");
        assert!(output.stdout.is_empty(), "{arguments:?} stdout");
        assert!(!stderr.contains("All checks passed"), "{stderr}");
    }
}

/// The native `list` subcommand is identified by its command position — the
/// first token ahead of the end-of-options delimiter — not by the merged
/// positional vector. A `list` token after `--` is a category positional, so it
/// must be refused as an unknown category instead of being consumed as the
/// subcommand, and the two-positional flat form must not collapse into the
/// one-positional list form.
///
/// The control (`plugins list --validate`) pins that the subcommand in its real
/// command position still validates, so this is a position refinement rather
/// than a removal of the list form.
#[test]
fn validate_does_not_promote_a_post_delimiter_list_to_the_subcommand() {
    // `list` after `--` is the category positional, and it is not a category.
    let one = run(&["plugins", "--validate", "--", "list"]);
    assert_eq!(
        one.status.code(),
        Some(2),
        "a post-delimiter `list` is a category positional, not the subcommand; stderr:\n{}",
        String::from_utf8_lossy(&one.stderr)
    );
    let stderr = String::from_utf8_lossy(&one.stderr);
    assert!(
        stderr.contains("unknown category \"list\""),
        "the post-delimiter `list` must be refused as an unknown category:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&one.stdout).contains("All checks passed"),
        "a post-delimiter `list` must not run validation"
    );

    // `plugins --validate -- list endpoint` is the flat two-positional form:
    // `list` is the category and is refused, rather than being dropped as the
    // subcommand so that `endpoint` is accepted as its category.
    let two = run(&["plugins", "--validate", "--", "list", "endpoint"]);
    assert_eq!(
        two.status.code(),
        Some(2),
        "`list endpoint` after `--` is the flat form; stderr:\n{}",
        String::from_utf8_lossy(&two.stderr)
    );
    let stderr = String::from_utf8_lossy(&two.stderr);
    assert!(
        stderr.contains("unknown category \"list\""),
        "the post-delimiter `list` must be the refused category, not the dropped subcommand:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&two.stdout).contains("All checks passed"),
        "`list endpoint` after `--` must not run validation"
    );

    // Control: the subcommand in its real command position still validates.
    let control = run(&["plugins", "list", "--validate"]);
    assert_eq!(
        control.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&control.stderr)
    );
    assert!(
        String::from_utf8_lossy(&control.stdout).contains("All checks passed"),
        "stdout:\n{}",
        String::from_utf8_lossy(&control.stdout)
    );
}

/// The category positional names this binary's own compiled-registry
/// categories, which are disjoint from the oracle's `PluginType`. Pin both
/// directions so the divergence stays visible: an oracle-only category is a
/// usage error here, and a native category is not.
#[test]
fn validate_resolves_the_native_category_set_not_the_oracle_plugin_type() {
    for oracle_only in ["timing_strategy", "dataset_sampler", "service"] {
        let output = run(&["plugins", oracle_only, "--validate"]);
        assert_eq!(
            output.status.code(),
            Some(2),
            "oracle-only category {oracle_only:?} must be a native usage error"
        );
    }
    for native in ["datasets", "samplers", "workloads"] {
        let output = run(&["plugins", native, "--validate"]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "native category {native:?} must validate: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The oracle's parser answers `--help` before its match arms run, so help
/// wins over `--validate`; the flat category/name form still validates.
#[test]
fn validate_keeps_help_and_the_flat_name_form() {
    let help = run(&["plugins", "--validate", "--help"]);
    let help_stdout = String::from_utf8(help.stdout).expect("UTF-8 plugin help");
    assert_eq!(help.status.code(), Some(0));
    assert!(
        help_stdout.contains("Usage: aiperf plugins"),
        "{help_stdout}"
    );
    assert!(!help_stdout.contains("All checks passed"), "{help_stdout}");

    let flat = run(&["plugins", "endpoint", "chat", "--validate"]);
    let flat_stdout = String::from_utf8(flat.stdout).expect("UTF-8 plugin report");
    assert_eq!(
        flat.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&flat.stderr)
    );
    assert!(flat_stdout.contains("All checks passed"), "{flat_stdout}");
}

/// The oracle's parser answers `--help` before its match arms run, so a help
/// flag anywhere ahead of `--` prints the plugins help and exits 0 even when
/// the leading token is an unknown category or a stray option. The native
/// `list` subcommand keeps its own help.
#[test]
fn help_wins_over_the_flat_form_arguments() {
    for arguments in [
        vec!["plugins", "bogus", "--help"],
        vec!["plugins", "endpoint", "--help"],
        vec!["plugins", "--all", "--help"],
        vec!["plugins", "--markdown", "--help"],
        vec!["plugins", "bogus", "-h"],
    ] {
        let output = run(&arguments);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin help");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{arguments:?} must print help and exit 0; stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("Usage: aiperf plugins"),
            "{arguments:?} must print the plugins help:\n{stdout}"
        );
    }
    // The native `list` subcommand owns its own help.
    let list = run(&["plugins", "list", "--help"]);
    let list_stdout = String::from_utf8(list.stdout).expect("UTF-8 list help");
    assert_eq!(list.status.code(), Some(0));
    assert!(
        list_stdout.contains("Usage: aiperf plugins list"),
        "{list_stdout}"
    );
}

/// The end-of-options delimiter `--` turns every following token into a
/// positional, so a help or validation spelling after it must not print help
/// or run validation. This is the negative control for the delimiter contract
/// the help handling claims.
#[test]
fn tokens_after_the_delimiter_are_positionals_not_options() {
    // `--validate` is a real option ahead of `--`, but the trailing `--help`
    // is a category positional, so the arm must refuse it rather than print
    // help with code 0.
    let validate_then_help = run(&["plugins", "--validate", "--", "--help"]);
    assert_eq!(
        validate_then_help.status.code(),
        Some(2),
        "a trailing `--help` is a positional; stderr:\n{}",
        String::from_utf8_lossy(&validate_then_help.stderr)
    );
    let stderr = String::from_utf8_lossy(&validate_then_help.stderr);
    assert!(
        stderr.contains("unknown category"),
        "the trailing `--help` must be refused as a category positional:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&validate_then_help.stdout).contains("Usage: aiperf plugins"),
        "a trailing `--help` must not print help"
    );
    assert!(
        !String::from_utf8_lossy(&validate_then_help.stdout).contains("All checks passed"),
        "a trailing `--help` must not run validation"
    );

    // A `--validate` after `--` is a positional, so the flat form must not
    // activate validation; the trailing `--help` is an excess positional.
    let flat_then_validate = run(&["plugins", "endpoint", "--", "--validate", "--help"]);
    assert_eq!(
        flat_then_validate.status.code(),
        Some(2),
        "trailing `--validate --help` are positionals; stderr:\n{}",
        String::from_utf8_lossy(&flat_then_validate.stderr)
    );
    let stderr = String::from_utf8_lossy(&flat_then_validate.stderr);
    assert!(
        stderr.contains("unexpected argument"),
        "the second trailing token must be an excess positional:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&flat_then_validate.stdout).contains("All checks passed"),
        "a trailing `--validate` must not run validation"
    );
    assert!(
        !String::from_utf8_lossy(&flat_then_validate.stdout).contains("Usage: aiperf plugins"),
        "a trailing `--help` must not print help"
    );

    // A leading delimiter makes the first trailing token the category, even
    // when it is spelled like an option.
    let delimiter_first = run(&["plugins", "--", "--help"]);
    assert_eq!(
        delimiter_first.status.code(),
        Some(2),
        "a leading `--` makes `--help` a category positional; stderr:\n{}",
        String::from_utf8_lossy(&delimiter_first.stderr)
    );
    assert!(
        String::from_utf8_lossy(&delimiter_first.stderr).contains("unknown category"),
        "stderr:\n{}",
        String::from_utf8_lossy(&delimiter_first.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&delimiter_first.stdout).contains("Usage: aiperf plugins"),
        "a trailing `--help` must not print help"
    );

    // `--validate` before the delimiter still validates, and the trailing
    // token is a valid category positional.
    let valid = run(&["plugins", "--validate", "--", "endpoints"]);
    assert_eq!(
        valid.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    assert!(
        String::from_utf8_lossy(&valid.stdout).contains("All checks passed"),
        "stdout:\n{}",
        String::from_utf8_lossy(&valid.stdout)
    );
}

/// A leading `--` ends option territory for the whole invocation, not just for
/// the top-level dispatch: the tokens after the category are positionals too.
/// The delimiter state must survive into the flat form, so an option-looking
/// token is the plugin NAME (unknown -> 2) and a second `--` is itself the name
/// with the next token excess (-> 2).
///
/// The delimiter test above has three negative invocations and one positive
/// control; none of them places a *valid category* after a leading delimiter
/// followed by an option-looking token, which is the gap this covers.
#[test]
fn leading_delimiter_keeps_the_flat_form_positional() {
    // `--markdown` after the leading delimiter is the plugin name, not the
    // listing option: an unknown plugin is a usage error, not a Markdown
    // listing with code 0.
    let markdown = run(&["plugins", "--", "endpoint", "--markdown"]);
    assert_eq!(
        markdown.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&markdown.stderr)
    );
    let stderr = String::from_utf8_lossy(&markdown.stderr);
    assert!(
        stderr.contains("has no plugin \"--markdown\""),
        "`--markdown` must be the plugin-name positional:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&markdown.stdout).contains("| category | id | description |"),
        "a trailing `--markdown` must not render a Markdown listing"
    );

    // `--help` is the plugin name, not a help request.
    let help = run(&["plugins", "--", "endpoint", "--help"]);
    assert_eq!(
        help.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&help.stderr)
    );
    let stderr = String::from_utf8_lossy(&help.stderr);
    assert!(
        stderr.contains("has no plugin \"--help\""),
        "`--help` must be the plugin-name positional:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&help.stdout).contains("Usage: aiperf plugins"),
        "a trailing `--help` must not print help"
    );

    // A second `--` is an ordinary positional: it is the name, and `chat` is
    // an excess positional.
    let second = run(&["plugins", "--", "endpoint", "--", "chat"]);
    assert_eq!(
        second.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(
        stderr.contains("unexpected argument \"chat\""),
        "the second `--` is the name and `chat` is excess:\n{stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&second.stdout).contains("category: endpoints"),
        "a second `--` must not be consumed as another delimiter"
    );

    // Control: the accepted leading-delimiter form still lists the category.
    let control = run(&["plugins", "--", "endpoint"]);
    assert_eq!(
        control.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&control.stderr)
    );
    assert!(
        String::from_utf8_lossy(&control.stdout).contains("endpoints"),
        "stdout:\n{}",
        String::from_utf8_lossy(&control.stdout)
    );
}

/// `--markdown` is a documented option, so the bare form must not call it an
/// unknown option: it applies to the listing forms, and the diagnostic names
/// them.
#[test]
fn bare_markdown_names_the_listing_forms() {
    let output = run(&["plugins", "--markdown"]);
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");
    assert_eq!(output.status.code(), Some(2));
    assert!(
        !stderr.contains("unknown option"),
        "`--markdown` is documented, not unknown:\n{stderr}"
    );
    assert!(
        stderr.contains("applies to listings"),
        "the diagnostic must say what `--markdown` applies to:\n{stderr}"
    );
    assert!(
        stderr.contains("plugins list --markdown"),
        "the diagnostic must name a working form:\n{stderr}"
    );
}

/// The oracle's match arm order makes `--validate` win over a category or name
/// argument; the native port checks it before dispatch too.
#[test]
fn validate_wins_over_a_category_argument() {
    let output = run(&["plugins", "endpoint", "--validate"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin report");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("All checks passed"), "{stdout}");
    assert!(!stdout.contains("endpoints"), "{stdout}");
}

/// Categories the binary implements outside the compiled registry still list
/// their components instead of being refused as unknown categories.
#[test]
fn implemented_non_registry_categories_list_their_components() {
    for (category, expected_id) in [
        ("ui", "dashboard"),
        // The listing carries the oracle's `plugins.yaml` keys, so the ids a
        // user copies from it are the ones the oracle documents.
        ("accuracy_grader", "exact_match"),
        ("accuracy_benchmark", "mmlu_pro"),
    ] {
        let output = run(&["plugins", category]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{category} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains(expected_id),
            "{category} must list {expected_id}:\n{stdout}"
        );
    }
}

/// The detail form resolves the aliases the owning registry accepts, so the
/// oracle's spelling reaches the canonical row instead of "no plugin".
#[test]
fn accuracy_grader_details_resolve_the_oracle_alias() {
    let output = run(&["plugins", "accuracy_grader", "exact_match"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("category: accuracy_graders\n"), "{stdout}");
    // The detail row's id is the product plugin id the listing prints.
    assert!(stdout.contains("id: exact_match\n"), "{stdout}");
}

/// Every declared benchmark spelling resolves to the plugin row printed by the
/// listing, including dashed aliases whose normalized keys contain underscores.
#[test]
fn accuracy_benchmark_details_resolve_every_declared_spelling() {
    let registry = aiperf_engine::capture::accuracy::registry::AccuracyRegistry::builtin();
    for spelling in registry.benchmark_spellings() {
        let plugin_id = registry
            .benchmark_plugin_id(spelling)
            .unwrap_or_else(|| panic!("{spelling} must resolve to a plugin id"));
        let output = run(&["plugins", "accuracy_benchmark", spelling]);
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

        assert_eq!(
            output.status.code(),
            Some(0),
            "{spelling} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("category: accuracy_benchmarks\n"),
            "{spelling}: {stdout}"
        );
        assert!(
            stdout.contains(&format!("id: {plugin_id}\n")),
            "{spelling}: {stdout}"
        );
    }
}

/// Product categories this binary does not carry are named refusals that say
/// why, never `unknown category` errors.
#[test]
fn product_categories_this_binary_does_not_carry_are_named_refusals() {
    for category in [
        "plot",
        "plots",
        "record_processor",
        "analyzer",
        "dataset_composer",
    ] {
        let output = run(&["plugins", category]);
        let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");

        assert_eq!(output.status.code(), Some(2), "{category}: {stderr}");
        assert!(
            stderr.contains("is not carried natively"),
            "{category}: {stderr}"
        );
        assert!(
            !stderr.contains("unknown category"),
            "{category} is a product category, not an unknown one: {stderr}"
        );
    }
}

/// The oracle's `search_planner` category is a real category listing four
/// planners (`plugins.yaml` at pin `ea6756d171`); the native
/// binary lists the same category.
#[test]
fn search_planner_category_lists_the_four_native_planners() {
    let output = run(&["plugins", "search_planner"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for planner in ["bayesian", "monotonic_sla", "smooth_isotonic", "optuna"] {
        assert!(
            stdout.contains(&format!("search_planners  {planner}")),
            "missing {planner}:\n{stdout}"
        );
    }
    assert!(!stdout.contains("endpoints"), "{stdout}");
}

/// `plugins list request_signer` exited 2 with `unknown category`; the oracle
/// declares `sigv4` under the `request_signer` category.
#[test]
fn request_signer_category_lists_sigv4() {
    let output = run(&["plugins", "list", "request_signer"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("request_signers  sigv4"), "{stdout}");
    assert!(stdout.contains("AWS SigV4 request signing"), "{stdout}");
}

/// The oracle's default view (`show_packages_detailed`) is the installed
/// package table, not help (the oracle's `plugins` CLI command).
#[test]
fn bare_plugins_prints_the_installed_package_table() {
    let output = run(&["plugins"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let header = stdout.lines().next().unwrap_or_default();
    assert_eq!(
        header.split_whitespace().collect::<Vec<_>>(),
        ["package", "version", "plugins", "description"],
        "{stdout}"
    );
    assert!(stdout.contains("\naiperf  "), "{stdout}");
    assert!(
        stdout.contains("Usage: aiperf plugins --all to see all categories and plugins"),
        "{stdout}"
    );
    assert!(
        !stdout.contains("Usage: aiperf plugins [list]"),
        "bare `plugins` must not print help:\n{stdout}"
    );
}

/// A name outside the compiled catalog is still a usage error.
#[test]
fn unknown_category_still_fails_closed() {
    let output = run(&["plugins", "nonsense"]);
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 plugin error");

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr.contains("unknown category \"nonsense\""), "{stderr}");
    assert!(stderr.contains("search_planners"), "{stderr}");
}

/// The oracle declares `search_recipe_post_process` in `plugins.yaml`, so
/// `aiperf plugins search_recipe_post_process` enumerates its five handlers.
/// The native port compiles them; this listing is the same table
/// `postProcess.handler` validates against.
#[test]
fn search_recipe_post_process_listing_renders_the_compiled_handlers() {
    let output = run(&["plugins", "search_recipe_post_process", "--markdown"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin listing");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for handler in [
        "degradation_knee_detect",
        "itl_surface_fit",
        "pareto_sweep_export",
        "sla_breach_knee",
        "ttft_curve_fit",
    ] {
        assert!(
            stdout.contains(&format!("| search_recipe_post_process | `{handler}` |")),
            "{handler} missing from:\n{stdout}"
        );
    }
}

#[test]
fn search_recipe_post_process_details_render_one_handler() {
    let output = run(&["plugins", "search_recipe_post_process", "ttft_curve_fit"]);
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 plugin details");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("category: search_recipe_post_process\n"),
        "{stdout}"
    );
    assert!(stdout.contains("id: ttft_curve_fit\n"), "{stdout}");
    assert!(
        stdout.contains(
            "description: Fit TTFT vs ISL with linear regression; refit quadratic when r^2 is \
             below the configured floor (default 0.85). Used by the prefill-ttft-curve recipe.\n"
        ),
        "{stdout}"
    );
}
