// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profile-compilation tests of the canonical option owners and the Config-v2
//! environment layer.
//!
//! The owners and the environment layer live in `aiperf_workloads::resolve::options`; these
//! cases compile whole profiles through this crate's profile compiler (most of
//! them through the `canonical_option_test_support` harness), so they live
//! next to it. Each submodule is named after the owner or layer it pins.

mod artifacts {

    /// An explicit YAML `null` on `plot_required`/`plotRequired`,
    /// `auto_plot`/`autoPlot`, `trace`, or `show_trace_timing`/
    /// `showTraceTiming` decodes as omission. The macro emits every canonical
    /// YAML fragment field as `Option<#ty>`, so `null` decodes to `None` and
    /// the apply loop treats it as omission, matching the endpoint and
    /// metrics owners. An explicit `null` on any spelling of
    /// either key is indistinguishable from omitting the key. The fold
    /// secondary's wire field is the primary's (`trace`): a null
    /// `show_trace_timing` resolves exactly like omitting it.
    #[test]
    fn explicit_yaml_null_on_artifacts_keys_decodes_as_omission() {
        let omitted =
            crate::profile::canonical_option_test_support::compile_artifacts_yaml("", &[])
                .expect("the baseline artifacts compiles");
        for (spelling, wire_field) in [
            ("plot_required", "plot_required"),
            ("plotRequired", "plot_required"),
            ("auto_plot", "auto_plot"),
            ("autoPlot", "auto_plot"),
            ("trace", "trace"),
            ("show_trace_timing", "trace"),
            ("showTraceTiming", "trace"),
        ] {
            let nulled = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
                &format!("    {spelling}: null\n"),
                &[],
            )
            .expect("explicit null on artifacts keys must decode as omission");
            assert_eq!(
                nulled["run"]["cfg"]["artifacts"][wire_field],
                omitted["run"]["cfg"]["artifacts"][wire_field],
                "explicit null on `{spelling}` must resolve exactly like omitting the key"
            );
        }
    }

    /// The camelCase alias routes through the two-stage capture into the
    /// canonical fragment: `plotRequired: true` authors the wire field
    /// exactly as the canonical `plot_required: true` does.
    #[test]
    fn plot_required_alias_routes_through_the_capture() {
        let document = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    plotRequired: true\n",
            &[],
        )
        .expect("the camelCase alias must decode through the capture");
        assert_eq!(
            document["run"]["cfg"]["artifacts"]["plot_required"],
            serde_json::json!(true),
            "`plotRequired: true` must author `artifacts.plot_required`"
        );
    }

    /// The two-stage capture keeps the regular side's `deny_unknown_fields`
    /// effective: an unknown key that is neither a `ConfigArtifacts` field
    /// nor a canonical artifacts key fails closed and names the offending
    /// key, exactly as the hand-written decoder did.
    #[test]
    fn unknown_keys_in_artifacts_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    bogus: 1\n",
            &[],
        )
        .expect_err("an unknown artifacts key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("bogus"),
            "the failure must name the unknown key: {message}"
        );
    }

    /// The trace fold on the YAML surface: either key (either spelling)
    /// authors the one wire bool; both keys fold; an explicit `false` on the
    /// primary does not suppress an authored secondary — exactly the
    /// hand-written `trace || show_trace_timing` fold.
    #[test]
    fn trace_pair_folds_to_the_one_wire_bool() {
        for body in [
            "    trace: true\n",
            "    show_trace_timing: true\n",
            "    showTraceTiming: true\n",
            "    trace: false\n    showTraceTiming: true\n",
            "    trace: true\n    show_trace_timing: false\n",
        ] {
            let document =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml(body, &[])
                    .expect("any authored trace-pair combination compiles");
            assert_eq!(
                document["run"]["cfg"]["artifacts"]["trace"],
                serde_json::json!(true),
                "either trace-pair key enables the one wire bool: {body}"
            );
        }
        for body in ["", "    trace: false\n    showTraceTiming: false\n"] {
            let document =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml(body, &[])
                    .expect("an unauthored or all-false trace pair compiles");
            assert_eq!(
                document["run"]["cfg"]["artifacts"]["trace"],
                serde_json::json!(false),
                "neither authored (or both false) keeps the wire default: {body}"
            );
        }
    }

    /// CLI-over-YAML for the fold: a config-authored `trace: false` yields to
    /// either CLI switch (the generated CLI overlays apply after the config
    /// base, exactly like the hand-written fold push did).
    #[test]
    fn trace_pair_cli_switches_override_the_config_base() {
        for flag in ["--export-http-trace", "--show-trace-timing"] {
            let document = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
                "    trace: false\n",
                &[flag],
            )
            .expect("a CLI trace-pair switch compiles over a config base");
            assert_eq!(
                document["run"]["cfg"]["artifacts"]["trace"],
                serde_json::json!(true),
                "{flag} must override the config-authored `trace: false`"
            );
        }
    }

    /// The export-level closed set keeps its surface-specific messages: the
    /// CLI rejection rides the declared validator, the YAML rejection the
    /// hand-written consumption ensure — both verbatim.
    #[test]
    fn export_level_closed_set_messages_on_both_surfaces() {
        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "",
            &["--export-level", "bogus"],
        )
        .expect_err("a bogus --export-level must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("--export-level must be one of: summary, records, raw"),
            "the CLI closed-set message must be preserved verbatim: {message}"
        );

        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    exportLevel: bogus\n",
            &[],
        )
        .expect_err("a bogus artifacts.exportLevel must be rejected");
        let message = format!("{error:#}");
        assert!(
            message
                .contains("Config-v2 artifacts.exportLevel must be one of: summary, records, raw"),
            "the YAML closed-set message must be preserved verbatim: {message}"
        );
    }

    /// The derived export names follow an authored prefix stem on both
    /// surfaces: the default records export renames to the stem.
    #[test]
    fn derived_export_names_follow_the_prefix_stem() {
        let yaml = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    prefix: custom\n",
            &[],
        )
        .expect("an authored artifacts.prefix compiles");
        assert_eq!(
            yaml["run"]["cfg"]["artifacts"]["records_path"],
            serde_json::json!("custom.jsonl"),
            "the YAML prefix stem must rename the derived exports: {yaml}"
        );
        let cli = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "",
            &["--profile-export-prefix", "custom"],
        )
        .expect("an authored --profile-export-prefix compiles");
        assert_eq!(
            cli["run"]["cfg"]["artifacts"]["records_path"],
            serde_json::json!("custom.jsonl"),
            "the CLI prefix stem must rename the derived exports: {cli}"
        );
    }

    /// An empty prefix is a falsy `ArtifactsConfig._base()` in Config-v2 (the
    /// default filenames return) and `str(Path(''))` == `.` on the CLI (the
    /// literal stem, giving `..jsonl`). Both reach the resolved run through
    /// the public document and flag decode, not only through a typed overlay.
    #[test]
    fn empty_prefix_follows_the_oracle_on_both_surfaces() {
        let yaml = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    prefix: \"\"\n",
            &[],
        )
        .expect("an empty Config-v2 artifacts.prefix restores the default names");
        let artifacts = &yaml["run"]["cfg"]["artifacts"];
        assert!(
            artifacts
                .get("export_stem")
                .is_none_or(serde_json::Value::is_null),
            "an empty Config-v2 prefix authors no stem: {artifacts}"
        );
        assert_eq!(
            artifacts["records_path"],
            serde_json::json!("profile_export.jsonl")
        );

        let cli = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "",
            &["--profile-export-prefix", ""],
        )
        .expect("an empty CLI prefix is the literal stem `.`");
        let artifacts = &cli["run"]["cfg"]["artifacts"];
        assert_eq!(artifacts["export_stem"], serde_json::json!("."));
        assert_eq!(artifacts["records_path"], serde_json::json!("..jsonl"));

        // A parent-like CLI stem stays rejected; the empty spelling is the
        // only way to author `.`.
        for stem in ["..", "a..b"] {
            crate::profile::canonical_option_test_support::compile_artifacts_yaml(
                "",
                &["--profile-export-prefix", stem],
            )
            .expect_err("a `..`-bearing stem is not a bare filename stem");
        }
    }

    /// The oracle reduces an absolute prefix only when converting CLI flags
    /// (`_converter_runtime.py`: `p.name if p.is_absolute() else str(p)`), and
    /// `ArtifactsConfig._base()` preserves a directly configured absolute
    /// prefix. So the same absolute value is accepted on the CLI (reduced to
    /// its file name) and stays rejected as a Config-v2 `artifacts.prefix`.
    #[test]
    fn absolute_prefix_reduces_only_on_the_cli() {
        let absolute = std::env::temp_dir().join("bench");
        assert!(absolute.is_absolute(), "{absolute:?} must be absolute");
        let absolute = absolute.to_str().expect("utf-8 temp path");
        let document = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "",
            &["--profile-export-prefix", absolute],
        )
        .expect("an absolute CLI prefix must be accepted");
        assert_eq!(
            document["run"]["cfg"]["artifacts"]["export_stem"],
            serde_json::json!("bench"),
            "the CLI prefix must reduce to its file name: {document}"
        );

        // A fixed POSIX spelling is absolute on Unix and merely
        // separator-bearing on Windows; both paths reject it, and for the
        // Config-v2 surface the rejection is the unchanged stem rule.
        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    prefix: \"/abs/dir/bench\"\n",
            &[],
        )
        .expect_err("an absolute Config-v2 prefix must stay rejected");
        assert!(
            format!("{error:#}").contains("artifacts.prefix must be a relative file stem"),
            "{error:#}"
        );
    }

    /// A prefix that trims to nothing is rejected naming the authoring knob:
    /// the CLI overlay carries its flag spelling (even when authored through
    /// the visible alias), the YAML push its key path.
    #[test]
    fn prefix_errors_name_the_authoring_knob() {
        for (argv, label) in [
            (
                &["--profile-export-prefix", "///"][..],
                "--profile-export-prefix",
            ),
            (
                &["--profile-export-file", "///"][..],
                "--profile-export-prefix",
            ),
        ] {
            let error =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml("", argv)
                    .expect_err("a trim-empty CLI prefix must be rejected");
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!("{label} must not be empty")),
                "the rejection must name {label}: {message}"
            );
        }
        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    prefix: \"///\"\n",
            &[],
        )
        .expect_err("a trim-empty artifacts.prefix must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("artifacts.prefix must not be empty"),
            "the YAML rejection must name the key path: {message}"
        );

        // The control-character rejection is the same authoring rule set, so
        // it must name the knob at the compile boundary too — not only in the
        // `results-layout` unit test and the boundary wrapper's own unit test.
        for (argv, label) in [
            (
                &["--profile-export-prefix", "a\u{7}b"][..],
                "--profile-export-prefix",
            ),
            (
                &["--profile-export-file", "a\nb"][..],
                "--profile-export-prefix",
            ),
        ] {
            let error =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml("", argv)
                    .expect_err("a control-character CLI prefix must be rejected");
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!("{label} must be a relative file stem")),
                "the rejection must name {label}: {message}"
            );
        }
    }

    /// Authoring both spellings of the one canonical artifacts key in a
    /// single section is a duplicate-spelling error, not a silent
    /// last-one-wins: the capture split routes both to the fragment, whose
    /// serde decode rejects the duplicate.
    #[test]
    fn duplicate_plot_required_spellings_are_rejected() {
        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    plot_required: true\n    plotRequired: false\n",
            &[],
        )
        .expect_err("duplicate spellings of one canonical key must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("plot_required") || message.contains("duplicate"),
            "the failure must name the duplicated field: {message}"
        );
    }

    /// Behavior floor for the `records` union leaf's positive arms: `true`
    /// selects the default JSONL records path alone, and a format list
    /// dispatches per format (both paths for `[jsonl, csv]`). The negative
    /// arms (`false` clears every records path, `[]` and `[bogus]` fail with
    /// the hand-written messages) are pinned by
    /// `config_v2_artifact_policy_preserves_false_and_cli_overrides` and the
    /// generated invalid-sample tests.
    #[test]
    fn records_true_and_format_lists_project_the_records_paths() {
        let enabled = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    records: true\n",
            &[],
        )
        .expect("records: true compiles");
        assert_eq!(
            enabled["run"]["cfg"]["artifacts"]["records_path"],
            serde_json::json!("profile_export.jsonl"),
            "`true` selects the JSONL records path: {enabled}"
        );
        assert!(
            enabled["run"]["cfg"]["artifacts"]["records_csv_path"].is_null(),
            "`true` authors no CSV records path: {enabled}"
        );
        assert!(
            enabled["run"]["cfg"]["artifacts"]["records_parquet_path"].is_null(),
            "`true` authors no Parquet records path: {enabled}"
        );

        let formats = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    records: [jsonl, csv]\n",
            &[],
        )
        .expect("records: [jsonl, csv] compiles");
        assert_eq!(
            formats["run"]["cfg"]["artifacts"]["records_path"],
            serde_json::json!("profile_export.jsonl"),
            "jsonl authors the JSONL records path: {formats}"
        );
        assert_eq!(
            formats["run"]["cfg"]["artifacts"]["records_csv_path"],
            serde_json::json!("profile_export_records.csv"),
            "csv authors the CSV records path: {formats}"
        );
        assert!(
            formats["run"]["cfg"]["artifacts"]["records_parquet_path"].is_null(),
            "[jsonl, csv] authors no Parquet records path: {formats}"
        );
    }

    /// The `dir` operation leaf routes through the canonical fragment to the
    /// run-level artifact root (not the artifacts section), and omission
    /// leaves the planner fallback in place (never the authored path).
    #[test]
    fn artifacts_dir_projects_to_the_run_artifact_root() {
        let document = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    dir: /tmp/artifacts\n",
            &[],
        )
        .expect("an authored artifacts.dir compiles");
        assert_eq!(
            document["run"]["artifact_dir"],
            serde_json::json!("/tmp/artifacts"),
            "artifacts.dir must author the run-level artifact root: {document}"
        );

        let omitted =
            crate::profile::canonical_option_test_support::compile_artifacts_yaml("", &[])
                .expect("the baseline artifacts compiles");
        assert_ne!(
            omitted["run"]["artifact_dir"],
            serde_json::json!("/tmp/artifacts"),
            "an absent artifacts.dir leaves the planner fallback: {omitted}"
        );
    }

    /// The `slice_duration` operation leaf routes through the canonical
    /// fragment to the metrics wire field as positive seconds on both
    /// spellings, and the hand fold's verbatim message prefix rejects a
    /// non-positive value.
    #[test]
    fn slice_duration_routes_to_the_metrics_wire_field() {
        for (body, seconds) in [
            ("    slice_duration: 30\n", 30.0),
            ("    sliceDuration: \"30s\"\n", 30.0),
        ] {
            let document =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml(body, &[])
                    .expect("an authored artifacts.slice_duration compiles");
            assert_eq!(
                document["run"]["cfg"]["metrics"]["slice_duration_seconds"],
                serde_json::json!(seconds),
                "the slice window must land on the metrics wire field: {body}"
            );
        }

        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    sliceDuration: -5\n",
            &[],
        )
        .expect_err("a non-positive slice window must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("Config-v2 artifacts.sliceDuration must be positive"),
            "the rejection keeps its verbatim prefix: {message}"
        );
    }

    /// Absence keeps the exact prior wire bytes: no `profile_contract` key is
    /// authored, the CLI never populates a default `native`, and an explicit
    /// `native` compile minus its provenance key is byte-identical to the
    /// baseline artifacts object.
    #[test]
    fn absent_profile_contract_authors_no_wire_key() {
        let baseline =
            crate::profile::canonical_option_test_support::compile_artifacts_yaml("", &[])
                .expect("the baseline artifacts compiles");
        assert!(
            baseline["run"]["cfg"]["artifacts"]
                .get("profile_contract")
                .is_none(),
            "absence must not gain an implicit default field: {baseline}"
        );
        let explicit = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    profile_contract: native\n",
            &[],
        )
        .expect("an explicit native compile succeeds");
        let mut explicit_artifacts = explicit["run"]["cfg"]["artifacts"].clone();
        assert_eq!(
            explicit_artifacts
                .as_object_mut()
                .expect("artifacts object")
                .remove("profile_contract"),
            Some(serde_json::json!("native")),
            "explicit native stays explicit in the wire provenance"
        );
        assert_eq!(
            serde_json::to_string(&explicit_artifacts).expect("serialize explicit"),
            serde_json::to_string(&baseline["run"]["cfg"]["artifacts"])
                .expect("serialize baseline"),
            "removing the explicit-native provenance key reproduces the exact prior wire bytes"
        );
    }

    /// Explicit `native` stays explicit on the wire; `agentx-1.0.12` selects
    /// the contract; the camelCase alias routes through the hand-written
    /// capture side; the CLI flag authors the same wire field.
    #[test]
    fn explicit_profile_contract_spellings_author_the_wire_field() {
        for (body, expected) in [
            ("    profile_contract: native\n", "native"),
            ("    profile_contract: agentx-1.0.12\n", "agentx-1.0.12"),
            ("    profileContract: agentx-1.0.12\n", "agentx-1.0.12"),
        ] {
            let document =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml(body, &[])
                    .expect("an authored profile contract compiles");
            assert_eq!(
                document["run"]["cfg"]["artifacts"]["profile_contract"],
                serde_json::json!(expected),
                "{body}"
            );
        }
        let cli = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "",
            &["--profile-artifact-contract", "agentx-1.0.12"],
        )
        .expect("an authored --profile-artifact-contract compiles");
        assert_eq!(
            cli["run"]["cfg"]["artifacts"]["profile_contract"],
            serde_json::json!("agentx-1.0.12"),
            "{cli}"
        );
    }

    /// Strict authoring: explicit null (either spelling), unknown strings,
    /// non-strings, and duplicated spellings are all rejected; the CLI
    /// closed-set message is verbatim.
    #[test]
    fn profile_contract_rejects_null_unknown_and_duplicates() {
        for body in [
            "    profile_contract: null\n",
            "    profileContract: null\n",
            "    profile_contract: bogus\n",
            "    profile_contract: 42\n",
            "    profile_contract: {}\n",
            "    profile_contract: native\n    profileContract: native\n",
        ] {
            assert!(
                crate::profile::canonical_option_test_support::compile_artifacts_yaml(body, &[])
                    .is_err(),
                "{body} must be rejected"
            );
        }
        let error = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "",
            &["--profile-artifact-contract", "bogus"],
        )
        .expect_err("a bogus --profile-artifact-contract must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("--profile-artifact-contract must be one of: native, agentx-1.0.12"),
            "the CLI closed-set message: {message}"
        );
    }

    /// CLI-over-config precedence both ways: the config-authored value folds
    /// first, the CLI overlay last.
    #[test]
    fn profile_contract_cli_overrides_config() {
        let cli_wins = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    profile_contract: native\n",
            &["--profile-artifact-contract", "agentx-1.0.12"],
        )
        .expect("CLI selection over config native compiles");
        assert_eq!(
            cli_wins["run"]["cfg"]["artifacts"]["profile_contract"],
            serde_json::json!("agentx-1.0.12"),
            "{cli_wins}"
        );
        let native_wins = crate::profile::canonical_option_test_support::compile_artifacts_yaml(
            "    profile_contract: agentx-1.0.12\n",
            &["--profile-artifact-contract", "native"],
        )
        .expect("CLI native over config selection compiles");
        assert_eq!(
            native_wins["run"]["cfg"]["artifacts"]["profile_contract"],
            serde_json::json!("native"),
            "{native_wins}"
        );
    }

    /// Selecting a contract enables no artifact by itself: every derived
    /// artifact path and the trace toggle stay at their baseline.
    #[test]
    fn profile_contract_selection_enables_no_artifact_flags() {
        let baseline =
            crate::profile::canonical_option_test_support::compile_artifacts_yaml("", &[])
                .expect("the baseline artifacts compiles");
        for argv in [
            &["--profile-artifact-contract", "native"][..],
            &["--profile-artifact-contract", "agentx-1.0.12"][..],
        ] {
            let selected =
                crate::profile::canonical_option_test_support::compile_artifacts_yaml("", argv)
                    .expect("a selected contract compiles");
            for field in [
                "records_path",
                "records_csv_path",
                "records_parquet_path",
                "raw_path",
                "outputs_path",
                "inputs_path",
                "trace",
            ] {
                assert_eq!(
                    selected["run"]["cfg"]["artifacts"][field],
                    baseline["run"]["cfg"]["artifacts"][field],
                    "selection must not change {field}"
                );
            }
        }
    }
}

mod benchmark {

    /// A parked hand-owned key (`slos`, a gate-free free-map grammar that
    /// lands at `run.cfg.metrics.slos`) and migrated canonical keys (the
    /// `replayEngine` alias and the `metadata` section) coexist in one
    /// `benchmark` section: the two-stage split routes each to its side and
    /// both project to the wire. `slos` is the terminal hand-owned free-map
    /// grammar (a free `serde_json::Map<String, Value>` inexpressible in the
    /// macro); it replaces `gpuTelemetry` as the parked key now that the
    /// `gpu_telemetry` section has migrated onto the canonical fragment. The
    /// SLO key must name a registered catalog tag, so the sample uses
    /// `time_to_first_token`.
    #[test]
    fn parked_and_canonical_keys_coexist_in_one_section() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  slos: {time_to_first_token: 250}\n  metadata:\n    hardware: h100\n  replayEngine: graph\n",
            &[],
        )
        .expect("a mixed hand-owned/canonical benchmark section must compile");
        assert_eq!(
            document["run"]["cfg"]["metrics"]["slos"]["time_to_first_token"],
            serde_json::json!(250),
            "the hand-owned free-map key must still decode on the regular side: {document}"
        );
        assert_eq!(
            document["run"]["cfg"]["metadata"]["hardware"],
            serde_json::json!("h100"),
            "the canonical section must route to the fragment: {document}"
        );
        assert_eq!(
            document["run"]["cfg"]["replay_engine"],
            serde_json::json!("graph"),
            "the canonical alias must route to the fragment: {document}"
        );
    }

    /// The migrated root keys decode through the canonical fragment into the
    /// same `merge_phase_knob` three-spelling conflict policy: a phase-level
    /// knob disagreeing with the benchmark-level canonical key fails closed
    /// with the verbatim message naming both spellings.
    #[test]
    fn merge_phase_knob_conflict_message_is_verbatim() {
        let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  trajectoryStartMinRatio: 0.1\n  phases:\n    - {name: profiling, type: concurrency, requests: 2, trajectoryStartMinRatio: 0.2}\n";
        let error =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
                .expect_err("a phase knob disagreeing with the canonical root key must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "phase-level trajectoryStartMinRatio (0.2) conflicts with benchmark.trajectoryStartMinRatio (0.1); author it once"
            ),
            "the conflict message must be preserved verbatim: {message}"
        );
    }

    /// The scenario timing-mode pass reads the decoded fragment on the YAML
    /// path: a YAML-authored catalog scenario stamps its timing mode onto the
    /// profiling phase, byte-identical to the hand-written field read.
    #[test]
    fn scenario_timing_mode_applies_from_the_canonical_fragment() {
        let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  scenario: recorded-agent-default\n  phases:\n    - {name: profiling, type: concurrency, requests: 1}\n";
        let request =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
                .expect("a YAML-authored catalog scenario compiles and carries");
        let encoded = serde_json::to_value(&request).expect("serialize the request");
        let cfg = &encoded["run"]["cfg"];
        assert_eq!(
            cfg["scenario"],
            serde_json::json!("recorded-agent-default"),
            "the YAML scenario must land on the wire: {cfg}"
        );
        assert_eq!(
            cfg["phases"][0]["timing_mode"],
            serde_json::json!("agentic_replay"),
            "the timing-mode pass must read the fragment value: {cfg}"
        );
    }

    /// The CLI half of the scenario leaf: a catalog-known name compiles, lands
    /// on the wire, and applies its timing mode to the profiling phase. An
    /// unknown name is rejected by the declared validator with the verbatim message.
    #[test]
    fn scenario_cli_surface_keeps_the_catalog_gate() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "",
            &["--scenario", "recorded-agent-default"],
        )
        .expect("a catalog-known --scenario compiles");
        assert_eq!(
            document["run"]["cfg"]["scenario"],
            serde_json::json!("recorded-agent-default"),
            "the CLI scenario must land on the wire: {document}"
        );
        assert_eq!(
            document["run"]["cfg"]["phases"][0]["timing_mode"],
            serde_json::json!("agentic_replay"),
            "--scenario must pass through apply_scenario_timing_mode: {document}"
        );

        let error = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "",
            &["--scenario", "agentic_replay"],
        )
        .expect_err("an unknown --scenario must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("--scenario names an unknown scenario \"agentic_replay\""),
            "the CLI unknown-name message must be preserved verbatim: {message}"
        );
    }

    /// An unknown key fails closed exactly as the hand-written
    /// `ConfigBenchmark`'s `deny_unknown_fields` did, now at the two-stage
    /// capture decode (base-construction time).
    #[test]
    fn unknown_benchmark_keys_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  bogusKey: 1\n",
            &[],
        )
        .expect_err("an unknown benchmark key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown field `bogusKey`"),
            "the failure must name the unknown key: {message}"
        );
    }

    /// Behavior floor for the `metadata` section's absence arm: an absent
    /// section leaves the wire `run.cfg.metadata` null (the generated
    /// RootNode plain-section apply only populates the resolved field's
    /// `config` slot when the section is authored). The fold-default arm — an
    /// authored section without `endpoint_placement` projects `"unknown"` —
    /// is pinned by the declaration's generated omission test.
    #[test]
    fn absent_metadata_section_projects_no_metadata() {
        let document =
            crate::profile::canonical_option_test_support::compile_benchmark_yaml("", &[])
                .expect("the baseline benchmark compiles");
        assert!(
            document["run"]["cfg"]["metadata"].is_null(),
            "an absent metadata section stores the wire null: {document}"
        );

        let authored = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  metadata:\n    endpoint_placement: remote\n",
            &[],
        )
        .expect("an authored metadata section compiles");
        assert_eq!(
            authored["run"]["cfg"]["metadata"],
            serde_json::json!({"endpoint_placement": "remote"}),
            "the authored leaf projects and the absent member stays the wire null: {authored}"
        );
    }

    /// Behavior floor for the `network_latency` operation leaf: the authored
    /// section (spelled with its camelCase alias and inner aliases)
    /// round-trips through the canonical fragment and the hand fold onto the
    /// wire root `run.cfg.network_latency`, and an absent section
    /// materializes the resolved default (disabled, no fixed mean, a
    /// one-second ping interval).
    #[test]
    fn network_latency_section_round_trips_to_the_wire_root() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  networkLatency: {enabled: true, meanMs: 0.7, pingInterval: 7}\n",
            &[],
        )
        .expect("an authored network-latency section compiles");
        assert_eq!(
            document["run"]["cfg"]["network_latency"],
            serde_json::json!({"enabled": true, "mean_ms": 0.7, "ping_interval": 7.0}),
            "the section must land on the wire root slot: {document}"
        );

        let omitted =
            crate::profile::canonical_option_test_support::compile_benchmark_yaml("", &[])
                .expect("the baseline benchmark compiles");
        assert_eq!(
            omitted["run"]["cfg"]["network_latency"],
            serde_json::json!({"enabled": false, "mean_ms": null, "ping_interval": 1.0}),
            "an absent section materializes the resolved default: {omitted}"
        );
    }

    /// Behavior floor for the `content_server` operation leaf: the authored
    /// section (spelled with its camelCase alias) round-trips through the
    /// canonical fragment and the hand fold onto the wire root
    /// `run.cfg.content_server` with the struct's serde defaults filling the
    /// unwritten fields, and an absent section keeps the wire slot null (an
    /// unconfigured run owns no content server).
    #[test]
    fn content_server_section_round_trips_and_omission_stays_absent() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  contentServer: {port: 8091}\n",
            &[],
        )
        .expect("an authored content-server section compiles");
        assert_eq!(
            document["run"]["cfg"]["content_server"],
            serde_json::json!({
                "enabled": true,
                "host": "127.0.0.1",
                "port": 8091,
                "content_dir": null,
                "max_tracked_records": 10000,
            }),
            "the section must land on the wire root slot with its defaults: {document}"
        );

        let omitted =
            crate::profile::canonical_option_test_support::compile_benchmark_yaml("", &[])
                .expect("the baseline benchmark compiles");
        assert!(
            omitted["run"]["cfg"]["content_server"].is_null(),
            "an absent section keeps the wire slot null: {omitted}"
        );
    }

    /// The `--tokenizer-revision` CLI validator keeps its verbatim non-empty
    /// rejection after the migration onto the canonical fragment.
    #[test]
    fn tokenizer_revision_must_not_be_empty_stays_verbatim() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--tokenizer-revision",
            "   ",
        ])
        .expect_err("a whitespace-only tokenizer revision must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("--tokenizer-revision must not be empty"),
            "the rejection must stay verbatim: {message}"
        );
    }

    /// The `--no-gpu-telemetry` / `--gpu-telemetry` neg-mutex keeps its
    /// verbatim message; the switch is canonical-owned (pack-on-switch), the
    /// classifier stays hand-owned.
    #[test]
    fn no_gpu_telemetry_mutex_stays_verbatim() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--no-gpu-telemetry",
            "--gpu-telemetry",
            "http://localhost:8080",
        ])
        .expect_err("authoring both gpu-telemetry switches must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "Cannot use both --no-gpu-telemetry and --gpu-telemetry together. Use only one or the other."
            ),
            "the neg-mutex must stay verbatim: {message}"
        );
    }

    /// A bare `--gpu-telemetry` is the oracle's `{"enabled": True}`
    /// (the tutorial's "Flag only" row). It compiles, enables the default
    /// DCGM collection on a CLI-only run, and does not swallow the next flag.
    #[test]
    fn bare_gpu_telemetry_enables_the_default_collection() {
        let document = crate::profile::canonical_option_test_support::compile_cli(&[
            "--gpu-telemetry",
            "--concurrency",
            "3",
        ])
        .expect("a bare --gpu-telemetry must compile");
        let gpu = &document["run"]["cfg"]["gpu_telemetry"];
        assert_eq!(gpu["enabled"], serde_json::json!(true), "{gpu}");
        assert_eq!(gpu["collector"], serde_json::json!("dcgm"), "{gpu}");
        assert_eq!(gpu["mode"], serde_json::json!("summary"), "{gpu}");
        assert_eq!(gpu["urls"], serde_json::json!([]), "{gpu}");
        assert_eq!(
            document["run"]["cfg"]["phases"][0]["concurrency"],
            serde_json::json!(3),
            "the bare flag must not consume the next option: {document}"
        );
    }

    /// A bare `--gpu-telemetry` over a `--config` section only re-enables
    /// collection, like the oracle's override (`build_gpu_telemetry_override`
    /// merges just `enabled`): the authored collector and mode stand.
    #[test]
    fn bare_gpu_telemetry_keeps_the_config_sources() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  gpu_telemetry:\n    enabled: false\n    collector: pynvml\n    mode: realtime_dashboard\n",
            &["--gpu-telemetry"],
        )
        .expect("a bare --gpu-telemetry over a config section must compile");
        let gpu = &document["run"]["cfg"]["gpu_telemetry"];
        assert_eq!(gpu["enabled"], serde_json::json!(true), "{gpu}");
        assert_eq!(gpu["collector"], serde_json::json!("pynvml"), "{gpu}");
        assert_eq!(
            gpu["mode"],
            serde_json::json!("realtime_dashboard"),
            "{gpu}"
        );
    }

    /// The neg-mutex also refuses a bare `--gpu-telemetry`.
    #[test]
    fn bare_gpu_telemetry_with_no_gpu_telemetry_is_refused() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--no-gpu-telemetry",
            "--gpu-telemetry",
        ])
        .expect_err("a bare --gpu-telemetry beside --no-gpu-telemetry must fail");
        assert!(
            format!("{error:#}")
                .contains("Cannot use both --no-gpu-telemetry and --gpu-telemetry together."),
            "{error:#}"
        );
    }

    /// The `--transport` / `--dry-run` mutex keeps its verbatim message with
    /// both leaves canonical-owned.
    #[test]
    fn transport_is_incompatible_with_dry_run_stays_verbatim() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--dry-run",
            "--transport",
            "http",
        ])
        .expect_err("--transport with --dry-run must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains("--transport is incompatible with --dry-run"),
            "the mutex must stay verbatim: {message}"
        );
    }

    /// The oracle resolves `--transport` through a registry-built
    /// `ExtensibleStrEnum` (`_normalize_name`: lowercase, `-` -> `_`), so
    /// every accepted spelling must land on the same typed transport. A
    /// `SageMaker` variant that packed as HTTP would otherwise pass the
    /// compile-only generated case while changing the protocol.
    #[test]
    fn transport_case_spellings_pack_to_the_same_typed_transport() {
        for (spelling, expected) in [
            ("http", "http"),
            ("HTTP", "http"),
            ("Http", "http"),
            ("sagemaker", "sagemaker"),
            ("SageMaker", "sagemaker"),
            ("SAGEMAKER", "sagemaker"),
        ] {
            let document = crate::profile::canonical_option_test_support::compile_cli(&[
                "--transport",
                spelling,
            ])
            .expect("an accepted --transport spelling must compile");
            assert_eq!(
                document["run"]["cfg"]["transport"]["type"], expected,
                "--transport {spelling} must pack as {expected}: {document}"
            );
        }
    }

    /// A YAML `tokenizer.name: auto` fires
    /// detection with evidence and the wire carries the detected name (the
    /// primary model), consistent with the CLI token.
    #[test]
    fn tokenizer_name_auto_fires_detection_to_the_wire() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  tokenizer: {name: auto}\n",
            &[],
        )
        .expect("a tokenizer.name auto section must compile");
        assert_eq!(
            document["run"]["cfg"]["tokenizer"]["name"],
            serde_json::json!("gpt-4"),
            "tokenizer.name auto must resolve to the detected primary-model name: {document}"
        );
    }

    /// The oracle's `GPUTelemetryMode`/`GPUTelemetryCollectorType` resolve an
    /// authored token through `_normalize_name` (lowercase, `-` -> `_`), so
    /// every case/separator spelling must compile and land on the canonical
    /// wire value.
    #[test]
    fn gpu_telemetry_members_accept_the_oracles_case_spellings() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  gpu_telemetry:\n    collector: DCGM\n    mode: REALTIME-DASHBOARD\n",
            &[],
        )
        .expect("every oracle-accepted gpu_telemetry spelling must compile");
        let gpu = &document["run"]["cfg"]["gpu_telemetry"];
        assert_eq!(gpu["collector"], serde_json::json!("dcgm"), "{gpu}");
        assert_eq!(
            gpu["mode"],
            serde_json::json!("realtime_dashboard"),
            "{gpu}"
        );
    }

    /// The oracle's `GpuTelemetryConfig` authors `urls`/`collector`/`mode`/
    /// `metrics_file` beside `enabled`; the helm CRD preserves them under
    /// the union-typed `gpuTelemetry` node, so the section must decode them
    /// onto the wire config the engine already consumes.
    #[test]
    fn gpu_telemetry_section_decodes_the_oracle_members() {
        let document = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  gpu_telemetry:\n    urls: [\"http://localhost:9400/metrics\"]\n    collector: dcgm\n    mode: realtime_dashboard\n    metricsFile: metrics.csv\n",
            &[],
        )
        .expect("an authored gpu_telemetry section must compile");
        let gpu = &document["run"]["cfg"]["gpu_telemetry"];
        assert_eq!(
            gpu["urls"],
            serde_json::json!(["http://localhost:9400/metrics"]),
            "urls project to the wire: {gpu}"
        );
        assert_eq!(gpu["collector"], serde_json::json!("dcgm"));
        assert_eq!(gpu["mode"], serde_json::json!("realtime_dashboard"));
        assert_eq!(gpu["metrics_file"], serde_json::json!("metrics.csv"));
        assert_eq!(
            gpu["enabled"],
            serde_json::json!(true),
            "the fold-default member still enables a present section: {gpu}"
        );
    }

    /// The leaf validators pin the oracle's collector/mode value sets.
    #[test]
    fn gpu_telemetry_rejects_unknown_collector_and_mode() {
        let error = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  gpu_telemetry:\n    collector: bogus\n",
            &[],
        )
        .expect_err("an unknown collector must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("gpu_telemetry.collector"),
            "the rejection names the leaf: {message}"
        );

        let error = crate::profile::canonical_option_test_support::compile_benchmark_yaml(
            "  gpu_telemetry:\n    mode: bogus\n",
            &[],
        )
        .expect_err("an unknown mode must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("gpu_telemetry.mode"),
            "the rejection names the leaf: {message}"
        );
    }
}

mod endpoint {

    /// The Config-v2 schema and the CRD advertise the MIME spellings
    /// (`application/json`, `multipart/form-data`) for `requestContentType`;
    /// the authoring decode accepts them under both key spellings alongside
    /// the snake_case wire spellings, and rejects unadvertised values naming
    /// the canonical key. The generated `yaml_valid`/`yaml_invalid` samples
    /// decode through the strict wire enum (snake spellings), so the MIME
    /// acceptance is pinned here end to end instead.
    #[test]
    fn request_content_type_yaml_accepts_schema_and_wire_spellings() {
        for (spelling, wire) in [
            ("application/json", "application_json"),
            ("application_json", "application_json"),
            ("multipart/form-data", "multipart_form_data"),
            ("multipart_form_data", "multipart_form_data"),
        ] {
            for key in ["request_content_type", "requestContentType"] {
                let document = crate::profile::canonical_option_test_support::compile_yaml(
                    &format!("    {key}: {spelling}\n"),
                    &[],
                )
                .expect("schema-advertised and wire spellings must decode");
                assert_eq!(
                    document["run"]["cfg"]["endpoint"]["request_content_type"],
                    serde_json::json!(wire),
                    "{key}: {spelling} must lower to {wire}"
                );
            }
        }
        let error = crate::profile::canonical_option_test_support::compile_yaml(
            "    requestContentType: text/plain\n",
            &[],
        )
        .expect_err("an unadvertised content type must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("request_content_type"),
            "the failure must name the canonical YAML key: {message}"
        );
    }

    /// Switch-surface preservation proof: the hand-wired
    /// `--use-legacy-max-tokens` and `--download-video-content` flags were
    /// valueless clap switches (presence authors `true`; an authored value is
    /// a parse error), and the declarations' `switch` shape reproduces that
    /// surface exactly. The generated `cli_bare_flag_projects_true*` tests
    /// cover the projection; these pin the valueless parse surface itself.
    #[test]
    fn switch_flags_stay_valueless_under_the_canonical_declarations() {
        let document = crate::profile::canonical_option_test_support::compile_cli(&[
            "--use-legacy-max-tokens",
            "--download-video-content",
        ])
        .expect("bare switch flags must parse");
        assert_eq!(
            document["run"]["cfg"]["endpoint"]["use_legacy_max_tokens"],
            true
        );
        assert_eq!(
            document["run"]["cfg"]["endpoint"]["download_video_content"],
            true
        );

        for argv in [
            &["--use-legacy-max-tokens=true"][..],
            &["--download-video-content=false"][..],
        ] {
            let flag = argv[0].split('=').next().expect("the switch flag spelling");
            let error = crate::profile::canonical_option_test_support::compile_cli(argv)
                .expect_err("a switch flag must reject an authored value");
            let message = format!("{error:#}");
            assert!(
                message.contains(flag),
                "the rejection must name the switch flag {flag}: {message}",
            );
        }
    }

    /// Optional-value surface preservation proof: the hand-wired
    /// `--streaming` and `--use-server-token-count` flags were clap
    /// `num_args = 0..=1, default_missing_value = "true"` options (a bare
    /// flag authors `true`; an explicit value is honored), and the
    /// declarations' `optional_value` shape reproduces that surface exactly.
    /// (Omission deferring to the canonical default is covered by the
    /// generated default test.)
    #[test]
    fn optional_value_flags_keep_the_bare_and_explicit_value_surface() {
        let bare = crate::profile::canonical_option_test_support::compile_cli(&[
            "--streaming",
            "--use-server-token-count",
        ])
        .expect("bare optional-value flags must parse");
        assert_eq!(bare["run"]["cfg"]["endpoint"]["streaming"], true);
        assert_eq!(
            bare["run"]["cfg"]["endpoint"]["use_server_token_count"],
            true
        );

        let explicit = crate::profile::canonical_option_test_support::compile_cli(&[
            "--streaming",
            "false",
            "--use-server-token-count",
            "true",
        ])
        .expect("explicit optional-value values must parse");
        assert_eq!(explicit["run"]["cfg"]["endpoint"]["streaming"], false);
        assert_eq!(
            explicit["run"]["cfg"]["endpoint"]["use_server_token_count"],
            true
        );
    }

    /// Behavior floor for the `union = bool_or` sections: `true` materializes
    /// the wire struct with every member `None` (serialized as the empty
    /// object — the wire fields skip on `None`), `false` or an absent section
    /// stores `None` (the key disappears from the request), and the struct
    /// form projects each authored member. The per-member struct-form
    /// projections are pinned by the generated tests; this pins the union's
    /// three flag arms end to end.
    #[test]
    fn hook_policy_bool_forms_project_to_the_wire() {
        let enabled = crate::profile::canonical_option_test_support::compile_yaml(
            "    resetKvCache: true\n    serverProfiler: true\n",
            &[],
        )
        .expect("resetKvCache/serverProfiler: true compile");
        assert_eq!(
            enabled["run"]["cfg"]["endpoint"]["reset_kv_cache"],
            serde_json::json!({}),
            "`true` authors the all-None wire struct: {enabled}"
        );
        assert_eq!(
            enabled["run"]["cfg"]["endpoint"]["server_profiler"],
            serde_json::json!({}),
            "`true` authors the all-None wire struct: {enabled}"
        );

        let disabled = crate::profile::canonical_option_test_support::compile_yaml(
            "    resetKvCache: false\n    serverProfiler: false\n",
            &[],
        )
        .expect("resetKvCache/serverProfiler: false compile");
        assert!(
            disabled["run"]["cfg"]["endpoint"]["reset_kv_cache"].is_null(),
            "`false` stores the wire null: {disabled}"
        );
        assert!(
            disabled["run"]["cfg"]["endpoint"]["server_profiler"].is_null(),
            "`false` stores the wire null: {disabled}"
        );

        let absent = crate::profile::canonical_option_test_support::compile_yaml("", &[])
            .expect("the baseline endpoint compiles");
        assert!(
            absent["run"]["cfg"]["endpoint"]["reset_kv_cache"].is_null(),
            "an absent section stores the wire null: {absent}"
        );
        assert!(
            absent["run"]["cfg"]["endpoint"]["server_profiler"].is_null(),
            "an absent section stores the wire null: {absent}"
        );

        let structured = crate::profile::canonical_option_test_support::compile_yaml(
            "    resetKvCache: {timeoutSeconds: 30, maxRetrySeconds: 2}\n",
            &[],
        )
        .expect("the struct form compiles");
        assert_eq!(
            structured["run"]["cfg"]["endpoint"]["reset_kv_cache"],
            serde_json::json!({"timeout_seconds": 30.0, "max_retry_seconds": 2.0}),
            "the struct form projects each authored member: {structured}"
        );
    }

    /// The CLI half of the union duality: the switch alone authors the
    /// defaults struct, any member flag alone implies presence (the group
    /// fold), and neither authors nothing.
    #[test]
    fn reset_kv_cache_cli_switch_and_member_flag_presence() {
        let switch =
            crate::profile::canonical_option_test_support::compile_cli(&["--reset-kv-cache"])
                .expect("the switch alone compiles");
        assert_eq!(
            switch["run"]["cfg"]["endpoint"]["reset_kv_cache"],
            serde_json::json!({}),
            "the switch authors the all-None defaults struct: {switch}"
        );

        let member = crate::profile::canonical_option_test_support::compile_cli(&[
            "--reset-kv-cache-timeout-seconds",
            "5",
        ])
        .expect("a member flag alone compiles");
        assert_eq!(
            member["run"]["cfg"]["endpoint"]["reset_kv_cache"],
            serde_json::json!({"timeout_seconds": 5.0}),
            "a member flag alone implies section presence: {member}"
        );

        let neither = crate::profile::canonical_option_test_support::compile_cli(&[])
            .expect("the CLI baseline compiles");
        assert!(
            neither["run"]["cfg"]["endpoint"]["reset_kv_cache"].is_null(),
            "no switch and no member flag authors nothing: {neither}"
        );
    }

    #[test]
    fn profiler_cli_targets_and_body_replace_yaml_without_dropping_siblings() {
        for (profiler_key, body_key) in [
            ("serverProfiler", "startBody"),
            ("server_profiler", "start_body"),
        ] {
            for cli_body in ["{}", "{\"nested\":{\"keep\":1}}"] {
                let yaml = format!(
                    "    {profiler_key}: {{urls: [http://old-worker:9090], \
                     {body_key}: {{num_steps: 5, nested: {{drop: 2}}}}, startPath: /start}}\n"
                );
                let resolved = crate::profile::canonical_option_test_support::compile_yaml(
                    &yaml,
                    &[
                        "--server-profiler-url",
                        "worker:9090",
                        "http://other-worker:9090",
                        "--server-profiler-start-body",
                        cli_body,
                    ],
                )
                .expect("profiler CLI settings replace their YAML counterparts");
                let profiler = &resolved["run"]["cfg"]["endpoint"]["server_profiler"];
                assert_eq!(
                    profiler["urls"],
                    serde_json::json!(["http://worker:9090", "http://other-worker:9090"])
                );
                assert_eq!(
                    profiler["start_body"],
                    serde_json::from_str::<serde_json::Value>(cli_body).unwrap(),
                    "the whole YAML body, including nested keys, is replaced"
                );
                assert_eq!(profiler["start_path"], "/start");
            }
        }

        for argv in [
            vec![
                "--server-profiler-url",
                "worker:9090",
                "--server-profiler-url",
                "http://other-worker:9090",
            ],
            vec![
                "--server-profiler-url",
                "worker:9090,http://other-worker:9090",
            ],
        ] {
            let resolved = crate::profile::canonical_option_test_support::compile_yaml(
                "    serverProfiler: {urls: [http://old-worker:9090], startPath: /start}\n",
                &argv,
            )
            .expect("repeated and comma-separated profiler URLs replace the YAML list");
            let profiler = &resolved["run"]["cfg"]["endpoint"]["server_profiler"];
            assert_eq!(
                profiler["urls"],
                serde_json::json!(["http://worker:9090", "http://other-worker:9090"]),
                "argv: {argv:?}"
            );
            assert_eq!(profiler["start_path"], "/start");
        }

        for body in ["not-json", "[]", "null", "\"text\""] {
            let error = crate::profile::canonical_option_test_support::compile_cli(&[
                "--server-profiler-start-body",
                body,
            ])
            .expect_err("a non-object CLI body must be rejected");
            assert!(
                format!("{error:#}").contains("--server-profiler-start-body must be a JSON object"),
                "body {body:?}: {error:#}"
            );
        }
    }

    #[cfg(feature = "kube")]
    #[test]
    fn profiler_clap_rejections_do_not_echo_credentials() {
        for (option, secret) in [
            ("--server-profiler-url", "s3cret"),
            ("--server-profiler-start-body", "abc"),
        ] {
            let value = if option == "--server-profiler-url" {
                "http://user:s3cret@worker:9090"
            } else {
                "{\"token\":\"abc\",}"
            };
            let (profile_rendered, kube_rendered) =
                crate::profile::on_profile_compilation_stack(move || {
                    let profile_error = crate::profile::parse_profile_args([
                        "profile".to_owned(),
                        "--model".to_owned(),
                        "m".to_owned(),
                        option.to_owned(),
                        value.to_owned(),
                    ])
                    .expect("profile argument parsing succeeds")
                    .expect_err("the profile parser rejects invalid profiler input");
                    let kube_error = match crate::profile::parse_kube_benchmark_args(
                        &[
                            "--model".to_owned(),
                            "m".to_owned(),
                            option.to_owned(),
                            value.to_owned(),
                        ],
                        "profile",
                    ) {
                        Err(error) => error,
                        Ok(_) => panic!("the kube parser rejects invalid profiler input"),
                    };
                    (
                        crate::common::clap_output::render_clap_error(profile_error),
                        format!("{kube_error:#}"),
                    )
                });
            assert!(
                !profile_rendered.contains(secret),
                "profile rejection leaked {secret}: {profile_rendered}"
            );
            assert!(
                profile_rendered.contains("<redacted>"),
                "{profile_rendered}"
            );
            assert!(
                !kube_rendered.contains(secret),
                "kube rejection leaked {secret}: {kube_rendered}"
            );
            assert!(kube_rendered.contains("<redacted>"), "{kube_rendered}");
        }
    }

    /// The three hook-policy validation messages, verbatim. The generated
    /// invalid-sample tests assert only that the rejection names the
    /// canonical key; this pins the full hand-written message text. The
    /// samples are finite negatives: non-finite scalars fail the guarded CLI
    /// YAML pre-parse keylessly before the canonical validator runs (see
    /// `non_finite_timeout_is_rejected_by_the_canonical_validator`).
    #[test]
    fn hook_policy_validation_messages_stay_verbatim() {
        for (body, expected) in [
            (
                "    resetKvCache: {timeoutSeconds: -1}\n",
                "endpoint.resetKvCache.timeoutSeconds must be finite and positive",
            ),
            (
                "    resetKvCache: {maxRetrySeconds: -1}\n",
                "endpoint.resetKvCache.maxRetrySeconds must be finite and non-negative",
            ),
            (
                "    serverProfiler: {timeoutSeconds: -1}\n",
                "endpoint.serverProfiler.timeoutSeconds must be finite and positive",
            ),
        ] {
            let error = crate::profile::canonical_option_test_support::compile_yaml(body, &[])
                .expect_err("the invalid member value must fail compilation");
            assert!(
                format!("{error:#}").contains(expected),
                "body {body:?}: {error:#}"
            );
        }
    }

    /// The manual `template` section's required member: a section authored
    /// without `body` fails the decode, naming the missing leaf. The
    /// `responseField` fold default (`"text"`) is pinned by the generated
    /// omission test, and the section's YAML-only surface (no CLI spelling)
    /// is enforced by the option-surface parity gate's CLI↔registry check.
    #[test]
    fn template_section_requires_body() {
        let error = crate::profile::canonical_option_test_support::compile_yaml(
            "    template: {responseField: result}\n",
            &[],
        )
        .expect_err("a template section without body must fail the decode");
        let message = format!("{error:#}");
        assert!(
            message.contains("template") && message.contains("body"),
            "the rejection must name the missing leaf: {message}"
        );
    }

    /// The url/urls grammar mirrors the oracle's
    /// `normalize_before_validation` hoist:
    /// the plural wins when both keys are authored (the singular drops,
    /// exactly like the oracle's YAML+CLI deep-merge resolution), and an
    /// authored-but-empty `urls` keeps its verbatim bail. The fixed
    /// baseline `url:` line is dropped for a body authoring either key
    /// (`compile_yaml`), so these bodies author the keys explicitly to
    /// drive each arm.
    #[test]
    fn url_and_urls_hoist_semantics_match_the_oracle() {
        let both = crate::profile::canonical_option_test_support::compile_yaml(
            "    url: http://localhost:8000\n    urls: [http://localhost:8001]\n",
            &[],
        )
        .expect("authoring both url and urls resolves to urls (the oracle drops the singular)");
        assert_eq!(
            both["run"]["cfg"]["endpoint"]["urls"],
            serde_json::json!(["http://localhost:8001"]),
            "the plural wins when both keys are authored: {both}"
        );

        let empty =
            crate::profile::canonical_option_test_support::compile_yaml("    urls: []\n", &[])
                .expect_err("an empty urls list must fail");
        let message = format!("{empty:#}");
        assert!(
            message.contains("Config-v2 endpoint.urls must not be empty"),
            "the empty-list bail must stay verbatim: {message}"
        );
    }

    /// The endpoint-level transport plugin id validator keeps its verbatim
    /// shipped-ids message for both a foreign id and the `auto` token (the
    /// leaf's `auto = literal` policy routes the token through the same
    /// rejection, exactly as the base rejects it). The shipped set includes
    /// `"sagemaker"`.
    #[test]
    fn endpoint_transport_rejects_foreign_id_and_auto_verbatim() {
        for body in ["    transport: grpc\n", "    transport: auto\n"] {
            let error = crate::profile::canonical_option_test_support::compile_yaml(body, &[])
                .expect_err("a non-http endpoint.transport must fail");
            let message = format!("{error:#}");
            assert!(
                message.contains(
                    "endpoint.transport must be \"http\" or \"sagemaker\", the shipped transport plugin ids"
                ),
                "the transport rejection must stay verbatim for {body:?}: {message}"
            );
        }
    }

    /// The oracle's endpoint enums derive from `CaseInsensitiveStrEnum` /
    /// `ExtensibleStrEnum`, whose `_missing_` normalizes an authored token with
    /// `_normalize_name` (lowercase, then `-` -> `_`). Every such spelling must
    /// compile here and land on the canonical wire value — rejecting one would
    /// refuse a workload the oracle runs.
    #[test]
    fn endpoint_enums_accept_the_oracles_case_and_separator_spellings() {
        // `endpoint.transport` is authoring-only (it selects the transport
        // elsewhere; the wire `Endpoint` carries no `transport` field), so its
        // spelling is exercised for compile success only.
        let document = crate::profile::canonical_option_test_support::compile_yaml(
            "    connection_reuse: STICKY-USER-SESSIONS\n    url_strategy: Round_Robin\n    transport: HTTP\n",
            &[],
        )
        .expect("every oracle-accepted endpoint spelling must compile");
        let endpoint = &document["run"]["cfg"]["endpoint"];
        assert_eq!(endpoint["connection_reuse"], "sticky-user-sessions");
        assert_eq!(endpoint["url_strategy"], "round_robin");
    }

    /// A token the oracle would also reject stays rejected, and the error still
    /// names the valid set.
    #[test]
    fn endpoint_enums_still_reject_unknown_tokens() {
        let error = crate::profile::canonical_option_test_support::compile_yaml(
            "    connection_reuse: round-robin\n",
            &[],
        )
        .expect_err("an unknown connection_reuse must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains("pooled") && message.contains("sticky-user-sessions"),
            "the rejection must name the valid set: {message}"
        );
    }

    /// Deviation one: `--url auto` authors detection provenance, resolving to
    /// the detector's loopback URL on the wire — NOT the base's literal
    /// `http://auto`. This is the regression catcher for the recorded
    /// behavior change.
    #[test]
    fn url_auto_authors_detection_not_a_literal_url() {
        let document =
            crate::profile::canonical_option_test_support::compile_cli(&["--url", "auto"])
                .expect("--url auto must compile");
        assert_eq!(
            document["run"]["cfg"]["endpoint"]["urls"][0], "http://127.0.0.1:8000",
            "--url auto must resolve to the detected loopback URL, not the literal: {document}"
        );
    }

    /// The `--endpoint-type auto` token is refused: the endpoint type cannot
    /// be inferred from the endpoint URL, so the reserved spelling fails
    /// closed rather than silently resolving to `chat`.
    #[test]
    fn endpoint_type_auto_is_refused() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--endpoint-type",
            "auto",
        ])
        .expect_err("--endpoint-type auto must be refused, not silently mean chat");
        let message = format!("{error:#}");
        assert!(message.contains("--endpoint-type"), "{message}");
        assert!(message.contains("auto"), "{message}");
    }
}

mod metrics {

    /// An explicit YAML `null` on `enabled` or `hybridLatency` decodes as
    /// omission. The macro emits every canonical YAML fragment field as
    /// `Option<#ty>`, so `null` decodes to `None` and the apply loop treats
    /// it as omission, matching the endpoint owner. A flat `null` is
    /// indistinguishable from omitting the key, and a section whose leaves
    /// are all `null` still materializes the present-section default.
    #[test]
    fn explicit_yaml_null_on_metrics_keys_decodes_as_omission() {
        let omitted = crate::profile::canonical_option_test_support::compile_metrics_yaml("", &[])
            .expect("the baseline metrics compiles");
        let nulled = crate::profile::canonical_option_test_support::compile_metrics_yaml(
            "    sketch: null\n    usageDiffThresholdPct: null\n",
            &[],
        )
        .expect("explicit null on flat metrics keys must decode as omission");
        assert_eq!(
            nulled["run"]["cfg"]["metrics"], omitted["run"]["cfg"]["metrics"],
            "explicit null on flat keys must resolve exactly like omitting the section"
        );

        let section = crate::profile::canonical_option_test_support::compile_metrics_yaml(
            "    steadyState: {enabled: null, fraction: null, hybridLatency: null}\n",
            &[],
        )
        .expect("explicit null on section leaves must decode as omission");
        assert_eq!(
            section["run"]["cfg"]["metrics"]["steady_state"],
            serde_json::json!({"enabled": false}),
            "a present section with all-null leaves authors the section default"
        );
    }

    /// A present-but-empty `steadyState` section authors the section default
    /// (the grouped absence policy), so the wire model carries
    /// `steady_state: {enabled: false}` with the skippable leaves omitted —
    /// exactly what the hand-written `ConfigSteadyState` decoder produced.
    #[test]
    fn empty_steady_state_section_materializes_the_section_default() {
        let document = crate::profile::canonical_option_test_support::compile_metrics_yaml(
            "    steadyState: {}\n",
            &[],
        )
        .expect("an empty steadyState section must compile");
        assert_eq!(
            document["run"]["cfg"]["metrics"]["steady_state"],
            serde_json::json!({"enabled": false}),
            "`steadyState: {{}}` authors the section default"
        );
    }

    /// The generated nested section fragment is closed: an unknown key inside
    /// `steadyState` fails closed and names the offending key, exactly as the
    /// hand-written `ConfigSteadyState`'s `deny_unknown_fields` did.
    #[test]
    fn unknown_keys_inside_steady_state_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_metrics_yaml(
            "    steadyState: {bogus: 1}\n",
            &[],
        )
        .expect_err("an unknown steadyState key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown field `bogus`"),
            "the failure must name the unknown key: {message}"
        );
    }
}

mod mlflow {

    /// The hand-written `ConfigMlflow::into_export` required a non-empty
    /// `trackingUri` whenever the section was present. The section
    /// consumption keeps that contract: absence fails with the exact
    /// message.
    #[test]
    fn missing_tracking_uri_keeps_the_into_export_message() {
        let error = crate::profile::canonical_option_test_support::compile_mlflow_document(
            "    experiment: bench\n",
            &[],
        )
        .expect_err("a section without trackingUri must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("benchmark.mlflow requires a non-empty trackingUri"),
            "the required-key message must be preserved verbatim: {message}"
        );
    }

    /// An explicit `null` on `trackingUri` decodes as omission in the
    /// fragment, and the section consumption rejects it with the same
    /// message as absence — exactly the hand-written behavior (the
    /// hand-written decoder's `Option<String>` mapped null to the same
    /// empty-default rejection).
    #[test]
    fn null_tracking_uri_fails_like_absence() {
        let error = crate::profile::canonical_option_test_support::compile_mlflow_document(
            "    trackingUri: null\n",
            &[],
        )
        .expect_err("a null trackingUri must be rejected like absence");
        let message = format!("{error:#}");
        assert!(
            message.contains("benchmark.mlflow requires a non-empty trackingUri"),
            "null must fail with the absence message: {message}"
        );
    }

    /// A present but trim-empty `trackingUri` passes the presence gate and
    /// fails in the generated apply's declared validator — with the same
    /// message as absence, exactly as `into_export` reported it.
    #[test]
    fn empty_tracking_uri_fails_in_the_declared_validator() {
        for body in ["    trackingUri: \"\"\n", "    trackingUri: \"  \"\n"] {
            let error =
                crate::profile::canonical_option_test_support::compile_mlflow_document(body, &[])
                    .expect_err("a trim-empty trackingUri must be rejected");
            let message = format!("{error:#}");
            assert!(
                message.contains("benchmark.mlflow requires a non-empty trackingUri"),
                "the validator message must be preserved verbatim: {message}"
            );
        }
    }

    /// A present but trim-empty `experiment` fails with the exact
    /// `into_export` message.
    #[test]
    fn empty_experiment_keeps_the_into_export_message() {
        let error = crate::profile::canonical_option_test_support::compile_mlflow_yaml(
            "    experiment: \"\"\n",
            &[],
        )
        .expect_err("a trim-empty experiment must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("benchmark.mlflow.experiment cannot be empty"),
            "the experiment message must be preserved verbatim: {message}"
        );
    }

    /// `into_export` validated `trackingUri` before `experiment`, and the
    /// declaration order preserves that: a document with both invalid
    /// reports the tracking URI failure.
    #[test]
    fn tracking_uri_error_precedes_experiment_error() {
        let error = crate::profile::canonical_option_test_support::compile_mlflow_document(
            "    trackingUri: \"\"\n    experiment: \"\"\n",
            &[],
        )
        .expect_err("the first invalid field must fail the compile");
        let message = format!("{error:#}");
        assert!(
            message.contains("benchmark.mlflow requires a non-empty trackingUri"),
            "the tracking URI failure must win: {message}"
        );
    }

    /// The hand-written transformations apply verbatim after the generated
    /// apply: the tracking URI stores trimmed, and a trim-empty run name is
    /// dropped rather than rejected.
    #[test]
    fn trim_transformations_match_into_export() {
        let document = crate::profile::canonical_option_test_support::compile_mlflow_document(
            "    trackingUri: \"  http://localhost:5000  \"\n    runName: \"  \"\n",
            &[],
        )
        .expect("padded values within the accepted grammar must compile");
        let mlflow = &document["run"]["cfg"]["export"]["mlflow"];
        assert_eq!(mlflow["tracking_uri"], "http://localhost:5000");
        assert!(
            mlflow["run_name"].is_null(),
            "a trim-empty run name is dropped: {mlflow}"
        );
    }

    /// The hand-owned `artifactGlobs` validation keeps its exact
    /// `into_export` message and stays after the canonical apply, so an
    /// invalid `experiment` still reports first.
    #[test]
    fn artifact_globs_validation_keeps_its_message_and_order() {
        let error = crate::profile::canonical_option_test_support::compile_mlflow_yaml(
            "    artifactGlobs: [\"\"]\n",
            &[],
        )
        .expect_err("an empty artifact glob must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("benchmark.mlflow.artifactGlobs entries cannot be empty"),
            "the artifactGlobs message must be preserved verbatim: {message}"
        );

        let error = crate::profile::canonical_option_test_support::compile_mlflow_yaml(
            "    experiment: \"\"\n    artifactGlobs: [\"\"]\n",
            &[],
        )
        .expect_err("the first invalid field must fail the compile");
        let message = format!("{error:#}");
        assert!(
            message.contains("benchmark.mlflow.experiment cannot be empty"),
            "the experiment failure must precede artifactGlobs: {message}"
        );
    }

    /// An unknown key fails closed exactly as the hand-written
    /// `ConfigMlflow`'s `deny_unknown_fields` did.
    #[test]
    fn unknown_mlflow_keys_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_mlflow_yaml(
            "    bogus: 1\n",
            &[],
        )
        .expect_err("an unknown mlflow key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown field `bogus`"),
            "the failure must name the unknown key: {message}"
        );
    }

    /// The CLI half of the tracking URI keeps the hand-written rejection
    /// verbatim: a trim-empty value fails with the exact message (the
    /// generated invalid-sample pin requires only the flag's name).
    #[test]
    fn cli_trim_empty_tracking_uri_keeps_the_message() {
        for value in ["", "  "] {
            let error = crate::profile::canonical_option_test_support::compile_mlflow_cli(&[
                "--mlflow-tracking-uri",
                value,
            ])
            .expect_err("a trim-empty --mlflow-tracking-uri must be rejected");
            let message = format!("{error:#}");
            assert!(
                message.contains("--mlflow-tracking-uri cannot be empty"),
                "the CLI message must be preserved verbatim: {message}"
            );
        }
    }

    /// The CLI half of the experiment keeps the hand-written rejection
    /// verbatim (the harness injects the anchor, so the per-leaf validator
    /// is what fires).
    #[test]
    fn cli_trim_empty_experiment_keeps_the_message() {
        for value in ["", "  "] {
            let error = crate::profile::canonical_option_test_support::compile_mlflow_cli(&[
                "--mlflow-experiment",
                value,
            ])
            .expect_err("a trim-empty --mlflow-experiment must be rejected");
            let message = format!("{error:#}");
            assert!(
                message.contains(
                    "--mlflow-experiment cannot be empty when --mlflow-tracking-uri is set"
                ),
                "the CLI message must be preserved verbatim: {message}"
            );
        }
    }

    /// A canonical member with a trim-empty value and no anchor reports the
    /// group presence message, exactly as the hand-written export builder
    /// did: the generated `enforce_group_policies` runs ahead of the
    /// per-leaf validators in argument validation, so the gate wins. The raw
    /// `compile_cli` path keeps the harness from injecting the anchor.
    #[test]
    fn cli_member_without_the_anchor_reports_the_presence_gate_first() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--mlflow-experiment",
            "  ",
        ])
        .expect_err("a member without the anchor must fail the presence gate");
        let message = format!("{error:#}");
        assert!(
            message.contains("--mlflow options require --mlflow-tracking-uri"),
            "the presence message must win: {message}"
        );
        assert!(
            !message.contains("--mlflow-experiment cannot be empty"),
            "the per-leaf validator must not preempt the gate: {message}"
        );
    }

    /// The declared transform owns the CLI stored form for the run name: a
    /// padded value stores trimmed, and a trim-empty value is accepted and
    /// dropped (the wire projects null) — the hand-written
    /// `.filter(|value| !value.is_empty())` semantics.
    #[test]
    fn cli_run_name_trims_and_drops_like_the_yaml_surface() {
        let document = crate::profile::canonical_option_test_support::compile_mlflow_cli(&[
            "--mlflow-run-name",
            "  nightly  ",
        ])
        .expect("a padded run name compiles");
        let mlflow = &document["run"]["cfg"]["export"]["mlflow"];
        assert_eq!(
            mlflow["run_name"], "nightly",
            "the run name stores trimmed: {mlflow}"
        );

        let document = crate::profile::canonical_option_test_support::compile_mlflow_cli(&[
            "--mlflow-run-name",
            "  ",
        ])
        .expect("a trim-empty run name is accepted");
        let mlflow = &document["run"]["cfg"]["export"]["mlflow"];
        assert!(
            mlflow["run_name"].is_null(),
            "a trim-empty run name is dropped: {mlflow}"
        );
    }
}

mod otel {

    /// The hand-written `ConfigOtel` required `metricsUrl` whenever the
    /// section was present, failing with serde's `missing field` error under
    /// the section path tracker. The canonical fragment decodes the value
    /// instead, so the capture's presence gate must reproduce that exact
    /// failure — pin it verbatim.
    #[test]
    fn missing_metrics_url_keeps_the_hand_written_missing_field_message() {
        let error = crate::profile::canonical_option_test_support::compile_otel_document(
            "    genAiProvider: nvidia\n",
            &[],
        )
        .expect_err("a section without metricsUrl must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "decode Config-v2 authoring at `benchmark.otel`: missing field `metricsUrl`"
            ),
            "the missing-field message must be preserved verbatim: {message}"
        );
    }

    /// An explicit `null` on `metricsUrl` is not absence: the hand-written
    /// decoder failed it with `invalid type: null, expected a string`, and
    /// the presence gate (a second decode against a required `String` field)
    /// keeps that failure rather than the fragment's null-as-omission.
    #[test]
    fn null_metrics_url_keeps_the_hand_written_invalid_type_message() {
        let error = crate::profile::canonical_option_test_support::compile_otel_document(
            "    metricsUrl: null\n",
            &[],
        )
        .expect_err("a null metricsUrl must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "decode Config-v2 authoring at `benchmark.otel.metricsUrl`: invalid type: null, expected a string"
            ),
            "the invalid-type message must be preserved verbatim: {message}"
        );
    }

    /// The hand-written `ConfigOtel` accepted the snake_case alias for every
    /// key; the canonical declaration carries `metrics_url` as an alias, so
    /// the alias keeps authoring the endpoint.
    #[test]
    fn metrics_url_snake_alias_authors_the_endpoint() {
        let document = crate::profile::canonical_option_test_support::compile_otel_document(
            "    metrics_url: http://localhost:4317\n",
            &[],
        )
        .expect("the snake_case alias must compile");
        assert_eq!(
            document["run"]["cfg"]["export"]["otel"]["endpoint"],
            "http://localhost:4317"
        );
    }

    /// The split routes an unrecognized key to the regular side, whose
    /// `deny_unknown_fields` fails closed and names the offending key —
    /// exactly as the hand-written `ConfigOtel` did.
    #[test]
    fn unknown_otel_keys_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_otel_document(
            "    metricsUrl: http://localhost:4317\n    bogus: 1\n",
            &[],
        )
        .expect_err("an unknown otel key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown field `bogus`"),
            "the failure must name the unknown key: {message}"
        );
    }

    /// The capture decodes the regular side first, so a structural authoring
    /// error on a hand-owned key takes precedence over a canonical option
    /// error (and over the required-`metricsUrl` gate) — one deterministic
    /// order regardless of how many mistakes the section holds. The
    /// regular-side fault authors `resourceAttributes`, the one remaining
    /// hand-owned key.
    #[test]
    fn regular_side_errors_precede_canonical_errors() {
        let error = crate::profile::canonical_option_test_support::compile_otel_document(
            "    resourceAttributes: bogus\n    bufferCapacity: bogus\n",
            &[],
        )
        .expect_err("a mistyped hand-owned key must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains("resourceAttributes"),
            "the regular-side error must win: {message}"
        );
    }

    /// The fold constructor's wire projection, end to end: `--stream
    /// timing` authors (metrics off, timing on) on the resolved sink and
    /// `--stream none` clears both. The generated CLI tests are
    /// compile-success-only for a construct primary, so the projection is
    /// pinned here.
    #[test]
    fn stream_flag_projects_the_resolved_pair_to_the_wire() {
        let document = crate::profile::canonical_option_test_support::compile_otel_cli(&[
            "--stream", "timing",
        ])
        .expect("compile --stream timing");
        let otel = &document["run"]["cfg"]["export"]["otel"];
        assert_eq!(otel["stream_metrics_enabled"], false);
        assert_eq!(otel["stream_timing_enabled"], true);

        let document =
            crate::profile::canonical_option_test_support::compile_otel_cli(&["--stream", "none"])
                .expect("compile --stream none");
        let otel = &document["run"]["cfg"]["export"]["otel"];
        assert_eq!(otel["stream_metrics_enabled"], false);
        assert_eq!(otel["stream_timing_enabled"], false);
    }
}

mod server_metrics {

    /// The hand-owned `enabled` key stays on the regular side of the
    /// two-stage decode: an authored `enabled: false` projects to the wire
    /// (an explicitly authored config `enabled` is authoritative; no
    /// detection runs on it).
    #[test]
    fn enabled_key_decodes_and_projects() {
        let document = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
            "    enabled: false\n",
            &[],
        )
        .expect("an authored enabled key must compile");
        assert_eq!(
            document["run"]["cfg"]["server_metrics"]["enabled"], false,
            "an authored enabled: false must project to the wire: {document}"
        );
    }

    /// An omitted section materializes the resolved default (`enabled`
    /// defaults to true; no detection runs when no `enabled` is authored on
    /// any source).
    #[test]
    fn omitted_section_materializes_enabled_default() {
        let document =
            crate::profile::canonical_option_test_support::compile_server_metrics_yaml("", &[])
                .expect("an omitted server_metrics section must compile");
        assert_eq!(
            document["run"]["cfg"]["server_metrics"]["enabled"], true,
            "omission must materialize the enabled default: {document}"
        );
    }

    /// An unknown key fails closed exactly as the hand-written
    /// `ConfigServerMetrics`'s `deny_unknown_fields` did.
    #[test]
    fn unknown_server_metrics_keys_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
            "    bogus: {}\n",
            &[],
        )
        .expect_err("an unknown server_metrics key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown field `bogus`"),
            "the failure must name the unknown key: {message}"
        );
    }

    /// The oracle's `ServerMetricsDiscoveryConfig`
    /// authors `benchmark.server_metrics.discovery`; the helm CRD preserves
    /// the key under the union-typed `serverMetrics` node, so the
    /// materializer must accept an accepted mode and project the resolved
    /// policy to the wire.
    #[test]
    fn discovery_section_decodes_and_projects() {
        let document = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
            "    discovery: {mode: disabled}\n",
            &[],
        )
        .expect("an authored discovery section must compile");
        let discovery = &document["run"]["cfg"]["server_metrics"]["discovery"];
        assert_eq!(
            discovery["mode"],
            serde_json::json!("disabled"),
            "the authored mode projects: {discovery}"
        );
        assert_eq!(discovery["namespace"], serde_json::Value::Null);
        assert_eq!(discovery["label_selector"], serde_json::Value::Null);
    }

    /// `mode: auto` is the documented default and stays accepted; the native
    /// engine runs in-cluster pod discovery for it, and outside a cluster it
    /// discovers nothing, exactly as the oracle does.
    #[test]
    fn discovery_auto_mode_stays_accepted() {
        let document = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
            "    discovery: {mode: auto}\n",
            &[],
        )
        .expect("the documented default discovery mode must stay accepted");
        assert_eq!(
            document["run"]["cfg"]["server_metrics"]["discovery"]["mode"],
            serde_json::json!("auto"),
            "the authored auto mode projects: {document}"
        );
    }

    /// `mode: kubernetes` is an accepted mode: the native engine runs the same
    /// in-cluster pod discovery as the oracle's `kubernetes` mode, so the
    /// authored value projects to the wire unchanged instead of failing closed.
    #[test]
    fn discovery_kubernetes_mode_projects() {
        let document = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
            "    discovery: {mode: kubernetes}\n",
            &[],
        )
        .expect("an explicit kubernetes discovery mode must compile");
        assert_eq!(
            document["run"]["cfg"]["server_metrics"]["discovery"]["mode"],
            serde_json::json!("kubernetes"),
            "the authored kubernetes mode projects: {document}"
        );
    }

    /// `namespace`/`label_selector` narrow the pod list, so both authoring
    /// spellings project to the wire under an accepted mode.
    #[test]
    fn discovery_filters_project() {
        for (key, wire) in [
            ("namespace", "namespace"),
            ("label_selector", "label_selector"),
        ] {
            let document =
                crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
                    &format!("    discovery: {{{key}: bench}}\n"),
                    &[],
                )
                .expect("a discovery filter must compile");
            assert_eq!(
                document["run"]["cfg"]["server_metrics"]["discovery"][wire],
                serde_json::json!("bench"),
                "the authored {key} projects: {document}"
            );
        }
    }

    /// The oracle's `validate_discovery_options`: a discovery filter is
    /// meaningless with discovery disabled and fails closed.
    #[test]
    fn discovery_filters_fail_closed_when_disabled() {
        for key in ["namespace", "label_selector"] {
            let error = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
                &format!("    discovery: {{mode: disabled, {key}: bench}}\n"),
                &[],
            )
            .expect_err("a discovery filter under a disabled mode must fail closed");
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!("{key} can only be used when discovery mode")),
                "{message}"
            );
        }
    }

    /// The published Config-v2 schema advertises
    /// `ServerMetricsDiscoveryConfig.timeoutSeconds` (the oracle's
    /// `timeout_seconds`, default 30s), so both spellings decode — the section
    /// must not reject a schema-advertised key as an *unknown field*. The
    /// native engine performs discovery on the oracle's fixed 30 s budget, so
    /// no authored value reaches it: it fails closed with a named error under
    /// the accepted `auto` mode rather than being accepted and silently dropped.
    #[test]
    fn discovery_timeout_seconds_decodes_and_fails_closed() {
        for key in ["timeout_seconds", "timeoutSeconds"] {
            let error = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
                &format!("    discovery: {{{key}: 10}}\n"),
                &[],
            )
            .expect_err("an authored discovery budget must fail closed");
            let message = format!("{error:#}");
            assert!(
                !message.contains("unknown field"),
                "{key} is schema-advertised and must decode: {message}"
            );
            assert!(
                message.contains("benchmark.server_metrics.discovery.timeoutSeconds"),
                "{message}"
            );
            assert!(
                message.contains("not supported by the installed native product"),
                "{message}"
            );
        }
    }

    /// Drift guard for the published contract: every key
    /// `$defs.ServerMetricsDiscoveryConfig` advertises must reach the typed
    /// decode, so an authored schema-advertised key never dies as an
    /// `unknown field`. This is the class that let `timeoutSeconds` sit in the
    /// schema while `ConfigServerMetricsDiscovery` (`deny_unknown_fields`)
    /// carried no such field. A key the native engine cannot honor may still
    /// fail — but with a named refusal, not a decode miss.
    #[test]
    fn discovery_schema_keys_all_decode() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/config/v2/aiperf-config.schema.json");
        let schema: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).expect("read Config-v2 schema"))
                .expect("parse Config-v2 schema");
        let defs = schema["$defs"]
            .as_object()
            .expect("the schema carries $defs");
        let properties = defs["ServerMetricsDiscoveryConfig"]["properties"]
            .as_object()
            .expect("ServerMetricsDiscoveryConfig advertises properties");
        assert!(
            !properties.is_empty(),
            "the discovery def must advertise at least one key"
        );
        for (key, property) in properties {
            let probe = schema_probe(property, defs);
            let outcome =
                crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
                    &format!("    discovery: {{{key}: {probe}}}\n"),
                    &[],
                );
            if let Err(error) = outcome {
                let message = format!("{error:#}");
                assert!(
                    !message.contains("unknown field"),
                    "schema-advertised discovery key `{key}` must decode: {message}"
                );
            }
        }
    }

    /// A YAML scalar probe for one schema node: the first enum member, the
    /// first non-null combiner branch's probe, a `$ref` target's probe, else a
    /// value of the declared type.
    fn schema_probe(
        node: &serde_json::Value,
        defs: &serde_json::Map<String, serde_json::Value>,
    ) -> String {
        if let Some(reference) = node.get("$ref").and_then(serde_json::Value::as_str) {
            let name = reference.rsplit('/').next().expect("$ref names a def");
            let target = defs
                .get(name)
                .unwrap_or_else(|| panic!("schema $ref `{name}` resolves"));
            return schema_probe(target, defs);
        }
        if let Some(first) = node
            .get("enum")
            .and_then(serde_json::Value::as_array)
            .and_then(|members| members.first())
        {
            // Quote strings: an enum member that is a YAML keyword (`on`,
            // `null`) or carries `: `/`#` would otherwise misparse in the
            // flow mapping.
            return match first {
                serde_json::Value::String(text) => {
                    serde_json::to_string(text).expect("a string serializes as a JSON string")
                }
                other => other.to_string(),
            };
        }
        for combiner in ["anyOf", "oneOf"] {
            if let Some(branches) = node.get(combiner).and_then(serde_json::Value::as_array) {
                let branch = branches
                    .iter()
                    .find(|branch| {
                        branch.get("type").and_then(serde_json::Value::as_str) != Some("null")
                    })
                    .expect("a non-null combiner branch");
                return schema_probe(branch, defs);
            }
        }
        match node.get("type").and_then(serde_json::Value::as_str) {
            Some("number") => "10".to_owned(),
            Some("integer") => "1".to_owned(),
            Some("boolean") => "true".to_owned(),
            _ => "bench".to_owned(),
        }
    }

    /// The oracle's `validate_discovery_options`: K8s members require a
    /// discovery-enabled mode.
    #[test]
    fn discovery_disabled_rejects_k8s_members() {
        let error = crate::profile::canonical_option_test_support::compile_server_metrics_yaml(
            "    discovery: {mode: disabled, namespace: bench}\n",
            &[],
        )
        .expect_err("disabled discovery with a namespace must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("can only be used when discovery mode is 'auto' or 'kubernetes'"),
            "the oracle's rejection: {message}"
        );
    }

    /// The hand-written `--no-server-metrics`/`--server-metrics` conflict
    /// ensure is preserved verbatim at the merge.
    #[test]
    fn no_server_metrics_conflicts_with_server_metrics() {
        let error = crate::profile::canonical_option_test_support::compile_cli(&[
            "--server-metrics",
            "http://localhost:9090",
            "--no-server-metrics",
        ])
        .expect_err("--no-server-metrics with --server-metrics must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("Cannot use both --no-server-metrics and --server-metrics together"),
            "the conflict message must be preserved verbatim: {message}"
        );
    }

    /// The hand-written enable-implication is preserved: authoring
    /// `--server-metrics` (URLs) turns the collector on even when detection
    /// would leave it off.
    #[test]
    fn server_metrics_urls_enable_the_collector() {
        let document = crate::profile::canonical_option_test_support::compile_cli(&[
            "--server-metrics",
            "http://localhost:9090",
        ])
        .expect("authoring --server-metrics must compile");
        let server_metrics = &document["run"]["cfg"]["server_metrics"];
        assert_eq!(
            server_metrics["urls"],
            serde_json::json!(["http://localhost:9090"]),
            "the authored URLs must project to the wire: {server_metrics}"
        );
        assert_eq!(
            server_metrics["enabled"], true,
            "authoring --server-metrics must enable the collector: {server_metrics}"
        );
    }
}

mod wandb {

    /// The oracle's `WandbConfig` is a `BaseConfig` (`alias_generator =
    /// to_camel`, `populate_by_name = True`), so the snake_case field name
    /// decodes beside the camelCase alias; the generated case counterpart
    /// accepts `run_name` like `runName`.
    #[test]
    fn snake_case_spellings_decode_like_the_oracle() {
        crate::profile::canonical_option_test_support::compile_wandb_yaml(
            "    run_name: run-1\n",
            &[],
        )
        .expect("the oracle field name run_name decodes");
    }

    /// An unknown key fails closed exactly as the hand-written
    /// `ConfigWandb`'s `deny_unknown_fields` did.
    #[test]
    fn unknown_wandb_keys_fail_closed() {
        let error = crate::profile::canonical_option_test_support::compile_wandb_yaml(
            "    bogus: 1\n",
            &[],
        )
        .expect_err("an unknown wandb key must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown field `bogus`"),
            "the failure must name the unknown key: {message}"
        );
    }

    /// For the wandb owner, the generated fragment
    /// fields are `Option<#ty>`, so an explicit YAML `null` on an optional
    /// key decodes as omission — a section of null leaves materializes the
    /// same sink as an empty section. The `online: null` spelling is the
    /// distinguishing input: the hand-written
    /// plain-`bool` field rejected it, while the generated `Option<bool>`
    /// fragment field decodes it as omission (`syncUrl` was already
    /// `Option`, so its null was already omission).
    #[test]
    fn explicit_yaml_null_on_wandb_keys_decodes_as_omission() {
        // The raw splice (no `project` baseline) so the null and the
        // otherwise-empty sections both author a bare wandb sink.
        let nulled = crate::profile::canonical_option_test_support::compile_wandb_document(
            "    entity: null\n    project: null\n    runName: null\n    online: null\n    syncUrl: null\n",
            &[],
        )
        .expect("explicit null on wandb keys must decode as omission");
        let empty = crate::profile::canonical_option_test_support::compile_wandb_document(
            "    tags: null\n",
            &[],
        )
        .expect("an otherwise-empty wandb section must compile");
        assert_eq!(
            nulled["run"]["cfg"]["export"]["wandb"], empty["run"]["cfg"]["export"]["wandb"],
            "null canonical leaves must resolve exactly like omitting them"
        );
        // The typed all-default `WandbExport` serializes as `{}` (every
        // field is skipped at its serde default), but the protocol-v2
        // direct-run wire projection (`direct_benchmark_run_value` in
        // `aiperf_core::protocol::runner_v2`) materializes these
        // four keys as explicit null on a present wandb sink, per the
        // runner-v2 wire schema's `anyOf` null branches. That projection is
        // untouched by this migration, and the hand-written decoder produced
        // the same all-default sink for this input, so the wire shape is
        // unchanged.
        assert_eq!(
            nulled["run"]["cfg"]["export"]["wandb"],
            serde_json::json!({"project": null, "entity": null, "run_name": null, "sync_url": null}),
            "a present section still materializes the sink, with the wire \
             projection's explicit nulls exactly as the hand-written \
             decoder's all-default `WandbExport` serialized"
        );
    }
}

mod config_env {
    use aiperf_workloads::resolve::options::config::env::*;
    use anyhow::Result;

    /// Minimal Config-v2 source with a synthetic dataset authored under the
    /// singular `benchmark.dataset` object (the common single-dataset
    /// spelling), used by the Config-v2 env precedence tests below.
    const SYNTHETIC_DATASET_SOURCE: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}, turns: {stddev: 2.0}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";

    fn clear_dataset_turns_env() {
        // Safety: caller holds `crate::test_env::CONFIG_ENV_TEST_LOCK`.
        unsafe {
            std::env::remove_var("AIPERF_DATASET__TURNS__MEAN");
            std::env::remove_var("AIPERF_DATASET__TURNS__STDDEV");
        }
    }

    fn endpoint_source(ssl_verify_yaml: &str) -> String {
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: https://localhost:8443, type: chat{ssl_verify_yaml}}}\n  dataset: {{type: synthetic, entries: 1, prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        )
    }

    /// `dataset.turns.mean` resolves through `env > yaml > defaults`: the
    /// YAML source authors only `turns.stddev`; setting
    /// `AIPERF_DATASET__TURNS__MEAN` overlays `mean` without disturbing the
    /// YAML-authored `stddev` (the partial-override leaf requirement —
    /// each env var maps to a `SyntheticTurns { mean, stddev }` overlay with
    /// the other field `None`, so applying `mean` alone must not zero
    /// `stddev`). The value goes through the registered parser via explicit
    /// pairs, never the process environment: mutating a process-global
    /// `AIPERF_*` overlay variable races unrelated in-process compiles on
    /// other test threads (which would perturb the cache restore digest).
    #[test]
    fn dataset_turns_mean_env_overlay_coexists_with_yaml_authored_stddev() {
        let (request, presence) = crate::profile::resolved_source_with_env_values(
            SYNTHETIC_DATASET_SOURCE,
            &[("AIPERF_DATASET__TURNS__MEAN", "6.5")],
        )
        .expect("resolve fixture with env-overlaid dataset.turns.mean");

        assert!(presence.is_present("dataset.turns.mean"));
        assert!(!presence.is_present("dataset.turns.stddev"));
        assert_eq!(
            resolved_field_value(&request, "dataset.turns.mean").as_deref(),
            Some("6.5"),
            "env-supplied mean must win over the absent YAML mean"
        );
        assert_eq!(
            resolved_field_value(&request, "dataset.turns.stddev").as_deref(),
            Some("2"),
            "YAML-authored stddev must survive the env overlay on the sibling mean field"
        );
    }

    /// `AIPERF_API_SERVER_PORT`/`AIPERF_API_SERVER_HOST` (restored local web
    /// surface): the environment layer authors `runtime.api_port`/`api_host`,
    /// and a port supplied through the environment is effective for the
    /// host-requires-port rule enforced on the resolved runtime.
    #[test]
    fn api_bind_env_overlay_reaches_the_typed_run() {
        let (request, presence) = crate::profile::resolved_source_with_env_values(
            SYNTHETIC_DATASET_SOURCE,
            &[
                ("AIPERF_API_SERVER_PORT", "8080"),
                ("AIPERF_API_SERVER_HOST", "0.0.0.0"),
            ],
        )
        .expect("resolve fixture with env-overlaid runtime api bind");
        assert!(presence.is_present("runtime.api_port"));
        assert!(presence.is_present("runtime.api_host"));
        assert_eq!(
            resolved_field_value(&request, "runtime.api_port").as_deref(),
            Some("8080"),
        );
        assert_eq!(
            resolved_field_value(&request, "runtime.api_host").as_deref(),
            Some("0.0.0.0"),
        );
        // The environment-supplied port is effective after resolution, so a
        // host set alongside it validates.
        aiperf_core::config::validate::validate(&request.run.cfg)
            .expect("an env-supplied port satisfies the host requirement");
    }

    /// `runtime.api_host` declares `auto = forbidden`, and both the CLI
    /// (`--api-host auto`) and authored (`runtime.api_host: auto`) surfaces
    /// enforce it. The environment layer enforces the same validator, so
    /// `AIPERF_API_SERVER_HOST=auto` is refused at plan time like every other
    /// surface instead of resolving and failing at bind time with
    /// `Cannot assign requested address`.
    #[test]
    fn api_bind_env_overlay_refuses_the_forbidden_auto_host() {
        let error = crate::profile::resolved_source_with_env_values(
            SYNTHETIC_DATASET_SOURCE,
            &[
                ("AIPERF_API_SERVER_PORT", "8080"),
                ("AIPERF_API_SERVER_HOST", "auto"),
            ],
        )
        .expect_err("AIPERF_API_SERVER_HOST=auto must be refused like --api-host auto");
        let chain = format!("{error:#}");
        assert!(
            chain.contains("AIPERF_API_SERVER_HOST") && chain.contains("does not support `auto`"),
            "the env refusal must name the variable and the forbidden value: {chain}"
        );
    }

    fn resolved_visibility(values: &[(&str, &str)]) -> Result<Vec<Option<String>>> {
        let (request, _presence) =
            crate::profile::resolved_source_with_env_values(SYNTHETIC_DATASET_SOURCE, values)?;
        Ok([
            "export.visibility.dev_mode",
            "export.visibility.show_internal_metrics",
            "export.visibility.show_experimental_metrics",
        ]
        .iter()
        .map(|path| resolved_field_value(&request, path))
        .collect())
    }

    /// Python's `validate_dev_mode` forces both show flags off unless
    /// `AIPERF_DEV_MODE` is set; each flag is independent once it is. Values go
    /// through the registered parsers directly, never the process environment.
    #[test]
    fn metric_visibility_show_flags_require_dev_mode() {
        let some = |values: [&str; 3]| values.map(|v| Some(v.to_owned())).to_vec();
        assert_eq!(
            resolved_visibility(&[]).unwrap(),
            some(["false", "false", "false"])
        );
        assert_eq!(
            resolved_visibility(&[
                ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "true"),
                ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "1"),
            ])
            .unwrap(),
            some(["false", "false", "false"])
        );
        assert_eq!(
            resolved_visibility(&[
                ("AIPERF_DEV_MODE", "yes"),
                ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "true"),
                ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "0"),
            ])
            .unwrap(),
            some(["true", "true", "false"])
        );
        // Unknown spellings and pydantic-untrimmed padding both fail closed.
        for bad in ["maybe", " true"] {
            let error = resolved_visibility(&[("AIPERF_DEV_MODE", bad)])
                .expect_err("a non-boolean AIPERF_DEV_MODE must fail closed");
            assert!(
                format!("{error:#}").contains("AIPERF_DEV_MODE"),
                "{error:#}"
            );
        }
    }

    /// `AIPERF_METRICS_TDIGEST_COMPRESSION`: the oracle's public
    /// metrics-storage knob resolves through the Config-v2 env overlay into
    /// the typed run's metrics section, with the oracle's inclusive
    /// 20..=10000 bounds and default 500. Values go through the registered
    /// parser via explicit pairs, never the process environment.
    #[test]
    fn tdigest_compression_env_overlay_reaches_the_typed_run() {
        let (request, presence) = crate::profile::resolved_source_with_env_values(
            SYNTHETIC_DATASET_SOURCE,
            &[("AIPERF_METRICS_TDIGEST_COMPRESSION", "750")],
        )
        .expect("resolve fixture with env-overlaid metrics.tdigest_compression");
        assert!(presence.is_present("metrics.tdigest_compression"));
        assert_eq!(
            resolved_field_value(&request, "metrics.tdigest_compression").as_deref(),
            Some("750"),
        );

        // Bounds are inclusive.
        for value in ["20", "10000"] {
            let (request, _) = crate::profile::resolved_source_with_env_values(
                SYNTHETIC_DATASET_SOURCE,
                &[("AIPERF_METRICS_TDIGEST_COMPRESSION", value)],
            )
            .expect("inclusive bounds must parse");
            assert_eq!(
                resolved_field_value(&request, "metrics.tdigest_compression").as_deref(),
                Some(value),
            );
        }

        // Absent selects the oracle default.
        let (request, presence) =
            crate::profile::resolved_source_with_env_values(SYNTHETIC_DATASET_SOURCE, &[])
                .expect("resolve fixture without the variable");
        assert!(!presence.is_present("metrics.tdigest_compression"));
        assert_eq!(
            resolved_field_value(&request, "metrics.tdigest_compression").as_deref(),
            Some("500"),
            "absent selects the oracle default 500",
        );
    }

    /// Invalid, zero, fractional, out-of-range, and non-integer-lexeme values
    /// fail closed naming the variable. The oracle's pydantic parser accepts
    /// integer-valued decimal/underscore lexemes (`500.0`, `20.00`, `2_0`);
    /// the native parser is a trimmed ASCII integer, a documented lexical
    /// restriction, never a silent default.
    #[test]
    fn tdigest_compression_env_overlay_rejects_invalid_values_by_name() {
        for bad in [
            "0", "19", "10001", "20.5", "1.5", "abc", "", "+", "-5", "500.0", "20.00", "2_0", "2e1",
        ] {
            let error = crate::profile::resolved_source_with_env_values(
                SYNTHETIC_DATASET_SOURCE,
                &[("AIPERF_METRICS_TDIGEST_COMPRESSION", bad)],
            )
            .expect_err("invalid tdigest compression must fail closed");
            let text = format!("{error:#}");
            assert!(
                text.contains("AIPERF_METRICS_TDIGEST_COMPRESSION"),
                "{bad:?} error must name the variable: {text}"
            );
            assert!(
                !text.contains("not a registered"),
                "{bad:?} must be a registered field rejected by its parser: {text}"
            );
        }
    }

    /// Without any `AIPERF_DATASET__TURNS__*` variable set, the YAML-authored
    /// `stddev` resolves and `mean` is absent (defaults layer), proving the
    /// registry does not invent a value nobody supplied.
    #[test]
    fn dataset_turns_mean_falls_back_to_yaml_and_defaults_when_env_is_unset() {
        let _guard = crate::test_env::CONFIG_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        clear_dataset_turns_env();

        let (request, presence) =
            aiperf_workloads::resolve::config::analysis::resolved_source_for_show_env(
                SYNTHETIC_DATASET_SOURCE,
            )
            .expect("resolve fixture with no env overlay");

        assert!(!presence.is_present("dataset.turns.mean"));
        assert!(!presence.is_present("dataset.turns.stddev"));
        assert_eq!(
            resolved_field_value(&request, "dataset.turns.mean"),
            None,
            "no source supplies mean, so it must stay absent"
        );
        assert_eq!(
            resolved_field_value(&request, "dataset.turns.stddev").as_deref(),
            Some("2"),
            "YAML-authored stddev must resolve without any env overlay"
        );
    }

    /// Routes `env` through the registered parser as an explicit pair, never
    /// the process environment: mutating a process-global `AIPERF_*` overlay
    /// variable races unrelated in-process materializations on other test
    /// threads (see
    /// `dataset_turns_mean_env_overlay_coexists_with_yaml_authored_stddev`).
    fn resolve_ssl_verify(env: Option<&str>, ssl_verify_yaml: &str) -> Result<(bool, bool)> {
        let values: &[(&str, &str)] = match env {
            Some(value) => &[(SSL_VERIFY_ENV, value)],
            None => &[],
        };
        let (request, presence) = crate::profile::resolved_source_with_env_values(
            &endpoint_source(ssl_verify_yaml),
            values,
        )?;
        let ssl_verify = request
            .run
            .cfg
            .endpoint
            .as_ref()
            .expect("resolved endpoint")
            .ssl_verify;
        Ok((ssl_verify, presence.is_present("endpoint.ssl_verify")))
    }

    #[test]
    fn http_environment_inheritance_uses_actual_authored_presence() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::http_environment_inheritance_uses_actual_authored_presence"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
            ],
        ) {
            return;
        }
        let (defaults, _) =
            crate::profile::resolved_source_with_env_values(&endpoint_source(""), &[]).unwrap();
        let inheritance = defaults
            .run
            .cfg
            .endpoint
            .as_ref()
            .and_then(|endpoint| endpoint.http_environment_defaults)
            .expect("canonical inheritance metadata");
        assert!(inheritance.connection_limit);
        assert!(inheritance.keepalive_timeout);
        assert!(inheritance.http2);
        let profiles = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &defaults.run,
            &aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap(),
        )
        .expect("canonical default profile inherits environment defaults");
        assert_eq!(profiles[0].client.max_connections_per_origin, 9);
        assert_eq!(profiles[0].client.keepalive_ns, None);

        let (explicit, _) = crate::profile::resolved_source_with_env_values(
            &endpoint_source(", connection_limit: 7, keepalive_timeout: 0.25, http2: true"),
            &[],
        )
        .unwrap();
        let inheritance = explicit
            .run
            .cfg
            .endpoint
            .as_ref()
            .and_then(|endpoint| endpoint.http_environment_defaults)
            .expect("canonical inheritance metadata");
        assert!(!inheritance.connection_limit);
        assert!(!inheritance.keepalive_timeout);
        assert!(!inheritance.http2);
        let profiles = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &explicit.run,
            &aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap(),
        )
        .expect("canonical explicit values win over environment defaults");
        assert_eq!(profiles[0].client.max_connections_per_origin, 7);
        assert_eq!(profiles[0].client.keepalive_ns, Some(250_000_000));
    }

    #[test]
    fn dynamic_endpoint_values_disable_inheritance_and_win_conflicts() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::dynamic_endpoint_values_disable_inheritance_and_win_conflicts"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
            ],
        ) {
            return;
        }
        let mut plan =
            aiperf_workloads::resolve::options::canonical_plan::PartialCanonicalPlan::cli_only();
        for (path, value) in [
            ("endpoint.connection_limit", serde_json::json!(7)),
            ("endpoint.keepalive_timeout", serde_json::json!(0.25)),
            ("endpoint.http2", serde_json::json!(true)),
        ] {
            plan.apply(
                aiperf_core::config::authoring::source::OpSource::derived(
                    aiperf_core::config::authoring::source::Layer::StaticCoordinate,
                    "test dynamic endpoint value",
                ),
                aiperf_workloads::resolve::options::canonical_plan::CanonicalOverlay::DynamicPath {
                    path: path.to_owned(),
                    value,
                },
            );
        }
        let request = plan
            .prepare(
                &mut crate::profile::NativeProfileDetector::new(None),
                crate::profile::native_planning_catalog(
                    crate::profile::native_profile_registry().unwrap(),
                ),
            )
            .unwrap()
            .into_request();
        let inheritance = request
            .run
            .cfg
            .endpoint
            .as_ref()
            .and_then(|endpoint| endpoint.http_environment_defaults)
            .expect("dynamic inheritance metadata");
        assert!(!inheritance.connection_limit);
        assert!(!inheritance.keepalive_timeout);
        assert!(!inheritance.http2);
        let profiles = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &request.run,
            &aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap(),
        )
        .unwrap();
        assert_eq!(profiles[0].client.max_connections_per_origin, 7);
        assert_eq!(profiles[0].client.keepalive_ns, Some(250_000_000));
        assert_eq!(
            profiles[0].client.http_version,
            aiperf_core::transport_http_wire::models::HttpVersion::Http2PriorKnowledge
        );
    }

    /// Python `_HTTPSettings.SSL_VERIFY` defaults to `True`: with no YAML
    /// field and no environment variable, verification stays on.
    #[test]
    fn ssl_verify_defaults_to_true() {
        assert_eq!(resolve_ssl_verify(None, "").unwrap(), (true, false));
    }

    /// `AIPERF_HTTP_SSL_VERIFY` is Python's only authoring surface for
    /// endpoint certificate verification; it must reach the resolved run
    /// with pydantic's case-insensitive boolean spellings.
    #[test]
    fn ssl_verify_env_accepts_python_boolean_spellings() {
        for value in ["false", "False", "FALSE", "0", "off", "f", "n", "no"] {
            assert_eq!(
                resolve_ssl_verify(Some(value), "").unwrap(),
                (false, true),
                "{value:?} must disable verification"
            );
        }
        for value in ["true", "TRUE", "1", "on", "t", "y", "YES"] {
            assert_eq!(
                resolve_ssl_verify(Some(value), "").unwrap(),
                (true, true),
                "{value:?} must keep verification on"
            );
        }
    }

    /// Pydantic rejects anything outside its boolean spellings (including an
    /// empty or whitespace-padded value) at startup; a typo must never be
    /// silently read as either setting.
    #[test]
    fn ssl_verify_env_rejects_unrecognized_values() {
        for value in ["", " off", "2", "maybe"] {
            let error = resolve_ssl_verify(Some(value), "")
                .expect_err("an unrecognized AIPERF_HTTP_SSL_VERIFY value must fail");
            assert!(
                format!("{error:#}").contains(&format!(
                    "must be a boolean (true/false, 1/0, yes/no, y/n, t/f, on/off), got {value:?}"
                )),
                "configuration diagnostics must retain the raw value: {error:#}"
            );
            assert!(
                format!("{error:#}").contains(SSL_VERIFY_ENV),
                "error for {value:?} must name the variable: {error:#}"
            );
        }
    }

    /// The Config-v2 `endpoint.ssl_verify` (`sslVerify`) leaf authors the same
    /// setting in YAML; the environment variable wins over it per
    /// `CLI > env > YAML > defaults`.
    #[test]
    fn ssl_verify_yaml_field_resolves_and_env_overrides_it() {
        assert_eq!(
            resolve_ssl_verify(None, ", sslVerify: false").unwrap(),
            (false, false)
        );
        assert_eq!(
            resolve_ssl_verify(None, ", ssl_verify: false").unwrap(),
            (false, false)
        );
        assert_eq!(
            resolve_ssl_verify(Some("true"), ", sslVerify: false").unwrap(),
            (true, true)
        );
    }
}

/// The generated descriptor cases of every `aiperf_workloads::resolve::options` owner, run
/// against this crate's profile compiler. The owners emit them as cases rather
/// than `#[test]` functions because they sit below this compiler; each owner
/// here runs all of its cases and reports every failing case by name.
///
/// Grouping is a deliberate trade-off. One `#[test]` per owner means a single
/// case cannot be selected with `cargo test <case>` or run in parallel
/// with its siblings, and the reported test count is per owner, not per case.
/// In exchange the cases stay declared beside their owners in the crate below
/// this compiler, and a failure still names every failing
/// `owner::option::case` (its panic message is printed as it happens). To
/// iterate on one case, filter by its owner test and read the named failure.
mod generated {
    use std::path::{Path, PathBuf};

    use aiperf_workloads::resolve::options::generated_cases::{
        CanonicalOptionHarness, YamlHarness, install, owner_cases,
    };
    use anyhow::Result;
    use serde_json::Value;

    use super::super::canonical_option_test_support as support;

    /// Line-comment-stripped copy of `source`.
    fn without_line_comments(source: &str) -> String {
        source
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// `(start, end)` of every `canonical_options! { ... }` body.
    ///
    /// Brace depth is counted from each opener so one block's `owner` cannot
    /// leak into the next, and a keyword outside every block is detectable.
    /// Matching whole lines would miss `generated_cases ;`, a trailing comment,
    /// and `owner = x; generated_cases;` written on one line.
    fn block_bodies(source: &str) -> Vec<(usize, usize)> {
        const OPENER: &str = "canonical_options!";
        let mut regions = Vec::new();
        let mut cursor = 0;
        while let Some(found) = source[cursor..].find(OPENER) {
            let after = cursor + found + OPENER.len();
            let Some(open) = source[after..].find('{').map(|offset| after + offset) else {
                break;
            };
            let mut depth = 1usize;
            let mut end = source.len();
            for (offset, character) in source[open + 1..].char_indices() {
                match character {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + 1 + offset;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            regions.push((open + 1, end));
            cursor = end;
        }
        regions
    }

    /// Byte offsets of each `generated_cases;` statement in `source`.
    ///
    /// Only the statement counts. The crate also names `generated_cases` as a
    /// module, a function and a path segment, and matching those would report
    /// declarations that do not exist, so the keyword must stand alone and be
    /// followed by `;` (whitespace allowed before it).
    fn generated_statements(source: &str) -> Vec<usize> {
        const KEYWORD: &str = "generated_cases";
        let mut positions = Vec::new();
        for (index, _) in source.match_indices(KEYWORD) {
            // A statement starts a fresh one: at the start of the input, or after
            // a `{`, `}`, or `;`. That excludes `mod generated_cases;`,
            // `use ...::generated_cases;` and `generated_cases::…` while still
            // accepting `owner = x; generated_cases;` on one line.
            let previous = source[..index].trim_end().chars().next_back();
            let starts_statement =
                previous.is_none_or(|character| matches!(character, '{' | '}' | ';'));
            if !starts_statement {
                continue;
            }
            // The bare `generated_cases;` and the parameterized
            // `generated_cases(module = …, feature = "…")` are both
            // declarations; an owner that names its module and feature is the
            // normal spelling, so a scanner that only saw the bare form would
            // report no owners at all.
            let rest = source[index + KEYWORD.len()..].trim_start();
            if rest.starts_with(';') || (rest.starts_with('(') && rest.contains(')')) {
                positions.push(index);
            }
        }
        positions
    }

    /// The owners that declare `generated_cases;` in `source`; `label` names the
    /// input in a failure.
    fn generated_owners_in(source: &str, label: &str) -> Vec<String> {
        let source = without_line_comments(source);
        let regions = block_bodies(&source);
        let statements = generated_statements(&source);
        for index in statements.iter().copied() {
            assert!(
                regions
                    .iter()
                    .any(|&(start, end)| index >= start && index < end),
                "{label}: `generated_cases` outside an owned `canonical_options!` block"
            );
        }
        let mut owners = Vec::new();
        for (start, end) in regions {
            if !statements
                .iter()
                .any(|&index| index >= start && index < end)
            {
                continue;
            }
            let body = &source[start..end];
            let owner = body
                .split_once("owner =")
                .map(|(_, rest)| rest.trim_start())
                .and_then(|rest| {
                    let length = rest
                        .find(|character: char| !(character.is_alphanumeric() || character == '_'))
                        .unwrap_or(rest.len());
                    rest.get(..length).filter(|name| !name.is_empty())
                })
                .unwrap_or_else(|| {
                    panic!("{label}: `generated_cases` in a block with no `owner = ...;`")
                });
            owners.push(owner.to_owned());
        }
        owners
    }

    /// The owners whose `canonical_options!` block declares `generated_cases;`,
    /// derived from the `aiperf_workloads::resolve::options` source rather than from
    /// [`owner_cases`], so a block that is left out of that hand-written list
    /// is still found. Every Rust file under the crate's `src/` is read; only
    /// that crate can declare the item, because its cases resolve through
    /// `crate::generated_cases`.
    fn declared_generated_owners() -> Vec<String> {
        fn rust_files(directory: &Path, files: &mut Vec<PathBuf>) {
            let entries = std::fs::read_dir(directory)
                .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()));
            for entry in entries {
                let path = entry.expect("directory entry").path();
                if path.is_dir() {
                    rust_files(&path, files);
                } else if path.extension().is_some_and(|extension| extension == "rs") {
                    files.push(path);
                }
            }
        }

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../workloads/src/resolve/options");
        let mut files = Vec::new();
        rust_files(&root, &mut files);
        files.sort();
        assert!(!files.is_empty(), "no sources under {}", root.display());

        let mut owners = Vec::new();
        for file in files {
            let source = std::fs::read_to_string(&file)
                .unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
            owners.extend(generated_owners_in(&source, &file.display().to_string()));
        }
        owners.sort();
        owners
    }

    /// Every spelling rustfmt can produce for the keyword must still be
    /// recognised; a guard that a formatting change can silence is worse than
    /// no guard, because the docstring promises the opposite. A `/* */` block
    /// comment around the keyword is not scanned and would hide it.
    #[test]
    fn generated_owner_scan_accepts_every_legal_spelling() {
        for source in [
            "canonical_options! {\n    owner = alpha;\n    generated_cases;\n}",
            "canonical_options! {\n    owner = alpha;\n    generated_cases; // note\n}",
            "canonical_options! {\n    owner = alpha;\n    generated_cases ;\n}",
            "canonical_options! {\n    owner = alpha; generated_cases;\n}",
            "canonical_options! {\n    owner = alpha;\n    generated_cases(module = crate::cases, feature = \"test-util\");\n}",
            "canonical_options! {\n    owner = alpha;\n    generated_cases(module = crate::cases);\n}",
        ] {
            assert_eq!(
                generated_owners_in(source, "probe"),
                ["alpha".to_owned()],
                "{source}"
            );
        }
    }

    #[test]
    fn generated_owner_scan_ignores_a_commented_out_keyword() {
        let source = "canonical_options! {\n    owner = alpha;\n    // generated_cases;\n}";
        assert_eq!(generated_owners_in(source, "probe"), Vec::<String>::new());
    }

    #[test]
    fn generated_owner_scan_ignores_module_and_path_uses() {
        // The crate names a `generated_cases` module; `mod generated_cases;` and
        // `generated_cases::…` are not declarations and must not be reported.
        let source = concat!(
            "canonical_options! {\n    owner = alpha;\n}\n",
            "pub mod generated_cases;\n",
            "use crate::generated_cases::owner_cases;\n",
        );
        assert_eq!(generated_owners_in(source, "probe"), Vec::<String>::new());
    }

    #[test]
    fn generated_owner_scan_attributes_only_the_declaring_block() {
        let source = concat!(
            "canonical_options! {\n    owner = alpha;\n    generated_cases;\n}\n",
            "canonical_options! {\n    owner = beta;\n}",
        );
        assert_eq!(generated_owners_in(source, "probe"), ["alpha".to_owned()]);
    }

    #[test]
    fn generated_owner_scan_does_not_leak_past_a_block_close() {
        // The real leak: with a line scanner, `alpha` is still the current owner
        // here and this keyword would be attributed to it. The keyword follows a
        // `}`, so it is outside every block and must be rejected.
        let source = concat!(
            "canonical_options! {\n    owner = alpha;\n    generated_cases;\n}\n",
            "generated_cases;\n",
        );
        let panic = std::panic::catch_unwind(|| generated_owners_in(source, "probe"))
            .expect_err("a keyword after a block close must be rejected");
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(message.contains("outside an owned"), "{message}");
    }

    #[test]
    #[should_panic(expected = "outside an owned")]
    fn generated_cases_outside_a_block_is_rejected() {
        generated_owners_in("generated_cases;", "probe");
    }

    /// The profile compiler as the cases' harness.
    struct ProfileHarness;

    thread_local! {
        /// Every CLI compile a case ran on this thread, while
        /// [`every_descriptor_sample_parses_identically`] records them.
        static RECORDED_CLI: std::cell::RefCell<Option<Vec<String>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// One recorded CLI compile: the harness, the argv, and a digest of the
    /// serialized resolved run (or the full refusal text).
    fn record_cli(harness: &str, argv: &[&str], outcome: &Result<Value>) {
        use sha2::Digest as _;
        RECORDED_CLI.with(|recorded| {
            if let Some(recorded) = recorded.borrow_mut().as_mut() {
                let rendered = match outcome {
                    Ok(value) => {
                        let mut value = value.clone();
                        normalize_volatile(&mut value);
                        let bytes = serde_json::to_vec(&value).expect("serialize the resolved run");
                        format!("ok {:x}", sha2::Sha256::digest(&bytes))
                    }
                    Err(error) => format!("error {:?}", format!("{error:#}")),
                };
                let argv = serde_json::to_string(argv).expect("serialize argv");
                recorded.push(format!("{harness} {argv} => {rendered}"));
            }
        });
    }

    /// Blank what differs between two compiles of the same argv: the random
    /// benchmark id, per-case temporary directory names, and the unauthored
    /// `cli_command`, which the profile detector captures once per process
    /// from the test harness's own argv (so a filtered, unfiltered or
    /// `--test-threads` run of the same build would otherwise record
    /// different digests).
    ///
    /// Path normalization has two layers, applied in order:
    ///
    /// 1. A genuinely generated scratch path — a `tempfile::TempDir`'s
    ///    random component (`.tmp` plus six alphanumerics) directly under
    ///    the process temp directory — is masked to `<tmp>/<suffix>`, so the
    ///    random component never reaches the digest.
    /// 2. Every other absolute path is collapsed to a platform-independent
    ///    token that keeps only its stable suffix: the checkout
    ///    (`/crates/…`), the default artifact root (`/artifacts/…`), the
    ///    cache root (`/.cache/…`), or `<path>/<basename>` for anything
    ///    else. Authored absolute paths therefore normalize identically on
    ///    every TMPDIR value and platform: `/tmp/media` is `/tmp/media`
    ///    whether the process temp directory is `/tmp` (Linux),
    ///    `/var/folders/…/T/` (macOS), or `C:\Users\…\Temp` (Windows).
    fn normalize_absolute_path(text: &str, temp_dir: &str) -> String {
        // Fold Windows separators so the anchors and the basename split are
        // platform-independent.
        let folded = text.replace('\\', "/");
        // Only a genuine scratch component is generated state. An authored
        // absolute path that happens to live under the temp directory
        // (`/tmp/media`, `/tmp/artifacts`) falls through to the anchored and
        // basename collapse below, so it is deterministic rather than
        // TMPDIR-dependent.
        if let Some(rest) = folded.strip_prefix(temp_dir) {
            let rest = rest.trim_start_matches('/');
            match rest.split_once('/') {
                Some((scratch, tail)) if is_scratch_component(scratch) => {
                    return format!("<tmp>/{tail}");
                }
                // A bare scratch directory with no child still masks its
                // random component rather than leaking it into `<path>/…`.
                None if is_scratch_component(rest) => return "<tmp>/".to_owned(),
                _ => {}
            }
        }
        for (anchor, replacement) in [
            ("/crates/", "<workspace>/crates/"),
            ("/artifacts/", "<cwd>/artifacts/"),
            ("/.cache/", "<cache>/"),
        ] {
            if let Some(index) = folded.find(anchor) {
                return format!("{replacement}{}", &folded[index + anchor.len()..]);
            }
        }
        let basename = folded.rsplit('/').next().unwrap_or(folded.as_str());
        format!("<path>/{basename}")
    }

    /// A `tempfile` directory component: `.tmp` plus six random
    /// alphanumerics.
    fn is_scratch_component(component: &str) -> bool {
        component.strip_prefix(".tmp").is_some_and(|suffix| {
            suffix.len() == 6 && suffix.chars().all(|c| c.is_ascii_alphanumeric())
        })
    }

    /// Whether `text` is an absolute path on this or any supported platform:
    /// a POSIX root, a Windows drive (`C:\…`), or a UNC share (`\\…`).
    fn is_absolute_path(text: &str) -> bool {
        text.starts_with('/')
            || text.starts_with('\\')
            || (text.len() >= 3
                && text.as_bytes()[0].is_ascii_alphabetic()
                && text.as_bytes()[1] == b':'
                && matches!(text.as_bytes()[2], b'/' | b'\\'))
    }

    fn normalize_volatile(value: &mut Value) {
        let temp = std::env::temp_dir();
        let temp = temp.to_string_lossy().replace('\\', "/");
        let temp = temp.trim_end_matches('/').to_owned();
        normalize_volatile_with_temp(value, &temp);
    }

    fn normalize_volatile_with_temp(value: &mut Value, temp_dir: &str) {
        match value {
            Value::Object(map) => {
                for (key, entry) in map.iter_mut() {
                    if key == "benchmark_id" {
                        *entry = Value::String("<benchmark-id>".to_owned());
                    } else if key == "cli_command" {
                        *entry = Value::String("<harness-argv>".to_owned());
                    } else {
                        normalize_volatile_with_temp(entry, temp_dir);
                    }
                }
            }
            Value::Array(items) => {
                items
                    .iter_mut()
                    .for_each(|item| normalize_volatile_with_temp(item, temp_dir));
            }
            Value::String(text) if is_absolute_path(text) => {
                *text = normalize_absolute_path(text, temp_dir);
            }
            _ => {}
        }
    }

    #[test]
    fn volatile_paths_do_not_depend_on_the_checkout_or_cwd() {
        let mut value = serde_json::json!({
            "artifact_dir": "/src/crates/aiperf/artifacts/out",
            "dataset": "/tmp/someuser/exp/deep/path/artifacts/data.json",
            "cache": "/tmp/someuser/.cache/aiperf/datasets-rust/entry",
            "executable": "/tmp/t28-target/debug/aiperf",
        });
        normalize_volatile(&mut value);
        assert_eq!(
            value,
            serde_json::json!({
                "artifact_dir": "<workspace>/crates/aiperf/artifacts/out",
                "dataset": "<cwd>/artifacts/data.json",
                "cache": "<cache>/aiperf/datasets-rust/entry",
                "executable": "<path>/aiperf",
            })
        );
    }

    /// Authored absolute paths must normalize identically regardless of the
    /// process temp directory. `/tmp/media` and `/tmp/artifacts` are authored
    /// values (the `content_server_dir` and `artifact_dir` fixtures), not
    /// generated scratch, so they keep their stable suffix on every TMPDIR.
    #[test]
    fn authored_temp_paths_do_not_depend_on_tmpdir() {
        let authored = serde_json::json!({
            "artifact_dir": "/tmp/artifacts",
            "content_dir": "/tmp/media",
        });
        for temp_dir in [
            "/tmp".to_owned(),
            "/var/folders/9x/abcd/T".to_owned(), // macOS per-user TMPDIR
            "C:/Users/runner/AppData/Local/Temp".to_owned(),
        ] {
            let mut value = authored.clone();
            normalize_volatile_with_temp(&mut value, &temp_dir);
            assert_eq!(
                value,
                serde_json::json!({
                    "artifact_dir": "<path>/artifacts",
                    "content_dir": "<path>/media",
                }),
                "authored paths must not vary with TMPDIR {temp_dir:?}"
            );
        }
    }

    /// Only a genuine `tempfile` scratch component (`.tmp` plus six random
    /// alphanumerics) directly under the temp directory is masked. An
    /// authored directory whose name merely resembles scratch, or a scratch
    /// component nested deeper, is preserved deterministically (collapsed to
    /// its basename, like every other non-anchored absolute path).
    #[test]
    fn scratch_components_are_masked_but_authored_paths_are_not() {
        let mut value = serde_json::json!({
            "generated": "/tmp/.tmpAb3xY9/config.yaml",
            "authored_like_scratch": "/tmp/.tmp/keep/me",
            "authored_deep": "/tmp/someuser/.tmpAb3xY9/data.json",
        });
        normalize_volatile_with_temp(&mut value, "/tmp");
        assert_eq!(
            value,
            serde_json::json!({
                "generated": "<tmp>/config.yaml",
                "authored_like_scratch": "<path>/me",
                "authored_deep": "<path>/data.json",
            })
        );
    }

    /// Windows absolute paths (drive letters and UNC shares) and backslash
    /// separators normalize to the same platform-independent tokens as their
    /// POSIX spellings, so a Windows checkout records the same digest.
    #[test]
    fn platform_absolute_paths_normalize_deterministically() {
        let mut value = serde_json::json!({
            "drive_checkout": "C:\\src\\crates\\aiperf\\artifacts\\out",
            "unc_checkout": "\\\\host\\share\\crates\\aiperf\\artifacts\\out",
            "drive_cache": "C:\\Users\\runner\\.cache\\aiperf\\entry",
            "drive_media": "C:\\Users\\runner\\media",
        });
        normalize_volatile_with_temp(&mut value, "C:/Users/runner/AppData/Local/Temp");
        assert_eq!(
            value,
            serde_json::json!({
                "drive_checkout": "<workspace>/crates/aiperf/artifacts/out",
                "unc_checkout": "<workspace>/crates/aiperf/artifacts/out",
                "drive_cache": "<cache>/aiperf/entry",
                "drive_media": "<path>/media",
            })
        );
    }

    impl CanonicalOptionHarness for ProfileHarness {
        fn compile_cli(&self, harness: &'static str, argv: &[&str]) -> Result<Value> {
            let outcome = self.compile_cli_unrecorded(harness, argv);
            record_cli(harness, argv, &outcome);
            outcome
        }

        fn compile_yaml(&self, harness: &'static str, body: &str, argv: &[&str]) -> Result<Value> {
            self.compile_yaml_unrecorded(harness, body, argv)
        }

        fn compile_environment_yaml(
            &self,
            harness: YamlHarness,
            body: &str,
            argv: &[&str],
            name: &str,
            value: Option<&str>,
        ) -> Result<Value> {
            support::compile_environment_yaml(harness, body, argv, name, value)
        }

        fn compile_sweep_yaml(
            &self,
            harness: YamlHarness,
            body: &str,
            argv: &[&str],
            path: &str,
            sample: &str,
        ) -> Result<Value> {
            support::compile_sweep_yaml(harness, body, argv, path, sample)
        }

        #[allow(clippy::too_many_arguments)]
        fn compile_environment_sweep_yaml(
            &self,
            harness: YamlHarness,
            body: &str,
            argv: &[&str],
            name: &str,
            value: Option<&str>,
            path: &str,
            sample: &str,
        ) -> Result<Value> {
            support::compile_environment_sweep_yaml(harness, body, argv, name, value, path, sample)
        }

        fn assert_generated_provenance(&self, document: &Value, path: &str, expected: bool) {
            support::assert_generated_provenance(document, path, expected);
        }
    }

    impl ProfileHarness {
        fn compile_cli_unrecorded(&self, harness: &'static str, argv: &[&str]) -> Result<Value> {
            match harness {
                "compile_cli" => support::compile_cli(argv),
                "compile_accuracy_cli" => support::compile_accuracy_cli(argv),
                "compile_benchmark_cli" => support::compile_benchmark_cli(argv),
                "compile_mlflow_cli" => support::compile_mlflow_cli(argv),
                "compile_multi_run_cli" => support::compile_multi_run_cli(argv),
                "compile_otel_cli" => support::compile_otel_cli(argv),
                "compile_wandb_cli" => support::compile_wandb_cli(argv),
                other => panic!("no CLI harness named `{other}`"),
            }
        }

        fn compile_yaml_unrecorded(
            &self,
            harness: &'static str,
            body: &str,
            argv: &[&str],
        ) -> Result<Value> {
            match harness {
                "compile_yaml" => support::compile_yaml(body, argv),
                "compile_accuracy_yaml" => support::compile_accuracy_yaml(body, argv),
                "compile_artifacts_yaml" => support::compile_artifacts_yaml(body, argv),
                "compile_benchmark_yaml" => support::compile_benchmark_yaml(body, argv),
                "compile_content_server_yaml" => support::compile_content_server_yaml(body, argv),
                "compile_metrics_yaml" => support::compile_metrics_yaml(body, argv),
                "compile_mlflow_document" => support::compile_mlflow_document(body, argv),
                "compile_mlflow_yaml" => support::compile_mlflow_yaml(body, argv),
                "compile_multi_run_yaml" => support::compile_multi_run_yaml(body, argv),
                "compile_otel_document" => support::compile_otel_document(body, argv),
                "compile_otel_yaml" => support::compile_otel_yaml(body, argv),
                "compile_root_yaml" => support::compile_root_yaml(body, argv),
                "compile_runtime_yaml" => support::compile_runtime_yaml(body, argv),
                "compile_server_metrics_yaml" => support::compile_server_metrics_yaml(body, argv),
                "compile_wandb_document" => support::compile_wandb_document(body, argv),
                "compile_wandb_yaml" => support::compile_wandb_yaml(body, argv),
                other => panic!("no YAML harness named `{other}`"),
            }
        }
    }

    static HARNESS: ProfileHarness = ProfileHarness;

    /// Run every generated case of `owner`, failing with the full list of
    /// failing case names (each failure's panic message is printed as it
    /// happens).
    fn run_owner(owner: &str) {
        install(&HARNESS);
        let (_, cases) = owner_cases()
            .into_iter()
            .find(|(declared, _)| *declared == owner)
            .unwrap_or_else(|| panic!("no generated cases for owner `{owner}`"));
        assert!(!cases.is_empty(), "owner `{owner}` generated no cases");
        let total = cases.len();
        let failures: Vec<&str> = cases
            .into_iter()
            .filter(|case| std::panic::catch_unwind(case.run).is_err())
            .map(|case| case.name)
            .collect();
        assert!(
            failures.is_empty(),
            "{} of {total} generated `{owner}` cases failed: {failures:#?}",
            failures.len()
        );
    }

    /// Every CLI sample a generated case compiles (every declaration's
    /// `cli_valid` and `cli_invalid` samples) resolves to the same run, or
    /// the same refusal, as the committed golden recorded from the clap
    /// derive build. A deliberate change re-blesses with
    /// `AIPERF_REGENERATE_CLI_SURFACE_GOLDENS=1`.
    #[test]
    fn every_descriptor_sample_parses_identically() {
        // The generated cases include `env(...)` declarations, so this runs
        // `compile_profile_argv` and sets every env-backed option in-process —
        // including AIPERF_RANDOM_SEED — while the `show_env_*` tests in
        // `config.rs` read the same layer without a lock. Run alone, like the
        // per-owner tests.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::every_descriptor_sample_parses_identically"
            ),
            &[],
        ) {
            return;
        }
        install(&HARNESS);
        RECORDED_CLI.with(|recorded| *recorded.borrow_mut() = Some(Vec::new()));
        let mut lines = Vec::new();
        for (_, cases) in owner_cases() {
            for case in cases {
                RECORDED_CLI.with(|recorded| *recorded.borrow_mut() = Some(Vec::new()));
                let passed = std::panic::catch_unwind(case.run).is_ok();
                let compiles = RECORDED_CLI
                    .with(|recorded| recorded.borrow_mut().take())
                    .unwrap_or_default();
                for compile in compiles {
                    lines.push(format!(
                        "{} [{}] {compile}",
                        case.name,
                        if passed { "pass" } else { "FAIL" }
                    ));
                }
            }
        }
        let rendered = lines.join("\n") + "\n";
        let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/goldens/cli_surface/descriptor_samples.txt");
        if std::env::var_os("AIPERF_REGENERATE_CLI_SURFACE_GOLDENS").as_deref()
            == Some(std::ffi::OsStr::new("1"))
        {
            std::fs::write(&golden, &rendered).expect("write the descriptor-sample golden");
            return;
        }
        let committed =
            std::fs::read_to_string(&golden).expect("read the descriptor-sample golden");
        let drifted: Vec<(&str, &str)> = committed
            .lines()
            .zip(rendered.lines())
            .filter(|(golden, rendered)| golden != rendered)
            .collect();
        assert!(
            drifted.is_empty() && committed.lines().count() == rendered.lines().count(),
            "descriptor samples parse differently from the committed golden \
             ({} vs {} lines); first differences: {:#?}",
            committed.lines().count(),
            rendered.lines().count(),
            drifted.iter().take(10).collect::<Vec<_>>()
        );
    }

    macro_rules! owner_tests {
        ($($owner:ident),* $(,)?) => {
            $(
                #[test]
                fn $owner() {
                    // `run_owner` sets every env-backed option through
                    // `set_var`, including `AIPERF_RANDOM_SEED`, and the
                    // Config-v2 env layer outranks YAML. In-process that races
                    // any unlocked `compile_profile_argv` / `show_env` reader in
                    // this binary, so run alone.
                    if aiperf_test_support::isolation::ran_in_child(
                        concat!(module_path!(), "::", stringify!($owner)),
                        &[],
                    ) {
                        return;
                    }
                    run_owner(stringify!($owner));
                }
            )*

            /// Every owner block that declares `generated_cases;` in the
            /// `aiperf_workloads::resolve::options` source is listed by [`owner_cases`] with its
            /// own cases, and every listed owner has a test here, so a new
            /// `generated_cases;` owner cannot go unrun.
            #[test]
            fn every_generated_owner_runs() {
                let listed = owner_cases();
                for (owner, cases) in &listed {
                    let prefix = format!("{owner}::");
                    for case in cases {
                        assert!(
                            case.name.starts_with(&prefix),
                            "owner_cases() lists `{}` under `{owner}`",
                            case.name
                        );
                    }
                }
                let mut listed: Vec<&str> = listed.into_iter().map(|(owner, _)| owner).collect();
                assert_eq!(listed, [$(stringify!($owner)),*]);
                listed.sort_unstable();
                assert_eq!(
                    listed,
                    declared_generated_owners(),
                    "the `generated_cases;` owners declared in aiperf_workloads::resolve::options \
                     must match owner_cases()"
                );
            }
        };
    }

    owner_tests!(
        accuracy,
        artifacts,
        benchmark,
        content_server,
        endpoint,
        metrics,
        mlflow,
        multi_run,
        otel,
        root,
        runtime,
        server_metrics,
        wandb,
    );
}
