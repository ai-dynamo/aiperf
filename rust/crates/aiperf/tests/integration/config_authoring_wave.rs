// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Config-v2 authoring acceptance fixtures.

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::path::PathBuf;
use std::process::Command;

fn config(args: &[&str]) -> std::process::Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("config")
    .args(args)
    .output()
    .expect("run native config command")
}

/// A boolean-valued sweep coordinate must render its label and artifact
/// directory with the oracle's Python `str()` spelling (`True`/`False`), not
/// the JSON `true`/`false` spelling. The label is the `{label}` input of the
/// `{root}:variation:{label}:trial:{trial}` seed material, so the spelling is
/// load-bearing for determinism, not cosmetic.
#[test]
fn config_expand_renders_boolean_coordinates_with_the_oracle_spelling() {
    let directory = tempfile::tempdir().expect("create boolean sweep fixture");
    let path = directory.path().join("bool_sweep.yaml");
    fs::write(
        &path,
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: mock-model\n\
         \x20 endpoint: {url: \"http://127.0.0.1:8000\", streaming: true}\n\
         \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
         \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n\
         sweep:\n\
         \x20 type: grid\n\
         \x20 parameters:\n\
         \x20   endpoint.streaming: [true, false]\n",
    )
    .expect("write boolean sweep config");
    let output = config(&["expand", &path.to_string_lossy()]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let listing = String::from_utf8_lossy(&output.stdout);
    assert!(
        listing.contains("endpoint.streaming=True") && listing.contains("endpoint.streaming=False"),
        "the label must use the oracle's Python bool spelling: {listing}"
    );
    assert!(
        listing.contains("streaming_True") && listing.contains("streaming_False"),
        "the directory must use the oracle's Python bool spelling: {listing}"
    );
    assert!(
        !listing.contains("streaming_true") && !listing.contains("streaming_false"),
        "the JSON bool spelling must not reach the preview: {listing}"
    );
}

#[cfg(unix)]
fn installed_qmc_test_binary(rows: &[Vec<f64>]) -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().expect("create installed QMC fixture");
    let binary = directory.path().join("aiperf");
    crate::common::copy_executable(
        crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")),
        &binary,
    );
    let helper = directory.path().join("qmc_test_helper.py");
    let rows_json = serde_json::to_string(rows).expect("encode QMC rows");
    let digest = aiperf_core::planner_protocol::qmc::digest_rows(rows);
    fs::write(
        &helper,
        format!(
            "import json, sys\nrequest = json.loads(sys.stdin.readline())\nrows = {rows_json}\nresponses = [\n    {{\"protocol_version\": 1, \"op\": \"ready\", \"request_id\": request[\"request_id\"], \"build_identity\": \"test-helper\", \"dependencies\": {{\"numpy\": \"test\", \"scipy\": \"test\"}}}},\n    {{\"protocol_version\": 1, \"op\": \"rows\", \"request_id\": request[\"request_id\"], \"offset\": 0, \"count\": len(rows), \"dimension_offset\": 0, \"width\": len(rows[0]), \"rows\": rows}},\n    {{\"protocol_version\": 1, \"op\": \"complete\", \"request_id\": request[\"request_id\"], \"count\": len(rows), \"digest\": \"{digest}\", \"mode\": \"random_base2\"}},\n]\nfor response in responses:\n    print(json.dumps(response), flush=True)\n"
        ),
    )
    .expect("write QMC protocol helper");
    let python = directory.path().join("python");
    let wrapper_source = directory.path().join("python.source");
    fs::write(
        &wrapper_source,
        format!("#!/bin/sh\nexec /usr/bin/python3 '{}'\n", helper.display()),
    )
    .expect("write sibling Python wrapper source");
    crate::common::copy_executable(&wrapper_source, &python);
    fs::set_permissions(&python, fs::Permissions::from_mode(0o755))
        .expect("make sibling Python wrapper executable");
    (directory, binary)
}

#[cfg(unix)]
#[test]
fn installed_qmc_helper_matches_scipy_1_18_1_vectors() {
    use aiperf_core::planner_protocol::qmc::{QmcGenerationMode, QmcOptimization, QmcSampler};
    use aiperf_workloads::resolve::planner::{QmcMaterializationRequest, materialize_qmc};

    let Some(python) = std::env::var_os("AIPERF_QMC_SCIPY_PYTHON") else {
        eprintln!("AIPERF_QMC_SCIPY_PYTHON is not set; skipping installed-helper parity fixture");
        return;
    };
    let python = PathBuf::from(python);
    assert!(python.is_file(), "configured SciPy Python does not exist");
    let executable = std::env::current_exe().expect("resolve integration-test executable");
    let sibling = executable
        .parent()
        .expect("integration-test executable parent")
        .join("python");
    assert!(
        !sibling.exists(),
        "refuse to replace an existing sibling Python at {}",
        sibling.display()
    );
    fs::write(
        &sibling,
        format!("#!/bin/sh\nexec \"{}\" \"$@\"\n", python.display()),
    )
    .expect("install sibling SciPy Python wrapper for integration fixture");
    fs::set_permissions(&sibling, fs::Permissions::from_mode(0o755))
        .expect("make sibling SciPy Python wrapper executable");
    struct SiblingGuard(PathBuf);
    impl Drop for SiblingGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _guard = SiblingGuard(sibling);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("create QMC integration runtime");
    let materialize = |request| {
        runtime
            .block_on(materialize_qmc(request))
            .expect("materialize through installed SciPy helper")
    };
    let assert_bits = |actual: &[Vec<f64>], expected: &[[f64; 2]]| {
        assert_eq!(actual.len(), expected.len());
        for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual.len(), 2);
            for column in 0..2 {
                assert_eq!(
                    actual[column].to_bits(),
                    expected[column].to_bits(),
                    "row {row}, column {column}"
                );
            }
        }
    };

    let sobol_expected = [
        [0.5792599907144904, 0.7402846803888679],
        [0.04158296622335911, 0.0006920695304870605],
        [0.478844853118062, 0.7752583613619208],
        [0.8924996918067336, 0.4837839603424072],
    ];
    let sobol = materialize(QmcMaterializationRequest {
        sampler: QmcSampler::Sobol,
        samples: 4,
        dimensions: 2,
        seed: Some("7".to_owned()),
        scramble: true,
        optimization: None,
    });
    assert_eq!(sobol.mode, QmcGenerationMode::RandomBase2);
    assert_bits(&sobol.rows, &sobol_expected);

    let sobol_three = materialize(QmcMaterializationRequest {
        sampler: QmcSampler::Sobol,
        samples: 3,
        dimensions: 2,
        seed: Some("7".to_owned()),
        scramble: true,
        optimization: None,
    });
    assert_eq!(sobol_three.mode, QmcGenerationMode::Random);
    assert_bits(&sobol_three.rows, &sobol_expected[..3]);

    let lhs_expected = [
        [0.9299368673784566, 0.012355109197216052],
        [0.7876883353502864, 0.6566585659795788],
        [0.281576090281148, 0.7136357903546539],
        [0.36983906970530284, 0.4102166939867345],
        [0.11472243036269658, 0.8472750451018084],
        [0.5119874147467237, 0.2605798373823065],
    ];
    let lhs = materialize(QmcMaterializationRequest {
        sampler: QmcSampler::LatinHypercube,
        samples: 6,
        dimensions: 2,
        seed: Some("19".to_owned()),
        scramble: true,
        optimization: None,
    });
    assert_bits(&lhs.rows, &lhs_expected);

    let random_cd_expected = [
        [0.5119874147467237, 0.6566585659795788],
        [0.7876883353502864, 0.2605798373823065],
        [0.36983906970530284, 0.012355109197216052],
        [0.9299368673784566, 0.7136357903546539],
        [0.11472243036269658, 0.4102166939867345],
        [0.281576090281148, 0.8472750451018084],
    ];
    let random_cd = materialize(QmcMaterializationRequest {
        sampler: QmcSampler::LatinHypercube,
        samples: 6,
        dimensions: 2,
        seed: Some("19".to_owned()),
        scramble: true,
        optimization: Some(QmcOptimization::RandomCd),
    });
    assert_bits(&random_cd.rows, &random_cd_expected);

    let lloyd_expected = [
        [0.6825610585686706, 0.6816771061777461],
        [0.6622825760123873, 0.7179992979381367],
        [0.6395139291501366, 0.705210195208215],
        [0.6825825588594746, 0.6576768157913349],
        [0.6410383280625336, 0.7318227467135342],
        [0.6597913998130416, 0.6688900579580763],
    ];
    let lloyd = materialize(QmcMaterializationRequest {
        sampler: QmcSampler::LatinHypercube,
        samples: 6,
        dimensions: 2,
        seed: Some("19".to_owned()),
        scramble: true,
        optimization: Some(QmcOptimization::Lloyd),
    });
    assert_bits(&lloyd.rows, &lloyd_expected);

    let unseeded = materialize(QmcMaterializationRequest {
        sampler: QmcSampler::Sobol,
        samples: 2,
        dimensions: 2,
        seed: None,
        scramble: true,
        optimization: None,
    });
    assert_eq!(unseeded.rows.len(), 2);
    assert!(
        unseeded
            .rows
            .iter()
            .flatten()
            .all(|value| value.is_finite() && (0.0..1.0).contains(value))
    );
}

#[test]
fn config_init_lists_and_searches_templates_deterministically() {
    let first = config(&["init", "--list"]);
    let second = config(&["init", "--list"]);
    assert_eq!(first.status.code(), Some(0));
    assert_eq!(first.stdout, second.stdout);
    assert!(first.stderr.is_empty());

    let listing = String::from_utf8(first.stdout).expect("template listing is UTF-8");
    assert!(listing.contains("Getting Started"));
    assert!(listing.contains("minimal"));
    assert!(listing.contains("warmup_profiling"));
    assert!(listing.contains("Use 'aiperf config init --template <name>'"));

    let category = config(&["init", "--list", "--category", "multimodal"]);
    assert_eq!(category.status.code(), Some(0));
    let category = String::from_utf8(category.stdout).expect("category listing is UTF-8");
    assert!(category.contains("audio_multimodal"));
    assert!(!category.contains("minimal"));

    let missing_category = config(&["init", "--list", "--category", "absent"]);
    assert_eq!(missing_category.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(missing_category.stdout).unwrap(),
        "No templates in category 'absent'.\n"
    );

    let search = config(&["init", "--search", "sweep"]);
    assert_eq!(search.status.code(), Some(0));
    let search = String::from_utf8(search.stdout).expect("template search is UTF-8");
    assert!(search.contains("scenario_workload_profiles"));
    assert!(search.contains("sweep_distributions"));
    assert!(!search.contains("audio_multimodal"));
}

#[test]
fn config_search_does_not_match_across_csv_metadata_items() {
    let output = config(&["init", "--search", "o, s"]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "No templates match 'o, s'.\n\
         Run 'aiperf config init --list' to see all templates.\n"
    );
    let output = config(&["init", "--search", "speech"]);
    assert_eq!(output.status.code(), Some(0));
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("audio_multimodal")
    );
}

#[test]
fn config_search_matches_an_individual_tag() {
    // `load-balancing` appears only in `multi_url_load_balancing.yaml`'s
    // `# tags:` line — no name, title, description or category contains it —
    // so this pins the positive half of per-item metadata matching. Deleting
    // the metadata arm turns the query into "No templates match", which the
    // `speech` query a few lines up cannot detect: `speech` also occurs in
    // `audio_multimodal`'s title.
    let output = config(&["init", "--search", "load-balancing"]);
    assert_eq!(output.status.code(), Some(0));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("multi_url_load_balancing"), "{text}");
    assert!(!text.contains("No templates match"), "{text}");
}

#[test]
fn config_search_no_match_preserves_authored_query_case() {
    let output = config(&["init", "--search", "ZZZ-no-such-template"]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "No templates match 'ZZZ-no-such-template'.\n\
         Run 'aiperf config init --list' to see all templates.\n"
    );
}

#[test]
fn config_search_renders_category_then_name_relevance_order() {
    for verbose in [false, true] {
        let mut args = vec!["init", "--search", "load"];
        if verbose {
            args.push("--verbose");
        }
        let output = config(&args);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        let names: Vec<_> = text
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .collect();
        let position = |name| names.iter().position(|item| *item == name).unwrap();
        assert!(
            position("multi_url_load_balancing") < position("fixed_schedule"),
            "within-category name relevance was lost: {text}"
        );
        assert!(
            position("fixed_schedule") < position("scenario_workload_profiles"),
            "a later category's name match must not jump the group: {text}"
        );
        assert_eq!(
            text.lines().filter(|line| *line == "Load Testing").count(),
            1
        );
    }
}

#[test]
fn config_init_applies_overrides_and_overwrites_existing_output() {
    let directory = tempfile::tempdir().expect("create config-init fixture");
    let output = directory.path().join("nested").join("benchmark.yaml");
    let output_text = output.to_string_lossy();

    let created = config(&[
        "init",
        "--template",
        "minimal",
        "--model",
        "org/model",
        "--url",
        "http://server.example.test:9000",
        "--output",
        &output_text,
    ]);
    assert_eq!(
        created.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&created.stderr)
    );
    let yaml = fs::read_to_string(&output).expect("read initialized config");
    assert!(!yaml.starts_with("# SPDX-"));
    let template = include_str!("../../templates/minimal.yaml");
    let template_without_spdx = template
        .lines()
        .skip_while(|line| line.starts_with("# SPDX-"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        yaml.matches('#').count(),
        template_without_spdx.matches('#').count(),
        "overrides must preserve all non-SPDX template comments"
    );
    assert!(yaml.contains("schemaVersion: \"2.0\""));
    assert!(yaml.contains("# \"model:\" is shorthand"));
    assert!(
        yaml.contains(
            "url: http://server.example.test:9000 # Path auto-detected from endpoint type"
        ),
        "override must retain the endpoint's inline comment"
    );
    let document: serde_json::Value = serde_yaml::from_str(&yaml).expect("parse initialized YAML");
    assert_eq!(document["benchmark"]["model"], "org/model");
    assert_eq!(
        document["benchmark"]["endpoint"]["url"],
        "http://server.example.test:9000"
    );

    // `config init -o` overwrites an existing destination in place,
    // matching the oracle's `output.write_text(content)`; it must
    // not refuse with create_new semantics.
    let overwritten = config(&[
        "init",
        "--template",
        "latency_test",
        "--output",
        &output_text,
    ]);
    assert_eq!(
        overwritten.status.code(),
        Some(0),
        "config init -o must overwrite an existing file; stderr: {}",
        String::from_utf8_lossy(&overwritten.stderr)
    );
    let replaced = fs::read_to_string(&output).expect("re-read overwritten config");
    assert_ne!(replaced, yaml, "overwrite must replace the original bytes");
    let document: serde_json::Value =
        serde_yaml::from_str(&replaced).expect("parse overwritten YAML");
    assert_eq!(document["schemaVersion"], "2.0");
}

#[test]
fn config_init_ignores_category_outside_list_mode() {
    // The oracle reads --category only inside its --list handler, so
    // template and search modes ignore it (probed: exit 0 on the oracle), and
    // the native must not require --list for it. The --model/--url/--output
    // guard is parity (both engines exit 2 without --template).
    let with_template = config(&["init", "-t", "minimal", "--category", "foo"]);
    assert_eq!(
        with_template.status.code(),
        Some(0),
        "template mode must ignore --category; stderr: {}",
        String::from_utf8_lossy(&with_template.stderr)
    );
    let with_search = config(&["init", "--search", "minimal", "--category", "foo"]);
    assert_eq!(
        with_search.status.code(),
        Some(0),
        "search mode must ignore --category; stderr: {}",
        String::from_utf8_lossy(&with_search.stderr)
    );
}

#[test]
fn config_init_ramping_template_roundtrips_through_validate() {
    let directory = tempfile::tempdir().expect("create ramping roundtrip fixture");
    let path = directory.path().join("ramping.yaml");
    let path_text = path.to_string_lossy().into_owned();
    let initialized = config(&["init", "-t", "ramping", "-o", &path_text]);
    assert_eq!(initialized.status.code(), Some(0), "{initialized:?}");
    let validated = config(&["validate", &path_text]);
    assert_eq!(validated.status.code(), Some(0), "{validated:?}");
    assert!(String::from_utf8_lossy(&validated.stdout).contains("Configuration valid"));
    // Assert on the authored template too: a removed target must not silently
    // pass by dropping the ramp during template decoding.
    let authored = fs::read_to_string(&path).expect("read instantiated ramping template");
    assert!(authored.contains("prefillConcurrency: 100"));
    assert!(authored.contains("prefillRamp: 30s"));
}

#[test]
fn config_init_trace_replay_template_roundtrips_through_validate() {
    // The trace_replay template must carry gracePeriod together with duration
    // (grace-requires-duration, enforced by both engines). It matches the
    // oracle's duration: 600 and concurrency: 200.
    let directory = tempfile::tempdir().expect("create trace_replay roundtrip fixture");
    let output = directory.path().join("trace_replay.yaml");
    let output_text = output.to_string_lossy().to_string();
    let initialized = config(&["init", "-t", "trace_replay", "-o", &output_text]);
    assert_eq!(
        initialized.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&initialized.stderr)
    );
    // The template references ./data/production_trace.jsonl; the documented
    // flow copies the bundled sample next to the instantiated config
    // (templates/data/). Dataset paths resolve against the process cwd on
    // both engines (the oracle's `ds.path.resolve()`), so validation
    // runs with the fixture as cwd, with the sample laid down in ./data/.
    let data_dir = directory.path().join("data");
    fs::create_dir_all(&data_dir).expect("create data dir");
    fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("templates/data/production_trace.jsonl"),
        data_dir.join("production_trace.jsonl"),
    )
    .expect("copy bundled sample trace");
    let validated = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", "trace_replay.yaml"])
    .current_dir(directory.path())
    .output()
    .expect("run aiperf config validate from the fixture cwd");
    assert_eq!(
        validated.status.code(),
        Some(0),
        "shipped trace_replay template must validate; stdout: {} stderr: {}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
    assert!(
        String::from_utf8_lossy(&validated.stdout).contains("Configuration valid"),
        "stdout: {}",
        String::from_utf8_lossy(&validated.stdout)
    );
}

/// The bundled sample trace must survive the loader its own templates select.
///
/// `config validate` never reads a dataset. Drive dataset preparation both with
/// the template's structural synthesis and without it, so a rewrite cannot hide
/// invalid authored hash geometry. This covers the raw loader shared with the
/// offline template, not execution of the offline simulator itself.
#[test]
fn shipped_trace_replay_sample_loads_through_the_dataset_loader() {
    let directory = tempfile::tempdir().expect("create trace_replay sample fixture");
    let output_path = directory.path().join("trace_replay.yaml");
    let output_text = output_path.to_string_lossy().to_string();
    let initialized = config(&["init", "-t", "trace_replay", "-o", &output_text]);
    assert_eq!(
        initialized.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&initialized.stderr)
    );
    let data_dir = directory.path().join("data");
    fs::create_dir_all(&data_dir).expect("create data dir");
    fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("templates/data/production_trace.jsonl"),
        data_dir.join("production_trace.jsonl"),
    )
    .expect("copy bundled sample trace");
    let sample_path = data_dir.join("production_trace.jsonl");
    let sample = fs::read_to_string(&sample_path).expect("read bundled sample");
    let rows: Vec<serde_json::Value> = sample
        .lines()
        .map(|line| serde_json::from_str(line).expect("parse trace row"))
        .collect();
    assert_eq!(rows.len(), 10, "pin the shipped sample's request count");
    let hashed_rows: Vec<_> = rows
        .iter()
        .filter_map(|row| {
            row.get("hash_ids")
                .map(|ids| (row["input_length"].clone(), ids.clone()))
        })
        .collect();
    assert_eq!(
        hashed_rows,
        vec![
            (serde_json::json!(1024), serde_json::json!([1, 2])),
            (serde_json::json!(768), serde_json::json!([1, 3])),
            (serde_json::json!(1536), serde_json::json!([1, 2, 4])),
            (serde_json::json!(2048), serde_json::json!([1, 2, 4, 5])),
        ],
        "pin the authored hash geometry, not only exit status"
    );

    let yaml = fs::read_to_string(&output_path).expect("read initialized template");
    let mut raw: serde_json::Value = serde_yaml::from_str(&yaml).expect("parse template");
    raw["benchmark"]["dataset"]
        .as_object_mut()
        .expect("dataset mapping")
        .remove("synthesis");
    raw["benchmark"]["artifacts"]["dir"] = serde_json::json!("./artifacts/raw_trace");
    fs::write(
        directory.path().join("raw_trace.yaml"),
        serde_yaml::to_string(&raw).expect("serialize raw loader config"),
    )
    .expect("write raw loader config");

    let prepare = |config_path: &str| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--config",
            config_path,
            "--tokenizer",
            "builtin",
            "--dry-run",
        ])
        .current_dir(directory.path())
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .output()
        .expect("run aiperf profile --dry-run over the shipped sample")
    };
    for config_path in ["trace_replay.yaml", "raw_trace.yaml"] {
        let prepared = prepare(config_path);
        assert_eq!(
            prepared.status.code(),
            Some(0),
            "bundled sample must load with {config_path}; stdout: {} stderr: {}",
            String::from_utf8_lossy(&prepared.stdout),
            String::from_utf8_lossy(&prepared.stderr)
        );
    }

    // This non-shared id is discarded by structural synthesis but must be
    // refused by the raw loader: two ids at 512 tokens leave a zero-size tail.
    fs::write(
        &sample_path,
        format!("{sample}{{\"timestamp\": 1600, \"input_length\": 512, \"output_length\": 128, \"hash_ids\": [1, 7]}}\n"),
    )
    .expect("append invalid raw geometry control");
    let refused = prepare("raw_trace.yaml");
    assert!(
        !refused.status.success(),
        "raw loader must validate authored ids"
    );
    // `profile` writes its log lines on stdout in the oracle's console format,
    // so the terminal
    // diagnostic is guaranteed there. stderr holds only the pre-handoff echo,
    // and only while that bootstrap window is still open, so it is not the
    // stream to pin.
    let reported = String::from_utf8_lossy(&refused.stdout);
    assert!(
        reported.contains("final hash block size"),
        "the raw loader must refuse the authored ids: stdout: {reported}\nstderr: {}",
        String::from_utf8_lossy(&refused.stderr)
    );
}

#[test]
fn config_init_speed_bench_per_request_template_roundtrips_through_validate() {
    // The native catalog must ship the oracle's
    // speed_bench_per_request template.
    let directory = tempfile::tempdir().expect("create speed_bench roundtrip fixture");
    let output = directory.path().join("speed_bench_per_request.yaml");
    let output_text = output.to_string_lossy().to_string();
    let initialized = config(&["init", "-t", "speed_bench_per_request", "-o", &output_text]);
    assert_eq!(
        initialized.status.code(),
        Some(0),
        "speed_bench_per_request must be a known template; stderr: {}",
        String::from_utf8_lossy(&initialized.stderr)
    );
    let validated = config(&["validate", &output_text]);
    assert_eq!(
        validated.status.code(),
        Some(0),
        "shipped speed_bench_per_request template must validate; stdout: {} stderr: {}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
}

#[test]
fn config_init_sweep_distributions_template_validates_and_expands() {
    // The oracle's own sweep_distributions.yaml fails the oracle's
    // validator (singular dataset: base + plural datasets.default sweep path
    // merge into both keys, which BenchmarkConfig refuses) — an
    // oracle defect. The native ships the plural-datasets shape, which expands
    // identically on the native (probed: same 9 variations) and validates on
    // the oracle (probed). Guards that shape.
    let directory = tempfile::tempdir().expect("create sweep_distributions roundtrip fixture");
    let output = directory.path().join("sweep_distributions.yaml");
    let output_text = output.to_string_lossy().to_string();
    let initialized = config(&["init", "-t", "sweep_distributions", "-o", &output_text]);
    assert_eq!(
        initialized.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&initialized.stderr)
    );
    let validated = config(&["validate", &output_text]);
    assert_eq!(
        validated.status.code(),
        Some(0),
        "sweep_distributions must validate; stdout: {} stderr: {}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
    let expanded = config(&["expand", &output_text]);
    assert_eq!(
        expanded.status.code(),
        Some(0),
        "sweep_distributions must expand; stderr: {}",
        String::from_utf8_lossy(&expanded.stderr)
    );
    let listing = String::from_utf8_lossy(&expanded.stdout);
    assert!(listing.contains("9 variations"), "{listing}");
    assert!(
        listing.contains("datasets.default.prompts.isl=128"),
        "{listing}"
    );
    assert!(
        listing.contains("datasets.default.prompts.isl=2048"),
        "{listing}"
    );
}

#[test]
fn config_init_stdout_is_stable_and_unknown_templates_fail() {
    let first = config(&["init", "--template", "minimal"]);
    let second = config(&["init", "--template", "minimal"]);
    assert_eq!(first.status.code(), Some(0));
    assert_eq!(first.stdout, second.stdout);
    assert!(!first.stdout.starts_with(b"# SPDX-"));

    let unknown = config(&["init", "--template", "not-a-template"]);
    // An unknown template name is a registry-lookup (content-level)
    // failure, not argv syntax — exit 1 per the oracle and the policy's
    // content clause.
    assert_eq!(
        unknown.status.code(),
        Some(1),
        "unknown template must exit 1; stderr: {}",
        String::from_utf8_lossy(&unknown.stderr)
    );
    assert!(
        String::from_utf8_lossy(&unknown.stderr).contains("unknown template"),
        "stderr: {}",
        String::from_utf8_lossy(&unknown.stderr)
    );
}

/// The oracle emits a `yaml-language-server` schema line at the
/// top of every generated config (template line 3, e.g. oracle
/// `config/templates/minimal.yaml:3`, retained as the first line by its
/// `strip_spdx_header`) so editors resolve the Config-v2 schema; the native
/// templates carry the
/// native contract schema URL and
/// `config init` must keep it as the first line after SPDX stripping.
///
/// This hermetic test pins the directive's FORM — the raw-content URL as
/// the first emitted line. It does not prove schema resolution: that
/// depends on the contract being published to `ai-dynamo/aiperf` (tracked
/// upstream). The raw host is prescribed because the `/blob/` file-view
/// URL would keep serving HTML to the language server even after that
/// publication.
#[test]
fn config_init_emits_the_yaml_language_server_schema_line() {
    for template in ["minimal", "latency_test", "sweep_distributions"] {
        let generated = config(&["init", "--template", template]);
        assert_eq!(generated.status.code(), Some(0));
        let stdout = String::from_utf8(generated.stdout).expect("utf8 init output");
        assert!(
            stdout.starts_with(
                "# yaml-language-server: $schema=https://raw.githubusercontent.com/ai-dynamo/aiperf/main/rust/contracts/config/v2/aiperf-config.schema.json\n"
            ),
            "generated {template} config must open with the schema line; got:\n{stdout}"
        );
    }
}

#[test]
fn config_schema_closes_scenario_runs_and_sampling_choices() {
    let schema_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&fs::read(schema_path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");

    let scenario_run = &schema["$defs"]["ScenarioSweep"]["properties"]["runs"]["items"];
    assert_eq!(scenario_run["additionalProperties"], false);
    assert_eq!(
        scenario_run["properties"]
            .as_object()
            .expect("scenario run properties")
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>(),
        ["benchmark", "name", "values", "variables"]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
    );

    let choice_items =
        &schema["$defs"]["SamplingDimension"]["properties"]["choices"]["anyOf"][0]["items"];
    assert_eq!(
        choice_items["type"],
        serde_json::json!(["string", "number", "integer", "boolean", "null"])
    );

    for (phase_type, definition, full_pass) in [
        ("concurrency", "ConcurrencyPhase", true),
        ("constant", "ConstantPhase", true),
        ("fixed_schedule", "FixedSchedulePhase", true),
        ("gamma", "GammaPhase", true),
        ("poisson", "PoissonPhase", true),
        // The schema accepts all and the validator refuses user-centric runs.
        ("user_centric", "UserCentricPhase", true),
        // Native source-paced streams refuse full passes at execution.
        ("source_paced", "SourcePacedPhase", false),
    ] {
        let accepts_all = |value: &serde_json::Value| {
            value["properties"]["sessions"]["anyOf"]
                .as_array()
                .expect("session stop branches")
                .iter()
                .any(|branch| branch["const"] == "all")
        };
        let named_accepts = accepts_all(&schema["$defs"][definition]);
        assert_eq!(
            named_accepts, full_pass,
            "Config-v2 {definition} named sessions contract changed"
        );
        for surface in ["phases", "profiling", "warmup"] {
            let surface_schema = &schema["$defs"]["BenchmarkConfig"]["properties"][surface];
            let alternatives = if surface == "phases" {
                &surface_schema["oneOf"][1]["anyOf"]
            } else {
                &surface_schema["anyOf"]
            };
            let inline = alternatives
                .as_array()
                .expect("inline phase alternatives")
                .iter()
                .find(|candidate| candidate["properties"]["type"]["const"] == phase_type)
                .unwrap_or_else(|| panic!("missing {phase_type} in {surface}"));
            assert_eq!(
                accepts_all(inline),
                named_accepts,
                "Config-v2 {surface} {phase_type} must match {definition}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn config_validate_checks_qmc_cells_and_keeps_sampling_warnings() {
    for (lo, is_valid) in [(0, false), (1, true)] {
        let (_installed, binary) = installed_qmc_test_binary(&[vec![0.0], vec![0.5]]);
        let directory = tempfile::tempdir().expect("create QMC validation fixture");
        let path = directory.path().join("sampling.yaml");
        fs::write(
            &path,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: [{{name: profiling, type: gamma, rate: 1, requests: 1, smoothness: 1}}]\nsweep:\n  type: sobol\n  samples: 2\n  seed: 7\n  scramble: false\n  dimensions:\n    - {{path: smoothness, lo: {lo}, hi: 2}}\n"
            ),
        )
        .expect("write QMC validation config");
        let output = Command::new(binary)
            .args(["config", "validate", &path.to_string_lossy()])
            .current_dir(directory.path())
            .output()
            .expect("validate QMC cells");
        assert_eq!(output.status.success(), is_valid, "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("Sobol with scramble=False"), "{output:?}");
        if !is_valid {
            assert!(stderr.contains("smoothness"), "{output:?}");
        }
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).contains("Configuration valid:"),
            is_valid,
            "{output:?}"
        );
        assert!(!directory.path().join("artifacts").exists());
    }
}

#[cfg(unix)]
#[test]
fn kube_sweep_manifest_dry_run_preserves_sampling_controls() {
    let (_installed, binary) = installed_qmc_test_binary(&[vec![0.25], vec![0.75]]);
    let directory = tempfile::tempdir().expect("create kube sweep fixture");
    let path = directory.path().join("sampling.yaml");
    fs::write(
        &path,
        "schemaVersion: \"2.0\"\nvariables: {x: 0.0}\nbenchmark:\n  model: base\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: sobol\n  samples: 2\n  seed: 7\n  cooldownSeconds: 1.25\n  iterationOrder: independent\n  sameSeed: true\n  recipeName: authored-pareto\n  slaFilters:\n    - {metricTag: time_to_first_token, stat: p95, op: le, threshold: 100.0}\n  postProcess:\n    handler: pareto_sweep_export\n    params: {}\n    outputFilename: pareto_sweep.json\n  dimensions:\n    - {path: variables.x, lo: 0, hi: 1}\n",
    )
    .expect("write kube sweep config");

    // The manifest dry-run resolves the namespace from the ambient
    // kubeconfig (kube_client::resolve_benchmark_namespace), so the test must
    // not depend on the host's context carrying one: a namespaced stub
    // kubeconfig keeps it hermetic on any machine.
    let kubeconfig = directory.path().join("kubeconfig.yaml");
    fs::write(
        &kubeconfig,
        "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://127.0.0.1:9\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\ncurrent-context: stub\nusers:\n- name: stub\n  user: {}\n",
    )
    .expect("write namespaced stub kubeconfig");

    let output = Command::new(binary)
        .args([
            "kube",
            "sweep",
            "--manifest-dry-run",
            "--config",
            &path.to_string_lossy(),
            "--image",
            "registry.example.test/aiperf:test",
            // Previews resolve the namespace fail-closed.
            "--namespace",
            "bench-ns",
        ])
        .env("KUBECONFIG", &kubeconfig)
        .env_remove("KUBERNETES_SERVICE_HOST")
        .env_remove("KUBERNETES_SERVICE_PORT")
        .output()
        .expect("run native kube sweep manifest dry-run");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse AIPerfSweep dry-run JSON");
    let sweep = &document["spec"]["sweep"];
    assert_eq!(sweep["cooldownSeconds"], 1.25);
    assert_eq!(sweep["iterationOrder"], "independent");
    assert_eq!(sweep["sameSeed"], true);
    assert_eq!(sweep["recipeName"], "authored-pareto");
    assert_eq!(sweep["slaFilters"][0]["metricTag"], "time_to_first_token");
    assert_eq!(sweep["postProcess"]["handler"], "pareto_sweep_export");
}

#[cfg(unix)]
#[test]
fn config_expand_sampling_kv_uses_python_bool_and_null_spelling() {
    let (_installed, binary) = installed_qmc_test_binary(&[vec![0.0], vec![0.9]]);
    let directory = tempfile::tempdir().expect("create scalar sampling fixture");
    let path = directory.path().join("scalar-sampling.yaml");
    fs::write(
        &path,
        "schemaVersion: \"2.0\"\nvariables: {tag: true}\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: sobol\n  samples: 2\n  labelFormat: kv\n  dimensions:\n    - {path: variables.tag, choices: [true, null]}\n",
    )
    .expect("write scalar sampling config");
    let output = Command::new(binary)
        .args(["config", "expand", &path.to_string_lossy()])
        .output()
        .expect("expand scalar sampling config");
    assert!(output.status.success(), "{output:?}");
    let listing = String::from_utf8_lossy(&output.stdout);
    for scalar in ["True", "None"] {
        assert!(
            listing.contains(&format!("label=variables.tag={scalar}")),
            "{listing}"
        );
        assert!(listing.contains(&format!("dir=tag_{scalar}")), "{listing}");
    }
}

#[cfg(unix)]
#[test]
fn local_qmc_dry_run_publishes_the_exact_mapped_sampling_design() {
    let (_installed, binary) = installed_qmc_test_binary(&[vec![0.0, 0.75], vec![0.9, 0.1]]);
    let directory = tempfile::tempdir().expect("create local QMC fixture");
    let artifacts = directory.path().join("artifacts");
    let config_path = directory.path().join("sampling.yaml");
    fs::write(
        &config_path,
        format!(
            "schemaVersion: \"2.0\"\nvariables: {{count: 1, mode: fast}}\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: cl100k_base}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  transport: {{type: dry_run, ttft_ms: 1, itl_ms: 1}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n  artifacts:\n    dir: {}\nsweep:\n  type: sobol\n  samples: 2\n  seed: null\n  scramble: true\n  dimensions:\n    - {{path: variables.count, lo: 1, hi: 5, kind: int}}\n    - {{path: variables.mode, choices: [fast, accurate]}}\n",
            artifacts.display()
        ),
    )
    .expect("write local QMC config");

    let output = Command::new(binary)
        .args(["profile", "--config", &config_path.to_string_lossy()])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .output()
        .expect("run native QMC profile");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let design_path = artifacts.join("sweep_aggregate/sampling_design.json");
    let design: serde_json::Value =
        serde_json::from_slice(&fs::read(&design_path).expect("read sampling design"))
            .expect("decode sampling design");
    assert_eq!(
        design
            .as_object()
            .expect("sampling design object")
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>(),
        [
            "dimensions",
            "optimization",
            "samples",
            "samples_mapped",
            "scramble",
            "seed",
            "type",
        ]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
    );
    assert_eq!(design["seed"], serde_json::Value::Null);
    assert_eq!(
        design["samples_mapped"],
        serde_json::json!([[1, "accurate"], [5, "fast"]])
    );

    let provenance: serde_json::Value = serde_json::from_slice(
        &fs::read(artifacts.join("sweep_aggregate/sampling_design_provenance.json"))
            .expect("read sampling design provenance"),
    )
    .expect("decode sampling design provenance");
    assert_eq!(provenance["build_identity"], "test-helper");
    assert!(
        provenance["digest"]
            .as_str()
            .unwrap()
            .starts_with("blake3:")
    );
}

/// Production call site for `config expand` sweep classification: the preview
/// header must report the *substituted* sweep type. `sweep.type` accepts
/// `${VAR:default}` like every other Config-v2 scalar, and the engine
/// substitutes before it materializes.
///
/// This asserts on the emitted preview, not on the classification helper:
/// reverting `document_sweep_class(&classification)` to `&document` in
/// `config::expand` leaves the helper-level unit test passing while this
/// prints `Sweep type: GridSweep`.
#[test]
fn config_expand_previews_the_substituted_sweep_type() {
    let directory = tempfile::tempdir().expect("create templated sweep fixture");
    let path = directory.path().join("templated_zip.yaml");
    let path_text = path.to_string_lossy().into_owned();
    let initialized = config(&["init", "-t", "sweep_distributions", "-o", &path_text]);
    assert_eq!(
        initialized.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&initialized.stderr)
    );
    // Template the known-expandable grid sweep's `type` through an unset
    // `${VAR:default}` reference: the default keeps it a zip sweep.
    let template = fs::read_to_string(&path).expect("read initialized sweep template");
    let templated = template.replacen(
        "  type: grid\n",
        "  type: ${AIPERF_TEST_UNSET_EXPAND_SWEEP_KIND:zip}\n",
        1,
    );
    assert_ne!(template, templated, "the template must author `type: grid`");
    fs::write(&path, templated).expect("write templated sweep config");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "expand"])
    .arg(&path)
    .env_remove("AIPERF_TEST_UNSET_EXPAND_SWEEP_KIND")
    .output()
    .expect("run config expand");
    assert_eq!(
        output.status.code(),
        Some(0),
        "config expand must accept the templated sweep; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let listing = String::from_utf8_lossy(&output.stdout);
    assert!(
        listing.contains("Sweep type: ZipSweep"),
        "the preview must classify the substituted sweep type: {listing}"
    );
    assert!(
        !listing.contains("Sweep type: GridSweep"),
        "the raw placeholder must not drive classification: {listing}"
    );
}

/// `config expand`'s text preview prints each variation's directory name and
/// label as bare scalars, matching the oracle's
/// `print(f"[{variation.index}] dir={variation.dir_name}  label={variation.label}")`
/// (`_emit_text`, `src/aiperf/config/cli_runner.py` at `a56e9873`).
///
/// The preview is where a user reads the per-variation artifact directory name
/// to reuse it, so a JSON string literal is not the path that exists: the
/// payload's `ConfigYamlValue` `Display` is JSON text, which quoted both fields
/// and printed `dir="concurrency_1"` where the oracle prints
/// `dir=concurrency_1`. Rendering the payload value again is the regression
/// this pins.
#[test]
fn config_expand_text_preview_prints_bare_dir_and_label() {
    let directory = tempfile::tempdir().expect("create grid sweep fixture");
    let path = directory.path().join("grid.yaml");
    fs::write(
        &path,
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: m\n\
         \x20 endpoint: {url: \"http://127.0.0.1:8000\"}\n\
         \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
         \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n\
         sweep:\n\
         \x20 type: grid\n\
         \x20 parameters:\n\
         \x20   phases.profiling.concurrency: [1, 2]\n",
    )
    .expect("write grid sweep config");
    let path_text = path.to_string_lossy().into_owned();
    let output = config(&["expand", &path_text]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let listing = String::from_utf8_lossy(&output.stdout);
    assert!(
        listing.contains("[0] dir=concurrency_1  label=phases.profiling.concurrency=1"),
        "the text preview must print the bare directory name and label: {listing}"
    );
    assert!(
        !listing.contains("dir=\""),
        "the text preview must not quote the directory name: {listing}"
    );
}

/// A two-stage section's unknown-key rejection must name the canonical
/// option keys the same section accepts, not only its hand-owned side.
///
/// The decode splits each section into a hand-owned regular side and a
/// generated canonical fragment, and serde's per-side `expected` list names
/// only the regular side's fields. So `benchmark.endpoint.zzBogus` would report "expected `headers` or `extra`" — telling the user that `url`,
/// `type`, `streaming`, and `timeout` are not accepted in `benchmark.endpoint`
/// — and a section whose hand-owned side is empty (`benchmark.wandb`,
/// `benchmark.accuracy`) reported "there are no fields" while accepting
/// `project` / `grader` and friends. That was fixed for `benchmark`
/// only; every other two-stage section kept the misleading message.
#[test]
fn config_validate_unknown_field_names_the_section_canonical_keys() {
    const BASE: &str = "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: m\n\
         \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
         \x20 dataset: {type: synthetic, entries: 2, prompts: {isl: 8, osl: 4}}\n\
         \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n";
    // (case, full document, canonical key the message must name)
    let endpoint_document = "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: m\n\
         \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", zzBogus: 1}\n\
         \x20 dataset: {type: synthetic, entries: 2, prompts: {isl: 8, osl: 4}}\n\
         \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n"
        .to_owned();
    let cases: Vec<(&str, String, &str)> = vec![
        ("endpoint", endpoint_document, "url"),
        (
            "artifacts",
            format!("{BASE}  artifacts: {{dir: ./a, zzBogus: 1}}\n"),
            "dir",
        ),
        (
            "runtime",
            format!("{BASE}  runtime: {{workers: 1, zzBogus: 1}}\n"),
            "workers",
        ),
        (
            "serverMetrics",
            format!("{BASE}  serverMetrics: {{enabled: false, zzBogus: 1}}\n"),
            "urls",
        ),
        (
            "otel",
            format!("{BASE}  otel: {{metricsUrl: \"http://127.0.0.1:1\", zzBogus: 1}}\n"),
            "metricsUrl",
        ),
        (
            "wandb",
            format!("{BASE}  wandb: {{zzBogus: 1}}\n"),
            "project",
        ),
        (
            "mlflow",
            format!("{BASE}  mlflow: {{trackingUri: \"http://x\", zzBogus: 1}}\n"),
            "trackingUri",
        ),
        (
            "accuracy",
            format!("{BASE}  accuracy: {{zzBogus: 1}}\n"),
            "grader",
        ),
        (
            "multiRun",
            format!("multiRun: {{numRuns: 1, zzBogus: 1}}\n{BASE}"),
            "numRuns",
        ),
    ];

    let directory = tempfile::tempdir().expect("create unknown-field fixture");
    for (case, document, canonical_key) in cases {
        let path = directory.path().join(format!("{case}.yaml"));
        fs::write(&path, document).expect("write unknown-field config");
        let output = config(&["validate", &path.to_string_lossy()]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{case}: an unknown key must be refused; stdout: {} stderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("unknown field `zzBogus`"),
            "{case}: the offending key must still be named: {stderr}"
        );
        assert!(
            stderr.contains("also accepts the canonical option keys"),
            "{case}: the message must disclose the canonical keys it accepts: {stderr}"
        );
        assert!(
            stderr.contains(canonical_key),
            "{case}: the accepted-key list must name `{canonical_key}`: {stderr}"
        );
        assert!(
            !stderr.contains("there are no fields"),
            "{case}: an empty hand-owned side must not claim the section accepts nothing: {stderr}"
        );
        // A nested member's leaf-relative alias is not a section-root key; it
        // must never be advertised as one, because the decoder rejects it.
        for invalid_root in ["ttft_ms", "timeout_seconds", "endpoint_name"] {
            assert!(
                !stderr.contains(invalid_root),
                "{case}: `{invalid_root}` is a nested member alias, not a section-root key: \
                 {stderr}"
            );
        }
    }
}
