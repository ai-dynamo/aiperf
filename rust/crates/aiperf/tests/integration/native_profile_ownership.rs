// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public-profile ownership regression coverage.

use std::process::Command;

#[cfg(all(unix, feature = "distributed"))]
#[test]
fn slurm_controller_rank_uses_native_profile_without_python() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("create SLURM controller fixture directory");
    let bootstrap = directory.path().join("controller.bin");
    let material = aiperf_core::protocol::controller::PrivateBootstrapMaterial::generate(
        aiperf_core::protocol::controller::join::TrustMode::Token,
        Default::default(),
    )
    .expect("mint private controller bootstrap");
    std::fs::write(
        &bootstrap,
        material.encode_private().expect("encode bootstrap"),
    )
    .expect("write controller bootstrap");
    std::fs::set_permissions(&bootstrap, std::fs::Permissions::from_mode(0o600))
        .expect("make controller bootstrap private");

    let unavailable_python = directory.path().join("python-is-unavailable");
    // Probe ownership with a value the native profile parser rejects:
    // reaching the parser (rather than any Python path) is the contract.
    // `--help` intentionally stays out of this probe — it is
    // answered by the slurm namespace help before any role work.
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["slurm", "run", "--concurrency", "notanumber"])
    .env("SLURM_PROCID", "0")
    .env("SLURM_NTASKS", "2")
    .env("AIPERF_SLURM_CONTROLLER_HOST", "controller.example")
    .env("AIPERF_CONTROLLER_PRIVATE_BOOTSTRAP_FILE", &bootstrap)
    .env("AIPERF_RUN_ID", material.public_run_id())
    .env(
        aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV,
        "token",
    )
    .env("AIPERF_PYTHON", &unavailable_python)
    .output()
    .expect("run rank-0 SLURM command");

    assert_eq!(
        output.status.code(),
        Some(2),
        "rank-0 SLURM controller must reach the profile parser's usage error without Python:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("invalid value 'notanumber' for '--concurrency <CONCURRENCY>'"),
        "rank-0 SLURM controller did not reach the native profile parser:\nstderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn public_profile_does_not_require_python_on_path() {
    let artifact_dir = tempfile::tempdir().expect("create artifact directory");
    let no_python_path = tempfile::tempdir().expect("create empty PATH directory");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "openai/gpt-oss-120b",
        "--tokenizer",
        "cl100k_base",
        "--endpoint-type",
        "chat",
        "--streaming",
        "--synthetic-input-tokens-mean",
        "20",
        "--synthetic-input-tokens-stddev",
        "0",
        "--output-tokens-mean",
        "4",
        "--output-tokens-stddev",
        "0",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--dry-run-ttft-ms",
        "10",
        "--dry-run-itl-ms",
        "2",
        "--artifact-dir",
        artifact_dir.path().to_str().expect("UTF-8 artifact path"),
    ])
    .env("PATH", no_python_path.path())
    .env("HF_HUB_OFFLINE", "1")
    .env("TRANSFORMERS_OFFLINE", "1")
    .output()
    .expect("spawn native aiperf profile");

    assert!(
        output.status.success(),
        "native profile must not exec Python:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        artifact_dir.path().join("aiperf-v2.json").is_file(),
        "native profile did not write its authoritative report",
    );
}

#[test]
fn run_info_duplicates_the_run_identity() {
    let summaries: Vec<serde_json::Value> = (0..2)
        .map(|_| {
            let artifact_dir = tempfile::tempdir().expect("create artifact directory");
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--model",
                "mock-model",
                "--tokenizer",
                "builtin",
                "--endpoint-type",
                "chat",
                "--streaming",
                "--synthetic-input-tokens-mean",
                "8",
                "--synthetic-input-tokens-stddev",
                "0",
                "--output-tokens-mean",
                "4",
                "--output-tokens-stddev",
                "0",
                "--request-count",
                "2",
                "--concurrency",
                "1",
                "--random-seed",
                "42",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--dry-run-ttft-ms",
                "10",
                "--dry-run-itl-ms",
                "2",
                "--artifact-dir",
                artifact_dir.path().to_str().expect("UTF-8 artifact path"),
            ])
            .output()
            .expect("run independent public profile");
            assert!(
                output.status.success(),
                "profile failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            serde_json::from_slice(
                &std::fs::read(artifact_dir.path().join("profile_export_aiperf.json"))
                    .expect("read raw summary"),
            )
            .expect("summary JSON")
        })
        .collect();
    assert_ne!(summaries[0]["benchmark_id"], summaries[1]["benchmark_id"]);
    for summary in summaries {
        let identity = summary["benchmark_id"].as_str().expect("benchmark ID");
        assert!(
            identity.len() == 12
                && identity.bytes().all(|byte| byte.is_ascii_hexdigit())
                && identity == identity.to_ascii_lowercase(),
            "12-character lowercase hex benchmark identity, got {identity:?}"
        );
        assert_eq!(summary["run_info"]["random_seed"], 42);
        assert_eq!(summary["run_info"]["benchmark_id"], summary["benchmark_id"]);
    }
}

#[test]
fn public_profile_rejects_non_finite_numbers_before_json_framing() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--dry-run",
        "--synthetic-input-tokens-mean",
        "NaN",
    ])
    .output()
    .expect("spawn native aiperf profile");

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("requires a finite number"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn public_profile_compiles_the_current_config_v2_envelope_without_python() {
    let artifact_dir = tempfile::tempdir().expect("create artifact directory");
    let config_dir = tempfile::tempdir().expect("create config directory");
    let config_path = config_dir.path().join("benchmark.yaml");
    std::fs::write(
        &config_path,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "randomSeed: 42\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  tokenizer:\n",
            "    name: builtin\n",
            "    revision: main\n",
            "    trust_remote_code: false\n",
            "    apply_chat_template: false\n",
            "  endpoint:\n",
            "    url: http://dry-run.invalid\n",
            "    type: chat\n",
            "    streaming: true\n",
            "  dataset:\n",
            "    prompts:\n",
            "      isl: 8\n",
            "      osl: 4\n",
            "  profiling:\n",
            "    type: concurrency\n",
            "    requests: 2\n",
            "    concurrency: 1\n",
            "  runtime:\n",
            "    workers: 1\n",
            "    dispatch: independent\n",
        ),
    )
    .expect("write Config-v2 fixture");
    let no_python_path = tempfile::tempdir().expect("create empty PATH directory");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config_path.to_str().expect("UTF-8 config path"),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--artifact-dir",
        artifact_dir.path().to_str().expect("UTF-8 artifact path"),
    ])
    .env("PATH", no_python_path.path())
    .output()
    .expect("spawn native config profile");

    assert!(
        output.status.success(),
        "native Config-v2 profile must not exec Python:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(artifact_dir.path().join("aiperf-v2.json").is_file());
}

#[test]
fn public_profile_accepts_the_documented_minimal_config_v2_shorthand() {
    let artifact_dir = tempfile::tempdir().expect("create artifact directory");
    let config_path = concat!(env!("CARGO_MANIFEST_DIR"), "/templates/minimal.yaml");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "-f",
        config_path,
        "--dry-run",
        "--dry-run-clock",
        "sim",
        // This checks native authoring/dispatch, not Hub tokenizer resolution.
        "--tokenizer",
        "cl100k_base",
        "--artifact-dir",
        artifact_dir.path().to_str().expect("UTF-8 artifact path"),
    ])
    .env(
        "PATH",
        tempfile::tempdir()
            .expect("create empty PATH directory")
            .path(),
    )
    .env("HF_HUB_OFFLINE", "1")
    .env("TRANSFORMERS_OFFLINE", "1")
    .output()
    .expect("spawn native config profile");

    assert!(
        output.status.success(),
        "documented minimal Config-v2 shorthand must compile natively:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.path().join("aiperf-v2.json")).expect("read native report"),
    )
    .expect("native report JSON");
    // An unauthored seed is resolved at materialization and recorded for replay.
    assert!(report["run"]["random_seed"].as_u64().is_some());
}

#[test]
fn public_profile_refuses_config_fields_it_cannot_preserve() {
    let config_dir = tempfile::tempdir().expect("create config directory");
    let config_path = config_dir.path().join("unsupported.yaml");
    std::fs::write(
        &config_path,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: m\n",
            "  endpoint: {url: http://dry-run.invalid}\n",
            "  dataset: {type: weka}\n",
            "  phases: {type: concurrency, requests: 1}\n",
        ),
    )
    .expect("write Config-v2 fixture");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config_path.to_str().expect("UTF-8 config path"),
        "--dry-run",
    ])
    .output()
    .expect("spawn native config profile");

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("native Config-v2 profile does not support this dataset type"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn public_profile_rejects_duplicate_and_wrong_typed_config_values() {
    let config_dir = tempfile::tempdir().expect("create config directory");
    let config_path = config_dir.path().join("invalid.yaml");
    std::fs::write(
        &config_path,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: m\n",
            "  endpoint: {url: http://dry-run.invalid, streaming: true}\n",
            "  dataset: {prompts: {isl: 8, isl: 9, osl: 4}}\n",
            "  phases: {type: concurrency, requests: 1}\n",
        ),
    )
    .expect("write Config-v2 fixture");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config_path.to_str().expect("UTF-8 config path"),
        "--dry-run",
    ])
    .output()
    .expect("spawn native config profile");

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("duplicate"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
}
