// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-to-end coverage for `aiperf cache create` and `aiperf profile
//! --dataset-cache-archive`: a prior, distinct native process materializes a
//! file-backed dataset into a portable archive, then a separate later
//! `aiperf profile` process restores it and executes a real (dry-run,
//! zero-network) benchmark without ever reopening the original dataset file.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn aiperf_bin() -> PathBuf {
    PathBuf::from(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
}

/// A minimal file-backed, dry-run Config-v2 authoring. `dataset_path` points
/// at a single-turn JSONL rows file that the second process must never read.
fn write_config(config_path: &Path, dataset_path: &Path, model: &str) {
    write_config_with_format(config_path, dataset_path, model, "single_turn");
}

/// As [`write_config`], but with an explicit native dataset `format` id.
fn write_config_with_format(
    config_path: &Path,
    dataset_path: &Path,
    model: &str,
    dataset_format: &str,
) {
    fs::write(
        config_path,
        format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "benchmark:\n",
                "  model: {model}\n",
                "  endpoint: {{url: \"127.0.0.1:9\", type: chat, streaming: true}}\n",
                "  tokenizer: {{name: builtin}}\n",
                "  transport: {{type: dry_run, clock: sim, ttft_ms: 5, itl_ms: 1}}\n",
                "  dataset:\n",
                "    type: file\n",
                "    format: {dataset_format}\n",
                "    path: {dataset_path}\n",
                "  phases: {{type: concurrency, concurrency: 1, requests: 3}}\n",
            ),
            model = model,
            dataset_format = dataset_format,
            dataset_path = dataset_path.display(),
        ),
    )
    .expect("write Config-v2 fixture");
}

#[test]
fn graph_autodetection_untyped_cache_restore_defers_removed_source() {
    let workdir = tempfile::tempdir().unwrap();
    let source = workdir.path().join("untyped.jsonl");
    fs::write(
        &source,
        "{\"text\":\"one\"}\n{\"text\":\"two\"}\n{\"text\":\"three\"}\n",
    )
    .unwrap();
    let config = workdir.path().join("untyped.yaml");
    write_config(&config, &source, "mock-model");
    let authored = fs::read_to_string(&config)
        .unwrap()
        .replace("    format: single_turn\n", "");
    fs::write(&config, authored).unwrap();
    let archive = workdir.path().join("prepared.tar.zst");
    let create = Command::new(aiperf_bin())
        .args(["cache", "create", "-f"])
        .arg(&config)
        .arg("-o")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(
        create.status.success(),
        "{}",
        String::from_utf8_lossy(&create.stderr)
    );
    fs::remove_file(&source).unwrap();
    let restore = Command::new(aiperf_bin())
        .args(["cache", "restore", "-a"])
        .arg(&archive)
        .arg("-f")
        .arg(&config)
        .output()
        .unwrap();
    assert!(
        restore.status.success(),
        "{}",
        String::from_utf8_lossy(&restore.stderr)
    );
    let artifacts = workdir.path().join("restored");
    let execute = Command::new(aiperf_bin())
        .arg("profile")
        .arg("-f")
        .arg(&config)
        .arg("--dataset-cache-archive")
        .arg(&archive)
        .arg("--artifact-dir")
        .arg(&artifacts)
        .output()
        .unwrap();
    assert!(
        execute.status.success(),
        "{}",
        String::from_utf8_lossy(&execute.stderr)
    );
    let records = fs::read_to_string(artifacts.join("profile_export.jsonl")).unwrap();
    let records: Vec<serde_json::Value> = records
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 3);
    assert!(records.iter().all(|record| record["error"].is_null()));
    assert!(!source.exists());
}

#[test]
fn cache_create_then_profile_restore_executes_without_reopening_the_source() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let dataset_path = workdir.path().join("rows.jsonl");
    fs::write(
        &dataset_path,
        "{\"text\":\"archived request one\"}\n{\"text\":\"archived request two\"}\n{\"text\":\"archived request three\"}\n",
    )
    .expect("write dataset fixture");

    let create_config = workdir.path().join("create.yaml");
    write_config(&create_config, &dataset_path, "mock-model");
    let archive = workdir.path().join("prepared.tar.zst");

    // Process A: load the file dataset once and materialize the archive.
    let create_output = Command::new(aiperf_bin())
        .args([
            "cache",
            "create",
            "-f",
            create_config.to_str().unwrap(),
            "-o",
            archive.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf cache create");
    assert!(
        create_output.status.success(),
        "cache create failed: {}\n{}",
        String::from_utf8_lossy(&create_output.stdout),
        String::from_utf8_lossy(&create_output.stderr),
    );
    assert!(archive.exists(), "cache create must write the archive");

    // A distinct execution config, still pointing at the same dataset path
    // (provenance compatibility is about the authored config, not the file's
    // continued existence) -- then the dataset file is deleted so the second
    // process provably cannot reopen it.
    let restore_config = workdir.path().join("restore.yaml");
    write_config(&restore_config, &dataset_path, "mock-model");
    fs::remove_file(&dataset_path).expect("delete the original dataset source");

    let restore_artifacts = workdir.path().join("artifacts");
    // Process B: a separate PID, restoring from the archive alone.
    let profile_output = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            restore_config.to_str().unwrap(),
            "--dataset-cache-archive",
            archive.to_str().unwrap(),
            "--artifact-dir",
            restore_artifacts.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf profile --dataset-cache-archive");
    assert!(
        profile_output.status.success(),
        "restored profile run failed: {}\n{}",
        String::from_utf8_lossy(&profile_output.stdout),
        String::from_utf8_lossy(&profile_output.stderr),
    );

    let records_path = restore_artifacts.join("profile_export.jsonl");
    assert!(
        records_path.exists(),
        "restored run must publish real profiling output"
    );
    let records = fs::read_to_string(&records_path).expect("read restored records");
    let mut count = 0usize;
    for line in records.lines().filter(|line| !line.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line).expect("record json");
        assert!(
            record["error"].is_null(),
            "restored record errored: {record}"
        );
        count += 1;
    }
    assert_eq!(count, 3, "expected the archived 3-request dataset to run");
    let prepared =
        aiperf_workloads::precache::PrecacheArchive::read(&archive).expect("validated archive");
    let seed = prepared.config_provenance()["effective_random_seed"]
        .as_u64()
        .expect("cache creator records one effective root");
    assert_seed_metadata(&restore_artifacts, seed, "prepared_input_archive", None);

    // An archive without root provenance is still restorable. Rebuild its
    // integrity manifest, retaining the exact prepared member bytes.
    let old_archive = workdir.path().join("old-seedless.tar.zst");
    let mut provenance = prepared.config_provenance().clone();
    provenance
        .as_object_mut()
        .unwrap()
        .remove("effective_random_seed");
    aiperf_workloads::precache::PrecacheArchive::write(
        &old_archive,
        provenance,
        prepared.files().iter().map(|(path, bytes)| {
            aiperf_workloads::precache::ArchiveMember::new(path.clone(), bytes.clone())
        }),
    )
    .expect("write old-form archive");
    let old_output_dir = workdir.path().join("old-artifacts");
    let restored = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            restore_config.to_str().unwrap(),
            "--dataset-cache-archive",
            old_archive.to_str().unwrap(),
            "--artifact-dir",
            old_output_dir.to_str().unwrap(),
        ])
        .output()
        .expect("restore old archive with deleted source");
    assert!(
        restored.status.success(),
        "{}",
        String::from_utf8_lossy(&restored.stderr)
    );
    let summary = read_json(&old_output_dir.join("profile_export_aiperf.json"));
    let seed = summary["run_info"]["random_seed"]
        .as_u64()
        .expect("old archive execution root");
    assert_seed_metadata(&old_output_dir, seed, "prepared_input_archive", None);
}

fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(path).expect("read artifact")).expect("artifact JSON")
}

fn assert_seed_metadata(dir: &Path, seed: u64, scope: &str, authored_seed: Option<u64>) {
    let summary = read_json(&dir.join("profile_export_aiperf.json"));
    assert_eq!(summary["run_info"]["random_seed"], seed);
    match authored_seed {
        Some(authored) => assert_eq!(summary["input_config"]["random_seed"], authored),
        None => assert!(summary["input_config"].get("random_seed").is_none()),
    }
    for section in ["run_info", "input_config"] {
        assert_eq!(summary[section]["random_seed_replay_scope"], scope);
    }
    let native = read_json(&dir.join("aiperf-v2.json"));
    assert_eq!(native["run"]["random_seed"], seed);
    assert_eq!(native["run"]["random_seed_replay_scope"], scope);
}

#[test]
fn fresh_unseeded_execution_publishes_one_root_and_seeded_materialization_replays() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let source = workdir.path().join("source.jsonl");
    fs::write(
        &source,
        "{\"text\":\"first\"}\n{\"text\":\"second\"}\n{\"text\":\"third\"}\n",
    )
    .unwrap();
    let config = workdir.path().join("config.yaml");
    write_config(&config, &source, "mock-model");
    let artifacts = workdir.path().join("fresh");
    let output = Command::new(aiperf_bin())
        .args([
            "profile",
            "--log-level",
            "debug",
            "-f",
            config.to_str().unwrap(),
            "--artifact-dir",
            artifacts.to_str().unwrap(),
        ])
        .output()
        .expect("fresh unseeded execution");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = read_json(&artifacts.join("profile_export_aiperf.json"));
    let seed = summary["run_info"]["random_seed"]
        .as_u64()
        .expect("effective root");
    assert_seed_metadata(&artifacts, seed, "fresh_materialization", None);
    let log = fs::read_to_string(artifacts.join("logs/aiperf.log")).expect("run log");
    assert_eq!(
        log.matches("Resolved effective random seed without an authored seed")
            .count(),
        1
    );

    // Independent cache creator processes must materialize identical snapshots
    // from the same fresh seed, input and backend. Include authored zero.
    for root in [seed, 0] {
        let authored = fs::read_to_string(&config).unwrap();
        let seeded = workdir.path().join(format!("seed-{root}.yaml"));
        fs::write(&seeded, format!("{authored}random_seed: {root}\n")).unwrap();
        let mut snapshots = Vec::new();
        for iteration in 0..2 {
            let archive = workdir
                .path()
                .join(format!("seed-{root}-{iteration}.tar.zst"));
            let output = Command::new(aiperf_bin())
                .args([
                    "cache",
                    "create",
                    "-f",
                    seeded.to_str().unwrap(),
                    "-o",
                    archive.to_str().unwrap(),
                ])
                .output()
                .expect("seeded materialization");
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let prepared = aiperf_workloads::precache::PrecacheArchive::read(&archive).unwrap();
            assert_eq!(prepared.config_provenance()["effective_random_seed"], root);
            snapshots.push(prepared.into_files());
        }
        assert_eq!(
            snapshots[0], snapshots[1],
            "fresh materialization root {root}"
        );
        let output_dir = workdir.path().join(format!("profile-{root}"));
        let output = Command::new(aiperf_bin())
            .args([
                "profile",
                "--log-level",
                "debug",
                "-f",
                seeded.to_str().unwrap(),
                "--artifact-dir",
                output_dir.to_str().unwrap(),
            ])
            .output()
            .expect("seeded profile");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_seed_metadata(&output_dir, root, "fresh_materialization", Some(root));
        let log = fs::read_to_string(output_dir.join("logs/aiperf.log")).unwrap();
        assert!(!log.contains("Resolved effective random seed without an authored seed"));
    }
}

/// A minimal file-backed, dry-run Config-v2 authoring for the `graph`
/// workload over a WEKA-trace directory. `phases.sessions` (conversation
/// count), not `phases.requests` (issued-turn count), is the correct bound
/// for a multi-turn graph workload: with `requests: 1`, a two-turn trace's
/// first turn consumes the whole budget and the phase ends before any
/// conversation completes, so the run records zero successes and fails
/// `no_requests_completed` even though nothing is actually broken.
fn write_graph_config(config_path: &Path, dataset_dir: &Path, model: &str) {
    fs::write(
        config_path,
        format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "benchmark:\n",
                "  model: {model}\n",
                // Trajectory WEKA (`replay_engine: trajectory`, the default) captures a
                // scheduled-shaped prepared input whose archive restoration
                // deliberately fails closed; the graph engine is the supported
                // archive round-trip for WEKA traces.
                "  replay_engine: graph\n",
                "  endpoint: {{url: \"127.0.0.1:9\", type: chat, streaming: true}}\n",
                "  tokenizer: {{name: builtin}}\n",
                "  transport: {{type: dry_run, clock: sim, ttft_ms: 5, itl_ms: 1}}\n",
                "  dataset:\n",
                "    type: file\n",
                "    format: weka_trace\n",
                "    path: {dataset_dir}\n",
                "  phases: {{type: concurrency, concurrency: 1, sessions: 1}}\n",
            ),
            model = model,
            dataset_dir = dataset_dir.display(),
        ),
    )
    .expect("write graph Config-v2 fixture");
}

/// The `graph` workload (used by `weka_trace` under the graph engine,
/// `dag_jsonl`, `dynamo_trace`, and `conditional_graph` datasets)
/// round-trips through `aiperf cache create` / `aiperf profile
/// --dataset-cache-archive` exactly like the `scheduled` workload above.
/// A two-turn WEKA trace is used deliberately: it is the smallest fixture
/// that exercises multi-turn dispatch of a restored graph dataset plan.
/// Trajectory-WEKA (`replay_engine: trajectory`) archives instead fail closed at
/// restore, as the archive contract requires.
#[test]
fn graph_workload_cache_create_then_profile_restore_executes_without_reopening_the_source() {
    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/weka_traces_small"
    );
    assert!(Path::new(FIXTURE).exists(), "fixture missing: {FIXTURE}");

    let workdir = tempfile::tempdir().expect("tempdir");
    let create_config = workdir.path().join("create.yaml");
    write_graph_config(&create_config, Path::new(FIXTURE), "mock-model");
    let archive = workdir.path().join("prepared.tar.zst");

    let create_output = Command::new(aiperf_bin())
        .args([
            "cache",
            "create",
            "-f",
            create_config.to_str().unwrap(),
            "-o",
            archive.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf cache create");
    assert!(
        create_output.status.success(),
        "cache create failed: {}\n{}",
        String::from_utf8_lossy(&create_output.stdout),
        String::from_utf8_lossy(&create_output.stderr),
    );
    assert!(archive.exists(), "cache create must write the archive");

    // The restore config still names the same fixture directory (provenance
    // compatibility is about the authored config, not continued file
    // access); the archive was already fully materialized by process A, so
    // process B never needs to reopen it.
    let restore_config = workdir.path().join("restore.yaml");
    write_graph_config(&restore_config, Path::new(FIXTURE), "mock-model");

    let restore_artifacts = workdir.path().join("artifacts");
    let profile_output = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            restore_config.to_str().unwrap(),
            "--dataset-cache-archive",
            archive.to_str().unwrap(),
            "--artifact-dir",
            restore_artifacts.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf profile --dataset-cache-archive");
    assert!(
        profile_output.status.success(),
        "restored graph profile run failed: {}\n{}",
        String::from_utf8_lossy(&profile_output.stdout),
        String::from_utf8_lossy(&profile_output.stderr),
    );

    let records_path = restore_artifacts.join("profile_export.jsonl");
    assert!(
        records_path.exists(),
        "restored graph run must publish real profiling output"
    );
    let records = fs::read_to_string(&records_path).expect("read restored records");
    let mut count = 0usize;
    for line in records.lines().filter(|line| !line.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line).expect("record json");
        assert!(
            record["error"].is_null(),
            "restored graph record errored: {record}"
        );
        count += 1;
    }
    assert!(
        count > 0,
        "restored graph run must have dispatched at least one turn"
    );
}

#[test]
fn published_graph_and_trajectory_corpora_execute_after_source_removal() {
    for engine in ["graph", "trajectory"] {
        let workdir = tempfile::tempdir().unwrap();
        let source = workdir.path().join("trace.json");
        fs::write(&source, r#"{"id":"root","models":["mock-model"],"block_size":8,"hash_id_scope":"local","requests":[{"t":0.0,"type":"n","model":"mock-model","in":16,"out":1,"hash_ids":[1,2],"api_time":0.001},{"t":0.01,"type":"n","model":"mock-model","in":24,"out":1,"hash_ids":[1,2,3],"api_time":0.001}]}"#).unwrap();
        let config = workdir.path().join("run.yaml");
        write_graph_config(&config, &source, "mock-model");
        let authored = fs::read_to_string(&config)
            .unwrap()
            .replace("replay_engine: graph", &format!("replay_engine: {engine}"));
        fs::write(
            &config,
            format!("{authored}  runtime: {{dispatch: centralized}}\nrandom_seed: 42\n"),
        )
        .unwrap();
        let baseline = workdir.path().join("baseline");
        let output = Command::new(aiperf_bin())
            .args(["profile", "-f"])
            .arg(&config)
            .arg("--artifact-dir")
            .arg(&baseline)
            .env_remove("AIPERF_PREPARED_CORPUS_PATH")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{engine} baseline: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let published = workdir.path().join("corpus.bin");
        let output = Command::new(aiperf_bin())
            .args(["cache", "create", "-f"])
            .arg(&config)
            .arg("-o")
            .arg(workdir.path().join("ordinary-cache.tar.zst"))
            .env("AIPERF_PREPARED_CORPUS_PATH", &published)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{engine} producer: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(published.is_file());
        let wire = fs::read(&published).unwrap();
        assert_eq!(
            &wire[..4],
            &[0x28, 0xb5, 0x2f, 0xfd],
            "{engine}: zstd frame"
        );
        let decoded = aiperf_workloads::precache::decompress_delivery_snapshot(&wire).unwrap();
        assert!(decoded.starts_with(b"AIPRI"), "{engine}: decoded snapshot");
        fs::remove_file(&source).unwrap();
        let restored = workdir.path().join("restored");
        let output = Command::new(aiperf_bin())
            .args(["profile", "-f"])
            .arg(&config)
            .arg("--artifact-dir")
            .arg(&restored)
            .env("AIPERF_PREPARED_CORPUS_PATH", &published)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{engine} restore: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let facts = |directory: &Path| {
            fs::read_to_string(directory.join("profile_export.jsonl"))
                .unwrap()
                .lines()
                .map(|line| {
                    let record: serde_json::Value = serde_json::from_str(line).unwrap();
                    assert!(record["error"].is_null(), "{engine}: {record}");
                    assert!(
                        record["metrics"]["input_sequence_length"].is_object(),
                        "{record}"
                    );
                    serde_json::json!([
                        record["metadata"]["phase_kind"],
                        record["metrics"]["input_sequence_length"],
                        record["metrics"]["output_sequence_length"]
                    ])
                })
                .collect::<Vec<_>>()
        };
        let expected = facts(&baseline);
        assert!(!expected.is_empty());
        assert_eq!(
            expected,
            facts(&restored),
            "{engine}: raw record token facts"
        );
        fs::write(&published, b"corrupt corpus").unwrap();
        let output = Command::new(aiperf_bin())
            .args(["profile", "-f"])
            .arg(&config)
            .arg("--artifact-dir")
            .arg(workdir.path().join("refused"))
            .env("AIPERF_PREPARED_CORPUS_PATH", &published)
            .output()
            .unwrap();
        assert!(
            !output.status.success(),
            "{engine}: corrupt publication must fail"
        );
    }
}

#[test]
fn profile_restore_rejects_another_source_but_allows_a_new_execution_url() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let source = workdir.path().join("source.jsonl");
    fs::write(&source, "{\"text\":\"cached\"}\n").expect("source fixture");
    let create_config = workdir.path().join("create.yaml");
    write_config(&create_config, &source, "mock-model");
    let archive = workdir.path().join("prepared.tar.zst");
    let created = Command::new(aiperf_bin())
        .args([
            "cache",
            "create",
            "-f",
            create_config.to_str().unwrap(),
            "-o",
            archive.to_str().unwrap(),
        ])
        .output()
        .expect("create archive");
    assert!(
        created.status.success(),
        "{}",
        String::from_utf8_lossy(&created.stderr)
    );

    let other_source = workdir.path().join("another-source.jsonl");
    let mismatch_config = workdir.path().join("mismatch.yaml");
    write_config(&mismatch_config, &other_source, "mock-model");
    let mismatch = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            mismatch_config.to_str().unwrap(),
            "--dataset-cache-archive",
            archive.to_str().unwrap(),
            "--artifact-dir",
            workdir.path().join("mismatch-output").to_str().unwrap(),
        ])
        .output()
        .expect("reject different source without opening it");
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("incompatible"));
    write_config(&mismatch_config, &source, "mock-model");
    let mut seeded = fs::read_to_string(&mismatch_config).expect("read config");
    seeded.push_str("random_seed: 42\n");
    fs::write(&mismatch_config, seeded).expect("change materialization seed");
    let seed_mismatch = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            mismatch_config.to_str().unwrap(),
            "--dataset-cache-archive",
            archive.to_str().unwrap(),
            "--artifact-dir",
            workdir.path().join("seed-output").to_str().unwrap(),
        ])
        .output()
        .expect("reject different seed");
    assert!(!seed_mismatch.status.success());
    assert!(String::from_utf8_lossy(&seed_mismatch.stderr).contains("incompatible"));

    let restore_config = workdir.path().join("restore.yaml");
    write_config(&restore_config, &source, "mock-model");
    let config = fs::read_to_string(&restore_config).expect("read config");
    fs::write(
        &restore_config,
        config.replace("127.0.0.1:9", "127.0.0.1:10"),
    )
    .expect("change only execution URL");
    fs::remove_file(&source).expect("make source unavailable");
    let restored = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            restore_config.to_str().unwrap(),
            "--dataset-cache-archive",
            archive.to_str().unwrap(),
            "--artifact-dir",
            workdir.path().join("restored-output").to_str().unwrap(),
        ])
        .output()
        .expect("restore with new execution URL");
    assert!(
        restored.status.success(),
        "{}",
        String::from_utf8_lossy(&restored.stderr)
    );
}

#[test]
fn profile_restore_fails_closed_on_a_provenance_incompatible_archive() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let dataset_path = workdir.path().join("rows.jsonl");
    fs::write(&dataset_path, "{\"text\":\"row one\"}\n").expect("write dataset fixture");

    let create_config = workdir.path().join("create.yaml");
    write_config(&create_config, &dataset_path, "archived-model");
    let archive = workdir.path().join("prepared.tar.zst");
    let create_output = Command::new(aiperf_bin())
        .args([
            "cache",
            "create",
            "-f",
            create_config.to_str().unwrap(),
            "-o",
            archive.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf cache create");
    assert!(create_output.status.success());

    // A different model name is a materialization-affecting mismatch: the
    // restored run must fail closed rather than silently proceed.
    let mismatched_config = workdir.path().join("mismatched.yaml");
    write_config(&mismatched_config, &dataset_path, "a-different-model");
    let artifacts = workdir.path().join("artifacts");

    let profile_output = Command::new(aiperf_bin())
        .args([
            "profile",
            "-f",
            mismatched_config.to_str().unwrap(),
            "--dataset-cache-archive",
            archive.to_str().unwrap(),
            "--artifact-dir",
            artifacts.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf profile --dataset-cache-archive");
    assert!(
        !profile_output.status.success(),
        "a provenance-mismatched archive must fail closed, not execute"
    );
    let stderr = String::from_utf8_lossy(&profile_output.stderr);
    let stdout = String::from_utf8_lossy(&profile_output.stdout);
    assert!(
        stderr.contains("incompatible") || stdout.contains("incompatible"),
        "expected a clear incompatibility diagnostic; stdout={stdout}\nstderr={stderr}"
    );
}

fn streaming_fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/dry_run/streaming")
        .join(name)
}

fn write_causal_baseten_partitions(source: &Path) {
    // Each partition carries one complete two-turn session (ordinals 0, 1).
    // The general streaming fixtures mix sessions within each partition, so
    // their second rows have missing predecessors under conversation replay.
    for (fixture, partition) in [
        ("000-cache-causal-a.parquet", "000-a.parquet"),
        ("001-cache-causal-b.parquet", "001-b.parquet"),
    ] {
        fs::copy(streaming_fixture(fixture), source.join(partition))
            .expect("copy causally complete Baseten partition");
    }
}

fn write_large_deferred_baseten_partition(source: &Path) {
    use arrow::array::{ArrayRef, Int64Array, ListArray, StringArray};
    use arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let prompt = "x".repeat(8192);
    let hashes = (0..850_i64)
        .map(|index| 1_000_000 + index)
        .collect::<Vec<_>>();
    let encoded_hashes = serde_json::to_vec(&hashes).expect("encode large hash fixture");
    assert!(
        encoded_hashes.len() > 6_058 && encoded_hashes.len() + 512 < 8192,
        "the deferred payload must exceed a 6,058-byte cursor headroom but fit the authored batch"
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_start_unix_ms", DataType::Int64, false),
        Field::new("prompt", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("provided_session_id", DataType::Utf8, false),
        Field::new(
            "total_hashes",
            DataType::new_list(DataType::Int64, true),
            true,
        ),
        Field::new("block_size", DataType::Int64, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![1_750_000_000_000])),
        Arc::new(StringArray::from(vec![prompt])),
        Arc::new(Int64Array::from(vec![8192])),
        Arc::new(Int64Array::from(vec![1])),
        Arc::new(StringArray::from(vec!["large-deferred"])),
        Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            std::iter::once(Some(hashes.iter().copied().map(Some))),
        )),
        Arc::new(Int64Array::from(vec![16])),
    ];
    let batch = arrow::record_batch::RecordBatch::try_new(Arc::clone(&schema), columns)
        .expect("large deferred fixture batch");
    let file = fs::File::create(source.join("000-large-deferred.parquet"))
        .expect("create large deferred Baseten partition");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write large deferred batch");
    writer.close().expect("close large deferred partition");
}

fn write_streaming_config(path: &Path, fixture: &str, source: &Path, artifacts: &Path) {
    let authored = fs::read_to_string(streaming_fixture(fixture)).expect("read streaming fixture");
    let rendered = authored
        .replace("$SOURCE_ROOT", &source.display().to_string())
        .replace("$ARTIFACT_DIR", &artifacts.display().to_string())
        .replace("$CHECKPOINT_ROOT", &artifacts.display().to_string());
    assert!(
        !rendered.contains('$'),
        "unrendered streaming fixture token"
    );
    fs::write(path, rendered).expect("write streaming config");
}

fn run_aiperf(args: &[&str]) -> std::process::Output {
    Command::new(aiperf_bin())
        .args(args)
        .output()
        .expect("spawn native aiperf process")
}

fn run_aiperf_bounded(args: &[&str], timeout: std::time::Duration) -> std::process::Output {
    let mut child = Command::new(aiperf_bin())
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn bounded native aiperf process");
    let started = std::time::Instant::now();
    loop {
        match child.try_wait().expect("check bounded child") {
            Some(_) => {
                return child
                    .wait_with_output()
                    .expect("collect bounded child output");
            }
            None if started.elapsed() >= timeout => {
                child.kill().expect("kill stalled aiperf process");
                child.wait().expect("reap stalled aiperf process");
                panic!("aiperf command exceeded {timeout:?}; possible fragment-budget deadlock");
            }
            None => std::thread::sleep(std::time::Duration::from_millis(25)),
        }
    }
}

#[track_caller]
fn assert_command_succeeds(output: &std::process::Output) {
    assert!(
        output.status.success(),
        "command failed: stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[track_caller]
fn assert_incompatible(output: &std::process::Output) {
    assert!(
        !output.status.success(),
        "incompatible archive was accepted"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("incompatible"),
        "expected archive incompatibility: stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn streaming_report(artifacts: &Path) -> serde_json::Value {
    let bytes = fs::read(artifacts.join("aiperf-v2.json")).expect("read streaming native report");
    assert!(!bytes.is_empty(), "streaming report must not be empty");
    serde_json::from_slice(&bytes).expect("parse streaming native report")
}

#[test]
fn finite_shadow_replay_archive_restores_without_source_and_binds_endpoint_type() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let source = workdir.path().join("source");
    fs::create_dir(&source).expect("create source directory");
    write_causal_baseten_partitions(&source);
    let baseline_dir = workdir.path().join("baseline");
    let restored_dir = workdir.path().join("restored");
    let create_config = workdir.path().join("create.yaml");
    let restore_config = workdir.path().join("restore.yaml");
    write_streaming_config(
        &create_config,
        "local_finite_sealed_reference.yaml",
        &source,
        &baseline_dir,
    );
    write_streaming_config(
        &restore_config,
        "local_finite_sealed_reference.yaml",
        &source,
        &restored_dir,
    );
    let create_yaml = fs::read_to_string(&create_config).expect("read create config");
    let restore_yaml = fs::read_to_string(&restore_config).expect("read restore config");
    assert!(create_yaml.contains("    type: chat\n"));
    assert_eq!(
        create_yaml.replace(&baseline_dir.display().to_string(), "<artifacts>"),
        restore_yaml.replace(&restored_dir.display().to_string(), "<artifacts>"),
        "restoration must preserve the selected endpoint type and effective formatting"
    );

    let baseline = run_aiperf(&[
        "profile",
        "-f",
        create_config.to_str().unwrap(),
        "--artifact-dir",
        baseline_dir.to_str().unwrap(),
    ]);
    assert_command_succeeds(&baseline);
    let archive = workdir.path().join("streaming.tar.zst");
    let created = run_aiperf(&[
        "cache",
        "create",
        "-f",
        create_config.to_str().unwrap(),
        "-o",
        archive.to_str().unwrap(),
    ]);
    assert_command_succeeds(&created);
    let manifest: serde_json::Value =
        serde_json::from_slice(&created.stdout).expect("create manifest");
    assert_eq!(
        manifest["config_provenance"]["workload_kind"],
        "ShadowReplay"
    );
    assert_eq!(
        manifest["config_provenance"]["source_access_required"],
        false
    );
    assert!(archive.is_file(), "cache create must publish the archive");

    fs::remove_dir_all(&source).expect("remove entire original source before restore");
    assert!(!source.exists());
    let receipt = run_aiperf(&[
        "cache",
        "restore",
        "-a",
        archive.to_str().unwrap(),
        "-f",
        restore_config.to_str().unwrap(),
    ]);
    assert_command_succeeds(&receipt);
    // `cache restore` prints a pretty JSON receipt followed by guidance.
    let receipt_stdout = String::from_utf8_lossy(&receipt.stdout);
    let json_end = receipt_stdout
        .find("\naiperf:")
        .expect("restore receipt guidance");
    let receipt_json: serde_json::Value =
        serde_json::from_str(&receipt_stdout[..json_end]).expect("parse restore receipt");
    assert_eq!(receipt_json["compatible"], true);
    assert_eq!(receipt_json["workload_kind"], "ShadowReplay");

    let restored = run_aiperf(&[
        "profile",
        "-f",
        restore_config.to_str().unwrap(),
        "--dataset-cache-archive",
        archive.to_str().unwrap(),
        "--artifact-dir",
        restored_dir.to_str().unwrap(),
    ]);
    assert_command_succeeds(&restored);
    let baseline_report = streaming_report(&baseline_dir);
    let restored_report = streaming_report(&restored_dir);
    let baseline_input = &baseline_report["metrics"]["input_sequence_length"]["series"][0]["stats"];
    let restored_input = &restored_report["metrics"]["input_sequence_length"]["series"][0]["stats"];
    assert!(
        baseline_input["count"].as_u64().unwrap_or(0) > 0,
        "baseline did not issue requests: {baseline_input}"
    );
    for field in ["count", "min", "max"] {
        assert_eq!(
            baseline_input[field], restored_input[field],
            "semantic input {field} differs"
        );
    }
    for report in [&baseline_report, &restored_report] {
        assert_eq!(
            report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
            0.0
        );
    }
    assert_eq!(
        baseline_report["streaming"]["drops_by_reason"],
        restored_report["streaming"]["drops_by_reason"]
    );

    // Location is execution-local, unlike endpoint type and formatting. Dry-run
    // proves compatibility and source-free replay, not network delivery to the
    // new URL; the latter needs a socket-backed endpoint test.
    let relocated_config = workdir.path().join("relocated.yaml");
    let relocated_yaml = restore_yaml.replacen(
        "url: http://127.0.0.1:8000",
        "url: http://127.0.0.1:8001",
        1,
    );
    assert_ne!(relocated_yaml, restore_yaml);
    assert!(relocated_yaml.contains("    type: chat\n"));
    fs::write(&relocated_config, relocated_yaml).expect("write relocated endpoint config");
    let relocated_receipt = run_aiperf(&[
        "cache",
        "restore",
        "-a",
        archive.to_str().unwrap(),
        "-f",
        relocated_config.to_str().unwrap(),
    ]);
    assert_command_succeeds(&relocated_receipt);
    assert!(
        String::from_utf8_lossy(&relocated_receipt.stdout).contains("\"compatible\": true"),
        "URL-only change must remain compatible"
    );
    let relocated_dir = workdir.path().join("relocated-output");
    let relocated_run = run_aiperf(&[
        "profile",
        "-f",
        relocated_config.to_str().unwrap(),
        "--dataset-cache-archive",
        archive.to_str().unwrap(),
        "--artifact-dir",
        relocated_dir.to_str().unwrap(),
    ]);
    assert_command_succeeds(&relocated_run);
    let relocated_report = streaming_report(&relocated_dir);
    assert_eq!(
        relocated_report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"],
        baseline_input["count"],
        "URL-only execution change must replay archived nonzero requests"
    );
    assert_eq!(
        relocated_report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );

    // The archive carries endpoint-preformatted material: another endpoint
    // type is not a permissible reuse even when the source and URL match.
    let other_endpoint = workdir.path().join("completions.yaml");
    let alternate_yaml = restore_yaml.replacen("    type: chat\n", "    type: completions\n", 1);
    assert_ne!(alternate_yaml, restore_yaml);
    fs::write(&other_endpoint, alternate_yaml).expect("write alternate endpoint config");
    assert_command_succeeds(&run_aiperf(&[
        "config",
        "validate",
        other_endpoint.to_str().unwrap(),
    ]));
    assert_incompatible(&run_aiperf(&[
        "cache",
        "restore",
        "-a",
        archive.to_str().unwrap(),
        "-f",
        other_endpoint.to_str().unwrap(),
    ]));
    let refused_dir = workdir.path().join("wrong-endpoint");
    assert_incompatible(&run_aiperf(&[
        "profile",
        "-f",
        other_endpoint.to_str().unwrap(),
        "--dataset-cache-archive",
        archive.to_str().unwrap(),
        "--artifact-dir",
        refused_dir.to_str().unwrap(),
    ]));
    assert!(!refused_dir.join("aiperf-v2.json").exists());

    let changed_format = workdir.path().join("changed-format.yaml");
    let different_yaml =
        restore_yaml.replacen("max_prompt_bytes: 8192", "max_prompt_bytes: 4096", 1);
    assert_ne!(different_yaml, restore_yaml);
    fs::write(&changed_format, different_yaml).expect("write changed stream config");
    assert_incompatible(&run_aiperf(&[
        "cache",
        "restore",
        "-a",
        archive.to_str().unwrap(),
        "-f",
        changed_format.to_str().unwrap(),
    ]));
    let refused_dir = workdir.path().join("changed-format-output");
    assert_incompatible(&run_aiperf(&[
        "profile",
        "-f",
        changed_format.to_str().unwrap(),
        "--dataset-cache-archive",
        archive.to_str().unwrap(),
        "--artifact-dir",
        refused_dir.to_str().unwrap(),
    ]));
    assert!(!refused_dir.join("aiperf-v2.json").exists());
}

#[test]
fn finite_baseten_archive_creation_has_cursor_headroom_at_four_fragments() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let source = workdir.path().join("source");
    fs::create_dir(&source).expect("create finite source directory");
    // Each partition contains two real prompt rows. The first two rows fill
    // four fragment leases before the decoder obtains its cursor.
    write_causal_baseten_partitions(&source);
    let config = workdir.path().join("bounded.yaml");
    let artifacts = workdir.path().join("artifacts");
    write_streaming_config(
        &config,
        "local_finite_sealed_reference.yaml",
        &source,
        &artifacts,
    );
    let authored = fs::read_to_string(&config).expect("read finite streaming config");
    let bounded = authored
        .replacen("decoded_fragments: 64", "decoded_fragments: 4", 1)
        .replacen("requests: 8", "requests: 1", 1);
    assert_ne!(bounded, authored, "fixture must author the fragment limit");
    assert!(bounded.contains("decoded_fragments: 4"));
    assert!(bounded.contains("requests: 1"));
    fs::write(&config, bounded).expect("write bounded streaming config");

    let archive = workdir.path().join("bounded.tar.zst");
    let created = run_aiperf_bounded(
        &[
            "cache",
            "create",
            "-f",
            config.to_str().unwrap(),
            "-o",
            archive.to_str().unwrap(),
        ],
        std::time::Duration::from_secs(45),
    );
    assert_command_succeeds(&created);
    assert!(
        archive.is_file(),
        "bounded capture must publish the archive"
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&created.stdout).expect("parse bounded archive manifest");
    assert_eq!(
        manifest["config_provenance"]["workload_kind"],
        "ShadowReplay"
    );

    fs::remove_dir_all(&source).expect("remove original Baseten source");
    let compatible = run_aiperf(&[
        "cache",
        "restore",
        "-a",
        archive.to_str().unwrap(),
        "-f",
        config.to_str().unwrap(),
    ]);
    assert_command_succeeds(&compatible);
    assert!(
        String::from_utf8_lossy(&compatible.stdout).contains("\"compatible\": true"),
        "the original source must not be needed for diagnostic compatibility"
    );

    let restored = run_aiperf(&[
        "profile",
        "-f",
        config.to_str().unwrap(),
        "--dataset-cache-archive",
        archive.to_str().unwrap(),
        "--artifact-dir",
        artifacts.to_str().unwrap(),
    ]);
    assert_command_succeeds(&restored);
    let report = streaming_report(&artifacts);
    assert!(
        report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "bounded archive must execute a real Baseten request: {report}"
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );
}

#[test]
fn finite_baseten_archive_creation_with_large_deferred_payload_has_cursor_headroom() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let source = workdir.path().join("source");
    fs::create_dir(&source).expect("create finite source directory");
    write_large_deferred_baseten_partition(&source);
    let config = workdir.path().join("large-deferred.yaml");
    let artifacts = workdir.path().join("artifacts");
    write_streaming_config(
        &config,
        "local_finite_sealed_reference.yaml",
        &source,
        &artifacts,
    );
    let authored = fs::read_to_string(&config).expect("read finite streaming config");
    let bounded = authored
        .replacen("decoded_fragments: 64", "decoded_fragments: 4", 1)
        .replacen("decoded_bytes: 1048576", "decoded_bytes: 16384", 1)
        .replacen(
            "            max_scan_entries: 256",
            "            max_scan_entries: 256\n            max_chunk_bytes: 4096",
            1,
        )
        .replacen("requests: 8", "requests: 1", 1);
    assert!(bounded.contains("decoded_fragments: 4"));
    assert!(bounded.contains("decoded_bytes: 16384"));
    assert!(bounded.contains("max_chunk_bytes: 4096"));
    assert!(bounded.contains("requests: 1"));
    fs::write(&config, bounded).expect("write large deferred streaming config");

    // One requested action makes live decoding pull one fragment at a time. The
    // 8192-byte turn, roughly 7 KiB deferred lease, and payload-bearing cursor
    // exceeds an unmultiplied 16384-byte live budget and would deadlock here.
    let live_artifacts = workdir.path().join("live-artifacts");
    let live = run_aiperf_bounded(
        &[
            "profile",
            "-f",
            config.to_str().unwrap(),
            "--artifact-dir",
            live_artifacts.to_str().unwrap(),
        ],
        std::time::Duration::from_secs(45),
    );
    assert_command_succeeds(&live);
    let report = streaming_report(&live_artifacts);
    assert_eq!(
        report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"].as_u64(),
        Some(1),
        "the bounded live profile must execute its one Baseten request: {report}"
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );

    // Preserve the finite-capture archive control on the same realistic row.
    let archive = workdir.path().join("large-deferred.tar.zst");
    let created = run_aiperf_bounded(
        &[
            "cache",
            "create",
            "-f",
            config.to_str().unwrap(),
            "-o",
            archive.to_str().unwrap(),
        ],
        std::time::Duration::from_secs(45),
    );
    assert_command_succeeds(&created);
    assert!(
        archive.is_file(),
        "large deferred capture must publish the archive"
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&created.stdout).expect("parse large deferred archive manifest");
    assert_eq!(
        manifest["config_provenance"]["workload_kind"],
        "ShadowReplay"
    );
}

#[test]
fn follow_shadow_replay_source_cannot_be_archived() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let source = workdir.path().join("source");
    fs::create_dir(&source).expect("create source directory");
    let config = workdir.path().join("follow.yaml");
    write_streaming_config(
        &config,
        "local_follow_cross_chunk_graph.yaml",
        &source,
        &workdir.path().join("artifacts"),
    );
    let archive = workdir.path().join("follow.tar.zst");
    let refused = run_aiperf(&[
        "cache",
        "create",
        "-f",
        config.to_str().unwrap(),
        "-o",
        archive.to_str().unwrap(),
    ]);
    assert!(
        !refused.status.success(),
        "follow source unexpectedly archived"
    );
    let diagnostic = String::from_utf8_lossy(&refused.stderr);
    assert!(
        diagnostic.contains("finite") && diagnostic.contains("follow"),
        "expected a finite-source refusal: {diagnostic}"
    );
    assert!(
        !archive.exists(),
        "refused follow archive must not be published"
    );
}

/// The native engine has no automatic, config-keyed dataset disk cache.
///
/// The cache policy (a recorded divergence from the oracle's mmap dataset
/// cache) declines the oracle's
/// default-on `~/.cache/aiperf/dataset_mmap` store; the explicit
/// `aiperf cache create` / `--dataset-cache-archive` flow covered above is the
/// only prepared-input reuse path.
///
/// This test is the executable form of that decision. It drives the real
/// native binary over a cache-eligible `raw_payload` dataset with the oracle's
/// cache root and both of its gates (`AIPERF_DATASET_MMAP_CACHE_DIR`,
/// `AIPERF_DATASET_MMAP_CACHE_ENABLED`) redirected into the tempdir, then
/// asserts the run executed and left no cache entry behind.
///
/// The absence check matches the oracle's on-disk shape: a `dataset_mmap`
/// directory name, 32-hex key directories, `.dat` payloads and `<key>.lock`
/// populate locks. A native cache with a different shape — for example a
/// 64-hex BLAKE3 key under `<cache_dir>/aiperf/datasets/<key>/snapshot.bin` —
/// would match none of these patterns and would not fail this test, so adding
/// one must retire this record with its own pin rather than assume this test
/// catches it.
///
/// The fixture is `raw_payload` on purpose: the oracle's store is gated to
/// trace/verbatim/weka datasets (`is_trace_or_verbatim_dataset`,
/// `oracles/aiperf-62510dc2b/src/aiperf/dataset/mmap_cache.py:215-236`, invoked
/// at `:943-944`), and `raw_payload` is one of them (`:201-212`). A
/// `single_turn` fixture would leave the pin vacuous — a faithful port of the
/// declined cache computes no key outside that set and would stay green.
#[test]
fn native_creates_no_automatic_dataset_disk_cache_entry() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let dataset_path = workdir.path().join("payloads.jsonl");
    fs::write(
        &dataset_path,
        concat!(
            "{\"model\":\"mock-model\",\"messages\":[{\"role\":\"user\",\"content\":\"one\"}]}\n",
            "{\"model\":\"mock-model\",\"messages\":[{\"role\":\"user\",\"content\":\"two\"}]}\n",
            "{\"model\":\"mock-model\",\"messages\":[{\"role\":\"user\",\"content\":\"three\"}]}\n",
        ),
    )
    .expect("write dataset fixture");
    let config = workdir.path().join("run.yaml");
    write_config_with_format(&config, &dataset_path, "mock-model", "raw_payload");

    // Redirect every root a native cache could resolve through: the oracle's
    // own `Path.home()` default, and the platform cache dirs a native port
    // would reach via `dirs::cache_dir()` (Linux `XDG_CACHE_HOME`, macOS
    // `~/Library/Caches`, Windows `%LOCALAPPDATA%`). The recursive walk below
    // covers all of them because each lives under `workdir`.
    let home = workdir.path().join("home");
    fs::create_dir(&home).expect("create an isolated HOME");
    let xdg_cache_home = workdir.path().join("xdg-cache");
    fs::create_dir(&xdg_cache_home).expect("create an isolated XDG_CACHE_HOME");
    let local_app_data = workdir.path().join("local-app-data");
    fs::create_dir(&local_app_data).expect("create an isolated LOCALAPPDATA");
    let oracle_cache_root = workdir.path().join("oracle-mmap-cache");
    let artifacts = workdir.path().join("artifacts");

    let output = Command::new(aiperf_bin())
        .arg("profile")
        .arg("-f")
        .arg(&config)
        .arg("--artifact-dir")
        .arg(&artifacts)
        .current_dir(workdir.path())
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", &xdg_cache_home)
        .env("LOCALAPPDATA", &local_app_data)
        .env("AIPERF_DATASET_MMAP_CACHE_DIR", &oracle_cache_root)
        .env("AIPERF_DATASET_MMAP_CACHE_ENABLED", "true")
        .output()
        .expect("spawn aiperf profile");
    assert!(
        output.status.success(),
        "native run failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    // Non-vacuity: the run really served the dataset, so the absence assertions
    // below are not satisfied by a run that did nothing.
    let records =
        fs::read_to_string(artifacts.join("profile_export.jsonl")).expect("read profiling records");
    assert_eq!(
        records
            .lines()
            .filter(|line| !line.trim().is_empty())
            .count(),
        3,
        "expected all three dataset rows to execute"
    );

    // The oracle's entry shape is `<root>/<32-hex>/{dataset.dat,index.dat,manifest.json}`,
    // with `<32-hex>.lock` populate locks and `.<32-hex>.tmp.<pid>` scratch
    // dirs beside it. Native must create none of it, under the redirected
    // root, any platform default root, or the CWD-relative native root.
    assert!(
        !oracle_cache_root.exists(),
        "native wrote the oracle mmap cache root {}",
        oracle_cache_root.display()
    );
    // `dirs::cache_dir()` resolves per platform, so assert every candidate
    // rather than the unix-shaped `~/.cache` alone.
    for default_root in [
        home.join(".cache/aiperf/dataset_mmap"),
        home.join("Library/Caches/aiperf/dataset_mmap"),
        xdg_cache_home.join("aiperf/dataset_mmap"),
        local_app_data.join("aiperf/dataset_mmap"),
    ] {
        assert!(
            !default_root.exists(),
            "native wrote a default dataset_mmap cache root {}",
            default_root.display()
        );
    }
    let mut cache_artifacts = Vec::new();
    find_dataset_cache_artifacts(workdir.path(), &mut cache_artifacts);
    assert!(
        cache_artifacts.is_empty(),
        "native created dataset cache artifacts: {cache_artifacts:?}"
    );
}

/// Whether `name` is a 32-character lowercase hex cache key.
fn is_cache_key(name: &str) -> bool {
    name.len() == 32
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Collects the oracle mmap cache's on-disk artifacts: its cache-root
/// directory name, the payload/manifest files inside a `<32-hex>` entry, and
/// the populate-lock / scratch names it writes beside the entries.
fn find_dataset_cache_artifacts(root: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let parent_is_entry = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|parent| parent.to_str())
            .is_some_and(is_cache_key);
        let is_cache_artifact = matches!(name.as_ref(), "dataset_mmap")
            || matches!(
                name.as_ref(),
                "dataset.dat" | "index.dat" | "dataset.dat.zst" | "index.dat.zst"
            )
            // `manifest.json` and `inputs.json` are also ordinary native
            // artifacts, so only count them inside a cache-key directory.
            || (parent_is_entry && matches!(name.as_ref(), "manifest.json" | "inputs.json"))
            // `<32-hex>.lock` populate lock.
            || (name.ends_with(".lock") && is_cache_key(name.trim_end_matches(".lock")))
            // `.<32-hex>.tmp.<pid>` scratch directory.
            || (name.starts_with('.')
                && name
                    .strip_prefix('.')
                    .and_then(|rest| rest.split_once(".tmp."))
                    .is_some_and(|(key, pid)| is_cache_key(key) && pid.parse::<u32>().is_ok()));
        if is_cache_artifact {
            found.push(path);
            continue;
        }
        if entry.file_type().is_ok_and(|file_type| file_type.is_dir()) {
            find_dataset_cache_artifacts(&path, found);
        }
    }
}

/// One Hermes request-only trace with `call_count` recorded calls.
fn hermes_request_only_trace(task: &str, call_count: usize) -> serde_json::Value {
    let turns = (0..call_count)
        .map(|index| {
            serde_json::json!({
                "prompt_tokens": 3,
                "uncached_prompt_tokens": 3,
                "completion_tokens": 4,
                "input_messages": [{"role": "user", "content": format!("request-{index}")}],
                "output_message": {"role": "assistant", "content": format!("recorded-{index}")},
                "prefill_s": 0.125,
                "decode_s": 0.25
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": task,
        "trial": 1,
        "tools": [],
        "turns": turns,
        "totals": {
            "prompt_tokens_peak": 3,
            "uncached_prompt_tokens": 3 * call_count,
            "completion_tokens": 4 * call_count,
            "prefill_s": 0.125 * call_count as f64,
            "decode_s": 0.25 * call_count as f64,
            "total_s": 0.375 * call_count as f64
        }
    })
}

fn write_request_only_config(config_path: &Path, trace_dir: &Path) {
    fs::write(
        config_path,
        format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "benchmark:\n",
                "  model: mock-model\n",
                "  endpoint: {{url: \"127.0.0.1:9\", type: chat, streaming: true}}\n",
                "  tokenizer: {{name: builtin}}\n",
                "  transport: {{type: dry_run, clock: sim, ttft_ms: 5, itl_ms: 1}}\n",
                "  dataset:\n",
                "    type: file\n",
                "    format: agent_recording\n",
                "    path: {trace_dir}\n",
                "    sampling: sequential\n",
                "    graph:\n",
                "      source_format: hermes\n",
                "  phases: {{type: concurrency, concurrency: 1, sessions: 2}}\n",
            ),
            trace_dir = trace_dir.display(),
        ),
    )
    .expect("write request-only Config-v2 fixture");
}

fn profile_record_count(artifacts: &Path) -> usize {
    let records = fs::read_to_string(artifacts.join("profile_export.jsonl"))
        .expect("run must publish profile records");
    let mut count = 0usize;
    for line in records.lines().filter(|line| !line.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line).expect("record json");
        assert!(record["error"].is_null(), "record errored: {record}");
        count += 1;
    }
    count
}

/// A request-only (Hermes) replay corpus captured by `aiperf cache create` and
/// profiled from that archive runs with the executed-phase policy lowering
/// applies: the `sessions` budget shaped the captured bundle (two traces, three
/// recorded calls) and is cleared on the archive path, so the run issues one
/// request per recorded call. A stale `sessions: 2` budget would stop the run
/// after two of the three single-call programs.
#[test]
fn request_only_replay_cache_create_then_profile_archive_counts_per_recorded_call() {
    let workdir = tempfile::tempdir().expect("tempdir");
    let traces = workdir.path().join("traces");
    fs::create_dir(&traces).unwrap();
    // Sorted ingestion order: a-task (1 call), b-task (2 calls), c-task (1 call).
    for (name, calls) in [("a-task", 1usize), ("b-task", 2), ("c-task", 1)] {
        fs::write(
            traces.join(format!("{name}.json")),
            serde_json::to_vec(&hermes_request_only_trace(name, calls)).unwrap(),
        )
        .unwrap();
    }
    let config = workdir.path().join("request-only.yaml");
    write_request_only_config(&config, &traces);
    let archive = workdir.path().join("prepared.tar.zst");

    let create = Command::new(aiperf_bin())
        .args(["cache", "create", "-f"])
        .arg(&config)
        .arg("-o")
        .arg(&archive)
        .output()
        .expect("spawn aiperf cache create");
    assert!(
        create.status.success(),
        "request-only cache create failed: {}\n{}",
        String::from_utf8_lossy(&create.stdout),
        String::from_utf8_lossy(&create.stderr),
    );
    assert!(archive.exists(), "cache create must write the archive");

    // Control: a fresh run (no archive) of the same config.
    let fresh_artifacts = workdir.path().join("fresh");
    let fresh = Command::new(aiperf_bin())
        .arg("profile")
        .arg("-f")
        .arg(&config)
        .arg("--artifact-dir")
        .arg(&fresh_artifacts)
        .output()
        .expect("spawn fresh aiperf profile");
    assert!(
        fresh.status.success(),
        "fresh request-only profile failed: {}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    let fresh_count = profile_record_count(&fresh_artifacts);
    assert_eq!(
        fresh_count, 3,
        "sessions: 2 keeps a-task and b-task, three recorded calls"
    );

    // Profile from the archive alone: the source traces are gone.
    fs::remove_dir_all(&traces).expect("delete the original trace source");
    let archived_artifacts = workdir.path().join("archived");
    let archived = Command::new(aiperf_bin())
        .arg("profile")
        .arg("-f")
        .arg(&config)
        .arg("--dataset-cache-archive")
        .arg(&archive)
        .arg("--artifact-dir")
        .arg(&archived_artifacts)
        .output()
        .expect("spawn aiperf profile --dataset-cache-archive");
    assert!(
        archived.status.success(),
        "archive-backed request-only profile failed: {}\n{}",
        String::from_utf8_lossy(&archived.stdout),
        String::from_utf8_lossy(&archived.stderr),
    );
    assert_eq!(
        profile_record_count(&archived_artifacts),
        fresh_count,
        "the archive path must clear the stale sessions budget and count per recorded call"
    );
}
