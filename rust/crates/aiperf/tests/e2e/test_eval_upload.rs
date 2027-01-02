// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval upload` end-to-end against the loopback mock hub: an
//! exported-shape Harbor fixture tree is swept, the terminal
//! `aiperf.eval.upload/1` document is inspected raw, an unchanged re-upload
//! skips, a changed-content refusal exits 1 with the kind and zero
//! mutations, and a missing login fails closed.

#![cfg(unix)]

use std::process::Command;

use serde_json::{Value, json};

#[path = "../../../eval/tests/runs/support/upload_fixtures.rs"]
#[allow(dead_code)]
mod fixtures;
#[allow(unused_imports)]
use aiperf_test_support::mock_hub;

use fixtures::*;
use mock_hub::MockHub;

/// The aiperf binary pointed at the mock hub with a clean HOME.
fn native(hub: &MockHub, home: &std::path::Path) -> Command {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .env("HOME", home)
        .env("AIPERF_CACHE_DIR", home.join("cache"))
        .env("HARBOR_SUPABASE_URL", &hub.url)
        .env("HARBOR_API_KEY", API_KEY)
        .env("HARBOR_REGISTRY_WEBSITE_URL", "https://hub.example.test");
    command
}

/// Runs `eval upload` and returns (exit code, stdout JSON, stderr).
fn eval_upload(
    hub: &MockHub,
    home: &std::path::Path,
    job_dir: &std::path::Path,
) -> (i32, Value, String) {
    let output = native(hub, home)
        .args(["eval", "upload", &job_dir.to_string_lossy(), "-c", "1"])
        .output()
        .expect("eval upload runs");
    (
        output.status.code().unwrap_or(-1),
        serde_json::from_slice(&output.stdout).expect("stdout is one JSON document"),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn eval_upload_document_and_mock_state() {
    let hub = MockHub::start(API_KEY, orgs());
    let home = tempfile::tempdir().expect("home");
    let work = tempfile::tempdir().expect("work");
    let job_dir = work.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );

    let (code, document, stderr) = eval_upload(&hub, home.path(), &job_dir);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(document["schema_version"], "aiperf.eval.upload/1");
    assert_eq!(document["job_id"], job_id());
    assert_eq!(document["job_name"], "my-profile");
    assert_eq!(document["visibility"], "private");
    assert_eq!(document["owner_org"], "alice");
    assert_eq!(document["job_already_existed"], false);
    assert_eq!(document["uploaded"], 1);
    assert_eq!(document["skipped"], 0);
    assert_eq!(document["failed"], 0);
    assert_eq!(document["finalized"], true);
    assert_eq!(document["content_coverage"], "hub-record");
    assert!(document["content_uncovered"].is_array());
    assert_eq!(
        document["viewer_url"],
        format!("https://hub.example.test/jobs/{}", job_id())
    );
    assert!(stderr.contains("uploaded  task__rep-0"), "stderr: {stderr}");

    let job = hub.job_row(&job_id()).expect("job row");
    assert_eq!(job["visibility"], "private");
    assert!(
        hub.object(&format!("jobs/{}/job.tar.gz", job_id()))
            .is_some()
    );

    // An unchanged re-upload skips cleanly and discloses it.
    let (code, document, _) = eval_upload(&hub, home.path(), &job_dir);
    assert_eq!(code, 0);
    assert_eq!(document["job_already_existed"], true);
    assert_eq!(document["skipped"], 1);
    assert_eq!(document["uploaded"], 0);
    assert_eq!(document["visibility"], "private");
}

#[test]
fn eval_upload_changed_content_refusal_document() {
    let hub = MockHub::start(API_KEY, orgs());
    let home = tempfile::tempdir().expect("home");
    let work = tempfile::tempdir().expect("work");
    let job_dir = work.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let (code, _, _) = eval_upload(&hub, home.path(), &job_dir);
    assert_eq!(code, 0);

    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: Value =
        serde_json::from_slice(&std::fs::read(&result_path).expect("read")).expect("json");
    result["verifier_result"] = json!({"rewards": {"reward": 0.5}});
    std::fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();

    let (code, document, stderr) = eval_upload(&hub, home.path(), &job_dir);
    assert_eq!(code, 1, "a changed trial refuses with exit 1");
    assert_eq!(document["schema_version"], "aiperf.eval.upload/1");
    assert_eq!(document["refusal"]["kind"], "trial_records");
    assert_eq!(document["refusal"]["trials"], json!(["task__rep-0"]));
    assert_eq!(document["content_coverage"], "hub-record");
    assert!(stderr.contains("refused"), "stderr: {stderr}");
    // The refusal leaves zero server-side effects.
    for call in hub.calls() {
        let is_write = match call.method.as_str() {
            "PATCH" => true,
            "POST" => call.path != "/functions/v1/api-key-exchange",
            _ => false,
        };
        assert!(
            !is_write,
            "zero-mutation refusal, saw {} {}",
            call.method, call.path
        );
    }
}

#[test]
fn eval_upload_invalid_roots_report_raw_stderr_and_exit_one() {
    let hub = MockHub::start(API_KEY, orgs());
    let home = tempfile::tempdir().expect("home");
    let work = tempfile::tempdir().expect("work");
    let absent = work.path().join("absent job");
    let regular = work.path().join("regular file");
    std::fs::write(&regular, b"not a directory").expect("regular file");
    for path in [&absent, &regular] {
        let output = native(&hub, home.path())
            .args(["eval", "upload"])
            .arg(path)
            .output()
            .expect("eval upload runs");
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty(), "tree refusal has no document");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.starts_with("aiperf: eval upload: "), "{stderr}");
        assert!(
            stderr.contains(&format!("'{}'", path.display())),
            "{stderr}"
        );
        assert!(stderr.contains("is not a Harbor job directory"), "{stderr}");
        assert!(
            stderr.contains("<run>/exports/harbor/<profile>/"),
            "{stderr}"
        );
        assert!(!stderr.contains("does not contain result.json"), "{stderr}");
    }
    assert!(hub.calls().is_empty(), "local refusal stays pre-network");
}

/// An existing directory that is not a job directory names itself and its
/// remedy, and so does a job directory missing its `config.json`.
///
/// `eval upload` is routinely run in a loop over `exports/harbor/*`, so a
/// refusal that does not name the directory it inspected cannot be attributed
/// to the entry that failed.
#[test]
fn eval_upload_existing_dir_refusals_name_the_directory() {
    let hub = MockHub::start(API_KEY, orgs());
    let home = tempfile::tempdir().expect("home");
    let work = tempfile::tempdir().expect("work");

    // The export root: an existing directory holding per-profile job
    // directories, not a job directory itself.
    let export_root = work.path().join("exports-harbor");
    std::fs::create_dir(&export_root).expect("export root");
    let output = native(&hub, home.path())
        .args(["eval", "upload"])
        .arg(&export_root)
        .output()
        .expect("eval upload runs");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty(), "tree refusal has no document");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.starts_with("aiperf: eval upload: "), "{stderr}");
    assert!(
        stderr.contains(&format!("'{}'", export_root.display())),
        "the refusal must name the directory it inspected: {stderr}"
    );
    assert!(
        stderr.contains("does not contain result.json"),
        "the export root is an existing directory without artifacts: {stderr}"
    );
    assert!(
        stderr.contains("<run>/exports/harbor/<profile>/"),
        "the refusal must name where job directories are written: {stderr}"
    );

    // A job directory whose `config.json` is missing (a partially written
    // export): `result.json` is present, so the refusal must name the config
    // document, the directory and what a complete job directory holds.
    let job_dir = work.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    std::fs::remove_file(job_dir.join("config.json")).expect("remove config.json");
    let output = native(&hub, home.path())
        .args(["eval", "upload"])
        .arg(&job_dir)
        .output()
        .expect("eval upload runs");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty(), "tree refusal has no document");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.starts_with("aiperf: eval upload: "), "{stderr}");
    assert!(
        stderr.contains(&format!("'{}'", job_dir.display())),
        "the refusal must name the directory it inspected: {stderr}"
    );
    assert!(
        stderr.contains("does not contain config.json"),
        "the refusal must name the missing document: {stderr}"
    );
    assert!(
        !stderr.contains("does not contain result.json"),
        "result.json is present, so naming it would be false: {stderr}"
    );
    assert!(
        stderr.contains("<run>/exports/harbor/<profile>/"),
        "the refusal must name where job directories are written: {stderr}"
    );

    // Both refusals are local: nothing was sent.
    assert!(hub.calls().is_empty(), "local refusal stays pre-network");
}

#[test]
fn eval_upload_metadata_error_does_not_claim_absence() {
    let hub = MockHub::start(API_KEY, orgs());
    let home = tempfile::tempdir().expect("home");
    let work = tempfile::tempdir().expect("work");
    let root = work.path().join("loop-root");
    std::os::unix::fs::symlink(&root, &root).expect("root loop");
    let output = native(&hub, home.path())
        .args(["eval", "upload"])
        .arg(&root)
        .output()
        .expect("eval upload runs");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("cannot inspect Harbor job path"),
        "{stderr}"
    );
    assert!(stderr.contains(&root.display().to_string()), "{stderr}");
    assert!(!stderr.contains("does not exist"), "{stderr}");
    assert!(hub.calls().is_empty());
}

#[test]
fn eval_upload_requires_login() {
    let hub = MockHub::start(API_KEY, orgs());
    let home = tempfile::tempdir().expect("home");
    let work = tempfile::tempdir().expect("work");
    let job_dir = work.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );

    let output = native(&hub, home.path())
        .args(["eval", "upload", &job_dir.to_string_lossy()])
        .env_remove("HARBOR_API_KEY")
        .output()
        .expect("eval upload runs");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("not logged in to Harbor Hub"),
        "stderr: {stderr}"
    );
    assert!(
        hub.calls().is_empty(),
        "a missing login never reaches the mock"
    );
}

/// The `eval run --upload` composition smoke (document path): an authored
/// public-visibility suite runs end to end and the end-of-run sweep lands
/// on the mock hub; a dead Hub degrades the preflight and the suite's exit
/// code is preserved; a rejected login stops the run before any trial.
#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
mod run_upload_smoke {
    use super::*;
    use crate::common::AIPerfHarness;
    use aiperf_mock_server::MockServerConfig;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::process::Command;

    /// The single-task archive fixture (the scored harness's `known-good`
    /// swe-style task): task.toml + instruction + the fake-runtime image and
    /// verifier expectation.
    fn task_archive() -> (Vec<u8>, String) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/harbor_samples/swe-style/known-good");
        let mut files = BTreeMap::new();
        for name in [
            "task.toml",
            "instruction.md",
            "environment/Dockerfile",
            "environment/buggy.txt",
            "environment/case.txt",
            "solution/gold.txt",
            "tests/test.sh",
        ] {
            files.insert(name, std::fs::read(root.join(name)).unwrap());
        }
        // The scored harness's admission patches: unenforced resource
        // requests (storage -1M) and the /app workdir.
        let manifest = String::from_utf8(files["task.toml"].clone()).unwrap();
        files.insert(
            "task.toml",
            manifest
                .replace(
                    "[environment]\n",
                    "[environment]\ncpus = 0.5\nmemory = '0G'\nstorage = '-1M'\n",
                )
                .replace("workdir = \"/work\"\n", "")
                .into_bytes(),
        );
        let dockerfile = String::from_utf8(files["environment/Dockerfile"].clone()).unwrap();
        files.insert(
            "environment/Dockerfile",
            dockerfile
                .replace("WORKDIR /work", "WORKDIR /app")
                .into_bytes(),
        );
        files.insert(
            "environment/fake-image.json",
            serde_json::to_vec(
                &json!({"task": "hub-fixture", "workdir": "/app", "files": {"answer.txt": "41"}}),
            )
            .unwrap(),
        );
        files.insert(
            "tests/fake-expect.json",
            serde_json::to_vec(&json!({"answer.txt": "42"})).unwrap(),
        );
        let mut hash = Sha256::new();
        let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
            Vec::new(),
            flate2::Compression::default(),
        ));
        for (name, bytes) in files {
            hash.update(name.as_bytes());
            hash.update([0]);
            hash.update(format!("{:x}", Sha256::digest(&bytes)).as_bytes());
            hash.update(b"\n");
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            archive
                .append_data(&mut header, name, bytes.as_slice())
                .unwrap();
        }
        (
            archive.into_inner().unwrap().finish().unwrap(),
            format!("{:x}", hash.finalize()),
        )
    }

    /// The authored public document for the fixture task.
    fn document(exported: &std::path::Path, inference_url: &str) -> String {
        format!(
            "schema: aiperf.eval/1\n\
             dataset:\n\
             \x20 kind: harbor\n\
             \x20 lock: {}\n\
             \x20 visibility: public\n\
             \x20 fetch: false\n\
             \x20 max_source_bytes: 18446744073709551615\n\
             \x20 max_source_entries: 18446744073709551615\n\
             \x20 tasks: [first]\n\
             endpoint_profiles:\n\
             \x20 default:\n\
             \x20   type: chat\n\
             \x20   urls: [\"{inference_url}/v1\"]\n\
             \x20   model: gpt-4o\n\
             \x20   streaming: true\n\
             agent:\n\
             \x20 kind: native\n\
             \x20 preset: aiperf-shell-v1\n\
             \x20 sampling:\n\
             \x20   temperature: 0.0\n\
             \x20   max_output_tokens: 4096\n\
             sandbox: {{}}\n\
             run:\n\
             \x20 repetitions: 1\n",
            exported.join("dataset.lock.json").to_string_lossy(),
        )
    }

    /// Seeds the mock's dataset fixture, downloads the lock through it, and
    /// returns (home, harness, config path, fake runtime path).
    async fn prepared_run(
        upload_hub: &MockHub,
    ) -> (
        tempfile::TempDir,
        AIPerfHarness,
        std::path::PathBuf,
        std::path::PathBuf,
    ) {
        let (archive, hash) = task_archive();
        upload_hub.seed_dataset(archive, &hash);
        let home = tempfile::tempdir().unwrap();
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 2,
            no_tokenizer: true,
            chat_bash_script: true,
            chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
            ..MockServerConfig::default()
        })
        .await;
        let exported = home.path().join("input");
        let output = native(upload_hub, home.path())
            .args([
                "eval",
                "dataset",
                "download",
                "example/suite@latest",
                "-o",
                exported.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "download: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let yaml = document(&exported, &harness.mock.url);
        let config = home.path().join("run.yaml");
        std::fs::write(&config, yaml).unwrap();
        let fake = home.path().join("runtime.json");
        std::fs::write(
            &fake,
            serde_json::to_vec(&json!({"image_store": home.path().join("image-store.json")}))
                .unwrap(),
        )
        .unwrap();
        (home, harness, config, fake)
    }

    /// The aiperf binary for a document run with the given hub env.
    fn run_command(
        home: &std::path::Path,
        config: &std::path::Path,
        fake: &std::path::Path,
        hub_url: &str,
        api_key: &str,
    ) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .env("HOME", home)
            .env("AIPERF_CACHE_DIR", home.join("cache"))
            .env("HARBOR_SUPABASE_URL", hub_url)
            .env("HARBOR_API_KEY", api_key)
            .env("HARBOR_REGISTRY_WEBSITE_URL", "https://hub.example.test")
            .env("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME", fake)
            .args(["eval", "run"])
            .arg(config)
            .args([
                "-o",
                &home.join("jobs").to_string_lossy(),
                "--upload",
                "--ui",
                "none",
            ]);
        command
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn eval_run_upload_composes_per_profile_upload() {
        let upload_hub = MockHub::start(API_KEY, orgs());
        let (home, _harness, config, fake) = prepared_run(&upload_hub).await;
        let output = run_command(home.path(), &config, &fake, &upload_hub.url, API_KEY)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Uploaded to Harbor Hub"),
            "stderr: {stderr}"
        );

        // The job row is finalized with the archive published, per profile.
        let suite: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let run_dir = suite["run_dir"].as_str().unwrap().to_owned();
        let exports = std::path::Path::new(&run_dir).join("exports/harbor");
        let profile = std::fs::read_dir(&exports)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let job_result: serde_json::Value =
            serde_json::from_slice(&std::fs::read(profile.join("result.json")).unwrap()).unwrap();
        let job_id = job_result["id"].as_str().unwrap().to_owned();
        let job = upload_hub.job_row(&job_id).expect("job row on the hub");
        assert!(!job["archive_path"].is_null(), "job finalized: {job}");
        assert!(
            upload_hub
                .object(&format!("jobs/{job_id}/job.tar.gz"))
                .is_some()
        );
        let trials: Vec<String> = std::fs::read_dir(&profile)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .filter_map(|path| {
                let bytes = std::fs::read(path.join("result.json")).ok()?;
                serde_json::from_slice::<serde_json::Value>(&bytes)
                    .ok()?
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect();
        assert_eq!(trials.len(), 1);
        let trial = upload_hub
            .trial_row(&trials[0])
            .expect("trial row on the hub");
        assert!(!trial["archive_path"].is_null(), "trial finalized: {trial}");
        assert!(
            upload_hub
                .object(&format!("trials/{}/trial.tar.gz", trials[0]))
                .is_some()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn eval_run_upload_failure_preserves_suite_exit() {
        let upload_hub = MockHub::start(API_KEY, orgs());
        let (home, _harness, config, fake) = prepared_run(&upload_hub).await;
        // The Hub is dead for the run: the preflight degrades ("Will
        // batch-upload at end"), the suite still runs (the lock is local and
        // fetch is disabled), and the failed end upload only warns.
        let output = run_command(home.path(), &config, &fake, "http://127.0.0.1:1", API_KEY)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "the suite's exit code is preserved: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("batch-upload at end") || stderr.contains("upload failed"),
            "stderr: {stderr}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn eval_run_upload_rejected_login_stops_before_trials() {
        let good_hub = MockHub::start(API_KEY, orgs());
        let (home, _harness, config, fake) = prepared_run(&good_hub).await;
        let upload_hub = MockHub::start("sk-harbor-other_secret", orgs());
        let output = run_command(home.path(), &config, &fake, &upload_hub.url, API_KEY)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("rejected") || stderr.contains("log in"),
            "stderr: {stderr}"
        );
        assert!(
            upload_hub
                .calls()
                .iter()
                .all(|call| call.path.starts_with("/rest/v1/")
                    || call.path == "/functions/v1/api-key-exchange"),
            "the preflight failure stops the run before any table write"
        );
        assert!(
            upload_hub
                .calls()
                .iter()
                .all(|call| !call.path.starts_with("/rest/v1/job")
                    && !call.path.starts_with("/rest/v1/trial")),
            "no write-plane calls happened"
        );
        assert!(!home.path().join("jobs").exists());
    }
}
