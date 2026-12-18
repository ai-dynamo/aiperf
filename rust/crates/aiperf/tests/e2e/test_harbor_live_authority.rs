// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Metadata-first, source-only `eval dataset` CLI coverage: invalid metadata
//! refuses before Git or artifact creation, and source commands never parse
//! task-authored live authority.
//!
//! Synthetic fixtures do not provision Docker, contact a model, or prove scored benchmarks.

#![cfg(target_os = "linux")]

use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use aiperf_eval::model::wire::package::NativeGraphProfile;
use aiperf_eval::source::import::resolve_metadata_lock;
use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

use serde_json::{Value, json};

use crate::common::exec_binary;

const PRIVATE_CANARY: &str = "authority-regression-private-canary";
const TASK_URL: &str = "https://example.invalid/authority-source.git";
const NATIVE_MANIFEST: &str = r#"schema_version = "1.1"
[task]
name = "synthetic/authority-native"
[environment]
network = "no-network"
[agent]
network = "no-network"
[native_graph]
profile = "native_graph"
program = "agent_graph.json"
model_bindings = "models.toml"
adapter_manifest = "adapters.toml"
"#;
const EXTERNAL_MANIFEST: &str = r#"schema_version = "1.1"
[task]
name = "synthetic/authority-external"
[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "terminal_v1"
[verifier]
environment_mode = "separate"
"#;
const GRAPH: &str = r#"{
  "schema_version": "1.0", "trace_id": "synthetic-authority", "stage_bound": 1,
  "channels": { "output": { "type": "messages", "reducer": "add_messages" } },
  "nodes": [{ "id": "model", "kind": "model", "binding": "primary", "output": "output", "streaming": false }],
  "edges": [{ "source": "START", "target": "model" }, { "source": "model", "target": "END" }],
  "terminal_outputs": []
}"#;
const MODELS: &str = r#"[[model_bindings]]
id = "primary"
endpoint_profile_id = "provider-default"
endpoint_factory_id = "chat"
transport_factory_id = "http"
model = "synthetic-authority-model"
urls = ["https://example.invalid/v1"]
streaming = false
request_timeout_ms = 1000
capture = "metadata"
[model_bindings.tokenizer]
type = "local"
name = "builtin"
revision = "main"
apply_chat_template = false
[model_bindings.generation]
"#;

struct Fixture {
    root: PathBuf,
    policy: PathBuf,
    runtime: PathBuf,
    bin: PathBuf,
    process_marker: PathBuf,
}

impl Fixture {
    fn new(root: &Path) -> Self {
        let fixture = Self {
            root: root.to_owned(),
            policy: root.join("live-policy.toml"),
            runtime: root.join("model-runtime.toml"),
            bin: root.join("bin"),
            process_marker: root.join("unexpected-process"),
        };
        fs::create_dir(&fixture.bin).unwrap();
        // Poisoned controls make reading a competing authority observable without network access.
        fs::write(&fixture.policy, PRIVATE_CANARY).unwrap();
        fs::write(&fixture.runtime, PRIVATE_CANARY).unwrap();
        for executable in ["docker", "git"] {
            let path = fixture.bin.join(executable);
            fs::write(
                &path,
                "#!/bin/sh\nprintf attempted > \"$AIPERF_AUTHORITY_PROCESS_TRIPWIRE\"\nexit 91\n",
            )
            .unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fixture
    }

    fn command(&self) -> Command {
        let mut command = Command::new(exec_binary());
        command
            .current_dir(&self.root)
            .env("PATH", &self.bin)
            .env("AIPERF_AUTHORITY_PROCESS_TRIPWIRE", &self.process_marker)
            .env("OPENAI_API_KEY", PRIVATE_CANARY);
        command
    }

    fn assert_no_execution(&self, output: &Output) {
        assert!(
            !self.process_marker.exists(),
            "external process invoked: {output:?}"
        );
        for artifact in [
            "aiperf-eval-lifecycle.json",
            "records.jsonl",
            "playback",
            "details.json",
        ] {
            assert!(!self.root.join(artifact).exists(), "unexpected {artifact}");
        }
        for bytes in [&output.stdout, &output.stderr] {
            assert!(
                !String::from_utf8_lossy(bytes).contains(PRIVATE_CANARY),
                "private input leaked: {output:?}"
            );
        }
    }

    /// Dataset/authority refusals past flag parsing exit 1.
    fn assert_refused(&self, output: &Output, category: &str) {
        assert_eq!(
            output.status.code(),
            Some(1),
            "expected CLI refusal: {output:?}"
        );
        assert!(
            output.stdout.is_empty(),
            "admission emitted a result: {output:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(category), "missing {category:?}: {stderr}");
        self.assert_no_execution(output);
    }
}

fn write_task(task: &Path, manifest: &str) {
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    fs::write(task.join("task.toml"), manifest).unwrap();
    fs::write(
        task.join("instruction.md"),
        "Synthetic authority fixture only.\n",
    )
    .unwrap();
    fs::write(
        task.join("environment/Dockerfile"),
        "FROM scratch\nWORKDIR /work\n",
    )
    .unwrap();
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 92\n").unwrap();
}

fn write_native_task(task: &Path, profile: NativeGraphProfile) {
    match profile {
        NativeGraphProfile::NativeGraph => {
            write_task(task, NATIVE_MANIFEST);
            fs::write(task.join("agent_graph.json"), GRAPH).unwrap();
            fs::write(task.join("models.toml"), MODELS).unwrap();
            fs::write(task.join("adapters.toml"), "").unwrap();
        }
        NativeGraphProfile::ExternallyDriven => {
            write_task(task, EXTERNAL_MANIFEST);
            fs::create_dir(task.join("tools")).unwrap();
            fs::write(task.join("tools/driver.sh"), "#!/bin/sh\nexit 93\n").unwrap();
            fs::write(
                task.join("adapters.toml"),
                r#"[[adapters]]
id = "driver-adapter"
role = "driver"
argv = ["tools/driver.sh"]
executable = "tools/driver.sh"
"#,
            )
            .unwrap();
        }
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy()).unwrap())
        .unwrap();
    assert_eq!(imported.package.native_graph().unwrap().profile(), profile);
}

#[test]
fn source_acquisition_rejects_invalid_metadata_before_git_or_artifact_creation() {
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(root.path());
    let lock = root.path().join("invalid-lock.json");
    fs::write(&lock, "{}").unwrap();
    let artifact = root.path().join("source-artifact");
    let output = fixture
        .command()
        .args(["eval", "dataset", "acquire", "--lock"])
        .arg(&lock)
        .arg("--repository")
        .arg(format!(
            "{TASK_URL}={}",
            root.path().join("missing-repository").display()
        ))
        .args([
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--output",
        ])
        .arg(&artifact)
        .output()
        .unwrap();
    fixture.assert_refused(&output, "invalid dataset lock JSON");
    assert!(
        !artifact.exists(),
        "invalid metadata created a source artifact"
    );
}

#[test]
fn metadata_and_source_commands_do_not_parse_task_authored_live_authority() {
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(root.path());
    let repository = root.path().join("repository");
    fs::create_dir(&repository).unwrap();
    let task = repository.join("task");
    write_native_task(&task, NativeGraphProfile::NativeGraph);
    // Keep a declared authority but remove executability: source acquisition must stay preparse.
    fs::write(task.join("agent_graph.json"), "not a graph program\n").unwrap();
    fs::write(task.join("models.toml"), "not a model manifest\n").unwrap();
    let git = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .map(|path| path.join("git"))
        .find(|path| path.is_file())
        .expect("installed Git for the local pinned-source fixture");
    let run_git = |args: &[&str]| {
        let output = Command::new(&git)
            .arg("-C")
            .arg(&repository)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "synthetic Git fixture failed: {output:?}"
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };
    run_git(&["init", "--quiet"]);
    run_git(&["add", "task"]);
    run_git(&[
        "-c",
        "user.name=Synthetic Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "-m",
        "Synthetic authority source",
    ]);
    let registry = serde_json::to_vec(&json!([{
        "name": "synthetic-authority", "version": "1.0", "description": "Synthetic only",
        "tasks": [{"name": "task", "git_url": TASK_URL,
            "git_commit_id": run_git(&["rev-parse", "HEAD"]), "path": "task"}]
    }]))
    .unwrap();
    let metadata = resolve_metadata_lock(
        &registry,
        "https://example.invalid/authority-registry.git",
        &"a".repeat(40),
        "synthetic-authority",
        "1.0",
    )
    .unwrap();
    let lock = root.path().join("metadata-lock.json");
    fs::write(&lock, metadata.to_json_bytes().unwrap()).unwrap();
    let inspected_lock = fixture
        .command()
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&lock)
        .output()
        .unwrap();
    assert!(inspected_lock.status.success(), "{inspected_lock:?}");
    let raw: Value = serde_json::from_slice(&inspected_lock.stdout).unwrap();
    assert_eq!(
        raw,
        json!({
            "kind": "harbor-dataset-metadata-lock-v1", "name": "synthetic-authority",
            "version": "1.0", "task_count": 1, "digest": metadata.digest_sha256(),
            "registry_revision": "a".repeat(40)
        })
    );
    fixture.assert_no_execution(&inspected_lock);
    fs::remove_file(fixture.bin.join("git")).unwrap();
    std::os::unix::fs::symlink(&git, fixture.bin.join("git")).unwrap();
    let artifact = root.path().join("source-artifact");
    let acquired = fixture
        .command()
        .args(["eval", "dataset", "acquire", "--lock"])
        .arg(&lock)
        .arg("--repository")
        .arg(format!("{TASK_URL}={}", repository.display()))
        .args([
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--output",
        ])
        .arg(&artifact)
        .output()
        .unwrap();
    assert!(acquired.status.success(), "{acquired:?}");
    for path in [
        "task.toml",
        "agent_graph.json",
        "models.toml",
        "tests/test.sh",
    ] {
        assert_eq!(
            fs::read(artifact.join("tasks/00000000").join(path)).unwrap(),
            fs::read(task.join(path)).unwrap(),
            "source acquisition changed {path}"
        );
    }
    fs::remove_file(fixture.bin.join("git")).unwrap();
    fs::remove_dir_all(&repository).unwrap();
    let inspected_source = fixture
        .command()
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&lock)
        .arg("--artifact")
        .arg(&artifact)
        .output()
        .unwrap();
    assert!(inspected_source.status.success(), "{inspected_source:?}");
    let raw: Value = serde_json::from_slice(&acquired.stdout).unwrap();
    assert_eq!(
        raw,
        serde_json::from_slice::<Value>(&inspected_source.stdout).unwrap()
    );
    assert_eq!(raw.as_object().unwrap().len(), 5);
    assert_eq!(raw["kind"], "harbor-dataset-source-receipt-v1");
    assert_eq!(raw["metadata_lock_sha256"], metadata.digest_sha256());
    assert_eq!(raw["task_count"], 1);
    assert!(raw["total_source_bytes"].as_u64().unwrap() > 0);
    assert!(raw["total_source_entries"].as_u64().unwrap() > 0);
    for output in [&acquired, &inspected_source] {
        fixture.assert_no_execution(output);
    }
}
