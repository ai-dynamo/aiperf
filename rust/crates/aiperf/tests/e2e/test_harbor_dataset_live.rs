// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Manual two-task dataset journey: lock creation (`aiperf eval dataset
//! lock`) -> one `aiperf eval run` suite over both locked members -> raw
//! `results.jsonl`, compared with the committed goldens. Synthetic
//! fixture content, not SWE corpus content.
//!
//! The members are `zeta` (ordinal 0, scores 1) and `alpha`
//! (ordinal 1, scores 0), rebuilt as `/testbed`-native packages for the
//! native aiperf-shell preset (a Git base in the image, the `bash` tool, fresh
//! verification of the frozen patch). Names, ordinals and expected rewards
//! match the committed goldens; the lock digest is specific to these
//! package bytes.
//! Authored and ignored coverage is not Docker execution proof or upstream
//! image attestation.

#![cfg(target_os = "linux")]

use crate::git_fixture::git;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
};

use aiperf_eval::model::wire::import::HarborDatasetLockV1;
use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use crate::common::{AIPerfHarness, RunResult};

const MODEL: &str = "fixture-model";
const TASK_URL: &str = "https://example.invalid/dataset-tasks.git";
const REGISTRY_URL: &str = "https://example.invalid/registry.git";
const NAMES: [&str; 2] = ["zeta", "alpha"];
const CONTENT: &str = "written-by-tool";
/// The scripted agent's one `bash` call (the workdir is `/testbed`).
const SHELL: &str =
    "test ! -e result.txt && printf %s written-by-tool > result.txt && printf ordinary-tool-done";
const DOCKERFILE: &str = "FROM alpine:3.20\nRUN apk add --no-cache git \\\n && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier\nWORKDIR /testbed\nRUN printf 'synthetic dataset fixture\\n' > README \\\n && git init -q && git add -A \\\n && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base\n";
static DOCKER_E2E_LOCK: Mutex<()> = Mutex::new(());

#[tokio::test]
#[ignore = "requires explicitly authorized shared Docker window, the static command authority, alpine:3.20 and apk network access at image build; never run automatically"]
async fn two_task_dataset_single_cli_run_has_independent_attempts_and_raw_score_lineage() {
    // Explicit manual proof opt-in retains this synthetic fixture even on assertion failure.
    // The unique private root is never reused; normal runs still clean up with TempDir.
    let temporary = match std::env::var_os("AIPERF_PROOF_PARENT") {
        Some(parent) => tempfile::Builder::new()
            .prefix("two-task-proof-")
            .tempdir_in(parent)
            .unwrap(),
        None => tempfile::tempdir().unwrap(),
    };
    let proof_root = std::env::var_os("AIPERF_PROOF_PARENT").map(|_| {
        let path = temporary.path().to_owned();
        eprintln!("B1_DURABLE_PROOF_ROOT={}", path.display());
        path
    });
    let temporary = if proof_root.is_some() {
        let path = temporary.keep();
        ProofRoot::Retained(path)
    } else {
        ProofRoot::Temporary(temporary)
    };
    let tasks = temporary.path().join("tasks repository");
    let registry = temporary.path().join("registry repository");
    for repository in [&tasks, &registry] {
        fs::create_dir(repository).unwrap();
        git(repository, &["init", "--quiet", "--object-format=sha1"]);
    }
    let instructions = NAMES
        .iter()
        .map(|name| format!("Synthetic {name}: create /testbed/result.txt containing written-by-tool, then submit.\n"))
        .collect::<Vec<_>>();
    for (ordinal, name) in NAMES.iter().enumerate() {
        write_task(
            &tasks.join("tasks").join(name),
            name,
            &instructions[ordinal],
            ordinal == 0,
        );
    }
    let task_revision = commit(&tasks, "tasks");
    let registry_bytes = serde_json::to_vec(&json!([{
        "name": "synthetic", "version": "1.0", "description": "two-task live CLI fixture",
        "tasks": NAMES.iter().map(|name| json!({
            "name": name, "git_url": TASK_URL, "git_commit_id": task_revision,
            "path": format!("tasks/{name}")
        })).collect::<Vec<_>>()
    }]))
    .unwrap();
    fs::write(registry.join("registry.json"), &registry_bytes).unwrap();
    let registry_revision = commit(&registry, "registry.json");
    let before = source_tree(&tasks.join("tasks"));

    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec![SHELL.to_owned()],
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    assert!(harness.mock.url.starts_with("http://127.0.0.1:"));
    // The harness sends a captured /health readiness probe before returning.
    let startup_requests = harness.mock.state.request_captures().len();
    // All following CLI journeys are synchronous; do not hold this guard across an await.
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let lock_path = temporary.path().join("dataset-lock.json");
    let acquisition = harness.run_no_server(&format!(
        "eval dataset lock -o \"{}\" --repository \"{TASK_URL}={}\" --max-source-bytes 1048576 --max-source-entries 100 --harbor-dataset synthetic@1.0 --registry-repository \"{}\" --registry-url {REGISTRY_URL} --registry-revision {registry_revision}",
        lock_path.display(),
        tasks.display(),
        registry.display(),
    ));
    persist_cli_evidence(proof_root.as_deref(), "acquisition", &acquisition);
    assert!(
        acquisition.success(),
        "stdout={}\nstderr={}",
        acquisition.stdout,
        acquisition.stderr
    );
    let acquired: Value = serde_json::from_str(&acquisition.stdout).unwrap();
    assert_eq!(acquired["kind"], "harbor-dataset-lock-v1");
    assert_eq!(acquired["member_count"], 2);
    assert_eq!(
        harness.mock.state.request_captures().len(),
        startup_requests,
        "acquisition must not add requests after harness readiness"
    );
    let lock_bytes = fs::read(&lock_path).unwrap();
    let lock = HarborDatasetLockV1::from_json_bytes(&lock_bytes).unwrap();
    assert_eq!(lock.members().len(), 2);

    // Reuse must not consult/re-resolve registry HEAD. Both members run in ONE
    // `eval run` invocation, each in its own trial and environments.
    fs::rename(&registry, temporary.path().join("registry-unavailable")).unwrap();
    let config = temporary.path().join("eval.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [{names}]
endpoint_profiles:
  provider-default: {{ urls: ["{url}/v1"], model: "{MODEL}", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 6, wall_time_seconds: 120 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 256 }}
sandbox: {{ verifier_egress: none }}
run:
  seed: 17
  retry: {{ max_trials: 1 }}
  concurrency: {{ trials: 1 }}
"#,
            lock = lock_path.display(),
            tasks = tasks.display(),
            names = NAMES.join(", "),
            url = harness.mock.url,
        ),
    )
    .unwrap();
    let config_bytes = fs::read(&config).unwrap();
    let run_dir = temporary.path().join("dataset-run");
    let invocation = format!(
        "eval run \"{}\" -o \"{}\"",
        config.display(),
        run_dir.display()
    );
    let execution = harness.run_no_server(&invocation);
    persist_cli_evidence(proof_root.as_deref(), "execution", &execution);
    persist_model_requests(proof_root.as_deref(), &harness);
    assert!(
        execution.success(),
        "exit={}\nstdout={}\nstderr={}",
        execution.exit_code,
        execution.stdout,
        execution.stderr
    );
    let summary: Value =
        serde_json::from_str(execution.stdout.trim()).expect("entire stdout is one suite summary");
    assert_eq!(summary["schema_version"], "aiperf.eval.run-summary/1");
    assert_eq!(summary["scope"], "multi_trial");
    assert_eq!(summary["complete"], true);
    assert_eq!(summary["counts"]["repetitions"], 2);
    assert_eq!(fs::read(&lock_path).unwrap(), lock_bytes);

    // The same selected members and per-task rewards as the
    // committed goldens.
    let golden = read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/harbor_s6a/goldens/dataset-live.flat.json"),
    );
    let results = results(&run_dir);
    assert_eq!(
        selected_members(&lock, &results),
        golden_members(&golden),
        "results.jsonl = {results:#?}"
    );
    assert_eq!(
        golden["selection_ordinals"],
        json!((0..NAMES.len()).collect::<Vec<_>>())
    );

    // Each member ran in its own trial: its own records, patch and fresh
    // verification, and an independent three-call model journey (bash plus
    // the submit double-confirm pair).
    let plan = read_json(&run_dir.join("plan.json"));
    assert_eq!(plan["kind"], "scheduled");
    assert_eq!(plan["lock_sha256"].as_str().unwrap(), lock.digest_sha256());
    let attempt_dirs: BTreeSet<String> = NAMES
        .iter()
        .map(|name| format!("trials/provider-default/{name}/rep-0/trial-0"))
        .collect();
    for directory in &attempt_dirs {
        let attempt = run_dir.join(directory);
        for file in [
            "trial.json",
            "records.jsonl",
            "patch.diff",
            "trajectory.jsonl",
            "verify-0/verification.json",
        ] {
            assert!(attempt.join(file).is_file(), "{directory}/{file}");
        }
        let patch = fs::read_to_string(attempt.join("patch.diff")).unwrap();
        assert!(patch.contains("+written-by-tool"), "{patch}");
        let verification = read_json(&attempt.join("verify-0/verification.json"));
        assert_eq!(verification["verification"]["kind"], "verified");
        assert_eq!(verification["verification"]["apply"], "index");
    }
    assert_chat_journeys(&harness, &instructions);
    assert_eq!(source_tree(&tasks.join("tasks")), before);
    assert_eq!(git(&tasks, &["status", "--porcelain"]), "");
    assert_eq!(fs::read(&config).unwrap(), config_bytes);
    assert!(!execution.stdout.contains("private-agent-state"));

    // An existing run directory refuses without any new model request or
    // changed raw results.
    let persisted = fs::read(run_dir.join("results.jsonl")).unwrap();
    let refused = harness.run_no_server(&invocation);
    persist_cli_evidence(proof_root.as_deref(), "refusal", &refused);
    persist_model_requests(proof_root.as_deref(), &harness);
    assert!(!refused.success());
    assert!(refused.stdout.is_empty());
    assert!(
        refused.stderr.contains("must not already exist"),
        "{}",
        refused.stderr
    );
    assert_eq!(fs::read(run_dir.join("results.jsonl")).unwrap(), persisted);
    assert_chat_journeys(&harness, &instructions);
}

enum ProofRoot {
    Temporary(tempfile::TempDir),
    Retained(PathBuf),
}

impl ProofRoot {
    fn path(&self) -> &Path {
        match self {
            Self::Temporary(root) => root.path(),
            Self::Retained(root) => root,
        }
    }
}

/// `results.jsonl`'s rows.
fn results(run_dir: &Path) -> Vec<Value> {
    fs::read_to_string(run_dir.join("results.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// `(ordinal, name, reward)` per selected member, from the raw results and
/// the lock's member order.
fn selected_members(lock: &HarborDatasetLockV1, results: &[Value]) -> Vec<(u64, String, f64)> {
    let mut members: Vec<(u64, String, f64)> = results
        .iter()
        .map(|row| {
            let name = row["task_id"].as_str().unwrap().to_owned();
            let ordinal = lock
                .members()
                .iter()
                .position(|member| member.name == name)
                .unwrap() as u64;
            assert_eq!(row["status"], "finished", "{row}");
            assert_eq!(row["classification"]["kind"], "scored", "{row}");
            (ordinal, name, row["reward"].as_f64().unwrap())
        })
        .collect();
    members.sort_by_key(|(ordinal, ..)| *ordinal);
    members
}

fn golden_members(golden: &Value) -> Vec<(u64, String, f64)> {
    golden["members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|member| {
            (
                member["ordinal"].as_u64().unwrap(),
                member["name"].as_str().unwrap().to_owned(),
                member["reward"].as_f64().unwrap(),
            )
        })
        .collect()
}

fn persist_cli_evidence(root: Option<&Path>, phase: &str, result: &RunResult) {
    if let Some(root) = root {
        fs::write(root.join(format!("{phase}.stdout")), &result.stdout).unwrap();
        fs::write(root.join(format!("{phase}.stderr")), &result.stderr).unwrap();
        fs::write(
            root.join(format!("{phase}.exit-code")),
            result.exit_code.to_string(),
        )
        .unwrap();
    }
}

fn persist_model_requests(root: Option<&Path>, harness: &AIPerfHarness) {
    if let Some(root) = root {
        // Only this test's synthetic bodies: no headers or external provider credentials.
        let requests = harness.mock.state.request_captures();
        let bodies = requests
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
            .collect::<Vec<_>>();
        fs::write(
            root.join("model-requests.json"),
            serde_json::to_vec_pretty(&bodies).unwrap(),
        )
        .unwrap();
    }
}

/// Two independent journeys: per member, a first call carrying only that
/// member's instruction, a call after the one `bash` result, then the
/// confirming submit call of the shell presets' double-confirm (Harbor
/// terminus_2 parity; `aiperf_engine::kernel::agent::runner`).
fn assert_chat_journeys(harness: &AIPerfHarness, instructions: &[String]) {
    let bodies = harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        bodies.len(),
        6,
        "two independent three-call journeys (bash + submit double-confirm pair), no retry"
    );
    let mut seen = BTreeMap::new();
    for body in &bodies {
        assert_eq!(body["model"], MODEL);
        assert_eq!(body["stream"], true);
        let messages = body["messages"].as_array().unwrap();
        let user = messages
            .iter()
            .find(|message| message["role"] == "user")
            .and_then(|message| message["content"].as_str())
            .unwrap_or_default()
            .to_owned();
        let member = instructions
            .iter()
            .position(|instruction| user.contains(instruction.trim()))
            .unwrap_or_else(|| panic!("a call carries one member's instruction: {user}"));
        assert!(
            !instructions
                .iter()
                .enumerate()
                .any(|(other, instruction)| other != member && user.contains(instruction.trim())),
            "each task starts without prior member conversation"
        );
        *seen.entry(member).or_insert(0) += 1;
        if let Some(tool) = messages.iter().find(|message| message["role"] == "tool") {
            assert!(
                tool["content"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("ordinary-tool-done"),
                "fresh workspace checks succeeded: {tool}"
            );
        }
    }
    assert_eq!(seen, BTreeMap::from([(0, 3), (1, 3)]));
}

fn write_task(task: &Path, name: &str, instruction: &str, is_positive: bool) {
    let manifest = format!(
        r#"schema_version = "1.0"
[task]
name = "synthetic/dataset-{name}"
description = "Synthetic live dataset fixture, not benchmark corpus content"
[metadata]
fixture = true
[environment]
workdir = "/testbed"
network = "no-network"
[agent]
timeout_sec = 60.0
[verifier]
timeout_sec = 30.0
"#
    );
    let expected = if is_positive {
        CONTENT
    } else {
        "different-verifier-target"
    };
    let verifier = format!(
        "#!/bin/sh\nset -eu\ntest -f /testbed/result.txt\nif [ \"$(cat /testbed/result.txt)\" = {expected} ]; then reward=1; else reward=0; fi\nmkdir -p /logs/verifier\nprintf '{{\"reward\":%s}}' \"$reward\" > /logs/verifier/reward.json\n"
    );
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    for (path, content) in [
        ("task.toml", manifest.as_str()),
        ("instruction.md", instruction),
        ("environment/Dockerfile", DOCKERFILE),
        ("tests/test.sh", verifier.as_str()),
    ] {
        fs::write(task.join(path), content).unwrap();
    }
}

fn commit(repository: &Path, path: &str) -> String {
    git(repository, &["add", "--", path]);
    git(
        repository,
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "synthetic live dataset fixture",
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn source_tree(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    fn visit(root: &Path, directory: &Path, entries: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap().to_owned();
            if entry.file_type().unwrap().is_dir() {
                entries.insert(relative, None);
                visit(root, &path, entries);
            } else {
                assert!(entry.file_type().unwrap().is_file());
                entries.insert(relative, Some(fs::read(path).unwrap()));
            }
        }
    }
    let mut entries = BTreeMap::new();
    visit(root, root, &mut entries);
    entries
}
