// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval images`, `aiperf eval eligibility` and a ledger-backed
//! `eval run` + `eval resume` through the real CLI on the in-memory fake
//! container runtime (`AIPERF_EVAL_FAKE_CONTAINER_RUNTIME`). Every command re-acquires the same lock and binds the
//! same members; only the container provider is the fake, whose image store
//! persists in a file so separate processes share the prepared images as a
//! daemon would. Every assertion reads raw output: the commands' stdout
//! JSON, `images.jsonl`, `eligibility.json` and `plan.json`.
//!
//! The members are synthetic: the fake image starts with `answer.txt = 41`.
//! `alpha`'s reference solution writes the value its verifier expects (the
//! oracle passes), `beta`'s writes a wrong one (the oracle fails), and
//! `gamma` has no solution. Their images hold uv 0.7.13 (proven), uv 0.9.9
//! (unproven) and no uv.

#![cfg(all(target_os = "linux", feature = "fake-container-runtime"))]

use crate::git_fixture::git;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

const TASK_URL: &str = "https://example.invalid/s6b-tasks.git";
const REGISTRY_URL: &str = "https://example.invalid/s6b-registry.git";
const FAKE_ENV: &str = "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME";
/// The scripted agent's command in the `eval run` suite.
const COMMAND: &str = "write answer.txt 42";
/// (member, the value its verifier expects, its reference solution).
const MEMBERS: [(&str, &str, Option<&str>); 3] = [
    ("alpha", "42", Some("write answer.txt 42")),
    ("beta", "0", Some("write answer.txt 1")),
    ("gamma", "42", None),
];
fn commit_all(repository: &Path) -> String {
    git(repository, &["add", "-A"]);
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
            "prepare fake-runtime fixture",
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

fn write(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn json_of(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "stdout is not one JSON document ({error}): stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn ledger_lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).expect("a complete ledger line"))
        .collect()
}

/// A task repository with the three members, a registry naming them, and a
/// lock created through `eval dataset lock`.
struct Fixture {
    root: tempfile::TempDir,
    tasks: PathBuf,
    lock: PathBuf,
    /// The fake's persisted image store, shared by every command.
    image_store: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        Self::with_base("alpine:3.20")
    }

    /// The members' Dockerfiles start `FROM <base>`; a
    /// `swebench/sweb.eval.x86_64.*` base pins them to `linux/amd64`.
    fn with_base(base: &str) -> Self {
        Self::with_task_steps(base, false)
    }

    fn with_task_steps(base: &str, has_steps: bool) -> Self {
        let root = tempfile::tempdir().unwrap();
        let tasks = root.path().join("tasks");
        fs::create_dir(&tasks).unwrap();
        git(&tasks, &["init", "--quiet", "--object-format=sha1"]);
        for (name, expected, solution) in MEMBERS {
            let task = tasks.join("tasks").join(name);
            let program = if has_steps && name == "alpha" {
                "multi_step_reward_strategy = 'mean'\nartifacts = ['/testbed/answer.txt']\n"
            } else {
                ""
            };
            let steps = if has_steps && name == "alpha" {
                "[[steps]]\nname = 'one'\n[steps.verifier]\ntimeout_sec = 5\n\
                 [[steps]]\nname = 'two'\n[steps.verifier]\ntimeout_sec = 9\n"
            } else {
                ""
            };
            write(
                &task.join("task.toml"),
                &format!(
                    "schema_version = \"1.0\"\n{program}[task]\nname = \"aiperf/s6b-{name}\"\n\
                     description = \"Synthetic fake-runtime member, not benchmark content\"\n\
                     [environment]\nworkdir = \"/testbed\"\nnetwork = \"no-network\"\n\
                     [agent]\ntimeout_sec = 300.0\n[verifier]\ntimeout_sec = 120.0\n{steps}"
                ),
            );
            write(
                &task.join("instruction.md"),
                "Make /testbed/answer.txt hold the answer.",
            );
            write(
                &task.join("environment/Dockerfile"),
                &format!("FROM {base}\nWORKDIR /testbed\n"),
            );
            write(
                &task.join("environment/fake-image.json"),
                &json!({ "task": name, "files": { "answer.txt": "41" } }).to_string(),
            );
            write(&task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n");
            write(
                &task.join("tests/fake-expect.json"),
                &json!({ "answer.txt": expected }).to_string(),
            );
            if let Some(solution) = solution {
                write(&task.join("solution/solve.sh"), &format!("{solution}\n"));
            }
            if has_steps && name == "alpha" {
                for (path, contents) in [
                    ("tests/fake-expect.json", r#"{"/testbed/answer.txt":"42"}"#),
                    ("steps/one/instruction.md", "Write the original answer."),
                    (
                        "steps/two/instruction.md",
                        "Retain the answer and add a marker.",
                    ),
                    (
                        "steps/one/solution/solve.sh",
                        "write /testbed/answer.txt 42\n",
                    ),
                    (
                        "steps/two/solution/solve.sh",
                        "write /testbed/marker.txt 43\n",
                    ),
                    ("steps/two/tests/test.sh", "exit 0\n"),
                    (
                        "steps/two/tests/fake-expect.json",
                        r#"{"/testbed/answer.txt":"42","/testbed/marker.txt":"43"}"#,
                    ),
                ] {
                    write(&task.join(path), contents);
                }
            }
        }
        let commit = commit_all(&tasks);
        let registry = root.path().join("registry");
        fs::create_dir(&registry).unwrap();
        git(&registry, &["init", "--quiet", "--object-format=sha1"]);
        let members: Vec<Value> = MEMBERS
            .iter()
            .map(|(name, _, _)| {
                json!({ "name": name, "git_url": TASK_URL, "git_commit_id": commit, "path": format!("tasks/{name}") })
            })
            .collect();
        write(
            &registry.join("registry.json"),
            &json!([{ "name": "s6b", "version": "1.0", "description": "prepare fake-runtime fixture", "tasks": members }])
                .to_string(),
        );
        let registry_revision = commit_all(&registry);
        let lock = root.path().join("s6b.lock.json");
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .current_dir(root.path())
        .args(["eval", "dataset", "lock", "-o"])
        .arg(&lock)
        .arg("--repository")
        .arg(format!("{TASK_URL}={}", tasks.display()))
        .args([
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--harbor-dataset",
            "s6b@1.0",
            "--registry-url",
            REGISTRY_URL,
            "--registry-revision",
            &registry_revision,
            "--registry-repository",
        ])
        .arg(&registry)
        .output()
        .unwrap();
        assert!(
            output.status.success(),
            "lock creation: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let image_store = root.path().join("fake-image-store.json");
        Self {
            root,
            tasks,
            lock,
            image_store,
        }
    }

    /// Writes `<name>.yaml`: the three members, one endpoint profile at
    /// `endpoint`, and `sandbox: { image_ledger:
    /// <ledger>, verify: <verify>, verifier_egress: none }` (the ledger path
    /// relative to the configuration, as a user writes it).
    fn config(&self, name: &str, endpoint: &str, ledger: &str, verify: &str) -> PathBuf {
        let path = self.root.path().join(format!("{name}.yaml"));
        write(
            &path,
            &format!(
                r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha, beta, gamma]
endpoint_profiles:
  a: {{ urls: ["{endpoint}/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 8, wall_time_seconds: 120 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 64 }}
sandbox: {{ image_ledger: "{ledger}", verify: {verify}, verifier_egress: none }}
run:
  seed: 11
  retry: {{ max_trials: 1 }}
  concurrency: {{ trials: 1 }}
"#,
                lock = self.lock.display(),
                tasks = self.tasks.display(),
            ),
        );
        path
    }

    /// Writes a fake script with the shared image store and the members'
    /// uv versions; `extra` adds fields (faults, free space).
    fn script(&self, name: &str, extra: &Value) -> PathBuf {
        let mut script = json!({
            "image_store": self.image_store,
            "uv_versions": { "alpha": "0.7.13", "beta": "0.9.9" },
        });
        for (key, value) in extra.as_object().unwrap() {
            script[key] = value.clone();
        }
        let path = self.root.path().join(name);
        fs::write(&path, script.to_string()).unwrap();
        path
    }

    /// Runs `aiperf <args>` from the fixture root on the fake.
    fn aiperf(&self, args: &[&str], script: &Path) -> Output {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .current_dir(self.root.path())
        .args(args)
        .env(FAKE_ENV, script)
        .env("RUST_LOG", "warn")
        .output()
        .unwrap()
    }

    /// Runs `aiperf <args>` from the fixture root on the fake, with stderr
    /// attached to `/dev/full` so the child's first stderr write observes
    /// `ENOSPC` — a genuine write failure `std` does not swallow, unlike
    /// `BrokenPipe` (already quiet) or `EBADF` (reported as success by `std`'s
    /// `handle_ebadf`). Returns the exit code.
    #[cfg(target_os = "linux")]
    fn aiperf_with_failing_stderr(&self, args: &[&str], script: &Path) -> Option<i32> {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .current_dir(self.root.path())
        .args(args)
        .env(FAKE_ENV, script)
        .env("RUST_LOG", "warn")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(
            std::fs::File::create("/dev/full").expect("open /dev/full"),
        ))
        .spawn()
        .expect("spawn aiperf")
        .wait_with_output()
        .expect("wait for aiperf")
        .status
        .code()
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }
}

const NO_ENDPOINT: &str = "http://127.0.0.1:9";

/// `eval images` prepares and records every member, then a re-run reuses
/// every ledger image and still reports each member's uv version and the
/// unproven count (the reused-image uv fix), leaving the ledger
/// byte-identical.
#[test]
fn eval_images_prepares_then_reuses_and_records_the_ledger() {
    let fixture = Fixture::new();
    let config = fixture.config("eval", NO_ENDPOINT, "images.jsonl", "fresh");
    let script = fixture.script("fake.json", &json!({}));
    let config_arg = config.to_str().unwrap();

    let first = fixture.aiperf(
        &["eval", "images", config_arg, "--concurrency", "3"],
        &script,
    );
    assert_eq!(
        first.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let report = json_of(&first);
    assert_eq!(report["schema_version"], "aiperf.eval.images/2");
    assert_eq!(
        report["counts"],
        json!({ "prepared": 3, "reused": 0, "failed": 0, "skipped": 0, "uv_unproven": 1 })
    );
    let outcomes: Vec<(&str, &str)> = report["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|task| {
            (
                task["task"].as_str().unwrap(),
                task["outcome"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        outcomes,
        [
            ("alpha", "prepared"),
            ("beta", "prepared"),
            ("gamma", "prepared")
        ]
    );

    let ledger_path = fixture.path("images.jsonl");
    let ledger = ledger_lines(&ledger_path);
    assert_eq!(ledger.len(), 3);
    for (line, (name, _, _)) in ledger.iter().zip(MEMBERS) {
        assert_eq!(line["schema"], "aiperf.eval.image/2");
        assert_eq!(line["task"], name);
        assert_eq!(line["image_id"], line["built_image_id"], "{line}");
        // A native row keeps its pre-emulation bytes.
        assert!(line.get("emulation").is_none(), "{line}");
    }
    assert_eq!(
        ledger
            .iter()
            .map(|line| (
                line["uv"]["version"].clone(),
                line["uv"]["is_proven"].clone()
            ))
            .collect::<Vec<_>>(),
        [
            (json!("0.7.13"), json!(true)),
            (json!("0.9.9"), json!(false)),
            (Value::Null, json!(true)),
        ]
    );
    let ledger_bytes = fs::read(&ledger_path).unwrap();

    let second = fixture.aiperf(&["eval", "images", config_arg], &script);
    assert_eq!(
        second.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let report = json_of(&second);
    assert_eq!(
        report["counts"],
        json!({ "prepared": 0, "reused": 3, "failed": 0, "skipped": 0, "uv_unproven": 1 })
    );
    let beta = &report["tasks"][1];
    assert_eq!(beta["outcome"], "reused");
    assert_eq!(beta["task"], "beta");
    assert_eq!(beta["uv_version"], "0.9.9");
    assert_eq!(beta["uv_is_proven"], false);
    assert_eq!(beta["image_id"], ledger[1]["image_id"]);
    assert_eq!(
        fs::read(&ledger_path).unwrap(),
        ledger_bytes,
        "a reusing run appends nothing"
    );
}

/// A member whose preparation fails is reported `failed` and the rest are
/// still prepared; insufficient daemon capacity refuses before the first
/// task build. Either way the command exits 3.
#[test]
fn eval_images_reports_failed_members_and_refuses_below_the_watermark() {
    let fixture = Fixture::new();
    let config = fixture.config("failing", NO_ENDPOINT, "failing.jsonl", "fresh");
    let script = fixture.script(
        "create-fault.json",
        &json!({ "faults": [{ "task": "alpha", "op": "create", "times": 10 }] }),
    );
    let output = fixture.aiperf(&["eval", "images", config.to_str().unwrap()], &script);
    assert_eq!(
        output.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = json_of(&output);
    assert_eq!(report["counts"]["failed"], 1);
    assert_eq!(report["counts"]["prepared"], 2);
    assert_eq!(report["tasks"][0]["task"], "alpha");
    assert_eq!(report["tasks"][0]["outcome"], "failed");
    assert!(report["tasks"][0]["stage"].is_string());
    let ledger = ledger_lines(&fixture.path("failing.jsonl"));
    assert_eq!(
        ledger
            .iter()
            .map(|line| line["task"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>(),
        ["beta", "gamma"]
    );

    let config = fixture.config("watermark", NO_ENDPOINT, "watermark.jsonl", "fresh");
    let script = fixture.script("low-disk.json", &json!({ "available_kib": 1 }));
    let output = fixture.aiperf(
        &[
            "eval",
            "images",
            config.to_str().unwrap(),
            "--min-free-bytes",
            "1048576",
        ],
        &script,
    );
    assert_eq!(output.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("E-DISK"), "{stderr}");
    assert!(stderr.contains("reduce dataset.tasks"), "{stderr}");
    assert!(output.stdout.is_empty());
    assert!(ledger_lines(&fixture.path("watermark.jsonl")).is_empty());
}

/// The one-command pre-job barrier emits every typed failure at default
/// verbosity even with progress disabled, and never creates the requested job.
#[test]
fn eval_shortcut_prepare_failure_is_loud_before_job_creation() {
    let fixture = Fixture::new();
    let script = fixture.script(
        "shortcut-fault.json",
        &json!({ "faults": [
            { "task": "alpha", "op": "create", "times": 10 },
            { "task": "beta", "op": "create", "times": 10 }
        ] }),
    );
    let repository = format!("{TASK_URL}={}", fixture.tasks.display());
    let job = fixture.path("not-created");
    let cache = fixture.path("cache");
    let output = fixture.aiperf(
        &[
            "eval",
            "run",
            "--dataset-lock",
            fixture.lock.to_str().unwrap(),
            "--repository",
            &repository,
            "-m",
            "fixture-model",
            "--url",
            NO_ENDPOINT,
            "--prepare-only",
            "--ui",
            "none",
            "--cache-dir",
            cache.to_str().unwrap(),
            "-o",
            job.to_str().unwrap(),
        ],
        &script,
    );
    assert_eq!(
        output.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    for task in ["alpha", "beta"] {
        let line = stderr
            .lines()
            .find(|line| line.contains(&format!("task={task},")))
            .unwrap_or_else(|| panic!("missing {task}: {stderr}"));
        assert!(
            line.contains("stage=") && line.contains("reason="),
            "{line}"
        );
    }
    assert!(stderr.contains("requested job was not created"), "{stderr}");
    assert!(stderr.contains("retry"), "{stderr}");
    assert!(!job.exists());
}

/// A later registry refusal must not discard an earlier ordinary failure or
/// the rate-limited member's own typed failure payload.
#[test]
fn eval_shortcut_partial_registry_failure_is_loud_before_job_creation() {
    let fixture = Fixture::new();
    let script = fixture.script(
        "partial-fault.json",
        &json!({
            "registry_retry_after_seconds": 121,
            "faults": [
                { "task": "alpha", "op": "image_build", "times": 10 },
                { "task": "beta", "op": "image_rate_limit", "times": 10 }
            ]
        }),
    );
    let repository = format!("{TASK_URL}={}", fixture.tasks.display());
    let job = fixture.path("partial-not-created");
    let cache = fixture.path("partial-cache");
    let output = fixture.aiperf(
        &[
            "eval",
            "run",
            "--dataset-lock",
            fixture.lock.to_str().unwrap(),
            "--repository",
            &repository,
            "--prepare-only",
            "--image-concurrency",
            "1",
            "--ui",
            "none",
            "--cache-dir",
            cache.to_str().unwrap(),
            "-o",
            job.to_str().unwrap(),
        ],
        &script,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "{stderr}");
    for (task, stage) in [("alpha", "build"), ("beta", "registry")] {
        let line = stderr
            .lines()
            .find(|line| line.contains(&format!("task={task},")))
            .unwrap_or_else(|| panic!("missing {task}: {stderr}"));
        assert!(
            line.contains(&format!("stage={stage}")) && line.contains("reason="),
            "{line}"
        );
    }
    assert!(stderr.contains("HTTP 429"), "{stderr}");
    assert!(stderr.contains("requested job was not created"), "{stderr}");
    assert!(stderr.contains("retry"), "{stderr}");
    assert!(!job.exists());
}

/// An image-preparation pool failure has already decided the exit
/// code — the caller maps the pool error to the infrastructure 3 — so a stderr
/// device that cannot be written must not replace it with the runtime-failure 1.
/// This is the same partial-registry pool failure as the test above, but with
/// stderr on `/dev/full`: the diagnostics the pool path emits fail with
/// `ENOSPC`, and the code must still be 3.
#[cfg(target_os = "linux")]
#[test]
fn eval_shortcut_prepare_failure_keeps_exit_3_when_stderr_cannot_be_written() {
    let fixture = Fixture::new();
    let script = fixture.script(
        "failing-stderr-fault.json",
        &json!({
            "registry_retry_after_seconds": 121,
            "faults": [
                { "task": "alpha", "op": "image_build", "times": 10 },
                { "task": "beta", "op": "image_rate_limit", "times": 10 }
            ]
        }),
    );
    let repository = format!("{TASK_URL}={}", fixture.tasks.display());
    let job = fixture.path("failing-stderr-not-created");
    let cache = fixture.path("failing-stderr-cache");
    let code = fixture.aiperf_with_failing_stderr(
        &[
            "eval",
            "run",
            "--dataset-lock",
            fixture.lock.to_str().unwrap(),
            "--repository",
            &repository,
            "--prepare-only",
            "--image-concurrency",
            "1",
            "--ui",
            "none",
            "--cache-dir",
            cache.to_str().unwrap(),
            "-o",
            job.to_str().unwrap(),
        ],
        &script,
    );
    assert_eq!(
        code,
        Some(3),
        "an image-preparation pool failure must keep the infrastructure exit code 3 when stderr cannot be written"
    );
    assert!(!job.exists());
}

/// `eval eligibility` judges every member on the ledger images and writes a
/// complete document; a same-key re-run reuses every verdict (a fault that
/// would fail a rerun oracle changes nothing); another verify mode is
/// another key and is refused with the document unchanged; an
/// infrastructure fault leaves an incomplete document and exit 3.
#[test]
fn eval_eligibility_judges_reuses_and_refuses_another_key() {
    let fixture = Fixture::new();
    let config = fixture.config("eval", NO_ENDPOINT, "images.jsonl", "fresh");
    let config_arg = config.to_str().unwrap();
    let script = fixture.script("fake.json", &json!({}));
    let images = fixture.aiperf(&["eval", "images", config_arg], &script);
    assert_eq!(images.status.code(), Some(0));

    let output_path = fixture.path("eligibility.json");
    let output_arg = output_path.to_str().unwrap();
    let judged = fixture.aiperf(
        &["eval", "eligibility", config_arg, "-o", output_arg],
        &script,
    );
    assert_eq!(
        judged.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&judged.stderr)
    );
    let summary = json_of(&judged);
    assert_eq!(
        summary["schema_version"],
        "aiperf.eval.eligibility.summary/1"
    );
    assert_eq!(summary["complete"], true);
    assert_eq!(summary["pending"], json!([]));
    assert_eq!(summary["counts"]["eligible"], 1);
    assert_eq!(summary["counts"]["excluded"], 2);
    assert_eq!(summary["uv_unproven"], json!(["beta"]));

    let bytes = fs::read(&output_path).unwrap();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(document["schema"], "aiperf.eval.eligibility/3");
    assert_eq!(
        document["key"]["oracle_budget"],
        json!({"override": {"seconds": 120, "nanoseconds": 0}})
    );
    assert_eq!(document["key_sha256"], summary["key_sha256"]);
    let key = &document["key"];
    assert_eq!(key["verify"], "fresh_verify");
    assert_eq!(key["verifier_egress"], "none");
    assert_eq!(key["verifier_version"], "aiperf.eval.verify/0");
    assert!(
        key["image_ledger_sha256"].is_string(),
        "the key binds the ledger images: {key}"
    );
    assert_eq!(document["complete"], true);
    let verdicts: Vec<(&str, &str, Value)> = document["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row["task"].as_str().unwrap(),
                row["verdict"]["verdict"].as_str().unwrap(),
                row["verdict"]["reason"].clone(),
            )
        })
        .collect();
    assert_eq!(
        verdicts,
        [
            ("alpha", "eligible", Value::Null),
            ("beta", "excluded", json!("oracle_failed")),
            ("gamma", "excluded", json!("no_solution")),
        ]
    );
    let ledger = ledger_lines(&fixture.path("images.jsonl"));
    assert_eq!(document["tasks"][0]["image_id"], ledger[0]["image_id"]);

    // A same-key re-run reuses every verdict: an oracle that reran would hit
    // the injected create fault and record an infrastructure failure.
    let faulted = fixture.script(
        "fault-alpha.json",
        &json!({ "faults": [{ "task": "alpha", "op": "create", "times": 10 }] }),
    );
    let rerun = fixture.aiperf(
        &["eval", "eligibility", config_arg, "-o", output_arg],
        &faulted,
    );
    assert_eq!(
        rerun.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&rerun.stderr)
    );
    let reread: Value = serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    assert_eq!(reread["tasks"], document["tasks"]);
    assert_eq!(json_of(&rerun)["key_sha256"], summary["key_sha256"]);

    // Another verify mode is another key: refused, the document untouched.
    let in_place = fixture.config("in-place", NO_ENDPOINT, "images.jsonl", "in_place");
    let refused = fixture.aiperf(
        &[
            "eval",
            "eligibility",
            in_place.to_str().unwrap(),
            "-o",
            output_arg,
        ],
        &script,
    );
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("judged under another key"), "{stderr}");
    let after: Value = serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    assert_eq!(after, reread, "the refused run never rewrote the document");

    // An infrastructure fault: incomplete, exit 3.
    let verifier_fault = fixture.script(
        "fault-verifier.json",
        &json!({ "faults": [{ "task": "alpha", "op": "verifier", "times": 10 }] }),
    );
    let faulted_path = fixture.path("eligibility-faulted.json");
    let incomplete = fixture.aiperf(
        &[
            "eval",
            "eligibility",
            config_arg,
            "-o",
            faulted_path.to_str().unwrap(),
        ],
        &verifier_fault,
    );
    assert_eq!(
        incomplete.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&incomplete.stderr)
    );
    assert_eq!(json_of(&incomplete)["complete"], false);
    let document: Value = serde_json::from_slice(&fs::read(&faulted_path).unwrap()).unwrap();
    assert_eq!(document["complete"], false);
    assert_eq!(document["counts"]["infrastructure_failed"], 1);
    assert_eq!(
        document["tasks"][0]["verdict"]["verdict"],
        "infrastructure_failed"
    );
}

fn standalone_program_eligibility_uses_original_lock(is_v2: bool) {
    use aiperf_eval::model::wire::dataset::{
        AcquiredDatasetMember, DatasetLockV2, DatasetProvenance, DatasetRelease,
        DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_eval::model::wire::import::HarborDatasetLockV1;

    let fixture = Fixture::with_task_steps("alpine:3.20", true);
    let original = HarborDatasetLockV1::from_json_bytes(&fs::read(&fixture.lock).unwrap()).unwrap();
    let receipt = original.members()[0].clone();
    let (lock_sha256, selection_sha256) = if is_v2 {
        // Reuse the genuinely acquired fixture receipts, never invented digests.
        // Production must still reacquire and verify them through the V2 route.
        let release = DatasetRelease::new(
            original.metadata().name().to_owned(),
            original.metadata().version().to_owned(),
            DatasetProvenance::Hub {
                service: "https://example.invalid".to_owned(),
            },
            original
                .metadata()
                .members()
                .iter()
                .map(|member| DatasetReleaseMember {
                    ordinal: member.ordinal(),
                    name: member.name().to_owned(),
                    root_filter_name: None,
                    source: DatasetTaskSource::Git {
                        url: member.git_url().to_owned(),
                        commit: member.git_commit_id().to_owned(),
                        path: member.path().to_owned(),
                    },
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let selection = release.select_ordinals(&[receipt.ordinal], None).unwrap();
        let lock = DatasetLockV2::new(
            release,
            selection,
            vec![AcquiredDatasetMember {
                ordinal: receipt.ordinal,
                name: receipt.name.clone(),
                harbor_sha256: receipt.harbor_sha256.clone(),
                source_digest: receipt.source_digest.clone(),
                normalized_package_digest: receipt.normalized_package_digest.clone(),
            }],
        )
        .unwrap();
        fs::write(&fixture.lock, lock.to_json_bytes().unwrap()).unwrap();
        (
            lock.digest_sha256().to_owned(),
            lock.selection().digest_sha256().to_owned(),
        )
    } else {
        (
            original.digest_sha256().to_owned(),
            original
                .select(std::slice::from_ref(&receipt.name), None)
                .unwrap()
                .digest_sha256()
                .to_owned(),
        )
    };
    let config = fixture.config("program", NO_ENDPOINT, "program-images.jsonl", "authored");
    let mut value: Value = serde_yaml::from_slice(&fs::read(&config).unwrap()).unwrap();
    value["dataset"]["tasks"] = json!(["alpha"]);
    value["sandbox"]["source_cache"] = json!(fixture.path("source-cache"));
    value["run"]["timeout_multipliers"] = json!({"verifier": 2.0});
    fs::write(&config, serde_yaml::to_string(&value).unwrap()).unwrap();
    let config_arg = config.to_str().unwrap();
    let script = fixture.script("program-fake.json", &json!({}));
    let images = fixture.aiperf(&["eval", "images", config_arg], &script);
    assert_eq!(
        images.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&images.stderr)
    );
    let ledger = ledger_lines(&fixture.path("program-images.jsonl"));
    assert_eq!(ledger.len(), 2);
    for (ordinal, row) in ledger.iter().enumerate() {
        assert_eq!(row["schema"], "aiperf.eval.image/3");
        assert_eq!(row["authored_step_ordinal"], ordinal);
        assert_eq!(row["lock_sha256"], lock_sha256);
    }
    let output = fixture.path("program-eligibility.json");
    let args = [
        "eval",
        "eligibility",
        config_arg,
        "-o",
        output.to_str().unwrap(),
    ];
    let judged = fixture.aiperf(&args, &script);
    assert_eq!(
        judged.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&judged.stderr)
    );
    let summary = json_of(&judged);
    assert_eq!(summary["complete"], true);
    assert_eq!(summary["counts"]["eligible"], 1);
    let bytes = fs::read(&output).unwrap();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(document["tasks"].as_array().unwrap().len(), 1);
    assert_eq!(
        document["tasks"][0]["verdict"],
        json!({"verdict":"eligible", "reward":1.0})
    );
    let descriptor = &document["key"]["program_timing"];
    assert_eq!(descriptor["programs"], 1);
    let input = fixture.path(&format!(
        "eligibility-programs/{}.jsonl",
        descriptor["encoded_sha256"].as_str().unwrap()
    ));
    let input_bytes = fs::read(input).unwrap();
    assert_eq!(
        input_bytes.len() as u64,
        descriptor["encoded_length"].as_u64().unwrap()
    );
    let rows = input_bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    for (ordinal, row) in rows.iter().enumerate() {
        assert_eq!(row["selection_index"], 0);
        assert_eq!(row["step_ordinal"], ordinal);
        assert_eq!(row["name"], ["one", "two"][ordinal]);
        assert_eq!(row["timing"]["name"], receipt.name);
        assert_eq!(row["timing"]["ordinal"], receipt.ordinal);
        assert_eq!(row["harbor_sha256"], receipt.harbor_sha256);
        assert_eq!(row["selection_sha256"], selection_sha256);
        assert_eq!(document["key"]["lock_sha256"], lock_sha256);
        assert_eq!(
            row["source_digest"],
            serde_json::to_value(&receipt.source_digest).unwrap()
        );
        assert_eq!(
            row["normalized_package_digest"],
            serde_json::to_value(&receipt.normalized_package_digest).unwrap()
        );
        assert_eq!(
            row["timing"]["verifier_allowance"]["seconds"],
            [10, 18][ordinal]
        );
    }
    assert_eq!(rows[0]["plan_sha256"], rows[1]["plan_sha256"]);
    let key = serde_json::from_value(document["key"].clone()).unwrap();
    let loaded = aiperf_eval::runs::trial::eligibility::read_existing(&output, &key)
        .unwrap()
        .unwrap();
    loaded.validate_program_evidence().unwrap();
    assert!(loaded.tasks[0].program.is_some());

    // The second solution writes only marker.txt. Its eligible original grader
    // therefore also proves that the first solution's answer survived in-place.
    let faulted = fixture.script(
        "program-create-fault.json",
        &json!({"faults":[{"task":"alpha", "op":"create", "times":10}]}),
    );
    let cached = fixture.aiperf(&args, &faulted);
    assert_eq!(
        cached.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&cached.stderr)
    );
    assert_eq!(fs::read(&output).unwrap(), bytes);

    // WithoutAgent ingress is not permission to weaken ordinary run admission.
    let run = fixture.path("ordinary-program-run");
    let refused = fixture.aiperf(
        &["eval", "run", config_arg, "-o", run.to_str().unwrap()],
        &script,
    );
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("authored-program binding"), "{stderr}");
    assert!(!run.join("plan.json").exists());
}

#[test]
fn standalone_eligibility_runs_original_v1_program_through_native_cli() {
    standalone_program_eligibility_uses_original_lock(false);
}

#[test]
fn standalone_eligibility_runs_original_v2_program_through_native_cli() {
    standalone_program_eligibility_uses_original_lock(true);
}

/// On a `linux/arm64` daemon (Apple silicon Docker Desktop), amd64-pinned
/// members build for `linux/amd64` under recorded emulation, as Harbor runs
/// them: the WARN, every ledger row, the plan's and summary's per-task
/// environment disclosure and the report caveat all carry the label.
#[tokio::test]
async fn an_arm64_daemon_records_and_discloses_amd64_emulation() {
    let fixture = Fixture::with_base("swebench/sweb.eval.x86_64.s6b:latest");
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec![COMMAND.to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let config = fixture.config("suite", &harness.mock.url, "images.jsonl", "fresh");
    let config_arg = config.to_str().unwrap();
    let script = fixture.script("fake.json", &json!({ "platform": ["linux", "arm64"] }));
    let script_arg = script.to_str().unwrap();
    let images = fixture.aiperf(&["eval", "images", config_arg], &script);
    let stderr = String::from_utf8_lossy(&images.stderr);
    assert_eq!(images.status.code(), Some(0), "{stderr}");
    assert!(
        stderr.contains("recorded as emulation=amd64_on_arm64"),
        "{stderr}"
    );
    for line in ledger_lines(&fixture.path("images.jsonl")) {
        assert_eq!(line["emulation"], "amd64_on_arm64", "{line}");
        assert_eq!(line["architecture"], "amd64", "{line}");
    }

    let run_dir = fixture.path("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{config_arg}' -o '{}'", run_dir.display()),
        &[(FAKE_ENV, script_arg)],
    );
    assert!(
        result.success(),
        "exit={} stdout={} stderr={}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    let plan: Value =
        serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
    for (member, _, _) in MEMBERS {
        assert_eq!(
            plan["environment"][member]["emulation"], "amd64_on_arm64",
            "{plan}"
        );
        assert_eq!(
            summary["environment"][member]["emulation"], "amd64_on_arm64",
            "{summary}"
        );
    }
    let report = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
    assert!(report.success(), "{}", report.stderr);
    let report: Value =
        serde_json::from_slice(&fs::read(run_dir.join("report.json")).unwrap()).unwrap();
    let caveats = report["caveats"].to_string();
    assert!(
        caveats.contains("linux/amd64 image emulated by a linux/arm64 Docker daemon"),
        "{caveats}"
    );
    assert!(
        !caveats.contains("alpha"),
        "private task id in caveat: {caveats}"
    );
}

/// A suite planned over ledger images records the ledger digest in its plan
/// and runs on those images; after the ledger is re-prepared with different
/// content, `eval resume` refuses before anything runs: a resumed suite
/// never mixes images under one comparability key.
#[tokio::test]
async fn a_suite_over_ledger_images_refuses_a_resume_after_the_ledger_changed() {
    let fixture = Fixture::new();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec![COMMAND.to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let config = fixture.config("suite", &harness.mock.url, "images.jsonl", "fresh");
    let config_arg = config.to_str().unwrap();
    let script = fixture.script("fake.json", &json!({}));
    let script_arg = script.to_str().unwrap();
    let images = fixture.aiperf(&["eval", "images", config_arg], &script);
    assert_eq!(images.status.code(), Some(0));
    let ledger_path = fixture.path("images.jsonl");
    let ledger = ledger_lines(&ledger_path);

    let run_dir = fixture.path("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{config_arg}' -o '{}'", run_dir.display()),
        &[(FAKE_ENV, script_arg)],
    );
    assert!(
        result.success(),
        "exit={} stdout={} stderr={}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["complete"], true);
    let plan: Value =
        serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
    let planned_digest = plan["image_ledger_sha256"].clone();
    assert!(planned_digest.is_string(), "{plan}");

    // Re-prepare the ledger with different content (alpha's image now
    // records an unproven uv): the same images, another ledger digest.
    fs::remove_file(&ledger_path).unwrap();
    let changed = fixture.script(
        "fake-changed.json",
        &json!({ "uv_versions": { "alpha": "0.9.9", "beta": "0.9.9" } }),
    );
    let images = fixture.aiperf(&["eval", "images", config_arg], &changed);
    assert_eq!(images.status.code(), Some(0));
    let relined = ledger_lines(&ledger_path);
    assert_eq!(relined[0]["image_id"], ledger[0]["image_id"]);
    assert_ne!(relined[0], ledger[0]);

    let journal = fs::read(run_dir.join("journal.jsonl")).unwrap();
    let resumed = harness.run_no_server_env(
        &format!("eval resume '{}'", run_dir.display()),
        &[(FAKE_ENV, script_arg)],
    );
    assert!(!resumed.success(), "{}", resumed.stdout);
    assert!(
        resumed
            .stderr
            .contains("the image ledger's images no longer match the plan's"),
        "{}",
        resumed.stderr
    );
    assert_eq!(
        fs::read(run_dir.join("journal.jsonl")).unwrap(),
        journal,
        "the refused resume appended nothing"
    );
}
