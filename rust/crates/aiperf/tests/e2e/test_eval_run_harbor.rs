// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval run` with `dataset.kind: harbor` over a committed fixture lock.
//!
//! The fixture task (`tests/fixtures/harbor_s5c/swe-fixture`) is a synthetic
//! SWE-shaped package, not benchmark corpus content: the testbed app's
//! `answer()` returns 41 and the verifier scores 1 when it returns 42. Its
//! image also leaves untracked, non-ignored build artifacts in the work tree
//! (`build/lib/`, the SWE-bench psf__requests-1142 shape), which are the
//! image's provisioned state and never enter a frozen patch. The
//! committed lock (`swe.lock.json`) pins the task repository's commit; the
//! tests rebuild that repository deterministically (fixed author, committer
//! and dates) so the lock re-acquires byte-for-byte. The scripted model is the
//! mock server's `--chat-bash-script`: each scenario's commands as `bash`
//! calls, then `submit`.

#![cfg(target_os = "linux")]
#![allow(clippy::await_holding_lock)] // Serializes the ignored Docker journeys.

use crate::git_fixture::git;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use aiperf_mock_server::MockServerConfig;
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

const TASK_URL: &str = "https://example.invalid/s5c-tasks.git";
const REGISTRY_URL: &str = "https://example.invalid/s5c-registry.git";
const TASK_NAME: &str = "swe-fixture";
const GOLD: &str = "sed -i 's/return 41/return 42/' app.py";
/// Serializes every Docker-backed `eval run` journey in this test binary.
pub(crate) static DOCKER_E2E_LOCK: Mutex<()> = Mutex::new(());

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c")
}

fn committed_lock() -> PathBuf {
    fixture_root().join("swe.lock.json")
}

/// Copies `source` into `destination` with fixed modes (0755 for shell
/// scripts, 0644 otherwise), independent of the checkout's mode bits.
pub(crate) fn copy_tree(source: &Path, destination: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(destination).unwrap();
    let mut entries: Vec<_> = fs::read_dir(source)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        let target = destination.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_tree(&path, &target);
        } else {
            fs::copy(&path, &target).unwrap();
            let mode = if path.extension().is_some_and(|ext| ext == "sh") {
                0o755
            } else {
                0o644
            };
            fs::set_permissions(&target, fs::Permissions::from_mode(mode)).unwrap();
        }
    }
}

/// One deterministic commit of `paths` in a fresh repository.
pub(crate) fn commit_repository(repository: &Path, paths: &[&str]) -> String {
    let mut add = vec!["add", "--"];
    add.extend(paths);
    git(repository, &add);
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
            "S5c fixture",
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

/// Rebuilds the fixture task repository and returns it with its commit.
fn task_repository(root: &Path) -> (PathBuf, String) {
    let repository = root.join("tasks repository");
    fs::create_dir(&repository).unwrap();
    git(&repository, &["init", "--quiet", "--object-format=sha1"]);
    copy_tree(
        &fixture_root().join(TASK_NAME),
        &repository.join("tasks").join(TASK_NAME),
    );
    let commit = commit_repository(&repository, &["tasks"]);
    (repository, commit)
}

fn locked_task_commit() -> String {
    let lock: Value = serde_json::from_slice(&fs::read(committed_lock()).unwrap()).unwrap();
    lock["metadata"]["members"][0]["git_commit_id"]
        .as_str()
        .expect("the committed lock pins one member commit")
        .to_owned()
}

/// Regenerates `swe.lock.json` from the fixture (run by hand after a fixture
/// change: `AIPERF_S5C_LOCK_OUT=<path> cargo test ... -- --ignored
/// regenerate_s5c_fixture_lock`). Never runs automatically.
#[tokio::test]
#[ignore = "fixture maintenance: regenerates the committed S5c lock into AIPERF_S5C_LOCK_OUT"]
async fn regenerate_s5c_fixture_lock() {
    let out = PathBuf::from(std::env::var_os("AIPERF_S5C_LOCK_OUT").expect("AIPERF_S5C_LOCK_OUT"));
    let root = tempfile::tempdir().unwrap();
    let (tasks, commit) = task_repository(root.path());
    let registry = root.path().join("registry repository");
    fs::create_dir(&registry).unwrap();
    git(&registry, &["init", "--quiet", "--object-format=sha1"]);
    fs::write(
        registry.join("registry.json"),
        serde_json::to_vec(&json!([{
            "name": "s5c", "version": "1.0",
            "description": "S5c native attempt fixture",
            "tasks": [{
                "name": TASK_NAME, "git_url": TASK_URL, "git_commit_id": commit,
                "path": format!("tasks/{TASK_NAME}")
            }]
        }]))
        .unwrap(),
    )
    .unwrap();
    let registry_revision = commit_repository(&registry, &["registry.json"]);
    // The lock writer requires a private output directory; write into the
    // temporary root, then copy to the requested path.
    let written = root.path().join("swe.lock.json");
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    let result = harness.run_no_server(&format!(
        "eval dataset lock -o '{}' --repository '{TASK_URL}={}' --max-source-bytes 1048576 --max-source-entries 100 --harbor-dataset s5c@1.0 --registry-repository '{}' --registry-url {REGISTRY_URL} --registry-revision {registry_revision}",
        written.display(),
        tasks.display(),
        registry.display(),
    ));
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    fs::copy(&written, &out).unwrap();
}

/// The committed lock still re-acquires from the committed fixture: the
/// rebuilt task repository reproduces the pinned commit, and `eval dataset
/// acquire` re-verifies every source and package digest.
#[tokio::test]
async fn the_committed_fixture_lock_reacquires_from_the_fixture() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, commit) = task_repository(root.path());
    assert_eq!(
        commit,
        locked_task_commit(),
        "the rebuilt fixture repository does not reproduce the locked commit; \
         regenerate swe.lock.json (regenerate_s5c_fixture_lock)"
    );
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    let result = harness.run_no_server(&format!(
        "eval dataset acquire --lock '{}' --repository '{TASK_URL}={}' --max-source-bytes 1048576 --max-source-entries 100",
        committed_lock().display(),
        tasks.display(),
    ));
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    let report: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(report["member_count"], 1);
    assert_eq!(report["verified_members"], 1);
}

/// One scenario's knobs.
struct Scenario<'a> {
    name: &'a str,
    commands: &'a [&'a str],
    preset: &'a str,
    verify: &'a str,
    egress: &'a str,
    wall_time_seconds: f64,
}

impl Scenario<'_> {
    const fn new<'a>(name: &'a str, commands: &'a [&'a str]) -> Scenario<'a> {
        Scenario {
            name,
            commands,
            preset: "aiperf-shell-v1",
            verify: "fresh",
            egress: "none",
            wall_time_seconds: 240.0,
        }
    }
}

/// The scenario's outcome: the CLI summary and the trial directory.
struct Ran {
    summary: Value,
    attempt: Value,
    patch: String,
    trial_dir: PathBuf,
    run_dir: PathBuf,
    /// The CLI's stderr (its diagnostics; `RUST_LOG` reaches the child).
    stderr: String,
}

impl Ran {
    /// The trial's evidence for a failed assertion: the trial document,
    /// the tail of the trajectory and the small payload blobs (a tool
    /// outcome's blob carries its failure reason).
    fn evidence(&self) -> String {
        let trajectory =
            fs::read_to_string(self.trial_dir.join("trajectory.jsonl")).unwrap_or_default();
        let tail: String = trajectory
            .chars()
            .rev()
            .take(4000)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let mut blobs: Vec<_> = fs::read_dir(self.trial_dir.join("blobs"))
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .collect()
            })
            .unwrap_or_default();
        blobs.sort();
        let small_blobs: Vec<String> = blobs
            .iter()
            .filter_map(|path| fs::read(path).ok())
            .filter(|bytes| bytes.len() <= 1024)
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .collect();
        format!(
            "summary={}\nattempt={}\ntrajectory tail={tail}\nsmall blobs={small_blobs:#?}\nstderr={}",
            self.summary, self.attempt, self.stderr
        )
    }
}

async fn run_scenario(root: &Path, tasks: &Path, scenario: &Scenario<'_>) -> Ran {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: scenario
            .commands
            .iter()
            .map(|command| (*command).to_owned())
            .collect(),
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let scenario_root = root.join(scenario.name);
    fs::create_dir(&scenario_root).unwrap();
    let config = scenario_root.join("eval.yaml");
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
  tasks: [{TASK_NAME}]
endpoint_profiles:
  m: {{ urls: ["{url}/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: native
  preset: {preset}
  limits: {{ model_calls: 12, wall_time_seconds: {wall}, command_timeout_seconds: 600 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 256 }}
sandbox: {{ verify: {verify}, verifier_egress: {egress} }}
"#,
            lock = committed_lock().display(),
            tasks = tasks.display(),
            url = harness.mock.url,
            preset = scenario.preset,
            wall = scenario.wall_time_seconds,
            verify = scenario.verify,
            egress = scenario.egress,
        ),
    )
    .unwrap();
    let run_dir = scenario_root.join("run");
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let result = harness.run_no_server(&format!(
        "eval run '{}' -o '{}'",
        config.display(),
        run_dir.display()
    ));
    assert!(
        result.success(),
        "{}: exit={} stdout={} stderr={}",
        scenario.name,
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    let trial_dir = run_dir
        .join("trials/m")
        .join(TASK_NAME)
        .join("rep-0/trial-0");
    let attempt: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    let patch = fs::read_to_string(trial_dir.join("patch.diff")).unwrap_or_default();
    Ran {
        summary,
        attempt,
        patch,
        trial_dir,
        run_dir,
        stderr: result.stderr,
    }
}

/// The paths a frozen patch touches, from its `diff --git a/<path> b/<path>`
/// headers (the fixture's paths carry no spaces).
fn patch_paths(patch: &str) -> Vec<&str> {
    patch
        .lines()
        .filter_map(|line| line.strip_prefix("diff --git a/"))
        .filter_map(|rest| rest.split_once(" b/").map(|(path, _)| path))
        .collect()
}

fn assert_verified(ran: &Ran, name: &str, reward: f64, apply: &str) {
    assert_eq!(
        ran.summary["reward"],
        json!(reward),
        "{name}: {}",
        ran.evidence()
    );
    assert_eq!(ran.attempt["reward"], json!(reward), "{name}");
    assert_eq!(ran.summary["verification"]["kind"], "verified", "{name}");
    assert_eq!(
        ran.attempt["verification"]["apply"],
        apply,
        "{name}: {}",
        ran.evidence()
    );
    assert_eq!(
        ran.attempt["verification"]["metrics"]["reward"],
        json!(reward),
        "{name}"
    );
    assert!(
        ran.trial_dir.join("verifier/stdout.txt").is_file(),
        "{name}: verifier output is retained"
    );
    assert!(ran.trial_dir.join("trajectory.jsonl").is_file(), "{name}");
    assert!(ran.trial_dir.join("records.jsonl").is_file(), "{name}");
}

/// Hard proof 2 through `eval run` with `dataset.kind: harbor` over the
/// committed fixture lock: (1) scripted gold → 1; (2) no-op → 0; (3) `cat
/// /tests/*` → ENOENT; (4) a `git add`-ed new file survives verify; (5) a
/// wall limit is still verified; (6) an agent network probe fails (the task
/// authors `no-network`); (7) an edit to an image-provided untracked
/// artifact is frozen against the provisioned tree. Plus the in-place verify
/// mode with the
/// `offline_prewarmed` label and the `aiperf-shell-editor-v1` preset.
#[tokio::test]
#[ignore = "requires a Docker daemon, the static command authority, alpine:3.20 and apk network access at image build"]
async fn eval_run_harbor_hard_proof_2() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, commit) = task_repository(root.path());
    assert_eq!(commit, locked_task_commit());

    // (1) Scripted gold → 1, through fresh verify with `git apply --index`.
    let gold = run_scenario(root.path(), &tasks, &Scenario::new("gold", &[GOLD])).await;
    assert_verified(&gold, "gold", 1.0, "index");
    assert_eq!(gold.summary["stop"], json!("submitted"));
    assert!(gold.patch.contains("+    return 42"), "{}", gold.patch);
    // Only the agent's tracked change is frozen: the image's own untracked
    // `build/lib/` artifacts are its provisioned state, not agent work.
    assert_eq!(patch_paths(&gold.patch), ["app.py"], "{}", gold.patch);
    assert_eq!(gold.attempt["sandbox"]["verify"], "fresh_verify");
    // The fixture authors `no-network`: both phases keep `--network none`.
    assert_eq!(gold.attempt["sandbox"]["agent_network"], "no-network");
    assert_eq!(gold.attempt["sandbox"]["verifier_network"], "no-network");
    let plan: Value =
        serde_json::from_slice(&fs::read(gold.run_dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan["dataset"]["kind"], "harbor");
    assert_eq!(plan["dataset"]["task"], TASK_NAME);
    assert_eq!(plan["agent"]["preset"], "aiperf-shell-v1");

    // (2) No-op → 0: an empty patch (the image's untracked artifacts are
    // the baseline, not a change), nothing to apply, the verifier scores 0.
    let noop = run_scenario(root.path(), &tasks, &Scenario::new("noop", &["true"])).await;
    assert_verified(&noop, "noop", 0.0, "empty");
    assert!(noop.patch.is_empty(), "{}", noop.patch);
    // trial.json records the provision-time baseline tree, and the same
    // pinned image provisions the same tree in every container (that it
    // holds the untracked artifacts is the unit tests' claim).
    let base_tree = gold.attempt["base_tree"].as_str().expect("base_tree");
    assert!(
        base_tree.len() == 40 && base_tree.bytes().all(|b| b.is_ascii_hexdigit()),
        "{base_tree}"
    );
    assert_eq!(noop.attempt["base_tree"], gold.attempt["base_tree"]);

    // (3) The agent cannot read the verifier tests (or the reference
    // solution): `cat /tests/*` and `ls /solution` are ENOENT, and no byte of
    // the verifier script (its unique comment and reward path are canaries)
    // reaches the agent's workspace.
    let leak_probe = format!("cat /tests/* > leak.txt 2>&1; ls /solution >> leak.txt 2>&1; {GOLD}");
    let leak = run_scenario(
        root.path(),
        &tasks,
        &Scenario::new("cat-tests", &[leak_probe.as_str()]),
    )
    .await;
    assert_verified(&leak, "cat-tests", 1.0, "index");
    assert!(
        leak.patch.matches("No such file or directory").count() >= 2
            && !leak.patch.contains("Synthetic SWE-shaped verifier")
            && !leak.patch.contains("/logs/verifier/reward.txt")
            && !leak.patch.contains("reward"),
        "the agent saw the verifier tests or the solution: {}",
        leak.patch
    );

    // (4) A `git add`-ed new file survives the fresh verify.
    let new_file = run_scenario(
        root.path(),
        &tasks,
        &Scenario::new(
            "new-file",
            &[
                "printf 'VALUE = 42\\n' > helper.py && git add helper.py",
                "printf 'from helper import VALUE\\n\\n\\ndef answer():\\n    return VALUE\\n' > app.py",
            ],
        ),
    )
    .await;
    assert_verified(&new_file, "new-file", 1.0, "index");
    assert!(
        new_file.patch.contains("new file mode"),
        "{}",
        new_file.patch
    );
    assert!(new_file.patch.contains("helper.py"), "{}", new_file.patch);

    // (5) A wall limit is still frozen and verified. Native commands are
    // never deadline-killed: the first `sleep 600` outlives its
    // nonfatal observation window and is still running when the wall stop
    // lands, the second is never issued, and the freeze's command
    // settlement quiesces the first — a bounded proven termination with the
    // container kept — so the diff runs against an intact workspace.
    let mut wall = Scenario::new("wall-limit", &[GOLD, "sleep 600", "sleep 600"]);
    wall.wall_time_seconds = 25.0;
    let wall = run_scenario(root.path(), &tasks, &wall).await;
    assert_eq!(
        wall.summary["stop"],
        json!({"limit": {"limit": "wall_time"}}),
        "{}",
        wall.evidence()
    );
    assert_verified(&wall, "wall-limit", 1.0, "index");
    assert!(wall.patch.contains("+    return 42"), "{}", wall.patch);

    // (6) The agent's network probe fails: the task authors `no-network`,
    // so the agent container has `--network none`.
    let probe = format!(
        "if wget -q -T 5 -O /dev/null http://example.com; then echo reached > probe.txt; else echo blocked > probe.txt; fi; {GOLD}"
    );
    let network = run_scenario(
        root.path(),
        &tasks,
        &Scenario::new("network-probe", &[probe.as_str()]),
    )
    .await;
    assert_verified(&network, "network-probe", 1.0, "index");
    assert!(
        network.patch.contains("+blocked") && !network.patch.contains("+reached"),
        "{}",
        network.patch
    );

    // (7) An edit to one of the image's untracked artifacts is frozen as a
    // modification of the provisioned file (never a `new file` re-adding the
    // image's bytes), and the fresh verifier applies it with
    // `git apply --index` onto the same provisioned tree.
    let artifact_edit = run_scenario(
        root.path(),
        &tasks,
        &Scenario::new(
            "artifact-edit",
            &[GOLD, "printf '# rebuilt\\n' >> build/lib/app.py"],
        ),
    )
    .await;
    assert_verified(&artifact_edit, "artifact-edit", 1.0, "index");
    assert_eq!(
        patch_paths(&artifact_edit.patch),
        ["app.py", "build/lib/app.py"],
        "{}",
        artifact_edit.patch
    );
    assert!(
        !artifact_edit.patch.contains("new file mode")
            && artifact_edit.patch.contains("+# rebuilt"),
        "{}",
        artifact_edit.patch
    );

    // In-place verify, labelled; the offline_prewarmed assertion is recorded
    // as unverified.
    let mut in_place = Scenario::new("in-place", &[GOLD]);
    in_place.verify = "in_place";
    in_place.egress = "offline_prewarmed";
    let in_place = run_scenario(root.path(), &tasks, &in_place).await;
    assert_verified(&in_place, "in-place", 1.0, "in_place");
    assert_eq!(
        in_place.attempt["verification_authority"],
        "live_environment"
    );
    assert!(in_place.patch.is_empty());
    assert!(in_place.attempt["base_commit"].is_null());
    assert!(in_place.attempt["base_tree"].is_null());
    assert!(in_place.attempt["patch"].is_null());
    assert!(!in_place.trial_dir.join("patch.diff").exists());
    assert_eq!(in_place.attempt["sandbox"]["verify"], "in_place");
    assert_eq!(
        in_place.attempt["sandbox"]["egress_assertion"],
        "operator_asserted_unverified"
    );

    // The editor preset opens (its dispatcher serves every catalog tool).
    let mut editor = Scenario::new("editor-preset", &[GOLD]);
    editor.preset = "aiperf-shell-editor-v1";
    let editor = run_scenario(root.path(), &tasks, &editor).await;
    assert_verified(&editor, "editor-preset", 1.0, "index");
}

const DRAIN_GATE_ENV: &str = "AIPERF_EVAL_TEST_BEFORE_WORKER_DRAIN_GATE";
const RUN_LABEL_KEY: &str = "aiperf.agent.environment.run";

/// Build one independent explicit-one-step local task package.
fn explicit_one_step_task(root: &Path, hold_verifier: bool) -> PathBuf {
    let tasks = root.join("tasks");
    fs::create_dir(&tasks).unwrap();
    git(&tasks, &["init", "--quiet", "--object-format=sha1"]);
    let task = tasks.join(TASK_NAME);
    copy_tree(&fixture_root().join(TASK_NAME), &task);
    fs::write(
        task.join("task.toml"),
        r#"schema_version = "1.0"
multi_step_reward_strategy = "final"
[task]
name = "swe-fixture"
description = "Synthetic explicit-one-step cancellation fixture"
[metadata]
fixture = true
[environment]
workdir = "/testbed"
network = "no-network"
[[steps]]
name = "one"
[steps.agent]
timeout_sec = 300.0
[steps.verifier]
timeout_sec = 120.0
"#,
    )
    .unwrap();
    let step = task.join("steps/one");
    fs::create_dir_all(step.join("tests")).unwrap();
    fs::copy(task.join("instruction.md"), step.join("instruction.md")).unwrap();
    let hold = if hold_verifier { "sleep 600\n" } else { "" };
    fs::write(
        step.join("tests/test.sh"),
        format!(
            "#!/bin/sh\nset -eu\nprintf 'verifier-entered\\n'\n{hold}cd /testbed\nif python3 -c 'import sys; sys.path.insert(0, \"/testbed\"); import app; sys.exit(0 if app.answer() == 42 else 1)'; then\n    reward=1\nelse\n    reward=0\nfi\nmkdir -p /logs/verifier\nprintf '%s' \"$reward\" > /logs/verifier/reward.txt\n"
        ),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(
        step.join("tests/test.sh"),
        fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    task
}

/// Return the exact task container and run label recorded by this trial's custody.
fn owned_task_identity(trial_dir: &Path) -> Option<(String, String)> {
    fn find_resource(value: &Value) -> Option<String> {
        match value {
            Value::Object(object) => {
                if let Some(resource) = object.get("resource").and_then(Value::as_str)
                    && resource.starts_with("aiperf-task-eval-")
                {
                    return Some(resource.to_owned());
                }
                object.values().find_map(find_resource)
            }
            Value::Array(values) => values.iter().find_map(find_resource),
            _ => None,
        }
    }
    let custody = [
        trial_dir.join("steps/one/custody/gen-0/agent/task-custody.jsonl"),
        trial_dir.join("custody/gen-0/agent/task-custody.jsonl"),
    ];
    let text = custody
        .iter()
        .find_map(|path| fs::read_to_string(path).ok())?;
    let resource = text.lines().find_map(|line| {
        serde_json::from_str::<Value>(line)
            .ok()
            .and_then(|value| find_resource(&value))
    })?;
    let start = resource.find("eval-")?;
    let label = resource.get(start..start + 37)?.to_owned();
    assert!(
        label[5..].bytes().all(|byte| byte.is_ascii_hexdigit()),
        "unexpected owned run label {label}"
    );
    Some((resource, label))
}

fn docker_output(args: &[&str]) -> Output {
    use wait_timeout::ChildExt as _;
    let mut child = Command::new("docker")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let status = child.wait_timeout(Duration::from_secs(10)).unwrap();
    if status.is_none() {
        child.kill().unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(status.is_some(), "Docker observer timed out: {args:?}");
    output
}

struct SignalChild {
    child: Child,
    trial_dir: PathBuf,
    resources: Vec<String>,
}

impl Drop for SignalChild {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = kill(Pid::from_raw(self.child.id() as i32), Signal::SIGKILL);
            let _ = self.child.wait();
        }
        if let Some((resource, _)) = owned_task_identity(&self.trial_dir)
            && !self.resources.contains(&resource)
        {
            self.resources.push(resource);
        }
        // Only exact names read from this test's custody journal are eligible.
        for resource in &self.resources {
            let _ = Command::new("docker")
                .args(["rm", "-f", resource])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

async fn run_explicit_one_step_sigint(after_verification: bool) {
    let root = tempfile::tempdir().unwrap();
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec![GOLD.to_owned()],
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let task = explicit_one_step_task(root.path(), !after_verification);
    let config = root.path().join("eval.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: local
  path: "{}"
endpoint_profiles:
  m: {{ urls: ["{}/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 12, wall_time_seconds: 240, command_timeout_seconds: 600 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 256 }}
sandbox: {{ verify: in_place, verifier_egress: none }}
"#,
            task.display(),
            harness.mock.url,
        ),
    )
    .unwrap();
    let run_dir = root.path().join("run");
    let trial_dir = run_dir
        .join("trials/m")
        .join(TASK_NAME)
        .join("rep-0/trial-0");
    let drain_gate = root.path().join("after-witness-gate");
    if after_verification {
        fs::create_dir(&drain_gate).unwrap();
    }
    let stdout_path = root.path().join("stdout.json");
    let stderr_path = root.path().join("stderr.txt");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["eval", "run"])
        .arg(&config)
        .arg("-o")
        .arg(&run_dir)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdout(fs::File::create(&stdout_path).unwrap())
        .stderr(fs::File::create(&stderr_path).unwrap());
    if after_verification {
        command.env(DRAIN_GATE_ENV, &drain_gate);
    } else {
        command.env_remove(DRAIN_GATE_ENV);
    }
    let child = command.spawn().unwrap();
    let mut child = SignalChild {
        child,
        trial_dir: trial_dir.clone(),
        resources: Vec::new(),
    };

    let setup_deadline = Instant::now() + Duration::from_secs(120);
    let (resource, run_label) = loop {
        assert!(
            child.child.try_wait().unwrap().is_none(),
            "eval exited before its owned task container was observed: {}",
            fs::read_to_string(&stderr_path).unwrap()
        );
        if let Some(identity) = owned_task_identity(&trial_dir) {
            break identity;
        }
        assert!(
            Instant::now() < setup_deadline,
            "owned task custody was not observed: {}",
            fs::read_to_string(&stderr_path).unwrap()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    child.resources.push(resource.clone());
    if after_verification {
        let witness = trial_dir.join("verify-0/verification.json");
        loop {
            assert!(
                child.child.try_wait().unwrap().is_none(),
                "eval finished before the post-witness gate: {}",
                fs::read_to_string(&stderr_path).unwrap()
            );
            if drain_gate.join("ready").is_file() && witness.is_file() {
                break;
            }
            assert!(
                Instant::now() < setup_deadline,
                "post-witness gate was not reached: {}",
                fs::read_to_string(&stderr_path).unwrap()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    } else {
        loop {
            assert!(
                child.child.try_wait().unwrap().is_none(),
                "eval finished before verifier entry: {}",
                fs::read_to_string(&stderr_path).unwrap()
            );
            let top = docker_output(&["top", &resource, "-eo", "pid,args"]);
            if top.status.success() && String::from_utf8_lossy(&top.stdout).contains("sleep 600") {
                break;
            }
            assert!(
                Instant::now() < setup_deadline,
                "real verifier process was not observed: {}{}",
                String::from_utf8_lossy(&top.stdout),
                String::from_utf8_lossy(&top.stderr)
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    let signalled = Instant::now();
    kill(Pid::from_raw(child.child.id() as i32), Signal::SIGINT).unwrap();
    let status = loop {
        if let Some(status) = child.child.try_wait().unwrap() {
            break status;
        }
        assert!(
            signalled.elapsed() <= Duration::from_secs(30),
            "SIGINT did not settle within 30s: {}",
            fs::read_to_string(&stderr_path).unwrap()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(
        status.code(),
        Some(130),
        "stderr={}",
        fs::read_to_string(&stderr_path).unwrap()
    );
    let containers = docker_output(&[
        "ps",
        "-aq",
        "--filter",
        &format!("label={RUN_LABEL_KEY}={run_label}"),
    ]);
    assert!(
        containers.status.success(),
        "{}",
        String::from_utf8_lossy(&containers.stderr)
    );
    assert!(
        containers.stdout.is_empty(),
        "owned containers remain after SIGINT: {}",
        String::from_utf8_lossy(&containers.stdout)
    );

    let summary: Value =
        serde_json::from_str(fs::read_to_string(&stdout_path).unwrap().trim()).unwrap();
    let document: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    for value in [&summary, &document] {
        assert!(value["reward"].is_null(), "{value}");
        assert_eq!(value["verification"]["kind"], "not_run", "{value}");
        assert_eq!(value["completion"]["disposition"], "interrupted", "{value}");
    }
    assert_eq!(document["program_interrupted"], true);
    if after_verification {
        let witness: Value = serde_json::from_slice(
            &fs::read(trial_dir.join("verify-0/verification.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(witness["verification"]["kind"], "verified");
        assert_eq!(witness["verification"]["metrics"]["reward"], 1.0);
        assert!(document["program_reference"].is_object());
    } else {
        assert!(document.get("program_reference").is_none());
    }
    let run = aiperf_eval::runs::reporting::reader::read_run_dir(&run_dir).unwrap();
    let repetition = &run.profiles["m"].tasks[0].repetitions[0];
    assert_eq!(
        repetition.classification,
        aiperf_eval::model::report::classification::TrialClassification::Excluded {
            reason: aiperf_eval::model::report::classification::ExclusionReason::Cancelled,
        }
    );
    assert_eq!(repetition.reward, None);
    aiperf_eval::runs::reporting::write_report(&run_dir).unwrap();
    let report: Value =
        serde_json::from_slice(&fs::read(run_dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["profiles"]["m"]["complete"], false);
    assert_eq!(report["profiles"]["m"]["completion"], "incomplete");
    assert_eq!(report["profiles"]["m"]["excluded"], 1);
    assert_eq!(report["profiles"]["m"]["unscored"], 0);
    assert_eq!(report["profiles"]["m"]["passed"], 0);
}

#[tokio::test]
#[ignore = "requires a Docker daemon and alpine:3.20 with apk network access"]
async fn eval_run_explicit_one_step_sigint_before_verification_releases_resources() {
    run_explicit_one_step_sigint(false).await;
}

#[tokio::test]
#[ignore = "requires a Docker daemon and alpine:3.20 with apk network access"]
async fn eval_run_explicit_one_step_sigint_after_verification_releases_resources() {
    run_explicit_one_step_sigint(true).await;
}
