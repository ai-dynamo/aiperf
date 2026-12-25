// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval run` phase networks follow the task's authored Harbor policy.
//!
//! The fixture task (`tests/fixtures/harbor_s5b_network/swe-pypi-fixture`)
//! authors no network, so both phases run Harbor's default `public`. Its
//! verifier is SWE-shaped: like SWE-bench Verified's, it fetches its grader
//! dependency (a digest-pinned wheel) from PyPI at verify time and scores 0
//! when it cannot, so a network-less verifier would score a correct patch 0.
//! A second member (`swe-split-verifier-fixture`) runs its verifier in a
//! separate environment that authors `no-network` while its agent runs
//! Harbor's public default. The committed lock (`pypi.lock.json`) pins the
//! task repository's commit; the tests rebuild that repository
//! deterministically. The no-network
//! counterpart (`--network none` kept for a task authoring `no-network`) is
//! `test_eval_run_harbor`'s S5c fixture.

#![cfg(target_os = "linux")]
#![allow(clippy::await_holding_lock)] // Serializes the ignored Docker journeys.

use std::fs;
use std::path::{Path, PathBuf};

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use super::test_eval_run_harbor::{DOCKER_E2E_LOCK, commit_repository, copy_tree};
use crate::common::AIPerfHarness;
use crate::git_fixture::git;

const TASK_URL: &str = "https://example.invalid/s5b-network-tasks.git";
const REGISTRY_URL: &str = "https://example.invalid/s5b-network-registry.git";
const TASK_NAME: &str = "swe-pypi-fixture";
/// The member whose separate verifier environment authors `no-network`.
const SPLIT_TASK_NAME: &str = "swe-split-verifier-fixture";
/// Every member, in lock order.
const TASK_NAMES: [&str; 2] = [TASK_NAME, SPLIT_TASK_NAME];
const GOLD: &str = "sed -i 's/return 41/return 42/' app.py";
/// The grader's success line on its verifier stdout.
const GRADER_FETCHED: &str = "aiperf-fixture: grader dependency six 1.16.0 fetched from PyPI";

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5b_network")
}

fn committed_lock() -> PathBuf {
    fixture_root().join("pypi.lock.json")
}

/// Rebuilds the fixture task repository and returns it with its commit.
fn task_repository(root: &Path) -> (PathBuf, String) {
    let repository = root.join("tasks repository");
    fs::create_dir(&repository).unwrap();
    git(&repository, &["init", "--quiet", "--object-format=sha1"]);
    for name in TASK_NAMES {
        copy_tree(
            &fixture_root().join(name),
            &repository.join("tasks").join(name),
        );
    }
    let commit = commit_repository(&repository, &["tasks"]);
    (repository, commit)
}

fn locked_task_commit() -> String {
    let lock: Value = serde_json::from_slice(&fs::read(committed_lock()).unwrap()).unwrap();
    let members = lock["metadata"]["members"].as_array().unwrap();
    let names: Vec<&str> = members
        .iter()
        .map(|member| member["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, TASK_NAMES, "the committed lock's members");
    let commit = members[0]["git_commit_id"]
        .as_str()
        .expect("the committed lock pins the member commit");
    assert!(
        members
            .iter()
            .all(|member| member["git_commit_id"] == commit),
        "every member comes from the one fixture repository commit"
    );
    commit.to_owned()
}

/// Regenerates `pypi.lock.json` from the fixture (run by hand after a fixture
/// change: `AIPERF_S5B_NETWORK_LOCK_OUT=<path> cargo test ... -- --ignored
/// regenerate_network_fixture_lock`). Never runs automatically.
#[tokio::test]
#[ignore = "fixture maintenance: regenerates the committed network lock into AIPERF_S5B_NETWORK_LOCK_OUT"]
async fn regenerate_network_fixture_lock() {
    let out = PathBuf::from(
        std::env::var_os("AIPERF_S5B_NETWORK_LOCK_OUT").expect("AIPERF_S5B_NETWORK_LOCK_OUT"),
    );
    let root = tempfile::tempdir().unwrap();
    let (tasks, commit) = task_repository(root.path());
    let registry = root.path().join("registry repository");
    fs::create_dir(&registry).unwrap();
    git(&registry, &["init", "--quiet", "--object-format=sha1"]);
    fs::write(
        registry.join("registry.json"),
        serde_json::to_vec(&json!([{
            "name": "s5b-network", "version": "1.0",
            "description": "authored-network fixture",
            "tasks": TASK_NAMES.map(|name| json!({
                "name": name, "git_url": TASK_URL, "git_commit_id": commit,
                "path": format!("tasks/{name}")
            }))
        }]))
        .unwrap(),
    )
    .unwrap();
    let registry_revision = commit_repository(&registry, &["registry.json"]);
    // The lock writer requires a private output directory; write into the
    // temporary root, then copy to the requested path.
    let written = root.path().join("pypi.lock.json");
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    let result = harness.run_no_server(&format!(
        "eval dataset lock -o '{}' --repository '{TASK_URL}={}' --max-source-bytes 1048576 --max-source-entries 100 --harbor-dataset s5b-network@1.0 --registry-repository '{}' --registry-url {REGISTRY_URL} --registry-revision {registry_revision}",
        written.display(),
        tasks.display(),
        registry.display(),
    ));
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    fs::copy(&written, &out).unwrap();
}

/// The committed lock still re-acquires from the committed fixture.
#[tokio::test]
async fn the_committed_network_fixture_lock_reacquires_from_the_fixture() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, commit) = task_repository(root.path());
    assert_eq!(
        commit,
        locked_task_commit(),
        "the rebuilt fixture repository does not reproduce the locked commit; \
         regenerate pypi.lock.json (regenerate_network_fixture_lock)"
    );
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    let result = harness.run_no_server(&format!(
        "eval dataset acquire --lock '{}' --repository '{TASK_URL}={}' --max-source-bytes 1048576 --max-source-entries 100",
        committed_lock().display(),
        tasks.display(),
    ));
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    let report: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(report["kind"], "harbor-dataset-lock-v1");
    assert_eq!(report["member_count"], TASK_NAMES.len());
    assert_eq!(report["verified_members"], TASK_NAMES.len());
}

/// Writes one scenario's `eval.yaml` over member `task` with its authored
/// `sandbox:` flow mapping; these scenarios build images per trial.
fn write_config(dir: &Path, tasks: &Path, task: &str, url: &str, sandbox: &str) -> PathBuf {
    let config = dir.join("eval.yaml");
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
  tasks: [{task}]
endpoint_profiles:
  m: {{ urls: ["{url}/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 12, wall_time_seconds: 240, command_timeout_seconds: 600 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 256 }}
sandbox: {sandbox}
"#,
            lock = committed_lock().display(),
            tasks = tasks.display(),
        ),
    )
    .unwrap();
    config
}

/// An in-place verifier runs in the agent container, which never changes
/// network: narrowing the verifier of a public task is refused before the
/// run directory (or any container) exists. Docker-free: the refusal lands
/// at resolution, after the lock is re-acquired and the member bound.
#[tokio::test]
async fn an_in_place_verifier_that_would_switch_networks_is_refused_before_anything_runs() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, _) = task_repository(root.path());
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    for egress in ["none", "offline_prewarmed"] {
        let dir = root.path().join(egress);
        fs::create_dir(&dir).unwrap();
        let config = write_config(
            &dir,
            &tasks,
            TASK_NAME,
            "http://127.0.0.1:9",
            &format!("{{ verify: in_place, verifier_egress: {egress} }}"),
        );
        let run_dir = dir.join("run");
        let result = harness.run_no_server(&format!(
            "eval run '{}' -o '{}'",
            config.display(),
            run_dir.display()
        ));
        assert!(!result.success(), "{egress}: {}", result.stdout);
        assert!(
            result.stderr.contains("in_place verification")
                && result
                    .stderr
                    .contains("public network cannot become no-network")
                && result.stderr.contains("use verify: fresh"),
            "{egress}: {}",
            result.stderr
        );
        assert!(!run_dir.exists(), "{egress}: no run directory was created");
    }
}

/// The authored twin: a task whose separate verifier environment authors
/// `no-network` under a public agent is refused for in-place verification
/// under the default `authored` egress, before the run directory exists.
#[tokio::test]
async fn an_in_place_verifier_of_an_authored_split_task_is_refused_before_anything_runs() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, _) = task_repository(root.path());
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    let config = write_config(
        root.path(),
        &tasks,
        SPLIT_TASK_NAME,
        "http://127.0.0.1:9",
        "{ verify: in_place }",
    );
    let run_dir = root.path().join("run");
    let result = harness.run_no_server(&format!(
        "eval run '{}' -o '{}'",
        config.display(),
        run_dir.display()
    ));
    assert!(!result.success(), "{}", result.stdout);
    assert!(
        result
            .stderr
            .contains("in_place conflicts with the task's separate verifier"),
        "{}",
        result.stderr
    );
    assert!(!run_dir.exists(), "no run directory was created");
}

/// One Docker scenario's outcome.
struct Ran {
    summary: Value,
    plan: Value,
    attempt: Value,
    patch: String,
    verifier_stdout: String,
    stderr: String,
}

impl Ran {
    fn evidence(&self) -> String {
        format!(
            "summary={}\nattempt={}\npatch={}\nverifier stdout={}\nstderr={}",
            self.summary, self.attempt, self.patch, self.verifier_stdout, self.stderr
        )
    }
}

async fn run_scenario(
    root: &Path,
    tasks: &Path,
    name: &str,
    commands: &[&str],
    sandbox: &str,
) -> Ran {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: commands
            .iter()
            .map(|command| (*command).to_owned())
            .collect(),
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let dir = root.join(name);
    fs::create_dir(&dir).unwrap();
    let config = write_config(&dir, tasks, TASK_NAME, &harness.mock.url, sandbox);
    let run_dir = dir.join("run");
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
        "{name}: exit={} stdout={} stderr={}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let trial_dir = run_dir
        .join("trials/m")
        .join(TASK_NAME)
        .join("rep-0/trial-0");
    Ran {
        summary: serde_json::from_str(result.stdout.trim()).unwrap(),
        plan: serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap(),
        attempt: serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap(),
        patch: fs::read_to_string(trial_dir.join("patch.diff")).unwrap_or_default(),
        verifier_stdout: fs::read_to_string(trial_dir.join("verifier/stdout.txt"))
            .unwrap_or_default(),
        stderr: result.stderr,
    }
}

fn assert_reward(ran: &Ran, name: &str, reward: f64, apply: &str) {
    assert_eq!(
        ran.summary["reward"],
        json!(reward),
        "{name}: {}",
        ran.evidence()
    );
    assert_eq!(ran.attempt["reward"], json!(reward), "{name}");
    assert_eq!(ran.attempt["verification"]["kind"], "verified", "{name}");
    assert_eq!(ran.attempt["verification"]["apply"], apply, "{name}");
}

/// The agent writes its own phase posture into the work tree, so the frozen
/// patch carries it: the proxy/CA variables it sees (any variable whose name
/// configures a proxy or trust store, as the fixture verifier also checks), its capability bounding
/// set and no-new-privileges flag, its pids limit, and whether it reaches
/// the internet.
const AGENT_POSTURE_PROBE: &str = "{ printf 'proxy-ca=['; env | cut -d= -f1 | grep -i -E 'proxy|cert|ca_?bundle|cafile|cainfo|capath' | sort | tr '\\n' ' '; printf ']\\n'; grep -E '^(CapBnd|NoNewPrivs):' /proc/self/status; printf 'pids.max=%s\\n' \"$(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo unavailable)\"; if wget -q -T 20 -O /dev/null https://pypi.org/simple/six/; then echo internet=reached; else echo internet=blocked; fi; } > posture.txt 2>&1";

/// A plain `docker run` of the fixture's base image with no flags: the
/// daemon's own defaults (the pids limit and capability bounding set a
/// Harbor container on this daemon gets), the control the phases are
/// compared against.
fn plain_docker_control() -> (String, String) {
    let output = std::process::Command::new("docker")
        .args([
            "run",
            "--rm",
            "alpine:3.20",
            "sh",
            "-c",
            "cat /sys/fs/cgroup/pids.max 2>/dev/null || echo unavailable; \
             grep '^CapBnd:' /proc/self/status | cut -f2",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut lines = stdout.lines().map(str::to_owned);
    (lines.next().unwrap(), lines.next().unwrap())
}

/// The Harbor-public task through `eval run`: the agent phase reaches the
/// internet, the verifier fetches its grader dependency from PyPI and scores
/// the gold patch 1, in fresh and in-place verification, with no proxy or CA
/// variables in either phase and the plain-Docker control's pids limit and
/// capability bounding set; narrowing the verifier to no network turns the
/// same gold patch into 0 because the grader dependency cannot be fetched.
#[tokio::test]
#[ignore = "requires a Docker daemon, the static command authority, alpine:3.20, apk network access at image build, and direct internet access to pypi.org"]
async fn eval_run_public_task_phases_reach_pypi_without_proxy_or_ca_overrides() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, commit) = task_repository(root.path());
    assert_eq!(commit, locked_task_commit());

    // Gold under the default (authored) egress, fresh verify.
    let gold = run_scenario(
        root.path(),
        &tasks,
        "gold",
        &[AGENT_POSTURE_PROBE, GOLD],
        "{ verify: fresh }",
    )
    .await;
    assert_reward(&gold, "gold", 1.0, "index");
    for labels in [&gold.attempt["sandbox"], &gold.plan["dataset"]["sandbox"]] {
        assert_eq!(labels["verifier_egress"], "authored", "{labels}");
        assert_eq!(labels["agent_network"], "public", "{labels}");
        assert_eq!(labels["verifier_network"], "public", "{labels}");
        assert_eq!(labels["egress_assertion"], "enforced", "{labels}");
    }
    assert!(
        gold.verifier_stdout.contains(GRADER_FETCHED),
        "{}",
        gold.evidence()
    );
    let (control_pids, control_caps) = plain_docker_control();
    // The verifier phase: no proxy/CA variables, the plain container's pids
    // limit and capability bounding set, and no no-new-privileges flag
    // (task containers match Harbor: none), as in the agent phase below.
    for line in [
        "verifier proxy/CA variables: []".to_owned(),
        format!("verifier pids.max: {control_pids}"),
        format!("verifier CapBnd: {control_caps}"),
        "verifier NoNewPrivs: 0".to_owned(),
    ] {
        assert!(
            gold.verifier_stdout.contains(line.as_str()),
            "missing {line:?}: {}",
            gold.evidence()
        );
    }
    // The agent phase: public, no proxy/CA variables, the plain container's
    // capability bounding set and pids limit (none of eval run's own —
    // task containers carry no capability drops or no-new-privileges flag,
    // matching Harbor).
    for line in [
        "+proxy-ca=[]".to_owned(),
        format!("+CapBnd:\t{control_caps}"),
        "+NoNewPrivs:\t0".to_owned(),
        format!("+pids.max={control_pids}"),
        "+internet=reached".to_owned(),
    ] {
        assert!(
            gold.patch.contains(line.as_str()),
            "missing {line:?}: {}",
            gold.evidence()
        );
    }

    // The same gold edit graded live (the verifier shares the agent
    // container's public network, without a Git patch).
    let in_place = run_scenario(
        root.path(),
        &tasks,
        "in-place",
        &[GOLD],
        "{ verify: in_place }",
    )
    .await;
    assert_reward(&in_place, "in-place", 1.0, "in_place");
    assert_eq!(in_place.attempt["sandbox"]["verify"], "in_place");
    assert_eq!(
        in_place.attempt["verification_authority"],
        "live_environment"
    );
    assert!(in_place.attempt["base_commit"].is_null());
    assert!(in_place.attempt["base_tree"].is_null());
    assert!(in_place.attempt["patch"].is_null());
    assert!(in_place.patch.is_empty());
    assert!(
        in_place.verifier_stdout.contains(GRADER_FETCHED),
        "{}",
        in_place.evidence()
    );

    // The operator narrows the verifier to no network: the agent phase stays
    // public, the grader dependency cannot be fetched, and the correct patch
    // scores the false 0 an all-`none` eval run produced for every SWE task.
    let narrowed = run_scenario(
        root.path(),
        &tasks,
        "narrowed",
        &[GOLD],
        "{ verify: fresh, verifier_egress: none }",
    )
    .await;
    assert_reward(&narrowed, "narrowed", 0.0, "index");
    assert_eq!(narrowed.attempt["sandbox"]["agent_network"], "public");
    assert_eq!(
        narrowed.attempt["sandbox"]["verifier_network"],
        "no-network"
    );
    assert!(
        narrowed
            .verifier_stdout
            .contains("fetching the grader dependency from PyPI failed")
            && !narrowed.verifier_stdout.contains(GRADER_FETCHED),
        "{}",
        narrowed.evidence()
    );
}
