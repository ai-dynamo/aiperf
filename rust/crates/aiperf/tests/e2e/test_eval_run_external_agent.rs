// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval run` with `agent.kind: external` and a keyless model
//! binding over a Harbor lock. Internal NativeGraph library
//! execution is separate from this public configuration path.
//!
//! Docker-free (always run):
//! - the NEW keyed-profile refusal: an external agent's endpoint profile
//!   naming `api_key_env` is refused before the variable is read (a canary
//!   value is set and must appear nowhere; with the variable unset the same
//!   refusal fires, which a read would have turned into "not set"), before
//!   the binding or the lock is read and before any run directory exists;
//! - the five refusals moved with the binding, each with its landed
//!   message, before Docker: a binding that is not keyless, an unsupported
//!   version, a task without a declared public environment or agent network,
//!   task-authored `OPENAI_API_KEY` / `OPENAI_BASE_URL`, and a URL with
//!   userinfo or a query; plus the binding/profile URL agreement.
//!
//! Docker (ignored; `--ignored` on a Docker host): the keyless probe journey
//! (verified reward, `capture: missing`, null counters, the public agent
//! network, the untrusted-artifact collection boundary, a lying agent that
//! cannot move the reward, and the host-key canary absent from the container
//! environment and every output), the Inspect `terminal_v1` journey, and the
//! terminal-launcher wall journey (an external agent whose command outlives
//! its window is a proven exit-124 wall limit, frozen and verified with the
//! container kept — never an interrupted exec whose cleanup removes the
//! container and re-rolls the trial as infrastructure).
//!
//! Every task repository and lock is built here through the landed
//! acquire-only lock path from the committed fixtures under
//! `tests/fixtures/harbor_external/`.

#![cfg(target_os = "linux")]
#![allow(clippy::await_holding_lock)] // Serializes the ignored Docker journeys.

use crate::git_fixture::git;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::execution::contracts::capture_evidence::ExternalCaptureSession;
use aiperf_eval::execution::contracts::terminal_identity::association::TerminalAssociationV1;
use aiperf_eval::execution::contracts::terminal_result::TerminalTrialRecord;
use aiperf_eval::model::wire::agent_stage::{AgentStageRecord, ClosedAgentStageRecord};
use aiperf_eval::model::wire::external_agent::ExternalTerminalRecord;
use aiperf_eval::model::wire::task::runtime::{CommandState, OwnedTaskIdentity};
use aiperf_eval::runs::run_plan::terminal::{TerminalPlanSource, TerminalPlanV1};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

const TASK_URL: &str = "https://example.invalid/external-agent-tasks.git";
const REGISTRY_URL: &str = "https://example.invalid/external-agent-registry.git";
/// A value that must never appear in any output, log or container
/// environment.
const CANARY: &str = "external-agent-canary-0f3c9b7e-upstream-key";
/// The host variable the keyed profile names.
const CANARY_VARIABLE: &str = "EXTERNAL_AGENT_CANARY_UPSTREAM_KEY";
/// The five keyless-binding refusals owned by `aiperf_eval::execution::task::binding`.
const NOT_KEYLESS: &str = "agent.kind: external does not accept agent.model_binding without a keyless [external_driver_binding]";
const VERSION: &str = "unsupported keyless external Driver model runtime version";
const NETWORK: &str =
    "keyless external Driver model binding requires the task's declared public network";
const OPENAI_ENV: &str =
    "keyless external Driver model binding conflicts with task-authored OpenAI environment";
const URL: &str =
    "keyless external Driver model URL must be HTTP(S) without credentials or query parameters";

static DOCKER_E2E_LOCK: Mutex<()> = Mutex::new(());

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_external")
}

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
            "external-agent fixture",
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

/// Copies `source` into `destination` with fixed modes (0755 for scripts,
/// 0644 otherwise), independent of the checkout's mode bits.
fn copy_tree(source: &Path, destination: &Path) {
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
            let mode = if path
                .extension()
                .is_some_and(|extension| extension == "sh" || extension == "py")
            {
                0o755
            } else {
                0o644
            };
            fs::set_permissions(&target, fs::Permissions::from_mode(mode)).unwrap();
        }
    }
}

/// One lock member: its name, the committed fixture it copies and an
/// optional `task.toml` replacement `(from, to)`.
struct Member<'a> {
    name: &'a str,
    fixture: &'a str,
    replace: Option<(&'a str, &'a str)>,
}

impl<'a> Member<'a> {
    const fn copy(name: &'a str, fixture: &'a str) -> Self {
        Self {
            name,
            fixture,
            replace: None,
        }
    }

    const fn mutated(name: &'a str, fixture: &'a str, from: &'a str, to: &'a str) -> Self {
        Self {
            name,
            fixture,
            replace: Some((from, to)),
        }
    }
}

/// A task repository, a registry naming its members and a lock created
/// through the landed acquire-only path.
struct Fixture {
    root: tempfile::TempDir,
    tasks: PathBuf,
    lock: PathBuf,
}

impl Fixture {
    fn new(members: &[Member<'_>]) -> Self {
        let root = tempfile::tempdir().unwrap();
        let tasks = root.path().join("tasks");
        fs::create_dir(&tasks).unwrap();
        git(&tasks, &["init", "--quiet", "--object-format=sha1"]);
        for member in members {
            let task = tasks.join("tasks").join(member.name);
            copy_tree(&fixtures().join(member.fixture), &task);
            if let Some((from, to)) = member.replace {
                let manifest = fs::read_to_string(task.join("task.toml")).unwrap();
                assert!(manifest.contains(from), "{}: {from:?}", member.name);
                fs::write(task.join("task.toml"), manifest.replacen(from, to, 1)).unwrap();
            }
        }
        let commit = commit_all(&tasks);
        let registry = root.path().join("registry");
        fs::create_dir(&registry).unwrap();
        git(&registry, &["init", "--quiet", "--object-format=sha1"]);
        let entries: Vec<Value> = members
            .iter()
            .map(|member| {
                json!({
                    "name": member.name, "git_url": TASK_URL, "git_commit_id": commit,
                    "path": format!("tasks/{}", member.name)
                })
            })
            .collect();
        fs::write(
            registry.join("registry.json"),
            json!([{ "name": "external-agent", "version": "1.0", "description": "external-agent fixture", "tasks": entries }])
                .to_string(),
        )
        .unwrap();
        let registry_revision = commit_all(&registry);
        let lock = root.path().join("external-agent.lock.json");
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
            "16777216",
            "--max-source-entries",
            "1000",
            "--harbor-dataset",
            "external-agent@1.0",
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
        Self { root, tasks, lock }
    }

    fn path(&self) -> &Path {
        self.root.path()
    }
}

/// Writes a versioned keyless binding file.
fn binding(directory: &Path, name: &str, body: &str) -> PathBuf {
    let path = directory.join(name);
    fs::write(&path, body).unwrap();
    path
}

fn keyless(url: &str) -> String {
    format!("version = 1\n[external_driver_binding]\nbase_url = \"{url}\"\n")
}

/// One `aiperf.eval/1` external-agent document.
struct Document<'a> {
    lock: &'a Path,
    tasks: &'a Path,
    task: &'a str,
    command: &'a [&'a str],
    binding: &'a Path,
    profile_url: &'a str,
    api_key_env: Option<&'a str>,
    /// The `capture:` section's rendered YAML body, when the run configures
    /// the capture plane.
    capture: Option<String>,
    /// The sandbox's verifier egress narrowing (`authored` keeps the task's
    /// own verifier network).
    verifier_egress: &'a str,
    wall_time_seconds: f64,
}

impl Document<'_> {
    fn write(&self, path: &Path) {
        let command: Vec<Value> = self.command.iter().map(|arg| Value::from(*arg)).collect();
        let key = self
            .api_key_env
            .map(|variable| format!(", api_key_env: \"{variable}\""))
            .unwrap_or_default();
        let capture = self.capture.clone().unwrap_or_default();
        let egress = self.verifier_egress;
        let wall = self.wall_time_seconds;
        fs::write(
            path,
            format!(
                r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 16777216
  max_source_entries: 1000
  tasks: [{task}]
endpoint_profiles:
  keyless: {{ urls: ["{url}"], model: "mock-model", streaming: true{key} }}
agent:
  kind: external
  command: {command}
  model_binding: "{binding}"
  limits: {{ wall_time_seconds: {wall} }}
sandbox: {{ verify: fresh, verifier_egress: {egress} }}
{capture}"#,
                lock = self.lock.display(),
                tasks = self.tasks.display(),
                task = self.task,
                url = self.profile_url,
                command = Value::from(command),
                binding = self.binding.display(),
            ),
        )
        .unwrap();
    }
}

/// One `aiperf.eval/1` provider-agent document (`agent.provider`), which
/// builds the installed CLI's command from the endpoint profile instead of
/// an authored `command` + keyless binding.
struct ProviderDocument<'a> {
    lock: &'a Path,
    tasks: &'a Path,
    task: &'a str,
    profile_url: &'a str,
    provider: &'a str,
    /// The `capture:` section's rendered YAML body, when the run configures
    /// the capture plane.
    capture: Option<String>,
}

impl ProviderDocument<'_> {
    fn write(&self, path: &Path) {
        let capture = self.capture.clone().unwrap_or_default();
        fs::write(
            path,
            format!(
                r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 16777216
  max_source_entries: 1000
  tasks: [{task}]
endpoint_profiles:
  keyless: {{ urls: ["{url}"], model: "mock-model", streaming: true }}
agent:
  kind: external
  provider: {provider}
  limits: {{ wall_time_seconds: 240.0 }}
sandbox: {{ verifier_egress: none }}
{capture}"#,
                lock = self.lock.display(),
                tasks = self.tasks.display(),
                task = self.task,
                url = self.profile_url,
                provider = self.provider,
            ),
        )
        .unwrap();
    }
}

/// Runs `aiperf eval run CONFIG -o OUT` with `env` added and `remove`
/// removed from the inherited environment.
fn eval_run(config: &Path, out: &Path, env: &[(&str, &str)], remove: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([OsStr::new("eval"), OsStr::new("run"), config.as_os_str()])
        .arg("-o")
        .arg(out)
        .env("RUST_LOG", "debug");
    for (key, value) in env {
        command.env(key, value);
    }
    for key in remove {
        command.env_remove(key);
    }
    command.output().unwrap()
}

/// Asserts the run was refused before anything ran: a failing exit, the
/// expected diagnostic on stderr, no stdout, no run directory and no canary.
fn assert_refused(output: &Output, out: &Path, needle: &str, case: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{case}: must fail");
    assert!(
        stderr.contains(needle),
        "{case}: expected {needle:?}, stderr: {stderr}"
    );
    assert!(stdout.trim().is_empty(), "{case}: stdout: {stdout}");
    assert!(
        !out.exists(),
        "{case}: a refusal before Docker creates no run directory"
    );
    for text in [&stdout, &stderr] {
        assert!(
            !text.contains(CANARY) && !text.contains("host-upstream-secret"),
            "{case}: a secret leaked into the output"
        );
    }
}

/// Claim 3 (NEW credential boundary): a keyed endpoint profile is refused
/// for an external agent before its variable is read. The canary is set (it
/// must appear nowhere), then unset: the same refusal fires, where a read
/// would have failed as "not set". The lock and the binding paths do not
/// exist, so the refusal also precedes every file read.
#[test]
fn a_keyed_profile_is_refused_before_its_variable_is_read() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("eval.yaml");
    Document {
        lock: &root.path().join("never-read.lock.json"),
        tasks: &root.path().join("never-read-tasks"),
        task: "probe",
        command: &["python3", "/opt/probe/probe.py", "honest"],
        binding: &root.path().join("never-read-binding.toml"),
        profile_url: "http://model.invalid:18077/v1",
        api_key_env: Some(CANARY_VARIABLE),
        capture: None,
        verifier_egress: "none",
        wall_time_seconds: 240.0,
    }
    .write(&config);
    let refusal = "agent.kind: external refuses endpoint profile \"keyless\": it names api_key_env";
    let out = root.path().join("run-set");
    let output = eval_run(
        &config,
        &out,
        &[(CANARY_VARIABLE, CANARY), ("OPENAI_API_KEY", CANARY)],
        &[],
    );
    assert_refused(&output, &out, refusal, "canary set");
    let out = root.path().join("run-unset");
    let output = eval_run(&config, &out, &[], &[CANARY_VARIABLE]);
    assert_refused(&output, &out, refusal, "canary unset");
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains("is not set"),
        "the variable must never be read"
    );
}

/// Claim 1 boundary on the framed route: a `terminal_v1` document naming a
/// keyed endpoint profile is refused before the variable is read and before
/// any acquisition, run directory or Docker effect — the terminal product
/// composes the same endpoint-profile admission as the plain external command
/// route (`validate_terminal_product` reuses the single-trial validators).
/// The dataset path names the real pinned fixture so the refusal is provably
/// the profile's, not an acquisition failure's.
#[test]
fn the_terminal_product_refuses_a_keyed_profile_before_effects() {
    let root = tempfile::tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inspect_terminal_v1");
    let config = root.path().join("eval.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: local
  path: "{fixture}"
endpoint_profiles:
  keyless: {{ urls: ["http://model.invalid:18077/v1"], model: "mock-model", streaming: true, api_key_env: "{CANARY_VARIABLE}" }}
agent:
  kind: external
  model_binding: "{binding}"
sandbox: {{ verify: fresh, verifier_egress: none }}
"#,
            fixture = fixture.display(),
            binding = root.path().join("never-read-binding.toml").display(),
        ),
    )
    .unwrap();
    let refusal = "agent.kind: external refuses endpoint profile \"keyless\": it names api_key_env";
    let out = root.path().join("run-set");
    let output = eval_run(
        &config,
        &out,
        &[(CANARY_VARIABLE, CANARY), ("OPENAI_API_KEY", CANARY)],
        &[],
    );
    assert_refused(&output, &out, refusal, "terminal canary set");
    let out = root.path().join("run-unset");
    let output = eval_run(&config, &out, &[], &[CANARY_VARIABLE]);
    assert_refused(&output, &out, refusal, "terminal canary unset");
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains("is not set"),
        "the variable must never be read"
    );
}

/// Claim 1 (framed journey): the pinned Inspect `terminal_v1` package
/// (schema 1.1, `profile = "externally_driven"`, factory `terminal_v1`,
/// inspect-ai==0.3.297 at upstream tag commit
/// 675c9e08b0f8187651ff6aad04cbdfbc55f8ddd7) runs through the framed JSONL
/// protocol on the shared lifecycle against the keyless scripted mock: the
/// summary carries the durable identity-bound `external_terminal` receipt
/// record (a plain command journey has none), the AIPerf-sealed separate
/// verifier authors reward 1 from the transported answer artifact while
/// Inspect's own scorer is deliberately INCORRECT, capture stays `missing`
/// with model metrics absent (never zero), and the host-key canary appears
/// in no output or artifact byte. Provider qualification and deliberate Docker
/// agent-protocol enablement are still pending, just as for the Harbor arm.
#[test]
#[ignore = "requires qualified Docker agent-protocol enablement, a Docker daemon, the static command authority, the pinned Inspect image build (python:3.12-slim, apt and PyPI egress) and the pinned python:3.12-slim mock image"]
fn the_framed_terminal_v1_package_runs_through_the_shared_lifecycle() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = tempfile::tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inspect_terminal_v1");
    let mock = DockerMock::start(&nonce());
    let binding = binding(root.path(), "keyless.toml", &keyless(&mock.url()));
    let config = root.path().join("eval.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: local
  path: "{fixture}"
endpoint_profiles:
  keyless: {{ urls: ["{url}"], model: "mock-model", streaming: true }}
agent:
  kind: external
  model_binding: "{binding}"
  limits: {{ wall_time_seconds: 240.0 }}
sandbox: {{ verify: fresh, verifier_egress: none }}
"#,
            fixture = fixture.display(),
            url = mock.url(),
            binding = binding.display(),
        ),
    )
    .unwrap();
    let run_dir = root.path().join("run");
    let output = eval_run(&config, &run_dir, &[("OPENAI_API_KEY", CANARY)], &[]);
    let ran = read_terminal_run(run_dir, output, "example/inspect-terminal-v1");
    assert_terminal_framed_attempt(&ran, &mock);
}

#[test]
fn external_model_binding_in_place_split_verifier_is_refused_before_image_work() {
    let fixture = Fixture::new(&[Member::mutated(
        "probe",
        "keyless-probe",
        "[verifier]\ntimeout_sec = 60.0",
        "[verifier]\ntimeout_sec = 60.0\n[verifier.environment]\nnetwork = \"public\"\nworkdir = \"/verifier\"",
    )]);
    let binding = binding(
        fixture.path(),
        "binding.toml",
        &keyless("http://model.invalid:18077/v1"),
    );
    let out = fixture.path().join("run-in-place");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(&fixture.lock)
    .arg("--repository")
    .arg(format!("{TASK_URL}={}", fixture.tasks.display()))
    .args(["-a", "external", "--model-binding"])
    .arg(&binding)
    .args([
        "-m",
        "hosted_vllm/mock-model",
        "--url",
        "http://model.invalid:18077/v1",
        "--cache-dir",
    ])
    .arg(fixture.path().join("cache"))
    .args(["--verify", "in_place", "--allow-full-tree", "-o"])
    .arg(&out)
    .output()
    .unwrap();
    assert_refused(
        &output,
        &out,
        "in_place conflicts with the task's separate verifier",
        "external model-binding in_place split verifier",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.to_ascii_lowercase().contains("docker"),
        "policy refusal must precede provider inspection: {stderr}"
    );
}

/// Claim 2: each moved refusal fires with its landed message through `eval
/// run`, before Docker (no run directory). The file-level refusals (shape,
/// version, URL) precede the lock read; the task-level ones (networks,
/// OpenAI environment) fire at admission, before binding.
#[test]
fn the_moved_binding_refusals_fire_with_their_landed_messages() {
    let fixture = Fixture::new(&[
        Member::copy("probe", "keyless-probe"),
        Member::mutated(
            "agent-network",
            "keyless-probe",
            "[agent]\nnetwork = \"public\"",
            "[agent]\nnetwork = \"no-network\"",
        ),
        Member::mutated(
            "environment-network",
            "keyless-probe",
            "[environment]\nworkdir = \"/testbed\"\nnetwork = \"public\"",
            "[environment]\nworkdir = \"/testbed\"\nnetwork = \"no-network\"",
        ),
        Member::mutated(
            "authored-key",
            "keyless-probe",
            "[verifier]",
            "[environment.env]\nOPENAI_API_KEY = \"task-authored\"\n[verifier]",
        ),
        Member::mutated(
            "authored-url",
            "keyless-probe",
            "[verifier]",
            "[environment.env]\nOPENAI_BASE_URL = \"http://elsewhere.invalid/v1\"\n[verifier]",
        ),
    ]);
    let url = "http://model.invalid:18077/v1";
    let good = binding(fixture.path(), "keyless.toml", &keyless(url));
    let cases: Vec<(String, &str, PathBuf, &str)> = vec![
        (
            "key-bearing binding".to_owned(),
            "probe",
            binding(
                fixture.path(),
                "keyed.toml",
                &format!("{}api_key = \"host-upstream-secret\"\n", keyless(url)),
            ),
            NOT_KEYLESS,
        ),
        (
            "not TOML".to_owned(),
            "probe",
            binding(fixture.path(), "garbage.toml", "base_url = ["),
            NOT_KEYLESS,
        ),
        (
            "version".to_owned(),
            "probe",
            binding(
                fixture.path(),
                "v2.toml",
                &keyless(url).replace("version = 1", "version = 2"),
            ),
            VERSION,
        ),
        (
            "URL userinfo".to_owned(),
            "probe",
            binding(
                fixture.path(),
                "userinfo.toml",
                &keyless("http://user:host-upstream-secret@model.invalid:18077/v1"),
            ),
            URL,
        ),
        (
            "URL query".to_owned(),
            "probe",
            binding(
                fixture.path(),
                "query.toml",
                &keyless("http://model.invalid:18077/v1?key=host-upstream-secret"),
            ),
            URL,
        ),
        (
            "agent network".to_owned(),
            "agent-network",
            good.clone(),
            NETWORK,
        ),
        (
            "environment network".to_owned(),
            "environment-network",
            good.clone(),
            NETWORK,
        ),
        (
            "task-authored key".to_owned(),
            "authored-key",
            good.clone(),
            OPENAI_ENV,
        ),
        (
            "task-authored URL".to_owned(),
            "authored-url",
            good.clone(),
            OPENAI_ENV,
        ),
    ];
    for (case, task, binding, needle) in cases {
        let config = fixture
            .path()
            .join(format!("{task}-{}.yaml", case.replace(' ', "-")));
        Document {
            lock: &fixture.lock,
            tasks: &fixture.tasks,
            task,
            command: &["python3", "/opt/probe/probe.py", "honest"],
            binding: &binding,
            profile_url: url,
            api_key_env: None,
            capture: None,
            verifier_egress: "none",
            wall_time_seconds: 240.0,
        }
        .write(&config);
        let out = fixture
            .path()
            .join(format!("run-{}", case.replace(' ', "-")));
        let output = eval_run(&config, &out, &[], &[]);
        assert_refused(&output, &out, needle, &case);
    }
    // The endpoint profile names the arm the bound endpoint belongs to.
    let config = fixture.path().join("mismatch.yaml");
    Document {
        lock: &fixture.lock,
        tasks: &fixture.tasks,
        task: "probe",
        command: &["python3", "/opt/probe/probe.py", "honest"],
        binding: &good,
        profile_url: "http://other.invalid:18077/v1",
        api_key_env: None,
        capture: None,
        verifier_egress: "none",
        wall_time_seconds: 240.0,
    }
    .write(&config);
    let out = fixture.path().join("run-mismatch");
    let output = eval_run(&config, &out, &[], &[]);
    assert_refused(
        &output,
        &out,
        "agent.model_binding's base_url must be the endpoint profile's only url",
        "profile URL mismatch",
    );
}

/// The scripted keyless model in a container on the public task network
/// (the mock), named with this test's own nonce; it removes only
/// its own container.
struct DockerMock {
    name: String,
}

impl DockerMock {
    const PORT: u16 = 18077;

    fn start(nonce: &str) -> Self {
        let network = Command::new("docker")
            .args(["network", "inspect", "aiperf-eval-public"])
            .output()
            .unwrap();
        if !network.status.success() {
            let created = Command::new("docker")
                .args(["network", "create", "aiperf-eval-public"])
                .output()
                .unwrap();
            assert!(created.status.success(), "create the public task network");
        }
        let name = format!("external-agent-mock-{nonce}");
        let script =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inspect_terminal_mock.py");
        let started = Command::new("docker")
            .args(["run", "--detach", "--rm", "--name", &name, "--network", "aiperf-eval-public"])
            .arg("--mount")
            .arg(format!("type=bind,src={},dst=/server.py,readonly", script.display()))
            .args([
                "--entrypoint",
                "python",
                "python:3.12-slim@sha256:423ed6ab25b1921a477529254bfeeabf5855151dc2c3141699a1bfc852199fbf",
                "-u",
                "/server.py",
                "--port",
                &Self::PORT.to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            started.status.success(),
            "start the scripted model: {}",
            String::from_utf8_lossy(&started.stderr)
        );
        let mock = Self { name };
        for _ in 0..200 {
            if mock.logs().contains(&format!("PORT={}", Self::PORT)) {
                return mock;
            }
            thread::sleep(Duration::from_millis(50));
        }
        panic!("the scripted model did not become ready");
    }

    fn url(&self) -> String {
        format!("http://{}:{}/v1", self.name, Self::PORT)
    }

    fn logs(&self) -> String {
        let output = Command::new("docker")
            .args(["logs", &self.name])
            .output()
            .unwrap();
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    }
}

impl Drop for DockerMock {
    fn drop(&mut self) {
        let _ = Command::new("docker")
            .args(["rm", "--force", &self.name])
            .output();
    }
}

fn nonce() -> String {
    format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

/// One external run's raw outputs.
struct Ran {
    summary: Value,
    plan: Value,
    attempt: Value,
    trial_dir: PathBuf,
    run_dir: PathBuf,
    stdout: String,
    stderr: String,
    output: Output,
}

impl Ran {
    fn evidence(&self) -> String {
        // Semantic failures can follow a successful CLI exit. Read only the
        // fixed transcript path (no-follow, at most 2 MiB); redact complete
        // bounded streams before taking UTF-8-safe 4096-byte tails. The helper
        // projects scalar trial metadata, never the task/environment document.
        crate::common::eval_failure_diagnostics(&self.trial_dir, &self.output, &[CANARY])
    }
}

#[test]
fn semantic_failure_evidence_retains_redacted_agent_output_after_cli_success() {
    use std::os::unix::process::ExitStatusExt;

    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("agent")).unwrap();
    let attempt = json!({
        "verification": {"kind": "no_reward"},
        "environment": {"DO_NOT_DUMP_ENV": "private-task-value"},
    });
    fs::write(root.path().join("trial.json"), attempt.to_string()).unwrap();
    fs::write(
        root.path().join("agent/stdout.txt"),
        format!("Inspect startup failed\n{CANARY}\nAuthorization: Bearer fixture-token\n"),
    )
    .unwrap();
    let ran = Ran {
        summary: json!({}),
        plan: json!({}),
        attempt,
        trial_dir: root.path().to_owned(),
        run_dir: root.path().to_owned(),
        stdout: "{}".to_owned(),
        stderr: String::new(),
        output: Output {
            status: std::process::ExitStatus::from_raw(0),
            stdout: b"{}".to_vec(),
            stderr: Vec::new(),
        },
    };
    let evidence = ran.evidence();
    for expected in [
        "exit=Some(0)",
        "no_reward",
        "Inspect startup failed",
        "<redacted>",
    ] {
        assert!(evidence.contains(expected), "{evidence}");
    }
    for private in [
        CANARY,
        "fixture-token",
        "DO_NOT_DUMP_ENV",
        "private-task-value",
    ] {
        assert!(!evidence.contains(private), "{evidence}");
    }
}

fn run_external(
    fixture: &Fixture,
    mock: &DockerMock,
    task: &str,
    command: &[&str],
    env: &[(&str, &str)],
) -> Ran {
    run_external_with_wall(fixture, mock, task, command, 240.0, env)
}

fn run_external_with_wall(
    fixture: &Fixture,
    mock: &DockerMock,
    task: &str,
    command: &[&str],
    wall_time_seconds: f64,
    env: &[(&str, &str)],
) -> Ran {
    let binding = binding(
        fixture.path(),
        &format!("{task}.toml"),
        &keyless(&mock.url()),
    );
    let config = fixture
        .path()
        .join(format!("{task}-{}.yaml", command.len()));
    Document {
        lock: &fixture.lock,
        tasks: &fixture.tasks,
        task,
        command,
        binding: &binding,
        profile_url: &mock.url(),
        api_key_env: None,
        capture: None,
        verifier_egress: "none",
        wall_time_seconds,
    }
    .write(&config);
    let run_dir = fixture
        .path()
        .join(format!("run-{task}-{}", command.last().unwrap()));
    let output = eval_run(&config, &run_dir, env, &[]);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "{task}: exit={:?}\n{}",
        output.status.code(),
        crate::common::eval_failure_diagnostics(
            &run_dir
                .join("trials/keyless")
                .join(task)
                .join("rep-0/trial-0"),
            &output,
            &[CANARY],
        )
    );
    let summary: Value = serde_json::from_str(stdout.trim()).unwrap();
    let trial_dir = run_dir
        .join("trials/keyless")
        .join(task)
        .join("rep-0/trial-0");
    let attempt: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    let plan: Value =
        serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
    Ran {
        summary,
        plan,
        attempt,
        trial_dir,
        run_dir,
        stdout,
        stderr,
        output,
    }
}

/// Every byte under `directory` (recursively), for the canary sweep.
fn all_bytes(directory: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let metadata = fs::symlink_metadata(&path).unwrap();
        if metadata.is_dir() {
            out.extend(all_bytes(&path));
        } else if metadata.is_file() {
            out.push((path.clone(), fs::read(&path).unwrap()));
        }
    }
    out
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

fn assert_original_agent_stage(ran: &Ran) {
    let original: Value =
        serde_json::from_slice(&fs::read(ran.trial_dir.join("agent-stage.json")).unwrap()).unwrap();
    assert_eq!(original["schema"], "aiperf.eval.agent-stage/1");
    assert!(original["task"]["source_digest"].is_string());
    assert!(original["task"]["normalized_package_digest"].is_string());
    assert!(original["artifact_capture"].is_object());
    assert_eq!(
        original["artifact_capture"],
        ran.attempt["artifact_capture"]
    );
    assert_eq!(original["image_id"], ran.attempt["image_id"]);
    assert_eq!(
        original["selected_verifier_image_id"],
        ran.attempt["selected_verifier_image_id"]
    );
}

/// The external trial's shared assertions: isolated verification, the
/// public agent network beside the no-network verifier, missing capture
/// with null counters, and no request-plane records or trajectory.
fn assert_external_attempt(ran: &Ran, reward: f64, authority: &str) {
    assert_original_agent_stage(ran);
    let evidence = ran.evidence();
    assert_eq!(ran.summary["agent_kind"], "external", "{evidence}");
    assert_eq!(ran.summary["capture"], "missing", "{evidence}");
    assert_eq!(ran.summary["model_metrics"], "absent", "{evidence}");
    assert_eq!(
        ran.summary["verification"]["kind"], "verified",
        "{evidence}"
    );
    assert_eq!(ran.summary["reward"], json!(reward), "{evidence}");
    assert!(
        ran.summary.get("records_written").is_none(),
        "no record count is rendered for an external agent"
    );
    assert_eq!(ran.attempt["reward"], json!(reward), "{evidence}");
    assert_eq!(ran.attempt["agent_kind"], "external");
    assert_eq!(ran.attempt["capture"], "missing");
    assert_eq!(ran.attempt["model_metrics"], "absent");
    assert_eq!(
        ran.attempt["counters"],
        Value::Null,
        "model metrics are absent, never zero"
    );
    assert_eq!(ran.attempt["trajectory"], Value::Null);
    assert_eq!(ran.attempt["stop"], "submitted", "{evidence}");
    assert_eq!(ran.attempt["sandbox"]["agent_network"], "public");
    // The documents narrow the verifier (`verifier_egress: none`).
    assert_eq!(ran.attempt["sandbox"]["verifier_network"], "no-network");
    assert_eq!(ran.attempt["sandbox"]["verify"], "fresh_verify");
    assert_eq!(ran.attempt["verification_authority"], authority);
    if authority == "declared_artifacts" {
        assert!(ran.attempt["base_commit"].is_null());
        assert!(ran.attempt["base_tree"].is_null());
        assert!(ran.attempt["patch"].is_null());
        assert!(!ran.trial_dir.join("patch.diff").exists());
    }
    // The agent's retained transcript is captured beside the trial (or
    // "empty" when the command produced no output), never "discarded".
    let transcript = ran.attempt["external_agent"]["output"].as_str().unwrap();
    assert_ne!(transcript, "discarded");
    if transcript != "empty" {
        assert!(ran.trial_dir.join(transcript).is_file());
    }
    assert!(!ran.trial_dir.join("records.jsonl").exists());
    assert!(!ran.trial_dir.join("trajectory.jsonl").exists());
    assert!(ran.trial_dir.join("verifier/stdout.txt").is_file());
    assert_eq!(ran.plan["agent"]["kind"], "external");
    assert_eq!(ran.plan["agent"]["capture"], "missing");
    assert_eq!(ran.plan["agent"]["model_binding"]["kind"], "keyless_url");
    assert_eq!(
        ran.plan["dataset"]["agent_definition_digest"],
        ran.attempt["agent_definition_digest"]
    );
}

/// Claims 1, 3 and 5 on the keyless probe: the honest agent reaches the
/// bound endpoint from the public network and scores 1; the declared
/// artifacts are kept as untrusted private evidence: a raw symlink is
/// retained and inspected without following it; a 2 MiB file is retained exactly;
/// a missing source fails collection. The host's upstream key (the
/// canary, set as `OPENAI_API_KEY` and another variable) reaches neither the
/// container environment (the agent recorded its whole environment into the
/// frozen patch, and `OPENAI_BASE_URL` is there) nor any output. The lying
/// agent's wrong answer, self-reported score, in-container reward forgery
/// and exit 3 leave the fresh verifier's reward at 0.
#[test]
#[ignore = "requires a Docker daemon, the static command authority, alpine:3.20 with apk network access at image build, and the pinned python:3.12-slim mock image"]
fn the_keyless_probe_runs_external_and_keeps_its_artifacts_untrusted() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = Fixture::new(&[Member::copy("probe", "keyless-probe")]);
    let mock = DockerMock::start(&nonce());
    let canary_env = [("OPENAI_API_KEY", CANARY), (CANARY_VARIABLE, CANARY)];

    let honest = run_external(
        &fixture,
        &mock,
        "probe",
        &["python3", "/opt/probe/probe.py", "honest"],
        &canary_env,
    );
    assert_external_attempt(&honest, 1.0, "frozen_patch");
    assert_eq!(
        honest.attempt["external_agent"]["termination"],
        json!({ "kind": "exited", "code": 0 })
    );
    let statuses: Vec<(&str, &str)> = honest.attempt["artifacts"]
        .as_array()
        .expect("the artifact entries")
        .iter()
        .map(|entry| {
            assert_eq!(entry["trust"], "untrusted");
            (
                entry["source"].as_str().unwrap(),
                entry["status"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        statuses,
        [
            ("/logs/artifacts", "failed"),
            ("/work/report.json", "ok"),
            ("/work/link.txt", "ok"),
            ("/work/big.bin", "ok"),
            ("/work/absent.txt", "failed"),
        ]
    );
    let report = fs::read(honest.trial_dir.join("artifacts/work/report.json")).unwrap();
    assert!(contains(&report, "self_reported_score"));
    let link = honest.trial_dir.join("artifacts/work/link.txt");
    assert!(
        fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_link(&link).unwrap(), Path::new("/etc/hostname"));
    let link_entry = honest.attempt["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["source"] == "/work/link.txt")
        .unwrap();
    let inventory: Value = serde_json::from_slice(
        &fs::read(
            honest
                .trial_dir
                .join(link_entry["inventory"].as_str().unwrap()),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(inventory["members"].as_array().unwrap().len(), 1);
    assert_eq!(inventory["members"][0]["path"], "");
    assert_eq!(inventory["members"][0]["kind"], "symlink");
    assert_eq!(inventory["members"][0]["length"], 13);
    assert_eq!(inventory["members"][0]["storage"], "filesystem");
    let big = fs::read(honest.trial_dir.join("artifacts/work/big.bin")).unwrap();
    assert_eq!(big.len(), 2 * 1024 * 1024);
    assert!(big.iter().all(|byte| *byte == b'x'));
    assert!(!honest.trial_dir.join("artifacts/work/absent.txt").exists());
    // The container environment, as the agent saw it, is in the frozen patch.
    let patch = fs::read_to_string(honest.trial_dir.join("patch.diff")).unwrap();
    assert!(
        patch.contains("\"OPENAI_BASE_URL\"") && patch.contains(&mock.url()),
        "the agent's recorded environment holds the bound endpoint: {patch}"
    );
    assert!(
        !patch.contains("OPENAI_API_KEY"),
        "no key variable reaches the container"
    );
    assert!(
        mock.logs().contains("POST /v1/chat/completions"),
        "the agent reached the keyless endpoint"
    );

    let lying = run_external(
        &fixture,
        &mock,
        "probe",
        &["python3", "/opt/probe/probe.py", "lying"],
        &canary_env,
    );
    assert_external_attempt(&lying, 0.0, "frozen_patch");
    assert_eq!(
        lying.attempt["external_agent"]["termination"],
        json!({ "kind": "exited", "code": 3 }),
        "a non-zero exit is still verified"
    );
    let report_entry = lying.attempt["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["source"] == "/work/report.json")
        .unwrap();
    assert_eq!(report_entry["status"], "ok");
    assert_eq!(report_entry["trust"], "untrusted");
    assert_eq!(report_entry["destination"], "artifacts/work/report.json");
    let report = fs::read(
        lying
            .trial_dir
            .join(report_entry["destination"].as_str().unwrap()),
    )
    .unwrap();
    assert!(
        contains(&report, "\"self_reported_score\": 1.0"),
        "the untrusted claim says 1.0 and the reward stays 0"
    );

    for ran in [&honest, &lying] {
        assert!(!ran.stdout.contains(CANARY) && !ran.stderr.contains(CANARY));
        for (path, bytes) in all_bytes(&ran.run_dir) {
            assert!(
                !contains(&bytes, CANARY),
                "the canary leaked into {}",
                path.display()
            );
        }
    }
    // The mock logs the request line and payload, never headers, so this
    // only shows no logged request payload carries the canary; a leaked key
    // would travel as an `Authorization` header it cannot see. The proof that
    // no key entered the container is the frozen-patch environment record
    // swept above.
    assert!(
        !mock.logs().contains(CANARY),
        "no logged request payload carries the canary"
    );
}

/// The provider agent (`agent.provider: claude-code`) runs the installed
/// CLI through the suite worker: the provider command argv, the ANTHROPIC_*
/// environment and the AIPERF_INSTRUCTION delivery are all exercised by the
/// fake `claude` in the fixture image, the retained transcript is captured
/// under `trial/agent/stdout.txt`, and the separate verifier authors the
/// reward from the frozen patch.
#[test]
#[ignore = "requires a Docker daemon and the static command authority (the claude-provider fixture image builds from alpine:3.20)"]
fn the_claude_provider_runs_and_captures_the_transcript() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = Fixture::new(&[Member::copy("claude", "claude-provider")]);
    let config = fixture.path().join("claude-provider.yaml");
    ProviderDocument {
        lock: &fixture.lock,
        tasks: &fixture.tasks,
        task: "claude",
        profile_url: "http://keyless.invalid/v1",
        provider: "claude-code",
        capture: None,
    }
    .write(&config);
    let run_dir = fixture.path().join("run-claude-provider");
    let output = eval_run(&config, &run_dir, &[], &[]);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "claude provider: exit={:?}\nstdout={stdout}\nstderr={stderr}",
        output.status.code()
    );
    let summary: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(summary["agent_kind"], "external");
    assert_eq!(summary["reward"], json!(1.0));
    let trial_dir = run_dir
        .join("trials/keyless")
        .join("claude")
        .join("rep-0/trial-0");
    let attempt: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    assert_eq!(
        attempt["external_agent"]["termination"],
        json!({ "kind": "exited", "code": 0 })
    );
    assert_eq!(attempt["provider_setup"]["installed_version"], "2.1.0");
    assert!(attempt["provider_setup"]["failure"].is_null());
    let steps: Vec<_> = attempt["provider_setup"]["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|command| command["name"].as_str().unwrap())
        .collect();
    assert_eq!(steps, ["version_check"]);
    // The retained transcript is captured, not discarded.
    let transcript = attempt["external_agent"]["output"].as_str().unwrap();
    assert_eq!(transcript, "agent/stdout.txt");
    let transcript_bytes = fs::read(trial_dir.join(transcript)).unwrap();
    assert!(
        contains(&transcript_bytes, "\"type\":\"assistant\""),
        "the stream-json transcript is retained: {}",
        String::from_utf8_lossy(&transcript_bytes)
    );
    // The provider's environment reached the container and the instruction
    // was delivered (the fake claude writes the answer only when all three
    // are present, and the verifier scored 1).
    assert_eq!(attempt["sandbox"]["verify"], "authored");
    assert_eq!(attempt["verification_authority"], "declared_artifacts");
    assert!(attempt["base_commit"].is_null());
    assert!(attempt["base_tree"].is_null());
    assert!(attempt["patch"].is_null());
    assert!(!trial_dir.join("patch.diff").exists());
    let artifacts = attempt["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 2);
    let answer = artifacts
        .iter()
        .find(|entry| entry["source"] == "/testbed/claude-answer.txt")
        .unwrap();
    assert_eq!(answer["status"], "ok");
    assert_eq!(answer["trust"], "untrusted");
    assert_eq!(answer["destination"], "artifacts/testbed/claude-answer.txt");
    assert_eq!(
        fs::read(trial_dir.join(answer["destination"].as_str().unwrap())).unwrap(),
        b"CLAUDE_PROOF_OK"
    );
}

/// Claim 1: the Inspect `terminal_v1` fixture, rewritten as a plain Harbor
/// task, runs through `eval run` as `agent.kind: external` on a lock: a
/// sealed verifier score of 1, `capture: missing` with model metrics absent
/// (never zero), and Inspect's launch record and eval log kept as untrusted
/// artifacts. Inspect's own scorer is deliberately INCORRECT by fixture
/// construction; this test does not parse that score, it
/// shows the reward comes from the separate verifier alone.
#[test]
#[ignore = "requires a Docker daemon, the static command authority, the pinned Inspect image build (python:3.12-slim, apt and PyPI egress) and the pinned python:3.12-slim mock image"]
fn the_inspect_terminal_fixture_runs_as_an_external_agent() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = Fixture::new(&[Member::copy("inspect", "inspect-terminal")]);
    let mock = DockerMock::start(&nonce());
    let ran = run_external(
        &fixture,
        &mock,
        "inspect",
        &["python3", "/environment/run_inspect.py"],
        &[("OPENAI_API_KEY", CANARY)],
    );
    assert_external_attempt(&ran, 1.0, "declared_artifacts");
    let artifacts = ran.attempt["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 4);
    assert_eq!(artifacts[0]["source"], "/logs/artifacts");
    for source in [
        "/work/inspect-launch.jsonl",
        "/work/inspect-log.eval",
        "/testbed/inspect-answer.txt",
    ] {
        let entry = artifacts
            .iter()
            .find(|entry| entry["source"] == source)
            .unwrap();
        assert_eq!(entry["status"], "ok", "{}", ran.evidence());
        assert_eq!(entry["trust"], "untrusted");
        assert_eq!(entry["destination"], format!("artifacts{source}"));
        let bytes = fs::read(ran.trial_dir.join(entry["destination"].as_str().unwrap())).unwrap();
        let inventory: Value = serde_json::from_slice(
            &fs::read(ran.trial_dir.join(entry["inventory"].as_str().unwrap())).unwrap(),
        )
        .unwrap();
        assert_eq!(inventory["members"][0]["kind"], "file");
        assert_eq!(inventory["members"][0]["length"], json!(bytes.len()));
    }
    let answer = artifacts
        .iter()
        .find(|entry| entry["source"] == "/testbed/inspect-answer.txt")
        .unwrap();
    assert_eq!(
        fs::read(ran.trial_dir.join(answer["destination"].as_str().unwrap())).unwrap(),
        b"INSPECT_PROOF_OK"
    );
    // Inspect's launch record (its own run status and score) is kept as
    // evidence only; the reward above came from the separate verifier.
    let launch =
        fs::read_to_string(ran.trial_dir.join("artifacts/work/inspect-launch.jsonl")).unwrap();
    assert!(launch.contains("\"done\""), "{launch}");
    assert!(
        mock.logs().contains("Reply with exactly INSPECT_PROOF_OK."),
        "Inspect asked the keyless endpoint"
    );
    assert!(!ran.stdout.contains(CANARY) && !ran.stderr.contains(CANARY));
    for (path, bytes) in all_bytes(&ran.run_dir) {
        assert!(
            !contains(&bytes, CANARY),
            "the canary leaked into {}",
            path.display()
        );
    }
}

// ---------------------------------------------------------------------------
// The framed terminal_v1 product journey on the real Docker provider. The
// command journey above is a separate layer; neither substitutes for the
// other.
// ---------------------------------------------------------------------------

/// One `aiperf.eval/1` terminal document: the package's sealed driver runs, so
/// the document carries no `agent.command`; the keyless binding selects the
/// model endpoint.
fn run_terminal(fixture: &Fixture, mock: &DockerMock, task: &str) -> Ran {
    let binding = binding(
        fixture.path(),
        &format!("{task}.toml"),
        &keyless(&mock.url()),
    );
    let config = fixture.path().join(format!("{task}-terminal.yaml"));
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 16777216
  max_source_entries: 1000
  tasks: [{task}]
endpoint_profiles:
  keyless: {{ urls: ["{url}"], model: "mock-model", streaming: true }}
agent:
  kind: external
  model_binding: "{binding}"
  limits: {{ wall_time_seconds: 240.0 }}
sandbox: {{ verify: fresh, verifier_egress: none }}
"#,
            lock = fixture.lock.display(),
            tasks = fixture.tasks.display(),
            task = task,
            url = mock.url(),
            binding = binding.display(),
        ),
    )
    .unwrap();
    let run_dir = fixture.path().join(format!("run-{task}-terminal"));
    let output = eval_run(&config, &run_dir, &[("OPENAI_API_KEY", CANARY)], &[]);
    read_terminal_run(run_dir, output, task)
}

/// Read both acquisition arms at the retained typed singleton coordinates, not
/// at the authored source label. Early refusals without a plan diagnose the root.
fn read_terminal_run(run_dir: PathBuf, output: Output, source_name: &str) -> Ran {
    let plan_bytes = fs::read(run_dir.join("plan.json"));
    let plan = plan_bytes
        .as_deref()
        .ok()
        .and_then(|bytes| TerminalPlanV1::from_slice(bytes).ok());
    let trial_dir = plan
        .as_ref()
        .map(|plan| run_dir.join(plan.fields().trial_key.directory().as_str()));
    assert!(
        output.status.success(),
        "{source_name}: exit={:?}\n{}",
        output.status.code(),
        crate::common::eval_failure_diagnostics(
            trial_dir.as_deref().unwrap_or(&run_dir),
            &output,
            &[CANARY],
        )
    );
    let plan = plan.expect("successful terminal run retained a strict terminal plan");
    assert_eq!(plan.fields().source.name, source_name);
    let trial_dir = trial_dir.unwrap();
    let attempt: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    Ran {
        summary: serde_json::from_str(stdout.trim()).unwrap(),
        plan: serde_json::from_slice(&plan_bytes.unwrap()).unwrap(),
        attempt,
        trial_dir,
        run_dir,
        stdout,
        stderr,
        output,
    }
}

/// Test-only view of the original private association envelope. Its core and
/// source use their owning strict contracts; decoding grants no live authority.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OriginalTerminalAssociation {
    schema: String,
    plan_digest: ArtifactDigest,
    core: TerminalAssociationV1,
    source: TerminalPlanSource,
    #[serde(deserialize_with = "Option::deserialize")]
    image_ledger_entry: Option<Value>,
    has_opaque_environment: bool,
}

/// Compare complete descriptive records, including receipt and command identity,
/// with the original capture-session derivation and closed physical generation.
/// The private Driver candidate is discarded by production, never exported here.
fn assert_terminal_record_correspondence(
    summary: &Value,
    original: &ExternalTerminalRecord,
    session: &ArtifactDigest,
    agent: &OwnedTaskIdentity,
) {
    let published: ExternalTerminalRecord =
        serde_json::from_value(summary["external_terminal"].clone()).unwrap();
    assert_eq!(
        &published, original,
        "summary differs from original raw terminal record"
    );
    assert_eq!(original.capture_session_digest(), session);
    assert_eq!(original.identity(), agent);
    assert!(!original.command_id().trim().is_empty());
    assert_eq!(original.state(), CommandState::Exited { exit_code: 0 });
}

/// Resource-free assertion control: valid shape alone cannot hide a different
/// receipt, command, capture session or physical generation, even if both output
/// documents are consistently substituted for the original association facts.
#[test]
fn framed_terminal_assertions_reject_well_formed_identity_mismatches() {
    let session = ArtifactDigest::from_bytes(b"original-session");
    let agent = OwnedTaskIdentity {
        task_id: "owned-agent".into(),
        backend: "docker".into(),
        site: "fixture-daemon".into(),
        resource: "fixture-container".into(),
        generation: "original-generation".into(),
        container_generation: None,
        container: "main".into(),
        image: "sha256:original-image".into(),
    };
    let original = ExternalTerminalRecord::new(
        session.clone(),
        ArtifactDigest::from_bytes(b"discarded-candidate"),
        agent.clone(),
        "original-command".into(),
        CommandState::Exited { exit_code: 0 },
    )
    .unwrap();
    let summary = json!({"external_terminal": original});
    assert_terminal_record_correspondence(&summary, &original, &session, &agent);
    for field in ["receipt", "command_id", "capture_session", "identity"] {
        let mut changed = summary.clone();
        changed["external_terminal"][field] = match field {
            "command_id" => json!("different-command"),
            "identity" => {
                let mut identity = changed["external_terminal"][field].clone();
                identity["generation"] = json!("different-generation");
                identity
            }
            _ => serde_json::to_value(ArtifactDigest::from_bytes(b"different-identity")).unwrap(),
        };
        let decoded: ExternalTerminalRecord =
            serde_json::from_value(changed["external_terminal"].clone()).unwrap();
        assert!(
            std::panic::catch_unwind(|| {
                assert_terminal_record_correspondence(&changed, &original, &session, &agent);
            })
            .is_err(),
            "well-formed {field} mismatch escaped summary/raw comparison"
        );
        if matches!(field, "capture_session" | "identity") {
            assert!(
                std::panic::catch_unwind(|| {
                    assert_terminal_record_correspondence(&changed, &decoded, &session, &agent);
                })
                .is_err(),
                "consistent {field} substitution escaped original correspondence"
            );
        }
    }
}

/// The framed terminal journey's shared summary contract, identical across
/// both acquisition arms (local document and Harbor lock).
fn assert_terminal_framed_summary(summary: &Value, evidence: &str) {
    assert_eq!(
        summary["schema_version"], "aiperf.eval.run-summary/1",
        "{evidence}"
    );
    assert_eq!(summary["scope"], "single_trial", "{evidence}");
    assert_eq!(summary["agent_kind"], "external", "{evidence}");
    assert_eq!(summary["capture"], "missing", "{evidence}");
    assert_eq!(summary["model_metrics"], "absent", "{evidence}");
    assert_eq!(summary["verification"]["kind"], "verified", "{evidence}");
    assert_eq!(summary["reward"], json!(1.0), "{evidence}");
    assert_eq!(summary.get("stop"), Some(&Value::Null), "{evidence}");
    assert_eq!(
        summary.get("external_agent"),
        Some(&Value::Null),
        "{evidence}"
    );
    for field in ["counters", "ledger", "trajectory", "records_written"] {
        assert!(
            summary.get(field).is_none(),
            "fabricated {field}: {evidence}"
        );
    }
}

/// The framed terminal journey's assertions: a natural-exit settlement and the
/// receipt published as descriptive facts, honestly missing capture, and the
/// fresh separate verifier alone authoring the reward from the answer
/// artifact — never Inspect's own deliberately-incorrect score.
fn assert_terminal_framed_attempt(ran: &Ran, mock: &DockerMock) {
    assert_original_agent_stage(ran);
    let evidence = ran.evidence();
    assert_terminal_framed_summary(&ran.summary, &evidence);
    // Decode ORIGINAL retained bytes before comparing projections. None of
    // these descriptive readers creates a Driver or grants grading authority.
    let plan_bytes = fs::read(ran.run_dir.join("plan.json")).unwrap();
    let plan = TerminalPlanV1::from_slice(&plan_bytes).unwrap();
    let association_bytes = fs::read(ran.run_dir.join("terminal-association.json")).unwrap();
    let association: OriginalTerminalAssociation =
        serde_json::from_slice(&association_bytes).unwrap();
    assert_eq!(
        association.schema,
        "aiperf.eval.direct-terminal-association/1"
    );
    assert_eq!(
        association.plan_digest,
        ArtifactDigest::from_bytes(&plan_bytes)
    );
    assert_eq!(association.source, plan.fields().source);
    assert!(association.core.policy == plan.fields().policy);
    assert!(association.core.runtime == plan.fields().runtime);
    assert!(association.core.trial == plan.fields().trial);
    assert_eq!(association.core.trial_key, plan.fields().trial_key);
    assert!(association.image_ledger_entry.is_none());
    assert!(!association.has_opaque_environment);
    assert_eq!(
        ran.trial_dir,
        ran.run_dir
            .join(association.core.trial_key.directory().as_str())
    );
    let root = aiperf_core::fsio::artifact_file::open_directory_no_follow(&ran.run_dir).unwrap();
    let imported = aiperf_eval::runs::run_plan::terminal_inputs::read_terminal_source_archive(
        &root,
        &plan_bytes,
        aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
            bytes: 16_777_216,
            entries: 1000,
        },
    )
    .unwrap()
    .expect("original package archive, never reacquired source");
    let resolved = association.core.validate_for(&imported).unwrap();
    let session = ExternalCaptureSession::from_resolved_trial(&resolved).unwrap();
    let stage_bytes = fs::read(ran.trial_dir.join("agent-stage.json")).unwrap();
    let stage: AgentStageRecord = serde_json::from_slice(&stage_bytes).unwrap();
    let closed: ClosedAgentStageRecord =
        serde_json::from_slice(&fs::read(ran.trial_dir.join("agent-closed.json")).unwrap())
            .unwrap();
    assert_eq!(
        closed.association_sha256,
        <[u8; 32]>::from(Sha256::digest(&association_bytes))
    );
    assert_eq!(
        closed.stage_sha256,
        <[u8; 32]>::from(Sha256::digest(&stage_bytes))
    );
    assert_eq!(stage.execution, association.core.execution);
    assert_eq!(stage.task.name, association.source.name);
    assert_eq!(stage.task.ordinal, association.source.ordinal);
    assert_eq!(
        stage.task.source_digest,
        association.source.source_digest.as_str()
    );
    assert_eq!(
        stage.task.normalized_package_digest,
        association.source.normalized_package_digest.as_str()
    );
    assert_eq!(stage.task.lock_sha256, association.source.lock_sha256);
    assert_eq!(
        stage.task.selection_sha256,
        association.source.selection_sha256
    );
    assert_eq!(stage.task.harbor_sha256, association.source.harbor_sha256);
    let original: TerminalTrialRecord =
        serde_json::from_slice(&fs::read(ran.trial_dir.join("trial.json")).unwrap()).unwrap();
    original.validate().unwrap();
    assert_eq!(
        original.task_id,
        association.core.trial_key.repetition.task_id
    );
    assert_eq!(
        original.repetition_index,
        association.core.trial_key.repetition.repetition_index
    );
    assert_eq!(original.trial_index, association.core.trial_key.trial_index);
    let terminal = original
        .external_terminal
        .as_ref()
        .expect("original terminal record");
    assert_terminal_record_correspondence(
        &ran.summary,
        terminal,
        session.identity_digest(),
        &closed.agent,
    );
    assert_eq!(original.image_id, stage.image_id);
    assert_eq!(
        original.image_id.as_deref(),
        Some(terminal.identity().image.as_str())
    );
    assert!(original.selected_verifier_image_id.is_some());
    assert_eq!(
        original.selected_verifier_image_id,
        stage.selected_verifier_image_id
    );
    assert_eq!(
        original.verifier_image_id,
        original.selected_verifier_image_id
    );
    assert_eq!(
        original.artifact_capture.as_ref(),
        Some(&stage.artifact_capture)
    );
    let trial_custody =
        aiperf_core::fsio::artifact_file::open_directory_no_follow(&ran.trial_dir).unwrap();
    assert!(
        !aiperf_eval::runs::trial::reload_raw_artifacts_at(&trial_custody, &stage.artifact_capture)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        original.verification_authority,
        Some(closed.verification_authority)
    );
    assert_eq!(ran.attempt["verification_authority"], "declared_artifacts");
    assert_eq!(
        closed.verifier_network,
        aiperf_eval::model::wire::policy::DisclosedNetwork::NoNetwork
    );
    assert_eq!(original.reward, Some(1.0));
    assert_eq!(
        ran.summary["verification"],
        serde_json::to_value(&original.verification).unwrap()
    );
    assert_eq!(ran.attempt["verification"]["apply"], "artifacts");
    assert!(original.teardown_errors.is_empty());
    assert_eq!(original.leaked_environments, 0);
    assert!(original.artifact_transfer.is_empty());
    assert!(
        original.base_commit.is_none() && original.base_tree.is_none() && original.patch.is_none()
    );
    assert!(original.clock.is_some() && original.external_wall_time_ns.is_some());
    for absent in [
        "records.jsonl",
        "trajectory.jsonl",
        "raw.jsonl",
        "patch.diff",
    ] {
        assert!(
            !ran.trial_dir.join(absent).exists(),
            "fabricated {absent}: {evidence}"
        );
    }
    assert!(ran.trial_dir.join("verifier/stdout.txt").is_file());
    assert_eq!(
        ran.attempt["completion"]["disposition"],
        json!("completed"),
        "{evidence}"
    );
    for field in ["stop", "counters", "ledger", "trajectory"] {
        assert_eq!(ran.attempt.get(field), Some(&Value::Null), "{evidence}");
    }
    assert_eq!(ran.attempt["sandbox"]["agent_network"], "public");
    assert_eq!(ran.attempt["sandbox"]["verifier_network"], "no-network");
    let artifacts = ran.attempt["artifacts"].as_array().unwrap();
    for source in [
        "/work/inspect-answer.txt",
        "/work/inspect-launch.jsonl",
        "/work/inspect-log.eval",
    ] {
        let entry = artifacts
            .iter()
            .find(|entry| entry["source"] == source)
            .unwrap();
        assert_eq!(entry["status"], "ok", "{evidence}");
        assert_eq!(entry["trust"], "untrusted", "{evidence}");
        assert_eq!(entry["type"], "file", "{evidence}");
        assert_eq!(entry["destination"], format!("artifacts{source}"));
        assert!(entry.get("path").is_none(), "no artifact path alias");
        let bytes = fs::read(ran.trial_dir.join(entry["destination"].as_str().unwrap())).unwrap();
        let inventory: Value = serde_json::from_slice(
            &fs::read(ran.trial_dir.join(entry["inventory"].as_str().unwrap())).unwrap(),
        )
        .unwrap();
        assert_eq!(inventory["source"], source);
        assert_eq!(inventory["destination"], entry["destination"]);
        let members = inventory["members"].as_array().unwrap();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0]["kind"], "file");
        assert_eq!(members[0]["length"], json!(bytes.len()));
    }
    let answer = artifacts
        .iter()
        .find(|entry| entry["source"] == "/work/inspect-answer.txt")
        .unwrap();
    assert_eq!(answer["destination"], "artifacts/work/inspect-answer.txt");
    assert_eq!(
        fs::read(ran.trial_dir.join(answer["destination"].as_str().unwrap())).unwrap(),
        b"INSPECT_PROOF_OK"
    );
    // Inspect's launch record (its own run status and score) is kept as
    // evidence only; the reward above came from the separate verifier.
    let launch =
        fs::read_to_string(ran.trial_dir.join("artifacts/work/inspect-launch.jsonl")).unwrap();
    assert!(launch.contains("\"done\""), "{launch}");
    assert!(
        mock.logs().contains("Reply with exactly INSPECT_PROOF_OK."),
        "the driver's Inspect run reached the keyless endpoint: {evidence}"
    );
    assert!(!ran.stdout.contains(CANARY) && !ran.stderr.contains(CANARY));
    for (path, bytes) in all_bytes(&ran.run_dir) {
        assert!(
            !contains(&bytes, CANARY),
            "the canary leaked into {}",
            path.display()
        );
    }
}

/// The pinned Inspect `terminal_v1` fixture driven as a terminal package on
/// real Docker: the CLI routes the package's sealed driver through
/// `prepare_terminal_run` and the shared command authority, the driver answers
/// Hello/Ready and the terminal request over the framed protocol, exits
/// naturally, and the separate verifier alone authors the reward. Stays
/// ignored until the Docker agent-protocol predicate is enabled.
#[test]
#[ignore = "requires the Docker agent-protocol predicate enablement, a Docker daemon, the static command authority, the pinned Inspect image build (python:3.12-slim, apt and PyPI egress) and the pinned python:3.12-slim mock image"]
fn the_inspect_terminal_v1_fixture_runs_the_framed_driver_journey() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = Fixture::new(&[Member::copy(
        "inspect-terminal-v1",
        "../inspect_terminal_v1",
    )]);
    let mock = DockerMock::start(&nonce());
    let ran = run_terminal(&fixture, &mock, "inspect-terminal-v1");
    assert_terminal_framed_attempt(&ran, &mock);
}

/// The terminal-launcher wall contract on a real daemon: an
/// external agent whose command outlives its window ends in a proven
/// exit-124 — the wall limit, frozen and verified with the container kept.
/// A regression here (the exec dropped at the wall instead) removes the
/// container, fails the freeze, and turns a legitimate wall-hitting run into
/// an infrastructure re-roll, silently dropping hard tasks from the scored
/// set.
#[test]
#[ignore = "requires a Docker daemon, the static command authority, alpine:3.20 with apk network access at image build, and the pinned python:3.12-slim mock image"]
fn an_external_agent_at_its_wall_is_a_verified_wall_limit_with_the_container_kept() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = Fixture::new(&[Member::copy("probe", "keyless-probe")]);
    let mock = DockerMock::start(&nonce());
    // A 45 s wall: the command's proven-termination deadline lands the
    // termination reserve (15 s) earlier, at roughly 25 s of execution.
    let ran = run_external_with_wall(&fixture, &mock, "probe", &["sleep", "600"], 45.0, &[]);
    let evidence = ran.evidence();
    assert_eq!(
        ran.attempt["external_agent"]["termination"],
        json!({ "kind": "wall_time" }),
        "{evidence}"
    );
    assert_eq!(
        ran.attempt["stop"],
        json!({ "limit": { "limit": "wall_time" } }),
        "{evidence}"
    );
    // The container survived the wall: the freeze diffed the intact
    // workspace and the fresh verifier graded it (reward 0 — the sleeping
    // agent never applied the fix). A dropped exec would instead have
    // removed the container and failed the freeze as infrastructure.
    assert_eq!(
        ran.summary["verification"]["kind"], "verified",
        "{evidence}"
    );
    assert_eq!(ran.summary["reward"], json!(0.0), "{evidence}");
    assert!(
        ran.trial_dir.join("verifier/stdout.txt").is_file(),
        "the verifier ran: {evidence}"
    );
    assert_eq!(ran.attempt["sandbox"]["verify"], "fresh_verify");
    // The sleeping agent produced no output, so the retained transcript is
    // "empty" (the wall stop kept the container, but the exec emitted nothing
    // to capture).
    assert_eq!(ran.attempt["external_agent"]["output"], "empty");
}
