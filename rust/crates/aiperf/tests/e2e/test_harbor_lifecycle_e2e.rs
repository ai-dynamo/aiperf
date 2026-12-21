// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker-backed lifecycle acceptance coverage for native Harbor evaluation.

use crate::common;

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::Mutex,
};

use common::exec_binary;

static DOCKER_E2E_LOCK: Mutex<()> = Mutex::new(());

fn docker_e2e_lock() -> std::sync::MutexGuard<'static, ()> {
    DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn git<const N: usize>(repository: &Path, arguments: [&str; N]) {
    let status = Command::new("git")
        .arg("-c")
        .arg("commit.gpgsign=false")
        .arg("-C")
        .arg(repository)
        .args(arguments)
        .status()
        .expect("run git");
    assert!(status.success(), "git arguments: {arguments:?}");
}

fn git_stdout<const N: usize>(repository: &Path, arguments: [&str; N]) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository)
        .args(arguments)
        .output()
        .expect("run git");
    assert!(output.status.success(), "git arguments: {arguments:?}");
    String::from_utf8(output.stdout)
        .expect("Git emits UTF-8 revisions")
        .trim()
        .to_owned()
}

fn write_task(repository: &Path) -> PathBuf {
    let task = repository.join("task");
    fs::create_dir_all(task.join("environment")).expect("create task environment");
    fs::create_dir_all(task.join("tests")).expect("create task tests");
    fs::write(
        task.join("task.toml"),
        r#"schema_version = "1.0"
artifacts = ["/work/result.txt"]
[task]
name = "example/lifecycle-e2e"
[environment]
workdir = "/work"
[agent]
timeout_sec = 60
[verifier]
environment_mode = "separate"
timeout_sec = 10
"#,
    )
    .expect("write task manifest");
    fs::write(
        task.join("instruction.md"),
        "Produce the declared artifact.\n",
    )
    .expect("write instruction");
    fs::write(
        task.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN apk add --no-cache git && mkdir -p /work /logs/verifier && chmod 0777 /logs/verifier\nWORKDIR /work\nRUN git init -q && git add -A && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base --allow-empty\n",
    )
    .expect("write Dockerfile");
    fs::write(
        task.join("tests/test.sh"),
        "set -e\ntest \"$(cat /work/result.txt)\" = lifecycle-artifact\ntest ! -e /tmp/private.txt\ntest -z \"${AIPERF_HARBOR_AGENT_CREDENTIAL:-}\"\nprintf '{\"reward\":1.0,\"quality\":0.75}' > /logs/verifier/reward.json\nprintf '0.01' > /logs/verifier/reward.txt\n",
    )
    .expect("write verifier");
    task
}

fn run_lifecycle_eval(
    repository: &Path,
    revision: &str,
    config_path: &Path,
    output: &Path,
    command: &str,
    harbor_process_spy_directory: &Path,
) -> Output {
    let config = serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": {"kind": "git", "repository": repository, "revision": revision, "path": "task"},
        "agent": {
            "kind": "external",
            "command": ["/bin/sh", "-c", command],
            "env": {"AIPERF_HARBOR_AGENT_CREDENTIAL": "agent-only-credential"},
        },
        "sandbox": {"backend": "docker", "verify": "fresh"},
    });
    fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let path = std::env::join_paths(
        std::iter::once(harbor_process_spy_directory.to_path_buf()).chain(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        )),
    )
    .unwrap();
    Command::new(exec_binary())
        .args(["eval", "run"])
        .arg(config_path)
        .arg("-o")
        .arg(output)
        .env("PATH", path)
        .output()
        .expect("start native lifecycle evaluation")
}

fn write_harbor_process_spy(temporary: &Path) -> (PathBuf, PathBuf) {
    let directory = temporary.join("harbor-process-spy");
    fs::create_dir(&directory).expect("create Harbor process spy directory");
    let invoked = temporary.join("harbor-process-invoked");
    let program = directory.join("harbor");
    fs::write(
        &program,
        format!(
            "#!/bin/sh\nprintf invoked > {}\nexit 97\n",
            invoked.display()
        ),
    )
    .expect("write Harbor process spy");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mut permissions = fs::metadata(&program)
            .expect("read Harbor process spy permissions")
            .permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&program, permissions).expect("make Harbor process spy executable");
    }
    (directory, invoked)
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn pinned_eval_run_fresh_verification_withholds_agent_environment_and_never_invokes_harbor() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().expect("create temporary repository");
    let repository = temporary.path().join("harbor-tasks");
    fs::create_dir(&repository).expect("create repository");
    git(&repository, ["init"]);
    git(
        &repository,
        ["config", "user.email", "eval@example.invalid"],
    );
    git(&repository, ["config", "user.name", "AIPerf Eval"]);
    let task = write_task(&repository);
    git(&repository, ["add", "task"]);
    git(&repository, ["commit", "-m", "pinned lifecycle task"]);
    let revision = git_stdout(&repository, ["rev-parse", "HEAD"]);

    // The pinned source must come from the selected object, not the caller's
    // mutable working tree after the revision was recorded.
    fs::write(
        task.join("task.toml"),
        "schema_version = \"1.0\"\n[task]\nname = \"mutated/not-executable\"\n",
    )
    .expect("mutate source after pinning");
    fs::remove_file(task.join("tests/test.sh")).expect("remove mutable verifier source");

    let command = "test \"$AIPERF_HARBOR_AGENT_CREDENTIAL\" = agent-only-credential && printf lifecycle-artifact > result.txt && printf private > /tmp/private.txt";
    let request = temporary.path().join("lifecycle-request.json");
    let record = temporary.path().join("eval-run");
    let (harbor_process_spy_directory, harbor_process_invoked) =
        write_harbor_process_spy(temporary.path());
    let output = run_lifecycle_eval(
        &repository,
        &revision,
        &request,
        &record,
        command,
        &harbor_process_spy_directory,
    );
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let summary: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("lifecycle summary is JSON");
    let trial_dir = record.join("trials/command/example_lifecycle-e2e/rep-0/trial-0");
    let persisted: serde_json::Value = serde_json::from_slice(
        &fs::read(trial_dir.join("trial.json")).expect("attempt record is persisted"),
    )
    .expect("persisted attempt record is JSON");
    let plan: serde_json::Value =
        serde_json::from_slice(&fs::read(record.join("plan.json")).expect("plan is persisted"))
            .unwrap();
    assert_eq!(summary["reward"], 1.0);
    assert_eq!(persisted["reward"], summary["reward"]);
    assert_eq!(persisted["verification"], summary["verification"]);
    assert_eq!(persisted["task_id"], "example_lifecycle-e2e");
    assert_eq!(persisted["sandbox"]["verify"], "fresh_verify");
    assert_eq!(persisted["capture"], "missing");
    assert_eq!(persisted["model_metrics"], "absent");
    assert!(persisted.get("regrade").is_none());
    assert!(persisted.get("regraded_score").is_none());
    assert_eq!(plan["dataset"]["kind"], "git");
    assert_eq!(
        plan["dataset"]["repository"],
        repository.to_string_lossy().as_ref()
    );
    assert_eq!(plan["dataset"]["revision"], revision);
    assert_eq!(plan["dataset"]["path"], "task");
    assert!(plan["dataset"].get("lock_sha256").is_none());
    assert_eq!(plan["endpoint_profiles"], serde_json::json!({}));
    let artifact = persisted["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["source"] == "/work/result.txt")
        .unwrap();
    assert_eq!(artifact["status"], "ok");
    assert_eq!(artifact["trust"], "untrusted");
    assert_eq!(artifact["destination"], "artifacts/work/result.txt");
    assert_eq!(
        fs::read(trial_dir.join("artifacts/work/result.txt")).unwrap(),
        b"lifecycle-artifact"
    );
    assert_eq!(persisted["verification_authority"], "declared_artifacts");
    for field in ["base_commit", "base_tree", "patch"] {
        assert!(persisted[field].is_null(), "{persisted}");
    }
    assert!(!trial_dir.join("patch.diff").exists());
    for bytes in [&output.stdout, &output.stderr] {
        assert!(!String::from_utf8_lossy(bytes).contains("agent-only-credential"));
    }
    assert!(
        !harbor_process_invoked.exists(),
        "native evaluation must not invoke a Harbor executable"
    );
}
