// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Black-box Docker execution coverage for standard Harbor benchmark tasks.

use crate::common;

use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::{Command, Output},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use aiperf_eval::docker::DockerProcessSandbox;
use aiperf_eval::execution::contracts::HarborSandboxRecipe;
use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use common::exec_binary;

const IMAGE_DIGEST: &str =
    "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

static DOCKER_E2E_LOCK: Mutex<()> = Mutex::new(());

fn docker_e2e_lock() -> std::sync::MutexGuard<'static, ()> {
    DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn harbor_invalid_tpu_topology_reaches_cli_before_docker_provisioning() {
    let temporary = tempfile::tempdir().expect("task fixture root");
    let task = standard_task(
        &temporary,
        "synthetic-invalid-tpu",
        "[environment.tpu]\ntype = 'v6e'\ntopology = '2x0'\n",
        "FROM alpine:3.20\n",
        "#!/bin/sh\nexit 0\n",
    );
    let output = run_eval(&task, "true");
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).expect("UTF-8 stderr");
    assert!(
        stderr
            .contains("environment.tpu requires a nonempty type and positive topology dimensions"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("Cannot connect to the Docker daemon"),
        "{stderr}"
    );
}

#[test]
#[ignore = "requires a Docker daemon and the aiperf-eval-public network"]
fn eval_run_resolves_image_workdir_and_preserves_authored_precedence() {
    let _guard = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    for (name, authored, override_workdir, expected) in [
        ("image-workdir", "", None, "/image-work"),
        (
            "task-workdir",
            "[environment]\nworkdir = '/task-work'\n",
            None,
            "/task-work",
        ),
        (
            "override-workdir",
            "[environment]\nworkdir = '/task-work'\n",
            Some("/override-work"),
            "/override-work",
        ),
    ] {
        let task = standard_task(
            &temporary,
            name,
            authored,
            "FROM alpine:3.20\nRUN apk add --no-cache git\nRUN mkdir /image-work /task-work /override-work && for d in /image-work /task-work /override-work; do git -C $d init -q && git -C $d -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base --allow-empty; done\nWORKDIR /image-work\n",
            &format!(
                "#!/bin/sh\nset -e\ntest \"$(cat cwd.txt)\" = '{expected}'\nmkdir -p /logs/verifier\nprintf 1 > /logs/verifier/reward.txt\n"
            ),
        );
        let mut command = eval_run_command(&task, "printf '%s' \"$PWD\" > cwd.txt");
        let config_path = task.with_extension("eval.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
        config["sandbox"]["verify"] = "fresh".into();
        if let Some(workdir) = override_workdir {
            config["sandbox"]["workdir"] = workdir.into();
        }
        fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let output = command.output().unwrap();
        assert_success(&output);
        let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(summary["reward"], 1.0, "{summary}");
        let plan: serde_json::Value = serde_json::from_slice(
            &fs::read(std::path::Path::new(summary["run_dir"].as_str().unwrap()).join("plan.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(plan["dataset"]["sandbox"]["workdir"], expected, "{plan}");
    }
}

#[cfg(unix)]
#[test]
fn eval_run_refuses_failed_or_malformed_image_workdir_inspection() {
    use std::os::unix::fs::PermissionsExt;
    let temporary = tempfile::tempdir().unwrap();
    let binary_dir = temporary.path().join("bin");
    fs::create_dir(&binary_dir).unwrap();
    let docker = binary_dir.join("docker");
    for (name, response, expected) in [
        (
            "failed-workdir",
            "exit 23",
            "Docker image WORKDIR inspection",
        ),
        (
            "malformed-workdir",
            "printf 'not-json'",
            "Docker image WORKDIR inspection",
        ),
        (
            "relative-workdir",
            "printf '\"relative\"'",
            "image WORKDIR must be an absolute container path",
        ),
    ] {
        // The witness answers the platform decision probe (`docker version`)
        // and the image identity inspection, and controls the WORKDIR
        // inspection response per case; the refusal must still name the
        // WORKDIR inspection and precede any run-directory creation.
        fs::write(&docker, format!(
            "#!/bin/sh\ncase \"$*\" in\n*.WorkingDir*) {response};;\n*.Server.Os*) printf '%s' '{{\"Os\":\"linux\",\"Arch\":\"amd64\"}}';;\n*) printf '%s' '{{\"Id\":\"{IMAGE_DIGEST}\",\"Os\":\"linux\",\"Architecture\":\"amd64\"}}';;\nesac\n"
        )).unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o700)).unwrap();
        let task = standard_task(&temporary, name, "", "FROM alpine:3.20\n", "exit 0\n");
        let mut command = eval_run_command(&task, "true");
        let config_path = task.with_extension("eval.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
        config["sandbox"]["image"] = IMAGE_DIGEST.into();
        fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let output = command.env("PATH", &binary_dir).output().unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(expected), "{name}: {stderr}");
        assert!(!stderr.contains("not-json"), "{stderr}");
        assert!(!task.with_extension("eval-run").exists());
    }
}

#[cfg(unix)]
#[test]
fn eval_run_image_workdir_inspection_defaults_unset_workdir_to_root() {
    use std::os::unix::fs::PermissionsExt;
    let temporary = tempfile::tempdir().unwrap();
    let binary_dir = temporary.path().join("bin");
    fs::create_dir(&binary_dir).unwrap();
    let docker = binary_dir.join("docker");
    // The witness answers the platform decision probe (`docker version`),
    // the image identity inspection and the empty WORKDIR inspection, then
    // refuses everything past the environment's label probes.
    fs::write(&docker, format!(
        "#!/bin/sh\ncase \"$*\" in\n*.WorkingDir*) printf '\"\"';;\n*.Server.Os*) printf '%s' '{{\"Os\":\"linux\",\"Arch\":\"amd64\"}}';;\n*.Architecture*) printf '%s' '{{\"Id\":\"{IMAGE_DIGEST}\",\"Os\":\"linux\",\"Architecture\":\"amd64\"}}';;\n'container ls --all --quiet --no-trunc --filter label=aiperf.agent.environment.run='?*) test \"$#\" -eq 7;;\n'network ls --quiet --no-trunc --filter label=aiperf.agent.environment.run='?*) test \"$#\" -eq 6;;\n*) exit 97;;\nesac\n"
    )).unwrap();
    fs::set_permissions(&docker, fs::Permissions::from_mode(0o700)).unwrap();
    let task = standard_task(
        &temporary,
        "unset-workdir",
        "",
        "FROM alpine:3.20\n",
        "exit 0\n",
    );
    let mut command = eval_run_command(&task, "true");
    let config_path = task.with_extension("eval.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config["sandbox"]["image"] = IMAGE_DIGEST.into();
    fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let output = command.env("PATH", &binary_dir).output().unwrap();
    // Empty image metadata resolves to Docker's root default before planning.
    // Opening deliberately fails: this is not real-Docker root-workdir proof.
    assert!(!output.status.success());
    let summary: serde_json::Value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
            panic!(
                "invalid summary: {error}; stderr: {}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    assert!(summary["reward"].is_null(), "{summary}");
    let plan: serde_json::Value = serde_json::from_slice(
        &fs::read(task.with_extension("eval-run").join("plan.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(plan["dataset"]["sandbox"]["workdir"], "/", "{plan}");
}

#[cfg(unix)]
#[test]
fn eval_run_image_workdir_inspection_allows_json_escaping_for_long_paths() {
    use std::os::unix::fs::PermissionsExt;
    let temporary = tempfile::tempdir().unwrap();
    let binary_dir = temporary.path().join("bin");
    fs::create_dir(&binary_dir).unwrap();
    let workdir = format!("/{}", vec!["&".repeat(250); 16].join("/"));
    assert!(workdir.len() < 4096);
    let response = serde_json::to_string(&workdir)
        .unwrap()
        .replace('&', "\\u0026");
    assert!(response.len() > 16 * 1024);
    let docker = binary_dir.join("docker");
    // The witness answers the platform decision probe (`docker version`),
    // the image identity inspection and the long-path WORKDIR inspection,
    // then refuses everything past the environment's label probes.
    fs::write(&docker, format!(
        "#!/bin/sh\ncase \"$*\" in\n*.WorkingDir*) printf '%s' '{response}';;\n*.Server.Os*) printf '%s' '{{\"Os\":\"linux\",\"Arch\":\"amd64\"}}';;\n*.Architecture*) printf '%s' '{{\"Id\":\"{IMAGE_DIGEST}\",\"Os\":\"linux\",\"Architecture\":\"amd64\"}}';;\n'container ls --all --quiet --no-trunc --filter label=aiperf.agent.environment.run='?*) test \"$#\" -eq 7;;\n'network ls --quiet --no-trunc --filter label=aiperf.agent.environment.run='?*) test \"$#\" -eq 6;;\n*) exit 97;;\nesac\n"
    )).unwrap();
    fs::set_permissions(&docker, fs::Permissions::from_mode(0o700)).unwrap();
    let task = standard_task(
        &temporary,
        "escaped-workdir",
        "",
        "FROM alpine:3.20\n",
        "exit 0\n",
    );
    let mut command = eval_run_command(&task, "true");
    let config_path = task.with_extension("eval.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config["sandbox"]["image"] = IMAGE_DIGEST.into();
    fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let output = command.env("PATH", &binary_dir).output().unwrap();
    // The fake provider refuses container opening, not WORKDIR inspection.
    // This pins metadata admission only, not real-Docker long-path execution.
    assert!(!output.status.success());
    let summary: serde_json::Value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
            panic!(
                "invalid summary: {error}; stderr: {}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    assert!(summary["reward"].is_null(), "{summary}");
    let plan: serde_json::Value = serde_json::from_slice(
        &fs::read(task.with_extension("eval-run").join("plan.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(plan["dataset"]["sandbox"]["workdir"], workdir, "{plan}");
}

#[test]
#[ignore = "requires a Docker daemon and the aiperf-eval-public network"]
fn request_recorder_drop_does_not_wait_for_a_silent_client() {
    let recorder = RequestRecorder::new();
    let port = recorder
        .url()
        .rsplit(':')
        .next()
        .expect("recorder URL port")
        .parse()
        .expect("recorder URL port is numeric");
    let silent_client = TcpStream::connect(("127.0.0.1", port)).expect("connect silent client");
    let client_thread = thread::spawn(move || {
        thread::sleep(Duration::from_secs(1));
        drop(silent_client);
    });

    let started = Instant::now();
    drop(recorder);
    assert!(
        started.elapsed() < Duration::from_millis(300),
        "recorder shutdown waited for a silent client"
    );
    client_thread.join().expect("join silent client thread");
}

#[cfg(unix)]
#[test]
fn eval_child_drop_stops_and_reaps_an_unfinished_evaluation() {
    let temporary = tempfile::tempdir().expect("create child cleanup temporary directory");
    let completed = temporary.path().join("completed");
    let child = Command::new("sh")
        .args(["-c", &format!("sleep 0.2; touch {}", completed.display())])
        .spawn()
        .expect("start controlled evaluation child");
    let pid = child.id();
    let child = EvalChild::from_child(child);

    drop(child);
    assert!(
        !completed.exists(),
        "dropping an unfinished evaluation child must stop it before it completes"
    );
    assert_eq!(
        nix::sys::wait::waitpid(
            nix::unistd::Pid::from_raw(pid as i32),
            Some(nix::sys::wait::WaitPidFlag::WNOHANG),
        ),
        Err(nix::errno::Errno::ECHILD),
        "dropping an unfinished evaluation child must reap it"
    );
    thread::sleep(Duration::from_millis(300));
    assert!(
        !completed.exists(),
        "dropping an unfinished evaluation child must stop it before it completes"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn imported_compose_multi_step_snapshot_survives_origin_mutation_and_removal() {
    use std::os::unix::fs::PermissionsExt;

    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = temporary.path().join("owned-source-snapshot");
    for directory in [
        "environment/context-empty",
        "tests/empty",
        "steps/one",
        "steps/two/tests/empty",
    ] {
        fs::create_dir_all(task_root.join(directory)).unwrap();
    }
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
[task]
name = "example/owned-source-snapshot"
[environment]
workdir = "/work"
[[steps]]
name = "one"
[[steps]]
name = "two"
[steps.verifier]
environment_mode = "separate"
"#,
    )
    .unwrap();
    fs::write(task_root.join("instruction.md"), "Unused instruction.\n").unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        r#"FROM alpine:3.20
COPY context.txt /snapshot/context.txt
COPY context-empty /snapshot/context-empty
COPY helper.sh /snapshot/helper.sh
RUN test "$(cat /snapshot/context.txt)" = original-context && test -d /snapshot/context-empty && test -x /snapshot/helper.sh && mkdir -p /work /logs/verifier && chmod 0777 /logs/verifier
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: alpine:3.20\n    command: [\"sleep\", \"infinity\"]\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/context.txt"),
        "original-context\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/helper.sh"),
        "#!/bin/sh\nexit 0\n",
    )
    .unwrap();
    fs::write(
        task_root.join("tests/test.sh"),
        "test \"$(cat /snapshot/context.txt)\" = original-context\ntest -d /snapshot/context-empty\ntest -x /snapshot/helper.sh\ntest -d /tests/empty\ntest -x /tests/helper.sh\ntest \"$(cat /tests/helper.sh)\" = original-root-helper\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    )
    .unwrap();
    fs::write(task_root.join("tests/helper.sh"), "original-root-helper\n").unwrap();
    fs::write(
        task_root.join("steps/one/instruction.md"),
        "Run step one.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/two/instruction.md"),
        "Run step two.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/two/tests/test.sh"),
        "test \"$(cat /snapshot/context.txt)\" = original-context\ntest -d /snapshot/context-empty\ntest -x /snapshot/helper.sh\ntest -d /tests/empty\ntest -x /tests/helper.sh\ntest \"$(cat /tests/helper.sh)\" = original-step-helper\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/two/tests/helper.sh"),
        "original-step-helper\n",
    )
    .unwrap();
    for helper in [
        "environment/helper.sh",
        "tests/helper.sh",
        "steps/two/tests/helper.sh",
    ] {
        fs::set_permissions(task_root.join(helper), fs::Permissions::from_mode(0o755)).unwrap();
    }

    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    fs::write(task_root.join("environment/context.txt"), "mutated\n").unwrap();
    fs::write(task_root.join("tests/helper.sh"), "mutated\n").unwrap();
    fs::remove_dir_all(&task_root).unwrap();

    let recipe = HarborSandboxRecipe::for_standard_task(IMAGE_DIGEST, None).unwrap();
    let result = DockerProcessSandbox::new()
        .execute_multi_step(&recipe, &imported.package, &["true".to_owned()])
        .unwrap();

    assert_eq!(result.steps.len(), 2);
    assert_eq!(result.steps[0].reward.metrics["reward"], 1.0);
    assert_eq!(result.steps[1].reward.metrics["reward"], 1.0);
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn standard_task_execution_preserves_image_workdir_without_a_cli_override() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = temporary.path().join("image-workdir");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        "schema_version = \"1.0\"\n[task]\nname = \"example/image-workdir\"\n",
    )
    .unwrap();
    fs::write(task_root.join("instruction.md"), "Verify image defaults.\n").unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN mkdir -p /work /logs/verifier && printf image > /work/preloaded.txt\nWORKDIR /image-work\n",
    )
    .unwrap();
    fs::write(
        task_root.join("tests/test.sh"),
        "test \"$(cat /image-work/pwd.txt)\" = /image-work\ntest \"$(cat /work/preloaded.txt)\" = image\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    )
    .unwrap();

    let summary = run_docker_library(&task_root, "pwd > pwd.txt").unwrap();
    assert_summary_with_image_evidence(&summary, "example/image-workdir");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    assert!(
        !imported
            .package
            .provenance()
            .unwrap()
            .advisory_environment
            .has_unenforced_requests()
    );
}

// The authored advisory facts are retained; the lifecycle JSON labels/regrade
// fields are not asserted as an eval-run trial contract.
#[test]
fn standard_task_retains_unenforced_storage_and_timeout_requests_as_import_metadata() {
    let temporary = tempfile::tempdir().unwrap();
    let task = standard_task(
        &temporary,
        "unenforced-requests",
        "[environment]\nstorage_mb = 10240\nallow_internet = true\nbuild_timeout_sec = 1800.0\nstartup_timeout_sec = 120.0\n",
        "FROM alpine:3.20\n",
        "exit 0\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy()).unwrap())
        .unwrap();
    let advisory = imported.package.provenance().unwrap().advisory_environment;
    assert_eq!(advisory.storage_mb, Some(10240));
    assert_eq!(advisory.build_timeout.unwrap().as_secs_f64(), 1800.0);
    assert_eq!(advisory.startup_timeout.unwrap().as_secs_f64(), 120.0);
    let multi = multi_step_reward_task(&temporary);
    let manifest = multi.join("task.toml");
    let authored = fs::read_to_string(&manifest).unwrap();
    fs::write(
        &manifest,
        authored.replacen(
            "workdir = \"/work\"\n",
            "workdir = \"/work\"\nstorage_mb = 10240\n",
            1,
        ),
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(multi.to_string_lossy()).unwrap())
        .unwrap();
    assert_eq!(
        imported
            .package
            .provenance()
            .unwrap()
            .advisory_environment
            .storage_mb,
        Some(10240)
    );
}

// On the eval-run route an authored
// storage/timeout request is recorded but never enforced, so the run summary
// must carry the environment label — its absence means nothing was requested,
// never that a request was enforced.
#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn eval_run_labels_unenforced_requests_on_the_summary() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task = standard_task(
        &temporary,
        "unenforced-label",
        "[environment]\nstorage_mb = 10240\nallow_internet = true\nbuild_timeout_sec = 1800.0\nstartup_timeout_sec = 120.0\n[agent]\ntimeout_sec = 60\n[verifier]\ntimeout_sec = 10\n",
        "FROM alpine:3.20\nRUN apk add --no-cache git\nRUN mkdir -p /work /logs/verifier\nWORKDIR /work\nRUN git init -q && git add -A && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base --allow-empty\n",
        "printf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    );
    let output = run_eval(&task, "true");
    assert_success(&output);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(summary["reward"], 1.0);
    let environment = &summary["environment"];
    assert_eq!(environment["network"], "public", "{summary}");
    assert!(environment.get("verifier_network").is_none(), "{summary}");
    let unenforced = &environment["unenforced_requests"];
    assert_eq!(unenforced["storage_mb"], 10240, "{summary}");
    assert_eq!(unenforced["build_timeout_secs"], 1800.0, "{summary}");
    assert_eq!(unenforced["startup_timeout_secs"], 120.0, "{summary}");

    // The label names the effective phase networks: narrowing the verifier's
    // egress to no-network under fresh verification adds verifier_network.
    let config_path = task.with_extension("eval-fresh.json");
    let output_path = task.with_extension("eval-fresh-run");
    let config = serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": {"kind": "local", "path": &task},
        "agent": {
            "kind": "external", "command": ["/bin/sh", "-c", "true"],
            "limits": {"wall_time_seconds": 60.0},
        },
        "sandbox": {"backend": "docker", "verify": "fresh", "verifier_egress": "none"},
    });
    fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let output = Command::new(exec_binary())
        .args(["eval", "run"])
        .arg(&config_path)
        .arg("-o")
        .arg(&output_path)
        .output()
        .unwrap();
    assert_success(&output);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let environment = &summary["environment"];
    assert_eq!(environment["network"], "public", "{summary}");
    assert_eq!(environment["verifier_network"], "no-network", "{summary}");
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn failing_harbor_tests_with_written_zero_produce_a_scored_attempt() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    // Import admission requires paired task timeouts; run_eval's config wall
    // owns the effective agent budget rather than this task declaration.
    let task = standard_task(
        &temporary,
        "failing-tests-reward-zero",
        "artifacts = [\"/work/result.txt\"]\n[agent]\ntimeout_sec = 60\n[verifier]\ntimeout_sec = 10\n",
        "FROM alpine:3.20\nRUN apk add --no-cache git\nRUN mkdir -p /work /logs/verifier\nWORKDIR /work\nRUN git init -q && git add -A && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base --allow-empty\n",
        "echo 0 > /logs/verifier/reward.txt\nexit 1\n",
    );
    let output = run_eval(&task, "printf artifact > /work/result.txt");
    assert_success(&output);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let attempt = persisted_attempt(&summary, "example_failing-tests-reward-zero");
    assert_eq!(summary["reward"], 0.0);
    assert_eq!(attempt["reward"], 0.0);
    // The agent ran and its declared artifact left the container.
    let artifact = attempt["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["source"] == "/work/result.txt")
        .unwrap();
    assert_eq!(artifact["status"], "ok");
    assert_eq!(artifact["trust"], "untrusted");
    assert_eq!(artifact["destination"], "artifacts/work/result.txt");
    let trial_dir = std::path::Path::new(summary["run_dir"].as_str().unwrap())
        .join("trials/command/example_failing-tests-reward-zero/rep-0/trial-0");
    assert_eq!(
        fs::read(trial_dir.join("artifacts/work/result.txt")).unwrap(),
        b"artifact"
    );
    assert!(attempt.get("regraded_score").is_none());
    assert!(summary.get("lifecycle").is_none());
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn verifier_without_authored_timeout_scores_zero_despite_spoofed_daemon_stderr() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task = standard_task(
        &temporary,
        "no-timeout-spoofed-stderr",
        "[agent]\n[verifier]\n",
        "FROM alpine:3.20\nRUN apk add --no-cache git\nRUN mkdir -p /work /logs/verifier\nWORKDIR /work\nRUN git init -q && git add -A && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base --allow-empty\n",
        "printf 'Error response from daemon: task-controlled text\\n' >&2\necho 0 > /logs/verifier/reward.txt\nexit 1\n",
    );
    // Config authors a wall limit since the fixture has no task timeout.
    let output = run_eval(&task, "true");
    assert_success(&output);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(summary["reward"], 0.0);
    assert_eq!(
        persisted_attempt(&summary, "example_no-timeout-spoofed-stderr")["reward"],
        0.0
    );
}

// A verifier-bridge fault surfaces as a connection failure on eval run's
// Docker CLI provider seam. The failed trial must persist infrastructure
// evidence, never a fabricated zero score.
#[cfg(unix)]
#[test]
fn eval_run_provider_connection_failure_is_scoreless() {
    use std::os::unix::fs::PermissionsExt;
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task = standard_task(
        &temporary,
        "broken-provider",
        // Reach the trial-owned provider seam; unauthored WORKDIR
        // inspection refuses before planning and has its own refusal pin.
        "[environment]\nworkdir = '/work'\n",
        "FROM alpine:3.20\n",
        "echo 0 > /logs/verifier/reward.txt\nexit 1\n",
    );
    // The provider is deliberately unavailable; never touch a real daemon.
    let shim_dir = temporary.path().join("shim");
    fs::create_dir(&shim_dir).unwrap();
    let invoked = temporary.path().join("provider-invoked");
    let shim = shim_dir.join("docker");
    fs::write(&shim, format!("#!/bin/sh\nprintf invoked > '{}'\nprintf 'injected unavailable provider\\n' >&2\nexit 97\n", invoked.display())).unwrap();
    fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(shim_dir).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .unwrap();
    let output = eval_run_command(&task, "true")
        .env("PATH", path)
        .output()
        .unwrap();
    assert!(invoked.exists(), "the refusal must reach the provider seam");
    assert!(!output.status.success(), "unreachable provider must fail");
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let attempt = persisted_attempt(&summary, "example_broken-provider");
    assert!(summary["reward"].is_null(), "{summary}");
    assert!(attempt["reward"].is_null(), "{attempt}");
    assert!(
        attempt["external_agent"].is_null(),
        "agent must not start: {attempt}"
    );
    assert!(
        attempt["patch"].is_null(),
        "failed prepare must not freeze: {attempt}"
    );
    assert_eq!(attempt["verification"], summary["verification"]);
}

#[cfg(unix)]
#[test]
fn command_only_eval_run_binds_declared_host_secrets_without_persisting_values() {
    use std::os::unix::fs::PermissionsExt;
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task = standard_task(
        &temporary,
        "declared-secrets",
        "[environment]\nworkdir = '/work'\n[environment.env]\nTOKEN = \"${BENCHMARK_AGENT_TOKEN}\"\n",
        "FROM alpine:3.20\n",
        "exit 0\n",
    );
    let shim_dir = temporary.path().join("shim");
    fs::create_dir(&shim_dir).unwrap();
    let invoked = temporary.path().join("provider-invoked");
    let shim = shim_dir.join("docker");
    fs::write(&shim, format!("#!/bin/sh\nprintf invoked > '{}'\nprintf 'injected unavailable provider\\n' >&2\nexit 97\n", invoked.display())).unwrap();
    fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(shim_dir).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .unwrap();
    let output = eval_run_command(&task, "true")
        .env("PATH", path)
        .env("BENCHMARK_AGENT_TOKEN", "host-value-must-not-leak")
        .output()
        .unwrap();
    assert!(
        invoked.exists(),
        "private binding must reach the provider seam"
    );
    assert!(
        !output.status.success(),
        "injected provider failure must fail"
    );
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let attempt = persisted_attempt(&summary, "example_declared-secrets");
    assert!(summary["reward"].is_null(), "{summary}");
    assert!(attempt["reward"].is_null(), "{attempt}");
    assert!(attempt["external_agent"].is_null(), "{attempt}");
    assert!(attempt["patch"].is_null(), "{attempt}");
    let plan = fs::read(task.with_extension("eval-run").join("plan.json")).unwrap();
    let persisted = serde_json::to_vec(&attempt).unwrap();
    for bytes in [
        output.stdout.as_slice(),
        output.stderr.as_slice(),
        plan.as_slice(),
        persisted.as_slice(),
    ] {
        assert!(!String::from_utf8_lossy(bytes).contains("host-value-must-not-leak"));
    }
}

#[cfg(unix)]
#[test]
fn missing_declared_secret_stops_before_the_agent_without_leaking_host_values() {
    use std::os::unix::fs::PermissionsExt;
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task = standard_task(
        &temporary,
        "missing-secret",
        "[environment]\nworkdir = '/work'\n[environment.env]\nTOKEN = \"${BENCHMARK_MISSING_TOKEN}\"\n",
        "FROM alpine:3.20\n",
        "exit 0\n",
    );
    let shim_dir = temporary.path().join("shim");
    fs::create_dir(&shim_dir).unwrap();
    let invoked = temporary.path().join("provider-invoked");
    let shim = shim_dir.join("docker");
    fs::write(
        &shim,
        format!(
            "#!/bin/sh\nprintf invoked > '{}'\nexit 97\n",
            invoked.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(shim_dir).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .unwrap();
    let output = eval_run_command(&task, "true")
        .env("PATH", path)
        .env_remove("BENCHMARK_MISSING_TOKEN")
        .env("BENCHMARK_UNRELATED_SECRET", "host-value-must-not-leak")
        .output()
        .unwrap();
    assert_failure_without_summary(
        &output,
        "a required task environment variable is unavailable",
    );
    assert!(
        !invoked.exists(),
        "missing binding must stop before provisioning"
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains("host-value-must-not-leak"));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("host-value-must-not-leak"));
    assert!(!task.with_extension("eval-run").exists());
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn standard_task_enforces_phase_network_user_environment_artifact_and_verifier_isolation() {
    let _docker_lock = docker_e2e_lock();
    let recorder = RequestRecorder::new();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "network-user-env-artifacts",
        "artifacts = [{ source = \"/workspace/output\", destination = \"published\", exclude = [\"*.tmp\"] }]\n[environment]\nworkdir = \"/workspace\"\nuser = \"bench\"\nnetwork = \"no-network\"\n[environment.env]\nSCOPE = \"baseline\"\n[agent]\nuser = \"bench\"\nnetwork = \"no-network\"\n[agent.env]\nSCOPE = \"agent\"\n[verifier]\nenvironment_mode = \"separate\"\nuser = \"root\"\nnetwork = \"public\"\n[verifier.env]\nSCOPE = \"verifier\"\n[verifier.environment]\nnetwork = \"public\"\n",
        "FROM alpine:3.20\nRUN adduser -D bench && mkdir -p /workspace /logs/verifier && chown -R bench:bench /workspace && chmod 0777 /logs/verifier\nWORKDIR /image-default\n",
        &format!(
            "test \"$SCOPE\" = verifier\ntest \"$(id -un)\" = root\nwget -qO /dev/null {}/verifier\ntest \"$(cat /workspace/published/result.txt)\" = exact-bytes\ntest ! -e /workspace/published/drop.tmp\ntest \"$(cat /workspace/published/agent-scope.txt)\" = baseline\ntest \"$(cat /workspace/published/agent-user.txt)\" = bench\ntest \"$(cat /workspace/published/agent-pwd.txt)\" = /workspace\ntest ! -e /workspace/agent-only\ntest -f /tests/test.sh\nprintf '{{\"reward\":1.0}}' > /logs/verifier/reward.json\n",
            recorder.url()
        ),
    );
    let output = run_docker_library(
        &task_root,
        &format!(
            "test ! -e /tests/test.sh && ! wget -qO /dev/null {}/agent && test \"$SCOPE\" = baseline && test \"$(id -un)\" = bench && test \"$(pwd)\" = /workspace && mkdir -p output && printf exact-bytes > output/result.txt && printf excluded > output/drop.tmp && printf \"$SCOPE\" > output/agent-scope.txt && id -un > output/agent-user.txt && pwd > output/agent-pwd.txt && printf private > agent-only",
            recorder.url()
        ),
    );

    assert_eq!(
        recorder.next_request("the public verifier phase must reach the test server"),
        "/verifier"
    );
    recorder.assert_no_request("the no-network agent phase must not reach the test server");
    let summary = output.unwrap();
    assert_summary_with_image_evidence(&summary, "example/network-user-env-artifacts");
    let artifacts = summary["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 4);
    let paths = artifacts
        .iter()
        .map(|artifact| {
            let pair = artifact.as_array().expect("artifact must be a pair");
            assert_eq!(pair.len(), 2);
            assert!(pair[0].as_str().is_some());
            let digest = pair[1].as_str().expect("artifact digest must be a string");
            assert!(
                digest.starts_with("blake3:")
                    && digest.len() == "blake3:".len() + 64
                    && digest["blake3:".len()..]
                        .chars()
                        .all(|character| character.is_ascii_hexdigit()),
                "unexpected artifact digest {digest}"
            );
            pair[0].as_str().unwrap().to_owned()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(
        paths,
        BTreeSet::from([
            "published/agent-pwd.txt".to_owned(),
            "published/agent-scope.txt".to_owned(),
            "published/agent-user.txt".to_owned(),
            "published/result.txt".to_owned(),
        ])
    );
    let result_digest = artifacts
        .iter()
        .find_map(|artifact| {
            let pair = artifact.as_array()?;
            (pair.first()?.as_str()? == "published/result.txt")
                .then(|| pair.get(1)?.as_str())
                .flatten()
        })
        .expect("result artifact digest");
    assert_eq!(
        result_digest,
        format!("blake3:{}", blake3::hash(b"exact-bytes").to_hex())
    );
}

#[test]
#[ignore = "requires a Docker daemon and alpine:3.21"]
fn source_built_task_and_verifier_report_unverified_local_image() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "pinned-image-id",
        "artifacts = [\"/work/result.txt\"]\n[environment]\nworkdir = \"/work\"\n[verifier]\nenvironment_mode = \"separate\"\n",
        "FROM alpine:3.21\nRUN mkdir -p /work /logs/verifier && chmod 0777 /logs/verifier\n",
        "test \"$(cat /work/result.txt)\" = pinned\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    );
    let (output, pid) = run_docker_library_with_pid(&task_root, "printf pinned > /work/result.txt");
    let summary = output.unwrap();
    assert_eq!(summary["reward"], serde_json::json!({"reward": 1.0}));
    let evidence = &summary["image_evidence"];
    assert_eq!(evidence["platform_admission"], "unverified_native");
    assert_eq!(evidence["os"], "linux");
    assert!(matches!(
        evidence["architecture"].as_str(),
        Some("amd64" | "arm64")
    ));
    let image_id = evidence["image_id"].as_str().unwrap();
    assert!(image_id.starts_with("sha256:") && image_id.len() == 71);
    let source_digest = evidence["source_digest"].as_str().unwrap();
    assert!(source_digest.starts_with("blake3:") && source_digest.len() == 71);
    assert_attempt_images_absent(pid);
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn standard_task_default_public_agent_connects_to_the_controlled_host() {
    let _docker_lock = docker_e2e_lock();
    let recorder = RequestRecorder::new();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "public-agent",
        "[environment]\nworkdir = \"/work\"\nnetwork = \"public\"\n",
        "FROM alpine:3.20\nRUN apk add --no-cache git\nRUN mkdir -p /work /logs/verifier\nWORKDIR /work\nRUN git init -q && git add -A && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base --allow-empty\n",
        "set -e\ntest -f /work/agent-ran\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    );
    let output = run_eval(
        &task_root,
        &format!(
            "wget -qO /dev/null {}/agent && touch agent-ran",
            recorder.url()
        ),
    );

    assert_success(&output);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let attempt = persisted_attempt(&summary, "example_public-agent");
    assert_eq!(summary["reward"], 1.0);
    assert_eq!(attempt["sandbox"]["verify"], "in_place");
    assert!(
        summary.get("environment").is_none(),
        "this task authors no unenforced request: {summary}"
    );
    assert_eq!(
        recorder.next_request("the default public agent must reach the controlled host"),
        "/agent"
    );
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn standard_task_retries_readiness_before_starting_the_agent() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "readiness-retry",
        "[environment]\nworkdir = \"/work\"\n[environment.healthcheck]\ncommand = [\"/bin/sh\", \"-c\", \"if test -f /tmp/ready; then exit 0; fi; touch /tmp/ready; exit 1\"]\nstart_interval_sec = 0.01\ninterval_sec = 0.01\ntimeout_sec = 1\nretries = 2\n",
        "FROM alpine:3.20\nRUN mkdir -p /work /logs/verifier\n",
        "test -f /work/agent-ran\ntest -f /tmp/ready\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    );
    let output = run_docker_library(&task_root, "test -f /tmp/ready && touch agent-ran");

    let summary = output.unwrap();
    assert_summary_with_image_evidence(&summary, "example/readiness-retry");
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn exhausted_readiness_prevents_agent_and_verifier_network_sentinels() {
    let _docker_lock = docker_e2e_lock();
    let recorder = RequestRecorder::new();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "readiness-exhaustion",
        "[environment.healthcheck]\ncommand = [\"false\"]\ntimeout_sec = 1\nretries = 1\n",
        "FROM alpine:3.20\nRUN mkdir -p /logs/verifier\n",
        &format!("wget -qO /dev/null {}/verifier\n", recorder.url()),
    );
    let output = run_docker_library(
        &task_root,
        &format!("wget -qO /dev/null {}/agent", recorder.url()),
    );

    assert_library_failure(&output, "unhealthy");
    recorder.assert_no_request("readiness exhaustion must prevent agent and verifier startup");
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn agent_timeout_cleans_up_the_docker_task_container_before_verifier_startup() {
    let _docker_lock = docker_e2e_lock();
    let recorder = RequestRecorder::new();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "agent-timeout",
        "[agent]\ntimeout_sec = 0.2\n[verifier]\ntimeout_sec = 2\n",
        "FROM alpine:3.20\nRUN mkdir -p /logs/verifier\n",
        &format!("wget -qO /dev/null {}/verifier\n", recorder.url()),
    );
    let before = task_container_names();
    let output = run_docker_library(&task_root, "sleep 300 & sleep 2");

    assert_library_failure(&output, "timed out");
    assert_eq!(
        task_container_names(),
        before,
        "timeout leaked a task container"
    );
    recorder.assert_no_request("agent timeout must prevent verifier startup");
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn separate_verifier_timeout_removes_every_task_container_before_returning() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task(
        &temporary,
        "separate-verifier-timeout",
        "[agent]\ntimeout_sec = 2\n[verifier]\ntimeout_sec = 0.2\nenvironment_mode = \"separate\"\n",
        "FROM alpine:3.20\nRUN mkdir -p /logs/verifier\n",
        "sleep 300 & sleep 2\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    );
    let before = task_container_names();
    let output = run_docker_library(&task_root, "true");

    assert_library_failure(&output, "timed out");
    assert_eq!(
        task_container_names(),
        before,
        "separate verifier timeout leaked a task container"
    );
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn multi_step_mean_execution_preserves_boundaries_and_reports_every_step() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_boundary_task(&temporary, "mean");
    let (output, pid) = run_docker_library_with_pid(
        &task_root,
        r#"case "$AIPERF_EVAL_INSTRUCTION" in
  *Prepare*)
    test "$BASE_SCOPE" = root &&
    test "$AGENT_SCOPE" = inherited &&
    test "$(id -un)" = bench &&
    test "$(pwd)" = /workspace &&
    test ! -e /tests/test.sh &&
    printf persistent > shared.txt &&
    printf first-snapshot > result.txt &&
    printf agent-private > private.txt
    ;;
  *Finish*)
    test "$BASE_SCOPE" = root &&
    test "$AGENT_SCOPE" = inherited &&
    test "$(id -un)" = root &&
    test "$(pwd)" = /workspace &&
    test "$(cat shared.txt)" = persistent &&
    test ! -e /tests/test.sh &&
    test ! -e /tests/stale-from-prepare &&
    sleep 1.2 &&
    printf second-snapshot > result.txt
    ;;
  *) exit 91 ;;
esac"#,
    );

    assert_attempt_images_absent(pid);
    let summary = output.unwrap();
    assert_eq!(summary["task"], "example/multi-step-mean");
    assert_eq!(
        summary["reward"],
        serde_json::json!({
            "only_first": 0.5,
            "only_second": 0.25,
            "quality": 0.5,
        })
    );
    assert_eq!(
        summary["steps"],
        serde_json::json!([
            {
                "name": "prepare",
                "artifacts": [["result.txt", artifact_digest(b"first-snapshot")]],
                "reward": {"only_first": 1.0, "quality": 0.25},
            },
            {
                "name": "finish",
                "artifacts": [["result.txt", artifact_digest(b"second-snapshot")]],
                "reward": {"only_second": 0.5, "quality": 0.75},
            },
        ])
    );
    assert_eq!(
        summary["artifacts"],
        serde_json::json!([["result.txt", artifact_digest(b"second-snapshot")]])
    );
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn multi_step_final_execution_reports_the_final_reward_unchanged() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_reward_task(&temporary);
    let output = run_docker_library(
        &task_root,
        r#"case "$AIPERF_EVAL_INSTRUCTION" in
  *First*) printf first > current-step ;;
  *Second*) test "$(cat current-step)" = first && printf second > current-step ;;
  *) exit 91 ;;
esac"#,
    );

    let summary = output.unwrap();
    assert_eq!(summary["task"], "example/multi-step-final");
    assert_eq!(
        summary["reward"],
        serde_json::json!({"final": 1.0, "score": 0.9})
    );
    assert_eq!(
        summary["steps"][0]["reward"],
        serde_json::json!({"score": 0.2})
    );
    assert_eq!(
        summary["steps"][1]["reward"],
        serde_json::json!({"final": 1.0, "score": 0.9})
    );
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn first_multi_step_verifier_failure_stops_successors_and_cleans_every_container() {
    let _docker_lock = docker_e2e_lock();
    let recorder = RequestRecorder::new();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_failure_task(&temporary, recorder.url());
    let before = task_container_names();
    let output = run_docker_library(
        &task_root,
        &format!(
            r#"case "$AIPERF_EVAL_INSTRUCTION" in
  *First*) wget -qO /dev/null {}/agent-one ;;
  *Second*) wget -qO /dev/null {}/agent-two ;;
  *) exit 91 ;;
esac"#,
            recorder.url(),
            recorder.url(),
        ),
    );

    assert_library_failure(&output, "Docker verifier reward is missing or invalid");
    assert_eq!(
        task_container_names(),
        before,
        "failed multi-step execution leaked a task container"
    );
    assert_eq!(
        recorder.next_request("the first agent must run"),
        "/agent-one"
    );
    assert_eq!(
        recorder.next_request("the first verifier must run"),
        "/verifier-one"
    );
    recorder.assert_no_request("a failed verifier must prevent every successor phase");
}

fn multi_step_boundary_task(
    temporary: &tempfile::TempDir,
    reward_strategy: &str,
) -> std::path::PathBuf {
    let task_root = temporary
        .path()
        .join(format!("multi-step-{reward_strategy}"));
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::create_dir_all(task_root.join("steps/prepare")).unwrap();
    fs::create_dir_all(task_root.join("steps/finish/tests")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
multi_step_reward_strategy = "{reward_strategy}"
artifacts = ["/workspace/result.txt"]

[task]
name = "example/multi-step-{reward_strategy}"

[environment]
workdir = "/workspace"
network = "public"

[environment.env]
BASE_SCOPE = "root"
AGENT_SCOPE = "inherited"

[agent]
user = "bench"
timeout_sec = 1

[agent.env]
AGENT_SCOPE = "ignored-root"

[verifier]
timeout_sec = 1
user = "root"

[verifier.env]
VERIFIER_SCOPE = "inherited"

[[steps]]
name = "prepare"

[[steps]]
name = "finish"

[steps.agent]
timeout_sec = 3
user = "root"

[steps.agent.env]
AGENT_SCOPE = "overridden"

[steps.verifier]
timeout_sec = 3
environment_mode = "separate"
user = "bench"

[steps.verifier.env]
VERIFIER_SCOPE = "overridden"

[steps.verifier.environment]
workdir = "/verify"
"#,
        ),
    )
    .unwrap();
    fs::write(
        task_root.join("instruction.md"),
        "Unused root instruction.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN adduser -D bench && mkdir -p /workspace /verify /logs/verifier && chown -R bench:bench /workspace /verify && chmod 0777 /logs/verifier\nWORKDIR /image-default\n",
    )
    .unwrap();
    fs::write(
        task_root.join("tests/test.sh"),
        "test \"$BASE_SCOPE\" = root\ntest \"$VERIFIER_SCOPE\" = inherited\ntest \"$(id -un)\" = root\ntest \"$(pwd)\" = /workspace\ntest \"$(cat result.txt)\" = first-snapshot\ntest -f /tests/root-only\ntest ! -e /tests/finish-only\ntouch /tests/stale-from-prepare\nprintf '{\"quality\":0.25,\"only_first\":1.0}' > /logs/verifier/reward.json\n",
    )
    .unwrap();
    fs::write(task_root.join("tests/root-only"), "prepare\n").unwrap();
    fs::write(
        task_root.join("steps/prepare/instruction.md"),
        "Prepare the persistent workspace.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/finish/instruction.md"),
        "Finish the persistent workspace.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/finish/tests/test.sh"),
        "test \"$BASE_SCOPE\" = root\ntest \"$VERIFIER_SCOPE\" = overridden\ntest \"$(id -un)\" = bench\ntest \"$(pwd)\" = /verify\ntest -f /tests/finish-only\ntest ! -e /tests/root-only\ntest ! -e /tests/stale-from-prepare\ntest ! -e /workspace/private.txt\ntest \"$(cat result.txt)\" = second-snapshot\nsleep 1.2\nprintf '{\"quality\":0.75,\"only_second\":0.5}' > /logs/verifier/reward.json\n",
    )
    .unwrap();
    fs::write(task_root.join("steps/finish/tests/finish-only"), "finish\n").unwrap();
    task_root
}

fn multi_step_reward_task(temporary: &tempfile::TempDir) -> std::path::PathBuf {
    let task_root = temporary.path().join("multi-step-final");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::create_dir_all(task_root.join("steps/first")).unwrap();
    fs::create_dir_all(task_root.join("steps/second")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
multi_step_reward_strategy = "final"
[task]
name = "example/multi-step-final"
[environment]
workdir = "/work"
[[steps]]
name = "first"
[[steps]]
name = "second"
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("instruction.md"),
        "Unused root instruction.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN mkdir -p /work /logs/verifier\n",
    )
    .unwrap();
    fs::write(
        task_root.join("tests/test.sh"),
        "case \"$(cat current-step)\" in\n  first) printf '{\"score\":0.2}' > /logs/verifier/reward.json ;;\n  second) printf '{\"score\":0.9,\"final\":1.0}' > /logs/verifier/reward.json ;;\n  *) exit 92 ;;\nesac\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/first/instruction.md"),
        "First reward step.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/second/instruction.md"),
        "Second reward step.\n",
    )
    .unwrap();
    task_root
}

fn multi_step_failure_task(
    temporary: &tempfile::TempDir,
    recorder_url: &str,
) -> std::path::PathBuf {
    let task_root = temporary.path().join("multi-step-failure");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::create_dir_all(task_root.join("steps/first")).unwrap();
    fs::create_dir_all(task_root.join("steps/second")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
[task]
name = "example/multi-step-failure"
[environment]
network = "public"
[verifier]
environment_mode = "separate"
[[steps]]
name = "first"
[[steps]]
name = "second"
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("instruction.md"),
        "Unused root instruction.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN mkdir -p /logs/verifier\n",
    )
    .unwrap();
    fs::write(
        task_root.join("tests/test.sh"),
        format!("wget -qO /dev/null {recorder_url}/verifier-one\nexit 17\n"),
    )
    .unwrap();
    fs::write(
        task_root.join("steps/first/instruction.md"),
        "First failing step.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/second/instruction.md"),
        "Second forbidden step.\n",
    )
    .unwrap();
    task_root
}

fn artifact_digest(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20 and debian:stable-slim"]
fn harbor_verifier_shell_parity_scores_bash_and_sh_only_images() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    for (name, dockerfile, script) in [
        (
            "bash-canary",
            "FROM debian:stable-slim\nRUN useradd -u 1000 -m bench && mkdir -p /work\n",
            "# synthetic canary\n\n#!/bin/bash\nset -euo pipefail\nvalues=(verified)\ntest \"${values[0]}\" = verified\n",
        ),
        (
            "sh-only",
            "FROM alpine:3.20\nRUN adduser -D -u 1000 bench && mkdir -p /work\n",
            "#!/bin/sh\nset -eu\nif command -v bash >/dev/null 2>&1; then exit 1; fi\n",
        ),
        (
            "real-shebang",
            "FROM debian:stable-slim\nRUN useradd -u 1000 -m bench && mkdir -p /work\n",
            "#!/bin/sh\nset -eu\ntest -z \"${BASH_VERSION+x}\"\n",
        ),
    ] {
        for mode in ["shared", "separate"] {
            let task = standard_task(
                &temporary,
                &format!("{name}-{mode}"),
                &format!(
                    "[environment]\nworkdir = \"/work\"\nnetwork = \"no-network\"\n[agent]\ntimeout_sec = 20\n[verifier]\nenvironment_mode = \"{mode}\"\nuser = \"bench\"\ntimeout_sec = 20\n"
                ),
                dockerfile,
                &format!(
                    "{script}test \"$(id -u)\" = 1000\ntest -x /tests/test.sh\nprintf '{{\"reward\":1.0}}' > /logs/verifier/reward.json\n"
                ),
            );
            let (output, pid) =
                run_docker_library_with_pid(&task, "/bin/sh -c 'test ! -e /tests/test.sh'");
            let summary = output.unwrap();
            assert_eq!(summary["reward"]["reward"], 1.0, "{summary}");
            assert_attempt_images_absent(pid);
        }
    }
}

fn standard_task(
    temporary: &tempfile::TempDir,
    name: &str,
    manifest_suffix: &str,
    dockerfile: &str,
    verifier: &str,
) -> std::path::PathBuf {
    let task_root = temporary.path().join(name);
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        format!("schema_version = \"1.0\"\n{manifest_suffix}\n[task]\nname = \"example/{name}\"\n"),
    )
    .unwrap();
    fs::write(
        task_root.join("instruction.md"),
        "Run the benchmark task.\n",
    )
    .unwrap();
    fs::write(task_root.join("environment/Dockerfile"), dockerfile).unwrap();
    fs::write(task_root.join("tests/test.sh"), verifier).unwrap();
    task_root
}

fn run_eval(task_root: &std::path::Path, agent_command: &str) -> Output {
    eval_run_command(task_root, agent_command)
        .output()
        .expect("start native aiperf eval run")
}

fn eval_run_command(task_root: &std::path::Path, agent_command: &str) -> Command {
    let config_path = task_root.with_extension("eval.json");
    let output_path = task_root.with_extension("eval-run");
    let config = serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": {"kind": "local", "path": task_root},
        "agent": {
            "kind": "external", "command": ["/bin/sh", "-c", agent_command],
            // The Agent budget starts at environment provisioning
            // (trial.rs's "The Agent budget starts here"), the wall stop is
            // shaved by the 2 s WALL_STOP_GUARD, and the terminal launcher
            // holds a 15 s reserve with a 1 s minimum window, so a
            // wall under 18 s never launches the command; 60 s tolerates up
            // to 42 s of provisioning on a loaded Docker host.
            "limits": {"wall_time_seconds": 60.0},
        },
        "sandbox": {"backend": "docker", "verify": "in_place"},
    });
    fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut command = Command::new(exec_binary());
    command
        .args(["eval", "run"])
        .arg(config_path)
        .arg("-o")
        .arg(output_path);
    command
}

fn persisted_attempt(summary: &serde_json::Value, task: &str) -> serde_json::Value {
    let path = std::path::Path::new(summary["run_dir"].as_str().unwrap())
        .join("trials/command")
        .join(task)
        .join("rep-0/trial-0/trial.json");
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

// Only the Unix-only eval_child_drop_stops_and_reaps_an_unfinished_evaluation
// test uses this fixture.
#[cfg(unix)]
struct EvalChild {
    child: Option<std::process::Child>,
}

#[cfg(unix)]
impl EvalChild {
    fn from_child(child: std::process::Child) -> Self {
        Self { child: Some(child) }
    }
}

#[cfg(unix)]
impl Drop for EvalChild {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn compose_standard_task(
    temporary: &tempfile::TempDir,
    name: &str,
    manifest_suffix: &str,
    verifier: &str,
) -> std::path::PathBuf {
    let task_root = standard_task(
        temporary,
        name,
        manifest_suffix,
        "FROM alpine:3.20\nRUN mkdir -p /work /logs/verifier\n",
        verifier,
    );
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: alpine:3.20\n    command: [\"sleep\", \"infinity\"]\n",
    )
    .unwrap();
    task_root
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn compose_sidecar_evaluation_keeps_verifier_isolated_and_cleans_up() {
    let _docker_lock = docker_e2e_lock();
    let before = compose_resource_ids();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = temporary.path().join("compose-sidecar");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
artifacts = [{ source = "/data", destination = "evidence", service = "api" }]
[task]
name = "example/compose-sidecar"
[environment]
workdir = "/work"
user = "bench"
[environment.healthcheck]
command = ["/bin/sh", "-c", "test -d /work && touch /tmp/health-ready"]
retries = 1
[verifier]
environment_mode = "separate"
[[verifier.collect]]
service = "api"
command = ["/bin/sh", "-c", "mkdir -p /data && printf hooked > /data/evidence.txt"]
timeout_sec = 10
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("instruction.md"),
        "Write an agent-only file.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN adduser -D -u 1000 bench && mkdir -p /work /logs/verifier && chmod 0777 /logs/verifier\n",
    )
    .unwrap();
    fs::create_dir_all(task_root.join("environment/api")).unwrap();
    fs::write(
        task_root.join("environment/api/Dockerfile"),
        "FROM alpine:3.20\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    build: ./api\n    command: [\"sleep\", \"infinity\"]\n",
    )
    .unwrap();
    fs::write(
        task_root.join("tests/test.sh"),
        "test -r /work/evidence.txt\ntest \"$(cat /work/evidence.txt)\" = hooked\ntest ! -e /work/agent-only.txt\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    )
    .unwrap();

    let (output, success_pid) = run_docker_library_with_pid(
        &task_root,
        "/bin/sh -c 'test -f /tmp/health-ready && printf agent > /work/agent-only.txt'",
    );
    let summary = output.unwrap();
    assert_summary(&summary, "example/compose-sidecar");
    assert_eq!(summary["artifacts"][0][0], "evidence/evidence.txt");
    assert_eq!(compose_resource_ids(), before);
    assert_attempt_images_absent(success_pid);

    fs::write(task_root.join("tests/test.sh"), "exit 37\n").unwrap();
    let (failed, failure_pid) = run_docker_library_with_pid(
        &task_root,
        "/bin/sh -c 'test -f /tmp/health-ready && printf agent > /work/agent-only.txt'",
    );
    assert_library_failure(&failed, "Docker verifier reward is missing or invalid");
    assert_eq!(compose_resource_ids(), before);
    assert_attempt_images_absent(failure_pid);
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn compose_sidecar_readiness_dns_and_final_evidence_preserve_verifier_isolation() {
    let _docker_lock = docker_e2e_lock();
    let before = compose_resource_ids();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = temporary.path().join("compose-boundaries");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
artifacts = [{ source = "/data/evidence", destination = "sidecar-evidence", service = "api" }]
[task]
name = "example/compose-boundaries"
[environment]
workdir = "/work"
user = "bench"
[environment.healthcheck]
command = ["/bin/sh", "-c", "test -w /work && touch /work/health-ready"]
retries = 20
start_interval_sec = 0.1
interval_sec = 0.1
timeout_sec = 2
[environment.env]
AGENT_SECRET = "agent-secret-value"
[verifier]
environment_mode = "separate"
[verifier.environment]
workdir = "/work"
user = "bench"
[[verifier.collect]]
service = "api"
command = ["/bin/sh", "-c", "mkdir -p /data/evidence && printf collected > /data/evidence/result.txt"]
timeout_sec = 10
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("instruction.md"),
        "Prove the Compose service is ready before running the agent.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN adduser -D -u 1000 bench && mkdir -p /work /logs/verifier && chmod 0777 /logs/verifier\n",
    )
    .unwrap();
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  main:\n    depends_on: [api]\n  api:\n    image: alpine:3.20\n    command: [\"sleep\", \"infinity\"]\n",
    )
    .unwrap();
    // Query the exact service record in both phases: BusyBox's dotless nslookup
    // searches inherited host domains without falling back to the bare name.
    fs::write(
        task_root.join("tests/test.sh"),
        "test \"$(cat /work/sidecar-evidence/result.txt)\" = collected\ntest ! -e /work/agent-only.txt\ntest ! -e /data/evidence/result.txt\ntest -z \"${AGENT_SECRET+x}\"\n! nslookup -type=A api. >/dev/null\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n",
    )
    .unwrap();

    let summary = run_docker_library(
        &task_root,
        "/bin/sh -c 'test \"$AGENT_SECRET\" = agent-secret-value && test -f /work/health-ready && nslookup -type=A api. >&2 && printf private > /work/agent-only.txt'",
    ).unwrap();
    assert_summary(&summary, "example/compose-boundaries");
    assert_eq!(
        summary["artifacts"],
        serde_json::json!([["sidecar-evidence/result.txt", artifact_digest(b"collected"),]])
    );
    assert_eq!(compose_resource_ids(), before);
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn compose_unhealthy_start_prevents_agent_and_verifier_and_cleans_the_project() {
    let _docker_lock = docker_e2e_lock();
    let recorder = RequestRecorder::new();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_standard_task(
        &temporary,
        "compose-unhealthy",
        "[environment]\nnetwork = \"public\"\n[environment.healthcheck]\ncommand = [\"false\"]\ntimeout_sec = 1\nretries = 1\n[verifier]\nenvironment_mode = \"separate\"\n",
        &format!("wget -qO /dev/null {}/verifier\n", recorder.url()),
    );
    let before = compose_resource_ids();
    let output = run_docker_library(
        &task_root,
        &format!("wget -qO /dev/null {}/agent", recorder.url()),
    );

    assert_library_failure(&output, "unhealthy");
    recorder.assert_no_request("unhealthy Compose startup must prevent every phase");
    assert_eq!(
        compose_resource_ids(),
        before,
        "unhealthy Compose startup leaked resources"
    );
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn compose_multi_step_execution_retains_the_main_project_workspace_until_the_final_step() {
    let _docker_lock = docker_e2e_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_standard_task(
        &temporary,
        "compose-multi-step-persistence",
        "multi_step_reward_strategy = \"final\"\nartifacts = [\"/work/result.txt\"]\n[environment]\nworkdir = \"/work\"\n[[steps]]\nname = \"one\"\n[[steps]]\nname = \"two\"\n[steps.verifier]\nenvironment_mode = \"separate\"\n",
        "if test -f /work/state; then\n  test \"$(cat /work/state)\" = one && test \"$(cat /work/result.txt)\" = first && printf '{\"score\":0.25}' > /logs/verifier/reward.json\nelse\n  test \"$(cat /work/result.txt)\" = second && printf '{\"score\":1.0}' > /logs/verifier/reward.json\nfi\n",
    );
    fs::create_dir_all(task_root.join("steps/one")).unwrap();
    fs::create_dir_all(task_root.join("steps/two")).unwrap();
    fs::write(
        task_root.join("steps/one/instruction.md"),
        "Compose step one.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/two/instruction.md"),
        "Compose step two.\n",
    )
    .unwrap();

    let before = compose_resource_ids();
    let output = run_docker_library(
        &task_root,
        r#"case "$AIPERF_EVAL_INSTRUCTION" in
  *one*) printf one > state && printf first > result.txt ;;
  *two*) test "$(cat state)" = one && nslookup -type=A api. >&2 && printf two > state && printf second > result.txt ;;
  *) exit 42 ;;
esac"#,
    );

    let summary = output.unwrap();
    assert_eq!(summary["task"], "example/compose-multi-step-persistence");
    assert_eq!(summary["reward"], serde_json::json!({"score": 1.0}));
    assert_eq!(
        summary["steps"],
        serde_json::json!([
            {
                "name": "one",
                "artifacts": [["result.txt", artifact_digest(b"first")]],
                "reward": {"score": 0.25},
            },
            {
                "name": "two",
                "artifacts": [["result.txt", artifact_digest(b"second")]],
                "reward": {"score": 1.0},
            },
        ])
    );
    assert_eq!(
        compose_resource_ids(),
        before,
        "multi-step Compose project leaked resources"
    );
}

// These helpers call the library directly. The JSON is only a test-local
// projection of typed library results, not an eval-run CLI artifact contract.
fn run_docker_library(
    task_root: &std::path::Path,
    command: &str,
) -> Result<serde_json::Value, String> {
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(
            &HarborSource::local(task_root.to_string_lossy()).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
    let recipe = HarborSandboxRecipe::for_standard_task(IMAGE_DIGEST, None)
        .map_err(|error| error.to_string())?;
    let argv = vec!["/bin/sh".to_owned(), "-c".to_owned(), command.to_owned()];
    let sandbox = DockerProcessSandbox::new();
    let summary = if imported.package.execution_plan().is_multi_step() {
        let result = sandbox
            .execute_multi_step(&recipe, &imported.package, &argv)
            .map_err(|error| error.to_string())?;
        let steps = result
            .steps
            .iter()
            .map(|step| {
                serde_json::json!({
                    "name": step.name, "artifacts": step.artifacts, "reward": step.reward.metrics,
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "task": imported.task.id.as_str(), "artifacts": result.steps.last().unwrap().artifacts,
            "reward": result.reward.as_ref().map(|reward| &reward.metrics), "steps": steps,
        })
    } else {
        let result = sandbox
            .execute(
                &recipe,
                &imported.package,
                &argv,
                imported.package.execution_plan().verifier().mode(),
            )
            .map_err(|error| error.to_string())?;
        let mut summary = serde_json::json!({
            "task": imported.task.id.as_str(), "artifacts": result.artifacts, "reward": result.reward.metrics,
        });
        if let Some(binding) = result.image_binding {
            summary["image_evidence"] = serde_json::to_value(binding.evidence()).unwrap();
        }
        summary
    };
    Ok(summary)
}

fn run_docker_library_with_pid(
    task_root: &std::path::Path,
    command: &str,
) -> (Result<serde_json::Value, String>, u32) {
    (run_docker_library(task_root, command), std::process::id())
}

fn assert_library_failure(result: &Result<serde_json::Value, String>, diagnostic: &str) {
    let error = result
        .as_ref()
        .expect_err("library execution unexpectedly succeeded");
    assert!(error.contains(diagnostic), "{error}");
}

// The Kubernetes task provider has no qualified step continuation; the
// program is refused at admission before any provider effect.
#[cfg(feature = "eval-kubernetes")]
#[test]
fn eval_run_refuses_multi_step_on_the_kubernetes_backend() {
    let temporary = tempfile::tempdir().unwrap();
    let multi = multi_step_reward_task(&temporary);
    let config_path = multi.with_extension("eval.json");
    let output_path = multi.with_extension("eval-run");
    let helper_image = serde_json::json!({"schema": "aiperf.eval.registry-image/1",
        "repository": "registry.example.test/helper",
        "manifest_digest": format!("sha256:{}", "a".repeat(64)),
        "config_digest": format!("sha256:{}", "b".repeat(64)),
        "platform": {"os": "linux", "architecture": "amd64"}});
    let config = serde_json::json!({
        "schema": "aiperf.eval/2",
        "dataset": {"kind": "local", "path": multi},
        "endpoint_profiles": {"m": {"urls": ["http://127.0.0.1:9/v1"], "model": "m", "streaming": true}},
        "agent": {
            "kind": "native", "preset": "aiperf-shell-v1",
            "limits": {"wall_time_seconds": 60.0},
            "sampling": {"temperature": 0.0, "max_output_tokens": 64}
        },
        "sandbox": {"backend": "kubernetes", "verify": "in_place", "verifier_egress": "authored",
            "kubernetes": {"context": "test-context", "namespace": "eval-test",
                "prepared_images": "prepared.json",
                "helper": {"image": helper_image, "binary_sha256": "c".repeat(64)}}}
    });
    fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut command = Command::new(exec_binary());
    command
        .args(["eval", "run"])
        .arg(&config_path)
        .arg("-o")
        .arg(&output_path);
    let output = command.output().expect("start native aiperf eval run");
    assert_failure_without_summary(
        &output,
        "authored multi-step programs are not admitted on the Kubernetes task provider",
    );
}

// The external-agent profile has no multi-step admission; the native local
// run drives authored steps (the aiperf-eval crate's native_composition.rs multi_step_program_* tests).
#[test]
fn eval_run_refuses_multi_step_before_provisioning() {
    let temporary = tempfile::tempdir().unwrap();
    let multi = multi_step_reward_task(&temporary);
    assert_failure_without_summary(
        &run_eval(&multi, "true"),
        "multi-step tasks run through the authored-program binding",
    );
}

#[test]
fn eval_run_binding_retains_compose_topology() {
    use aiperf_eval::capture::run_config::SandboxConfig;

    let temporary = tempfile::tempdir().unwrap();
    let compose = compose_standard_task(
        &temporary,
        "compose-admitted",
        "[environment]\nworkdir = '/work'\n",
        "exit 0\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(compose.to_string_lossy()).unwrap())
        .unwrap();
    let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({})).unwrap();
    let task = aiperf_eval::execution::task::local::bind(&imported, &sandbox, Vec::new())
        .expect("Compose binding retains runtime-owned topology");
    assert!(task.topology().is_some());
    assert!(!compose.with_extension("eval-run").exists());
}

#[test]
fn eval_run_binding_retains_task_and_verifier_healthchecks() {
    use aiperf_eval::capture::run_config::SandboxConfig;

    let temporary = tempfile::tempdir().unwrap();
    for (name, manifest) in [
        (
            "agent-healthcheck",
            "[environment.healthcheck]\ncommand = ['sh', '-c', 'private-healthcheck-canary']\n",
        ),
        (
            "verifier-healthcheck",
            "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment.healthcheck]\ncommand = ['sh', '-c', 'private-healthcheck-canary']\n",
        ),
    ] {
        let task_root = standard_task(
            &temporary,
            name,
            manifest,
            "INVALID_HEALTHCHECK_IMAGE_CANARY\n",
            "exit 0\n",
        );
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
            .unwrap();
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        let task = aiperf_eval::execution::task::local::bind(&imported, &sandbox, Vec::new())
            .expect("authored healthchecks reach shared runtime readiness");
        let readiness = if name == "agent-healthcheck" {
            task.agent_readiness()
        } else {
            task.verifier_readiness()
        };
        let check = readiness
            .and_then(|environment| environment.healthcheck())
            .unwrap();
        assert_eq!(check.command(), ["sh", "-c", "private-healthcheck-canary"]);
        assert!(!format!("{task:?}").contains("private-healthcheck-canary"));
        assert!(!task_root.with_extension("eval-run").exists());
    }
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_failure_without_summary(output: &Output, diagnostic: &str) {
    assert!(
        !output.status.success(),
        "evaluation unexpectedly succeeded"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(diagnostic),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).trim().is_empty(),
        "failed evaluation emitted a JSON summary: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

fn assert_summary(summary: &serde_json::Value, task: &str) {
    assert_summary_keys(summary, task, &["task", "artifacts", "reward"]);
}

// Direct standard-task library execution carries unverified-native image
// evidence; Compose library execution binds no image.
fn assert_summary_with_image_evidence(summary: &serde_json::Value, task: &str) {
    assert_summary_keys(
        summary,
        task,
        &["task", "artifacts", "reward", "image_evidence"],
    );
    let evidence = &summary["image_evidence"];
    assert_eq!(
        evidence["platform_admission"], "unverified_native",
        "{summary}"
    );
    assert_eq!(evidence["os"], "linux", "{summary}");
    assert!(
        matches!(evidence["architecture"].as_str(), Some("amd64" | "arm64")),
        "{summary}"
    );
}

fn assert_summary_keys(summary: &serde_json::Value, task: &str, keys: &[&str]) {
    let object = summary.as_object().expect("summary must be a JSON object");
    assert_eq!(
        object.keys().map(String::as_str).collect::<BTreeSet<_>>(),
        keys.iter().copied().collect::<BTreeSet<_>>()
    );
    assert_eq!(summary["task"], task);
    assert_eq!(summary["reward"], serde_json::json!({ "reward": 1.0 }));
    assert!(summary["artifacts"].is_array());
}

fn assert_attempt_images_absent(pid: u32) {
    let output = Command::new("docker")
        .args([
            "image",
            "ls",
            "--quiet",
            "--filter",
            "label=aiperf.eval.trial",
        ])
        .output()
        .expect("list attempt-labelled Docker images");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let process_identity = format!("-{pid}-");
    for image in String::from_utf8(output.stdout)
        .expect("Docker image IDs are UTF-8")
        .lines()
    {
        let inspected = Command::new("docker")
            .args([
                "image",
                "inspect",
                image,
                "--format",
                r#"{{ index .Config.Labels "aiperf.eval.trial" }}"#,
            ])
            .output()
            .expect("inspect exact image attempt label");
        if !inspected.status.success()
            && String::from_utf8_lossy(&inspected.stderr).contains("No such image")
        {
            continue;
        }
        assert!(
            inspected.status.success(),
            "{}",
            String::from_utf8_lossy(&inspected.stderr)
        );
        let label = String::from_utf8(inspected.stdout).expect("Docker label is UTF-8");
        assert!(
            !label.contains(&process_identity),
            "attempt image from aiperf process {pid} remains: {image} ({label})"
        );
    }
}

fn task_container_names() -> BTreeSet<String> {
    let output = Command::new("docker")
        .args(["container", "ls", "--all", "--format", "{{.Names}}"])
        .output()
        .expect("inspect Docker containers");
    assert!(
        output.status.success(),
        "docker container listing failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter(|name| name.starts_with("aiperf-eval-"))
        .map(str::to_owned)
        .collect()
}

fn compose_resource_ids() -> BTreeSet<String> {
    [
        ("container", vec!["container", "ls", "--all", "--quiet"]),
        ("network", vec!["network", "ls", "--quiet"]),
        ("volume", vec!["volume", "ls", "--quiet"]),
    ]
    .into_iter()
    .flat_map(|(kind, arguments)| {
        let output = Command::new("docker")
            .args(arguments)
            .args(["--filter", "label=com.docker.compose.project"])
            .output()
            .expect("inspect Compose resources");
        assert!(
            output.status.success(),
            "docker {kind} listing failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(move |id| format!("{kind}:{id}"))
            .collect::<Vec<_>>()
    })
    .collect()
}

struct RequestRecorder {
    url: String,
    requests: Receiver<String>,
    shutdown: Arc<AtomicBool>,
    server: Option<JoinHandle<()>>,
}

impl RequestRecorder {
    fn new() -> Self {
        let listener = TcpListener::bind(("0.0.0.0", 0)).expect("bind request recorder");
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let gateway = public_network_gateway();
        let (sender, requests) = mpsc::channel();
        let shutdown = Arc::new(AtomicBool::new(false));
        let is_shutdown = shutdown.clone();
        let server = thread::spawn(move || {
            while !is_shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if stream
                            .set_read_timeout(Some(Duration::from_millis(100)))
                            .is_err()
                        {
                            continue;
                        }
                        let mut request = [0; 1024];
                        let count = match stream.read(&mut request) {
                            Ok(count) => count,
                            Err(error)
                                if matches!(
                                    error.kind(),
                                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                                ) =>
                            {
                                continue;
                            }
                            Err(_) => continue,
                        };
                        let path = String::from_utf8_lossy(&request[..count])
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("/")
                            .to_owned();
                        let _ = sender.send(path);
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK",
                        );
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            url: format!("http://{gateway}:{port}"),
            requests,
            shutdown,
            server: Some(server),
        }
    }

    fn url(&self) -> &str {
        &self.url
    }

    fn next_request(&self, context: &str) -> String {
        self.next_request_with_timeout(context, Duration::from_secs(3))
    }

    fn next_request_with_timeout(&self, context: &str, timeout: Duration) -> String {
        self.requests
            .recv_timeout(timeout)
            .unwrap_or_else(|error| panic!("{context}: {error}"))
    }

    fn assert_no_request(&self, context: &str) {
        assert!(
            self.requests
                .recv_timeout(Duration::from_millis(300))
                .is_err(),
            "{context}"
        );
    }
}

impl Drop for RequestRecorder {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(server) = self.server.take() {
            let _ = server.join();
        }
    }
}

fn public_network_gateway() -> String {
    let network = "aiperf-eval-public";
    let inspect = Command::new("docker")
        .args([
            "network",
            "inspect",
            network,
            "--format",
            "{{(index .IPAM.Config 0).Gateway}}",
        ])
        .output()
        .expect("inspect public Docker network");
    if !inspect.status.success() {
        let created = Command::new("docker")
            .args(["network", "create", network])
            .status()
            .expect("create public Docker network");
        assert!(created.success(), "create public Docker network");
    }
    let gateway = Command::new("docker")
        .args([
            "network",
            "inspect",
            network,
            "--format",
            "{{(index .IPAM.Config 0).Gateway}}",
        ])
        .output()
        .expect("inspect public Docker network gateway");
    assert!(gateway.status.success());
    String::from_utf8(gateway.stdout).unwrap().trim().to_owned()
}
