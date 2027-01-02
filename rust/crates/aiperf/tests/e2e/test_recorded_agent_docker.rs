// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in Docker daemon coverage for recorded-agent tool execution.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::clock::RealClock;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::driver::TraceIdentity;
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::graph::tools::{
    CommandDisposition, ContainerLifecycleBounds, DockerSessionSandbox, EnvironmentRecipe,
    GuardedToolCommandPolicy, ResolvedTraceEnvironment, SegmentWorkspaceProvisioner,
    ToolCommandPolicy, ToolExecutionBackend, ToolSandbox, WorkspaceProvisioner, WorkspaceSpec,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputContext,
    aiperf_workloads::input::graph_input::GraphInputExecutionPolicy,
};

fn canonical_fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../workloads/tests/fixtures/recorded_agent_replay")
}

fn copy_fixture_tree(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create copied fixture directory");
    for entry in fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("read fixture directory entry");
        let destination_path = destination.join(entry.file_name());
        if entry.file_type().expect("inspect fixture entry").is_dir() {
            copy_fixture_tree(&entry.path(), &destination_path);
        } else {
            fs::copy(entry.path(), destination_path).expect("copy fixture file");
        }
    }
}

/// Assemble one replay root from the two committed owners: the canonical
/// manifest and recordings, and the PinchBench task pack its tasks stage.
fn materialize_canonical_replay_root(directory: &Path) -> PathBuf {
    let root = directory.join("canonical-replay-root");
    copy_fixture_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../workloads/tests/input/fixtures/recorded_agent_replay"),
        &root,
    );
    copy_fixture_tree(
        &canonical_fixture_root().join("recordings"),
        &root.join("recordings"),
    );
    fs::copy(
        canonical_fixture_root().join("canonical_manifest.json"),
        root.join("canonical_manifest.json"),
    )
    .expect("copy canonical manifest");
    root
}

struct RecordedToolAction {
    command: String,
    observation: Option<(i32, Vec<u8>)>,
}

fn fixture_tool_actions(path: &Path) -> Vec<RecordedToolAction> {
    let recording: Value = serde_json::from_slice(&crate::fixture_archive::decode(
        &fs::read(path).expect("recording is readable"),
    ))
    .expect("recording is JSON");
    recording["events"]
        .as_array()
        .expect("recording events")
        .iter()
        .filter(|event| event["type"] == "tool_call")
        .map(|event| RecordedToolAction {
            command: event["action"]["command"]
                .as_str()
                .unwrap_or_else(|| panic!("tool event has command: {event}"))
                .to_owned(),
            observation: match (
                event["output"]["returncode"].as_i64(),
                event["output"]["output"].as_str(),
            ) {
                (Some(code), Some(output)) => Some((
                    i32::try_from(code)
                        .unwrap_or_else(|_| panic!("tool event has an i32 returncode: {event}")),
                    output.as_bytes().to_vec(),
                )),
                (None, None) => None,
                _ => panic!("tool event has a complete observation or none: {event}"),
            },
        })
        .collect()
}

fn workspace_hashes(root: &Path) -> BTreeMap<String, String> {
    fn visit(root: &Path, directory: &Path, hashes: &mut BTreeMap<String, String>) {
        let mut entries = fs::read_dir(directory)
            .unwrap_or_else(|error| panic!("reading workspace directory {directory:?}: {error}"))
            .map(|entry| entry.expect("workspace directory entry is readable"))
            .collect::<Vec<_>>();
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let file_type = entry.file_type().expect("workspace file type is readable");
            let path = entry.path();
            if file_type.is_dir() {
                visit(root, &path, hashes);
            } else {
                assert!(
                    file_type.is_file(),
                    "workspace contains a special file: {path:?}"
                );
                let relative = path
                    .strip_prefix(root)
                    .expect("workspace file remains below its root")
                    .to_string_lossy()
                    .replace('\\', "/");
                let wire = fs::read(&path).expect("workspace file is readable");
                hashes.insert(relative, format!("{:x}", Sha256::digest(wire)));
            }
        }
    }

    let mut hashes = BTreeMap::new();
    visit(root, root, &mut hashes);
    hashes
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a running Docker daemon and aiperf-recorded-agent-pinchbench:v1"]
async fn docker_executes_a_pinch_recipe_with_network_disabled() {
    // This smoke test intentionally requires operator-provisioned Docker and
    // canonical image state. Run with:
    // cargo test -p aiperf --test e2e \
    //     e2e::test_recorded_agent_docker -- --ignored
    let workspace = tempfile::tempdir().expect("temporary mounted workspace");
    let sandbox = DockerSessionSandbox::with_docker_cli(
        ResolvedTraceEnvironment {
            kind: EnvironmentRecipe::PinchBench,
            backend: ToolExecutionBackend::Docker,
            image: "aiperf-recorded-agent-pinchbench:v1".into(),
            platform: None,
            workspace: WorkspaceSpec {
                files: Vec::new(),
                workdir: "/workspace".into(),
                interpreter: vec!["bash".into(), "-lc".into()],
                mount_workspace: true,
                command_timeout_ns: 30_000_000_000,
            },
            lifecycle: ContainerLifecycleBounds::default(),
            user: None,
            environment: std::collections::BTreeMap::new(),
            resources: None,
            network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
        },
        Some(PathBuf::from(workspace.path())),
        TraceIdentity {
            run_id: "e2e-run".into(),
            trajectory_id: "e2e-trajectory".into(),
            trace_id: "docker-smoke".into(),
        },
        ReplayRunIdentity::mint(RngRoot::new(Some(8)), "e2e-docker-run")
            .label()
            .to_owned(),
        RealClock::new(),
        4096,
    )
    .expect("Docker recipe is well formed");

    sandbox
        .open()
        .await
        .expect("canonical image starts in Docker");
    let result = sandbox
        .run("printf docker-sandbox", None)
        .await
        .expect("Docker exec returns a framed result");
    sandbox.close().await.expect("Docker container is removed");

    assert_eq!(result.output.as_ref(), b"docker-sandbox");
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn canonical_pinch_corpus_replays_all_observations_and_workspace_effects() {
    let temporary = tempfile::tempdir().expect("temporary canonical replay root");
    let root = materialize_canonical_replay_root(temporary.path());
    let manifest: Value = serde_json::from_slice(
        &fs::read(root.join("canonical_manifest.json")).expect("canonical manifest is readable"),
    )
    .expect("canonical manifest is JSON");
    assert_eq!(
        manifest["aggregate"]["tool_calls"], 120,
        "the five-trace corpus contract changed"
    );

    let input = serde_json::value::to_raw_value(&json!({
        "type": "file",
        "format": "agent_recording",
        "path": "canonical_manifest.json",
        "sampling": "sequential",
        "graph": {"source_format": "auto", "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "replay_root": root,
            "execute_tools": true,
            "pinch_image": "aiperf-recorded-agent-pinchbench:v1"
        }
    }))
    .expect("canonical input is valid JSON");
    let tokenizer = TiktokenTokenizer::builtin();
    let prepared = BuiltinRunnerGraphInputAdapterResolver::new()
        .load_for_endpoint_with_policy(
            &input,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(42),
                load_timing: None,
            },
            "chat",
            GraphInputExecutionPolicy {
                recorded_agent_default: true,
                ..GraphInputExecutionPolicy::default()
            },
        )
        .await
        .expect("canonical corpus and environment bindings load");
    let expected_command_counts =
        BTreeMap::from([("task_k8s_debugging", 5_usize), ("task_skill_search", 7)]);
    let expected_effects = [
        (
            "task_k8s_debugging",
            &[(
                "deployment.yml",
                "4305fea5e80ccefc22f9598588afa895f144de9b7fe773256b73035e86345fd4",
            )][..],
        ),
        (
            "task_skill_search",
            &[
                (
                    "config/database.yml",
                    "a5c746231d1efecf3dcd57bc4d90630b7944c041e25c9cc8a7a78973967980d6",
                ),
                (
                    "config/settings.json",
                    "0601b598f75c65612194830912808af1f83e1e1826dd4dbd78ba99a2a772fa2a",
                ),
            ][..],
        ),
    ]
    .into_iter()
    .map(|(task, files)| {
        (
            task.to_owned(),
            files
                .iter()
                .map(|(path, digest)| ((*path).to_owned(), (*digest).to_owned()))
                .collect::<BTreeMap<_, _>>(),
        )
    })
    .collect::<BTreeMap<_, _>>();

    let mut actual_effects = BTreeMap::new();
    let mut command_count = 0;
    let mut observation_count = 0;
    for program in &prepared.bundle.programs {
        let replay = program.replay.as_ref().expect("recorded replay metadata");
        if replay.identity.adapter != "pinchbench" {
            continue;
        }
        let task_id = replay.identity.task_id.as_str();
        let recording = root.join(format!(
            "recordings/pinchbench-openclaw-{task_id}-recording.json.zst"
        ));
        let actions = fixture_tool_actions(&recording);
        assert_eq!(
            actions.len(),
            expected_command_counts[task_id],
            "recorded action count drift: {task_id}"
        );
        command_count += actions.len();
        observation_count += actions
            .iter()
            .filter(|action| action.observation.is_some())
            .count();
        for (index, action) in actions.iter().enumerate() {
            assert_eq!(
                GuardedToolCommandPolicy
                    .evaluate(&action.command)
                    .expect("recorded command is valid"),
                CommandDisposition::Execute,
                "canonical command was rejected: {task_id} action {index}"
            );
        }

        let environment = ResolvedTraceEnvironment::from_spec(
            program
                .environment
                .as_ref()
                .expect("tool-enabled trace has an environment"),
        )
        .expect("transport environment resolves");
        assert_eq!(environment.platform.as_deref(), Some("linux/amd64"));
        let workspace = SegmentWorkspaceProvisioner::new(prepared.bundle.segments.as_ref())
            .provision(&environment.workspace)
            .await
            .expect("digest-addressed workspace materializes");
        let sandbox = DockerSessionSandbox::with_docker_cli(
            environment,
            Some(workspace.root.clone()),
            TraceIdentity {
                run_id: "canonical-pinch-e2e".into(),
                trajectory_id: task_id.to_owned(),
                trace_id: task_id.to_owned(),
            },
            ReplayRunIdentity::mint(RngRoot::new(Some(replay.manifest_ordinal as u64)), task_id)
                .label()
                .to_owned(),
            RealClock::new(),
            4 << 20,
        )
        .expect("canonical Docker sandbox is well formed");
        sandbox.open().await.expect("canonical image starts");
        for (index, action) in actions.iter().enumerate() {
            let result = match sandbox.run(&action.command, None).await {
                Ok(result) => result,
                Err(error) => {
                    let cleanup = sandbox.close().await;
                    panic!("{task_id} action {index} failed: {error}; cleanup result: {cleanup:?}");
                }
            };
            let observation_drift =
                action
                    .observation
                    .as_ref()
                    .is_some_and(|(returncode, output)| {
                        result.exit_code != *returncode
                            || result.output.as_ref() != output.as_slice()
                    });
            if result.is_timed_out
                || observation_drift
                || (action.observation.is_none() && result.exit_code != 0)
            {
                let cleanup = sandbox.close().await;
                let expected = action
                    .observation
                    .as_ref()
                    .map(|(returncode, output)| {
                        format!(
                            "exit {returncode} and output {:?}",
                            String::from_utf8_lossy(output)
                        )
                    })
                    .unwrap_or_else(|| "a successful terminal action".to_string());
                panic!(
                    "{task_id} action {index} observation drift: expected {expected}, got exit {} (timed out: {}) and output {:?}; cleanup result: {cleanup:?}",
                    result.exit_code,
                    result.is_timed_out,
                    String::from_utf8_lossy(&result.output)
                );
            }
        }
        actual_effects.insert(task_id.to_owned(), workspace_hashes(&workspace.root));
        sandbox
            .close()
            .await
            .expect("canonical container is removed");
    }

    assert_eq!(command_count, 12, "the two Pinch traces contain 12 actions");
    assert_eq!(
        observation_count, 10,
        "every nonterminal Pinch action has a recorded observation"
    );
    assert_eq!(actual_effects.len(), 2, "both Pinch tasks ran");
    assert_eq!(actual_effects, expected_effects);
}
