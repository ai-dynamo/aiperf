// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integrity and executable-staging coverage for the canonical PinchBench fixture.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::tools::ResolvedTraceEnvironment;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputContext,
    aiperf_workloads::input::graph_input::GraphInputExecutionPolicy,
};

const OPEN_LAB_REVISION: &str = "b8897f5de1664ad6de9cd669a96c3ba5d379e81e";

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/input/fixtures/recorded_agent_replay")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn canonical_pinch_fixture_matches_the_pinned_open_lab_sources() {
    let pinch_root = fixture_root().join("benchmark/pinchbench");
    let provenance: Value = serde_json::from_slice(
        &fs::read(pinch_root.join("source-provenance.json"))
            .expect("canonical Pinch provenance is readable"),
    )
    .expect("canonical Pinch provenance is JSON");
    assert_eq!(provenance["open_lab_revision"], OPEN_LAB_REVISION);
    assert_eq!(
        provenance["selected_tasks"],
        json!(["task_k8s_debugging", "task_skill_search"])
    );

    let expected_paths = BTreeSet::from([
        "ATTRIBUTION.md",
        "assets/broken_k8s_deployment.yml",
        "tasks/task_k8s_debugging.md",
        "tasks/task_skill_search.md",
    ]);
    let declared_hashes = provenance["sha256"]
        .as_object()
        .expect("canonical Pinch provenance declares a sha256 map");
    assert_eq!(
        declared_hashes
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        expected_paths,
        "canonical Pinch provenance must cover exactly the bundled upstream files"
    );
    for relative in expected_paths {
        let expected_digest = declared_hashes[relative]
            .as_str()
            .unwrap_or_else(|| panic!("sha256 value for {relative} must be a string"));
        let bytes = fs::read(pinch_root.join(relative))
            .unwrap_or_else(|error| panic!("reading {relative}: {error}"));
        assert_eq!(sha256(&bytes), expected_digest, "source drift: {relative}");
    }
}

/// Recursively copy a fixture directory tree (small task-pack text files).
fn copy_dir_all(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create staged directory");
    for entry in fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("fixture directory entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_dir_all(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copy fixture file");
        }
    }
}

#[test]
fn committed_pinch_corpus_stages_its_workspaces() {
    // No single committed tree holds a complete replay root: the canonical
    // manifest and recordings live in the graph-recorded-agent owner crate's
    // fixtures while the PinchBench task packs live here. The loader resolves
    // `path` and every recording strictly beneath one replay root with
    // no-follow acquisition, so assemble that root in a tempdir from the two
    // owning locations.
    let replay_root = tempfile::tempdir().expect("temporary replay root");
    let root = replay_root.path();
    copy_dir_all(&fixture_root().join("benchmark"), &root.join("benchmark"));
    let recordings = aiperf_test_support::workspace_root()
        .join("crates/workloads/tests/fixtures/recorded_agent_replay/recordings");
    fs::create_dir_all(root.join("recordings")).expect("create staged recordings directory");
    const PINCH_TASKS: [(&str, &str); 2] = [
        ("task_k8s_debugging", "coverage-balance"),
        ("task_skill_search", "typical-2"),
    ];
    for (task_id, _) in PINCH_TASKS {
        let name = format!("pinchbench-openclaw-{task_id}-recording.json.zst");
        fs::copy(recordings.join(&name), root.join("recordings").join(&name))
            .expect("stage pinch recording");
    }
    // Native replay-manifest schema (RecordedAgentReplayManifest): strict
    // ReplayDefaults (mirroring the canonical fixture's values) and an
    // ExpectedCorpusShape that discovery recomputes from the recordings and
    // compares exactly. The aggregate below is the recomputed two-task pinch
    // shape (the loader reports any mismatch with the expected values, so
    // these are loader-verified, not transcribed — and recording drift fails
    // this test at load time). The canonical fixture's own totals cover its
    // other tasks as well and cannot be reused here.
    let tasks: Vec<Value> = PINCH_TASKS
        .iter()
        .map(|(task_id, primary_role)| {
            json!({
                "family": "pinchbench-openclaw",
                "adapter": "pinchbench",
                "task_id": task_id,
                "recording": format!("recordings/pinchbench-openclaw-{task_id}-recording.json.zst"),
                "primary_role": primary_role,
            })
        })
        .collect();
    let manifest = json!({
        "name": "recorded-agent-pinch-staging-test",
        "mode": "replay",
        "defaults": {
            "config": "mixed",
            "step_limit": 150,
            "cost_limit": 0,
            "environment_class": "mixed",
            "docker_network": "none",
            "per_inference_timeout": 300,
            "fallback_max_output_tokens": 32768,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0,
            "stream_for_timing": true,
            "raw_openai_stream_for_replay_timing": true,
            "replay_max_tokens_from_recording": true,
            "replay_max_tokens_margin": 0,
            "extra_request_body": {},
            "cross_run_cache_isolation": true,
            "warmup": true,
            "measurement_scope": "agent_run_only"
        },
        "aggregate": {
            "total_isl": 73327,
            "isl_delta": 15998,
            "peak_isl": 8529,
            "total_osl": 1983,
            "model_calls": 10,
            "tool_calls": 12,
            "tool_duration_ms": 990.208274,
            "max_tool_call_duration_ms": 111.019154,
            "timed_out_tool_calls": 0
        },
        "tasks": tasks,
        "attribution": {
            "pinchbench": "Derived from PinchBench tasks and recordings; see benchmark/pinchbench/ATTRIBUTION.md."
        }
    });
    fs::write(
        root.join("canonical_manifest.json"),
        serde_json::to_vec_pretty(&manifest).expect("manifest serializes"),
    )
    .expect("write staged canonical manifest");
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
    .expect("fixture input is valid JSON");
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let prepared = runtime
        .block_on(
            BuiltinRunnerGraphInputAdapterResolver::new().load_for_endpoint_with_policy(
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
            ),
        )
        .expect("canonical tool-enabled corpus stages its Pinch workspaces");

    let expected = BTreeMap::from([
        (
            "task_k8s_debugging".to_owned(),
            BTreeMap::from([(
                "deployment.yml".to_owned(),
                "1d84cbe9b593764bd2c3d016dd3e36f3bf8104c176d6d3e0057df63e9b2542b1".to_owned(),
            )]),
        ),
        (
            "task_skill_search".to_owned(),
            BTreeMap::from([
                (
                    "config/database.yml".to_owned(),
                    "dcd52afa01537cb04a4e6712ed8e2c0fdb17001e748ef39ad233711c8b0a0826".to_owned(),
                ),
                (
                    "config/settings.json".to_owned(),
                    "35be59c2afae20d123317de64bd0b42dd8c1ef1654388a42a9aa8ce4bca0a094".to_owned(),
                ),
            ]),
        ),
    ]);

    let mut staged = BTreeMap::new();
    for program in &prepared.bundle.programs {
        let replay = program.replay.as_ref().expect("recorded replay metadata");
        if replay.identity.adapter != "pinchbench" {
            continue;
        }
        let environment = ResolvedTraceEnvironment::from_spec(
            program
                .environment
                .as_ref()
                .expect("tool-enabled trace has an environment"),
        )
        .expect("transport environment resolves");
        assert_eq!(environment.platform.as_deref(), Some("linux/amd64"));
        let files = environment
            .workspace
            .files
            .iter()
            .map(|file| {
                let node = prepared
                    .bundle
                    .segments
                    .required_node(file.content)
                    .expect("stored raw node");
                let ContentMetadata::Raw = node.metadata else {
                    panic!("workspace content must be raw bytes")
                };
                let wire_owner = prepared
                    .bundle
                    .segments
                    .shared(
                        prepared
                            .bundle
                            .segments
                            .view(file.content)
                            .expect("raw view"),
                    )
                    .expect("sealed raw bytes");
                let wire = &wire_owner;
                (file.destination.clone(), sha256(wire.as_ref()))
            })
            .collect::<BTreeMap<_, _>>();
        staged.insert(replay.identity.task_id.clone(), files);
    }

    assert_eq!(staged.len(), 2);
    for (task_id, expected_files) in expected {
        let actual = staged
            .get(&task_id)
            .unwrap_or_else(|| panic!("missing staged task {task_id}"));
        assert_eq!(actual, &expected_files, "staged workspace drift: {task_id}");
    }
}
