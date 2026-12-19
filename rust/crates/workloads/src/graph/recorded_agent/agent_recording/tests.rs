// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for strict recorded-agent input discovery.

use std::fs;
#[cfg(any(unix, windows))]
use std::io::Read;
use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::json;
use tempfile::TempDir;
use zip::write::SimpleFileOptions;

use super::contract::{
    RecordedActionEncoding, RecordedActionEvidence, RecordedActionEvidenceSet,
    RecordedEnvironmentHint, RecordedLiveResponseSemantics, RecordedReplayCapability,
    RecordedRequestSemantics, RecordedResponseSemantics,
};
#[cfg(unix)]
use super::discovery::is_nofollow_symlink_errno;
#[cfg(any(unix, windows))]
use super::discovery::read_auto_source_staged_from_reader;
use super::discovery::{
    AcquisitionLimits, decode_recording_bytes_with_limit,
    discover_recorded_agent_input_auto_with_limits, discover_recorded_agent_input_with_limits,
};
use super::hermes::discover_hermes_request_replay_input_with_limits;
use super::{
    CanonicalReplayFixture, RecordedAgentInputSource, classify_recorded_agent_input,
    discover_hermes_request_replay_input, discover_recorded_agent_input,
    discover_recorded_agent_input_auto,
};

/// Borrow the tool node of one recorded-agent graph node.
///
/// Recorded-agent lowering emits only `Llm` and `Tool` nodes: the request-free
/// `NoRequest` gate is synthesized solely by the dag_jsonl orchestrator spine,
/// which this loader never produces, so it reads as absent here.
fn as_recorded_tool(
    node: &aiperf_core::model::graph::model::ExecutableGraphNode,
) -> Option<&aiperf_core::model::graph::model::ToolNode> {
    match node {
        aiperf_core::model::graph::model::ExecutableGraphNode::Tool(tool) => Some(tool),
        aiperf_core::model::graph::model::ExecutableGraphNode::Llm(_)
        | aiperf_core::model::graph::model::ExecutableGraphNode::NoRequest(_) => None,
    }
}

fn root() -> TempDir {
    tempfile::tempdir().unwrap()
}

fn recording(
    trace_id: &str,
    image: Option<&str>,
    command_error: Option<&str>,
) -> serde_json::Value {
    let error = command_error.map(|kind| json!({"type": kind, "message": "terminal"}));
    json!({
        "format": "mini-swe-agent-recording-1.0",
        "metadata": {
            "instance_id": trace_id,
            "docker_image": image,
            "instance": {"instance_id": "fallback", "image_name": "nested-image"}
        },
        "events": [
            {
                "id": 1,
                "type": "model_call",
                "timestamp": 1.0,
                "duration_ns": 10,
                "provider_request": {"messages": [{"role": "user", "content": "one"}]},
                "response_message": {"role": "assistant", "content": "one", "extra": {"response": {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}}}
            },
            {
                "id": 2,
                "type": "model_call",
                "timestamp": 2.0,
                "duration_ns": 11,
                "provider_request": {"messages": [{"role": "user", "content": "two"}]},
                "response_message": {
                    "role": "assistant", "content": "two",
                    "tool_calls": [{
                        "id": "call_true", "type": "function",
                        "function": {"name": "bash", "arguments": "{\"command\":\"true\"}"}
                    }],
                    "extra": {
                        "actions": [{"command": "true", "tool_call_id": "call_true"}],
                        "response": {"usage": {"prompt_tokens": 5, "completion_tokens": 4}}
                    }
                }
            },
            {
                "id": 3,
                "type": "tool_call",
                "timestamp": 3.0,
                "duration_ns": 4_000_000,
                "action": {"command": "true", "tool_call_id": "call_true"},
                "error": error
            }
        ]
    })
}

fn write_json(path: &Path, value: &serde_json::Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

fn write_gzip(path: &Path, value: &serde_json::Value) {
    let mut encoder = GzEncoder::new(fs::File::create(path).unwrap(), Compression::default());
    encoder
        .write_all(&serde_json::to_vec(value).unwrap())
        .unwrap();
    encoder.finish().unwrap();
}

fn append_gzip_bytes(path: &Path, bytes: &[u8]) {
    let file = fs::OpenOptions::new().append(true).open(path).unwrap();
    let mut encoder = GzEncoder::new(file, Compression::none());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap();
}

fn write_zstd(path: &Path, value: &serde_json::Value) {
    let bytes =
        zstd::stream::encode_all(serde_json::to_vec(value).unwrap().as_slice(), 19).unwrap();
    fs::write(path, bytes).unwrap();
}

/// Two concatenated zstd frames, matching a `zstd --single-thread` append.
fn write_concatenated_zstd_frames(path: &Path, value: &serde_json::Value) {
    let bytes = serde_json::to_vec(value).unwrap();
    let (head, tail) = bytes.split_at(bytes.len() / 2);
    let mut out = zstd::stream::encode_all(head, 19).unwrap();
    out.extend(zstd::stream::encode_all(tail, 19).unwrap());
    fs::write(path, out).unwrap();
}

fn hermes_trace() -> serde_json::Value {
    json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": "sanitized-task",
        "trial": 1,
        "tools": [{"type": "function", "function": {"name": "unused"}}],
        "turns": [
            {
                "prompt_tokens": 3,
                "uncached_prompt_tokens": 3,
                "completion_tokens": 4,
                "input_messages": [{"role": "system", "content": "sanitized system"}],
                "output_message": {"role": "assistant", "content": "prior continuation"},
                "prefill_s": 0.125,
                "decode_s": 0.25
            },
            {
                "prompt_tokens": 5,
                "uncached_prompt_tokens": 2,
                "completion_tokens": 7,
                "input_messages": [{"role": "user", "content": "sanitized request"}],
                "output_message": {"role": "assistant", "content": "final continuation"},
                "prefill_s": 0.5,
                "decode_s": 1.0
            }
        ],
        "totals": {
            "prompt_tokens_peak": 5,
            "uncached_prompt_tokens": 5,
            "completion_tokens": 11,
            "prefill_s": 0.625,
            "decode_s": 1.25,
            "total_s": 1.875
        }
    })
}

fn exo_recording() -> serde_json::Value {
    let tools = json!([{"type": "function", "function": {"name": "unused"}}]);
    let request_messages = json!([{"role": "system", "content": "sanitized system"}]);
    json!({
        "format": "mini-swe-agent-recording-1.0",
        "mini_version": "sanitized-version",
        "task": "sanitized task",
        "metadata": {
            "instance_id": "sanitized-harness:sanitized-task:trial-1",
            "model_name": "sanitized-model",
            "benchmark": "EXO-hermes-sanity-checks",
            "source": {
                "project": "EXO",
                "format": "hermes-v2026.5.16-trace",
                "path": "source.json",
                "config": "sanitized-config",
                "hardware": "sanitized-hardware",
                "engine": "sanitized-engine",
                "speculative": null,
                "harness": "sanitized-harness",
                "task_id": "sanitized-task",
                "trial": 1,
                "score": null,
                "totals": {
                    "prompt_tokens_peak": 3,
                    "uncached_prompt_tokens": 3,
                    "completion_tokens": 4,
                    "prefill_s": 0.125,
                    "decode_s": 0.25,
                    "total_s": 0.375
                }
            },
            "conversion": {
                "suite": "EXO Hermes Sanity Checks",
                "mode": "inference_only",
                "history_reconstruction": "concatenated Hermes input_messages deltas",
                "recorded_tools_in_provider_request": true,
                "tool_execution_events": 0,
                "absolute_timestamps_available": false,
                "sampling_parameters_available": false
            },
            "tools": tools
        },
        "summary": {
            "started_at": 0.0,
            "finished_at": 0.375,
            "total_duration_ns": 375000000,
            "total_duration_ms": 375.0,
            "model_calls": 1,
            "tool_calls": 0,
            "model_duration_ns": 375000000,
            "model_duration_ms": 375.0,
            "tool_duration_ns": 0,
            "tool_duration_ms": 0.0,
            "model_time_fraction": 1.0,
            "tool_time_fraction": 0.0
        },
        "events": [{
            "id": 0,
            "type": "model_call",
            "timestamp": 0.0,
            "step": 0,
            "duration_ns": 375000000,
            "duration_ms": 375.0,
            "request_messages": request_messages,
            "provider_request": {
                "model": "sanitized-model",
                "messages": request_messages,
                "stream": true,
                "tools": tools,
                "tool_choice": "auto"
            },
            "response_message": {
                "role": "assistant",
                "content": "sanitized response",
                "extra": {
                    "actions": [],
                    "cost": 0.0,
                    "response": {"usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7
                    }},
                    "timing": {
                        "source": "EXO-hermes-sanity-checks",
                        "ttft_duration_ms": 125.0,
                        "generation_duration_ms": 250.0,
                        "stream_total_duration_ms": 375.0,
                        "recorded_prompt_tokens": 3,
                        "recorded_uncached_prompt_tokens": 3,
                        "recorded_completion_tokens": 4,
                        "streamed": true
                    }
                }
            },
            "actions": [],
            "cost": 0.0
        }],
        "trajectory": {"messages": [
            {"role": "system", "content": "sanitized system"},
            {"role": "assistant", "content": "sanitized response"}
        ]}
    })
}

fn exo_manifest(recording: &str, compression: &str) -> serde_json::Value {
    json!({
        "format": "EXO-hermes-sanity-checks-conversion-1.0",
        "source": "sanitized-source",
        "output_compression": compression,
        "scanned": 1,
        "converted": 1,
        "filters": {
            "config": null,
            "harness": null,
            "task_id": null,
            "trial": null,
            "limit": null
        },
        "recordings": [{
            "recording": recording,
            "source": "source.json",
            "config": "sanitized-config",
            "hardware": "sanitized-hardware",
            "engine": "sanitized-engine",
            "speculative": null,
            "harness": "sanitized-harness",
            "task_id": "sanitized-task",
            "trial": 1,
            "score": null,
            "model_calls": 1,
            "prompt_tokens_peak": 3,
            "completion_tokens": 4,
            "recorded_total_s": 0.375
        }]
    })
}

fn write_zip(path: &Path, entries: &[(&str, serde_json::Value)]) {
    let file = fs::File::create(path).unwrap();
    let mut archive = zip::ZipWriter::new(file);
    for (name, value) in entries {
        archive
            .start_file(*name, SimpleFileOptions::default())
            .unwrap();
        archive
            .write_all(&serde_json::to_vec(value).unwrap())
            .unwrap();
    }
    archive.finish().unwrap();
}

#[test]
fn hermes_import_reconstructs_incremental_request_history() {
    let root = root();
    let source = root.path().join("trace.json");
    write_json(&source, &hermes_trace());

    let corpus = discover_hermes_request_replay_input(None, &source)
        .expect("sanitized Hermès trace is accepted");

    assert_eq!(corpus.calls.len(), 2);
    assert_eq!(
        corpus.calls[1].messages,
        vec![
            json!({"role": "system", "content": "sanitized system"}),
            json!({"role": "user", "content": "sanitized request"}),
        ]
    );
    assert_eq!(corpus.calls[1].recorded_completion_tokens, 7);
    assert!(corpus.calls.iter().all(|call| call.request_only));
    assert_eq!(corpus.source_digests.len(), 1);
    assert_eq!(
        corpus.source_digests[0].blake3,
        blake3::hash(&fs::read(source).unwrap())
            .to_hex()
            .to_string()
    );
}

/// A request-only corpus lowers to one single-node graph trace per call that
/// carries the verbatim recorded history, the recorded completion count as its
/// cap, the `request-replay:{trace}:{call}` wire identity and the global call
/// index, and never sends tool schemas.
#[test]
fn hermes_corpus_lowers_to_one_request_replay_trace_per_call() {
    use aiperf_core::model::graph::model::ExecutableGraphNode;
    use aiperf_core::segment_store::LayeredSegmentBuilder;

    let root = root();
    let source = root.path().join("trace.json");
    write_json(&source, &hermes_trace());
    let corpus = discover_hermes_request_replay_input(None, &source).unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let bundle = super::lower_hermes_request_replay_corpus(&corpus, true, &mut store)
        .expect("a request-only corpus lowers to graph");

    assert!(bundle.is_request_replay());
    assert_eq!(bundle.metadata.format, "agent_recording");
    assert_eq!(bundle.programs.len(), corpus.calls.len());
    for (call_index, (program, call)) in bundle.programs.iter().zip(&corpus.calls).enumerate() {
        let identity = format!("request-replay:{}:{call_index}", call.trace_identity);
        assert_eq!(program.profiling.trace.id, identity);
        assert_eq!(program.profiling.graph.llm_node_count(), 1);
        let Some(ExecutableGraphNode::Llm(node)) = program.profiling.graph.nodes.get("llm_0")
        else {
            panic!("request-only trace lacks its single model call");
        };
        assert_eq!(
            node.max_tokens,
            Some(usize::try_from(call.recorded_completion_tokens).unwrap())
        );
        assert!(node.recorded_assistant_response.is_none());
        assert_eq!(node.metadata["turn_index"], json!(call_index));
        assert_eq!(
            node.metadata["artifact_conversation_id"],
            json!(call.trace_identity.as_ref())
        );
        assert_eq!(
            node.metadata[aiperf_core::model::graph::input::RECORD_CORRELATION_ID_METADATA],
            json!(identity)
        );
        let facts = &node.metadata[aiperf_core::model::graph::input::REQUEST_REPLAY_NODE_METADATA];
        assert_eq!(facts["call_index"], json!(call_index));
        assert_eq!(facts["messages"], json!(call.messages.as_ref()));
        assert_eq!(
            facts["recorded_response"],
            *call.source_provenance.output_message
        );
        assert_eq!(
            facts["source"]["corpus"]["source_format"],
            json!(corpus.source_format)
        );
        // An ordinary static trace, not a recorded-agent replay task.
        assert!(program.is_static_graph_program());
    }
}

/// A recorded call whose completion count is zero has no positive output cap
/// and is refused rather than sent uncapped.
#[test]
fn hermes_corpus_lowering_refuses_a_zero_completion_cap() {
    use aiperf_core::segment_store::LayeredSegmentBuilder;

    let root = root();
    let source = root.path().join("trace.json");
    write_json(&source, &hermes_trace());
    let mut corpus = discover_hermes_request_replay_input(None, &source).unwrap();
    corpus.calls[1].recorded_completion_tokens = 0;
    let Err(error) =
        super::lower_hermes_request_replay_corpus(&corpus, true, &mut LayeredSegmentBuilder::new())
    else {
        panic!("a zero completion count must be refused");
    };
    assert!(
        error
            .to_string()
            .contains("output cap must be positive at call 1"),
        "{error}"
    );
}

#[test]
fn hermes_import_orders_directory_and_zip_candidates_lexically() {
    let root = root();
    let directory = root.path().join("traces");
    fs::create_dir(&directory).unwrap();
    let mut later = hermes_trace();
    later["task_id"] = json!("later");
    let mut earlier = hermes_trace();
    earlier["task_id"] = json!("earlier");
    write_json(&directory.join("z.json"), &later);
    write_json(&directory.join("a.json"), &earlier);

    let directory_corpus =
        discover_hermes_request_replay_input(Some(root.path()), Path::new("traces")).unwrap();
    assert_eq!(
        directory_corpus.calls[0].trace_identity.as_ref(),
        "sanitized-harness:earlier:trial-1"
    );

    let archive = root.path().join("traces.zip");
    write_zip(&archive, &[("z.json", later), ("a.json", earlier)]);
    let zip_corpus = discover_hermes_request_replay_input(None, &archive).unwrap();
    assert_eq!(
        zip_corpus.calls[0].trace_identity.as_ref(),
        "sanitized-harness:earlier:trial-1"
    );
}

#[test]
fn hermes_import_validates_exact_exo_inventory_and_retains_all_source_digests() {
    let root = root();
    let converted = root.path().join("converted");
    let recordings = converted.join("recordings");
    fs::create_dir_all(&recordings).unwrap();
    write_gzip(&recordings.join("trace.json.gz"), &exo_recording());
    write_json(
        &converted.join("manifest.json"),
        &exo_manifest("recordings/trace.json.gz", "gzip"),
    );

    let corpus = discover_hermes_request_replay_input(
        Some(root.path()),
        Path::new("converted/manifest.json"),
    )
    .expect("the exact sanitized EXO conversion envelope is accepted");

    assert_eq!(corpus.calls.len(), 1);
    assert_eq!(corpus.calls[0].recorded_completion_tokens, 4);
    assert_eq!(corpus.source_digests.len(), 2);
    assert_eq!(
        corpus.exo_manifest_digest.as_deref(),
        Some(corpus.source_digests[0].blake3.as_str())
    );
    assert_eq!(
        corpus.source_digests[1].source_name,
        "recordings/trace.json.gz"
    );

    write_json(&recordings.join("plain.json"), &exo_recording());
    write_json(
        &converted.join("plain-manifest.json"),
        &exo_manifest("recordings/plain.json", "none"),
    );
    assert!(
        discover_hermes_request_replay_input(
            Some(root.path()),
            Path::new("converted/plain-manifest.json"),
        )
        .is_ok()
    );
}

#[test]
fn hermes_import_rejects_unsupported_and_mismatched_exo_contracts() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_gzip(&recordings.join("trace.json.gz"), &exo_recording());

    let mut unsupported = exo_manifest("recordings/trace.json.gz", "gzip");
    unsupported["format"] = json!("EXO-hermes-sanity-checks-conversion-2.0");
    write_json(&root.path().join("unsupported.json"), &unsupported);
    let error =
        discover_hermes_request_replay_input(Some(root.path()), Path::new("unsupported.json"))
            .expect_err("unsupported EXO versions are rejected");
    assert!(error.0.contains("unsupported EXO manifest format"));

    let mut mismatched = exo_manifest("recordings/trace.json.gz", "gzip");
    mismatched["recordings"][0]["completion_tokens"] = json!(5);
    write_json(&root.path().join("mismatched.json"), &mismatched);
    let error =
        discover_hermes_request_replay_input(Some(root.path()), Path::new("mismatched.json"))
            .expect_err("manifest facts must match the converted recording");
    assert!(error.0.contains("manifest inventory"));

    write_json(&recordings.join("plain.json.gz"), &exo_recording());
    write_json(
        &root.path().join("wrong-compression.json"),
        &exo_manifest("recordings/plain.json.gz", "gzip"),
    );
    let error = discover_hermes_request_replay_input(
        Some(root.path()),
        Path::new("wrong-compression.json"),
    )
    .expect_err("declared gzip compression must match the resolved bytes");
    assert!(error.0.contains("output_compression"));
}

#[test]
fn hermes_import_accepts_zstd_compressed_exo_recordings() {
    let root = root();
    let converted = root.path().join("converted");
    let recordings = converted.join("recordings");
    fs::create_dir_all(&recordings).unwrap();
    write_zstd(&recordings.join("trace.json.zst"), &exo_recording());
    write_json(
        &converted.join("manifest.json"),
        &exo_manifest("recordings/trace.json.zst", "zstd"),
    );

    let corpus = discover_hermes_request_replay_input(
        Some(root.path()),
        Path::new("converted/manifest.json"),
    )
    .expect("a zstd-compressed EXO recording is accepted");

    assert_eq!(corpus.calls.len(), 1);
    assert_eq!(corpus.calls[0].recorded_completion_tokens, 4);
    assert_eq!(
        corpus.source_digests[1].source_name,
        "recordings/trace.json.zst"
    );
}

#[test]
fn hermes_import_decodes_every_concatenated_zstd_frame() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_concatenated_zstd_frames(&recordings.join("trace.json.zst"), &exo_recording());
    write_json(
        &root.path().join("manifest.json"),
        &exo_manifest("recordings/trace.json.zst", "zstd"),
    );

    let corpus =
        discover_hermes_request_replay_input(Some(root.path()), Path::new("manifest.json"))
            .expect("every zstd frame is decoded, not only the first");

    assert_eq!(corpus.calls.len(), 1);
}

#[test]
fn exo_compression_suffix_and_magic_must_agree() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_zstd(&recordings.join("trace.json.zst"), &exo_recording());

    write_json(
        &root.path().join("wrong-suffix.json"),
        &exo_manifest("recordings/trace.json", "zstd"),
    );
    let error =
        discover_hermes_request_replay_input(Some(root.path()), Path::new("wrong-suffix.json"))
            .expect_err("a recording suffix must agree with output_compression");
    assert!(error.0.contains("output_compression"));

    write_zstd(&recordings.join("plain.json"), &exo_recording());
    write_json(
        &root.path().join("undeclared-zstd.json"),
        &exo_manifest("recordings/plain.json", "none"),
    );
    let error =
        discover_hermes_request_replay_input(Some(root.path()), Path::new("undeclared-zstd.json"))
            .expect_err("the sniffed encoding must agree with output_compression");
    assert!(error.0.contains("output_compression"));
}

#[test]
fn zstd_recording_decode_is_bounded_and_rejects_lfs_pointers() {
    let path = Path::new("recording.json.zst");
    let payload = serde_json::to_vec(&exo_recording()).unwrap();
    let encoded = zstd::stream::encode_all(payload.as_slice(), 19).unwrap();

    let decoded = decode_recording_bytes_with_limit(path, encoded.clone(), payload.len())
        .expect("a zstd recording within the limit decodes");
    assert_eq!(decoded, payload);

    let error = decode_recording_bytes_with_limit(path, encoded, payload.len() - 1)
        .expect_err("a zstd recording past the limit is rejected");
    assert!(error.0.contains("exceeds decompressed size limit"));

    let pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n";
    let error = decode_recording_bytes_with_limit(path, pointer.to_vec(), 4096)
        .expect_err("an unmaterialized LFS pointer is rejected");
    assert!(error.0.contains("Git LFS pointer"));
}

#[test]
fn zstd_recording_decode_reserves_the_declared_output_size() {
    let path = Path::new("recording.json.zst");
    // Incompressible bytes, so the frame's declared output size is close to its
    // compressed size and the reservation is not clamped. A length that is not a
    // power of two makes a geometrically grown vector end with visibly more
    // capacity than the content needs.
    let payload_len = 5_000_usize;
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let payload: Vec<u8> = (0..payload_len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u8
        })
        .collect();

    // The one-shot encoder writes the frame's content size, which is what the
    // decoder reserves from.
    let encoded = zstd::bulk::compress(payload.as_slice(), 19).unwrap();
    let decoded = decode_recording_bytes_with_limit(path, encoded, payload.len())
        .expect("a zstd recording within the limit decodes");
    assert_eq!(decoded, payload);
    assert!(
        decoded.capacity() <= payload.len() + 32,
        "the decoder must reserve the frame's declared output size, not regrow from empty: \
         capacity {} for {} bytes",
        decoded.capacity(),
        payload.len()
    );
}

#[test]
fn hermes_import_rejects_unsupported_structures_and_all_normalization_limits() {
    let root = root();
    write_json(&root.path().join("unsupported.json"), &json!({"turns": []}));
    assert!(
        discover_hermes_request_replay_input(Some(root.path()), Path::new("unsupported.json"))
            .is_err()
    );

    write_json(&root.path().join("trace.json"), &hermes_trace());
    for limits in [
        AcquisitionLimits {
            max_normalized_calls: 1,
            ..AcquisitionLimits::default()
        },
        AcquisitionLimits {
            max_normalized_messages: 1,
            ..AcquisitionLimits::default()
        },
        AcquisitionLimits {
            max_normalized_bytes: 1,
            ..AcquisitionLimits::default()
        },
    ] {
        let error = discover_hermes_request_replay_input_with_limits(
            Some(root.path()),
            Path::new("trace.json"),
            limits,
        )
        .expect_err("each normalized-output limit is enforced");
        assert!(error.0.contains("normalized output"));
    }
}

#[test]
fn hermes_import_enforces_each_exo_source_decompression_and_count_limit() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    let recording_path = recordings.join("trace.json.gz");
    let mut recording = exo_recording();
    let sanitized_padding = (0..10_000)
        .map(|index| format!("{index:05x}"))
        .collect::<String>();
    recording["events"][0]["response_message"]["content"] = json!(sanitized_padding.clone());
    recording["trajectory"]["messages"][1]["content"] = json!(sanitized_padding);
    write_gzip(&recording_path, &recording);
    let manifest = exo_manifest("recordings/trace.json.gz", "gzip");
    let manifest_path = root.path().join("manifest.json");
    write_json(&manifest_path, &manifest);
    let manifest_len = usize::try_from(fs::metadata(&manifest_path).unwrap().len()).unwrap();
    let recording_len = usize::try_from(fs::metadata(&recording_path).unwrap().len()).unwrap();
    let decompressed_len = serde_json::to_vec(&recording).unwrap().len();
    assert!(recording_len > manifest_len);

    let cases = [
        (
            AcquisitionLimits {
                max_manifest_source_bytes: manifest_len - 1,
                ..AcquisitionLimits::default()
            },
            "EXO manifest exceeds acquisition size limit",
        ),
        (
            AcquisitionLimits {
                max_recording_source_bytes: recording_len - 1,
                ..AcquisitionLimits::default()
            },
            "source exceeds acquisition size limit",
        ),
        (
            AcquisitionLimits {
                max_recording_decompressed_bytes: decompressed_len - 1,
                ..AcquisitionLimits::default()
            },
            "exceeds decompressed size limit",
        ),
        (
            AcquisitionLimits {
                max_corpus_recordings: 0,
                ..AcquisitionLimits::default()
            },
            "recording count limit",
        ),
        (
            AcquisitionLimits {
                max_corpus_source_bytes: recording_len - 1,
                ..AcquisitionLimits::default()
            },
            "aggregate acquisition size limit for source bytes",
        ),
        (
            AcquisitionLimits {
                max_corpus_decompressed_bytes: decompressed_len - 1,
                ..AcquisitionLimits::default()
            },
            "exceeds decompressed size limit",
        ),
    ];
    for (limits, expected) in cases {
        let error = discover_hermes_request_replay_input_with_limits(
            Some(root.path()),
            Path::new("manifest.json"),
            limits,
        )
        .expect_err("each configured EXO acquisition limit must reject its fixture");
        assert!(error.0.contains(expected), "unexpected error: {error}");
    }
}

#[cfg(unix)]
#[test]
fn hermes_import_rejects_symlink_and_special_sources_without_following() {
    use std::os::unix::fs::symlink;

    let root = root();
    write_json(&root.path().join("target.json"), &hermes_trace());
    symlink("target.json", root.path().join("link.json")).unwrap();
    assert!(
        discover_hermes_request_replay_input(Some(root.path()), Path::new("link.json")).is_err()
    );

    let fifo = root.path().join("special.json");
    let fifo_name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: the CString is NUL-terminated and names a path in the test's temporary directory.
    assert_eq!(unsafe { libc::mkfifo(fifo_name.as_ptr(), 0o600) }, 0);
    assert!(
        discover_hermes_request_replay_input(Some(root.path()), Path::new("special.json")).is_err()
    );
}

#[cfg(unix)]
#[test]
fn hermes_exo_recording_resolution_rejects_symlinks() {
    use std::os::unix::fs::symlink;

    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_gzip(&root.path().join("target.json.gz"), &exo_recording());
    symlink("../target.json.gz", recordings.join("trace.json.gz")).unwrap();
    write_json(
        &root.path().join("manifest.json"),
        &exo_manifest("recordings/trace.json.gz", "gzip"),
    );

    assert!(
        discover_hermes_request_replay_input(Some(root.path()), Path::new("manifest.json"))
            .is_err()
    );
}

#[cfg(unix)]
#[test]
fn hermes_directory_traversal_has_global_entry_and_depth_limits() {
    let root = root();
    let directory = root.path().join("traces");
    fs::create_dir(&directory).unwrap();
    write_json(&directory.join("trace.json"), &hermes_trace());
    fs::write(directory.join("ignored.txt"), b"sanitized").unwrap();
    let error = discover_hermes_request_replay_input_with_limits(
        Some(root.path()),
        Path::new("traces"),
        AcquisitionLimits {
            max_directory_entries: 1,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("the directory entry limit is global across all entry types");
    assert!(error.0.contains("global entry limit"));

    let nested = directory.join("nested");
    fs::create_dir(&nested).unwrap();
    let error = discover_hermes_request_replay_input_with_limits(
        Some(root.path()),
        Path::new("traces"),
        AcquisitionLimits {
            max_directory_depth: 0,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("directory traversal has an explicit depth limit");
    assert!(error.0.contains("depth limit"));
}

#[test]
fn hermes_import_rejects_unsafe_zip_paths_and_duplicate_entries() {
    let root = root();
    let trace = hermes_trace();
    let traversal = root.path().join("traversal.zip");
    write_zip(&traversal, &[("../trace.json", trace.clone())]);
    assert!(discover_hermes_request_replay_input(None, &traversal).is_err());

    let duplicate = root.path().join("duplicate.zip");
    write_zip(
        &duplicate,
        &[("trace.json", trace.clone()), ("trace.json/", trace)],
    );
    assert!(discover_hermes_request_replay_input(None, &duplicate).is_err());
}

#[test]
fn request_only_trace_stays_request_only_when_tool_execution_is_enabled() {
    let root = root();
    let mut source = recording("request-only", Some("source-image:latest"), None);
    source["events"].as_array_mut().unwrap().truncate(1);
    write_json(&root.path().join("request-only.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("request-only.json")),
    )
    .expect("request-only recording remains a valid inference replay");
    let trace = &corpus.traces[0];

    assert_eq!(
        trace.contract.capability,
        RecordedReplayCapability::RequestOnly
    );
    assert_eq!(
        trace.contract.semantics.request,
        RecordedRequestSemantics::ReplayRecorded
    );
    assert_eq!(
        trace.contract.semantics.response,
        RecordedResponseSemantics::SubstituteRecorded
    );
    assert_eq!(
        trace.contract.semantics.live_response,
        RecordedLiveResponseSemantics::ObservationOnly
    );
    assert_eq!(
        trace.contract.environment_hint,
        Some(RecordedEnvironmentHint::ContainerImage(
            "source-image:latest".into()
        ))
    );

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("request-only replay lowers with a run-wide execute-tools request");
    let program = &bundle.programs[0];

    assert!(
        program.profiling.graph.nodes.values().all(|node| !matches!(
            node,
            aiperf_core::model::graph::model::ExecutableGraphNode::Tool(_)
        )),
        "a request-only trace must never acquire executable tool nodes"
    );
    assert!(
        program.environment.is_none(),
        "a discovered environment hint is not execution authority"
    );
    assert_eq!(
        program.replay.as_ref().unwrap().comparability_annotations,
        std::collections::BTreeMap::from([
            (
                "recorded_environment_hint".into(),
                json!("source-image:latest")
            ),
            ("recorded_live_response".into(), json!("observation_only")),
            ("recorded_replay_capability".into(), json!("request_only")),
            ("recorded_request".into(), json!("replay_recorded")),
            ("recorded_response".into(), json!("substitute_recorded")),
        ])
    );
}

#[test]
fn formatless_command_actions_supply_executable_replay_evidence() {
    let root = root();
    let mut source = recording("command-actions", None, None);
    source.as_object_mut().unwrap().remove("format");
    source["metadata"]["instance"] = json!({});
    source["events"][1]["response_message"]["extra"]["actions"] =
        json!([{"command": "echo authoritative"}]);
    source["events"][1]["response_message"]["tool_calls"] = json!("ignored malformed wire");
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("command-actions.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("command-actions.json")),
    )
    .expect("formatless OpenLAB command actions are accepted");
    let trace = &corpus.traces[0];

    assert_eq!(
        trace.contract.capability,
        RecordedReplayCapability::ExecutableRecordedActions {
            encoding: RecordedActionEncoding::ShellCommandV1,
            evidence: RecordedActionEvidenceSet::from(RecordedActionEvidence::ExtraActions),
        }
    );

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("evidenced command actions lower into executable replay");
    let program = &bundle.programs[0];
    let tool = program
        .profiling
        .graph
        .nodes
        .values()
        .find_map(as_recorded_tool)
        .expect("one evidenced tool node");

    assert_eq!(tool.commands, ["echo authoritative"]);
    assert_eq!(
        program.replay.as_ref().unwrap().comparability_annotations,
        std::collections::BTreeMap::from([
            ("recorded_action_encoding".into(), json!("shell_command_v1")),
            ("recorded_action_evidence".into(), json!(["extra_actions"])),
            ("recorded_live_response".into(), json!("observation_only")),
            (
                "recorded_replay_capability".into(),
                json!("executable_recorded_actions")
            ),
            ("recorded_request".into(), json!("replay_recorded")),
            ("recorded_response".into(), json!("substitute_recorded")),
        ])
    );
}

#[test]
fn source_classification_uses_content_instead_of_the_manifest_basename() {
    let root = root();
    let recording_path = root.path().join("manifest.json");
    write_json(
        &recording_path,
        &recording("recording-named-manifest", None, None),
    );
    let replay_manifest_path = root.path().join("selected-suite.json");
    write_json(
        &replay_manifest_path,
        &json!({
            "name": "suite", "mode": "replay", "defaults": defaults(),
            "aggregate": shape(), "attribution": {"source": "test"}, "tasks": []
        }),
    );
    let formatless_path = root.path().join("formatless.json");
    let mut formatless = recording("formatless", None, None);
    formatless.as_object_mut().unwrap().remove("format");
    write_json(&formatless_path, &formatless);
    let opaque_format_path = root.path().join("opaque-format.json");
    let mut opaque_format = recording("opaque-format", None, None);
    opaque_format["format"] = json!({"writer": "external", "version": 42});
    write_json(&opaque_format_path, &opaque_format);

    assert_eq!(
        classify_recorded_agent_input(None, &recording_path).unwrap(),
        RecordedAgentInputSource::Recording(recording_path)
    );
    assert_eq!(
        classify_recorded_agent_input(None, &replay_manifest_path).unwrap(),
        RecordedAgentInputSource::Manifest(replay_manifest_path)
    );
    assert_eq!(
        classify_recorded_agent_input(None, &formatless_path).unwrap(),
        RecordedAgentInputSource::Recording(formatless_path)
    );
    assert_eq!(
        classify_recorded_agent_input(None, &opaque_format_path).unwrap(),
        RecordedAgentInputSource::Recording(opaque_format_path)
    );
}

#[cfg(unix)]
#[test]
fn source_classification_rejects_a_final_component_symlink() {
    let root = root();
    let actual = root.path().join("actual.json");
    write_json(&actual, &recording("actual", None, None));
    let linked = root.path().join("linked.json");
    std::os::unix::fs::symlink(&actual, &linked).unwrap();

    let error = classify_recorded_agent_input(None, &linked)
        .expect_err("content classification must acquire through a no-follow descriptor");

    assert!(error.0.contains("symlink"), "{}", error.0);
}

#[test]
fn manifest_rejects_root_escape_and_duplicate_task_identity() {
    let root = root();
    write_json(
        &root.path().join("inside.json"),
        &recording("inside", None, None),
    );
    let manifest = json!({
        "name": "test", "mode": "replay", "defaults": defaults(), "aggregate": shape(),
        "attribution": {"source": "test"},
        "tasks": [
            task("one", "../escape.json"),
            task("one", "inside.json")
        ]
    });
    write_json(&root.path().join("manifest.json"), &manifest);

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
    )
    .unwrap_err();

    assert!(error.to_string().contains("replay_root"));
}

#[test]
fn manifest_rejects_duplicate_task_identity() {
    let root = root();
    write_json(
        &root.path().join("inside.json"),
        &recording("inside", None, None),
    );
    let manifest = json!({
        "name": "test", "mode": "replay", "defaults": defaults(), "aggregate": shape(),
        "attribution": {"source": "test"},
        "tasks": [task("one", "inside.json"), task("one", "inside.json")]
    });
    write_json(&root.path().join("manifest.json"), &manifest);

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
    )
    .unwrap_err();

    assert!(error.to_string().contains("duplicate replay task identity"));
}

#[test]
fn manifest_rejects_live_trial_mode() {
    let root = root();
    write_json(
        &root.path().join("recording.json"),
        &recording("recorded-trace", None, None),
    );
    let manifest = json!({
        "name": "test", "mode": "recording_seed", "defaults": defaults(), "aggregate": shape(),
        "attribution": {"source": "test"},
        "tasks": [task("one", "recording.json")]
    });
    write_json(&root.path().join("manifest.json"), &manifest);

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
    )
    .expect_err("recorded-agent manifests accept only replay mode");

    assert!(error.to_string().contains("mode replay"));
}

#[test]
fn structural_suite_manifest_selects_root_relative_recordings_in_source_order() {
    let root = root();
    let manifest_path = root.path().join("suites/default/manifest.json");
    fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
    let pinch_path = root.path().join("recordings/pinch.json");
    fs::create_dir_all(pinch_path.parent().unwrap()).unwrap();
    write_json(&pinch_path, &recording("pinch-trace", None, None));
    let swe_path = root.path().join("recordings/swe.json.gz");
    let mut responses_wire = recording("swe-trace", None, None);
    responses_wire["events"][1]["response_message"] = json!({
        "role": "assistant",
        "output": [{
            "type": "function_call", "call_id": "responses-call",
            "name": "bash", "arguments": "{\"command\":\"true\"}"
        }],
        "extra": {"response": {"usage": {"prompt_tokens": 5, "completion_tokens": 4}}}
    });
    responses_wire["events"][2]["action"] =
        json!({"command": "true", "tool_call_id": "responses-call"});
    write_gzip(&swe_path, &responses_wire);
    let manifest = json!({
        "name": "default", "mode": "replay",
        "recordings_root": "source-owned-and-not-authoritative",
        "defaults": {"source_only": true},
        "aggregate": {"source_only": true},
        "tasks": [
            {
                "adapter": "pinchbench", "family": "openclaw", "task_id": "pinch-one",
                "primary_role": "planner", "recording": "recordings/pinch.json"
            },
            {
                "adapter": "swebench", "family": "swe", "task_id": "swe-one",
                "recording": "recordings/swe.json.gz"
            }
        ]
    });
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
    fs::write(&manifest_path, &manifest_bytes).unwrap();

    let corpus = discover_recorded_agent_input_auto(
        Some(root.path()),
        Path::new("suites/default/manifest.json"),
    )
    .expect("an accepted external suite selects recordings through the strict source path");

    assert!(
        corpus.manifest.is_none(),
        "external defaults and aggregate are selection evidence, not native replay authority"
    );
    let expected_manifest_digest = blake3::hash(&manifest_bytes).to_hex().to_string();
    assert_eq!(
        corpus.manifest_digest.as_deref(),
        Some(expected_manifest_digest.as_str())
    );
    assert_eq!(
        corpus
            .traces
            .iter()
            .map(|trace| (
                trace.identity.as_ref().unwrap().adapter.as_str(),
                trace.identity.as_ref().unwrap().family.as_str(),
                trace.identity.as_ref().unwrap().task_id.as_str(),
                trace.identity.as_ref().unwrap().primary_role.as_deref(),
                trace.trace_id.as_str(),
            ))
            .collect::<Vec<_>>(),
        vec![
            (
                "pinchbench",
                "openclaw",
                "pinch-one",
                Some("planner"),
                "pinch-trace",
            ),
            ("swebench", "swe", "swe-one", None, "swe-trace"),
        ]
    );
    assert_eq!(
        corpus.traces[1].model_actions()[1]
            .iter()
            .map(|action| (action.command.as_str(), action.tool_call_id.as_deref()))
            .collect::<Vec<_>>(),
        vec![("true", Some("responses-call"))],
        "suite selection must retain arbitrary recorded event structure for normal normalization"
    );
    assert_eq!(
        corpus
            .recording_digests
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec!["pinchbench:pinch-one", "swebench:swe-one"]
    );
}

#[test]
fn full_external_suite_envelope_is_selected_before_native_manifest_validation() {
    let root = root();
    let mut source_recording = recording("audited-suite", None, None);
    for event in source_recording["events"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .take(2)
    {
        event["response_message"]["extra"]["response"]["usage"]
            .as_object_mut()
            .unwrap()
            .remove("completion_tokens");
    }
    write_json(&root.path().join("recording.json"), &source_recording);

    let mut source_defaults = defaults();
    source_defaults["fallback_max_output_tokens"] = json!(999);
    source_defaults["extra_request_body"] = json!({"source_owned": true});
    let mut source_aggregate = shape();
    source_aggregate["total_osl"] = json!(0);
    source_aggregate["total_isl"] = json!(999);
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "default", "mode": "replay",
            "recordings_root": "audited-source-owned-root",
            "defaults": source_defaults,
            "aggregate": source_aggregate,
            "attribution": {"source": "audited-external-suite"},
            "tasks": [task("audited-task", "recording.json")]
        }),
    );

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("manifest.json"))
        .expect("the closed external suite envelope is selection-only");

    assert!(
        corpus.manifest.is_none(),
        "external defaults and aggregate must never acquire native authority"
    );
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 17, false, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("selection-only external suites lower with the resolved runtime profile");
    let mut max_tokens = bundle.programs[0]
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| match node {
            aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) => node.max_tokens,
            aiperf_core::model::graph::model::ExecutableGraphNode::Tool(_)
            | aiperf_core::model::graph::model::ExecutableGraphNode::NoRequest(_) => None,
        })
        .collect::<Vec<_>>();
    max_tokens.sort_unstable();
    assert_eq!(max_tokens, vec![17, 17]);
}

#[test]
fn structural_suite_manifest_accepts_each_standalone_family_and_request_only_sources() {
    struct Case {
        name: &'static str,
        manifest: serde_json::Value,
        recordings: Vec<(&'static str, &'static str)>,
        identities: Vec<(&'static str, &'static str, &'static str)>,
    }

    let executable = |tasks| {
        json!({
            "mode": "replay", "recordings_root": "source-only",
            "defaults": {"source_only": true}, "tasks": tasks
        })
    };
    let request_only_defaults = json!({
        "per_inference_timeout": 1.0, "concurrency": 1, "warmup": true,
        "extra_request_body": {}, "cross_run_cache_isolation": true,
        "use_live_responses_in_later_prompts": false,
        "max_output_tokens_per_call": [16, 32],
        "normalization_target_tokens_per_call": [8, 24]
    });
    let cases = vec![
        Case {
            name: "swe",
            manifest: executable(json!([{
                "instance_id": "swe-task", "recording": "recordings/swe.json"
            }])),
            recordings: vec![("suites/swe/recordings/swe.json", "swe-trace")],
            identities: vec![("swebench", "swebench", "swe-task")],
        },
        Case {
            name: "pinchbench",
            manifest: executable(json!([{
                "task_id": "pinch-task", "capabilities": ["filesystem"],
                "recording": "recordings/pinch.json"
            }])),
            recordings: vec![("suites/pinchbench/recordings/pinch.json", "pinch-trace")],
            identities: vec![("pinchbench", "pinchbench", "pinch-task")],
        },
        Case {
            name: "creative",
            manifest: executable(json!([{
                "id": "creative-task", "task_file": "tasks/creative.md",
                "recording": "recordings/creative.json"
            }])),
            recordings: vec![("suites/creative/recordings/creative.json", "creative-trace")],
            identities: vec![("creative_comfyui", "creative_comfyui", "creative-task")],
        },
        Case {
            name: "securitycam",
            manifest: executable(json!([{
                "adapter": "record", "family": "securitycam", "task_id": "security-task",
                "task_file": "tasks/security.md", "recording": "recordings/security.json"
            }])),
            recordings: vec![("recordings/security.json", "security-trace")],
            identities: vec![("securitycam", "securitycam", "security-task")],
        },
        Case {
            name: "request-only",
            manifest: json!({
                "defaults": request_only_defaults,
                "tasks": [
                    {"instance_id": "synthetic-task", "recording": "recordings/synthetic.json"},
                    {"instance_id": "predictor-task", "recording": "recordings/predictor.json"}
                ]
            }),
            recordings: vec![
                (
                    "suites/request-only/recordings/synthetic.json",
                    "synthetic-trace",
                ),
                (
                    "suites/request-only/recordings/predictor.json",
                    "predictor-trace",
                ),
            ],
            identities: vec![
                ("synthetic", "synthetic", "synthetic-task"),
                ("synthetic", "synthetic", "predictor-task"),
            ],
        },
    ];

    let root = root();
    for case in cases {
        let manifest_path = format!("suites/{}/manifest.json", case.name);
        let absolute_manifest_path = root.path().join(&manifest_path);
        fs::create_dir_all(absolute_manifest_path.parent().unwrap()).unwrap();
        for (path, trace_id) in &case.recordings {
            let recording_path = root.path().join(path);
            fs::create_dir_all(recording_path.parent().unwrap()).unwrap();
            write_json(&recording_path, &recording(trace_id, None, None));
        }
        write_json(&absolute_manifest_path, &case.manifest);

        let corpus =
            discover_recorded_agent_input_auto(Some(root.path()), Path::new(&manifest_path))
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert!(corpus.manifest.is_none(), "{}", case.name);
        assert_eq!(
            corpus
                .traces
                .iter()
                .map(|trace| {
                    let identity = trace.identity.as_ref().unwrap();
                    (
                        identity.adapter.as_str(),
                        identity.family.as_str(),
                        identity.task_id.as_str(),
                    )
                })
                .collect::<Vec<_>>(),
            case.identities,
            "{}",
            case.name
        );
        let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
        let bundle = super::lowering::lower_recorded_agent_corpus(
            &corpus,
            &super::lowering::BuiltinReplayRequestProfileResolver::default(),
            &mut store,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(
            bundle.programs.len(),
            case.identities.len(),
            "{}",
            case.name
        );
    }
}

#[test]
fn structural_suite_manifest_rejects_mooncake_and_selection_overrides() {
    let root = root();
    let manifest_path = root.path().join("suite.json");
    write_json(
        &root.path().join("recording.json"),
        &recording("trace", None, None),
    );
    let suite = |task| {
        json!({
            "mode": "replay", "recordings_root": "source-only",
            "defaults": {}, "tasks": [task]
        })
    };

    write_json(
        &manifest_path,
        &suite(json!({
            "adapter": "mooncake", "family": "mooncake", "task_id": "unsupported",
            "recording": "recording.json"
        })),
    );
    let error = discover_recorded_agent_input_auto(Some(root.path()), Path::new("suite.json"))
        .expect_err("Mooncake is not an accepted suite family");
    assert!(error.0.contains("unsupported adapter \"mooncake\""));

    write_json(
        &manifest_path,
        &suite(json!({
            "adapter": "swebench", "family": "swe", "task_id": "override",
            "recording": "recording.json", "recording_base": "untrusted"
        })),
    );
    let error = discover_recorded_agent_input_auto(Some(root.path()), Path::new("suite.json"))
        .expect_err("suite path-base overrides must fail closed");
    assert!(error.0.contains("recording_base"));
}

#[test]
fn structural_suite_manifest_rejects_duplicate_selection_and_path_escape() {
    let root = root();
    write_json(
        &root.path().join("recording.json"),
        &recording("trace", None, None),
    );
    let manifest_path = root.path().join("suite.json");
    let suite = |tasks| {
        json!({
            "mode": "replay", "recordings_root": "source-only",
            "defaults": {}, "tasks": tasks
        })
    };

    write_json(
        &manifest_path,
        &suite(json!([
            {
                "adapter": "swebench", "family": "swe", "task_id": "duplicate",
                "recording": "recording.json"
            },
            {
                "adapter": "swebench", "family": "different", "task_id": "duplicate",
                "recording": "recording.json"
            }
        ])),
    );
    let error = discover_recorded_agent_input_auto(Some(root.path()), Path::new("suite.json"))
        .expect_err("duplicate suite identities must fail before replay");
    assert!(error.0.contains("duplicate replay task identity"));

    write_json(
        &manifest_path,
        &suite(json!([{
            "adapter": "swebench", "family": "swe", "task_id": "escape",
            "recording": "../escape.json"
        }])),
    );
    let error = discover_recorded_agent_input_auto(Some(root.path()), Path::new("suite.json"))
        .expect_err("suite paths must remain beneath replay_root");
    assert!(error.0.contains("escapes replay_root"));
}

#[test]
fn native_manifest_retains_authority_without_an_external_suite_signature() {
    let root = root();
    write_json(
        &root.path().join("recording.json"),
        &recording("native-trace", None, None),
    );
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "native", "mode": "replay", "defaults": defaults(),
            "aggregate": shape(), "attribution": {"source": "native"},
            "tasks": [task("native-task", "recording.json")]
        }),
    );

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("manifest.json"))
        .expect("native manifests without a suite signature retain native semantics");

    assert!(corpus.manifest.is_some());
    assert_eq!(corpus.shape, serde_json::from_value(shape()).unwrap());
}

#[test]
fn shallow_directory_is_sorted_and_gzip_is_decoded() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_gzip(&recordings.join("b.json.gz"), &recording("b", None, None));
    write_json(&recordings.join("a.json"), &recording("a", None, None));
    fs::create_dir(recordings.join("nested")).unwrap();
    write_json(
        &recordings.join("nested").join("ignored.json"),
        &recording("nested", None, None),
    );
    fs::create_dir(recordings.join("ignored-directory.json")).unwrap();
    #[cfg(target_os = "linux")]
    let _socket = {
        use std::os::fd::AsRawFd;

        let directory = fs::File::open(&recordings).unwrap();
        std::os::unix::net::UnixListener::bind(format!(
            "/proc/self/fd/{}/ignored-socket.json",
            directory.as_raw_fd()
        ))
        .unwrap()
    };
    write_json(
        &recordings.join("manifest.json"),
        &json!({"name": "not a recording"}),
    );

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
    )
    .unwrap();

    assert_eq!(
        corpus
            .traces
            .iter()
            .map(|trace| trace.trace_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "b"]
    );
    assert_eq!(corpus.shape.total_isl, 16);
    assert_eq!(corpus.shape.isl_delta, 10);
    assert_eq!(corpus.shape.peak_isl, 5);
    assert_eq!(corpus.shape.total_osl, 12);
    assert_eq!(corpus.shape.model_calls, 4);
    assert_eq!(corpus.shape.tool_calls, 2);
    assert_eq!(corpus.shape.tool_duration_ms, 8.0);
    assert_eq!(corpus.shape.max_tool_call_duration_ms, 4.0);
    assert_eq!(corpus.shape.timed_out_tool_calls, 0);
}

#[test]
fn directory_accepts_formatless_event_streams_without_treating_manifests_as_recordings() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    let mut formatless = recording("formatless", None, None);
    formatless.as_object_mut().unwrap().remove("format");
    write_json(&recordings.join("formatless.json"), &formatless);
    write_json(
        &recordings.join("suite.json"),
        &json!({
            "name": "external-suite",
            "mode": "replay",
            "tasks": [task("formatless", "formatless.json")]
        }),
    );

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
    )
    .expect("OpenLAB replay accepts successful model-call event streams without a format marker");

    assert_eq!(corpus.traces.len(), 1);
    assert_eq!(corpus.traces[0].trace_id, "formatless");
    assert_eq!(corpus.shape.model_calls, 2);
}

#[test]
fn recording_container_detection_uses_acquired_magic_bytes() {
    let root = root();
    write_gzip(
        &root.path().join("compressed.json"),
        &recording("compressed", None, None),
    );
    write_json(
        &root.path().join("plain.json.gz"),
        &recording("plain", None, None),
    );

    let compressed = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("compressed.json")),
    )
    .expect("gzip magic, not the file suffix, selects decompression");
    let plain = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("plain.json.gz")),
    )
    .expect("a gzip suffix does not override acquired plain JSON bytes");

    assert_eq!(compressed.traces[0].trace_id, "compressed");
    assert_eq!(plain.traces[0].trace_id, "plain");
}

#[test]
fn automatic_source_detection_uses_acquired_content_instead_of_the_path_suffix() {
    let root = root();
    write_json(
        &root.path().join("recording-not-json.json.gz"),
        &recording("automatic", None, None),
    );

    let corpus = discover_recorded_agent_input_auto(
        Some(root.path()),
        Path::new("recording-not-json.json.gz"),
    )
    .expect("a plain recording with a gzip-looking name remains a recording");

    assert_eq!(corpus.traces[0].trace_id, "automatic");
}

#[test]
fn automatic_source_detection_accepts_a_formatless_event_stream_recording() {
    let root = root();
    let mut source = recording("formatless", None, None);
    source.as_object_mut().unwrap().remove("format");
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("recording.json"))
        .expect("the accepted OpenLAB event-stream shape does not require a format marker");

    assert_eq!(corpus.traces[0].trace_id, "formatless");
}

#[test]
fn automatic_source_detection_ignores_a_non_string_writer_format_marker() {
    let root = root();
    let mut source = recording("opaque-format", None, None);
    source["format"] = json!({"writer": "external", "version": 42});
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("recording.json"))
        .expect("event-stream admission does not constrain an opaque writer marker");

    assert_eq!(corpus.traces[0].trace_id, "opaque-format");
}

#[test]
fn automatic_source_detection_accepts_a_formatless_recording_larger_than_the_manifest_bound() {
    let root = root();
    let mut source = recording("large-formatless", None, None);
    source.as_object_mut().unwrap().remove("format");
    source["events"][0]["response_message"]["content"] = json!("x".repeat(1024 * 1024 + 4096));
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("recording.json"))
        .expect("bounded manifest classification must retain large formatless recordings");

    assert_eq!(corpus.traces[0].trace_id, "large-formatless");
}

#[test]
fn staged_source_detection_ignores_a_non_string_writer_format_marker() {
    let root = root();
    let source_recording = recording("large-opaque-format", None, None);
    let events = serde_json::to_string(&source_recording["events"]).unwrap();
    let source = format!(
        r#"{{"format":{{"writer":"external","version":42}},"events":{events},"metadata":{{"instance_id":"large-opaque-format","padding":"{}"}}}}"#,
        "x".repeat(1024 * 1024 + 4096)
    );
    fs::write(root.path().join("recording.json"), source).unwrap();

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("recording.json"))
        .expect("staged event-stream admission does not constrain an opaque writer marker");

    assert_eq!(corpus.traces[0].trace_id, "large-opaque-format");
}

#[test]
fn automatic_source_detection_accepts_a_formatless_recording_when_events_follow_large_metadata() {
    let root = root();
    let source_recording = recording("late-events", None, None);
    let events = serde_json::to_string(&source_recording["events"]).unwrap();
    let source = format!(
        r#"{{"metadata":{{"instance_id":"late-events","padding":"{}"}},"events":{events}}}"#,
        "x".repeat(1024 * 1024 + 4096)
    );
    fs::write(root.path().join("recording.json"), source).unwrap();

    let corpus = discover_recorded_agent_input_auto(Some(root.path()), Path::new("recording.json"))
        .expect("formatless recordings are structurally identified by their top-level events key");

    assert_eq!(corpus.traces[0].trace_id, "late-events");
}

#[test]
fn automatic_source_detection_rejects_oversized_ambiguous_top_level_discriminators() {
    let root = root();
    let mut source = br#"{"events":[],"tasks":[]}"#.to_vec();
    source.extend(std::iter::repeat_n(b' ', 1024 * 1024));
    fs::write(root.path().join("ambiguous.json"), source).unwrap();

    let error = discover_recorded_agent_input_auto(Some(root.path()), Path::new("ambiguous.json"))
        .expect_err("bounded classification must consume every top-level discriminator");

    assert!(error.0.contains("ambiguously declares tasks and events"));
}

#[test]
fn automatic_source_detection_rejects_an_ambiguous_discriminator_beyond_the_prefix() {
    let root = root();
    let source = format!(
        r#"{{"events":[],"padding":"{}","tasks":[]}}"#,
        "x".repeat(1024 * 1024 + 4096)
    );
    fs::write(root.path().join("ambiguous.json"), source).unwrap();

    let error = discover_recorded_agent_input_auto(Some(root.path()), Path::new("ambiguous.json"))
        .expect_err("recording classification must inspect the full structural envelope");

    assert!(error.0.contains("ambiguously declares tasks and events"));
}

#[test]
fn automatic_source_detection_bounds_a_manifest_before_full_deserialization() {
    let root = root();
    let recording_path = root.path().join("recording.json");
    write_json(&recording_path, &recording("recording", None, None));
    let mut manifest = serde_json::to_vec(&json!({
        "name": "test", "mode": "replay", "defaults": defaults(), "aggregate": shape(),
        "attribution": {"source": "test"},
        "tasks": [task("one", "recording.json")]
    }))
    .unwrap();
    manifest.extend(std::iter::repeat_n(b' ', 2048));
    fs::write(root.path().join("manifest.json"), manifest).unwrap();
    let limits = AcquisitionLimits {
        max_manifest_source_bytes: 1024,
        ..AcquisitionLimits::default()
    };

    let error = discover_recorded_agent_input_auto_with_limits(
        Some(root.path()),
        Path::new("manifest.json"),
        limits,
    )
    .expect_err("auto detection must apply the manifest bound before materializing its fields");

    assert!(error.0.contains("manifest exceeds acquisition size limit"));
}

#[test]
fn automatic_manifest_classification_stops_at_the_manifest_source_bound() {
    let root = root();
    let mut source = br#"{"tasks":"#.to_vec();
    source.extend(std::iter::repeat_n(b' ', 2048));
    fs::write(root.path().join("manifest.json"), source).unwrap();
    let limits = AcquisitionLimits {
        max_manifest_source_bytes: 64,
        ..AcquisitionLimits::default()
    };

    let error = discover_recorded_agent_input_auto_with_limits(
        Some(root.path()),
        Path::new("manifest.json"),
        limits,
    )
    .expect_err("an oversized manifest is rejected before parsing its unbounded tail");

    assert!(error.0.contains("manifest exceeds acquisition size limit"));
}

#[cfg(any(unix, windows))]
#[test]
fn automatic_manifest_acquisition_scans_the_recording_bound_for_late_top_level_discriminators() {
    struct CountingReader<R> {
        inner: R,
        bytes_read: usize,
    }

    impl<R: Read> Read for CountingReader<R> {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(buffer)?;
            self.bytes_read += count;
            Ok(count)
        }
    }

    let source = format!(r#"{{"metadata":"{}","tasks":[]}}"#, "x".repeat(4096));
    let mut reader = CountingReader {
        inner: source.as_bytes(),
        bytes_read: 0,
    };
    let limits = AcquisitionLimits {
        max_manifest_source_bytes: 64,
        ..AcquisitionLimits::default()
    };

    let error = read_auto_source_staged_from_reader(
        &mut reader,
        Path::new("manifest.json"),
        source.len() as u64,
        limits,
    )
    .expect_err("a late manifest discriminator must be rejected after bounded structural scanning");

    assert!(error.0.contains("manifest exceeds acquisition size limit"));
    assert_eq!(reader.bytes_read, source.len());
}

#[test]
fn explicit_recording_enforces_single_corpus_source_decompression_and_count_budgets() {
    let root = root();
    let path = root.path().join("recording.json");
    write_json(&path, &recording("single", None, None));
    let source_len = usize::try_from(fs::metadata(&path).unwrap().len()).unwrap();

    let source_error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
        AcquisitionLimits {
            max_corpus_source_bytes: source_len - 1,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("a single explicit recording still belongs to the corpus source budget");
    assert!(source_error.0.contains("aggregate acquisition size limit"));

    let gzip_path = root.path().join("compressed.json.gz");
    write_gzip(&gzip_path, &recording("compressed", None, None));
    let decompression_error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("compressed.json.gz")),
        AcquisitionLimits {
            max_corpus_decompressed_bytes: 128,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("an explicit gzip recording uses only the corpus decompression budget");
    assert!(
        decompression_error
            .0
            .contains("exceeds decompressed size limit")
    );

    let count_error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
        AcquisitionLimits {
            max_corpus_recordings: 0,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("a single explicit recording still belongs to the corpus count budget");
    assert!(count_error.0.contains("recording count limit"));
}

#[test]
fn automatic_recording_enforces_single_corpus_source_decompression_and_count_budgets() {
    let root = root();
    let plain_path = root.path().join("plain.json");
    write_json(&plain_path, &recording("plain", None, None));
    let source_len = usize::try_from(fs::metadata(&plain_path).unwrap().len()).unwrap();

    let source_error = discover_recorded_agent_input_auto_with_limits(
        Some(root.path()),
        Path::new("plain.json"),
        AcquisitionLimits {
            max_corpus_source_bytes: source_len - 1,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("auto-detected recordings belong to the corpus source budget");
    assert!(source_error.0.contains("aggregate acquisition size limit"));

    let gzip_path = root.path().join("compressed.json.gz");
    write_gzip(&gzip_path, &recording("compressed", None, None));
    let decompression_error = discover_recorded_agent_input_auto_with_limits(
        Some(root.path()),
        Path::new("compressed.json.gz"),
        AcquisitionLimits {
            max_corpus_decompressed_bytes: 128,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("auto-detected gzip recordings use only the corpus decompression budget");
    assert!(
        decompression_error
            .0
            .contains("exceeds decompressed size limit")
    );

    let count_error = discover_recorded_agent_input_auto_with_limits(
        Some(root.path()),
        Path::new("plain.json"),
        AcquisitionLimits {
            max_corpus_recordings: 0,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("an auto-detected recording uses one corpus recording slot");
    assert!(count_error.0.contains("recording count limit"));
}

#[test]
fn automatic_single_file_recognizes_a_zstd_recording_container() {
    let root = root();
    write_zstd(
        &root.path().join("compressed.json.zst"),
        &recording("compressed", None, None),
    );

    let corpus =
        discover_recorded_agent_input_auto(Some(root.path()), Path::new("compressed.json.zst"))
            .expect("a zstd container is recognized by frame magic, not parsed as JSON");

    assert_eq!(corpus.traces[0].trace_id, "compressed");
}

#[cfg(unix)]
#[test]
fn nofollow_symlink_errno_mapping_is_platform_scoped() {
    assert!(is_nofollow_symlink_errno(libc::ELOOP));
    assert_eq!(
        is_nofollow_symlink_errno(libc::EMLINK),
        cfg!(target_os = "freebsd")
    );
}

#[test]
fn gzip_recording_rejects_decompression_beyond_the_bound() {
    let root = root();
    let mut value = recording("overflow", None, None);
    value["events"][0]["response_message"]["content"] = json!("x".repeat(4096));
    let path = root.path().join("overflow.json.gz");
    write_gzip(&path, &value);
    let source_bytes = fs::read(&path).unwrap();

    let error = decode_recording_bytes_with_limit(&path, source_bytes, 1024)
        .expect_err("decompression must stop one byte beyond the configured bound");

    assert!(error.0.contains("exceeds decompressed size limit"));
}

#[test]
fn gzip_recording_bounds_all_concatenated_members() {
    let root = root();
    let value = recording("multi-member-overflow", None, None);
    let path = root.path().join("overflow.json.gz");
    write_gzip(&path, &value);
    let first_member_len = serde_json::to_vec(&value).unwrap().len();
    append_gzip_bytes(&path, &vec![b' '; 4096]);
    let source_bytes = fs::read(&path).unwrap();

    let error = decode_recording_bytes_with_limit(&path, source_bytes, first_member_len + 32)
        .expect_err("every gzip member must share one decompression bound");

    assert!(error.0.contains("exceeds decompressed size limit"));
}

#[test]
fn gzip_recording_rejects_non_member_trailing_bytes() {
    let root = root();
    let path = root.path().join("trailing.json.gz");
    write_gzip(&path, &recording("trailing", None, None));
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"not-a-gzip-member")
        .unwrap();

    let error = decode_recording_bytes_with_limit(&path, fs::read(&path).unwrap(), 16 * 1024)
        .expect_err("trailing bytes must not be silently ignored after the first gzip member");

    assert!(error.0.contains("invalid gzip recording"));
}

#[cfg(any(unix, windows))]
#[test]
fn directory_aggregate_charges_padded_gzip_source_bytes() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    for trace_id in ["a", "b"] {
        let path = recordings.join(format!("{trace_id}.json.gz"));
        write_gzip(&path, &recording(trace_id, None, None));
        append_gzip_bytes(&path, &vec![b' '; 4096]);
    }
    let limits = AcquisitionLimits {
        max_recording_source_bytes: 8192,
        max_corpus_source_bytes: 8191,
        ..AcquisitionLimits::default()
    };

    let error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
        limits,
    )
    .expect_err("aggregate acquisition must charge compressed source bytes including padding");

    assert!(error.0.contains("aggregate acquisition size limit"));
}

#[test]
fn manifest_decompression_uses_only_the_remaining_corpus_budget() {
    let root = root();
    let value = recording("hardlinked", None, None);
    let decoded_len = serde_json::to_vec(&value).unwrap().len();
    write_gzip(&root.path().join("a.json.gz"), &value);
    fs::hard_link(root.path().join("a.json.gz"), root.path().join("b.json.gz")).unwrap();
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "test", "mode": "replay", "defaults": defaults(), "aggregate": shape(),
            "attribution": {"source": "test"},
            "tasks": [task("one", "a.json.gz"), task("two", "b.json.gz")]
        }),
    );
    let limits = AcquisitionLimits {
        max_corpus_decompressed_bytes: decoded_len + 16,
        ..AcquisitionLimits::default()
    };

    let error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
        limits,
    )
    .expect_err("the second hardlink may use only the remaining retained-trace budget");

    assert!(error.0.contains("exceeds decompressed size limit"));
}

#[cfg(any(unix, windows))]
#[test]
fn directory_decompression_charges_unknown_gzip_candidates_before_valid_recordings() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    let unknown = json!({"name": "not a recording", "padding": "x".repeat(4096)});
    let valid = recording("valid", None, None);
    write_gzip(&recordings.join("a-unknown.json.gz"), &unknown);
    write_gzip(&recordings.join("z-valid.json.gz"), &valid);
    let decompressed_limit =
        serde_json::to_vec(&unknown).unwrap().len() + serde_json::to_vec(&valid).unwrap().len() - 1;

    let error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
        AcquisitionLimits {
            max_corpus_decompressed_bytes: decompressed_limit,
            ..AcquisitionLimits::default()
        },
    )
    .expect_err("discarded gzip candidates must consume the directory expansion budget");

    assert!(error.0.contains("exceeds decompressed size limit"));
}

#[test]
fn manifest_rejects_more_recordings_than_the_corpus_bound() {
    let root = root();
    write_json(
        &root.path().join("recording.json"),
        &recording("recording", None, None),
    );
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "test", "mode": "replay", "defaults": defaults(), "aggregate": shape(),
            "attribution": {"source": "test"},
            "tasks": [task("one", "recording.json"), task("two", "recording.json")]
        }),
    );
    let limits = AcquisitionLimits {
        max_corpus_recordings: 1,
        ..AcquisitionLimits::default()
    };

    let error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
        limits,
    )
    .expect_err("manifest traversal must reject an excessive recording count before acquisition");

    assert!(error.0.contains("recording count limit"));
}

#[test]
fn manifest_aggregate_charges_recording_source_bytes() {
    let root = root();
    write_json(&root.path().join("a.json"), &recording("a", None, None));
    write_json(&root.path().join("b.json"), &recording("b", None, None));
    let mut aggregate = shape();
    for field in [
        "total_isl",
        "isl_delta",
        "total_osl",
        "model_calls",
        "tool_calls",
    ] {
        aggregate[field] = json!(aggregate[field].as_u64().unwrap() * 2);
    }
    aggregate["tool_duration_ms"] = json!(8.0);
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "test", "mode": "replay", "defaults": defaults(), "aggregate": aggregate,
            "attribution": {"source": "test"},
            "tasks": [task("one", "a.json"), task("two", "b.json")]
        }),
    );
    let aggregate_source_bytes = fs::metadata(root.path().join("a.json")).unwrap().len()
        + fs::metadata(root.path().join("b.json")).unwrap().len();
    let limits = AcquisitionLimits {
        max_corpus_source_bytes: usize::try_from(aggregate_source_bytes - 1).unwrap(),
        ..AcquisitionLimits::default()
    };

    let error = discover_recorded_agent_input_with_limits(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
        limits,
    )
    .expect_err("manifest traversal must enforce its aggregate recording-source bound");

    assert!(error.0.contains("aggregate acquisition size limit"));
}

#[test]
fn explicit_recording_rejects_an_unmaterialized_lfs_pointer_without_leaking_its_oid() {
    let root = root();
    fs::write(
        root.path().join("recording.json"),
        b"version https://git-lfs.github.com/spec/v1\noid sha256:secret-object-id\nsize 9\n",
    )
    .unwrap();

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect_err("Git LFS pointer stubs are not recording content");

    assert!(error.0.contains("Git LFS pointer"), "{}", error.0);
    assert!(!error.0.contains("secret-object-id"), "{}", error.0);
}

#[test]
fn explicit_recording_rejects_a_regular_file_larger_than_the_acquisition_bound() {
    let root = root();
    let path = root.path().join("oversized.json");
    let file = fs::File::create(&path).unwrap();
    file.set_len(super::discovery::MAX_RECORDING_SOURCE_BYTES as u64 + 1)
        .unwrap();

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("oversized.json")),
    )
    .expect_err("recording acquisition must reject oversized regular files before parsing");

    assert!(
        error.0.contains("exceeds acquisition size limit"),
        "{}",
        error.0
    );
}

#[cfg(windows)]
#[test]
fn explicit_recording_accepts_an_ordinary_absolute_path_beneath_a_canonical_root() {
    let root = root();
    let path = root.path().join("recording.json");
    write_json(&path, &recording("absolute", None, None));

    let corpus =
        discover_recorded_agent_input(Some(root.path()), RecordedAgentInputSource::Recording(path))
            .expect("ordinary and extended Windows path namespaces must compare consistently");

    assert_eq!(corpus.traces[0].trace_id, "absolute");
}

#[cfg(unix)]
#[test]
fn explicit_recording_rejects_a_final_component_symlink() {
    let root = root();
    write_json(
        &root.path().join("actual.json"),
        &recording("actual", None, None),
    );
    std::os::unix::fs::symlink("actual.json", root.path().join("recording.json")).unwrap();

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect_err("recording acquisition must not follow final-component symlinks");

    assert!(error.0.contains("symlink"), "{}", error.0);
}

#[cfg(unix)]
#[test]
fn explicit_recording_preserves_a_non_symlink_open_failure_cause() {
    let root = root();

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("missing.json")),
    )
    .expect_err("a missing source must retain its openat failure");

    assert!(error.0.contains("cannot open source"), "{}", error.0);
    assert!(!error.0.contains("symlink"), "{}", error.0);
    assert!(error.0.contains("No such file"), "{}", error.0);
}

#[cfg(unix)]
#[test]
fn directory_acquisition_rejects_a_symlinked_recording_entry() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_json(
        &root.path().join("outside.json"),
        &recording("outside", None, None),
    );
    std::os::unix::fs::symlink("../outside.json", recordings.join("entry.json")).unwrap();

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
    )
    .expect_err("directory entries must be acquired through no-follow descriptors");

    assert!(error.0.contains("symlink"), "{}", error.0);
}

#[cfg(not(any(unix, windows)))]
#[test]
fn directory_acquisition_fails_closed_when_secure_descriptors_are_unavailable() {
    let root = root();
    fs::create_dir(root.path().join("recordings")).unwrap();

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
    )
    .expect_err("strict replay must fail closed without no-follow directory descriptors");

    assert!(
        error.0.contains("secure recorded-agent acquisition"),
        "{error}"
    );
}

#[test]
fn recording_accepts_a_writer_format_variant_when_the_event_contract_is_valid() {
    let root = root();
    let mut value = recording("future-version", None, None);
    value["format"] = json!("mini-swe-agent-recording-1.1");
    write_json(&root.path().join("recording.json"), &value);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("the event-stream contract, not a writer marker, controls admission");

    assert_eq!(corpus.traces[0].trace_id, "future-version");
}

#[test]
fn directory_accepts_a_writer_format_variant_when_the_event_contract_is_valid() {
    let root = root();
    let recordings = root.path().join("recordings");
    fs::create_dir(&recordings).unwrap();
    write_json(
        &recordings.join("audited.json"),
        &recording("audited", None, None),
    );
    let mut future = recording("future-version", None, None);
    future["format"] = json!("mini-swe-agent-recording-1.1");
    write_json(&recordings.join("future.json"), &future);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Directory(PathBuf::from("recordings")),
    )
    .expect("both valid event streams remain discoverable");

    assert_eq!(
        corpus
            .traces
            .iter()
            .map(|trace| trace.trace_id.as_str())
            .collect::<Vec<_>>(),
        vec!["audited", "future-version"]
    );
}

#[test]
fn trace_identity_image_precedence_and_completed_control_flow_are_preserved() {
    let root = root();
    write_json(
        &root.path().join("recording.json"),
        &recording("preferred-id", Some("preferred-image"), Some("Submitted")),
    );

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .unwrap();

    assert_eq!(corpus.traces[0].trace_id, "preferred-id");
    assert_eq!(
        corpus.traces[0].contract.environment_hint,
        Some(RecordedEnvironmentHint::ContainerImage(
            "preferred-image".into()
        ))
    );
    assert_eq!(corpus.shape.tool_calls, 1);
    assert_eq!(corpus.shape.timed_out_tool_calls, 0);
}

#[cfg(unix)]
#[test]
fn replay_root_rejects_a_symlink_component_in_the_declared_root_itself() {
    // Root establishment walks the authored path one component at a time from
    // an open anchor. A symlink within that path must be refused rather than
    // becoming the descriptor from which later relative opens are resolved.
    let base = root();
    let real_root = base.path().join("real-root");
    fs::create_dir(&real_root).unwrap();
    write_json(&real_root.join("a.json"), &recording("a", None, None));

    let aliased_parent = base.path().join("aliased-parent");
    fs::create_dir(&aliased_parent).unwrap();
    let root_via_symlink = aliased_parent.join("root-link");
    std::os::unix::fs::symlink(&real_root, &root_via_symlink).unwrap();

    let error = discover_recorded_agent_input(
        Some(&root_via_symlink),
        RecordedAgentInputSource::Directory(PathBuf::from(".")),
    )
    .unwrap_err();
    assert!(
        error.0.contains("symlink"),
        "expected a symlink rejection, got: {}",
        error.0
    );
}

#[cfg(any(unix, windows))]
#[test]
fn replay_root_accepts_authored_parent_components_without_reopening_the_path() {
    let root = root();
    fs::create_dir(root.path().join("detour")).unwrap();
    write_json(
        &root.path().join("recording.json"),
        &recording("parent-component", None, None),
    );
    let authored_root = root.path().join("detour").join("..");

    let corpus = discover_recorded_agent_input(
        Some(&authored_root),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("trusted authored root components are traversed handle-relatively");

    assert_eq!(corpus.traces[0].trace_id, "parent-component");
}

#[test]
fn canonical_fixture_metadata_pins_exact_order_shape_and_digest_index() {
    let fixture = CanonicalReplayFixture::load().unwrap();

    assert_eq!(fixture.manifest.name, "recorded-agent-five-v1");
    assert_eq!(fixture.manifest.tasks.len(), 5);
    assert_eq!(
        fixture
            .manifest
            .tasks
            .iter()
            .map(|task| (&task.identity.adapter, &task.identity.task_id))
            .collect::<Vec<_>>(),
        vec![
            (&"pinchbench".to_string(), &"task_k8s_debugging".to_string()),
            (&"pinchbench".to_string(), &"task_skill_search".to_string()),
            (&"swebench".to_string(), &"django__django-15851".to_string()),
            (&"swebench".to_string(), &"django__django-14500".to_string()),
            (
                &"swebench".to_string(),
                &"sphinx-doc__sphinx-10614".to_string()
            ),
        ]
    );
    let expected = &fixture.manifest.aggregate;
    assert_eq!(expected.total_isl, 1_146_601);
    assert_eq!(expected.isl_delta, 63_602);
    assert_eq!(expected.peak_isl, 18_757);
    assert_eq!(expected.total_osl, 14_004);
    assert_eq!(expected.model_calls, 118);
    assert_eq!(expected.tool_calls, 120);
    assert!((expected.tool_duration_ms - 30_478.247_763).abs() <= 1e-6);
    assert!((expected.max_tool_call_duration_ms - 4_312.283731).abs() <= 1e-6);
    assert_eq!(expected.timed_out_tool_calls, 0);
    assert_eq!(fixture.manifest_digest, fixture.digest_index.manifest);
    assert_eq!(fixture.digest_index.recordings.len(), 5);
}

#[test]
#[ignore = "set AIPERF_RECORDED_AGENT_REPLAY_ROOT and run cargo test -p aiperf-workloads agent_recording --lib -- --ignored"]
fn canonical_fixture_validates_explicit_external_replay_root() {
    let root = std::env::var_os("AIPERF_RECORDED_AGENT_REPLAY_ROOT")
        .expect("ignored test requires AIPERF_RECORDED_AGENT_REPLAY_ROOT");
    let fixture = CanonicalReplayFixture::load().unwrap();
    let corpus = fixture.validate_replay_root(Path::new(&root)).unwrap();

    assert_eq!(corpus.traces.len(), 5);
    assert_eq!(corpus.recording_digests, fixture.digest_index.recordings);
}

#[test]
fn strict_source_rejects_a_model_response_without_an_assistant_message() {
    let root = root();
    let mut source = recording("wrong-response-role", None, None);
    source["events"][0]["response_message"] = json!({
        "role": "user",
        "content": "not an assistant response",
        "extra": {"response": {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}}
    });
    write_json(&root.path().join("recording.json"), &source);

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .unwrap_err();

    assert!(
        error
            .to_string()
            .contains("model call response_message must be an assistant message")
    );
}

#[test]
fn historical_responses_message_without_role_is_normalized_for_replay() {
    let root = root();
    let mut source = recording("responses-without-role", None, None);
    source["events"][0]["response_message"] = json!({
        "content": "recorded Responses API output",
        "extra": {"response": {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}}
    });
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("Open LAB-compatible role-less Responses output is accepted");
    assert!(
        corpus.traces[0].recording.events[0]
            .response_message
            .as_ref()
            .is_some_and(|response| !response.get().contains("\"role\"")),
        "source wire stays unchanged before internal lowering"
    );

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::default(),
        &mut store,
    )
    .expect("role-less Responses output lowers");
    let response = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .and_then(|node| node.recorded_assistant_response)
        .expect("recorded successor response");
    assert_eq!(
        bundle.segments.required_node(response).unwrap().kind(),
        aiperf_core::segment_store::segment::ContentKind::Raw
    );
    let wire = bundle
        .segments
        .bytes(bundle.segments.view(response).unwrap())
        .unwrap();
    let normalized: serde_json::Value =
        serde_json::from_slice(wire).expect("normalized assistant JSON");

    assert_eq!(normalized["role"], "assistant");
    assert_eq!(normalized["content"], "recorded Responses API output");
}

#[test]
fn strict_source_rejects_tool_event_with_an_unannounced_tool_call_id() {
    let root = root();
    let mut source = recording("unannounced-tool-call", None, None);
    source["events"][0]["response_message"]["tool_calls"] = json!([
        {"id": "call_expected", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"true\"}"}}
    ]);
    source["events"][0]["response_message"]["extra"]["actions"] =
        json!([{"command": "true", "tool_call_id": "call_expected"}]);
    source["events"][2]["action"] = json!({"command": "true", "tool_call_id": "call_unannounced"});
    write_json(&root.path().join("recording.json"), &source);

    let error = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .unwrap_err();

    assert!(error.to_string().contains("unannounced tool_call_id"));
}

#[test]
fn assistant_actions_are_replayed_when_the_recorded_tool_event_is_missing() {
    let root = root();
    let mut source = recording("action-without-tool-event", None, None);
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("the assistant action is sufficient executable replay evidence");

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("assistant actions lower without a recorded tool event");

    let tool_nodes = bundle.programs[0]
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(as_recorded_tool)
        .collect::<Vec<_>>();
    assert_eq!(tool_nodes.len(), 1);
    assert_eq!(tool_nodes[0].commands, ["true"]);
    assert_eq!(tool_nodes[0].tool_call_ids, ["call_true"]);
}

#[test]
fn tools_on_replay_replaces_recorded_tool_time_and_retains_the_think_residual() {
    let root = root();
    let mut source = recording("think-residual", None, None);
    source["events"].as_array_mut().unwrap().push(json!({
        "id": 4,
        "type": "model_call",
        "timestamp": 4.0,
        "duration_ns": 12,
        "provider_request": {"messages": [{"role": "user", "content": "three"}]},
        "response_message": {"role": "assistant", "content": "three", "extra": {"response": {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}}}
    }));
    write_json(&root.path().join("recording.json"), &source);
    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("corpus");

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("tools-on corpus lowers");
    let graph = &bundle.programs[0].profiling.graph;
    // The tool-executing transition: recorded gap is mc2 end (2.0s) to mc3
    // start (4.0s − 12ns); the recorded 4ms tool interval inside it is
    // replaced by live execution, so only the residual is retained.
    let residual = graph
        .edges
        .iter()
        .find(|edge| edge.source == "tool_1" && edge.target == "llm_2")
        .and_then(|edge| edge.delay_after_predecessor_us)
        .expect("the tool-to-model edge carries the retained residual");
    let expected = (4.0 - 12e-9 - 2.0) * 1e6 - 4_000.0;
    assert!(
        (residual - expected).abs() < 1e-3,
        "residual think time is retained exactly once: {residual} vs {expected}"
    );
    // The model-to-tool edge starts execution immediately.
    assert_eq!(
        graph
            .edges
            .iter()
            .find(|edge| edge.source == "llm_1" && edge.target == "tool_1")
            .and_then(|edge| edge.delay_after_predecessor_us),
        None
    );
    // The tool-free gap keeps its full recorded delay.
    let gap = graph
        .edges
        .iter()
        .find(|edge| edge.source == "llm_0" && edge.target == "llm_1")
        .and_then(|edge| edge.delay_after_predecessor_us)
        .expect("tool-free gap retains its recorded delay");
    assert!((gap - 999_999.989).abs() < 1e-2, "{gap}");
    assert!(
        !bundle
            .metadata
            .warning_facts
            .iter()
            .any(|warning| warning.code == "unknown_think_time"),
        "complete evidence is not labelled unknown"
    );
}

#[test]
fn absent_tool_intervals_make_think_time_unknown_not_zero() {
    let root = root();
    let mut source = recording("unknown-think", None, None);
    // The recorded tool event is gone: the transition executes declared work
    // whose interval the source never recorded.
    source["events"].as_array_mut().unwrap().remove(2);
    source["events"].as_array_mut().unwrap().push(json!({
        "id": 4,
        "type": "model_call",
        "timestamp": 4.0,
        "duration_ns": 12,
        "provider_request": {"messages": [{"role": "user", "content": "three"}]},
        "response_message": {"role": "assistant", "content": "three", "extra": {"response": {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}}}
    }));
    write_json(&root.path().join("recording.json"), &source);
    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("corpus");

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("corpus lowers");
    let graph = &bundle.programs[0].profiling.graph;
    assert_eq!(
        graph
            .edges
            .iter()
            .find(|edge| edge.source == "tool_1" && edge.target == "llm_2")
            .and_then(|edge| edge.delay_after_predecessor_us),
        None,
        "unknown think time replays with no synthetic delay, never a measured zero"
    );
    assert!(
        bundle
            .metadata
            .warning_facts
            .iter()
            .any(|warning| warning.code == "unknown_think_time"),
        "the trace is labelled: {:?}",
        bundle.metadata.warning_facts
    );
    assert_eq!(
        bundle.programs[0]
            .replay
            .as_ref()
            .unwrap()
            .comparability_annotations
            .get("unknown_think_time"),
        Some(&json!(true))
    );
}

#[test]
fn generic_text_actions_replay_without_tool_call_ids_while_native_ids_are_preserved() {
    let root = root();
    let mut source = recording("generic-text-action", None, None);
    source["events"][0]["response_message"]["extra"]["actions"] =
        json!([{"command": "echo generic"}]);
    source["events"].as_array_mut().unwrap().insert(
        1,
        json!({
            "id": 4,
            "type": "tool_call",
            "timestamp": 1.5,
            "duration_ns": 1_000_000,
            "action": {"command": "echo generic"}
        }),
    );
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("OpenLAB generic text actions do not require native tool-call correlation IDs");

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("generic and native actions lower into deterministic replay tools");
    let graph = &bundle.programs[0].profiling.graph;
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(generic) =
        &graph.nodes["tool_1"]
    else {
        panic!("tool_1 must be a generic tool node")
    };
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(native) =
        &graph.nodes["tool_2"]
    else {
        panic!("tool_2 must be a native tool node")
    };

    assert_eq!(generic.commands, ["echo generic"]);
    assert_eq!(generic.tool_call_ids, ["tool_1:0"]);
    assert_eq!(
        generic.execution_semantics,
        aiperf_core::model::graph::model::ToolExecutionSemantics::OpenlabRecordedReplay
    );
    assert_eq!(native.commands, ["true"]);
    assert_eq!(native.tool_call_ids, ["call_true"]);
    assert_eq!(
        native.execution_semantics,
        aiperf_core::model::graph::model::ToolExecutionSemantics::OpenlabRecordedReplay
    );
}

#[test]
fn explicit_actions_are_authoritative_over_malformed_native_tool_wire() {
    let root = root();
    let mut source = recording("authoritative-actions", None, None);
    source["events"][1]["response_message"]["tool_calls"] = json!("malformed recorded wire");
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("validated extra.actions are authoritative replay input");

    assert_eq!(corpus.traces[0].model_actions()[1][0].command, "true");
}

#[test]
fn failed_historical_tool_events_do_not_suppress_authoritative_actions() {
    let root = root();
    let mut source = recording("failed-tool-evidence", None, None);
    source["events"][2]["error"] = json!({"type": "TimeoutError", "message": "recorded timeout"});
    source["events"][2]
        .as_object_mut()
        .unwrap()
        .remove("action");
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("failed recorded tool evidence does not invalidate the assistant action");

    assert_eq!(corpus.traces[0].model_actions()[1][0].command, "true");
    assert_eq!(corpus.shape.tool_calls, 0);
    assert_eq!(corpus.shape.timed_out_tool_calls, 1);
}

#[test]
fn terminal_control_flow_tool_events_do_not_revalidate_authoritative_actions() {
    let root = root();
    let mut source = recording("terminal-tool-evidence", None, None);
    source["events"][2]["error"] = json!({"type": "Submitted", "message": "complete"});
    source["events"][2]
        .as_object_mut()
        .unwrap()
        .remove("action");
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("terminal recorded evidence cannot suppress the assistant action");

    assert_eq!(corpus.traces[0].model_actions()[1][0].command, "true");
}

#[test]
fn repeated_source_tool_call_ids_receive_unique_internal_dispatch_ids() {
    let root = root();
    let mut source = recording("repeated-tool-call-id", None, None);
    source["events"][0]["response_message"]["tool_calls"] = json!([{
        "id": "call_true", "type": "function",
        "function": {"name": "bash", "arguments": "{\"command\":\"echo first\"}"}
    }]);
    source["events"][0]["response_message"]["extra"]["actions"] =
        json!([{"command": "echo first", "tool_call_id": "call_true"}]);
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("reused external IDs remain accepted and correlate by command");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("reused source IDs lower with unique internal identities");
    let graph = &bundle.programs[0].profiling.graph;
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(first) = &graph.nodes["tool_1"]
    else {
        panic!("tool_1 must be a tool node")
    };
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(second) =
        &graph.nodes["tool_2"]
    else {
        panic!("tool_2 must be a tool node")
    };

    assert_eq!(first.tool_call_ids, ["call_true"]);
    assert_eq!(second.tool_call_ids.len(), 1);
    assert_ne!(second.tool_call_ids[0], first.tool_call_ids[0]);
}

#[test]
fn repeated_source_tool_call_ids_in_one_response_receive_unique_dispatch_ids() {
    let root = root();
    let mut source = recording("repeated-batch-tool-call-id", None, None);
    source["events"][1]["response_message"]["extra"]["actions"] = json!([
        {"command": "echo first", "tool_call_id": "reused"},
        {"command": "echo second", "tool_call_id": "reused"}
    ]);
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("OpenLAB accepts repeated external IDs within an action batch");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("repeated source IDs lower to unique dispatch identities");
    let graph = &bundle.programs[0].profiling.graph;
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(tool) = &graph.nodes["tool_1"]
    else {
        panic!("tool_1 must be a tool node")
    };

    assert_eq!(tool.tool_call_ids.len(), 2);
    assert_eq!(tool.tool_call_ids[0], "reused");
    assert_ne!(tool.tool_call_ids[1], tool.tool_call_ids[0]);
}

#[test]
fn generic_dispatch_ids_do_not_collide_with_source_ids_elsewhere_in_the_trace() {
    let root = root();
    let mut source = recording("generic-source-id-collision", None, None);
    source["events"][0]["response_message"]["extra"]["actions"] =
        json!([{"command": "echo native", "tool_call_id": "tool_2:0"}]);
    source["events"][1]["response_message"]["extra"]["actions"] =
        json!([{"command": "echo generic"}]);
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("mixed native and generic actions decode");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("mixed actions lower with trace-unique dispatch identities");
    let graph = &bundle.programs[0].profiling.graph;
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(native) =
        &graph.nodes["tool_1"]
    else {
        panic!("tool_1 must be a tool node")
    };
    let aiperf_core::model::graph::model::ExecutableGraphNode::Tool(generic) =
        &graph.nodes["tool_2"]
    else {
        panic!("tool_2 must be a tool node")
    };

    assert_eq!(native.tool_call_ids, ["tool_2:0"]);
    assert_eq!(generic.tool_call_ids.len(), 1);
    assert_ne!(generic.tool_call_ids[0], native.tool_call_ids[0]);
}

#[test]
fn recorded_provider_tool_controls_are_preserved_in_the_lowered_request() {
    let root = root();
    let mut source = recording("provider-tool-controls", None, None);
    source["events"][0]["provider_request"]["tool_choice"] =
        json!({"type": "function", "function": {"name": "bash"}});
    source["events"][0]["provider_request"]["parallel_tool_calls"] = json!(false);
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("recorded request controls decode");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::default(),
        &mut store,
    )
    .expect("recorded request controls lower");
    let body = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .and_then(|node| node.request.as_ref())
        .and_then(|request| request.additional_body)
        .expect("recorded request controls require an additional body");
    assert_eq!(
        bundle.segments.required_node(body).unwrap().kind(),
        aiperf_core::segment_store::segment::ContentKind::Raw
    );
    let wire = bundle
        .segments
        .bytes(bundle.segments.view(body).unwrap())
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(wire).expect("additional body JSON");

    assert_eq!(
        body["tool_choice"],
        json!({"type": "function", "function": {"name": "bash"}})
    );
    assert_eq!(body["parallel_tool_calls"], false);
}

#[test]
fn recorded_provider_tool_controls_override_manifest_request_extras() {
    let root = root();
    let mut source = recording("provider-tool-controls-manifest", None, None);
    source["events"][0]["provider_request"]["tool_choice"] = json!("required");
    source["events"][0]["provider_request"]["parallel_tool_calls"] = json!(false);
    write_json(&root.path().join("recording.json"), &source);
    let mut manifest_defaults = defaults();
    manifest_defaults["extra_request_body"] = json!({
        "tool_choice": "none",
        "parallel_tool_calls": true,
        "manifest_owned": "retained"
    });
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "request-control-precedence",
            "mode": "replay",
            "defaults": manifest_defaults,
            "aggregate": shape(),
            "attribution": {"source": "test"},
            "tasks": [task("provider-tool-controls-manifest", "recording.json")]
        }),
    );

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
    )
    .expect("manifest and recording decode");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::default(),
        &mut store,
    )
    .expect("recorded controls remain authoritative during lowering");
    let body = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .and_then(|node| node.request.as_ref())
        .and_then(|request| request.additional_body)
        .expect("merged additional body");
    assert_eq!(
        bundle.segments.required_node(body).unwrap().kind(),
        aiperf_core::segment_store::segment::ContentKind::Raw
    );
    let wire = bundle
        .segments
        .bytes(bundle.segments.view(body).unwrap())
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(wire).expect("additional body JSON");

    assert_eq!(body["tool_choice"], "required");
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["manifest_owned"], "retained");
}

/// The manifest's extra request body is one corpus-wide value: every trace
/// lowers to the same exact wire bytes, however many traces the corpus carries.
///
/// Decoding it once per corpus instead of once per trace must not change what
/// any trace emits. This pins the emitted bytes for a two-trace manifest, so a
/// future change that started deriving the body per trace (or shared a mutated
/// one) fails here.
#[test]
fn manifest_extra_request_body_is_one_value_shared_by_every_trace() {
    let root = root();
    let trace_ids = ["manifest-extra-a", "manifest-extra-b"];
    for trace_id in trace_ids {
        write_json(
            &root.path().join(format!("{trace_id}.json")),
            &recording(trace_id, None, None),
        );
    }
    let mut manifest_defaults = defaults();
    manifest_defaults["extra_request_body"] = json!({"manifest_owned": "shared"});
    let mut aggregate = shape();
    for (key, factor) in [
        ("total_isl", 2),
        ("isl_delta", 2),
        ("total_osl", 2),
        ("model_calls", 2),
        ("tool_calls", 2),
    ] {
        aggregate[key] = json!(aggregate[key].as_u64().unwrap() * factor);
    }
    aggregate["tool_duration_ms"] = json!(8.0);
    write_json(
        &root.path().join("manifest.json"),
        &json!({
            "name": "manifest-extra-shared",
            "mode": "replay",
            "defaults": manifest_defaults,
            "aggregate": aggregate,
            "attribution": {"source": "test"},
            "tasks": [
                // A pinchbench task resolves to an empty profile body, so the
                // emitted additional body is exactly the manifest's authored
                // wire with nothing merged over it.
                json!({"adapter": "pinchbench", "family": "test", "task_id": trace_ids[0],
                       "recording": "manifest-extra-a.json"}),
                json!({"adapter": "pinchbench", "family": "test", "task_id": trace_ids[1],
                       "recording": "manifest-extra-b.json"}),
            ]
        }),
    );

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(PathBuf::from("manifest.json")),
    )
    .expect("the two-trace manifest and its recordings decode");
    assert_eq!(corpus.traces.len(), 2);
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::default(),
        &mut store,
    )
    .expect("a manifest extra request body lowers for every trace");

    let bodies = bundle
        .programs
        .iter()
        .map(|program| {
            program.profiling.graph.nodes["llm_0"]
                .as_llm()
                .and_then(|node| node.request.as_ref())
                .and_then(|request| request.additional_body)
                .expect("the manifest extra request body is emitted")
        })
        .collect::<Vec<_>>();
    assert_eq!(
        bodies[0], bodies[1],
        "every trace must reference the same interned manifest extra body"
    );
    let wire = bundle
        .segments
        .bytes(bundle.segments.view(bodies[0]).unwrap())
        .unwrap();
    assert_eq!(
        wire, br#"{"manifest_owned":"shared"}"#,
        "the emitted body is the manifest's exact authored wire"
    );
}

#[test]
fn a_missing_earlier_tool_event_does_not_hide_later_tool_event_provenance() {
    let root = root();
    let mut source = recording("missing-then-present-tool-event", None, None);
    source["events"][0]["response_message"]["tool_calls"] = json!([{
        "id": "call_missing", "type": "function",
        "function": {"name": "bash", "arguments": "{\"command\":\"echo missing\"}"}
    }]);
    source["events"][0]["response_message"]["extra"]["actions"] =
        json!([{"command": "echo missing", "tool_call_id": "call_missing"}]);
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("the later tool event validates its own matching recorded action");

    assert_eq!(
        corpus.traces[0].model_actions()[0][0]
            .tool_call_id
            .as_deref(),
        Some("call_missing")
    );
    assert_eq!(
        corpus.traces[0].model_actions()[1][0]
            .tool_call_id
            .as_deref(),
        Some("call_true")
    );
}

#[test]
fn bash_tool_calls_are_detected_when_the_recorded_response_has_no_actions() {
    let root = root();
    let mut source = recording("tool-call-only", None, None);
    source["events"][1]["response_message"]["extra"]
        .as_object_mut()
        .unwrap()
        .remove("actions");
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("the recorded bash tool call is executable replay evidence");

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("detected bash tool calls lower into replay tools");

    let tool_node = bundle.programs[0]
        .profiling
        .graph
        .nodes
        .values()
        .find_map(as_recorded_tool)
        .expect("one tool node");
    assert_eq!(tool_node.commands, ["true"]);
    assert_eq!(tool_node.tool_call_ids, ["call_true"]);
    assert_eq!(
        bundle.programs[0]
            .replay
            .as_ref()
            .unwrap()
            .comparability_annotations["recorded_action_evidence"],
        json!(["openai_tool_calls"])
    );
}

#[test]
fn responses_api_function_calls_are_detected_when_actions_are_omitted() {
    let root = root();
    let mut source = recording("responses-function-call", None, None);
    let response = source["events"][1]["response_message"]
        .as_object_mut()
        .unwrap();
    response.remove("tool_calls");
    response
        .get_mut("extra")
        .and_then(serde_json::Value::as_object_mut)
        .unwrap()
        .remove("actions");
    response.insert(
        "output".into(),
        json!([{
            "type": "function_call",
            "call_id": "call_response",
            "name": "bash",
            "arguments": "{\"command\":\"pwd\"}"
        }]),
    );
    source["events"].as_array_mut().unwrap().pop();
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("the recorded Responses API function call is executable evidence");

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("detected Responses API function calls lower into replay tools");

    let tool_node = bundle.programs[0]
        .profiling
        .graph
        .nodes
        .values()
        .find_map(as_recorded_tool)
        .expect("one tool node");
    assert_eq!(tool_node.commands, ["pwd"]);
    assert_eq!(tool_node.tool_call_ids, ["call_response"]);
    assert_eq!(
        bundle.programs[0]
            .replay
            .as_ref()
            .unwrap()
            .comparability_annotations["recorded_action_evidence"],
        json!(["responses_function_calls"])
    );
}

#[test]
fn mixed_action_evidence_is_deduplicated_in_canonical_provenance_order() {
    let root = root();
    let mut source = recording("mixed-action-evidence", None, None);
    let events = source["events"].as_array_mut().unwrap();
    events[0]["response_message"] = json!({
        "role": "assistant",
        "content": "responses first",
        "output": [{
            "type": "function_call",
            "call_id": "call_responses",
            "name": "bash",
            "arguments": "{\"command\":\"pwd\"}"
        }]
    });
    events.pop();
    events.push(json!({
        "id": 4,
        "type": "model_call",
        "timestamp": 4.0,
        "duration_ns": 12,
        "provider_request": {"messages": [{"role": "user", "content": "three"}]},
        "response_message": {
            "role": "assistant",
            "content": "extra again",
            "extra": {"actions": [{"command": "echo repeated"}]}
        }
    }));
    events.push(json!({
        "id": 5,
        "type": "model_call",
        "timestamp": 5.0,
        "duration_ns": 13,
        "provider_request": {"messages": [{"role": "user", "content": "four"}]},
        "response_message": {
            "role": "assistant",
            "content": "openai last",
            "tool_calls": [{
                "id": "call_openai",
                "type": "function",
                "function": {"name": "bash", "arguments": "{\"command\":\"true\"}"}
            }]
        }
    }));
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .expect("all supported action evidence can coexist in one trace");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::new(
            true, 32_768, true, false, false, false,
        )
        .unwrap(),
        &mut store,
    )
    .expect("mixed action evidence lowers");

    assert_eq!(
        bundle.programs[0]
            .replay
            .as_ref()
            .unwrap()
            .comparability_annotations["recorded_action_evidence"],
        json!([
            "extra_actions",
            "openai_tool_calls",
            "responses_function_calls"
        ])
    );
}

#[test]
fn lowered_llm_nodes_carry_recorded_prompt_tokens_and_omit_absent_usage() {
    let root = root();
    let mut source = recording("tokens", None, None);
    // Third model call deliberately carries no usage at all: absent must stay
    // absent rather than being lowered as a fabricated zero.
    source["events"].as_array_mut().unwrap().push(json!({
        "id": 4,
        "type": "model_call",
        "timestamp": 4.0,
        "duration_ns": 12,
        "provider_request": {"messages": [{"role": "user", "content": "three"}]},
        "response_message": {"role": "assistant", "content": "three"}
    }));
    write_json(&root.path().join("recording.json"), &source);

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Recording(PathBuf::from("recording.json")),
    )
    .unwrap();

    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = super::lowering::lower_recorded_agent_corpus(
        &corpus,
        &super::lowering::BuiltinReplayRequestProfileResolver::default(),
        &mut store,
    )
    .unwrap();

    let graph = &bundle.programs[0].profiling.graph;
    let mut observed = graph
        .nodes
        .iter()
        .filter_map(|(id, node)| match node {
            aiperf_core::model::graph::model::ExecutableGraphNode::Llm(llm) => Some((
                id.clone(),
                llm.metadata
                    .get("input_tokens")
                    .and_then(serde_json::Value::as_u64),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    observed.sort();

    assert_eq!(
        observed,
        vec![
            ("llm_0".to_string(), Some(3)),
            ("llm_1".to_string(), Some(5)),
            ("llm_2".to_string(), None),
        ]
    );
}

#[test]
fn recorded_response_usage_takes_the_last_duplicate_key() {
    // A duplicated key takes the last value, as `serde_json::Value` does. A
    // derived struct instead rejects the duplicate and discards both counters.
    let response = serde_json::value::RawValue::from_string(
        r#"{"extra":{"response":{"usage":{"prompt_tokens":3,"prompt_tokens":7,"completion_tokens":2}}}}"#
            .to_owned(),
    )
    .unwrap();
    assert_eq!(
        super::schema::recorded_response_usage(&response),
        super::schema::RecordedUsage {
            prompt_tokens: Some(7),
            completion_tokens: Some(2),
        }
    );

    // The same rule applies to a duplicated intermediate object: the later
    // `extra` replaces the earlier one rather than merging with it.
    let response = serde_json::value::RawValue::from_string(
        r#"{"extra":{"response":{"usage":{"prompt_tokens":3}}},"extra":{"response":{"usage":{"completion_tokens":9}}}}"#
            .to_owned(),
    )
    .unwrap();
    assert_eq!(
        super::schema::recorded_response_usage(&response),
        super::schema::RecordedUsage {
            prompt_tokens: None,
            completion_tokens: Some(9),
        }
    );
}

#[test]
fn recorded_response_usage_ignores_array_shaped_intermediates() {
    // A derived struct accepts a sequence wherever it expects a struct, so
    // `[{"response": ...}]` would produce counters the pointer walk never
    // finds. Every intermediate must be an object.
    let absent = super::schema::RecordedUsage::default();
    for document in [
        r#"{"extra":[{"response":{"usage":{"prompt_tokens":3}}}]}"#,
        r#"{"extra":{"response":[{"usage":{"prompt_tokens":3}}]}}"#,
        r#"{"extra":{"response":{"usage":[{"prompt_tokens":3}]}}}"#,
        r#"[{"extra":{"response":{"usage":{"prompt_tokens":3}}}}]"#,
    ] {
        let response = serde_json::value::RawValue::from_string(document.to_owned()).unwrap();
        assert_eq!(
            super::schema::recorded_response_usage(&response),
            absent,
            "{document}"
        );
    }
}

#[test]
fn recorded_response_usage_keeps_the_value_readers_validation() {
    // The walk skips unread members with `IgnoredAny`, which does not enforce
    // the number-range or nesting limits a `Value` parse applies. A document
    // the `Value` reader rejected therefore yields no counters, exactly as the
    // pointer walk over a failed parse did.
    let absent = super::schema::RecordedUsage::default();
    let mut documents = vec![
        r#"{"junk":1e400,"extra":{"response":{"usage":{"prompt_tokens":3}}}}"#.to_owned(),
        format!(
            r#"{{"junk":{},"extra":{{"response":{{"usage":{{"prompt_tokens":3}}}}}}}}"#,
            "[".repeat(200) + &"]".repeat(200)
        ),
    ];
    for document in documents.drain(..) {
        assert!(
            serde_json::from_str::<serde_json::Value>(&document).is_err(),
            "the Value reader must reject {document}"
        );
        let response = serde_json::value::RawValue::from_string(document.clone()).unwrap();
        assert_eq!(
            super::schema::recorded_response_usage(&response),
            absent,
            "{document}"
        );
    }
}

fn defaults() -> serde_json::Value {
    json!({
        "config": "mixed", "step_limit": 1, "cost_limit": 0.0,
        "environment_class": "mixed", "docker_network": "none", "per_inference_timeout": 1.0,
        "fallback_max_output_tokens": 1, "temperature": 0.0, "top_p": 0.0, "top_k": 1,
        "min_p": 0.0, "stream_for_timing": true, "raw_openai_stream_for_replay_timing": true,
        "replay_max_tokens_from_recording": true, "replay_max_tokens_margin": 0,
        "extra_request_body": {}, "cross_run_cache_isolation": true, "warmup": true,
        "measurement_scope": "agent_run_only"
    })
}

fn shape() -> serde_json::Value {
    json!({
        "total_isl": 8, "isl_delta": 5, "peak_isl": 5, "total_osl": 6,
        "model_calls": 2, "tool_calls": 1, "tool_duration_ms": 4.0,
        "max_tool_call_duration_ms": 4.0, "timed_out_tool_calls": 0
    })
}

fn task(task_id: &str, recording: &str) -> serde_json::Value {
    json!({"adapter": "swebench", "family": "test", "task_id": task_id, "recording": recording})
}
