// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native config-file → inference → three exact JSON artifacts and W&B upload.
//! Exact carriage begins at the ordered authoring tree's canonical JSON emission,
//! not the physical config-file bytes.
//! W&B ConfigItems separately normalize scalars/formatting; only their bare wide
//! integers, not authored whitespace or escape spelling, are exact there.

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use prost::Message;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::common::*;

// WEKA requires the core trace/leaf fields and rejects unknown root/leaf keys.
// `totals` is an accepted open object; keep the hash identities small and put
// the adjacent >u64 loss witnesses in that object, not an unchecked schema slot.
const RECORDS: &str = r#"[
  { "id": "trace-\u0041", "models": ["test-model"], "block_size": 64,
    "hash_id_scope": "local", "totals": { "\u0077ide":18446744073709551616, "label":"\u0061\/b", "exponent":1e2 },
    "requests": [{"t":0.0,"type":"n","model":"test-model","in":64,"out":4,"hash_ids":[10],"input_types":["text"],"output_types":["text"]}] },
  { "id": "trace-B", "models": ["test-model"], "block_size": 64,
    "hash_id_scope": "local", "totals": { "wide":18446744073709551617, "label":"a/b", "exponent":1e2 },
    "requests": [{"t":0.0,"type":"n","model":"test-model","in":64,"out":4,"hash_ids":[11],"input_types":["text"],"output_types":["text"]}] }
]"#;

// Independent literal at the resolved typed-RawValue boundary: ordered keys and
// bare wide digits survive; source whitespace, string escapes and 1e2 normalize.
// Never compute this oracle with the authoring tree or artifact serializer.
const EXPECTED_RESOLVED_RECORDS: &str = concat!(
    r#"[{"id":"trace-A","models":["test-model"],"block_size":64,"hash_id_scope":"local","totals":{"wide":18446744073709551616,"label":"a/b","exponent":100.0},"requests":[{"t":0.0,"type":"n","model":"test-model","in":64,"out":4,"hash_ids":[10],"input_types":["text"],"output_types":["text"]}]},"#,
    r#"{"id":"trace-B","models":["test-model"],"block_size":64,"hash_id_scope":"local","totals":{"wide":18446744073709551617,"label":"a/b","exponent":100.0},"requests":[{"t":0.0,"type":"n","model":"test-model","in":64,"out":4,"hash_ids":[11],"input_types":["text"],"output_types":["text"]}]}]"#,
);

#[derive(Deserialize)]
struct InputConfig {
    datasets: Vec<Dataset>,
}

#[derive(Deserialize)]
struct Dataset {
    records: Box<RawValue>,
}

#[derive(Deserialize)]
struct Artifact {
    input_config: InputConfig,
}

#[derive(Deserialize)]
struct TraceIdentity {
    id: String,
    totals: BTreeMap<String, Box<RawValue>>,
}

fn assert_wide_record_tokens(raw: &str) {
    let traces: Vec<TraceIdentity> =
        serde_json::from_str(raw).expect("trace identities and raw totals");
    assert_eq!(traces.len(), 2);
    let observed: Vec<_> = traces
        .iter()
        .map(|trace| (trace.id.as_str(), trace.totals["wide"].get()))
        .collect();
    assert_eq!(
        observed,
        [
            ("trace-A", "18446744073709551616"),
            ("trace-B", "18446744073709551617"),
        ],
        "bare adjacent tokens stay distinct, never compared as rounded Value numbers"
    );
}

// Independent receive-only subset of wandb_internal.proto: Record.run=17,
// RunRecord.config=4, ConfigRecord.update=1, ConfigItem.key=1/value_json=16.
// The CLI already depends on prost; no writer or new exporter dependency is used.
#[derive(Clone, PartialEq, Message)]
struct WireRecord {
    #[prost(int64, tag = "1")]
    num: i64,
    #[prost(message, optional, tag = "17")]
    run: Option<WireRun>,
    #[prost(message, optional, tag = "18")]
    exit: Option<WireExit>,
}

#[derive(Clone, PartialEq, Message)]
struct WireRun {
    #[prost(message, optional, tag = "4")]
    config: Option<WireConfig>,
}

#[derive(Clone, PartialEq, Message)]
struct WireConfig {
    #[prost(message, repeated, tag = "1")]
    update: Vec<WireConfigItem>,
}

#[derive(Clone, PartialEq, Message)]
struct WireConfigItem {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "16")]
    value_json: String,
}

#[derive(Clone, PartialEq, Message)]
struct WireExit {
    #[prost(int32, tag = "1")]
    exit_code: i32,
}

/// Decode the actual mock-upload bytes, including block padding, fragmented
/// protobuf records and independent IEEE CRC-32 checks. Never substring-scan an
/// escaped protobuf/JSON string and call that the producer's config_json.
fn captured_wandb_config(bytes: &[u8]) -> Vec<WireConfigItem> {
    const BLOCK: usize = 32768;
    assert!(bytes.len() >= 7 && bytes.len() <= 4 * 1024 * 1024);
    assert_eq!(&bytes[..7], b":W&B\xe1\xbe\x00");
    let mut records = Vec::new();
    let mut fragment: Option<Vec<u8>> = None;
    let mut pos = 7;
    while pos < bytes.len() {
        let remaining = BLOCK - pos % BLOCK;
        if remaining < 7 {
            let padding = bytes
                .get(pos..pos + remaining)
                .expect("complete block padding");
            assert!(padding.iter().all(|byte| *byte == 0));
            pos += remaining;
            continue;
        }
        let header = bytes.get(pos..pos + 7).expect("complete frame header");
        let checksum = u32::from_le_bytes(header[..4].try_into().unwrap());
        let len = usize::from(u16::from_le_bytes(header[4..6].try_into().unwrap()));
        let kind = header[6];
        assert!(len + 7 <= remaining, "frame does not cross a block");
        let data = bytes
            .get(pos + 7..pos + 7 + len)
            .expect("complete frame body");
        let mut crc = u32::MAX;
        for byte in std::iter::once(kind).chain(data.iter().copied()) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
            }
        }
        assert_eq!(checksum, !crc, "received frame checksum");
        let complete = match kind {
            1 => {
                assert!(fragment.is_none(), "FULL cannot interrupt a fragment");
                Some(data.to_vec())
            }
            2 => {
                assert!(fragment.replace(data.to_vec()).is_none(), "one FIRST");
                None
            }
            3 => {
                fragment
                    .as_mut()
                    .expect("MIDDLE follows FIRST")
                    .extend_from_slice(data);
                None
            }
            4 => {
                let mut body = fragment.take().expect("LAST follows FIRST");
                body.extend_from_slice(data);
                Some(body)
            }
            _ => panic!("invalid datastore frame type {kind}"),
        };
        if let Some(body) = complete {
            let record = WireRecord::decode(body.as_slice()).expect("received datastore protobuf");
            assert_eq!(record.num, records.len() as i64 + 1);
            records.push(record);
        }
        pos += 7 + len;
    }
    assert!(fragment.is_none(), "no truncated fragmented record");
    assert_eq!(
        records
            .iter()
            .filter(|record| record.exit.is_some())
            .count(),
        1
    );
    assert_eq!(records.last().unwrap().exit.as_ref().unwrap().exit_code, 0);
    let mut runs = records.into_iter().filter_map(|record| record.run);
    let run = runs.next().expect("actual W&B RunRecord");
    assert!(runs.next().is_none(), "one RunRecord");
    run.config.expect("actual run config").update
}

#[tokio::test]
async fn native_cli_inline_records_keep_exact_json_artifacts_and_wandb_wide_tokens() {
    const CAPACITY: usize = 64;
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        request_capture_capacity: CAPACITY,
        ..Default::default()
    })
    .await;
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("exact-records.json");
    // Supply real strict-JSON escapes, whitespace and exponent syntax. The
    // ordered authoring tree may normalize those before typed RawValue capture;
    // its independent literal above, not these physical bytes, anchors artifacts.
    let source = format!(
        r#"{{"schemaVersion":"2.0","randomSeed":42,"benchmark":{{"model":"test-model","tokenizer":{{"name":"builtin"}},"endpoint":{{"url":"{}","type":"chat","streaming":true}},"dataset":{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{}},"records":{RECORDS}}},"phases":{{"type":"concurrency","concurrency":1,"sessions":2}},"artifacts":{{"records":["jsonl"],"raw":true,"autoPlot":false}},"gpuTelemetry":{{"enabled":false}}}},"runtime":{{"workers":1,"ui":"none"}}}}"#,
        h.mock.url
    );
    std::fs::write(&config, &source).unwrap();
    // Pin the supplied JSON member itself before invoking the real CLI loader.
    let supplied: BTreeMap<String, Box<RawValue>> = serde_json::from_str(&source).unwrap();
    #[derive(Deserialize)]
    struct AuthoredBenchmark {
        dataset: Dataset,
    }
    let supplied: AuthoredBenchmark = serde_json::from_str(supplied["benchmark"].get()).unwrap();
    assert_eq!(supplied.dataset.records.get(), RECORDS);
    assert_wide_record_tokens(RECORDS);
    assert_wide_record_tokens(EXPECTED_RESOLVED_RECORDS);
    assert_ne!(RECORDS, EXPECTED_RESOLVED_RECORDS);
    // Ordinary scalar/content parity only; the independent raw-token assertions
    // above own numeric identity, which this Value comparison cannot establish.
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(RECORDS).unwrap(),
        serde_json::from_str::<serde_json::Value>(EXPECTED_RESOLVED_RECORDS).unwrap(),
    );

    let validated = Command::new(exec_binary())
        .args(["config", "validate"])
        .arg(&config)
        .output()
        .expect("native config validate");
    assert!(
        validated.status.success(),
        "schema-valid inline trace precondition: {validated:?}"
    );
    h.mock.state.clear_request_captures();
    let result = h.run_env_without(
        &format!(
            "--config '{}' --tokenizer builtin --export-level raw --ui none \
             --slice-duration 3600 --server-metrics {}/metrics --server-metrics-formats json \
             --wandb-project mock-project --wandb-entity mock-team \
             --wandb-run-name exact-records --wandb-sync-url {}/api/wandb/runs",
            config.display(),
            h.mock.url,
            h.mock.url
        ),
        &[],
        &["WANDB_API_KEY"],
    );
    assert!(result.success(), "{}", result.output());
    let raw = result.artifacts.raw_records();
    let metrics = result.artifacts.jsonl();
    assert_eq!(raw.len(), 2, "two actual inline trace requests");
    assert_eq!(metrics.len(), 2);
    let captures = h.mock.state.request_captures();
    assert!(
        captures.len() < CAPACITY,
        "capture store must not evict evidence"
    );
    let inference: Vec<_> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(
        inference.len(),
        2,
        "genuine HTTP inference, not only config export"
    );
    let metrics_by_id = records_by_request_id(&metrics, "metrics");
    let mut seen = BTreeSet::new();
    for record in &raw {
        let id = record["metadata"]["x_request_id"].as_str().unwrap();
        let uuid = uuid::Uuid::parse_str(id).expect("real request UUID");
        assert!(!uuid.is_nil() && seen.insert(uuid));
        assert_eq!(record["status"], 200);
        assert!(record["error"].is_null());
        assert!(
            record["responses"]
                .as_array()
                .is_some_and(|rows| !rows.is_empty())
        );
        assert!(metrics_by_id[id]["error"].is_null());
        let matching: Vec<_> = inference
            .iter()
            .filter(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
            .collect();
        assert_eq!(matching.len(), 1, "wire/raw/metric UUID identity");
        let body: serde_json::Value = serde_json::from_slice(&matching[0].body).unwrap();
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["max_completion_tokens"], 4);
        assert!(!body["messages"].as_array().unwrap().is_empty());
        assert_eq!(record["payload"], body, "actual captured request body");
    }
    assert!(!result.artifacts.json()["request_latency"].is_null());
    assert!(
        result.artifacts.server_metrics_json()["summary"]["endpoints_successful"]
            .as_array()
            .is_some_and(|endpoints| !endpoints.is_empty())
    );

    let uploads = h.mock.state.observability.wandb_runs();
    assert_eq!(uploads.len(), 1);
    assert_eq!(uploads[0].project, "mock-project");
    assert_eq!(uploads[0].entity.as_deref(), Some("mock-team"));
    let config_items = captured_wandb_config(&uploads[0].body);
    let datasets: Vec<_> = config_items
        .iter()
        .filter(|item| item.key == "datasets")
        .collect();
    assert_eq!(
        datasets.len(),
        1,
        "the actual top-level datasets ConfigItem"
    );
    let datasets: Vec<Dataset> = serde_json::from_str(&datasets[0].value_json).unwrap();
    assert_eq!(datasets.len(), 1);
    let normalized_records = datasets[0].records.get();
    assert_wide_record_tokens(normalized_records);
    assert_ne!(
        normalized_records, RECORDS,
        "W&B ConfigItem normalization is intentional"
    );
    let normalized: Vec<TraceIdentity> = serde_json::from_str(normalized_records).unwrap();
    assert_eq!(normalized[0].totals["label"].get(), r#""a/b""#);
    assert_eq!(normalized[0].totals["exponent"].get(), "100.0");

    let mut artifact_records = Vec::new();
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf_timeslices.json",
        "server_metrics_export.json",
    ] {
        let text = std::fs::read_to_string(result.artifacts.dir.join(name)).unwrap();
        if name == "profile_export_aiperf_timeslices.json" {
            let view: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert!(
                view["timeslices"]
                    .as_array()
                    .is_some_and(|rows| !rows.is_empty())
            );
        }
        let artifact: Artifact = serde_json::from_str(&text).unwrap();
        assert_eq!(artifact.input_config.datasets.len(), 1, "{name}");
        let records = artifact
            .input_config
            .datasets
            .into_iter()
            .next()
            .unwrap()
            .records;
        assert_wide_record_tokens(records.get());
        artifact_records.push((name, records.get().to_owned()));
    }
    assert_eq!(
        artifact_records,
        [
            (
                "profile_export_aiperf.json",
                EXPECTED_RESOLVED_RECORDS.to_owned()
            ),
            (
                "profile_export_aiperf_timeslices.json",
                EXPECTED_RESOLVED_RECORDS.to_owned()
            ),
            (
                "server_metrics_export.json",
                EXPECTED_RESOLVED_RECORDS.to_owned()
            ),
        ],
        "all three real JSON artifacts retain the independent literal resolved records bytes after documented config-file normalization"
    );
}
