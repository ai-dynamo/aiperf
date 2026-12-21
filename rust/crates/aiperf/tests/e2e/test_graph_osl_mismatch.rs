// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A `dag_jsonl` node that never authors `max_tokens` must not report a
//! `requested_osl`/`osl_mismatch_*` value against the runtime's internal
//! dispatch default — Python's `RequestedOSLMetric` raises `NoMetricValue`
//! for an unauthored request, so a byte-exact-parity run reports nothing for
//! it either. Regression coverage for the gap where
//! `RequestMetricMetadata::requested_output_tokens_authored` defaulted to
//! `true` at every graph-node dispatch site regardless of whether the trace
//! node actually set `max_tokens`.

use crate::common;
use common::*;

use serde_json::Value;

const AUTHORED_ROOT: &str = "authored";
const UNAUTHORED_ROOT: &str = "unauthored";

fn write_dag_trace(dir: &std::path::Path) -> std::path::PathBuf {
    let lines = [
        format!(
            r#"{{"session_id":"{AUTHORED_ROOT}","turns":[{{"model":"test-chat-model","messages":[{{"role":"user","content":"authored max_tokens node"}}],"max_tokens":10}}]}}"#
        ),
        format!(
            r#"{{"session_id":"{UNAUTHORED_ROOT}","turns":[{{"model":"test-chat-model","messages":[{{"role":"user","content":"unauthored max_tokens node"}}]}}]}}"#
        ),
    ];
    let path = dir.join("osl_mismatch.dag.jsonl");
    std::fs::write(&path, lines.join("\n") + "\n").expect("write trace");
    path
}

fn find_record<'a>(records: &'a [Value], session_root: &str) -> &'a Value {
    records
        .iter()
        .find(|r| {
            // Current IDs are `phase-N::<session-root>::instance-M`.
            r["metadata"]["conversation_id"]
                .as_str()
                .is_some_and(|id| id.split("::").nth(1) == Some(session_root))
        })
        .unwrap_or_else(|| panic!("no record for session root {session_root:?}: {records:?}"))
}

#[tokio::test]
async fn test_dag_node_without_authored_max_tokens_omits_osl_mismatch() {
    let h = AIPerfHarness::new().await;
    let trace = write_dag_trace(h.artifact_dir.path());

    let r = h.run(&format!(
        "--model test-chat-model --url {} --endpoint-type chat --input-file {} \
         --custom-dataset-type dag_jsonl --num-conversations 2 --concurrency 1 \
         --workers-max 1 --use-server-token-count --ui simple",
        h.mock.url,
        trace.display(),
    ));

    assert!(r.success(), "run failed: {}", r.stderr);

    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        2,
        "expected one record per DAG root, got {records:?}"
    );

    let authored = find_record(&records, AUTHORED_ROOT);
    let unauthored = find_record(&records, UNAUTHORED_ROOT);

    // `requested_osl` itself is `MetricFlags::INTERNAL` and never appears in
    // per-record export; `osl_mismatch_diff_pct` is the visible metric that
    // depends on it, so its presence/absence is what a user would observe.
    let osl_diff = |rec: &Value| rec["metrics"]["osl_mismatch_diff_pct"]["value"].as_f64();
    assert!(
        osl_diff(authored).is_some(),
        "authored node must report osl_mismatch_diff_pct: {authored}"
    );
    assert!(
        osl_diff(unauthored).is_none(),
        "unauthored node must not report osl_mismatch_diff_pct (dispatch \
         default must not be mistaken for an authored OSL target): {unauthored}"
    );
}
