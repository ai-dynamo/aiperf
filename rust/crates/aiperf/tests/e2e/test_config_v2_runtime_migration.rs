// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf config validate` surfaces the Config-v2 runtime-section parity
//! contract to the operator
//! holding the terminal: an intentionally-retired oracle runtime key fails
//! closed with a migration error that names the key and why it has no native
//! home, while a near-miss spelling keeps the generic unknown-field
//! rejection, so a deliberate removal is never indistinguishable from a typo.

use crate::common;

use std::process::Command;

use common::exec_binary;

/// The smallest otherwise-valid Config-v2 document with `runtime_yaml`
/// spliced in verbatim (`runtime:\n    <key>: ...` for the benchmark
/// placement, or a root-level block for the envelope placement).
fn write_config(
    dir: &std::path::Path,
    name: &str,
    runtime_yaml: &str,
    envelope: bool,
) -> std::path::PathBuf {
    let benchmark = "benchmark:\n  model: gpt-4\n  endpoint:\n    url: http://localhost:8000\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 1\n";
    let document = if envelope {
        format!("schemaVersion: \"2.0\"\n{runtime_yaml}{benchmark}")
    } else {
        format!("schemaVersion: \"2.0\"\n{benchmark}  {runtime_yaml}")
    };
    let path = dir.join(name);
    std::fs::write(&path, document).expect("write Config-v2 fixture");
    path
}

/// Run `aiperf config validate <path>` with no server and no tokenizer;
/// decode failures must never reach either.
fn validate(path: &std::path::Path) -> std::process::Output {
    Command::new(exec_binary())
        .arg("config")
        .arg("validate")
        .arg(path)
        .output()
        .expect("spawn aiperf config validate")
}

#[test]
fn config_validate_names_a_retired_oracle_runtime_key_at_the_benchmark_level() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    // The camelCase spelling the frozen schema and the operator CRDs still
    // advertise.
    let path = write_config(
        dir.path(),
        "retired-benchmark.yaml",
        "runtime:\n    recordProcessors: 2\n",
        false,
    );

    let output = validate(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a Python AIPerf runtime key must fail validation:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&output.stdout),
    );
    assert!(
        stderr.contains("aiperf: config invalid"),
        "the invalid-config header must precede the detail: {stderr}"
    );
    assert!(
        stderr.contains("Python AIPerf runtime key `recordProcessors`"),
        "the migration error must name the authored key: {stderr}"
    );
    assert!(
        stderr.contains("benchmark.runtime"),
        "the migration error must name the section: {stderr}"
    );
    assert!(
        stderr.contains("record-processor thread count is selected by the native runtime"),
        "the migration error must carry the guidance: {stderr}"
    );
    assert!(
        !stderr.contains("unknown field"),
        "a deliberate removal must not degrade to the typo signal: {stderr}"
    );
}

#[test]
fn config_validate_names_a_retired_oracle_runtime_key_at_the_envelope_level() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "retired-envelope.yaml",
        "runtime:\n  workersPerPod: 4\n",
        true,
    );

    let output = validate(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a Python AIPerf runtime key must fail validation: {stderr}"
    );
    assert!(
        stderr.contains("Python AIPerf runtime key `workersPerPod`"),
        "the migration error must name the authored key: {stderr}"
    );
    assert!(
        stderr.contains("decode Config-v2 authoring at `runtime`"),
        "the envelope placement must be named: {stderr}"
    );
    assert!(
        stderr.contains("pod packing"),
        "the migration error must carry the guidance: {stderr}"
    );
}

/// The Python controller's `ProxyManager` hosted the ZMQ XPUB/XSUB,
/// DEALER/ROUTER, and PUSH/PULL proxies. The oracle authored their ports in
/// the root `runtime.communication` block (`src/aiperf/config/runtime.py` and
/// `src/aiperf/config/comm/build.py` at the pinned oracle
/// `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`); `proxy_manager.py`
/// is the consumer. The native port retired that transport, so the section is
/// a deliberate removal: it must be refused *by name* with the migration
/// guidance, never accepted and silently ignored. A silent no-op here would
/// let an operator believe the proxy-manager lifecycle was running when no
/// proxy exists at all.
///
/// Native Config-v2 accepts `runtime` at the document root and
/// at `benchmark.runtime`, and the oracle's block is a root section, so pin
/// the refusal at both placements.
#[test]
fn config_validate_names_the_retired_zmq_proxy_manager_communication_section() {
    for envelope in [true, false] {
        let dir = tempfile::tempdir().expect("create fixture directory");
        let path = write_config(
            dir.path(),
            if envelope {
                "retired-communication-envelope.yaml"
            } else {
                "retired-communication.yaml"
            },
            "runtime:\n    communication:\n      type: tcp\n      event_bus_proxy: {frontend_port: 5555, backend_port: 5556}\n",
            envelope,
        );

        let output = validate(&path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(1),
            "the retired ZMQ proxy-manager section must fail validation \
             (envelope={envelope}): {stderr}"
        );
        assert!(
            stderr.contains("Python AIPerf runtime key `communication`"),
            "the migration error must name the authored key \
             (envelope={envelope}): {stderr}"
        );
        assert!(
            stderr.contains("there is no inter-process communication section"),
            "the migration error must carry the retirement guidance \
             (envelope={envelope}): {stderr}"
        );
        assert!(
            !stderr.contains("unknown field"),
            "a deliberate removal must not degrade to the typo signal \
             (envelope={envelope}): {stderr}"
        );
    }
}

#[test]
fn config_validate_keeps_the_typo_signal_for_a_near_miss_spelling() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    // Singular `recordProcessor` matches no retired-key table entry.
    let path = write_config(
        dir.path(),
        "typo.yaml",
        "runtime:\n    recordProcessor: 2\n",
        false,
    );

    let output = validate(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unknown runtime key must fail validation: {stderr}"
    );
    assert!(
        stderr.contains("unknown field"),
        "a typo must keep the generic unknown-field rejection: {stderr}"
    );
    assert!(
        !stderr.contains("Python AIPerf runtime key"),
        "a typo must not be mistaken for a deliberate removal: {stderr}"
    );
}
