// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cold-cost isolation for the pieces `export_for_run` runs during admission.
//!
//! The sub-phase breakdown attributes ~25 ms of the cold static-admission
//! interval to `export_for_run`. This benchmark isolates the candidate
//! one-time costs inside it so an optimization targets the actual source rather than
//! the whole function.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf --bench redact_cold --features bench-support
//! ```

use std::time::Instant;

use serde_json::Value;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown redact_cold argument");
    }

    // A URL shaped like the bench's authored endpoint: no userinfo, no query.
    let url = "http://127.0.0.1:9/v1/chat/completions";
    let started = Instant::now();
    let redacted = aiperf_core::model::exchange::redact::redact_url(url);
    let cold_redact_url = started.elapsed().as_nanos();
    assert_eq!(redacted, url, "a credential-free URL must be byte-stable");

    let started = Instant::now();
    let again = aiperf_core::model::exchange::redact::redact_url(url);
    let warm_redact_url = started.elapsed().as_nanos();
    assert_eq!(again, url);

    // A URL carrying credentials, so the same regexes actually rewrite.
    let credentialed = "http://user:secret@example.com/v1?api_key=sk-abc";
    let started = Instant::now();
    let redacted = aiperf_core::model::exchange::redact::redact_url(credentialed);
    let cold_redact_credentialed = started.elapsed().as_nanos();
    assert!(!redacted.contains("secret") && !redacted.contains("sk-abc"));

    // The whole config redaction pass, on a config shaped like the bench run.
    let mut config = representative_config();
    let started = Instant::now();
    aiperf_core::config::redact::redact_input_config(&mut config);
    let cold_redact_config = started.elapsed().as_nanos();

    let mut config = representative_config();
    let started = Instant::now();
    aiperf_core::config::redact::redact_input_config(&mut config);
    let warm_redact_config = started.elapsed().as_nanos();

    // The reference-order walk the export projection uses.
    let mut config = representative_config();
    let started = Instant::now();
    aiperf_core::model::report::input_config::order_like_reference(&mut config);
    let cold_order = started.elapsed().as_nanos();
    let mut config = representative_config();
    let started = Instant::now();
    aiperf_core::model::report::input_config::order_like_reference(&mut config);
    let warm_order = started.elapsed().as_nanos();

    // `mlflow_params_for_run` redacts the authored CLI command through the
    // diagnostic stack, which is the other candidate one-time cost.
    let command = "aiperf profile --model openai/gpt-oss-120b --endpoint-type chat \
                   --streaming --input-file /tmp/single_turn.jsonl --custom-dataset-type \
                   single_turn --num-conversations 30 --random-seed 24184 --dry-run";
    let started = Instant::now();
    let redacted = aiperf_core::model::exchange::redact::redact_cli_command(command);
    let cold_redact_cli = started.elapsed().as_nanos();
    let started = Instant::now();
    let again = aiperf_core::model::exchange::redact::redact_cli_command(command);
    let warm_redact_cli = started.elapsed().as_nanos();
    assert_eq!(redacted, again, "CLI redaction must be deterministic");

    println!(
        "{{\"cold_redact_url\":{cold_redact_url},\"warm_redact_url\":{warm_redact_url},\
         \"cold_redact_credentialed\":{cold_redact_credentialed},\
         \"cold_redact_config\":{cold_redact_config},\"warm_redact_config\":{warm_redact_config},\
         \"cold_order\":{cold_order},\"warm_order\":{warm_order},\
         \"cold_redact_cli\":{cold_redact_cli},\"warm_redact_cli\":{warm_redact_cli}}}"
    );
}

/// A config object with the sections `redact_input_config` walks.
fn representative_config() -> Value {
    serde_json::json!({
        "endpoint": {
            "type": "chat",
            "urls": ["http://127.0.0.1:9/v1/chat/completions"],
            "api_key": "sk-not-a-real-key",
            "headers": {"Authorization": "Bearer sk-not-a-real-key", "X-Trace": "keep"},
            "extra": {},
            "streaming": true
        },
        "models": {"strategy": "round_robin", "items": [{"name": "openai/gpt-oss-120b"}]},
        "datasets": [{
            "type": "file",
            "path": "/tmp/single_turn.jsonl",
            "sampling": "sequential",
            "options": {}
        }],
        "phases": [{"name": "profiling", "type": "poisson", "rate": 5.0}],
        "server_metrics": {"urls": []},
        "gpu_telemetry": {"urls": []}
    })
}
