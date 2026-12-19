// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-latency engine with independent stored records and callback corruption.

use super::seam::*;
use std::collections::BTreeMap;

pub(super) fn at(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

pub(super) fn evidence() -> EngineEvidence {
    EngineEvidence {
        format: "a2d-fixed-engine".into(),
        body: serde_json::json!({"latency_ns": 100}),
    }
}

pub(super) fn participant(document: &str) -> HostedWorkload {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap_or_else(|error| panic!("preparation: {error:?}"))
    .participant(HostDisclosure {
        label: "A2d fixed-latency fake engine".into(),
        facts: BTreeMap::new(),
    })
    .unwrap_or_else(|error| panic!("participant: {error:?}"))
}

pub(super) fn document(dir: &std::path::Path) -> String {
    serde_json::json!({
        "schemaVersion": "2.0",
        "randomSeed": 17,
        "benchmark": {
            "model": "mock-model",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
            "tokenizer": {"name": "builtin"},
            "dataset": {"type": "synthetic", "entries": 1, "prompts": {"isl": 4, "osl": 2}},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            "artifacts": {"dir": dir}
        }
    })
    .to_string()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct EngineRecord {
    pub(super) id: RequestId,
    pub(super) status: TerminalStatus,
    pub(super) end: SimInstant,
    pub(super) output: u32,
}

pub(super) fn digest(records: &[EngineRecord]) -> EngineLedgerDigest {
    let mut builder = LedgerDigestBuilder::new();
    for record in records {
        builder
            .record(record.id, record.status, record.end, record.output)
            .unwrap();
    }
    builder.finish()
}

pub(super) fn start_one(work: &mut HostedWorkload) -> (Vec<Observation>, Vec<EngineRecord>) {
    let batch = work
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .expect("start");
    assert!(batch.cancels.is_empty());
    assert_eq!(
        batch.submits.len(),
        1,
        "fixture must actually submit to the engine"
    );
    let (facts, records) = complete_batch(0, batch, work);
    assert_eq!(
        records[0].output, 2,
        "token-drop mutation requires two actual tokens"
    );
    (facts, records)
}

pub(super) fn complete_batch(
    now: i64,
    batch: StepOutput,
    work: &mut HostedWorkload,
) -> (Vec<Observation>, Vec<EngineRecord>) {
    let batch = super::super::zero_delay_host(batch, work);
    assert!(
        batch.cancels.is_empty(),
        "fixed engine fixture has no cancellations"
    );
    let mut facts = Vec::new();
    let mut records = Vec::new();
    for request in batch.submits {
        let end = at(now + 100);
        facts.push(Observation::Admitted {
            id: request.id,
            at: at(now),
            reused_tokens: 0,
        });
        for token in 0..request.max_output_tokens {
            facts.push(Observation::Token {
                id: request.id,
                at: end,
                token_id: 1000 + token,
            });
        }
        facts.push(Observation::Terminal {
            id: request.id,
            at: end,
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: at(now),
                input_tokens: request.prompt.ids.len() as u32,
            },
            usage: Usage::default(),
            cause: None,
        });
        records.push(EngineRecord {
            id: request.id,
            status: TerminalStatus::Completed,
            end,
            output: request.max_output_tokens,
        });
    }
    (facts, records)
}
