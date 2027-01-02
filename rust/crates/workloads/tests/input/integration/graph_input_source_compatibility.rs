// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Downstream source-compatibility fixture for public graph-input extensions.

use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_core::config::model::workload_kind::builtin_graph_formats;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::value::RawValue;
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputContext,
    aiperf_workloads::input::graph_input::PreparedRunnerGraphInput,
};

#[derive(Debug, Default)]
struct ExternalResolver {
    loads: AtomicUsize,
}

#[async_trait(?Send)]
impl GraphInputAdapterResolver for ExternalResolver {
    fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
        Ok(())
    }

    async fn load(
        &self,
        _raw: &RawValue,
        _context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.loads.fetch_add(1, Ordering::Relaxed);
        Err(anyhow!("compile-only compatibility fixture"))
    }
}

fn minimal_context_literal(tokenizer: &dyn TextTokenizer) -> GraphInputContext<'_> {
    GraphInputContext {
        tokenizer,
        run_random_seed: Some(7),
        load_timing: None,
    }
}

#[tokio::test]
async fn public_graph_input_extensions_compile_and_forward() {
    let tokenizer = TiktokenTokenizer::builtin();
    let context = minimal_context_literal(&tokenizer);
    let raw = serde_json::value::to_raw_value(&serde_json::json!({"format": "dag_jsonl"}))
        .expect("raw graph input");
    let resolver = ExternalResolver::default();
    let formats: &[&str] = builtin_graph_formats();

    assert_eq!(formats.len(), 11);
    assert!(formats.contains(&"agentic_mooncake"));
    assert!(formats.contains(&"applied_compute_agentic"));
    assert!(formats.contains(&"aiperf_trace"));
    assert!(formats.contains(&"tracelab"));
    assert!(formats.contains(&"generated_agent"));
    assert!(formats.contains(&"agentic_mooncake"));
    assert!(formats.contains(&"applied_compute_agentic"));
    assert!(
        resolver
            .load_for_endpoint(&raw, &context, "chat")
            .await
            .is_err()
    );
    assert_eq!(resolver.loads.load(Ordering::Relaxed), 1);
}

#[test]
fn aiperf_trace_remains_a_built_in_graph_input() {
    assert!(
        BuiltinRunnerGraphInputAdapterResolver::new()
            .supported_formats()
            .contains(&"aiperf_trace")
    );
}
