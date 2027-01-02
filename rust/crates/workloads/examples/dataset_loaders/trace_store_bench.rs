// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Internal store-memory bench for trace datasets.
//!
//! Drives the production internals directly — loader, composer, resident
//! lowering — and reports wall time, segment-store census, and process RSS at
//! each phase boundary, so store-memory changes can be measured in seconds
//! instead of through full `aiperf profile` runs.
//!
//! Usage:
//!   cargo run -p aiperf-workloads --release --example dataset_loaders_trace_store_bench -- \
//!       <trace.jsonl> [block_size] [max_rows]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::{
    DatasetFormatRegistration, LoaderRegistry, MooncakeTraceComposer, MooncakeTraceDatasetLoader,
};

/// VmRSS/VmHWM in GiB from `/proc/self/status`.
fn rss() -> (f64, f64) {
    let mut vmrss = 0.0;
    let mut vmhwm = 0.0;
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                vmrss = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0)
                    / 1_048_576.0;
            }
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                vmhwm = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0)
                    / 1_048_576.0;
            }
        }
    }
    (vmrss, vmhwm)
}

fn report(phase: &str, started: Instant, dataset: &Dataset) {
    let (vmrss, vmhwm) = rss();
    let turns: usize = dataset.conversations().iter().map(|c| c.turns.len()).sum();
    let census = dataset
        .segments()
        .census()
        .map(|c| c.to_string())
        .unwrap_or_else(|| "census unavailable".to_string());
    println!(
        "phase={phase} wall_s={:.2} rss={vmrss:.2}GiB hwm={vmhwm:.2}GiB conversations={} turns={turns}",
        started.elapsed().as_secs_f64(),
        dataset.conversations().len(),
    );
    println!("  store: {census}");
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> aiperf_workloads::dataset::Result<()> {
    let inline = std::env::args().any(|arg| arg == "--inline");
    let mut args = std::env::args().skip(1).filter(|arg| arg != "--inline");
    let trace = args.next().map(PathBuf::from).unwrap_or_else(|| {
        eprintln!("usage: trace_store_bench <trace.jsonl> [block_size] [max_rows] [--inline]");
        std::process::exit(2);
    });
    let block_size: u64 = args
        .next()
        .as_deref()
        .unwrap_or("128")
        .parse()
        .unwrap_or_else(|_| {
            eprintln!("block_size must be a positive integer");
            std::process::exit(2);
        });
    let max_rows: Option<usize> = args.next().and_then(|v| v.parse().ok());

    let mut registry = LoaderRegistry::new();
    registry.register(DatasetFormatRegistration::new(
        Arc::new(MooncakeTraceDatasetLoader),
        Arc::new(MooncakeTraceComposer),
    ))?;

    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
    compose
        .format_options
        .insert("block_size".into(), serde_json::json!(block_size));
    if inline {
        compose.inline_message_lowerer =
            aiperf_core::endpoints::ShapeLowerer::for_descriptor_id("chat").map(|lowerer| {
                Arc::new(lowerer) as Arc<dyn aiperf_core::endpoints::TurnMessageLowerer>
            });
    }

    let mut load = LoadConfig::new(DatasetSource::Path(trace.clone()));
    load.max_rows = max_rows;

    let tokenizer = TiktokenTokenizer::builtin();

    let t0 = Instant::now();
    let mut dataset = registry
        .build_dataset(Some("mooncake_trace"), &load, &compose, &tokenizer)
        .await?;
    report("loaded+composed", t0, &dataset);

    // The resident body-plan precompute against the builtin chat endpoint, the
    // phase expected to stay flat.
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat")
        .map_err(|e| aiperf_workloads::dataset::DatasetError::Validation(e.to_string()))?;
    let prepared = aiperf_core::endpoints::EndpointRegistry::builtin()
        .and_then(|registry| {
            registry.prepare(
                &endpoint_id,
                aiperf_core::endpoints::RawEndpointConfig::default(),
            )
        })
        .map_err(|e| aiperf_workloads::dataset::DatasetError::Validation(e.to_string()))?;
    let t2 = Instant::now();
    dataset
        .lower_programs(prepared.as_ref(), "model")
        .map_err(|e| aiperf_workloads::dataset::DatasetError::Validation(e.to_string()))?;
    report("body-plans", t2, &dataset);

    Ok(())
}
