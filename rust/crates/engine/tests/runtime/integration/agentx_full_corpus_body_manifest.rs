// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline body export from an `aiperf cache create` prepared archive.
//! This fixture-producing test is not a live benchmark or a parity verdict;
//! compare its complete coordinate/hash manifest with the designated oracle.

use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::base_trace_id;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_workloads::dataset::request::EndpointRequestMaterializer;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::agentx_full_corpus::{
    BENCHMARK_ID, MODEL, create_output, marked_session, required_path, restore_dataset,
};

#[derive(Serialize)]
struct BodyRow<'a> {
    conversation_id: &'a str,
    turn_index: usize,
    phase: &'a str,
    recycle_pass: i64,
    wire_sha256: String,
    wire_bytes: usize,
}

#[test]
#[ignore = "requires a pinned full-corpus prepared archive and fresh output paths"]
fn export_body_manifest_from_canonical_snapshot() -> Result<()> {
    let archive_path = required_path("AIPERF_AGENTX_BODY_ARCHIVE")?;
    let output_path = required_path("AIPERF_AGENTX_BODY_MANIFEST")?;
    let summary_path = required_path("AIPERF_AGENTX_BODY_SUMMARY")?;
    let mut output = BufWriter::with_capacity(1024 * 1024, create_output(&output_path)?);
    let mut summary_file = create_output(&summary_path)?;
    let started = Instant::now();
    let (mut prepared, config_digest) = restore_dataset(&archive_path, started)?;
    let endpoint = EndpointRegistry::builtin()?.prepare(
        &RegistryId::new("chat")?,
        RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: false,
            ..RawEndpointConfig::default()
        },
    )?;
    eprintln!(
        "agentx body proof: binding programs elapsed={:?}",
        started.elapsed()
    );
    Arc::get_mut(&mut prepared.dataset)
        .context("restored dataset unexpectedly has another owner")?
        .lower_programs(endpoint.as_ref(), MODEL)?;
    let dataset = prepared.dataset;
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(dataset.clone());
    let mut conversations: Vec<_> = dataset
        .conversations()
        .iter()
        .map(|conversation| (conversation.session_id.clone(), conversation.turns.len()))
        .collect();
    conversations.sort_by(|left, right| left.0.cmp(&right.0));
    let turns: usize = conversations.iter().map(|(_, count)| count).sum();
    ensure!(
        turns > 0,
        "full-corpus body proof selected no authored turns"
    );
    let workers = std::env::var("AIPERF_AGENTX_BODY_WORKERS")
        .map(|value| value.parse::<usize>())
        .unwrap_or(Ok(32))?;
    ensure!(
        (1..=64).contains(&workers),
        "body workers must be in 1..=64"
    );
    let workers = workers.min(conversations.len());
    let next = AtomicUsize::new(0);
    let completed = AtomicU64::new(0);
    let wire_total = AtomicU64::new(0);
    let manifest_bytes = AtomicUsize::new(0);
    eprintln!(
        "agentx body proof: exporting workers={workers} turns={turns} elapsed={:?}",
        started.elapsed()
    );
    // Sessions and request bodies stay worker-local. The immutable resident
    // corpus is shared once; bounded hash rows are merged in source order.
    let mut chunks = std::thread::scope(|scope| -> Result<Vec<(usize, Vec<u8>)>> {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, Vec<u8>)>> {
                    let mut chunks = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some((id, turn_count)) = conversations.get(index) else {
                            break;
                        };
                        let mut encoded_rows = Vec::new();
                        for recycle_pass in [0, 1] {
                            let marker = build_cache_bust_marker(
                                BENCHMARK_ID,
                                recycle_pass,
                                0,
                                base_trace_id(id.as_str()),
                                CacheBustTarget::FirstTurnPrefix,
                            )
                            .context("first-turn-prefix marker is absent")?;
                            for (phase, name) in [
                                (CreditPhase::Warmup, "warmup"),
                                (CreditPhase::Profiling, "profiling"),
                            ] {
                                let mut session = marked_session(&view, id.clone(), &marker)?;
                                for turn_index in 0..*turn_count {
                                    session.advance_to(turn_index)?;
                                    let request = session.materialize_prepared(
                                        &EndpointRequestMaterializer,
                                        endpoint.as_ref(),
                                        MODEL,
                                        phase,
                                        &Overrides::new(),
                                        if phase == CreditPhase::Warmup {
                                            NonZeroU32::new(1)
                                        } else {
                                            None
                                        },
                                    )?;
                                    let wire = request.body.to_wire()?;
                                    let row = BodyRow {
                                        conversation_id: id.as_str(),
                                        turn_index,
                                        phase: name,
                                        recycle_pass,
                                        wire_sha256: format!("{:x}", Sha256::digest(&wire)),
                                        wire_bytes: wire.len(),
                                    };
                                    let encoded = serde_json::to_vec(&row)?;
                                    let size = encoded.len() + 1;
                                    let previous =
                                        manifest_bytes.fetch_add(size, Ordering::Relaxed);
                                    ensure!(
                                        previous + size <= 1024 * 1024 * 1024,
                                        "body manifest exceeds 1 GiB"
                                    );
                                    encoded_rows.extend_from_slice(&encoded);
                                    encoded_rows.push(b'\n');
                                    wire_total
                                        .fetch_add(u64::try_from(wire.len())?, Ordering::Relaxed);
                                    let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                                    if count.is_multiple_of(1_000) {
                                        eprintln!(
                                            "agentx body proof: bodies={count} elapsed={:?}",
                                            started.elapsed()
                                        );
                                    }
                                }
                            }
                        }
                        chunks.push((index, encoded_rows));
                    }
                    Ok(chunks)
                })
            })
            .collect();
        let mut chunks = Vec::new();
        for handle in handles {
            chunks.extend(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("body worker panicked"))??,
            );
        }
        Ok(chunks)
    })?;
    chunks.sort_by_key(|(index, _)| *index);
    ensure!(
        chunks.len() == conversations.len(),
        "incomplete conversation enumeration"
    );
    let mut manifest_hash = Sha256::new();
    for (expected, (index, encoded)) in chunks.into_iter().enumerate() {
        ensure!(
            index == expected,
            "duplicate or missing conversation output"
        );
        output.write_all(&encoded)?;
        manifest_hash.update(&encoded);
    }
    let rows = completed.load(Ordering::Relaxed);
    let wire_bytes = wire_total.load(Ordering::Relaxed);
    ensure!(
        rows == u64::try_from(turns)? * 4,
        "incomplete body enumeration"
    );
    output.flush()?;
    output.get_ref().sync_all()?;
    serde_json::to_writer_pretty(
        &mut summary_file,
        &serde_json::json!({
            "scope": "functional body export, not a parity verdict",
            "benchmark_id": BENCHMARK_ID,
            "trajectory_index": 0,
            "model": MODEL,
            "materialization_config_blake3": config_digest,
            "conversations": conversations.len(),
            "authored_turns": turns,
            "rows": rows,
            "workers": workers,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "wire_bytes_hashed": wire_bytes,
            "manifest_sha256": format!("{:x}", manifest_hash.finalize()),
            "recycle_passes": [0, 1],
            "phases": ["warmup", "profiling"],
            "cache_bust_target": "first_turn_prefix"
        }),
    )?;
    summary_file.write_all(b"\n")?;
    summary_file.sync_all()?;
    eprintln!("agentx body proof: complete bodies={rows} authored_turns={turns}");
    Ok(())
}
