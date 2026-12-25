// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `cache_structure.json` producer.
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.reporting.cache_explorer.{write_cache_structure,
//! _classify_turn_blocks, _run_length_encode_segments}` from the upstream Python
//! implementation.

use std::path::Path;

use serde::Serialize;

use super::config::SessionDistributionConfig;
use super::synth::SynthesizedSession;

const MAX_SESSIONS_WRITTEN: usize = 50;

#[derive(Clone, Debug, Serialize)]
pub struct Segment {
    pub start: usize,
    pub count: usize,
    pub layer: &'static str,
    pub status: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct TurnData {
    pub turn_index: usize,
    pub input_length: i64,
    pub output_length: i64,
    pub num_blocks: usize,
    pub segments: Vec<Segment>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SessionData {
    pub session_id: String,
    pub turns: Vec<TurnData>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CachePayload {
    pub block_size: i64,
    pub l1_blocks: i64,
    pub l15_blocks: i64,
    pub sessions: Vec<SessionData>,
}

/// Classify every block in a single turn by (layer, cache status).
///
/// `hash_ids` here is the *cumulative* per-token list carried on
/// `SynthesizedTurn.hash_ids` (L1 ++ L1.5 ++ session-prev ++ this-turn, as
/// produced by the prefix allocator), not the incremental per-row list
/// written to dataset.jsonl. Iterating positions `0..hash_ids.len()`
/// therefore crosses the L1 / L1.5 / L2 boundaries that the upstream
/// `_classify_turn_blocks` was designed around.
fn classify_turn_blocks(
    hash_ids: &[i64],
    prev_hash_id_set: Option<&std::collections::HashSet<i64>>,
    l1_blocks: i64,
    l15_blocks: i64,
) -> Vec<(usize, &'static str, &'static str)> {
    let prefix_blocks = l1_blocks + l15_blocks;
    let mut blocks = Vec::with_capacity(hash_ids.len());
    for (pos, hid) in hash_ids.iter().enumerate() {
        if (pos as i64) < l1_blocks {
            blocks.push((pos, "L1", "cached"));
        } else if (pos as i64) < prefix_blocks {
            blocks.push((pos, "L1.5", "cached"));
        } else {
            match prev_hash_id_set {
                None => blocks.push((pos, "L2", "new")),
                Some(set) if set.contains(hid) => {
                    blocks.push((pos, "L2", "cached"));
                }
                _ => blocks.push((pos, "L3", "new")),
            }
        }
    }
    blocks
}

/// Run-length encode classified block positions into segments.
fn rle_segments(classified: &[(usize, &'static str, &'static str)]) -> Vec<Segment> {
    let mut segs: Vec<Segment> = Vec::new();
    for (pos, layer, status) in classified {
        if let Some(last) = segs.last_mut()
            && last.layer == *layer
            && last.status == *status
        {
            last.count += 1;
            continue;
        }
        segs.push(Segment {
            start: *pos,
            count: 1,
            layer,
            status,
        });
    }
    segs
}

/// Build the cache_structure payload from in-memory synthesized sessions.
///
/// Mirrors `synthesized_sessions_to_parsed` followed by `write_cache_structure`
/// in the upstream Python implementation. The native must operate on the
/// in-memory session list (not the JSONL re-read) because the `input_length`
/// and `hash_ids` fields diverge: cache_structure wants `new_tokens` for
/// `input_length` but the full *cumulative* `hash_ids` (L1+L1.5+L2+L3 sized
/// to the current cumulative input), which the JSONL writer intentionally
/// flattens to per-turn incremental blocks.
pub fn build_cache_structure(
    sessions: &[SynthesizedSession],
    config: &SessionDistributionConfig,
) -> CachePayload {
    let block_size = config.block_size;
    let l1_blocks = div_ceil(config.cache.layer1_tokens, block_size);
    let l15_blocks = div_ceil(config.cache.layer1_5_tokens, block_size);

    let mut session_data = Vec::with_capacity(sessions.len().min(MAX_SESSIONS_WRITTEN));
    for session in sessions.iter().take(MAX_SESSIONS_WRITTEN) {
        let mut turn_data = Vec::with_capacity(session.turns.len());
        let mut prev_set: Option<std::collections::HashSet<i64>> = None;
        for (turn_index, turn) in session.turns.iter().enumerate() {
            let classified =
                classify_turn_blocks(&turn.hash_ids, prev_set.as_ref(), l1_blocks, l15_blocks);
            let segments = rle_segments(&classified);
            turn_data.push(TurnData {
                turn_index,
                input_length: turn.new_tokens,
                output_length: turn.output_length,
                num_blocks: turn.hash_ids.len(),
                segments,
            });
            prev_set = Some(turn.hash_ids.iter().copied().collect());
        }
        session_data.push(SessionData {
            session_id: session.session_id.clone(),
            turns: turn_data,
        });
    }

    CachePayload {
        block_size,
        l1_blocks,
        l15_blocks,
        sessions: session_data,
    }
}

/// Convenience path-based writer preserved for callers that only have a
/// JSONL handle. Operates on the in-memory `&[SynthesizedSession]` so that
/// `hash_ids` carries the cumulative L1+L1.5+L2+L3 prefix the upstream
/// classifier expects — `dataset.jsonl` rows intentionally flatten that
/// sequence to per-turn increments.
pub fn write_cache_structure(
    _jsonl_path: &Path,
    sessions: &[SynthesizedSession],
    config: &SessionDistributionConfig,
    output_path: &Path,
) -> anyhow::Result<CachePayload> {
    let payload = build_cache_structure(sessions, config);
    let bytes = serde_json::to_vec_pretty(&payload)?;
    std::fs::write(output_path, bytes)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", output_path.display()))?;
    Ok(payload)
}

fn div_ceil(a: i64, b: i64) -> i64 {
    if a <= 0 {
        0
    } else {
        a / b + i64::from(a % b != 0)
    }
}
