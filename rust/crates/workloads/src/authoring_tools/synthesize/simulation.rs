// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `simulation.html` producer (Plotly-typed dashboard with `string.Template`
//! token substitution).
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.reporting.simulation.render_simulation`
//! from the upstream Python implementation: render the vendored template via
//! `string.Template.safe_substitute` with `SESSIONS_JSON`,
//! `BLOCK_SIZE`, `L1_TOKENS`, `L1_5_TOKENS`, `MAX_GROUPS`, `MAX_GROUP_BLOCKS`.

use std::path::Path;

use serde::Serialize;

use super::templates::{Template, render_template_safe, script_safe_json};

/// Shape of a single session consumed by the simulation dashboard template.
#[derive(Clone, Debug, Serialize)]
pub struct SimTurn {
    pub input_length: i64,
    pub output_length: i64,
    pub delay_ms: f64,
    pub hash_ids: Vec<i64>,
    pub cumulative_input_length: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimSession {
    pub session_id: String,
    pub group_id: i64,
    pub is_restart: bool,
    pub turns: Vec<SimTurn>,
}

/// Render the simulation HTML by substituting the dashboard template tokens.
pub fn render_simulation(
    sessions: &Vec<SimSession>,
    block_size: i64,
    l1_tokens: i64,
    l1_5_tokens: i64,
    group_layout: (i64, i64),
) -> serde_json::Result<String> {
    let sessions_json = script_safe_json(sessions)?;
    let substitutions: [(&str, String); 6] = [
        ("SESSIONS_JSON", sessions_json),
        ("BLOCK_SIZE", block_size.to_string()),
        ("L1_TOKENS", l1_tokens.to_string()),
        ("L1_5_TOKENS", l1_5_tokens.to_string()),
        ("MAX_GROUPS", group_layout.0.to_string()),
        ("MAX_GROUP_BLOCKS", group_layout.1.to_string()),
    ];
    let borrowed: Vec<(&str, &str)> = substitutions
        .iter()
        .map(|(k, v)| (*k, v.as_str()))
        .collect();
    Ok(render_template_safe(Template::Simulation, &borrowed))
}

/// Load a `dataset.jsonl` (using `trace::load_jsonl`), group + reconstruct
/// cumulative ISL, then write the simulation HTML.
pub fn write_simulation(
    jsonl_path: &Path,
    output_path: &Path,
    block_size: i64,
    l1_tokens: i64,
    l1_5_tokens: i64,
    group_layout: (i64, i64),
) -> anyhow::Result<Vec<SimSession>> {
    let turns = super::trace::load_jsonl(jsonl_path)?;
    let grouped = super::trace::group_sessions(turns);
    let mut sim = Vec::with_capacity(grouped.len());
    for (sid, turns) in &grouped {
        if turns.is_empty() {
            continue;
        }
        let cum = super::report::reconstruct_cumulative_context(turns);
        let mut sim_turns = Vec::with_capacity(turns.len());
        for (turn, cumulative_input_length) in turns.iter().zip(cum) {
            sim_turns.push(SimTurn {
                input_length: turn.input_length,
                output_length: turn.output_length,
                delay_ms: turn.delay_ms(),
                hash_ids: turn.hash_ids.clone(),
                cumulative_input_length,
            });
        }
        sim.push(SimSession {
            session_id: sid.clone(),
            group_id: turns[0].group_id.unwrap_or(0),
            is_restart: turns[0].is_restart,
            turns: sim_turns,
        });
    }
    let html = render_simulation(&sim, block_size, l1_tokens, l1_5_tokens, group_layout)?;
    std::fs::write(output_path, html)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", output_path.display()))?;
    Ok(sim)
}
