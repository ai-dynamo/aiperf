// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `cache_explorer.html` producer (inline-data template).
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.reporting.cache_explorer.render_cache_explorer`
//! from the upstream Python implementation, which substitutes a single
//! `__INLINE_DATA__` token with the `script_safe_json(payload)` representation
//! of `cache_structure.json`.

use std::path::Path;

use super::cache_structure::CachePayload;
use super::templates::{Template, render_template, script_safe_json};

/// Render the cache explorer HTML page using the `cache_explorer.html`
/// template + inline data.
pub fn render_cache_explorer(payload: &CachePayload) -> serde_json::Result<String> {
    let inline_data = script_safe_json(payload)?;
    Ok(render_template(
        Template::CacheExplorer,
        &[("INLINE_DATA", &inline_data)],
    ))
}

/// Load `cache_structure.json` and write `cache_explorer.html`.
pub fn write_cache_explorer(
    cache_payload: &CachePayload,
    output_path: &Path,
) -> anyhow::Result<()> {
    let html = render_cache_explorer(cache_payload)?;
    std::fs::write(output_path, html)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", output_path.display()))?;
    Ok(())
}
