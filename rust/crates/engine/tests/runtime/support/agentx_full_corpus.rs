// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared bounded archive restore and output helpers for offline AgentX corpus proofs.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_engine::phase::execute::plan::NativeStaticAccuracyPlan;
use aiperf_workloads::plan::CanonicalDatasetPlan;
use aiperf_workloads::precache::{ArchiveReadLimits, PrecacheArchive};
use anyhow::{Context, Result, ensure};

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;
use {
    aiperf_engine::phase::precache::ARCHIVE_DATASET_SNAPSHOT_MEMBER,
    aiperf_engine::phase::precache::RuntimePreparedInputSnapshot,
    aiperf_engine::phase::precache::RuntimePreparedInputSnapshotLimits,
    aiperf_engine::phase::precache::UnreachableStaticAccuracyEvaluatorFactory,
};

pub(super) const BENCHMARK_ID: &str = "agentx-full393-body-parity";
pub(super) const MODEL: &str = "deepseek-ai/DeepSeek-V4-Pro-0813";
const MAX_PREPARED_BYTES: u64 = 32 * 1024 * 1024 * 1024;

pub(super) fn marked_session(
    view: &aiperf_workloads::dataset::ResidentDatasetView,
    id: aiperf_workloads::dataset::model::SessionId,
    marker: &str,
) -> Result<aiperf_workloads::dataset::request::ConversationSession> {
    let hex = marker
        .strip_prefix("[rid:")
        .and_then(|text| text.strip_suffix("]\n\n"))
        .context("expected a first-turn-prefix marker")?;
    ensure!(
        hex.len() == 12
            && hex
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "invalid marker scalar"
    );
    let position = view
        .position_for_session(&id)
        .context("marker session missing")?;
    let key = aiperf_workloads::dataset::program_bindings::session_value_key(0)?;
    let mut session =
        aiperf_workloads::dataset::request::ConversationSession::from_view(view.clone(), id)?;
    // Match NativeSessionBackend: absent declarations are unused, not a
    // structural cache-bust override that bypasses compiled prompt emission.
    if view.session_text_value(position, key).is_some() {
        session.bind_session_value(key, bytes::Bytes::copy_from_slice(hex.as_bytes()))?;
    }
    Ok(session)
}

pub(super) fn required_path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("required full-corpus proof input {name} is absent"))
}

pub(super) fn create_output(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path)
}

pub(super) fn restore_dataset(
    archive_path: &Path,
    started: Instant,
) -> Result<(
    aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    String,
)> {
    eprintln!("agentx body proof: reading canonical archive");
    let archive = PrecacheArchive::read_with_limits(
        archive_path,
        ArchiveReadLimits {
            max_members: 1,
            max_manifest_bytes: 8 * 1024 * 1024,
            max_member_bytes: MAX_PREPARED_BYTES,
            max_total_payload_bytes: MAX_PREPARED_BYTES,
        },
    )?;
    ensure!(
        archive.config_provenance()["effective_random_seed"] == 42,
        "the body proof requires the accepted root seed 42"
    );
    ensure!(
        archive.config_provenance()["models"] == serde_json::json!([MODEL])
            && archive.config_provenance()["transport_id"] == "http",
        "prepared source differs from the accepted model/transport"
    );
    let config_digest = archive.config_provenance()["materialization_config_blake3"]
        .as_str()
        .context("prepared archive lacks materialization provenance")?
        .to_owned();
    let mut files = archive.into_files();
    let bytes = files
        .remove(ARCHIVE_DATASET_SNAPSHOT_MEMBER)
        .context("prepared archive lacks its canonical runtime snapshot")?;
    ensure!(
        files.is_empty(),
        "unexpected prepared archive payload member"
    );
    let maximum = usize::try_from(MAX_PREPARED_BYTES)?;
    eprintln!(
        "agentx body proof: decoding snapshot elapsed={:?}",
        started.elapsed()
    );
    let snapshot = RuntimePreparedInputSnapshot::decode_with_limits(
        &bytes,
        RuntimePreparedInputSnapshotLimits {
            max_snapshot_bytes: maximum,
            max_descriptor_bytes: maximum,
            max_payload_bytes: maximum,
        },
    )?;
    drop(bytes);
    eprintln!(
        "agentx body proof: restoring dataset elapsed={:?}",
        started.elapsed()
    );
    let NativeDatasetPlan::PreparedLinear(prepared) =
        snapshot.restore(Arc::new(UnreachableStaticAccuracyEvaluatorFactory))?
    else {
        anyhow::bail!("expected the canonical legacy AgentX scheduled input");
    };
    drop(snapshot);
    ensure!(
        prepared.agentic_cache_bust_target == Some(CacheBustTarget::FirstTurnPrefix)
            && !prepared.agentic_trees.is_empty(),
        "expected canonical first-turn-prefix AgentX source programs"
    );
    Ok((prepared, config_digest))
}
