// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime custody for explicitly selected processed outputs.
//!
//! Authorization and scratch preparation precede traffic. Owned captures then
//! cross the ordinary-output command boundary; acceptance is not publication.

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_results::records::selected_outputs::{FragmentPresence, SelectedOutputsSpool};
use aiperf_results::records::writers::OutputsWallClock;
use anyhow::{Context, Result, ensure};

use crate::kernel::output_worker::{
    AcceptedRecordId, DrainedOutput, OutputFailure, OutputProducer, OutputReceipt,
    OutputWorkerHandle, PendingOutputDrain, RejectedRecord, SelectedPublicationReceipt,
};
use aiperf_core::fsio::results_root::{
    PreparedResultsRoot, PublicationAbort, SelectedPublicationStatus,
};

/// Reactor-local admission/close gate; the run output owner holds its writer.
pub struct SelectedOutputCapture {
    root: Arc<PreparedResultsRoot>,
    relative: PathBuf,
    wall_clock: Option<OutputsWallClock>,
    config: MetricsConfig,
    producer: OutputProducer,
    output: OutputWorkerHandle,
}

/// Sendable authorized preparation facts, not a shared reactor-local processor.
#[derive(Clone)]
pub struct SelectedOutputsWorkerInput {
    root: Arc<PreparedResultsRoot>,
    relative: PathBuf,
    wall_clock: Option<OutputsWallClock>,
    config: MetricsConfig,
    output: OutputWorkerHandle,
}

impl SelectedOutputsWorkerInput {
    /// Construct and adopt a fresh owned spool on the actual executing worker.
    pub fn prepare_processor(&self) -> Result<Rc<SelectedOutputCapture>> {
        self.prepare_on(self.output.clone())
    }

    /// Adopt the spool into a paired processor's writer under the same run authority.
    pub fn prepare_on(&self, output: OutputWorkerHandle) -> Result<Rc<SelectedOutputCapture>> {
        ensure!(
            self.output.shares_authority(&output),
            "selected processor writer belongs to another run"
        );
        SelectedOutputCapture::from_authority(
            self.root.clone(),
            self.relative.clone(),
            self.wall_clock,
            self.config.clone(),
            FragmentPresence::Present,
            output,
        )
    }
}

impl SelectedOutputCapture {
    /// Nothing is opened for native/disabled output; content authority remains
    /// mandatory before any selected processor or producer can be constructed.
    pub fn prepare(
        root: Option<Arc<PreparedResultsRoot>>,
        artifacts: &ArtifactSpec,
        wall_clock: Option<OutputsWallClock>,
        config: MetricsConfig,
        content_retention_authorized: bool,
        fragment: FragmentPresence,
        output: OutputWorkerHandle,
    ) -> Result<Option<Rc<Self>>> {
        if artifacts.profile_contract.unwrap_or_default() != ProfileArtifactContract::AgentX1_0_12 {
            return Ok(None);
        }
        let Some(relative) = artifacts.outputs_path.as_ref() else {
            return Ok(None);
        };
        ensure!(
            content_retention_authorized,
            "selected outputs require existing response-content retention authority"
        );
        let root =
            root.context("selected outputs lack the retained coordinator results authority")?;
        Ok(Some(Self::from_authority(
            root,
            relative.clone(),
            wall_clock,
            config,
            fragment,
            output,
        )?))
    }

    fn from_authority(
        root: Arc<PreparedResultsRoot>,
        relative: PathBuf,
        wall_clock: Option<OutputsWallClock>,
        config: MetricsConfig,
        fragment: FragmentPresence,
        output: OutputWorkerHandle,
    ) -> Result<Rc<Self>> {
        root.ensure_artifact_available(&relative)?;
        let spool = SelectedOutputsSpool::new(
            crate::kernel::results_marker::selected_outputs_scratch(&root)?,
            fragment,
        );
        let producer = output.adopt_selected(spool, config.clone(), wall_clock)?;
        Ok(Rc::new(Self {
            root,
            relative,
            wall_clock,
            config,
            producer,
            output,
        }))
    }

    /// Carry authorized facts and the run-owned sender into a local worker.
    pub fn worker_input(&self) -> SelectedOutputsWorkerInput {
        SelectedOutputsWorkerInput {
            root: self.root.clone(),
            relative: self.relative.clone(),
            wall_clock: self.wall_clock,
            config: self.config.clone(),
            output: self.output.clone(),
        }
    }

    /// Detach selected-only text before native retained/live copies are made.
    /// The caller must first consume the existing per-turn retention authority.
    pub fn submit(
        &self,
        captured: &mut CapturedRecord,
    ) -> Result<AcceptedRecordId, Box<RejectedRecord>> {
        self.producer.submit_selected(captured)
    }

    /// Atomic-only revoke: no filesystem lock, write or wait is performed here.
    pub fn abort(&self) -> PublicationAbort {
        self.producer.abort()
    }

    /// Close-and-transfer only, including during worker teardown.
    pub fn close_shard(&self) -> Result<PendingOutputDrain, OutputFailure> {
        self.producer.close()
    }

    /// Acknowledge actual sequential shard intake, not command acceptance.
    pub async fn absorb_shard(&self, source: DrainedOutput) -> Result<OutputReceipt> {
        Ok(self.producer.absorb_selected(source).await?)
    }

    /// Reconcile processing, then serialize/install/sync on the ordinary owner.
    pub async fn finish(&self) -> Result<Option<SelectedPublicationReceipt>> {
        let source = self.close_shard()?.drain().await?;
        Ok(self
            .output
            .publish_selected(source, self.root.clone(), self.relative.clone())
            .await?)
    }

    /// Retain irreversible facts even if the finish waiter was canceled.
    pub fn publication_receipt(&self) -> Option<SelectedPublicationReceipt> {
        self.output.publication_receipt()
    }

    /// Published/uncertain describe filesystem effects, never successful execution.
    pub fn publication_status(&self) -> SelectedPublicationStatus {
        self.output.publication_status()
    }
}

#[cfg(test)]
mod tests;

fn validate_output_census(
    width: usize,
    selected_count: usize,
    has_selected: bool,
    native: &[crate::kernel::output_worker::OutputReceipt],
    has_native: bool,
) -> Result<()> {
    ensure!(
        width > 0,
        "scheduled output census has no admitted pipelines"
    );
    ensure!(
        selected_count == if has_selected { width } else { 0 },
        "scheduled selected output census does not match admitted pipeline width"
    );
    ensure!(
        native.len() == if has_native { width } else { 0 },
        "scheduled native output census does not match admitted pipeline width"
    );
    let mut owners = std::collections::HashSet::new();
    for receipt in native {
        ensure!(
            owners.insert(receipt.owner),
            "duplicate native output owner receipt"
        );
        ensure!(
            receipt.is_flushed && receipt.accepted_records == receipt.processed_records,
            "scheduled native output lacks complete flush/coverage receipt"
        );
    }
    Ok(())
}

/// Establish exact pipeline census before waiting for any selected drain. Every
/// transferred capability is reconciled, including after a prior drain/intake error.
pub async fn finish_output_census(
    width: usize,
    selected: Option<&crate::kernel::selected_outputs::SelectedOutputCapture>,
    pending: Vec<crate::kernel::output_worker::PendingOutputDrain>,
    native: &[crate::kernel::output_worker::OutputReceipt],
    has_native: bool,
) -> Result<Vec<crate::kernel::output_worker::OutputReceipt>> {
    let mut result =
        validate_output_census(width, pending.len(), selected.is_some(), native, has_native);
    if result.is_err()
        && let Some(selected) = selected
    {
        selected.abort();
    }
    let mut receipts = Vec::with_capacity(pending.len());
    for pending in pending {
        let intake = async {
            let drained = pending.drain().await?;
            let selected = selected.context("unselected run returned a selected output owner")?;
            selected.absorb_shard(drained).await
        }
        .await;
        match intake {
            Ok(receipt) => receipts.push(receipt),
            Err(error) => {
                if let Some(selected) = selected {
                    selected.abort();
                }
                result = crate::kernel::shutdown::finish_with_shutdown(
                    result,
                    Err(error),
                    "scheduled selected output",
                );
            }
        }
    }
    result?;
    Ok(receipts)
}
