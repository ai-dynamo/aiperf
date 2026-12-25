// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive step-to-capture correspondence. Original live descriptors stay
//! private; decoding these records never supplies runtime or grading authority.

use crate::model::wire::step::identity::StepKey;
use crate::model::wire::step::result::StepCaptureReference;

/// Actual post-quiescence observations under the admitted immutable source step.
/// Plan plus ordinal associates the source instruction, not rendered private
/// prompt bytes, issued calls, a reconstructed window or execution permission.
#[cfg(unix)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuiescedCaptureObservation {
    /// Always `aiperf.eval.quiesced-capture-observation/2`.
    pub schema: String,
    /// Original run placement and immutable source-step association.
    pub step: StepKey,
    /// Actual observer cut, distinct from a late receipt's requesting cut.
    pub observer_ordinal: u32,
    /// Actual lower quiescence identity, never reconstructed from a record.
    pub original_task_id: String,
    /// Actual physical generation, not an ordinal-derived window identifier.
    pub original_task_generation: String,
    /// Whether the original callback held an Agent outcome.
    pub agent_outcome_observed: bool,
    /// Actual ordinary failure independently of capture availability.
    pub ordinary_agent_failure: Option<crate::model::wire::trial::record::OrdinaryAgentFailure>,
    /// Always `unestablished`; no request ownership follows from this record.
    pub request_attribution: String,
}

#[cfg(unix)]
pub(super) struct HeldStepCapture {
    step: StepKey,
    file: std::fs::File,
    bytes: u64,
    reference: StepCaptureReference,
}

/// Whether an actual typed local-resource I/O cause makes optional capture
/// publication unavailable, without changing workload or cleanup observations.
#[cfg(unix)]
pub(super) fn is_capture_resource_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(aiperf_core::fsio::artifact_file::is_resource_unavailable)
    })
}

#[cfg(all(test, unix))]
mod tests;

impl super::StepDirectory {
    #[cfg(unix)]
    pub(super) fn publish_quiesced_capture(
        &self,
        observation: QuiescedCaptureObservation,
    ) -> Result<(), String> {
        use sha2::{Digest as _, Sha256};
        use std::io::Write as _;
        use std::os::unix::fs::{FileExt as _, MetadataExt as _};
        let publication = (|| -> anyhow::Result<HeldStepCapture> {
            let payload = serde_json::to_vec(&observation)?;
            let mut writer = aiperf_core::fsio::artifact_file::create_new_file_at(
                &self.custody,
                "capture-quiesced.json",
            )?;
            let file = aiperf_core::fsio::artifact_file::open_regular_file_at(
                &self.custody,
                "capture-quiesced.json",
            )?;
            let original = writer.metadata()?;
            let reader = file.metadata()?;
            if (original.dev(), original.ino()) != (reader.dev(), reader.ino()) {
                anyhow::bail!("original quiesced capture entry changed");
            }
            writer.write_all(&payload)?;
            writer.sync_all()?;
            self.custody.sync_all()?;
            let mut readback = vec![0; payload.len()];
            file.read_exact_at(&mut readback, 0)?;
            if readback != payload || file.metadata()?.len() != payload.len() as u64 {
                anyhow::bail!("original quiesced capture readback changed");
            }
            let reference = StepCaptureReference {
                record: observation
                    .step
                    .attempt
                    .directory()
                    .join(&format!("step-{}", observation.step.ordinal))?
                    .join("capture-quiesced.json")?,
                sha256: format!("{:x}", Sha256::digest(&readback)),
            };
            Ok(HeldStepCapture {
                step: observation.step,
                file,
                bytes: payload.len() as u64,
                reference,
            })
        })();
        match publication {
            Ok(held) => {
                *self.capture.borrow_mut() = Some(held);
                Ok(())
            }
            Err(error) if is_capture_resource_error(&error) => {
                tracing::debug!(%error, "optional quiesced capture correspondence unavailable");
                Ok(())
            }
            Err(error) => Err(format!(
                "publishing original quiesced capture correspondence: {error:#}"
            )),
        }
    }

    pub(super) fn capture_reference(
        &self,
        step: &StepKey,
    ) -> Result<Option<StepCaptureReference>, String> {
        #[cfg(unix)]
        {
            use sha2::{Digest as _, Sha256};
            use std::os::unix::fs::{FileExt as _, MetadataExt as _};
            let capture = self.capture.borrow();
            let Some(held) = capture.as_ref() else {
                return Ok(None);
            };
            let result = (|| -> anyhow::Result<()> {
                if &held.step != step {
                    anyhow::bail!("original capture source step changed");
                }
                let entry = aiperf_core::fsio::artifact_file::open_regular_file_at(
                    &self.custody,
                    "capture-quiesced.json",
                )?
                .metadata()?;
                let original = held.file.metadata()?;
                if (entry.dev(), entry.ino()) != (original.dev(), original.ino())
                    || original.len() != held.bytes
                {
                    anyhow::bail!("original capture observation entry changed");
                }
                let mut bytes = vec![0; usize::try_from(held.bytes)?];
                held.file.read_exact_at(&mut bytes, 0)?;
                if format!("{:x}", Sha256::digest(&bytes)) != held.reference.sha256 {
                    anyhow::bail!("original capture observation bytes changed");
                }
                Ok(())
            })();
            match result {
                Ok(()) => Ok(Some(held.reference.clone())),
                Err(error) if is_capture_resource_error(&error) => Ok(None),
                Err(error) => Err(format!(
                    "binding original capture correspondence: {error:#}"
                )),
            }
        }
        #[cfg(not(unix))]
        {
            let _ = step;
            Ok(None)
        }
    }
}
