// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Receipt-bound sealed/current resolution decisions.
//!
//! A pushed generation is never sealed by an upload or by request content. The
//! only authority is canonical AIPerfEval status: `status.resultsSealed` plus
//! the exact UID-bound `status.resultReceipt` ConfigMap reference, whose strict
//! `ResultReceipt` must validate and bind this CR's UID, semantic spec digest
//! and slot digest. This module makes that decision from already-fetched
//! documents; the Kubernetes reads belong to the caller. A resolution failure
//! never upgrades a generation: callers serve the fail-safe provisional label.

use crate::kube::deployment::contracts::receipt::ResultReceipt;
use aiperf_eval::model::report::generation::ReportPointer;

/// Live canonical claims a seal resolution must match exactly.
#[derive(Clone, Debug)]
pub struct SealInputs {
    /// Exact AIPerfEval CR UID from the route, rechecked against metadata.
    pub eval_uid: String,
    /// Semantic digest of the live decoded spec.
    pub spec_sha256: String,
    /// `spec.runtime.slot.sha256` of the live decoded spec.
    pub slot_sha256: String,
    /// Canonical `status.resultsSealed` claim.
    pub results_sealed: bool,
}

/// Content-free seal resolution failure; a failed resolution is never sealed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SealError {
    /// `status.resultsSealed` is set but no receipt reference resolved.
    #[error("sealed claim has no validated result receipt")]
    ClaimedWithoutReceipt,
    /// The receipt failed its own strict validation.
    #[error("invalid eval result receipt")]
    InvalidReceipt,
    /// The receipt binds a different CR, spec or slot.
    #[error("eval result receipt binding differs")]
    BindingMismatch,
    /// A receipt resolved without the operator's sealed acknowledgement.
    #[error("eval result receipt is not acknowledged sealed")]
    Unacknowledged,
}

/// The validated seal state of one eval run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SealResolution {
    /// No validated receipt binds any generation yet.
    Unsealed,
    /// A validated receipt binds this exact report pointer.
    Sealed(ReportPointer),
}

/// Public serving label for one generation relative to the seal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationState {
    /// No validated receipt binds this run; served as labelled progress only.
    Provisional,
    /// The validated receipt binds this generation; sealed and current.
    Current,
    /// A validated receipt binds a different generation; this one is retained,
    /// verifiable history, never the current result.
    Stale,
}

impl GenerationState {
    /// Wire label for the state header and status document.
    pub fn label(self) -> &'static str {
        match self {
            Self::Provisional => "provisional",
            Self::Current => "current",
            Self::Stale => "stale",
        }
    }
}

/// Validates a resolved receipt against canonical status claims. `receipt` is
/// `None` when status carried no `resultReceipt` reference.
pub fn resolve_seal(
    receipt: Option<&ResultReceipt>,
    inputs: &SealInputs,
) -> Result<SealResolution, SealError> {
    let Some(receipt) = receipt else {
        return if inputs.results_sealed {
            Err(SealError::ClaimedWithoutReceipt)
        } else {
            Ok(SealResolution::Unsealed)
        };
    };
    receipt.validate().map_err(|_| SealError::InvalidReceipt)?;
    let binding = &receipt.binding;
    if binding.eval_uid != inputs.eval_uid
        || binding.spec_sha256 != inputs.spec_sha256
        || binding.slot_sha256 != inputs.slot_sha256
    {
        return Err(SealError::BindingMismatch);
    }
    if !inputs.results_sealed {
        return Err(SealError::Unacknowledged);
    }
    Ok(SealResolution::Sealed(receipt.report.clone()))
}

/// Labels one stored generation against a validated seal, when one resolved.
/// `stored_manifest_sha256` is the digest of the exact stored manifest bytes:
/// the sealed ordinal is only ever `Current` when the held bytes are byte-
/// identical to the receipt-bound manifest. An ordinal match with different
/// bytes stays `Provisional` (pushed but not receipt-bound) — the immutable
/// first upload is preserved and never re-labelled as the sealed generation.
pub fn generation_state(
    resolution: Option<&SealResolution>,
    generation: u64,
    stored_manifest_sha256: Option<&str>,
) -> GenerationState {
    match resolution {
        Some(SealResolution::Sealed(pointer))
            if pointer.generation == generation
                && stored_manifest_sha256 == Some(pointer.manifest_sha256.as_str()) =>
        {
            GenerationState::Current
        }
        Some(SealResolution::Sealed(pointer)) if pointer.generation == generation => {
            GenerationState::Provisional
        }
        Some(SealResolution::Sealed(_)) => GenerationState::Stale,
        _ => GenerationState::Provisional,
    }
}

/// Whether the stored manifest bytes contradict a validated seal bound to the
/// same ordinal. Such content is refused, never served under any label.
pub fn contradicts_seal(
    resolution: Option<&SealResolution>,
    generation: u64,
    stored_manifest_sha256: Option<&str>,
) -> bool {
    matches!(
        (resolution, stored_manifest_sha256),
        (Some(SealResolution::Sealed(pointer)), Some(stored))
            if pointer.generation == generation && stored != pointer.manifest_sha256
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kube::deployment::contracts::receipt::{
        EvalCoverage, ReceiptBinding, ResultDisposition, WriterIdentity,
    };
    use aiperf_eval::model::report::generation::{JournalPrefix, POINTER_SCHEMA, PublicBlob};

    fn hex(byte: u8) -> String {
        format!("{:064x}", byte)
    }

    fn receipt() -> ResultReceipt {
        let writer = |epoch| WriterIdentity {
            epoch,
            pod_uid: "a".repeat(36),
        };
        ResultReceipt {
            schema: crate::kube::deployment::contracts::receipt::RESULT_RECEIPT_SCHEMA.to_owned(),
            binding: ReceiptBinding {
                eval_uid: "e".repeat(36),
                spec_sha256: hex(1),
                slot_sha256: hex(2),
                sealing_writer: writer(1),
                publishing_writer: writer(1),
            },
            seal_sha256: hex(3),
            report: ReportPointer {
                schema: POINTER_SCHEMA.to_owned(),
                generation: 2,
                manifest_sha256: hex(4),
            },
            journal_prefixes: vec![JournalPrefix {
                generation: 0,
                content: PublicBlob {
                    bytes: 8,
                    sha256: hex(5),
                },
            }],
            custody_sha256: hex(6),
            coverage: EvalCoverage {
                requested: 1,
                inflight: 0,
                terminal: 1,
                scored: 1,
                excluded: 0,
                no_terminal: 0,
            },
            disposition: ResultDisposition::Completed,
            cleanup_unresolved: 0,
            cleanup_manifest_sha256: hex(7),
        }
    }

    fn inputs(results_sealed: bool) -> SealInputs {
        SealInputs {
            eval_uid: "e".repeat(36),
            spec_sha256: hex(1),
            slot_sha256: hex(2),
            results_sealed,
        }
    }

    #[test]
    fn seal_requires_receipt_binding_and_operator_acknowledgement() {
        assert_eq!(
            resolve_seal(None, &inputs(false)).unwrap(),
            SealResolution::Unsealed
        );
        assert_eq!(
            resolve_seal(None, &inputs(true)),
            Err(SealError::ClaimedWithoutReceipt)
        );
        assert_eq!(
            resolve_seal(Some(&receipt()), &inputs(false)),
            Err(SealError::Unacknowledged)
        );
        let sealed = resolve_seal(Some(&receipt()), &inputs(true)).unwrap();
        assert_eq!(sealed, SealResolution::Sealed(receipt().report));
        let mut wrong_uid = inputs(true);
        wrong_uid.eval_uid = "f".repeat(36);
        assert_eq!(
            resolve_seal(Some(&receipt()), &wrong_uid),
            Err(SealError::BindingMismatch)
        );
    }

    #[test]
    fn generation_labels_bind_the_exact_stored_manifest_digest() {
        let sealed = resolve_seal(Some(&receipt()), &inputs(true)).unwrap();
        let pointer_digest = hex(4);
        // Sealed ordinal + byte-identical stored manifest: current.
        assert_eq!(
            generation_state(Some(&sealed), 2, Some(&pointer_digest)),
            GenerationState::Current
        );
        // Sealed ordinal but different held bytes: provisional, never current.
        assert_eq!(
            generation_state(Some(&sealed), 2, Some(&hex(9))),
            GenerationState::Provisional
        );
        assert!(contradicts_seal(Some(&sealed), 2, Some(&hex(9))));
        assert!(!contradicts_seal(Some(&sealed), 2, Some(&pointer_digest)));
        // Sealed ordinal with nothing stored: provisional, not a contradiction.
        assert_eq!(
            generation_state(Some(&sealed), 2, None),
            GenerationState::Provisional
        );
        assert!(!contradicts_seal(Some(&sealed), 2, None));
        // A different ordinal of the same run is retained stale history.
        assert_eq!(
            generation_state(Some(&sealed), 1, None),
            GenerationState::Stale
        );
        // No validated seal: provisional regardless of stored bytes.
        assert_eq!(
            generation_state(None, 2, Some(&pointer_digest)),
            GenerationState::Provisional
        );
        assert_eq!(
            generation_state(Some(&SealResolution::Unsealed), 2, Some(&pointer_digest)),
            GenerationState::Provisional
        );
    }
}
