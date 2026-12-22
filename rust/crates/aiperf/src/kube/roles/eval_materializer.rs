// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded stdio adapter; eval deployment semantics stay in their owning crates.

use std::io::{Read, Write};

use crate::kube::deployment::contracts::ContractError;
use crate::kube::deployment::contracts::materialization::{
    EvalMaterializationResponse, MaterializeEvalRequest,
};
use aiperf_core::kubernetes_contracts::diagnostics::RejectionReport;
use aiperf_core::model::exchange::diagnostics::{DiagnosticCode, RejectionDiagnostic};
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

const MAX_REQUEST: usize = 4 * 1024 * 1024;
const MAX_RESPONSE: usize = 4 * 1024 * 1024;
/// Admission-digest and receipt-validation requests/responses are bounded at
/// 1 MiB; the native validators enforce the same bound, this adapter refuses
/// first so oversize input never reaches semantic decoding.
const MAX_VALIDATION: usize = 1 << 20;

pub(super) fn run() -> Result<i32> {
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take((MAX_REQUEST + 1) as u64)
        .read_to_end(&mut bytes)
        .context("read bounded eval role materialization request")?;
    // `admissionOnly: true` selects the native admission digest; every other
    // value (including present-but-not-true) stays on the ordinary strict
    // request decode, which refuses the unknown field.
    if admission_only(&bytes) {
        return validate(
            &bytes,
            crate::kube::deployment::validation::admission_digest_bytes,
        );
    }
    let response = match materialize(&bytes) {
        Ok(response) => response,
        Err(report) => {
            return super::write_private_kube_rejection(
                &report,
                "native AIPerfEval role materialization rejected",
            );
        }
    };
    std::io::stdout()
        .lock()
        .write_all(&response)
        .context("write eval role materialization response")?;
    Ok(0)
}

/// The admission-digest body field is a routing probe only: exactly boolean
/// `true` selects the admission path; all validation remains native.
fn admission_only(bytes: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()
        .and_then(|value| value.get("admissionOnly").cloned())
        == Some(serde_json::Value::Bool(true))
}

/// Runs the native receipt validator over bounded stdin JSON.
pub(super) fn run_validate_receipt() -> Result<i32> {
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take((MAX_VALIDATION + 1) as u64)
        .read_to_end(&mut bytes)
        .context("read bounded eval receipt validation request")?;
    validate(
        &bytes,
        crate::kube::deployment::validation::validate_receipt_bytes,
    )
}

/// Fixed content-free rejection for the validation channel: exit 2, no
/// request content, no authored report body.
fn reject_validation() -> Result<i32> {
    // The 2 is this channel's classification, decided before the report: a
    // stderr write that cannot be delivered must not replace it with the
    // panic's 101.
    let _ =
        aiperf_core::terminal::output::emit_err("native eval validation rejected the request\n");
    Ok(2)
}

/// Bounded stdio adapter for the native validators: exact output bytes on
/// success; a fixed content-free message and exit 2 on any rejection.
fn validate(
    bytes: &[u8],
    validate: fn(&[u8]) -> Result<Vec<u8>, crate::kube::deployment::validation::ValidationError>,
) -> Result<i32> {
    if bytes.len() > MAX_VALIDATION {
        return reject_validation();
    }
    match validate(bytes) {
        Ok(response) if response.len() <= MAX_VALIDATION => {
            std::io::stdout()
                .lock()
                .write_all(&response)
                .context("write eval validation response")?;
            Ok(0)
        }
        _ => reject_validation(),
    }
}

fn materialize(bytes: &[u8]) -> Result<Vec<u8>, RejectionReport> {
    if bytes.len() > MAX_REQUEST {
        return Err(RejectionReport::new(vec![RejectionDiagnostic::new(
            "eval",
            DiagnosticCode::TooLarge,
        )]));
    }
    let request: MaterializeEvalRequest = serde_json::from_slice(bytes)
        .map_err(|_| RejectionReport::new(vec![ContractError::Input.diagnostic()]))?;
    let materialized = crate::kube::deployment::materialize::materialize_role(&request)
        .map_err(|error| RejectionReport::new(vec![error.diagnostic()]))?;
    let response = serde_json::to_vec(&EvalMaterializationResponse {
        source_sha256: format!("{:x}", Sha256::digest(bytes)),
        materialized,
    })
    .map_err(|_| RejectionReport::new(vec![ContractError::Input.diagnostic()]))?;
    if response.len() > MAX_RESPONSE {
        return Err(RejectionReport::new(vec![RejectionDiagnostic::new(
            "eval",
            DiagnosticCode::TooLarge,
        )]));
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_private_input_uses_closed_content_free_rejection_channel() {
        let marker = "do-not-reflect-fixture-value";
        let report = materialize(format!("{{\"unknown\":\"{marker}\"}}").as_bytes()).unwrap_err();
        let encoded = serde_json::to_string(&report).unwrap();
        assert!(!encoded.contains(marker));
        assert!(encoded.contains("kube-config-rejection.v1"));
        assert!(materialize(&vec![b' '; MAX_REQUEST + 1]).is_err());
    }

    #[test]
    fn admission_only_probe_requires_exact_boolean_true() {
        assert!(admission_only(br#"{"admissionOnly":true}"#));
        for body in [
            br#"{"admissionOnly":false}"#.as_slice(),
            br#"{"admissionOnly":"true"}"#,
            br#"{"admissionOnly":1}"#,
            br#"{"admission":true}"#,
            b"not json",
        ] {
            assert!(!admission_only(body));
        }
    }

    #[test]
    fn validation_channel_is_bounded_and_content_free() {
        // Oversize input never reaches the native validator.
        let oversize = vec![b' '; MAX_VALIDATION + 1];
        assert_eq!(
            validate(&oversize, |_| panic!(
                "oversize input must be refused first"
            ))
            .unwrap(),
            2
        );
        // Native rejection is exit 2 through the fixed channel.
        assert_eq!(
            validate(
                b"{",
                crate::kube::deployment::validation::admission_digest_bytes
            )
            .unwrap(),
            2
        );
    }
}
