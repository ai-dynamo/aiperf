// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Task-private provisioning diagnostics.
//!
//! A classified provisioning failure (for example a Docker task environment
//! build failure) carries a bounded, redacted provider diagnostic on its
//! typed error. That evidence is task-private: it never enters the shared
//! log, the stage-failure reason, or the verification document — it persists
//! only as a fixed-leaf file inside the trial's `verify-<n>/` directory
//! (trials/** is the Sensitive, never-shared-raw artifact class), which the
//! verification document links by name so the evidence is discoverable.

use std::fmt;
use std::path::Path;

use crate::model::wire::execution_error::EvalExecutionError;

/// The fixed leaf name of the trial-private provisioning diagnostic inside
/// an execution's `verify-<n>/` directory.
pub const PROVISION_DIAGNOSTIC_FILE: &str = "provision-diagnostic.txt";

/// A bounded redacted task-private provisioning diagnostic in protected
/// carrier form: `Debug` and `Display` never expose the content (the record
/// holding it derives `Debug`), only the trial-private artifact write reads
/// the value.
#[derive(Clone, PartialEq, Eq)]
pub struct TaskPrivateDiagnostic(String);

impl TaskPrivateDiagnostic {
    /// The bounded redacted content, for the trial-private artifact write
    /// only — never for logs, records, or shared diagnostics.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for TaskPrivateDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<task-private>")
    }
}

impl fmt::Display for TaskPrivateDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<task-private>")
    }
}

/// Extracts the classified failure's task-private bounded redacted
/// diagnostic. Content-free and unclassified errors carry none; the nested
/// cleanup redaction has already dropped theirs.
pub fn classified_task_private_diagnostic(
    error: &EvalExecutionError,
) -> Option<TaskPrivateDiagnostic> {
    match error {
        EvalExecutionError::ClassifiedTrial(failure) => failure
            .task_private_diagnostic()
            .map(|diagnostic| TaskPrivateDiagnostic(diagnostic.to_owned())),
        _ => None,
    }
}

/// Persists the task-private diagnostic as a create-new, no-follow regular
/// file beside the execution's verification record. A write fault is the
/// caller's to report; nothing here claims evidence was retained when it was
/// not.
pub fn write_provision_diagnostic(verify_dir: &Path, diagnostic: &str) -> Result<(), String> {
    aiperf_core::fsio::artifact_file::write_create_new(
        &verify_dir.join(PROVISION_DIAGNOSTIC_FILE),
        diagnostic.as_bytes(),
    )
    .map_err(|error| format!("{PROVISION_DIAGNOSTIC_FILE}: {error:#}"))
}

/// Persists the diagnostic when present and returns the fixed leaf name for
/// the verification document's link ONLY when the evidence actually landed —
/// a write fault surfaces as `Err` so the record never claims persisted
/// evidence that is not there.
pub fn persist_provision_diagnostic(
    verify_dir: &Path,
    diagnostic: Option<&str>,
) -> Result<Option<&'static str>, String> {
    match diagnostic {
        Some(diagnostic) => write_provision_diagnostic(verify_dir, diagnostic)
            .map(|()| Some(PROVISION_DIAGNOSTIC_FILE)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use crate::model::report::vocabulary::CauseCode;
    use crate::model::wire::execution_error::ClassifiedTrialFailure;

    use super::*;

    #[test]
    fn extraction_keeps_only_the_classified_task_private_diagnostic() {
        let with_diagnostic = EvalExecutionError::ClassifiedTrial(
            ClassifiedTrialFailure::new(
                CauseCode::EnvironmentBuildFailed,
                "Docker task environment build failed",
            )
            .with_task_private_diagnostic("build stderr: token=<redacted>"),
        );
        let extracted = classified_task_private_diagnostic(&with_diagnostic)
            .expect("the classified diagnostic is retained");
        assert_eq!(extracted.as_str(), "build stderr: token=<redacted>");
        // The protected carrier never exposes its content through Debug or
        // Display (the trial record holding it derives Debug).
        assert_eq!(format!("{extracted:?}"), "<task-private>");
        assert_eq!(format!("{extracted}"), "<task-private>");
        let without_diagnostic = EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
            CauseCode::EnvironmentBuildFailed,
            "Docker task environment build failed",
        ));
        assert_eq!(
            classified_task_private_diagnostic(&without_diagnostic),
            None
        );
        let unclassified = EvalExecutionError::ProcessFailure("raw provider text".to_owned());
        assert_eq!(classified_task_private_diagnostic(&unclassified), None);
        // A nested cleanup failure's redaction dropped every branch's
        // diagnostic; extraction never resurrects one.
        let nested = EvalExecutionError::CleanupFailure {
            primary: Box::new(EvalExecutionError::ClassifiedTrial(
                ClassifiedTrialFailure::new(CauseCode::ProviderFailure, "redacted"),
            )),
            cleanup: Box::new(EvalExecutionError::Cancelled),
        };
        assert_eq!(classified_task_private_diagnostic(&nested), None);
    }

    #[test]
    fn the_diagnostic_write_is_create_new_and_reports_faults() {
        let directory = tempfile::tempdir().expect("tempdir");
        write_provision_diagnostic(directory.path(), "bounded redacted evidence")
            .expect("first write succeeds");
        assert_eq!(
            std::fs::read(directory.path().join(PROVISION_DIAGNOSTIC_FILE))
                .expect("the diagnostic file exists"),
            b"bounded redacted evidence"
        );
        // create-new: a second write cannot silently replace retained evidence.
        assert!(write_provision_diagnostic(directory.path(), "overwrite").is_err());
        let missing = directory.path().join("absent-parent");
        assert!(write_provision_diagnostic(&missing, "evidence").is_err());
        assert!(!missing.join(PROVISION_DIAGNOSTIC_FILE).exists());
    }

    #[test]
    fn the_document_link_exists_only_when_the_evidence_landed() {
        let directory = tempfile::tempdir().expect("tempdir");
        // No diagnostic: no file, no link.
        assert_eq!(
            persist_provision_diagnostic(directory.path(), None),
            Ok(None)
        );
        assert!(!directory.path().join(PROVISION_DIAGNOSTIC_FILE).exists());
        // A persisted diagnostic earns its link.
        assert_eq!(
            persist_provision_diagnostic(directory.path(), Some("bounded redacted evidence")),
            Ok(Some(PROVISION_DIAGNOSTIC_FILE))
        );
        assert!(directory.path().join(PROVISION_DIAGNOSTIC_FILE).is_file());
        // A failed write is an error and claims NO link, never a phantom name.
        let missing = directory.path().join("absent-parent");
        assert!(persist_provision_diagnostic(&missing, Some("evidence")).is_err());
        assert!(!missing.join(PROVISION_DIAGNOSTIC_FILE).exists());
    }
}
