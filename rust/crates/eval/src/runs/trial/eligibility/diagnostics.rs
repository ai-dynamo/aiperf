// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, content-free reference diagnostics before singleton records are dropped.

use aiperf_core::model::agent::tool::ToolTermination;

use crate::model::wire::trial::record::{NoRewardCause, VerifyRecord};
use crate::runs::trial::{TrialRecord, TrialStage};

// Deliberately do not Debug the record, verifier output, metrics map or failures:
// those carry private task content even after credential redaction. Every field
// here is a typed disposition, a finite scalar, or a size, with no free text.
#[derive(Debug, PartialEq)]
pub(super) struct ReferenceDiagnostics {
    solve: Option<ToolTermination>,
    verification: &'static str,
    no_reward: Option<NoRewardCause>,
    verifier_exit_status: Option<i32>,
    reward: Option<f64>,
    failed_stage: Option<TrialStage>,
    patch_bytes: Option<usize>,
    verifier_stdout_bytes: Option<usize>,
    verifier_stderr_bytes: Option<usize>,
    teardown_errors: usize,
}

pub(super) fn singleton(
    record: &TrialRecord,
    solve: Option<ToolTermination>,
) -> ReferenceDiagnostics {
    let (verification, no_reward, verifier_exit_status, failed_stage) = match &record.verification {
        VerifyRecord::Verified { exit_status, .. } => ("verified", None, Some(*exit_status), None),
        VerifyRecord::NoReward { cause, exit_status } => {
            ("no_reward", Some(*cause), *exit_status, None)
        }
        VerifyRecord::Failed(failure) => ("failed", None, None, Some(failure.stage)),
        VerifyRecord::PatchTooLarge { .. } => ("patch_too_large", None, None, None),
        VerifyRecord::PatchApplyFailed {} => ("patch_apply_failed", None, None, None),
        VerifyRecord::NotRun {} => ("not_run", None, None, None),
    };
    ReferenceDiagnostics {
        solve,
        verification,
        no_reward,
        verifier_exit_status,
        reward: record
            .verification
            .reward()
            .filter(|reward| reward.is_finite()),
        failed_stage,
        patch_bytes: record.patch.as_ref().map(|patch| patch.bytes.len()),
        verifier_stdout_bytes: record.verifier_output.as_ref().map(|output| output.0.len()),
        verifier_stderr_bytes: record.verifier_output.as_ref().map(|output| output.1.len()),
        teardown_errors: record.teardown_errors.len(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn reference_diagnostics_distinguish_all_no_reward_causes_without_content() {
        for cause in [
            NoRewardCause::VerifierTimeout,
            NoRewardCause::RewardAbsent,
            NoRewardCause::RewardInvalid,
        ] {
            let mut record = TrialRecord::failed(TrialStage::Verify, "private failure");
            record.verification = VerifyRecord::NoReward {
                cause,
                exit_status: Some(2),
            };
            record.verifier_output = Some((b"private stdout".to_vec(), b"private stderr".to_vec()));
            record.teardown_errors.push("private teardown".into());
            let summary = singleton(&record, Some(ToolTermination::Exited { code: 7 }));
            assert_eq!(summary.no_reward, Some(cause));
            assert_eq!(summary.verifier_exit_status, Some(2));
            assert_eq!(summary.solve, Some(ToolTermination::Exited { code: 7 }));
            assert_eq!(summary.verifier_stderr_bytes, Some(14));
            assert_eq!(summary.teardown_errors, 1);
            let rendered = format!("{summary:?}");
            assert!(!rendered.contains("private"));
            assert!(rendered.len() < 1024);
        }
    }

    #[test]
    fn reference_diagnostics_keep_zero_reward_and_omit_free_text_and_nonfinite_values() {
        let mut record = TrialRecord::failed(TrialStage::Oracle, "private reason");
        let failed = singleton(&record, None);
        assert_eq!(failed.failed_stage, Some(TrialStage::Oracle));
        assert!(!format!("{failed:?}").contains("private"));
        record.verification = VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".into(), 0.0), ("private metric".into(), 123.0)]),
            exit_status: 1,
            apply: crate::model::wire::trial::record::PatchApply::Index,
            reward_digest: "private digest".into(),
            is_reward_json: false,
        };
        let verified = singleton(&record, None);
        assert_eq!(verified.reward, Some(0.0));
        assert_eq!(verified.verifier_exit_status, Some(1));
        assert_eq!(verified.verification, "verified");
        assert!(!format!("{verified:?}").contains("private"));
        if let VerifyRecord::Verified { metrics, .. } = &mut record.verification {
            metrics.insert("reward".into(), f64::NAN);
        }
        assert_eq!(singleton(&record, None).reward, None);
        assert_eq!(singleton(&record, None).verifier_stderr_bytes, None);
    }
}
