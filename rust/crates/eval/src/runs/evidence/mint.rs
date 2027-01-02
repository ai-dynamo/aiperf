// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared mint policy: which evidence targets a serving edge mints at an
//! trial's seal and terminal, and how minted references fold into the
//! publication vocabulary. The local serving edge applies this policy
//! against the admitted run directory's custody; the detached producer
//! applies it to build and push packages. One owner, one set — the edges can
//! never drift on what evidence a trial publishes.

use crate::model::observe::payload::EvidenceRefs;
use crate::model::wire::trial::identity::RunRelativePath;

use crate::runs::evidence::EvidenceTarget;

/// The agent-stage evidence targets the serving edge mints when a trial's
/// seal applies: the evidence the seal makes durable — the validated
/// trajectory, the frozen patch, the journaled standard records, and the
/// raw-capture lane. A target whose evidence the trial does not hold fails
/// its mint and is simply absent from the publication.
pub const SEAL_MINT_TARGETS: &[EvidenceTarget] = &[
    EvidenceTarget::Trajectory,
    EvidenceTarget::Patch,
    EvidenceTarget::Records,
    EvidenceTarget::RawCapture,
];

/// The phase-end capture targets minted at a trial's terminal: an
/// external agent's retained transcript, finalized after the agent phase
/// (a validated artifact, never live telemetry). Native trials hold no
/// such artifact; their mint fails `NotFound` and the target stays absent —
/// one code path serves both agent kinds and absence is always honest.
pub const PHASE_END_MINT_TARGETS: &[EvidenceTarget] = &[EvidenceTarget::ExternalTranscript];

/// The mint set for a trial terminal: the agent-stage set (re-minted so
/// a seal-time miss heals at the terminal — the references are
/// content-bound, so an unchanged re-mint encodes to the identical
/// reference), the terminal's verification generation, and the phase-end
/// capture set.
#[must_use]
pub fn terminal_mint_targets(record: &RunRelativePath) -> Vec<EvidenceTarget> {
    let mut targets = SEAL_MINT_TARGETS.to_vec();
    if let Some(generation) = verify_generation_of(record) {
        targets.push(EvidenceTarget::Verification { generation });
        targets.push(EvidenceTarget::VerifyStdout { generation });
        targets.push(EvidenceTarget::VerifyStderr { generation });
    }
    targets.extend_from_slice(PHASE_END_MINT_TARGETS);
    targets
}

/// The verify generation a terminal's execution-record path names
/// (`…/verify-<g>/verification.json`), when it names one — the evidence
/// mint's per-generation targets key on it.
fn verify_generation_of(record: &RunRelativePath) -> Option<u32> {
    let mut segments = record.as_str().rsplit('/');
    if segments.next()? != "verification.json" {
        return None;
    }
    segments
        .next()?
        .strip_prefix("verify-")?
        .parse::<u32>()
        .ok()
}

/// Places one minted reference under its target's publication key.
pub fn insert_evidence_ref(refs: &mut EvidenceRefs, target: &EvidenceTarget, encoded: String) {
    match target {
        EvidenceTarget::Trajectory => refs.trajectory = Some(encoded),
        EvidenceTarget::Patch => refs.patch = Some(encoded),
        EvidenceTarget::Records => refs.records = Some(encoded),
        EvidenceTarget::RawCapture => refs.raw_capture = Some(encoded),
        EvidenceTarget::Verification { generation } => {
            refs.verification.insert(*generation, encoded);
        }
        EvidenceTarget::VerifyStdout { generation } => {
            refs.verify_stdout.insert(*generation, encoded);
        }
        EvidenceTarget::VerifyStderr { generation } => {
            refs.verify_stderr.insert(*generation, encoded);
        }
        EvidenceTarget::ExternalTranscript => refs.external_transcript = Some(encoded),
        EvidenceTarget::TrajectoryPayload { seq, role } => {
            refs.trajectory_payloads
                .insert(format!("{seq}:{role}"), encoded);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_terminal_mint_set_keys_verification_on_the_record_path() {
        let record = RunRelativePath::new(
            "trials/profile-a/task-one/rep-0/trial-0/verify-2/verification.json",
        )
        .expect("valid record path");
        let targets = terminal_mint_targets(&record);
        assert!(targets.contains(&EvidenceTarget::Trajectory));
        assert!(targets.contains(&EvidenceTarget::Verification { generation: 2 }));
        assert!(targets.contains(&EvidenceTarget::VerifyStdout { generation: 2 }));
        assert!(targets.contains(&EvidenceTarget::VerifyStderr { generation: 2 }));
        assert!(targets.contains(&EvidenceTarget::ExternalTranscript));

        // A record path that names no verify generation mints no
        // per-generation targets.
        let record = RunRelativePath::new("trials/profile-a/task-one/rep-0/trial-0/records.jsonl")
            .expect("valid record path");
        let targets = terminal_mint_targets(&record);
        assert!(!targets.iter().any(|target| matches!(
            target,
            EvidenceTarget::Verification { .. }
                | EvidenceTarget::VerifyStdout { .. }
                | EvidenceTarget::VerifyStderr { .. }
        )));
    }

    #[test]
    fn every_minted_target_folds_into_the_publication_vocabulary() {
        let mut refs = EvidenceRefs::default();
        for (index, target) in terminal_mint_targets(
            &RunRelativePath::new("trials/p/t/rep-0/trial-0/verify-0/verification.json")
                .expect("valid record path"),
        )
        .into_iter()
        .enumerate()
        {
            insert_evidence_ref(&mut refs, &target, format!("ev1.ref-{index}"));
        }
        assert_eq!(refs.trajectory.as_deref(), Some("ev1.ref-0"));
        assert_eq!(refs.patch.as_deref(), Some("ev1.ref-1"));
        assert_eq!(refs.records.as_deref(), Some("ev1.ref-2"));
        assert_eq!(refs.raw_capture.as_deref(), Some("ev1.ref-3"));
        assert_eq!(
            refs.verification.get(&0).map(String::as_str),
            Some("ev1.ref-4")
        );
        assert_eq!(
            refs.external_transcript.as_deref(),
            Some("ev1.ref-7"),
            "the phase-end capture set follows the verify generation's"
        );
    }
}
