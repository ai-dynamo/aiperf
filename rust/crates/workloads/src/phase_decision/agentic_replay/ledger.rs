// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The canonical agentic branch ledger: the real per-phase event counters
//! exported as `branch_stats` (oracle `BranchOrchestrator.stats`,
//! `timing/branch_orchestrator.py`, AgentX 1.1 `0ed3616cc`).
//!
//! One ledger per PHASE driver; it accumulates across recycled tree instances
//! within the phase (the orchestrator persists across recycles) and is never
//! carried across a phase boundary. Counters increment only at the real event
//! sites listed in the driver; there are no default injections and no
//! request-only counts. Each phase's snapshot is exported in its own
//! per-phase summary, and the run-level object sums every profiling phase's
//! snapshot, never warmup (AgentX 1.1 `0ed3616cc`
//! `records/records_manager.py`; composed in
//! `execute/branch_stats.rs`).

use std::collections::HashSet;

use aiperf_core::model::report::report_output::BranchStats;

use {
    crate::phase_decision::agentic_replay::instance::FirstDisposition,
    crate::phase_decision::agentic_replay::instance::RegistrationOrigin,
};

/// Per-phase real event counters (oracle `BranchStats`).
#[derive(Debug, Default)]
pub struct AgenticBranchLedger {
    children_spawned: u64,
    children_completed: u64,
    children_errored: u64,
    children_truncated: u64,
    children_delayed: u64,
    parents_suspended: u64,
    parents_resumed: u64,
    parents_failed_due_to_child_error: u64,
    joins_suppressed: u64,
    joins_abandoned: u64,
    /// Join suspensions already counted, keyed by (instance root, occurrence,
    /// turn) so a seeded-waiting parent that later parks is not double-counted
    /// and a RECYCLED instance on the same lane counts separately.
    suspended_keys: HashSet<(uuid::Uuid, usize, usize)>,
}

impl AgenticBranchLedger {
    /// A child occurrence registered live (seeded inheritance or causal fire;
    /// oracle seed 675-758 / dynamic registration 936-1001).
    pub fn register_child(&mut self) {
        self.children_spawned += 1;
    }

    /// A fired SPAWN child scheduled its turn-0 at a positive recorded offset
    /// (oracle 1263-1292; never decremented).
    pub fn child_delayed(&mut self) {
        self.children_delayed += 1;
    }

    /// A child occurrence terminated cleanly at its authored final turn
    /// (oracle on_child_leaf_reached 1667-1675).
    pub fn child_completed(&mut self) {
        self.children_completed += 1;
    }

    /// A child occurrence terminated with an error outcome, or its causal
    /// registration/build failed (oracle 936-952 / 1750-1766).
    pub fn child_errored(&mut self) {
        self.children_errored += 1;
    }

    /// A causal child's first-BUILD failure: its registration rolls back and
    /// the failure counts as errored (oracle gather rollback 1047-1055, net
    /// spawn 0 + errored 1). Seeded first-build failures propagate as a phase
    /// error instead (strategy 1828-1829) and never reach this counter.
    pub fn child_registration_failed(&mut self) {
        self.children_spawned = self.children_spawned.saturating_sub(1);
        self.children_errored += 1;
    }

    /// A child occurrence stopped with unplayed turns: refused continuation,
    /// seeded initial refusal, deferred-then-rejected, overflow, or a
    /// cancelled parked/seeded-delayed dispatch (oracle on_child_stopped
    /// family 1677-1698; 324-325; 1554-1557). Causal initial refusal and
    /// causal first-build failure roll the registration back instead.
    pub fn child_truncated(
        &mut self,
        origin: RegistrationOrigin,
        first_disposition: FirstDisposition,
    ) {
        if origin == RegistrationOrigin::Fired && first_disposition == FirstDisposition::Pending {
            // Causal initial-dispatch refusal / first-build failure:
            // registration rolls back and the stop is counted (oracle
            // 1115/1123, gather 1047-1055, 1567-1573).
            self.children_spawned = self.children_spawned.saturating_sub(1);
        }
        self.children_truncated += 1;
    }

    /// A parent join turn parked (oracle 1442). Idempotent per
    /// (instance root, occurrence, turn): a seeded-waiting parent counted at
    /// registration is not re-counted when its turn later parks.
    pub fn parent_suspended(
        &mut self,
        root_uuid: uuid::Uuid,
        occurrence: usize,
        turn_index: usize,
    ) {
        if self
            .suspended_keys
            .insert((root_uuid, occurrence, turn_index))
        {
            self.parents_suspended += 1;
        }
    }

    /// A released join turn was ACCEPTED by the replay gate — retained or
    /// issued (oracle `_release_blocked_join` → `gate.submit`
    /// retained-result 1647-1656/249/273).
    pub fn join_resumed(&mut self) {
        self.parents_resumed += 1;
    }

    /// A released join turn was refused at immediate issue (oracle 1652-1656).
    pub fn join_suppressed(&mut self) {
        self.joins_suppressed += 1;
    }

    /// A rebuilt join drained without all prerequisite registrations.
    pub fn join_abandoned(&mut self) {
        self.joins_abandoned += 1;
    }

    /// A parent was abandoned because one of its children errored under the
    /// DAG-scoped fail-fast opt-in (oracle `_handle_child_errored_fail_fast`,
    /// `timing/branch_orchestrator.py`). Never incremented on the
    /// default path, where an errored child is ordinary child-done accounting (`0ed3616cc`).
    pub fn parent_failed_due_to_child_error(&mut self) {
        self.parents_failed_due_to_child_error += 1;
    }

    /// The exported snapshot (oracle `BranchStats`; the native graph-only
    /// fields stay zero here — they belong to the graph engine).
    pub fn snapshot(&self) -> BranchStats {
        BranchStats {
            children_spawned: self.children_spawned,
            children_completed: self.children_completed,
            children_errored: self.children_errored,
            children_truncated: self.children_truncated,
            children_delayed: self.children_delayed,
            parents_suspended: self.parents_suspended,
            parents_resumed: self.parents_resumed,
            parents_failed_due_to_child_error: self.parents_failed_due_to_child_error,
            joins_suppressed: self.joins_suppressed,
            joins_abandoned: self.joins_abandoned,
            graphs_admitted: 0,
            graphs_completed_to_end: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(ledger: &AgenticBranchLedger) -> [u64; 9] {
        let s = ledger.snapshot();
        [
            s.children_spawned,
            s.children_completed,
            s.children_errored,
            s.children_truncated,
            s.children_delayed,
            s.parents_suspended,
            s.parents_resumed,
            s.parents_failed_due_to_child_error,
            s.joins_suppressed,
        ]
    }

    /// Counter vectors exercise first-issue, child-settlement and join accounting.
    /// These tests do not establish executed parity against the AgentX 1.1
    /// target (`0ed3616cc`); available probe reference: `e4bb2f83`.

    #[test]
    fn probe_a1_causal_first_issue_rejection_rolls_spawn_back() {
        // a1_eager_first_issue_rejected: spawned 0, truncated 1.
        let mut ledger = AgenticBranchLedger::default();
        ledger.register_child();
        ledger.child_truncated(RegistrationOrigin::Fired, FirstDisposition::Pending);
        assert_eq!(counts(&ledger), [0, 0, 0, 1, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn probe_a2_a3_registration_or_build_failure_is_errored_not_spawned() {
        // a2_eager_first_issue_exception / a3_start_branch_child_exception:
        // errored 1, spawned 0. The ghost-registration failure never counted a
        // spawn; the causal first-build failure rolls the spawn back.
        let mut ledger = AgenticBranchLedger::default();
        ledger.child_errored(); // ghost registration failure (spawn unchanged)
        assert_eq!(counts(&ledger), [0, 0, 1, 0, 0, 0, 0, 0, 0]);
        let mut ledger = AgenticBranchLedger::default();
        ledger.register_child();
        ledger.child_registration_failed();
        assert_eq!(counts(&ledger), [0, 0, 1, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn probe_b_seeded_child_then_stopped_keeps_spawn() {
        // b: after seed { spawned 1, suspended 1 }; after stop { truncated 1,
        // resumed 1 } with the spawn RETAINED (no rollback for a seeded child).
        let mut ledger = AgenticBranchLedger::default();
        ledger.register_child();
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 2);
        assert_eq!(counts(&ledger), [1, 0, 0, 0, 0, 1, 0, 0, 0]);
        ledger.child_truncated(RegistrationOrigin::Seeded, FirstDisposition::Issued);
        ledger.join_resumed();
        assert_eq!(counts(&ledger), [1, 0, 0, 1, 0, 1, 1, 0, 0]);
    }

    #[test]
    fn probe_c_delayed_child_then_cutoff() {
        // c: after spawn { spawned 1, delayed 1, suspended 1 }; after cutoff
        // { spawned 0 (rolled back), truncated 1, resumed 1, delayed 1 kept }.
        let mut ledger = AgenticBranchLedger::default();
        ledger.register_child();
        ledger.child_delayed();
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 2);
        assert_eq!(counts(&ledger), [1, 0, 0, 0, 1, 1, 0, 0, 0]);
        ledger.child_truncated(RegistrationOrigin::Fired, FirstDisposition::Pending);
        ledger.join_resumed();
        assert_eq!(counts(&ledger), [0, 0, 0, 1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn probe_d_zero_branch_seed_is_all_zero() {
        let ledger = AgenticBranchLedger::default();
        assert_eq!(counts(&ledger), [0; 9]);
    }

    #[test]
    fn probe_e1_gate_retained_join_still_counts_resumed() {
        // e1: child leaf completed + join released and RETAINED by the gate
        // (no wire) counts resumed 1, suspended 1, completed 1.
        let mut ledger = AgenticBranchLedger::default();
        ledger.register_child();
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 2);
        ledger.child_completed();
        ledger.join_resumed(); // gate accepted (retained) — no wire needed
        assert_eq!(counts(&ledger), [1, 1, 0, 0, 0, 1, 1, 0, 0]);
    }

    #[test]
    fn probe_e2_join_release_refused_is_suppressed_not_resumed() {
        // e2: child leaf completed + join release refused → suppressed 1,
        // resumed 0.
        let mut ledger = AgenticBranchLedger::default();
        ledger.register_child();
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 2);
        ledger.child_completed();
        ledger.join_suppressed();
        assert_eq!(counts(&ledger), [1, 1, 0, 0, 0, 1, 0, 0, 1]);
    }

    #[test]
    fn parent_suspension_is_idempotent_per_join() {
        // A seeded-waiting parent counted at registration is not re-counted
        // when its turn later parks; a DIFFERENT join turn counts separately.
        let mut ledger = AgenticBranchLedger::default();
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 2);
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 2);
        ledger.parent_suspended(uuid::Uuid::nil(), 1, 3);
        assert_eq!(counts(&ledger), [0, 0, 0, 0, 0, 2, 0, 0, 0]);
    }

    #[test]
    fn fail_fast_parent_failure_is_exported_and_never_defaulted() {
        // The default path never counts a fail-fast parent failure: the
        // snapshot's `parents_failed_due_to_child_error` is a real counter,
        // not a hardcoded zero.
        let ledger = AgenticBranchLedger::default();
        assert_eq!(counts(&ledger)[7], 0);
        let mut ledger = AgenticBranchLedger::default();
        ledger.parent_failed_due_to_child_error();
        assert_eq!(counts(&ledger), [0, 0, 0, 0, 0, 0, 0, 1, 0]);
    }
}
