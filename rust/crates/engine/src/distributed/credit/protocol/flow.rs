// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored peer facts and explicit negotiated credit resources.
//!
//! These values do not enable a capability. Admission must bind the exact
//! immutable contract and production owners must conserve every charge first.

use std::num::NonZeroU32;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::model::distributed::credit_flow::{
    DirectionBudget, OperationBudget, WindowBudget,
};
use {
    aiperf_workloads::input::execution_input::admissible_auto_width_range,
    aiperf_workloads::input::execution_input::effective_credit_width,
};

use super::eager::CREDIT_EAGER_CEILING;
use crate::distributed::credit::issuer::IssuerPhase;

/// Local execution width provenance, never a transport allocation size.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "slots",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SlotPolicy {
    /// Owning runtime resolution of an explicit authored width.
    FixedResolved(NonZeroU32),
    /// Actual peer-host resolution, immutably bound during admission. The
    /// admissible range is the runtime-derived floor/cap the declaration must
    /// land in (a static-accuracy run admits only its per-group problem share).
    AutoPeerDeclared {
        /// Smallest admissible declared width.
        min: NonZeroU32,
        /// Largest admissible declared width.
        max: NonZeroU32,
    },
}

/// Maximum unresolved authored credits, including completed unreported work.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "credits",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum AuthoredRetention {
    /// Proven by the issuer's normalized exact credit budget, not rate × time.
    Finite(u64),
    /// No finite bound established; ordinary async execution remains supported.
    Unbounded,
}

/// Frozen partition-authored facts. No local quota defaults imply negotiation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreditPeerPlan {
    /// Provenance and expectation of the declared local width.
    pub slot_policy: SlotPolicy,
    /// Exact number of executed phases: the authored count, re-keyed to the
    /// lowered count by [`Self::with_lowered_phase_count`] when they differ.
    pub phase_count: u32,
    /// One unresolved-credit bound per phase.
    pub retention: Vec<AuthoredRetention>,
}

impl CreditPeerPlan {
    /// Derive only facts available from the actual typed worker partition.
    /// AUTO is never resolved using the controller's CPU budget.
    /// `accuracy_problem_count` is the run's static-accuracy grading pool size
    /// when it has one — the engine caps a member's width at its per-group
    /// problem share, so the width contract must match that reduction.
    pub fn for_partition(
        run: &BenchmarkRun,
        accuracy_problem_count: Option<u64>,
        worker_group_count: u64,
    ) -> Result<Self> {
        let phase_count = u32::try_from(run.cfg.phases.as_ref().map_or(0, Vec::len))?;
        ensure!(phase_count > 0, "credit peer plan requires authored phases");
        let slot_policy = if run
            .cfg
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.workers)
            .is_some()
        {
            // The authored width is the runtime-resolved width AFTER the
            // execution reductions the credit lane sees (the static-accuracy
            // grading pool caps a member at its per-group problem share).
            let slots = u32::try_from(effective_credit_width(
                run,
                accuracy_problem_count,
                worker_group_count,
            )?)?;
            SlotPolicy::FixedResolved(
                NonZeroU32::new(slots)
                    .ok_or_else(|| anyhow::anyhow!("resolved worker width is zero"))?,
            )
        } else {
            let (min, max) =
                admissible_auto_width_range(run, accuracy_problem_count, worker_group_count)?;
            SlotPolicy::AutoPeerDeclared { min, max }
        };
        Ok(Self {
            slot_policy,
            phase_count,
            // Graph node request budgets and session budgets are not necessarily
            // credit budgets. Only the normalized issuer can establish that.
            retention: vec![AuthoredRetention::Unbounded; phase_count as usize],
        })
    }

    /// Re-key the plan to a lowering's executed phase list when it differs
    /// from the authored one.
    ///
    /// Legacy agentic replay lowers its authored phases into a synthesized
    /// warmup barrier plus the retained profiling phases, and both the
    /// controller's issuer and every worker group index phases by that lowered
    /// list, so the peer's phase inventory must be the lowered one.
    pub fn with_lowered_phase_count(mut self, phase_count: usize) -> Result<Self> {
        let phase_count = u32::try_from(phase_count)?;
        ensure!(
            phase_count > 0,
            "credit peer plan requires at least one lowered phase"
        );
        self.phase_count = phase_count;
        self.retention = vec![AuthoredRetention::Unbounded; phase_count as usize];
        Ok(self)
    }

    /// Bind exact normalized issuer credit counts. Duration/rate and session
    /// counts alone never establish a finite unresolved-credit limit.
    pub fn with_issuer_bounds(mut self, phases: &[IssuerPhase]) -> Result<Self> {
        ensure!(
            phases.len() == self.phase_count as usize,
            "issuer and peer phase counts differ"
        );
        self.retention = phases
            .iter()
            .map(|phase| {
                phase
                    .requests
                    .map_or(AuthoredRetention::Unbounded, AuthoredRetention::Finite)
            })
            .collect();
        self.validate()?;
        Ok(self)
    }

    /// Check untrusted decoded shape before any phase/slot state is allocated.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.phase_count > 0 && self.retention.len() == self.phase_count as usize,
            "credit peer plan phase inventory differs"
        );
        Ok(())
    }

    /// Check the immutable admitted declaration against the admitted range.
    pub fn validate_slots(&self, declared: u32) -> Result<NonZeroU32> {
        let declared = NonZeroU32::new(declared)
            .ok_or_else(|| anyhow::anyhow!("declared worker width is zero"))?;
        match self.slot_policy {
            SlotPolicy::FixedResolved(expected) => {
                ensure!(
                    declared == expected,
                    "declared worker width differs from resolved authored width"
                );
            }
            SlotPolicy::AutoPeerDeclared { min, max } => {
                ensure!(
                    declared >= min && declared <= max,
                    "declared worker width is outside the admissible range"
                );
            }
        }
        Ok(declared)
    }

    /// Reject range errors before sparse NoRequest state can grow.
    pub fn validate_slot(&self, declared: NonZeroU32, phase: u32, slot: u32) -> Result<()> {
        self.validate()?;
        self.validate_slots(declared.get())?;
        ensure!(
            phase < self.phase_count && slot < declared.get(),
            "credit phase or slot is out of range"
        );
        Ok(())
    }

    /// Canonical authored-plan digest for the owning admission receipt.
    /// This is a binding value, not evidence that an exchange was negotiated.
    pub fn digest(&self) -> Result<[u8; 32]> {
        self.validate()?;
        let mut hash = blake3::Hasher::new();
        hash.update(b"aiperf.credit.peer-plan.v1\0");
        match self.slot_policy {
            SlotPolicy::FixedResolved(slots) => {
                hash.update(&[0]);
                hash.update(&slots.get().to_le_bytes());
            }
            SlotPolicy::AutoPeerDeclared { min, max } => {
                hash.update(&[1]);
                hash.update(&min.get().to_le_bytes());
                hash.update(&max.get().to_le_bytes());
            }
        }
        hash.update(&self.phase_count.to_le_bytes());
        for bound in &self.retention {
            match bound {
                AuthoredRetention::Finite(credits) => {
                    hash.update(&[0]);
                    hash.update(&credits.to_le_bytes());
                }
                AuthoredRetention::Unbounded => {
                    hash.update(&[1]);
                }
            }
        }
        Ok(*hash.finalize().as_bytes())
    }
}

/// Exact quotas agreed by both peers for one immutable authored peer plan.
/// Owning admission must compare its digest; construction is not an exchange.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegotiatedFlow {
    /// Independently frozen authored plan, not a payload-selected configuration.
    pub plan_digest: [u8; 32],
    /// Controller-to-worker conserved transport resources.
    pub commands: DirectionBudget,
    /// Worker-to-controller conserved transport resources.
    pub events: DirectionBudget,
    /// Accepted operations beyond ordinary receive dequeue.
    pub operations: OperationBudget,
}

impl NegotiatedFlow {
    /// Reject a changed plan, width, or invalid resource equation before admission.
    pub fn validate(&self, expected: &CreditPeerPlan) -> Result<()> {
        ensure!(
            self.plan_digest == expected.digest()?,
            "negotiated credit plan digest differs"
        );
        for direction in [self.commands, self.events] {
            direction.validate()?;
            ensure!(
                (direction.max_message_bytes as usize) < CREDIT_EAGER_CEILING,
                "credit message budget exceeds eager safety ceiling"
            );
        }
        self.operations.validate()?;
        Ok(())
    }

    /// Canonical receipt binding over every resource quantity and actual width.
    pub fn digest(&self, expected: &CreditPeerPlan) -> Result<[u8; 32]> {
        self.validate(expected)?;
        let mut hash = blake3::Hasher::new();
        hash.update(b"aiperf.credit.negotiated-flow.v1\0");
        hash.update(&self.plan_digest);
        for direction in [self.commands, self.events] {
            for window in [direction.ordinary, direction.reserved] {
                hash.update(&window.items.to_le_bytes());
                hash.update(&window.bytes.to_le_bytes());
                hash.update(&window.messages.to_le_bytes());
            }
            hash.update(&direction.max_message_bytes.to_le_bytes());
            hash.update(&direction.max_batch_items.to_le_bytes());
        }
        hash.update(&self.operations.ping.to_le_bytes());
        Ok(*hash.finalize().as_bytes())
    }

    /// The fixed controller base grant for one admitted member: the conserved
    /// transport resources every credit lane gets, derived from the transport's
    /// verified sealed eager limit (never an invented number). The reserved
    /// window holds half the ordinary item count and an eighth of the ordinary
    /// byte/message budget — cancellation and finalization never overtake
    /// ordinary work. Construction binds the authored plan's digest; it is not
    /// an exchange.
    pub fn base_grant(plan: &CreditPeerPlan, max_message_bytes: u32) -> Result<Self> {
        plan.validate()?;
        ensure!(
            max_message_bytes > 0 && (max_message_bytes as usize) < CREDIT_EAGER_CEILING,
            "credit base grant message limit is outside the eager ceiling"
        );
        let bytes = u64::from(max_message_bytes);
        let direction = DirectionBudget {
            ordinary: WindowBudget {
                items: 1024,
                bytes: 16 * bytes,
                messages: 16,
            },
            reserved: WindowBudget {
                items: 512,
                bytes: 2 * bytes,
                messages: 2,
            },
            max_message_bytes,
            max_batch_items: 256,
        };
        Ok(Self {
            plan_digest: plan.digest()?,
            commands: direction,
            events: direction,
            operations: OperationBudget { ping: 1 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::distributed::credit_flow::WindowBudget;

    fn plan() -> CreditPeerPlan {
        CreditPeerPlan {
            slot_policy: SlotPolicy::AutoPeerDeclared {
                min: NonZeroU32::new(1).unwrap(),
                max: NonZeroU32::new(4).unwrap(),
            },
            phase_count: 2,
            retention: vec![AuthoredRetention::Unbounded; 2],
        }
    }

    fn run(workers: Option<u32>, minimum: u32) -> BenchmarkRun {
        run_ex(workers, minimum, 2, 1)
    }

    fn run_ex(
        workers: Option<u32>,
        minimum: u32,
        concurrency: u32,
        worker_groups: u32,
    ) -> BenchmarkRun {
        let cfg = aiperf_core::config::model::BenchmarkConfig {
            runtime: Some(
                serde_json::from_value(serde_json::json!({
                    "workers": workers, "workers_min": minimum, "worker_groups": worker_groups, "ui": "none",
                }))
                .unwrap(),
            ),
            phases: Some(
                serde_json::from_value(serde_json::json!([{
                    "type": "concurrency", "name": "profiling", "exclude_from_results": false,
                    "seamless": false, "requests": 100, "concurrency": concurrency,
                }]))
                .unwrap(),
            ),
            ..Default::default()
        };
        BenchmarkRun {
            benchmark_id: "credit-peer-plan".into(),
            artifact_dir: "/tmp/credit-peer-plan".into(),
            cfg,
            cli_command: None,
            label: "credit-peer-plan".into(),
            random_seed: Some(1),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[test]
    fn fixed_width_reuses_runtime_clamp_then_minimum_and_auto_is_not_host_attested() {
        let fixed = CreditPeerPlan::for_partition(&run(Some(16), 3), None, 1).unwrap();
        assert_eq!(
            fixed.slot_policy,
            SlotPolicy::FixedResolved(NonZeroU32::new(3).unwrap())
        );
        let auto = CreditPeerPlan::for_partition(&run(None, 3), None, 1).unwrap();
        assert_eq!(
            auto.slot_policy,
            SlotPolicy::AutoPeerDeclared {
                min: NonZeroU32::new(3).unwrap(),
                max: NonZeroU32::new(3).unwrap(),
            }
        );
        assert_eq!(auto.retention, vec![AuthoredRetention::Unbounded]);
        let bound = auto
            .with_issuer_bounds(&[IssuerPhase {
                full_pass: None,
                requests: Some(100),
                ..Default::default()
            }])
            .unwrap();
        assert_eq!(bound.retention, vec![AuthoredRetention::Finite(100)]);
    }

    #[test]
    fn auto_width_is_bounded_by_the_admissible_range() {
        let plan = plan();
        let width = plan.validate_slots(4).unwrap();
        plan.validate_slot(width, 1, 3).unwrap();
        assert!(plan.validate_slots(0).is_err());
        assert!(plan.validate_slots(5).is_err(), "above the admissible cap");
        assert!(plan.validate_slot(width, 2, 0).is_err());
        assert!(plan.validate_slot(width, 0, 4).is_err());
    }

    #[test]
    fn static_accuracy_pool_caps_the_credit_width() {
        // The engine caps a member's width at its per-group problem share, so
        // the fixed expectation and the AUTO floor must match it: 7 problems
        // across 2 groups admit at most 3, whatever the authored grid.
        let fixed = CreditPeerPlan::for_partition(&run_ex(Some(16), 1, 16, 2), Some(7), 2).unwrap();
        assert_eq!(
            fixed.slot_policy,
            SlotPolicy::FixedResolved(NonZeroU32::new(3).unwrap())
        );
        let auto = CreditPeerPlan::for_partition(&run_ex(None, 4, 16, 2), Some(5), 2).unwrap();
        assert_eq!(
            auto.slot_policy,
            SlotPolicy::AutoPeerDeclared {
                min: NonZeroU32::new(2).unwrap(),
                max: NonZeroU32::new(2).unwrap(),
            }
        );
    }

    #[test]
    fn fixed_slots_and_exact_retention_change_admission_digest() {
        let original = plan();
        let mut changed = original.clone();
        changed.slot_policy = SlotPolicy::FixedResolved(NonZeroU32::new(3).unwrap());
        assert!(changed.validate_slots(2).is_err());
        assert_ne!(original.digest().unwrap(), changed.digest().unwrap());
        changed.retention[1] = AuthoredRetention::Finite(100);
        assert_ne!(original.digest().unwrap(), changed.digest().unwrap());
        changed.retention.pop();
        assert!(changed.digest().is_err());
    }

    #[test]
    fn the_base_grant_binds_the_plan_and_conserves_fixed_inventories() {
        let plan = plan();
        let grant = NegotiatedFlow::base_grant(&plan, 4096).unwrap();
        assert!(grant.validate(&plan).is_ok());
        assert_eq!(grant.plan_digest, plan.digest().unwrap());
        // Reserved: half the items, an eighth of the byte/message budget.
        for direction in [grant.commands, grant.events] {
            assert_eq!(direction.ordinary.items, 1024);
            assert_eq!(direction.ordinary.messages, 16);
            assert_eq!(direction.ordinary.bytes, 16 * 4096);
            assert_eq!(direction.reserved.items, 512);
            assert_eq!(direction.reserved.messages, 2);
            assert_eq!(direction.reserved.bytes, 2 * 4096);
            assert_eq!(direction.max_batch_items, 256);
        }
        // The grant binds the exact plan: a different plan's digest refuses.
        let mut other = plan.clone();
        other.slot_policy = SlotPolicy::FixedResolved(NonZeroU32::new(2).unwrap());
        assert!(grant.validate(&other).is_err());
        // The message limit must stay under the eager ceiling.
        assert!(NegotiatedFlow::base_grant(&plan, 0).is_err());
        assert!(NegotiatedFlow::base_grant(&plan, (CREDIT_EAGER_CEILING + 1) as u32).is_err());
    }

    #[test]
    fn negotiated_receipt_binds_the_plan_and_each_resource_quantity() {
        let plan = plan();
        let direction = DirectionBudget {
            ordinary: WindowBudget {
                items: 8,
                bytes: 8192,
                messages: 2,
            },
            reserved: WindowBudget {
                items: 4,
                bytes: 4096,
                messages: 1,
            },
            max_message_bytes: 4096,
            max_batch_items: 4,
        };
        let flow = NegotiatedFlow {
            plan_digest: plan.digest().unwrap(),
            commands: direction,
            events: direction,
            operations: OperationBudget { ping: 2 },
        };
        let original = flow.digest(&plan).unwrap();
        let mut changed = flow.clone();
        changed.operations.ping += 1;
        assert_ne!(original, changed.digest(&plan).unwrap());
        changed = flow.clone();
        changed.events.reserved.bytes += 1;
        assert_ne!(original, changed.digest(&plan).unwrap());
        changed.plan_digest[0] ^= 1;
        assert!(changed.validate(&plan).is_err());
        assert!(serde_json::from_str::<NegotiatedFlow>("{\"unknown\":1}").is_err());
    }

    #[test]
    fn a_reserved_window_must_admit_the_declared_maximum() {
        let mut budget = DirectionBudget {
            ordinary: WindowBudget {
                items: 2,
                bytes: 4096,
                messages: 1,
            },
            reserved: WindowBudget {
                items: 2,
                bytes: 4096,
                messages: 1,
            },
            max_message_bytes: 4096,
            max_batch_items: 2,
        };
        budget.validate().unwrap();
        budget.reserved.bytes -= 1;
        assert!(budget.validate().is_err());
    }
}
