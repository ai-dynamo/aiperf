// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's resource capacity ledger (Provision stage).
//!
//! Atomic reservation and exact release of suite trial slots, CPU millicores
//! and memory bytes.
//! Per-profile model permits are a separate scheduler pool, because they are
//! held for a trial's Agent stage only.
//!
//! Reservations are scheduling estimates (backpressure), never enforced
//! Docker quotas. A task whose declared resources exceed the host's fixed
//! capacities is NOT refused admission (Harbor has no admission
//! refusal): its reservation clamps to the full capacity so it schedules
//! alone when the ledger drains, and the oversubscription is disclosed by
//! the caller. What provision then does with an oversubscribed dimension
//! matches pinned Harbor's docker environment exactly: the declared CPU
//! count passes through to `docker create --cpus` unclamped (as does
//! Harbor's `_effective_cpus`/`main["cpus"]` path), so a count above the
//! host's CPUs is refused by the daemon at container create — an
//! environment-open infrastructure failure per trial, never a scored
//! outcome — while a declared memory above host RAM is accepted by the
//! daemon and the task runs. Refusing such a task up front would be a bound
//! firing on a legitimate benchmark run.

/// One trial's resource request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrialResources {
    /// CPU millicores the trial's containers may use.
    pub cpu_millis: u64,
    /// Memory bytes the trial's containers may use.
    pub memory_bytes: u64,
}

/// Fixed capacities of one suite run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLimits {
    trial_slots: usize,
    cpu_millis: u64,
    memory_bytes: u64,
}

impl ResourceLimits {
    /// Finite positive capacities.
    pub fn new(
        trial_slots: usize,
        cpu_millis: u64,
        memory_bytes: u64,
    ) -> Result<Self, CapacityError> {
        if trial_slots == 0 {
            return Err(CapacityError::ZeroCapacity("trial_slots"));
        }
        if cpu_millis == 0 {
            return Err(CapacityError::ZeroCapacity("cpu_millis"));
        }
        if memory_bytes == 0 {
            return Err(CapacityError::ZeroCapacity("memory_bytes"));
        }
        Ok(Self {
            trial_slots,
            cpu_millis,
            memory_bytes,
        })
    }

    /// The CPU millicores the suite may hold at once.
    pub fn cpu_millis(&self) -> u64 {
        self.cpu_millis
    }
}

/// A capacity the ledger cannot honor.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CapacityError {
    /// A configured capacity is zero.
    #[error("eval run capacity {0} must be positive")]
    ZeroCapacity(&'static str),
}

/// Which declared dimensions of one task's request exceed the host's fixed
/// capacities (the reservation clamps to the full capacity and the task is
/// scheduled alone once the ledger drains; what an oversubscribed dimension
/// does at provision is per-dimension — see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Oversubscription {
    /// Declared CPU millicores exceeded the suite's capacity.
    pub cpu: bool,
    /// Declared memory bytes exceeded the suite's capacity.
    pub memory: bool,
}

/// The mutable ledger: what remains of the fixed limits.
pub struct ResourceCapacityLedger {
    trial_slots: usize,
    cpu_millis: u64,
    memory_bytes: u64,
}

impl From<&ResourceLimits> for ResourceCapacityLedger {
    fn from(limits: &ResourceLimits) -> Self {
        Self {
            trial_slots: limits.trial_slots,
            cpu_millis: limits.cpu_millis,
            memory_bytes: limits.memory_bytes,
        }
    }
}

impl ResourceCapacityLedger {
    /// Trials to reserve every requested resource atomically.
    pub fn try_reserve(&mut self, request: &TrialResources) -> bool {
        if self.trial_slots == 0
            || self.cpu_millis < request.cpu_millis
            || self.memory_bytes < request.memory_bytes
        {
            return false;
        }
        self.trial_slots -= 1;
        self.cpu_millis -= request.cpu_millis;
        self.memory_bytes -= request.memory_bytes;
        true
    }

    /// Returns one previously reserved request to the pool.
    pub fn release(&mut self, request: &TrialResources) {
        self.trial_slots += 1;
        self.cpu_millis += request.cpu_millis;
        self.memory_bytes += request.memory_bytes;
    }

    /// The free trial slots.
    #[cfg(test)]
    pub fn free_slots(&self) -> usize {
        self.trial_slots
    }

    /// Resolves one task's reservation against the fixed limits without
    /// refusing the task: a request beyond the host's capacity
    /// clamps to the full capacity — it reserves every weighted resource, so
    /// it admits only onto an idle ledger (scheduled alone), never livelocks
    /// a `try_reserve` retry loop, and the oversubscription is returned for
    /// the caller to disclose. Clamped reservations are scheduling
    /// backpressure only; they are not enforced as Docker quotas.
    pub fn reservation_for(
        limits: &ResourceLimits,
        request: &TrialResources,
    ) -> (TrialResources, Option<Oversubscription>) {
        let mut clamped = *request;
        let cpu = clamped.cpu_millis > limits.cpu_millis;
        if cpu {
            clamped.cpu_millis = limits.cpu_millis;
        }
        let memory = clamped.memory_bytes > limits.memory_bytes;
        if memory {
            clamped.memory_bytes = limits.memory_bytes;
        }
        (
            clamped,
            (cpu || memory).then_some(Oversubscription { cpu, memory }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ledger_restores_an_exhausted_request() {
        let limits = ResourceLimits::new(1, 2000, 128).expect("limits are valid");
        let request = TrialResources {
            cpu_millis: 2000,
            memory_bytes: 128,
        };
        let mut ledger = ResourceCapacityLedger::from(&limits);
        assert!(ledger.try_reserve(&request));
        assert!(
            !ledger.try_reserve(&request),
            "all weighted capacities must be exhausted together"
        );
        ledger.release(&request);
        assert!(
            ledger.try_reserve(&request),
            "a completed reservation must restore every weighted capacity"
        );
    }

    #[test]
    fn slots_cpu_and_memory_each_gate_admission_atomically() {
        let limits = ResourceLimits::new(2, 1500, 1024).expect("limits are valid");
        let mut ledger = ResourceCapacityLedger::from(&limits);
        let small = TrialResources {
            cpu_millis: 1000,
            memory_bytes: 512,
        };
        assert!(ledger.try_reserve(&small));
        assert!(
            !ledger.try_reserve(&small),
            "CPU is short; nothing is taken"
        );
        assert_eq!(ledger.free_slots(), 1, "a refused reserve takes no slot");
        let tiny = TrialResources {
            cpu_millis: 500,
            memory_bytes: 512,
        };
        assert!(ledger.try_reserve(&tiny));
        assert!(!ledger.try_reserve(&TrialResources {
            cpu_millis: 0,
            memory_bytes: 0,
        }));
    }

    #[test]
    fn an_oversized_request_clamps_and_discloses_instead_of_refusing() {
        // A task bigger than the host is not refused admission —
        // the reservation clamps to full capacity (admitting only onto an
        // idle ledger) and the oversubscription is disclosed. The clamp is a
        // scheduling estimate only; this fake-ledger test models no
        // provision, and on Docker the declared CPU count passes to
        // `docker create` unclamped (the daemon refuses a count above the
        // host's), while over-host memory is accepted and runs.
        let limits = ResourceLimits::new(1, 1000, 64).expect("limits are valid");
        let (clamped, oversubscribed) = ResourceCapacityLedger::reservation_for(
            &limits,
            &TrialResources {
                cpu_millis: 2000,
                memory_bytes: 32,
            },
        );
        assert_eq!(clamped.cpu_millis, 1000);
        assert_eq!(clamped.memory_bytes, 32);
        assert_eq!(
            oversubscribed,
            Some(Oversubscription {
                cpu: true,
                memory: false
            })
        );
        let mut ledger = ResourceCapacityLedger::from(&limits);
        assert!(
            ledger.try_reserve(&clamped),
            "a clamped reservation admits onto an idle ledger"
        );
        assert!(
            !ledger.try_reserve(&TrialResources {
                cpu_millis: 1,
                memory_bytes: 1,
            }),
            "the clamped reservation holds every weighted capacity"
        );
        ledger.release(&clamped);

        let in_envelope = TrialResources {
            cpu_millis: 500,
            memory_bytes: 32,
        };
        let (untouched, none) = ResourceCapacityLedger::reservation_for(&limits, &in_envelope);
        assert_eq!(untouched, in_envelope);
        assert_eq!(none, None);

        assert!(ResourceLimits::new(0, 1, 1).is_err());
    }
}
