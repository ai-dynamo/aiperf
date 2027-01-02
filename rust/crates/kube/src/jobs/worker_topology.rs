// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker topology calculation for AIPerfJob admission.

use aiperf_core::config::model::runtime::{
    derived_worker_total, effective_worker_groups, worker_pods_for_total,
};
use anyhow::{Context, Result};
use serde_json::Value;

/// Private worker topology derived from an admitted job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateWorkerTopology {
    /// Number of worker pods (replicas).
    pub pods: u32,
    /// Total number of workers across all pods.
    pub total_workers: u32,
}

/// Calculate worker topology from connections per worker and the canonical run config.
pub fn private_worker_topology(
    connections_per_worker: Option<u32>,
    run_config: &str,
) -> Result<PrivateWorkerTopology> {
    let run: Value = serde_json::from_str(run_config)
        .context("decode canonical BenchmarkRun for K8s topology")?;
    let runtime = run.pointer("/cfg/runtime").and_then(Value::as_object);
    let explicit_workers = runtime
        .and_then(|runtime| runtime.get("workers"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let worker_groups = runtime
        .and_then(|runtime| runtime.get("worker_groups"))
        .and_then(Value::as_u64);
    if let Some(worker_groups) = worker_groups {
        anyhow::ensure!(
            worker_groups > 0,
            "BenchmarkRun runtime.worker_groups must be positive"
        );
    }
    let authored_worker_groups = u32::try_from(worker_groups.unwrap_or(1))
        .context("BenchmarkRun runtime.worker_groups exceeds u32")?;
    let explicit_workers = (explicit_workers >= 1)
        .then(|| u32::try_from(explicit_workers))
        .transpose()
        .context("BenchmarkRun runtime.workers exceeds u32")?;
    let max_phase_concurrency = run
        .pointer("/cfg/phases")
        .and_then(Value::as_array)
        .and_then(|phases| {
            phases
                .iter()
                .filter_map(|phase| phase.get("concurrency").and_then(Value::as_u64))
                .max()
        })
        .unwrap_or(1);
    // The arithmetic is owned by the config model so this replica derivation
    // and the SLA probe mutation's controller-owned decision cannot disagree.
    // An authored group topology owns pod replicas, never the logical total,
    // which also keeps the total stable after derived groups are stamped.
    let total_workers = derived_worker_total(
        explicit_workers,
        max_phase_concurrency,
        connections_per_worker,
    );
    Ok(PrivateWorkerTopology {
        pods: effective_worker_groups(
            authored_worker_groups,
            explicit_workers,
            max_phase_concurrency,
            connections_per_worker,
        ),
        total_workers: u32::try_from(total_workers)
            .context("derived private worker total exceeds u32")?,
    })
}

/// Keep the controller's expected worker-group topology identical to a
/// DERIVED JobSet worker replica count: `aiperf controller` reads
/// cfg.runtime.worker_groups from the shipped run config
/// (worker_group_launcher::worker_group_count_for_run), so a derived count
/// must be stamped back. An authored worker-group topology (> 1) owns the
/// pod count and already rode the materialization.
pub fn stamp_derived_worker_groups(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    worker_replicas: u32,
) {
    if worker_replicas > 1 {
        let runtime = run.cfg.runtime.get_or_insert_with(Default::default);
        if runtime.worker_groups <= 1 {
            runtime.worker_groups = worker_replicas;
        }
    }
}

/// Direct-mode `--total-workers`: stamp the run's total worker count (the
/// flag's documented `runtime.workers` mapping) and, absent an authored
/// worker-group topology, the derived worker-group count, so the rendered
/// JobSet replicas, the worker pods' AIPERF_WORKER_GROUP_COUNT, and the
/// controller's expected topology all read one number from this run config.
pub fn stamp_direct_worker_topology(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    total_workers: u32,
) -> Result<()> {
    let runtime = run.cfg.runtime.get_or_insert_with(Default::default);
    runtime.workers = Some(total_workers);
    if runtime.worker_groups <= 1 {
        runtime.worker_groups = worker_pods_for_total(u64::from(total_workers));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One topology shape: `(connections_per_worker, runtime, phase
    /// concurrencies, expected groups, expected worker total)`.
    type TopologyCase = (Option<u32>, serde_json::Value, &'static [u64], u32, u32);

    /// The replica derivation and the SLA probe mutation's controller-owned
    /// decision read one rule: for every topology shape, the pod count this
    /// function renders is exactly the core model's effective worker-group
    /// count, and its worker total is the core model's derived total.
    #[test]
    fn private_worker_topology_is_the_shared_effective_worker_group_rule() {
        let cases: &[TopologyCase] = &[
            // Authored groups own the pod count; the total stays the worker sum.
            (
                Some(1),
                serde_json::json!({"worker_groups": 3, "workers": 20}),
                &[20],
                3,
                20,
            ),
            // An authored total packs at ten workers per pod, capped at the
            // controller's group bound so the replicas it renders stay addressable.
            (
                Some(1),
                serde_json::json!({"workers": 20_000}),
                &[1],
                1024,
                20_000,
            ),
            (Some(1), serde_json::json!({"workers": 20}), &[1], 2, 20),
            (Some(1), serde_json::json!({"workers": 10}), &[1], 1, 10),
            // No total: the largest phase concurrency over connections per
            // worker. The largest is deliberately not first, so reading the
            // first phase instead of the maximum fails here.
            (Some(1), serde_json::json!({}), &[2, 30], 3, 30),
            (None, serde_json::json!({}), &[1_000], 1, 10),
            (Some(10), serde_json::json!({}), &[1_000], 10, 100),
            (None, serde_json::json!({"worker_groups": 1}), &[1], 1, 1),
            // A total within one pod is one pod, unrounded.
            (None, serde_json::json!({}), &[300], 1, 3),
            // Documented native contract (docs/kubernetes/production.md): an
            // authored total that does not fill whole pods runs on ceil(25/10)
            // pods, tiled 9/8/8 by the controller, where the oracle refuses it.
            (None, serde_json::json!({"workers": 25}), &[1], 3, 25),
            // workers_min is applied per worker group at
            // execution, not to the derived count, so it changes neither the pod
            // count nor the reported total. The pinned 1 is the point: the group
            // it provisions runs at least 50 worker processes while the
            // `private-total-workers` annotation and status.workers report 1.
            (None, serde_json::json!({"workers_min": 50}), &[1], 1, 1),
        ];
        for (connections_per_worker, runtime, concurrencies, groups, workers) in cases {
            let phases = concurrencies
                .iter()
                .map(|concurrency| serde_json::json!({"concurrency": concurrency}))
                .collect::<Vec<_>>();
            let run = serde_json::json!({"cfg": {"runtime": runtime, "phases": phases}});
            let topology = private_worker_topology(*connections_per_worker, &run.to_string())
                .unwrap_or_else(|error| panic!("{run}: {error:#}"));
            let authored = runtime
                .get("worker_groups")
                .and_then(Value::as_u64)
                .map_or(1, |groups| u32::try_from(groups).expect("small"));
            let explicit = runtime
                .get("workers")
                .and_then(Value::as_u64)
                .map(|workers| u32::try_from(workers).expect("small"));
            let max_concurrency = concurrencies.iter().copied().max().unwrap_or(1);
            assert_eq!(
                topology.pods,
                effective_worker_groups(
                    authored,
                    explicit,
                    max_concurrency,
                    *connections_per_worker
                ),
                "pods must be the shared rule's group count: {run}"
            );
            assert_eq!(topology.pods, *groups, "{run}");
            assert_eq!(
                u64::from(topology.total_workers),
                derived_worker_total(explicit, max_concurrency, *connections_per_worker),
                "{run}"
            );
            assert_eq!(topology.total_workers, *workers, "{run}");
        }
    }
}
