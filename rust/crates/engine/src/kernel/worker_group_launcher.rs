// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Always-compiled worker-group launcher-selection helpers.
//!
//! The launcher types themselves (`LocalLauncher`, `K8sLauncher`, `SlurmLauncher`) live in
//! `crate::distributed::worker_group::launcher` since they depend on the
//! velo transport and the distributed bootstrap/worker-group machinery. What stays here is
//! read unconditionally by runner mode dispatch (`aiperf`'s `execute_mode.rs`) and by
//! always-compiled runtime code (`crate::kernel::sharded_scheduled`, `crate::kernel::online_execution`)
//! regardless of whether the `distributed` feature is enabled.

// The supported worker-group ceiling is owned by the config model that bounds
// `runtime.worker_groups`, so the clamp below and the validation that refuses
// an out-of-range authored count cannot drift apart.
use aiperf_core::config::model::MAX_WORKER_GROUPS;

/// Env var selecting the launcher: `local` (default), `k8s`, or `slurm`.
pub const DISTRIBUTED_LAUNCHER_ENV: &str = "AIPERF_DISTRIBUTED_LAUNCHER";

/// Explicit opt-in admitting launcher-only worker-group identity wiring
/// (`AIPERF_WORKER_GROUP_ID`/`AIPERF_WORKER_GROUP_COUNT`) on the direct `--execute-v2`
/// boundary for solo worker-group debugging. Must be exactly `1`, and even then only the
/// identity partition (group 0 of 1, no phase ordinal bases) is admitted; every other
/// shape stays refused. The solo shape is not a distributed run: no controller, no
/// record shipping, no merge, no complete-results marker, and its report is not
/// comparable to a full run.
pub const WORKER_GROUP_SOLO_DEBUG_ENV: &str = "AIPERF_WORKER_GROUP_SOLO_DEBUG";

/// Whether [`DISTRIBUTED_LAUNCHER_ENV`] selects a **cross-host** launcher (`k8s` or
/// `slurm`), where the worker group processes already exist on separate nodes and dial the
/// controller over velo. This governs whether the runner promotes itself to the
/// distributed controller: a cross-host launcher must engage the controller even for a
/// single worker group (`worker_groups == 1`, e.g. a 2-task SLURM allocation), because a separate
/// worker group task is already waiting to register, whereas the same-host default treats
/// `worker_groups == 1` as a plain single-process run with no worker group to coordinate.
pub fn is_cross_host_launcher() -> bool {
    matches!(
        std::env::var(DISTRIBUTED_LAUNCHER_ENV).as_deref(),
        Ok("k8s") | Ok("slurm")
    )
}

/// Reads `cfg.runtime.worker_groups` from a canonical run, defaulting to one
/// process. The direct engine never inspects a JSON envelope to decide whether
/// controller promotion is required.
///
/// The value is clamped to `1..=`[`MAX_WORKER_GROUPS`]; a caller that mints
/// worker tasks from an authored count must refuse a count above the bound
/// rather than let this clamp silently shrink the topology under it. That
/// refusal is [`aiperf_core::config::validate::validate`]'s
/// `runtime.worker_groups` rule, so an authored count outside the range never
/// reaches this clamp on any authoring surface.
pub fn worker_group_count_for_run(run: &aiperf_core::config::model::BenchmarkRun) -> u32 {
    run.cfg
        .runtime
        .as_ref()
        .map(|runtime| runtime.worker_groups.clamp(1, MAX_WORKER_GROUPS))
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run the launcher-selection assertion in a fresh process.
    /// `is_cross_host_launcher` reads the process-global
    /// `AIPERF_DISTRIBUTED_LAUNCHER` variable, and this test installs several
    /// different values for it; libtest runs tests on parallel threads, and
    /// the reader is reachable from test-binary code (`GpuTelemetryRun::new`
    /// calls `is_cross_host_launcher`), so the assertion runs in its own
    /// process with the variable cleared first. Returns `true` in the parent,
    /// which then stops.
    fn ran_in_cross_host_launcher_child(test: &str) -> bool {
        aiperf_test_support::isolation::ran_in_child(test, &[(DISTRIBUTED_LAUNCHER_ENV, None)])
    }

    #[test]
    fn cross_host_launcher_detection() {
        if ran_in_cross_host_launcher_child(concat!(
            module_path!(),
            "::",
            stringify!(cross_host_launcher_detection)
        )) {
            return;
        }
        // SAFETY: this test runs in its own child process (ran_in_child), so
        // the process-global environment is not shared with any other test.
        unsafe {
            let prior = std::env::var(DISTRIBUTED_LAUNCHER_ENV).ok();
            std::env::set_var(DISTRIBUTED_LAUNCHER_ENV, "slurm");
            assert!(is_cross_host_launcher());
            std::env::set_var(DISTRIBUTED_LAUNCHER_ENV, "k8s");
            assert!(is_cross_host_launcher());
            std::env::set_var(DISTRIBUTED_LAUNCHER_ENV, "local");
            assert!(!is_cross_host_launcher());
            std::env::remove_var(DISTRIBUTED_LAUNCHER_ENV);
            assert!(!is_cross_host_launcher());
            match prior {
                Some(value) => std::env::set_var(DISTRIBUTED_LAUNCHER_ENV, value),
                None => std::env::remove_var(DISTRIBUTED_LAUNCHER_ENV),
            }
        }
    }

    #[test]
    fn worker_group_count_reads_runtime_worker_groups() {
        let run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "worker-count", "artifact_dir": "/tmp/worker-count",
            "cfg": {"runtime": {"workers": null, "workers_min": null, "worker_groups": 4, "ui": "none"}},
            "cli_command": null, "label": "", "random_seed": null,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {}
        }))
        .expect("run");
        assert_eq!(worker_group_count_for_run(&run), 4);
        let single = aiperf_core::config::model::BenchmarkRun {
            cfg: aiperf_core::config::model::BenchmarkConfig::default(),
            ..run
        };
        assert_eq!(worker_group_count_for_run(&single), 1);
    }
}
