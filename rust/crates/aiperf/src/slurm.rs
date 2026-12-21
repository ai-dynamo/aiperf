// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native SLURM rank dispatch and automatic allocation bootstrap.
//!
//! Generated scripts invoke the private allocation launcher before srun. Every
//! rank receives the same worker-only admission/endpoint material; rank zero
//! alone opens the controller key override. The controller binds its actual
//! listener before publishing a fenced public endpoint; workers poll only that
//! endpoint under the connect deadline. No per-rank bundle or guessed port.

#[cfg(unix)]
pub mod generate;
#[cfg(unix)]
mod launch;

use aiperf_core::config::model::MAX_WORKER_GROUPS;
use aiperf_core::model::distributed::hub_locator::{
    HubLocatorError, RecordFreshness, SLURM_HUB_DIRECTORY_ENV, SLURM_LAUNCH_UNIX_MS_ENV,
    SlurmHubPlan, SlurmRunScope,
};
use aiperf_core::model::distributed::slurm_topology::SlurmTopology;
use aiperf_core::model::distributed::{WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV};
use aiperf_engine::distributed::worker_group::DISTRIBUTED_CONTROLLER_ADDR_ENV;
use aiperf_engine::kernel::worker_group_launcher::DISTRIBUTED_LAUNCHER_ENV;
use anyhow::{Context, Result};
use std::path::Path;

/// Native task-role entrypoint, separate from offline script generation.
pub const RUN_SUBCOMMAND: &str = "run";

/// Print the `aiperf slurm` namespace help and return the process exit code.
pub fn print_help() -> Result<i32> {
    let generate_row = if cfg!(unix) {
        "  generate  Emit the sbatch script that submits such an allocation\n"
    } else {
        ""
    };
    aiperf_core::terminal::output::emit(&format!(
        "Native SLURM distributed role dispatch\n\nUsage: aiperf slurm <COMMAND> [ARGS...]\n\nCommands:\n  run       Dispatch this task's role inside an srun/sbatch allocation\n{generate_row}\nOptions:\n  -h, --help  Print help\n"
    ))?;
    Ok(0)
}

/// Dispatch `aiperf slurm run` for one SLURM task.
///
/// `args` are the arguments after `run` (typically `--config <file>` plus any
/// profile overrides). Resolves the task's role from the `SLURM_*` environment and
/// either runs the controller (rank 0) or this worker group (rank > 0). A worker group call diverges
/// into the execute path and does not return.
pub fn run(args: &[String]) -> Result<i32> {
    // Help wins wherever it appears, before any topology, environment, or
    // bootstrap work: a trailing `--help` must print help rather than enter
    // controller or worker-group execution. The role arguments
    // forward to the clap-parsed profile surface, where a bare `--help` is
    // never a legitimate option value either.
    if crate::common::clap_output::wants_help_anywhere(args) {
        return print_help();
    }
    #[cfg(unix)]
    if args.iter().any(|argument| argument == "--launch") {
        let launch_args: Vec<_> = args
            .iter()
            .filter(|argument| argument.as_str() != "--launch")
            .cloned()
            .collect();
        return launch::run(&launch_args);
    }
    let topology = SlurmTopology::from_env().context("resolving the SLURM allocation topology")?;
    // The allocation is authoritative for topology (`with_allocation_worker_groups`
    // overrides any authored `--worker-groups`), but the controller's admission is
    // `worker_group_count_for_run`, which clamps `runtime.worker_groups` to
    // `MAX_WORKER_GROUPS`. Without this guard, `run_controller` would project
    // `--worker-groups <ntasks - 1>` through `validate_worker_groups_cli`, which
    // already refuses an over-wide allocation with exit 2 before measurement;
    // workers would fail later on join. What this check adds is an earlier refusal,
    // before material acquisition, for every rank (workers included) and for the
    // launcher. The refusal is a runtime failure (exit 1), uniformly across ranks, including
    // rank 0, whose exit code therefore moves from 2 to 1: the cause is the
    // allocation's width, not a mistyped CLI option.
    validate_allocation_width(topology.ntasks())?;
    // Acquire role-private material before any network side effect. Worker
    // acquisition never opens the shared controller-only override path.
    let material =
        aiperf_engine::distributed::run_bootstrap::from_environment(topology.is_controller())?;
    let run_id = std::env::var(aiperf_engine::distributed::run_bootstrap::RUN_ID_ENV)
        .context("missing SLURM public run identity")?;
    anyhow::ensure!(
        run_id == material.public_run_id(),
        "SLURM public/private run identity mismatch"
    );
    // SAFETY: native rank dispatch runs on the sole startup thread.
    unsafe {
        std::env::set_var(DISTRIBUTED_LAUNCHER_ENV, "slurm");
        std::env::set_var(
            WORKER_GROUP_COUNT_ENV,
            topology.worker_group_count().to_string(),
        );
    }
    if topology.is_controller() {
        run_controller(args, &topology)
    } else {
        let coordinate = locate_worker_hub(&topology)?;
        let worker_group_id = topology
            .worker_group_id()
            .context("worker rank has no group id")?;
        // SAFETY: same single-threaded startup invariant as above.
        unsafe {
            std::env::set_var(DISTRIBUTED_CONTROLLER_ADDR_ENV, &coordinate);
        }
        run_worker_group(&topology, &coordinate, worker_group_id)
    }
}

fn validate_allocation_width(ntasks: u32) -> Result<()> {
    let worker_groups = ntasks.saturating_sub(1);
    anyhow::ensure!(
        worker_groups <= MAX_WORKER_GROUPS,
        "SLURM allocation requests {worker_groups} worker-group task(s) (SLURM_NTASKS={ntasks} \
         minus the controller), but the controller addresses at most {MAX_WORKER_GROUPS}; the \
         surplus ranks have no controller-side slot, so the allocation cannot execute \
         with its requested topology. Request at most {} tasks.",
        MAX_WORKER_GROUPS + 1,
    );
    Ok(())
}

fn locate_worker_hub(topology: &SlurmTopology) -> Result<String> {
    let required = |name: &str| {
        std::env::var(name).with_context(|| format!("missing SLURM environment {name}"))
    };
    let scope = SlurmRunScope::new(
        &required("SLURM_JOB_ID")?,
        &required("SLURM_STEP_ID")?,
        &required(aiperf_engine::distributed::run_bootstrap::RUN_ID_ENV)?,
    )?;
    let directory = required(SLURM_HUB_DIRECTORY_ENV)?;
    let SlurmHubPlan::Locate(locator) =
        SlurmHubPlan::from_env(topology, Path::new(&directory), scope)?
    else {
        anyhow::bail!("worker rank received a controller binding plan");
    };
    let started: u64 = required(SLURM_LAUNCH_UNIX_MS_ENV)?
        .parse()
        .context("invalid SLURM launch timestamp")?;
    let timeout = std::env::var("AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(300);
    let deadline = std::time::Instant::now()
        .checked_add(std::time::Duration::from_secs(timeout))
        .context("SLURM controller connect deadline overflow")?;
    poll_hub_locator(
        || {
            Ok(locator.read_once(RecordFreshness {
                not_before_unix_ms: started,
                now_unix_ms: unix_ms()?,
            })?)
        },
        || std::time::Instant::now() >= deadline,
        || std::thread::sleep(std::time::Duration::from_millis(25)),
    )
}

/// Poll one locator until it resolves, a terminal error, or the deadline.
///
/// `None` (not yet published) and transient [`HubLocatorError`]s (bounded
/// cross-host clock skew: the controller or launcher clock leads this worker's)
/// are retried, because the unchanged record becomes acceptable as this host's
/// clock advances. Every other error is terminal. A deadline reached while the
/// record was still skew-pending reports that cause rather than "not published".
fn poll_hub_locator(
    mut read: impl FnMut() -> Result<Option<String>>,
    mut is_expired: impl FnMut() -> bool,
    mut pause: impl FnMut(),
) -> Result<String> {
    loop {
        let skew_pending = match read() {
            Ok(Some(coordinate)) => return Ok(coordinate),
            Ok(None) => None,
            Err(error) => match error.downcast::<HubLocatorError>() {
                Ok(locator_error) if locator_error.is_transient() => Some(locator_error),
                Ok(locator_error) => return Err(locator_error.into()),
                Err(error) => return Err(error),
            },
        };
        if is_expired() {
            return Err(match skew_pending {
                Some(error) => {
                    anyhow::Error::new(error).context("timed out locating the SLURM controller hub")
                }
                None => anyhow::anyhow!("timed out locating the SLURM controller hub"),
            });
        }
        pause();
    }
}

pub(super) fn unix_ms() -> Result<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_millis()
        .try_into()
        .context("SLURM wall timestamp overflow")
}

/// Run the rank-0 controller task: project the mounted config with the
/// allocation's worker group count and drive the distributed controller.
fn run_controller(args: &[String], topology: &SlurmTopology) -> Result<i32> {
    let worker_group_count = topology.worker_group_count();
    // A 2-task allocation (`worker_group_count == 1`) is a valid degenerate distributed run: rank
    // 0 controls and rank 1 is the sole worker group. The cross-host launcher promotion (keyed
    // off `AIPERF_DISTRIBUTED_LAUNCHER=slurm`, set in `run`) engages the controller for a
    // single worker group too, so no minimum-of-two guard is needed. `worker_group_count` is always
    // `>= 1` here because `SlurmTopology` rejects `ntasks < 2` (a 1-task allocation)
    // up front with its own actionable guidance.
    debug_assert!(
        worker_group_count >= 1,
        "topology guarantees at least one worker group"
    );
    tracing::info!(
        worker_group_count,
        controller_host = topology.controller_host(),
        "SLURM controller (rank 0): expecting srun-launched worker-group tasks"
    );
    // The allocation is authoritative for topology; discard a caller-provided
    // worker-group override before projecting it into the native profile args.
    let controller_args = with_allocation_worker_groups(args, worker_group_count);
    crate::profile::run(&controller_args)
}

fn with_allocation_worker_groups(args: &[String], worker_group_count: u32) -> Vec<String> {
    let mut controller_args = Vec::with_capacity(args.len() + 2);
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--worker-groups" => {
                index += 1;
                if args
                    .get(index)
                    .is_some_and(|argument| !argument.starts_with("--"))
                {
                    index += 1;
                } else {
                    controller_args.push("--worker-groups".to_owned());
                }
            }
            argument if argument.starts_with("--worker-groups=") => index += 1,
            _ => {
                controller_args.push(args[index].clone());
                index += 1;
            }
        }
    }
    controller_args.push("--worker-groups".to_owned());
    controller_args.push(worker_group_count.to_string());
    controller_args
}

/// Run a worker group task: inject this worker group's identity and fetch/execute its slice over
/// velo. Diverges into the execute path.
fn run_worker_group(
    topology: &SlurmTopology,
    coordinate: &str,
    worker_group_id: u32,
) -> Result<i32> {
    // SAFETY: same single-threaded process-entry invariant as `run`.
    unsafe {
        std::env::set_var(WORKER_GROUP_ID_ENV, worker_group_id.to_string());
    }
    tracing::info!(
        worker_group_id,
        worker_group_count = topology.worker_group_count(),
        %coordinate,
        "SLURM worker group (rank {}): fetching envelope over velo",
        topology.proc_id()
    );
    // Diverges (`-> !`): drives the worker group to its terminal and exits the process.
    crate::execute_mode::dispatch(&[crate::execute_mode::WORKER_GROUP_FLAG.to_string()])
}

#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;

    /// Scripted reads; the deadline expires after `budget` pauses.
    fn poll_scripted(
        reads: Vec<std::result::Result<Option<&str>, HubLocatorError>>,
        budget: usize,
    ) -> (Result<String>, usize) {
        let mut reads = reads.into_iter();
        let pauses_seen = std::cell::Cell::new(0);
        let result = poll_hub_locator(
            || {
                Ok(reads
                    .next()
                    .expect("poll read past the scripted sequence")?
                    .map(str::to_owned))
            },
            || pauses_seen.get() >= budget,
            || pauses_seen.set(pauses_seen.get() + 1),
        );
        (result, pauses_seen.get())
    }

    #[test]
    fn controller_clock_lead_is_retried_until_the_record_is_current() {
        let (result, pauses) = poll_scripted(
            vec![
                Ok(None),
                Err(HubLocatorError::ClockBehind),
                Err(HubLocatorError::ClockBehind),
                Ok(Some("tcp://rank-zero:43000")),
            ],
            10,
        );
        assert_eq!(result.unwrap(), "tcp://rank-zero:43000");
        assert_eq!(pauses, 3);
    }

    #[test]
    fn genuinely_stale_or_wrong_scope_records_fail_without_retry() {
        for terminal in [HubLocatorError::Stale, HubLocatorError::WrongScope] {
            let (result, pauses) = poll_scripted(vec![Err(terminal)], 10);
            let error = result.unwrap_err();
            let locator_error = error.downcast_ref::<HubLocatorError>().unwrap();
            assert!(!locator_error.is_transient());
            assert_eq!(pauses, 0);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn worker_poll_resolves_the_same_published_file_after_controller_clock_lead() {
        use aiperf_core::model::distributed::hub_locator::EndpointFile;
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let scope = SlurmRunScope::new("100", "3", "skewed-controller").unwrap();
        let file = EndpointFile::new(directory.path(), scope, "127.0.0.1").unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // Publish once from a controller 2.5 seconds ahead of this worker.
        file.publish(port, 3_500).unwrap();
        let original_bytes = std::fs::read(file.path()).unwrap();
        let worker_now = std::cell::Cell::new(1_000);
        let coordinate = poll_hub_locator(
            || {
                Ok(file.read_once(RecordFreshness {
                    not_before_unix_ms: 1_000,
                    now_unix_ms: worker_now.get(),
                })?)
            },
            || worker_now.get() >= 10_000,
            || worker_now.set(worker_now.get() + 500),
        )
        .unwrap();
        assert_eq!(coordinate, format!("tcp://127.0.0.1:{port}"));
        assert_eq!(worker_now.get(), 3_500);
        assert_eq!(std::fs::read(file.path()).unwrap(), original_bytes);
        assert!(
            file.publish(port, 3_500).is_err(),
            "no replacement permitted"
        );

        // The same file predates a later launch by more than the tolerated
        // cross-host skew: waiting must not hide staleness. (A lag within the
        // skew bound is launcher/controller clock skew and is accepted, so the
        // gap here must exceed it to describe a different incarnation.)
        let error = poll_hub_locator(
            || {
                Ok(file.read_once(RecordFreshness {
                    not_before_unix_ms: 3_500
                        + aiperf_core::model::distributed::hub_locator::MAX_CLOCK_SKEW_MS
                        + 1,
                    now_unix_ms: worker_now.get(),
                })?)
            },
            || false,
            || panic!("a permanently stale record must not retry"),
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<HubLocatorError>(),
            Some(HubLocatorError::Stale)
        ));
        assert_eq!(std::fs::read(file.path()).unwrap(), original_bytes);
    }

    #[test]
    fn persistent_skew_times_out_naming_the_clock_cause() {
        let (result, pauses) = poll_scripted(
            vec![
                Err(HubLocatorError::ClockBehind),
                Err(HubLocatorError::ClockBehind),
                Err(HubLocatorError::ClockBehind),
            ],
            2,
        );
        let error = result.unwrap_err();
        assert_eq!(pauses, 2);
        assert!(error.to_string().contains("timed out locating"));
        assert!(matches!(
            error.downcast_ref::<HubLocatorError>(),
            Some(HubLocatorError::ClockBehind)
        ));
        let (unpublished, _) = poll_scripted(vec![Ok(None), Ok(None)], 1);
        assert!(
            unpublished
                .unwrap_err()
                .downcast_ref::<HubLocatorError>()
                .is_none()
        );
    }

    #[test]
    fn allocation_worker_groups_replace_profile_override() {
        assert_eq!(
            with_allocation_worker_groups(
                &[
                    "--model".to_owned(),
                    "test".to_owned(),
                    "--worker-groups".to_owned(),
                    "99".to_owned(),
                    "--worker-groups=99".to_owned(),
                    "--request-count".to_owned(),
                    "1".to_owned(),
                ],
                2,
            ),
            [
                "--model",
                "test",
                "--request-count",
                "1",
                "--worker-groups",
                "2",
            ],
        );
    }

    #[test]
    fn allocation_worker_groups_preserve_missing_value_error() {
        assert_eq!(
            with_allocation_worker_groups(
                &[
                    "--worker-groups".to_owned(),
                    "--model".to_owned(),
                    "test".to_owned(),
                ],
                2,
            ),
            ["--worker-groups", "--model", "test", "--worker-groups", "2"],
        );
    }
}
