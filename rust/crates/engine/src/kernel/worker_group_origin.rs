// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Barrier-synchronized cross-worker-group timing origin.
//!
//! Each host uses its own clock reading at barrier release, avoiding dependence on
//! synchronized wall clocks while aligning elapsed time within network latency.

use std::rc::Rc;
use std::sync::OnceLock;

use aiperf_core::clock::UtcMonotonicAnchor;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use anyhow::{Result, anyhow, bail};

/// Env flag opting a distributed run into the barrier-synchronized timing origin.
/// Truthy values: `1`/`true`/`on`/`yes` (case-insensitive). Default off.
pub const DISTRIBUTED_SHARED_ORIGIN_ENV: &str = "AIPERF_DISTRIBUTED_SHARED_ORIGIN";

/// The barrier-release anchor for this worker group process, set once when the velo START
/// barrier releases. `Some(None)` means "capture ran but the feature was off"
/// (so a late reader does not re-check the env); `Some(Some(anchor))` is an active
/// shared origin. Process-global because each worker group is its own `aiperf --worker-group`
/// process, so a single `OnceLock` cannot collide across worker groups.
static DISTRIBUTED_SHARED_ORIGIN: OnceLock<Option<RealClockAnchor>> = OnceLock::new();

/// Whether [`DISTRIBUTED_SHARED_ORIGIN_ENV`] is set to a truthy value.
pub(crate) fn shared_origin_enabled() -> bool {
    matches!(
        std::env::var(DISTRIBUTED_SHARED_ORIGIN_ENV)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Capture the barrier-release instant as this worker group's shared timing origin.
///
/// Call ONCE, immediately after the worker group's velo START barrier releases and BEFORE
/// dataset download + run setup, so the captured instant is the shared START
/// moment rather than a post-setup local time. Idempotent (first call wins) and a
/// no-op unless [`DISTRIBUTED_SHARED_ORIGIN_ENV`] is truthy.
pub fn capture_worker_group_shared_origin() {
    let anchor = shared_origin_enabled().then(RealClockAnchor::now);
    // First set wins so repeated capture cannot move the origin.
    let _ = DISTRIBUTED_SHARED_ORIGIN.set(anchor);
}

/// Reject an opted-in real START barrier whose worker group will execute on a
/// virtual clock. Distributed preflight calls this before START, so the
/// incompatible run is refused before the barrier capture and before tokenizer,
/// artifact, content-publication, or telemetry startup side effects.
pub fn preflight_worker_group_shared_origin(uses_virtual_clock: bool) -> Result<()> {
    ensure_compatible_origin_clock(uses_virtual_clock, shared_origin_enabled())
}

/// Validate the selected execution clock against an already-captured barrier
/// without sampling a new run origin.
pub fn ensure_shared_origin_compatible(uses_virtual_clock: bool) -> Result<()> {
    ensure_compatible_origin_clock(
        uses_virtual_clock,
        DISTRIBUTED_SHARED_ORIGIN.get().copied().flatten().is_some(),
    )
}

/// The run origin on `clock`'s timeline.
///
/// Normally `clock.now_ns()` (the local reading at run start). When a barrier
/// shared origin was captured ([`capture_worker_group_shared_origin`]), this instead
/// returns the barrier's reading on `clock`'s timeline — computed as
/// `clock.now_ns() - barrier.now_ns()` at one instant, so the shared wall-now
/// cancels and only the (execute-anchor − barrier) offset remains. That offset is
/// negative when the barrier preceded `clock`'s anchor (the common case: the
/// execute clock's anchor is created during run setup, after the barrier), which
/// correctly shifts every record's timestamp forward to be measured from the
/// barrier rather than from the worker group's local run start.
///
/// Returns an error rather than combine a real barrier with a virtual clock's
/// unrelated timeline. The barrier is captured before the execute clock exists,
/// so there is no virtual-time reading from which to derive a shared origin.
pub fn run_origin_now_ns(clock: &Rc<dyn Clock>) -> Result<i64> {
    run_origin_with_shared_origin(clock, DISTRIBUTED_SHARED_ORIGIN.get().copied().flatten())
}

fn run_origin_with_shared_origin(
    clock: &Rc<dyn Clock>,
    barrier: Option<RealClockAnchor>,
) -> Result<i64> {
    ensure_compatible_origin_clock(clock.is_virtual(), barrier.is_some())?;
    let now = clock.now_ns();
    Ok(match barrier {
        // The adjacent reads bound skew to the local call interval.
        Some(barrier) => shifted_origin(now, barrier.now_ns()),
        None => now,
    })
}

fn ensure_compatible_origin_clock(uses_virtual_clock: bool, has_real_barrier: bool) -> Result<()> {
    if uses_virtual_clock && has_real_barrier {
        bail!("cannot project a real-clock distributed shared origin onto a virtual clock");
    }
    Ok(())
}

/// UTC epoch nanoseconds of the run-timeline origin `origin_ns`, projected
/// through the run's single sidecar-captured anchor (on the same monotonic
/// timeline), so a run-relative record time `t` dates as `run_origin_utc_ns + t`.
/// This is the same projection `outputs.json` rows use, so summary and outputs
/// wall-clock times agree by construction. `None` without an anchor.
pub fn run_origin_utc_ns(anchor: Option<UtcMonotonicAnchor>, origin_ns: i64) -> Option<i64> {
    anchor.and_then(|anchor| anchor.utc_ns_at(origin_ns).ok())
}

/// A run-relative `(start, end)` span dated as UTC epoch nanoseconds through
/// the run origin's UTC instant. A distributed worker group ships this so the
/// controller can take `min(start)`/`max(end)` across groups whose run-relative
/// timelines have different origins. `None` without an origin or a span.
#[cfg(any(feature = "distributed", test))]
pub fn utc_span_ns(run_origin_utc_ns: Option<i64>, span: Option<(i64, i64)>) -> Option<(i64, i64)> {
    let origin = run_origin_utc_ns?;
    let (start, end) = span?;
    Some((origin.checked_add(start)?, origin.checked_add(end)?))
}

/// The run origin on a timeline whose current reading is `now_ns` and on which the
/// barrier was `barrier_elapsed_ns` ago: `now_ns - barrier_elapsed_ns`. Negative
/// when the barrier preceded this timeline's anchor (the common case — the execute
/// clock's anchor is created during run setup, after the barrier), which shifts
/// every record's timestamp forward so it is measured from the barrier.
fn shifted_origin(now_ns: i64, barrier_elapsed_ns: i64) -> i64 {
    now_ns - barrier_elapsed_ns
}

/// Return a thread's nested dataset and ordinal partition.
pub fn two_level_partition(
    worker_group_id: u32,
    worker_groups: u32,
    thread_id: usize,
    workers: u32,
) -> Result<aiperf_core::model::distributed::ModuloWorkerGroupPartition> {
    let thread_id = u32::try_from(thread_id)
        .map_err(|_| anyhow!("thread id {thread_id} exceeds the worker group grid index width"))?;
    let index = worker_group_id
        .checked_add(
            worker_groups
                .checked_mul(thread_id)
                .ok_or_else(|| anyhow!("worker group grid index worker groups*thread overflow"))?,
        )
        .ok_or_else(|| anyhow!("worker group grid index overflow"))?;
    let modulus = worker_groups
        .checked_mul(workers)
        .ok_or_else(|| anyhow!("worker group grid modulus worker groups*workers overflow"))?;
    aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(index, modulus)
        .map_err(|error| anyhow!("building thread-per-core partition: {error}"))
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::*;
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;

    #[test]
    fn shifted_origin_moves_t0_back_to_the_barrier() {
        assert_eq!(shifted_origin(100, 30), 70);
        assert_eq!(shifted_origin(2_000, 9_000), -7_000);
        assert_eq!(shifted_origin(42, 0), 42);
    }

    #[test]
    fn run_origin_is_the_local_now_when_no_barrier_was_captured() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let now = clock.now_ns();
        assert_eq!(run_origin_now_ns(&clock).unwrap(), now);
    }

    #[test]
    fn virtual_run_origin_does_not_mix_in_a_real_barrier() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new_at(-1_000_000_000));
        let error = run_origin_with_shared_origin(&clock, Some(RealClockAnchor::now()))
            .expect_err("a real barrier has no meaningful virtual-time projection");

        assert!(error.to_string().contains("real-clock"));
        assert!(error.to_string().contains("virtual clock"));
    }

    #[test]
    fn public_run_origin_rejects_an_env_captured_real_barrier_on_a_virtual_clock() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::public_run_origin_rejects_an_env_captured_real_barrier_on_a_virtual_clock"
            ),
            &[(DISTRIBUTED_SHARED_ORIGIN_ENV, Some("1"))],
        ) {
            return;
        }
        capture_worker_group_shared_origin();
        assert!(matches!(DISTRIBUTED_SHARED_ORIGIN.get(), Some(Some(_))));
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new_at(-1_000_000_000));
        let error = run_origin_now_ns(&clock)
            .expect_err("the public entrypoint must reject the captured mixed origin");
        assert!(error.to_string().contains("real-clock"));
        assert!(error.to_string().contains("virtual clock"));
    }

    #[test]
    fn distributed_preflight_rejects_virtual_time_before_capturing_the_once_lock() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::distributed_preflight_rejects_virtual_time_before_capturing_the_once_lock"
            ),
            &[(DISTRIBUTED_SHARED_ORIGIN_ENV, Some("1"))],
        ) {
            return;
        }
        let error = preflight_worker_group_shared_origin(true)
            .expect_err("virtual execution must be refused during distributed preflight");
        assert!(error.to_string().contains("real-clock"));
        assert!(error.to_string().contains("virtual clock"));
        assert!(
            DISTRIBUTED_SHARED_ORIGIN.get().is_none(),
            "preflight refusal must not capture the process-global barrier"
        );

        preflight_worker_group_shared_origin(false)
            .expect("the same real-clock origin remains supported");
        capture_worker_group_shared_origin();
        let clock: Rc<dyn Clock> =
            aiperf_core::clock::RealClock::from_anchor(RealClockAnchor::now());
        run_origin_now_ns(&clock).expect("real barrier and real clock remain compatible");
    }

    #[test]
    fn run_origin_utc_projects_the_origin_through_the_shared_anchor() {
        assert_eq!(run_origin_utc_ns(None, 5), None);
        assert_eq!(utc_span_ns(Some(1_000), Some((5, 9))), Some((1_005, 1_009)));
        assert_eq!(utc_span_ns(None, Some((5, 9))), None);
        assert_eq!(utc_span_ns(Some(1_000), None), None);
        assert_eq!(utc_span_ns(Some(i64::MAX), Some((0, 1))), None);
        let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 400, 0).unwrap();
        assert_eq!(
            run_origin_utc_ns(Some(anchor), 1_000),
            Some(1_700_000_000_000_000_600)
        );
    }
}
