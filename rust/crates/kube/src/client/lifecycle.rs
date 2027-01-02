// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deadline-bound controller Pod phase observation, distinct from application readiness.

use super::*;
use aiperf_core::env::read_raw;

/// Maximum startup phase wait; cancellation only detaches the client.
///
/// @env type: f64
/// @env default: const
/// @env description: Controller Pod Running-phase startup deadline in seconds, finite (0,86400]. Does not require application Ready; terminal Pod phases abort startup.
pub const CONTROLLER_READY_TIMEOUT_ENV: &str = "AIPERF_K8S_CONTROLLER_POD_READY_TIMEOUT_SECONDS";
const DEFAULT_CONTROLLER_READY_TIMEOUT_SECONDS: f64 = 300.0;

/// Delay between controller phase observations.
///
/// @env type: f64
/// @env default: const
/// @env description: Controller Pod startup observation interval in seconds, finite (0,300]; bounded by the remaining startup deadline.
pub const CONTROLLER_READY_POLL_ENV: &str = "AIPERF_K8S_CONTROLLER_POD_READY_POLL_INTERVAL_SECONDS";
const DEFAULT_CONTROLLER_READY_POLL_SECONDS: f64 = 2.0;

/// Minimum interval between useful controller startup diagnostics.
///
/// @env type: f64
/// @env default: const
/// @env description: Controller Pod startup progress diagnostic interval in seconds, finite (0,3600]. Diagnostics go to stderr, never machine-readable stdout.
pub const CONTROLLER_READY_STATUS_ENV: &str =
    "AIPERF_K8S_CONTROLLER_POD_READY_STATUS_LOG_INTERVAL_SECONDS";
const DEFAULT_CONTROLLER_READY_STATUS_SECONDS: f64 = 10.0;

#[derive(Clone, Copy)]
pub(super) struct StartupPolicy {
    timeout: Duration,
    poll: Duration,
    status: Duration,
}

impl StartupPolicy {
    pub(super) fn load() -> Result<Self> {
        fn seconds(name: &'static str, default: f64, maximum: f64) -> Result<Duration> {
            let raw =
                read_raw(name).map_err(|_| anyhow::anyhow!("{} must be a Unicode number", name))?;
            let value = raw
                .as_deref()
                .map_or(Some(default), aiperf_core::env::parse_oracle_float)
                .filter(|value| value.is_finite() && *value > 0.0 && *value <= maximum)
                .with_context(|| format!("{} must be finite and in (0,{maximum}]", name))?;
            let duration = Duration::try_from_secs_f64(value)
                .context("controller startup duration is not representable")?;
            ensure!(!duration.is_zero(), "{} is below timer precision", name);
            Ok(duration)
        }
        Ok(Self {
            timeout: seconds(
                CONTROLLER_READY_TIMEOUT_ENV,
                DEFAULT_CONTROLLER_READY_TIMEOUT_SECONDS,
                86400.0,
            )?,
            poll: seconds(
                CONTROLLER_READY_POLL_ENV,
                DEFAULT_CONTROLLER_READY_POLL_SECONDS,
                300.0,
            )?,
            status: seconds(
                CONTROLLER_READY_STATUS_ENV,
                DEFAULT_CONTROLLER_READY_STATUS_SECONDS,
                3600.0,
            )?,
        })
    }
}

/// Prefer the newest non-deleting controller, preserving API order on ties.
pub(super) fn select(pods: &[Pod]) -> Option<&Pod> {
    let mut selected: Option<&Pod> = None;
    for pod in pods
        .iter()
        .filter(|pod| pod.metadata.deletion_timestamp.is_none() && pod.metadata.name.is_some())
    {
        if selected.is_none_or(|current| {
            pod.metadata.creation_timestamp > current.metadata.creation_timestamp
        }) {
            selected = Some(pod);
        }
    }
    selected
}

pub(super) async fn wait(
    client: Client,
    namespace: &str,
    job_id: &str,
    missing_ok: bool,
) -> Result<Option<Pod>> {
    ensure_dns_subdomain(job_id, "job ID")?;
    let pods: Api<Pod> = Api::namespaced(client, namespace);
    let params = ListParams::default()
        .labels(&controller_pod_selector(job_id))
        .limit(256);
    wait_with(
        StartupPolicy::load()?,
        missing_ok,
        || async {
            let list = pods
                .list(&params)
                .await
                .context("observe controller startup phase")?;
            ensure!(
                list.metadata
                    .continue_
                    .as_ref()
                    .is_none_or(String::is_empty),
                "controller discovery truncated; cannot select a current controller"
            );
            Ok(list.items)
        },
        async {
            tokio::signal::ctrl_c()
                .await
                .context("listen for controller startup cancellation")
        },
    )
    .await
}

async fn wait_with<F, Fut, C>(
    policy: StartupPolicy,
    missing_ok: bool,
    mut observe: F,
    cancellation: C,
) -> Result<Option<Pod>>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Vec<Pod>>>,
    C: std::future::Future<Output = Result<()>>,
{
    let deadline = tokio::time::Instant::now() + policy.timeout;
    let mut next_status = tokio::time::Instant::now();
    tokio::pin!(cancellation);
    loop {
        let observation = tokio::select! {
            biased;
            cancelled = &mut cancellation => { cancelled?; return Ok(None) }
            observation = tokio::time::timeout_at(deadline, observe()) => observation.context("controller Pod startup deadline exceeded")??,
        };
        if missing_ok && select(&observation).is_none() {
            return Ok(None);
        }
        if let Some(pod) = select(&observation) {
            match pod
                .status
                .as_ref()
                .and_then(|status| status.phase.as_deref())
            {
                Some("Running") => return Ok(Some(pod.clone())),
                Some("Failed" | "Succeeded") => anyhow::bail!(
                    "controller entered a terminal Pod phase before startup completed"
                ),
                _ => {}
            }
        }
        if tokio::time::Instant::now() >= next_status {
            let _ = aiperf_core::terminal::output::emit_err(
                "Waiting for controller Pod phase Running (Ready is not required)\n",
            );
            next_status = tokio::time::Instant::now() + policy.status;
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        ensure!(
            !remaining.is_zero(),
            "controller Pod startup deadline exceeded"
        );
        tokio::select! {
            biased;
            cancelled = &mut cancellation => { cancelled?; return Ok(None) }
            _ = tokio::time::sleep(policy.poll.min(remaining)) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pod(name: &str, phase: &str, timestamp: &str, deleting: bool) -> Pod {
        let mut value = json!({"metadata":{"name":name,"uid":name,"creationTimestamp":timestamp},"status":{"phase":phase,"conditions":[{"type":"Ready","status":"False"}]}});
        if deleting {
            value["metadata"]["deletionTimestamp"] = json!(timestamp);
        }
        serde_json::from_value(value).unwrap()
    }

    fn policy() -> StartupPolicy {
        StartupPolicy {
            timeout: Duration::from_secs(5),
            poll: Duration::from_secs(1),
            status: Duration::from_secs(2),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn pending_rolls_to_running_without_requiring_ready() {
        let mut polls = 0;
        let result = wait_with(
            policy(),
            false,
            || {
                polls += 1;
                let current = pod(
                    "current",
                    if polls < 3 { "Pending" } else { "Running" },
                    "2026-10-21T00:00:00Z",
                    false,
                );
                std::future::ready(Ok(vec![
                    pod("deleting", "Running", "2026-10-22T00:00:00Z", true),
                    current,
                ]))
            },
            std::future::pending(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result.metadata.name.as_deref(), Some("current"));
        assert_eq!(polls, 3);
    }

    #[tokio::test(start_paused = true)]
    async fn missing_timeout_terminal_and_cancellation_are_distinct() {
        let result = wait_with(
            policy(),
            false,
            || std::future::ready(Ok(Vec::new())),
            std::future::pending(),
        )
        .await;
        assert!(result.unwrap_err().to_string().contains("deadline"));
        for phase in ["Failed", "Succeeded"] {
            let result = wait_with(
                policy(),
                false,
                || std::future::ready(Ok(vec![pod("p", phase, "2026-10-21T00:00:00Z", false)])),
                std::future::pending(),
            )
            .await;
            assert!(result.unwrap_err().to_string().contains("terminal"));
        }
        let result = wait_with(
            policy(),
            false,
            || std::future::ready(Ok(Vec::new())),
            std::future::ready(Ok(())),
        )
        .await
        .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn newest_non_deleting_selection_preserves_ties() {
        let pods = vec![
            pod("old", "Running", "2026-10-20T00:00:00Z", false),
            pod("new", "Pending", "2026-10-21T00:00:00Z", false),
            pod("tie", "Running", "2026-10-21T00:00:00Z", false),
        ];
        assert_eq!(select(&pods).unwrap().metadata.name.as_deref(), Some("new"));
    }
}
