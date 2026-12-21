// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Live-agent workload configuration (`cfg.agent`).
//!
//! A run with an `agent:` block selects [`WorkloadKind::Agent`](super::workload_kind::WorkloadKind):
//! `aiperf profile` admits closed-loop live agent sessions as the phase load
//! (a `concurrency` phase is N live sessions; a rate phase is a session-arrival
//! rate). Each session runs a built preset's tool loop against the run's
//! endpoint, planned for `limits.model_calls` model calls, through the same
//! request plane a dataset run uses.
//!
//! The vocabulary (preset ids, trajectory modes) is the agent-model one; this
//! module adds only the authoring surface (durations in seconds, the
//! environment opt-ins) and the static invariants `validate` enforces.

use serde::{Deserialize, Serialize};

use crate::model::agent::spec::AgentPresetId;
use crate::model::agent::spec::TrajectoryMode;

/// The `agent:` block.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Agent {
    /// Agent kind. Only `native` runs under `aiperf profile`; `external` is
    /// the eval-only command kind and is refused at validation.
    pub kind: AgentKind,
    /// The built preset the session loop runs.
    pub preset: AgentPresetId,
    /// Session limits; `model_calls` is required (a session's planned turns).
    pub limits: AgentLimitsConfig,
    /// Sampling policy. Temperature is required configuration.
    pub sampling: AgentSamplingConfig,
    /// Explicit finite physical-call retry policy; absent preserves fail-fast behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<AgentRetryConfig>,
    /// Session environment. `none` runs the preset's in-process tools only;
    /// `docker` opens one sealed sandbox per session and requires the explicit
    /// `allow_docker: true` opt-in.
    pub environment: AgentEnvironmentConfig,
    /// Trajectory recording mode (`off` when disabled).
    pub trajectory: TrajectoryMode,
    /// Delegation policy; an explicit null disables the preset's built-in
    /// `delegate` tool.
    #[serde(deserialize_with = "Option::deserialize")]
    pub delegation: Option<AgentDelegationConfig>,
}

/// The agent kinds. `external` decodes so validation can refuse it by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentKind {
    /// The native tool-loop runner over a built preset.
    Native,
    /// A third-party agent command; eval-only, refused under `aiperf profile`.
    External,
}

/// The session limits section. Durations are seconds on the wire and resolve
/// to the agent-model nanosecond budgets at plan time.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentLimitsConfig {
    /// Planned model calls; the session's `num_turns`. Required: an open-ended
    /// placeholder would block new-session admission under a `requests:` bound.
    pub model_calls: u32,
    /// Wall-clock session limit in seconds (finite, positive when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_time_seconds: Option<f64>,
    /// Per-command timeout in seconds (finite, positive when set); the preset
    /// default otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_timeout_seconds: Option<f64>,
    /// Context-window size in tokens for the pre-issue projection and the
    /// summarization triggers (Harbor derives it from litellm model info;
    /// the native runner takes it explicitly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u32>,
    /// Harbor terminus_2 `enable_summarize`: compact the history by
    /// summarization and continue on context overflow instead of stopping
    /// (the preset default otherwise — on for the aiperf-shell presets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_summarize: Option<bool>,
    /// Harbor terminus_2 `proactive_summarization_threshold`: with
    /// `context_tokens` set, compact proactively when the estimated free
    /// context drops below this many tokens; 0 disables the proactive
    /// trigger (the preset default otherwise — 8000 for the aiperf-shell
    /// presets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proactive_summarization_threshold: Option<u32>,
    /// Consecutive format errors that stop the session; the preset default
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consecutive_format_errors: Option<u32>,
    /// How many `Shared` tool calls one turn may run concurrently. Absent keeps
    /// the preset default of one, which reproduces the reference harness's
    /// strictly-sequential command semantics; a value above one is a deliberate
    /// capability the reference does not have, so it is a distinct
    /// comparability input rather than a free tuning knob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallel_tool_calls: Option<u32>,
}

/// The sampling section.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentSamplingConfig {
    /// Sampling temperature; required configuration, finite and non-negative.
    pub temperature: f64,
    /// Maximum output tokens per model call (positive).
    pub max_output_tokens: u32,
}

/// Same-conversation model-call retries, explicitly enabled with a finite bound.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRetryConfig {
    /// Maximum physical tries per logical call, including the first.
    pub max_attempts: std::num::NonZeroU32,
}

/// The session environment section.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentEnvironmentConfig {
    /// The environment backend.
    pub kind: AgentEnvironmentKind,
    /// The explicit opt-in required for `kind: docker` under `aiperf
    /// profile`: the operator accepts that the run opens one Docker container
    /// per live session on the host. Refused with `kind: none`.
    pub allow_docker: bool,
    /// The image every session's sandbox runs (required with `kind: docker`,
    /// refused with `kind: none`). The operator authors it, and a tag such as
    /// `alpine:3.20` is accepted as written: nothing pins it to a digest, so
    /// pin one (`name@sha256:...`) for a reproducible run. Sandboxes are
    /// created with `--pull never`, so the image must already be present on
    /// the host daemon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// The absolute working directory commands start in (`/testbed` by
    /// default, the aiperf-shell presets' prompt anchor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workdir: Option<String>,
    /// The container user commands run as, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// CPU bound in milli-CPUs, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpus_millis: Option<u32>,
    /// Memory bound in bytes, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
}

/// The environment backends. `none` runs no sandbox at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentEnvironmentKind {
    /// No sandbox; the preset's in-process tools only.
    #[default]
    None,
    /// One sealed Docker container per session (requires the explicit opt-in).
    Docker,
}

/// The delegation section: enables the preset's built-in `delegate` tool. A
/// child runs the session's program with the delegate call's instruction as
/// its task, under the minimum of the configured request and the parent's
/// remaining limits.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentDelegationConfig {
    /// Maximum delegation depth below the root session (positive).
    pub max_depth: u32,
    /// Maximum simultaneously live children per session (positive).
    pub max_live: u32,
    /// Maximum children per session over its lifetime (positive).
    pub max_total: u32,
    /// Model calls each child requests (positive); a child's model calls
    /// charge its parent's `model_calls` budget.
    pub child_model_calls: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_block_decodes_the_documented_shape() {
        let agent: Agent = serde_json::from_value(serde_json::json!({
            "kind": "native",
            "preset": "aiperf-shell-v1",
            "limits": {
                "model_calls": 250,
                "wall_time_seconds": 1800.0,
                "command_timeout_seconds": 60.0,
                "context_tokens": 131072,
                "consecutive_format_errors": 3
            },
            "sampling": { "temperature": 0.7, "max_output_tokens": 4096 },
            "environment": { "kind": "docker", "allow_docker": true, "image": "swe:test" },
            "trajectory": "summary",
            "delegation": { "max_depth": 1, "max_live": 2, "max_total": 4, "child_model_calls": 25 }
        }))
        .expect("the documented agent block decodes");
        assert_eq!(agent.kind, AgentKind::Native);
        assert_eq!(agent.preset, AgentPresetId::AiperfShellV1);
        assert_eq!(agent.limits.model_calls, 250);
        assert_eq!(agent.trajectory, TrajectoryMode::Summary);
        assert_eq!(agent.environment.kind, AgentEnvironmentKind::Docker);
        assert!(agent.environment.allow_docker);
    }

    #[test]
    fn agent_retry_requires_an_explicit_finite_attempt_count() {
        let base = serde_json::json!({
            "kind": "native", "preset": "echo", "limits": { "model_calls": 4 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 16 },
            "environment": { "kind": "none", "allow_docker": false },
            "trajectory": "off", "delegation": null
        });
        let default: Agent = serde_json::from_value(base.clone()).unwrap();
        assert!(
            serde_json::to_value(default)
                .unwrap()
                .get("retry")
                .is_none(),
            "absence preserves fail-fast profile behavior"
        );
        let mut disabled = base.clone();
        disabled["retry"] = serde_json::Value::Null;
        let disabled: Agent = serde_json::from_value(disabled).unwrap();
        assert!(
            disabled.retry.is_none(),
            "null retry preserves fail-fast behavior"
        );
        let mut enabled = base.clone();
        enabled["retry"] = serde_json::json!({"max_attempts": 3});
        let decoded: Agent = serde_json::from_value(enabled).expect("finite retry opt-in decodes");
        assert_eq!(
            serde_json::to_value(decoded).unwrap()["retry"]["max_attempts"],
            3
        );
        for retry in [
            serde_json::json!({}),
            serde_json::json!({"max_attempts": 0}),
            serde_json::json!({"max_attempts": -1}),
            serde_json::json!({"max_attempts": 1.5}),
            serde_json::json!({"max_attempts": null}),
            serde_json::json!({"max_attempts": 3, "unbounded": true}),
        ] {
            let mut value = base.clone();
            value["retry"] = retry;
            assert!(serde_json::from_value::<Agent>(value).is_err());
        }
    }

    #[test]
    fn agent_block_requires_materialized_members() {
        let base = serde_json::json!({
            "kind": "native", "preset": "echo", "limits": { "model_calls": 4 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 16 },
            "environment": { "kind": "none", "allow_docker": false },
            "trajectory": "off", "delegation": null
        });
        let agent: Agent = serde_json::from_value(base.clone()).expect("materialized block");
        assert_eq!(agent.environment.kind, AgentEnvironmentKind::None);
        assert!(!agent.environment.allow_docker);
        assert_eq!(agent.trajectory, TrajectoryMode::Off);
        assert!(agent.delegation.is_none());
        for field in ["environment", "trajectory", "delegation"] {
            let mut missing = base.clone();
            missing.as_object_mut().unwrap().remove(field);
            let error = serde_json::from_value::<Agent>(missing).unwrap_err();
            assert!(error.to_string().contains(field), "{field}: {error}");
        }

        serde_json::from_value::<Agent>(serde_json::json!({
            "kind": "native",
            "preset": "echo",
            "limits": { "model_calls": 4 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 16 },
            "environment": { "kind": "podman" }
        }))
        .expect_err("an unknown environment kind is refused");
        serde_json::from_value::<Agent>(serde_json::json!({
            "kind": "native",
            "preset": "echo",
            "limits": { "model_calls": 4, "wall_time": 30 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 16 }
        }))
        .expect_err("unknown limit spellings are refused (strict DTO)");
    }
}
