// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict, resolved controls for one native Open Lab live task.

use std::{fmt, time::Duration};

use serde::{Deserialize, Serialize};

/// Explicit action dialect for one native live trial.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabLiveActionEncoderV1 {
    /// Strict JSON command, submit, and no-action turns.
    #[default]
    OpenlabTurnV1,
    /// Streamed OpenAI Chat tool calls with provider-owned IDs and tool replies.
    ChatToolCallsV1,
}

/// Containment class selected by a native live policy.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabLiveEnvironmentV1 {
    /// The existing guarded Docker shell and independent verifier route.
    #[default]
    GuardedDocker,
    /// Pure named tools only; no task environment or verifier is provisioned.
    None,
}

/// A closed, versioned selected tool name.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabLiveToolV1 {
    /// A shell command admitted only under guarded Docker.
    #[default]
    GeneralShellV1,
    /// A pure structured echo admitted only without a task environment.
    EchoV1,
}

/// Verify-only terminal behavior when a finite turn or transcript budget is exhausted.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabBudgetExhaustionV1 {
    /// Freeze declared inputs after guarded cleanup and assess admitted model progress.
    #[default]
    Verify,
}

impl<'de> Deserialize<'de> for OpenLabBudgetExhaustionV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match String::deserialize(deserializer)?.as_str() {
            "verify" => Ok(Self::Verify),
            _ => Err(serde::de::Error::custom(
                "unsupported Open Lab budget exhaustion policy; expected verify",
            )),
        }
    }
}

/// Resolved, bounded policy authored at `[tasks.live]` or in a standalone TOML file.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct OpenLabLivePolicyV1 {
    /// Selected strict action encoding.
    pub action_encoder: OpenLabLiveActionEncoderV1,
    /// Selected task containment; absence preserves guarded Docker behavior.
    pub environment: OpenLabLiveEnvironmentV1,
    /// Exactly one declared tool for Chat policy; absence preserves the shell declaration.
    #[serde(deserialize_with = "deserialize_tools")]
    pub tools: [OpenLabLiveToolV1; 1],
    /// Maximum policy decisions, including a terminal submission.
    pub max_turns: usize,
    /// Requested command timeout before the task's declared shell cap is applied.
    pub command_timeout_ms: u64,
    /// Maximum serialized observation transcript bytes.
    pub max_transcript_bytes: usize,
    /// Terminal behavior when a budget is exhausted.
    pub on_budget_exhaustion: OpenLabBudgetExhaustionV1,
}

fn deserialize_tools<'de, D>(deserializer: D) -> Result<[OpenLabLiveToolV1; 1], D::Error>
where
    D: serde::Deserializer<'de>,
{
    // TOML's tuple decoding can ignore an array suffix; consume the entire authored list.
    let tools = Vec::<OpenLabLiveToolV1>::deserialize(deserializer)?;
    tools
        .try_into()
        .map_err(|_| serde::de::Error::custom("live policy must select exactly one tool"))
}

impl Default for OpenLabLivePolicyV1 {
    fn default() -> Self {
        Self {
            action_encoder: OpenLabLiveActionEncoderV1::OpenlabTurnV1,
            environment: OpenLabLiveEnvironmentV1::GuardedDocker,
            tools: [OpenLabLiveToolV1::GeneralShellV1],
            max_turns: 16,
            command_timeout_ms: 30_000,
            max_transcript_bytes: 262_144,
            on_budget_exhaustion: OpenLabBudgetExhaustionV1::Verify,
        }
    }
}

impl OpenLabLivePolicyV1 {
    /// Parses a strict standalone TOML policy without requiring an overlay descriptor.
    pub fn parse_toml(source: &str) -> Result<Self, OpenLabLivePolicyError> {
        // Parser diagnostics are suppressed because they could quote unrelated
        // authored secrets.
        let policy: Self = toml::from_str(source)
            .map_err(|_| OpenLabLivePolicyError("malformed or unsupported policy fields".into()))?;
        policy.validate()?;
        Ok(policy)
    }

    /// Refuses a policy outside the supported finite execution bounds.
    pub fn validate(&self) -> Result<(), OpenLabLivePolicyError> {
        match (self.environment, self.tools[0], self.action_encoder) {
            (OpenLabLiveEnvironmentV1::GuardedDocker, OpenLabLiveToolV1::GeneralShellV1, _)
            | (
                OpenLabLiveEnvironmentV1::None,
                OpenLabLiveToolV1::EchoV1,
                OpenLabLiveActionEncoderV1::ChatToolCallsV1,
            ) => {}
            _ => {
                return Err(OpenLabLivePolicyError(
                    "environment, tools and action_encoder are incompatible".into(),
                ));
            }
        }
        if !(1..=512).contains(&self.max_turns) {
            return Err(OpenLabLivePolicyError(
                "max_turns must be between 1 and 512".into(),
            ));
        }
        if !(1..=3_600_000).contains(&self.command_timeout_ms) {
            return Err(OpenLabLivePolicyError(
                "command_timeout_ms must be between 1 and 3600000".into(),
            ));
        }
        if !(2..=4 * 1024 * 1024).contains(&self.max_transcript_bytes) {
            return Err(OpenLabLivePolicyError(
                "max_transcript_bytes must be between 2 and 4194304".into(),
            ));
        }
        Ok(())
    }

    /// Applies the task's declared shell cap without weakening direct command admission.
    pub fn effective_command_timeout(&self, shell_cap: Option<Duration>) -> Duration {
        let requested = Duration::from_millis(self.command_timeout_ms);
        shell_cap.map_or(requested, |cap| requested.min(cap))
    }
}

/// A malformed or unsupported authored live policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenLabLivePolicyError(pub String);

impl fmt::Display for OpenLabLivePolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid Open Lab live policy: {}", self.0)
    }
}

impl std::error::Error for OpenLabLivePolicyError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_exhaustion_is_verify_only_and_failure_refusal_is_redacted() {
        assert_eq!(
            OpenLabLivePolicyV1::parse_toml("")
                .unwrap()
                .on_budget_exhaustion,
            OpenLabBudgetExhaustionV1::Verify
        );
        assert_eq!(
            OpenLabLivePolicyV1::parse_toml("on_budget_exhaustion = 'verify'")
                .unwrap()
                .on_budget_exhaustion,
            OpenLabBudgetExhaustionV1::Verify
        );
        let error = OpenLabLivePolicyV1::parse_toml(
            "on_budget_exhaustion = 'fail'\napi_key = 'private-policy-canary'",
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unsupported policy fields"), "{error}");
        assert!(!error.contains("private-policy-canary"));
        let error = serde_json::from_str::<OpenLabBudgetExhaustionV1>("\"fail\"")
            .unwrap_err()
            .to_string();
        assert!(error.contains("expected verify"), "{error}");
        let error = serde_json::from_str::<OpenLabBudgetExhaustionV1>("\"private-policy-canary\"")
            .unwrap_err()
            .to_string();
        assert!(!error.contains("private-policy-canary"));
        assert_eq!(
            serde_json::to_value(OpenLabBudgetExhaustionV1::Verify).unwrap(),
            serde_json::json!("verify"),
        );
    }

    #[test]
    fn admits_only_exact_echo_none_chat_and_existing_guarded_shell() {
        assert!(OpenLabLivePolicyV1::parse_toml("").is_ok());
        let echo =
            "action_encoder = 'chat_tool_calls_v1'\nenvironment = 'none'\ntools = ['echo_v1']";
        assert!(OpenLabLivePolicyV1::parse_toml(echo).is_ok());
        for invalid in [
            "environment = 'none'\ntools = ['general_shell_v1']",
            "environment = 'none'\ntools = ['echo_v1']",
            "action_encoder = 'chat_tool_calls_v1'\ntools = ['echo_v1']",
            "action_encoder = 'chat_tool_calls_v1'\nenvironment = 'none'\ntools = []",
            "action_encoder = 'chat_tool_calls_v1'\nenvironment = 'none'\ntools = ['echo_v1','echo_v1']",
            "action_encoder = 'chat_tool_calls_v1'\nenvironment = 'none'\ntools = ['other']",
        ] {
            assert!(OpenLabLivePolicyV1::parse_toml(invalid).is_err());
        }
    }
}
