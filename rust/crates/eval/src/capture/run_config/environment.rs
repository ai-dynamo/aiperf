// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Safe persistence of authored phase environment overrides without changing execution values.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::model::wire::plan::EnvBinding;
use serde::{Serialize, Serializer, ser::SerializeStruct};

impl Serialize for super::EvalRunConfig {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        // Match Harbor's effective host environment after its dotenv loads,
        // without copying private values into the persisted config or mutating
        // the process. Only the projection's phase maps are cloned/replaced.
        let agent = &self.agent;
        let selected_credentials: BTreeSet<&str> = self
            .endpoint_profiles
            .values()
            .flat_map(|profile| {
                profile
                    .api_key_env
                    .iter()
                    .chain(profile.bearer_token_env.iter())
                    .chain(profile.headers_env.values())
                    .map(String::as_str)
            })
            .collect();
        let lookup = |name: &str| {
            self.task_environment
                .get(name)
                .map(|value| value.exposed().to_owned())
                .or_else(|| std::env::var(name).ok())
        };
        let agent = AgentProjection {
            env: safe_values_with(&agent.env, lookup, &selected_credentials),
            kind: &agent.kind,
            preset: &agent.preset,
            limits: &agent.limits,
            sampling: &agent.sampling,
            delegation: &agent.delegation,
            command: &agent.command,
            model_binding: &agent.model_binding,
            provider: &agent.provider,
            version: &agent.version,
        };
        let verifier = VerifierProjection {
            env: safe_values_with(&self.verifier.env, lookup, &BTreeSet::new()),
        };
        let fields = 4
            + usize::from(!self.verifier.is_empty())
            + usize::from(self.sandbox.is_some())
            + usize::from(self.run.is_some())
            + usize::from(self.capture.is_some());
        let mut state = serializer.serialize_struct("EvalRunConfig", fields)?;
        state.serialize_field("schema", &self.schema)?;
        state.serialize_field("dataset", &self.dataset)?;
        state.serialize_field("endpoint_profiles", &self.endpoint_profiles)?;
        state.serialize_field("agent", &agent)?;
        if !verifier.env.is_empty() {
            state.serialize_field("verifier", &verifier)?;
        }
        if let Some(sandbox) = &self.sandbox {
            state.serialize_field("sandbox", sandbox)?;
        }
        if let Some(run) = &self.run {
            state.serialize_field("run", run)?;
        }
        if let Some(capture) = &self.capture {
            state.serialize_field("capture", capture)?;
        }
        state.end()
    }
}

// Borrow the unchanged wire fields and serialize the safe environment exactly
// once. Re-running templatization could turn a redaction marker that happens to
// equal a host value into a misleading host reference.
#[derive(Serialize)]
struct AgentProjection<'a> {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    env: BTreeMap<String, String>,
    kind: &'a super::AgentKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    preset: &'a Option<super::AgentPreset>,
    limits: &'a super::LimitsConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    sampling: &'a Option<super::SamplingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delegation: &'a Option<super::DelegationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    command: &'a Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_binding: &'a Option<std::path::PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: &'a Option<super::ExternalAgentProvider>,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: &'a Option<String>,
}

#[derive(Serialize)]
struct VerifierProjection {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    env: BTreeMap<String, String>,
}

impl fmt::Debug for super::EvalRunConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EvalRunConfig")
            .field("schema", &self.schema)
            .field("dataset", &self.dataset)
            .field("endpoint_profiles", &self.endpoint_profiles)
            .field("agent", &self.agent)
            .field("verifier", &self.verifier)
            .field("task_environment_count", &self.task_environment.len())
            .field("sandbox", &self.sandbox)
            .field("run", &self.run)
            .field("capture", &self.capture)
            .finish()
    }
}

impl fmt::Debug for super::AgentConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentConfig")
            .field("env", &debug_values(&self.env))
            .field("kind", &self.kind)
            .field("preset", &self.preset)
            .field("limits", &self.limits)
            .field("sampling", &self.sampling)
            .field("delegation", &self.delegation)
            .field("command", &self.command)
            .field("model_binding", &self.model_binding)
            .field("provider", &self.provider)
            .field("version", &self.version)
            .finish()
    }
}

impl fmt::Debug for super::VerifierConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifierConfig")
            .field("env", &debug_values(&self.env))
            .finish()
    }
}

pub(super) fn serialize<S>(
    values: &BTreeMap<String, String>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    safe_values(values, |name| std::env::var(name).ok()).serialize(serializer)
}

fn debug_values(values: &BTreeMap<String, String>) -> BTreeMap<&str, &str> {
    // A standalone phase has no parent endpoint selection context. Do not let
    // Debug expose a credential merely because its explicitly selected name is
    // innocuous; the serialized public-literal contract is separate.
    values
        .keys()
        .map(|name| (name.as_str(), "[REDACTED]"))
        .collect()
}

// Pinned Harbor's `templatize_sensitive_env` preserves authored
// templates and ordinary literals. Execution keeps the original map, not this
// projection: the same variable can have different Agent and Verifier values.
fn safe_values(
    values: &BTreeMap<String, String>,
    host: impl FnMut(&str) -> Option<String>,
) -> BTreeMap<String, String> {
    safe_values_with(values, host, &BTreeSet::new())
}

fn safe_values_with(
    values: &BTreeMap<String, String>,
    mut host: impl FnMut(&str) -> Option<String>,
    selected_credentials: &BTreeSet<&str>,
) -> BTreeMap<String, String> {
    values
        .iter()
        .map(|(name, value)| {
            let safe = if value.is_empty()
                || is_template(value)
                || (!is_sensitive_key(name) && !selected_credentials.contains(name.as_str()))
            {
                value.clone()
            } else if host(name).as_deref() == Some(value.as_str()) {
                format!("${{{name}}}")
            } else if value.chars().count() <= 8 {
                "****".to_owned()
            } else {
                let prefix: String = value.chars().take(4).collect();
                let suffix: String = value
                    .chars()
                    .rev()
                    .take(3)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                format!("{prefix}****{suffix}")
            };
            (name.clone(), safe)
        })
        .collect()
}

fn is_template(value: &str) -> bool {
    EnvBinding::parse(value).is_ok_and(|binding| binding.secret_reference().is_some())
}

// Python's TOKEN(?!S) deliberately excludes TOKENS but not a later TOKEN match.
fn is_sensitive_key(name: &str) -> bool {
    // Python's Unicode IGNORECASE also equates these four non-ASCII letters
    // with the ASCII alphabet used by the pinned expression.
    let name: String = name
        .chars()
        .map(|character| match character {
            '\u{130}' | '\u{131}' => 'I',
            '\u{17f}' => 'S',
            '\u{212a}' => 'K',
            other => other.to_ascii_uppercase(),
        })
        .collect();
    ["KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH"]
        .iter()
        .any(|part| name.contains(part))
        || name
            .match_indices("TOKEN")
            .any(|(index, _)| !name[index + "TOKEN".len()..].starts_with('S'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_persistence_uses_private_dotenv_context_without_replacing_phase_values() {
        let mut config: super::super::EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "instruction", "instruction": "echo" },
            "endpoint_profiles": {"chat": {"urls":["http://127.0.0.1/v1"], "model":"model", "streaming":true, "api_key_env":"F5_CUSTOM"}},
            "agent": {"kind":"native", "preset":"echo", "limits":{"model_calls":1}, "sampling":{"temperature":0.0,"max_output_tokens":64},
                "env":{"SAME_SECRET":"agent-private-canary", "F5_CUSTOM":"selected-private-canary", "MODE":"safe", "COUNT":"1", "AUTH_TEMPLATE":"${HOST:-fallback}"}},
            "verifier":{"env":{"SAME_SECRET":"verifier-private-canary"}}
        })).unwrap();
        config.task_environment.insert(
            "SAME_SECRET".into(),
            aiperf_workloads::agent::api::environment::SecretValue::new("agent-private-canary"),
        );
        config.task_environment.insert(
            "F5_CUSTOM".into(),
            aiperf_workloads::agent::api::environment::SecretValue::new("different-host-value"),
        );
        let value = serde_json::to_value(&config).unwrap();
        assert_eq!(value["agent"]["env"]["SAME_SECRET"], "${SAME_SECRET}");
        assert_eq!(value["verifier"]["env"]["SAME_SECRET"], "veri****ary");
        assert_eq!(value["agent"]["env"]["F5_CUSTOM"], "sele****ary");
        assert_eq!(value["agent"]["env"]["MODE"], "safe");
        assert_eq!(value["agent"]["env"]["COUNT"], "1");
        assert_eq!(value["agent"]["env"]["AUTH_TEMPLATE"], "${HOST:-fallback}");
        for field in ["sandbox", "run", "capture", "task_environment"] {
            assert!(value.get(field).is_none(), "{field}");
        }
        for field in [
            "command",
            "model_binding",
            "provider",
            "version",
            "delegation",
        ] {
            assert!(value["agent"].get(field).is_none(), "{field}");
        }
        assert_eq!(config.agent.env["SAME_SECRET"], "agent-private-canary");
        assert_eq!(
            config.verifier.env["SAME_SECRET"],
            "verifier-private-canary"
        );
        for rendered in [
            format!("{config:?}"),
            format!("{:?}", config.agent),
            format!("{:?}", config.verifier),
            value.to_string(),
        ] {
            for canary in [
                "agent-private-canary",
                "verifier-private-canary",
                "selected-private-canary",
            ] {
                assert!(
                    !rendered.contains(canary),
                    "private environment escaped persistence/debug"
                );
            }
        }
    }

    #[test]
    fn safe_projection_preserves_execution_and_phase_distinct_values() {
        let agent = BTreeMap::from([
            ("API_KEY".into(), "agent-private-value".into()),
            ("MODE".into(), "safe".into()),
            ("COUNT".into(), "1".into()),
            ("MAX_TOKENS".into(), "1024".into()),
            ("AUTH_TEMPLATE".into(), "${HOST:-fallback}".into()),
            ("EMPTY_SECRET".into(), String::new()),
        ]);
        let verifier = BTreeMap::from([("API_KEY".into(), "verifier-private-value".into())]);
        let safe_agent = safe_values(&agent, |name| {
            (name == "API_KEY").then(|| "agent-private-value".to_owned())
        });
        let safe_verifier = safe_values(&verifier, |_| None);
        assert_eq!(safe_agent["API_KEY"], "${API_KEY}");
        assert_eq!(safe_verifier["API_KEY"], "veri****lue");
        for key in [
            "MODE",
            "COUNT",
            "MAX_TOKENS",
            "AUTH_TEMPLATE",
            "EMPTY_SECRET",
        ] {
            assert_eq!(safe_agent[key], agent[key]);
        }
        assert_eq!(agent["API_KEY"], "agent-private-value");
        assert_eq!(verifier["API_KEY"], "verifier-private-value");
    }

    #[test]
    fn short_unicode_and_existing_template_values_match_harbor_projection() {
        let values = BTreeMap::from([
            ("SHORT_TOKEN".into(), "12345678".into()),
            ("UNICODE_SECRET".into(), "αβγδεζηθικλ".into()),
            ("AUTH".into(), "${VALUE:-a}b}".into()),
            ("SECRET".into(), "${VALUE:-line\nbreak}".into()),
        ]);
        let safe = safe_values(&values, |_| None);
        assert_eq!(safe["SHORT_TOKEN"], "****");
        assert_eq!(safe["UNICODE_SECRET"], "αβγδ****ικλ");
        assert_eq!(safe["AUTH"], values["AUTH"]);
        assert_ne!(safe["SECRET"], values["SECRET"]);
        for key in ["MAX_TOKENS", "TOKENſ", "MODE", "COUNT"] {
            assert!(!is_sensitive_key(key), "{key}");
        }
        for key in ["TOKENS_TOKEN", "KEY", "ſECRET", "CREDENTİAL", "auth"] {
            assert!(is_sensitive_key(key), "{key}");
        }
    }
}
