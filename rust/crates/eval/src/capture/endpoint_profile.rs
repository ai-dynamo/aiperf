// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The eval endpoint profile lowered onto the shared endpoint validator, and
//! the credential-environment admission it performs first.

use std::path::PathBuf;

use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_core::config::model::endpoint::Endpoint;
use aiperf_core::config::model::{BenchmarkConfig, BenchmarkRun};
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2;
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};
use anyhow::{Context, Result, anyhow};

/// Lower the eval profile onto the run's standard endpoint validator, so the
/// trial's request plane is composed from the same prepared endpoint policy
/// `aiperf profile` uses.
pub fn prepare_endpoint_profile(
    profile: &crate::capture::run_config::EndpointProfileConfig,
) -> Result<PreparedEndpointProfile> {
    prepare_endpoint_profile_with(profile, false, |variable| {
        resolve_api_key(variable, |name| std::env::var(name))
    })
}

/// Lower a native model profile using explicitly admitted credential authority.
/// Every credential lookup receives the complete destination set; an explicit
/// provider failure never falls back to the process environment.
pub fn prepare_endpoint_profile_with_secrets(
    profile: &crate::capture::run_config::EndpointProfileConfig,
    secrets: &dyn EndpointSecretProvider,
) -> Result<PreparedEndpointProfile> {
    prepare_endpoint_profile_with(profile, false, |variable| {
        let Some(variable) = variable else {
            return Ok(None);
        };
        validate_credential_name(variable)?;
        let value = secrets
            .resolve_for_endpoints(&variable.to_owned(), &profile.urls)
            .map_err(|_| CredentialError::ProviderUnavailable)?;
        if value.exposed().trim().is_empty() {
            return Err(CredentialError::ProviderUnavailable);
        }
        Ok(Some(value.exposed().to_owned()))
    })
}

/// Shared lowering. `provider_bound` selects the credential rules the run
/// config's validation applied for the provider forms.
fn prepare_endpoint_profile_with(
    profile: &crate::capture::run_config::EndpointProfileConfig,
    provider_bound: bool,
    lookup: impl Fn(Option<&str>) -> Result<Option<String>, CredentialError>,
) -> Result<PreparedEndpointProfile> {
    // Named credentials are runtime-only; the value never enters the run directory.
    crate::capture::run_config::validate_profile("eval", profile, provider_bound)?;
    let credential_env = profile
        .bearer_token_env
        .as_ref()
        .or(profile.api_key_env.as_ref());
    let api_key = lookup(credential_env.map(String::as_str))?;
    // The strict endpoint wire requires every materialized member; the eval
    // profile authors only the dialect, URLs and a handful of policy fields,
    // so the lowering starts from the endpoint owner's declared defaults and
    // overlays the authored members.
    let mut endpoint = Endpoint::materialized(profile.endpoint_id.clone(), profile.urls.clone());
    // Eval authors only a partial endpoint, so its unwritten pool/protocol fields
    // inherit the same process defaults as a canonical profile. Direct-wire
    // absence would instead preserve every materialized default.
    endpoint.http_environment_defaults =
        Some(aiperf_core::model::exchange::endpoint::HttpEnvironmentDefaults::all());
    endpoint.streaming = profile.streaming;
    endpoint.use_legacy_max_tokens = profile.use_legacy_max_tokens;
    endpoint.auth_type = profile.auth_type;
    if let Some(extra) = &profile.extra {
        endpoint.extra = extra.clone();
    }
    endpoint.path = profile.path.clone();
    let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
    if profile.endpoint_id == "responses" {
        headers.insert("openai-beta".into(), "responses=experimental".into());
    }
    for (header, variable) in &profile.headers_env {
        let value = lookup(Some(variable))?.ok_or(CredentialError::ProviderUnavailable)?;
        headers.insert(header.to_ascii_lowercase(), value);
    }
    endpoint.headers = headers;
    endpoint.api_key = api_key;
    let run = BenchmarkRun {
        benchmark_id: "eval".to_owned(),
        artifact_dir: PathBuf::new(),
        cfg: BenchmarkConfig {
            endpoint: Some(endpoint),
            ..BenchmarkConfig::default()
        },
        cli_command: None,
        label: "eval".to_owned(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let endpoints = EndpointRegistry::builtin()
        .map_err(|error| anyhow!("building the endpoint registry: {error}"))?;
    let validated = validate_endpoint_profiles_v2(&run, &endpoints)
        .context("validating the eval endpoint profile")?;
    let mut validated = validated
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("the endpoint validator returned no profile"))?;
    validated.config.sensitive_header_names.extend(
        profile
            .headers_env
            .keys()
            .map(|name| name.to_ascii_lowercase()),
    );
    if credential_env.is_some() {
        validated.config.sensitive_header_names.insert(
            if profile.endpoint_id == "messages" && profile.bearer_token_env.is_none() {
                "x-api-key"
            } else {
                "authorization"
            }
            .into(),
        );
    }
    Ok(PreparedEndpointProfile {
        profile: validated,
        model: profile.model.clone(),
    })
}

/// Credential admission failures. Only environment variable names are retained.
#[derive(Debug, thiserror::Error)]
pub enum CredentialError {
    /// Explicit credential authority refused or could not supply a value.
    #[error("endpoint credential provider refused or could not resolve the reference")]
    ProviderUnavailable,
    /// An assignment was supplied instead of an environment variable name.
    #[error(
        "credential environment reference expects an environment variable name, not NAME=VALUE"
    )]
    Assignment,
    /// The reference is not a shell environment identifier.
    #[error(
        "credential environment reference expects an environment variable name matching [A-Za-z_][A-Za-z0-9_]*"
    )]
    InvalidName,
    /// The named environment variable is absent or empty.
    #[error(
        "credential environment reference {variable} is not set or is empty; export it and retry"
    )]
    Unset {
        /// Validated environment reference, never the credential value.
        variable: String,
    },
    /// The named environment variable cannot be decoded as Unicode.
    #[error(
        "credential environment reference {variable} is not Unicode; export a Unicode value and retry"
    )]
    NotUnicode {
        /// Validated environment reference, never the credential bytes.
        variable: String,
    },
}

/// Check an explicitly named credential before any directory, fetch, or Docker
/// work. `None` means keyless; no provider-specific variable is discovered.
/// The endpoint probe resolves the credential again at request time.
pub fn check_api_key_env(variable: Option<&str>) -> Result<(), CredentialError> {
    resolve_api_key(variable, |name| std::env::var(name)).map(|_| ())
}

fn resolve_api_key(
    variable: Option<&str>,
    lookup: impl FnOnce(&str) -> Result<String, std::env::VarError>,
) -> Result<Option<String>, CredentialError> {
    let Some(variable) = variable else {
        return Ok(None);
    };
    validate_credential_name(variable)?;
    match lookup(variable) {
        Ok(key) if !key.trim().is_empty() => Ok(Some(key)),
        Err(std::env::VarError::NotUnicode(_)) => Err(CredentialError::NotUnicode {
            variable: variable.to_owned(),
        }),
        _ => Err(CredentialError::Unset {
            variable: variable.to_owned(),
        }),
    }
}

/// Check that `variable` is a credential environment-variable *name*: an
/// assignment (`NAME=VALUE`) and a non-identifier are both refused. Only the
/// name is inspected, so an authority-backed resolver can validate a reference
/// without reading the process environment.
pub fn validate_credential_name(variable: &str) -> Result<(), CredentialError> {
    if variable.contains('=') {
        return Err(CredentialError::Assignment);
    }
    let mut bytes = variable.bytes();
    if !bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        || !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(CredentialError::InvalidName);
    }
    Ok(())
}

/// Resolves a model credential only after admitting every destination that receives it.
///
/// Implementations must authorize the complete URL set before exposing the value;
/// registry credentials and task environments are separate authority domains. The
/// seam lives with the endpoint profile that consumes it, below the execution tier
/// that also needs it, so no acquirer depends upward on the executor.
pub trait EndpointSecretProvider: Send + Sync {
    /// Resolve one explicit name for all destinations, without ambient fallback.
    fn resolve_for_endpoints(
        &self,
        name: &EnvName,
        destinations: &[String],
    ) -> Result<SecretValue, EvalExecutionError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_credential_admission_is_early_and_redacted() {
        assert!(resolve_api_key(None, |_| panic!("keyless must not discover credentials")).is_ok());
        for value in [None, Some(String::new()), Some(" \t".to_owned())] {
            let error = resolve_api_key(Some("MY_KEY"), |_| {
                value.ok_or(std::env::VarError::NotPresent)
            })
            .unwrap_err();
            assert_eq!(
                error.to_string(),
                "credential environment reference MY_KEY is not set or is empty; export it and retry"
            );
        }
        for name in ["secret=value", "bad-name", "", "9KEY"] {
            let error =
                resolve_api_key(Some(name), |_| panic!("invalid name must not be resolved"))
                    .unwrap_err();
            assert!(!error.to_string().contains("secret=value"));
        }
        assert!(resolve_api_key(Some("MY_KEY"), |_| Ok("canary".to_owned())).is_ok());
        let error = resolve_api_key(Some("MY_KEY"), |_| {
            Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                "not retained",
            )))
        })
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "credential environment reference MY_KEY is not Unicode; export a Unicode value and retry"
        );
        assert!(!format!("{error:?}").contains("not retained"));
    }

    struct ExplicitSecrets {
        value: Option<&'static str>,
        calls: std::sync::Mutex<Vec<(String, Vec<String>)>>,
    }

    impl EndpointSecretProvider for ExplicitSecrets {
        fn resolve_for_endpoints(
            &self,
            name: &EnvName,
            destinations: &[String],
        ) -> Result<
            aiperf_workloads::agent::api::environment::SecretValue,
            crate::model::wire::execution_error::EvalExecutionError,
        > {
            self.calls
                .lock()
                .unwrap()
                .push((name.clone(), destinations.to_vec()));
            self.value
                .map(aiperf_workloads::agent::api::environment::SecretValue::new)
                .ok_or(
                    crate::model::wire::execution_error::EvalExecutionError::InvalidRecipe(
                        "provider-error-canary",
                    ),
                )
        }
    }

    #[test]
    fn explicit_credentials_receive_every_destination_and_preserve_auth_lowering() {
        for (endpoint, credentials, sensitive) in [
            (
                "chat",
                serde_json::json!({"api_key_env": "PATH"}),
                "authorization",
            ),
            (
                "messages",
                serde_json::json!({"api_key_env": "PATH"}),
                "x-api-key",
            ),
            (
                "messages",
                serde_json::json!({"bearer_token_env": "PATH", "auth_type": "bearer"}),
                "authorization",
            ),
        ] {
            let mut wire = serde_json::json!({
                "type": endpoint,
                "urls": ["http://localhost:8000/v1", "https://example.com/v1"],
                "model": "m", "streaming": true,
                "headers_env": {"X-Project": "PROJECT_SECRET"}
            });
            wire.as_object_mut()
                .unwrap()
                .extend(credentials.as_object().unwrap().clone());
            let profile = serde_json::from_value(wire).unwrap();
            let secrets = ExplicitSecrets {
                value: Some(" explicit-credential-canary "),
                calls: Default::default(),
            };
            let prepared = prepare_endpoint_profile_with_secrets(&profile, &secrets).unwrap();
            let calls = secrets.calls.lock().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0], ("PATH".into(), profile.urls.clone()));
            assert_eq!(calls[1], ("PROJECT_SECRET".into(), profile.urls.clone()));
            assert_eq!(
                prepared
                    .profile
                    .config
                    .headers
                    .get("x-project")
                    .map(String::as_str),
                Some(" explicit-credential-canary ")
            );
            assert!(
                prepared
                    .profile
                    .config
                    .sensitive_header_names
                    .contains(sensitive)
            );
            assert!(
                prepared
                    .profile
                    .config
                    .sensitive_header_names
                    .contains("x-project")
            );
        }
    }

    #[test]
    fn explicit_provider_failure_is_closed_and_keyless_profiles_do_not_resolve() {
        let mut profile: crate::capture::run_config::EndpointProfileConfig =
            serde_json::from_value(serde_json::json!({
                "type": "chat", "urls": ["http://localhost:8000/v1"], "model": "m", "streaming": true
            }))
            .unwrap();
        let secrets = ExplicitSecrets {
            value: None,
            calls: Default::default(),
        };
        prepare_endpoint_profile_with_secrets(&profile, &secrets).unwrap();
        assert!(secrets.calls.lock().unwrap().is_empty());
        profile.api_key_env = Some("PATH".into());
        let error = prepare_endpoint_profile_with_secrets(&profile, &secrets)
            .err()
            .unwrap();
        assert!(!format!("{error:?}").contains("provider-error-canary"));
        assert_eq!(
            error.to_string(),
            CredentialError::ProviderUnavailable.to_string()
        );
        assert_eq!(secrets.calls.lock().unwrap().len(), 1);
        for value in ["", " \t"] {
            let secrets = ExplicitSecrets {
                value: Some(value),
                calls: Default::default(),
            };
            assert!(prepare_endpoint_profile_with_secrets(&profile, &secrets).is_err());
        }
    }

    /// The eval profile authors a partial endpoint object; the lowering must
    /// fill the strict wire's required members from the endpoint owner's
    /// declared defaults instead of failing the decode.
    #[test]
    fn eval_profile_lowering_fills_the_materialized_endpoint_defaults() {
        let profile: crate::capture::run_config::EndpointProfileConfig =
            serde_json::from_value(serde_json::json!({
                "type": "chat",
                "urls": ["http://localhost:8000/v1"],
                "model": "m",
                "streaming": true
            }))
            .expect("the eval profile decodes");
        let prepared = prepare_endpoint_profile(&profile).expect("the eval profile lowers");
        assert_eq!(
            prepared.profile.connection_reuse,
            aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled
        );
        assert!(prepared.profile.config.streaming);
    }

    #[test]
    fn eval_profile_inherits_http_environment_defaults() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::eval_profile_inherits_http_environment_defaults"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
            ],
        ) {
            return;
        }
        let profile: crate::capture::run_config::EndpointProfileConfig =
            serde_json::from_value(serde_json::json!({
                "type": "chat",
                "urls": ["http://localhost:8000/v1"],
                "model": "m",
                "streaming": true
            }))
            .expect("the eval profile decodes");
        let prepared = prepare_endpoint_profile(&profile).expect("the eval profile lowers");
        assert_eq!(prepared.profile.client.max_connections_per_origin, 9);
        assert_eq!(prepared.profile.client.keepalive_ns, None);
    }
}
