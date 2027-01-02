// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operator execution truth follows the submitted CR, not a transient Pod API.

use super::*;

/// The operator's final verdict and exact retained-result address.
pub struct Completion {
    pub outcome: ControllerOutcome,
    pub epoch: Option<String>,
    pub job_id: String,
}

fn observe(object: &DynamicObject, uid: &str, name: &str) -> Result<Option<Completion>> {
    ensure!(
        object.metadata.uid.as_deref() == Some(uid),
        "submitted AIPerfJob was replaced; refusing another run's completion"
    );
    ensure!(
        object.metadata.deletion_timestamp.is_none(),
        "submitted AIPerfJob is deleting; completion is unavailable"
    );
    let status = &object.data["status"];
    let outcome = match status["phase"].as_str() {
        Some("Completed") => ControllerOutcome::Completed,
        Some("Failed") => ControllerOutcome::Failed,
        Some("Cancelled") => ControllerOutcome::Cancelled,
        _ => return Ok(None),
    };
    let epoch = match &status["runEpoch"] {
        Value::Null => None,
        value => Some(
            value
                .as_i64()
                .filter(|epoch| *epoch >= 0)
                .context("operator result epoch must be a nonnegative int64")?
                .to_string(),
        ),
    };
    let job_id = status["jobId"].as_str().unwrap_or(name).to_owned();
    ensure_dns_subdomain(&job_id, "operator result job ID")?;
    Ok(Some(Completion {
        outcome,
        epoch,
        job_id,
    }))
}

fn retryable_observation(error: &kube::Error) -> bool {
    if super::is_terminal_provider_error(error) {
        return false;
    }
    if super::credential::retry::is_network_attempt_timeout(error) {
        return true;
    }
    match error {
        kube::Error::Api(status) => matches!(status.code, 404 | 408 | 429 | 500..=599),
        // A credential-provider deadline is a local credential condition, not a
        // transient cluster observation. Retrying it re-executes the provider
        // and reports the deadline as an observation failure; surface it once.
        kube::Error::Service(source) => !source
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::TimedOut),
        kube::Error::HyperError(_) | kube::Error::ReadEvents(_) => true,
        _ => false,
    }
}

/// Observe the exact CR while live progress is available; detachment is local.
pub fn wait(name: &str, namespace: &str, uid: &str) -> Result<Completion> {
    ensure_dns_subdomain(name, "submitted job name")?;
    ensure_dns_label(namespace, "namespace")?;
    ensure!(
        !uid.is_empty(),
        "Kubernetes create response omitted the submitted job UID"
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let config = load_client_config().await?;
        let client = create_scoped_kubernetes_client(config.clone())?;
        // Live pod/event/node diagnosis runs alongside the follow and reports
        // to stderr; it never changes the run's outcome. Dropping the future
        // when this function returns ends the monitor.
        let watchdog = watchdog::monitor(client.clone(), namespace.to_owned(), name.to_owned());
        let api: Api<DynamicObject> = Api::namespaced_with(client, namespace, &resource("AIPerfJob"));
        let observer = async {
            let mut consecutive_errors = 0_u8;
            loop {
                let object = match api.get(name).await {
                    Ok(object) => { consecutive_errors = 0; object }
                    Err(error) if retryable_observation(&error) && consecutive_errors < 3 => {
                        consecutive_errors += 1;
                        let _ = aiperf_core::terminal::output::emit_err("Temporary Kubernetes observation failure; retrying the submitted job read.\n");
                        tokio::time::sleep(Duration::from_secs(u64::from(consecutive_errors))).await;
                        continue;
                    }
                    Err(error) => return Err(error).context("observe submitted AIPerfJob completion"),
                };
                if let Some(completion) = observe(&object, uid, name)? { return Ok(completion) }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        };
        let progress = attach_with_config(config, namespace.to_owned(), name, false, true);
        tokio::pin!(observer, progress, watchdog);
        let mut has_progress = true;
        let mut has_watchdog = true;
        loop {
            tokio::select! {
                biased;
                signal = tokio::signal::ctrl_c() => {
                    signal.context("listen for foreground detachment")?;
                    return Ok(Completion { outcome: ControllerOutcome::Detached, epoch: None, job_id: name.to_owned() });
                }
                completion = &mut observer => return completion,
                // The monitor loops for the whole follow and disables itself
                // if it ever returns early (a refused threshold configuration).
                _ = &mut watchdog, if has_watchdog => { has_watchdog = false; }
                outcome = &mut progress, if has_progress => {
                    has_progress = false;
                    match outcome {
                        Ok(attached) if attached.outcome == ControllerOutcome::Detached => {
                            return Ok(Completion {outcome: ControllerOutcome::Detached, epoch: None, job_id:name.to_owned()});
                        }
                        // Both are status notices about the run already under
                        // way, not protocol steps: the run's terminal code is
                        // decided by the operator's verdict, so a stderr write
                        // that cannot be delivered must not replace it with the
                        // runtime-failure 1.
                        Ok(_) => { let _ = aiperf_core::terminal::output::emit_err("Controller execution ended; waiting for the operator's final verdict and results.\n"); }
                        Err(_) => { let _ = aiperf_core::terminal::output::emit_err("Live controller progress unavailable; following the submitted operator job.\n"); }
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_deadline_is_not_a_retryable_observation() {
        let deadline = kube::Error::Service(
            std::io::Error::new(std::io::ErrorKind::TimedOut, "credential provider deadline")
                .into(),
        );
        assert!(!retryable_observation(&deadline), "{deadline}");
        let structured = kube::Error::Service(Box::new(
            crate::client::credential::process::CredentialTimedOut::new(
                std::path::PathBuf::from("/tmp/not logged in/provider"),
                Duration::from_secs(60),
            ),
        ));
        assert!(!retryable_observation(&structured), "{structured}");
        let transport = kube::Error::Service(std::io::Error::other("connect timeout").into());
        assert!(retryable_observation(&transport), "{transport}");
        let refused = kube::Error::Service(Box::new(
            crate::client::credential::process::ProviderConfigurationError {
                message: "AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS is outside its range"
                    .to_owned(),
            },
        ));
        assert!(!retryable_observation(&refused), "{refused}");
    }

    #[test]
    fn network_attempt_deadline_is_retryable_direct_and_nested() {
        let marker = super::credential::retry::NetworkAttemptTimedOut;
        assert_eq!(
            marker.to_string(),
            "Kubernetes API read exceeded its per-attempt send/body deadline"
        );
        let direct = kube::Error::Service(Box::new(marker));
        assert!(retryable_observation(&direct), "{direct}");
        let nested = kube::Error::Service(Box::new(kube::Error::Service(Box::new(marker))));
        assert!(retryable_observation(&nested), "{nested}");
    }

    #[test]
    fn provider_conditions_are_not_network_attempt_timeouts() {
        let provider = kube::Error::Service(
            std::io::Error::new(std::io::ErrorKind::TimedOut, "credential provider deadline")
                .into(),
        );
        assert!(!super::credential::retry::is_network_attempt_timeout(
            &provider
        ));
        assert!(!retryable_observation(&provider), "{provider}");
        let refused = kube::Error::Service(Box::new(
            crate::client::credential::process::ProviderConfigurationError {
                message: "refused provider configuration".to_owned(),
            },
        ));
        assert!(!super::credential::retry::is_network_attempt_timeout(
            &refused
        ));
        assert!(!retryable_observation(&refused), "{refused}");
    }

    #[test]
    fn terminal_truth_requires_the_submitted_uid_and_exact_epoch() {
        let mut object: DynamicObject = serde_json::from_value(serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"run","uid":"submitted"},"status":{"phase":"Failed","jobId":"run","runEpoch":1792572000}})).unwrap();
        let completion = observe(&object, "submitted", "run").unwrap().unwrap();
        assert_eq!(completion.outcome, ControllerOutcome::Failed);
        assert_eq!(completion.epoch.as_deref(), Some("1792572000"));
        assert!(observe(&object, "replacement", "run").is_err());
        for epoch in [serde_json::json!(0), serde_json::json!(i64::MAX)] {
            object.data["status"]["runEpoch"] = epoch.clone();
            assert_eq!(
                observe(&object, "submitted", "run").unwrap().unwrap().epoch,
                Some(epoch.to_string())
            );
        }
        for epoch in [
            serde_json::json!(-1),
            serde_json::json!(u64::MAX),
            serde_json::json!(1.5),
            serde_json::json!("1792572000"),
            serde_json::json!(true),
        ] {
            object.data["status"]["runEpoch"] = epoch;
            assert!(observe(&object, "submitted", "run").is_err());
        }
        object.data["status"]["runEpoch"] = Value::Null;
        assert!(
            observe(&object, "submitted", "run")
                .unwrap()
                .unwrap()
                .epoch
                .is_none()
        );
        object.data["status"]["phase"] = Value::String("Running".to_owned());
        assert!(observe(&object, "submitted", "run").unwrap().is_none());
    }
}
