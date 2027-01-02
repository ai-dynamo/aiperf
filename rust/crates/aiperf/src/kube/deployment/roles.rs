// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native controller PID1 and its exact engine child; never host kubeconfig execution.

use std::{io::Read, os::unix::fs::OpenOptionsExt, path::Path, process::Command, rc::Rc};

use crate::kube::deployment::contracts::{
    ObjectIdentity, contract_digest, deployment::EvalBootstrap,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;

use crate::kube::deployment::{
    authority::AuthorityIdentity,
    authority_client::KubernetesAuthority,
    materialize::BOOTSTRAP_PATH,
    pause::{PauseReader, PauseWriter},
    supervisor::{EngineLaunch, SupervisorOutcome, SupervisorPolicy, supervise},
};

// The engine role's task provider.
use {
    crate::kube::deployment::contracts::receipt::WriterIdentity,
    crate::kube::deployment::{
        credentials::{ControllerModelSecrets, MODEL_CREDENTIALS_PATH},
        engine::PreparedControllerEvalRun,
        materialize::STATE_PATH,
        receipts::ReceiptPublisher,
        registry_credentials::{ControllerRegistryAccess, REGISTRY_ACCESS_PATH},
        task_environment::{TASK_ENVIRONMENT_PATH, load_task_environment},
        terminal::ControllerRun,
    },
    aiperf_core::clock::timeout,
    std::{fs::File, os::unix::fs::DirBuilderExt, sync::Arc, time::Duration},
};

const MAX_BOOTSTRAP_BYTES: u64 = 1024 * 1024;
/// Exact child dispatch with inherited pause fd and parent-bound bootstrap digest.
pub const ENGINE_FLAG: &str = "--kube-eval-engine";

/// Content-free role startup or lifecycle failure; never an execution-result receipt.
#[derive(Debug, thiserror::Error)]
pub enum RoleError {
    /// Native roles require their admitted Linux Pod process topology.
    #[error("native eval role process topology is invalid")]
    Topology,
    /// Mounted bootstrap, downward Pod identity or namespace does not bind.
    #[error("native eval role bootstrap admission failed")]
    Bootstrap,
    /// Mounted Kubernetes credentials could not create an explicit verified client.
    #[error("native eval role Kubernetes client admission failed")]
    Client,
    /// The parent could not retain exact local engine authority/custody.
    #[error("native eval controller supervision failed")]
    Supervision,
    /// The engine could not prepare or complete the existing suite.
    #[error("native eval engine execution failed")]
    Execution,
    /// A recovery request must not silently become a fresh run.
    #[error("native eval resume requires retained-run recovery composition")]
    Recovery,
}

struct RoleContext {
    bootstrap: EvalBootstrap,
    config: kube::Config,
    pod: ObjectIdentity,
}

impl RoleContext {
    fn load() -> Result<Self, RoleError> {
        let bootstrap = read_bootstrap(Path::new(BOOTSTRAP_PATH))?;
        let pod = ObjectIdentity {
            name: std::env::var("AIPERF_EVAL_POD_NAME").map_err(|_| RoleError::Bootstrap)?,
            uid: std::env::var("AIPERF_EVAL_POD_UID").map_err(|_| RoleError::Bootstrap)?,
        };
        pod.validate().map_err(|_| RoleError::Bootstrap)?;
        // The in-cluster-only policy uses only the standard projected
        // token/CA/namespace, verified service DNS and direct transport: no
        // kubeconfig, current-context, credential plugins, environment API
        // overrides or ambient proxy inference.
        let config = tokio::runtime::Builder::new_current_thread()
            .build()
            .map_err(|_| RoleError::Client)?
            .block_on(aiperf_kube::client::config::resolve(
                None,
                None,
                aiperf_kube::client::config::KubeconfigPolicy::InClusterOnly,
            ))
            .map_err(|_| RoleError::Client)?
            .config;
        validate_namespace(&config, &bootstrap)?;
        Ok(Self {
            bootstrap,
            config,
            pod,
        })
    }
}

fn validate_namespace(config: &kube::Config, bootstrap: &EvalBootstrap) -> Result<(), RoleError> {
    if config.default_namespace != bootstrap.slot.control_namespace.name
        || config.accept_invalid_certs
        || config.proxy_url.is_some()
    {
        return Err(RoleError::Client);
    }
    Ok(())
}

fn read_bootstrap(path: &Path) -> Result<EvalBootstrap, RoleError> {
    // Production calls this only for the fixed read-only Kubernetes ConfigMap
    // projection, whose internal ..data links must remain usable. There is no
    // author-controlled path, host file lookup or mutable volume fallback.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)
        .map_err(|_| RoleError::Bootstrap)?;
    let metadata = file.metadata().map_err(|_| RoleError::Bootstrap)?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_BOOTSTRAP_BYTES {
        return Err(RoleError::Bootstrap);
    }
    let mut bytes = Vec::new();
    file.take(MAX_BOOTSTRAP_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| RoleError::Bootstrap)?;
    if bytes.len() as u64 > MAX_BOOTSTRAP_BYTES {
        return Err(RoleError::Bootstrap);
    }
    let bootstrap: EvalBootstrap =
        serde_json::from_slice(&bytes).map_err(|_| RoleError::Bootstrap)?;
    bootstrap.validate().map_err(|_| RoleError::Bootstrap)?;
    Ok(bootstrap)
}

fn runtime() -> Result<tokio::runtime::Runtime, RoleError> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| RoleError::Execution)
}

/// Supervise exactly one native child after live CR/slot/claim/Pod/Lease admission.
/// Only the child performs input, task, model, grading or protected-PVC effects.
pub fn controller() -> Result<i32, RoleError> {
    if std::process::id() != 1 {
        return Err(RoleError::Topology);
    }
    let context = RoleContext::load()?;
    let pauses = PauseWriter::new().map_err(|_| RoleError::Supervision)?;
    let mut command = Command::new(std::env::current_exe().map_err(|_| RoleError::Supervision)?);
    let fd = pauses.inherit_for(&mut command);
    command
        .arg(ENGINE_FLAG)
        .arg(fd.to_string())
        .arg(contract_digest(&context.bootstrap).map_err(|_| RoleError::Bootstrap)?);
    let runtime = runtime()?;
    tokio::task::LocalSet::new().block_on(&runtime, async move {
        let clock: Rc<dyn Clock> = RealClock::new();
        let anchor = clock
            .capture_utc_anchor(None, 100_000_000)
            .map_err(|_| RoleError::Supervision)?;
        let expected =
            AuthorityIdentity::from_bootstrap(&context.bootstrap, context.pod.uid.clone())
                .map_err(|_| RoleError::Bootstrap)?;
        let client = kube::Client::try_from(context.config).map_err(|_| RoleError::Client)?;
        let mut authority = KubernetesAuthority::new(
            client,
            context.bootstrap,
            context.pod.name,
            context.pod.uid,
            clock.clone(),
            anchor,
        )
        .map_err(|_| RoleError::Bootstrap)?;
        let outcome = supervise(
            EngineLaunch { command, pauses },
            expected,
            &mut authority,
            clock,
            SupervisorPolicy {
                observation_ns: 1_000_000_000,
                poll_ns: 100_000_000,
                drain_ns: 60_000_000_000,
                reap_ns: 5_000_000_000,
            },
        )
        .await
        .map_err(|_| RoleError::Supervision)?;
        Ok(match outcome {
            SupervisorOutcome::EngineExited(status) => status.code().unwrap_or(1),
            SupervisorOutcome::NoExecution => 0,
            SupervisorOutcome::Revoked(_) | SupervisorOutcome::DrainExpired(_) => 1,
        })
    })
}

/// Whether the detached observation bridge is enabled on this controller
/// (the chart's `evalObservation.enabled`, propagated into the pod env by
/// the materializer). Absent or any other value is off: the bridge is never
/// constructed, so a gated-off run performs no observation token reads,
/// queueing, or pushes at all.
pub(crate) fn observation_push_enabled() -> bool {
    std::env::var(crate::kube::deployment::results::OBSERVE_ENABLED_ENV)
        .ok()
        .as_deref()
        == Some("1")
}

/// The observation bridge when the gate is on and it can be constructed;
/// otherwise `None` — the run proceeds unobserved, never failed by
/// observation. The bridge's evidence plane mints and pushes permissioned
/// evidence packages from the suite admission's held run-root custody (the
/// producer-side half of the detached evidence push model).
pub(crate) fn observation_bridge(
    bootstrap: &EvalBootstrap,
    admission: &Arc<aiperf_eval::runs::scheduler::admission::EvalRunAdmission>,
    root: &Path,
) -> Option<Rc<crate::kube::deployment::observe_bridge::ObservationBridge>> {
    if !observation_push_enabled() {
        return None;
    }
    crate::kube::deployment::observe_bridge::ObservationBridge::new(
        bootstrap,
        Some(
            crate::kube::deployment::observe_bridge::EvidenceSource::new(
                admission.clone(),
                root.to_path_buf(),
            ),
        ),
    )
    .map(Rc::new)
}

/// Execute the existing suite only as the PID1 supervisor's exact process-group child.
/// The caller adopts and closes the inherited pause fd before logging/threads.
/// A process exit is not a result, release or remote-writer fencing receipt.
pub fn engine(pauses: PauseReader, expected_bootstrap_sha256: &str) -> Result<i32, RoleError> {
    let mut death_signal: libc::c_int = 0;
    // SAFETY: process-local queries; PR_GET_PDEATHSIG receives a valid initialized
    // integer out-pointer. No process or credential authority is changed here.
    let (parent, group, death_status) = unsafe {
        (
            libc::getppid(),
            libc::getpgrp(),
            libc::prctl(
                libc::PR_GET_PDEATHSIG,
                &mut death_signal as *mut libc::c_int,
            ),
        )
    };
    if parent != 1
        || group != std::process::id() as libc::pid_t
        || death_status != 0
        || death_signal != libc::SIGKILL
    {
        return Err(RoleError::Topology);
    }
    let context = RoleContext::load()?;
    if contract_digest(&context.bootstrap).map_err(|_| RoleError::Bootstrap)?
        != expected_bootstrap_sha256
    {
        return Err(RoleError::Bootstrap);
    }
    if context.bootstrap.resume_epoch != 0 {
        return Err(RoleError::Recovery);
    }
    let runtime = runtime()?;
    tokio::task::LocalSet::new().block_on(&runtime, async move {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .map_err(|_| RoleError::Execution)?;
        let mut interrupt =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
                .map_err(|_| RoleError::Execution)?;
        let bootstrap = context.bootstrap.clone();
        let writer = WriterIdentity {
            epoch: bootstrap.writer_epoch,
            pod_uid: context.pod.uid.clone(),
        };
        let publisher = ReceiptPublisher::new(
            kube::Client::try_from(context.config.clone()).map_err(|_| RoleError::Client)?,
            bootstrap.clone(),
            writer.clone(),
        )
        .map_err(|_| RoleError::Bootstrap)?;
        let uid = contract_digest(&bootstrap.eval.uid).map_err(|_| RoleError::Bootstrap)?;
        let epoch = Path::new(STATE_PATH)
            .join(format!("ae-{}", &uid[..32]))
            .join(format!("epoch-{}", bootstrap.writer_epoch));
        if aiperf_core::fsio::path::first_symlink_component(&epoch).is_some() {
            return Err(RoleError::Bootstrap);
        }
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&epoch)
            .map_err(|_| RoleError::Execution)?;
        for directory in [
            epoch.as_path(),
            epoch.parent().ok_or(RoleError::Execution)?,
            Path::new(STATE_PATH),
        ] {
            File::open(directory)
                .and_then(|file| file.sync_all())
                .map_err(|_| RoleError::Execution)?;
        }
        let root = epoch.join("run");
        let admission = Arc::new(
            aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root)
                .map_err(|_| RoleError::Execution)?,
        );
        let custody = Arc::new(
            aiperf_eval::kubernetes::KubernetesRunCustody::for_fresh_run(
                context.config.clone(),
                bootstrap.slot.workload_namespace.name.clone(),
                bootstrap.slot.workload_namespace.uid.clone(),
            )
            .map_err(|_| RoleError::Bootstrap)?,
        );
        let clock: Rc<dyn Clock> = RealClock::new();
        // Advisory detached observation: the suite's envelopes push to the
        // authenticated results route. The chart gate fails closed: without
        // the propagated env the bridge is never constructed (no token
        // reads, no queue, no POSTs); a bridge that cannot be constructed is
        // None either way — the run proceeds unobserved, never failed by
        // observation. The bridge is thread-confined to this LocalSet,
        // shared by Rc.
        let observation = observation_bridge(&bootstrap, &admission, &root);
        let pauses = Arc::new(pauses);
        let worker_pauses = pauses.clone();
        let worker_custody = custody.clone();
        let worker_admission = admission.clone();
        let worker_observation = observation.clone();
        let preparation = async move {
            let secrets = ControllerModelSecrets::load(
                &context.bootstrap.spec.credentials,
                Path::new(MODEL_CREDENTIALS_PATH),
            )
            .map_err(|_| RoleError::Bootstrap)?;
            let task_environment = load_task_environment(
                &context.bootstrap.spec.task_environment,
                Path::new(TASK_ENVIRONMENT_PATH),
            )
            .map_err(|_| RoleError::Bootstrap)?;
            let (registry, _) = context
                .bootstrap
                .spec
                .input
                .repository
                .split_once('/')
                .ok_or(RoleError::Bootstrap)?;
            let (registry_credentials, roots) = ControllerRegistryAccess::load(
                context.bootstrap.spec.registry_access.as_ref(),
                &format!("https://{registry}"),
                Path::new(REGISTRY_ACCESS_PATH),
            )
            .map_err(|_| RoleError::Bootstrap)?
            .into_parts();
            let inputs = aiperf_eval::source::inputs::registry::acquire(
                &context.bootstrap.spec.input,
                registry_credentials,
                roots.as_deref(),
                Duration::from_secs(3600),
            )
            .await
            .map_err(|_| RoleError::Execution)?;
            let prepared =
                PreparedControllerEvalRun::prepare(context.bootstrap, inputs, task_environment)
                    .map_err(|_| RoleError::Execution)?;
            let mut services = prepared
                .services(worker_custody)
                .map_err(|_| RoleError::Execution)?;
            services.admission = Some(worker_admission);
            services.endpoint_secrets = Some(Arc::new(secrets));
            services.budget_pauses = Some(worker_pauses);
            // The observer shares the progress/live slots through fan-out
            // composites; observation holds no authority over the suite.
            if let Some(bridge) = &worker_observation {
                bridge.attach(&mut services.progress, &mut services.live);
            }
            Ok::<_, RoleError>((prepared, services))
        };
        let suite = async {
            let (prepared, services) = preparation
                .await
                .map_err(|_| crate::kube::deployment::engine::EngineError::Preparation)?;
            let run = prepared.run(&root, services);
            // The drainer pushes queued observations while the suite runs and
            // flushes at its close; the suite's outcome passes through.
            match &observation {
                Some(bridge) => bridge.drive(run).await,
                None => run.await,
            }
        };
        let terminal = ControllerRun {
            root: &root,
            bootstrap: &bootstrap,
            writer: writer.clone(),
            custody,
            admission,
            clock: clock.clone(),
            pauses,
        }
        .drive(suite, async {
            tokio::select! {
                _ = terminate.recv() => {},
                _ = interrupt.recv() => {},
            }
        })
        .await
        .map_err(|_| RoleError::Execution)?;
        // Advisory observation close: the cancellation path dropped the suite
        // future before its in-run flush, so stop the drainer and flush what
        // remains here; a completed run already flushed and an empty queue
        // pushes nothing. A failure warns and never changes exit semantics.
        if let Some(bridge) = &observation {
            bridge.stop_and_flush().await;
        }
        // Publication follows durable cuts and runs under the same parent-owned
        // authority. A bounded ambiguous response retains the original create-only
        // evidence; this MVP does not dispatch a replacement writer.
        let Some(result) = terminal.result.as_ref() else {
            let release = terminal.release.as_ref().ok_or(RoleError::Execution)?;
            timeout(&clock, 10_000_000_000, publisher.release(release))
                .await
                .map_err(|_| RoleError::Execution)?
                .map_err(|_| RoleError::Execution)?;
            return Ok(terminal.exit_code);
        };
        let delivered = publisher
            .terminal(result, terminal.release.as_ref(), &clock, async {
                let receipt = result.receipt(&writer).map_err(|_| RoleError::Execution)?;
                let target = crate::kube::deployment::results::upload::UploadTarget {
                    eval: crate::kube::deployment::results::key::EvalKey::new(
                        &bootstrap.submission_namespace,
                        &bootstrap.eval.name,
                        &bootstrap.eval.uid,
                    )
                    .map_err(|_| RoleError::Bootstrap)?,
                    writer_epoch: writer.epoch,
                };
                let uploader = crate::kube::deployment::results::upload::EvalResultsUploader::new(
                    &bootstrap.slot.results.url,
                    crate::kube::deployment::results::upload::RESULTS_TOKEN_PATH.into(),
                )
                .map_err(|_| RoleError::Bootstrap)?;
                timeout(
                    &clock,
                    30_000_000_000,
                    uploader.upload(&target, &receipt.report, &root.join("public")),
                )
                .await
                .map_err(|_| RoleError::Execution)?
                .map(|_| ())
                .map_err(|_| RoleError::Execution)
            })
            .await
            .map_err(|_| RoleError::Execution)?;
        // Delivery failure does not erase the durable terminal cuts or keep
        // qualified release unpublished; post-exit delivery recovery is deferred.
        if delivered.is_err() {
            tracing::warn!("eval public generation upload remains pending");
        }
        // Exit status alone remains neither receipt nor resource release proof.
        Ok(terminal.exit_code)
    })
}

#[cfg(test)]
#[path = "roles_tests.rs"]
mod tests;
