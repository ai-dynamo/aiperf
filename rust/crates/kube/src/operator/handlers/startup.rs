// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator's startup sequence.
//!
//! The port of the Python AIPerf operator's three `@kopf.on.startup()`
//! handlers — `configure`, `claim_watched_namespaces` and `open_runs_index` —
//! plus the ambient services they establish.
//!
//! kopf runs every startup handler to completion before any object handler
//! fires, and retries a handler that raised inside its own `run_activity` loop.
//! This module returns the same guarantee as a value: [`prepare`] either
//! produces an [`OperatorStartup`] with every ambient service resolved and the
//! namespace claim held, or it fails with a classification the caller can act
//! on. Nothing here reconciles anything.
//!
//! # Stage order
//!
//! kopf runs startup handlers in registration order, and the Python operator
//! registers `claim_watched_namespaces` before `open_runs_index`. The
//! claim is therefore written first, and the order is observable: a scoped
//! operator whose results volume is not attached yet still goes dark for the
//! cluster-wide operator, which is the whole point of the claim. Opening the
//! index first would abort startup before any Lease was written and leave the
//! cluster-wide operator reconciling this operator's namespaces.
//!
//! # Failure classification
//!
//! The three startup handlers do not fail alike, and the difference is
//! observable:
//!
//! * A scoped operator with no watch namespaces, and a namespace claimed by
//!   another operator, are **permanent** — retrying cannot fix either, and a
//!   retry loop would leave the operator reporting healthy while reconciling
//!   nothing.
//! * An apiserver failure while claiming is **temporary with a 30 s delay** —
//!   RBAC may not have propagated yet, or the apiserver may be restarting.
//!   Raising permanently there would take the operator down for a transient
//!   condition; raising nothing would let it retry forever invisibly.
//! * Everything else is temporary too, on kopf's `default_backoff` of 60 s,
//!   because it is an ordinary exception in the oracle.
//!
//! A temporary failure is retried **in-process** by `establish`'s pass loop,
//! with the pod staying `Running`, which is what kopf's `run_activity` loop
//! does. Only a permanent failure is returned to the caller.
//!
//! # The native execution binary is not a startup condition
//!
//! Nothing here resolves the native `aiperf` execution binary. Python reaches
//! it only from handler bodies — the native-resource materializer, the job and
//! sweep validators, and the eval materializer and receipts — so an operator
//! image without one still comes up and reconciles JobSets, sweep TTL reaping,
//! cleanup and pod-restart recovery; only the handlers that need to
//! materialize or validate fail, retryably, per object.

use std::{path::PathBuf, rc::Rc, sync::Arc, time::Duration};

use crate::operator::config::{ConfigError, OperatorConfig};
use crate::operator::engine::{
    client::{ClientConfig, KubeLeaseStore},
    clock::EngineClock,
    error::EngineError,
    namespace_claim::{ClaimError, NamespaceClaim, NamespaceClaimConflict},
    runtime::Shutdown,
};
use crate::operator::objects::environment::ManifestEnvironment;
use crate::runs_index::{IndexError, RunsIndex};

use crate::operator::engine::cancellation::CancellationRegistry;

use crate::operator::handlers::context::HandlerContext;

/// How long kopf waits before retrying the claim call's apiserver rejection.
pub const STARTUP_RETRY_DELAY: Duration = Duration::from_secs(30);

/// kopf's `settings.execution.default_backoff`, applied to every ordinary
/// exception a startup handler raises.
pub const DEFAULT_RETRY_DELAY: Duration = Duration::from_secs(60);

/// The runs index file name under the results root.
pub const RUNS_INDEX_FILE: &str = ".aiperf_index.sqlite";

/// A startup failure, classified the way the Python operator classifies it.
#[derive(Debug, thiserror::Error)]
pub enum StartupError {
    /// The operator's environment configuration could not be resolved.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The apiserver client could not be built, or an apiserver call failed.
    #[error(transparent)]
    Engine(#[from] EngineError),
    /// A scoped operator was given no watch namespaces.
    ///
    /// kopf would run it with `--all-namespaces` while `owns()` refuses every
    /// namespace, so it would come up healthy and reconcile nothing.
    #[error("{0}")]
    MisconfiguredScope(String),
    /// Another operator holds a namespace this one was told to claim.
    #[error("{0}")]
    ClaimConflict(String),
    /// The runs index could not be opened.
    #[error(transparent)]
    Index(#[from] IndexError),
    /// The wall clock could not be anchored.
    #[error("could not anchor the operator clock: {0}")]
    Clock(String),
    /// A blocking startup task did not complete.
    #[error("a blocking startup task did not complete: {0}")]
    TaskJoin(String),
}

impl StartupError {
    /// How long to wait before retrying, or `None` when a retry cannot help.
    ///
    /// Two delays are in play, and flattening them is wrong in both directions.
    ///
    /// * The claim call's **apiserver rejection** is kopf's explicit
    ///   `TemporaryError(delay=30)`, because RBAC may not have propagated yet
    ///   or the apiserver may be restarting.
    /// * Everything else that fails is an ordinary exception, and kopf retries
    ///   those with `settings.execution.default_backoff` — 60 s. That
    ///   covers a transport failure while claiming, an unopenable or corrupt
    ///   index, and a crashed background task. Treating them as permanent would
    ///   take the operator down for a transient condition.
    /// * A misconfigured scope, a namespace held by another operator, a bad
    ///   configuration, or a terminal credential-provider refusal is permanent:
    ///   a retry cannot change any of them,
    ///   and a retry loop would leave the operator reporting healthy while
    ///   reconciling nothing.
    #[must_use]
    pub fn retry_delay(&self) -> Option<Duration> {
        match self {
            Self::MisconfiguredScope(_)
            | Self::ClaimConflict(_)
            | Self::Config(_)
            | Self::Engine(EngineError::CredentialProvider(_) | EngineError::Shutdown) => None,
            // The claim call's explicit apiserver rejection.
            Self::Engine(EngineError::Api(_)) => Some(STARTUP_RETRY_DELAY),
            // kopf's default backoff for an ordinary exception.
            Self::Engine(_) | Self::Index(_) | Self::Clock(_) | Self::TaskJoin(_) => {
                Some(DEFAULT_RETRY_DELAY)
            }
        }
    }
}

/// Everything the reconcile loop needs, resolved and held.
pub struct OperatorStartup {
    context: HandlerContext,
    claims: Rc<NamespaceClaim>,
    watched_namespaces: Vec<String>,
    /// The durable sweep-TTL reaper, cancelled and awaited at shutdown.
    retention: tokio::task::JoinHandle<()>,
    provider_failures: crate::operator::engine::client::ProviderFailures,
}

impl OperatorStartup {
    /// Terminal failures from every clone of the operator's guarded client.
    pub(crate) fn provider_failures(&self) -> crate::operator::engine::client::ProviderFailures {
        self.provider_failures.clone()
    }

    /// The ambient services every handler receives.
    #[must_use]
    pub fn context(&self) -> &HandlerContext {
        &self.context
    }

    /// The namespace claim. Its `owns` is the registry's `when=` gate.
    #[must_use]
    pub fn claims(&self) -> &Rc<NamespaceClaim> {
        &self.claims
    }

    /// The namespaces this operator was told to watch.
    ///
    /// Empty means the cluster-wide global operator.
    #[must_use]
    pub fn watched_namespaces(&self) -> &[String] {
        &self.watched_namespaces
    }

    /// Take the sweep-TTL reaper so shutdown can cancel and await it.
    ///
    /// `close_runs_index` cancels and awaits this task before closing the index,
    /// because a retention pass still running against a closed connection is a
    /// use-after-close.
    #[must_use]
    pub fn take_retention(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        Some(std::mem::replace(
            &mut self.retention,
            tokio::task::spawn(async {}),
        ))
    }
}

/// What one run of a startup stage produced.
enum StageOutcome<T> {
    /// The stage completed.
    Done(T),
    /// The stage failed the way kopf retries: after this delay.
    Retry(Duration),
    /// The stage failed the way kopf's `PermanentError` does: no retry helps.
    Permanent(StartupError),
}

/// Run one startup stage once and classify its failure.
///
/// kopf's `execute_handler_once` turns a `TemporaryError` into
/// `Outcome(final=False, delay=...)` and a `PermanentError` into
/// `Outcome(final=True, ...)`; the activity loop
/// re-runs only the handlers that are not yet final. Propagating the error to
/// the role host instead would exit the process, and a CrashLooping pod
/// re-runs the whole of [`prepare`] — index open, PVC scan — on every restart,
/// with a backoff growing toward five minutes, for a condition the oracle
/// rides out in place.
async fn run_stage<T, F, Fut>(label: &'static str, mut stage: F) -> StageOutcome<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, StartupError>>,
{
    match stage().await {
        Ok(value) => StageOutcome::Done(value),
        Err(error) => match error.retry_delay() {
            Some(delay) => {
                tracing::warn!(
                    %error,
                    stage = label,
                    delay_seconds = delay.as_secs_f64(),
                    "startup stage failed; retrying in-process"
                );
                StageOutcome::Retry(delay)
            }
            None => StageOutcome::Permanent(error),
        },
    }
}

/// Reap expired durable sweep epochs once per cleanup interval.
///
/// Waits for the bootstrap first, so a pass never walks a volume the index is
/// still cataloguing. A failed pass logs and retries next cycle rather than
/// ending the task: retention must survive one bad PVC entry.
fn spawn_sweep_results_retention(
    ctx: HandlerContext,
    bootstrap: tokio::task::JoinHandle<()>,
    interval: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::task::spawn_local(async move {
        let _ = bootstrap.await;
        loop {
            if let Err(error) =
                crate::operator::handlers::cleanup::reconcile_sweep_results(&ctx).await
            {
                tracing::error!(%error, "sweep results retention pass failed; retrying next cycle");
            }
            ctx.clock().sleep(interval).await;
        }
    })
}

/// Resolve the operator's environment and establish every ambient service.
///
/// `argv` is the process's argument vector, including `argv[0]`: the watch
/// namespaces are parsed from it with the engine's `--namespace=` /
/// `--all-namespaces` reader, so the role host does not need to re-derive them.
/// The run composition binds provider cancellation before entering this stage
/// and retains `shutdown`'s process-signal owner until cleanup completes.
pub async fn prepare(
    argv: &[String],
    shutdown: &Shutdown,
) -> Result<OperatorStartup, StartupError> {
    let config = Arc::new(OperatorConfig::from_env()?);
    // The oracle constructs `Environment` eagerly at import, so an invalid
    // `AIPERF_COMPRESSION_*` value refuses operator startup rather than
    // silently tuning the progress download to its default.
    aiperf_core::env::validate_compression_settings().map_err(ConfigError::from)?;
    // Do not drop an active provider future on a signal: its captured
    // invocation cancellation reaches the existing kill-and-reap path. Await
    // that cleanup, then give process cancellation precedence over its error.
    let client = ClientConfig::default().build_client().await;
    if shutdown.is_triggered() {
        return Err(EngineError::Shutdown.into());
    }
    let client = client?;
    let clock = EngineClock::real().map_err(|error| StartupError::Clock(error.to_string()))?;
    establish(argv, config, client, clock, shutdown).await
}

/// Establish the ambient services over an already-built client and clock.
///
/// Split out of [`prepare`] so the sequence itself — which stage runs first,
/// which failures are retried in-process, and the fact that no stage resolves
/// the native execution binary — is testable without a cluster.
///
/// The runs index is opened on the blocking pool. It is synchronous SQLite
/// whose writer waits up to five seconds on a busy lock, and startup runs on
/// the engine's single thread.
async fn establish(
    argv: &[String],
    config: Arc<OperatorConfig>,
    client: kube::Client,
    clock: EngineClock,
    shutdown: &Shutdown,
) -> Result<OperatorStartup, StartupError> {
    let (client, mut provider_failures) =
        crate::operator::engine::client::guard_provider_failures(client);
    let results_dir = config.results.dir.clone();

    // `claim_watched_namespaces` is registered before `open_runs_index`, and
    // kopf runs startup handlers in registration order, so the claim is written
    // first.
    let watched_namespaces =
        crate::operator::engine::namespace_claim::watched_namespaces_from_argv(argv);
    let claims = Rc::new(NamespaceClaim::new(
        config.operator_id.clone(),
        config.claim_lease_seconds,
        Rc::new(KubeLeaseStore::new(client.clone())),
        clock.clone(),
    ));

    // kopf's `run_activity` runs every startup handler that has not yet
    // succeeded in one pass, in registration order, then sleeps the
    // shortest outstanding delay and repeats until all have succeeded. A
    // failing claim therefore does not hold back the index open — and, because
    // the volume catalogue and the sweep-TTL reaper are scheduled by
    // `open_runs_index` itself, neither of them waits for the claim either: the
    // operator catalogues the volume and reaps expired sweep epochs while the
    // claim retries, exactly as the Python operator does.
    //
    // A permanent failure is returned to the caller, which is what kopf's
    // `PermanentError` means here: a retry cannot fix it, and a retry loop
    // would leave the operator reporting healthy while reconciling nothing.
    // Python's cleanup runs after a FAILED startup too, so the claim's renewal
    // loop is stopped before returning.
    let cancellation = Rc::new(CancellationRegistry::new(
        usize::try_from(config.client_cache_max_entries).unwrap_or(200),
    ));

    let mut claimed = false;
    // The index, its background bootstrap, the ambient context, and the
    // sweep-TTL reaper come up together the moment the index opens, so a
    // persistently contended claim cannot defer them.
    let mut established: Option<(HandlerContext, tokio::task::JoinHandle<()>)> = None;
    let (context, retention) = loop {
        let fatal = if shutdown.is_triggered() {
            Some(EngineError::Shutdown)
        } else {
            provider_failures.error()
        };
        if let Some(error) = fatal {
            if let Some((_, retention)) = established.take() {
                retention.abort();
                let _ = retention.await;
            }
            claims.stop().await;
            return Err(StartupError::Engine(error));
        }
        let mut delays: Vec<Duration> = Vec::new();
        if !claimed {
            let outcome = tokio::select! {
                biased;
                () = shutdown.wait() => StageOutcome::Permanent(EngineError::Shutdown.into()),
                outcome = run_stage("claim_watched_namespaces", || {
                    claim_namespaces(&claims, &watched_namespaces)
                }) => outcome,
            };
            match outcome {
                StageOutcome::Done(()) => claimed = true,
                StageOutcome::Retry(delay) => delays.push(delay),
                StageOutcome::Permanent(error) => {
                    if let Some((_, retention)) = established.take() {
                        retention.abort();
                        let _ = retention.await;
                    }
                    claims.stop().await;
                    return Err(error);
                }
            }
        }
        if established.is_none() {
            let outcome = tokio::select! {
                biased;
                () = shutdown.wait() => StageOutcome::Permanent(EngineError::Shutdown.into()),
                outcome = run_stage("open_runs_index", || open_runs_index(&results_dir)) => outcome,
            };
            match outcome {
                StageOutcome::Done(opened) => {
                    let index = Arc::new(opened);
                    // Catalogue whatever is already on the volume. The Python
                    // schedules this after `open` and deliberately does NOT
                    // gate readiness on it: a full PVC scan can take a long
                    // time, and the operator must start
                    // reconciling while it runs. Without it a rebuilt or
                    // freshly quarantined database stays empty for every run
                    // already exported.
                    let bootstrap = spawn_index_bootstrap(Arc::clone(&index), results_dir.clone());
                    let context = HandlerContext::new(
                        client.clone(),
                        clock.clone(),
                        Arc::clone(&config),
                        Arc::new(ManifestEnvironment::from_env()),
                        results_dir.clone(),
                        Arc::clone(&index),
                        Rc::clone(&cancellation),
                        // No native execution binary is resolved here; a
                        // handler that needs one resolves it when it runs.
                        None,
                    );
                    // The durable sweep-TTL reaper. It waits for the
                    // bootstrap, then reaps once per cleanup
                    // interval, surviving a bad PVC entry by logging and
                    // retrying next cycle. Without it a finished sweep archive
                    // whose TTL expires after startup is never reaped.
                    let retention = spawn_sweep_results_retention(
                        context.clone(),
                        bootstrap,
                        Duration::from_secs_f64(config.results.cleanup_interval_seconds),
                    );
                    established = Some((context, retention));
                }
                StageOutcome::Retry(delay) => delays.push(delay),
                StageOutcome::Permanent(error) => {
                    if let Some((_, retention)) = established.take() {
                        retention.abort();
                        let _ = retention.await;
                    }
                    claims.stop().await;
                    return Err(error);
                }
            }
        }
        if claimed && let Some(done) = established.take() {
            break done;
        }
        // `State.delay` is the shortest outstanding delay. A stage that has
        // not succeeded always leaves one, so the pass repeats only after it.
        let Some(delay) = delays.into_iter().min() else {
            continue;
        };
        tokio::select! {
            () = clock.sleep(delay) => {}
            _ = provider_failures.wait() => {}
            () = shutdown.wait() => {}
        }
    };

    Ok(OperatorStartup {
        context,
        claims,
        watched_namespaces,
        retention,
        provider_failures,
    })
}

/// Claim every watched namespace, mapping each refusal to its classification.
///
/// Split out so the classification table is testable without a cluster.
async fn claim_namespaces(
    claims: &Rc<NamespaceClaim>,
    watched_namespaces: &[String],
) -> Result<(), StartupError> {
    // A scoped operator with no namespaces is a misconfiguration, not a
    // cluster-wide install: refuse it before touching the apiserver.
    crate::operator::engine::namespace_claim::validate_startup_scope(
        claims.identity(),
        watched_namespaces,
    )
    .map_err(|error| match error {
        ClaimError::MisconfiguredScope(message) => StartupError::MisconfiguredScope(message),
        // The engine error is carried through rather than flattened to a
        // transport string: only an `Api` rejection is kopf's explicit 30 s
        // retry, and a transport failure takes the 60 s default. Collapsing
        // them here would lose the distinction the delay depends on.
        ClaimError::Api(error) => StartupError::Engine(error),
        other => StartupError::Engine(EngineError::Transport(other.to_string())),
    })?;

    claims
        .start(watched_namespaces)
        .await
        .map_err(|error| match error {
            ClaimError::Conflict(NamespaceClaimConflict { .. }) => {
                StartupError::ClaimConflict(error.to_string())
            }
            ClaimError::MisconfiguredScope(message) => StartupError::MisconfiguredScope(message),
            // Carried through, not flattened: the delay depends on whether this
            // is an apiserver rejection or a transport failure.
            ClaimError::Api(error) => StartupError::Engine(error),
        })
}

/// Catalogue the volume's existing runs in the background.
///
/// The task is detached on purpose. Python attaches an exception callback so a
/// crash lands in the operator's log rather than as an unretrieved task
/// exception, and the operator continues without a rebuilt index — the results
/// server mounts its rebuild route with `allow_rebuild=false`, so only a fresh
/// bootstrap in this writer process can rebuild it. That is why the log line
/// names restarting the pod as the remedy.
fn spawn_index_bootstrap(index: Arc<RunsIndex>, base: PathBuf) -> tokio::task::JoinHandle<()> {
    tokio::task::spawn_blocking(move || match index.bootstrap(&base, false) {
        Ok(stats) => tracing::info!(
            runs = stats.runs_indexed,
            sweep_variations = stats.sweep_variations_indexed,
            duration_seconds = stats.duration_seconds,
            "runs index bootstrap complete"
        ),
        Err(error) => tracing::error!(
            %error,
            "runs index bootstrap failed; the operator continues without a rebuilt \
             index — restart the operator pod to re-run it"
        ),
    })
}

/// Open the runs index, quarantining a corrupt file first.
///
/// `open()` runs the schema script, which raises on a corrupt file and would
/// crash startup, so the integrity probe has to happen first. The probe opens
/// its own throwaway connection and never raises, which is what makes it safe
/// to call here. A corrupt database is renamed aside for forensics and its
/// `-wal`/`-shm` sidecars are removed with it: a stale WAL replayed against a
/// fresh database re-corrupts it.
async fn open_runs_index(results_dir: &std::path::Path) -> Result<RunsIndex, StartupError> {
    let base = results_dir.to_owned();
    tokio::task::spawn_blocking(move || -> Result<RunsIndex, StartupError> {
        let path = base.join(RUNS_INDEX_FILE);
        if path.exists() && !crate::runs_index::integrity_check(&path) {
            tracing::warn!(
                path = %path.display(),
                "runs index is corrupt; renaming it aside and rebuilding"
            );
            let _quarantined = crate::runs_index::recover_corrupt_database(&path)?;
        }
        Ok(RunsIndex::open(&path)?)
    })
    .await
    .map_err(|error| StartupError::TaskJoin(error.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::engine::error::ApiRejection;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    /// An invalid `AIPERF_COMPRESSION_ZSTD_LEVEL` refuses operator startup, the
    /// way the oracle's eager `Environment` construction does.
    #[tokio::test]
    async fn prepare_refuses_an_invalid_compression_zstd_level() {
        if crate::operator::handlers::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prepare_refuses_an_invalid_compression_zstd_level"
            ),
            &[("AIPERF_COMPRESSION_ZSTD_LEVEL", Some("0"))],
        ) {
            return;
        }
        let error = match prepare(&["aiperf".to_owned()], &Shutdown::default()).await {
            Err(error) => error,
            Ok(_) => panic!("an out-of-range zstd level must refuse startup"),
        };
        assert!(
            matches!(
                &error,
                StartupError::Config(ConfigError::OutOfRange { name, .. })
                    if *name == "AIPERF_COMPRESSION_ZSTD_LEVEL"
            ),
            "an out-of-range zstd level must be a config refusal: {error:?}"
        );
        assert_eq!(error.retry_delay(), None, "a bad config is permanent");
    }

    /// An invalid `AIPERF_COMPRESSION_CHUNK_SIZE` refuses operator startup even
    /// though the native download does not consume the value: the oracle's
    /// refusal contract is preserved rather than silently dropped.
    #[tokio::test]
    async fn prepare_refuses_an_invalid_compression_chunk_size() {
        if crate::operator::handlers::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prepare_refuses_an_invalid_compression_chunk_size"
            ),
            &[("AIPERF_COMPRESSION_CHUNK_SIZE", Some("512"))],
        ) {
            return;
        }
        let error = match prepare(&["aiperf".to_owned()], &Shutdown::default()).await {
            Err(error) => error,
            Ok(_) => panic!("an out-of-range chunk size must refuse startup"),
        };
        assert!(
            matches!(
                &error,
                StartupError::Config(ConfigError::OutOfRange { name, .. })
                    if *name == "AIPERF_COMPRESSION_CHUNK_SIZE"
            ),
            "an out-of-range chunk size must be a config refusal: {error:?}"
        );
        assert_eq!(error.retry_delay(), None, "a bad config is permanent");
    }

    #[test]
    fn the_retry_delay_distinguishes_an_api_rejection_from_everything_else() {
        // The claim call's apiserver rejection is kopf's explicit 30 s.
        assert_eq!(
            StartupError::Engine(EngineError::Api(ApiRejection {
                code: 403,
                reason: "Forbidden".to_owned(),
            }))
            .retry_delay(),
            Some(STARTUP_RETRY_DELAY)
        );
        assert_eq!(
            StartupError::Engine(EngineError::CredentialProvider("refused".to_owned()))
                .retry_delay(),
            None,
            "a terminal provider refusal must not re-run the startup claim"
        );
        // Other framework failures take kopf's 60 s
        // `default_backoff`. Flattening these to permanent would take the
        // operator down for a transient condition.
        assert_eq!(
            StartupError::Engine(EngineError::Transport("boom".to_owned())).retry_delay(),
            Some(DEFAULT_RETRY_DELAY),
            "a transport failure while claiming is not an apiserver rejection"
        );
        assert_eq!(
            StartupError::TaskJoin("crashed".to_owned()).retry_delay(),
            Some(DEFAULT_RETRY_DELAY),
            "a crashed background task is an ordinary exception"
        );
        assert_eq!(
            StartupError::MisconfiguredScope("scoped with no namespaces".to_owned()).retry_delay(),
            None,
            "a retry cannot give a scoped operator namespaces"
        );
        assert_eq!(
            StartupError::ClaimConflict("held by another operator".to_owned()).retry_delay(),
            None,
            "a retry cannot take a namespace another operator holds"
        );
        assert_eq!(
            StartupError::Config(ConfigError::OutOfRange {
                name: "AIPERF_OPERATOR_MONITOR_INTERVAL",
                constraint: "0 < value <= 3600",
            })
            .retry_delay(),
            None,
            "a retry cannot fix a bad configuration"
        );
    }

    /// A temporary startup failure must be classified for an in-process retry,
    /// not returned to the role host to exit on.
    ///
    /// This is the `create_leases`-returns-403-before-RBAC-propagates case:
    /// kopf retries it 30 s later with the pod staying `Running`, and the
    /// operator acquires the Lease when the RoleBinding lands.
    #[tokio::test]
    async fn a_temporary_stage_failure_is_classified_for_retry() {
        let outcome = run_stage("claim_watched_namespaces", || async {
            Err::<(), _>(StartupError::Engine(EngineError::Api(ApiRejection {
                code: 403,
                reason: "Forbidden".to_owned(),
            })))
        })
        .await;
        assert!(
            matches!(outcome, StageOutcome::Retry(delay) if delay == STARTUP_RETRY_DELAY),
            "an apiserver rejection is kopf's explicit 30 s TemporaryError"
        );

        let outcome = run_stage("claim_watched_namespaces", || async {
            Err::<(), _>(StartupError::Engine(EngineError::Transport(
                "apiserver unreachable".to_owned(),
            )))
        })
        .await;
        assert!(
            matches!(outcome, StageOutcome::Retry(delay) if delay == DEFAULT_RETRY_DELAY),
            "an ordinary exception takes kopf's 60 s default backoff"
        );

        let outcome = run_stage("claim_watched_namespaces", || async {
            Err::<(), _>(StartupError::MisconfiguredScope(
                "scoped with no namespaces".to_owned(),
            ))
        })
        .await;
        assert!(
            matches!(outcome, StageOutcome::Permanent(_)),
            "a retry cannot give a scoped operator namespaces"
        );
    }

    /// A temporary claim failure must be retried in-process, and must not hold
    /// back the index open.
    ///
    /// kopf's startup activity runs every not-yet-succeeded handler in one pass,
    /// so `open_runs_index` runs in the same pass as a failing
    /// `claim_watched_namespaces` — before
    /// the 30 s retry sleep, not after it. Returning the claim error instead
    /// makes the pod CrashLoop and re-run the whole of `prepare` on every
    /// restart; blocking the index open behind the retry defers the volume
    /// catalogue and the sweep-TTL reaper for as long as the claim is
    /// unresolved.
    #[tokio::test(flavor = "current_thread")]
    async fn a_temporary_claim_failure_is_retried_without_holding_back_the_index_open() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let results = tempfile::tempdir().expect("tempdir");
        let index_path = results.path().join(RUNS_INDEX_FILE);
        // The first Lease create is rejected the way an unpropagated
        // RoleBinding rejects it; the one-shot reply is consumed, so the retry
        // is admitted.
        fake.reply(
            Some("POST"),
            Some("/apis/coordination.k8s.io/v1/namespaces/team-a/leases"),
            403,
            json!({
                "apiVersion": "v1",
                "kind": "Status",
                "status": "Failure",
                "message": "leases is forbidden",
                "reason": "Forbidden",
                "code": 403,
            }),
        );

        let config = Arc::new(
            OperatorConfig::from_map(&BTreeMap::from([
                ("AIPERF_OPERATOR_ID".to_owned(), "team-a".to_owned()),
                (
                    "AIPERF_RESULTS_DIR".to_owned(),
                    results.path().display().to_string(),
                ),
            ]))
            .expect("config parses"),
        );
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 1_700_000_000_000_000_000).expect("anchor");
        let argv: Vec<String> = ["aiperf", "--kube-operator", "--namespace=team-a"]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect();

        // Records the virtual time at which the runs index first appeared, then
        // takes the claim's retry sleep on the virtual clock instead of 30 real
        // seconds. It advances exactly once, so the final virtual time is the
        // retry deadline and nothing else.
        let index_appeared_at = Arc::new(Mutex::new(None));
        let started = tokio::task::LocalSet::new()
            .run_until(async {
                let index_path = index_path.clone();
                let recorded = Arc::clone(&index_appeared_at);
                let sim = Rc::clone(&sim);
                tokio::task::spawn_local(async move {
                    while !index_path.exists() {
                        tokio::task::yield_now().await;
                    }
                    *recorded.lock().expect("recorded lock") = Some(sim.now_ns());
                    loop {
                        if let Some(next) = sim.next_event_time() {
                            sim.advance_to(next);
                            break;
                        }
                        tokio::task::yield_now().await;
                    }
                });
                establish(
                    &argv,
                    Arc::clone(&config),
                    fake.client(),
                    clock,
                    &Shutdown::default(),
                )
                .await
            })
            .await;

        let mut started = started.expect("a temporary claim failure is retried, not returned");
        let _ = started.take_retention();
        assert_eq!(
            *index_appeared_at.lock().expect("recorded lock"),
            Some(0),
            "the index opens in the same pass as the failing claim, before the retry sleep"
        );
        assert_eq!(
            sim.now_ns(),
            i64::try_from(STARTUP_RETRY_DELAY.as_nanos()).expect("30 s fits i64"),
            "the claim retried once, on kopf's 30 s TemporaryError delay"
        );
        let claims: Vec<_> = fake
            .requests()
            .into_iter()
            .filter(|request| request.method == "POST" && request.path.contains("/leases"))
            .collect();
        assert_eq!(claims.len(), 2, "the claim was attempted twice");
    }

    /// A claim that never succeeds must not defer the volume catalogue.
    ///
    /// The Python schedules the bootstrap and the sweep-TTL reaper from
    /// `open_runs_index` itself, so neither waits for the
    /// claim. Here the claim is refused on every attempt, which parks the pass
    /// loop on its retry sleep; the bootstrap must still have run, because it
    /// is spawned the moment the index opens.
    #[tokio::test(flavor = "current_thread")]
    async fn a_contended_claim_does_not_defer_the_index_bootstrap() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let results = tempfile::tempdir().expect("tempdir");
        // Every claim is refused the way an unpropagated RoleBinding refuses
        // it, so the claim stage never succeeds.
        fake.reply_persistent(
            Some("POST"),
            Some("/apis/coordination.k8s.io/v1/namespaces/team-a/leases"),
            403,
            json!({
                "apiVersion": "v1",
                "kind": "Status",
                "status": "Failure",
                "message": "leases is forbidden",
                "reason": "Forbidden",
                "code": 403,
            }),
        );

        let config = Arc::new(
            OperatorConfig::from_map(&BTreeMap::from([
                ("AIPERF_OPERATOR_ID".to_owned(), "team-a".to_owned()),
                (
                    "AIPERF_RESULTS_DIR".to_owned(),
                    results.path().display().to_string(),
                ),
            ]))
            .expect("config parses"),
        );
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 1_700_000_000_000_000_000).expect("anchor");
        let argv: Vec<String> = ["aiperf", "--kube-operator", "--namespace=team-a"]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect();
        let client = fake.client();

        // `bootstrap` stamps the catalogue-complete marker on the results
        // volume, which is the observable proof that the volume was scanned.
        tokio::task::LocalSet::new()
            .run_until(async {
                let shutdown = Shutdown::default();
                let stopping = shutdown.clone();
                let establishing = tokio::task::spawn_local(async move {
                    establish(&argv, config, client, clock, &stopping).await
                });
                while !crate::runs_index::catalog_is_complete(results.path()) {
                    assert!(!establishing.is_finished(), "claim must remain retryable");
                    tokio::task::yield_now().await;
                }
                // Cancellation must unwind the live claim/retention owners,
                // rather than aborting and dropping the startup future.
                shutdown.trigger();
                assert!(matches!(
                    establishing.await.expect("startup task"),
                    Err(StartupError::Engine(EngineError::Shutdown))
                ));
            })
            .await;
    }

    /// A permanent failure is returned to the caller after one attempt.
    ///
    /// A scoped operator with no watch namespaces is the case kopf raises
    /// `PermanentError` for: a retry cannot give it namespaces, and a retry
    /// loop would leave the operator reporting healthy while reconciling
    /// nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn a_permanent_startup_failure_is_returned_without_retrying() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let results = tempfile::tempdir().expect("tempdir");
        let index_path = results.path().join(RUNS_INDEX_FILE);
        let config = Arc::new(
            OperatorConfig::from_map(&BTreeMap::from([
                ("AIPERF_OPERATOR_ID".to_owned(), "team-a".to_owned()),
                (
                    "AIPERF_RESULTS_DIR".to_owned(),
                    results.path().display().to_string(),
                ),
            ]))
            .expect("config parses"),
        );
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 1_700_000_000_000_000_000).expect("anchor");
        // Scoped identity, no `--namespace`: the misconfiguration Python
        // refuses before touching the apiserver.
        let argv: Vec<String> = ["aiperf", "--kube-operator"]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect();

        let outcome = tokio::task::LocalSet::new()
            .run_until(establish(
                &argv,
                config,
                fake.client(),
                clock,
                &Shutdown::default(),
            ))
            .await;

        assert!(
            matches!(outcome, Err(StartupError::MisconfiguredScope(_))),
            "a permanent failure is returned rather than retried"
        );
        assert!(!sim.has_sleepers(), "no retry was scheduled");
        assert!(
            fake.requests().is_empty(),
            "a misconfigured scope is refused before touching the apiserver"
        );
        assert!(
            !index_path.exists(),
            "the sequence stops at the permanent failure"
        );
    }

    /// The startup sequence must come up with no resolvable native execution
    /// binary, and must claim its namespaces before it opens the runs index.
    #[tokio::test(flavor = "current_thread")]
    async fn the_startup_sequence_claims_first_and_never_resolves_the_native_binary() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let results = tempfile::tempdir().expect("tempdir");
        let index_path = results.path().join(RUNS_INDEX_FILE);

        // Whether the runs index existed at the moment the claim's Lease was
        // written. `open_runs_index` creates the file, so this is the
        // observable form of "the claim runs first".
        let index_existed_at_claim = Arc::new(Mutex::new(Vec::new()));
        {
            let index_path = index_path.clone();
            let observed = Arc::clone(&index_existed_at_claim);
            fake.observe(move |request| {
                if request.method == "POST" && request.path.contains("/leases") {
                    observed
                        .lock()
                        .expect("observed lock")
                        .push(index_path.exists());
                }
            });
        }

        let config = Arc::new(
            OperatorConfig::from_map(&BTreeMap::from([
                ("AIPERF_OPERATOR_ID".to_owned(), "team-a".to_owned()),
                (
                    "AIPERF_RESULTS_DIR".to_owned(),
                    results.path().display().to_string(),
                ),
            ]))
            .expect("config parses"),
        );
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 1_700_000_000_000_000_000).expect("anchor");
        let argv: Vec<String> = ["aiperf", "--kube-operator", "--namespace=team-a"]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect();

        // The operator image with no `aiperf` on PATH and no `AIPERF_EXEC_BIN`
        // — the image the Python operator comes up in and reconciles from.
        let previous = std::env::var_os("AIPERF_EXEC_BIN");
        // SAFETY: this test owns the variable for its duration and restores it,
        // and no other test in this binary resolves an implicit binary.
        unsafe { std::env::set_var("AIPERF_EXEC_BIN", "/nonexistent/aiperf") };
        let started = tokio::task::LocalSet::new()
            .run_until(establish(
                &argv,
                Arc::clone(&config),
                fake.client(),
                clock,
                &Shutdown::default(),
            ))
            .await;
        let observed = started.map(|mut started| {
            let resolution = started.context().native_binary();
            let watched = started.watched_namespaces().to_vec();
            let _ = started.take_retention();
            (resolution, watched)
        });
        unsafe {
            match previous {
                Some(value) => std::env::set_var("AIPERF_EXEC_BIN", value),
                None => std::env::remove_var("AIPERF_EXEC_BIN"),
            }
        }

        let (resolution, watched) = observed.expect(
            "a missing native binary is not a startup condition: the operator comes up and \
             reconciles everything, and only the handlers that need the binary fail",
        );
        // The override is unresolvable in this process, so the failure below is
        // real rather than a host PATH that happened to carry an `aiperf`.
        let error =
            resolution.expect_err("an unresolvable override must be reported, not swallowed");
        assert!(
            error.message().contains("AIPERF_EXEC_BIN"),
            "the refusal names the tier that failed: {}",
            error.message()
        );

        assert_eq!(
            *index_existed_at_claim.lock().expect("observed lock"),
            vec![false],
            "the namespace claim is written before the runs index is opened"
        );
        assert!(index_path.exists(), "the index is opened after the claim");
        assert_eq!(watched, ["team-a"]);
    }

    #[tokio::test]
    async fn opening_a_fresh_index_creates_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let index = open_runs_index(dir.path()).await.expect("open");
        assert!(dir.path().join(RUNS_INDEX_FILE).exists());
        drop(index);
    }

    #[tokio::test]
    async fn a_corrupt_index_is_quarantined_and_rebuilt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(RUNS_INDEX_FILE);
        std::fs::write(&path, b"this is not a sqlite database").expect("write");
        // A stale WAL alongside the corrupt file must go with it.
        std::fs::write(dir.path().join(format!("{RUNS_INDEX_FILE}-wal")), b"stale").expect("write");

        let index = open_runs_index(dir.path()).await.expect("open");
        assert!(
            crate::runs_index::integrity_check(&path),
            "the rebuilt index is a usable database"
        );
        // The stale WAL must be gone. It cannot be asserted as "the file does
        // not exist": `open()` puts the fresh database in WAL mode, which
        // creates a `-wal` of its own. What matters is that the bytes this test
        // planted are not the ones a fresh database would replay.
        let wal = dir.path().join(format!("{RUNS_INDEX_FILE}-wal"));
        if let Ok(contents) = std::fs::read(&wal) {
            assert_ne!(
                contents, b"stale",
                "the stale WAL was removed rather than replayed against the fresh database"
            );
        }
        let quarantined = std::fs::read_dir(dir.path())
            .expect("read_dir")
            .filter_map(Result::ok)
            .any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&format!("{RUNS_INDEX_FILE}.broken-"))
            });
        assert!(quarantined, "the corrupt database is kept for forensics");
        drop(index);
    }
}
