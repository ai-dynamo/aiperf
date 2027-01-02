// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator's runtime entry point.
//!
//! [`run_operator`] is what the `--kube-operator` native role calls. It
//! establishes the ambient services, registers every handler, runs the
//! reconcile loop until shutdown, and then cleans up — which is the whole of
//! the Python AIPerf operator's entry point minus the handler bodies.
//!
//! # Single-threaded by construction
//!
//! The engine is a `tokio::task::LocalSet`, matching kopf's single asyncio
//! loop: handlers must tolerate cooperative interleaving across objects exactly
//! as they would under kopf. [`run_operator`] therefore has to be driven inside
//! a `LocalSet`, and it says so rather than silently spawning one — the role
//! host owns the runtime, and a second runtime here would put the informers on
//! a different thread from the handlers they feed.
//!
//! # Shutdown and cleanup
//!
//! kopf's `@kopf.on.cleanup()` has no registry hook here, and does not need
//! one: the engine's `run` completes when shutdown fires, so the cleanup that
//! `close_runs_index` does in Python runs after the loop returns. It must
//! tolerate a startup that failed before the claim was established, because
//! Python's cleanup runs in that case too.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use crate::operator::engine::{
    client::{KubeEventApi, KubeResourceApi},
    error::EngineError,
    events::{PostingSettings, spawn_poster},
    namespace_claim::NamespaceOwnershipStatus,
    namespace_pattern,
    reconcile::ReconcileSettings,
    registry::{HandlerRegistry, ResourceSelector},
    runtime::{OperatorEngine, ResourceBinding, Shutdown, TopologyKey},
    watch::KubeEventSource,
};

use crate::operator::handlers::{registration, startup::StartupError};
use crate::operator::http::admission::NamespaceOwnershipGate;

/// Why the operator could not run.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// Process cancellation could not be registered before provider execution.
    #[error("cannot watch operator shutdown signals: {0}")]
    Signal(#[source] std::io::Error),
    /// Startup failed before the reconcile loop began.
    #[error(transparent)]
    Startup(#[from] StartupError),
    /// The reconcile loop failed.
    #[error(transparent)]
    Engine(#[from] EngineError),
    /// The requested Prometheus listener could not be started.
    #[error("{0}")]
    Metrics(String),
    /// The requested liveness probe endpoint could not be served.
    ///
    /// kopf runs the health reporter as a guarded root task: a failed bind
    /// raises out of `site.start()` and `run_tasks` cancels the other root
    /// tasks and re-raises. The process must not come up
    /// reconciling with no liveness endpoint — it would keep creating
    /// workloads while observably unhealthy until Kubernetes restarted it
    /// on probe failures.
    #[error("{0}")]
    Probe(String),
    /// A cluster observer (the namespace or CRD watch) failed after
    /// startup.
    ///
    /// kopf runs both observers as guarded root tasks; any failure in one
    /// takes the whole operator down — the process must exit rather than
    /// keep reconciling a frozen topology.
    #[error("cluster observation failed: {0}")]
    Observation(String),
    /// The admission webhook was requested but cannot be served.
    ///
    /// Python raises `kopf.PermanentError` for the same conditions; the
    /// process must not come up half-configured and let the chart's
    /// `failurePolicy` decide what a missing webhook means.
    #[error("{0}")]
    Admission(String),
}

/// Establish the ambient services, register every handler, and reconcile until
/// shutdown.
///
/// `argv` is the process's argument vector, including `argv[0]`; the watch
/// namespaces come from it.
///
/// Must be driven inside a `tokio::task::LocalSet`. Returns the process exit
/// code.
pub async fn run_operator(argv: &[String]) -> Result<i32, RunError> {
    // Register synchronously before a provider can poll Tokio's Ctrl-C handler.
    // That handler permanently replaces the OS default, even after its future
    // finishes, so the operator must retain its own listener through cleanup.
    let signals = start_signal_watch()?;
    let result = crate::client::with_provider_cancellation(
        signals.cancellation.subscribe(),
        run_until_shutdown(argv, &signals.shutdown),
    )
    .await;
    signals.stop().await;
    match result {
        Err(RunError::Startup(StartupError::Engine(EngineError::Shutdown)))
        | Err(RunError::Engine(EngineError::Shutdown)) => Ok(0),
        other => other,
    }
}

async fn run_until_shutdown(argv: &[String], shutdown: &Shutdown) -> Result<i32, RunError> {
    let mut startup = crate::operator::handlers::startup::prepare(argv, shutdown).await?;
    let mut provider_failures = startup.provider_failures();
    let ctx = startup.context().clone();
    let claims = Rc::clone(startup.claims());
    let retention = startup.take_retention();

    if shutdown.is_triggered() {
        shutdown_cleanup(&claims, retention).await;
        return Ok(0);
    }
    install_progress_client_cache(&ctx);

    let readiness_engine = Rc::new(std::cell::RefCell::new(
        std::rc::Weak::<OperatorEngine>::new(),
    ));
    let readiness: Rc<dyn Fn() -> bool> = {
        let engine = readiness_engine.clone();
        let claims = claims.clone();
        Rc::new(move || {
            claims.is_ready()
                && engine
                    .borrow()
                    .upgrade()
                    .is_some_and(|engine| engine.is_ready())
        })
    };
    // Liveness must listen before discovery's in-process retry loops. The
    // late-bound readiness remains false until a live engine has listed.
    if let Err(error) = start_servers(argv, &ctx, &claims, readiness) {
        shutdown_cleanup(&claims, retention).await;
        return Err(error);
    }

    // Build and populate the registry before constructing the engine, because
    // the engine takes ownership of it.
    let mut registry = HandlerRegistry::new();
    registration::register_all(&mut registry, &ctx, &claims);

    // One binding per resource the operator reconciles. Every custom resource
    // carries a status subresource; the watched JobSets and Pods do not, and
    // the operator never patches them anyway.
    let watched = [
        (ResourceSelector::aiperf_jobs(), true),
        (ResourceSelector::aiperf_sweeps(), true),
        (ResourceSelector::aiperf_evals(), true),
        (ResourceSelector::jobsets(), false),
        (ResourceSelector::pods(), false),
    ];

    let watched_namespaces = startup.watched_namespaces();
    let scopes = match tokio::select! {
        result = crate::operator::engine::client::with_observation_retries(
            ctx.client(),
            ctx.clock(),
            |client| async move { watch_scopes(&client, watched_namespaces).await },
        ) => result,
        error = provider_failures.wait() => Err(RunError::Observation(error.to_string())),
        () = shutdown.wait() => Err(RunError::Engine(EngineError::Shutdown)),
    } {
        Ok(scopes) => scopes,
        Err(error) => {
            // Same as a server-start failure above: the claim is held and
            // its renewal is running, so release both before returning.
            shutdown_cleanup(&claims, retention).await;
            return Err(error);
        }
    };
    let watched_selectors: Vec<ResourceSelector> = watched
        .iter()
        .map(|(selector, _)| selector.clone())
        .collect();
    let selectors = &watched_selectors;
    let served = match tokio::select! {
        result = crate::operator::engine::client::with_observation_retries(
            ctx.client(),
            ctx.clock(),
            |client| async move { served_selectors(&client, selectors).await },
        ) => result,
        error = provider_failures.wait() => Err(RunError::Observation(error.to_string())),
        () = shutdown.wait() => Err(RunError::Engine(EngineError::Shutdown)),
    } {
        Ok(selectors) => selectors,
        Err(error) => {
            // Same as the scope-resolution failure above: the claim is held
            // and its renewal is running, so release both before returning.
            shutdown_cleanup(&claims, retention).await;
            return Err(error);
        }
    };
    // No posting task is spawned until fallible startup observation has
    // completed, so an early credential refusal leaves no detached poster.
    let clock = ctx.clock().clone();
    let poster = spawn_poster(
        Rc::new(KubeEventApi::new(ctx.client().clone())),
        PostingSettings::default(),
        clock.clone(),
    );
    let mut engine = OperatorEngine::new(registry, ReconcileSettings::default(), clock, poster);
    let sources = build_sources(ctx.client(), &served, &scopes);
    for (selector, status_subresource) in &watched {
        let api: Rc<dyn crate::operator::engine::reconcile::ResourceApi> =
            Rc::new(KubeResourceApi::new(ctx.client().clone(), selector));
        engine.bind(ResourceBinding {
            selector: selector.clone(),
            api,
            status_subresource: *status_subresource,
        });
    }

    let engine = engine.shared();
    *readiness_engine.borrow_mut() = Rc::downgrade(&engine);

    // kopf's observers keep the watch topology LIVE after startup (wired into
    // the engine's informer matrix as `TopologyChange`s): a namespace created
    // later that matches a `--namespace` pattern, or a CRD installed later,
    // starts reconciling without an operator restart; a deleted namespace or
    // removed CRD stops. An observer failure takes the operator down, as a
    // kopf root-task failure does.
    let (topology_tx, topology_rx) = tokio::sync::mpsc::unbounded_channel();
    let fatal: Rc<std::cell::RefCell<Option<RunError>>> = Rc::new(std::cell::RefCell::new(None));
    let observers = crate::operator::handlers::observation::spawn_observers(
        crate::operator::handlers::observation::ObservationSpec {
            client: ctx.client().clone(),
            watched_namespaces: startup.watched_namespaces().to_vec(),
            scopes,
            watched: watched_selectors,
            served,
            clock: ctx.clock().clone(),
        },
        topology_tx,
        engine.shutdown(),
        Rc::clone(&fatal),
    );

    // The claim is already held: `startup::prepare` acquired it and its renewal
    // loop is running. Starting it again here would acquire twice and leave a
    // second renewal task that `stop` would not reach.
    let engine_shutdown = engine.shutdown();
    let run =
        provider_failures.supervise(&engine_shutdown, engine.clone().run(sources, topology_rx));
    tokio::pin!(run);
    let engine_result = tokio::select! {
        result = &mut run => result,
        () = shutdown.wait() => {
            engine_shutdown.trigger();
            run.await
        }
    };

    // The observers park until shutdown; the run's end is their end.
    for task in observers {
        task.abort();
    }
    shutdown_cleanup(&claims, retention).await;
    if let Some(error) = fatal.borrow_mut().take() {
        return Err(error);
    }
    engine_result.map_err(|error| RunError::Observation(error.to_string()))?;
    Ok(0)
}

/// Install the operator→controller progress-client cache on the engine's
/// thread (`fetch_client.rs`'s module docs: the startup seam that binds
/// `operator::http` into the handlers without a dependency edge).
///
/// `fetch_clients()` is thread-local and `block_on_operator` drives this
/// future on the engine's own `LocalSet`, so installing here reaches every
/// handler. Without it the completion fetch, the monitor's
/// sidecar/terminated-controller recovery, and every `close_progress_client`
/// silently no-op in production. The close hook is the pod-restart dedup
/// eviction; the cancellation registry coupling prunes only *unarmed* flags,
/// matching `_close_unlocked`.
fn install_progress_client_cache(ctx: &crate::operator::handlers::context::HandlerContext) {
    let cache = crate::operator::http::client_cache::ClientCache::new(
        ctx.clock().clone(),
        ctx.config(),
        ctx.manifest(),
    )
    .with_cancellation(ctx.cancellation_handle())
    .with_on_close(Rc::new(|key| {
        crate::operator::handlers::pod_restarts::clear_pod_restart_warnings_for(key);
    }));
    crate::operator::engine::fetch_client::install_fetch_clients(Rc::new(cache));
}

/// One signal owner from provider preparation through operator cleanup.
/// Dropping an invocation cancels its captured providers and aborts its listener;
/// the ordinary exit path also awaits that listener's termination.
struct SignalWatch {
    shutdown: Shutdown,
    cancellation: tokio::sync::watch::Sender<bool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl SignalWatch {
    async fn stop(mut self) {
        let _ = self.cancellation.send_replace(true);
        if let Some(task) = self.task.take() {
            task.abort();
            let _ = task.await;
        }
    }
}

impl Drop for SignalWatch {
    fn drop(&mut self) {
        let _ = self.cancellation.send_replace(true);
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

#[cfg(any(unix, windows))]
fn start_signal_watch() -> Result<SignalWatch, RunError> {
    let shutdown = Shutdown::default();
    let (cancellation, _) = tokio::sync::watch::channel(false);
    let stop = shutdown.clone();
    let cancel = cancellation.clone();
    #[cfg(unix)]
    let task = {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate()).map_err(RunError::Signal)?;
        let mut interrupt = signal(SignalKind::interrupt()).map_err(RunError::Signal)?;
        tokio::task::spawn_local(async move {
            loop {
                let received = tokio::select! {
                    received = terminate.recv() => received,
                    received = interrupt.recv() => received,
                };
                let _ = cancel.send_replace(true);
                stop.trigger();
                if received.is_none() {
                    return;
                }
            }
        })
    };
    #[cfg(windows)]
    let task = {
        // Providers also register Ctrl-C on Windows. Keep a console listener
        // after provider completion; Windows still has no Unix SIGTERM.
        let mut interrupt = tokio::signal::windows::ctrl_c().map_err(RunError::Signal)?;
        tokio::task::spawn_local(async move {
            loop {
                let received = interrupt.recv().await;
                let _ = cancel.send_replace(true);
                stop.trigger();
                if received.is_none() {
                    return;
                }
            }
        })
    };
    Ok(SignalWatch {
        shutdown,
        cancellation,
        task: Some(task),
    })
}

#[cfg(not(any(unix, windows)))]
fn start_signal_watch() -> Result<SignalWatch, RunError> {
    Err(RunError::Signal(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "operator process signals are unavailable on this platform",
    )))
}

/// Start the liveness, metrics and (when enabled) admission servers.
///
/// Each is optional on its own terms: kopf only serves the probe endpoint when
/// `--liveness` was passed, `AIPERF_METRICS_PORT=0` disables the metrics
/// server, and `AIPERF_ADMISSION_WEBHOOK_ENABLED` gates the webhook. A
/// requested-but-unservable server is a hard error rather than a warning: the
/// probe endpoint because kopf's health reporter is a guarded root task whose
/// failure takes the operator down, the webhook because
/// the process must not admit objects with no validation behind the chart's
/// `ValidatingWebhookConfiguration`.
fn start_servers(
    argv: &[String],
    ctx: &crate::operator::handlers::context::HandlerContext,
    claims: &Rc<crate::operator::engine::namespace_claim::NamespaceClaim>,
    readiness: Rc<dyn Fn() -> bool>,
) -> Result<(), RunError> {
    if let Some((host, port, path)) = liveness_target(argv) {
        crate::operator::http::probe::start_probe_server(
            ctx.clock().clone(),
            ctx.manifest().clone(),
            &host,
            port,
            &path,
            readiness,
        )
        .map_err(|error| {
            RunError::Probe(format!(
                "probe server failed to bind {host}:{port}: {error}"
            ))
        })?;
    }

    // The handle is dropped deliberately: the server lives for the process,
    // and nothing joins it at shutdown because the runtime teardown is the
    // join.
    let _ = crate::operator::http::metrics::start_metrics_server(
        ctx.config().metrics_port,
        ctx.clock().clone(),
    )
    .map_err(|error| {
        RunError::Metrics(format!(
            "metrics server failed to bind :{}: {error}",
            ctx.config().metrics_port
        ))
    })?;

    let admission = &ctx.config().admission;
    if admission.enabled {
        let validator = Rc::new(crate::operator::http::admission::NativeRoleValidator::new(
            ctx.clock().clone(),
            // Resolved per admission request, as the Python webhook does: a
            // missing binary must not stop the operator from serving, and the
            // request it fails is answered as an infrastructure error.
            None,
        ));
        let owns: NamespaceOwnershipGate = {
            let claims = Rc::clone(claims);
            Rc::new(
                move |namespace: &str| -> Pin<Box<dyn Future<Output = NamespaceOwnershipStatus>>> {
                    let claims = Rc::clone(&claims);
                    let namespace = namespace.to_owned();
                    Box::pin(async move { claims.resolve_ownership_status(&namespace).await })
                },
            )
        };
        crate::operator::http::admission::start_admission_server(
            admission,
            validator,
            owns,
            ctx.clock().clone(),
        )
        .map_err(|error| RunError::Admission(error.0))?;
    }
    Ok(())
}

/// kopf's `-L/--liveness=<url>` endpoint, as `(host, port, path)`.
///
/// kopf accepts `http://host:port/path` and defaults the path to `/healthz`
/// when the URL carries none. Only the forms the chart emits are accepted; an
/// unparseable value is ignored rather than guessed at, matching kopf's own
/// "no liveness server unless asked" default.
fn liveness_target(argv: &[String]) -> Option<(String, u16, String)> {
    let value = argv
        .iter()
        .find_map(|arg| arg.strip_prefix("--liveness="))
        .or_else(|| {
            let mut iter = argv.iter();
            iter.find(|arg| *arg == "--liveness" || *arg == "-L")
                .and_then(|_| iter.next())
                .map(String::as_str)
        })?;
    let rest = value.strip_prefix("http://")?;
    let (authority, path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, "/healthz".to_owned()),
    };
    let (host, port) = authority.rsplit_once(':')?;
    Some((host.to_owned(), port.parse().ok()?, path))
}

/// The informer scopes for the resources this operator watches.
///
/// kopf never watches outside the namespaces it was given: repeated
/// `--namespace` values become one watcher PER namespace (kopf's watcher
/// spawner iterates resources × namespaces over the observer-resolved set),
/// and glob values are expanded against the live namespaces by the namespace
/// observer. One cluster-wide informer here
/// would pull every namespace's objects across the wire and into the cache,
/// and a deployment that granted only per-namespace Roles — which kopf
/// supports — would 403 on the cluster-wide list and restart-loop its
/// informers.
///
/// Patterns are expanded against the live namespaces here for the INITIAL
/// set; the namespace observer ([`crate::operator::handlers::observation`]) then keeps the set
/// live, re-expanding on every namespace creation and deletion exactly as
/// kopf's `revise_namespaces` does. A pattern matching nothing at startup
/// logs a warning rather than silently idling — a matching namespace
/// created later IS picked up by the observer. Exact names need no
/// expansion: a namespaced watch on a namespace that does not exist yet
/// lists empty and picks objects up when it appears — kopf's own steady
/// state once its observer notices the namespace.
///
/// The claim is untouched by this resolution: it still treats every value
/// as a literal name and writes no Lease for a glob's matches, exactly as
/// the Python claim does, so a glob-matched
/// namespace is watched-but-unclaimed on both sides.
async fn watch_scopes(
    client: &kube::Client,
    watched_namespaces: &[String],
) -> Result<Vec<Option<String>>, RunError> {
    if watched_namespaces.is_empty() {
        // The cluster-wide (global) operator's single informer.
        return Ok(vec![None]);
    }
    let live = if watched_namespaces
        .iter()
        .any(|value| namespace_pattern::is_pattern(value))
    {
        match crate::operator::engine::client::list_namespace_names(client).await {
            Ok(live) => Some(live),
            Err(EngineError::Api(rejection)) if rejection.is_forbidden() => {
                // kopf's fallback: only
                // the values kopf could use as specific names are assumed to
                // exist; patterns contribute nothing.
                let exact: Vec<&str> = watched_namespaces
                    .iter()
                    .filter(|value| !namespace_pattern::is_pattern(value))
                    .map(String::as_str)
                    .collect();
                tracing::warn!(
                    exact = ?exact,
                    "Not enough permissions to list namespaces. Falling back to a list of \
                     namespaces which are assumed to exist"
                );
                None
            }
            // kopf's namespace observer lets a non-403 listing failure take
            // the operator down (a root task failure); surfacing it here is
            // the same refusal to run half-blind.
            Err(error) => return Err(RunError::Startup(StartupError::Engine(error))),
        }
    } else {
        None
    };
    let scopes = resolve_scopes(watched_namespaces, live.as_deref());
    if scopes.is_empty() {
        tracing::warn!(
            "no live namespace matches the watch namespaces; the operator is running but \
             watching nothing until a matching namespace appears"
        );
    }
    Ok(scopes)
}

/// Resolve the concrete informer scopes: each exact value is one scope, and
/// each pattern contributes every live namespace it matches (nothing without
/// a listing — kopf's 403 fallback). Sorted and deduplicated: kopf watches a
/// matching namespace once no matter how many patterns match it.
fn resolve_scopes(watched_namespaces: &[String], live: Option<&[String]>) -> Vec<Option<String>> {
    let mut scopes = std::collections::BTreeSet::new();
    let mut patterns = Vec::new();
    for value in watched_namespaces {
        if namespace_pattern::is_pattern(value) {
            patterns.push(value.as_str());
        } else {
            scopes.insert(value.clone());
        }
    }
    if let Some(live) = live {
        for name in live {
            if patterns
                .iter()
                .any(|pattern| namespace_pattern::matches(name, pattern))
            {
                scopes.insert(name.clone());
            }
        }
    }
    scopes.into_iter().map(Some).collect()
}

/// The watched selectors the cluster actually serves, per the apiserver's
/// discovery documents — kopf's resource observer: the observer scans the API
/// groups and matches the handler selectors against the resources that EXIST,
/// a selector matching nothing is warned about once and never watched, and
/// watchers are spawned only for the matched set (`insights.watched_resources`).
/// Watching an absent resource instead — the
/// apiserver 404s the informer's initial list — is the failure this probe
/// prevents: an unsupervised-looking restart loop against a resource that
/// can never appear.
///
/// kopf's exact warning is kept. The resource observer
/// ([`crate::operator::handlers::observation`]) then re-scans when CRDs change (its CRD watch)
/// and starts the watch when the CRD appears — only when watching CRDs is
/// itself forbidden does the startup resolution stay final, kopf's
/// `APIForbiddenError` fallback.
///
/// A probe failure other than "absent" (transport, RBAC, 5xx) is a startup
/// error: kopf's initial scan failure kills the observer root task, and a
/// root task takes the whole operator down — the
/// operator must not come up reconciling an arbitrary subset of its
/// resources.
async fn served_selectors(
    client: &kube::Client,
    selectors: &[ResourceSelector],
) -> Result<Vec<ResourceSelector>, RunError> {
    // One discovery document per distinct group-version, however many
    // selectors share it — kopf's scan is per group-version too.
    let mut documents: std::collections::BTreeMap<(&str, &str), Option<Vec<String>>> =
        std::collections::BTreeMap::new();
    for selector in selectors {
        let key = (selector.group.as_str(), selector.version.as_str());
        if let std::collections::btree_map::Entry::Vacant(slot) = documents.entry(key) {
            let plurals = crate::operator::engine::client::served_plurals(
                client,
                &selector.group,
                &selector.version,
            )
            .await
            .map_err(|error| RunError::Startup(StartupError::Engine(error)))?;
            slot.insert(plurals);
        }
    }
    let (served, unresolved): (Vec<_>, Vec<_>) = selectors.iter().partition(|selector| {
        documents
            .get(&(selector.group.as_str(), selector.version.as_str()))
            .is_some_and(|plurals| {
                plurals
                    .as_ref()
                    .is_some_and(|plurals| plurals.contains(&selector.plural))
            })
    });
    if !unresolved.is_empty() {
        let names: Vec<String> = unresolved
            .iter()
            .map(|selector| {
                if selector.group.is_empty() {
                    format!("{}.{}", selector.plural, selector.version)
                } else {
                    format!(
                        "{}.{}.{}",
                        selector.plural, selector.version, selector.group
                    )
                }
            })
            .collect();
        tracing::warn!(
            names = %names.join(", "),
            "Unresolved resources cannot be served (try creating their CRDs)"
        );
    }
    Ok(served.into_iter().cloned().collect())
}

/// One informer per (served resource, scope) — kopf's watcher matrix over
/// the observer-resolved resource set. Each source carries its
/// [`TopologyKey`] so the observers' later revisions address exactly the
/// informers they add or remove.
fn build_sources(
    client: &kube::Client,
    selectors: &[ResourceSelector],
    scopes: &[Option<String>],
) -> Vec<(
    TopologyKey,
    Rc<dyn crate::operator::engine::watch::EventSource>,
)> {
    let mut sources = Vec::new();
    for selector in selectors {
        for scope in scopes {
            sources.push((
                (selector.clone(), scope.clone()),
                Rc::new(KubeEventSource::new(
                    client.clone(),
                    selector.clone(),
                    scope.clone(),
                )) as Rc<dyn crate::operator::engine::watch::EventSource>,
            ));
        }
    }
    sources
}

/// The port of `close_runs_index`.
///
/// Tolerates a startup that failed before the claim existed, because cleanup
/// runs then too. The runs index is closed by dropping its last handle: the
/// connection is inside the `Arc` the context holds, and SQLite closes it on
/// drop.
async fn shutdown_cleanup(
    claims: &Rc<crate::operator::engine::namespace_claim::NamespaceClaim>,
    retention: Option<tokio::task::JoinHandle<()>>,
) {
    claims.stop().await;
    // Cancel and AWAIT the retention pass before the index's last handle drops.
    // A pass still running against a closed connection is a use-after-close,
    // and `close_runs_index` awaits this task for the same reason.
    if let Some(retention) = retention {
        retention.abort();
        let _ = retention.await;
    }
}

/// The process-wide runtime the operator needs.
///
/// The engine is single-threaded, so the role host must drive it on a
/// `LocalSet`; this builds the runtime and the set together so the role cannot
/// get it wrong.
pub fn block_on_operator(argv: &[String]) -> Result<i32, Box<dyn std::error::Error + Send + Sync>> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        run_operator(argv)
            .await
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error + Send + Sync>)
    })
}

#[cfg(test)]
mod tests {
    use super::liveness_target;

    #[tokio::test(flavor = "current_thread")]
    async fn taken_admission_port_fails_startup() {
        tokio::task::LocalSet::new()
            .run_until(async {
                // Valid TLS material ensures this reaches the bind, rather
                // than passing because certificate loading failed first.
                let tls_dir = tempfile::tempdir().unwrap();
                let rcgen::CertifiedKey { cert, key_pair } =
                    rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
                let cert_file = tls_dir.path().join("cert.pem");
                let key_file = tls_dir.path().join("key.pem");
                std::fs::write(&cert_file, cert.pem()).unwrap();
                std::fs::write(&key_file, key_pair.serialize_pem()).unwrap();
                let occupied = std::net::TcpListener::bind(("0.0.0.0", 0)).unwrap();
                let port = occupied.local_addr().unwrap().port();
                let settings = crate::operator::config::AdmissionSettings {
                    enabled: true,
                    port,
                    cert_file: Some(cert_file),
                    key_file: Some(key_file),
                    file_check_interval_seconds: 60.0,
                    validate_timeout_seconds: 5.0,
                    failure_policy: crate::operator::config::AdmissionFailurePolicy::Ignore,
                };
                let mut config = crate::operator::config::OperatorConfig::from_map(
                    &std::collections::BTreeMap::new(),
                )
                .unwrap();
                config.admission = settings;
                config.metrics_port = 0;
                let (ctx, _root) = context_with_config(config).await;
                let claims = test_claims(&ctx);
                let result = super::start_servers(&[], &ctx, &claims, std::rc::Rc::new(|| false));
                match result {
                    Err(super::RunError::Admission(error)) => assert!(
                        error.contains(&format!("failed to bind 0.0.0.0:{port}")),
                        "unexpected admission startup error: {error}"
                    ),
                    other => panic!("expected admission startup failure, got {other:?}"),
                }
                drop(occupied);
            })
            .await;
    }

    /// kopf's health reporter is a guarded root task whose bind failure
    /// takes the whole operator down (`site.start()` is awaited): an occupied
    /// probe port must
    /// fail startup, not leave the operator reconciling with no liveness
    /// endpoint until Kubernetes restarts it on probe failures.
    #[tokio::test(flavor = "current_thread")]
    async fn taken_probe_port_fails_startup() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let occupied = std::net::TcpListener::bind(("0.0.0.0", 0)).unwrap();
                let port = occupied.local_addr().unwrap().port();
                let mut config = crate::operator::config::OperatorConfig::from_map(
                    &std::collections::BTreeMap::new(),
                )
                .unwrap();
                config.metrics_port = 0;
                let (ctx, _root) = context_with_config(config).await;
                let claims = test_claims(&ctx);
                let result = super::start_servers(
                    &argv(&[&format!("--liveness=http://0.0.0.0:{port}/healthz")]),
                    &ctx,
                    &claims,
                    std::rc::Rc::new(|| false),
                );
                match result {
                    Err(super::RunError::Probe(error)) => assert!(
                        error.contains(&format!("failed to bind 0.0.0.0:{port}")),
                        "unexpected probe startup error: {error}"
                    ),
                    other => panic!("expected probe startup failure, got {other:?}"),
                }
                drop(occupied);
            })
            .await;
    }

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    #[test]
    fn the_liveness_endpoint_is_read_from_kopfs_own_spelling() {
        // The chart's exact flag.
        assert_eq!(
            liveness_target(&argv(&[
                "--kube-operator",
                "--all-namespaces",
                "--liveness=http://0.0.0.0:8080/healthz"
            ])),
            Some(("0.0.0.0".to_owned(), 8080, "/healthz".to_owned()))
        );
        // A URL with no path takes kopf's default.
        assert_eq!(
            liveness_target(&argv(&["--liveness=http://127.0.0.1:9000"])),
            Some(("127.0.0.1".to_owned(), 9000, "/healthz".to_owned()))
        );
        // A nested path is kept whole.
        assert_eq!(
            liveness_target(&argv(&["--liveness=http://0.0.0.0:8080/health/ready"])),
            Some(("0.0.0.0".to_owned(), 8080, "/health/ready".to_owned()))
        );
        // The separated spellings, both of which kopf accepts.
        assert_eq!(
            liveness_target(&argv(&["--liveness", "http://0.0.0.0:8080/healthz"])),
            Some(("0.0.0.0".to_owned(), 8080, "/healthz".to_owned()))
        );
        assert_eq!(
            liveness_target(&argv(&["-L", "http://0.0.0.0:8080/healthz"])),
            Some(("0.0.0.0".to_owned(), 8080, "/healthz".to_owned()))
        );
    }

    #[test]
    fn an_unusable_liveness_value_serves_nothing_rather_than_guessing() {
        // kopf serves no liveness endpoint unless one was asked for, so an
        // unparseable value must not become a server on an invented address.
        assert_eq!(liveness_target(&argv(&["--kube-operator"])), None);
        assert_eq!(liveness_target(&argv(&["--liveness="])), None);
        assert_eq!(
            liveness_target(&argv(&["--liveness=https://host:8080/x"])),
            None
        );
        assert_eq!(liveness_target(&argv(&["--liveness=http://host/x"])), None);
        assert_eq!(
            liveness_target(&argv(&["--liveness=http://host:not-a-port/x"])),
            None
        );
        // A dangling separated flag has no value.
        assert_eq!(liveness_target(&argv(&["--liveness"])), None);
    }

    use crate::operator::engine::registry::ResourceSelector;
    use crate::operator::engine::watch::EventSource;

    /// The list/watch URL path for a selector under a scope (`None` =
    /// cluster-wide).
    fn list_path(selector: &ResourceSelector, scope: Option<&str>) -> String {
        let base = if selector.group.is_empty() {
            format!("/api/{}", selector.version)
        } else {
            format!("/apis/{}/{}", selector.group, selector.version)
        };
        match scope {
            Some(namespace) => format!("{base}/namespaces/{namespace}/{}", selector.plural),
            None => format!("{base}/{}", selector.plural),
        }
    }

    /// Drive the informers against the fake apiserver until each has issued
    /// its first WATCH request, then shut them down and return the wire
    /// trace. kube's watcher re-lists when a watch stream ends, so the
    /// informers would spin against the fake forever without the latch; the
    /// list-then-watch requests are the observable scope of each informer.
    async fn informer_trace(
        fake: &crate::operator::handlers::fake_kube::FakeKube,
        sources: &[(super::TopologyKey, std::rc::Rc<dyn EventSource>)],
    ) -> Vec<(String, String, u16)> {
        // Bounded like the engine's own informer channel; the drain future
        // stands in for the dispatcher this harness does not run (the
        // request trace is the assertion surface, not the events).
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let (latch_tx, latch_rx) = tokio::sync::watch::channel(false);
        let runs: Vec<_> = sources
            .iter()
            .map(|(_, source)| {
                let mut latch = latch_rx.clone();
                source.clone().run(
                    tx.clone(),
                    Box::pin(async move {
                        loop {
                            if *latch.borrow_and_update() {
                                break;
                            }
                            if latch.changed().await.is_err() {
                                break;
                            }
                        }
                    }),
                )
            })
            .collect();
        drop(tx);
        let fire = async {
            loop {
                let watches = fake
                    .requests()
                    .iter()
                    .filter(|request| request.path.contains("watch=true"))
                    .count();
                if watches >= sources.len() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            let _ = latch_tx.send(true);
        };
        // The receiver is drained so informer sends never block; the
        // request trace is the assertion surface, not the events.
        let drain = async move { while rx.recv().await.is_some() {} };
        futures::join!(futures::future::join_all(runs), fire, drain);
        fake.trace()
    }

    /// kopf turns repeated `--namespace` into one watcher PER namespace and
    /// never watches outside the namespaces it was given. A
    /// single cluster-wide informer pulls every namespace's objects across
    /// the wire, and a deployment that granted only per-namespace Roles —
    /// which kopf supports — 403s on the cluster-wide list and restart-loops
    /// its informers.
    #[tokio::test(flavor = "current_thread")]
    async fn two_watched_namespaces_produce_scoped_informers_not_a_cluster_wide_one() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let watched = ["alpha".to_owned(), "beta".to_owned()];
        let selectors = [ResourceSelector::aiperf_jobs(), ResourceSelector::pods()];
        let scopes = super::resolve_scopes(&watched, None);
        assert_eq!(
            scopes,
            vec![Some("alpha".to_owned()), Some("beta".to_owned())],
            "each watched namespace is its own informer scope"
        );
        let sources = super::build_sources(&fake.client(), &selectors, &scopes);
        assert_eq!(
            sources.len(),
            2 * selectors.len(),
            "kopf spawns one watcher per resource per watched namespace"
        );
        let trace = informer_trace(&fake, &sources).await;
        for selector in &selectors {
            for namespace in ["alpha", "beta"] {
                let path = list_path(selector, Some(namespace));
                assert!(
                    trace
                        .iter()
                        .any(|(method, p, _)| method == "GET" && p.starts_with(&path)),
                    "no request reached the {namespace}-scoped {} list/watch; trace: {trace:?}",
                    selector.plural
                );
            }
            let cluster_wide = list_path(selector, None);
            assert!(
                !trace
                    .iter()
                    .any(|(_, p, _)| p.split('?').next() == Some(cluster_wide.as_str())),
                "a scoped operator must not list/watch {} cluster-wide; trace: {trace:?}",
                selector.plural
            );
        }
    }

    /// A glob watch namespace is expanded against the live namespaces
    /// (kopf's namespace observer);
    /// watched as a literal name, the apiserver rejects the list/watch on
    /// `team-*` and the informer supervisor restart-loops forever while the
    /// operator reports Running and reconciles nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn a_glob_namespace_is_expanded_not_watched_as_a_literal() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        for name in ["team-a", "team-b", "other"] {
            fake.insert(
                "",
                "v1",
                "namespaces",
                "",
                name,
                serde_json::json!({
                    "apiVersion": "v1",
                    "kind": "Namespace",
                    "metadata": {"name": name},
                }),
            );
        }
        let watched = ["team-*".to_owned()];
        let scopes = super::watch_scopes(&fake.client(), &watched)
            .await
            .expect("glob expansion lists the live namespaces");
        assert_eq!(
            scopes,
            vec![Some("team-a".to_owned()), Some("team-b".to_owned())],
            "the glob expands to the matching live namespaces"
        );
        let selectors = [ResourceSelector::aiperf_jobs()];
        let sources = super::build_sources(&fake.client(), &selectors, &scopes);
        let trace = informer_trace(&fake, &sources).await;
        for namespace in ["team-a", "team-b"] {
            let path = list_path(&selectors[0], Some(namespace));
            assert!(
                trace
                    .iter()
                    .any(|(method, p, _)| method == "GET" && p.starts_with(&path)),
                "the glob must be expanded to the live namespace {namespace}; trace: {trace:?}"
            );
        }
        assert!(
            !trace.iter().any(|(_, p, _)| p.contains("team-*")),
            "the glob must never reach the wire as a literal namespace; trace: {trace:?}"
        );
    }

    /// The discovery document for one group-version, in the apiserver's
    /// `APIResourceList` shape; `plurals` are the resource names it lists.
    fn discovery_doc(group_version: &str, plurals: &[&str]) -> serde_json::Value {
        serde_json::json!({
            "kind": "APIResourceList",
            "apiVersion": "v1",
            "groupVersion": group_version,
            "resources": plurals
                .iter()
                .map(|name| serde_json::json!({
                    "name": name,
                    "singularName": "",
                    "namespaced": true,
                    "kind": "SomeKind",
                    "verbs": ["get", "list", "watch"],
                }))
                .collect::<Vec<_>>(),
        })
    }

    fn all_watched_selectors() -> Vec<ResourceSelector> {
        vec![
            ResourceSelector::aiperf_jobs(),
            ResourceSelector::aiperf_sweeps(),
            ResourceSelector::aiperf_evals(),
            ResourceSelector::jobsets(),
            ResourceSelector::pods(),
        ]
    }

    /// kopf's resource observer (`_disable_mismatched_selectors`): a selector matching no existing
    /// resource is warned about once and never watched. A cluster without
    /// the AIPerfEval CRD installed (only `aiperfjobs` + `aiperfsweeps`
    /// exist) must get no `aiperfevals` informer at all —
    /// otherwise the informer's initial list 404s and the supervisor
    /// restart-loops against a resource that can never appear, warning
    /// forever.
    #[tokio::test(flavor = "current_thread")]
    async fn an_absent_crd_is_never_watched() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        fake.reply(
            Some("GET"),
            Some("/apis/aiperf.nvidia.com/v1alpha1"),
            200,
            // Only jobs and sweeps exist — the eval CRD was never installed.
            // The `aiperfjobs/status` subresource entry pins the exclusion of
            // subresources from the served set (kopf's scan).
            discovery_doc(
                "aiperf.nvidia.com/v1alpha1",
                &["aiperfjobs", "aiperfjobs/status", "aiperfsweeps"],
            ),
        );
        fake.reply(
            Some("GET"),
            Some("/apis/jobset.x-k8s.io/v1alpha2"),
            200,
            discovery_doc("jobset.x-k8s.io/v1alpha2", &["jobsets"]),
        );
        fake.reply(
            Some("GET"),
            Some("/api/v1"),
            200,
            discovery_doc("v1", &["pods"]),
        );
        let selectors = all_watched_selectors();
        let served = super::served_selectors(&fake.client(), &selectors)
            .await
            .expect("a 200 or 404 discovery document is not an error");
        assert!(
            served.contains(&ResourceSelector::aiperf_jobs())
                && served.contains(&ResourceSelector::aiperf_sweeps())
                && served.contains(&ResourceSelector::jobsets())
                && served.contains(&ResourceSelector::pods()),
            "existing resources are served exactly as before: {served:?}"
        );
        assert!(
            !served.contains(&ResourceSelector::aiperf_evals()),
            "the absent CRD must not be served: {served:?}"
        );
        let scopes = vec![None];
        let sources = super::build_sources(&fake.client(), &served, &scopes);
        assert_eq!(sources.len(), 4, "no informer for the absent resource");
        let trace = informer_trace(&fake, &sources).await;
        assert!(
            !trace
                .iter()
                .any(|(_, path, _)| path.contains("aiperfevals")),
            "no list/watch may ever target the absent resource; trace: {trace:?}"
        );
        for plural in ["aiperfjobs", "aiperfsweeps", "jobsets", "pods"] {
            assert!(
                trace.iter().any(|(_, path, _)| path.contains(plural)),
                "an existing resource keeps its informer; trace: {trace:?}"
            );
        }
    }

    /// A group-version that is gone entirely 404s its discovery document,
    /// which kopf's `_read_version` treats as "no resources
    /// here", not an error — and resources whose document DOES list them are
    /// served exactly as before (the eval CRD present case).
    #[tokio::test(flavor = "current_thread")]
    async fn a_group_version_404_unresolves_only_its_own_selectors() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        fake.reply(
            Some("GET"),
            Some("/apis/aiperf.nvidia.com/v1alpha1"),
            200,
            discovery_doc(
                "aiperf.nvidia.com/v1alpha1",
                &["aiperfjobs", "aiperfsweeps", "aiperfevals"],
            ),
        );
        fake.reply(
            Some("GET"),
            Some("/api/v1"),
            200,
            discovery_doc("v1", &["pods"]),
        );
        // No scripted reply for the JobSet group-version: the fake 404s it,
        // as the real apiserver does when no JobSet CRD is installed.
        let served = super::served_selectors(&fake.client(), &all_watched_selectors())
            .await
            .expect("a missing group-version is absence, not an error");
        for selector in [
            ResourceSelector::aiperf_jobs(),
            ResourceSelector::aiperf_sweeps(),
            ResourceSelector::aiperf_evals(),
            ResourceSelector::pods(),
        ] {
            assert!(served.contains(&selector), "served: {selector:?}");
        }
        assert!(!served.contains(&ResourceSelector::jobsets()));
    }

    /// Any other probe failure (transport, RBAC, 5xx) is a startup error:
    /// kopf's initial scan failure kills the resource-observer root task,
    /// and a root task takes the whole operator down — the operator must not
    /// come up reconciling an arbitrary subset of its resources.
    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_discovery_scan_is_a_startup_error() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        fake.reply(
            Some("GET"),
            Some("/apis/aiperf.nvidia.com/v1alpha1"),
            500,
            serde_json::json!({
                "apiVersion": "v1",
                "kind": "Status",
                "status": "Failure",
                "reason": "InternalError",
                "message": "an apiserver error",
                "code": 500,
            }),
        );
        let result = super::served_selectors(&fake.client(), &all_watched_selectors()).await;
        assert!(
            matches!(result, Err(super::RunError::Startup(_))),
            "a failed scan fails startup, kopf's root-task rule: {result:?}"
        );
    }

    #[test]
    fn scopes_are_exact_names_plus_expanded_patterns_deduplicated() {
        let watched = [
            "beta".to_owned(),
            "team-*".to_owned(),
            "alpha".to_owned(),
            "team-*".to_owned(),
        ];
        let live = [
            "team-b".to_owned(),
            "alpha".to_owned(),
            "team-a".to_owned(),
            "other".to_owned(),
        ];
        assert_eq!(
            super::resolve_scopes(&watched, Some(&live)),
            vec![
                Some("alpha".to_owned()),
                Some("beta".to_owned()),
                Some("team-a".to_owned()),
                Some("team-b".to_owned())
            ],
            "exact names stay, matches join them, duplicates collapse"
        );
        // Without a listing (kopf's 403 fallback) patterns contribute
        // nothing.
        assert_eq!(
            super::resolve_scopes(&watched, None),
            vec![Some("alpha".to_owned()), Some("beta".to_owned())]
        );
    }

    /// kopf's namespace-observer fallback when it may not list namespaces:
    /// the exact values are assumed to exist and patterns contribute
    /// nothing (the APIForbiddenError arm) — the deployment with only
    /// per-namespace Roles still watches its namespaces.
    #[tokio::test(flavor = "current_thread")]
    async fn a_forbidden_namespace_listing_falls_back_to_the_exact_names() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        fake.reply(
            Some("GET"),
            Some("/api/v1/namespaces"),
            403,
            serde_json::json!({
                "apiVersion": "v1",
                "kind": "Status",
                "status": "Failure",
                "reason": "Forbidden",
                "message": "namespaces is forbidden",
                "code": 403,
            }),
        );
        let watched = ["alpha".to_owned(), "team-*".to_owned()];
        let scopes = super::watch_scopes(&fake.client(), &watched)
            .await
            .expect("kopf's 403 fallback is not an error");
        assert_eq!(scopes, vec![Some("alpha".to_owned())]);
    }

    /// A bare engine over the fake with the observers wired, composed
    /// exactly as `run_operator` composes them (watch_scopes →
    /// served_selectors → build_sources → bind → spawn_observers → run),
    /// minus the claim and the HTTP surfaces.
    async fn start_observation(
        fake: &crate::operator::handlers::fake_kube::FakeKube,
        watched_namespaces: &[String],
        watched: Vec<(ResourceSelector, bool)>,
    ) -> (
        std::rc::Rc<crate::operator::engine::runtime::OperatorEngine>,
        tokio::task::JoinHandle<()>,
        Vec<tokio::task::JoinHandle<()>>,
        std::rc::Rc<std::cell::RefCell<Option<super::RunError>>>,
    ) {
        let scopes = super::watch_scopes(&fake.client(), watched_namespaces)
            .await
            .expect("scopes resolve");
        let watched_selectors: Vec<ResourceSelector> = watched
            .iter()
            .map(|(selector, _)| selector.clone())
            .collect();
        let served = super::served_selectors(&fake.client(), &watched_selectors)
            .await
            .expect("the startup scan");
        let sources = super::build_sources(&fake.client(), &served, &scopes);
        let sim = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let clock =
            crate::operator::engine::clock::EngineClock::simulated(sim, 1_792_972_800_000_000_000)
                .expect("anchors");
        let poster = crate::operator::engine::events::spawn_poster(
            std::rc::Rc::new(crate::operator::engine::client::KubeEventApi::new(
                fake.client(),
            )),
            crate::operator::engine::events::PostingSettings::default(),
            clock.clone(),
        );
        let mut engine = crate::operator::engine::runtime::OperatorEngine::new(
            crate::operator::engine::registry::HandlerRegistry::new(),
            crate::operator::engine::reconcile::ReconcileSettings::default(),
            clock.clone(),
            poster,
        );
        for (selector, status_subresource) in &watched {
            engine.bind(crate::operator::engine::runtime::ResourceBinding {
                selector: selector.clone(),
                api: std::rc::Rc::new(crate::operator::engine::client::KubeResourceApi::new(
                    fake.client(),
                    selector,
                )),
                status_subresource: *status_subresource,
            });
        }
        let engine = engine.shared();
        let (topology_tx, topology_rx) = tokio::sync::mpsc::unbounded_channel();
        let fatal = std::rc::Rc::new(std::cell::RefCell::new(None));
        // The observers' reconnect backoff is a real-time wait in kopf
        // (`observation.rs`), and this rig drives real loopback I/O against
        // the fake apiserver — `await_request` bounds that on a real clock
        // for the same reason. A simulated clock here would never advance,
        // so the backoff would never elapse and the reconnect the two
        // `*_is_watched_without_a_restart` tests exercise would never
        // happen. The engine and poster keep the simulated clock: they do
        // not need time to advance for what these tests assert.
        let observer_clock =
            crate::operator::engine::clock::EngineClock::real().expect("clock anchors");
        let observers = crate::operator::handlers::observation::spawn_observers(
            crate::operator::handlers::observation::ObservationSpec {
                client: fake.client(),
                watched_namespaces: watched_namespaces.to_vec(),
                scopes,
                watched: watched_selectors,
                served,
                clock: observer_clock,
            },
            topology_tx,
            engine.shutdown(),
            std::rc::Rc::clone(&fatal),
        );
        let run = {
            let engine = engine.clone();
            tokio::task::spawn_local(async move {
                engine.run(sources, topology_rx).await.expect("engine run");
            })
        };
        (engine, run, observers, fatal)
    }

    /// Poll the fake's request trace until a request to `path_prefix`
    /// appears, optionally requiring a query fragment. A watch barrier makes
    /// later mutations unambiguously post-listing, rather than depending on
    /// whether they race with the observer's initial list.
    ///
    /// The observed progression is real loopback I/O against the fake
    /// apiserver, so the poll and its bound run on a real clock — a virtual
    /// clock cannot soundly bound real I/O.
    async fn await_request(
        fake: &crate::operator::handlers::fake_kube::FakeKube,
        path_prefix: &str,
        query_fragment: Option<&str>,
    ) {
        let clock = crate::operator::engine::clock::EngineClock::real().expect("clock anchors");
        let deadline = clock.now_ns() + 30_000_000_000;
        loop {
            if fake.requests().iter().any(|request| {
                request.path.starts_with(path_prefix)
                    && query_fragment.is_none_or(|fragment| request.path.contains(fragment))
            }) {
                return;
            }
            assert!(
                clock.now_ns() < deadline,
                "no request reached {path_prefix}; trace: {:?}",
                fake.trace()
            );
            clock.sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    /// Publish a creation after the observer's first WATCH. The fake's store
    /// otherwise answers WATCH with a List, not a watch record. A retained
    /// kube watcher retries that malformed answer with its existing cursor;
    /// it must not relist just to discover this store mutation.
    fn publish_added(
        fake: &crate::operator::handlers::fake_kube::FakeKube,
        selector: &ResourceSelector,
        name: &str,
        body: serde_json::Value,
    ) {
        fake.insert(
            &selector.group,
            &selector.version,
            &selector.plural,
            "",
            name,
            body,
        );
        let object = fake
            .get(&(
                selector.group.clone(),
                selector.version.clone(),
                selector.plural.clone(),
                String::new(),
                name.to_owned(),
            ))
            .expect("inserted object includes the fake's resource version");
        fake.reply(
            Some("GET"),
            Some(&list_path(selector, None)),
            200,
            serde_json::json!({"type": "ADDED", "object": object}),
        );
    }

    fn assert_no_relist(
        fake: &crate::operator::handlers::fake_kube::FakeKube,
        path: &str,
        after: usize,
    ) {
        assert!(
            fake.requests().iter().skip(after).all(|request| {
                request.path.split('?').next() != Some(path) || request.path.contains("watch=true")
            }),
            "the late creation must arrive on the retained watch, not a relist: {:?}",
            fake.trace()
        );
    }

    /// kopf's namespace observer (`revise_namespaces`): a namespace created AFTER startup that matches
    /// a `--namespace` pattern joins the watch matrix without a restart —
    /// with the topology frozen at startup, such a namespace was never
    /// reconciled until the deployment was restarted.
    #[tokio::test(flavor = "current_thread")]
    async fn a_namespace_created_later_is_watched_without_a_restart() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
                for name in ["team-a", "other"] {
                    fake.insert(
                        "",
                        "v1",
                        "namespaces",
                        "",
                        name,
                        serde_json::json!({
                            "apiVersion": "v1",
                            "kind": "Namespace",
                            "metadata": {"name": name},
                        }),
                    );
                }
                fake.reply(
                    Some("GET"),
                    Some("/apis/aiperf.nvidia.com/v1alpha1"),
                    200,
                    discovery_doc(
                        "aiperf.nvidia.com/v1alpha1",
                        &["aiperfjobs", "aiperfjobs/status"],
                    ),
                );
                let jobs = ResourceSelector::aiperf_jobs();
                let (engine, run, observers, fatal) =
                    start_observation(&fake, &["team-*".to_owned()], vec![(jobs.clone(), true)])
                        .await;
                // The startup matrix watches only team-a. Wait for the
                // namespace observer's WATCH too: the new namespace must not
                // sneak into its initial listing.
                await_request(&fake, &list_path(&jobs, Some("team-a")), None).await;
                let namespaces = ResourceSelector::namespaces();
                let namespace_path = list_path(&namespaces, None);
                await_request(&fake, &namespace_path, Some("watch=true")).await;
                let before_creation = fake.requests().len();

                // The defect's trigger: a matching namespace appears later.
                publish_added(
                    &fake,
                    &namespaces,
                    "team-b",
                    serde_json::json!({
                        "apiVersion": "v1",
                        "kind": "Namespace",
                        "metadata": {"name": "team-b"},
                    }),
                );
                await_request(&fake, &list_path(&jobs, Some("team-b")), None).await;
                assert_no_relist(&fake, &namespace_path, before_creation);
                assert!(
                    !fake
                        .trace()
                        .iter()
                        .any(|(_, path, _)| path.contains("team-*")),
                    "the glob must never reach the wire as a literal namespace"
                );

                engine.shutdown().trigger();
                run.await.expect("engine run");
                for task in observers {
                    task.abort();
                }
                assert!(
                    fatal.borrow().is_none(),
                    "no observer failure: {:?}",
                    fatal.borrow()
                );
            })
            .await;
    }

    /// kopf's resource observer (`process_discovered_resource_event`): a CRD installed AFTER startup
    /// is noticed by the CRD watch, its group rescanned, and its resources
    /// watched — without a restart. This also pins the empty-matrix case:
    /// with nothing served at startup the engine idles on the topology
    /// channel instead of exiting.
    #[tokio::test(flavor = "current_thread")]
    async fn a_crd_installed_later_is_watched_without_a_restart() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
                // The cluster-wide operator; no scripted discovery reply, so
                // the fake 404s the aiperf group (no CRD installed) and the
                // initial informer matrix is empty.
                let jobs = ResourceSelector::aiperf_jobs();
                let (engine, run, observers, fatal) =
                    start_observation(&fake, &[], vec![(jobs.clone(), true)]).await;
                // The resource observer's WATCH, not just its initial list,
                // is up before the CRD is installed.
                let crds = ResourceSelector::crds();
                let crd_path = list_path(&crds, None);
                await_request(&fake, &crd_path, Some("watch=true")).await;
                let before_creation = fake.requests().len();
                assert!(
                    !fake
                        .trace()
                        .iter()
                        .any(|(_, path, _)| path.contains("aiperfjobs")),
                    "nothing is watched before the CRD exists"
                );

                // Install the CRD: discovery serves the group from now on,
                // and the CRD object appears in the observer's stream.
                fake.reply_persistent(
                    Some("GET"),
                    Some("/apis/aiperf.nvidia.com/v1alpha1"),
                    200,
                    discovery_doc(
                        "aiperf.nvidia.com/v1alpha1",
                        &["aiperfjobs", "aiperfjobs/status"],
                    ),
                );
                publish_added(
                    &fake,
                    &crds,
                    "aiperfjobs.aiperf.nvidia.com",
                    serde_json::json!({
                        "apiVersion": "apiextensions.k8s.io/v1",
                        "kind": "CustomResourceDefinition",
                        "metadata": {"name": "aiperfjobs.aiperf.nvidia.com"},
                        "spec": {"group": "aiperf.nvidia.com"},
                    }),
                );
                await_request(&fake, "/apis/aiperf.nvidia.com/v1alpha1/aiperfjobs", None).await;
                assert_no_relist(&fake, &crd_path, before_creation);

                engine.shutdown().trigger();
                run.await.expect("engine run");
                for task in observers {
                    task.abort();
                }
                assert!(
                    fatal.borrow().is_none(),
                    "no observer failure: {:?}",
                    fatal.borrow()
                );
            })
            .await;
    }

    /// A handler context on the shared kube fake, mirroring the monitor
    /// suite's `context()` helper.
    async fn context() -> (
        crate::operator::handlers::context::HandlerContext,
        tempfile::TempDir,
    ) {
        context_with_config(
            crate::operator::config::OperatorConfig::from_map(&std::collections::BTreeMap::new())
                .unwrap(),
        )
        .await
    }

    async fn context_with_config(
        config: crate::operator::config::OperatorConfig,
    ) -> (
        crate::operator::handlers::context::HandlerContext,
        tempfile::TempDir,
    ) {
        use crate::operator::engine::cancellation::CancellationRegistry;
        use crate::operator::engine::clock::EngineClock;
        use crate::operator::objects::environment::ManifestEnvironment;
        use crate::runs_index::RunsIndex;
        use std::path::PathBuf;
        use std::rc::Rc;
        use std::sync::Arc;

        let root = tempfile::tempdir().unwrap();
        let index = RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 1_792_972_800_000_000_000).expect("anchors");
        (
            crate::operator::handlers::context::HandlerContext::new(
                crate::operator::handlers::fake_kube::FakeKube::start()
                    .await
                    .client(),
                clock,
                Arc::new(config),
                Arc::new(ManifestEnvironment::default()),
                root.path().to_owned(),
                Arc::new(index),
                Rc::new(CancellationRegistry::new(200)),
                Some(PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    fn test_claims(
        ctx: &crate::operator::handlers::context::HandlerContext,
    ) -> std::rc::Rc<crate::operator::engine::namespace_claim::NamespaceClaim> {
        std::rc::Rc::new(
            crate::operator::engine::namespace_claim::NamespaceClaim::new(
                String::new(),
                30,
                std::rc::Rc::new(crate::operator::engine::client::KubeLeaseStore::new(
                    ctx.client().clone(),
                )),
                ctx.clock().clone(),
            ),
        )
    }

    #[tokio::test]
    async fn job_status_watchers_follow_python_registration_order() {
        let (ctx, _root) = context().await;
        let mut registry = crate::operator::engine::registry::HandlerRegistry::new();
        super::registration::register_all(&mut registry, &ctx, &test_claims(&ctx));
        let ids: Vec<_> = registry
            .changing_handlers_for(&ResourceSelector::aiperf_jobs())
            .iter()
            .map(|handler| handler.id.as_str())
            .collect();
        assert_eq!(
            &ids[5..],
            &[
                "resume_job_results_index",
                "on_aiperfjob_phase_transition/status.phase",
                "on_controller_subphase/status.subPhase",
                // A resume has no field change to match, so the retained
                // terminal failure is replayed through its own resume hook.
                // It shares the controller-failure handler with the field
                // watcher below, so their relative order does not change
                // behaviour; the pin exists to make any registration change
                // visible, which is why it must list this one too.
                "resume_controller_failure",
                "on_controller_failure/status.controllerFailure",
            ]
        );
    }

    #[tokio::test]
    async fn sweep_harvest_is_registered_for_resume_and_the_complete_field() {
        let (ctx, _root) = context().await;
        let mut registry = crate::operator::engine::registry::HandlerRegistry::new();
        super::registration::register_all(&mut registry, &ctx, &test_claims(&ctx));
        let ids: Vec<_> = registry
            .changing_handlers_for(&ResourceSelector::aiperf_sweeps())
            .iter()
            .map(|handler| handler.id.as_str())
            .collect();
        // The retry-budget check in `tests/integration/sweep_harvest_retry.rs`
        // rebuilds these two registrations by hand, so this pin is what makes
        // a drift in the real registration visible.
        assert!(
            ids.contains(&"on_aiperfsweep_aggregation_complete"),
            "the resume registration is gone: {ids:?}"
        );
        assert!(
            ids.contains(&"on_aiperfsweep_aggregation_complete/status.aggregation.phase"),
            "the Complete field watch is gone: {ids:?}"
        );
        // Cache-only recovery precedes the other resume handlers: the engine
        // executes one changing handler per cycle.
        assert_eq!(ids[3], "resume_sweep_results_index");
        for selector in [
            ResourceSelector::aiperf_jobs(),
            ResourceSelector::aiperf_sweeps(),
        ] {
            let handlers = registry.changing_handlers_for(&selector);
            let recovery = handlers
                .iter()
                .find(|handler| handler.id.ends_with("results_index"))
                .expect("terminal results recovery is registered");
            assert!(recovery.initial, "cache recovery must run on resume");
            assert!(!recovery.deleted, "cache recovery must not race deletion");
            assert!(
                recovery.filters.when.is_some(),
                "namespace authority gates recovery"
            );
        }
    }

    #[tokio::test]
    async fn the_progress_client_cache_install_wires_close_coupling() {
        use crate::operator::engine::fetch_client::{fetch_clients, uninstall_fetch_clients};

        let (ctx, _root) = context().await;
        super::install_progress_client_cache(&ctx);
        let clients = fetch_clients().expect("the cache is installed");

        // The cancellation coupling: an ARMED flag survives the close, an
        // unarmed flag is pruned.
        let key = "bench-prod/benchmark@job-uid";
        ctx.cancellation().request(key);
        clients.close(key).await;
        assert!(
            ctx.cancellation().is_requested(key),
            "an armed cancellation flag must survive the close"
        );

        // The on-close hook: the job's pod-restart dedup entry is dropped.
        crate::operator::handlers::pod_restarts::with_warned_restarts(|warned| {
            warned.insert(
                key.to_owned(),
                std::collections::HashSet::from([("pod-0".to_owned(), 1)]),
            );
        });
        clients.close(key).await;
        crate::operator::handlers::pod_restarts::with_warned_restarts(|warned| {
            assert!(
                !warned.contains_key(key),
                "closing the client drops the job's restart-warning dedup entry"
            );
        });

        uninstall_fetch_clients();
    }
}
