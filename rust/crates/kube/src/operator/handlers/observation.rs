// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! kopf's observers, ported: `namespace_observer` and `resource_observer`.
//!
//! kopf does not freeze the watch topology at startup. The namespace
//! observer lists and then WATCHES the cluster's namespaces, re-expanding
//! the `--namespace` patterns on every event (`revise_namespaces`); the
//! resource observer watches the CRDs and rescans a changed API group
//! (`process_discovered_resource_event`); and the orchestrator respawns the
//! watcher matrix on every revision. A namespace created later that matches a
//! watch pattern, or a CRD installed
//! later, starts reconciling WITHOUT an operator restart; a deleted
//! namespace or removed CRD stops. The observers here emit those revisions
//! as [`TopologyChange`]s for the engine's live informer matrix.
//!
//! Failure semantics are kopf's:
//!
//! HTTP GETs for startup list/scan, stream list/start, and discovery rescans
//! use bounded per-request retries (403, 429, 5xx and transport failures),
//! honoring numeric Retry-After and Status retryAfterSeconds on the injected
//! clock. In-stream ERROR records are distinct: only 410 recovers there.
//!
//! * The initial list/scan stays at startup (`run.rs::watch_scopes` /
//!   `served_selectors`); its failures fail startup there, as a failed
//!   initial scan kills kopf's observer root task before the loop begins.
//! * A FORBIDDEN watch parks the observer with kopf's exact warning — the
//!   startup-resolved topology is final (`APIForbiddenError` fallback:
//!   "only refreshed on operator restarts").
//! * A `410 Gone` watch error (the resource version expired) is routine,
//!   never fatal: kopf's `continuous_watch` restarts the stream from a
//!   fresh listing ("This is normal"), so the
//!   observer reconnects after [`RECONNECT_BACKOFF`] like a transport
//!   failure.
//! * An exhausted HTTP `429 Too Many Requests` is apiserver throttling, never
//!   fatal: kopf's `infinite_watch` swallows `APITooManyRequestsError` and
//!   reconnects ("This stream is not allowed to fail,
//!   unlike other regular requests"). kopf first retries the request on
//!   `networking.error_backoffs` (1, 1, 2, 3, 5, 8, 13, 21 s) before that;
//!   the observer waits out the same schedule, `THROTTLE_BACKOFFS`, one
//!   step per consecutive 429, holding at its last step while the throttle
//!   persists, so a throttled apiserver is not flooded.
//! * Any other API failure is a kopf root-task failure: `run_tasks`
//!   cancels the other roots and re-raises, so the
//!   observer records the error in `fatal` and triggers shutdown.
//! * A concrete local credential-provider timeout or configuration refusal is
//!   fatal, not a transport failure: neither request retries nor reconnects may
//!   restart the provider after that refusal.
//! * A transport failure or a clean stream end reconnects after kopf's
//!   `watching.reconnect_backoff` ([`RECONNECT_BACKOFF`]) — kopf's
//!   `infinite_watch` retries network errors.
//!
//! One deliberate tightening over kopf's steady state: the observers revise
//! on the stream's initial listing too, not only on typed events. kopf
//! ignores listed events because its observer body listed the same moment
//! earlier; here the startup resolution is older than this stream's
//! listing, and a namespace or CRD created in the gap must not be missed.
//! Re-applying a listing is idempotent (the matrix is a set), so the steady
//! state matches kopf's exactly.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::time::Duration;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::EngineError;
use crate::operator::engine::namespace_pattern;
use crate::operator::engine::registry::ResourceSelector;
use crate::operator::engine::runtime::{
    INFORMER_CHANNEL_CAPACITY, RECONNECT_BACKOFF, Shutdown, TopologyChange, TopologyKey,
};
use crate::operator::engine::watch::{
    EventSource, InformerEvent, InformerEventKind, KubeEventSource, SourceEnd,
};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::operator::handlers::run::RunError;

/// kopf's namespace-watch permission fallback (`APIForbiddenError` arm).
const NAMESPACE_WATCH_FORBIDDEN: &str = "Not enough permissions to watch for namespaces: \
     changes (deletion/creation) will not be noticed; the namespaces are only refreshed on \
     operator restarts.";

/// kopf's CRD-watch permission fallback (`APIForbiddenError` arm).
const RESOURCE_WATCH_FORBIDDEN: &str = "Not enough permissions to watch for resources: \
     changes (creation/deletion/updates) will not be noticed; the resources are only refreshed \
     on operator restarts.";

/// kopf's `networking.error_backoffs` default: the
/// per-request retry delays kopf applies to a `429` before the watch stream
/// swallows it and reconnects. Consecutive `429`s step through it and hold
/// at the last entry, so the wait is bounded and never spins.
const THROTTLE_BACKOFFS: [Duration; 8] = [
    Duration::from_secs(1),
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(3),
    Duration::from_secs(5),
    Duration::from_secs(8),
    Duration::from_secs(13),
    Duration::from_secs(21),
];

/// The `429 Too Many Requests` status code.
const TOO_MANY_REQUESTS: u16 = 429;

/// The observer-shared watch topology — kopf's `insights.namespaces` and
/// `insights.watched_resources`, initialized from the startup resolution and
/// revised by the observers. `BTreeSet` iteration keeps every emitted diff
/// in a stable order.
struct Topology {
    /// The informer scopes (`Some(namespace)` per watched namespace; the
    /// cluster-wide operator's single `None`).
    scopes: BTreeSet<Option<String>>,
    /// The watched selectors the cluster currently serves.
    served: BTreeSet<ResourceSelector>,
}

/// The observers' inputs: the operator's client plus the startup-resolved
/// watch topology they keep live.
pub struct ObservationSpec {
    /// The kube client (the operator's own credentials — the chart's
    /// namespaces/CRDs get+list+watch grants).
    pub client: kube::Client,
    /// The operator's `--namespace` values (kopf's patterns; empty = the
    /// cluster-wide operator).
    pub watched_namespaces: Vec<String>,
    /// The startup-resolved informer scopes.
    pub scopes: Vec<Option<String>>,
    /// Every selector the operator reconciles, served or not (the resource
    /// observer rescans exactly those).
    pub watched: Vec<ResourceSelector>,
    /// The startup-served selectors.
    pub served: Vec<ResourceSelector>,
    /// The injected clock: the observer's reconnect backoff is a real-time
    /// wait in kopf (`infinite_watch`'s `reconnect_backoff`), so it routes
    /// through the clock rather than `tokio::time` and stays virtual under a
    /// simulated one.
    pub clock: EngineClock,
}

/// Spawn the kopf-equivalent observers and return their tasks.
///
/// Changes arrive on `topology` for the engine. An API failure other than
/// 403, 410, or 429 is recorded in `fatal` and triggers `shutdown`; the
/// composition returns that error after the engine drains. The tasks park until shutdown —
/// abort them once the run ends.
pub fn spawn_observers(
    spec: ObservationSpec,
    topology: mpsc::UnboundedSender<TopologyChange>,
    shutdown: Shutdown,
    fatal: Rc<RefCell<Option<RunError>>>,
) -> Vec<tokio::task::JoinHandle<()>> {
    let state = Rc::new(RefCell::new(Topology {
        scopes: spec.scopes.into_iter().collect(),
        served: spec.served.into_iter().collect(),
    }));
    let mut tasks = Vec::new();

    // kopf observes namespaces only for a namespaced operator (`not
    // clusterwide`); the cluster-wide operator's single `None` scope already
    // sees everything.
    if !spec.watched_namespaces.is_empty() {
        let observer = namespace_observer(
            spec.client.clone(),
            spec.watched_namespaces.clone(),
            Rc::clone(&state),
            topology.clone(),
            shutdown.clone(),
            Rc::clone(&fatal),
            spec.clock.clone(),
        );
        tasks.push(tokio::task::spawn_local(observer));
    }

    let observer = resource_observer(
        spec.client.clone(),
        spec.watched,
        state,
        topology,
        shutdown,
        fatal,
        spec.clock,
    );
    tasks.push(tokio::task::spawn_local(observer));
    tasks
}

/// The namespace observer: watch the namespaces cluster-wide and revise the
/// scope set on every event.
async fn namespace_observer(
    client: kube::Client,
    patterns: Vec<String>,
    state: Rc<RefCell<Topology>>,
    topology: mpsc::UnboundedSender<TopologyChange>,
    shutdown: Shutdown,
    fatal: Rc<RefCell<Option<RunError>>>,
    clock: EngineClock,
) {
    let request_clock = clock.clone();
    let informer_client = client.clone();
    crate::operator::engine::client::with_observation_retries(
        &client.clone(),
        &request_clock,
        |client| async move {
            let (tx, mut rx) = mpsc::channel::<InformerEvent>(INFORMER_CHANNEL_CAPACITY);
            let source: Rc<dyn EventSource> = Rc::new(KubeEventSource::new(
                client.clone(),
                ResourceSelector::namespaces(),
                None,
            ));
            let driver = {
                let shutdown = shutdown.clone();
                tokio::task::spawn_local(drive_observation(
                    source,
                    tx,
                    shutdown,
                    fatal,
                    NAMESPACE_WATCH_FORBIDDEN,
                    clock,
                ))
            };
            let mut listed_namespaces = None;
            loop {
                tokio::select! {
                    () = shutdown.wait() => break,
                    event = rx.recv() => {
                        let Some(event) = event else { break };
                        for change in revise_namespace_observation(
                            &informer_client,
                            &patterns,
                            &state,
                            &mut listed_namespaces,
                            event.kind,
                        ) {
                            let _ = topology.send(change);
                        }
                    }
                }
            }
            driver.abort();
        },
    )
    .await;
}

/// The resource observer: watch the CRDs and rescan the changed API group on
/// every event.
async fn resource_observer(
    client: kube::Client,
    watched: Vec<ResourceSelector>,
    state: Rc<RefCell<Topology>>,
    topology: mpsc::UnboundedSender<TopologyChange>,
    shutdown: Shutdown,
    fatal: Rc<RefCell<Option<RunError>>>,
    clock: EngineClock,
) {
    let request_clock = clock.clone();
    let informer_client = client.clone();
    crate::operator::engine::client::with_observation_retries(&client.clone(), &request_clock, |client| async move {
    let (tx, mut rx) = mpsc::channel::<InformerEvent>(INFORMER_CHANNEL_CAPACITY);
    let source: Rc<dyn EventSource> = Rc::new(KubeEventSource::new(
        client.clone(),
        ResourceSelector::crds(),
        None,
    ));
    let driver = {
        let shutdown = shutdown.clone();
        tokio::task::spawn_local(drive_observation(
            source,
            tx,
            shutdown.clone(),
            fatal.clone(),
            RESOURCE_WATCH_FORBIDDEN,
            clock,
        ))
    };
    loop {
        tokio::select! {
            () = shutdown.wait() => break,
            event = rx.recv() => {
                let Some(event) = event else { break };
                // A listing boundary (kube's `Init`/`InitDone`) carries no
                // object to rescan.
                let InformerEventKind::Object(raw) = event.kind else {
                    continue;
                };
                // kopf rescans the event's whole group
                // (`process_discovered_resource_event`: the apiserver's
                // discovery documents are the source of truth, not the CRD
                // object).
                let Some(group) = raw
                    .body
                    .pointer("/spec/group")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                else {
                    continue;
                };
                let changes = tokio::select! {
                    () = shutdown.wait() => break,
                    changes = rescan_group(&client, &informer_client, &group, &watched, &state, &fatal, &shutdown) => changes,
                };
                for change in changes {
                    let _ = topology.send(change);
                }
                if shutdown.is_triggered() {
                    break;
                }
            }
        }
    }
    driver.abort();
    }).await;
}

/// Drive one observation stream into `out`, applying kopf's observer
/// failure semantics (the module doc). Returns when the observer is over:
/// shutdown, a parked permission fallback, or a fatal API/provider error. A `429`
/// is throttling, not a failure: the stream reconnects after the next
/// [`THROTTLE_BACKOFFS`] step.
async fn drive_observation(
    source: Rc<dyn EventSource>,
    out: mpsc::Sender<InformerEvent>,
    shutdown: Shutdown,
    fatal: Rc<RefCell<Option<RunError>>>,
    forbidden_warning: &'static str,
    clock: EngineClock,
) {
    // Consecutive 429s seen; any other stream end resets the schedule.
    let mut throttled: usize = 0;
    loop {
        let end = source.clone().run(out.clone(), shutdown.wait()).await;
        let is_throttled = matches!(&end, SourceEnd::Failed(EngineError::Api(rejection)) if rejection.code == TOO_MANY_REQUESTS);
        let backoff = if is_throttled {
            let step = THROTTLE_BACKOFFS[throttled.min(THROTTLE_BACKOFFS.len() - 1)];
            throttled = throttled.saturating_add(1);
            step
        } else {
            throttled = 0;
            RECONNECT_BACKOFF
        };
        match end {
            SourceEnd::Shutdown => return,
            SourceEnd::WatchError(EngineError::Api(rejection)) if rejection.code == 410 => {}
            SourceEnd::WatchError(error) => {
                *fatal.borrow_mut() = Some(RunError::Observation(error.to_string()));
                shutdown.trigger();
                return;
            }
            SourceEnd::Failed(EngineError::Api(rejection)) if rejection.is_forbidden() => {
                tracing::warn!(
                    warning = %forbidden_warning,
                    "watch forbidden; parking the observer"
                );
                // kopf parks forever: `await asyncio.Event().wait()` — the
                // startup-resolved topology is final.
                shutdown.wait().await;
                return;
            }
            SourceEnd::Failed(EngineError::Api(rejection)) if rejection.code == 410 => {
                // kopf's `continuous_watch`: a 410 is the resource version
                // expiring — restart the stream from a fresh listing, never
                // fatal ("This is normal").
                // KubeEventSource resets HTTP-expired cursors explicitly;
                // kube-runtime itself resets ERROR-record expiry. The
                // reconnect below therefore opens a fresh listing.
                tracing::debug!(%rejection, "observation resource version expired; relisting");
            }
            SourceEnd::Failed(EngineError::Api(rejection))
                if rejection.code == TOO_MANY_REQUESTS =>
            {
                // kopf's `infinite_watch`: "This
                // stream is not allowed to fail, unlike other regular
                // requests" — throttling never takes the operator down.
                tracing::warn!(
                    %rejection,
                    backoff_secs = backoff.as_secs(),
                    "observation stream throttled; reconnecting"
                );
            }
            SourceEnd::Failed(
                error @ (EngineError::Api(_)
                | EngineError::StateDecode(_)
                | EngineError::CredentialProvider(_)),
            ) => {
                // A kopf root task failure: the operator goes down rather
                // than reconciling a frozen topology.
                tracing::error!(%error, "cluster observation failed");
                *fatal.borrow_mut() = Some(RunError::Observation(error.to_string()));
                shutdown.trigger();
                return;
            }
            SourceEnd::Failed(error @ EngineError::Transport(_)) => {
                // kopf's infinite_watch reconnects on network errors.
                tracing::debug!(%error, "observation stream failed; reconnecting");
            }
            SourceEnd::Failed(EngineError::Shutdown) => return,
            SourceEnd::Ended => {}
        }
        let cancelled = tokio::select! {
            () = shutdown.wait() => true,
            () = clock.sleep(backoff) => false,
        };
        if cancelled {
            return;
        }
    }
}

/// Track authoritative namespace listing boundaries. A completed relist can
/// remove scopes whose namespaces vanished while the watch was down without
/// fabricating a DELETED event. Topology removal goes through the engine's
/// accepted-backlog barrier and ordered worker retirement.
fn revise_namespace_observation(
    client: &kube::Client,
    patterns: &[String],
    state: &Rc<RefCell<Topology>>,
    listing: &mut Option<BTreeSet<String>>,
    kind: InformerEventKind,
) -> Vec<TopologyChange> {
    match kind {
        InformerEventKind::WatchConnected => Vec::new(),
        InformerEventKind::ListingStart => {
            *listing = Some(BTreeSet::new());
            Vec::new()
        }
        InformerEventKind::Object(raw) => {
            if raw.event_type.is_none()
                && let Some(listed) = listing
                && let Some(name) = raw.body.pointer("/metadata/name").and_then(Value::as_str)
            {
                listed.insert(name.to_owned());
            }
            revise_namespace(client, patterns, state, raw.event_type, &raw.body)
        }
        InformerEventKind::ListingDone => {
            let Some(listed) = listing.take() else {
                return Vec::new();
            };
            let absent: Vec<String> = state
                .borrow()
                .scopes
                .iter()
                .filter_map(Option::as_ref)
                .filter(|name| !listed.contains(*name))
                .cloned()
                .collect();
            absent
                .into_iter()
                .flat_map(|name| revise_namespace_scope(client, state, name, false))
                .collect()
        }
    }
}

/// kopf's `revise_namespaces` for one namespace event (over
/// `is_deleted`/`get_blockers`): a namespace matching any watch pattern joins
/// the set; a deleted one leaves it — unless its deletion is blocked (a
/// terminating namespace with active conditions keeps its watchers). The
/// emitted diff adds or removes one informer per currently-served selector.
fn revise_namespace(
    client: &kube::Client,
    patterns: &[String],
    state: &Rc<RefCell<Topology>>,
    event_type: Option<crate::operator::engine::watch::WatchEventType>,
    body: &Value,
) -> Vec<TopologyChange> {
    let Some(name) = body
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Vec::new();
    };
    let matched = patterns
        .iter()
        .any(|pattern| namespace_pattern::matches(&name, pattern));
    let has_conditions = body
        .pointer("/status/conditions")
        .and_then(Value::as_array)
        .is_some_and(|conditions| !conditions.is_empty());
    let deleted = event_type == Some(crate::operator::engine::watch::WatchEventType::Deleted)
        || (body.pointer("/metadata/deletionTimestamp").is_some() && has_conditions);
    let blockers = body
        .pointer("/status/conditions")
        .and_then(Value::as_array)
        .map(|conditions| {
            conditions
                .iter()
                .filter(|condition| condition.get("status").and_then(Value::as_str) == Some("True"))
                .count()
        })
        .unwrap_or(0);
    let added = if deleted && blockers > 0 {
        tracing::debug!(namespace = %name, "namespace termination pending; still watched");
        return Vec::new();
    } else if deleted {
        false
    } else if matched {
        true
    } else {
        return Vec::new();
    };
    revise_namespace_scope(client, state, name, added)
}

fn revise_namespace_scope(
    client: &kube::Client,
    state: &Rc<RefCell<Topology>>,
    name: String,
    added: bool,
) -> Vec<TopologyChange> {
    let mut state = state.borrow_mut();
    let changed = if added {
        state.scopes.insert(Some(name.clone()))
    } else {
        state.scopes.remove(&Some(name.clone()))
    };
    if !changed {
        return Vec::new();
    }
    state
        .served
        .iter()
        .map(|selector| {
            let key: TopologyKey = (selector.clone(), Some(name.clone()));
            if added {
                TopologyChange::Add {
                    source: Rc::new(KubeEventSource::new(
                        client.clone(),
                        selector.clone(),
                        Some(name.clone()),
                    )),
                    key,
                }
            } else {
                TopologyChange::Remove { key }
            }
        })
        .collect()
}

/// kopf's `process_discovered_resource_event`: rescan the changed group and
/// revise the served set. Only groups carrying a
/// watched selector can change the matrix; other CRDs are noise the
/// apiserver watch delivers anyway. A scan failure is a kopf root-task
/// failure (the observer re-raises), so it is reported through `fatal` and
/// triggers shutdown.
async fn rescan_group(
    client: &kube::Client,
    informer_client: &kube::Client,
    group: &str,
    watched: &[ResourceSelector],
    state: &Rc<RefCell<Topology>>,
    fatal: &Rc<RefCell<Option<RunError>>>,
    shutdown: &Shutdown,
) -> Vec<TopologyChange> {
    // One discovery document per distinct version of the group, however
    // many selectors share it — the startup scan's shape (`served_selectors`).
    let versions: BTreeSet<&str> = watched
        .iter()
        .filter(|selector| selector.group == group)
        .map(|selector| selector.version.as_str())
        .collect();
    if versions.is_empty() {
        return Vec::new();
    }
    let mut documents: BTreeMap<&str, Option<Vec<String>>> = BTreeMap::new();
    for version in versions {
        match crate::operator::engine::client::served_plurals(client, group, version).await {
            Ok(plurals) => {
                documents.insert(version, plurals);
            }
            Err(error) => {
                tracing::error!(%error, group, "resource rescan failed");
                *fatal.borrow_mut() = Some(RunError::Observation(error.to_string()));
                shutdown.trigger();
                return Vec::new();
            }
        }
    }
    let mut changes = Vec::new();
    {
        let mut state = state.borrow_mut();
        for selector in watched.iter().filter(|selector| selector.group == group) {
            let served_now = documents
                .get(selector.version.as_str())
                .is_some_and(|plurals| {
                    plurals
                        .as_ref()
                        .is_some_and(|plurals| plurals.contains(&selector.plural))
                });
            let was_served = state.served.contains(selector);
            match (was_served, served_now) {
                (false, true) => {
                    state.served.insert(selector.clone());
                    for scope in &state.scopes {
                        changes.push(TopologyChange::Add {
                            source: Rc::new(KubeEventSource::new(
                                informer_client.clone(),
                                selector.clone(),
                                scope.clone(),
                            )),
                            key: (selector.clone(), scope.clone()),
                        });
                    }
                }
                (true, false) => {
                    state.served.remove(selector);
                    for scope in &state.scopes {
                        changes.push(TopologyChange::Remove {
                            key: (selector.clone(), scope.clone()),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    changes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::engine::watch::WatchEventType;

    /// A client that never connects: the revise functions only use it to
    /// construct (not drive) informer sources.
    fn unused_client() -> kube::Client {
        // The rustls connector is built eagerly, even for an http URL.
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
            .expect("a client for an unreachable endpoint still constructs")
    }

    fn namespace_body(name: &str) -> Value {
        serde_json::json!({
            "apiVersion": "v1",
            "kind": "Namespace",
            "metadata": {"name": name},
        })
    }

    fn topology(scopes: &[&str], served: &[ResourceSelector]) -> Rc<RefCell<Topology>> {
        Rc::new(RefCell::new(Topology {
            scopes: scopes.iter().map(|name| Some((*name).to_owned())).collect(),
            served: served.iter().cloned().collect(),
        }))
    }

    /// The revisions a namespace event drives, as (selector plural,
    /// namespace, added?) triples in stable order.
    fn diff(changes: &[TopologyChange]) -> Vec<(String, String, bool)> {
        changes
            .iter()
            .map(|change| match change {
                TopologyChange::Add { key, .. } => {
                    (key.0.plural.clone(), key.1.clone().expect("scoped"), true)
                }
                TopologyChange::Remove { key } => {
                    (key.0.plural.clone(), key.1.clone().expect("scoped"), false)
                }
            })
            .collect()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_matching_namespace_joins_and_a_deleted_one_leaves() {
        // kopf's revise_namespaces: matched namespaces are added, deleted
        // ones discarded.
        let client = unused_client();
        let patterns = vec!["team-*".to_owned()];
        let served = vec![
            ResourceSelector::aiperf_jobs(),
            ResourceSelector::aiperf_sweeps(),
        ];
        let state = topology(&["team-a"], &served);

        let changes = revise_namespace(
            &client,
            &patterns,
            &state,
            Some(WatchEventType::Added),
            &namespace_body("team-b"),
        );
        assert_eq!(
            diff(&changes),
            vec![
                ("aiperfjobs".to_owned(), "team-b".to_owned(), true),
                ("aiperfsweeps".to_owned(), "team-b".to_owned(), true),
            ],
            "one informer per served selector joins the new scope"
        );
        // A repeated event is idempotent (the matrix is a set).
        let again = revise_namespace(
            &client,
            &patterns,
            &state,
            Some(WatchEventType::Added),
            &namespace_body("team-b"),
        );
        assert!(again.is_empty(), "re-adding a watched namespace is a no-op");

        // A non-matching namespace never enters the set.
        let unmatched = revise_namespace(
            &client,
            &patterns,
            &state,
            Some(WatchEventType::Added),
            &namespace_body("other"),
        );
        assert!(unmatched.is_empty());

        let removed = revise_namespace(
            &client,
            &patterns,
            &state,
            Some(WatchEventType::Deleted),
            &namespace_body("team-a"),
        );
        assert_eq!(
            diff(&removed),
            vec![
                ("aiperfjobs".to_owned(), "team-a".to_owned(), false),
                ("aiperfsweeps".to_owned(), "team-a".to_owned(), false),
            ],
            "a deleted namespace's informers stop, kopf's terminate_redundancies"
        );
        assert!(
            state.borrow().scopes.contains(&Some("team-b".to_owned())),
            "other scopes are untouched"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_terminating_namespace_with_blockers_keeps_its_watchers() {
        // kopf's is_deleted/get_blockers: a
        // deletionTimestamp with status conditions marks deletion; a
        // True-status condition blocks it, and the namespace stays watched.
        let client = unused_client();
        let patterns = vec!["team-*".to_owned()];
        let state = topology(&["team-a"], &[ResourceSelector::aiperf_jobs()]);
        let mut terminating = namespace_body("team-a");
        terminating["metadata"]["deletionTimestamp"] = serde_json::json!("2026-10-26T00:00:00Z");
        terminating["status"]["conditions"] = serde_json::json!([
            {"type": "NamespaceContentRemaining", "status": "True", "reason": "SomeResourcesRemain"},
        ]);
        let kept = revise_namespace(
            &client,
            &patterns,
            &state,
            Some(WatchEventType::Modified),
            &terminating,
        );
        assert!(kept.is_empty(), "a blocked deletion keeps the scope");

        // Conditions present but none True: the deletion proceeds.
        terminating["status"]["conditions"] = serde_json::json!([
            {"type": "NamespaceContentRemaining", "status": "False"},
        ]);
        let removed = revise_namespace(
            &client,
            &patterns,
            &state,
            Some(WatchEventType::Modified),
            &terminating,
        );
        assert_eq!(
            diff(&removed),
            vec![("aiperfjobs".to_owned(), "team-a".to_owned(), false)]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_listed_matching_namespace_is_applied() {
        // The observer revises on its own listing (event type None), closing
        // the gap between the startup listing and this stream's listing.
        let client = unused_client();
        let patterns = vec!["team-*".to_owned()];
        let state = topology(&["team-a"], &[ResourceSelector::aiperf_jobs()]);
        let changes = revise_namespace(&client, &patterns, &state, None, &namespace_body("team-b"));
        assert_eq!(
            diff(&changes),
            vec![("aiperfjobs".to_owned(), "team-b".to_owned(), true)]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn interrupted_namespace_listings_do_not_remove_scopes() {
        let client = unused_client();
        let patterns = vec!["team-*".to_owned()];
        let state = topology(&["team-a", "team-b"], &[ResourceSelector::aiperf_jobs()]);
        let mut listing = None;
        for kind in [
            InformerEventKind::ListingDone,
            InformerEventKind::ListingStart,
            InformerEventKind::Object(crate::operator::engine::watch::RawEvent {
                event_type: None,
                body: namespace_body("team-a"),
            }),
            InformerEventKind::ListingStart,
        ] {
            assert!(
                revise_namespace_observation(&client, &patterns, &state, &mut listing, kind)
                    .is_empty()
            );
            assert_eq!(
                state.borrow().scopes.len(),
                2,
                "only InitDone authorizes absent-scope removal"
            );
        }
        // The replacement listing supersedes the interrupted set, rather than
        // treating team-a as present just because the earlier attempt saw it.
        let changes = revise_namespace_observation(
            &client,
            &patterns,
            &state,
            &mut listing,
            InformerEventKind::ListingDone,
        );
        assert_eq!(
            diff(&changes),
            vec![
                ("aiperfjobs".to_owned(), "team-a".to_owned(), false),
                ("aiperfjobs".to_owned(), "team-b".to_owned(), false)
            ]
        );
    }

    struct NamespaceRelistSource {
        runs: std::cell::Cell<usize>,
        in_stream_expiry: bool,
    }

    impl EventSource for NamespaceRelistSource {
        fn run(
            self: Rc<Self>,
            out: mpsc::Sender<InformerEvent>,
            shutdown: std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = SourceEnd>>> {
            Box::pin(async move {
                let run = self.runs.get() + 1;
                self.runs.set(run);
                let mut kinds = vec![
                    InformerEventKind::ListingStart,
                    InformerEventKind::Object(crate::operator::engine::watch::RawEvent {
                        event_type: None,
                        body: namespace_body("team-a"),
                    }),
                ];
                if run == 1 {
                    kinds.push(InformerEventKind::Object(
                        crate::operator::engine::watch::RawEvent {
                            event_type: None,
                            body: namespace_body("team-b"),
                        },
                    ));
                }
                kinds.push(InformerEventKind::ListingDone);
                for kind in kinds {
                    if out
                        .send(InformerEvent {
                            resource: ResourceSelector::namespaces(),
                            scope: None,
                            kind,
                        })
                        .await
                        .is_err()
                    {
                        return SourceEnd::Ended;
                    }
                }
                if run == 1 {
                    let error = EngineError::Api(crate::operator::engine::error::ApiRejection {
                        code: 410,
                        reason: "Expired".to_owned(),
                    });
                    if self.in_stream_expiry {
                        SourceEnd::WatchError(error)
                    } else {
                        SourceEnd::Failed(error)
                    }
                } else {
                    shutdown.await;
                    SourceEnd::Shutdown
                }
            })
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn namespace_relist_after_expiry_removes_disappeared_scope_without_deleted_event() {
        for in_stream_expiry in [false, true] {
            let client = unused_client();
            let patterns = vec!["team-*".to_owned()];
            let state = topology(
                &["team-a", "team-b"],
                &[
                    ResourceSelector::aiperf_jobs(),
                    ResourceSelector::aiperf_sweeps(),
                ],
            );
            let simulated = Rc::new(aiperf_core::clock::SimClock::new());
            let clock = EngineClock::simulated(simulated.clone(), 0).unwrap();
            let shutdown = Shutdown::default();
            let fatal = Rc::new(RefCell::new(None));
            let source = Rc::new(NamespaceRelistSource {
                runs: std::cell::Cell::new(0),
                in_stream_expiry,
            });
            let (tx, mut rx) = mpsc::channel(16);
            let driver = drive_observation(
                source.clone(),
                tx,
                shutdown.clone(),
                fatal.clone(),
                NAMESPACE_WATCH_FORBIDDEN,
                clock,
            );
            let consume = async {
                let mut listing = None;
                let mut raw_types = Vec::new();
                for _ in 0..4 {
                    let event = rx.recv().await.unwrap();
                    if let InformerEventKind::Object(raw) = &event.kind {
                        raw_types.push(raw.event_type);
                    }
                    assert!(
                        revise_namespace_observation(
                            &client,
                            &patterns,
                            &state,
                            &mut listing,
                            event.kind
                        )
                        .is_empty()
                    );
                }
                assert_eq!(source.runs.get(), 1);
                assert_eq!(state.borrow().scopes.len(), 2);
                let backoff = simulated
                    .next_event_time()
                    .expect("injected reconnect delay");
                assert_eq!(
                    backoff, 100_000_000,
                    "retain the observer reconnect schedule"
                );
                simulated.advance_to(backoff);
                let mut changes = Vec::new();
                for index in 0..3 {
                    let event = rx.recv().await.unwrap();
                    if let InformerEventKind::Object(raw) = &event.kind {
                        raw_types.push(raw.event_type);
                    }
                    changes.extend(revise_namespace_observation(
                        &client,
                        &patterns,
                        &state,
                        &mut listing,
                        event.kind,
                    ));
                    if index < 2 {
                        assert!(state.borrow().scopes.contains(&Some("team-b".to_owned())));
                    }
                }
                assert_eq!(
                    diff(&changes),
                    vec![
                        ("aiperfjobs".to_owned(), "team-b".to_owned(), false),
                        ("aiperfsweeps".to_owned(), "team-b".to_owned(), false)
                    ]
                );
                assert_eq!(
                    raw_types,
                    vec![None, None, None],
                    "no synthetic DELETED record"
                );
                assert_eq!(
                    state.borrow().scopes,
                    BTreeSet::from([Some("team-a".to_owned())])
                );
                assert!(fatal.borrow().is_none());
                shutdown.trigger();
            };
            tokio::join!(driver, consume);
        }
    }

    /// A source whose first run fails with a scripted API rejection; later
    /// runs park until shutdown. Every run announces itself on `runs`.
    struct FailOnceSource {
        code: u16,
        runs: mpsc::UnboundedSender<usize>,
        count: Rc<RefCell<usize>>,
    }

    impl EventSource for FailOnceSource {
        fn run(
            self: Rc<Self>,
            _out: mpsc::Sender<InformerEvent>,
            shutdown: std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = SourceEnd>>> {
            let source = self.clone();
            Box::pin(async move {
                let run = {
                    let mut count = source.count.borrow_mut();
                    *count += 1;
                    *count
                };
                let _ = source.runs.send(run);
                if run == 1 {
                    return SourceEnd::Failed(EngineError::Api(
                        crate::operator::engine::error::ApiRejection {
                            code: source.code,
                            reason: "scripted".to_owned(),
                        },
                    ));
                }
                shutdown.await;
                SourceEnd::Shutdown
            })
        }
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_gone_rejection_reconnects_instead_of_failing_the_operator() {
        // kopf's continuous_watch restarts on a 410;
        // the observer relists rather than taking the operator down.
        let (tx, _rx) = mpsc::channel(INFORMER_CHANNEL_CAPACITY);
        let (runs, mut ran) = mpsc::unbounded_channel();
        let source: Rc<dyn EventSource> = Rc::new(FailOnceSource {
            code: 410,
            runs,
            count: Rc::new(RefCell::new(0)),
        });
        let shutdown = Shutdown::default();
        let fatal: Rc<RefCell<Option<RunError>>> = Rc::new(RefCell::new(None));
        let simulated = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(Rc::clone(&simulated), 0).expect("clock");
        let driver = drive_observation(
            source,
            tx,
            shutdown.clone(),
            Rc::clone(&fatal),
            NAMESPACE_WATCH_FORBIDDEN,
            clock,
        );
        let assertions = async {
            assert_eq!(ran.recv().await, Some(1));
            // The reconnect backoff is a real-time wait in kopf, so it rides
            // the injected clock: wait for the driver to park on it, then
            // elapse it rather than sleeping for real.
            while simulated.next_event_time().is_none() {
                tokio::task::yield_now().await;
            }
            simulated.advance_to(simulated.next_event_time().expect("backoff registered"));
            assert_eq!(ran.recv().await, Some(2), "a 410 relists the stream");
            assert!(fatal.borrow().is_none(), "a 410 is not fatal");
            assert!(!shutdown.is_triggered());
            shutdown.trigger();
        };
        tokio::join!(driver, assertions);
    }

    /// A source whose first `failures` runs fail with a scripted API
    /// rejection; later runs park until shutdown. Every run announces itself
    /// on `runs`.
    struct FailingSource {
        code: u16,
        failures: usize,
        runs: mpsc::UnboundedSender<usize>,
        count: Rc<RefCell<usize>>,
    }

    impl EventSource for FailingSource {
        fn run(
            self: Rc<Self>,
            _out: mpsc::Sender<InformerEvent>,
            shutdown: std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = SourceEnd>>> {
            let source = self.clone();
            Box::pin(async move {
                let run = {
                    let mut count = source.count.borrow_mut();
                    *count += 1;
                    *count
                };
                let _ = source.runs.send(run);
                if run <= source.failures {
                    return SourceEnd::Failed(EngineError::Api(
                        crate::operator::engine::error::ApiRejection {
                            code: source.code,
                            reason: "scripted".to_owned(),
                        },
                    ));
                }
                shutdown.await;
                SourceEnd::Shutdown
            })
        }
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_throttled_watch_reconnects_on_bounded_backoff_instead_of_failing() {
        // kopf's infinite_watch swallows APITooManyRequestsError
        // ("This stream is not allowed to fail"), after
        // its per-request retries on `networking.error_backoffs`. A
        // persistent 429 steps through that schedule and holds at its last
        // (bounded) step; the operator never goes down.
        let failures = THROTTLE_BACKOFFS.len() + 2;
        let (tx, _rx) = mpsc::channel(INFORMER_CHANNEL_CAPACITY);
        let (runs, mut ran) = mpsc::unbounded_channel();
        let source: Rc<dyn EventSource> = Rc::new(FailingSource {
            code: 429,
            failures,
            runs,
            count: Rc::new(RefCell::new(0)),
        });
        let shutdown = Shutdown::default();
        let fatal: Rc<RefCell<Option<RunError>>> = Rc::new(RefCell::new(None));
        let simulated = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(Rc::clone(&simulated), 0).expect("clock");
        let driver = drive_observation(
            source,
            tx,
            shutdown.clone(),
            Rc::clone(&fatal),
            NAMESPACE_WATCH_FORBIDDEN,
            clock,
        );
        let assertions = async {
            let mut waits = Vec::new();
            for run in 1..=failures {
                assert_eq!(ran.recv().await, Some(run));
                assert!(fatal.borrow().is_none(), "a 429 is not fatal");
                assert!(!shutdown.is_triggered(), "a 429 never stops the operator");
                while simulated.next_event_time().is_none() {
                    tokio::task::yield_now().await;
                }
                let due = simulated.next_event_time().expect("backoff registered");
                waits.push(Duration::from_nanos(
                    u64::try_from(due - simulated.now_ns()).expect("a future deadline"),
                ));
                simulated.advance_to(due);
            }
            assert_eq!(
                ran.recv().await,
                Some(failures + 1),
                "the stream reconnects once throttling clears"
            );
            let mut expected = THROTTLE_BACKOFFS.to_vec();
            expected.extend([THROTTLE_BACKOFFS[THROTTLE_BACKOFFS.len() - 1]; 2]);
            assert_eq!(
                waits, expected,
                "consecutive 429s step through kopf's error_backoffs and hold at the cap"
            );
            assert!(fatal.borrow().is_none());
            shutdown.trigger();
        };
        tokio::join!(driver, assertions);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn kube_observation_recovers_from_http_429_and_delivers_topology() {
        // Exercise the actual kube-runtime list/watch -> EngineError ->
        // observation supervisor boundary, not just a scripted SourceEnd.
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        fake.reply(
            Some("GET"),
            Some("/api/v1/namespaces"),
            429,
            serde_json::json!({
                "apiVersion": "v1", "kind": "Status", "status": "Failure",
                "code": 429, "reason": "TooManyRequests", "message": "throttled",
            }),
        );
        fake.insert(
            "",
            "v1",
            "namespaces",
            "",
            "team-b",
            namespace_body("team-b"),
        );
        let client = fake.client();
        let (tx, mut rx) = mpsc::channel(INFORMER_CHANNEL_CAPACITY);
        let shutdown = Shutdown::default();
        let fatal = Rc::new(RefCell::new(None));
        let simulated = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(Rc::clone(&simulated), 0).expect("clock");
        let driver =
            crate::operator::engine::client::with_observation_retries(&client, &clock, |client| {
                let source: Rc<dyn EventSource> = Rc::new(KubeEventSource::new(
                    client,
                    ResourceSelector::namespaces(),
                    None,
                ));
                drive_observation(
                    source,
                    tx,
                    shutdown.clone(),
                    Rc::clone(&fatal),
                    NAMESPACE_WATCH_FORBIDDEN,
                    clock.clone(),
                )
            });
        let assertions = async {
            while simulated.next_event_time().is_none() {
                assert!(
                    fatal.borrow().is_none(),
                    "HTTP 429 must not kill observation"
                );
                tokio::task::yield_now().await;
            }
            assert_eq!(fake.requests().len(), 1, "no reconnect before backoff");
            let due = simulated.next_event_time().expect("backoff registered");
            assert_eq!(due - simulated.now_ns(), 1_000_000_000);
            assert!(!shutdown.is_triggered());
            simulated.advance_to(due);
            let raw = loop {
                let event = rx.recv().await.expect("observer remains live");
                if let InformerEventKind::Object(raw) = event.kind {
                    break raw;
                }
            };
            let state = topology(&["team-a"], &[ResourceSelector::aiperf_jobs()]);
            let changes = revise_namespace(
                &client,
                &["team-*".to_owned()],
                &state,
                raw.event_type,
                &raw.body,
            );
            assert_eq!(
                diff(&changes),
                vec![("aiperfjobs".to_owned(), "team-b".to_owned(), true)]
            );
            assert!(fatal.borrow().is_none());
            assert!(!shutdown.is_triggered());
            shutdown.trigger();
        };
        tokio::join!(driver, assertions);
        assert_eq!(fake.trace()[0].2, 429);
        assert_eq!(fake.trace()[1].2, 200);
    }

    struct WatchErrorSource;

    impl EventSource for WatchErrorSource {
        fn run(
            self: Rc<Self>,
            _out: mpsc::Sender<InformerEvent>,
            _shutdown: std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = SourceEnd>>> {
            Box::pin(async {
                SourceEnd::WatchError(EngineError::Api(
                    crate::operator::engine::error::ApiRejection {
                        code: 429,
                        reason: "TooManyRequests".to_owned(),
                    },
                ))
            })
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn in_stream_watch_error_429_is_not_an_http_retry() {
        let (tx, _rx) = mpsc::channel(INFORMER_CHANNEL_CAPACITY);
        let shutdown = Shutdown::default();
        let fatal = Rc::new(RefCell::new(None));
        let simulated = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(simulated.clone(), 0).expect("clock");
        drive_observation(
            Rc::new(WatchErrorSource),
            tx,
            shutdown.clone(),
            fatal.clone(),
            NAMESPACE_WATCH_FORBIDDEN,
            clock,
        )
        .await;
        assert!(shutdown.is_triggered());
        assert!(fatal.borrow().is_some());
        assert!(
            simulated.next_event_time().is_none(),
            "no HTTP backoff for in-stream ERROR"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn discovery_rescan_retries_503_before_changing_topology() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let path = "/apis/aiperf.nvidia.com/v1alpha1";
        fake.reply(
            Some("GET"),
            Some(path),
            503,
            serde_json::json!({
                "apiVersion":"v1", "kind":"Status", "status":"Failure", "code":503,
                "reason":"ServiceUnavailable", "message":"retry",
            }),
        );
        fake.reply(Some("GET"), Some(path), 200, serde_json::json!({
            "apiVersion":"v1", "kind":"APIResourceList", "groupVersion":"aiperf.nvidia.com/v1alpha1",
            "resources":[{"name":"aiperfjobs", "singularName":"", "namespaced":true,
                "kind":"AIPerfJob", "verbs":["get", "list", "watch"]}],
        }));
        let simulated = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(simulated.clone(), 0).expect("clock");
        let client = fake.client();
        let state = topology(&["team-a"], &[]);
        let shutdown = Shutdown::default();
        let fatal = Rc::new(RefCell::new(None));
        let operation =
            crate::operator::engine::client::with_observation_retries(&client, &clock, |scoped| {
                let client = &client;
                let state = &state;
                let fatal = &fatal;
                let shutdown = &shutdown;
                async move {
                    rescan_group(
                        &scoped,
                        client,
                        "aiperf.nvidia.com",
                        &[ResourceSelector::aiperf_jobs()],
                        state,
                        fatal,
                        shutdown,
                    )
                    .await
                }
            });
        let assertions = async {
            while simulated.next_event_time().is_none() {
                assert!(fatal.borrow().is_none());
                tokio::task::yield_now().await;
            }
            assert!(
                state.borrow().served.is_empty(),
                "failed scan must not revise topology"
            );
            assert_eq!(fake.requests().len(), 1);
            simulated.advance_to(simulated.next_event_time().expect("retry registered"));
        };
        let (changes, ()) = tokio::join!(operation, assertions);
        assert_eq!(
            diff(&changes),
            vec![("aiperfjobs".to_owned(), "team-a".to_owned(), true)]
        );
        assert!(fatal.borrow().is_none());
        assert!(!shutdown.is_triggered());
        assert_eq!(fake.requests().len(), 2);
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn any_other_api_rejection_stays_fatal() {
        // A terminal 401 delivered to this supervisor remains fatal. This
        // does not claim kopf skips its separate credential-refresh layer.
        let (tx, _rx) = mpsc::channel(INFORMER_CHANNEL_CAPACITY);
        let (runs, mut ran) = mpsc::unbounded_channel();
        let source: Rc<dyn EventSource> = Rc::new(FailOnceSource {
            code: 401,
            runs,
            count: Rc::new(RefCell::new(0)),
        });
        let shutdown = Shutdown::default();
        let fatal: Rc<RefCell<Option<RunError>>> = Rc::new(RefCell::new(None));
        let clock =
            EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock");
        let driver = drive_observation(
            source,
            tx,
            shutdown.clone(),
            Rc::clone(&fatal),
            NAMESPACE_WATCH_FORBIDDEN,
            clock,
        );
        let assertions = async {
            assert_eq!(ran.recv().await, Some(1));
        };
        tokio::join!(driver, assertions);
        assert!(shutdown.is_triggered());
        assert!(
            matches!(fatal.borrow().as_ref(), Some(RunError::Observation(_))),
            "a genuine API failure is recorded in fatal"
        );
    }
}
