// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lease-based namespace ownership (the Python AIPerf operator's `namespace_claim`).
//!
//! Ownership follows the install, not the job: a scoped operator
//! (`AIPERF_OPERATOR_ID` set) writes a `coordination.k8s.io/v1` Lease named
//! `aiperf-operator` into every namespace it watches and renews it on a
//! timer; every operator — the global one included — skips a namespace whose
//! Lease is held by a different live identity; the global operator never
//! writes a Lease and owns every namespace with no live claim.
//!
//! Ownership is only ever asserted from a resolved holder: `owns` is
//! fail-closed on a cache miss until the holder has been resolved
//! authoritatively, so a global operator never reconciles a namespace it has
//! not yet proved unclaimed. The global role is preserved through
//! `refresh_all` and `start`, which list every claim up front. An uncontended
//! listing supplies the global fallback for absent namespaces. Overlapping
//! reads cannot prove snapshot order: rival evidence denies authority, while
//! an overlapping absence cannot erase it or grant global ownership. A later
//! non-overlapping read can recover; failed background point reads retry at
//! renewal cadence on the injected monotonic clock.
//!
//! The renewal is a conditional `application/merge-patch+json` whose
//! `metadata.resourceVersion` precondition fences the read-then-write
//! window: a rival that acquires in between makes the patch fail with 409,
//! and the namespace is RELEASED, never overwritten. Every re-acquisition
//! path — a 404, an expired rival, or a non-conflict renewal failure — first
//! revokes cached ownership. Re-acquisition is always conflict-checked, and
//! failure leaves the namespace unowned rather than exposing stale authority.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::cpython_compat::repr::python_repr_str;
use serde_json::Value;
use tracing::{error, info, warn};

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::EngineError;
use crate::operator::engine::registry::FilterContext;
use crate::operator::engine::timefmt;

type NamespaceAuthorityRetryFilter = dyn Fn(&FilterContext) -> Option<Duration>;

/// Seconds between renewals: a third of the lease duration, at least 1 s.
fn renew_interval(lease_seconds: i64) -> Duration {
    let seconds = (lease_seconds as f64 / 3.0).max(1.0);
    Duration::from_secs_f64(seconds)
}

/// The Lease fields the claim algorithm reads (a view over the
/// unstructured body so the store stays transport-agnostic).
#[derive(Clone, Debug, Default)]
pub struct LeaseView {
    /// `spec.holderIdentity`.
    pub holder_identity: Option<String>,
    /// `spec.leaseDurationSeconds`.
    pub lease_duration_seconds: Option<i64>,
    /// `spec.acquireTime` (RFC 3339).
    pub acquire_time: Option<String>,
    /// `spec.renewTime` (RFC 3339).
    pub renew_time: Option<String>,
    /// `spec.leaseTransitions`.
    pub lease_transitions: i64,
    /// `metadata.resourceVersion`.
    pub resource_version: Option<String>,
}

impl LeaseView {
    /// Parse from an unstructured Lease body. A present-but-unparseable
    /// timestamp is a decode failure (matching the Python client's behavior
    /// of raising inside `read_namespaced_lease`), NOT a live lease.
    pub fn from_body(body: &Value) -> Result<LeaseView, EngineError> {
        let spec = body.get("spec").cloned().unwrap_or(Value::Null);
        let parse_time = |key: &str| -> Result<Option<String>, EngineError> {
            let Some(value) = spec.get(key) else {
                return Ok(None);
            };
            let Some(text) = value.as_str() else {
                return Err(EngineError::Transport(format!(
                    "lease spec.{key} is not a string"
                )));
            };
            if timefmt::parse_iso8601_lenient(text).is_none() {
                return Err(EngineError::Transport(format!(
                    "lease spec.{key} is not a parseable timestamp"
                )));
            }
            Ok(Some(text.to_owned()))
        };
        let metadata = body.get("metadata").cloned().unwrap_or(Value::Null);
        Ok(LeaseView {
            holder_identity: spec
                .get("holderIdentity")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            lease_duration_seconds: spec.get("leaseDurationSeconds").and_then(Value::as_i64),
            acquire_time: parse_time("acquireTime")?,
            renew_time: parse_time("renewTime")?,
            lease_transitions: spec
                .get("leaseTransitions")
                .and_then(Value::as_i64)
                .unwrap_or(0),
            resource_version: metadata
                .get("resourceVersion")
                .and_then(Value::as_str)
                .map(str::to_owned),
        })
    }
}

/// The holder identity when the lease is still live, `None` when expired or
/// holderless.
///
/// Expired means `renewTime + leaseDurationSeconds` is in the past. A lease
/// with no renew/acquire timestamp is treated as LIVE: an unreadable
/// timestamp must not let a second operator steal a namespace. Naive
/// (offset-less) timestamps parse as UTC.
#[must_use]
pub fn lease_holder_if_live(
    lease: &LeaseView,
    default_duration: i64,
    now_utc_ns: i64,
) -> Option<String> {
    let holder = lease.holder_identity.clone()?;
    let stamp = lease
        .renew_time
        .as_deref()
        .or(lease.acquire_time.as_deref());
    let Some(stamp) = stamp else {
        return Some(holder);
    };
    let Some(stamp_ns) = timefmt::parse_iso8601_lenient(stamp) else {
        // Present but unparseable: unreadable timestamps stay live.
        return Some(holder);
    };
    // The oracle's falsy fallback
    // (`spec.lease_duration_seconds or default_duration`): a literal 0 means
    // the default duration, not an instantly-expired lease a second operator
    // could steal.
    let duration = match lease.lease_duration_seconds {
        Some(0) | None => default_duration,
        Some(seconds) => seconds,
    };
    let expires_ns = stamp_ns.saturating_add(duration.saturating_mul(1_000_000_000));
    if expires_ns < now_utc_ns {
        return None;
    }
    Some(holder)
}

/// A boxed lease-store future.
pub type LeaseFuture<'a, T> = std::pin::Pin<Box<dyn Future<Output = Result<T, EngineError>> + 'a>>;

/// The Lease CRUD surface (production: the kube client; tests: the
/// in-memory fake). All writes address `metadata.name == LEASE_NAME`.
pub trait LeaseStore {
    /// Create the Lease in the namespace.
    fn create_lease<'a>(&'a self, namespace: &'a str, body: Value) -> LeaseFuture<'a, ()>;

    /// Read the Lease.
    fn read_lease<'a>(&'a self, namespace: &'a str) -> LeaseFuture<'a, LeaseView>;

    /// Replace the Lease (carries the observed resourceVersion).
    fn replace_lease<'a>(&'a self, namespace: &'a str, body: Value) -> LeaseFuture<'a, ()>;

    /// Conditional merge-patch the Lease (`application/merge-patch+json`
    /// with the observed resourceVersion precondition).
    fn merge_patch_lease<'a>(&'a self, namespace: &'a str, patch: &'a Value)
    -> LeaseFuture<'a, ()>;

    /// List every `aiperf-operator` Lease in the cluster as
    /// (namespace, view) pairs.
    fn list_leases(&self) -> LeaseFuture<'_, Vec<(String, LeaseView)>>;
}

/// Raised when another operator holds a live claim on a namespace.
///
/// The message matches the Python `NamespaceClaimConflict` verbatim — it is
/// the operator's startup failure text, and Python renders both names with
/// `repr()`, so the Display impl goes through
/// [`python_repr_str`] rather than a `thiserror` format string (`{:?}` would
/// render double quotes where Python renders single ones).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamespaceClaimConflict {
    /// The contested namespace.
    pub namespace: String,
    /// The identity holding the live claim.
    pub holder: String,
}

impl std::fmt::Display for NamespaceClaimConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "namespace {} is claimed by operator {}; uninstall that operator or give \
             this one a different set of watch namespaces",
            python_repr_str(&self.namespace),
            python_repr_str(&self.holder)
        )
    }
}

impl std::error::Error for NamespaceClaimConflict {}

/// Claim acquisition failures.
#[derive(Debug, thiserror::Error)]
pub enum ClaimError {
    /// A live rival holds the namespace.
    #[error(transparent)]
    Conflict(#[from] NamespaceClaimConflict),
    /// An apiserver or transport failure.
    #[error(transparent)]
    Api(#[from] EngineError),
    /// A scoped operator with no watch namespaces (kopf's startup
    /// `PermanentError`; the message is the verbatim startup failure text).
    #[error("{0}")]
    MisconfiguredScope(String),
}

/// Parse the namespaces the operator was told to watch from kopf-style argv
/// (`--namespace=<ns>` / `--namespace <ns>` / `-n <ns>`; empty values and
/// flag-like values dropped; an empty list means cluster-wide).
///
/// Values containing glob characters (`* ? [ {`) only warn: kopf expands
/// namespace globs, but the claim treats the value as a literal name, so no
/// Lease would be written for the matched namespaces.
#[must_use]
pub fn watched_namespaces_from_argv(argv: &[String]) -> Vec<String> {
    const GLOB_CHARS: [char; 4] = ['*', '?', '[', '{'];
    let mut namespaces: Vec<String> = Vec::new();
    let mut expecting = false;
    for arg in argv {
        if expecting {
            namespaces.push(arg.clone());
            expecting = false;
        } else if let Some(value) = arg.strip_prefix("--namespace=") {
            namespaces.push(value.to_owned());
        } else if arg == "--namespace" || arg == "-n" {
            expecting = true;
        }
    }
    let resolved: Vec<String> = namespaces
        .into_iter()
        .filter(|ns| !ns.is_empty() && !ns.starts_with('-'))
        .collect();
    for ns in &resolved {
        if ns.chars().any(|c| GLOB_CHARS.contains(&c)) {
            warn!(
                namespace = %ns,
                "watch namespace looks like a kopf namespace pattern; the claim treats it as a \
                 literal name and no Lease will be written for the namespaces it matches"
            );
        }
    }
    resolved
}

/// The three-way namespace-ownership answer.
///
/// Handler gating needs only the boolean [`NamespaceClaim::owns`] projection,
/// but neither admission nor the reconcile cycle may confuse a definite rival
/// claim with missing proof: admission treats `Unresolved` as an
/// infrastructure failure, and the reconcile cycle retries an object whose
/// authority is `Unresolved` instead of treating its cause as unmatched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NamespaceOwnershipStatus {
    /// This operator has current authority to reconcile the namespace.
    Owned,
    /// Another operator owns the namespace, or this scoped operator has no
    /// claim on its confirmed-unclaimed namespace.
    NotOwned,
    /// The current holder is unknown, so authority cannot be proved.
    Unresolved,
}

/// An in-flight LIST records exactly which point reads overlap it. Neither
/// response order nor request order proves the server's snapshot order.
#[derive(Default)]
struct ListRead {
    overlapping_points: RefCell<HashSet<String>>,
    overlapping_list: Cell<bool>,
}

/// Active reads only: their guards remove both tokens and empty namespace keys
/// on completion, error or cancellation, independently of the operator's role.
#[derive(Default)]
struct ClaimReads {
    points: HashMap<String, Vec<Rc<Cell<bool>>>>,
    lists: Vec<Rc<ListRead>>,
}

/// A reference to the tracker, not a RefCell borrow, crosses the API await.
struct PointRead<'a> {
    reads: &'a RefCell<ClaimReads>,
    namespace: &'a str,
    overlap: Rc<Cell<bool>>,
}

impl Drop for PointRead<'_> {
    fn drop(&mut self) {
        let mut reads = self.reads.borrow_mut();
        if let Some(points) = reads.points.get_mut(self.namespace) {
            points.retain(|point| !Rc::ptr_eq(point, &self.overlap));
            if points.is_empty() {
                reads.points.remove(self.namespace);
            }
        }
    }
}

struct ListReadGuard<'a> {
    reads: &'a RefCell<ClaimReads>,
    read: Rc<ListRead>,
}

impl Drop for ListReadGuard<'_> {
    fn drop(&mut self) {
        self.reads
            .borrow_mut()
            .lists
            .retain(|read| !Rc::ptr_eq(read, &self.read));
    }
}

impl ClaimReads {
    fn point<'a>(tracker: &'a RefCell<Self>, namespace: &'a str) -> PointRead<'a> {
        let overlap = Rc::new(Cell::new(false));
        let mut reads = tracker.borrow_mut();
        for read in &reads.lists {
            read.overlapping_points
                .borrow_mut()
                .insert(namespace.to_owned());
            overlap.set(true);
        }
        let points = reads.points.entry(namespace.to_owned()).or_default();
        for read in points.iter() {
            read.set(true);
            overlap.set(true);
        }
        points.push(overlap.clone());
        PointRead {
            reads: tracker,
            namespace,
            overlap,
        }
    }

    fn list(tracker: &RefCell<Self>) -> ListReadGuard<'_> {
        let listing = Rc::new(ListRead::default());
        let mut reads = tracker.borrow_mut();
        for read in &reads.lists {
            read.overlapping_list.set(true);
            listing.overlapping_list.set(true);
        }
        for (namespace, points) in &reads.points {
            for read in points {
                read.set(true);
            }
            listing
                .overlapping_points
                .borrow_mut()
                .insert(namespace.clone());
        }
        reads.lists.push(listing.clone());
        ListReadGuard {
            reads: tracker,
            read: listing,
        }
    }
}

/// The namespace-ownership state machine.
///
/// `owns()` is synchronous over an in-memory cache — the engine evaluates it
/// for every event on every object. A cache miss schedules a background
/// refresh. Scoped operators fail closed until they have claimed the namespace;
/// the global operator requires a successful cluster-wide LIST before using
/// absence as its fallback. Explicit per-namespace uncertainty from a failed or
/// overlapping read is not cache absence and cannot use that fallback. Like all
/// cached proof, a successful LIST remains subject to periodic-refresh lag.
pub struct NamespaceClaim {
    identity: String,
    lease_seconds: i64,
    store: Rc<dyn LeaseStore>,
    clock: EngineClock,
    holders: RefCell<HashMap<String, Option<String>>>,
    ownership: RefCell<HashMap<String, bool>>,
    /// Whether an uncontended successful LIST currently supplies the global
    /// fallback. Startup, failed LISTs, and ambiguous concurrent LISTs leave
    /// this gate closed; point proof alone cannot reopen it.
    listed: Cell<bool>,
    claimed: RefCell<BTreeSet<String>>,
    pending: RefCell<BTreeSet<String>>,
    refreshing: RefCell<HashSet<String>>,
    reads: RefCell<ClaimReads>,
    /// Point failures gate background retries at renewal cadence, independently
    /// of holder proof and failed LIST outcomes, using injected monotonic time.
    retry_after: RefCell<HashMap<String, i64>>,
    /// Live refresh-task handles, retained only so `stop` can abort
    /// in-flight refreshes. Nothing joins them, so completed handles are
    /// reaped on the next cache miss or renewal tick
    /// ([`Self::reap_refresh_tasks`]) — without the reap, every cache miss
    /// would leave its finished handle behind until shutdown (growth
    /// proportional to the namespace churn a global operator sees).
    refresh_tasks: RefCell<Vec<tokio::task::JoinHandle<()>>>,
    renew_task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    last_renewal_ns: Cell<Option<i64>>,
    required_claims: RefCell<BTreeSet<String>>,
}

impl NamespaceClaim {
    /// A claim tracker for `identity` (empty = the cluster-wide global
    /// operator) with the given lease duration.
    #[must_use]
    pub fn new(
        identity: String,
        lease_seconds: i64,
        store: Rc<dyn LeaseStore>,
        clock: EngineClock,
    ) -> Self {
        Self {
            identity,
            lease_seconds,
            store,
            clock,
            holders: RefCell::new(HashMap::new()),
            ownership: RefCell::new(HashMap::new()),
            listed: Cell::new(false),
            claimed: RefCell::new(BTreeSet::new()),
            pending: RefCell::new(BTreeSet::new()),
            refreshing: RefCell::new(HashSet::new()),
            reads: RefCell::new(ClaimReads::default()),
            retry_after: RefCell::new(HashMap::new()),
            refresh_tasks: RefCell::new(Vec::new()),
            renew_task: RefCell::new(None),
            last_renewal_ns: Cell::new(None),
            required_claims: RefCell::new(BTreeSet::new()),
        }
    }

    /// Whether this operator is the cluster-wide fallback owner.
    #[must_use]
    pub fn is_global(&self) -> bool {
        self.identity.is_empty()
    }

    /// Whether namespace authority is resolved and its renewal loop is live.
    /// A stalled renewal becomes unready after one lease duration, even when
    /// its task has not exited. This is health, not a leader-election fence.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        let has_live_task = self
            .renew_task
            .borrow()
            .as_ref()
            .is_some_and(|task| !task.is_finished());
        let fresh = self.last_renewal_ns.get().is_some_and(|last| {
            self.clock.now_ns().saturating_sub(last)
                < self.lease_seconds.saturating_mul(1_000_000_000)
        });
        has_live_task
            && fresh
            && if self.is_global() {
                self.listed.get()
            } else {
                let required = self.required_claims.borrow();
                let ownership = self.ownership.borrow();
                !required.is_empty()
                    && required
                        .iter()
                        .all(|namespace| ownership.get(namespace) == Some(&true))
            }
    }

    /// The identity this operator claims with (`AIPERF_OPERATOR_ID`).
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Seconds between renewals: a third of the lease duration, at least 1 s.
    #[must_use]
    pub fn renew_interval(&self) -> Duration {
        renew_interval(self.lease_seconds)
    }

    /// Resolve the ownership state admission needs. A definite live rival is
    /// distinct from missing authority proof: only the latter is an
    /// infrastructure failure under the webhook's configured failure policy.
    /// Global authority requires a successful, non-overlapping cluster-wide
    /// list and no unresolved per-namespace read uncertainty.
    #[must_use]
    pub fn ownership_status(self: &Rc<Self>, namespace: &str) -> NamespaceOwnershipStatus {
        if self.is_global() && !self.listed.get() {
            // Remember resolved holders, but do not grant authority before a
            // successful cluster-wide list establishes the global view.
            if !self.holders.borrow().contains_key(namespace) {
                self.schedule_refresh(namespace);
            }
            return NamespaceOwnershipStatus::Unresolved;
        }
        if let Some(owned) = self.ownership.borrow().get(namespace) {
            if *owned {
                return NamespaceOwnershipStatus::Owned;
            }
            let has_live_rival = self
                .holders
                .borrow()
                .get(namespace)
                .is_some_and(|holder| holder.is_some());
            // A scoped operator has no authority over a namespace it never
            // claimed and whose Lease is confirmed absent. That is a handler
            // mismatch, not an outage. By contrast, a claimed/pending namespace
            // whose last operation failed has only revoked, unproven authority.
            let outside_scoped_claim = !self.is_global()
                && !self.claimed.borrow().contains(namespace)
                && !self.pending.borrow().contains(namespace);
            return if has_live_rival || outside_scoped_claim {
                NamespaceOwnershipStatus::NotOwned
            } else {
                if self.is_global() && !self.holders.borrow().contains_key(namespace) {
                    self.schedule_refresh(namespace);
                }
                NamespaceOwnershipStatus::Unresolved
            };
        }
        self.schedule_refresh(namespace);
        // An uncontended LIST supplies global fallback for an absent cache
        // key. Explicit uncertainty above is not absence and never uses it.
        if self.is_global() {
            NamespaceOwnershipStatus::Owned
        } else {
            NamespaceOwnershipStatus::Unresolved
        }
    }

    /// Whether this operator reconciles resources in `namespace`.
    /// Synchronous by contract (the registry's `when=` gate). A cache miss
    /// schedules a background refresh. Global fallback requires the successful
    /// cluster-wide LIST gate; explicit uncertainty still fails closed. Scoped
    /// operators never own a namespace they have not claimed.
    #[must_use]
    pub fn owns(self: &Rc<Self>, namespace: &str) -> bool {
        self.ownership_status(namespace) == NamespaceOwnershipStatus::Owned
    }

    /// The last-known claim holder for `namespace`, or `None` when no holder is
    /// currently recorded: the namespace may be unclaimed, never resolved, or
    /// have cached ownership revoked pending re-acquisition. `holder()` reads
    /// the API; an overlapping absence need not replace this cached evidence.
    #[must_use]
    pub fn holder_of(&self, namespace: &str) -> Option<String> {
        self.holders.borrow().get(namespace).cloned().flatten()
    }

    /// The registry's `when=` gate (`owns_namespace` in the Python
    /// operator): every object handler is registered with it.
    #[must_use]
    pub fn owns_namespace_filter(self: &Rc<Self>) -> Rc<dyn Fn(&FilterContext) -> bool> {
        let claims = self.clone();
        Rc::new(move |context: &FilterContext| {
            context
                .namespace()
                .is_some_and(|namespace| claims.owns(namespace))
        })
    }

    /// Re-enter a quiet object at the normal renewal interval while authority
    /// can recover. Scoped objects outside any active claim stay asleep.
    #[must_use]
    pub fn namespace_authority_retry(self: &Rc<Self>) -> Rc<NamespaceAuthorityRetryFilter> {
        let claims = self.clone();
        Rc::new(move |context: &FilterContext| {
            context.namespace().and_then(|namespace| {
                let status = claims.ownership_status(namespace);
                let scoped_recovery = !claims.is_global()
                    && (claims.claimed.borrow().contains(namespace)
                        || claims.pending.borrow().contains(namespace));
                if status != NamespaceOwnershipStatus::Owned
                    && (claims.is_global() || scoped_recovery)
                {
                    Some(claims.renew_interval())
                } else {
                    None
                }
            })
        })
    }

    /// [`Self::ownership_status`] for a caller that can wait (admission): a
    /// cache miss is resolved by one awaited point read of the namespace's
    /// Lease instead of answering `Unresolved` while a background read is in
    /// flight. A failed read, a global operator without a successful
    /// cluster-wide list, and revoked authority all remain `Unresolved`.
    pub async fn resolve_ownership_status(
        self: &Rc<Self>,
        namespace: &str,
    ) -> NamespaceOwnershipStatus {
        let cached = self.ownership.borrow().contains_key(namespace);
        if !cached
            && (!self.is_global() || self.listed.get())
            && let Err(error) = self.holder(namespace).await
        {
            warn!(%error, namespace, "failed to resolve the namespace owner");
        }
        self.ownership_status(namespace)
    }

    /// Claim `namespace` for this operator.
    ///
    /// The global operator writes nothing and merely resolves the current
    /// holder. A scoped operator creates the Lease, taking over an expired
    /// one and refreshing its own, and fails with
    /// [`NamespaceClaimConflict`] when a different operator holds a live
    /// claim. A 404 on create (the namespace does not exist yet) parks the
    /// namespace in the pending set for the renewal loop instead of failing
    /// startup.
    pub async fn acquire(self: &Rc<Self>, namespace: &str) -> Result<(), ClaimError> {
        if self.is_global() {
            self.holder(namespace).await?;
            return Ok(());
        }
        for attempt in 0..2 {
            let body = self.lease_body(namespace, None, 0);
            match self.store.create_lease(namespace, body).await {
                Ok(()) => {}
                Err(EngineError::Api(rejection)) if rejection.is_not_found() => {
                    // The namespace does not exist yet; the renewal loop
                    // re-acquires once it appears.
                    warn!(
                        namespace,
                        "cannot claim namespace: it does not exist yet; will retry on the next \
                         renewal"
                    );
                    self.pending.borrow_mut().insert(namespace.to_owned());
                    return Ok(());
                }
                Err(EngineError::Api(rejection)) if rejection.is_conflict() => {
                    let existing = match self.store.read_lease(namespace).await {
                        Ok(existing) => existing,
                        Err(EngineError::Api(read)) if read.is_not_found() && attempt == 0 => {
                            // Deleted between our conflict and our read; the
                            // namespace is free again — retry once.
                            continue;
                        }
                        Err(error) => return Err(error.into()),
                    };
                    let live_holder = lease_holder_if_live(
                        &existing,
                        self.lease_seconds,
                        self.clock.now_utc_ns(),
                    );
                    if let Some(holder) = live_holder
                        && holder != self.identity
                    {
                        self.record(namespace, Some(&holder));
                        return Err(NamespaceClaimConflict {
                            namespace: namespace.to_owned(),
                            holder,
                        }
                        .into());
                    }
                    let transitions = existing.lease_transitions + 1;
                    let body = self.lease_body(
                        namespace,
                        existing.resource_version.as_deref(),
                        transitions,
                    );
                    self.store.replace_lease(namespace, body).await?;
                }
                Err(error) => return Err(error.into()),
            }
            self.claimed.borrow_mut().insert(namespace.to_owned());
            self.pending.borrow_mut().remove(namespace);
            let identity = self.identity.clone();
            self.record(namespace, Some(&identity));
            return Ok(());
        }
        // The lease vanished twice mid-conflict: surface as an API failure
        // (the Python loop simply exhausts and raises the last error).
        Err(EngineError::Transport(format!(
            "lease for namespace {namespace} vanished repeatedly during acquisition"
        ))
        .into())
    }

    /// The identity holding a live claim on `namespace`, if any. A 404 means
    /// "unclaimed" (the Lease does not exist). A 403 is an RBAC denial, not
    /// an absence: it is surfaced as an error so the caller fails closed
    /// rather than treating an unreadable claim as a free namespace a second
    /// operator could reconcile.
    pub async fn holder(&self, namespace: &str) -> Result<Option<String>, EngineError> {
        let read = ClaimReads::point(&self.reads, namespace);
        let holder = match self.store.read_lease(namespace).await {
            Ok(lease) => lease_holder_if_live(&lease, self.lease_seconds, self.clock.now_utc_ns()),
            Err(EngineError::Api(rejection)) if rejection.is_not_found() => None,
            Err(error) => {
                if self.is_global() {
                    // An old successful absence must not suppress recovery from
                    // this error. Retain rival evidence, which still denies us.
                    let mut holders = self.holders.borrow_mut();
                    if holders.get(namespace).is_some_and(Option::is_none) {
                        holders.remove(namespace);
                    }
                    self.withhold_global_authority(namespace);
                }
                let deadline = self.clock.now_ns().saturating_add(
                    crate::operator::engine::clock::duration_ns(self.renew_interval()),
                );
                self.retry_after
                    .borrow_mut()
                    .insert(namespace.to_owned(), deadline);
                return Err(error);
            }
        };
        if self.is_global() && read.overlap.get() {
            // Overlap cannot establish snapshot order. Preserve an already
            // recorded live rival; otherwise retain this resolution, including
            // absence, without granting authority or repeating every check.
            let mut holders = self.holders.borrow_mut();
            if !matches!(holders.get(namespace), Some(Some(_))) {
                holders.insert(namespace.to_owned(), holder.clone());
            }
            drop(holders);
            self.retry_after.borrow_mut().remove(namespace);
            self.withhold_global_authority(namespace);
        } else {
            self.record(namespace, holder.as_deref());
        }
        Ok(holder)
    }

    /// Keep rival evidence, but distinguish uncertain authority from both a
    /// confirmed absence and the global role's default for a listed cache miss.
    fn withhold_global_authority(&self, namespace: &str) {
        self.ownership
            .borrow_mut()
            .insert(namespace.to_owned(), false);
    }

    /// Keep this operator's view of namespace ownership current.
    ///
    /// Scoped: refresh `renewTime` on each held Lease, release namespaces a
    /// live rival took over, re-acquire through the conflict-checked path
    /// when ownership is unproven. Global: re-list every claim.
    pub async fn renew(self: &Rc<Self>) {
        self.reap_refresh_tasks();
        if self.is_global() {
            self.refresh_all().await;
            self.last_renewal_ns.set(Some(self.clock.now_ns()));
            return;
        }
        let namespaces: Vec<String> = {
            let claimed = self.claimed.borrow();
            let pending = self.pending.borrow();
            claimed.union(&pending).cloned().collect()
        };
        let mut reacquire = Vec::new();
        for namespace in namespaces {
            if self.renew_one(namespace.as_str()).await {
                reacquire.push(namespace);
            }
        }
        for namespace in reacquire {
            // Conflict-checked re-acquisition only; a conflict or API error
            // leaves the namespace unowned until the next renewal.
            if let Err(error) = self.acquire(&namespace).await {
                match error {
                    ClaimError::Conflict(conflict) => {
                        info!(%conflict, "namespace re-acquisition found a live rival")
                    }
                    ClaimError::Api(error) => {
                        warn!(%error, namespace, "namespace re-acquisition failed")
                    }
                    ClaimError::MisconfiguredScope(error) => {
                        warn!(%error, namespace, "namespace re-acquisition failed")
                    }
                }
            }
        }
        self.last_renewal_ns.set(Some(self.clock.now_ns()));
    }

    /// Renew this operator's claim on one namespace. Returns `true` when the
    /// namespace must be re-acquired through the conflict-checked
    /// [`acquire`](Self::acquire) path. Every re-acquisition transition first
    /// revokes cached ownership so a failed re-acquisition cannot expose stale
    /// authority.
    async fn renew_one(self: &Rc<Self>, namespace: &str) -> bool {
        let current = match self.store.read_lease(namespace).await {
            Ok(current) => current,
            Err(EngineError::Api(rejection)) if rejection.is_not_found() => {
                self.record(namespace, None);
                return true;
            }
            Err(error) => {
                // A failed read leaves ownership unproven: stop reconciling
                // and re-acquire through the conflict-checked path.
                warn!(
                    %error,
                    namespace,
                    "failed to read namespace claim; releasing it until it can be re-acquired"
                );
                self.record(namespace, None);
                return true;
            }
        };

        if let Some(current_holder) = current.holder_identity.as_deref()
            && current_holder != self.identity
        {
            let live_holder =
                lease_holder_if_live(&current, self.lease_seconds, self.clock.now_utc_ns());
            match live_holder {
                None => {
                    warn!(
                        namespace,
                        holder = current_holder,
                        "namespace claim was taken over by an operator whose own lease has since \
                         expired; re-acquiring it"
                    );
                    self.record(namespace, None);
                    return true;
                }
                Some(holder) => {
                    warn!(
                        namespace,
                        holder,
                        "namespace claim was taken over while this operator's renewal \
                                 lapsed; releasing it"
                    );
                    self.claimed.borrow_mut().remove(namespace);
                    self.record(namespace, Some(&holder));
                    return false;
                }
            }
        }

        let now = timefmt::format_rfc3339_micros_z(self.clock.now_utc_ns());
        let patch = crate::operator::objects::lease::lease_renew_merge_patch(
            &self.identity,
            self.lease_seconds,
            &now,
            current.resource_version.as_deref().unwrap_or(""),
        );
        match self.store.merge_patch_lease(namespace, &patch).await {
            Ok(()) => {
                // A successful conditional patch is fresh proof of
                // ownership; restore the record a fail-closed rejection
                // dropped.
                let identity = self.identity.clone();
                self.record(namespace, Some(&identity));
                false
            }
            Err(EngineError::Api(rejection)) if rejection.is_not_found() => {
                self.record(namespace, None);
                true
            }
            Err(EngineError::Api(rejection)) if rejection.is_conflict() => {
                warn!(
                    namespace,
                    "namespace claim changed underneath this renewal; releasing it"
                );
                self.claimed.borrow_mut().remove(namespace);
                self.record(namespace, None);
                false
            }
            Err(error) => {
                // Any other rejection (RBAC revocation, apiserver failure)
                // leaves the claim unproven: fail closed — drop the recorded
                // ownership so reconciliation stops now, and re-acquire
                // through the conflict-checked acquire path.
                warn!(
                    %error,
                    namespace,
                    "failed to renew namespace claim; releasing it until it can be re-acquired"
                );
                self.record(namespace, None);
                true
            }
        }
    }

    /// Re-read every `aiperf-operator` Lease in the cluster (the global
    /// operator's renewal).
    pub async fn refresh_all(&self) {
        let read = ClaimReads::list(&self.reads);
        let listing = match self.store.list_leases().await {
            Ok(listing) => listing,
            Err(error) => {
                // Fail closed: without an authoritative snapshot the global
                // operator cannot tell an unclaimed namespace from one whose
                // claim it cannot see, so it stops assuming ownership until a
                // later list succeeds (the renewal loop retries it).
                self.listed.set(false);
                self.ownership.borrow_mut().clear();
                self.holders.borrow_mut().clear();
                error!(
                    %error,
                    "failed to list operator namespace claims; this global operator will not \
                     assume ownership of any namespace until the next successful refresh"
                );
                return;
            }
        };
        let now = self.clock.now_utc_ns();
        let mut live: HashMap<String, String> = HashMap::new();
        for (namespace, lease) in listing {
            if let Some(holder) = lease_holder_if_live(&lease, self.lease_seconds, now) {
                live.insert(namespace, holder);
            }
        }
        // A LIST supplies the fallback for namespaces with no overlapping
        // point read. Overlapping responses have no proven snapshot ordering:
        // live rival evidence denies authority, but absence cannot grant it.
        // Concurrent LISTs also cannot restore the global gate over each other
        // (in particular, over a failed LIST). A later uncontended list recovers.
        self.listed.set(!read.read.overlapping_list.get());
        let overlaps = read.read.overlapping_points.borrow();
        let all: BTreeSet<String> = self
            .ownership
            .borrow()
            .keys()
            .cloned()
            .chain(live.keys().cloned())
            .chain(overlaps.iter().cloned())
            .collect();
        for namespace in all {
            let holder = live.get(&namespace).map(String::as_str);
            if holder.is_none() && overlaps.contains(&namespace) {
                self.withhold_global_authority(&namespace);
            } else {
                self.record(&namespace, holder);
            }
        }
    }

    /// Claim `namespaces` and begin renewing on a timer.
    ///
    /// Startup errors propagate (the composition layer maps a conflict to a
    /// permanent failure and other API errors to a delayed retry, matching
    /// the Python startup handler).
    pub async fn start(self: &Rc<Self>, namespaces: &[String]) -> Result<(), ClaimError> {
        self.required_claims
            .borrow_mut()
            .extend(namespaces.iter().cloned());
        for namespace in namespaces {
            self.acquire(namespace).await?;
        }
        if self.is_global() {
            self.refresh_all().await;
        }
        self.last_renewal_ns.set(Some(self.clock.now_ns()));
        let needs_task = self.renew_task.borrow().is_none();
        if needs_task {
            let this = self.clone();
            let task = tokio::task::spawn_local(async move {
                loop {
                    this.clock.sleep(this.renew_interval()).await;
                    this.renew().await;
                }
            });
            *self.renew_task.borrow_mut() = Some(task);
        }
        Ok(())
    }

    /// Stop the renewal timer. The Lease is deliberately left behind: a
    /// crash-looping operator keeps its namespaces across restarts, and only
    /// an uninstall lets the claim lapse.
    pub async fn stop(&self) {
        let tasks: Vec<_> = self.refresh_tasks.borrow_mut().drain(..).collect();
        for task in &tasks {
            task.abort();
        }
        for task in tasks {
            let _ = task.await;
        }
        self.refreshing.borrow_mut().clear();
        let task = self.renew_task.borrow_mut().take();
        if let Some(task) = task {
            task.abort();
            let _ = task.await;
        }
    }

    /// The Lease create/replace body (`metadata.resourceVersion` makes the
    /// replace conditional on the read).
    fn lease_body(
        &self,
        namespace: &str,
        resource_version: Option<&str>,
        transitions: i64,
    ) -> Value {
        let now = timefmt::format_rfc3339_micros_z(self.clock.now_utc_ns());
        crate::operator::objects::lease::lease_body(
            namespace,
            &self.identity,
            self.lease_seconds,
            resource_version,
            transitions,
            &now,
            &now,
        )
    }

    fn record(&self, namespace: &str, holder: Option<&str>) {
        self.retry_after.borrow_mut().remove(namespace);
        self.holders
            .borrow_mut()
            .insert(namespace.to_owned(), holder.map(str::to_owned));
        let owned = if self.is_global() {
            holder.is_none()
        } else {
            holder == Some(self.identity.as_str())
        };
        self.ownership
            .borrow_mut()
            .insert(namespace.to_owned(), owned);
    }

    /// Drop completed refresh-task handles; live ones stay so `stop` can
    /// abort them. Called on each new cache miss and each renewal tick, so
    /// the vec holds only in-flight tasks plus what the current miss burst
    /// spawned.
    fn reap_refresh_tasks(&self) {
        self.refresh_tasks
            .borrow_mut()
            .retain(|task| !task.is_finished());
    }

    /// The number of retained refresh-task handles (test introspection).
    #[must_use]
    pub fn refresh_task_count(&self) -> usize {
        self.refresh_tasks.borrow().len()
    }

    /// Schedule a background holder resolution for a cache miss. Runs on the
    /// engine's `LocalSet`; outside one (never in production), the miss just
    /// answers the role-safe default.
    fn schedule_refresh(self: &Rc<Self>, namespace: &str) {
        if self.refreshing.borrow().contains(namespace)
            || self
                .retry_after
                .borrow()
                .get(namespace)
                .is_some_and(|deadline| self.clock.now_ns() < *deadline)
        {
            return;
        }
        self.refreshing.borrow_mut().insert(namespace.to_owned());
        self.reap_refresh_tasks();
        let this = self.clone();
        let namespace = namespace.to_owned();
        let task = tokio::task::spawn_local(async move {
            if let Err(error) = this.holder(&namespace).await {
                warn!(%error, namespace, "failed to resolve the namespace owner");
            }
            this.refreshing.borrow_mut().remove(&namespace);
        });
        self.refresh_tasks.borrow_mut().push(task);
    }
}

/// kopf's startup wiring for the claim (`claim_watched_namespaces`): a
/// scoped operator with no watch namespaces is a misconfiguration (kopf
/// would watch all namespaces while `owns()` refuses each), so it is a
/// permanent startup failure — with the Python message verbatim.
///
/// # Errors
///
/// Fails when a scoped operator has no watch namespaces.
pub fn validate_startup_scope(identity: &str, namespaces: &[String]) -> Result<(), ClaimError> {
    if !identity.is_empty() && namespaces.is_empty() {
        return Err(ClaimError::MisconfiguredScope(format!(
            "operator.id is set to {} but no watchNamespaces are configured -- a \
             scoped operator must have at least one namespace to claim",
            python_repr_str(identity)
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context, Poll, Waker};

    type TestListing = Result<Vec<(String, LeaseView)>, EngineError>;

    #[derive(Default)]
    struct ReadTestStore {
        point: RefCell<Option<Result<LeaseView, EngineError>>>,
        listing: RefCell<Option<TestListing>>,
    }

    impl LeaseStore for ReadTestStore {
        fn create_lease<'a>(&'a self, _: &'a str, _: Value) -> LeaseFuture<'a, ()> {
            Box::pin(std::future::pending())
        }

        fn read_lease<'a>(&'a self, _: &'a str) -> LeaseFuture<'a, LeaseView> {
            match self.point.borrow_mut().take() {
                Some(result) => Box::pin(std::future::ready(result)),
                None => Box::pin(std::future::pending()),
            }
        }

        fn replace_lease<'a>(&'a self, _: &'a str, _: Value) -> LeaseFuture<'a, ()> {
            Box::pin(std::future::pending())
        }

        fn merge_patch_lease<'a>(&'a self, _: &'a str, _: &'a Value) -> LeaseFuture<'a, ()> {
            Box::pin(std::future::pending())
        }

        fn list_leases(&self) -> LeaseFuture<'_, Vec<(String, LeaseView)>> {
            match self.listing.borrow_mut().take() {
                Some(result) => Box::pin(std::future::ready(result)),
                None => Box::pin(std::future::pending()),
            }
        }
    }

    fn read_test_claim(identity: &str, store: Rc<ReadTestStore>) -> Rc<NamespaceClaim> {
        let clock = EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0)
            .expect("simulated anchor");
        Rc::new(NamespaceClaim::new(identity.to_owned(), 300, store, clock))
    }

    #[test]
    fn scoped_point_tracking_is_released_on_completion_error_and_cancellation() {
        let store = Rc::new(ReadTestStore::default());
        let claim = read_test_claim("scoped", store.clone());
        let mut context = Context::from_waker(Waker::noop());
        for result in [
            Ok(LeaseView::default()),
            Err(EngineError::Transport("scripted".into())),
        ] {
            let expected_error = result.is_err();
            *store.point.borrow_mut() = Some(result);
            let mut read = Box::pin(claim.holder("completed"));
            let Poll::Ready(result) = read.as_mut().poll(&mut context) else {
                panic!("scripted result must complete");
            };
            assert_eq!(result.is_err(), expected_error);
            assert!(
                claim.reads.borrow().points.is_empty(),
                "ready read releases its key"
            );
        }
        for index in 0..64 {
            let namespace = format!("cancelled-{index}");
            let mut read = Box::pin(claim.holder(&namespace));
            assert!(read.as_mut().poll(&mut context).is_pending());
            assert_eq!(claim.reads.borrow().points.len(), 1);
            drop(read);
            assert!(
                claim.reads.borrow().points.is_empty(),
                "cancellation removes namespace metadata"
            );
            assert_eq!(claim.holder_of(&namespace), None);
        }
        // Scoped renewal never LISTs; cleanup must not depend on that path.
        assert!(
            Box::pin(claim.renew())
                .as_mut()
                .poll(&mut context)
                .is_ready()
        );
        assert!(
            Box::pin(claim.stop())
                .as_mut()
                .poll(&mut context)
                .is_ready()
        );
        assert!(claim.reads.borrow().points.is_empty());
        assert!(claim.reads.borrow().lists.is_empty());
    }

    #[test]
    fn list_tracking_is_released_on_completion_error_and_cancellation() {
        let store = Rc::new(ReadTestStore::default());
        let claim = read_test_claim("", store.clone());
        let mut context = Context::from_waker(Waker::noop());
        for result in [
            Ok(Vec::new()),
            Err(EngineError::Transport("scripted".into())),
        ] {
            *store.listing.borrow_mut() = Some(result);
            let mut read = Box::pin(claim.refresh_all());
            assert!(read.as_mut().poll(&mut context).is_ready());
            assert!(
                claim.reads.borrow().lists.is_empty(),
                "ready LIST releases its token"
            );
        }
        let mut read = Box::pin(claim.refresh_all());
        assert!(read.as_mut().poll(&mut context).is_pending());
        assert_eq!(claim.reads.borrow().lists.len(), 1);
        drop(read);
        assert!(claim.reads.borrow().lists.is_empty());
    }

    #[test]
    fn dropping_read_guards_preserves_surviving_overlap_evidence() {
        let reads = RefCell::new(ClaimReads::default());
        let first = ClaimReads::point(&reads, "ns");
        let second = ClaimReads::point(&reads, "ns");
        let listing = ClaimReads::list(&reads);
        assert!(first.overlap.get());
        assert!(second.overlap.get());
        drop(first);
        assert_eq!(reads.borrow().points["ns"].len(), 1);
        drop(second);
        assert!(reads.borrow().points.is_empty());
        assert!(
            listing.read.overlapping_points.borrow().contains("ns"),
            "LIST keeps historical overlap after point completion"
        );
        drop(listing);
        assert!(reads.borrow().lists.is_empty());
    }

    #[test]
    fn lease_liveness_rules() {
        let t0 = timefmt::parse_iso8601_lenient("2026-10-26T12:00:00.000000Z").expect("t0");
        let later = t0 + 400_000_000_000;
        let lease = LeaseView {
            holder_identity: Some("op-a".to_owned()),
            lease_duration_seconds: Some(300),
            renew_time: Some("2026-10-26T12:00:00.000000Z".to_owned()),
            ..LeaseView::default()
        };
        // 400 s > 300 s duration: expired.
        assert_eq!(lease_holder_if_live(&lease, 300, later), None);
        // 100 s in: live.
        assert_eq!(
            lease_holder_if_live(&lease, 300, t0 + 100_000_000_000),
            Some("op-a".to_owned())
        );
        // Missing duration falls back to the default.
        let lease = LeaseView {
            lease_duration_seconds: None,
            ..lease.clone()
        };
        assert_eq!(
            lease_holder_if_live(&lease, 300, t0 + 100_000_000_000),
            Some("op-a".to_owned())
        );
        // A literal ZERO duration is falsy in the oracle
        // (`spec.lease_duration_seconds or default_duration`): it falls back to the default
        // rather than expiring the lease at once, which would let a second
        // operator steal the namespace.
        let lease = LeaseView {
            lease_duration_seconds: Some(0),
            ..lease.clone()
        };
        assert_eq!(
            lease_holder_if_live(&lease, 300, t0 + 100_000_000_000),
            Some("op-a".to_owned()),
            "a zero duration is the oracle's falsy fallback, not an expired lease"
        );
        assert_eq!(
            lease_holder_if_live(&lease, 300, later),
            None,
            "the fallback is the default duration, so 400 s on it is expired"
        );
        // Missing timestamps: treated as live (never steal on unreadable
        // timestamps).
        let lease = LeaseView {
            holder_identity: Some("op-a".to_owned()),
            ..LeaseView::default()
        };
        assert_eq!(
            lease_holder_if_live(&lease, 300, later),
            Some("op-a".to_owned())
        );
        // Naive timestamps parse as UTC.
        let lease = LeaseView {
            renew_time: Some("2026-10-26T12:00:00".to_owned()),
            ..lease.clone()
        };
        assert_eq!(
            lease_holder_if_live(&lease, 300, t0 + 100_000_000_000),
            Some("op-a".to_owned())
        );
        // No holder: unclaimed.
        assert_eq!(lease_holder_if_live(&LeaseView::default(), 300, t0), None);
    }

    #[test]
    fn argv_parsing_matches_the_kopf_flags() {
        let argv = vec![
            "kopf".to_owned(),
            "run".to_owned(),
            "-n".to_owned(),
            "alpha".to_owned(),
            "--namespace=beta".to_owned(),
            "--namespace".to_owned(),
            "".to_owned(),
            "--namespace".to_owned(),
            "-x".to_owned(),
        ];
        assert_eq!(watched_namespaces_from_argv(&argv), vec!["alpha", "beta"]);
        assert!(watched_namespaces_from_argv(&[]).is_empty());
    }

    #[test]
    fn startup_scope_rejects_a_scoped_operator_without_namespaces() {
        let error = validate_startup_scope("op-1", &[]).expect_err("rejected");
        // Python renders the identity with repr() (as in
        // `f"operator.id is set to {_CLAIMS.identity!r} ..."`): single
        // quotes, not Rust `{:?}`'s double quotes.
        assert_eq!(
            error.to_string(),
            "operator.id is set to 'op-1' but no watchNamespaces are configured -- a \
             scoped operator must have at least one namespace to claim"
        );
        assert!(validate_startup_scope("", &[]).is_ok());
        assert!(validate_startup_scope("op-1", &["ns".to_owned()]).is_ok());
    }

    #[test]
    fn conflict_message_matches_pythons_repr_spelling() {
        let error = NamespaceClaimConflict {
            namespace: "team-a".to_owned(),
            holder: "op-1".to_owned(),
        };
        assert_eq!(
            error.to_string(),
            "namespace 'team-a' is claimed by operator 'op-1'; uninstall that operator or give \
             this one a different set of watch namespaces"
        );
        // CPython's quote flip: a name holding a single quote (and no double
        // quote) renders double-quoted.
        let error = NamespaceClaimConflict {
            namespace: "it's".to_owned(),
            holder: "op-1".to_owned(),
        };
        assert!(
            error
                .to_string()
                .contains("namespace \"it's\" is claimed by operator 'op-1'")
        );
    }

    #[test]
    fn renew_interval_is_a_third_of_the_lease_with_a_floor() {
        assert_eq!(renew_interval(300), Duration::from_secs(100));
        assert_eq!(renew_interval(1), Duration::from_secs(1));
    }
}
