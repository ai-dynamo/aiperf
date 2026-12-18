// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-job [`ProgressClient`] cache with LRU eviction.
//!
//! The port of the Python AIPerf operator's client cache. The Python module is a
//! process-wide singleton guarded by an asyncio lock; the operator runs
//! handlers on a single-threaded `tokio::task::LocalSet`, so this port is a
//! plain `RefCell`-state value shared as `Rc` — no lock, and no `await`
//! inside a critical section (client construction and drop are both
//! synchronous here, unlike Python's `__aenter__`/`__aexit__`).
//!
//! What lives where, after the port's crate split:
//!
//! - the cancellation flags are [`crate::operator::engine::cancellation`]'s
//!   `CancellationRegistry` — this cache only *prunes an unarmed flag* when a
//!   client is closed, exactly like `_close_unlocked`;
//! - the per-job pod-restart dedup lives with the pod-restart handler; the
//!   composition root wires it into [`ClientCache::with_on_close`] (the port
//!   of `_close_unlocked`'s `_warned_pod_restarts.pop(key)`);
//! - the durable completion-claim orchestration and its claim latches live in
//!   `operator::handlers`' completion module, not here.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::operator::config::OperatorConfig;
use crate::operator::engine::cancellation::CancellationRegistry;
use crate::operator::engine::clock::EngineClock;
use crate::operator::objects::environment::ManifestEnvironment;
use indexmap::IndexMap;
use tracing::debug;

use crate::operator::http::connector::{ConnectorPolicy, build_client};
use crate::operator::http::progress_client::ProgressClient;

/// The close hook fired with a key when its cached client is closed or
/// evicted. `Rc`-shared: the cache is single-threaded (`LocalSet`) state.
pub type OnClose = Rc<dyn Fn(&str)>;

/// The process-wide client cache for AIPerfJob reconcile.
///
/// Holds the per-job mutable state every reconcile tick reads: pooled
/// progress clients with lease counting.
pub struct ClientCache {
    clients: RefCell<IndexMap<String, Rc<ProgressClient>>>,
    leases: RefCell<HashMap<String, u32>>,
    clock: EngineClock,
    config: OperatorConfig,
    manifest: ManifestEnvironment,
    cancellation: Option<Rc<CancellationRegistry>>,
    /// Fired with a key whenever its cached client is closed or evicted —
    /// the composition root wires the pod-restart dedup eviction
    /// (`clear_pod_restart_warnings_for`) here.
    on_close: Option<OnClose>,
}

impl ClientCache {
    /// An empty cache whose clients are built from `config` + `manifest`.
    #[must_use]
    pub fn new(
        clock: EngineClock,
        config: &OperatorConfig,
        manifest: &ManifestEnvironment,
    ) -> Self {
        Self {
            clients: RefCell::new(IndexMap::new()),
            leases: RefCell::new(HashMap::new()),
            clock,
            config: config.clone(),
            manifest: manifest.clone(),
            cancellation: None,
            on_close: None,
        }
    }

    /// Attach the process-wide cancellation registry so closing a client
    /// prunes its *unarmed* flag, exactly like `_close_unlocked`.
    #[must_use]
    pub fn with_cancellation(mut self, cancellation: Rc<CancellationRegistry>) -> Self {
        self.cancellation = Some(cancellation);
        self
    }

    /// Attach the close hook (the pod-restart dedup eviction).
    #[must_use]
    pub fn with_on_close(mut self, on_close: OnClose) -> Self {
        self.on_close = Some(on_close);
        self
    }

    /// The manifest environment the pool's clients are built from.
    #[must_use]
    pub fn manifest(&self) -> &ManifestEnvironment {
        &self.manifest
    }

    /// Build an uncached client bound to a specific port — the
    /// results-sidecar fallback channel (`ProgressClient(port=
    /// RESULTS_SIDECAR)` in Python: a short-lived client outside the pool,
    /// and the API-port URL override deliberately does not apply to it).
    #[must_use]
    pub fn fresh_client(&self, port: Option<i64>) -> Rc<ProgressClient> {
        Rc::new(
            ProgressClient::new(self.clock.inner(), &self.config, &self.manifest).with_port(port),
        )
    }

    /// The per-cache entry bound for this process
    /// (`AIPERF_CLIENT_CACHE_MAX_ENTRIES`), floored at 1 so a configured 0
    /// cannot make the eviction loops spin on an empty map.
    fn max_cache_size(&self) -> usize {
        usize::try_from(self.config.client_cache_max_entries.max(1)).unwrap_or(1)
    }

    /// Get a cached client without reserving it for active I/O.
    ///
    /// Test-only seam. Production request paths use
    /// [`ClientCache::acquire_progress_client`] and
    /// [`ClientCache::release_progress_client`] so capacity eviction cannot
    /// drop a client while a request still owns it; this remains for tests
    /// that seed and inspect the cache without holding a lease.
    #[cfg(test)]
    #[must_use]
    pub fn get_or_create_progress_client(&self, key: &str) -> Rc<ProgressClient> {
        self.get_or_create_unlocked(key)
    }

    /// Reserve a cached client until [`ClientCache::release_progress_client`]
    /// runs.
    #[must_use]
    pub fn acquire_progress_client(&self, key: &str) -> Rc<ProgressClient> {
        let client = self.get_or_create_unlocked(key);
        *self.leases.borrow_mut().entry(key.to_owned()).or_insert(0) += 1;
        client
    }

    /// Release one active reservation and trim idle entries.
    pub fn release_progress_client(&self, key: &str) {
        let mut leases = self.leases.borrow_mut();
        let count = leases.get(key).copied().unwrap_or(0);
        if count <= 1 {
            leases.remove(key);
        } else {
            leases.insert(key.to_owned(), count - 1);
        }
        drop(leases);
        self.evict_idle(false);
    }

    /// Return a cached client, creating it on a miss.
    fn get_or_create_unlocked(&self, key: &str) -> Rc<ProgressClient> {
        // Hit: move to the end (LRU). The pop borrow must end before the
        // re-insert borrow begins.
        let hit = self.clients.borrow_mut().shift_remove(key);
        if let Some(client) = hit {
            self.clients
                .borrow_mut()
                .insert(key.to_owned(), client.clone());
            return client;
        }
        self.evict_idle(true);
        let client = Rc::new(ProgressClient::new(
            self.clock.inner(),
            &self.config,
            &self.manifest,
        ));
        self.clients
            .borrow_mut()
            .insert(key.to_owned(), client.clone());
        client
    }

    /// Trim least-recently-used clients that no request currently owns.
    ///
    /// With `needs_room` the loop runs while `len >= max` (about to insert);
    /// otherwise while `len > max`. Stops when every remaining client is
    /// leased.
    fn evict_idle(&self, needs_room: bool) {
        loop {
            let over = if needs_room {
                self.clients.borrow().len() >= self.max_cache_size()
            } else {
                self.clients.borrow().len() > self.max_cache_size()
            };
            if !over {
                return;
            }
            let oldest = {
                let clients = self.clients.borrow();
                let leases = self.leases.borrow();
                clients
                    .keys()
                    .find(|key| leases.get(*key).copied().unwrap_or(0) == 0)
                    .cloned()
            };
            match oldest {
                Some(key) => self.close_unlocked(&key),
                None => return,
            }
        }
    }

    /// Close and remove a cached client and dedup state for a job.
    pub fn close_progress_client(&self, key: &str) {
        self.close_unlocked(key);
    }

    /// Close a cached client: drop the client and its lease, run the close
    /// hook (pod-restart dedup), and prune the cancellation flag ONLY when it
    /// is unarmed — an armed flag is a live correctness signal that must
    /// survive the close so concurrent observers reliably short-circuit.
    fn close_unlocked(&self, key: &str) {
        let client = self.clients.borrow_mut().shift_remove(key);
        self.leases.borrow_mut().remove(key);
        drop(client); // the last Rc drops the hyper client synchronously
        if let Some(on_close) = &self.on_close {
            on_close(key);
        }
        if let Some(cancellation) = &self.cancellation
            && !cancellation.is_requested(key)
        {
            cancellation.revoke(key);
        }
    }
}

/// Fire-and-forget POST to the dashboard sidecar's `/admin/refresh`.
///
/// Called after a successful completion claim so the dashboard view picks
/// up the new run on the PVC. Best-effort: failures (sidecar off,
/// dashboard disabled, port unreachable) are logged at debug and
/// swallowed — refresh is not load-bearing.
///
/// The port is the startup-resolved `OperatorConfig.dashboard.port` value,
/// matching the pinned Python's `OperatorEnvironment.DASHBOARD.PORT` read of
/// its import-latched singleton. The process environment is not consulted
/// again after startup, so an in-process mutation cannot change the target.
///
/// Called by the completion handler's `try_claim_completion` after a won
/// claim.
pub async fn post_dashboard_refresh(config: &OperatorConfig, clock: &EngineClock) {
    let port = config.dashboard.port;
    if port == 0 {
        return;
    }
    let url = format!("http://localhost:{port}/admin/refresh");
    let client = build_client(&ConnectorPolicy::from_env());
    let exchange = async {
        let request = hyper::Request::builder()
            .method(hyper::Method::POST)
            .uri(url.as_str())
            .body(http_body_util::Full::new(bytes::Bytes::new()))
            .map_err(|error| error.to_string())?;
        let response = client
            .request(request)
            .await
            .map_err(|error| error.to_string())?;
        http_body_util::BodyExt::collect(response.into_body())
            .await
            .map_err(|error| error.to_string())?;
        Ok::<(), String>(())
    };
    let result = aiperf_core::clock::timeout(&clock.inner(), 2_000_000_000, exchange).await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => debug!(%error, "dashboard refresh skipped"),
        Err(_) => debug!(reason = "request timed out", "dashboard refresh skipped"),
    }
}

#[cfg(test)]
mod tests {
    use crate::operator::engine::clock::EngineClock;

    use super::*;

    fn cache(max_entries: i64) -> ClientCache {
        let mut env = std::collections::BTreeMap::new();
        env.insert(
            "AIPERF_CLIENT_CACHE_MAX_ENTRIES".to_owned(),
            max_entries.to_string(),
        );
        env.insert("AIPERF_DASHBOARD_PORT".to_owned(), "0".to_owned());
        let config = OperatorConfig::from_map(&env).expect("config");
        let manifest = ManifestEnvironment::from_map(&std::collections::BTreeMap::new());
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 1_792_972_800_000_000_000).expect("anchor");
        ClientCache::new(clock, &config, &manifest)
    }

    #[test]
    fn acquire_leases_and_release_evicts_idle_at_the_bound() {
        let cache = cache(2);
        let a = cache.acquire_progress_client("ns/a");
        let _b = cache.get_or_create_progress_client("ns/b");
        // Both present; inserting a third must not evict the leased `a`.
        let _c = cache.get_or_create_progress_client("ns/c");
        assert!(cache.clients.borrow().contains_key("ns/a"));
        assert!(!cache.clients.borrow().contains_key("ns/b"));
        assert!(cache.clients.borrow().contains_key("ns/c"));

        // Same client identity on a hit.
        let a2 = cache.acquire_progress_client("ns/a");
        assert!(Rc::ptr_eq(&a, &a2));
        cache.release_progress_client("ns/a");
        cache.release_progress_client("ns/a");
        // Fully released — but the hit above moved `a` to the LRU end, so
        // the next insertion evicts `c`, the oldest unleased entry.
        let _d = cache.get_or_create_progress_client("ns/d");
        assert!(cache.clients.borrow().contains_key("ns/a"));
        assert!(!cache.clients.borrow().contains_key("ns/c"));
    }

    #[test]
    fn close_prunes_only_unarmed_cancellation_flags() {
        let registry = Rc::new(CancellationRegistry::new(10));
        let closed = Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
        let hook = {
            let closed = Rc::clone(&closed);
            Rc::new(move |key: &str| closed.borrow_mut().push(key.to_owned()))
        };
        let cache = cache(10)
            .with_cancellation(Rc::clone(&registry))
            .with_on_close(hook);
        registry.request("ns/armed");
        let _ = registry.subscribe("ns/idle");
        let _ = cache.get_or_create_progress_client("ns/armed");
        let _ = cache.get_or_create_progress_client("ns/idle");

        cache.close_progress_client("ns/armed");
        assert!(
            registry.is_requested("ns/armed"),
            "an armed flag survives the close"
        );
        assert_eq!(
            closed.borrow().as_slice(),
            &["ns/armed".to_owned()],
            "the close hook fired for the closed client"
        );
        cache.close_progress_client("ns/idle");
        assert!(
            !registry.is_requested("ns/idle") && registry.len() == 1,
            "the unarmed flag is pruned"
        );
    }
}
