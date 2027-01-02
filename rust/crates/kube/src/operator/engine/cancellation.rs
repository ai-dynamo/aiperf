// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The process-wide cancellation registry.
//!
//! The port of the cancellation half of the Python AIPerf operator's client cache.
//! `on_delete` and `on_cancel` arm a flag for one immutable AIPerfJob
//! identity; every long-running path checks it at each await boundary and
//! exits early, so a CR deletion does not block on tens of seconds of fetch
//! backoff or retry delay.
//!
//! # Why the key carries the UID
//!
//! [`job_key`](crate::operator::engine::cancellation::CancellationRegistry::job_key) scopes the flag to one immutable identity: CRs in different
//! namespaces can share a name, and a delayed callback from a deleted job must
//! not cancel, close, or claim state belonging to a same-name replacement. The
//! UID is optional only because non-CR callers and direct test helpers do not
//! have one.
//!
//! # Why eviction never drops an armed flag or a watched one
//!
//! A large sweep cancels thousands of children at once, and every armed flag
//! remains a live correctness signal until all in-flight handlers have observed
//! it. The registry therefore lets itself exceed the configured bound rather
//! than evicting an armed flag and reviving work for a CR that is being
//! deleted. Only unarmed entries are candidates, oldest first.
//!
//! An unarmed entry with a live receiver is equally unevictable. A fetch
//! subscriber ([`CancellationRegistry::subscribe`]) holds an unarmed flag while
//! it awaits its I/O; dropping the sender would close the channel under that
//! receiver, and a later [`CancellationRegistry::request`] would arm a fresh
//! sender the stale receiver can never observe — the cancellation would be
//! silently lost. Entries whose receivers have all dropped are evictable again.
//!
//! # Why this is not behind a lock
//!
//! The engine runs handlers on a single-threaded `tokio::task::LocalSet`,
//! matching kopf's single asyncio loop, so the registry is plain `RefCell`
//! state. It is never held across an await: every method is synchronous and
//! returns an owned [`watch::Receiver`] for the caller to await on.

use std::cell::RefCell;

use indexmap::IndexMap;
use tokio::sync::watch;

/// The cancellation flag for every live AIPerfJob identity.
#[derive(Debug)]
pub struct CancellationRegistry {
    flags: RefCell<IndexMap<String, watch::Sender<bool>>>,
    max_entries: usize,
}

impl CancellationRegistry {
    /// Build a registry bounded at `max_entries` unarmed entries.
    ///
    /// `max_entries` is the operator's client-cache bound
    /// (`AIPERF_OPERATOR_CLIENT_CACHE_MAX_ENTRIES`, default 200); the Python
    /// registry shares that bound rather than defining its own.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            flags: RefCell::new(IndexMap::new()),
            max_entries,
        }
    }

    /// The cache key scoping one immutable AIPerfJob identity.
    ///
    /// `f"{namespace}/{job_id}"`, or `f"{namespace}/{job_id}@{uid}"` when a UID
    /// is known.
    #[must_use]
    pub fn job_key(namespace: &str, job_id: &str, uid: Option<&str>) -> String {
        match uid {
            Some(uid) => format!("{namespace}/{job_id}@{uid}"),
            None => format!("{namespace}/{job_id}"),
        }
    }

    /// Arm the flag for `key`, creating it if this is the first request.
    pub fn request(&self, key: &str) {
        let mut flags = self.flags.borrow_mut();
        if !flags.contains_key(key) {
            evict_unarmed(&mut flags, self.max_entries);
            let (sender, _receiver) = watch::channel(false);
            flags.insert(key.to_owned(), sender);
        }
        if let Some(sender) = flags.get(key) {
            // `send` fails only when every receiver is gone, in which case the
            // stored value is still updated by `send_replace`; use the latter so
            // a later `subscribe` observes the armed state either way.
            sender.send_replace(true);
        }
    }

    /// Disarm and forget `key`.
    ///
    /// `on_cancel` arms the flag *before* deleting the JobSet so an in-flight
    /// completion cannot overwrite `Cancelled` while the delete is in progress.
    /// When that delete is abandoned on an identity fence — a foreign same-name
    /// JobSet, or a 409 on the UID precondition — the handler cancels nothing
    /// and writes no status patch, and the flag would otherwise stay armed for
    /// the process lifetime: the `spec.cancel` field watcher does not re-fire
    /// for an unchanged value, so every later monitor tick would short-circuit
    /// and strand the CR in its pre-cancel phase.
    ///
    /// Only call this from a path that is definitively *not* cancelling. A
    /// transient delete failure re-raises for a retry and must keep the flag
    /// armed.
    pub fn revoke(&self, key: &str) {
        self.flags.borrow_mut().shift_remove(key);
    }

    /// Whether cancellation was requested for `key`.
    #[must_use]
    pub fn is_requested(&self, key: &str) -> bool {
        self.flags
            .borrow()
            .get(key)
            .is_some_and(|sender| *sender.borrow())
    }

    /// A receiver that resolves as soon as `key` is armed.
    ///
    /// Awaiting it lets long-running handler I/O stop as soon as
    /// [`Self::request`] runs, instead of waiting for the current network
    /// timeout or retry delay to expire. Creating the entry shares
    /// [`Self::request`]'s eviction preamble so this insertion path stays
    /// bounded too: an operator handling a large sweep — thousands of child
    /// AIPerfJobs, each with a unique CR-UID-scoped key — would otherwise
    /// accumulate one flag per key for the process lifetime.
    #[must_use]
    pub fn subscribe(&self, key: &str) -> watch::Receiver<bool> {
        let mut flags = self.flags.borrow_mut();
        if let Some(sender) = flags.get(key) {
            return sender.subscribe();
        }
        evict_unarmed(&mut flags, self.max_entries);
        let (sender, receiver) = watch::channel(false);
        flags.insert(key.to_owned(), sender);
        receiver
    }

    /// The number of live flags. Test and diagnostic surface only.
    #[must_use]
    pub fn len(&self) -> usize {
        self.flags.borrow().len()
    }

    /// Whether the registry holds no flags. Test and diagnostic surface only.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.flags.borrow().is_empty()
    }
}

/// Evict unarmed flags, oldest first, until the map is under `max_entries`.
///
/// Mirrors the Python loop exactly: it evicts while `len >= max_entries`, and
/// stops early when every remaining entry is armed. An entry with a live
/// receiver is skipped too — dropping its sender would close the channel under
/// a fetch subscriber that is still waiting on it, so a later `request` would
/// arm a fresh sender that subscriber can never observe.
fn evict_unarmed(flags: &mut IndexMap<String, watch::Sender<bool>>, max_entries: usize) {
    while flags.len() >= max_entries {
        let evictable = flags
            .iter()
            .find(|(_, sender)| !*sender.borrow() && sender.receiver_count() == 0)
            .map(|(key, _)| key.clone());
        match evictable {
            Some(key) => {
                flags.shift_remove(&key);
            }
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_job_key_carries_the_uid_when_there_is_one() {
        assert_eq!(CancellationRegistry::job_key("ns", "job", None), "ns/job");
        assert_eq!(
            CancellationRegistry::job_key("ns", "job", Some("uid-1")),
            "ns/job@uid-1"
        );
        // Same name in two namespaces must not collide.
        assert_ne!(
            CancellationRegistry::job_key("a", "job", None),
            CancellationRegistry::job_key("b", "job", None)
        );
    }

    #[test]
    fn a_requested_flag_reads_back_as_requested() {
        let registry = CancellationRegistry::new(200);
        let key = CancellationRegistry::job_key("ns", "job", Some("uid-1"));
        assert!(!registry.is_requested(&key));
        registry.request(&key);
        assert!(registry.is_requested(&key));
    }

    #[test]
    fn revoke_disarms_the_flag() {
        let registry = CancellationRegistry::new(200);
        let key = "ns/job";
        registry.request(key);
        registry.revoke(key);
        assert!(!registry.is_requested(key));
        assert!(registry.is_empty());
    }

    #[test]
    fn revoking_an_unknown_key_is_a_no_op() {
        let registry = CancellationRegistry::new(200);
        registry.revoke("ns/never-seen");
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn subscribing_resolves_when_the_flag_is_armed() {
        let registry = CancellationRegistry::new(200);
        let key = "ns/job";
        let mut receiver = registry.subscribe(key);
        assert!(!*receiver.borrow_and_update());

        registry.request(key);

        // `wait_for` returns as soon as the value satisfies the predicate; a
        // handler races this against its own I/O.
        let armed = receiver
            .wait_for(|armed| *armed)
            .await
            .map(|value| *value)
            .expect("the sender is alive");
        assert!(armed);
    }

    #[test]
    fn eviction_drops_unarmed_entries_oldest_first() {
        // Bound of 2: inserting a third unarmed key evicts the first.
        let registry = CancellationRegistry::new(2);
        let _ = registry.subscribe("a");
        let _ = registry.subscribe("b");
        assert_eq!(registry.len(), 2);
        let _ = registry.subscribe("c");
        assert_eq!(registry.len(), 2);
        assert!(!registry.is_requested("a"), "the oldest unarmed entry went");
        assert!(!registry.is_requested("c"));
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn eviction_never_drops_an_armed_flag() {
        // Bound of 1, and the only entry is armed: the registry must exceed
        // its bound rather than revive work for a CR that is being deleted.
        let registry = CancellationRegistry::new(1);
        registry.request("armed");
        let _ = registry.subscribe("other");
        let _ = registry.subscribe("another");
        assert!(
            registry.is_requested("armed"),
            "an armed flag is a live correctness signal and must survive eviction"
        );
        assert!(registry.len() > 1);
    }

    #[test]
    fn eviction_skips_armed_entries_and_takes_the_oldest_unarmed_one() {
        let registry = CancellationRegistry::new(3);
        registry.request("armed-1");
        let _ = registry.subscribe("free-1");
        let _ = registry.subscribe("free-2");
        assert_eq!(registry.len(), 3);
        // At the bound: the next insertion evicts `free-1`, the oldest unarmed.
        let _ = registry.subscribe("free-3");
        assert!(registry.is_requested("armed-1"));
        assert_eq!(registry.len(), 3);
    }

    #[test]
    fn eviction_keeps_an_unarmed_entry_with_a_live_receiver() {
        // A fetch subscriber awaiting its I/O holds an unarmed flag. Evicting
        // it would drop the sender and close the channel under that receiver,
        // so a later `request` would arm a fresh sender the stale receiver can
        // never observe — the cancellation would be lost.
        let registry = CancellationRegistry::new(1);
        let receiver = registry.subscribe("watched");
        let _ = registry.subscribe("other");
        assert_eq!(
            registry.len(),
            2,
            "an unarmed flag with a live receiver must survive eviction"
        );
        assert!(registry.flags.borrow().contains_key("watched"));

        // Once the receiver is gone the entry is evictable again.
        drop(receiver);
        let _ = registry.subscribe("third");
        assert!(!registry.flags.borrow().contains_key("watched"));
    }
}
